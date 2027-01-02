//! Whole-heap-admitted retained containers.
//!
//! Stable `no_std` collection growth is either infallible (`BTreeMap` /
//! `BTreeSet`) or only fallible at the allocator boundary (`Vec`). Neither is
//! sufficient for the whole-kernel coexistence proof: an allocation must first
//! reserve its complete allocator footprint from [`crate::heap_admission`], and
//! retained capacity must keep that charge until the backing allocation has
//! actually been destroyed.
//!
//! These wrappers implement that prepare/allocate/publish lifecycle. Growth is
//! performed into detached backing under a rollback-armed reservation. The old
//! backing is destroyed before its charge is released, and an empty container
//! returns all retained capacity without another allocation.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::fmt;
use core::ops::{Deref, DerefMut, Index, IndexMut, RangeBounds};

use crate::fallible_map::{FallibleOrderedMap, PreparedOrderedMapBacking};
use crate::heap_admission::{
    try_reserve, try_reserve_owned, vec_charge_bytes, HeapAdmissionError, HeapCharge, HeapClass,
    HeapReservation,
};

/// Whole-heap-admitted `Allocator` for `Arc<T, AdmittedArcAllocator>` and
/// `Weak<T, AdmittedArcAllocator>`.
///
/// Storing a `HeapCharge` inside `T` releases the outer `ArcInner<T>` charge
/// when the final strong reference drops even if `Weak` handles still keep the
/// control block allocated. This allocator instead appends the `HeapCharge`
/// inline right after `layout` inside the single `Global` allocation, reserving
/// whole-heap admission for the complete extended layout BEFORE allocating.
/// `Arc`/`Weak` invoke `deallocate` only after BOTH strong and weak counts
/// reach zero; `deallocate` reads out the `HeapCharge`, frees the allocation
/// via `Global.deallocate` FIRST, and drops the `HeapCharge` SECOND.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdmittedArcAllocator {
    class: HeapClass,
    unowned: bool,
}

impl AdmittedArcAllocator {
    #[inline]
    pub const fn new(class: HeapClass) -> Self {
        Self {
            class,
            unowned: false,
        }
    }

    /// Allocate whole-heap-admitted `Arc`/`Weak` backing without pinning the
    /// charge to `current_owner()` (for global/root kernel metadata).
    #[inline]
    pub const fn new_unowned(class: HeapClass) -> Self {
        Self {
            class,
            unowned: true,
        }
    }

    #[inline]
    fn extended_layout(layout: core::alloc::Layout) -> Result<(core::alloc::Layout, usize), ()> {
        let (extended, offset) = layout
            .extend(core::alloc::Layout::new::<HeapCharge>())
            .map_err(|_| ())?;
        Ok((extended.pad_to_align(), offset))
    }
}

// SAFETY: Every `allocate` reserves whole-heap admission for `extended_layout`,
// allocates that exact layout from `Global`, writes the committed `HeapCharge`
// at `offset` (aligned to `align_of::<HeapCharge>()`), and returns a prefix
// slice whose base pointer satisfies `layout.align()` (`extended.align() >= layout.align()`)
// and whose length is `layout.size()`. Every matching `deallocate` receives the
// exact same `(ptr, layout)` from `Arc`/`Weak`, reconstructs the identical
// `(extended, offset)`, reads the `HeapCharge`, frees `extended` to `Global`
// first, and drops the `HeapCharge` second. `grow`/`shrink` are never used by
// `Arc`/`Weak` and fail closed with `Err(AllocError)`.
unsafe impl core::alloc::Allocator for AdmittedArcAllocator {
    fn allocate(
        &self,
        layout: core::alloc::Layout,
    ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
        use core::alloc::AllocError;
        let (full_layout, charge_offset) = Self::extended_layout(layout).map_err(|_| AllocError)?;
        let charge_bytes =
            crate::heap_admission::allocation_charge_bytes(full_layout.size(), full_layout.align())
                .map_err(|_| AllocError)?;
        let reservation = if self.unowned {
            try_reserve_owned(self.class, charge_bytes, None).map_err(|_| AllocError)?
        } else {
            try_reserve(self.class, charge_bytes).map_err(|_| AllocError)?
        };
        let raw = alloc::alloc::Global.allocate(full_layout)?;
        let charge = match reservation.commit() {
            Ok(charge) => charge,
            Err(_) => {
                // SAFETY: `raw` was just allocated from `Global` with `full_layout`.
                unsafe { alloc::alloc::Global.deallocate(raw.cast(), full_layout) };
                return Err(AllocError);
            }
        };
        // SAFETY: `raw` has size `full_layout.size() >= charge_offset + size_of::<HeapCharge>()`
        // and alignment `>= align_of::<HeapCharge>()`; `charge_offset` is aligned
        // by `Layout::extend`.
        unsafe {
            raw.as_ptr()
                .cast::<u8>()
                .add(charge_offset)
                .cast::<HeapCharge>()
                .write(charge);
        }
        Ok(core::ptr::NonNull::slice_from_raw_parts(
            raw.cast(),
            layout.size(),
        ))
    }

    unsafe fn deallocate(&self, ptr: core::ptr::NonNull<u8>, layout: core::alloc::Layout) {
        let Ok((full_layout, charge_offset)) = Self::extended_layout(layout) else {
            debug_assert!(false, "AdmittedArcAllocator::deallocate layout overflow");
            return;
        };
        // SAFETY: `ptr` was allocated by `Self::allocate` with the exact same
        // `layout`, so `ptr.add(charge_offset)` holds the initialized `HeapCharge`.
        let charge = unsafe { ptr.as_ptr().add(charge_offset).cast::<HeapCharge>().read() };
        // Memory first, admission second: release the physical block to `Global`
        // strictly BEFORE returning its whole-heap admission charge.
        unsafe { alloc::alloc::Global.deallocate(ptr, full_layout) };
        drop(charge);
    }

    unsafe fn grow(
        &self,
        _ptr: core::ptr::NonNull<u8>,
        _old_layout: core::alloc::Layout,
        _new_layout: core::alloc::Layout,
    ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
        Err(core::alloc::AllocError)
    }

    unsafe fn grow_zeroed(
        &self,
        _ptr: core::ptr::NonNull<u8>,
        _old_layout: core::alloc::Layout,
        _new_layout: core::alloc::Layout,
    ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
        Err(core::alloc::AllocError)
    }

    unsafe fn shrink(
        &self,
        _ptr: core::ptr::NonNull<u8>,
        _old_layout: core::alloc::Layout,
        _new_layout: core::alloc::Layout,
    ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
        Err(core::alloc::AllocError)
    }
}

/// Failure returned by an admitted collection operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmittedAllocError {
    Admission(HeapAdmissionError),
    AllocationFailed,
    CapacityInvariant,
}

/// Error returned when adopting a pre-allocated map backing fails.
///
/// Keeping the reservation alongside the returned backing lets callers drop
/// the allocation before its admission is released, preserving the global
/// backing-before-charge ordering on every ordinary constructor error path.
pub struct AdmittedMapBuildError<K: Ord, V> {
    /// The detached backing supplied to the constructor.
    entries: Vec<(K, V)>,
    /// The armed reservation, when construction failed before commit.
    reservation: Option<HeapReservation>,
    /// The construction failure.
    error: AdmittedAllocError,
}

impl<K: Ord, V> AdmittedMapBuildError<K, V> {
    #[inline]
    pub fn error(&self) -> AdmittedAllocError {
        self.error
    }

    #[inline]
    pub fn into_parts(self) -> (Vec<(K, V)>, Option<HeapReservation>, AdmittedAllocError) {
        (self.entries, self.reservation, self.error)
    }
}

impl From<HeapAdmissionError> for AdmittedAllocError {
    #[inline]
    fn from(error: HeapAdmissionError) -> Self {
        Self::Admission(error)
    }
}

#[inline]
fn growth_target(current: usize, required: usize) -> Result<usize, AdmittedAllocError> {
    if required <= current {
        return Ok(current);
    }
    let doubled = current
        .max(4)
        .checked_mul(2)
        .ok_or(AdmittedAllocError::Admission(
            HeapAdmissionError::ArithmeticOverflow,
        ))?;
    Ok(required.max(doubled))
}

#[inline]
fn reserve_vec<T>(
    class: HeapClass,
    capacity: usize,
) -> Result<HeapReservation, AdmittedAllocError> {
    Ok(try_reserve(class, vec_charge_bytes::<T>(capacity)?)?)
}

/// Shared kernel metadata still needs whole-heap and class admission, even
/// when no single process or host UID owns the backing.
fn reserve_vec_unowned<T>(
    class: HeapClass,
    capacity: usize,
) -> Result<HeapReservation, AdmittedAllocError> {
    Ok(try_reserve_owned(
        class,
        vec_charge_bytes::<T>(capacity)?,
        None,
    )?)
}

/// Use the same admission policy for both the amortized and exact attempts.
fn prepare_growth<P>(
    len: usize,
    capacity: usize,
    additional: usize,
    prepare: impl Fn(usize) -> Result<P, AdmittedAllocError>,
) -> Result<Option<P>, AdmittedAllocError> {
    let required = len
        .checked_add(additional)
        .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = growth_target(capacity, required)?;
    match prepare(preferred) {
        Err(_) if preferred != required => prepare(required).map(Some),
        result => result.map(Some),
    }
}

/// Detached backing plus its rollback-armed whole-heap reservation.
pub struct PreparedAdmittedVecCapacity<T> {
    values: Vec<T>,
    reservation: HeapReservation,
}

/// Detached obsolete `Vec` backing. Its allocation is deliberately declared
/// before its charge so dropping this owner frees memory before releasing the
/// corresponding whole-heap admission.
#[must_use = "retired admitted backing must be dropped outside protected locks"]
pub struct RetiredAdmittedVecCapacity<T> {
    _values: Vec<T>,
    _charge: Option<HeapCharge>,
    _class: HeapClass,
}

impl<T> PreparedAdmittedVecCapacity<T> {
    /// Prepare exact detached capacity without borrowing a live collection.
    pub fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        Self::with_reservation(target, reserve_vec::<T>(class, target)?)
    }

    fn try_new_with_scope(
        class: HeapClass,
        target: usize,
    ) -> Result<Self, (AdmittedAllocError, crate::heap_admission::HeapRefusalScope)> {
        let empty = crate::heap_admission::HeapRefusalScope::default();
        let bytes =
            vec_charge_bytes::<T>(target).map_err(|err| (AdmittedAllocError::from(err), empty))?;
        let mut reservation = crate::heap_admission::try_reserve_with_scope(class, bytes)
            .map_err(|(err, scope)| (AdmittedAllocError::from(err), scope))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(target)
            .map_err(|_| (AdmittedAllocError::AllocationFailed, empty))?;
        let actual = vec_charge_bytes::<T>(values.capacity())
            .map_err(|err| (AdmittedAllocError::from(err), empty))?;
        reservation
            .resize_with_scope(actual)
            .map_err(|(err, scope)| (AdmittedAllocError::from(err), scope))?;
        Ok(Self {
            values,
            reservation,
        })
    }

    fn with_reservation(
        target: usize,
        mut reservation: HeapReservation,
    ) -> Result<Self, AdmittedAllocError> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(target)
            .map_err(|_| AdmittedAllocError::AllocationFailed)?;
        reservation.resize(vec_charge_bytes::<T>(values.capacity())?)?;
        Ok(Self {
            values,
            reservation,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.reservation.class()
    }
}

/// A retained `Vec` whose complete backing capacity is whole-heap admitted.
///
/// `values` is declared before `charge`, so Rust's field drop order destroys
/// the backing allocation before the ledger releases its lifetime charge.
pub struct AdmittedVec<T> {
    values: Vec<T>,
    charge: Option<HeapCharge>,
    class: HeapClass,
}

impl<T> AdmittedVec<T> {
    pub const fn new(class: HeapClass) -> Self {
        Self {
            values: Vec::new(),
            charge: None,
            class,
        }
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.class
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub fn charge_owner_key(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::owner_key)
    }

    #[inline]
    pub fn charge_host_uid(&self) -> Option<u32> {
        self.charge.as_ref().and_then(HeapCharge::try_host_uid)
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.values.as_slice()
    }

    /// Raw pointer to the backing buffer without materializing a `&[T]` slice
    /// over the entire allocation (required for concurrent disjoint
    /// `UnsafeCell` stripe borrows under Stacked Borrows).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.values.as_ptr()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }

    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.values.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.values.iter_mut()
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.values.get(index)
    }

    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.values.get_mut(index)
    }

    /// Adopt already-allocated backing before it becomes retained/public.
    /// New allocation paths should prefer detached preparation so admission
    /// precedes the allocator request as well as publication.
    pub fn try_adopt(values: Vec<T>, class: HeapClass) -> Result<Self, AdmittedAllocError> {
        let reservation = reserve_vec::<T>(class, values.capacity())?;
        let charge = reservation.commit()?;
        Ok(Self {
            values,
            charge: Some(charge),
            class,
        })
    }

    /// Adopt an existing `Vec<T>` under unowned whole-heap/class admission
    /// (for permanent global/root kernel tables that must not pin `current_owner()`).
    pub fn try_adopt_unowned(values: Vec<T>, class: HeapClass) -> Result<Self, AdmittedAllocError> {
        let reservation = reserve_vec_unowned::<T>(class, values.capacity())?;
        let charge = reservation.commit()?;
        Ok(Self {
            values,
            charge: Some(charge),
            class,
        })
    }

    fn prepare_target(
        &self,
        target: usize,
    ) -> Result<PreparedAdmittedVecCapacity<T>, AdmittedAllocError> {
        if target < self.values.len() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        PreparedAdmittedVecCapacity::try_new(self.class, target)
    }

    /// Prepare detached backing for `additional` future elements. The live
    /// vector is unchanged until [`AdmittedVec::install_prepared`].
    pub fn prepare_capacity_for(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedVecCapacity<T>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            self.prepare_target(target)
        })
    }

    /// Prepare shared kernel backing without charging the current process or UID.
    pub fn prepare_capacity_unowned(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedVecCapacity<T>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            PreparedAdmittedVecCapacity::with_reservation(
                target,
                reserve_vec_unowned::<T>(self.class, target)?,
            )
        })
    }

    /// Grow a kernel-owned table. Individual elements keep their own charges.
    pub fn try_reserve_unowned(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_unowned(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    /// Exact variant for compaction of shared kernel backing.
    pub fn try_reserve_exact_unowned(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        let target = self
            .len()
            .checked_add(additional)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if target > self.capacity() {
            let reservation = reserve_vec_unowned::<T>(self.class, target)?;
            self.install_prepared(PreparedAdmittedVecCapacity::with_reservation(
                target,
                reservation,
            )?)?;
        }
        Ok(())
    }

    /// Prepare exact detached capacity rather than amortized spare capacity.
    pub fn prepare_exact_capacity(
        &self,
        required: usize,
    ) -> Result<Option<PreparedAdmittedVecCapacity<T>>, AdmittedAllocError> {
        if required <= self.values.capacity() {
            Ok(None)
        } else {
            self.prepare_target(required).map(Some)
        }
    }

    /// Publish detached backing without allocation.
    pub fn install_prepared(
        &mut self,
        prepared: PreparedAdmittedVecCapacity<T>,
    ) -> Result<(), AdmittedAllocError> {
        let retired = self.install_prepared_deferred(prepared)?;
        drop(retired);
        Ok(())
    }

    /// Allocation-free publication that returns obsolete backing for an
    /// out-of-lock physical deallocation.
    pub fn install_prepared_deferred(
        &mut self,
        mut prepared: PreparedAdmittedVecCapacity<T>,
    ) -> Result<RetiredAdmittedVecCapacity<T>, AdmittedAllocError> {
        if prepared.values.capacity() < self.values.len()
            || prepared.reservation.class() != self.class
        {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        // Resource admission already succeeded during detached preparation;
        // commit can fail only if the global ledger is corrupt.
        // FIX: Propagate error instead of panicking kernel (R186-4 convergence issue #2)
        let replacement_charge = prepared
            .reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        let mut old_values = core::mem::take(&mut self.values);
        for value in old_values.drain(..) {
            prepared.values.push(value);
        }
        let old_charge = self.charge.take();
        self.values = prepared.values;
        self.charge = Some(replacement_charge);
        Ok(RetiredAdmittedVecCapacity {
            _values: old_values,
            _charge: old_charge,
            _class: self.class,
        })
    }

    /// Grow retained backing on behalf of its original owner, even when
    /// an unrelated producer is running on the current CPU.
    pub fn try_reserve_for(
        &mut self,
        additional: usize,
        owner: &HeapCharge,
    ) -> Result<(), AdmittedAllocError> {
        if self.class != owner.class() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        let required = self
            .len()
            .checked_add(additional)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if required <= self.capacity() {
            return Ok(());
        }
        let prepare = |target| {
            let reservation = owner.try_reserve_more(vec_charge_bytes::<T>(target)?)?;
            PreparedAdmittedVecCapacity::with_reservation(target, reservation)
        };
        let preferred = growth_target(self.capacity(), required)?;
        let prepared = match prepare(preferred) {
            Err(_) if preferred != required => prepare(required)?,
            result => result?,
        };
        self.install_prepared(prepared)
    }

    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_for(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        let required =
            self.values
                .len()
                .checked_add(additional)
                .ok_or(AdmittedAllocError::Admission(
                    HeapAdmissionError::ArithmeticOverflow,
                ))?;
        if let Some(prepared) = self.prepare_exact_capacity(required)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    /// Reserve exact capacity, propagating the refusing owner key and host UID
    /// captured during admission on scoped limit refusals.
    pub fn try_reserve_exact_with_scope(
        &mut self,
        additional: usize,
    ) -> Result<(), (AdmittedAllocError, crate::heap_admission::HeapRefusalScope)> {
        let empty = crate::heap_admission::HeapRefusalScope::default();
        let required = self.values.len().checked_add(additional).ok_or((
            AdmittedAllocError::Admission(HeapAdmissionError::ArithmeticOverflow),
            empty,
        ))?;
        if required > self.values.capacity() {
            let prepared = PreparedAdmittedVecCapacity::try_new_with_scope(self.class, required)?;
            self.install_prepared(prepared)
                .map_err(|err| (err, empty))?;
        }
        Ok(())
    }

    /// Allocation-free publication after capacity preparation.
    pub fn push_reserved(&mut self, value: T) -> Result<(), T> {
        if self.values.len() == self.values.capacity() {
            return Err(value);
        }
        self.values.push(value);
        Ok(())
    }

    pub fn try_push(&mut self, value: T) -> Result<(), (AdmittedAllocError, T)> {
        if let Err(error) = self.try_reserve(1) {
            return Err((error, value));
        }
        self.push_reserved(value)
            .map_err(|value| (AdmittedAllocError::CapacityInvariant, value))
    }

    #[inline]
    pub fn remove(&mut self, index: usize) -> Option<T> {
        if index >= self.values.len() {
            return None;
        }
        let value = self.values.remove(index);
        self.reclaim_if_empty();
        Some(value)
    }

    /// Indexed removal retaining backing and admission for lock-safe callers.
    #[inline]
    pub fn remove_retaining_capacity(&mut self, index: usize) -> Option<T> {
        if index >= self.values.len() {
            None
        } else {
            Some(self.values.remove(index))
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        let value = self.values.pop();
        self.reclaim_if_empty();
        value
    }

    pub fn retain<F>(&mut self, keep: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.values.retain(keep);
        self.reclaim_if_empty();
    }

    /// Retain elements without reclaiming an empty allocation under the caller's
    /// lock. Use [`AdmittedVec::take_empty_capacity`] after mutation.
    pub fn retain_capacity<F>(&mut self, keep: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.values.retain(keep);
    }

    pub fn clear(&mut self) {
        self.values.clear();
        self.reclaim_if_empty();
    }

    /// Clear elements while deliberately retaining the already-admitted
    /// capacity for an immediate allocation-free rebuild.
    pub fn clear_retaining_capacity(&mut self) {
        self.values.clear();
    }

    fn reclaim_if_empty(&mut self) {
        drop(self.take_empty_capacity());
    }

    /// Detach an empty retained allocation without allocating or deallocating.
    pub fn take_empty_capacity(&mut self) -> Option<RetiredAdmittedVecCapacity<T>> {
        if !self.values.is_empty() || self.values.capacity() == 0 {
            return None;
        }
        Some(RetiredAdmittedVecCapacity {
            _values: core::mem::take(&mut self.values),
            _charge: self.charge.take(),
            _class: self.class,
        })
    }
}

impl AdmittedVec<u8> {
    /// Allocate an exact-length zero-initialized byte buffer whose whole-heap
    /// admission charge is reserved BEFORE the allocator request.
    pub fn try_zeroed(class: HeapClass, len: usize) -> Result<Self, AdmittedAllocError> {
        let mut out = Self::new(class);
        if let Some(prepared) = out.prepare_exact_capacity(len)? {
            out.install_prepared(prepared)?;
        }
        out.values.resize(len, 0);
        Ok(out)
    }

    pub fn try_zeroed_with_scope(
        class: HeapClass,
        len: usize,
    ) -> Result<Self, (AdmittedAllocError, crate::heap_admission::HeapRefusalScope)> {
        let mut out = Self::new(class);
        out.try_reserve_exact_with_scope(len)?;
        out.values.resize(len, 0);
        Ok(out)
    }
}

/// 64-byte cache-line-aligned interior-mutable byte block for flat per-CPU
/// storage buffers that require guaranteed hardware cache-line alignment and
/// disjoint `UnsafeCell` stripe borrows without whole-buffer slice retags.
#[repr(C, align(64))]
pub struct Aligned64Cells(pub [core::cell::UnsafeCell<u8>; 64]);

impl Aligned64Cells {
    #[inline]
    pub const fn zeroed() -> Self {
        Self([const { core::cell::UnsafeCell::new(0) }; 64])
    }
}

impl AdmittedVec<Aligned64Cells> {
    /// Allocate a 64-byte-aligned zero-initialized interior-mutable byte buffer
    /// covering at least `byte_len` bytes whose whole-heap admission charge is
    /// reserved BEFORE the allocator request.
    pub fn try_zeroed_aligned64(
        class: HeapClass,
        byte_len: usize,
    ) -> Result<Self, AdmittedAllocError> {
        let blocks = byte_len.div_ceil(64);
        let mut out = Self::new(class);
        if let Some(prepared) = out.prepare_exact_capacity(blocks)? {
            out.install_prepared(prepared)?;
        }
        out.values.resize_with(blocks, Aligned64Cells::zeroed);
        Ok(out)
    }
}

impl<T: Clone> AdmittedVec<T> {
    pub fn try_copy_from_slice(class: HeapClass, source: &[T]) -> Result<Self, AdmittedAllocError> {
        let mut out = Self::new(class);
        if let Some(prepared) = out.prepare_exact_capacity(source.len())? {
            out.install_prepared(prepared)?;
        }
        out.values.extend_from_slice(source);
        Ok(out)
    }

    pub fn try_extend_from_slice(&mut self, source: &[T]) -> Result<(), AdmittedAllocError> {
        self.try_reserve_exact(source.len())?;
        self.values.extend_from_slice(source);
        Ok(())
    }
}

impl<T> Deref for AdmittedVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.values.as_slice()
    }
}

impl<T> DerefMut for AdmittedVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.values.as_mut_slice()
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

/// Owning iterator that keeps the capacity charge until `Vec::IntoIter` has
/// released its backing allocation (including a partially-consumed iterator).
pub struct AdmittedVecIntoIter<T> {
    iter: alloc::vec::IntoIter<T>,
    _charge: Option<HeapCharge>,
}

impl<T> Iterator for AdmittedVecIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        self.iter.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> DoubleEndedIterator for AdmittedVecIntoIter<T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.iter.next_back()
    }
}

impl<T> ExactSizeIterator for AdmittedVecIntoIter<T> {}

impl<T> IntoIterator for AdmittedVec<T> {
    type Item = T;
    type IntoIter = AdmittedVecIntoIter<T>;

    fn into_iter(mut self) -> Self::IntoIter {
        let values = core::mem::take(&mut self.values);
        let charge = self.charge.take();
        AdmittedVecIntoIter {
            iter: values.into_iter(),
            _charge: charge,
        }
    }
}

impl<T: fmt::Debug> fmt::Debug for AdmittedVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedVec")
            .field("values", &self.values)
            .field("capacity", &self.values.capacity())
            .field("class", &self.class)
            .finish()
    }
}

/// Detached `VecDeque` backing plus its rollback-armed whole-heap reservation.
///
/// RF180-42 uses this two-phase owner to allocate outside resource/IRQ locks,
/// then install capacity without allocating once the blocking condition has
/// been rechecked.
pub struct PreparedAdmittedDequeCapacity<T> {
    values: VecDeque<T>,
    reservation: HeapReservation,
}

/// Detached obsolete `VecDeque` backing whose allocation and lifetime charge
/// must be destroyed after the caller has left any IRQ-disabled or resource-
/// lock critical section.
///
/// The backing field deliberately precedes the charge field.  Rust therefore
/// frees the allocator storage before returning its bytes to the whole-heap
/// admission ledger when this owner is dropped.
#[must_use = "retired admitted backing must be dropped in a safe process context"]
pub struct RetiredAdmittedDequeCapacity<T> {
    _values: VecDeque<T>,
    _charge: Option<HeapCharge>,
}

impl<T> PreparedAdmittedDequeCapacity<T> {
    /// Prepare detached ring backing without borrowing or locking a live queue.
    /// This is the primitive WaitQueue uses for its snapshot/allocate/recheck
    /// transaction.
    pub fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        Self::with_reservation(target, reserve_vec::<T>(class, target)?)
    }

    fn with_reservation(
        target: usize,
        mut reservation: HeapReservation,
    ) -> Result<Self, AdmittedAllocError> {
        let mut values = VecDeque::new();
        values
            .try_reserve_exact(target)
            .map_err(|_| AdmittedAllocError::AllocationFailed)?;
        reservation.resize(vec_charge_bytes::<T>(values.capacity())?)?;
        Ok(Self {
            values,
            reservation,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.reservation.class()
    }
}

/// A retained FIFO whose ring backing is admitted against the whole-heap
/// ledger. The underlying `VecDeque` uses one `RawVec` allocation, so the same
/// allocator-layout charge used by [`AdmittedVec`] is conservative here too.
///
/// `values` precedes `charge`: replacing or reclaiming backing always destroys
/// the allocation before releasing its committed bytes. IRQ-facing consumers
/// use the explicit `*_retaining_capacity` operations and defer
/// [`AdmittedDeque::reclaim_empty_capacity`] to process context.
pub struct AdmittedDeque<T> {
    values: VecDeque<T>,
    charge: Option<HeapCharge>,
    class: HeapClass,
}

impl<T> AdmittedDeque<T> {
    pub const fn new(class: HeapClass) -> Self {
        Self {
            values: VecDeque::new(),
            charge: None,
            class,
        }
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.class
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    #[inline]
    pub fn charge_owner_key(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::owner_key)
    }

    #[inline]
    pub fn charge_host_uid(&self) -> Option<u32> {
        self.charge.as_ref().and_then(HeapCharge::try_host_uid)
    }

    #[inline]
    pub fn front(&self) -> Option<&T> {
        self.values.front()
    }

    #[inline]
    pub fn front_mut(&mut self) -> Option<&mut T> {
        self.values.front_mut()
    }

    #[inline]
    pub fn back(&self) -> Option<&T> {
        self.values.back()
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.values.get(index)
    }

    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.values.get_mut(index)
    }

    #[inline]
    pub fn iter(&self) -> alloc::collections::vec_deque::Iter<'_, T> {
        self.values.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> alloc::collections::vec_deque::IterMut<'_, T> {
        self.values.iter_mut()
    }

    fn prepare_target(
        &self,
        target: usize,
    ) -> Result<PreparedAdmittedDequeCapacity<T>, AdmittedAllocError> {
        if target < self.values.len() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        PreparedAdmittedDequeCapacity::try_new(self.class, target)
    }

    pub fn prepare_capacity_for(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedDequeCapacity<T>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            self.prepare_target(target)
        })
    }

    /// Prepare shared kernel backing without charging the current process or UID.
    pub fn prepare_capacity_unowned(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedDequeCapacity<T>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            PreparedAdmittedDequeCapacity::with_reservation(
                target,
                reserve_vec_unowned::<T>(self.class, target)?,
            )
        })
    }

    /// Grow a kernel-owned table. Individual elements keep their own charges.
    pub fn try_reserve_unowned(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_unowned(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    pub fn prepare_exact_capacity(
        &self,
        required: usize,
    ) -> Result<Option<PreparedAdmittedDequeCapacity<T>>, AdmittedAllocError> {
        if required <= self.values.capacity() {
            Ok(None)
        } else {
            self.prepare_target(required).map(Some)
        }
    }

    /// Allocation-free publication of detached backing.
    pub fn install_prepared(
        &mut self,
        prepared: PreparedAdmittedDequeCapacity<T>,
    ) -> Result<(), AdmittedAllocError> {
        let retired = self.install_prepared_deferred(prepared)?;
        drop(retired);
        Ok(())
    }

    /// Allocation-free publication that returns the obsolete backing instead
    /// of freeing it under the caller's lock/IRQ context.
    ///
    /// Moving the live FIFO into detached backing does not allocate.  The
    /// returned owner is empty of elements but still owns the old allocator
    /// capacity and its exact lifetime charge; callers may carry it out of a
    /// critical section and drop it there.
    pub fn install_prepared_deferred(
        &mut self,
        mut prepared: PreparedAdmittedDequeCapacity<T>,
    ) -> Result<RetiredAdmittedDequeCapacity<T>, AdmittedAllocError> {
        if prepared.values.capacity() < self.values.len()
            || prepared.reservation.class() != self.class
        {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        // Admission conversion is fallible when the ledger detects a
        // corrupted reservation.  Propagate that error so an allocator or
        // caller mistake cannot turn a recoverable publication failure into a
        // kernel-wide abort.
        let replacement_charge = prepared
            .reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        let mut old_values = core::mem::take(&mut self.values);
        while let Some(value) = old_values.pop_front() {
            prepared.values.push_back(value);
        }
        let old_charge = self.charge.take();
        self.values = prepared.values;
        self.charge = Some(replacement_charge);
        Ok(RetiredAdmittedDequeCapacity {
            _values: old_values,
            _charge: old_charge,
        })
    }

    /// Grow retained backing on behalf of its original owner, even when
    /// an unrelated producer is running on the current CPU.
    pub fn try_reserve_for(
        &mut self,
        additional: usize,
        owner: &HeapCharge,
    ) -> Result<(), AdmittedAllocError> {
        if self.class != owner.class() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        let required = self
            .len()
            .checked_add(additional)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)?;
        if required <= self.capacity() {
            return Ok(());
        }
        let prepare = |target| {
            let reservation = owner.try_reserve_more(vec_charge_bytes::<T>(target)?)?;
            PreparedAdmittedDequeCapacity::with_reservation(target, reservation)
        };
        let preferred = growth_target(self.capacity(), required)?;
        let prepared = match prepare(preferred) {
            Err(_) if preferred != required => prepare(required)?,
            result => result?,
        };
        self.install_prepared(prepared)
    }

    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_for(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        let required =
            self.values
                .len()
                .checked_add(additional)
                .ok_or(AdmittedAllocError::Admission(
                    HeapAdmissionError::ArithmeticOverflow,
                ))?;
        if let Some(prepared) = self.prepare_exact_capacity(required)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    pub fn push_back_reserved(&mut self, value: T) -> Result<(), T> {
        if self.values.len() == self.values.capacity() {
            return Err(value);
        }
        self.values.push_back(value);
        Ok(())
    }

    pub fn push_front_reserved(&mut self, value: T) -> Result<(), T> {
        if self.values.len() == self.values.capacity() {
            return Err(value);
        }
        self.values.push_front(value);
        Ok(())
    }

    pub fn try_push_back(&mut self, value: T) -> Result<(), (AdmittedAllocError, T)> {
        if let Err(error) = self.try_reserve(1) {
            return Err((error, value));
        }
        self.push_back_reserved(value)
            .map_err(|value| (AdmittedAllocError::CapacityInvariant, value))
    }

    pub fn try_push_front(&mut self, value: T) -> Result<(), (AdmittedAllocError, T)> {
        if let Err(error) = self.try_reserve(1) {
            return Err((error, value));
        }
        self.push_front_reserved(value)
            .map_err(|value| (AdmittedAllocError::CapacityInvariant, value))
    }

    /// IRQ-safe removal: no allocation, deallocation, or admission update.
    #[inline]
    pub fn pop_front_retaining_capacity(&mut self) -> Option<T> {
        self.values.pop_front()
    }

    /// IRQ-safe removal: no allocation, deallocation, or admission update.
    #[inline]
    pub fn pop_back_retaining_capacity(&mut self) -> Option<T> {
        self.values.pop_back()
    }

    /// IRQ-safe indexed removal retaining admitted backing.
    #[inline]
    pub fn remove_retaining_capacity(&mut self, index: usize) -> Option<T> {
        self.values.remove(index)
    }

    /// Remove elements without shrinking or releasing the admitted backing.
    pub fn retain_capacity<F>(&mut self, keep: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.values.retain(keep);
    }

    /// Clear elements without deallocating; intended for allocation-free IRQ
    /// drains followed by process-context reclamation.
    pub fn clear_retaining_capacity(&mut self) {
        self.values.clear();
    }

    /// Process-context reclamation for an already-empty queue.
    pub fn reclaim_empty_capacity(&mut self) {
        drop(self.take_empty_capacity());
    }

    /// Detach empty retained backing without allocating or deallocating.
    ///
    /// This is the lock-safe half of process-context reclamation: remove the
    /// owner while the collection is protected, then drop the returned value
    /// after releasing that protection.
    pub fn take_empty_capacity(&mut self) -> Option<RetiredAdmittedDequeCapacity<T>> {
        if !self.values.is_empty() || self.values.capacity() == 0 {
            return None;
        }
        Some(RetiredAdmittedDequeCapacity {
            _values: core::mem::take(&mut self.values),
            _charge: self.charge.take(),
        })
    }
}

impl<T: fmt::Debug> fmt::Debug for AdmittedDeque<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedDeque")
            .field("values", &self.values)
            .field("capacity", &self.values.capacity())
            .field("class", &self.class)
            .finish()
    }
}

impl<T> Index<usize> for AdmittedDeque<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}

impl<T> IndexMut<usize> for AdmittedDeque<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.values[index]
    }
}

impl<'a, T> IntoIterator for &'a AdmittedDeque<T> {
    type Item = &'a T;
    type IntoIter = alloc::collections::vec_deque::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut AdmittedDeque<T> {
    type Item = &'a mut T;
    type IntoIter = alloc::collections::vec_deque::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter_mut()
    }
}

/// Detached backing plus its rollback-armed whole-heap reservation.
pub struct PreparedAdmittedMapCapacity<K: Ord, V> {
    backing: PreparedOrderedMapBacking<K, V>,
    reservation: HeapReservation,
}

/// Detached obsolete map backing and its already-committed charge. This owner
/// can either be dropped after releasing locks or restored to roll back a
/// capacity publication without allocation.
#[must_use = "retired admitted map backing must be dropped or restored"]
pub struct RetiredAdmittedMapCapacity<K: Ord, V> {
    backing: PreparedOrderedMapBacking<K, V>,
    charge: Option<HeapCharge>,
    class: HeapClass,
}

impl<K: Ord, V> PreparedAdmittedMapCapacity<K, V> {
    /// Prepare exact detached capacity without borrowing the live map.
    pub fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        Self::with_reservation(target, reserve_vec::<(K, V)>(class, target)?)
    }

    fn with_reservation(
        target: usize,
        mut reservation: HeapReservation,
    ) -> Result<Self, AdmittedAllocError> {
        let backing = FallibleOrderedMap::try_prepare_backing_exact(target)
            .map_err(|_| AdmittedAllocError::AllocationFailed)?;
        reservation.resize(vec_charge_bytes::<(K, V)>(backing.capacity())?)?;
        Ok(Self {
            backing,
            reservation,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.backing.capacity()
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.reservation.class()
    }
}

/// A sorted, fallible map with admitted retained backing.
pub struct AdmittedMap<K: Ord, V, Metadata = ()> {
    map: FallibleOrderedMap<K, V>,
    charge: Option<HeapCharge>,
    class: HeapClass,
    // Only BatchedRemovalMap supplies metadata. Ordinary maps keep a ZST.
    metadata: Metadata,
}

impl<K: Ord, V> AdmittedMap<K, V> {
    pub const fn new(class: HeapClass) -> Self {
        Self::new_with_metadata(class, ())
    }
}

impl<K: Ord, V, Metadata> AdmittedMap<K, V, Metadata> {
    const fn new_with_metadata(class: HeapClass, metadata: Metadata) -> Self {
        Self {
            map: FallibleOrderedMap::new(),
            charge: None,
            class,
            metadata,
        }
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.class
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    #[inline]
    pub fn charge_owner_key(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::owner_key)
    }

    #[inline]
    pub fn charge_host_uid(&self) -> Option<u32> {
        self.charge.as_ref().and_then(HeapCharge::try_host_uid)
    }

    #[inline]
    pub fn clear_retaining_capacity(&mut self) {
        self.map.clear();
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.get(key)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.get_mut(key)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.contains_key(key)
    }

    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.map.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.map.iter_mut()
    }

    /// Return the entry at a zero-based position in key order in O(1).
    #[inline]
    pub fn get_index(&self, index: usize) -> Option<(&K, &V)> {
        self.map
            .as_slice()
            .get(index)
            .map(|(key, value)| (key, value))
    }

    #[inline]
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &K> {
        self.map.keys()
    }

    #[inline]
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> {
        self.map.values()
    }

    #[inline]
    pub fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut V> {
        self.map.values_mut()
    }

    #[inline]
    pub fn range<R: RangeBounds<K>>(&self, range: R) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.map.range(range)
    }

    /// Mutable range iterator for in-place value updates (mprotect uses this).
    #[inline]
    pub fn range_mut<R: RangeBounds<K>>(
        &mut self,
        range: R,
    ) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.map.range_mut(range)
    }
}

impl<K: Ord, V> AdmittedMap<K, V> {
    /// Construct an AdmittedMap from a pre-sorted Vec with upfront heap admission.
    /// This is the charged analogue of FallibleOrderedMap::from_sorted_vec, used by fork to
    /// construct the child's mmap_regions and pt_charged_frames with capacity-based charging.
    ///
    /// The charge is computed as `entries.capacity() * size_of::<(K, V)>()` and reserved from
    /// `class` BEFORE constructing the map. On success, the map owns the charge and will release
    /// it on Drop. On failure, returns the original Vec and (when still armed)
    /// its reservation so the caller can destroy the backing before releasing
    /// admission.
    ///
    /// INVARIANT: `entries` must be sorted strictly-ascending by key (same as from_sorted_vec).
    pub fn from_sorted_vec_charged(
        entries: Vec<(K, V)>,
        class: HeapClass,
    ) -> Result<Self, AdmittedMapBuildError<K, V>> {
        let capacity_bytes = match vec_charge_bytes::<(K, V)>(entries.capacity()) {
            Ok(bytes) => bytes,
            Err(error) => {
                return Err(AdmittedMapBuildError {
                    entries,
                    reservation: None,
                    error: error.into(),
                })
            }
        };
        let reservation = match try_reserve(class, capacity_bytes) {
            Ok(reservation) => reservation,
            Err(error) => {
                return Err(AdmittedMapBuildError {
                    entries,
                    reservation: None,
                    error: error.into(),
                })
            }
        };
        Self::from_sorted_vec_with_reservation(entries, reservation)
    }

    /// Adopt a pre-allocated, pre-sorted Vec using a reservation acquired
    /// before its allocation. The reservation is resized to the allocator's
    /// actual capacity, then committed exactly once as the map's lifetime
    /// charge. This hand-off is used by fork so admission precedes the
    /// snapshot allocation without double-reserving the same backing. Errors
    /// return an owner containing the Vec and armed reservation; callers must
    /// drop the Vec before that reservation.
    pub fn from_sorted_vec_with_reservation(
        entries: Vec<(K, V)>,
        mut reservation: HeapReservation,
    ) -> Result<Self, AdmittedMapBuildError<K, V>> {
        if entries.windows(2).any(|window| window[0].0 >= window[1].0) {
            return Err(AdmittedMapBuildError {
                entries,
                reservation: Some(reservation),
                error: AdmittedAllocError::CapacityInvariant,
            });
        }
        let capacity_bytes = match vec_charge_bytes::<(K, V)>(entries.capacity()) {
            Ok(bytes) => bytes,
            Err(error) => {
                return Err(AdmittedMapBuildError {
                    entries,
                    reservation: Some(reservation),
                    error: error.into(),
                })
            }
        };
        if let Err(error) = reservation.resize(capacity_bytes) {
            return Err(AdmittedMapBuildError {
                entries,
                reservation: Some(reservation),
                error: error.into(),
            });
        }
        let class = reservation.class();
        let charge = match reservation.commit() {
            Ok(charge) => charge,
            Err(error) => {
                return Err(AdmittedMapBuildError {
                    entries,
                    reservation: None,
                    error: error.into(),
                })
            }
        };
        let map = FallibleOrderedMap::from_sorted_vec(entries);
        Ok(Self {
            map,
            charge: Some(charge),
            class,
            metadata: (),
        })
    }
}

impl<K: Ord, V, Metadata> AdmittedMap<K, V, Metadata> {
    fn prepare_target(
        &self,
        target: usize,
    ) -> Result<PreparedAdmittedMapCapacity<K, V>, AdmittedAllocError> {
        if target < self.map.len() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        PreparedAdmittedMapCapacity::try_new(self.class, target)
    }

    pub fn prepare_capacity_for(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedMapCapacity<K, V>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            self.prepare_target(target)
        })
    }

    /// Prepare shared kernel backing without charging the current process or UID.
    pub fn prepare_capacity_unowned(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedMapCapacity<K, V>>, AdmittedAllocError> {
        prepare_growth(self.len(), self.capacity(), additional, |target| {
            PreparedAdmittedMapCapacity::with_reservation(
                target,
                reserve_vec_unowned::<(K, V)>(self.class, target)?,
            )
        })
    }

    /// Grow a kernel-owned table. Individual elements keep their own charges.
    pub fn try_reserve_unowned(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_unowned(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    pub fn install_prepared(
        &mut self,
        prepared: PreparedAdmittedMapCapacity<K, V>,
    ) -> Result<(), AdmittedAllocError> {
        let retired = self.install_prepared_deferred(prepared)?;
        drop(retired);
        Ok(())
    }

    /// Publish detached backing without physically freeing the obsolete map
    /// allocation under the caller's lock.
    pub fn install_prepared_deferred(
        &mut self,
        prepared: PreparedAdmittedMapCapacity<K, V>,
    ) -> Result<RetiredAdmittedMapCapacity<K, V>, AdmittedAllocError> {
        if prepared.backing.capacity() < self.map.len()
            || prepared.reservation.class() != self.class
        {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        let replacement_charge = prepared
            .reservation
            .commit()
            .map_err(|_| AdmittedAllocError::CapacityInvariant)?;
        // The capacity/class checks above dominate the fallible map guard for
        // safe callers, but keep the error path explicit so a corrupted map
        // cannot turn an allocation-free publication into a kernel panic.
        // Dropping the replacement charge rolls the committed reservation
        // back before the unchanged live map is returned to its caller.
        let retired_backing = match self.map.replace_backing_deferred(prepared.backing) {
            Ok(retired) => retired,
            Err(_prepared) => {
                // Deallocate the detached backing before releasing its
                // committed charge; the ledger must never under-account live
                // allocator storage, even on this invariant-failure path.
                drop(_prepared);
                drop(replacement_charge);
                return Err(AdmittedAllocError::CapacityInvariant);
            }
        };
        let old_charge = self.charge.take();
        self.charge = Some(replacement_charge);
        Ok(RetiredAdmittedMapCapacity {
            backing: retired_backing,
            charge: old_charge,
            class: self.class,
        })
    }

    /// Restore previously retired backing and return the currently installed
    /// allocation for deferred destruction. This is the rollback half of a
    /// lock-safe prepare/publish transaction.
    pub fn restore_retired_deferred(
        &mut self,
        retired: RetiredAdmittedMapCapacity<K, V>,
    ) -> Result<RetiredAdmittedMapCapacity<K, V>, RetiredAdmittedMapCapacity<K, V>> {
        if retired.backing.capacity() < self.map.len() || retired.class != self.class {
            return Err(retired);
        }
        let RetiredAdmittedMapCapacity {
            backing,
            charge,
            class: _,
        } = retired;
        let displaced_backing = match self.map.replace_backing_deferred(backing) {
            Ok(displaced) => displaced,
            Err(backing) => {
                return Err(RetiredAdmittedMapCapacity {
                    backing,
                    charge,
                    class: self.class,
                });
            }
        };
        let displaced_charge = core::mem::replace(&mut self.charge, charge);
        Ok(RetiredAdmittedMapCapacity {
            backing: displaced_backing,
            charge: displaced_charge,
            class: self.class,
        })
    }

    pub fn ensure_capacity_for(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        if let Some(prepared) = self.prepare_capacity_for(additional)? {
            self.install_prepared(prepared)?;
        }
        Ok(())
    }

    /// Reserve capacity for at least `additional` more entries. Similar to
    /// `ensure_capacity_for`, but matches the `try_reserve` API expected by callers.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        self.ensure_capacity_for(additional)
    }

    pub fn insert_unique_reserved(&mut self, key: K, value: V) -> Result<(), (K, V)> {
        self.map.insert_unique_reserved(key, value)
    }

    pub fn try_insert(&mut self, key: K, value: V) -> Result<Option<V>, AdmittedAllocError> {
        self.try_insert_with(key, value, Self::try_reserve)
    }

    /// Insert into a shared kernel table, charging growth only to its class.
    pub fn try_insert_unowned(
        &mut self,
        key: K,
        value: V,
    ) -> Result<Option<V>, AdmittedAllocError> {
        self.try_insert_with(key, value, Self::try_reserve_unowned)
    }

    fn try_insert_with(
        &mut self,
        key: K,
        value: V,
        reserve: impl FnOnce(&mut Self, usize) -> Result<(), AdmittedAllocError>,
    ) -> Result<Option<V>, AdmittedAllocError> {
        if self.map.contains_key(&key) {
            return self
                .map
                .try_insert(key, value)
                .map_err(|_| AdmittedAllocError::CapacityInvariant);
        }
        reserve(self, 1)?;
        self.map
            .insert_unique_reserved(key, value)
            .map(|()| None)
            .map_err(|_| AdmittedAllocError::CapacityInvariant)
    }

    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let value = self.remove_retaining_capacity(key);
        self.reclaim_empty_capacity();
        value
    }

    /// Remove one value without releasing the admitted backing allocation.
    ///
    /// Transactional users use this when a later publication step may fail and
    /// must be able to restore the exact entry without allocating.  Once the
    /// transaction commits, call [`AdmittedMap::reclaim_empty_capacity`] to
    /// return an otherwise-empty backing allocation to the whole-heap ledger.
    #[inline]
    pub fn remove_retaining_capacity<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.remove(key)
    }

    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let value = self.remove_entry_retaining_capacity(key);
        self.reclaim_empty_capacity();
        value
    }

    /// Remove an owned key/value pair while retaining admitted capacity for a
    /// possible allocation-free rollback.
    #[inline]
    pub fn remove_entry_retaining_capacity<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.remove_entry(key)
    }

    pub fn retain<F>(&mut self, keep: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        self.map.retain(keep);
        self.reclaim_empty_capacity();
    }

    /// Single-pass O(n) allocation-free in-place extraction that retains
    /// backing capacity (no allocator or admission-ledger interaction under
    /// caller locks) and hands each removed `(K, V)` to `on_removed`.
    pub fn extract_where_retaining_capacity<F, G>(&mut self, remove: F, on_removed: G)
    where
        F: FnMut(&K, &V) -> bool,
        G: FnMut(K, V),
    {
        self.map.extract_where(remove, on_removed);
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.reclaim_empty_capacity();
    }

    /// Release retained backing iff the map is empty.
    ///
    /// This is deliberately explicit for prepare/remove/publish transactions:
    /// a failed publish restores into the retained slot, while a successful
    /// publish calls this method after it no longer needs rollback capacity.
    pub fn reclaim_empty_capacity(&mut self) {
        drop(self.take_empty_capacity());
    }

    /// Detach empty backing without allocation, deallocation, or admission
    /// release. The returned owner must be dropped after protected locks.
    pub fn take_empty_capacity(&mut self) -> Option<RetiredAdmittedMapCapacity<K, V>> {
        if !self.map.is_empty() || self.map.capacity() == 0 {
            return None;
        }
        // An empty map always satisfies the backing guard for safe callers.
        // Keep the unexpected mismatch fail-closed and allocation-free rather
        // than converting a corrupted ledger/map state into a kernel panic;
        // retaining the live backing also preserves its charge for a later
        // recovery or diagnostic path.
        let retired_backing = match self
            .map
            .replace_backing_deferred(PreparedOrderedMapBacking::empty())
        {
            Ok(retired) => retired,
            Err(_empty) => return None,
        };
        Some(RetiredAdmittedMapCapacity {
            backing: retired_backing,
            charge: self.charge.take(),
            class: self.class,
        })
    }
}

impl<K: Ord + fmt::Debug, V: fmt::Debug> fmt::Debug for AdmittedMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedMap")
            .field("map", &self.map)
            .field("capacity", &self.map.capacity())
            .field("class", &self.class)
            .finish()
    }
}

/// Two 24-bit slot indices fit beside the one-byte heap class in the
/// admitted map's existing seven bytes of tail padding on x86-64. The VMA
/// ceiling is 2^20 entries. Larger generic maps can still remove any key.
#[derive(Clone, Copy)]
struct RemovalGap {
    start: [u8; 3],
    end: [u8; 3],
}

impl RemovalGap {
    const EMPTY: Self = Self {
        start: [0; 3],
        end: [0; 3],
    };

    fn pack(range: core::ops::Range<usize>) -> Option<Self> {
        if range.start > range.end || range.end > 0xff_ffff {
            return None;
        }
        let encode = |index: usize| {
            let [a, b, c, ..] = index.to_le_bytes();
            [a, b, c]
        };
        Some(Self {
            start: encode(range.start),
            end: encode(range.end),
        })
    }

    fn range(self) -> core::ops::Range<usize> {
        let decode = |[a, b, c]: [u8; 3]| u32::from_le_bytes([a, b, c, 0]) as usize;
        decode(self.start)..decode(self.end)
    }
}

/// A copy-only admitted map that can defer a run of adjacent removals across
/// lock releases. Each removal is visible immediately. Only the physical
/// compaction is delayed, so an aborted batch never needs to restore keys.
///
/// The private backing remains sorted, including the retired slots. Readers
/// skip the gap by index. Structural writers compact it first, so a concurrent
/// insert into a vacated slot can never be erased by a later batch flush.
/// Neither keys nor values can own resources requiring a delayed destructor.
pub struct BatchedRemovalMap<K: Ord + Copy, V: Copy> {
    inner: AdmittedMap<K, V, RemovalGap>,
}

impl<K: Ord + Copy + fmt::Debug, V: Copy + fmt::Debug> fmt::Debug for BatchedRemovalMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: Ord + Copy, V: Copy> From<AdmittedMap<K, V>> for BatchedRemovalMap<K, V> {
    fn from(inner: AdmittedMap<K, V>) -> Self {
        Self {
            inner: AdmittedMap {
                map: inner.map,
                charge: inner.charge,
                class: inner.class,
                metadata: RemovalGap::EMPTY,
            },
        }
    }
}

impl<K: Ord + Copy, V: Copy> BatchedRemovalMap<K, V> {
    pub const fn new(class: HeapClass) -> Self {
        Self {
            inner: AdmittedMap::new_with_metadata(class, RemovalGap::EMPTY),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len() - self.inner.metadata.range().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    pub fn charge_owner_key(&self) -> usize {
        self.inner.charge_owner_key()
    }

    fn retired(&self, key: &K) -> bool {
        let entries = self.inner.map.as_slice();
        let gap = self.inner.metadata.range();
        !gap.is_empty() && entries[gap.start].0 <= *key && *key <= entries[gap.end - 1].0
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        if self.retired(key) {
            return None;
        }
        self.inner.get(key)
    }

    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.retired(key) {
            return None;
        }
        self.inner.get_mut(key)
    }

    pub fn range<R: RangeBounds<K>>(&self, range: R) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        let (lo, hi) = self.inner.map.bounds_to_indices(&range);
        let entries = self.inner.map.as_slice();
        let gap = self.inner.metadata.range();
        entries[lo..gap.start.clamp(lo, hi)]
            .iter()
            .chain(&entries[gap.end.clamp(lo, hi)..hi])
            .map(|(k, v)| (k, v))
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.range(..)
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> {
        self.iter().map(|(_, v)| v)
    }

    pub fn range_mut<R: RangeBounds<K>>(
        &mut self,
        range: R,
    ) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.finish_removals();
        self.inner.range_mut(range)
    }

    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (&K, &mut V)> {
        self.range_mut(..)
    }

    /// Commit one removal. Extending the same run takes O(1) and moves no
    /// entries. A different run closes the previous gap before starting one.
    pub fn remove_in_batch(&mut self, key: &K) -> Option<V> {
        let mut gap = self.inner.metadata.range();
        if self.inner.map.as_slice().get(gap.end).map(|e| &e.0) != Some(key) {
            self.finish_removals();
            let index = self.inner.map.find(key).ok()?;
            gap = index..index;
        }
        let value = self.inner.map.as_slice()[gap.end].1;
        gap.end += 1;
        let Some(packed) = RemovalGap::pack(gap) else {
            // Flush the previous run and remove this key normally. Never
            // truncate an index or constrain the map's admitted capacity.
            return self.remove(key);
        };
        self.inner.metadata = packed;
        if self.is_empty() {
            self.clear();
        }
        Some(value)
    }

    /// Move the live suffix once, returning the number of entries shifted.
    /// Safe after partial success, intervening writers, or an earlier flush.
    pub fn finish_removals(&mut self) -> usize {
        let gap = self.inner.metadata.range();
        if gap.is_empty() {
            return 0;
        }
        self.inner.metadata = RemovalGap::EMPTY;
        self.inner.map.compact_gap(gap)
    }

    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        self.finish_removals();
        self.inner.try_reserve(additional)
    }

    pub fn try_insert(&mut self, key: K, value: V) -> Result<Option<V>, AdmittedAllocError> {
        self.finish_removals();
        self.inner.try_insert(key, value)
    }

    pub fn insert_unique_reserved(&mut self, key: K, value: V) -> Result<(), (K, V)> {
        self.finish_removals();
        self.inner.insert_unique_reserved(key, value)
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.finish_removals();
        self.inner.remove(key)
    }

    pub fn remove_retaining_capacity(&mut self, key: &K) -> Option<V> {
        self.finish_removals();
        self.inner.remove_retaining_capacity(key)
    }

    pub fn clear(&mut self) {
        self.inner.metadata = RemovalGap::EMPTY;
        self.inner.clear();
    }

    pub fn clear_retaining_capacity(&mut self) {
        self.inner.metadata = RemovalGap::EMPTY;
        self.inner.clear_retaining_capacity();
    }
}

pub struct PreparedAdmittedSetCapacity<K: Ord> {
    prepared: PreparedAdmittedMapCapacity<K, ()>,
}

/// Detached obsolete set backing and its committed whole-heap charge.
///
/// Cgroup and other lock-owning users keep this owner alive until after their
/// protected lock is released, so replacing or reclaiming a set never invokes
/// the global allocator from inside the critical section.
#[must_use = "retired admitted set backing must be dropped or restored"]
pub struct RetiredAdmittedSetCapacity<K: Ord> {
    retired: RetiredAdmittedMapCapacity<K, ()>,
}

impl<K: Ord> PreparedAdmittedSetCapacity<K> {
    /// Prepare exact detached set capacity without borrowing a live set.
    pub fn try_new(class: HeapClass, target: usize) -> Result<Self, AdmittedAllocError> {
        PreparedAdmittedMapCapacity::try_new(class, target).map(|prepared| Self { prepared })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.prepared.capacity()
    }

    #[inline]
    pub fn class(&self) -> HeapClass {
        self.prepared.class()
    }
}

/// An admitted sorted set implemented over [`AdmittedMap`].
pub struct AdmittedSet<K: Ord> {
    map: AdmittedMap<K, ()>,
}

impl<K: Ord> AdmittedSet<K> {
    pub const fn new(class: HeapClass) -> Self {
        Self {
            map: AdmittedMap::new(class),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    #[inline]
    pub fn charge_owner_key(&self) -> usize {
        self.map.charge_owner_key()
    }

    #[inline]
    pub fn clear_retaining_capacity(&mut self) {
        self.map.clear_retaining_capacity();
    }

    #[inline]
    pub fn contains<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.contains_key(key)
    }

    /// Return the key at a zero-based position in sorted order in O(1).
    #[inline]
    pub fn get_index(&self, index: usize) -> Option<&K> {
        self.map.get_index(index).map(|(key, ())| key)
    }

    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &K> {
        self.map.keys()
    }

    #[inline]
    pub fn range<R: RangeBounds<K>>(&self, range: R) -> impl DoubleEndedIterator<Item = &K> {
        self.map.range(range).map(|(k, ())| k)
    }

    pub fn prepare_capacity_for(
        &self,
        additional: usize,
    ) -> Result<Option<PreparedAdmittedSetCapacity<K>>, AdmittedAllocError> {
        self.map
            .prepare_capacity_for(additional)
            .map(|prepared| prepared.map(|prepared| PreparedAdmittedSetCapacity { prepared }))
    }

    pub fn install_prepared(
        &mut self,
        prepared: PreparedAdmittedSetCapacity<K>,
    ) -> Result<(), AdmittedAllocError> {
        let retired = self.install_prepared_deferred(prepared)?;
        drop(retired);
        Ok(())
    }

    /// Publish detached backing without freeing the obsolete allocation under
    /// the caller's lock.
    pub fn install_prepared_deferred(
        &mut self,
        prepared: PreparedAdmittedSetCapacity<K>,
    ) -> Result<RetiredAdmittedSetCapacity<K>, AdmittedAllocError> {
        self.map
            .install_prepared_deferred(prepared.prepared)
            .map(|retired| RetiredAdmittedSetCapacity { retired })
    }

    /// Restore retired backing for allocation-free transactional rollback.
    pub fn restore_retired_deferred(
        &mut self,
        retired: RetiredAdmittedSetCapacity<K>,
    ) -> Result<RetiredAdmittedSetCapacity<K>, RetiredAdmittedSetCapacity<K>> {
        match self.map.restore_retired_deferred(retired.retired) {
            Ok(current) => Ok(RetiredAdmittedSetCapacity { retired: current }),
            Err(original) => Err(RetiredAdmittedSetCapacity { retired: original }),
        }
    }

    pub fn ensure_capacity_for(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        self.map.ensure_capacity_for(additional)
    }

    pub fn insert_reserved(&mut self, key: K) -> Result<bool, K> {
        if self.map.contains_key(&key) {
            return Ok(false);
        }
        self.map
            .insert_unique_reserved(key, ())
            .map(|()| true)
            .map_err(|(key, ())| key)
    }

    pub fn try_insert(&mut self, key: K) -> Result<bool, AdmittedAllocError> {
        self.map.try_insert(key, ()).map(|old| old.is_none())
    }

    pub fn remove<Q>(&mut self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.remove(key).is_some()
    }

    /// Remove while retaining the admitted slot for allocation-free rollback.
    #[inline]
    pub fn remove_retaining_capacity<Q>(&mut self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.map.remove_retaining_capacity(key).is_some()
    }

    /// Release retained backing iff the set is empty.
    #[inline]
    pub fn reclaim_empty_capacity(&mut self) {
        drop(self.take_empty_capacity());
    }

    /// Detach empty backing without allocation, deallocation, or admission
    /// release. The returned owner must be destroyed after protected locks.
    #[inline]
    pub fn take_empty_capacity(&mut self) -> Option<RetiredAdmittedSetCapacity<K>> {
        self.map
            .take_empty_capacity()
            .map(|retired| RetiredAdmittedSetCapacity { retired })
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

impl<K: Ord + fmt::Debug> fmt::Debug for AdmittedSet<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// A retained UTF-8 buffer with admitted allocator capacity.
pub struct AdmittedString {
    value: String,
    charge: Option<HeapCharge>,
    class: HeapClass,
}

impl AdmittedString {
    pub const fn new(class: HeapClass) -> Self {
        Self {
            value: String::new(),
            charge: None,
            class,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.value.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.value.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.value.capacity()
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        self.value.as_str()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.value.as_bytes()
    }

    fn replace_capacity(&mut self, target: usize) -> Result<(), AdmittedAllocError> {
        if target < self.value.len() {
            return Err(AdmittedAllocError::CapacityInvariant);
        }
        let mut reservation = reserve_vec::<u8>(self.class, target)?;
        let mut replacement = String::new();
        replacement
            .try_reserve_exact(target)
            .map_err(|_| AdmittedAllocError::AllocationFailed)?;
        reservation.resize(vec_charge_bytes::<u8>(replacement.capacity())?)?;
        let replacement_charge = reservation.commit()?;
        replacement.push_str(self.value.as_str());
        let old_value = core::mem::replace(&mut self.value, replacement);
        drop(old_value);
        let old_charge = self.charge.take();
        self.charge = Some(replacement_charge);
        drop(old_charge);
        Ok(())
    }

    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AdmittedAllocError> {
        let required =
            self.value
                .len()
                .checked_add(additional)
                .ok_or(AdmittedAllocError::Admission(
                    HeapAdmissionError::ArithmeticOverflow,
                ))?;
        if required <= self.value.capacity() {
            return Ok(());
        }
        let preferred = growth_target(self.value.capacity(), required)?;
        match self.replace_capacity(preferred) {
            Ok(()) => Ok(()),
            Err(_) if preferred != required => self.replace_capacity(required),
            Err(error) => Err(error),
        }
    }

    pub fn try_push_str(&mut self, value: &str) -> Result<(), AdmittedAllocError> {
        self.try_reserve(value.len())?;
        self.value.push_str(value);
        Ok(())
    }

    pub fn try_push(&mut self, value: char) -> Result<(), AdmittedAllocError> {
        self.try_reserve(value.len_utf8())?;
        self.value.push(value);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.value.clear();
        if self.value.capacity() != 0 {
            let old_value = core::mem::take(&mut self.value);
            drop(old_value);
            let old_charge = self.charge.take();
            drop(old_charge);
        }
    }

    /// Shorten without changing allocator capacity or admission.
    pub fn truncate(&mut self, new_len: usize) {
        self.value.truncate(new_len);
    }

    /// Copy a retained name using the principal of the receiving object.
    pub fn try_from_str_for(owner: &HeapCharge, value: &str) -> Result<Self, AdmittedAllocError> {
        let mut reservation = owner.try_reserve_more(vec_charge_bytes::<u8>(value.len())?)?;
        let mut copy = String::new();
        copy.try_reserve_exact(value.len())
            .map_err(|_| AdmittedAllocError::AllocationFailed)?;
        reservation.resize(vec_charge_bytes::<u8>(copy.capacity())?)?;
        copy.push_str(value);
        Ok(Self {
            value: copy,
            charge: Some(reservation.commit()?),
            class: owner.class(),
        })
    }

    pub fn try_from_str(class: HeapClass, value: &str) -> Result<Self, AdmittedAllocError> {
        let mut out = Self::new(class);
        out.try_push_str(value)?;
        Ok(out)
    }
}

impl fmt::Write for AdmittedString {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        self.try_push_str(value).map_err(|_| fmt::Error)
    }

    fn write_char(&mut self, value: char) -> fmt::Result {
        self.try_push(value).map_err(|_| fmt::Error)
    }
}

impl Deref for AdmittedString {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.value.as_str()
    }
}

impl fmt::Display for AdmittedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.value.as_str())
    }
}

impl fmt::Debug for AdmittedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdmittedString")
            .field("value", &self.value)
            .field("capacity", &self.value.capacity())
            .field("class", &self.class)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admitted_set_index_follows_live_key_order() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let mut set = AdmittedSet::new(HeapClass::Cgroup);
        assert_eq!(set.get_index(0), None);
        for id in 1..=4095u64 {
            assert_eq!(set.try_insert(id), Ok(true));
        }
        for (index, key) in set.iter().enumerate() {
            assert_eq!(set.get_index(index), Some(key));
        }
        assert_eq!(set.get_index(set.len()), None);
        assert_eq!(set.get_index(usize::MAX), None);
        assert!(set.remove(&2));
        assert_eq!(set.get_index(1), Some(&3));
        assert_eq!(set.try_insert(2), Ok(true));
        assert_eq!(set.get_index(1), Some(&2));
    }

    #[test]
    fn unowned_growth_charges_class_through_exact_fallback_and_final_drop() {
        use crate::heap_admission::{
            class_snapshot, set_current_owner, HeapOwner, TEST_LEDGER_LOCK,
        };

        let _guard = TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let owner = HeapOwner::try_new_for_uid(916_001).unwrap();
        struct ResetOwner;
        impl Drop for ResetOwner {
            fn drop(&mut self) {
                set_current_owner(None);
            }
        }
        set_current_owner(Some(owner.clone()));
        let _reset = ResetOwner;
        let class = HeapClass::NetnsConfig;
        let before = class_snapshot(class);
        let exact = vec_charge_bytes::<u64>(1).unwrap();
        // Leave room for one entry only. The normal eight-entry reservation
        // must fail, and its fallback must retain the same owner policy.
        let fill = try_reserve_owned(
            class,
            before.capacity_bytes - before.committed_bytes - before.reserved_bytes - exact,
            None,
        )
        .unwrap();
        let mut values = AdmittedVec::<u64>::new(class);
        values.try_reserve_unowned(1).unwrap();
        values.push_reserved(42).unwrap();
        assert_eq!(values.capacity(), 1);
        assert_eq!(
            class_snapshot(class).committed_bytes,
            before.committed_bytes + exact
        );
        assert!(values.try_reserve_unowned(1).is_err());
        assert_eq!(values.as_slice(), &[42]);
        drop(fill);

        let mut queue = AdmittedDeque::new(class);
        let mut map = AdmittedMap::new(class);
        for i in 0..17u64 {
            queue.try_reserve_unowned(1).unwrap();
            queue.push_back_reserved(i).unwrap();
            assert_eq!(map.try_insert_unowned(i, i).unwrap(), None);
        }
        assert_eq!(map.try_insert_unowned(1, 7).unwrap(), Some(1));
        values.try_reserve_exact_unowned(3).unwrap();
        let bytes = vec_charge_bytes::<u64>(values.capacity()).unwrap()
            + vec_charge_bytes::<u64>(queue.capacity()).unwrap()
            + vec_charge_bytes::<(u64, u64)>(map.capacity()).unwrap();
        assert_eq!(
            class_snapshot(class).committed_bytes,
            before.committed_bytes + bytes
        );
        assert_eq!(owner.snapshot().used_bytes, 0);
        assert_eq!(owner.uid_snapshot().unwrap().used_bytes, 0);
        drop((values, queue, map));
        assert_eq!(class_snapshot(class), before);

        // Ordinary admission still bills the active owner and UID.
        let charge = try_reserve(class, exact).unwrap();
        assert_eq!(owner.snapshot().used_bytes, exact);
        assert_eq!(owner.uid_snapshot().unwrap().used_bytes, exact);
        drop(charge);
        assert_eq!(class_snapshot(class), before);
    }

    #[test]
    fn admitted_containers_reclaim_empty_backing() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let before = crate::heap_admission::class_snapshot(HeapClass::Procfs);

        let mut values = AdmittedVec::new(HeapClass::Procfs);
        values.try_push(7usize).expect("admitted Vec push");
        assert!(values.capacity() >= 1);
        assert_eq!(values.pop(), Some(7));
        assert_eq!(values.capacity(), 0);

        let mut map = AdmittedMap::new(HeapClass::Procfs);
        assert_eq!(map.try_insert(3usize, 9usize), Ok(None));
        let retained_capacity = map.capacity();
        assert_eq!(map.remove_retaining_capacity(&3), Some(9));
        assert_eq!(map.capacity(), retained_capacity);
        map.reclaim_empty_capacity();
        assert_eq!(map.capacity(), 0);

        let mut queue = AdmittedDeque::new(HeapClass::Procfs);
        queue.try_push_back(1usize).expect("admitted deque push");
        queue.try_push_back(2usize).expect("admitted deque push");
        let retained_capacity = queue.capacity();
        let retained_charge = crate::heap_admission::class_snapshot(HeapClass::Procfs);
        assert_eq!(queue.pop_front_retaining_capacity(), Some(1));
        assert_eq!(queue.pop_front_retaining_capacity(), Some(2));
        assert_eq!(queue.capacity(), retained_capacity);
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::Procfs),
            retained_charge,
            "IRQ-style drain must retain both backing and its charge"
        );
        queue.reclaim_empty_capacity();
        assert_eq!(queue.capacity(), 0);

        let mut text = AdmittedString::new(HeapClass::Procfs);
        use core::fmt::Write;
        write!(&mut text, "{}:{}", 1, 2).expect("admitted format");
        assert_eq!(text.as_str(), "1:2");
        text.clear();
        assert_eq!(text.capacity(), 0);

        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::Procfs),
            before,
            "empty-container reclamation must return every committed byte"
        );
    }

    #[test]
    fn batched_removals_fit_the_admitted_map_and_preserve_full_indices() {
        assert_eq!(
            core::mem::size_of::<BatchedRemovalMap<usize, usize>>(),
            core::mem::size_of::<AdmittedMap<usize, usize>>()
        );
        for range in [
            0..0,
            0xffff..0x1_0000,
            0xf_ffff..0x10_0000,
            0x10_0000..0xff_ffff,
        ] {
            assert_eq!(RemovalGap::pack(range.clone()).unwrap().range(), range);
        }
        assert!(RemovalGap::pack(0xff_ffff..0x100_0000).is_none());
    }

    #[test]
    fn batched_removals_move_only_the_live_suffix_once() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let before = crate::heap_admission::class_snapshot(HeapClass::CoreProcess);
        for (prefix, count, suffix) in [(0, 1, 0), (3, 7, 0), (0, 32, 19), (5, 128, 37)] {
            let mut map = BatchedRemovalMap::new(HeapClass::CoreProcess);
            let n = prefix + count + suffix;
            map.try_reserve(n).unwrap();
            for i in 0..n {
                map.insert_unique_reserved(i * 2, i * 3).unwrap();
            }
            let capacity = map.capacity();
            let backing = map.inner.map.as_slice().as_ptr();
            let end = prefix + count;
            for i in prefix..end {
                assert_eq!(map.remove_in_batch(&(2 * i)), Some(3 * i));
                assert_eq!(map.len(), n - (i + 1 - prefix));
                assert!(map.get(&(2 * i)).is_none());
                assert!(map.get_mut(&(2 * prefix)).is_none());
                assert_eq!(map.range(2 * prefix..=2 * i).count(), 0);
                if !map.is_empty() {
                    // The whole physical suffix stays in its original slots
                    // until the last logical removal has committed.
                    assert_eq!(map.inner.len(), n);
                    assert_eq!(map.inner.map.as_slice().as_ptr(), backing);
                    assert_eq!(map.inner.metadata.range(), prefix..i + 1);
                }
            }
            for i in end..n {
                assert_eq!(map.inner.map.as_slice()[i], (2 * i, 3 * i));
            }
            assert_eq!(map.finish_removals(), suffix);
            assert_eq!(map.finish_removals(), 0);
            assert_eq!(map.len(), prefix + suffix);
            if map.is_empty() {
                assert_eq!(map.capacity(), 0);
            } else {
                assert_eq!(map.capacity(), capacity);
                assert_eq!(map.inner.map.as_slice().as_ptr(), backing);
                for (slot, i) in (0..prefix).chain(end..n).enumerate() {
                    assert_eq!(map.inner.map.as_slice()[slot], (2 * i, 3 * i));
                }
            }
        }
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::CoreProcess),
            before
        );
    }

    #[test]
    fn batched_removals_hide_only_committed_keys_across_intervening_writes() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let mut map = BatchedRemovalMap::new(HeapClass::CoreProcess);
        for i in 1..=7 {
            map.try_insert(i, i * 10).unwrap();
        }
        assert_eq!(map.remove_in_batch(&2), Some(20));
        assert_eq!(map.remove_in_batch(&3), Some(30));
        assert_eq!(map.range(..=3).next_back(), Some((&1, &10)));
        assert_eq!(map.range(2..).next(), Some((&4, &40)));
        assert_eq!(map.range(1..=5).count(), 3);
        assert_eq!(
            map.values().rev().copied().collect::<Vec<_>>(),
            [70, 60, 50, 40, 10]
        );
        *map.get_mut(&4).unwrap() = 41;
        assert_eq!(map.try_insert(2, 21), Ok(None));
        assert_eq!(map.remove_in_batch(&4), Some(41));
        assert_eq!(map.remove_in_batch(&6), Some(60));
        assert_eq!(map.remove_in_batch(&6), None);
        assert_eq!(map.finish_removals(), 0);
        assert_eq!(map.values().copied().collect::<Vec<_>>(), [10, 21, 50, 70]);

        // A reserved removal can still be rolled back without allocation.
        assert_eq!(map.remove_in_batch(&5), Some(50));
        let capacity = map.capacity();
        assert_eq!(map.remove_retaining_capacity(&7), Some(70));
        map.insert_unique_reserved(7, 70).unwrap();
        assert_eq!(map.capacity(), capacity);
        assert_eq!(map.finish_removals(), 0);
        assert_eq!(map.values().copied().collect::<Vec<_>>(), [10, 21, 70]);
    }

    #[test]
    fn admitted_deque_preparation_is_detached_and_fifo_preserving() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let before = crate::heap_admission::class_snapshot(HeapClass::BlockingIo);

        let mut queue = AdmittedDeque::new(HeapClass::BlockingIo);
        queue.try_push_back(10usize).expect("first queue element");
        queue.try_push_back(20usize).expect("second queue element");
        let live = crate::heap_admission::class_snapshot(HeapClass::BlockingIo);

        let prepared = queue
            .prepare_exact_capacity(queue.capacity() + 8)
            .expect("detached queue preparation")
            .expect("larger capacity requires preparation");
        let with_reservation = crate::heap_admission::class_snapshot(HeapClass::BlockingIo);
        assert_eq!(with_reservation.committed_bytes, live.committed_bytes);
        assert!(with_reservation.reserved_bytes > live.reserved_bytes);
        assert_eq!(
            queue.iter().copied().collect::<alloc::vec::Vec<_>>(),
            [10, 20]
        );
        drop(prepared);
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::BlockingIo),
            live,
            "abandoned preparation must roll its reservation back"
        );

        let prepared = queue
            .prepare_exact_capacity(queue.capacity() + 8)
            .expect("detached queue preparation")
            .expect("larger capacity requires preparation");
        queue
            .install_prepared(prepared)
            .expect("allocation-free queue installation");
        assert_eq!(queue.pop_front_retaining_capacity(), Some(10));
        assert_eq!(queue.pop_front_retaining_capacity(), Some(20));
        queue.reclaim_empty_capacity();
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::BlockingIo),
            before,
            "installed queue backing must be released exactly after deallocation"
        );
    }

    #[test]
    fn admitted_deque_deferred_retirement_keeps_charge_until_safe_drop() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let before = crate::heap_admission::class_snapshot(HeapClass::Scheduler);

        // A retained queue and event name must charge the receiving owner
        // even when grown by a producer with no current heap owner.
        let owner = crate::heap_admission::HeapOwner::try_new().unwrap();
        let anchor = crate::heap_admission::try_reserve_owned(
            HeapClass::CoreProcess,
            64,
            Some(owner.clone()),
        )
        .unwrap()
        .commit()
        .unwrap();
        let mut owned = AdmittedDeque::<usize>::new(HeapClass::CoreProcess);
        owned.try_reserve_for(2, &anchor).unwrap();
        assert_eq!(owned.charge_owner_key(), anchor.owner_key());
        let initial = owner.snapshot().used_bytes;
        let name = AdmittedString::try_from_str_for(&anchor, "created.txt").unwrap();
        assert!(owner.snapshot().used_bytes > initial);
        drop(name);
        assert_eq!(owner.snapshot().used_bytes, initial);
        owned
            .try_reserve_for(owned.capacity() + 1, &anchor)
            .unwrap();
        assert!(owner.snapshot().used_bytes > initial);
        assert!(owned.try_reserve_for(usize::MAX, &anchor).is_err());
        assert_eq!(owned.charge_owner_key(), anchor.owner_key());
        drop((owned, anchor));
        assert!(owner.is_empty());

        let mut queue = AdmittedDeque::new(HeapClass::Scheduler);
        queue.try_push_back(7usize).expect("initial queue backing");
        let old_live = crate::heap_admission::class_snapshot(HeapClass::Scheduler);
        let prepared = queue
            .prepare_exact_capacity(queue.capacity() + 8)
            .expect("detached replacement preparation")
            .expect("larger capacity requires replacement");

        let retired = queue
            .install_prepared_deferred(prepared)
            .expect("deferred replacement installation");
        let both_live = crate::heap_admission::class_snapshot(HeapClass::Scheduler);
        assert!(both_live.committed_bytes > old_live.committed_bytes);
        assert_eq!(queue.front(), Some(&7));

        drop(retired);
        let replacement_only = crate::heap_admission::class_snapshot(HeapClass::Scheduler);
        assert!(replacement_only.committed_bytes < both_live.committed_bytes);
        assert_eq!(replacement_only.reserved_bytes, old_live.reserved_bytes);

        assert_eq!(queue.pop_front_retaining_capacity(), Some(7));
        let retired_empty = queue
            .take_empty_capacity()
            .expect("empty backing must detach without freeing");
        assert_eq!(queue.capacity(), 0);
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::Scheduler),
            replacement_only,
            "detaching under a lock must not release admission early"
        );
        drop(retired_empty);
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::Scheduler),
            before,
            "safe-context retirement must return the exact lifetime charge"
        );
    }

    #[test]
    fn map_constructor_error_returns_ordered_cleanup_owner() {
        let _guard = crate::heap_admission::TEST_LEDGER_LOCK.lock();
        crate::heap_admission::publish();
        let before = crate::heap_admission::class_snapshot(HeapClass::Procfs);

        let mut entries = alloc::vec::Vec::new();
        entries.try_reserve_exact(2).expect("constructor input");
        entries.push((2usize, 20usize));
        entries.push((1usize, 10usize));
        let bytes = crate::heap_admission::vec_charge_bytes::<(usize, usize)>(entries.capacity())
            .expect("constructor charge");
        let reservation = crate::heap_admission::try_reserve(HeapClass::Procfs, bytes)
            .expect("constructor reservation");

        let error = match AdmittedMap::from_sorted_vec_with_reservation(entries, reservation) {
            Ok(_) => panic!("unsorted constructor input unexpectedly succeeded"),
            Err(error) => error,
        };
        assert_eq!(error.error(), AdmittedAllocError::CapacityInvariant);
        let (entries, reservation, _) = error.into_parts();
        assert!(reservation.is_some());
        // Preserve the backing-before-charge contract required by the error
        // owner: destroy the Vec first, then release its reservation.
        drop(entries);
        drop(reservation);
        assert_eq!(
            crate::heap_admission::class_snapshot(HeapClass::Procfs),
            before,
            "constructor error owner must restore admission exactly"
        );
    }
}
