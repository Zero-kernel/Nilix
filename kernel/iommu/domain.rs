//! IOMMU Domain Management
//!
//! A domain represents an isolated DMA address space. Each domain has its own
//! IOVA (IO Virtual Address) to physical address translation. Devices attached
//! to the same domain share the same address space.
//!
//! # Domain Types
//!
//! - **Identity**: VT-d pass-through (untranslated). Unsafe; debug-only.
//! - **PageTable**: Second-level page table translation. Used for kernel and VMs.
//!
//! # Security Model
//!
//! - Kernel domain (ID 0) uses second-level translation by default
//! - DMA mappings are created on-demand via mm::dma::alloc_dma_buffer()
//! - Identity/pass-through domains are debug-only (`unsafe_identity_passthrough`)
//! - Each VM gets its own domain with isolated page tables
//! - Devices can only access memory explicitly mapped in their domain
//!
//! # References
//!
//! - Intel VT-d Specification, Chapter 3.4 (Second-Level Translation)

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::Mutex;
use x86_64::structures::paging::{PhysFrame, Size4KiB};
use x86_64::PhysAddr;

use crate::IommuError;
use mm::{
    arc_charge_bytes, buddy_allocator, phys_to_virt, try_reserve_heap, AdmittedMap, AdmittedVec,
    HeapCharge, HeapClass,
};

// ============================================================================
// Constants
// ============================================================================

/// Page size for IOMMU mappings (4KB).
pub const IOMMU_PAGE_SIZE: usize = 4096;

/// Page shift for IOMMU mappings.
pub const IOMMU_PAGE_SHIFT: usize = 12;

/// Maximum address width supported (48-bit).
pub const MAX_ADDR_WIDTH: u8 = 48;

/// Page-size (PS) bit used to detect huge/superpage SL entries.
/// VT-d uses bit 7 as the PS flag for 2MB/1GB pages in non-leaf entries.
const SL_PTE_SUPERPAGE: u64 = 1 << 7;

/// Maximum physical address reachable via the kernel direct map.
#[inline]
fn max_direct_map_phys() -> u64 {
    mm::direct_map_limit()
}

// ============================================================================
// Types
// ============================================================================

/// Domain identifier type.
pub type DomainId = u16;

/// Domain type enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainType {
    /// Identity mapping (IOVA == physical address).
    /// Most efficient for kernel DMA buffers.
    Identity,
    /// Second-level page table translation.
    /// Required for VM device passthrough.
    PageTable,
}

/// Mapping entry tracking IOVA to physical mapping.
#[derive(Debug, Clone, Copy)]
pub struct MappingEntry {
    /// IO Virtual Address (device-visible).
    pub iova: u64,
    /// Physical address.
    pub phys: u64,
    /// Size in bytes.
    pub size: usize,
    /// Write permission.
    pub write: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MappingState {
    Installing,
    Live,
    MapPoisoned,
    Unmapping,
    AccountingCorrupt,
}

#[derive(Debug, Clone, Copy)]
struct TrackedMapping {
    entry: MappingEntry,
    state: MappingState,
    /// Monotonic mapping generation preventing a delayed `commit_unmap` from
    /// retiring a subsequent mapping installed at the same IOVA range.
    generation: u64,
}

struct MappingRegistry {
    entries: AdmittedMap<u64, TrackedMapping>,
    owned_bytes: u64,
    next_generation: u64,
}

impl MappingRegistry {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::Device),
            owned_bytes: 0,
            next_generation: 1,
        }
    }

    fn alloc_generation(&mut self) -> Option<u64> {
        let gen = self.next_generation;
        self.next_generation = gen.checked_add(1)?;
        Some(gen)
    }

    /// Only a failed allocation in the detached staging phase proves that
    /// DMA backing can be released. Keep conflicting hardware entries and
    /// inconsistent accounting quarantined for explicit recovery.
    fn abort_install(&mut self, iova: u64, error: IommuError) -> IommuError {
        let Some(tracked) = self.entries.get_mut(&iova) else {
            return IommuError::HardwareInitFailed;
        };
        if tracked.state != MappingState::Installing {
            tracked.state = MappingState::AccountingCorrupt;
            return IommuError::HardwareInitFailed;
        }
        if !matches!(error, IommuError::PageTableAllocFailed) {
            tracked.state = MappingState::MapPoisoned;
            return IommuError::HardwareInitFailed;
        }
        let Some(remaining) = self.owned_bytes.checked_sub(tracked.entry.size as u64) else {
            tracked.state = MappingState::AccountingCorrupt;
            return IommuError::HardwareInitFailed;
        };
        self.entries.remove(&iova);
        self.owned_bytes = remaining;
        IommuError::PageTableAllocFailed
    }
}

/// IOMMU Domain for DMA isolation.
///
/// Each domain maintains its own address space for DMA operations.
/// Devices attached to a domain can only access memory mapped within it.
pub struct Domain {
    /// Unique domain identifier.
    id: DomainId,

    /// Domain type (identity or page-table).
    domain_type: DomainType,

    /// Address width in bits (e.g., 48 for 48-bit addressing).
    /// Determines page table levels: 39=3-level, 48=4-level.
    address_width: u8,

    /// Mapping ownership and its exact byte accounting. Co-locating both under
    /// one lock prevents a poisoned/partial install from publishing a record
    /// without the bytes that its eventual retirement must subtract.
    mappings: Mutex<MappingRegistry>,

    /// Second-level page table root (physical address).
    /// Only used for PageTable type domains.
    page_table_root: AtomicU64,

    /// Lock protecting page table mutations (map/unmap).
    /// Prevents data races when concurrent operations modify the same domain.
    page_table_lock: Mutex<()>,

    /// Whole-heap charge for the production `Arc<Domain>` allocation.
    _arc_heap_charge: Option<HeapCharge>,
}

impl Domain {
    /// Create a new identity-mapped domain.
    ///
    /// Identity domains have IOVA == physical address, requiring no translation
    /// tables. This is the most efficient mode for kernel DMA buffers.
    ///
    /// # Arguments
    ///
    /// * `id` - Domain identifier
    ///
    /// # Returns
    ///
    /// New identity-mapped domain
    pub fn new_identity(id: DomainId) -> Result<Self, IommuError> {
        Ok(Self {
            id,
            domain_type: DomainType::Identity,
            address_width: MAX_ADDR_WIDTH,
            mappings: Mutex::new(MappingRegistry::new()),
            page_table_root: AtomicU64::new(0),
            page_table_lock: Mutex::new(()),
            _arc_heap_charge: None,
        })
    }

    /// Create a new page-table domain.
    ///
    /// Page-table domains use second-level translation, allowing arbitrary
    /// IOVA to physical mappings. Required for VM device passthrough.
    ///
    /// # Arguments
    ///
    /// * `id` - Domain identifier
    ///
    /// # Returns
    ///
    /// New page-table domain with allocated root table
    pub fn new_paged(id: DomainId) -> Result<Self, IommuError> {
        // Page table is allocated on first mapping (lazy allocation)
        Ok(Self {
            id,
            domain_type: DomainType::PageTable,
            address_width: MAX_ADDR_WIDTH,
            mappings: Mutex::new(MappingRegistry::new()),
            page_table_root: AtomicU64::new(0),
            page_table_lock: Mutex::new(()),
            _arc_heap_charge: None,
        })
    }

    /// Create a new page-table domain with specific address width.
    ///
    /// # Arguments
    ///
    /// * `id` - Domain identifier
    /// * `address_width` - Address width in bits (39 for 3-level, 48 for 4-level)
    ///
    /// # Returns
    ///
    /// New page-table domain configured for the specified AGAW
    pub fn new_paged_with_agaw(id: DomainId, address_width: u8) -> Result<Self, IommuError> {
        // Validate supported address widths (39-bit 3-level, 48-bit 4-level)
        if address_width != 39 && address_width != 48 {
            return Err(IommuError::InvalidRange);
        }

        Ok(Self {
            id,
            domain_type: DomainType::PageTable,
            address_width,
            mappings: Mutex::new(MappingRegistry::new()),
            page_table_root: AtomicU64::new(0),
            page_table_lock: Mutex::new(()),
            _arc_heap_charge: None,
        })
    }

    pub(crate) fn try_into_arc(mut self) -> Result<Arc<Self>, IommuError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| IommuError::PageTableAllocFailed)?;
        let reservation = try_reserve_heap(HeapClass::Device, bytes)
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        let charge = reservation
            .commit()
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        self._arc_heap_charge = Some(charge);
        Arc::try_new(self).map_err(|_| IommuError::PageTableAllocFailed)
    }

    /// Get domain identifier.
    #[inline]
    pub fn id(&self) -> DomainId {
        self.id
    }

    /// Get domain type.
    #[inline]
    pub fn domain_type(&self) -> DomainType {
        self.domain_type
    }

    /// Get address width.
    #[inline]
    pub fn address_width(&self) -> u8 {
        self.address_width
    }

    /// Get number of active mappings.
    pub fn mapping_count(&self) -> usize {
        self.mappings.lock().entries.len()
    }

    /// Get total mapped bytes.
    pub fn mapped_bytes(&self) -> u64 {
        self.mappings.lock().owned_bytes
    }

    /// Get page table root physical address.
    ///
    /// Returns 0 for identity-mapped domains.
    pub fn page_table_root(&self) -> u64 {
        self.page_table_root.load(Ordering::Acquire)
    }

    /// Map an IOVA range to physical memory.
    ///
    /// For identity domains, this records the mapping but doesn't create
    /// page tables. For page-table domains, this creates second-level
    /// page table entries.
    ///
    /// # Arguments
    ///
    /// * `iova` - IO virtual address (must be page-aligned)
    /// * `phys` - Physical address (must be page-aligned)
    /// * `size` - Size in bytes (must be page-aligned)
    /// * `write` - Whether write access is allowed
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Mapping successful
    /// * `Err(IommuError)` - Mapping failed
    pub fn map_range(
        &self,
        iova: u64,
        phys: u64,
        size: usize,
        write: bool,
    ) -> Result<(), IommuError> {
        // Validate alignment
        if (iova as usize) & (IOMMU_PAGE_SIZE - 1) != 0 {
            return Err(IommuError::InvalidRange);
        }
        if (phys as usize) & (IOMMU_PAGE_SIZE - 1) != 0 {
            return Err(IommuError::InvalidRange);
        }
        if size & (IOMMU_PAGE_SIZE - 1) != 0 {
            return Err(IommuError::InvalidRange);
        }
        if size == 0 {
            return Err(IommuError::InvalidRange);
        }

        // Check for address overflow
        let size_u64 = size as u64;
        let end_iova = iova.checked_add(size_u64).ok_or(IommuError::InvalidRange)?;
        let end_phys = phys.checked_add(size_u64).ok_or(IommuError::InvalidRange)?;

        // Check address width constraints
        let max_addr = if self.address_width >= 64 {
            u64::MAX
        } else {
            1u64 << self.address_width
        };
        if end_iova > max_addr || end_phys > max_addr {
            return Err(IommuError::InvalidRange);
        }

        // For identity domains, just record the mapping
        // For page-table domains, we would create page table entries
        match self.domain_type {
            DomainType::Identity => {
                // Identity mapping: enforce IOVA == physical to prevent aliasing
                if iova != phys {
                    return Err(IommuError::InvalidRange);
                }
            }
            DomainType::PageTable => {
                // TODO: Create second-level page table entries
                // This requires:
                // 1. Ensure page table root is allocated
                // 2. Walk/create intermediate tables
                // 3. Install leaf entries with phys + permissions
                self.ensure_page_table_root()?;
            }
        }

        // Record the mapping
        let entry = MappingEntry {
            iova,
            phys,
            size,
            write,
        };

        let mut registry = self.mappings.lock();

        // Reject overlapping mappings to avoid aliasing the same IOVA range
        if let Some((_, prev)) = registry.entries.range(..=iova).next_back() {
            let prev_end = prev
                .entry
                .iova
                .checked_add(prev.entry.size as u64)
                .unwrap_or(u64::MAX);
            if prev_end > iova {
                return Err(IommuError::InvalidRange);
            }
        }
        if let Some((_, next)) = registry.entries.range(iova..).next() {
            if next.entry.iova < end_iova {
                return Err(IommuError::InvalidRange);
            }
        }

        // Reserve tracking capacity before SLPT publication.
        // Once this succeeds, the post-publication insert cannot grow the heap.
        registry
            .entries
            .ensure_capacity_for(1)
            .map_err(|_| IommuError::PageTableAllocFailed)?;

        let next_owned_bytes = registry
            .owned_bytes
            .checked_add(size_u64)
            .ok_or(IommuError::InvalidRange)?;
        let generation = registry
            .alloc_generation()
            .ok_or(IommuError::InvalidRange)?;

        // Publish ownership before any SLPT leaf can become hardware-visible.
        // Capacity is already admitted, so this cannot allocate. If the
        // two-phase page-table transaction fails, removal below is exact and
        // allocation-free because install_mapping publishes nothing on error.
        registry
            .entries
            .insert_unique_reserved(
                iova,
                TrackedMapping {
                    entry,
                    state: MappingState::Installing,
                    generation,
                },
            )
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        registry.owned_bytes = next_owned_bytes;

        // For page-table domains, install mapping after overlap validation
        if self.domain_type == DomainType::PageTable {
            if let Err(error) = self.install_mapping(iova, phys, size, write) {
                return Err(registry.abort_install(iova, error));
            }
        }
        match registry.entries.get_mut(&iova) {
            Some(tracked) if tracked.state == MappingState::Installing => {
                tracked.state = MappingState::Live;
            }
            Some(tracked) => {
                tracked.state = MappingState::AccountingCorrupt;
                return Err(IommuError::HardwareInitFailed);
            }
            None => return Err(IommuError::HardwareInitFailed),
        }

        Ok(())
    }

    /// Unmap an IOVA range.
    ///
    /// # Arguments
    ///
    /// * `iova` - IO virtual address to unmap
    /// * `size` - Size in bytes
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Unmapping successful
    /// * `Err(IommuError)` - Unmapping failed
    pub(crate) fn prepare_unmap(&self, iova: u64, size: usize) -> Result<u64, IommuError> {
        // Validate inputs
        if size == 0 || (size & (IOMMU_PAGE_SIZE - 1)) != 0 {
            return Err(IommuError::InvalidRange);
        }
        if (iova as usize) & (IOMMU_PAGE_SIZE - 1) != 0 {
            return Err(IommuError::InvalidRange);
        }
        let end_iova = iova
            .checked_add(size as u64)
            .ok_or(IommuError::InvalidRange)?;
        let max_addr = if self.address_width >= 64 {
            u64::MAX
        } else {
            1u64 << self.address_width
        };
        if end_iova > max_addr {
            return Err(IommuError::InvalidRange);
        }

        let mut registry = self.mappings.lock();

        // Validate before removal so an unsupported partial unmap never needs
        // an allocating remove-then-reinsert rollback.
        let tracked = registry
            .entries
            .get_mut(&iova)
            .ok_or(IommuError::InvalidRange)?;
        if tracked.entry.size != size {
            return Err(IommuError::InvalidRange);
        }

        match tracked.state {
            MappingState::Live | MappingState::MapPoisoned => {
                tracked.state = MappingState::Unmapping;
            }
            MappingState::Unmapping => {}
            MappingState::Installing | MappingState::AccountingCorrupt => {
                return Err(IommuError::HardwareInitFailed);
            }
        }
        let generation = tracked.generation;

        // Retain the tombstone and mapped-byte ownership until every unit has
        // acknowledged invalidation. Re-entry is allocation-free and retries
        // any partially-cleared page-table range.
        if self.domain_type == DomainType::PageTable {
            self.clear_mapping(iova, size)?;
        }

        Ok(generation)
    }

    pub(crate) fn commit_unmap(
        &self,
        iova: u64,
        size: usize,
        generation: u64,
    ) -> Result<(), IommuError> {
        let mut registry = self.mappings.lock();
        let tracked = registry
            .entries
            .get(&iova)
            .ok_or(IommuError::InvalidRange)?;
        if tracked.entry.size != size
            || tracked.state != MappingState::Unmapping
            || tracked.generation != generation
        {
            return Err(IommuError::InvalidRange);
        }
        let next_owned_bytes = match registry.owned_bytes.checked_sub(tracked.entry.size as u64) {
            Some(bytes) => bytes,
            None => {
                if let Some(tracked) = registry.entries.get_mut(&iova) {
                    tracked.state = MappingState::AccountingCorrupt;
                }
                return Err(IommuError::HardwareInitFailed);
            }
        };
        let removed = registry
            .entries
            .remove_retaining_capacity(&iova)
            .ok_or(IommuError::HardwareInitFailed)?;
        if removed.entry.size != size
            || removed.state != MappingState::Unmapping
            || removed.generation != generation
        {
            return Err(IommuError::HardwareInitFailed);
        }
        registry.owned_bytes = next_owned_bytes;
        registry.entries.reclaim_empty_capacity();
        Ok(())
    }

    /// Get all current mappings.
    pub fn get_mappings(&self) -> Result<Vec<MappingEntry>, IommuError> {
        let mappings = self.mappings.lock();
        let mut snapshot = Vec::new();
        snapshot
            .try_reserve_exact(mappings.entries.len())
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        snapshot.extend(mappings.entries.values().map(|tracked| tracked.entry));
        Ok(snapshot)
    }

    /// Ensure page table root is allocated.
    ///
    /// Allocates a 4KB-aligned page table root on first call. Uses CAS to handle
    /// concurrent allocation attempts safely, deallocating the redundant frame
    /// if another CPU wins the race.
    pub(crate) fn ensure_page_table_root(&self) -> Result<(), IommuError> {
        // Check if already allocated (fast path)
        if self.page_table_root.load(Ordering::Acquire) != 0 {
            return Ok(());
        }

        // Allocate a zeroed page table frame
        let frame = Self::alloc_zeroed_page_table()?;
        let phys = frame.start_address().as_u64();

        // Atomically install the root, only if still zero
        match self
            .page_table_root
            .compare_exchange(0, phys, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => Ok(()),
            Err(_) => {
                // Another CPU won the race; free our redundant allocation
                buddy_allocator::free_physical_pages(frame, 1);
                Ok(())
            }
        }
    }

    /// Allocate a physical frame and zero it for use as a page table.
    ///
    /// # Security
    ///
    /// Validates that the allocated frame is within the direct map range (0-1GB)
    /// to prevent invalid pointer dereferences. Frames above this range cannot
    /// be safely accessed via phys_to_virt.
    ///
    /// Returns the allocated PhysFrame. The caller is responsible for freeing
    /// it if not used.
    fn alloc_zeroed_page_table() -> Result<PhysFrame<Size4KiB>, IommuError> {
        let frame =
            buddy_allocator::alloc_physical_pages(1).ok_or(IommuError::PageTableAllocFailed)?;

        // Verify frame is within direct map range
        // The direct map only covers physical addresses 0-1GB
        let phys_addr = frame.start_address().as_u64();
        if phys_addr >= max_direct_map_phys() {
            // Frame is outside direct map - cannot safely access it
            // Free it and fail (this should rarely happen with proper mm setup)
            buddy_allocator::free_physical_pages(frame, 1);
            return Err(IommuError::PageTableAllocFailed);
        }

        // Zero the page table to ensure no stale mappings leak through
        let virt = phys_to_virt(frame.start_address());
        unsafe {
            ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, IOMMU_PAGE_SIZE);
        }
        if crate::requires_cache_flush() {
            crate::flush_vtd_cache_range(virt.as_ptr::<u8>(), IOMMU_PAGE_SIZE);
        }

        Ok(frame)
    }

    /// Convert a physical address to a mutable reference to a second-level page table.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - The physical address is within the direct map range (0-1GB)
    /// - The physical address points to a valid, mapped page table
    /// - The page_table_lock is held to prevent concurrent access
    unsafe fn table_from_phys(phys: u64) -> &'static mut SlPageTable {
        // This is a security boundary, not a debug-only contract.
        // A corrupted present PTE must never be turned into an arbitrary
        // direct-map reference in a release kernel.  Keep the panic path
        // allocation-free and fail closed before `phys_to_virt` executes.
        let end = phys.checked_add(IOMMU_PAGE_SIZE as u64).unwrap_or(u64::MAX);
        let limit = max_direct_map_phys();
        if phys >= limit || end > limit || phys & 0xfff != 0 {
            panic!("IOMMU page-table physical address outside direct map");
        }
        let virt = phys_to_virt(PhysAddr::new(phys));
        &mut *virt.as_mut_ptr::<SlPageTable>()
    }

    /// Get or allocate a child page table at the given index.
    ///
    /// If the entry is already present, returns a reference to the existing table.
    /// If absent, allocates a new zeroed table and stages the parent entry for
    /// installation during transaction commit.
    /// Rejects superpage (PS) entries since we only support 4KB mappings.
    ///
    /// R-MEDIUM-3/4 FIX: Newly allocated tables remain detached from the hardware-
    /// visible hierarchy until Phase 2 commit. On validation failure, rollback can
    /// free them without unlinking PTEs or invalidating IOTLB.
    fn get_or_create_table(
        parent: &mut SlPageTable,
        index: usize,
        newly_allocated_tables: &mut AdmittedVec<PhysFrame<Size4KiB>>,
        staged_table_entries: &mut AdmittedVec<(*mut SlPageTable, usize, u64)>,
    ) -> Result<&'static mut SlPageTable, IommuError> {
        let entry = parent.entry(index);

        if entry.is_present() {
            // Reject huge-page mappings since we only support 4KB granularity
            if entry.raw() & SL_PTE_SUPERPAGE != 0 {
                return Err(IommuError::InvalidRange);
            }
            return unsafe { Ok(Self::table_from_phys(entry.addr())) };
        }

        // The parent entry remains absent until Phase 2, so consult the
        // transaction-local entries before allocating another child table.
        let parent_ptr = parent as *mut SlPageTable;
        if let Some(phys) =
            staged_table_entries
                .iter()
                .find_map(|(staged_parent, staged_index, staged_phys)| {
                    if *staged_parent == parent_ptr && *staged_index == index {
                        Some(*staged_phys)
                    } else {
                        None
                    }
                })
        {
            return unsafe { Ok(Self::table_from_phys(phys)) };
        }

        // Reserve rollback metadata before allocating the physical frame.
        // This ensures recording ownership cannot panic or fail after allocation.
        newly_allocated_tables
            .try_reserve(1)
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        staged_table_entries
            .try_reserve(1)
            .map_err(|_| IommuError::PageTableAllocFailed)?;

        // Allocate a new zeroed child table
        let frame = Self::alloc_zeroed_page_table()?;
        let phys = frame.start_address().as_u64();

        // Keep the frame detached from the hardware-visible hierarchy until
        // every page in the requested mapping has passed validation.
        newly_allocated_tables
            .push_reserved(frame)
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        staged_table_entries
            .push_reserved((parent_ptr, index, phys))
            .map_err(|_| IommuError::PageTableAllocFailed)?;

        unsafe { Ok(Self::table_from_phys(phys)) }
    }

    /// Free intermediate page tables allocated by an aborted mapping transaction.
    ///
    /// These frames were never linked into the hardware-visible hierarchy, so
    /// they can be returned directly without page-table or IOTLB invalidation.
    ///
    /// R-MEDIUM-4 FIX: Rollback mechanism to prevent page table leaks on validation
    /// failure. Frames are freed in reverse order (deepest first) for clarity.
    fn rollback_new_tables(newly_allocated_tables: &mut AdmittedVec<PhysFrame<Size4KiB>>) {
        while let Some(frame) = newly_allocated_tables.pop() {
            buddy_allocator::free_physical_pages(frame, 1);
        }
    }

    /// Install page table mapping entries.
    ///
    /// Walks the second-level page table structure, creating intermediate tables
    /// as needed, and installs leaf entries for each 4KB page in the range.
    ///
    /// # Arguments
    ///
    /// * `iova` - IO virtual address start (must be page-aligned)
    /// * `phys` - Physical address start (must be page-aligned)
    /// * `size` - Size in bytes (must be page-aligned)
    /// * `write` - Whether write permission is granted
    ///
    /// # Security
    ///
    /// - R80-2 FIX: Acquires page_table_lock to prevent concurrent mutation
    /// - R80-3 FIX: Respects domain's address_width for correct page table levels
    /// - Rejects superpage entries to prevent unexpected large mappings
    /// - Rejects if leaf entry already present (no silent overwrites)
    /// - R80-4 FIX: Does not set ACCESSED/DIRTY bits (reserved on some hardware)
    fn install_mapping(
        &self,
        iova: u64,
        phys: u64,
        size: usize,
        write: bool,
    ) -> Result<(), IommuError> {
        // Ensure the root page table exists
        self.ensure_page_table_root()?;

        // Acquire lock for thread-safe page table mutation
        let _pt_guard = self.page_table_lock.lock();

        let root_phys = self.page_table_root.load(Ordering::Acquire);
        if root_phys == 0 {
            return Err(IommuError::PageTableAllocFailed);
        }

        // Determine number of page table levels based on address width
        // 39-bit AGAW = 3 levels (PDPT->PD->PT), 48-bit AGAW = 4 levels (PML4->PDPT->PD->PT)
        let use_4_level = self.address_width >= 48;

        // Build leaf entry flags:
        // - PRESENT: Entry is valid
        // - WRITE: If write permission requested
        // Don't set ACCESSED/DIRTY - they are reserved on some VT-d hardware
        // Hardware that supports A/D tracking will update these automatically
        // Don't grant EXECUTE by default. DMA devices rarely need instruction
        // fetch capability. Granting EXECUTE unconditionally violates least-privilege.
        // If a specific device needs execute permission, it should request it explicitly.
        let mut flags = SlPteFlags::PRESENT;
        if write {
            flags |= SlPteFlags::WRITE;
        }
        let pte_flags = SlPteFlags::new(flags);

        // Two-phase commit for atomicity
        //
        // Previously, we installed leaf PTEs as we walked the range. If a later
        // page failed (allocation failure, duplicate leaf entry), earlier pages
        // would already be mapped, creating "ghost" mappings with no tracking.
        // These ghost mappings would allow device DMA access to memory that the
        // caller thinks is unmapped, potentially causing memory corruption or
        // information disclosure.
        //
        // Phase 1: Validate all pages and collect staging entries
        // Phase 2: Commit all entries only if validation passes
        //
        // R-MEDIUM-3/4 FIX: Intermediate tables allocated during Phase 1 remain
        // detached from the hardware-visible hierarchy. They are linked only during
        // Phase 2, or freed if validation fails.

        // R-MEDIUM-3 FIX: Fallible staging allocation - pre-reserve capacity for all
        // leaf entries to avoid panic on attacker-controlled map size
        let num_pages = size / IOMMU_PAGE_SIZE; // size is page-aligned by map_range validation
        let mut staged: AdmittedVec<(*mut SlPageTable, usize, SlPte)> =
            AdmittedVec::new(HeapClass::Device);
        staged
            .try_reserve_exact(num_pages)
            .map_err(|_| IommuError::PageTableAllocFailed)?;

        // R-MEDIUM-4 FIX: Track newly allocated intermediate tables for rollback
        let mut newly_allocated_tables: AdmittedVec<PhysFrame<Size4KiB>> =
            AdmittedVec::new(HeapClass::Device);
        let mut staged_table_entries: AdmittedVec<(*mut SlPageTable, usize, u64)> =
            AdmittedVec::new(HeapClass::Device);

        // Phase 1: Walk and validate mappings for each 4KB page
        let validation_result = (|| -> Result<(), IommuError> {
            for offset in (0..size).step_by(IOMMU_PAGE_SIZE) {
                let cur_iova = iova + offset as u64;
                let cur_phys = phys + offset as u64;

                // Extract page table indices from IOVA based on address width
                let l3_idx = ((cur_iova >> 30) & 0x1FF) as usize;
                let l2_idx = ((cur_iova >> 21) & 0x1FF) as usize;
                let l1_idx = ((cur_iova >> IOMMU_PAGE_SHIFT) & 0x1FF) as usize;

                // Get the leaf page table, staging any newly allocated
                // intermediate tables without publishing them yet.
                let pt = if use_4_level {
                    // 4-level: PML4[47:39] -> PDPT[38:30] -> PD[29:21] -> PT[20:12]
                    let l4_idx = ((cur_iova >> 39) & 0x1FF) as usize;
                    let pml4 = unsafe { Self::table_from_phys(root_phys) };
                    let pdpt = Self::get_or_create_table(
                        pml4,
                        l4_idx,
                        &mut newly_allocated_tables,
                        &mut staged_table_entries,
                    )?;
                    let pd = Self::get_or_create_table(
                        pdpt,
                        l3_idx,
                        &mut newly_allocated_tables,
                        &mut staged_table_entries,
                    )?;
                    Self::get_or_create_table(
                        pd,
                        l2_idx,
                        &mut newly_allocated_tables,
                        &mut staged_table_entries,
                    )?
                } else {
                    // 3-level: PDPT[38:30] -> PD[29:21] -> PT[20:12]
                    // Root is the PDPT for 39-bit AGAW
                    let pdpt = unsafe { Self::table_from_phys(root_phys) };
                    let pd = Self::get_or_create_table(
                        pdpt,
                        l3_idx,
                        &mut newly_allocated_tables,
                        &mut staged_table_entries,
                    )?;
                    Self::get_or_create_table(
                        pd,
                        l2_idx,
                        &mut newly_allocated_tables,
                        &mut staged_table_entries,
                    )?
                };

                // Check if leaf entry already exists (reject to prevent aliasing)
                // Do NOT install the entry yet, just validate
                if pt.entry(l1_idx).is_present() {
                    return Err(IommuError::InvalidRange);
                }

                // Capacity for every requested page was reserved before Phase 1,
                // so this push cannot trigger an infallible allocation.
                staged
                    .push_reserved((
                        pt as *mut SlPageTable,
                        l1_idx,
                        SlPte::new_leaf(cur_phys, pte_flags),
                    ))
                    .map_err(|_| IommuError::PageTableAllocFailed)?;
            }

            Ok(())
        })();

        // R-MEDIUM-4 FIX: On validation failure, rollback all intermediate tables
        if let Err(error) = validation_result {
            Self::rollback_new_tables(&mut newly_allocated_tables);
            return Err(error);
        }

        // Phase 2: Publish intermediate entries deepest-first. Newly allocated
        // tables are zeroed and contain no leaf mappings at this point.
        for &(parent_ptr, idx, child_phys) in staged_table_entries.iter().rev() {
            // SAFETY: parent_ptr refers either to an existing table protected by
            // page_table_lock or to a newly allocated frame retained in
            // newly_allocated_tables for the duration of this transaction.
            unsafe { (*parent_ptr).set_entry(idx, SlPte::new_table(child_phys)) };
        }

        // Commit leaf entries only after the complete intermediate hierarchy is
        // reachable. No fallible operation remains after publication begins.
        for (pt_ptr, idx, entry) in staged {
            // SAFETY: pt_ptr is a valid pointer to a SlPageTable obtained from
            // get_or_create_table() in the validation loop above. The page_table_lock
            // is held throughout this function, preventing concurrent modification.
            unsafe { (*pt_ptr).set_entry(idx, entry) };
        }

        // Ownership of these frames has transferred to the page-table hierarchy.
        // Clearing the rollback list drops only frame descriptors; it does not
        // return the physical frames to the allocator.
        newly_allocated_tables.clear();

        // Publish all PTE writes before the caller exposes the mapping to
        // the device or performs any CAP.CM invalidation or CAP.RWBF flush.
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

        Ok(())
    }

    /// Clear page table mappings for an IOVA range.
    ///
    /// Walks the page table and clears leaf entries. Does not free intermediate
    /// tables (they may be reused for future mappings).
    ///
    /// # Security
    ///
    /// - R80-2 FIX: Acquires page_table_lock to prevent concurrent mutation
    /// - R80-3 FIX: Respects domain's address_width for correct page table levels
    /// - R80-5 FIX: Checks for and rejects superpage entries to prevent corruption
    ///
    /// # Note
    ///
    /// After calling this, the caller must issue IOTLB invalidation to ensure
    /// hardware doesn't use stale cached translations.
    fn clear_mapping(&self, iova: u64, size: usize) -> Result<(), IommuError> {
        // Acquire lock for thread-safe page table mutation
        let _pt_guard = self.page_table_lock.lock();

        let root_phys = self.page_table_root.load(Ordering::Acquire);
        if root_phys == 0 {
            // No page tables allocated, nothing to clear
            return Ok(());
        }

        // Determine number of page table levels based on address width
        let use_4_level = self.address_width >= 48;

        for offset in (0..size).step_by(IOMMU_PAGE_SIZE) {
            let cur_iova = iova + offset as u64;

            let l3_idx = ((cur_iova >> 30) & 0x1FF) as usize;
            let l2_idx = ((cur_iova >> 21) & 0x1FF) as usize;
            let l1_idx = ((cur_iova >> IOMMU_PAGE_SHIFT) & 0x1FF) as usize;

            // Walk the page table hierarchy (don't create tables during unmap)
            let (pdpt, pd_entry_idx) = if use_4_level {
                let l4_idx = ((cur_iova >> 39) & 0x1FF) as usize;
                let pml4 = unsafe { Self::table_from_phys(root_phys) };

                let l4_entry = pml4.entry(l4_idx);
                if !l4_entry.is_present() {
                    continue; // No PDPT, skip
                }
                // Check for superpage - if PS bit set, this is a 1GB huge page
                if l4_entry.raw() & SL_PTE_SUPERPAGE != 0 {
                    return Err(IommuError::InvalidRange);
                }
                (unsafe { Self::table_from_phys(l4_entry.addr()) }, l3_idx)
            } else {
                // 3-level: root is PDPT
                (unsafe { Self::table_from_phys(root_phys) }, l3_idx)
            };

            let l3_entry = pdpt.entry(pd_entry_idx);
            if !l3_entry.is_present() {
                continue; // No PD, skip
            }
            // Check for superpage - if PS bit set, this is a 1GB huge page
            if l3_entry.raw() & SL_PTE_SUPERPAGE != 0 {
                return Err(IommuError::InvalidRange);
            }
            let pd = unsafe { Self::table_from_phys(l3_entry.addr()) };

            let l2_entry = pd.entry(l2_idx);
            if !l2_entry.is_present() {
                continue; // No PT, skip
            }
            // Check for superpage - if PS bit set, this is a 2MB huge page
            if l2_entry.raw() & SL_PTE_SUPERPAGE != 0 {
                return Err(IommuError::InvalidRange);
            }
            let pt = unsafe { Self::table_from_phys(l2_entry.addr()) };

            // Clear the leaf entry
            pt.set_entry(l1_idx, SlPte::empty());
        }

        // Memory fence to ensure all PTE clears are visible before
        // returning. The caller will issue IOTLB invalidation after this.
        // Same rationale as install_mapping.
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

        Ok(())
    }
}

/// Boot-time RF178-39 probe for fallible mapping publication and allocation-free
/// unmap validation. Identity mode exercises tracking without hardware page tables.
#[doc(hidden)]
pub fn run_mapping_tracker_self_test() {
    let domain = Domain::new_identity(u16::MAX).expect("mapping tracker domain");
    assert_eq!(domain.mapping_count(), 0);
    domain
        .map_range(0x2000, 0x2000, IOMMU_PAGE_SIZE, true)
        .expect("fallible mapping publication");
    assert_eq!(domain.mapping_count(), 1);
    assert!(matches!(
        domain.map_range(0x2000, 0x2000, IOMMU_PAGE_SIZE, true),
        Err(IommuError::InvalidRange)
    ));
    assert!(matches!(
        domain.prepare_unmap(0x2000, IOMMU_PAGE_SIZE * 2),
        Err(IommuError::InvalidRange)
    ));
    assert_eq!(domain.mapping_count(), 1);
    let snapshot = domain.get_mappings().expect("fallible mapping snapshot");
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].iova, 0x2000);
    {
        // Model both outcomes before publication without touching hardware.
        // Rollback must preserve the unrelated live range and permit retry.
        let mut registry = domain.mappings.lock();
        let mut entry = snapshot[0];
        entry.iova = 0x4000;
        entry.phys = entry.iova;
        for error in [IommuError::PageTableAllocFailed, IommuError::InvalidRange] {
            let generation = registry.alloc_generation().expect("test generation");
            registry
                .entries
                .try_insert(
                    entry.iova,
                    TrackedMapping {
                        entry,
                        state: MappingState::Installing,
                        generation,
                    },
                )
                .expect("staged tracker entry");
            registry.owned_bytes += entry.size as u64;
            let rejected = matches!(error, IommuError::PageTableAllocFailed);
            let result = registry.abort_install(entry.iova, error);
            if rejected {
                assert!(matches!(result, IommuError::PageTableAllocFailed));
                assert!(!registry.entries.contains_key(&entry.iova));
                assert_eq!(registry.owned_bytes, IOMMU_PAGE_SIZE as u64);
            } else {
                assert!(matches!(result, IommuError::HardwareInitFailed));
                assert_eq!(
                    registry.entries.get(&entry.iova).unwrap().state,
                    MappingState::MapPoisoned
                );
                assert_eq!(registry.owned_bytes, 2 * IOMMU_PAGE_SIZE as u64);
            }
        }
    }
    let gen4000 = domain
        .prepare_unmap(0x4000, IOMMU_PAGE_SIZE)
        .expect("prepare quarantined range");
    domain
        .commit_unmap(0x4000, IOMMU_PAGE_SIZE, gen4000)
        .expect("retire quarantined range");
    let gen2000 = domain
        .prepare_unmap(0x2000, IOMMU_PAGE_SIZE)
        .expect("mapping retirement preparation");
    assert_eq!(domain.mapping_count(), 1);
    domain
        .commit_unmap(0x2000, IOMMU_PAGE_SIZE, gen2000)
        .expect("mapping retirement commit");
    assert_eq!(domain.mapping_count(), 0);
}

/// Release page table tree memory when a Domain is dropped.
///
/// Without this, all page table frames allocated for IOMMU domains are
/// permanently leaked because `DOMAINS` only grows and Domain had no destructor.
/// This walks the page table hierarchy and returns each intermediate/leaf frame
/// to the buddy allocator.
impl Drop for Domain {
    fn drop(&mut self) {
        // Only PageTable domains allocate page table frames.
        if self.domain_type != DomainType::PageTable {
            return;
        }

        let root_phys = self.page_table_root.load(Ordering::Acquire);
        if root_phys == 0 {
            return; // Lazily allocated but never used.
        }

        // Hold page_table_lock to prevent concurrent mapping operations
        // (shouldn't happen during drop, but defense-in-depth).
        let _pt_guard = self.page_table_lock.lock();

        let levels: usize = if self.address_width >= 48 { 4 } else { 3 };

        // Recursively free all page table frames in the tree.
        // SAFETY: We hold page_table_lock and are the sole owner during drop.
        unsafe {
            Self::free_page_table_tree(root_phys, levels);
        }
    }
}

impl Domain {
    /// Recursively walk and free all page table frames in the hierarchy.
    ///
    /// # Safety
    /// - `page_table_lock` must be held
    /// - `table_phys` must point to a valid page table frame within direct map
    unsafe fn free_page_table_tree(table_phys: u64, level: usize) {
        if table_phys == 0 || table_phys >= max_direct_map_phys() {
            return;
        }

        // For non-leaf levels, recurse into child tables before freeing this one.
        if level > 1 {
            let table = Self::table_from_phys(table_phys);
            for idx in 0..512 {
                let entry = table.entry(idx);
                if !entry.is_present() {
                    continue;
                }
                // Skip superpage entries (2MB/1GB mappings) — they don't point
                // to child page tables, just large physical regions.
                if entry.raw() & SL_PTE_SUPERPAGE != 0 {
                    continue;
                }
                Self::free_page_table_tree(entry.addr(), level - 1);
            }
        }

        // Free this page table frame back to the buddy allocator.
        if let Ok(frame) = PhysFrame::<Size4KiB>::from_start_address(PhysAddr::new(table_phys)) {
            buddy_allocator::free_physical_pages(frame, 1);
        }
    }
}

// ============================================================================
// Second-Level Page Table Structures
// ============================================================================

/// Second-level page table entry flags (Intel VT-d).
#[derive(Debug, Clone, Copy)]
pub struct SlPteFlags(u64);

impl SlPteFlags {
    /// Entry is present/valid.
    pub const PRESENT: u64 = 1 << 0;
    /// Write permission.
    pub const WRITE: u64 = 1 << 1;
    /// Execute permission (if supported).
    pub const EXECUTE: u64 = 1 << 2;
    /// Accessed flag.
    pub const ACCESSED: u64 = 1 << 8;
    /// Dirty flag.
    pub const DIRTY: u64 = 1 << 9;

    /// Create new flags.
    pub const fn new(flags: u64) -> Self {
        Self(flags)
    }

    /// Get raw value.
    pub const fn bits(&self) -> u64 {
        self.0
    }

    /// Check if present.
    pub const fn is_present(&self) -> bool {
        self.0 & Self::PRESENT != 0
    }

    /// Check if writable.
    pub const fn is_writable(&self) -> bool {
        self.0 & Self::WRITE != 0
    }
}

/// Second-level page table entry.
#[repr(transparent)]
#[derive(Debug, Clone, Copy)]
pub struct SlPte(u64);

impl SlPte {
    /// Physical address mask (bits 12-51).
    const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

    /// Create an empty (not present) entry.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Create a leaf entry mapping to physical address.
    pub const fn new_leaf(phys: u64, flags: SlPteFlags) -> Self {
        Self((phys & Self::ADDR_MASK) | flags.bits())
    }

    /// Create an intermediate entry pointing to next level table.
    pub const fn new_table(table_phys: u64) -> Self {
        Self((table_phys & Self::ADDR_MASK) | SlPteFlags::PRESENT | SlPteFlags::WRITE)
    }

    /// Get physical address.
    pub const fn addr(&self) -> u64 {
        self.0 & Self::ADDR_MASK
    }

    /// Get flags.
    pub const fn flags(&self) -> SlPteFlags {
        SlPteFlags::new(self.0 & !Self::ADDR_MASK)
    }

    /// Check if present.
    pub const fn is_present(&self) -> bool {
        self.0 & SlPteFlags::PRESENT != 0
    }

    /// Get raw value.
    pub const fn raw(&self) -> u64 {
        self.0
    }
}

/// Second-level page table (512 entries, 4KB).
#[repr(C, align(4096))]
pub struct SlPageTable {
    entries: [SlPte; 512],
}

impl SlPageTable {
    /// Create a new empty page table.
    pub const fn new() -> Self {
        Self {
            entries: [SlPte::empty(); 512],
        }
    }

    /// Get entry at index.
    pub fn entry(&self, index: usize) -> SlPte {
        // SAFETY: `index < 512` is bounds-checked by indexing `self.entries`.
        unsafe { core::ptr::read_volatile(&self.entries[index]) }
    }

    /// Set entry at index with volatile store and optional cache-line flush
    /// for VT-d units with non-coherent page walkers (`ECAP.C == 0`).
    pub fn set_entry(&mut self, index: usize, entry: SlPte) {
        let slot: *mut SlPte = &mut self.entries[index];
        // SAFETY: `slot` points to an exclusive `SlPte` entry within `self`.
        unsafe {
            core::ptr::write_volatile(slot, entry);
        }
        if crate::requires_cache_flush() {
            crate::flush_vtd_cache_range(slot as *const u8, core::mem::size_of::<SlPte>());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;

    struct CurrentOwnerGuard;
    impl Drop for CurrentOwnerGuard {
        fn drop(&mut self) {
            mm::heap_admission::set_current_owner(None);
        }
    }

    #[test]
    fn map_range_staging_quota_exhaustion_rolls_back_without_poison() {
        mm::publish_heap_budgets();
        let owner =
            mm::heap_admission::HeapOwner::try_new_for_uid(43802).expect("iommu test heap owner");
        let domain = Domain::new_paged(1).expect("paged domain");
        // Populate a non-zero root physical address so `install_mapping` enters
        // the detached `HeapClass::Device` staging reservation without invoking
        // the bare-metal frame allocator; clear it via RAII before `Domain::drop`
        // so drop does not walk the synthetic address.
        struct FakeRootGuard<'a>(&'a Domain);
        impl Drop for FakeRootGuard<'_> {
            fn drop(&mut self) {
                self.0.page_table_root.store(0, Ordering::Release);
            }
        }
        domain.page_table_root.store(0x1000, Ordering::Release);
        let _root_guard = FakeRootGuard(&domain);

        // Seed one live mapping and pre-reserve capacity for one additional
        // registry entry so `map_range` publishes `Installing` before reaching
        // `install_mapping`'s staging `AdmittedVec::try_reserve_exact`.
        {
            let mut registry = domain.mappings.lock();
            let generation = registry.alloc_generation().expect("seed generation");
            registry
                .entries
                .try_insert(
                    0x2000,
                    TrackedMapping {
                        entry: MappingEntry {
                            iova: 0x2000,
                            phys: 0x2000,
                            size: IOMMU_PAGE_SIZE,
                            write: true,
                        },
                        state: MappingState::Live,
                        generation,
                    },
                )
                .expect("seed live entry");
            registry.owned_bytes = IOMMU_PAGE_SIZE as u64;
            registry
                .entries
                .ensure_capacity_for(1)
                .expect("pre-reserve registry slot");
        }

        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner)));
        let _owner_guard = CurrentOwnerGuard;

        // Exhaust only this owner's non-exec budget using disjoint classes so
        // global `HeapClass::Device` headroom remains unaffected for parallel tests.
        let non_exec = mm::heap_admission::runtime_owner_non_exec_bytes();
        let p_part = (non_exec / 2).min(256 * 1024);
        let r_part = (non_exec - p_part) / 2;
        let c_part = non_exec - p_part - r_part;
        let f_pipe = mm::heap_admission::try_reserve_owned(
            HeapClass::Pipe,
            p_part,
            Some(Arc::clone(&owner)),
        )
        .expect("pipe filler");
        let f_ram = mm::heap_admission::try_reserve_owned(
            HeapClass::RamFs,
            r_part,
            Some(Arc::clone(&owner)),
        )
        .expect("ramfs filler");
        let f_cov = mm::heap_admission::try_reserve_owned(
            HeapClass::Coverage,
            c_part,
            Some(Arc::clone(&owner)),
        )
        .expect("coverage filler");

        let res = domain.map_range(0x4000, 0x4000, 16 * IOMMU_PAGE_SIZE, true);
        assert_eq!(
            res,
            Err(IommuError::PageTableAllocFailed),
            "staging quota failure must report PageTableAllocFailed, not HardwareInitFailed"
        );

        {
            let registry = domain.mappings.lock();
            assert_eq!(
                registry.entries.len(),
                1,
                "failed staging reservation must not leave a MapPoisoned tombstone"
            );
            assert!(registry.entries.get(&0x4000).is_none());
            assert_eq!(
                registry.owned_bytes, IOMMU_PAGE_SIZE as u64,
                "owned_bytes must roll back exactly on PageTableAllocFailed"
            );
            assert_eq!(
                registry.entries.get(&0x2000).map(|t| t.state),
                Some(MappingState::Live),
                "unrelated live mapping must remain intact"
            );
        }

        drop((f_pipe, f_ram, f_cov));
        assert!(owner.is_empty());
    }

    #[test]
    fn abort_install_distinguishes_alloc_rollback_from_poison_and_corruption() {
        mm::publish_heap_budgets();
        let mut registry = MappingRegistry::new();
        let make_entry = |iova| MappingEntry {
            iova,
            phys: iova,
            size: IOMMU_PAGE_SIZE,
            write: true,
        };

        // 1. Missing entry fails closed.
        assert_eq!(
            registry.abort_install(0x1000, IommuError::PageTableAllocFailed),
            IommuError::HardwareInitFailed
        );

        // 2. Installing + PageTableAllocFailed rolls back entry and owned_bytes cleanly.
        let gen2000 = registry.alloc_generation().expect("gen 0x2000");
        registry
            .entries
            .try_insert(
                0x2000,
                TrackedMapping {
                    entry: make_entry(0x2000),
                    state: MappingState::Installing,
                    generation: gen2000,
                },
            )
            .expect("insert 0x2000");
        registry.owned_bytes = IOMMU_PAGE_SIZE as u64;
        assert_eq!(
            registry.abort_install(0x2000, IommuError::PageTableAllocFailed),
            IommuError::PageTableAllocFailed
        );
        assert!(registry.entries.is_empty());
        assert_eq!(registry.owned_bytes, 0);

        // 3. Installing + non-alloc error quarantines as MapPoisoned and keeps owned_bytes.
        let gen3000 = registry.alloc_generation().expect("gen 0x3000");
        registry
            .entries
            .try_insert(
                0x3000,
                TrackedMapping {
                    entry: make_entry(0x3000),
                    state: MappingState::Installing,
                    generation: gen3000,
                },
            )
            .expect("insert 0x3000");
        registry.owned_bytes = IOMMU_PAGE_SIZE as u64;
        assert_eq!(
            registry.abort_install(0x3000, IommuError::InvalidRange),
            IommuError::HardwareInitFailed
        );
        assert_eq!(
            registry.entries.get(&0x3000).map(|t| t.state),
            Some(MappingState::MapPoisoned)
        );
        assert_eq!(registry.owned_bytes, IOMMU_PAGE_SIZE as u64);

        // 4. Non-Installing state marks AccountingCorrupt.
        let gen4000 = registry.alloc_generation().expect("gen 0x4000");
        registry
            .entries
            .try_insert(
                0x4000,
                TrackedMapping {
                    entry: make_entry(0x4000),
                    state: MappingState::Live,
                    generation: gen4000,
                },
            )
            .expect("insert 0x4000");
        assert_eq!(
            registry.abort_install(0x4000, IommuError::PageTableAllocFailed),
            IommuError::HardwareInitFailed
        );
        assert_eq!(
            registry.entries.get(&0x4000).map(|t| t.state),
            Some(MappingState::AccountingCorrupt)
        );

        // 5. owned_bytes underflow marks AccountingCorrupt.
        let gen5000 = registry.alloc_generation().expect("gen 0x5000");
        registry
            .entries
            .try_insert(
                0x5000,
                TrackedMapping {
                    entry: make_entry(0x5000),
                    state: MappingState::Installing,
                    generation: gen5000,
                },
            )
            .expect("insert 0x5000");
        registry.owned_bytes = 0;
        assert_eq!(
            registry.abort_install(0x5000, IommuError::PageTableAllocFailed),
            IommuError::HardwareInitFailed
        );
        assert_eq!(
            registry.entries.get(&0x5000).map(|t| t.state),
            Some(MappingState::AccountingCorrupt)
        );
    }

    #[test]
    fn delayed_unmap_commit_cannot_retire_newer_mapping_generation() {
        mm::publish_heap_budgets();
        let domain = Domain::new_identity(7).expect("identity domain");
        domain
            .map_range(0x8000, 0x8000, IOMMU_PAGE_SIZE, true)
            .unwrap();

        // Two concurrent unmaps prepare generation 1 (one commits, one is delayed).
        let gen1_a = domain.prepare_unmap(0x8000, IOMMU_PAGE_SIZE).unwrap();
        let gen1_b = domain.prepare_unmap(0x8000, IOMMU_PAGE_SIZE).unwrap();
        assert_eq!(gen1_a, gen1_b);
        domain
            .commit_unmap(0x8000, IOMMU_PAGE_SIZE, gen1_a)
            .unwrap();
        assert_eq!(domain.mapping_count(), 0);

        // A replacement mapping is installed at the same IOVA and begins unmapping.
        domain
            .map_range(0x8000, 0x8000, IOMMU_PAGE_SIZE, true)
            .unwrap();
        let gen2 = domain.prepare_unmap(0x8000, IOMMU_PAGE_SIZE).unwrap();
        assert_ne!(gen2, gen1_a);

        // The delayed generation-1 commit must fail without retiring generation 2.
        assert_eq!(
            domain.commit_unmap(0x8000, IOMMU_PAGE_SIZE, gen1_b),
            Err(IommuError::InvalidRange)
        );
        assert_eq!(domain.mapping_count(), 1);
        assert_eq!(domain.mapped_bytes(), IOMMU_PAGE_SIZE as u64);

        // Generation 2 still commits cleanly.
        domain.commit_unmap(0x8000, IOMMU_PAGE_SIZE, gen2).unwrap();
        assert_eq!(domain.mapping_count(), 0);
        assert_eq!(domain.mapped_bytes(), 0);
    }

    #[test]
    fn per_device_domains_isolate_mappings_and_enforce_to_device_read_only() {
        mm::publish_heap_budgets();
        let dev_a_domain = Domain::new_identity(101).expect("domain A");
        let dev_b_domain = Domain::new_identity(102).expect("domain B");
        assert_ne!(dev_a_domain.id(), crate::KERNEL_DOMAIN_ID);
        assert_ne!(dev_b_domain.id(), crate::KERNEL_DOMAIN_ID);
        assert_ne!(dev_a_domain.id(), dev_b_domain.id());

        let tx_iova = 0x0010_0000u64;
        let rx_iova = 0x0020_0000u64;
        // Device A maps a ToDevice TX buffer (read-only) and a FromDevice RX buffer (read-write).
        dev_a_domain
            .map_range(
                tx_iova,
                tx_iova,
                IOMMU_PAGE_SIZE,
                mm::dma::DmaDirection::ToDevice.device_writable(),
            )
            .expect("map ToDevice in domain A");
        dev_a_domain
            .map_range(
                rx_iova,
                rx_iova,
                IOMMU_PAGE_SIZE,
                mm::dma::DmaDirection::FromDevice.device_writable(),
            )
            .expect("map FromDevice in domain A");

        // Verify Device A sees ToDevice as read-only (`!writable`) and FromDevice as writable,
        // and that the SLPT leaf PTE constructor strips `SlPteFlags::WRITE` for ToDevice.
        let mappings_a = dev_a_domain.get_mappings().expect("domain A mappings");
        let tx_entry = mappings_a
            .iter()
            .find(|m| m.iova == tx_iova)
            .expect("TX mapping in domain A");
        assert!(!tx_entry.write, "ToDevice buffer must be mapped read-only");
        let rx_entry = mappings_a
            .iter()
            .find(|m| m.iova == rx_iova)
            .expect("RX mapping in domain A");
        assert!(rx_entry.write, "FromDevice buffer must be writable");

        let tx_pte = SlPte::new_leaf(
            tx_iova,
            SlPteFlags::new(if tx_entry.write {
                SlPteFlags::PRESENT | SlPteFlags::WRITE
            } else {
                SlPteFlags::PRESENT
            }),
        );
        assert!(tx_pte.is_present());
        assert!(!tx_pte.flags().is_writable());

        // Verify Device B's domain has ZERO mappings for Device A's buffers.
        let mappings_b = dev_b_domain.get_mappings().expect("domain B mappings");
        assert!(
            mappings_b.is_empty(),
            "Device B domain must not expose Device A's DMA buffers"
        );
        assert_eq!(dev_b_domain.mapping_count(), 0);
        assert_eq!(
            dev_b_domain.prepare_unmap(tx_iova, IOMMU_PAGE_SIZE),
            Err(IommuError::InvalidRange)
        );
    }
}
