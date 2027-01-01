//! IOMMU/VT-d Support for Zero-OS
//!
//! This crate provides DMA isolation through Intel VT-d (or AMD-Vi in future).
//! It prevents untrusted devices from accessing arbitrary physical memory,
//! which is critical for security in systems with DMA-capable devices.
//!
//! # Architecture
//!
//! ```text
//! +------------------+     +------------------+     +------------------+
//! | PCI Device       |     | PCI Device       |     | PCI Device       |
//! | (bus:dev.fn)     |     | (bus:dev.fn)     |     | (bus:dev.fn)     |
//! +--------+---------+     +--------+---------+     +--------+---------+
//!          |                        |                        |
//!          v                        v                        v
//!    +-----------------------------------------------------------+
//!    |                    IOMMU Context Table                    |
//!    |  (per-device translation root, domain assignment)         |
//!    +----------------------------+------------------------------+
//!                                 |
//!                                 v
//!    +-----------------------------------------------------------+
//!    |                    IOMMU Domains                          |
//!    |  Domain 0: Kernel DMA (page-table, on-demand mappings)    |
//!    |  Domain 1: VM1 guest memory (future passthrough)          |
//!    |  Domain 2: VM2 guest memory (future passthrough)          |
//!    +-----------------------------------------------------------+
//!                                 |
//!                                 v
//!    +-----------------------------------------------------------+
//!    |                    Physical Memory                        |
//!    +-----------------------------------------------------------+
//! ```
//!
//! # Usage
//!
//! 1. Call `init()` during kernel boot to discover and initialize IOMMU units
//! 2. Before enabling bus mastering on a PCI device, call `attach_device()`
//! 3. Use `mm::dma::alloc_dma_buffer()` for on-demand DMA mappings
//!
//! # Security Model
//!
//! - Fail-closed: If IOMMU is available but not initialized, refuse DMA
//! - One domain per isolation context (kernel, future VMs)
//! - Devices must be explicitly attached before DMA is allowed
//! - DMA faults are logged and device is disabled
//!
//! # References
//!
//! - Intel VT-d Specification: Chapter 3 (DMA Remapping)
//! - ACPI DMAR Table: Section 8 (DMA Remapping Reporting)
//! - Phase F.3 in roadmap.md

#![no_std]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::enum_variant_names)]
#![allow(clippy::comparison_chain)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::let_and_return)]
#![allow(clippy::needless_return)]
#![allow(clippy::collapsible_if)]
#![allow(clippy::question_mark)]
#![allow(dead_code)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::manual_saturating_arithmetic)]
#![allow(clippy::new_without_default)]
#![allow(clippy::doc_nested_refdefs)]
#![feature(allocator_api)]

extern crate alloc;

extern crate drivers;
#[macro_use]
extern crate klog;

// Prevent accidentally shipping identity-domain pass-through.
// VT-d pass-through allows devices to DMA into arbitrary physical memory.
// This feature is intended for debugging only and must never reach production.
#[cfg(all(feature = "unsafe_identity_passthrough", not(debug_assertions)))]
compile_error!(concat!(
    "feature `unsafe_identity_passthrough` enables VT-d pass-through for Identity domains ",
    "(unrestricted DMA). It is intended for debugging only and must not be enabled in ",
    "non-debug builds.",
));

pub mod dmar;
pub mod domain;
pub mod fault;
pub mod interrupt;
pub mod vtd;

use alloc::sync::Arc;
use core::arch::asm;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU8, AtomicUsize, Ordering};
use mm::{AdmittedMap, AdmittedSet, AdmittedVec, HeapClass};
use spin::{Lazy, Mutex, RwLock};

// Re-export key types
pub use dmar::{DmarError, DmarTable};
pub use domain::{Domain, DomainId, DomainType};
pub use fault::{FaultConfig, FaultReason, FaultRecord, FaultType};
pub use interrupt::{InterruptRemappingTable, Irte, IrteHandle};
// Expose the unit type for inspection, but only validated DMAR discovery
// in this crate may construct one and establish its MMIO lifetime.
pub use vtd::{VtdError, VtdUnit};

// ============================================================================
// Constants
// ============================================================================

/// Maximum number of IOMMU units supported.
/// Large multi-socket servers can expose 10+ VT-d units per socket.
pub const MAX_IOMMU_UNITS: usize = 64;

/// Maximum number of domains per IOMMU unit.
pub const MAX_DOMAINS: usize = 256;

/// Default domain ID for kernel DMA isolation.
pub const KERNEL_DOMAIN_ID: DomainId = 0;

// ============================================================================
// PCI Config Space Constants (for device isolation)
// ============================================================================

/// Legacy PCI configuration space address port (Mechanism #1).
pub(crate) const PCI_CONFIG_ADDRESS: u16 = 0xCF8;

/// Legacy PCI configuration space data port (Mechanism #1).
pub(crate) const PCI_CONFIG_DATA: u16 = 0xCFC;

/// PCI Command register offset in configuration space.
pub(crate) const PCI_COMMAND_OFFSET: u8 = 0x04;

/// PCI Command register - Bus Master Enable bit (bit 2).
pub(crate) const PCI_COMMAND_BUS_MASTER: u16 = 1 << 2;

/// Vendor ID value indicating no device present.
pub(crate) const PCI_VENDOR_INVALID: u16 = 0xFFFF;

/// Lock for PCI configuration space access serialization.
/// Re-exported from `drivers::bus::PCI_CONFIG_LOCK` so `drivers`, `iommu`,
/// `block`, `net`, and `src` all share one mutual-exclusion domain.
pub use drivers::bus::PCI_CONFIG_LOCK;

/// Latched true when any initialized VT-d unit advertises `ECAP.C == 0`
/// (non-coherent hardware page walker), requiring `CLFLUSH + MFENCE` after
/// Root/Context/SLPT/IRTE mutations before hardware invalidation.
static NON_COHERENT_UNITS: AtomicBool = AtomicBool::new(false);

/// Validated common AGAW (39 or 48 bits) supported by all initialized VT-d units.
static COMMON_DOMAIN_AGAW: AtomicU8 = AtomicU8::new(48);

#[inline]
pub(crate) fn mark_non_coherent_unit() {
    NON_COHERENT_UNITS.store(true, Ordering::Release);
}

#[inline]
pub(crate) fn requires_cache_flush() -> bool {
    NON_COHERENT_UNITS.load(Ordering::Acquire)
}

/// Flush CPU cache lines covering `[ptr, ptr + len)` to DRAM for VT-d units
/// with non-coherent page walkers (`ECAP.C == 0`).
#[inline]
pub(crate) fn flush_vtd_cache_range(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        const CACHE_LINE_BYTES: usize = 64;
        let start = (ptr as usize) & !(CACHE_LINE_BYTES - 1);
        let end = (ptr as usize).saturating_add(len);
        // SAFETY: `ptr..ptr+len` is a valid direct-mapped kernel memory range
        // containing VT-d tables (root/context/SLPT/IRTE/QI).
        unsafe {
            asm!("mfence", options(nostack, preserves_flags));
            let mut addr = start;
            while addr < end {
                asm!("clflush [{p}]", p = in(reg) addr, options(nostack, preserves_flags));
                addr = addr.saturating_add(CACHE_LINE_BYTES);
            }
            asm!("mfence", options(nostack, preserves_flags));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = ptr;
        core::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// Select the VT-d unit responsible for `device` following Intel VT-d Spec
/// §8.3.1: explicit device-scope DRHDs on the device's segment take precedence
/// over `INCLUDE_PCI_ALL` catch-all DRHDs on the same segment.
fn find_unit_for_device(units: &[Arc<VtdUnit>], device: &PciDeviceId) -> Option<Arc<VtdUnit>> {
    if let Some(explicit) = units
        .iter()
        .find(|u| !u.include_pci_all() && u.handles_device_explicit(device))
    {
        return Some(Arc::clone(explicit));
    }
    units
        .iter()
        .find(|u| u.include_pci_all() && u.segment() == device.segment)
        .cloned()
}

// ============================================================================
// Global State
// ============================================================================

/// Whether IOMMU is available and initialized.
static IOMMU_ENABLED: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "init_probe")]
pub use vtd::init_probes::{run_init_failure_probe, run_register_mapping_probes};

/// Whether IOMMU initialization has been attempted.
static IOMMU_INIT_DONE: AtomicBool = AtomicBool::new(false);

/// Single-writer guard for the fallible multi-stage initialization transaction.
static IOMMU_INIT_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

/// Whether a previous initialization attempt failed.
///
/// Once set, all subsequent IOMMU operations will fail-closed.
/// This prevents DMA bypass when init fails (e.g., DMAR not found, parse error).
static IOMMU_INIT_FAILED: AtomicBool = AtomicBool::new(false);

/// Number of IOMMU units discovered.
static IOMMU_UNIT_COUNT: AtomicU32 = AtomicU32::new(0);

/// Registry of IOMMU units (VT-d hardware units).
static IOMMU_UNITS: Lazy<RwLock<AdmittedVec<Arc<VtdUnit>>>> =
    Lazy::new(|| RwLock::new(AdmittedVec::new(HeapClass::Device)));

/// Crash shutdown must reach pinned units even when initialization fails
/// after issuing hardware commands. IRQ readers must only see ready units.
static SHUTDOWN_UNIT_PTRS: [AtomicPtr<VtdUnit>; MAX_IOMMU_UNITS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; MAX_IOMMU_UNITS];
/// Set once every discovered DMAR unit has been published to `SHUTDOWN_UNIT_PTRS`.
/// If initialization fails or crashes after DMAR discovery and before this flag
/// is set, `shutdown()` fails closed rather than claiming verified quiescence.
static SHUTDOWN_UNITS_COMPLETE: AtomicBool = AtomicBool::new(false);

/// IRQ readers cannot acquire the unit registry's blocking RwLock. Unit Arcs
/// are retained for the kernel lifetime, so publish their stable pointee
/// addresses once initialization is complete and never mutate this snapshot.
static FAULT_UNIT_PTRS: [AtomicPtr<VtdUnit>; MAX_IOMMU_UNITS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; MAX_IOMMU_UNITS];
static FAULT_UNIT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Registry of domains.
static DOMAINS: Lazy<RwLock<AdmittedVec<Arc<Domain>>>> =
    Lazy::new(|| RwLock::new(AdmittedVec::new(HeapClass::Device)));
// Monotonic domain ID counter independent of Vec length.
// Start at 1, not 0. KERNEL_DOMAIN_ID = 0 is registered at init()
// WITHOUT advancing this counter, so a base of 0 made the first create_domain()/
// create_vm_domain() return id 0 — aliasing the kernel DMA isolation domain
// (first-match lookups would then resolve a VM passthrough domain to the kernel
// domain, breaking DMA isolation). Reserving 0 for the kernel domain closes the
// regression; create_*_domain() also rejects any id that aliases a live domain.
static NEXT_DOMAIN_ID: AtomicU32 = AtomicU32::new(1);

/// VM domain registry: maps domain ID to VM identifier.
/// Used to distinguish VM passthrough domains from kernel domains.
static VM_DOMAINS: Lazy<Mutex<AdmittedMap<DomainId, u64>>> =
    Lazy::new(|| Mutex::new(AdmittedMap::new(HeapClass::Device)));

/// Serializes host per-device / alias-group domain attach, detach, and
/// deferred domain retirement (`iommu-5`). Always acquired outside
/// `HOST_DEVICE_DOMAINS`, `HOST_ALIAS_GROUPS`, `HOST_MANAGED_DOMAINS`,
/// `DOMAINS`, and unit operations; never held across `resolve_host_alias_group_key`.
static HOST_DOMAIN_OP_LOCK: Mutex<()> = Mutex::new(());

/// Per-device / alias-group isolated host DMA domain registry (`iommu-5`).
/// Maps each attached host PCI device key to its dedicated domain ID (`!= KERNEL_DOMAIN_ID`).
static HOST_DEVICE_DOMAINS: Lazy<Mutex<AdmittedMap<DeviceKey, DomainId>>> =
    Lazy::new(|| Mutex::new(AdmittedMap::new(HeapClass::Device)));

/// Shared alias-group domains for endpoints behind a conventional PCI-to-PCI
/// bridge or non-ACS switch that alias requester IDs (`iommu-5`).
static HOST_ALIAS_GROUPS: Lazy<Mutex<AdmittedMap<u32, DomainId>>> =
    Lazy::new(|| Mutex::new(AdmittedMap::new(HeapClass::Device)));

/// Host-managed isolated domain IDs created by `attach_device_isolated`.
/// Retained until both no host device references the domain AND its SLPT
/// `mapping_count()` reaches 0 (supporting deferred retirement when a driver
/// detaches before dropping its last `DmaBuffer`).
static HOST_MANAGED_DOMAINS: Lazy<Mutex<AdmittedSet<DomainId>>> =
    Lazy::new(|| Mutex::new(AdmittedSet::new(HeapClass::Device)));

/// Maximum bytes permitted for a single firmware RMRR mapping (256 MiB sanity
/// cap so malformed firmware tables cannot exhaust page-table memory at boot).
const MAX_RMRR_RANGE_BYTES: u64 = 256 * 1024 * 1024;

/// Policy latched for PCI devices covered by firmware DMAR RMRR entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RmrrDevicePolicy {
    /// Device passed Pass 0 pre-reservation and is awaiting Pass 1 mapping.
    Pending,
    /// Device is permanently attached to its isolated RMRR-only domain.
    MappedDomain(DomainId),
    /// Device had an invalid or unmappable RMRR range and must stay isolated.
    InvalidRangeBlocked,
}

/// Latched true if `RMRR_RESERVED_DEVICES` could not record every firmware
/// RMRR device (e.g. boot-time OOM or pre-translation rollback failure),
/// forcing `is_rmrr_reserved_device` to fail closed for all devices.
static RMRR_POLICY_INCOMPLETE: AtomicBool = AtomicBool::new(false);

/// Devices bound to firmware RMRR reservations (protected against runtime
/// reassignment to kernel or VM passthrough domains).
static RMRR_RESERVED_DEVICES: Lazy<RwLock<AdmittedMap<DeviceKey, RmrrDevicePolicy>>> =
    Lazy::new(|| RwLock::new(AdmittedMap::new(HeapClass::Device)));

/// Returns `true` if `device` is covered by a DMAR RMRR entry (either mapped to
/// a dedicated RMRR domain or blocked because its firmware RMRR range was invalid),
/// or if RMRR policy tracking failed closed.
pub fn is_rmrr_reserved_device(device: &PciDeviceId) -> bool {
    if RMRR_POLICY_INCOMPLETE.load(Ordering::Acquire) {
        return true;
    }
    RMRR_RESERVED_DEVICES
        .read()
        .contains_key(&device_key(device))
}

/// Return the isolated RMRR domain ID assigned to `device`, if any.
pub fn rmrr_device_domain(device: &PciDeviceId) -> Option<DomainId> {
    if RMRR_POLICY_INCOMPLETE.load(Ordering::Acquire) {
        return None;
    }
    match RMRR_RESERVED_DEVICES.read().get(&device_key(device)) {
        Some(RmrrDevicePolicy::MappedDomain(id)) => Some(*id),
        _ => None,
    }
}

/// Returns `true` if `domain_id` belongs to a firmware RMRR device (or if RMRR
/// policy tracking failed closed), preventing unrelated devices from attaching
/// to or mutating an isolated RMRR domain.
pub fn is_rmrr_domain(domain_id: DomainId) -> bool {
    if RMRR_POLICY_INCOMPLETE.load(Ordering::Acquire) {
        return true;
    }
    RMRR_RESERVED_DEVICES
        .read()
        .values()
        .any(|policy| matches!(policy, RmrrDevicePolicy::MappedDomain(id) if *id == domain_id))
}

/// Validate a single firmware RMRR entry and return its strictly 4 KiB
/// page-aligned `(base, size)` pair when safe to identity-map.
///
/// Unaligned base or limit addresses are rejected fail-closed rather than
/// rounded outward, preventing a device from gaining writable DMA to adjacent
/// memory outside the firmware-declared region.
fn validate_rmrr_range(rmrr: &dmar::RmrrEntry, max_phys_addr: u64) -> Option<(u64, usize)> {
    let raw_size = rmrr.checked_size()?;
    if raw_size == 0 {
        return None;
    }
    let page_mask = (domain::IOMMU_PAGE_SIZE as u64) - 1;
    let base = rmrr.base();
    let limit = rmrr.limit();
    if (base & page_mask) != 0 || (limit & page_mask) != page_mask {
        return None;
    }
    if base == 0 {
        return None;
    }
    let end_excl = limit.checked_add(1)?;
    let size_u64 = end_excl.checked_sub(base)?;
    if size_u64 == 0 || size_u64 > MAX_RMRR_RANGE_BYTES || end_excl > max_phys_addr {
        return None;
    }
    let size = usize::try_from(size_u64).ok()?;
    Some((base, size))
}

/// Operations supplied to [`apply_rmrr_plan`] for mapping/attaching valid RMRR
/// entries and rolling back previously attached pre-translation domains on failure.
trait RmrrPlanOps {
    fn map_and_attach(
        &mut self,
        pci_dev: PciDeviceId,
        base: u64,
        size: usize,
        existing_domain: Option<DomainId>,
    ) -> IommuResult<DomainId>;

    fn rollback_device(&mut self, pci_dev: PciDeviceId, domain_id: DomainId) -> IommuResult<()>;
}

/// Resolve and apply every DMAR RMRR entry before `enable_translation()`.
///
/// Uses a two-pass fail-closed protocol:
/// - **Pass 0** pre-reserves every scoped PCI endpoint in `rmrr_devices` and
///   pre-blocks any device referenced by an invalid RMRR range before any
///   hardware context or domain is created. An allocation failure in Pass 0
///   returns `Err(IommuError::PageTableAllocFailed)` immediately with zero
///   hardware mutations so no RMRR device can escape `RMRR_RESERVED_DEVICES`.
/// - **Pass 1** maps and attaches valid ranges, using infallible in-place
///   policy updates (`get_mut`). If a subsequent RMRR entry for an already
///   attached device fails, `ops.rollback_device` detaches its pre-translation
///   context and tears down its domain before latching `InvalidRangeBlocked`
///   (if rollback itself fails, returns `Err` to abort IOMMU boot fail-closed).
fn apply_rmrr_plan<O: RmrrPlanOps>(
    dmar: &DmarTable,
    max_phys_addr: u64,
    rmrr_devices: &mut AdmittedMap<DeviceKey, RmrrDevicePolicy>,
    ops: &mut O,
) -> IommuResult<(usize, usize)> {
    // Pass 0: validate every RMRR entry, pre-insert every scoped device key
    // into `rmrr_devices`, and pre-latch `InvalidRangeBlocked` on any device
    // covered by an invalid range before creating any domain or context entry.
    for rmrr in dmar.rmrr_iter() {
        let valid_range = validate_rmrr_range(rmrr, max_phys_addr);
        if valid_range.is_none() {
            klog!(
                Warn,
                "[IOMMU] Rejecting invalid RMRR range {:#x}-{:#x} (segment {}); blocking scoped devices",
                rmrr.base(),
                rmrr.limit(),
                rmrr.segment()
            );
        }

        for scope in rmrr.device_scopes() {
            if scope.scope_type != dmar::DeviceScopeType::PciEndpoint {
                klog!(
                    Error,
                    "[IOMMU] Unsupported non-endpoint RMRR scope {:?} on segment {}; failing closed",
                    scope.scope_type,
                    rmrr.segment()
                );
                return Err(IommuError::InvalidDmar);
            }
            let Some((bus, dev, func)) = scope.resolve_target_bdf(rmrr.segment()) else {
                klog!(
                    Error,
                    "[IOMMU] Unable to resolve RMRR endpoint scope on segment {} start_bus={:#x}; failing closed",
                    rmrr.segment(),
                    scope.start_bus
                );
                return Err(IommuError::InvalidDmar);
            };
            let pci_dev = PciDeviceId::new(rmrr.segment(), bus, dev, func);
            let key = device_key(&pci_dev);

            if valid_range.is_none() {
                if let Some(slot) = rmrr_devices.get_mut(&key) {
                    *slot = RmrrDevicePolicy::InvalidRangeBlocked;
                } else {
                    rmrr_devices
                        .try_insert(key, RmrrDevicePolicy::InvalidRangeBlocked)
                        .map_err(|_| IommuError::PageTableAllocFailed)?;
                }
            } else if !rmrr_devices.contains_key(&key) {
                rmrr_devices
                    .try_insert(key, RmrrDevicePolicy::Pending)
                    .map_err(|_| IommuError::PageTableAllocFailed)?;
            }
        }
    }

    // Pass 1: map and attach valid RMRR entries for non-blocked devices.
    // Every scoped key already exists in `rmrr_devices`, so all policy updates
    // below are infallible in-place mutations.
    for rmrr in dmar.rmrr_iter() {
        let Some((base, size)) = validate_rmrr_range(rmrr, max_phys_addr) else {
            continue;
        };

        for scope in rmrr.device_scopes() {
            if scope.scope_type != dmar::DeviceScopeType::PciEndpoint {
                return Err(IommuError::InvalidDmar);
            }
            let Some((bus, dev, func)) = scope.resolve_target_bdf(rmrr.segment()) else {
                return Err(IommuError::InvalidDmar);
            };
            let pci_dev = PciDeviceId::new(rmrr.segment(), bus, dev, func);
            let key = device_key(&pci_dev);

            let existing = rmrr_devices
                .get(&key)
                .copied()
                .unwrap_or(RmrrDevicePolicy::InvalidRangeBlocked);
            if matches!(existing, RmrrDevicePolicy::InvalidRangeBlocked) {
                continue;
            }
            let existing_domain = match existing {
                RmrrDevicePolicy::MappedDomain(id) => Some(id),
                RmrrDevicePolicy::Pending => None,
                RmrrDevicePolicy::InvalidRangeBlocked => unreachable!(),
            };

            match ops.map_and_attach(pci_dev, base, size, existing_domain) {
                Ok(domain_id) => {
                    if let Some(slot) = rmrr_devices.get_mut(&key) {
                        *slot = RmrrDevicePolicy::MappedDomain(domain_id);
                    }
                }
                Err(e) => {
                    klog!(
                        Warn,
                        "[IOMMU] RMRR setup failed for {:02x}:{:02x}.{} ({:#x}+{:#x}): {:?}; rolling back and blocking device",
                        pci_dev.bus,
                        pci_dev.device,
                        pci_dev.function,
                        base,
                        size,
                        e
                    );
                    if let Some(prev_domain_id) = existing_domain {
                        ops.rollback_device(pci_dev, prev_domain_id)?;
                    }
                    if let Some(slot) = rmrr_devices.get_mut(&key) {
                        *slot = RmrrDevicePolicy::InvalidRangeBlocked;
                    }
                }
            }
        }
    }

    let mut mapped_devices = 0usize;
    let mut blocked_devices = 0usize;
    for policy in rmrr_devices.values_mut() {
        match *policy {
            RmrrDevicePolicy::MappedDomain(_) => mapped_devices += 1,
            RmrrDevicePolicy::InvalidRangeBlocked => blocked_devices += 1,
            RmrrDevicePolicy::Pending => {
                *policy = RmrrDevicePolicy::InvalidRangeBlocked;
                blocked_devices += 1;
            }
        }
    }

    Ok((mapped_devices, blocked_devices))
}

/// Allocate isolated per-device RMRR page-table domains, identity-map each
/// validated RMRR range, and install context entries BEFORE `enable_translation()`.
fn setup_rmrr_regions(dmar: &DmarTable, common_agaw: u8) -> IommuResult<()> {
    if dmar.rmrr_count() == 0 {
        return Ok(());
    }
    let haw = dmar.host_address_width().min(common_agaw);
    let max_phys_addr = if haw >= 64 { u64::MAX } else { 1u64 << haw };

    let units = IOMMU_UNITS.read();
    let mut domains = DOMAINS.write();
    let mut rmrr_devices = RMRR_RESERVED_DEVICES.write();

    struct LiveRmrrOps<'a> {
        units: &'a [Arc<VtdUnit>],
        domains: &'a mut AdmittedVec<Arc<Domain>>,
        common_agaw: u8,
    }

    impl RmrrPlanOps for LiveRmrrOps<'_> {
        fn map_and_attach(
            &mut self,
            pci_dev: PciDeviceId,
            base: u64,
            size: usize,
            existing_domain: Option<DomainId>,
        ) -> IommuResult<DomainId> {
            if let Some(domain_id) = existing_domain {
                let domain = self
                    .domains
                    .iter()
                    .find(|d| d.id() == domain_id)
                    .cloned()
                    .ok_or(IommuError::DomainNotFound)?;
                domain.map_range(base, base, size, true)?;
                return Ok(domain_id);
            }

            let unit =
                find_unit_for_device(self.units, &pci_dev).ok_or(IommuError::DeviceNotFound)?;
            if self.domains.len() >= MAX_DOMAINS {
                return Err(IommuError::TooManyDomains);
            }
            self.domains
                .try_reserve(1)
                .map_err(|_| IommuError::PageTableAllocFailed)?;

            let id = NEXT_DOMAIN_ID.fetch_add(1, Ordering::SeqCst) as DomainId;
            if id == KERNEL_DOMAIN_ID || self.domains.iter().any(|d| d.id() == id) {
                return Err(IommuError::TooManyDomains);
            }

            let domain = Domain::new_paged_with_agaw(id, self.common_agaw)?;
            domain.ensure_page_table_root()?;
            domain.map_range(base, base, size, true)?;
            let domain = domain.try_into_arc()?;

            unit.attach_device_pre_translation(&pci_dev, &domain)?;
            if self.domains.push_reserved(domain).is_err() {
                let _ = unit.detach_device_pre_translation(&pci_dev, id);
                return Err(IommuError::HardwareInitFailed);
            }

            klog!(
                Info,
                "[IOMMU]   RMRR mapped {:02x}:{:02x}.{} -> isolated domain {} ({:#x}+{:#x})",
                pci_dev.bus,
                pci_dev.device,
                pci_dev.function,
                id,
                base,
                size
            );
            Ok(id)
        }

        fn rollback_device(
            &mut self,
            pci_dev: PciDeviceId,
            prev_domain_id: DomainId,
        ) -> IommuResult<()> {
            let unit =
                find_unit_for_device(self.units, &pci_dev).ok_or(IommuError::DeviceNotFound)?;
            unit.detach_device_pre_translation(&pci_dev, prev_domain_id)?;
            self.domains.retain(|d| d.id() != prev_domain_id);
            Ok(())
        }
    }

    let mut ops = LiveRmrrOps {
        units: units.as_slice(),
        domains: &mut domains,
        common_agaw,
    };
    let result = apply_rmrr_plan(dmar, max_phys_addr, &mut rmrr_devices, &mut ops);

    match result {
        Ok((mapped, blocked)) => {
            if mapped > 0 || blocked > 0 {
                klog!(
                    Info,
                    "[IOMMU] RMRR pre-translation setup complete: {} mapped, {} blocked",
                    mapped,
                    blocked
                );
            }
            Ok(())
        }
        Err(e) => {
            RMRR_POLICY_INCOMPLETE.store(true, Ordering::SeqCst);
            klog!(
                Error,
                "[IOMMU] RMRR pre-translation setup failed closed: {:?}",
                e
            );
            Err(e)
        }
    }
}

/// Device-to-IRTE tracking for VM passthrough.
/// Key: (segment, bus, device, function), value: domain/IRTE plus detach phase.
type DeviceKey = (u16, u8, u8, u8);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VmDeviceAssignment {
    domain_id: DomainId,
    irte_index: usize,
    device_detached: bool,
}

static VM_DEVICE_IRTES: Lazy<Mutex<AdmittedMap<DeviceKey, VmDeviceAssignment>>> =
    Lazy::new(|| Mutex::new(AdmittedMap::new(HeapClass::Device)));

// ============================================================================
// Types
// ============================================================================

/// PCI device identifier (bus:device.function).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciDeviceId {
    /// PCI segment (usually 0).
    pub segment: u16,
    /// PCI bus number (0-255).
    pub bus: u8,
    /// PCI device number (0-31).
    pub device: u8,
    /// PCI function number (0-7).
    pub function: u8,
}

impl PciDeviceId {
    /// Create a new PCI device ID.
    pub const fn new(segment: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            segment,
            bus,
            device,
            function,
        }
    }

    /// Create from bus/device/function (segment 0).
    pub const fn from_bdf(bus: u8, device: u8, function: u8) -> Self {
        Self::new(0, bus, device, function)
    }

    /// Convert to source ID format for context table indexing.
    /// Source ID = (bus << 8) | (device << 3) | function
    pub const fn source_id(&self) -> u16 {
        ((self.bus as u16) << 8) | ((self.device as u16) << 3) | (self.function as u16)
    }
}

/// IOMMU operation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IommuError {
    /// IOMMU hardware not available.
    NotAvailable,
    /// IOMMU not initialized.
    NotInitialized,
    /// ACPI DMAR table not found.
    NoDmarTable,
    /// Invalid DMAR table structure.
    InvalidDmar,
    /// Too many IOMMU units.
    TooManyUnits,
    /// Domain limit exceeded.
    TooManyDomains,
    /// Device not found in any IOMMU scope.
    DeviceNotFound,
    /// Domain not found in registry.
    DomainNotFound,
    /// Device not attached to the specified domain.
    DeviceNotAttached,
    /// Device already attached to a domain.
    DeviceAlreadyAttached,
    /// Invalid address range.
    InvalidRange,
    /// Page table allocation failed.
    PageTableAllocFailed,
    /// Hardware initialization failed.
    HardwareInitFailed,
    /// DMA fault occurred.
    DmaFault,
    /// Permission denied.
    PermissionDenied,
    /// Sticky cache poison observed before a new mapping mutated any state.
    CachePoisonedPreMutation,
    /// Non-blocking IRQ-side operation must be retried later.
    WouldBlock,
    /// VM domains require the assignment transaction API.
    VmDomainRequiresTransaction,
}

/// Result type for IOMMU operations.
pub type IommuResult<T> = Result<T, IommuError>;

mod init_state;
use init_state::InitPublicationPhase;
pub use init_state::{
    raw_pci_dma_policy, should_poll_iommu_faults, IOMMU_FAULT_POLL_INTERVAL_TICKS,
};

fn install_fail_closed_dma_hooks() -> IommuResult<()> {
    mm::dma::register_iommu_ops(mm::dma::IommuOps {
        kernel_domain_id: KERNEL_DOMAIN_ID,
        map_range: dma_map_range_hook,
        unmap_range: dma_unmap_range_hook,
    })
    .map_err(|_| IommuError::HardwareInitFailed)?;
    if mm::dma::iommu_ops_registered() {
        Ok(())
    } else {
        Err(IommuError::HardwareInitFailed)
    }
}

fn publish_fault_unit_snapshot(units: &[Arc<VtdUnit>]) -> IommuResult<usize> {
    if units.len() > MAX_IOMMU_UNITS || FAULT_UNIT_COUNT.load(Ordering::Acquire) != 0 {
        return Err(IommuError::HardwareInitFailed);
    }
    let published = units.len();
    if published == 0 || units.iter().any(|unit| !unit.translation_enabled()) {
        return Err(IommuError::HardwareInitFailed);
    }
    for (slot, unit) in FAULT_UNIT_PTRS.iter().zip(units) {
        slot.store(Arc::as_ptr(unit).cast_mut(), Ordering::Relaxed);
    }
    // Release publishes every preceding pointer store. Readers acquire the
    // count before dereferencing any slot.
    FAULT_UNIT_COUNT.store(published, Ordering::Release);
    Ok(published)
}

/// Register only permanently retained units. Each slot is independently
/// visible to crash shutdown, even before the IRQ view is published.
fn publish_shutdown_units(units: &[Arc<VtdUnit>]) {
    for (slot, unit) in SHUTDOWN_UNIT_PTRS.iter().zip(units) {
        slot.store(Arc::as_ptr(unit).cast_mut(), Ordering::Release);
    }
    SHUTDOWN_UNITS_COMPLETE.store(true, Ordering::Release);
}

/// Boot preflight for terminal kexec VT-d shutdown.
///
/// Verifies that every published VT-d unit can be quiesced cleanly:
/// - fails closed if IOMMU initialization failed or is incomplete without a
///   complete shutdown registry;
/// - fails closed if any unit has an ambiguous prior GCMD state;
/// - for nonzero PCI segments, requires `segment_fully_mapped(unit.segment())`
///   to prove full `0..=255` permanent ECAM coverage before arming those units
///   for terminal kexec shutdown (which only runs after `quiesce_pci_bus_masters`
///   succeeds).
///
/// Two-pass: no unit is armed unless every published unit passes preflight.
pub fn kexec_prepare_ecam_segments(mut segment_fully_mapped: impl FnMut(u16) -> bool) -> bool {
    if IOMMU_INIT_FAILED.load(Ordering::Acquire) || IOMMU_INIT_IN_PROGRESS.load(Ordering::Acquire) {
        return false;
    }
    for slot in &SHUTDOWN_UNIT_PTRS {
        // SAFETY: shutdown pointers are permanently retained for this boot.
        if let Some(unit) = unsafe { slot.load(Ordering::Acquire).as_ref() } {
            if unit.is_gcmd_ambiguous() || unit.has_unowned_active_qi() {
                return false;
            }
            if unit.segment() != 0 && !segment_fully_mapped(unit.segment()) {
                return false;
            }
        }
    }
    for slot in &SHUTDOWN_UNIT_PTRS {
        // SAFETY: shutdown pointers are permanently retained for this boot.
        if let Some(unit) = unsafe { slot.load(Ordering::Acquire).as_ref() } {
            if unit.segment() != 0 {
                unit.allow_kexec_nonzero_segment_shutdown();
            }
        }
    }
    true
}

/// Best-effort terminal shutdown for kexec, including partial initialization.
/// The C symbol lets the architecture trampoline call this kernel-linked crate
/// without introducing a dependency from arch.
///
/// Returns `true` iff every registered VT-d unit was verified quiesced (all
/// active engines disabled, owned QI wait completed, and segment DMA quiesced).
/// Attempts every unit without short-circuiting so a failure on one unit does
/// not leave other units active. If IOMMU initialization failed or is still in
/// progress without a complete shutdown registry, returns `false` fail-closed.
///
/// # Safety
/// Other CPUs must be halted, interrupts disabled and PCI DMA quiesced.
/// The caller must not resume kernel execution or release the retained tables.
#[export_name = "nilix_iommu_shutdown"]
pub unsafe extern "C" fn shutdown() -> bool {
    let complete = SHUTDOWN_UNITS_COMPLETE.load(Ordering::Acquire);
    let mut all_quiesced = complete
        || (!IOMMU_INIT_FAILED.load(Ordering::Acquire)
            && !IOMMU_INIT_IN_PROGRESS.load(Ordering::Acquire));
    for slot in &SHUTDOWN_UNIT_PTRS {
        // SAFETY: these pointers are published only once the units are pinned
        // for the remainder of this boot. Avoid even lazy registry locks here.
        if let Some(unit) = unsafe { slot.load(Ordering::Acquire).as_ref() } {
            if !unit.shutdown() {
                all_quiesced = false;
            }
        }
    }
    all_quiesced
}

#[inline]
fn fault_unit(index: usize) -> Option<&'static VtdUnit> {
    if index >= FAULT_UNIT_COUNT.load(Ordering::Acquire) {
        return None;
    }
    let ptr = FAULT_UNIT_PTRS[index].load(Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: the pointer is published only from an Arc retained permanently
    // in IOMMU_UNITS; that registry never removes units after initialization.
    Some(unsafe { &*ptr })
}

// ============================================================================
// Public API
// ============================================================================

/// Initialize the IOMMU subsystem.
///
/// This function:
/// 1. Closes the DMA allocator's legacy gate
/// 2. Parses the ACPI DMAR table and installs fail-closed hooks when present
/// 3. Initializes each VT-d unit and the kernel translation domain
/// 4. Enables translation and publishes the fault-capture snapshot
/// 5. Atomically commits allocator/core readiness, then INIT_DONE
///
/// # Returns
///
/// * `Ok(count)` - Number of IOMMU units initialized
/// * `Err(IommuError)` - Initialization failed
///
/// # Note
///
/// This should be called early in boot, before PCI devices are initialized.
/// If IOMMU is not available, the kernel can still operate in bypass mode.
#[inline(never)]
pub fn init(rsdp_phys: u64) -> IommuResult<u32> {
    if IOMMU_INIT_DONE.load(Ordering::Acquire) || IOMMU_INIT_FAILED.load(Ordering::Acquire) {
        return Err(IommuError::NotInitialized);
    }
    if IOMMU_INIT_IN_PROGRESS
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(IommuError::NotInitialized);
    }

    // close the entire public init window before firmware parsing.
    // DMA allocation rejects while Probing and rechecks under the same gate
    // after physical allocation, so no in-flight legacy buffer can cross into
    // a present or malformed-IOMMU initialization attempt.
    if mm::dma::begin_iommu_probe().is_err() {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        IOMMU_INIT_IN_PROGRESS.store(false, Ordering::Release);
        return Err(IommuError::HardwareInitFailed);
    }

    let result = match init_attempt(rsdp_phys) {
        Ok(count) => {
            let committed = mm::dma::commit_iommu_probe(|| {
                // The DMA gate remains Probing while core readiness publishes;
                // allocator-visible Active is the final edge under that gate.
                IOMMU_UNIT_COUNT.store(count, Ordering::SeqCst);
                IOMMU_ENABLED.store(true, Ordering::SeqCst);
            });
            if committed.is_err() {
                mm::dma::fail_iommu_probe();
                IOMMU_ENABLED.store(false, Ordering::SeqCst);
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                Err(IommuError::HardwareInitFailed)
            } else {
                IOMMU_INIT_DONE.store(true, Ordering::SeqCst);
                kprintln!("[IOMMU] Initialized {} IOMMU units", count);
                Ok(count)
            }
        }
        Err(IommuError::NoDmarTable) => {
            if mm::dma::finish_iommu_probe_without_hardware().is_err() {
                mm::dma::fail_iommu_probe();
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                Err(IommuError::HardwareInitFailed)
            } else {
                IOMMU_INIT_DONE.store(true, Ordering::SeqCst);
                Err(IommuError::NoDmarTable)
            }
        }
        Err(error) => {
            mm::dma::fail_iommu_probe();
            IOMMU_ENABLED.store(false, Ordering::SeqCst);
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            Err(error)
        }
    };
    IOMMU_INIT_IN_PROGRESS.store(false, Ordering::Release);
    result
}

fn init_attempt(rsdp_phys: u64) -> IommuResult<u32> {
    // Prevent double init and fail closed after a previous failure.
    // Check both flags with Acquire ordering to ensure visibility.
    if IOMMU_INIT_DONE.load(Ordering::Acquire) || IOMMU_INIT_FAILED.load(Ordering::Acquire) {
        return Err(IommuError::NotInitialized);
    }

    klog_always!("[IOMMU] Initializing IOMMU subsystem...");

    // Parse ACPI DMAR table
    let dmar = match dmar::parse_dmar_table(rsdp_phys) {
        Ok(d) => d,
        Err(DmarError::NotFound) => {
            klog_always!("[IOMMU] No DMAR table found - IOMMU not available");
            // NOTE: No IOMMU hardware present - allow legacy bypass.
            // The outer single-writer wrapper publishes INIT_DONE after this
            // attempt has completely returned.
            return Err(IommuError::NoDmarTable);
        }
        Err(e) => {
            klog!(Error, "[IOMMU] DMAR table parse error: {:?}", e);
            // DMAR exists but parse failed - fail-closed
            let hooks_ready = install_fail_closed_dma_hooks().is_ok();
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return if hooks_ready {
                Err(IommuError::InvalidDmar)
            } else {
                Err(IommuError::HardwareInitFailed)
            };
        }
    };

    let mut publication_phase = InitPublicationPhase::PrivateReady;

    // A valid DMAR table commits the boot to fail-closed DMA.
    // Install hooks before any fallible unit/domain construction so a racing
    // allocator cannot take the legacy no-hook path after hardware presence is
    // established. No-DMAR returns above and deliberately retains legacy mode.
    if install_fail_closed_dma_hooks().is_err() {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        return Err(IommuError::HardwareInitFailed);
    }
    publication_phase = match publication_phase.after_dma_hooks() {
        Some(phase) => phase,
        None => {
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
    };

    klog!(
        Info,
        "[IOMMU] DMAR table found: {} DRHD units, {} RMRR regions",
        dmar.drhd_count(),
        dmar.rmrr_count()
    );

    // Check if interrupt remapping is required by platform
    let ir_required = dmar.interrupt_remap_required();
    if ir_required {
        klog_always!("[IOMMU]   Interrupt remapping required by platform");
    }

    // RMRR regions (if any) are validated and identity-mapped into isolated
    // per-RMRR domains by `setup_rmrr_regions()` strictly before any unit
    // enables DMA translation (`iommu-8`).

    // Initialize each DRHD (DMA Remapping Hardware Unit)
    if dmar.drhd_count() == 0 || dmar.drhd_count() > MAX_IOMMU_UNITS {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        return Err(IommuError::HardwareInitFailed);
    }
    let mut units = IOMMU_UNITS.write();
    units.try_reserve_exact(dmar.drhd_count()).map_err(|_| {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        IommuError::PageTableAllocFailed
    })?;
    let mut count = 0u32;

    // Phase 1: construct and validate every VT-d unit before enabling any
    // hardware state (such as interrupt remapping) so an incompatible unit
    // cannot leave earlier units with active IR tables on failure.
    for drhd in dmar.drhd_iter() {
        match VtdUnit::try_new_arc(drhd) {
            Ok(unit) => {
                if let Err(_unit) = units.push_reserved(unit) {
                    IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                    return Err(IommuError::HardwareInitFailed);
                }
                count += 1;
            }
            Err(e) => {
                klog!(
                    Error,
                    "[IOMMU]   Failed to initialize unit at {:#x}: {:?}",
                    drhd.register_base(),
                    e
                );
                units.clear();
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                return Err(IommuError::HardwareInitFailed);
            }
        }
    }

    if count as usize != dmar.drhd_count() {
        klog!(Error, "[IOMMU] Incomplete DRHD construction");
        // Mark init as failed to prevent bypass
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        return Err(IommuError::HardwareInitFailed);
    }

    // Select a common AGAW (address width) supported by all units before
    // mutating any unit's interrupt-remapping registers.
    // Prefer 48-bit (4-level) when available, fall back to 39-bit (3-level).
    // CAP.SAGAW bits use the context AW encoding: bit 1 = 39, bit 2 = 48.
    // Domain implements only those two widths; do not select an unsupported one.
    let kernel_domain_agaw = {
        match vtd::register_window::common_kernel_address_width(
            units.iter().map(|unit| unit.supported_agaw()),
        ) {
            Some(width) => width,
            None => {
                klog!(Error, "[IOMMU] No common AGAW supported across all units");
                units.clear();
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                return Err(IommuError::HardwareInitFailed);
            }
        }
    };
    COMMON_DOMAIN_AGAW.store(kernel_domain_agaw, Ordering::Release);

    // Validate every unit before taking ownership of any inherited hardware.
    for (idx, unit) in units.iter().enumerate() {
        if let Err(e) = unit.preflight_interrupt_remapping(ir_required) {
            klog!(
                Error,
                "[IOMMU] Unit {} failed IR/QI preflight check: {:?}",
                idx,
                e
            );
            units.clear();
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
    }

    // From here even failed init retains all units. Register them for
    // shutdown before takeover, leaving the fault snapshot unpublished.
    publish_shutdown_units(units.as_slice());
    for (idx, unit) in units.iter().enumerate() {
        if let Err(error) = unit.take_over() {
            klog!(Error, "[IOMMU] Unit {} takeover failed: {:?}", idx, error);
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
    }

    // Phase 2: enable interrupt remapping only after all units are constructed
    // and share a supported kernel domain address width.
    for (idx, (unit, drhd)) in units.iter().zip(dmar.drhd_iter()).enumerate() {
        match unit.setup_interrupt_remapping(ir_required) {
            Ok(enabled) => {
                if enabled {
                    klog!(
                        Info,
                        "[IOMMU]   Unit {}: base={:#x}, segment={}, IR=enabled",
                        idx,
                        drhd.register_base(),
                        drhd.segment()
                    );
                } else {
                    klog!(
                        Info,
                        "[IOMMU]   Unit {}: base={:#x}, segment={}, IR=disabled",
                        idx,
                        drhd.register_base(),
                        drhd.segment()
                    );
                }
            }
            Err(e) => {
                klog!(Error, "[IOMMU] Unit {} IR setup failed: {:?}", idx, e);
                // All units are already retained in `units` so any live QI/IR
                // hardware allocations remain pinned for the life of the boot.
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                return Err(IommuError::HardwareInitFailed);
            }
        }
    }

    drop(units);

    // Use a translated (page-table) kernel domain instead of
    // identity/pass-through. This ensures devices can only DMA to explicitly
    // mapped physical memory, preventing unrestricted access to all of RAM.
    //
    // ON-DEMAND MAPPING: Unlike the previous implementation that pre-mapped
    // 0-1GiB, we now use fully on-demand mapping. DMA buffers are mapped
    // individually when allocated via mm::dma::alloc_dma_buffer().
    // This provides stricter isolation - devices can only access memory
    // that has been explicitly allocated for DMA.
    let mut domains = DOMAINS.write();
    domains
        .try_reserve(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;
    let kernel_domain =
        Domain::new_paged_with_agaw(KERNEL_DOMAIN_ID, kernel_domain_agaw)?.try_into_arc()?;

    // Ensure the SLPT root exists before attaching devices.
    // With on-demand mappings, the kernel domain has no initial mappings,
    // but attach_device() requires a valid SLPT root (fail-closed if missing).
    kernel_domain.ensure_page_table_root()?;

    klog!(
        Info,
        "[IOMMU] Kernel domain 0: page-table (AGAW={}-bit, on-demand mappings)",
        kernel_domain_agaw
    );

    domains
        .push_reserved(kernel_domain)
        .map_err(|_| IommuError::HardwareInitFailed)?;
    drop(domains);

    // Handle RMRR (Reserved Memory Region Reporting) strictly BEFORE enabling
    // translation so firmware-managed devices reach only their declared regions.
    if let Err(e) = setup_rmrr_regions(&dmar, kernel_domain_agaw) {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        return Err(e);
    }

    // Enable translation only after fail-closed hooks are present. Allocations
    // remain rejected until every remaining prepare step succeeds.
    let translation_success_count = {
        let units = IOMMU_UNITS.read();
        let mut success = 0u32;
        for (i, unit) in units.iter().enumerate() {
            if let Err(e) = unit.enable_translation() {
                klog!(
                    Error,
                    "[IOMMU] Failed to enable translation on unit {}: {:?}",
                    i,
                    e
                );
                // Earlier units or this ambiguous command may still be active.
                // Retain all units/domain tables; never free, disable or retry
                // here. The outer wrapper publishes sticky DMA Failed.
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                return Err(IommuError::HardwareInitFailed);
            } else {
                klog_always!("[IOMMU]   Unit {} translation enabled", i);
                success += 1;
            }
        }
        success
    };

    publication_phase = match publication_phase.after_translation(
        dmar.drhd_count(),
        count as usize,
        translation_success_count as usize,
    ) {
        Some(phase) => phase,
        None => {
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
    };

    // Prepare the immutable lock-free IRQ view only after unit construction and
    // translation setup are complete. Public readiness remains false here.
    {
        let units = IOMMU_UNITS.read();
        let active = units
            .iter()
            .filter(|unit| unit.translation_enabled())
            .count();
        if active != translation_success_count as usize {
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
        match publish_fault_unit_snapshot(units.as_slice()) {
            Ok(published) if published == active => {}
            Ok(_) | Err(_) => {
                IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
                return Err(IommuError::HardwareInitFailed);
            }
        }
    }

    publication_phase = match publication_phase.after_fault_snapshot() {
        Some(phase) => phase,
        None => {
            IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
            return Err(IommuError::HardwareInitFailed);
        }
    };

    if !publication_phase.may_commit_ready() {
        IOMMU_INIT_FAILED.store(true, Ordering::SeqCst);
        return Err(IommuError::HardwareInitFailed);
    }

    // The outer wrapper commits UNIT_COUNT/ENABLED and the DMA Active edge
    // under one allocation gate, then publishes INIT_DONE last.
    Ok(count)
}

/// Check if IOMMU is available and enabled.
///
/// Readiness is published only after the complete discovered unit set initializes.
/// At runtime, at least one retained unit must still have translation active.
#[inline]
pub fn is_enabled() -> bool {
    if !IOMMU_ENABLED.load(Ordering::Acquire) {
        return false;
    }

    // Verify at least one unit has translation enabled
    let units = IOMMU_UNITS.read();
    units.iter().any(|u| u.translation_enabled())
}

/// Check if IOMMU initialization has been attempted.
#[inline]
pub fn init_done() -> bool {
    IOMMU_INIT_DONE.load(Ordering::Acquire)
}

/// Get the number of IOMMU units.
#[inline]
pub fn unit_count() -> u32 {
    IOMMU_UNIT_COUNT.load(Ordering::Acquire)
}

/// Ensure IOMMU hardware is present and translation is active.
///
/// If VT-d units exist but translation is still disabled, return an error to
/// fail closed instead of silently bypassing DMA isolation.
///
/// # R90-1 FIX
///
/// Also checks IOMMU_INIT_FAILED to prevent DMA bypass after init failure.
///
/// # R94-14 FIX: Fail-Closed on Missing IOMMU
///
/// Previously, this function returned Ok(()) when no IOMMU hardware was present,
/// silently allowing unprotected DMA. Now returns `NotAvailable` to force callers
/// to explicitly acknowledge the lack of DMA isolation.
fn ensure_iommu_ready() -> IommuResult<()> {
    // Fail closed if init has failed
    if IOMMU_INIT_FAILED.load(Ordering::Acquire) {
        return Err(IommuError::NotInitialized);
    }

    if is_enabled() {
        return Ok(());
    }

    // If hardware exists but translation not enabled, fail closed
    if IOMMU_UNIT_COUNT.load(Ordering::Acquire) > 0 {
        return Err(IommuError::NotInitialized);
    }

    // No IOMMU hardware present - fail closed instead of silent bypass.
    // Callers must explicitly handle the NotAvailable case if they want to proceed
    // without DMA isolation (e.g., on legacy hardware or VMs without IOMMU).
    Err(IommuError::NotAvailable)
}

/// Attach a PCI device to the default kernel domain.
///
/// This must be called before enabling bus mastering on the device.
///
/// # Arguments
///
/// * `device` - PCI device identifier
///
/// # Returns
///
/// * `Ok(())` - Device successfully attached to IOMMU
/// * `Err(IommuError::NotAvailable)` - No IOMMU hardware present
/// * `Err(IommuError)` - Other attachment failures
///
/// # R94-14 FIX: Explicit IOMMU Availability Signaling
///
/// When no IOMMU hardware is present, this function now returns
/// `Err(IommuError::NotAvailable)` instead of silently returning `Ok(())`.
/// This forces callers to explicitly acknowledge that DMA isolation is not
/// available and decide whether to proceed without it.
///
/// Callers should handle `NotAvailable` specially:
/// - For security-critical systems: reject the device
/// - For legacy/development systems: log a warning and proceed
/// Resolve the PCIe requester-ID alias group key for `device`, if it sits
/// behind a conventional PCI-to-PCI bridge or a non-ACS PCIe-to-PCI bridge
/// that aliases requester IDs. Root-bus endpoints (`bus == 0`) always return
/// `None` and receive their own dedicated domain.
fn resolve_host_alias_group_key(device: &PciDeviceId) -> Option<u32> {
    if device.bus == 0 || device.segment != 0 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let _pci_lock = PCI_CONFIG_LOCK.lock();
            let read32 = |bus: u8, dev: u8, func: u8, off: u8| -> u32 {
                let addr = (1u32 << 31)
                    | ((bus as u32) << 16)
                    | ((dev as u32) << 11)
                    | ((func as u32) << 8)
                    | ((off as u32) & 0xFC);
                unsafe {
                    let mut a = x86_64::instructions::port::Port::<u32>::new(PCI_CONFIG_ADDRESS);
                    let mut d = x86_64::instructions::port::Port::<u32>::new(PCI_CONFIG_DATA);
                    a.write(addr);
                    d.read()
                }
            };
            for b in 0..device.bus {
                for d in 0u8..32 {
                    let hdr0 = ((read32(b, d, 0, 0x0C) >> 16) & 0xFF) as u8;
                    let max_f = if (hdr0 & 0x80) != 0 { 8 } else { 1 };
                    for f in 0u8..max_f {
                        let vid = (read32(b, d, f, 0x00) & 0xFFFF) as u16;
                        if vid == PCI_VENDOR_INVALID {
                            if f == 0 {
                                break;
                            }
                            continue;
                        }
                        let hdr = ((read32(b, d, f, 0x0C) >> 16) & 0x7F) as u8;
                        let class_rev = read32(b, d, f, 0x08);
                        let class_code = ((class_rev >> 24) & 0xFF) as u8;
                        let subclass = ((class_rev >> 16) & 0xFF) as u8;
                        if hdr != 0x01 || class_code != 0x06 || subclass != 0x04 {
                            continue;
                        }
                        let buses = read32(b, d, f, 0x18);
                        let sec_bus = ((buses >> 8) & 0xFF) as u8;
                        let sub_bus = ((buses >> 16) & 0xFF) as u8;
                        if sec_bus == 0
                            || sub_bus < sec_bus
                            || device.bus < sec_bus
                            || device.bus > sub_bus
                        {
                            continue;
                        }
                        let status = ((read32(b, d, f, 0x04) >> 16) & 0xFFFF) as u16;
                        let mut pcie_root_port = false;
                        if (status & (1 << 4)) != 0 {
                            let mut ptr = (read32(b, d, f, 0x34) & 0xFC) as u8;
                            for _ in 0..48 {
                                if ptr < 0x40 {
                                    break;
                                }
                                let cap = read32(b, d, f, ptr);
                                if (cap & 0xFF) as u8 == 0x10 {
                                    let port_type = ((cap >> 20) & 0x0F) as u8;
                                    // PCIe Root Port (4) preserves distinct endpoint requester IDs;
                                    // conventional / PCIe-to-PCI bridges & non-ACS switches share a group.
                                    pcie_root_port = port_type == 4;
                                    break;
                                }
                                ptr = ((cap >> 8) & 0xFC) as u8;
                            }
                        }
                        if !pcie_root_port {
                            let key = ((device.segment as u32) << 16)
                                | ((b as u32) << 8)
                                | ((d as u32) << 3)
                                | (f as u32);
                            return Some(key);
                        }
                    }
                }
            }
            None
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        None
    }
}

/// Allocate an unused non-kernel `DomainId` within the unit's hardware `CAP.ND`
/// limit, recycling detached domain IDs so repeated attach/detach cycles never
/// exhaust low `CAP.ND` units.
fn allocate_host_domain_id_locked(
    domains: &AdmittedVec<Arc<Domain>>,
    unit_num_domains: u32,
) -> IommuResult<DomainId> {
    let max_did = unit_num_domains.saturating_sub(1).min(u16::MAX as u32) as DomainId;
    if max_did == KERNEL_DOMAIN_ID {
        return Err(IommuError::TooManyDomains);
    }
    let span = max_did as u32;
    let base = NEXT_DOMAIN_ID
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_sub(1)
        % span;
    for offset in 0..span {
        let cand = (((base + offset) % span) + 1) as DomainId;
        if cand != KERNEL_DOMAIN_ID && !domains.iter().any(|d| d.id() == cand) {
            return Ok(cand);
        }
    }
    Err(IommuError::TooManyDomains)
}

/// Reclaim a host-managed isolated domain once no host device references it and
/// all its SLPT mappings have been unmapped. Caller MUST hold `HOST_DOMAIN_OP_LOCK`.
fn cleanup_host_domain_if_unused_locked(domain_id: DomainId) {
    if domain_id == KERNEL_DOMAIN_ID {
        return;
    }
    if !HOST_MANAGED_DOMAINS.lock().contains(&domain_id) {
        return;
    }
    let still_referenced = HOST_DEVICE_DOMAINS
        .lock()
        .values()
        .any(|&did| did == domain_id);
    if still_referenced {
        return;
    }
    HOST_ALIAS_GROUPS.lock().retain(|_, did| *did != domain_id);
    let mut domains = DOMAINS.write();
    let can_reap = domains
        .iter()
        .find(|d| d.id() == domain_id)
        .is_some_and(|d| d.mapping_count() == 0);
    if can_reap {
        domains.retain(|d| d.id() != domain_id);
        drop(domains);
        HOST_MANAGED_DOMAINS.lock().remove(&domain_id);
    }
}

/// Return the isolated IOMMU DMA domain ID currently assigned to `device`, if any.
pub fn device_domain_id(device: PciDeviceId) -> Option<DomainId> {
    HOST_DEVICE_DOMAINS
        .lock()
        .get(&device_key(&device))
        .copied()
}

/// Attach a host PCI device to a dedicated per-device (or non-ACS bridge
/// alias-group) isolated IOMMU DMA domain (`iommu-5`) and return its `DomainId`.
///
/// # Locking
/// Do NOT hold `PCI_CONFIG_LOCK` across this call (secondary-bus alias group
/// discovery may inspect bridge config headers under `PCI_CONFIG_LOCK`).
pub fn attach_device_isolated(device: PciDeviceId) -> IommuResult<DomainId> {
    ensure_iommu_ready()?;
    if is_rmrr_reserved_device(&device) {
        return Err(IommuError::PermissionDenied);
    }

    let key = device_key(&device);
    let unit = resolve_unit(&device)?;
    let alias_key = resolve_host_alias_group_key(&device);

    let _op_guard = HOST_DOMAIN_OP_LOCK.lock();
    if HOST_DEVICE_DOMAINS.lock().contains_key(&key) {
        return Err(IommuError::DeviceAlreadyAttached);
    }

    // Pre-reserve host registry capacity BEFORE hardware attach so post-attach
    // publication cannot fail with OOM.
    HOST_DEVICE_DOMAINS
        .lock()
        .try_reserve(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;

    let existing_alias_domain = alias_key.and_then(|ak| HOST_ALIAS_GROUPS.lock().get(&ak).copied());

    let (domain_id, domain, created_new) = if let Some(did) = existing_alias_domain {
        let dom = DOMAINS
            .read()
            .iter()
            .find(|d| d.id() == did)
            .cloned()
            .ok_or(IommuError::DomainNotFound)?;
        (did, dom, false)
    } else {
        HOST_MANAGED_DOMAINS
            .lock()
            .ensure_capacity_for(1)
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        if alias_key.is_some() {
            HOST_ALIAS_GROUPS
                .lock()
                .try_reserve(1)
                .map_err(|_| IommuError::PageTableAllocFailed)?;
        }
        let mut domains = DOMAINS.write();
        if domains.len() >= MAX_DOMAINS {
            return Err(IommuError::TooManyDomains);
        }
        domains
            .try_reserve(1)
            .map_err(|_| IommuError::PageTableAllocFailed)?;
        let id = allocate_host_domain_id_locked(&domains, unit.num_domains())?;
        let agaw = COMMON_DOMAIN_AGAW.load(Ordering::Acquire);
        let dom = Domain::new_paged_with_agaw(id, agaw)?.try_into_arc()?;
        dom.ensure_page_table_root()?;
        domains
            .push_reserved(Arc::clone(&dom))
            .map_err(|_| IommuError::HardwareInitFailed)?;
        (id, dom, true)
    };

    if let Err(err) = unit.attach_device(&device, &domain) {
        if unit.get_device_domain(device.source_id()) == Some(domain_id) {
            HOST_MANAGED_DOMAINS.lock().remove(&domain_id);
        } else if created_new {
            DOMAINS.write().retain(|d| d.id() != domain_id);
        }
        return Err(err);
    }

    if HOST_DEVICE_DOMAINS
        .lock()
        .insert_unique_reserved(key, domain_id)
        .is_err()
    {
        // Only remove a newly created domain from `DOMAINS` if hardware detach
        // succeeded; if detach failed, unmark `domain_id` from automatic host
        // retirement so `DOMAINS` retains ownership fail-closed for BOTH new
        // and existing alias domains.
        let detached = unit.detach_device(&device, domain_id).is_ok();
        if detached {
            if created_new {
                DOMAINS.write().retain(|d| d.id() != domain_id);
            }
        } else {
            HOST_MANAGED_DOMAINS.lock().remove(&domain_id);
        }
        return Err(IommuError::HardwareInitFailed);
    }
    if created_new {
        let _ = HOST_MANAGED_DOMAINS.lock().insert_reserved(domain_id);
        if let Some(ak) = alias_key {
            let _ = HOST_ALIAS_GROUPS
                .lock()
                .insert_unique_reserved(ak, domain_id);
        }
    }

    kprintln!(
        "[IOMMU] Attached device {:02x}:{:02x}.{} to isolated domain {}",
        device.bus,
        device.device,
        device.function,
        domain_id
    );
    Ok(domain_id)
}

/// Attach a PCI device to an isolated per-device IOMMU domain (`iommu-5`).
///
/// Prefer [`attach_device_isolated`] so callers receive the assigned `DomainId`
/// for `mm::dma::alloc_dma_buffer_for_domain`.
pub fn attach_device(device: PciDeviceId) -> IommuResult<()> {
    attach_device_isolated(device).map(|_| ())
}

/// Attach a PCI device to a specific domain.
///
/// # Arguments
///
/// * `device` - PCI device identifier
/// * `domain_id` - Target domain ID
///
/// # Returns
///
/// * `Ok(())` - Device successfully attached
/// * `Err(IommuError)` - Attachment failed
pub fn attach_device_to_domain(device: PciDeviceId, domain_id: DomainId) -> IommuResult<()> {
    ensure_iommu_ready()?;
    if is_rmrr_reserved_device(&device) || is_rmrr_domain(domain_id) {
        return Err(IommuError::PermissionDenied);
    }
    if VM_DOMAINS.lock().contains_key(&domain_id) {
        return Err(IommuError::VmDomainRequiresTransaction);
    }

    // Find the IOMMU unit responsible for this device (explicit scope before INCLUDE_PCI_ALL)
    let unit = {
        let units = IOMMU_UNITS.read();
        find_unit_for_device(&units, &device).ok_or(IommuError::DeviceNotFound)?
    };

    // Verify translation is enabled on this unit (fail-closed)
    if !unit.translation_enabled() {
        return Err(IommuError::NotInitialized);
    }

    // Get or create domain
    let domain = DOMAINS
        .read()
        .iter()
        .find(|d| d.id() == domain_id)
        .cloned()
        .ok_or(IommuError::DomainNotFound)?;

    // Attach device to domain via the IOMMU unit
    unit.attach_device(&device, &domain)?;

    kprintln!(
        "[IOMMU] Attached device {:02x}:{:02x}.{} to domain {}",
        device.bus,
        device.device,
        device.function,
        domain_id
    );

    Ok(())
}

/// Detach a PCI device from the default kernel domain.
///
/// This disables bus mastering and tears down the device's context entry,
/// preventing any further DMA from the device.
///
/// # Arguments
///
/// * `device` - PCI device identifier
///
/// # Returns
///
/// * `Ok(())` - Device successfully detached
/// * `Err(IommuError)` - Detachment failed
///
/// # Security
///
/// - Bus mastering is disabled before clearing context entry
/// - Context cache and IOTLB are invalidated after detachment
/// - Fail-closed: returns error if device not attached
pub fn detach_device(device: PciDeviceId) -> IommuResult<()> {
    ensure_iommu_ready()?;

    let _op_guard = HOST_DOMAIN_OP_LOCK.lock();
    let key = device_key(&device);
    let assigned_domain = HOST_DEVICE_DOMAINS.lock().get(&key).copied();
    let domain_id = assigned_domain.unwrap_or(KERNEL_DOMAIN_ID);

    detach_from_domain_inner(device, domain_id, false)?;

    if assigned_domain.is_some() {
        HOST_DEVICE_DOMAINS.lock().remove(&key);
        cleanup_host_domain_if_unused_locked(domain_id);
    }

    Ok(())
}

/// True iff `device` is covered by an active VT-d unit with DMA translation
/// enabled, a complete attachment registry, and no attachment record in ANY
/// domain (kernel or VM).
///
/// Fail-closed: returns `false` if IOMMU is disabled, no VT-d unit covers
/// `device`, translation is disabled, registry completeness is degraded, or
/// `device` is attached to any domain.
pub fn is_device_isolated_unattached(device: PciDeviceId) -> bool {
    if ensure_iommu_ready().is_err() {
        return false;
    }
    let unit = {
        let units = IOMMU_UNITS.read();
        match find_unit_for_device(&units, &device) {
            Some(u) => u,
            None => return false,
        }
    };
    unit.translation_enabled() && unit.is_device_unattached(&device)
}

/// Detach a PCI device from a specific domain.
///
/// This disables bus mastering and tears down the device's context entry,
/// preventing any further DMA from the device.
///
/// # Arguments
///
/// * `device` - PCI device identifier
/// * `domain_id` - Domain to detach from
///
/// # Returns
///
/// * `Ok(())` - Device successfully detached
/// * `Err(IommuError)` - Detachment failed
///
/// # Security
///
/// - Bus mastering is disabled BEFORE clearing context entry (prevents post-detach DMA)
/// - Context cache and IOTLB are invalidated after detachment
/// - Validates device is actually attached to the specified domain
pub fn detach_device_from_domain(device: PciDeviceId, domain_id: DomainId) -> IommuResult<()> {
    detach_from_domain(device, domain_id, false)
}

/// Retire a fault quarantine after the driver explicitly reset the device.
/// On success the driver can use `attach_device_to_domain` again. If a
/// register-based invalidation times out during reset detach, a retry can
/// still retire the attachment tombstone while unit-wide `cache_poisoned`
/// keeps the unit fail-closed against new attachments; a Queued Invalidation
/// timeout latches `qi_poisoned` permanently and keeps the tombstone retained.
/// This never grants DMA access or enables bus mastering.
///
/// # Safety
/// The caller must own the device, have completed its reset, and keep DMA
/// quiescent through detachment and subsequent attachment.
pub unsafe fn detach_quarantined_after_reset(
    device: PciDeviceId,
    domain_id: DomainId,
) -> IommuResult<()> {
    detach_from_domain(device, domain_id, true)
}

fn detach_from_domain(
    device: PciDeviceId,
    domain_id: DomainId,
    after_reset: bool,
) -> IommuResult<()> {
    let _op_guard = HOST_DOMAIN_OP_LOCK.lock();
    detach_from_domain_inner(device, domain_id, after_reset)?;
    let key = device_key(&device);
    let removed_host = {
        let mut map = HOST_DEVICE_DOMAINS.lock();
        if map.get(&key).copied() == Some(domain_id) {
            map.remove(&key);
            true
        } else {
            false
        }
    };
    if removed_host {
        cleanup_host_domain_if_unused_locked(domain_id);
    }
    Ok(())
}

fn detach_from_domain_inner(
    device: PciDeviceId,
    domain_id: DomainId,
    after_reset: bool,
) -> IommuResult<()> {
    ensure_iommu_ready()?;
    if is_rmrr_reserved_device(&device) || is_rmrr_domain(domain_id) {
        return Err(IommuError::PermissionDenied);
    }
    if VM_DOMAINS.lock().contains_key(&domain_id) {
        return Err(IommuError::VmDomainRequiresTransaction);
    }

    // Removed dead code - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0

    // Find the IOMMU unit responsible for this device (explicit scope before INCLUDE_PCI_ALL)
    let unit = {
        let units = IOMMU_UNITS.read();
        find_unit_for_device(&units, &device).ok_or(IommuError::DeviceNotFound)?
    };

    // Verify translation is enabled on this unit (fail-closed)
    if !unit.translation_enabled() {
        return Err(IommuError::NotInitialized);
    }

    // Verify domain exists
    if !DOMAINS.read().iter().any(|d| d.id() == domain_id) {
        return Err(IommuError::DomainNotFound);
    }

    // Detach device from domain via the IOMMU unit
    unit.detach_device_internal(&device, domain_id, after_reset)?;

    kprintln!(
        "[IOMMU] Detached device {:02x}:{:02x}.{} from domain {}",
        device.bus,
        device.device,
        device.function,
        domain_id
    );

    Ok(())
}

/// Map a physical address range for DMA access.
///
/// For identity-mapped domains, this is a no-op but records the mapping
/// for future reference. For second-level page table domains, this
/// creates the necessary mappings.
///
/// # Arguments
///
/// * `domain_id` - Domain ID
/// * `iova` - IO virtual address (device-visible address)
/// * `phys` - Physical address
/// * `size` - Size in bytes (must be page-aligned)
/// * `write` - Whether write access is allowed
///
/// # Returns
///
/// * `Ok(())` - Mapping successful
/// * `Err(IommuError)` - Mapping failed
pub fn map_range(
    domain_id: DomainId,
    iova: u64,
    phys: u64,
    size: usize,
    write: bool,
) -> IommuResult<()> {
    ensure_iommu_ready()?;
    if is_rmrr_domain(domain_id) {
        return Err(IommuError::PermissionDenied);
    }

    // Removed dead code - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0, so the legacy bypass
    // check was unreachable and contradicted our fail-closed design.

    let domain = DOMAINS
        .read()
        .iter()
        .find(|d| d.id() == domain_id)
        .cloned()
        .ok_or(IommuError::DomainNotFound)?;

    // A poisoned unit may contain an untracked-present context if admission
    // failed during recovery. Reject before changing domain state even when a
    // per-domain scan cannot identify that context.
    {
        let units = IOMMU_UNITS.read();
        if units.iter().any(|unit| !unit.cache_healthy()) {
            return Err(IommuError::CachePoisonedPreMutation);
        }
    }

    domain.map_range(iova, phys, size, write)?;

    // Domain::map_range rejects overlaps, including pending unmap tombstones.
    let units = IOMMU_UNITS.read();
    for unit in units.iter() {
        unit.sync_new_mapping_if_attached(domain_id, iova, size)?;
    }

    Ok(())
}

/// Unmap a physical address range.
///
/// # Arguments
///
/// * `domain_id` - Domain ID
/// * `iova` - IO virtual address to unmap
/// * `size` - Size in bytes
///
/// # Returns
///
/// * `Ok(())` - Unmapping successful
/// * `Err(IommuError)` - Unmapping failed
pub fn unmap_range(domain_id: DomainId, iova: u64, size: usize) -> IommuResult<()> {
    ensure_iommu_ready()?;
    if is_rmrr_domain(domain_id) {
        return Err(IommuError::PermissionDenied);
    }

    // Removed dead code - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0, so the legacy bypass
    // check was unreachable and contradicted our fail-closed design.

    let domain = DOMAINS
        .read()
        .iter()
        .find(|d| d.id() == domain_id)
        .cloned()
        .ok_or(IommuError::DomainNotFound)?;

    let generation = domain.prepare_unmap(iova, size)?;

    // Tombstone and accounting remain owned until every relevant unit confirms
    // stale translations are retired. Failure is retryable without allocation.
    let units = IOMMU_UNITS.read();
    for unit in units.iter() {
        unit.retire_iotlb_range_if_attached(domain_id, iova, size)?;
    }
    drop(units);
    domain.commit_unmap(iova, size, generation)?;

    // Deferred retirement: if a host-managed isolated domain was already
    // detached from all devices before its final `DmaBuffer` dropped, reclaim
    // the empty domain and its SLPT page-table frames now.
    if domain_id != KERNEL_DOMAIN_ID && domain.mapping_count() == 0 {
        let _op_guard = HOST_DOMAIN_OP_LOCK.lock();
        cleanup_host_domain_if_unused_locked(domain_id);
    }

    Ok(())
}

/// Create a new domain for device isolation.
///
/// # Arguments
///
/// * `domain_type` - Type of domain (identity or page-table)
///
/// # Returns
///
/// * `Ok(domain_id)` - New domain ID
/// * `Err(IommuError)` - Domain creation failed
pub fn create_domain(domain_type: DomainType) -> IommuResult<DomainId> {
    // Fail closed if the IOMMU is disabled / init-failed, mirroring
    // create_vm_domain and the other gated entry points — never register a
    // domain for a dead/uninitialized IOMMU (a fail-open precondition gap).
    ensure_iommu_ready()?;

    let mut domains = DOMAINS.write();

    if domains.len() >= MAX_DOMAINS {
        return Err(IommuError::TooManyDomains);
    }
    domains
        .try_reserve(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;

    // Reject an ID that aliases the kernel DMA domain (id 0) or any
    // live domain. With NEXT_DOMAIN_ID based at 1 this only triggers on a
    // theoretical u32 wrap, but the check is fail-closed against DMA-isolation
    // breakage rather than silently returning a colliding ID.
    let id = NEXT_DOMAIN_ID.fetch_add(1, Ordering::SeqCst) as DomainId;
    if id == KERNEL_DOMAIN_ID || domains.iter().any(|d| d.id() == id) {
        return Err(IommuError::TooManyDomains);
    }
    let domain = match domain_type {
        DomainType::Identity => {
            // Identity domains are only allowed when the
            // unsafe_identity_passthrough feature is explicitly enabled.
            #[cfg(not(feature = "unsafe_identity_passthrough"))]
            {
                return Err(IommuError::PermissionDenied);
            }
            #[cfg(feature = "unsafe_identity_passthrough")]
            {
                Domain::new_identity(id)?
            }
        }
        DomainType::PageTable => {
            Domain::new_paged_with_agaw(id, COMMON_DOMAIN_AGAW.load(Ordering::Acquire))?
        }
    };

    let domain = domain.try_into_arc()?;
    domains
        .push_reserved(domain)
        .map_err(|_| IommuError::HardwareInitFailed)?;

    kprintln!("[IOMMU] Created domain {} ({:?})", id, domain_type);
    Ok(id)
}

// ============================================================================
// VM Passthrough API
// ============================================================================

/// Construct device key for VM passthrough tracking.
#[inline]
fn device_key(device: &PciDeviceId) -> DeviceKey {
    (device.segment, device.bus, device.device, device.function)
}

/// Resolve the VT-d unit responsible for a device.
///
/// Validates that the unit is initialized and translation is active.
/// Clones the Arc to avoid holding the units read-lock across operations.
fn resolve_unit(device: &PciDeviceId) -> IommuResult<Arc<VtdUnit>> {
    let units = IOMMU_UNITS.read();
    let unit = find_unit_for_device(&units, device).ok_or(IommuError::DeviceNotFound)?;

    if !unit.translation_enabled() {
        return Err(IommuError::NotInitialized);
    }

    Ok(unit)
}

/// Validate that a domain is a VM passthrough domain.
///
/// Returns the domain Arc if validation passes.
fn validate_vm_domain(domain_id: DomainId) -> IommuResult<Arc<Domain>> {
    let domains = DOMAINS.read();
    let domain = domains
        .iter()
        .find(|d| d.id() == domain_id)
        .cloned()
        .ok_or(IommuError::DomainNotFound)?;

    // VM passthrough requires PageTable domain type
    if domain.domain_type() != DomainType::PageTable {
        return Err(IommuError::PermissionDenied);
    }

    // Verify this domain was created via create_vm_domain
    if !VM_DOMAINS.lock().contains_key(&domain_id) {
        return Err(IommuError::DomainNotFound);
    }

    Ok(domain)
}

/// Obtain the interrupt remapping table from a VT-d unit.
///
/// For VM passthrough, interrupt remapping is mandatory to prevent
/// devices from injecting arbitrary interrupts to the host.
/// This function is fail-closed: returns error if IR is not available.
///
/// # Security
///
/// - Verifies hardware supports interrupt remapping
/// - Forces IR setup if not already enabled (fail-closed)
/// - Only proceeds if IR is actually enabled and table exists
fn require_ir_table(unit: &VtdUnit) -> IommuResult<Arc<InterruptRemappingTable>> {
    if !unit.supports_interrupt_remapping() {
        return Err(IommuError::HardwareInitFailed);
    }

    // Force IR setup to ensure IRE is actually enabled
    // This handles the case where IR support exists but was disabled
    // during init (ir_required=false) or was disabled later.
    // For VM passthrough, IR is mandatory - fail closed if setup fails.
    unit.setup_interrupt_remapping(true)
        .map_err(|_| IommuError::HardwareInitFailed)?;

    unit.interrupt_remapping_table()
        .ok_or(IommuError::NotInitialized)
}

/// Create a VM-specific domain with isolated page tables.
///
/// VM domains use second-level page table translation, enabling arbitrary
/// IOVA-to-physical mappings for device passthrough. Each VM gets its own
/// domain to ensure DMA isolation between VMs.
///
/// # Arguments
///
/// * `vm_id` - Unique identifier for the VM this domain belongs to
///
/// # Returns
///
/// * `Ok(domain_id)` - Domain ID for the new VM domain
/// * `Err(IommuError)` - Creation failed
///
/// # Security
///
/// - Requires IOMMU hardware to be present and initialized (fail-closed)
/// - Domain is PageTable type for full translation (no identity bypass)
/// - VM association tracked separately to prevent kernel domain confusion
pub fn create_vm_domain(vm_id: u64) -> IommuResult<DomainId> {
    ensure_iommu_ready()?;

    // Removed redundant check - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0

    let mut domains = DOMAINS.write();
    if domains.len() >= MAX_DOMAINS {
        return Err(IommuError::TooManyDomains);
    }
    let mut vm_domains = VM_DOMAINS.lock();
    domains
        .try_reserve(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;
    vm_domains
        .ensure_capacity_for(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;

    // Same kernel-domain / live-domain alias guard as create_domain().
    let id = NEXT_DOMAIN_ID.fetch_add(1, Ordering::SeqCst) as DomainId;
    if id == KERNEL_DOMAIN_ID || domains.iter().any(|d| d.id() == id) {
        return Err(IommuError::TooManyDomains);
    }
    if vm_domains.contains_key(&id) {
        return Err(IommuError::TooManyDomains);
    }
    let domain = Domain::new_paged_with_agaw(id, COMMON_DOMAIN_AGAW.load(Ordering::Acquire))?
        .try_into_arc()?;

    // Publish both registries allocation-free. The VM association is installed
    // first; the impossible vector-capacity failure still has an exact rollback.
    vm_domains
        .insert_unique_reserved(id, vm_id)
        .map_err(|_| IommuError::HardwareInitFailed)?;
    if let Err(domain) = domains.push_reserved(domain) {
        let _ = vm_domains.remove(&id);
        drop(domain);
        return Err(IommuError::HardwareInitFailed);
    }

    kprintln!(
        "[IOMMU] Created VM domain {} for VM {} (page-table)",
        id,
        vm_id
    );
    Ok(id)
}

/// Assign a PCI device to a VM domain for passthrough.
///
/// This function performs a full assignment sequence:
/// 1. Validates the VM domain exists and is the correct type
/// 2. Verifies the device is not already assigned
/// 3. Allocates an interrupt remapping entry for MSI isolation
/// 4. Attaches the device to the VM domain's IOMMU context
///
/// On partial failure, all changes are rolled back atomically.
///
/// # Arguments
///
/// * `device` - PCI device to assign
/// * `vm_domain_id` - Target VM domain (must be created via create_vm_domain)
///
/// # Returns
///
/// * `Ok(IrteHandle)` - Handle with MSI address/data for device programming
/// * `Err(IommuError)` - Assignment failed (no state changed)
///
/// # Security
///
/// - Interrupt remapping is mandatory (prevents interrupt injection attacks)
/// - Device must not be attached to any other domain (fail-closed)
/// - IRTE is allocated before attach; rolled back on attach failure
/// - Source ID validation in IRTE prevents spoofed interrupt injection
pub fn assign_device_to_vm(device: PciDeviceId, vm_domain_id: DomainId) -> IommuResult<IrteHandle> {
    ensure_iommu_ready()?;
    if is_rmrr_reserved_device(&device) || is_rmrr_domain(vm_domain_id) {
        return Err(IommuError::PermissionDenied);
    }

    // Removed redundant check - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0

    // Validate VM domain
    let domain = validate_vm_domain(vm_domain_id)?;

    // Resolve IOMMU unit for this device
    let unit = resolve_unit(&device)?;

    let key = device_key(&device);
    let mut tracker = VM_DEVICE_IRTES.lock();
    if tracker.contains_key(&key) || unit.get_device_domain(device.source_id()).is_some() {
        return Err(IommuError::DeviceAlreadyAttached);
    }
    tracker
        .ensure_capacity_for(1)
        .map_err(|_| IommuError::PageTableAllocFailed)?;

    // Obtain interrupt remapping table (mandatory for passthrough)
    let ir_table = require_ir_table(&unit)?;

    // Allocate IRTE before touching device state for clean rollback
    let irte_index = ir_table
        .allocate_index()
        .ok_or(IommuError::HardwareInitFailed)?;

    // Clear the IRTE entry to ensure no stale interrupt mappings leak
    ir_table.set_entry(irte_index, Irte::empty());

    // Publish assignment ownership before context hardware can become present.
    // This insert is allocation-free after the admission above.
    if tracker
        .insert_unique_reserved(
            key,
            VmDeviceAssignment {
                domain_id: vm_domain_id,
                irte_index,
                device_detached: false,
            },
        )
        .is_err()
    {
        // An index allocated moments ago must still be owned by
        // this transaction. Treat a missing bitmap bit as corruption instead
        // of silently claiming rollback succeeded.
        if !ir_table.free_index_with_iec(irte_index, || unit.invalidate_interrupt_entry_cache())? {
            return Err(IommuError::HardwareInitFailed);
        }
        return Err(IommuError::HardwareInitFailed);
    }

    // Attach device to VM domain via IOMMU context table
    if let Err(e) = unit.attach_device(&device, &domain) {
        // A retained unit record means context publication was reached or is
        // ambiguous. Keep both the tracker and IRTE quarantined so a later
        // explicit unassign can finish teardown. Only pre-publication failures
        // have an exact rollback.
        if !matches!(
            unit.get_device_domain(device.source_id()),
            Some(attached_domain) if attached_domain == vm_domain_id
        ) {
            // Validate ownership before retiring the IRTE. Removing first and
            // only then discovering a mismatch would destroy the sole retry
            // record after hardware state had already changed.
            match tracker.get(&key) {
                Some(record)
                    if record.domain_id == vm_domain_id
                        && record.irte_index == irte_index
                        && !record.device_detached => {}
                _ => return Err(IommuError::HardwareInitFailed),
            }

            let ir_cleanup = ir_table
                .free_index_with_iec(irte_index, || unit.invalidate_interrupt_entry_cache());
            match ir_cleanup {
                Ok(true) => {
                    tracker.remove(&key).ok_or(IommuError::HardwareInitFailed)?;
                }
                Ok(false) | Err(_) => {
                    let record = tracker
                        .get_mut(&key)
                        .ok_or(IommuError::HardwareInitFailed)?;
                    if record.domain_id != vm_domain_id || record.irte_index != irte_index {
                        return Err(IommuError::HardwareInitFailed);
                    }
                    // No target-domain context was published. Preserve that
                    // fact even on IEC timeout so an explicit retry skips a
                    // guaranteed-failing detach and retries only IR cleanup.
                    record.device_detached = true;
                    return match ir_cleanup {
                        Err(error) => Err(error),
                        Ok(false) => Err(IommuError::HardwareInitFailed),
                        Ok(true) => unreachable!(),
                    };
                }
            }
        }
        return Err(e);
    }

    let handle = IrteHandle::new(irte_index, device.source_id(), 0);

    kprintln!(
        "[IOMMU] Assigned device {:02x}:{:02x}.{} to VM domain {} (IRTE {})",
        device.bus,
        device.device,
        device.function,
        vm_domain_id,
        irte_index
    );

    Ok(handle)
}

/// Allocate and program a VT-d Interrupt Remapping Table Entry (IRTE) for a
/// host PCI device's MSI / MSI-X vector when VT-d interrupt remapping is active.
///
/// Returns `Ok(None)` ONLY when the IOMMU is genuinely absent (`NotAvailable`)
/// or active without interrupt remapping configured. Fails closed if IOMMU
/// initialization failed, IR/QI is poisoned, or `dest_lapic_id > 255`.
pub fn allocate_device_msi_irte(
    device: PciDeviceId,
    vector: u8,
    dest_lapic_id: u32,
) -> IommuResult<Option<IrteHandle>> {
    match ensure_iommu_ready() {
        Ok(()) => {}
        Err(IommuError::NotAvailable) => return Ok(None),
        Err(err) => return Err(err),
    }
    let unit = resolve_unit(&device)?;
    let ir_table = match unit.interrupt_remapping_table() {
        Some(table) => table,
        None => {
            if unit.has_ir_configured_or_poisoned() {
                return Err(IommuError::HardwareInitFailed);
            }
            return Ok(None);
        }
    };
    if dest_lapic_id > 255 {
        return Err(IommuError::InvalidRange);
    }
    let irte_index = ir_table
        .allocate_index()
        .ok_or(IommuError::HardwareInitFailed)?;
    let irte = Irte::new_msi(vector, dest_lapic_id, device.source_id());
    ir_table.set_entry(irte_index, irte);
    if let Err(err) = unit.invalidate_interrupt_entry_cache() {
        let _ =
            ir_table.free_index_with_iec(irte_index, || unit.invalidate_interrupt_entry_cache());
        return Err(err);
    }
    Ok(Some(IrteHandle::new(
        irte_index,
        device.source_id(),
        vector,
    )))
}

/// Release a VT-d IRTE previously allocated by [`allocate_device_msi_irte`].
pub fn free_device_msi_irte(device: PciDeviceId, handle: IrteHandle) -> IommuResult<()> {
    if handle.source_id != device.source_id() {
        return Err(IommuError::InvalidRange);
    }
    match ensure_iommu_ready() {
        Ok(()) => {}
        Err(IommuError::NotAvailable) => return Err(IommuError::NotAvailable),
        Err(err) => return Err(err),
    }
    if let Some(assign) = VM_DEVICE_IRTES.lock().get(&device_key(&device)) {
        if assign.irte_index == handle.index {
            return Err(IommuError::VmDomainRequiresTransaction);
        }
    }
    let unit = resolve_unit(&device)?;
    let Some(ir_table) = unit.interrupt_remapping_table() else {
        // Callers only hold an `IrteHandle` when IR was previously active; if
        // IR/QI has since been poisoned or torn down, fail closed instead of
        // reporting success while the hardware IRTE may still be live.
        return Err(IommuError::HardwareInitFailed);
    };
    let freed = ir_table.free_matching_index_with_iec(
        handle.index,
        device.source_id(),
        handle.vector,
        || unit.invalidate_interrupt_entry_cache(),
    )?;
    if !freed {
        return Err(IommuError::InvalidRange);
    }
    Ok(())
}

/// Unassign a PCI device from a VM domain.
///
/// This function reverses the assignment sequence:
/// 1. Validates the device is assigned to the specified VM domain
/// 2. Detaches the device from the IOMMU context
/// 3. Frees the interrupt remapping entry
/// 4. Removes tracking state
///
/// # Arguments
///
/// * `device` - PCI device to unassign
/// * `vm_domain_id` - VM domain the device is expected to be assigned to
///
/// # Returns
///
/// * `Ok(())` - Device successfully unassigned
/// * `Err(IommuError)` - Unassignment failed
///
/// # Security
///
/// - Validates device is actually assigned to the specified VM domain
/// - Bus mastering disabled during detach (via detach_device)
/// - IRTE cleared and freed after detach
/// - R88-2 FIX: Device detach proceeds even if IR cleanup fails (fail-closed on device)
pub fn unassign_device_from_vm(device: PciDeviceId, vm_domain_id: DomainId) -> IommuResult<()> {
    ensure_iommu_ready()?;

    // Removed redundant check - ensure_iommu_ready() already returns
    // Err(NotAvailable) when IOMMU_UNIT_COUNT == 0

    // Validate VM domain
    let _domain = validate_vm_domain(vm_domain_id)?;

    // Validate device assignment
    let key = device_key(&device);
    let mut tracker = VM_DEVICE_IRTES.lock();
    let assignment = match tracker.get(&key).copied() {
        Some(assignment) if assignment.domain_id == vm_domain_id => assignment,
        _ => return Err(IommuError::DeviceNotAttached),
    };
    let irte_index = assignment.irte_index;

    // Resolve IOMMU unit
    let unit = resolve_unit(&device)?;

    // Detach device FIRST, then attempt IR cleanup
    // This ensures device DMA/bus mastering is stopped even if IR cleanup fails.
    // The fail-closed priority is: stop device DMA > clean up IRTE
    if !assignment.device_detached {
        unit.detach_device(&device, vm_domain_id)?;
        let record = tracker
            .get_mut(&key)
            .ok_or(IommuError::HardwareInitFailed)?;
        if record.domain_id != vm_domain_id || record.irte_index != irte_index {
            return Err(IommuError::HardwareInitFailed);
        }
        record.device_detached = true;
    }

    // IR cleanup is part of the ownership transaction. If the table or bitmap
    // cannot be verified, retain the admitted tracker entry for an explicit
    // retry rather than losing the only reference to a possibly-live IRTE.
    match tracker.get(&key) {
        Some(record)
            if record.domain_id == vm_domain_id
                && record.irte_index == irte_index
                && record.device_detached => {}
        _ => return Err(IommuError::HardwareInitFailed),
    }
    let ir_table = require_ir_table(&unit)?;
    if !ir_table.free_index_with_iec(irte_index, || unit.invalidate_interrupt_entry_cache())? {
        return Err(IommuError::HardwareInitFailed);
    }
    tracker.remove(&key).ok_or(IommuError::HardwareInitFailed)?;

    kprintln!(
        "[IOMMU] Unassigned device {:02x}:{:02x}.{} from VM domain {} (IRTE {} {})",
        device.bus,
        device.device,
        device.function,
        vm_domain_id,
        irte_index,
        "freed"
    );

    Ok(())
}

/// Print IOMMU status for debugging.
pub fn print_status() {
    kprintln!("=== IOMMU Status ===");
    kprintln!("  Enabled: {}", is_enabled());
    kprintln!("  Units: {}", unit_count());

    if is_enabled() {
        let units = IOMMU_UNITS.read();
        for (i, unit) in units.iter().enumerate() {
            kprintln!("  Unit {}: segment={}", i, unit.segment());
        }

        let domains = DOMAINS.read();
        kprintln!("  Domains: {}", domains.len());
        for domain in domains.iter() {
            kprintln!(
                "    Domain {}: {:?}, {} mappings",
                domain.id(),
                domain.domain_type(),
                domain.mapping_count()
            );
        }
    }
}

// ============================================================================
// PCI Config Space Access (for device isolation)
// ============================================================================

/// Build PCI configuration address for legacy mechanism #1.
///
/// # Arguments
///
/// * `bus` - PCI bus number (0-255)
/// * `device` - PCI device number (0-31)
/// * `function` - PCI function number (0-7)
/// * `offset` - Register offset (will be aligned to DWORD boundary)
///
/// # Returns
///
/// 32-bit configuration address for I/O port 0xCF8
#[inline]
pub(crate) fn pci_cfg_address(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((device as u32) << 11)
        | ((function as u32) << 8)
        | ((offset & 0xFC) as u32)
}

/// Read 32-bit value from PCI configuration space.
///
/// # Arguments
///
/// * `bus` - PCI bus number
/// * `device` - PCI device number
/// * `function` - PCI function number
/// * `offset` - Register offset (will be aligned to DWORD boundary)
///
/// # Safety
///
/// Uses x86 I/O ports 0xCF8 and 0xCFC. Caller must ensure no concurrent
/// PCI config space access from other CPUs.
#[inline]
pub(crate) fn pci_cfg_read32(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    let address = pci_cfg_address(bus, device, function, offset);
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        inl(PCI_CONFIG_DATA)
    }
}

/// Read 16-bit value from PCI configuration space.
///
/// # Arguments
///
/// * `bus` - PCI bus number
/// * `device` - PCI device number
/// * `function` - PCI function number
/// * `offset` - Register offset (2-byte aligned)
///
/// # Safety
///
/// Uses x86 I/O ports. Caller must ensure no concurrent PCI config access.
#[inline]
pub(crate) fn pci_cfg_read16(bus: u8, device: u8, function: u8, offset: u8) -> u16 {
    let shift = (offset & 2) * 8;
    (pci_cfg_read32(bus, device, function, offset & 0xFC) >> shift) as u16
}

/// Write 16-bit value to PCI configuration space using a native 16-bit port
/// write to `0xCFC + (offset & 2)` so adjacent write-1-to-clear (W1C) bits
/// (such as PCI Status at offset `0x06` when writing PCI Command at `0x04`)
/// are never clobbered.
///
/// # Arguments
///
/// * `bus` - PCI bus number
/// * `device` - PCI device number
/// * `function` - PCI function number
/// * `offset` - Register offset (2-byte aligned)
/// * `value` - 16-bit value to write
///
/// # Safety
///
/// Uses x86 I/O ports. Caller must hold `PCI_CONFIG_LOCK` with IRQs masked.
#[inline]
pub(crate) fn pci_cfg_write16(bus: u8, device: u8, function: u8, offset: u8, value: u16) {
    let aligned = offset & 0xFC;
    let address = pci_cfg_address(bus, device, function, aligned);
    let data_port = PCI_CONFIG_DATA + u16::from(offset & 2);
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        outw(data_port, value);
    }
}

/// Write 16-bit value to x86 I/O port.
#[inline]
unsafe fn outw(port: u16, val: u16) {
    asm!("out dx, ax", in("dx") port, in("ax") val, options(nostack, preserves_flags));
}

/// Write 32-bit value to x86 I/O port.
#[inline]
unsafe fn outl(port: u16, val: u32) {
    asm!("out dx, eax", in("dx") port, in("eax") val, options(nostack, preserves_flags));
}

/// Read 32-bit value from x86 I/O port.
#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    asm!("in eax, dx", out("eax") val, in("dx") port, options(nostack, preserves_flags));
    val
}

// ============================================================================
// Fault Handling API
// ============================================================================

/// Default fault handling configuration.
static FAULT_CONFIG: Lazy<Mutex<FaultConfig>> = Lazy::new(|| Mutex::new(FaultConfig::default()));

/// Set fault handling configuration.
///
/// # Arguments
///
/// * `config` - New fault configuration
pub fn set_fault_config(config: FaultConfig) {
    *FAULT_CONFIG.lock() = config;
}

/// Get current fault handling configuration.
pub fn get_fault_config() -> FaultConfig {
    *FAULT_CONFIG.lock()
}

fn source_only_fault(unit: &VtdUnit, source_id: u16) -> FaultRecord {
    FaultRecord {
        source_id,
        domain_id: unit.get_device_domain(source_id).unwrap_or(0),
        fault_reason: FaultReason::Unknown(0xff),
        fault_address: 0,
        fault_type: FaultType::Unknown(0xff),
        is_write: false,
        is_execute: false,
        pasid_present: false,
        pasid: 0,
    }
}

fn log_captured_fault(
    unit: &VtdUnit,
    source_id: u16,
    detail: Option<&FaultRecord>,
    unit_index: usize,
    config: FaultConfig,
) {
    if let Some(record) = detail {
        if config.console_logging || config.isolate_devices {
            fault::log_fault_to_console(record, unit_index);
        } else if record.fault_reason.is_security_relevant() {
            kprintln!(
                "[IOMMU] SECURITY: Unit {} fault from {:04x} addr~={:#x} reason={:?}",
                unit_index,
                record.source_id,
                record.fault_address & !0xfff,
                record.fault_reason
            );
        }
        if config.audit_logging || config.isolate_devices {
            fault::log_fault_to_audit(record, unit_index);
        }
    } else {
        if config.console_logging || config.isolate_devices {
            fault::log_source_only_fault_to_console(source_id, unit_index);
        } else {
            kprintln!(
                "[IOMMU] SECURITY: Unit {} fault from {:04x} (raw fault details unavailable)",
                unit_index,
                source_id
            );
        }
        if config.audit_logging || config.isolate_devices {
            let synthetic = source_only_fault(unit, source_id);
            fault::log_fault_to_audit(&synthetic, unit_index);
        }
    }
}

fn emit_fault_log_decision(
    unit: &VtdUnit,
    source_id: u16,
    detail: Option<&FaultRecord>,
    unit_index: usize,
    config: FaultConfig,
    newly_quarantined: bool,
) -> fault::FaultLogDecision {
    let log_decision = fault::decide_fault_log(unit_index, source_id, newly_quarantined);
    match log_decision {
        fault::FaultLogDecision::EmitFull => {
            log_captured_fault(unit, source_id, detail, unit_index, config);
        }
        fault::FaultLogDecision::EmitSuppressedNotice => {
            if config.console_logging || config.isolate_devices {
                kprintln!(
                    "[IOMMU] Unit {}: suppressing repeated DMA faults from already-quarantined SID {:04x}",
                    unit_index,
                    source_id
                );
            }
            if config.audit_logging || config.isolate_devices {
                if let Some(record) = detail {
                    fault::log_fault_to_audit(record, unit_index);
                } else {
                    let synthetic = source_only_fault(unit, source_id);
                    fault::log_fault_to_audit(&synthetic, unit_index);
                }
            }
        }
        fault::FaultLogDecision::Suppress => {}
    }
    log_decision
}

pub(crate) fn log_retired_fault_for_unit(
    unit: &vtd::VtdUnit,
    source_id: u16,
    detail: Option<FaultRecord>,
) {
    let config = *FAULT_CONFIG.lock();
    let count = FAULT_UNIT_COUNT
        .load(Ordering::Acquire)
        .min(MAX_IOMMU_UNITS);
    let unit_ptr = unit as *const vtd::VtdUnit;
    let unit_index = (0..count)
        .find(|&idx| fault_unit(idx).is_some_and(|u| core::ptr::eq(u, unit_ptr)))
        .unwrap_or(0);
    fault::clear_quarantine_retry_log(unit_index, source_id);
    let _ = emit_fault_log_decision(unit, source_id, detail.as_ref(), unit_index, config, true);
}

/// Timer/IRQ half: capture into fixed atomic ownership slots. No allocation,
/// logging, PCI access, or blocking lock is permitted here.
pub fn capture_dma_faults_irq() -> bool {
    if !IOMMU_ENABLED.load(Ordering::Acquire) {
        return false;
    }
    let count = FAULT_UNIT_COUNT
        .load(Ordering::Acquire)
        .min(MAX_IOMMU_UNITS);
    let mut pending = false;
    for index in 0..count {
        if let Some(unit) = fault_unit(index) {
            pending |= unit.capture_faults_irq();
        }
    }
    pending
}

/// Process-context half: bounded logging, optional PCI BME revocation, and
/// mandatory context quarantine. Any failed acknowledgement retains the SID.
pub fn drain_dma_fault_work() -> usize {
    if !IOMMU_ENABLED.load(Ordering::Acquire) {
        return 0;
    }
    let config = *FAULT_CONFIG.lock();
    let count = FAULT_UNIT_COUNT
        .load(Ordering::Acquire)
        .min(MAX_IOMMU_UNITS);
    let mut total = 0usize;
    for unit_index in 0..count {
        let Some(unit) = fault_unit(unit_index) else {
            continue;
        };
        if !unit.has_pending_fault_work_for(config.isolate_devices) {
            continue;
        }
        // Snapshot whether a BME retry sweep was already pending before this
        // pass (preserving the flag if `isolate_devices` is disabled), but
        // ALWAYS execute mandatory fault-context revocation first so BME
        // retries never delay containing newly faulting devices.
        let run_bme_retry =
            core::cell::Cell::new(config.isolate_devices && unit.take_bme_retry_pending());
        let completed = unit.drain_fault_work(
            vtd::MAX_FAULT_DRAIN_PER_PASS,
            || {
                match unit.quarantine_all_fault_contexts() {
                    Ok(()) => {
                        fault::clear_full_quarantine_retry_log(unit_index);
                        if config.isolate_devices {
                            // Defer bounded BME sweep to the single post-drain
                            // pass so one `drain_dma_fault_work` invocation
                            // executes at most one per-pass BME budget.
                            run_bme_retry.set(true);
                        } else {
                            // Preserve pending BME work so re-enabling
                            // `isolate_devices` later discovers and sweeps it.
                            unit.mark_bme_retry_pending();
                        }
                        kprintln!(
                            "[IOMMU] SECURITY: Unit {} persistent fault overflow; all contexts quarantined{}",
                            unit_index,
                            if unit.fault_interrupt_masked() {
                                " (fault interrupt masked)"
                            } else {
                                ""
                            }
                        );
                        true
                    }
                    Err(error) => {
                        // Even when VT-d cache invalidation fails, still run
                        // bounded PCI BME isolation after this drain pass so
                        // devices with stale IOTLB entries are stopped at the
                        // PCIe source.
                        if config.isolate_devices {
                            run_bme_retry.set(true);
                        } else {
                            unit.mark_bme_retry_pending();
                        }
                        if fault::should_log_full_quarantine_retry(unit_index) {
                            kprintln!(
                                "[IOMMU] Unit {} full quarantine retry required: {:?}",
                                unit_index,
                                error
                            );
                        }
                        false
                    }
                }
            },
            |source_id, detail| {
                // Mandatory isolation first. Logging and optional PCI config
                // access must never delay revocation of the hardware context.
                let outcome = match unit.quarantine_fault_source(source_id) {
                    Ok(vtd::QuarantineWorkResult::Quarantined(outcome)) => {
                        fault::clear_quarantine_retry_log(unit_index, source_id);
                        outcome
                    }
                    Ok(vtd::QuarantineWorkResult::LogOnlyRetired) => {
                        fault::clear_quarantine_retry_log(unit_index, source_id);
                        let _ = emit_fault_log_decision(
                            unit,
                            source_id,
                            detail.as_ref(),
                            unit_index,
                            config,
                            true,
                        );
                        return true;
                    }
                    Ok(vtd::QuarantineWorkResult::StaleRetired) => {
                        fault::clear_quarantine_retry_log(unit_index, source_id);
                        return true;
                    }
                    Err(error) => {
                        // Context revocation already marked this SID (and any
                        // bus-root siblings) quarantined; run bounded PCI BME
                        // isolation after this drain pass even if cache
                        // invalidation timed out.
                        if config.isolate_devices {
                            run_bme_retry.set(true);
                        } else {
                            unit.mark_bme_retry_pending();
                        }
                        let first_fault_failure = unit.take_pending_audit_log(source_id);
                        if first_fault_failure {
                            let _ = emit_fault_log_decision(
                                unit,
                                source_id,
                                detail.as_ref(),
                                unit_index,
                                config,
                                true,
                            );
                        }
                        if fault::should_log_quarantine_retry(
                            unit_index,
                            source_id,
                            first_fault_failure,
                        ) {
                            kprintln!(
                                "[IOMMU] SID {:04x} quarantine retry required on unit {}: {:?}",
                                source_id,
                                unit_index,
                                error
                            );
                        }
                        return false;
                    }
                };

                let newly_quarantined =
                    outcome.disposition == vtd::QuarantineDisposition::NewlyQuarantined;
                let log_decision = emit_fault_log_decision(
                    unit,
                    source_id,
                    detail.as_ref(),
                    unit_index,
                    config,
                    newly_quarantined,
                );

                if outcome.needs_bme_disable && outcome.bme_epoch != 0 && unit.segment() == 0 {
                    if config.isolate_devices {
                        let device = PciDeviceId::new(
                            unit.segment(),
                            (source_id >> 8) as u8,
                            ((source_id >> 3) & 0x1F) as u8,
                            (source_id & 0x7) as u8,
                        );
                        if let Err(error) =
                            unit.disable_quarantined_bme(source_id, outcome.bme_epoch, &device)
                        {
                            if log_decision != fault::FaultLogDecision::Suppress {
                                kprintln!(
                                    "[IOMMU] BME isolation unavailable for segment {} SID {:04x}: {:?}; retiring context",
                                    unit.segment(),
                                    source_id,
                                    error
                                );
                            }
                            if !matches!(
                                error,
                                IommuError::DeviceNotFound | IommuError::PermissionDenied
                            ) {
                                // Context is already revoked and invalidated; retry ONLY
                                // BME disable on still-quarantined state so a concurrent
                                // detach+reattach cannot be revoked by re-running
                                // `quarantine_fault_source`.
                                unit.mark_bme_retry_pending();
                            }
                        }
                    } else {
                        // Isolation is currently disabled; arm this SID's
                        // pending sweep bit and the unit-wide retry flag so
                        // re-enabling `isolate_devices` later sweeps it even if
                        // FPD suppresses further faults.
                        unit.defer_quarantined_bme(source_id, outcome.bme_epoch);
                    }
                }
                true
            },
        );
        total = total.saturating_add(completed);
        if run_bme_retry.get() && config.isolate_devices {
            let sweep = unit.disable_quarantined_bme_budget(vtd::MAX_FAULT_DRAIN_PER_PASS);
            total = total.saturating_add(sweep.processed);
            if let Some(error) = sweep.error {
                unit.mark_bme_retry_pending();
                if fault::should_log_bme_retry(unit_index) {
                    kprintln!(
                        "[IOMMU] Unit {} quarantined BME isolation retry required: {:?}",
                        unit_index,
                        error
                    );
                }
            } else if sweep.more_remaining {
                unit.mark_bme_retry_pending();
            } else {
                fault::clear_bme_retry_log(unit_index);
            }
        }
    }
    total
}

/// Compatibility process-context entry. IRQ callers must use the split API.
pub fn handle_dma_faults() -> usize {
    let _ = capture_dma_faults_irq();
    drain_dma_fault_work()
}

// ============================================================================
// DMA Allocator Hooks (mm::dma integration)
// ============================================================================

/// Hook function for mm::dma to map a DMA buffer.
///
/// Converts between IOMMU and DMA error types to avoid circular dependencies.
///
/// # R95-4 FIX: Classify errors as "safe" vs "uncertain"
///
/// Some IOMMU errors occur before any mapping is installed, meaning it's safe
/// to free the physical pages. Others occur during mapping and leave the
/// mapping state uncertain, requiring pages to be leaked.
fn dma_map_range_hook(
    domain_id: DomainId,
    iova: u64,
    phys: u64,
    size: usize,
    write: bool,
) -> Result<(), mm::dma::DmaError> {
    map_range(domain_id, iova, phys, size, write).map_err(|e| {
        // Classify errors
        // Safe to free pages: no mapping was ever installed
        // Unsafe: mapping state is uncertain (partial mapping possible)
        //
        // Expand safe-rejection list to prevent unnecessary DoS.
        // PageTableAllocFailed is safe: allocation failed before mapping started.
        // PermissionDenied is safe: validation rejected before mapping started.
        match e {
            // Safe errors: validation rejected before mapping started
            IommuError::NotInitialized
            | IommuError::NotAvailable
            | IommuError::DomainNotFound
            | IommuError::InvalidRange
            | IommuError::PageTableAllocFailed
            | IommuError::PermissionDenied
            | IommuError::CachePoisonedPreMutation => mm::dma::DmaError::IommuMapRejected,

            // Unsafe errors: mapping may have been partially installed
            // or state is otherwise uncertain
            _ => mm::dma::DmaError::IommuMapFailed,
        }
    })
}

/// Hook function for mm::dma to unmap a DMA buffer.
///
/// Converts between IOMMU and DMA error types to avoid circular dependencies.
fn dma_unmap_range_hook(
    domain_id: DomainId,
    iova: u64,
    size: usize,
) -> Result<(), mm::dma::DmaError> {
    unmap_range(domain_id, iova, size).map_err(|_| mm::dma::DmaError::IommuUnmapFailed)
}

#[cfg(test)]
mod rmrr_tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    const DMAR_SIG: [u8; 4] = *b"DMAR";
    const DMAR_TYPE_DRHD: u16 = 0;
    const DMAR_TYPE_RMRR: u16 = 1;

    fn build_synthetic_dmar_with_rmrr() -> Vec<u8> {
        // ACPI header (36 bytes) + DMAR header (12 bytes) = 48 bytes.
        let mut table = vec![0u8; 48];
        table[0..4].copy_from_slice(&DMAR_SIG);
        table[8] = 1; // revision
        table[36] = 47; // HAW = 48-bit (stored as N-1)
        table[37] = 0; // flags

        // DRHD (type 0, length 16, flags=1 INCLUDE_PCI_ALL, seg=0, reg_base=0xFED9_0000)
        let mut drhd = vec![0u8; 16];
        drhd[0..2].copy_from_slice(&DMAR_TYPE_DRHD.to_le_bytes());
        drhd[2..4].copy_from_slice(&16u16.to_le_bytes());
        drhd[4] = 0x01; // INCLUDE_PCI_ALL
        drhd[6..8].copy_from_slice(&0u16.to_le_bytes());
        drhd[8..16].copy_from_slice(&0xFED9_0000u64.to_le_bytes());
        table.extend_from_slice(&drhd);

        // Valid RMRR (type 1, seg=0, base=0x7B00_0000, limit=0x7B00_3FFF -> 16 KiB)
        // scoped to PCI endpoint 00:02.0 (scope_type=1, len=8, start_bus=0, path=[(2, 0)]).
        let mut rmrr_valid = vec![0u8; 24 + 8];
        let rmrr_valid_len = rmrr_valid.len() as u16;
        rmrr_valid[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
        rmrr_valid[2..4].copy_from_slice(&rmrr_valid_len.to_le_bytes());
        rmrr_valid[6..8].copy_from_slice(&0u16.to_le_bytes());
        rmrr_valid[8..16].copy_from_slice(&0x7B00_0000u64.to_le_bytes());
        rmrr_valid[16..24].copy_from_slice(&0x7B00_3FFFu64.to_le_bytes());
        rmrr_valid[24] = 1; // PCI Endpoint Device
        rmrr_valid[25] = 8; // scope length
        rmrr_valid[29] = 0; // start_bus = 0
        rmrr_valid[30] = 2; // device = 2
        rmrr_valid[31] = 0; // function = 0
        table.extend_from_slice(&rmrr_valid);

        // Invalid RMRR (base=0x0000_0000 null page, limit=0x0000_0FFF) scoped to 00:1D.0.
        let mut rmrr_invalid = vec![0u8; 24 + 8];
        let rmrr_invalid_len = rmrr_invalid.len() as u16;
        rmrr_invalid[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
        rmrr_invalid[2..4].copy_from_slice(&rmrr_invalid_len.to_le_bytes());
        rmrr_invalid[6..8].copy_from_slice(&0u16.to_le_bytes());
        rmrr_invalid[8..16].copy_from_slice(&0u64.to_le_bytes());
        rmrr_invalid[16..24].copy_from_slice(&0x0FFFu64.to_le_bytes());
        rmrr_invalid[24] = 1; // PCI Endpoint Device
        rmrr_invalid[25] = 8;
        rmrr_invalid[29] = 0;
        rmrr_invalid[30] = 0x1D;
        rmrr_invalid[31] = 0;
        table.extend_from_slice(&rmrr_invalid);

        let total_len = table.len() as u32;
        table[4..8].copy_from_slice(&total_len.to_le_bytes());
        table[9] = 0;
        let sum = table.iter().copied().fold(0u8, |a, b| a.wrapping_add(b));
        table[9] = 0u8.wrapping_sub(sum);
        table
    }

    #[test]
    fn rmrr_plan_maps_valid_endpoint_before_translation_isolates_others_and_blocks_invalid() {
        static TEST_ADMISSION: spin::Once<()> = spin::Once::new();
        TEST_ADMISSION.call_once(mm::publish_heap_budgets);

        let raw = build_synthetic_dmar_with_rmrr();
        let dmar =
            unsafe { dmar::parse_dmar_at(raw.as_ptr(), raw.len()) }.expect("parse synthetic DMAR");
        assert_eq!(dmar.rmrr_count(), 2);

        struct RmrrDomainRecord {
            id: DomainId,
            device: PciDeviceId,
            ranges: Vec<(u64, usize)>,
        }

        struct TestRmrrOps {
            translation_enabled: bool,
            next_id: DomainId,
            rmrr_domains: Vec<RmrrDomainRecord>,
        }

        impl RmrrPlanOps for TestRmrrOps {
            fn map_and_attach(
                &mut self,
                pci_dev: PciDeviceId,
                aligned_base: u64,
                aligned_size: usize,
                existing: Option<DomainId>,
            ) -> IommuResult<DomainId> {
                // Must execute strictly BEFORE enable_translation() turns TE on.
                assert!(
                    !self.translation_enabled,
                    "RMRR mapping and attachment must happen before enable_translation"
                );
                if let Some(did) = existing {
                    let entry = self
                        .rmrr_domains
                        .iter_mut()
                        .find(|record| record.id == did)
                        .expect("existing RMRR domain");
                    entry.ranges.push((aligned_base, aligned_size));
                    Ok(did)
                } else {
                    let did = self.next_id;
                    self.next_id += 1;
                    self.rmrr_domains.push(RmrrDomainRecord {
                        id: did,
                        device: pci_dev,
                        ranges: vec![(aligned_base, aligned_size)],
                    });
                    Ok(did)
                }
            }

            fn rollback_device(&mut self, _pci_dev: PciDeviceId, did: DomainId) -> IommuResult<()> {
                self.rmrr_domains.retain(|record| record.id != did);
                Ok(())
            }
        }

        let mut ops = TestRmrrOps {
            translation_enabled: false,
            next_id: 1,
            rmrr_domains: Vec::new(),
        };
        let mut rmrr_devices = AdmittedMap::new(HeapClass::Device);

        let (mapped, blocked) = apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices, &mut ops)
            .expect("RMRR plan application must succeed");
        // Simulate enable_translation() running immediately after RMRR setup.
        ops.translation_enabled = true;
        assert!(ops.translation_enabled);
        let rmrr_domains = ops.rmrr_domains;

        assert_eq!(mapped, 1, "valid RMRR endpoint 00:02.0 must be mapped");
        assert_eq!(
            blocked, 1,
            "invalid null-page RMRR endpoint 00:1D.0 must be blocked without failing boot"
        );

        let valid_dev = PciDeviceId::new(0, 0, 2, 0);
        let invalid_dev = PciDeviceId::new(0, 0, 0x1D, 0);
        let unrelated_dev = PciDeviceId::new(0, 0, 3, 0);

        // 00:02.0 has a dedicated isolated domain (!= KERNEL_DOMAIN_ID) covering only [0x7B00_0000, +16 KiB).
        assert_eq!(rmrr_domains.len(), 1);
        let record = &rmrr_domains[0];
        assert_ne!(record.id, KERNEL_DOMAIN_ID);
        assert_eq!(record.device, valid_dev);
        assert_eq!(record.ranges.as_slice(), &[(0x7B00_0000, 0x4000)]);
        assert_eq!(
            rmrr_devices.get(&device_key(&valid_dev)),
            Some(&RmrrDevicePolicy::MappedDomain(record.id))
        );

        // 00:1D.0 is blocked closed so later attach attempts cannot use it.
        assert_eq!(
            rmrr_devices.get(&device_key(&invalid_dev)),
            Some(&RmrrDevicePolicy::InvalidRangeBlocked)
        );

        // Unrelated device 00:03.0 is not in any RMRR domain and cannot reach 0x7B00_0000.
        assert_eq!(rmrr_devices.get(&device_key(&unrelated_dev)), None);
        assert!(
            !rmrr_domains.iter().any(|r| r.device == unrelated_dev),
            "unrelated device must not share the RMRR domain"
        );

        // Reassignment of RMRR-reserved devices must be refused while unrelated devices are permitted.
        assert!(rmrr_devices.contains_key(&device_key(&valid_dev)));
        assert!(rmrr_devices.contains_key(&device_key(&invalid_dev)));
        assert!(!rmrr_devices.contains_key(&device_key(&unrelated_dev)));
    }

    #[test]
    fn host_domain_id_allocator_skips_kernel_and_occupied_wraps_and_recycles() {
        mm::publish_heap_budgets();
        let _op_guard = HOST_DOMAIN_OP_LOCK.lock();

        let mut domains: AdmittedVec<Arc<Domain>> = AdmittedVec::new(HeapClass::Device);
        // Units with <= 1 domain have no non-kernel IDs available.
        assert_eq!(
            allocate_host_domain_id_locked(&domains, 0),
            Err(IommuError::TooManyDomains)
        );
        assert_eq!(
            allocate_host_domain_id_locked(&domains, 1),
            Err(IommuError::TooManyDomains)
        );

        // Seed KERNEL_DOMAIN_ID (0) and exhaust all 3 non-kernel IDs for unit_num_domains = 4.
        let kern_dom = Domain::new_identity(KERNEL_DOMAIN_ID)
            .expect("kernel domain")
            .try_into_arc()
            .expect("kernel domain arc");
        assert!(domains.try_push(kern_dom).is_ok());

        let mut allocated = Vec::new();
        for _ in 0..3 {
            let did = allocate_host_domain_id_locked(&domains, 4).expect("alloc non-kernel did");
            assert_ne!(did, KERNEL_DOMAIN_ID);
            assert!((1..=3).contains(&did));
            assert!(!allocated.contains(&did));
            allocated.push(did);
            let dom = Domain::new_identity(did)
                .expect("host domain")
                .try_into_arc()
                .expect("host domain arc");
            assert!(domains.try_push(dom).is_ok());
        }

        // All non-kernel IDs (1..=3) are now occupied -> TooManyDomains.
        assert_eq!(
            allocate_host_domain_id_locked(&domains, 4),
            Err(IommuError::TooManyDomains)
        );

        // Free one occupied domain ID and verify wrap-around recycles exactly that ID.
        let freed_id = allocated[1];
        domains.retain(|d| d.id() != freed_id);
        assert_eq!(allocate_host_domain_id_locked(&domains, 4), Ok(freed_id));

        // Re-occupying `freed_id` restores full exhaustion.
        let dom_again = Domain::new_identity(freed_id)
            .expect("re-alloc host domain")
            .try_into_arc()
            .expect("re-alloc host domain arc");
        assert!(domains.try_push(dom_again).is_ok());
        assert_eq!(
            allocate_host_domain_id_locked(&domains, 4),
            Err(IommuError::TooManyDomains)
        );
    }

    #[test]
    fn host_domain_cleanup_defers_for_alias_peers_and_mappings_and_protects_non_host_domains() {
        mm::publish_heap_budgets();
        let _op_guard = HOST_DOMAIN_OP_LOCK.lock();

        const VM_DID: DomainId = 41;
        const HOST_DID: DomainId = 42;
        const ALIAS_KEY: u32 = 0x0000_0300;
        let dev_a = PciDeviceId::new(0, 3, 1, 0);
        let dev_b = PciDeviceId::new(0, 3, 2, 0);
        let key_a = device_key(&dev_a);
        let key_b = device_key(&dev_b);

        struct HostDomainCleanupGuard {
            key_a: DeviceKey,
            key_b: DeviceKey,
        }
        impl Drop for HostDomainCleanupGuard {
            fn drop(&mut self) {
                HOST_DEVICE_DOMAINS.lock().remove(&self.key_a);
                HOST_DEVICE_DOMAINS.lock().remove(&self.key_b);
                HOST_ALIAS_GROUPS.lock().remove(&ALIAS_KEY);
                HOST_MANAGED_DOMAINS.lock().remove(&HOST_DID);
                DOMAINS
                    .write()
                    .retain(|d| !matches!(d.id(), KERNEL_DOMAIN_ID | VM_DID | HOST_DID));
            }
        }
        let _cleanup = HostDomainCleanupGuard { key_a, key_b };

        let dom_kernel = Domain::new_identity(KERNEL_DOMAIN_ID)
            .expect("kernel domain")
            .try_into_arc()
            .expect("kernel arc");
        let dom_vm = Domain::new_identity(VM_DID)
            .expect("vm domain")
            .try_into_arc()
            .expect("vm arc");
        let dom_host = Domain::new_identity(HOST_DID)
            .expect("host domain")
            .try_into_arc()
            .expect("host arc");

        // Install a live mapping on `dom_host` to test deferred retirement.
        dom_host
            .map_range(0x2000, 0x2000, domain::IOMMU_PAGE_SIZE, true)
            .expect("install host domain mapping");
        assert_eq!(dom_host.mapping_count(), 1);

        {
            let mut domains = DOMAINS.write();
            assert!(domains.try_push(Arc::clone(&dom_kernel)).is_ok());
            assert!(domains.try_push(Arc::clone(&dom_vm)).is_ok());
            assert!(domains.try_push(Arc::clone(&dom_host)).is_ok());
        }
        HOST_MANAGED_DOMAINS
            .lock()
            .try_insert(HOST_DID)
            .expect("track host-managed domain");
        HOST_ALIAS_GROUPS
            .lock()
            .try_insert(ALIAS_KEY, HOST_DID)
            .expect("track alias group");
        HOST_DEVICE_DOMAINS
            .lock()
            .try_insert(key_a, HOST_DID)
            .expect("attach dev_a");
        HOST_DEVICE_DOMAINS
            .lock()
            .try_insert(key_b, HOST_DID)
            .expect("attach dev_b");

        assert_eq!(device_domain_id(dev_a), Some(HOST_DID));
        assert_eq!(device_domain_id(dev_b), Some(HOST_DID));

        // 1. Detach first alias peer (`dev_a`): second peer (`dev_b`) still references
        //    `HOST_DID`, so domain, alias group, and managed set must all be retained.
        HOST_DEVICE_DOMAINS.lock().remove(&key_a);
        assert_eq!(device_domain_id(dev_a), None);
        assert_eq!(device_domain_id(dev_b), Some(HOST_DID));
        cleanup_host_domain_if_unused_locked(HOST_DID);
        assert!(DOMAINS.read().iter().any(|d| d.id() == HOST_DID));
        assert_eq!(HOST_ALIAS_GROUPS.lock().get(&ALIAS_KEY), Some(&HOST_DID));
        assert!(HOST_MANAGED_DOMAINS.lock().contains(&HOST_DID));

        // 2. Detach second alias peer (`dev_b`) while `mapping_count() == 1`:
        //    alias-group binding clears so no new device joins a retiring domain,
        //    but `DOMAINS` and `HOST_MANAGED_DOMAINS` retain `HOST_DID` until unmapped.
        HOST_DEVICE_DOMAINS.lock().remove(&key_b);
        assert_eq!(device_domain_id(dev_b), None);
        cleanup_host_domain_if_unused_locked(HOST_DID);
        assert_eq!(HOST_ALIAS_GROUPS.lock().get(&ALIAS_KEY), None);
        assert!(DOMAINS.read().iter().any(|d| d.id() == HOST_DID));
        assert!(HOST_MANAGED_DOMAINS.lock().contains(&HOST_DID));

        // 3. Unmap the remaining mapping so both device refs and mappings hit 0:
        //    `cleanup_host_domain_if_unused_locked` reaps `HOST_DID` and clears
        //    `HOST_MANAGED_DOMAINS`.
        let gen = dom_host
            .prepare_unmap(0x2000, domain::IOMMU_PAGE_SIZE)
            .expect("prepare unmap");
        dom_host
            .commit_unmap(0x2000, domain::IOMMU_PAGE_SIZE, gen)
            .expect("commit unmap");
        assert_eq!(dom_host.mapping_count(), 0);
        cleanup_host_domain_if_unused_locked(HOST_DID);
        assert!(!DOMAINS.read().iter().any(|d| d.id() == HOST_DID));
        assert!(!HOST_MANAGED_DOMAINS.lock().contains(&HOST_DID));
        assert_eq!(HOST_ALIAS_GROUPS.lock().get(&ALIAS_KEY), None);

        // 4. KERNEL_DOMAIN_ID and non-host-managed VM domains must never be reaped.
        cleanup_host_domain_if_unused_locked(KERNEL_DOMAIN_ID);
        cleanup_host_domain_if_unused_locked(VM_DID);
        assert!(DOMAINS.read().iter().any(|d| d.id() == KERNEL_DOMAIN_ID));
        assert!(DOMAINS.read().iter().any(|d| d.id() == VM_DID));
    }
}

#[cfg(test)]
#[path = "regression_tests/rmrr_map_teardown.rs"]
mod rmrr_map_teardown_regression_tests;
