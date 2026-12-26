//! Intel VT-d (Virtualization Technology for Directed I/O) Driver
//!
//! Implements the Intel VT-d IOMMU hardware interface for DMA remapping.
//! This driver manages VT-d hardware units, their translation structures,
//! and provides DMA isolation for PCI devices.
//!
//! # Hardware Structures
//!
//! VT-d uses a two-level lookup for address translation:
//!
//! 1. **Root Table**: Indexed by PCI bus number (256 entries)
//!    - Points to Context Tables for each bus
//!
//! 2. **Context Table**: Indexed by device/function (256 entries per bus)
//!    - Contains domain ID and pointer to second-level page table
//!
//! 3. **Second-Level Page Table**: 4-level structure like x86_64 page tables
//!    - Translates IOVA to physical address
//!
//! # Registers
//!
//! Key VT-d registers (offsets from DRHD base):
//! - 0x00: Version Register
//! - 0x08: Capability Register
//! - 0x10: Extended Capability Register
//! - 0x18: Global Command Register
//! - 0x1C: Global Status Register
//! - 0x20: Root Table Address Register
//! - 0x24: Context Command Register
//! - 0x28: Fault Status Register
//! - 0x100+: IOTLB Registers
//!
//! # References
//!
//! - Intel VT-d Specification, Chapter 10 (Register Descriptions)
//! - Intel VT-d Specification, Chapter 3 (DMA Remapping)

use alloc::sync::Arc;
use core::mem::size_of;
use core::ptr::{self, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use spin::Mutex;
use x86_64::{PhysAddr, VirtAddr};

#[path = "register_window.rs"]
pub(crate) mod register_window;

#[cfg(feature = "init_probe")]
#[path = "init_probes.rs"]
pub(crate) mod init_probes;

#[cfg(feature = "device_probe")]
#[path = "device_probe.rs"]
pub mod device_probe;

use crate::dmar::DrhdEntry;
use crate::domain::{Domain, DomainId, DomainType};
use crate::fault::FaultRecord;
use crate::interrupt::{InterruptRemappingTable, DEFAULT_IR_ENTRIES};
use crate::{IommuError, IommuResult, PciDeviceId};
use mm::{
    arc_charge_bytes, buddy_allocator, phys_to_virt, try_reserve_heap, AdmittedMap, AdmittedVec,
    HeapCharge, HeapClass,
};

// ============================================================================
// Register Offsets
// ============================================================================

/// Version Register (32-bit, RO).
const VTD_REG_VER: usize = 0x00;

/// Capability Register (64-bit, RO).
const VTD_REG_CAP: usize = 0x08;

/// Extended Capability Register (64-bit, RO).
const VTD_REG_ECAP: usize = 0x10;

/// Global Command Register (32-bit, R/W).
const VTD_REG_GCMD: usize = 0x18;

/// Global Status Register (32-bit, RO).
const VTD_REG_GSTS: usize = 0x1C;

/// Root Table Address Register (64-bit, R/W).
const VTD_REG_RTADDR: usize = 0x20;

/// Context Command Register (64-bit, R/W).
const VTD_REG_CCMD: usize = 0x28;

/// Fault Status Register (32-bit, R/W1C).
const VTD_REG_FSTS: usize = 0x34;

/// Fault Event Control Register (32-bit, R/W).
const VTD_REG_FECTL: usize = 0x38;

/// Fault Event Data Register (32-bit, R/W).
const VTD_REG_FEDATA: usize = 0x3C;

/// Fault Event Address Register (32-bit, R/W).
const VTD_REG_FEADDR: usize = 0x40;
/// Invalidation Queue Head/Tail/Address registers.
const VTD_REG_IQH: usize = 0x80;
const VTD_REG_IQT: usize = 0x88;
const VTD_REG_IQA: usize = 0x90;

/// Interrupt Remapping Table Address Register (64-bit, R/W).
const VTD_REG_IRTA: usize = 0xB8;

/// IOTLB Registers offset (varies by capability).
const VTD_REG_IOTLB_BASE: usize = 0x100;

// ============================================================================
// Global Command/Status Bits
// ============================================================================

/// Translation Enable (GCMD.TE).
const GCMD_TE: u32 = 1 << 31;

/// Set Root Table Pointer (GCMD.SRTP).
const GCMD_SRTP: u32 = 1 << 30;

/// Write Buffer Flush (GCMD.WBF).
const GCMD_WBF: u32 = 1 << 27;

/// Queued Invalidation Enable (GCMD.QIE).
const GCMD_QIE: u32 = 1 << 26;

/// Interrupt Remapping Enable (GCMD.IRE).
const GCMD_IRE: u32 = 1 << 25;

/// Set Interrupt Remapping Table Pointer (one-shot command).
const GCMD_SIRTP: u32 = 1 << 24;

/// Translation Enable Status (GSTS.TES).
const GSTS_TES: u32 = 1 << 31;

/// Root Table Pointer Status (GSTS.RTPS).
const GSTS_RTPS: u32 = 1 << 30;

/// Write Buffer Flush Status (GSTS.WBFS).
const GSTS_WBFS: u32 = 1 << 27;

/// Interrupt Remapping Enable Status (GSTS.IRES).
const GSTS_IRES: u32 = 1 << 25;
const GSTS_IRTPS: u32 = 1 << 24;

/// Queued Invalidation Enable Status (GSTS.QIES) — mirror of GCMD.QIE.
const GSTS_QIES: u32 = 1 << 26;

/// Map persistent GSTS feature status bits back to GCMD enables.
///
/// GCMD is write-only; software must reconstruct the desired command from GSTS
/// before OR-ing new bits, or previously enabled features (IRE) are cleared.
/// One-shot commands such as SRTP and WBF must never be reconstructed from
/// acknowledgement bits and silently resubmitted by a later GCMD update.
#[inline]
fn gsts_to_gcmd(gsts: u32) -> u32 {
    let mut gcmd = 0u32;
    if gsts & GSTS_TES != 0 {
        gcmd |= GCMD_TE;
    }
    if gsts & GSTS_IRES != 0 {
        gcmd |= GCMD_IRE;
    }
    if gsts & GSTS_QIES != 0 {
        gcmd |= GCMD_QIE;
    }
    gcmd
}

/// GCMD bit update performed by [`VtdUnit::write_gcmd_and_wait`].
enum GcmdUpdate {
    Set(u32),
    Clear(u32),
}

/// GSTS acknowledgement expected for a GCMD update.
enum GcmdAck {
    Set(u32),
    Clear(u32),
}

// ============================================================================
// Capability Bits
// ============================================================================

/// Number of domains supported (CAP.ND).
const CAP_ND_MASK: u64 = 0x7;

/// Required Write Buffer Flushing (CAP.RWBF).
const CAP_RWBF: u64 = 1 << 4;

/// Maximum Guest Address Width (CAP.MGAW) - bits 37:32.
const CAP_MGAW_SHIFT: u64 = 16;
const CAP_MGAW_MASK: u64 = 0x3F;

/// Supported Adjusted Guest Address Width (CAP.SAGAW) - bits 12:8.
const CAP_SAGAW_SHIFT: u64 = 8;
const CAP_SAGAW_MASK: u64 = 0x1F;

/// Number of Fault Recording Registers (CAP.NFR) - bits 47:40.
const CAP_NFR_SHIFT: u64 = 40;
const CAP_NFR_MASK: u64 = 0xFF;

/// Page Selective Invalidation Support (CAP.PSI) - bit 39.
const CAP_PSI: u64 = 1 << 39;

/// Maximum Address Mask Value (CAP.MAMV) - bits 53:48.
const CAP_MAMV_SHIFT: u64 = 48;
const CAP_MAMV_MASK: u64 = 0x3F;

// ============================================================================
// Extended Capability Bits
// ============================================================================

/// Page-walk Coherency (ECAP.C) - bit 0.
const ECAP_C: u64 = 1 << 0;

/// Queued Invalidation Support (ECAP.QI).
const ECAP_QI: u64 = 1 << 1;

/// Device-TLB Support (ECAP.DT).
const ECAP_DT: u64 = 1 << 2;

/// Interrupt Remapping Support (ECAP.IR).
const ECAP_IR: u64 = 1 << 3;

/// Pass Through Support (ECAP.PT).
const ECAP_PT: u64 = 1 << 6;

// ============================================================================
// IOTLB Command Bits
// ============================================================================

/// IOTLB Invalidate (IVT).
const IOTLB_IVT: u64 = 1 << 63;

/// IOTLB Invalidation Request Granularity.
const IOTLB_IIRG_GLOBAL: u64 = 1 << 60;
const IOTLB_IIRG_DOMAIN: u64 = 2 << 60;
const IOTLB_IIRG_PAGE: u64 = 3 << 60;

/// Drain Reads (DR).
const IOTLB_DR: u64 = 1 << 49;

/// Drain Writes (DW).
const IOTLB_DW: u64 = 1 << 48;

// ============================================================================
// Context Command Bits
// ============================================================================

/// Context Invalidation Command (ICC).
const CCMD_ICC: u64 = 1 << 63;

/// Context Invalidation Request Granularity.
const CCMD_CIRG_GLOBAL: u64 = 1 << 61;
const CCMD_CIRG_DOMAIN: u64 = 2 << 61;
const CCMD_CIRG_DEVICE: u64 = 3 << 61;

const QI_DESCRIPTOR_BYTES: usize = 16;
const QI_QUEUE_BYTES: usize = 4096;
const QI_QUEUE_ENTRIES: usize = QI_QUEUE_BYTES / QI_DESCRIPTOR_BYTES;
const QI_POINTER_MASK: u64 = (QI_QUEUE_BYTES - QI_DESCRIPTOR_BYTES) as u64;
const FAULT_SOURCE_WORDS: usize = (u16::MAX as usize + 1) / 64;
const FAULT_DETAIL_SLOTS: usize = 32;
pub(crate) const MAX_FAULT_DRAIN_PER_PASS: usize = 1;
const FAULT_SLOT_EMPTY: u32 = 0;
const FAULT_SLOT_WRITING: u32 = 1;
const FAULT_SLOT_READY_BASE: u32 = 2;
/// Architectural IQH/IQT head/tail pointer field (bits 18:4). The queue used
/// here is only 4 KiB, so any decoded offset above `QI_POINTER_MASK` is invalid.
const QI_REGISTER_POINTER_MASK: u64 = 0x7_FFF0;
#[cfg(test)]
const QI_COMPLETION_POLL_LIMIT: usize = 1000;
#[cfg(not(test))]
const QI_COMPLETION_POLL_LIMIT: usize = 1_000_000;
#[cfg(test)]
const VTD_REG_POLL_LIMIT: usize = 1000;
#[cfg(not(test))]
const VTD_REG_POLL_LIMIT: usize = 1_000_000;
/// Minimum wall-clock wait window (~50 ms at 2 GHz TSC) before declaring a VT-d
/// hardware invalidation/command timeout on bare metal so busy PCIe DMA drains
/// do not falsely poison a healthy IOMMU unit.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const VTD_POLL_MIN_TSC_CYCLES: u64 = 100_000_000;
const QI_DESC_IEC_GLOBAL: u64 = 0x4;
const QI_ERROR_MASK: u32 = (1 << 4) | (1 << 5) | (1 << 6);

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
#[inline]
fn read_vtd_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: `rdtsc` is always available on x86_64 and has no memory side effects.
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
fn poll_until_budget<F>(max_spins: usize, mut check: F) -> bool
where
    F: FnMut() -> Option<bool>,
{
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    let start_tsc = read_vtd_tsc();
    let mut spins = 0usize;
    loop {
        if let Some(done) = check() {
            return done;
        }
        spins = spins.saturating_add(1);
        if spins >= max_spins {
            #[cfg(all(target_arch = "x86_64", target_os = "none"))]
            {
                if read_vtd_tsc().wrapping_sub(start_tsc) < VTD_POLL_MIN_TSC_CYCLES
                    && spins < max_spins.saturating_mul(16)
                {
                    core::hint::spin_loop();
                    continue;
                }
            }
            return false;
        }
        core::hint::spin_loop();
    }
}

fn qi_decode_pointer(register: u64) -> Option<u16> {
    let pointer = register & QI_REGISTER_POINTER_MASK;
    if pointer > QI_POINTER_MASK || pointer as usize % QI_DESCRIPTOR_BYTES != 0 {
        None
    } else {
        Some(pointer as u16)
    }
}

fn qi_descriptor_index(tail: u16) -> Option<usize> {
    let tail = tail as usize;
    if tail >= QI_QUEUE_BYTES || tail % QI_DESCRIPTOR_BYTES != 0 {
        None
    } else {
        Some(tail / QI_DESCRIPTOR_BYTES)
    }
}

fn qi_next_tail(tail: u16) -> Option<u16> {
    qi_descriptor_index(tail)?;
    let next = (tail as usize + QI_DESCRIPTOR_BYTES) % QI_QUEUE_BYTES;
    Some(next as u16)
}

fn qi_poll_completion<F>(expected: u16, marker: u32, mut read_state: F) -> bool
where
    F: FnMut() -> (u64, u32, u32),
{
    poll_until_budget(QI_COMPLETION_POLL_LIMIT, || {
        let (head, status, faults) = read_state();
        if faults & QI_ERROR_MASK != 0 {
            return Some(false);
        }
        match qi_decode_pointer(head) {
            Some(observed) if observed == expected && status == marker => Some(true),
            Some(_) => None,
            None => Some(false),
        }
    })
}

fn qi_complete_or_poison(poisoned: &AtomicBool, completed: bool) -> IommuResult<()> {
    if completed {
        Ok(())
    } else {
        poisoned.store(true, Ordering::Release);
        Err(IommuError::HardwareInitFailed)
    }
}

// ============================================================================
// Root/Context Table Structures
// ============================================================================

/// Root table entry (128-bit, but only lower 64 bits used).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RootEntry {
    /// Lower 64 bits: present bit + context table pointer.
    lo: u64,
    /// Upper 64 bits: reserved.
    hi: u64,
}

impl RootEntry {
    /// Present bit.
    const PRESENT: u64 = 1 << 0;
    /// Context table address mask (12-bit aligned).
    const CTP_MASK: u64 = !0xFFF;

    /// Create an empty (not present) entry.
    pub const fn empty() -> Self {
        Self { lo: 0, hi: 0 }
    }

    /// Create an entry pointing to a context table.
    pub const fn new(context_table_phys: u64) -> Self {
        Self {
            lo: (context_table_phys & Self::CTP_MASK) | Self::PRESENT,
            hi: 0,
        }
    }

    /// Check if present.
    pub const fn is_present(&self) -> bool {
        self.lo & Self::PRESENT != 0
    }

    /// Get context table physical address.
    pub const fn context_table_addr(&self) -> u64 {
        self.lo & Self::CTP_MASK
    }
}

/// Context table entry (128-bit).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ContextEntry {
    /// Lower 64 bits: present, fault processing, translation type, address width, second-level page table pointer.
    lo: u64,
    /// Upper 64 bits: domain ID, reserved.
    hi: u64,
}

impl ContextEntry {
    /// Present bit.
    const PRESENT: u64 = 1 << 0;
    /// Fault Processing Disable.
    const FPD: u64 = 1 << 1;
    /// Translation Type (bits 3:2).
    const TT_SHIFT: u64 = 2;
    /// Second-level page table pointer mask.
    const SLPTPTR_MASK: u64 = !0xFFF;
    /// Domain ID shift in hi.
    const DID_SHIFT: u64 = 8;
    /// Domain ID mask.
    const DID_MASK: u64 = 0xFFFF;

    /// Translation Type: Untranslated requests only.
    const TT_UNTRANSLATED: u64 = 0;
    /// Translation Type: Pass-through.
    const TT_PASSTHROUGH: u64 = 2;

    /// Create an empty (not present) entry.
    pub const fn empty() -> Self {
        Self { lo: 0, hi: 0 }
    }

    /// Create a quarantined entry (`P=0, FPD=1`) that blocks translation and
    /// directs VT-d hardware to suppress further fault recording for this SID.
    pub const fn quarantined() -> Self {
        Self {
            lo: Self::FPD,
            hi: 0,
        }
    }

    /// Check if Fault Processing Disable (`FPD`) is set.
    pub const fn is_fpd(&self) -> bool {
        self.lo & Self::FPD != 0
    }

    /// Create a context entry with second-level translation.
    ///
    /// # Arguments
    ///
    /// * `domain_id` - Domain identifier
    /// * `slpt_phys` - Second-level page table physical address
    /// * `agaw` - Adjusted Guest Address Width in bits (39 or 48 for supported domains)
    pub fn new_translated(domain_id: DomainId, slpt_phys: u64, agaw: u8) -> Self {
        match register_window::translated_context(domain_id, slpt_phys, agaw) {
            Some((lo, hi)) => Self { lo, hi },
            None => Self::empty(),
        }
    }

    /// Create a pass-through context entry (identity mapping).
    pub fn new_passthrough(domain_id: DomainId) -> Self {
        Self {
            lo: Self::PRESENT | (Self::TT_PASSTHROUGH << Self::TT_SHIFT),
            hi: (domain_id as u64) << Self::DID_SHIFT,
        }
    }

    /// Check if present.
    pub const fn is_present(&self) -> bool {
        self.lo & Self::PRESENT != 0
    }

    /// Get domain ID.
    pub const fn domain_id(&self) -> DomainId {
        ((self.hi >> Self::DID_SHIFT) & Self::DID_MASK) as DomainId
    }
}

/// Root table (256 entries, 4KB).
#[repr(C, align(4096))]
pub struct RootTable {
    entries: [RootEntry; 256],
}

impl RootTable {
    /// Create a new empty root table.
    pub const fn new() -> Self {
        Self {
            entries: [RootEntry::empty(); 256],
        }
    }
}

/// Context table (256 entries, 4KB).
#[repr(C, align(4096))]
pub struct ContextTable {
    entries: [ContextEntry; 256],
}

impl ContextTable {
    /// Create a new empty context table.
    pub const fn new() -> Self {
        Self {
            entries: [ContextEntry::empty(); 256],
        }
    }
}

// ============================================================================
// Memory Safety Limits
// ============================================================================

/// Maximum physical address reachable via the kernel direct map.
#[inline]
fn max_direct_map_phys() -> u64 {
    mm::direct_map_limit()
}

// ============================================================================
// VT-d Error Types
// ============================================================================

/// VT-d specific errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VtdError {
    /// Hardware not responding.
    HardwareTimeout,
    /// Unsupported hardware version.
    UnsupportedVersion,
    /// Required capability not present.
    MissingCapability,
    /// Translation enable failed.
    TranslationEnableFailed,
    /// Invalidation failed.
    InvalidationFailed,
    /// Root table allocation failed.
    RootTableAllocFailed,
    /// Context table allocation failed.
    ContextTableAllocFailed,
    /// Hardware initialization failed.
    HardwareInitFailed,
    /// Interrupt remapping table allocation failed.
    InterruptRemapAllocFailed,
    InvalidRegisterWindow,
    RegisterMappingFailed,
}

const VTD_MMIO_VIRT_BASE: u64 = 0xffff_ffff_6000_0000;
// LEAD-KSTACK-WINDOW-1: fixed windows stay above the kernel-stack region.
const _: () = assert!(VTD_MMIO_VIRT_BASE >= mm::KSTACK_REGION_END);
const VTD_MMIO_SLOT_BYTES: u64 = 0x1_0000;
const _: () = assert!(
    VTD_MMIO_VIRT_BASE + (crate::MAX_IOMMU_UNITS as u64) * VTD_MMIO_SLOT_BYTES
        <= 0xffff_ffff_6200_0000
);
static VTD_MMIO_SLOTS: Mutex<[Option<(u64, u64)>; crate::MAX_IOMMU_UNITS]> =
    Mutex::new([None; crate::MAX_IOMMU_UNITS]);

struct VtdRegisterMapping {
    slot: usize,
    phys_base: u64,
    virt_base: u64,
    mapped_bytes: usize,
    reserved_bytes: u64,
}

impl VtdRegisterMapping {
    #[cfg_attr(not(any(test, feature = "init_probe")), allow(dead_code))]
    fn new(phys_base: u64) -> Result<Self, VtdError> {
        Self::new_with_reserved_bytes(phys_base, register_window::PAGE_BYTES as u64)
    }

    fn new_with_reserved_bytes(phys_base: u64, reserved_bytes: u64) -> Result<Self, VtdError> {
        let min_bytes = register_window::PAGE_BYTES as u64;
        if phys_base == 0
            || phys_base & (min_bytes - 1) != 0
            || reserved_bytes < min_bytes
            || reserved_bytes & (min_bytes - 1) != 0
        {
            return Err(VtdError::InvalidRegisterWindow);
        }
        mm::checked_physical_range(phys_base, reserved_bytes)
            .ok_or(VtdError::InvalidRegisterWindow)?;
        let slot = {
            let mut slots = VTD_MMIO_SLOTS.lock();
            if slots.iter().flatten().any(|&(base, length)| {
                register_window::ranges_overlap_u64(phys_base, reserved_bytes, base, length)
            }) {
                return Err(VtdError::InvalidRegisterWindow);
            }
            let slot = slots
                .iter()
                .position(Option::is_none)
                .ok_or(VtdError::RegisterMappingFailed)?;
            slots[slot] = Some((phys_base, reserved_bytes));
            slot
        };
        let mut mapping = Self {
            slot,
            phys_base,
            virt_base: VTD_MMIO_VIRT_BASE + slot as u64 * VTD_MMIO_SLOT_BYTES,
            mapped_bytes: 0,
            reserved_bytes,
        };
        mapping.extend(register_window::PAGE_BYTES)?;
        Ok(mapping)
    }

    fn extend(&mut self, mapped_bytes: usize) -> Result<(), VtdError> {
        if mapped_bytes < self.mapped_bytes
            || mapped_bytes > register_window::MAX_WINDOW_BYTES
            || mapped_bytes & (register_window::PAGE_BYTES - 1) != 0
        {
            return Err(VtdError::InvalidRegisterWindow);
        }
        let next_reserved = self.reserved_bytes.max(mapped_bytes as u64);
        mm::checked_physical_range(self.phys_base, next_reserved)
            .ok_or(VtdError::InvalidRegisterWindow)?;
        {
            let mut slots = VTD_MMIO_SLOTS.lock();
            if slots.iter().enumerate().any(|(index, entry)| {
                index != self.slot
                    && entry.is_some_and(|(base, length)| {
                        register_window::ranges_overlap_u64(
                            self.phys_base,
                            next_reserved,
                            base,
                            length,
                        )
                    })
            }) {
                return Err(VtdError::InvalidRegisterWindow);
            }
            slots[self.slot] = Some((self.phys_base, next_reserved));
            self.reserved_bytes = next_reserved;
        }
        if mapped_bytes == self.mapped_bytes {
            return Ok(());
        }
        let offset = self.mapped_bytes as u64;
        let mut frame_allocator = mm::FrameAllocator::new();
        unsafe {
            mm::map_mmio(
                VirtAddr::new(self.virt_base + offset),
                PhysAddr::new(self.phys_base + offset),
                mapped_bytes - self.mapped_bytes,
                &mut frame_allocator,
            )
        }
        .map_err(|_| VtdError::RegisterMappingFailed)?;
        self.mapped_bytes = mapped_bytes;
        Ok(())
    }
}

impl Drop for VtdRegisterMapping {
    fn drop(&mut self) {
        if self.mapped_bytes != 0 {
            let mut frame_allocator = mm::FrameAllocator::new();
            if unsafe {
                mm::unmap_mmio(
                    VirtAddr::new(self.virt_base),
                    self.mapped_bytes,
                    &mut frame_allocator,
                )
            }
            .is_err()
            {
                return;
            }
        }
        VTD_MMIO_SLOTS.lock()[self.slot] = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextDisposition {
    /// The context may still be present or cached by hardware.
    PresentOrUnknown,
    /// The table entry is absent, but cache retirement was not acknowledged.
    ClearedNeedsFlush,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttachmentState {
    Preparing,
    Live,
    DetachingPresent,
    DetachingCleared,
    /// The context-present bit has been cleared as a fault-containment action.
    /// The record and Domain Arc remain durable until an explicit detach proves
    /// cache retirement and removes the quarantine tombstone.
    FaultQuarantined,
    Poisoned(ContextDisposition),
}

struct AttachmentRecord {
    domain_id: DomainId,
    /// Keeps the domain page tables alive until hardware ownership retires.
    /// Recovered firmware/unknown contexts cannot be tied to a registry Arc.
    domain: Option<Arc<Domain>>,
    state: AttachmentState,
    /// Pending quarantine cache invalidation that failed on an earlier pass
    /// and must be retried until hardware acknowledges it.
    pending_quarantine_inv: QuarantineInvalidation,
    /// Set when `attach_device` or `detach_device` must retire a quarantine
    /// `FPD=1` (`hi=0, did=0`) entry so retries after an invalidation timeout
    /// still flush `DID=0`.
    fpd_flush_pending: bool,
    /// Monotonic attachment generation tagging BME-disable completion so a
    /// concurrent detach+reattach cannot inherit a stale BME mark.
    bme_epoch: u64,
    /// True once PCI Bus Master Enable has been disabled for this epoch.
    bme_disabled: bool,
    /// True once at least one fault quarantine pass completed hardware
    /// invalidation and reached logging for this attachment.
    first_fault_logged: bool,
}

const MAX_QUARANTINED_UNATTACHED_SIDS: usize = 64;
const UNATTACHED_SID_BITMAP_WORDS: usize = 65536 / 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnattachedQuarantineEntry {
    source_id: u16,
    pending_inv: QuarantineInvalidation,
    bme_epoch: u64,
    bme_disabled: bool,
    logged: bool,
}

struct AttachmentRegistry {
    records: AdmittedMap<u16, AttachmentRecord>,
    /// Fixed-capacity cache of pending unattached SID entries (also serves as
    /// OOM fallback when heap-backed exact bitmaps cannot be allocated).
    quarantined_unattached_sids:
        [Option<UnattachedQuarantineEntry>; MAX_QUARANTINED_UNATTACHED_SIDS],
    quarantined_unattached_cursor: usize,
    /// Lazily heap-allocated exact 65536-bit membership bitmap covering every
    /// possible 16-bit PCI Source ID (`0x0000..=0xFFFF`) with zero eviction.
    /// A bit is set only after quarantine invalidation completes and cleared on attach.
    quarantined_unattached_bitmap: Option<alloc::vec::Vec<u64>>,
    /// Lazily heap-allocated exact 65536-bit BME-disabled bitmap for unattached SIDs.
    bme_disabled_unattached_bitmap: Option<alloc::vec::Vec<u64>>,
    /// OOM-only fallback flag when `quarantined_unattached_bitmap` could not be
    /// allocated and the 64-slot array wrapped.
    unattached_overflow_seen: bool,
    /// Aggregated pending invalidation from any evicted unattached slot so a
    /// failed invalidation is never dropped on 64-slot overflow.
    overflow_quarantine_inv: QuarantineInvalidation,
    /// Monotonic epoch counter for `AttachmentRecord`/`UnattachedQuarantineEntry`
    /// BME-disable tracking (starts at 1; 0 is reserved for unmatched fallback).
    next_bme_epoch: u64,
    /// True only while software can prove that every hardware-present context
    /// was published in `records`. Once lost, completeness is never restored by
    /// opportunistically discovering or detaching one context.
    complete: bool,
}

impl AttachmentRegistry {
    const fn new() -> Self {
        Self {
            records: AdmittedMap::new(HeapClass::Device),
            quarantined_unattached_sids: [None; MAX_QUARANTINED_UNATTACHED_SIDS],
            quarantined_unattached_cursor: 0,
            quarantined_unattached_bitmap: None,
            bme_disabled_unattached_bitmap: None,
            unattached_overflow_seen: false,
            overflow_quarantine_inv: QuarantineInvalidation::None,
            next_bme_epoch: 1,
            complete: true,
        }
    }

    fn bitmap_get(bitmap: &Option<alloc::vec::Vec<u64>>, source_id: u16) -> bool {
        let Some(words) = bitmap.as_ref() else {
            return false;
        };
        let idx = (source_id as usize) >> 6;
        let bit = 1u64 << (source_id & 63);
        words.get(idx).is_some_and(|w| (w & bit) != 0)
    }

    fn bitmap_set(bitmap: &mut Option<alloc::vec::Vec<u64>>, source_id: u16) -> bool {
        if bitmap.is_none() {
            let mut words = alloc::vec::Vec::new();
            if words
                .try_reserve_exact(UNATTACHED_SID_BITMAP_WORDS)
                .is_err()
            {
                return false;
            }
            words.resize(UNATTACHED_SID_BITMAP_WORDS, 0);
            *bitmap = Some(words);
        }
        if let Some(words) = bitmap.as_mut() {
            let idx = (source_id as usize) >> 6;
            let bit = 1u64 << (source_id & 63);
            if let Some(w) = words.get_mut(idx) {
                *w |= bit;
                return true;
            }
        }
        false
    }

    fn bitmap_clear(bitmap: &mut Option<alloc::vec::Vec<u64>>, source_id: u16) -> bool {
        let Some(words) = bitmap.as_mut() else {
            return false;
        };
        let idx = (source_id as usize) >> 6;
        let bit = 1u64 << (source_id & 63);
        if let Some(w) = words.get_mut(idx) {
            let was_set = (*w & bit) != 0;
            *w &= !bit;
            return was_set;
        }
        false
    }

    fn alloc_bme_epoch(&mut self) -> u64 {
        let epoch = self.next_bme_epoch;
        self.next_bme_epoch = self.next_bme_epoch.wrapping_add(1).max(1);
        epoch
    }

    fn mark_incomplete(&mut self) {
        self.complete = false;
    }

    fn find_unattached_quarantined(&self, source_id: u16) -> Option<UnattachedQuarantineEntry> {
        self.quarantined_unattached_sids
            .iter()
            .flatten()
            .copied()
            .find(|e| e.source_id == source_id)
    }

    fn upsert_unattached_quarantined(
        &mut self,
        source_id: u16,
        pending_inv: QuarantineInvalidation,
        bme_disabled: bool,
        logged: bool,
    ) -> u64 {
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .flatten()
            .find(|e| e.source_id == source_id)
        {
            slot.pending_inv = pending_inv;
            slot.bme_disabled = bme_disabled;
            slot.logged |= logged;
            return slot.bme_epoch;
        }
        let bme_epoch = self.alloc_bme_epoch();
        let entry = UnattachedQuarantineEntry {
            source_id,
            pending_inv,
            bme_epoch,
            bme_disabled,
            logged,
        };
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .find(|slot| slot.is_none())
        {
            *slot = Some(entry);
            return bme_epoch;
        }
        if self.quarantined_unattached_bitmap.is_none() {
            self.unattached_overflow_seen = true;
        }
        let idx = self.quarantined_unattached_cursor % MAX_QUARANTINED_UNATTACHED_SIDS;
        if let Some(evicted) = self.quarantined_unattached_sids[idx] {
            self.overflow_quarantine_inv =
                merge_quarantine_invalidation(self.overflow_quarantine_inv, evicted.pending_inv);
        }
        self.quarantined_unattached_sids[idx] = Some(entry);
        self.quarantined_unattached_cursor = (idx + 1) % MAX_QUARANTINED_UNATTACHED_SIDS;
        bme_epoch
    }

    fn clear_unattached_quarantined(&mut self, source_id: u16) -> bool {
        let mut found = Self::bitmap_clear(&mut self.quarantined_unattached_bitmap, source_id);
        let _ = Self::bitmap_clear(&mut self.bme_disabled_unattached_bitmap, source_id);
        for slot in &mut self.quarantined_unattached_sids {
            if let Some(entry) = *slot {
                if entry.source_id == source_id {
                    self.overflow_quarantine_inv = merge_quarantine_invalidation(
                        self.overflow_quarantine_inv,
                        entry.pending_inv,
                    );
                    *slot = None;
                    found = true;
                }
            }
        }
        found
    }

    fn complete_quarantine_invalidation(
        &mut self,
        source_id: u16,
        completed: QuarantineInvalidation,
    ) {
        if let Some(record) = self.records.get_mut(&source_id) {
            record.pending_quarantine_inv = QuarantineInvalidation::None;
            record.first_fault_logged = true;
        } else {
            let _ = Self::bitmap_set(&mut self.quarantined_unattached_bitmap, source_id);
        }
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .flatten()
            .find(|e| e.source_id == source_id)
        {
            slot.pending_inv = QuarantineInvalidation::None;
            slot.logged = true;
        }
        match (self.overflow_quarantine_inv, completed) {
            (QuarantineInvalidation::None, _) => {}
            (_, QuarantineInvalidation::GlobalBoth) => {
                self.overflow_quarantine_inv = QuarantineInvalidation::None;
            }
            (
                QuarantineInvalidation::ContextGlobalOnly,
                QuarantineInvalidation::ContextGlobalOnly,
            ) => {
                self.overflow_quarantine_inv = QuarantineInvalidation::None;
            }
            _ => {}
        }
    }

    fn bme_epoch_still_active(&self, source_id: u16, expected_epoch: u64) -> bool {
        if expected_epoch == 0 {
            return false;
        }
        if let Some(record) = self.records.get(&source_id) {
            return record.bme_epoch == expected_epoch
                && record.state == AttachmentState::FaultQuarantined
                && !record.bme_disabled;
        }
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter()
            .flatten()
            .find(|e| e.source_id == source_id)
        {
            return slot.bme_epoch == expected_epoch && !slot.bme_disabled;
        }
        false
    }

    fn mark_bme_disabled(&mut self, source_id: u16, expected_epoch: u64) {
        if expected_epoch == 0 {
            return;
        }
        if let Some(record) = self.records.get_mut(&source_id) {
            if record.bme_epoch == expected_epoch {
                record.bme_disabled = true;
            }
            return;
        }
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .flatten()
            .find(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
        {
            slot.bme_disabled = true;
            let _ = Self::bitmap_set(&mut self.bme_disabled_unattached_bitmap, source_id);
        }
    }
}

/// Outcome of a fault-quarantine pass for one source ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuarantineDisposition {
    /// First quarantine (or a present/mismatched hardware context was revoked).
    NewlyQuarantined,
    /// Source ID was already quarantined with no present hardware context.
    AlreadyQuarantined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuarantineSourceOutcome {
    pub(crate) disposition: QuarantineDisposition,
    pub(crate) needs_bme_disable: bool,
    pub(crate) bme_epoch: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QuarantinedContextOutcome {
    /// Hardware DID cleared when the entry had `P=1`.
    prev_domain: Option<DomainId>,
    /// True when the context entry was written (setting `P=0, FPD=1`).
    fpd_written: bool,
    /// True when the entry was already `P=0, FPD=1` before this pass.
    already_fpd_silent: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuarantineInvalidation {
    None,
    ContextGlobalOnly,
    DeviceContextAndGlobalIotlb(DomainId),
    GlobalBoth,
}

#[inline]
fn merge_quarantine_invalidation(
    a: QuarantineInvalidation,
    b: QuarantineInvalidation,
) -> QuarantineInvalidation {
    match (a, b) {
        (QuarantineInvalidation::None, other) | (other, QuarantineInvalidation::None) => other,
        (QuarantineInvalidation::ContextGlobalOnly, QuarantineInvalidation::ContextGlobalOnly) => {
            QuarantineInvalidation::ContextGlobalOnly
        }
        (
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(d1),
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(d2),
        ) if d1 == d2 => QuarantineInvalidation::DeviceContextAndGlobalIotlb(d1),
        _ => QuarantineInvalidation::GlobalBoth,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QuarantinePlan {
    disposition: QuarantineDisposition,
    invalidation: QuarantineInvalidation,
    ownership_mismatch: bool,
    needs_bme_disable: bool,
    bme_epoch: u64,
}

/// Rewrite one context entry to `P=0, FPD=1` (`ContextEntry::quarantined()`).
///
/// Safe to invoke on live MMIO/table memory with `table_lock` held, and on
/// stack-resident `ContextEntry` values in hosted unit tests.
fn apply_context_quarantine_entry(entry: &mut ContextEntry) -> QuarantinedContextOutcome {
    if !entry.is_present() {
        if entry.is_fpd() {
            return QuarantinedContextOutcome {
                prev_domain: None,
                fpd_written: false,
                already_fpd_silent: true,
            };
        }
        let quarantined = ContextEntry::quarantined();
        unsafe {
            write_volatile(&mut entry.lo, quarantined.lo);
            core::sync::atomic::fence(Ordering::Release);
            write_volatile(&mut entry.hi, quarantined.hi);
        }
        return QuarantinedContextOutcome {
            prev_domain: None,
            fpd_written: true,
            already_fpd_silent: false,
        };
    }

    let domain_id = entry.domain_id();
    let quarantined = ContextEntry::quarantined();
    unsafe {
        write_volatile(&mut entry.lo, quarantined.lo);
        core::sync::atomic::fence(Ordering::Release);
        write_volatile(&mut entry.hi, quarantined.hi);
    }
    QuarantinedContextOutcome {
        prev_domain: Some(domain_id),
        fpd_written: true,
        already_fpd_silent: false,
    }
}

/// Update `registry` and decide the minimal sound cache invalidation for a
/// fault from `source_id` given the hardware context transition `outcome`.
///
/// - Fixes `iommu-4`: an unattached SID with `prev_domain == None` is NOT an
///   ownership mismatch and MUST leave `registry.complete` intact.
/// - Fixes `iommu-3`: a repeat fault from an already-quarantined SID with no
///   present context requires zero cache invalidations.
fn plan_fault_quarantine(
    registry: &mut AttachmentRegistry,
    source_id: u16,
    outcome: QuarantinedContextOutcome,
) -> QuarantinePlan {
    if let Some(record) = registry.records.get_mut(&source_id) {
        let already_quarantined = record.state == AttachmentState::FaultQuarantined;
        let ownership_mismatch = outcome
            .prev_domain
            .is_some_and(|domain| domain != record.domain_id);
        record.state = AttachmentState::FaultQuarantined;
        let needs_bme_disable = !record.bme_disabled;
        let step_inv =
            if already_quarantined && !ownership_mismatch && outcome.prev_domain.is_none() {
                if outcome.fpd_written {
                    QuarantineInvalidation::ContextGlobalOnly
                } else {
                    QuarantineInvalidation::None
                }
            } else {
                match (ownership_mismatch, outcome.prev_domain) {
                    (false, Some(did)) => QuarantineInvalidation::DeviceContextAndGlobalIotlb(did),
                    _ => QuarantineInvalidation::GlobalBoth,
                }
            };
        let invalidation = merge_quarantine_invalidation(record.pending_quarantine_inv, step_inv);
        record.pending_quarantine_inv = invalidation;
        let bme_epoch = record.bme_epoch;
        let first_fault_logged = record.first_fault_logged;
        if ownership_mismatch {
            registry.mark_incomplete();
        }
        let disposition = if already_quarantined
            && first_fault_logged
            && !ownership_mismatch
            && outcome.prev_domain.is_none()
        {
            QuarantineDisposition::AlreadyQuarantined
        } else {
            QuarantineDisposition::NewlyQuarantined
        };
        return QuarantinePlan {
            disposition,
            invalidation,
            ownership_mismatch,
            needs_bme_disable,
            bme_epoch,
        };
    }

    // No attachment record exists for `source_id`.
    if outcome.prev_domain.is_some() {
        // A hardware context was present without a matching software record:
        // genuine ownership mismatch -> fail closed and mark incomplete.
        registry.mark_incomplete();
        let bme_epoch = registry.upsert_unattached_quarantined(
            source_id,
            QuarantineInvalidation::GlobalBoth,
            false,
            false,
        );
        return QuarantinePlan {
            disposition: QuarantineDisposition::NewlyQuarantined,
            invalidation: QuarantineInvalidation::GlobalBoth,
            ownership_mismatch: true,
            needs_bme_disable: true,
            bme_epoch,
        };
    }

    // Neither a software record nor a present hardware context exists:
    // consistent unattached state — preserve `registry.complete`.
    let existing = registry.find_unattached_quarantined(source_id);
    let in_exact_bitmap =
        AttachmentRegistry::bitmap_get(&registry.quarantined_unattached_bitmap, source_id);
    let already_logged = in_exact_bitmap
        || existing.is_some_and(|e| e.logged)
        || (registry.quarantined_unattached_bitmap.is_none() && registry.unattached_overflow_seen);
    let prev_inv = existing.map_or(QuarantineInvalidation::None, |e| e.pending_inv);
    let prev_bme_disabled = existing.is_some_and(|e| e.bme_disabled)
        || AttachmentRegistry::bitmap_get(&registry.bme_disabled_unattached_bitmap, source_id);
    let step_inv = if outcome.fpd_written {
        QuarantineInvalidation::ContextGlobalOnly
    } else {
        QuarantineInvalidation::None
    };
    let invalidation = merge_quarantine_invalidation(
        merge_quarantine_invalidation(prev_inv, registry.overflow_quarantine_inv),
        step_inv,
    );
    let bme_epoch = registry.upsert_unattached_quarantined(
        source_id,
        invalidation,
        prev_bme_disabled,
        already_logged,
    );
    QuarantinePlan {
        disposition: if already_logged {
            QuarantineDisposition::AlreadyQuarantined
        } else {
            QuarantineDisposition::NewlyQuarantined
        },
        invalidation,
        ownership_mismatch: false,
        needs_bme_disable: !prev_bme_disabled,
        bme_epoch,
    }
}

struct PendingFaultDetail {
    state: AtomicU32,
    lo: AtomicU64,
    hi: AtomicU64,
}

impl PendingFaultDetail {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(FAULT_SLOT_EMPTY),
            lo: AtomicU64::new(0),
            hi: AtomicU64::new(0),
        }
    }
}

struct PendingFaultQueue {
    claimed: [AtomicU64; FAULT_SOURCE_WORDS],
    pending: [AtomicU64; FAULT_SOURCE_WORDS],
    details: [PendingFaultDetail; FAULT_DETAIL_SLOTS],
    overflow: AtomicBool,
    work_pending: AtomicBool,
    /// Serializes the hardware-capture producer against process-context
    /// completion. IRQ capture never waits: while drain owns the pipeline the
    /// FRCD F bits remain the durable queue and are retried on the next tick.
    pipeline_claim: AtomicBool,
    recapture_needed: AtomicBool,
    interrupt_masked: AtomicBool,
    cursor: AtomicU32,
}

impl PendingFaultQueue {
    const fn new() -> Self {
        Self {
            claimed: [const { AtomicU64::new(0) }; FAULT_SOURCE_WORDS],
            pending: [const { AtomicU64::new(0) }; FAULT_SOURCE_WORDS],
            details: [const { PendingFaultDetail::new() }; FAULT_DETAIL_SLOTS],
            overflow: AtomicBool::new(false),
            work_pending: AtomicBool::new(false),
            pipeline_claim: AtomicBool::new(false),
            recapture_needed: AtomicBool::new(false),
            interrupt_masked: AtomicBool::new(false),
            cursor: AtomicU32::new(0),
        }
    }

    #[inline]
    fn source_word(source_id: u16) -> (usize, u64) {
        let source = usize::from(source_id);
        (source / 64, 1u64 << (source % 64))
    }

    fn publish(&self, record: FaultRecord, lo: u64, hi: u64) -> bool {
        let (word, bit) = Self::source_word(record.source_id);
        if self.claimed[word].fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            // Capture and drain share `pipeline_claim`, so completion cannot run
            // concurrently. Repeated SIDs within one hardware scan coalesce into
            // the already-owned pending isolation transaction.
            self.pending[word].fetch_or(bit, Ordering::Release);
            self.work_pending.store(true, Ordering::Release);
            return true;
        }

        let ready_state = u32::from(record.source_id) + FAULT_SLOT_READY_BASE;
        let mut detail_published = false;
        for slot in &self.details {
            if slot
                .state
                .compare_exchange(
                    FAULT_SLOT_EMPTY,
                    FAULT_SLOT_WRITING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                slot.lo.store(lo, Ordering::Relaxed);
                slot.hi.store(hi, Ordering::Relaxed);
                slot.state.store(ready_state, Ordering::Release);
                detail_published = true;
                break;
            }
        }
        if !detail_published {
            // SID remains durable in the bitmaps. Process context can still
            // quarantine it, but detail loss escalates the whole unit.
            self.mark_overflow();
        }
        self.pending[word].fetch_or(bit, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
        detail_published
    }

    fn mark_overflow(&self) {
        self.overflow.store(true, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn mark_interrupt_masked(&self) {
        self.interrupt_masked.store(true, Ordering::Release);
    }

    fn try_claim_capture(&self) -> bool {
        self.pipeline_claim
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn release_capture(&self) {
        self.pipeline_claim.store(false, Ordering::Release);
    }

    fn begin_capture(&self) {
        // Clear first. Any contender arriving during this scan sets the level
        // back to true, and release_capture never overwrites it.
        self.recapture_needed.store(false, Ordering::Release);
    }

    fn request_recapture(&self) {
        self.recapture_needed.store(true, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn try_claim_drain(&self) -> bool {
        self.pipeline_claim
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn begin_drain(&self) {
        // Clear first. Any IRQ publication racing after this point sets the bit
        // back to true and therefore cannot have its wakeup overwritten.
        self.work_pending.store(false, Ordering::Release);
    }

    fn release_drain(&self) {
        if self.has_pending_sources()
            || self.overflow.load(Ordering::Acquire)
            || self.recapture_needed.load(Ordering::Acquire)
        {
            self.work_pending.store(true, Ordering::Release);
        }
        self.pipeline_claim.store(false, Ordering::Release);
    }

    fn take_overflow(&self) -> bool {
        self.overflow.swap(false, Ordering::AcqRel)
    }

    fn has_pending_sources(&self) -> bool {
        self.pending
            .iter()
            .any(|word| word.load(Ordering::Acquire) != 0)
    }

    fn has_work(&self) -> bool {
        self.work_pending.load(Ordering::Acquire)
            || self.overflow.load(Ordering::Acquire)
            || self.recapture_needed.load(Ordering::Acquire)
            || self.has_pending_sources()
    }

    fn detail(&self, source_id: u16) -> Option<FaultRecord> {
        let ready_state = u32::from(source_id) + FAULT_SLOT_READY_BASE;
        for slot in &self.details {
            if slot.state.load(Ordering::Acquire) == ready_state {
                return FaultRecord::from_raw(
                    slot.lo.load(Ordering::Relaxed),
                    slot.hi.load(Ordering::Relaxed),
                );
            }
        }
        None
    }

    fn claim_pending_attempt(&self, source_id: u16) -> bool {
        let (word, bit) = Self::source_word(source_id);
        self.pending[word].fetch_and(!bit, Ordering::AcqRel) & bit != 0
    }

    fn retry(&self, source_id: u16) {
        let (word, bit) = Self::source_word(source_id);
        self.pending[word].fetch_or(bit, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn complete(&self, source_id: u16) {
        let ready_state = u32::from(source_id) + FAULT_SLOT_READY_BASE;
        for slot in &self.details {
            if slot
                .state
                .compare_exchange(
                    ready_state,
                    FAULT_SLOT_EMPTY,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                break;
            }
        }
        let (word, bit) = Self::source_word(source_id);
        self.claimed[word].fetch_and(!bit, Ordering::AcqRel);
    }

    fn drain_with<F>(&self, max_attempts: usize, mut consume: F) -> usize
    where
        F: FnMut(u16, Option<FaultRecord>) -> bool,
    {
        if max_attempts == 0 {
            return 0;
        }
        // The drain budget is intentionally one SID per unit and
        // progress pass. A word-granular cursor therefore lets a repeatedly
        // republished low SID starve every higher SID in the same word. Keep a
        // source-granular round-robin cursor and visit the starting word in two
        // pieces so each SID is considered exactly once per invocation.
        const FAULT_SOURCE_COUNT: usize = FAULT_SOURCE_WORDS * 64;
        let start_source =
            usize::try_from(self.cursor.load(Ordering::Relaxed)).unwrap_or(0) % FAULT_SOURCE_COUNT;
        let start_word = start_source / 64;
        let start_bit = start_source % 64;
        let mut attempts = 0usize;
        let mut completed = 0usize;

        let mut drain_bits = |word: usize, mut bits: u64| -> bool {
            while bits != 0 && attempts < max_attempts {
                let bit_index = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let source = word * 64 + bit_index;
                let source_id = u16::try_from(source).expect("fault SID bitmap is 16-bit");
                if !self.claim_pending_attempt(source_id) {
                    continue;
                }
                attempts += 1;
                self.cursor.store(
                    u32::try_from((source + 1) % FAULT_SOURCE_COUNT)
                        .expect("fault cursor fits u32"),
                    Ordering::Relaxed,
                );
                if consume(source_id, self.detail(source_id)) {
                    self.complete(source_id);
                    completed += 1;
                } else {
                    self.retry(source_id);
                }
            }
            attempts >= max_attempts
        };

        let start_suffix =
            self.pending[start_word].load(Ordering::Acquire) & (u64::MAX << start_bit);
        if drain_bits(start_word, start_suffix) {
            return completed;
        }

        for offset in 1..FAULT_SOURCE_WORDS {
            let word = (start_word + offset) % FAULT_SOURCE_WORDS;
            if drain_bits(word, self.pending[word].load(Ordering::Acquire)) {
                return completed;
            }
        }

        if start_bit != 0 {
            let start_prefix =
                self.pending[start_word].load(Ordering::Acquire) & ((1u64 << start_bit) - 1);
            let _ = drain_bits(start_word, start_prefix);
        }
        completed
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct QiDescriptor {
    lo: u64,
    hi: u64,
}

impl QiDescriptor {
    fn wait(status_phys: u64, marker: u32) -> Self {
        // WAIT, SW and FN: write status only after earlier invalidations retire,
        // and fence subsequent descriptors. Completion storage is retained.
        Self {
            lo: 0x65 | (u64::from(marker) << 32),
            hi: status_phys,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheInvalidation {
    ContextDevice {
        domain_id: DomainId,
        source_id: u16,
    },
    ContextGlobal,
    IotlbPage {
        domain_id: DomainId,
        iova: u64,
        addr_mask: u8,
    },
    IotlbDomain(DomainId),
    IotlbGlobal,
}

impl CacheInvalidation {
    fn descriptor(self) -> QiDescriptor {
        match self {
            // VT-d Spec §6.5.2.1: Device-selective Context-Cache Invalidate
            // encodes Type=1, G=3 (0x31), DID in bits 31:16, SID in bits 47:32.
            Self::ContextDevice {
                domain_id,
                source_id,
            } => QiDescriptor {
                lo: 0x31 | (u64::from(domain_id) << 16) | (u64::from(source_id) << 32),
                hi: 0,
            },
            Self::ContextGlobal => QiDescriptor { lo: 0x11, hi: 0 },
            // VT-d Spec §6.5.2.3: Page-Selective-within-Domain IOTLB Invalidate
            // encodes Type=2, G=3, DW=1, DR=1 (0xF2), DID in bits 31:16, and
            // hi = aligned_iova | AM (with IH=0 to also flush paging caches).
            Self::IotlbPage {
                domain_id,
                iova,
                addr_mask,
            } => QiDescriptor {
                lo: 0xf2 | (u64::from(domain_id) << 16),
                hi: (iova & !0xFFF) | u64::from(addr_mask & 0x3F),
            },
            // Drain reads and writes for domain/global IOTLB granularities.
            Self::IotlbDomain(did) => QiDescriptor {
                lo: 0xe2 | (u64::from(did) << 16),
                hi: 0,
            },
            Self::IotlbGlobal => QiDescriptor { lo: 0xd2, hi: 0 },
        }
    }
}

/// Compute the Page-Selective IOTLB Invalidation (PSI) request covering
/// `[iova, iova + size)` when supported by `cap` (`CAP.PSI` and `CAP.MAMV`),
/// or fall back to domain-wide invalidation.
fn select_iotlb_invalidation(
    cap: u64,
    domain_id: DomainId,
    iova: u64,
    size: usize,
) -> CacheInvalidation {
    if (cap & CAP_PSI) == 0 || size == 0 || (iova & 0xFFF) != 0 {
        return CacheInvalidation::IotlbDomain(domain_id);
    }
    let pages = size.div_ceil(4096) as u64;
    let Some(byte_span) = pages.checked_mul(4096) else {
        return CacheInvalidation::IotlbDomain(domain_id);
    };
    let Some(end_inclusive) = iova.checked_add(byte_span - 1) else {
        return CacheInvalidation::IotlbDomain(domain_id);
    };
    let page_diff = (iova ^ end_inclusive) >> 12;
    let addr_mask = if page_diff == 0 {
        0u32
    } else {
        64 - page_diff.leading_zeros()
    };
    let mamv = ((cap >> CAP_MAMV_SHIFT) & CAP_MAMV_MASK) as u32;
    if addr_mask <= mamv && addr_mask <= 39 {
        let shift = 12 + addr_mask;
        let align_mask = if shift >= 64 {
            u64::MAX
        } else {
            (1u64 << shift) - 1
        };
        CacheInvalidation::IotlbPage {
            domain_id,
            iova: iova & !align_mask,
            addr_mask: addr_mask as u8,
        }
    } else {
        CacheInvalidation::IotlbDomain(domain_id)
    }
}

struct QueuedInvalidationQueue {
    phys: u64,
    virt: *mut QiDescriptor,
    tail: u16,
    status: *mut u32,
    marker: u32,
}

unsafe impl Send for QueuedInvalidationQueue {}

impl Drop for QueuedInvalidationQueue {
    fn drop(&mut self) {
        if self.phys != 0 {
            buddy_allocator::free_physical_pages(
                x86_64::structures::paging::PhysFrame::containing_address(PhysAddr::new(self.phys)),
                2,
            );
        }
    }
}

fn begin_detach_state(state: AttachmentState) -> Option<(AttachmentState, bool)> {
    match state {
        AttachmentState::Live | AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown) => {
            Some((AttachmentState::DetachingPresent, false))
        }
        AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush) => {
            Some((AttachmentState::DetachingCleared, true))
        }
        AttachmentState::FaultQuarantined => Some((AttachmentState::DetachingCleared, true)),
        AttachmentState::Preparing
        | AttachmentState::DetachingPresent
        | AttachmentState::DetachingCleared => None,
    }
}

fn attach_completion_state(context_ok: bool, iotlb_ok: bool) -> AttachmentState {
    if context_ok && iotlb_ok {
        AttachmentState::Live
    } else {
        AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown)
    }
}

fn detach_completion_state(context_ok: bool, iotlb_ok: bool) -> Option<AttachmentState> {
    if context_ok && iotlb_ok {
        None
    } else {
        Some(AttachmentState::Poisoned(
            ContextDisposition::ClearedNeedsFlush,
        ))
    }
}

fn attachment_records_have_domain<'a>(
    mut records: impl Iterator<Item = &'a AttachmentRecord>,
    domain_id: DomainId,
) -> bool {
    records.any(|record| record.domain_id == domain_id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IotlbRetirementScope {
    Skip,
    Domain,
    Global,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TranslationDisableAction {
    AlreadyDisabled,
    ClearTe,
    Reject,
}

fn translation_disable_action(
    registry_complete: bool,
    registry_empty: bool,
    command_state_healthy: bool,
    software_enabled: bool,
    hardware_tes: bool,
) -> TranslationDisableAction {
    if !registry_complete
        || !registry_empty
        || !command_state_healthy
        || software_enabled != hardware_tes
    {
        TranslationDisableAction::Reject
    } else if software_enabled {
        TranslationDisableAction::ClearTe
    } else {
        TranslationDisableAction::AlreadyDisabled
    }
}

fn iotlb_retirement_scope(registry_complete: bool, domain_attached: bool) -> IotlbRetirementScope {
    if !registry_complete {
        IotlbRetirementScope::Global
    } else if domain_attached {
        IotlbRetirementScope::Domain
    } else {
        IotlbRetirementScope::Skip
    }
}

#[inline]
fn valid_context_table_phys(phys: u64) -> bool {
    phys != 0 && phys < max_direct_map_phys()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TranslationEnableAction {
    AlreadyEnabled,
    SetTe,
    Reject,
}

fn translation_enable_action(
    software_enabled: bool,
    hardware_tes: bool,
) -> TranslationEnableAction {
    match (software_enabled, hardware_tes) {
        (true, true) => TranslationEnableAction::AlreadyEnabled,
        (false, false) => TranslationEnableAction::SetTe,
        _ => TranslationEnableAction::Reject,
    }
}

#[inline]
fn fault_interrupt_update_allowed(enable: bool, sticky_overflow_mask: bool) -> bool {
    !enable || !sticky_overflow_mask
}

// ============================================================================
// VT-d Unit
// ============================================================================

/// Parsed PCI DMA scope entry from a DRHD table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PciScopeMatch {
    Endpoint {
        bus: u8,
        device: u8,
        function: u8,
    },
    Bridge {
        bridge_bus: u8,
        bridge_device: u8,
        bridge_function: u8,
        secondary_bus: u8,
        subordinate_bus: u8,
    },
}

impl PciScopeMatch {
    fn matches(self, device: &PciDeviceId) -> bool {
        match self {
            Self::Endpoint {
                bus,
                device: d,
                function: f,
            } => bus == device.bus && d == device.device && f == device.function,
            Self::Bridge {
                bridge_bus,
                bridge_device,
                bridge_function,
                secondary_bus,
                subordinate_bus,
            } => {
                (device.bus == bridge_bus
                    && device.device == bridge_device
                    && device.function == bridge_function)
                    || (device.bus >= secondary_bus && device.bus <= subordinate_bus)
            }
        }
    }
}

/// Intel VT-d hardware unit driver.
///
/// Manages a single VT-d IOMMU unit discovered via ACPI DMAR table.
pub struct VtdUnit {
    _register_mapping: VtdRegisterMapping,
    /// Register base virtual address.
    reg_base: u64,

    /// PCI segment this unit handles.
    segment: u16,

    /// Whether this unit handles all PCI devices.
    include_pci_all: bool,

    /// Specific PCI endpoint / bridge scopes handled (if not include_pci_all).
    device_scopes: AdmittedVec<PciScopeMatch>,

    /// Hardware version.
    version: (u8, u8),

    /// Capability register value.
    cap: u64,

    /// Extended capability register value.
    ecap: u64,

    /// Root table physical address.
    root_table_phys: AtomicU64,

    /// Lock protecting root/context table programming.
    /// Prevents data races when concurrent operations modify translation tables.
    table_lock: Mutex<()>,

    /// Whether translation is enabled.
    translation_enabled: AtomicBool,

    /// Whether the one-shot SRTP command for the immutable root-table address
    /// has been acknowledged by hardware.
    root_pointer_loaded: AtomicBool,

    /// An SRTP timeout leaves command retirement ambiguous; never resubmit or
    /// enable translation for this unit after that point.
    root_pointer_poisoned: AtomicBool,

    /// Interrupt remapping table (if enabled).
    /// Wrapped in Arc for safe sharing and Mutex for interior mutability.
    ir_table: Mutex<Option<Arc<InterruptRemappingTable>>>,

    /// Ambiguous IRE command state. Once set, IRTA and any retained table are
    /// quarantined for this unit's lifetime and all setup/retry paths fail closed.
    ir_poisoned: AtomicBool,

    /// Driver-owned queued-invalidation ring. Retained on QIE or completion
    /// ambiguity because hardware may continue fetching descriptors from it.
    qi_queue: Mutex<Option<QueuedInvalidationQueue>>,
    qi_poisoned: AtomicBool,

    /// Attached devices (source ID -> domain ID).
    ///
    /// This is the authoritative software ownership record. An entry
    /// is published before the hardware context-present bit and is removed only
    /// after both cache invalidations have completed. Thus `has_domain()` also
    /// covers in-progress and poisoned hardware state.
    attached_devices: Mutex<AttachmentRegistry>,

    /// A command timeout makes cache retirement ambiguous. Once poisoned, new
    /// mapping/attachment work is rejected and attachment ownership is retained
    /// so callers quarantine rather than reuse DMA-visible memory.
    cache_poisoned: AtomicBool,

    /// IOTLB register offset.
    iotlb_offset: usize,

    /// Fault recording register offset.
    fault_offset: usize,

    /// IRQ-safe fault ownership. The source bitmap is the durable minimum;
    /// bounded detail slots retain raw FRCD words when capacity permits.
    pending_faults: PendingFaultQueue,

    /// Serializes complete IOTLB, CCMD, and GCMD
    /// command/acknowledgement transactions so one completion cannot satisfy a
    /// competing submitter and pending GCMD commands cannot clobber each other.
    cmd_lock: Mutex<()>,

    /// Whole-heap charge for the production `Arc<VtdUnit>` allocation.
    _arc_heap_charge: Option<HeapCharge>,
}

impl VtdUnit {
    /// Create a new VT-d unit from DRHD information.
    ///
    /// # Arguments
    ///
    /// * `drhd` - DRHD entry from ACPI DMAR table
    ///
    /// # Returns
    ///
    /// Initialized VT-d unit or error
    pub fn new(drhd: &DrhdEntry) -> Result<Self, VtdError> {
        let mut register_mapping = VtdRegisterMapping::new_with_reserved_bytes(
            drhd.register_base(),
            drhd.register_size_bytes(),
        )?;
        let reg_base = register_mapping.virt_base;

        // Read version register
        let ver = unsafe { Self::read_reg32(reg_base, VTD_REG_VER) };

        // Read capability registers
        let cap = unsafe { Self::read_reg64(reg_base, VTD_REG_CAP) };
        let ecap = unsafe { Self::read_reg64(reg_base, VTD_REG_ECAP) };

        // Reject reserved CAP.ND == 7 (Intel VT-d Spec §10.4.2).
        if (cap & CAP_ND_MASK) == 7 {
            return Err(VtdError::InvalidRegisterWindow);
        }

        // Always enforce the firmware-declared DRHD register-set size
        // (`4096 << N`, Intel VT-d §8.3) so hardware never maps beyond the
        // declared MMIO window regardless of `VER_REG.MAJOR`.
        let window =
            register_window::decode_bounded(ver, cap, ecap, Some(drhd.register_size_bytes()))
                .ok_or(VtdError::InvalidRegisterWindow)?;
        let supported_agaw = ((cap >> 8) & 0x1f) as u8;
        if register_window::common_kernel_address_width([supported_agaw]).is_none() {
            return Err(VtdError::InvalidRegisterWindow);
        }
        register_mapping.extend(window.mapped_bytes)?;
        let version = window.version;

        // If hardware page-table walks are non-coherent (ECAP.C == 0), latch the
        // crate-wide cache-flush requirement so SLPT/IRTE/Root/Context/QI writes
        // issue CLFLUSH + MFENCE before hardware invalidation.
        if (ecap & ECAP_C) == 0 {
            crate::mark_non_coherent_unit();
        }

        // Polling is the only wired fault producer today. Explicitly mask the
        // unconfigured fault vector before any later unit publication instead
        // of relying on firmware/reset state.
        unsafe { crate::fault::set_fault_interrupt_enabled(reg_base, false) };

        // Calculate IOTLB register offset
        let iotlb_offset = window.iotlb_offset;

        // Calculate fault recording register offset
        let fault_offset = window.fault_offset;

        // Extract PCI device/bridge scopes (ignoring non-PCI IOAPIC/HPET scopes
        // and walking multi-hop bridge hierarchies).
        let segment = drhd.segment();
        let mut device_scopes = AdmittedVec::new(HeapClass::Device);
        device_scopes
            .try_reserve_exact(drhd.device_scopes().len())
            .map_err(|_| VtdError::HardwareInitFailed)?;
        for scope in drhd.device_scopes() {
            match scope.scope_type {
                crate::dmar::DeviceScopeType::PciEndpoint => {
                    if let Some((bus, dev, func)) = scope.resolve_target_bdf(segment) {
                        device_scopes
                            .push_reserved(PciScopeMatch::Endpoint {
                                bus,
                                device: dev,
                                function: func,
                            })
                            .map_err(|_| VtdError::HardwareInitFailed)?;
                    }
                }
                crate::dmar::DeviceScopeType::PciBridge => {
                    if let Some((
                        (bridge_bus, bridge_device, bridge_function),
                        (secondary_bus, subordinate_bus),
                    )) = scope.resolve_bridge_scope(segment)
                    {
                        device_scopes
                            .push_reserved(PciScopeMatch::Bridge {
                                bridge_bus,
                                bridge_device,
                                bridge_function,
                                secondary_bus,
                                subordinate_bus,
                            })
                            .map_err(|_| VtdError::HardwareInitFailed)?;
                    }
                }
                _ => {}
            }
        }

        Ok(Self {
            _register_mapping: register_mapping,
            reg_base,
            segment: drhd.segment(),
            include_pci_all: drhd.include_pci_all(),
            device_scopes,
            version,
            cap,
            ecap,
            root_table_phys: AtomicU64::new(0),
            table_lock: Mutex::new(()),
            translation_enabled: AtomicBool::new(false),
            root_pointer_loaded: AtomicBool::new(false),
            root_pointer_poisoned: AtomicBool::new(false),
            ir_table: Mutex::new(None),
            ir_poisoned: AtomicBool::new(false),
            qi_queue: Mutex::new(None),
            qi_poisoned: AtomicBool::new(false),
            attached_devices: Mutex::new(AttachmentRegistry::new()),
            cache_poisoned: AtomicBool::new(false),
            iotlb_offset,
            fault_offset,
            pending_faults: PendingFaultQueue::new(),
            cmd_lock: Mutex::new(()),
            _arc_heap_charge: None,
        })
    }

    pub fn try_new_arc(drhd: &DrhdEntry) -> Result<Arc<Self>, VtdError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| VtdError::HardwareInitFailed)?;
        let reservation =
            try_reserve_heap(HeapClass::Device, bytes).map_err(|_| VtdError::HardwareInitFailed)?;
        let mut unit = Self::new(drhd)?;
        let charge = reservation
            .commit()
            .map_err(|_| VtdError::HardwareInitFailed)?;
        unit._arc_heap_charge = Some(charge);
        Arc::try_new(unit).map_err(|_| VtdError::HardwareInitFailed)
    }

    /// Get PCI segment.
    #[inline]
    pub fn segment(&self) -> u16 {
        self.segment
    }

    /// Whether this unit is an `INCLUDE_PCI_ALL` catch-all DRHD.
    #[inline]
    pub fn include_pci_all(&self) -> bool {
        self.include_pci_all
    }

    /// Whether hardware page-table walks are cache-coherent (`ECAP.C == 1`).
    #[inline]
    pub fn supports_page_walk_coherency(&self) -> bool {
        (self.ecap & ECAP_C) != 0
    }

    #[inline]
    fn flush_cache_if_needed(&self, ptr: *const u8, len: usize) {
        if !self.supports_page_walk_coherency() {
            crate::flush_vtd_cache_range(ptr, len);
        }
    }

    /// Check if this unit explicitly lists `device` in its DRHD device scopes.
    pub fn handles_device_explicit(&self, device: &PciDeviceId) -> bool {
        if device.segment != self.segment {
            return false;
        }
        self.device_scopes.iter().any(|scope| scope.matches(device))
    }

    /// Check if this unit handles a specific device.
    pub fn handles_device(&self, device: &PciDeviceId) -> bool {
        if device.segment != self.segment {
            return false;
        }

        if self.include_pci_all {
            return true;
        }

        self.handles_device_explicit(device)
    }

    /// Check if a domain is attached to this unit.
    pub fn has_domain(&self, domain_id: DomainId) -> bool {
        let devices = self.attached_devices.lock();
        attachment_records_have_domain(devices.records.values(), domain_id)
    }

    /// True iff this unit's attachment registry is complete and `device` has no
    /// active or pending attachment record in any domain (kernel or VM).
    pub fn is_device_unattached(&self, device: &PciDeviceId) -> bool {
        let devices = self.attached_devices.lock();
        devices.complete && !devices.records.contains_key(&device.source_id())
    }

    fn attachment_registry_state(&self, domain_id: DomainId) -> (bool, bool) {
        let devices = self.attached_devices.lock();
        (
            devices.complete,
            attachment_records_have_domain(devices.records.values(), domain_id),
        )
    }

    /// Whether invalidation state is known-good for new map/unmap work.
    #[inline]
    pub fn cache_healthy(&self) -> bool {
        !self.cache_poisoned.load(Ordering::Acquire) && !self.qi_poisoned.load(Ordering::Acquire)
    }

    /// True when hardware may still dereference an IR table owned by this unit.
    /// Callers must retain the unit even if initialization is being aborted.
    pub(crate) fn owns_ambiguous_ir_table(&self) -> bool {
        self.ir_table.lock().is_some() || self.qi_queue.lock().is_some()
    }

    #[inline]
    fn requires_queued_invalidation(&self) -> bool {
        self.version.0 >= 6
    }

    fn setup_queued_invalidation(&self) -> Result<(), VtdError> {
        let mut slot = self.qi_queue.lock();
        if self.qi_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        let _cmd_guard = self.cmd_lock.lock();
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        if slot.is_some() {
            return if gsts & GSTS_QIES != 0 {
                Ok(())
            } else {
                self.qi_poisoned.store(true, Ordering::Release);
                Err(VtdError::HardwareInitFailed)
            };
        }
        if self.ecap & ECAP_QI == 0 {
            return Err(VtdError::MissingCapability);
        }
        if gsts & GSTS_QIES != 0 {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }

        let frame =
            buddy_allocator::alloc_physical_pages(2).ok_or(VtdError::InterruptRemapAllocFailed)?;
        let phys = frame.start_address().as_u64();
        if phys == 0 || phys > max_direct_map_phys() - 2 * QI_QUEUE_BYTES as u64 {
            buddy_allocator::free_physical_pages(frame, 2);
            return Err(VtdError::InterruptRemapAllocFailed);
        }
        let virt = phys_to_virt(frame.start_address());
        unsafe { ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, 2 * QI_QUEUE_BYTES) };
        self.flush_cache_if_needed(virt.as_ptr::<u8>(), 2 * QI_QUEUE_BYTES);
        *slot = Some(QueuedInvalidationQueue {
            phys,
            virt: virt.as_mut_ptr::<QiDescriptor>(),
            tail: 0,
            status: (virt.as_u64() + QI_QUEUE_BYTES as u64) as *mut u32,
            marker: 0,
        });

        core::sync::atomic::fence(Ordering::SeqCst);
        unsafe {
            Self::write_reg64(self.reg_base, VTD_REG_IQA, phys);
            Self::write_reg64(self.reg_base, VTD_REG_IQT, 0);
        }
        if let Err(error) =
            self.write_gcmd_and_wait_locked(GcmdUpdate::Set(GCMD_QIE), GcmdAck::Set(GSTS_QIES))
        {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(error);
        }
        let head = qi_decode_pointer(unsafe { Self::read_reg64(self.reg_base, VTD_REG_IQH) });
        if head != Some(0) {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }
        Ok(())
    }

    pub(crate) fn invalidate_interrupt_entry_cache(&self) -> IommuResult<()> {
        let mut slot = self.qi_queue.lock();
        let _cmd = self.cmd_lock.lock();
        let queue = slot.as_mut().ok_or(IommuError::NotInitialized)?;
        self.submit_qi_locked(
            queue,
            QiDescriptor {
                lo: QI_DESC_IEC_GLOBAL,
                hi: 0,
            },
        )
    }

    /// Caller holds qi_queue then cmd_lock. Never reuse any descriptor/storage
    /// after an ambiguous completion; the owning unit remains quarantined.
    fn submit_qi_locked(
        &self,
        queue: &mut QueuedInvalidationQueue,
        request: QiDescriptor,
    ) -> IommuResult<()> {
        if self.qi_poisoned.load(Ordering::Acquire) {
            return Err(IommuError::HardwareInitFailed);
        }
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        let faults = unsafe { Self::read_reg32(self.reg_base, VTD_REG_FSTS) };
        if gsts & GSTS_QIES == 0 || faults & QI_ERROR_MASK != 0 {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(IommuError::HardwareInitFailed);
        }
        let head = qi_decode_pointer(unsafe { Self::read_reg64(self.reg_base, VTD_REG_IQH) })
            .ok_or_else(|| {
                self.qi_poisoned.store(true, Ordering::Release);
                IommuError::HardwareInitFailed
            })?;
        if head != queue.tail {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(IommuError::HardwareInitFailed);
        }
        let index = qi_descriptor_index(queue.tail).ok_or_else(|| {
            self.qi_poisoned.store(true, Ordering::Release);
            IommuError::HardwareInitFailed
        })?;
        debug_assert!(index < QI_QUEUE_ENTRIES);
        let wait_tail = qi_next_tail(queue.tail).ok_or(IommuError::HardwareInitFailed)?;
        let wait_index = qi_descriptor_index(wait_tail).ok_or(IommuError::HardwareInitFailed)?;
        let next = qi_next_tail(wait_tail).ok_or(IommuError::HardwareInitFailed)?;
        queue.marker = queue.marker.wrapping_add(1).max(1);
        let wait = QiDescriptor::wait(queue.phys + QI_QUEUE_BYTES as u64, queue.marker);
        unsafe {
            write_volatile(queue.status, 0);
            write_volatile(queue.virt.add(index), request);
            write_volatile(queue.virt.add(wait_index), wait);
            self.flush_cache_if_needed(queue.status as *const u8, core::mem::size_of::<u32>());
            self.flush_cache_if_needed(queue.virt.add(index) as *const u8, QI_DESCRIPTOR_BYTES);
            self.flush_cache_if_needed(
                queue.virt.add(wait_index) as *const u8,
                QI_DESCRIPTOR_BYTES,
            );
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        queue.tail = next;
        unsafe { Self::write_reg64(self.reg_base, VTD_REG_IQT, next as u64) };
        // P3-2-F1: head consumption alone is not an invalidation completion.
        let completed = qi_poll_completion(next, queue.marker, || unsafe {
            (
                Self::read_reg64(self.reg_base, VTD_REG_IQH),
                read_volatile(queue.status),
                Self::read_reg32(self.reg_base, VTD_REG_FSTS),
            )
        });
        core::sync::atomic::fence(Ordering::SeqCst);
        qi_complete_or_poison(&self.qi_poisoned, completed)
    }

    fn invalidate_cache_raw(
        &self,
        request: CacheInvalidation,
        nonblocking: bool,
    ) -> IommuResult<()> {
        if !self.translation_enabled.load(Ordering::Acquire) {
            return Err(IommuError::NotInitialized);
        }
        self.invalidate_cache_raw_inner(request, nonblocking)
    }

    fn invalidate_cache_raw_inner(
        &self,
        request: CacheInvalidation,
        nonblocking: bool,
    ) -> IommuResult<()> {
        // The mode cannot change between selection and completion. Try callers
        // acquire every lock with try_lock before any hardware mutation.
        let mut slot = if nonblocking {
            self.qi_queue.try_lock().ok_or(IommuError::WouldBlock)?
        } else {
            self.qi_queue.lock()
        };
        let _cmd = if nonblocking {
            self.cmd_lock.try_lock().ok_or(IommuError::WouldBlock)?
        } else {
            self.cmd_lock.lock()
        };
        if self.qi_poisoned.load(Ordering::Acquire) {
            return Err(IommuError::HardwareInitFailed);
        }
        let enabled = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_QIES != 0;
        match (enabled, slot.as_mut()) {
            (true, Some(queue)) => return self.submit_qi_locked(queue, request.descriptor()),
            (false, None) if !self.requires_queued_invalidation() => {}
            _ => {
                self.qi_poisoned.store(true, Ordering::Release);
                return Err(IommuError::HardwareInitFailed);
            }
        }
        match request {
            CacheInvalidation::ContextDevice { .. } | CacheInvalidation::ContextGlobal => {
                self.wait_context_complete()?;
                let command = match request {
                    CacheInvalidation::ContextDevice {
                        domain_id,
                        source_id,
                    } => {
                        CCMD_ICC
                            | CCMD_CIRG_DEVICE
                            | u64::from(domain_id)
                            | (u64::from(source_id) << 16)
                    }
                    _ => CCMD_ICC | CCMD_CIRG_GLOBAL,
                };
                unsafe { Self::write_reg64(self.reg_base, VTD_REG_CCMD, command) };
                self.wait_context_complete()
            }
            CacheInvalidation::IotlbPage {
                domain_id,
                iova,
                addr_mask,
            } => {
                self.wait_iotlb_complete()?;
                let iva = (iova & !0xFFF) | u64::from(addr_mask & 0x3F);
                let command = IOTLB_IVT
                    | IOTLB_DR
                    | IOTLB_DW
                    | IOTLB_IIRG_PAGE
                    | (u64::from(domain_id) << 32);
                unsafe {
                    Self::write_reg64(self.reg_base, self.iotlb_offset, iva);
                    Self::write_reg64(self.reg_base, self.iotlb_offset + 8, command);
                }
                self.wait_iotlb_complete()
            }
            CacheInvalidation::IotlbDomain(_) | CacheInvalidation::IotlbGlobal => {
                self.wait_iotlb_complete()?;
                let command = IOTLB_IVT
                    | IOTLB_DR
                    | IOTLB_DW
                    | match request {
                        CacheInvalidation::IotlbDomain(did) => {
                            IOTLB_IIRG_DOMAIN | (u64::from(did) << 32)
                        }
                        _ => IOTLB_IIRG_GLOBAL,
                    };
                unsafe { Self::write_reg64(self.reg_base, self.iotlb_offset + 8, command) };
                self.wait_iotlb_complete()
            }
        }
    }

    /// Allocation-free state update used by attach/detach rollback paths.
    fn set_attachment_state(
        &self,
        source_id: u16,
        domain_id: DomainId,
        state: AttachmentState,
    ) -> IommuResult<()> {
        let mut devices = self.attached_devices.lock();
        match devices.records.get_mut(&source_id) {
            Some(record) if record.domain_id == domain_id => {
                record.state = state;
                Ok(())
            }
            _ => {
                devices.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                Err(IommuError::HardwareInitFailed)
            }
        }
    }

    fn poison_attachment(
        &self,
        source_id: u16,
        domain_id: DomainId,
        disposition: ContextDisposition,
    ) {
        self.cache_poisoned.store(true, Ordering::Release);
        let _ =
            self.set_attachment_state(source_id, domain_id, AttachmentState::Poisoned(disposition));
    }

    /// Get the domain ID for a device given its source ID.
    ///
    /// # Arguments
    ///
    /// * `source_id` - PCI source ID (bus << 8 | device << 3 | function)
    ///
    /// # Returns
    ///
    /// Domain ID if the device is attached, None otherwise.
    pub fn get_device_domain(&self, source_id: u16) -> Option<DomainId> {
        self.attached_devices
            .lock()
            .records
            .get(&source_id)
            .map(|record| record.domain_id)
    }

    pub fn try_get_device_domain(&self, source_id: u16) -> Result<Option<DomainId>, IommuError> {
        let devices = self
            .attached_devices
            .try_lock()
            .ok_or(IommuError::WouldBlock)?;
        Ok(devices
            .records
            .get(&source_id)
            .map(|record| record.domain_id))
    }

    /// Check whether translation is currently enabled for this unit.
    #[inline]
    pub fn translation_enabled(&self) -> bool {
        self.translation_enabled.load(Ordering::Acquire)
    }

    /// Check whether interrupt remapping is supported by hardware.
    #[inline]
    pub fn supports_interrupt_remapping(&self) -> bool {
        self.ecap & ECAP_IR != 0
    }

    /// Set up interrupt remapping for this VT-d unit.
    ///
    /// Interrupt remapping is critical for secure device passthrough as it prevents
    /// malicious devices from injecting arbitrary interrupts to the host. Without IR,
    /// a compromised device could trigger arbitrary interrupt vectors, potentially
    /// escaping VM isolation.
    ///
    /// # Arguments
    ///
    /// * `required` - If true, failure to enable IR is a fatal error
    ///
    /// # Returns
    ///
    /// * `Ok(true)` - Interrupt remapping successfully enabled
    /// * `Ok(false)` - IR not supported and not required (safe to continue without)
    /// * `Err(VtdError)` - IR required but setup failed (fail-closed)
    ///
    /// # Security
    ///
    /// - Fail-closed when `required=true`: if platform requires IR, failure aborts initialization
    /// - Table allocation failure with `required=false` gracefully degrades
    /// - Ambiguous GCMD.IRE failure retains IRTA/table and poisons retries
    ///
    /// # Hardware Flow
    ///
    /// 1. Check ECAP.IR for hardware support
    /// 2. Allocate interrupt remapping table (256 entries default)
    /// 3. Program IRTA register with table address
    /// 4. Set SIRTP and await IRTPS before enabling IRE
    /// 5. Poll GSTS.IRES until set (hardware acknowledgment)
    /// Validate IR/QI/TES preconditions before mutating hardware on any unit,
    /// so an incompatible later unit cannot leave earlier units with active
    /// empty interrupt-remapping tables on initialization failure.
    pub(crate) fn preflight_interrupt_remapping(&self, required: bool) -> Result<(), VtdError> {
        if self.ir_poisoned.load(Ordering::Acquire) || self.qi_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        let (gsts, fsts) = {
            let _cmd_guard = self.cmd_lock.lock();
            unsafe {
                (
                    Self::read_reg32(self.reg_base, VTD_REG_GSTS),
                    Self::read_reg32(self.reg_base, VTD_REG_FSTS),
                )
            }
        };
        // Reject firmware-active translation or queued invalidation on EVERY
        // unit before Phase 2 mutates any unit's IRTA/GCMD.IRE, and reject any
        // pending QI fault bits that would poison the first global invalidation.
        if gsts & (GSTS_TES | GSTS_QIES) != 0 {
            return Err(VtdError::HardwareInitFailed);
        }
        if (self.ecap & ECAP_QI) != 0 && (fsts & QI_ERROR_MASK) != 0 {
            return Err(VtdError::HardwareInitFailed);
        }
        if !self.supports_interrupt_remapping() {
            return if required {
                Err(VtdError::MissingCapability)
            } else {
                Ok(())
            };
        }
        if self.ecap & ECAP_QI == 0 {
            return Err(VtdError::MissingCapability);
        }
        if gsts & GSTS_IRES != 0 {
            return Err(VtdError::HardwareInitFailed);
        }
        Ok(())
    }

    pub fn setup_interrupt_remapping(&self, required: bool) -> Result<bool, VtdError> {
        // Serialize setup to avoid double-programming IRTA/GCMD
        // and dropping a live table while hardware is racing.
        // Hold the mutex across the entire setup to prevent concurrent callers.
        let mut ir_slot = self.ir_table.lock();
        if self.ir_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        if ir_slot.is_some() {
            self.setup_queued_invalidation()?;
            // Table presence proves lifetime only; GSTS.IRES is hardware truth.
            let _cmd_guard = self.cmd_lock.lock();
            let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
            if gsts & (GSTS_IRES | GSTS_IRTPS) == GSTS_IRES | GSTS_IRTPS {
                return Ok(true);
            }
            self.ir_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }

        // Check hardware support
        if !self.supports_interrupt_remapping() {
            return if required {
                // Platform requires IR but hardware doesn't support it - fail closed
                Err(VtdError::MissingCapability)
            } else {
                // IR not supported but not required - continue without
                Ok(false)
            };
        }

        // Firmware-enabled IR without a driver-owned table is not a reusable
        // starting state. Overwriting IRTA while IRE is live could redirect
        // hardware to an incompletely initialized table.
        {
            let _cmd_guard = self.cmd_lock.lock();
            let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
            if gsts & GSTS_IRES != 0 {
                self.ir_poisoned.store(true, Ordering::Release);
                return Err(VtdError::HardwareInitFailed);
            }
        }

        // IRTE reuse is safe only with an acknowledged IEC invalidation. Do
        // not enable interrupt remapping on hardware without queued invalidation.
        self.setup_queued_invalidation()?;

        // Allocate interrupt remapping table
        // Default 256 entries (4KB, fits in one page)
        let table = match InterruptRemappingTable::try_allocate_arc(DEFAULT_IR_ENTRIES) {
            Ok(t) => t,
            Err(_) => {
                return if required {
                    Err(VtdError::HardwareInitFailed)
                } else {
                    // Allocation failed but not required - degrade gracefully
                    Ok(false)
                };
            }
        };

        // Program IRTA, SIRTP and IRE while retaining cmd_lock through both the
        // acknowledgement and software-state publication. A timeout is
        // ambiguous: IRES may change later, so never issue a stale-status
        // rollback or free/overwrite the table. Publish it as quarantined and
        // permanently reject retries for this unit.
        let _cmd_guard = self.cmd_lock.lock();
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        if gsts & GSTS_IRES != 0 {
            self.ir_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }
        let irta = table.irta_value(false);
        unsafe {
            Self::write_reg64(self.reg_base, VTD_REG_IRTA, irta);
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let enable_result = self
            .write_gcmd_and_wait_locked(GcmdUpdate::Set(GCMD_SIRTP), GcmdAck::Set(GSTS_IRTPS))
            .and_then(|()| {
                self.write_gcmd_and_wait_locked(GcmdUpdate::Set(GCMD_IRE), GcmdAck::Set(GSTS_IRES))
            });
        *ir_slot = Some(table);
        if let Err(error) = enable_result {
            self.ir_poisoned.store(true, Ordering::Release);
            return Err(error);
        }

        Ok(true)
    }

    /// Allocate and initialize the root table if not already present.
    ///
    /// This method uses CAS to handle concurrent allocation attempts, ensuring
    /// only one root table is installed even with multiple CPUs racing.
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Root table is ready (either already existed or was allocated)
    /// * `Err(VtdError)` - Allocation failed
    pub fn init_root_table(&self) -> Result<(), VtdError> {
        // Fast path: check if already allocated
        let current = self.root_table_phys.load(Ordering::Acquire);
        if current != 0 {
            // Validate existing root table is within direct map
            if current >= max_direct_map_phys() {
                return Err(VtdError::RootTableAllocFailed);
            }
            return Ok(());
        }

        // Allocate a physical frame for the root table
        let frame =
            buddy_allocator::alloc_physical_pages(1).ok_or(VtdError::RootTableAllocFailed)?;
        let phys = frame.start_address().as_u64();

        // Validate frame is within direct map range
        if phys >= max_direct_map_phys() {
            buddy_allocator::free_physical_pages(frame, 1);
            return Err(VtdError::RootTableAllocFailed);
        }

        // Zero the root table before publishing
        let virt = phys_to_virt(frame.start_address());
        unsafe {
            ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, size_of::<RootTable>());
        }
        self.flush_cache_if_needed(virt.as_ptr::<u8>(), size_of::<RootTable>());

        // Atomically install the root table (only if still zero)
        match self
            .root_table_phys
            .compare_exchange(0, phys, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => Ok(()),
            Err(existing) => {
                // Another CPU installed a table; free our redundant allocation
                buddy_allocator::free_physical_pages(frame, 1);
                // Validate the table installed by the other CPU
                if existing >= max_direct_map_phys() {
                    Err(VtdError::RootTableAllocFailed)
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Ensure a context table exists for the given bus.
    ///
    /// This method allocates a context table if one doesn't exist for the specified
    /// PCI bus. Uses CAS to handle concurrent allocation attempts.
    ///
    /// # Arguments
    ///
    /// * `bus` - PCI bus number (0-255)
    ///
    /// # Returns
    ///
    /// * `Ok(&mut ContextTable)` - Reference to the context table
    /// * `Err(IommuError)` - Allocation failed or root table not initialized
    ///
    /// # Safety
    ///
    /// Caller must hold `table_lock` to serialize table updates.
    fn ensure_context_table(&self, bus: u8) -> IommuResult<&'static mut ContextTable> {
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 {
            return Err(IommuError::NotInitialized);
        }
        if root_phys >= max_direct_map_phys() {
            return Err(IommuError::HardwareInitFailed);
        }

        // Get reference to root table
        let root_virt = phys_to_virt(PhysAddr::new(root_phys));
        let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };

        // Check if context table already exists for this bus
        // We use atomic operations on the root entry's lo field to handle races
        let entry_ptr = unsafe { root_table.entries.as_mut_ptr().add(bus as usize) };
        let entry_lo_ptr = entry_ptr as *mut u64;
        let entry_atomic: &AtomicU64 = unsafe { &*(entry_lo_ptr as *const AtomicU64) };

        let current = entry_atomic.load(Ordering::Acquire);
        if current & RootEntry::PRESENT != 0 {
            // Context table already exists
            let ctx_phys = current & RootEntry::CTP_MASK;
            if !valid_context_table_phys(ctx_phys) {
                return Err(IommuError::HardwareInitFailed);
            }
            let ctx_virt = phys_to_virt(PhysAddr::new(ctx_phys));
            return Ok(unsafe { &mut *ctx_virt.as_mut_ptr::<ContextTable>() });
        }

        // Allocate a new context table
        let frame =
            buddy_allocator::alloc_physical_pages(1).ok_or(IommuError::PageTableAllocFailed)?;
        let ctx_phys = frame.start_address().as_u64();

        // Validate frame is within direct map range
        if !valid_context_table_phys(ctx_phys) {
            buddy_allocator::free_physical_pages(frame, 1);
            return Err(IommuError::PageTableAllocFailed);
        }

        // Zero the context table before publishing
        let ctx_virt = phys_to_virt(frame.start_address());
        unsafe {
            ptr::write_bytes(ctx_virt.as_mut_ptr::<u8>(), 0, size_of::<ContextTable>());
        }
        self.flush_cache_if_needed(ctx_virt.as_ptr::<u8>(), size_of::<ContextTable>());

        // Atomically install the root entry (only if still zero)
        let new_entry = RootEntry::new(ctx_phys);
        match entry_atomic.compare_exchange(0, new_entry.lo, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                self.flush_cache_if_needed(entry_ptr as *const u8, size_of::<RootEntry>());
                Ok(unsafe { &mut *ctx_virt.as_mut_ptr::<ContextTable>() })
            }
            Err(existing) => {
                // Another CPU installed an entry; free our allocation
                buddy_allocator::free_physical_pages(frame, 1);

                // Validate the entry installed by the other CPU
                if existing & RootEntry::PRESENT == 0 {
                    return Err(IommuError::HardwareInitFailed);
                }
                let ctx_phys_existing = existing & RootEntry::CTP_MASK;
                if !valid_context_table_phys(ctx_phys_existing) {
                    return Err(IommuError::HardwareInitFailed);
                }
                let ctx_virt_existing = phys_to_virt(PhysAddr::new(ctx_phys_existing));
                Ok(unsafe { &mut *ctx_virt_existing.as_mut_ptr::<ContextTable>() })
            }
        }
    }

    /// Attach a device to a domain.
    ///
    /// Sets up the context table entry for the device. This configures the IOMMU
    /// to translate DMA requests from the device using the domain's address space.
    ///
    /// # Arguments
    ///
    /// * `device` - PCI device identifier (bus:device.function)
    /// * `domain` - Target domain for DMA isolation
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Device successfully attached
    /// * `Err(IommuError)` - Attachment failed
    ///
    /// # Security
    ///
    /// - Requires root table and translation to be enabled (fail-closed)
    /// - Rejects duplicate attachments
    /// - Validates domain page table root is within direct map
    /// - Uses proper memory ordering for context entry publication
    pub fn attach_device(&self, device: &PciDeviceId, domain: &Arc<Domain>) -> IommuResult<()> {
        self.attach_device_internal(device, domain, false)
    }

    /// Install a device context entry strictly BEFORE `enable_translation()`
    /// turns on `GCMD.TE` (used to map firmware RMRR devices before DMA
    /// remapping goes live). `enable_translation()` performs the global
    /// context-cache and IOTLB invalidations immediately before setting TE.
    pub(crate) fn attach_device_pre_translation(
        &self,
        device: &PciDeviceId,
        domain: &Arc<Domain>,
    ) -> IommuResult<()> {
        self.attach_device_internal(device, domain, true)
    }

    fn attach_device_internal(
        &self,
        device: &PciDeviceId,
        domain: &Arc<Domain>,
        pre_translation: bool,
    ) -> IommuResult<()> {
        let source_id = device.source_id();

        // Fail-closed: require cache health and the expected translation phase.
        if pre_translation {
            if self.translation_enabled() {
                return Err(IommuError::HardwareInitFailed);
            }
        } else if self.root_table_phys.load(Ordering::Acquire) == 0 || !self.translation_enabled() {
            return Err(IommuError::NotInitialized);
        }
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }

        // Serialize context publication with detach and translation lifecycle.
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        if pre_translation {
            if self.translation_enabled() {
                return Err(IommuError::HardwareInitFailed);
            }
            self.init_root_table()
                .map_err(|_| IommuError::HardwareInitFailed)?;
        } else if !self.translation_enabled() {
            return Err(IommuError::HardwareInitFailed);
        }

        // Admission happens before even inspecting a possibly-live hardware
        // entry, so recovery publication cannot fail after ambiguity is found.
        {
            let mut devices = self.attached_devices.lock();
            if devices.records.contains_key(&source_id) {
                return Err(IommuError::DeviceAlreadyAttached);
            }
            if devices.records.ensure_capacity_for(1).is_err() {
                // We have not inspected the context yet; firmware or an earlier
                // owner may already have left it present. Poison before return
                // so map/unmap can never treat this unit as safely untracked.
                devices.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                return Err(IommuError::PageTableAllocFailed);
            }
        }

        // Get or allocate context table for this bus
        let context_table = match self.ensure_context_table(device.bus) {
            Ok(table) => table,
            Err(error) => {
                if matches!(
                    error,
                    IommuError::HardwareInitFailed | IommuError::NotInitialized
                ) {
                    // A structurally invalid or unexpectedly absent published
                    // root/context pointer means software can no longer prove
                    // it has enumerated every hardware-visible context.
                    let mut devices = self.attached_devices.lock();
                    devices.mark_incomplete();
                    self.cache_poisoned.store(true, Ordering::Release);
                }
                return Err(error);
            }
        };

        // Calculate context table index: (device << 3) | function
        let ctx_index = ((device.device as usize) << 3) | (device.function as usize);
        let entry = &mut context_table.entries[ctx_index];

        // An untracked present entry is already hardware-visible. Recover its
        // ownership into the software registry if possible, poison the unit,
        // and fail closed rather than allowing map/unmap to skip it.
        if entry.is_present() {
            let hardware_domain = entry.domain_id();
            let mut devices = self.attached_devices.lock();
            devices.mark_incomplete();
            if devices.records.contains_key(&source_id) {
                return Err(IommuError::DeviceAlreadyAttached);
            }
            let bme_epoch = devices.alloc_bme_epoch();
            let recorded = devices
                .records
                .insert_unique_reserved(
                    source_id,
                    AttachmentRecord {
                        domain_id: hardware_domain,
                        domain: None,
                        state: AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown),
                        pending_quarantine_inv: QuarantineInvalidation::None,
                        fpd_flush_pending: false,
                        bme_epoch,
                        bme_disabled: false,
                        first_fault_logged: false,
                    },
                )
                .is_ok();

            // An untracked firmware/previous-owner context must not remain live
            // merely because the requested attach is rejected. Revoke PRESENT
            // first, retain a tombstone when publication succeeded, and retire
            // both device-context and global translation caches before return.
            unsafe {
                write_volatile(&mut entry.lo, ContextEntry::empty().lo);
                core::sync::atomic::fence(Ordering::Release);
                write_volatile(&mut entry.hi, 0);
            }
            self.flush_cache_if_needed(
                entry as *const ContextEntry as *const u8,
                size_of::<ContextEntry>(),
            );
            if recorded {
                if let Some(record) = devices.records.get_mut(&source_id) {
                    record.state = AttachmentState::FaultQuarantined;
                }
            }
            // Prior cached DID for an untracked context entry is unknown/untrusted,
            // so retire the entire context cache globally instead of guessing DID.
            let context_result = self.invalidate_context_global_raw();
            let iotlb_result = self.invalidate_iotlb_global_raw();
            self.cache_poisoned.store(true, Ordering::Release);
            let _ = context_result.and(iotlb_result);
            return Err(IommuError::HardwareInitFailed);
        }

        // (Layer 2, authoritative DMA-isolation boundary): The
        // domain id is written into the context-entry hi dword
        // (new_translated/new_passthrough below) and into IOTLB/context
        // invalidation commands. It MUST be < THIS unit's hardware-supported
        // domain count (CAP.ND via num_domains()), or two distinct kernel
        // DomainIds alias the same hardware DID on constrained units (ND=0->16,
        // ND=1->64), breaking DMA isolation and mis-steering IOTLB flushes.
        // REJECT (never clamp — clamping would itself collapse two ids into one
        // hw DID). Gating here transitively closes the IOTLB/context-invalidation
        // path, since those commands run only after a successful attach. Mirrors
        // the sibling CAP.SAGAW/AGAW check in the PageTable branch below; applies
        // to BOTH the passthrough and translated branches.
        if (domain.id() as u32) >= self.num_domains() {
            return Err(IommuError::InvalidRange);
        }

        // Build context entry based on domain type
        let ctx_entry = match domain.domain_type() {
            DomainType::Identity => {
                // Identity domains use VT-d pass-through translation,
                // which allows devices to DMA into arbitrary physical memory.
                // Only permit this when explicitly opted in via feature flag.
                #[cfg(not(feature = "unsafe_identity_passthrough"))]
                {
                    return Err(IommuError::PermissionDenied);
                }

                #[cfg(feature = "unsafe_identity_passthrough")]
                {
                    // Check pass-through support before using TT_PASSTHROUGH
                    // If hardware doesn't support pass-through, fail closed
                    if !self.supports_passthrough() {
                        return Err(IommuError::HardwareInitFailed);
                    }
                    // Pass-through mode: IOVA == physical address
                    ContextEntry::new_passthrough(domain.id())
                }
            }
            DomainType::PageTable => {
                // Validate domain AGAW against hardware CAP.SAGAW
                //
                // If the domain's address width is not supported by hardware, the context
                // entry's AW field would be undefined, leading to DMA faults or translation
                // bypass. Fail-closed to prevent isolation bypass.
                //
                // NOTE: This check is only for PageTable domains. Identity domains use
                // pass-through mode and don't use the AW field.
                let sagaw_bits = self.supported_agaw();
                let domain_agaw_bit =
                    register_window::address_width_encoding(domain.address_width())
                        .map(|encoding| 1u8 << encoding)
                        .unwrap_or(0);
                if domain_agaw_bit == 0 || (sagaw_bits & domain_agaw_bit) == 0 {
                    return Err(IommuError::InvalidRange);
                }

                // Full translation mode: use domain's second-level page table
                let slpt = domain.page_table_root();
                if slpt == 0 {
                    // Domain has no page table - fail closed
                    return Err(IommuError::NotInitialized);
                }
                if slpt >= max_direct_map_phys() {
                    return Err(IommuError::HardwareInitFailed);
                }
                ContextEntry::new_translated(domain.id(), slpt, domain.address_width())
            }
        };

        // Reserve and publish software ownership before making the context
        // present. Preparing is visible to concurrent map/unmap scans; those
        // invalidations may run early, while the post-publication invalidations
        // below provide the corresponding late-side ordering guarantee.
        if !ctx_entry.is_present() {
            return Err(IommuError::InvalidRange);
        }
        let had_fpd = entry.is_fpd();
        let was_unattached_quarantined = {
            let mut devices = self.attached_devices.lock();
            if devices.records.contains_key(&source_id) {
                return Err(IommuError::DeviceAlreadyAttached);
            }
            let bme_epoch = devices.alloc_bme_epoch();
            if devices
                .records
                .insert_unique_reserved(
                    source_id,
                    AttachmentRecord {
                        domain_id: domain.id(),
                        domain: Some(Arc::clone(domain)),
                        state: if pre_translation {
                            AttachmentState::Live
                        } else {
                            AttachmentState::Preparing
                        },
                        pending_quarantine_inv: QuarantineInvalidation::None,
                        fpd_flush_pending: false,
                        bme_epoch,
                        bme_disabled: false,
                        first_fault_logged: false,
                    },
                )
                .is_err()
            {
                devices.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                return Err(IommuError::HardwareInitFailed);
            }
            devices.clear_unattached_quarantined(source_id)
        };

        // Write context entry: upper dword first, then publish via low dword
        // This ensures the present bit is set last with full entry visible
        unsafe {
            write_volatile(&mut entry.hi, ctx_entry.hi);
            core::sync::atomic::fence(Ordering::Release);
            write_volatile(&mut entry.lo, ctx_entry.lo);
        }
        self.flush_cache_if_needed(
            entry as *const ContextEntry as *const u8,
            size_of::<ContextEntry>(),
        );

        if pre_translation {
            // Translation is still disabled (`GCMD.TE == 0`) and `Live` ownership
            // was recorded before publishing the context entry; `enable_translation()`
            // issues global context-cache and IOTLB invalidations before enabling TE.
            return Ok(());
        }

        // Run both invalidations even if the first one fails. They use distinct
        // hardware command registers; attempting the second can still reduce
        // exposure, while any missing acknowledgement poisons the attachment.
        let mut context_result = self.invalidate_context_device_raw(domain.id(), device);
        if (had_fpd || was_unattached_quarantined) && domain.id() != 0 {
            // Prior quarantine wrote `P=0, FPD=1` with `hi=0 (DID=0)`; retire
            // any cached `DID=0` entry on Caching-Mode hardware as well.
            // Persist `fpd_flush_pending` on failure so subsequent detach still
            // retires the cached `DID=0` quarantine entry even though the context
            // is now present.
            let fpd_res = self.invalidate_context_device_raw(0, device);
            if fpd_res.is_err() {
                let mut devices = self.attached_devices.lock();
                if let Some(record) = devices.records.get_mut(&source_id) {
                    if record.domain_id == domain.id() {
                        record.fpd_flush_pending = true;
                    }
                }
            }
            context_result = context_result.and(fpd_res);
        }
        let iotlb_result = self.invalidate_iotlb_domain_raw(domain.id());
        let completion = attach_completion_state(context_result.is_ok(), iotlb_result.is_ok());
        if let AttachmentState::Poisoned(disposition) = completion {
            self.poison_attachment(source_id, domain.id(), disposition);
            return context_result.and(iotlb_result);
        }

        self.set_attachment_state(source_id, domain.id(), completion)?;

        Ok(())
    }

    /// Clear a device context entry strictly BEFORE `enable_translation()` turns
    /// on `GCMD.TE` (used to roll back a partially configured firmware RMRR
    /// device before DMA remapping goes live). `enable_translation()` performs
    /// global context-cache and IOTLB invalidations immediately before setting TE.
    pub(crate) fn detach_device_pre_translation(
        &self,
        device: &PciDeviceId,
        domain_id: DomainId,
    ) -> IommuResult<()> {
        let source_id = device.source_id();
        let _table_guard = self.table_lock.lock();
        if self.translation_enabled() {
            return Err(IommuError::HardwareInitFailed);
        }

        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            return Err(IommuError::HardwareInitFailed);
        }
        let root_virt = phys_to_virt(PhysAddr::new(root_phys));
        let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };
        let root_entry = &root_table.entries[device.bus as usize];
        if root_entry.is_present() {
            let ctx_phys = root_entry.context_table_addr();
            if !valid_context_table_phys(ctx_phys) {
                return Err(IommuError::HardwareInitFailed);
            }
            let ctx_virt = phys_to_virt(PhysAddr::new(ctx_phys));
            let context_table = unsafe { &mut *ctx_virt.as_mut_ptr::<ContextTable>() };
            let ctx_index = ((device.device as usize) << 3) | (device.function as usize);
            let entry = &mut context_table.entries[ctx_index];
            if entry.is_present() {
                if entry.domain_id() != domain_id {
                    return Err(IommuError::HardwareInitFailed);
                }
                unsafe {
                    write_volatile(&mut entry.lo, ContextEntry::empty().lo);
                    core::sync::atomic::fence(Ordering::Release);
                    write_volatile(&mut entry.hi, 0);
                }
                self.flush_cache_if_needed(
                    entry as *const ContextEntry as *const u8,
                    size_of::<ContextEntry>(),
                );
            }
        }

        let mut devices = self.attached_devices.lock();
        match devices.records.get(&source_id) {
            Some(record) if record.domain_id == domain_id => {
                let _ = devices.records.remove(&source_id);
                Ok(())
            }
            _ => Err(IommuError::DeviceNotAttached),
        }
    }

    /// Detach a device from a domain.
    ///
    /// Clears the device's context entry, invalidates caches, and updates
    /// tracking structures. Bus mastering is disabled before tearing down
    /// the context to prevent post-detach DMA.
    ///
    /// # Arguments
    ///
    /// * `device` - PCI device identifier
    /// * `domain_id` - Domain the device is expected to be attached to
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Device successfully detached
    /// * `Err(IommuError)` - Detachment failed
    ///
    /// # Security
    ///
    /// - Bus mastering is disabled BEFORE clearing context (prevents post-detach DMA)
    /// - Context cache and IOTLB are invalidated after clearing entry
    /// - Validates device is actually attached to the specified domain
    /// - Fail-closed: returns error if any validation fails
    pub fn detach_device(&self, device: &PciDeviceId, domain_id: DomainId) -> IommuResult<()> {
        let source_id = device.source_id();

        // Fail-closed: require root table and translation to be enabled
        if self.root_table_phys.load(Ordering::Acquire) == 0 || !self.translation_enabled() {
            return Err(IommuError::NotInitialized);
        }

        // Allocation-free transition into a state that remains visible to
        // concurrent map/unmap scans. A prior ClearedNeedsFlush state is a
        // retry: skip table mutation and only repeat cache retirement.
        let (previous_state, context_already_cleared, mut need_fpd_flush) = {
            let mut devices = self.attached_devices.lock();
            let record = devices
                .records
                .get_mut(&source_id)
                .ok_or(IommuError::DeviceNotAttached)?;
            if record.domain_id != domain_id {
                return Err(IommuError::DeviceNotAttached);
            }
            let previous = record.state;
            let (next, already_cleared) =
                begin_detach_state(previous).ok_or(IommuError::HardwareInitFailed)?;
            record.state = next;
            (previous, already_cleared, record.fpd_flush_pending)
        };

        // Disable bus mastering BEFORE clearing the context entry
        // This prevents any DMA from completing after we remove the translation
        // Continue with detach even if bus mastering disable fails on non-zero segments
        let _bus_master_disabled = match self.disable_bus_mastering(device) {
            Ok(()) => true,
            Err(error) => {
                // Context retirement is the alternate containment boundary.
                // Never abandon teardown merely because PCI config access or
                // BME read-back failed.
                kprintln!(
                    "[IOMMU] WARNING: BME disable failed for {:02x}:{:02x}.{}: {:?}; proceeding with context retirement",
                    device.bus, device.device, device.function, error
                );
                false
            }
        };

        // Program tables under the same lifecycle lock used by enable/disable.
        let _table_guard = self.table_lock.lock();
        if !self.translation_enabled() {
            self.set_attachment_state(source_id, domain_id, previous_state)?;
            return Err(IommuError::NotInitialized);
        }

        if !context_already_cleared || previous_state == AttachmentState::FaultQuarantined {
            // Locate and validate the hardware context before the point of no
            // return. Structural inconsistency is itself ambiguous and poisonable.
            let root_phys = self.root_table_phys.load(Ordering::Acquire);
            if root_phys == 0 || root_phys >= max_direct_map_phys() {
                self.poison_attachment(source_id, domain_id, ContextDisposition::PresentOrUnknown);
                return Err(IommuError::HardwareInitFailed);
            }
            let root_virt = phys_to_virt(PhysAddr::new(root_phys));
            let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };
            let root_entry = &root_table.entries[device.bus as usize];
            if root_entry.is_present() {
                let ctx_phys = root_entry.context_table_addr();
                if !valid_context_table_phys(ctx_phys) {
                    self.poison_attachment(
                        source_id,
                        domain_id,
                        ContextDisposition::PresentOrUnknown,
                    );
                    return Err(IommuError::HardwareInitFailed);
                }
                let ctx_virt = phys_to_virt(PhysAddr::new(ctx_phys));
                let context_table = unsafe { &mut *ctx_virt.as_mut_ptr::<ContextTable>() };
                let ctx_index = ((device.device as usize) << 3) | (device.function as usize);
                let entry = &mut context_table.entries[ctx_index];
                if entry.is_present() {
                    if entry.domain_id() != domain_id {
                        self.poison_attachment(
                            source_id,
                            domain_id,
                            ContextDisposition::PresentOrUnknown,
                        );
                        return Err(IommuError::HardwareInitFailed);
                    }

                    // Clear PRESENT first, then metadata. The old hi-first order
                    // briefly exposed a present context with zeroed metadata.
                    unsafe {
                        write_volatile(&mut entry.lo, ContextEntry::empty().lo);
                        core::sync::atomic::fence(Ordering::Release);
                        write_volatile(&mut entry.hi, 0);
                    }
                    self.flush_cache_if_needed(
                        entry as *const ContextEntry as *const u8,
                        size_of::<ContextEntry>(),
                    );
                } else if entry.is_fpd() {
                    // Explicit detach after BME disable retires fault-quarantine
                    // silencing (`FPD=1`) back to a clean absent context (`P=0, FPD=0`)
                    // so any unexpected DMA from a detached device still reports an
                    // initial context-not-present fault (reason 2) and re-quarantines.
                    unsafe {
                        write_volatile(&mut entry.lo, ContextEntry::empty().lo);
                        core::sync::atomic::fence(Ordering::Release);
                        write_volatile(&mut entry.hi, 0);
                    }
                    self.flush_cache_if_needed(
                        entry as *const ContextEntry as *const u8,
                        size_of::<ContextEntry>(),
                    );
                    need_fpd_flush = true;
                }
            }
            // An absent root/context entry is already in the cleared disposition;
            // the mandatory invalidations below retire any stale cached context.
        }

        // Snapshot pending quarantine/FPD invalidations strictly AFTER acquiring
        // `table_lock` so no concurrent `quarantine_fault_source` can publish a
        // wider invalidation (such as `GlobalBoth`) between detach setup and
        // cache retirement.
        let pending_q_inv = {
            let mut devices = self.attached_devices.lock();
            if let Some(record) = devices.records.get_mut(&source_id) {
                if record.domain_id == domain_id {
                    if need_fpd_flush {
                        record.fpd_flush_pending = true;
                    } else {
                        need_fpd_flush = record.fpd_flush_pending;
                    }
                    record.pending_quarantine_inv
                } else {
                    QuarantineInvalidation::GlobalBoth
                }
            } else {
                QuarantineInvalidation::GlobalBoth
            }
        };
        self.set_attachment_state(source_id, domain_id, AttachmentState::DetachingCleared)?;

        // Cache commands are retryable after a prior timeout once the command
        // register becomes idle. Run both and retain ClearedNeedsFlush on any
        // ambiguous acknowledgement, including any wider quarantine invalidation
        // that previously failed (such as GlobalBoth after ownership mismatch).
        let mut context_result = self.invalidate_context_device_raw(domain_id, device);
        if need_fpd_flush && domain_id != 0 {
            // Quarantine wrote `hi = 0` (`did = 0`) with `FPD = 1`; retire any
            // caching-mode context entry tagged with `did = 0` as well (persisted
            // across retries via `record.fpd_flush_pending`).
            let fpd_res = self.invalidate_context_device_raw(0, device);
            context_result = context_result.and(fpd_res);
        }
        let mut iotlb_result = self.invalidate_iotlb_domain_raw(domain_id);
        match pending_q_inv {
            QuarantineInvalidation::None => {}
            QuarantineInvalidation::ContextGlobalOnly => {
                context_result = context_result.and(self.invalidate_context_global_raw());
            }
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(q_did) => {
                if q_did != domain_id {
                    context_result =
                        context_result.and(self.invalidate_context_device_raw(q_did, device));
                }
                iotlb_result = iotlb_result.and(self.invalidate_iotlb_global_raw());
            }
            QuarantineInvalidation::GlobalBoth => {
                context_result = context_result.and(self.invalidate_context_global_raw());
                iotlb_result = iotlb_result.and(self.invalidate_iotlb_global_raw());
            }
        }
        if let Some(AttachmentState::Poisoned(disposition)) =
            detach_completion_state(context_result.is_ok(), iotlb_result.is_ok())
        {
            self.poison_attachment(source_id, domain_id, disposition);
            return context_result.and(iotlb_result);
        }

        // Software ownership is forgotten only after hardware can no longer use
        // either the context or stale translations. Removal is allocation-free;
        // every earlier error returns with the exact tracking entry retained.
        {
            let mut devices = self.attached_devices.lock();
            match devices.records.remove_retaining_capacity(&source_id) {
                Some(record) if record.domain_id == domain_id => {
                    devices.records.reclaim_empty_capacity();
                }
                _ => {
                    devices.mark_incomplete();
                    self.cache_poisoned.store(true, Ordering::Release);
                    return Err(IommuError::HardwareInitFailed);
                }
            }
        }

        Ok(())
    }

    /// Disable PCI bus mastering for a device using legacy config space.
    ///
    /// This function uses legacy PCI I/O port access (0xCF8/0xCFC) which only
    /// supports segment 0. Multi-segment systems require ECAM support.
    ///
    /// # Arguments
    ///
    /// * `device` - PCI device to disable bus mastering for
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Bus mastering successfully disabled
    /// * `Err(IommuError::PermissionDenied)` - Device on unsupported segment
    /// * `Err(IommuError::DeviceNotFound)` - No device at this address
    /// * `Err(IommuError::HardwareInitFailed)` - Failed to disable bus mastering
    ///
    /// # Security
    ///
    /// - Validates device segment (legacy I/O only supports segment 0)
    /// - Uses global PCI config lock to serialize access
    /// - Verifies bus mastering was actually disabled via read-back
    pub(crate) fn disable_bus_mastering(&self, device: &PciDeviceId) -> IommuResult<()> {
        // Legacy PCI I/O only supports segment 0
        if device.segment != self.segment || device.segment != 0 {
            return Err(IommuError::PermissionDenied);
        }

        // Serialize PCI config space access (IRQ-safe on bare metal so fault
        // containment cannot deadlock with process-context PCI scans).
        let run_bme_disable = || -> IommuResult<u16> {
            let _pci_lock = crate::PCI_CONFIG_LOCK.lock();

            // Validate device exists by checking vendor ID
            let vendor_device =
                crate::pci_cfg_read32(device.bus, device.device, device.function, 0x00);
            let vendor = (vendor_device & 0xFFFF) as u16;
            if vendor == crate::PCI_VENDOR_INVALID {
                return Err(IommuError::DeviceNotFound);
            }

            // Read current command register
            let command = crate::pci_cfg_read16(
                device.bus,
                device.device,
                device.function,
                crate::PCI_COMMAND_OFFSET,
            );

            // Clear bus master enable bit
            let new_command = command & !crate::PCI_COMMAND_BUS_MASTER;
            crate::pci_cfg_write16(
                device.bus,
                device.device,
                device.function,
                crate::PCI_COMMAND_OFFSET,
                new_command,
            );

            // Verify the write took effect (read-back check)
            Ok(crate::pci_cfg_read16(
                device.bus,
                device.device,
                device.function,
                crate::PCI_COMMAND_OFFSET,
            ))
        };

        #[cfg(target_os = "none")]
        let verify = x86_64::instructions::interrupts::without_interrupts(run_bme_disable)?;
        #[cfg(not(target_os = "none"))]
        let verify = run_bme_disable()?;

        if verify & crate::PCI_COMMAND_BUS_MASTER == 0 {
            Ok(())
        } else {
            Err(IommuError::HardwareInitFailed)
        }
    }

    /// Clear one context entry and set `P=0, FPD=1` so VT-d hardware stops
    /// recording repeated faults from `source_id`. When the bus has no context
    /// table yet, attempt to allocate one; fall back gracefully on OOM without
    /// failing quarantine. `table_lock` must be held.
    fn quarantine_context_for_source_locked(
        &self,
        source_id: u16,
    ) -> IommuResult<QuarantinedContextOutcome> {
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            return Err(IommuError::HardwareInitFailed);
        }
        let root_virt = phys_to_virt(PhysAddr::new(root_phys));
        let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };
        let bus = (source_id >> 8) as u8;
        let root_entry = &root_table.entries[usize::from(bus)];
        let context_table = if !root_entry.is_present() {
            match self.ensure_context_table(bus) {
                Ok(table) => table,
                Err(IommuError::PageTableAllocFailed) => {
                    return Ok(QuarantinedContextOutcome {
                        prev_domain: None,
                        fpd_written: false,
                        already_fpd_silent: false,
                    });
                }
                Err(error) => return Err(error),
            }
        } else {
            let context_phys = root_entry.context_table_addr();
            if !valid_context_table_phys(context_phys) {
                return Err(IommuError::HardwareInitFailed);
            }
            let context_virt = phys_to_virt(PhysAddr::new(context_phys));
            unsafe { &mut *context_virt.as_mut_ptr::<ContextTable>() }
        };
        let index = usize::from(source_id & 0xff);
        let entry = &mut context_table.entries[index];
        let outcome = apply_context_quarantine_entry(entry);
        if outcome.fpd_written {
            self.flush_cache_if_needed(
                entry as *const ContextEntry as *const u8,
                size_of::<ContextEntry>(),
            );
        }
        Ok(outcome)
    }

    /// Revoke an entire bus root when its child context pointer cannot be
    /// trusted. `table_lock` must be held. Global cache retirement is still
    /// required by the caller before the revocation is complete.
    fn clear_root_for_source_bus_locked(&self, source_id: u16) -> IommuResult<()> {
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            return Err(IommuError::HardwareInitFailed);
        }
        let root_virt = phys_to_virt(PhysAddr::new(root_phys));
        let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };
        let root_entry = &mut root_table.entries[usize::from(source_id >> 8)];
        if root_entry.is_present() {
            unsafe {
                write_volatile(&mut root_entry.lo, RootEntry::empty().lo);
                core::sync::atomic::fence(Ordering::Release);
                write_volatile(&mut root_entry.hi, 0);
            }
            self.flush_cache_if_needed(
                root_entry as *const RootEntry as *const u8,
                size_of::<RootEntry>(),
            );
        }
        Ok(())
    }

    /// Disable PCI Bus Master Enable for a quarantined `source_id` strictly
    /// under `table_lock` after verifying `expected_epoch` still matches the
    /// live quarantine record. Prevents a stale fault work item from disabling
    /// BME on a concurrent replacement attachment after detach+reattach.
    pub(crate) fn disable_quarantined_bme(
        &self,
        source_id: u16,
        expected_epoch: u64,
        device: &PciDeviceId,
    ) -> IommuResult<bool> {
        let _table_guard = self.table_lock.lock();
        {
            let registry = self.attached_devices.lock();
            if !registry.bme_epoch_still_active(source_id, expected_epoch) {
                return Ok(false);
            }
        }
        self.disable_bus_mastering(device)?;
        self.attached_devices
            .lock()
            .mark_bme_disabled(source_id, expected_epoch);
        Ok(true)
    }

    /// Process-context containment for one durable fault SID. Writes `P=0, FPD=1`
    /// to silence hardware fault recording, skips redundant cache invalidations
    /// for already-quarantined SIDs with no present context, and preserves
    /// `registry.complete` when an unattached SID has no hardware context.
    pub(crate) fn quarantine_fault_source(
        &self,
        source_id: u16,
    ) -> IommuResult<QuarantineSourceOutcome> {
        let device = PciDeviceId::new(
            self.segment,
            (source_id >> 8) as u8,
            ((source_id >> 3) & 0x1f) as u8,
            (source_id & 0x7) as u8,
        );
        let _table_guard = self.table_lock.lock();
        if !self.translation_enabled.load(Ordering::Acquire) {
            return Err(IommuError::NotInitialized);
        }
        let mut registry = self.attached_devices.lock();
        let outcome = match self.quarantine_context_for_source_locked(source_id) {
            Ok(outcome) => outcome,
            Err(error) => {
                registry.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                if self.clear_root_for_source_bus_locked(source_id).is_err() {
                    return Err(error);
                }
                let source_bus = source_id >> 8;
                for (&record_source, record) in registry.records.iter_mut() {
                    if record_source >> 8 == source_bus {
                        record.state = AttachmentState::FaultQuarantined;
                        record.pending_quarantine_inv = QuarantineInvalidation::GlobalBoth;
                    }
                }
                registry.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
                let retirement = self.invalidate_global_caches_raw();
                if retirement.is_ok() {
                    for (&record_source, record) in registry.records.iter_mut() {
                        if record_source >> 8 == source_bus {
                            record.pending_quarantine_inv = QuarantineInvalidation::None;
                        }
                    }
                    registry.overflow_quarantine_inv = QuarantineInvalidation::None;
                } else {
                    self.cache_poisoned.store(true, Ordering::Release);
                }
                let bme_epoch = registry.records.get(&source_id).map_or(0, |r| r.bme_epoch);
                return retirement.map(|()| QuarantineSourceOutcome {
                    disposition: QuarantineDisposition::NewlyQuarantined,
                    needs_bme_disable: true,
                    bme_epoch,
                });
            }
        };

        let plan = plan_fault_quarantine(&mut registry, source_id, outcome);
        let result = match plan.invalidation {
            QuarantineInvalidation::None => Ok(()),
            QuarantineInvalidation::ContextGlobalOnly => self.invalidate_context_global_raw(),
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(did) => self
                .invalidate_context_device_raw(did, &device)
                .and(self.invalidate_iotlb_global_raw()),
            QuarantineInvalidation::GlobalBoth => self
                .invalidate_context_global_raw()
                .and(self.invalidate_iotlb_global_raw()),
        };
        if result.is_ok() {
            registry.complete_quarantine_invalidation(source_id, plan.invalidation);
        } else {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result.map(|()| QuarantineSourceOutcome {
            disposition: plan.disposition,
            needs_bme_disable: plan.needs_bme_disable,
            bme_epoch: plan.bme_epoch,
        })
    }

    /// Overflow loses source identity, so contain the complete unit without
    /// disabling TE. All contexts are cleared and retained registry records are
    /// converted to quarantine tombstones before global cache retirement.
    pub(crate) fn quarantine_all_fault_contexts(&self) -> IommuResult<()> {
        let _table_guard = self.table_lock.lock();
        if !self.translation_enabled.load(Ordering::Acquire) {
            return Err(IommuError::NotInitialized);
        }
        let mut registry = self.attached_devices.lock();
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            registry.mark_incomplete();
            self.cache_poisoned.store(true, Ordering::Release);
            return Err(IommuError::HardwareInitFailed);
        }
        let root_virt = phys_to_virt(PhysAddr::new(root_phys));
        let root_table = unsafe { &mut *root_virt.as_mut_ptr::<RootTable>() };
        for bus in 0..root_table.entries.len() {
            let root_entry = &mut root_table.entries[bus];
            if !root_entry.is_present() {
                continue;
            }
            let context_phys = root_entry.context_table_addr();
            if !valid_context_table_phys(context_phys) {
                registry.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                // The child table cannot be walked safely, so revoke the whole
                // bus at its root entry and continue. Returning here would skip
                // global retirement forever on every retry after partially
                // clearing earlier buses.
                unsafe {
                    write_volatile(&mut root_entry.lo, RootEntry::empty().lo);
                    core::sync::atomic::fence(Ordering::Release);
                    write_volatile(&mut root_entry.hi, 0);
                }
                self.flush_cache_if_needed(
                    root_entry as *const RootEntry as *const u8,
                    size_of::<RootEntry>(),
                );
                continue;
            }
            let context_virt = phys_to_virt(PhysAddr::new(context_phys));
            let context_table = unsafe { &mut *context_virt.as_mut_ptr::<ContextTable>() };
            for index in 0..context_table.entries.len() {
                let entry = &mut context_table.entries[index];
                if !entry.is_present() {
                    continue;
                }
                let source_id = ((bus as u16) << 8) | index as u16;
                let hardware_domain = entry.domain_id();
                let ownership_mismatch = match registry.records.get(&source_id) {
                    Some(record) => record.domain_id != hardware_domain,
                    None => true,
                };
                // Revoke hardware PRESENT and set FPD=1 before metadata claims
                // the context is quarantined so faulting devices stop flooding.
                let _ = apply_context_quarantine_entry(entry);
                self.flush_cache_if_needed(
                    entry as *const ContextEntry as *const u8,
                    size_of::<ContextEntry>(),
                );
                if let Some(record) = registry.records.get_mut(&source_id) {
                    record.state = AttachmentState::FaultQuarantined;
                }
                if ownership_mismatch {
                    registry.mark_incomplete();
                }
            }
        }
        for record in registry.records.values_mut() {
            record.state = AttachmentState::FaultQuarantined;
        }

        let result = self.invalidate_global_caches_raw();
        if result.is_ok() {
            // A complete table walk plus both global acknowledgements restores
            // the proof that every remaining record is an explicit tombstone.
            for record in registry.records.values_mut() {
                record.pending_quarantine_inv = QuarantineInvalidation::None;
            }
            for entry in registry.quarantined_unattached_sids.iter_mut().flatten() {
                entry.pending_inv = QuarantineInvalidation::None;
            }
            registry.overflow_quarantine_inv = QuarantineInvalidation::None;
            registry.complete = true;
        } else {
            for record in registry.records.values_mut() {
                record.pending_quarantine_inv = QuarantineInvalidation::GlobalBoth;
            }
            registry.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
            registry.mark_incomplete();
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    /// Invalidate IOTLB entries for a domain.
    ///
    /// IOTLB command register is single-submission. Concurrent
    /// writers can both observe the same IVT completion and free DMA pages
    /// while a device still holds a stale translation. Serialize under
    /// `cmd_lock` and poll busy (IVT clear) before every write.
    pub fn invalidate_iotlb_domain(&self, domain_id: DomainId) -> IommuResult<()> {
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let result = self.invalidate_iotlb_domain_raw(domain_id);
        if result.is_err() {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    /// Command body used by attachment recovery even after a prior poison. A
    /// successful retry proves this command retired; callers still retain the
    /// global poison unless every ambiguous ownership record is resolved.
    fn invalidate_iotlb_domain_raw(&self, domain_id: DomainId) -> IommuResult<()> {
        self.invalidate_cache_raw(CacheInvalidation::IotlbDomain(domain_id), false)
    }

    /// Conservative fallback when attachment ownership is incomplete. A global
    /// invalidation is required because an untracked context may reference any
    /// domain ID; skipping or issuing only the requested DID would be unsound.
    fn invalidate_iotlb_global_raw(&self) -> IommuResult<()> {
        self.invalidate_cache_raw(CacheInvalidation::IotlbGlobal, false)
    }

    /// Retire every cached context and translation when software ownership is
    /// incomplete. Both commands are attempted even if the first acknowledgement
    /// is ambiguous, because they use distinct architectural command registers.
    fn invalidate_global_caches_raw(&self) -> IommuResult<()> {
        let context_result = self.invalidate_context_global_raw();
        let iotlb_result = self.invalidate_iotlb_global_raw();
        context_result.and(iotlb_result)
    }

    /// Invalidate IOTLB entries for a specific range, using Page-Selective
    /// Invalidation (PSI) when `CAP.PSI` and `CAP.MAMV` cover the range and
    /// falling back to domain-wide invalidation otherwise.
    pub fn invalidate_iotlb_range(
        &self,
        domain_id: DomainId,
        iova: u64,
        size: usize,
    ) -> IommuResult<()> {
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let request = select_iotlb_invalidation(self.cap, domain_id, iova, size);
        let result = self.invalidate_cache_raw(request, false);
        if result.is_err() {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    /// Atomically decide attachment participation and invalidate under the
    /// context lifecycle lock. A concurrent attach that has not published
    /// tracking yet must perform its own post-publication invalidation; one that
    /// has published `Preparing` is observed here. A completed detach is safely
    /// skipped only after context retirement and both invalidations.
    pub fn invalidate_iotlb_range_if_attached(
        &self,
        domain_id: DomainId,
        iova: u64,
        size: usize,
    ) -> IommuResult<()> {
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let (complete, attached) = self.attachment_registry_state(domain_id);
        let result = match iotlb_retirement_scope(complete, attached) {
            IotlbRetirementScope::Skip => return Ok(()),
            IotlbRetirementScope::Domain => {
                let request = select_iotlb_invalidation(self.cap, domain_id, iova, size);
                self.invalidate_cache_raw(request, false)
            }
            IotlbRetirementScope::Global => self.invalidate_global_caches_raw(),
        };
        if result.is_err() {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    pub fn try_invalidate_iotlb_domain(&self, domain_id: DomainId) -> IommuResult<()> {
        let _table_guard = self.table_lock.try_lock().ok_or(IommuError::WouldBlock)?;
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let result = self.invalidate_cache_raw(CacheInvalidation::IotlbDomain(domain_id), true);
        if result.is_err() && result != Err(IommuError::WouldBlock) {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    /// Cleanup-side variant used by retryable unmap. It deliberately attempts
    /// a fresh invalidation even after sticky poison; failure retains the
    /// mapping tombstone, while success permits that one ownership transaction
    /// to retire without declaring the whole unit healthy again.
    pub fn retire_iotlb_range_if_attached(
        &self,
        domain_id: DomainId,
        iova: u64,
        size: usize,
    ) -> IommuResult<()> {
        let _table_guard = self.table_lock.lock();
        let (complete, attached) = self.attachment_registry_state(domain_id);
        let result = match iotlb_retirement_scope(complete, attached) {
            IotlbRetirementScope::Skip => return Ok(()),
            IotlbRetirementScope::Domain => {
                let request = select_iotlb_invalidation(self.cap, domain_id, iova, size);
                self.invalidate_cache_raw(request, false)
            }
            IotlbRetirementScope::Global => self.invalidate_global_caches_raw(),
        };
        if result.is_err() {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    /// Resolve the context-cache invalidation granularity for `device`:
    /// device-selective when the registry is complete and records `device`'s
    /// exact DID, or global fallback if ownership is untracked/incomplete.
    fn context_invalidation_for_device(&self, device: &PciDeviceId) -> CacheInvalidation {
        let devices = self.attached_devices.lock();
        if devices.complete {
            if let Some(record) = devices.records.get(&device.source_id()) {
                return CacheInvalidation::ContextDevice {
                    domain_id: record.domain_id,
                    source_id: device.source_id(),
                };
            }
        }
        CacheInvalidation::ContextGlobal
    }

    /// Invalidate context cache for a specific device.
    ///
    /// class extension: CCMD is single-submission like IOTLB. Serialize
    /// under `cmd_lock` and drain busy before write so concurrent attach/detach
    /// cannot both observe one ICC completion.
    pub fn invalidate_context_device(&self, device: &PciDeviceId) -> IommuResult<()> {
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let req = self.context_invalidation_for_device(device);
        let result = self.invalidate_cache_raw(req, false);
        if result.is_err() {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    pub fn try_invalidate_context_device(&self, device: &PciDeviceId) -> IommuResult<()> {
        let _table_guard = self.table_lock.try_lock().ok_or(IommuError::WouldBlock)?;
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        let req = self.context_invalidation_for_device(device);
        let result = self.invalidate_cache_raw(req, true);
        if result.is_err() && result != Err(IommuError::WouldBlock) {
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result
    }

    fn invalidate_context_device_raw(
        &self,
        domain_id: DomainId,
        device: &PciDeviceId,
    ) -> IommuResult<()> {
        self.invalidate_cache_raw(
            CacheInvalidation::ContextDevice {
                domain_id,
                source_id: device.source_id(),
            },
            false,
        )
    }

    fn invalidate_context_global_raw(&self) -> IommuResult<()> {
        self.invalidate_cache_raw(CacheInvalidation::ContextGlobal, false)
    }

    /// Wait for context cache invalidation to complete.
    fn wait_context_complete(&self) -> IommuResult<()> {
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let val = unsafe { Self::read_reg64(self.reg_base, VTD_REG_CCMD) };
            if val & CCMD_ICC == 0 {
                Some(true)
            } else {
                None
            }
        }) {
            Ok(())
        } else {
            Err(IommuError::HardwareInitFailed)
        }
    }

    /// Enable DMA translation.
    ///
    /// This activates the IOMMU to enforce DMA isolation. Before calling this,
    /// the root table must be allocated (via init_root_table).
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Translation enabled
    /// * `Err(VtdError)` - Hardware error or allocation failed
    /// Enable DMA translation.
    ///
    /// Every GCMD write is built from GSTS so previously-enabled
    /// features (notably IRE from `setup_interrupt_remapping`) are preserved.
    /// The prior code wrote `GCMD_SRTP | GCMD_TE` alone and silently cleared IRE.
    pub fn enable_translation(&self) -> Result<(), VtdError> {
        let _table_guard = self.table_lock.lock();
        if !self.cache_healthy() {
            return Err(VtdError::HardwareInitFailed);
        }
        let software_enabled = self.translation_enabled.load(Ordering::Acquire);
        let hardware_tes = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_TES != 0;
        match translation_enable_action(software_enabled, hardware_tes) {
            TranslationEnableAction::AlreadyEnabled => return Ok(()),
            TranslationEnableAction::SetTe => {}
            TranslationEnableAction::Reject => {
                // Never install a new RTADDR while firmware or an ambiguous
                // prior command still has translation live. Clearing TE would
                // permit bypass; retain the unknown hardware root and fail shut.
                self.cache_poisoned.store(true, Ordering::Release);
                if hardware_tes {
                    self.root_pointer_poisoned.store(true, Ordering::Release);
                }
                return Err(VtdError::HardwareInitFailed);
            }
        }
        if self.ir_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        if self.root_pointer_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }

        // Ensure root table is allocated and valid
        self.init_root_table()?;
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            return Err(VtdError::RootTableAllocFailed);
        }

        // Serialize setup/enable/disable state transitions with IR setup. The
        // common order is ir_table -> cmd_lock; no path takes the reverse pair.
        let ir_guard = self.ir_table.lock();
        let software_enabled = self.translation_enabled.load(Ordering::Acquire);
        let hardware_tes = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_TES != 0;
        match translation_enable_action(software_enabled, hardware_tes) {
            TranslationEnableAction::AlreadyEnabled => return Ok(()),
            TranslationEnableAction::SetTe => {}
            TranslationEnableAction::Reject => {
                self.cache_poisoned.store(true, Ordering::Release);
                if hardware_tes {
                    self.root_pointer_poisoned.store(true, Ordering::Release);
                }
                return Err(VtdError::HardwareInitFailed);
            }
        }
        if self.ir_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        if self.root_pointer_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }

        // SRTP is a one-shot command, not persistent GCMD state. Submit it only
        // until this immutable root pointer has been acknowledged; never fold
        // GSTS.RTPS into later WBF/TE updates.
        if !self.root_pointer_loaded.load(Ordering::Acquire) {
            let _cmd_guard = self.cmd_lock.lock();
            if !self.root_pointer_loaded.load(Ordering::Acquire) {
                unsafe {
                    Self::write_reg64(self.reg_base, VTD_REG_RTADDR, root_phys);
                }
                if let Err(error) = self
                    .write_gcmd_and_wait_locked(GcmdUpdate::Set(GCMD_SRTP), GcmdAck::Set(GSTS_RTPS))
                {
                    self.root_pointer_poisoned.store(true, Ordering::Release);
                    return Err(error);
                }
                self.root_pointer_loaded.store(true, Ordering::Release);
            }
        }

        // VT-d major >= 6 hardware drops register-based invalidation; Queued
        // Invalidation must be active before DMA translation is enabled.
        if self.requires_queued_invalidation() {
            self.setup_queued_invalidation()?;
        }

        // Flush write buffer if required
        if self.cap & CAP_RWBF != 0 {
            if let Err(error) =
                self.write_gcmd_and_wait(GcmdUpdate::Set(GCMD_WBF), GcmdAck::Clear(GSTS_WBFS))
            {
                self.cache_poisoned.store(true, Ordering::Release);
                return Err(error);
            }
        }

        // Intel VT-d Architecture Spec §6.6: after updating the root-table
        // pointer (SRTP) and before enabling translation (GCMD.TE), globally
        // invalidate the context cache and then the IOTLB so stale cached
        // translations cannot survive the root-table switch.
        if self
            .invalidate_cache_raw_inner(CacheInvalidation::ContextGlobal, false)
            .is_err()
            || self
                .invalidate_cache_raw_inner(CacheInvalidation::IotlbGlobal, false)
                .is_err()
        {
            self.cache_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }

        // Enable translation while preserving IRE, serialized through TES.
        if let Err(error) =
            self.write_gcmd_and_wait(GcmdUpdate::Set(GCMD_TE), GcmdAck::Set(GSTS_TES))
        {
            // TES may assert after the timeout. Retain every table and reject all
            // later lifecycle/map work; init will keep this unit allocation alive.
            self.cache_poisoned.store(true, Ordering::Release);
            return Err(error);
        }
        self.translation_enabled.store(true, Ordering::Release);

        // defense-in-depth: if IR was previously enabled, re-assert IRES.
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        let ir_was_desired = ir_guard.is_some();
        if ir_was_desired && (gsts & GSTS_IRES) == 0 {
            // IRE was dropped or never latched — re-enable and verify.
            if let Err(error) =
                self.write_gcmd_and_wait(GcmdUpdate::Set(GCMD_IRE), GcmdAck::Set(GSTS_IRES))
            {
                self.ir_poisoned.store(true, Ordering::Release);
                self.cache_poisoned.store(true, Ordering::Release);
                return Err(error);
            }
        }

        Ok(())
    }

    /// Disable DMA translation (preserves IRE if still desired).
    pub fn disable_translation(&self) -> Result<(), VtdError> {
        let _table_guard = self.table_lock.lock();
        let (registry_complete, registry_empty) = {
            let registry = self.attached_devices.lock();
            (registry.complete, registry.records.is_empty())
        };
        let command_state_healthy = self.cache_healthy()
            && !self.root_pointer_poisoned.load(Ordering::Acquire)
            && !self.ir_poisoned.load(Ordering::Acquire)
            && !self.qi_poisoned.load(Ordering::Acquire);
        let software_enabled = self.translation_enabled.load(Ordering::Acquire);
        let hardware_tes = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_TES != 0;
        match translation_disable_action(
            registry_complete,
            registry_empty,
            command_state_healthy,
            software_enabled,
            hardware_tes,
        ) {
            TranslationDisableAction::AlreadyDisabled => return Ok(()),
            TranslationDisableAction::ClearTe => {}
            TranslationDisableAction::Reject => {
                if software_enabled != hardware_tes {
                    self.cache_poisoned.store(true, Ordering::Release);
                }
                return Err(VtdError::HardwareInitFailed);
            }
        }

        let _ir_guard = self.ir_table.lock();
        let software_enabled = self.translation_enabled.load(Ordering::Acquire);
        let hardware_tes = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_TES != 0;
        if !software_enabled || !hardware_tes || !self.cache_healthy() {
            self.cache_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareInitFailed);
        }

        // Clear TE while preserving other features, serialized through TES clear.
        if let Err(error) =
            self.write_gcmd_and_wait(GcmdUpdate::Clear(GCMD_TE), GcmdAck::Clear(GSTS_TES))
        {
            // TE may clear later; keep software ownership conservative and
            // permanently reject re-enable/use of this lifecycle.
            self.cache_poisoned.store(true, Ordering::Release);
            return Err(error);
        }

        self.translation_enabled.store(false, Ordering::Release);
        Ok(())
    }

    /// Update GCMD and retain `cmd_lock` until GSTS acknowledges
    /// that exact command. GCMD is write-only, so updates are reconstructed from
    /// the current GSTS feature state before the requested bits are changed.
    fn write_gcmd_and_wait(&self, update: GcmdUpdate, ack: GcmdAck) -> Result<(), VtdError> {
        let _cmd_guard = self.cmd_lock.lock();
        self.write_gcmd_and_wait_locked(update, ack)
    }

    /// GCMD transaction body for callers that already hold `cmd_lock` across
    /// adjacent state publication (notably IRE quarantine).
    fn write_gcmd_and_wait_locked(&self, update: GcmdUpdate, ack: GcmdAck) -> Result<(), VtdError> {
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        let gcmd = match update {
            GcmdUpdate::Set(bits) => gsts_to_gcmd(gsts) | bits,
            GcmdUpdate::Clear(bits) => gsts_to_gcmd(gsts) & !bits,
        };
        unsafe {
            Self::write_reg32(self.reg_base, VTD_REG_GCMD, gcmd);
        }

        #[cfg(feature = "init_probe")]
        if init_probes::reject_ack(self.reg_base, &update, &ack) {
            return Err(VtdError::HardwareTimeout);
        }

        match ack {
            GcmdAck::Set(bit) => self.wait_status(bit),
            GcmdAck::Clear(bit) => self.wait_status_clear(bit),
        }
    }

    /// Wait for IOTLB invalidation to complete.
    fn wait_iotlb_complete(&self) -> IommuResult<()> {
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let val = unsafe { Self::read_reg64(self.reg_base, self.iotlb_offset + 8) };
            if val & IOTLB_IVT == 0 {
                Some(true)
            } else {
                None
            }
        }) {
            Ok(())
        } else {
            Err(IommuError::HardwareInitFailed)
        }
    }

    /// Wait for status bit to be set.
    fn wait_status(&self, bit: u32) -> Result<(), VtdError> {
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
            if status & bit != 0 {
                Some(true)
            } else {
                None
            }
        }) {
            Ok(())
        } else {
            Err(VtdError::HardwareTimeout)
        }
    }

    /// Wait for status bit to clear.
    fn wait_status_clear(&self, bit: u32) -> Result<(), VtdError> {
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
            if status & bit == 0 {
                Some(true)
            } else {
                None
            }
        }) {
            Ok(())
        } else {
            Err(VtdError::HardwareTimeout)
        }
    }

    /// Get hardware version.
    pub fn version(&self) -> (u8, u8) {
        self.version
    }

    /// Get maximum guest address width.
    pub fn max_guest_addr_width(&self) -> u8 {
        (((self.cap >> CAP_MGAW_SHIFT) & CAP_MGAW_MASK) as u8) + 1
    }

    /// Get supported adjusted guest address widths.
    pub fn supported_agaw(&self) -> u8 {
        ((self.cap >> CAP_SAGAW_SHIFT) & CAP_SAGAW_MASK) as u8
    }

    /// Get number of domains supported (returns 0 for reserved `CAP.ND == 7`).
    pub fn num_domains(&self) -> u32 {
        let nd = (self.cap & CAP_ND_MASK) as u32;
        match nd {
            0 => 16,
            1 => 64,
            2 => 256,
            3 => 1024,
            4 => 4096,
            5 => 16384,
            6 => 65536,
            _ => 0,
        }
    }

    /// Check if queued invalidation is supported.
    pub fn supports_qi(&self) -> bool {
        self.ecap & ECAP_QI != 0
    }

    /// Check if pass-through is supported.
    pub fn supports_passthrough(&self) -> bool {
        self.ecap & ECAP_PT != 0
    }

    /// Get a reference to the interrupt remapping table (if enabled).
    ///
    /// Returns `Some(Arc<InterruptRemappingTable>)` if interrupt remapping has been
    /// set up for this unit, `None` otherwise.
    pub fn interrupt_remapping_table(&self) -> Option<Arc<InterruptRemappingTable>> {
        if self.ir_poisoned.load(Ordering::Acquire) || self.qi_poisoned.load(Ordering::Acquire) {
            return None;
        }
        let slot = self.ir_table.lock();
        let table = slot.as_ref()?.clone();
        let _cmd_guard = self.cmd_lock.lock();
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        if gsts & GSTS_IRES == 0 || gsts & GSTS_QIES == 0 || gsts & GSTS_IRTPS == 0 {
            self.ir_poisoned.store(true, Ordering::Release);
            self.qi_poisoned.store(true, Ordering::Release);
            return None;
        }
        Some(table)
    }

    /// True if interrupt remapping was ever configured on this unit or either
    /// IR/QI entered a poisoned fail-closed state.
    pub fn has_ir_configured_or_poisoned(&self) -> bool {
        self.ir_poisoned.load(Ordering::Acquire)
            || self.qi_poisoned.load(Ordering::Acquire)
            || self.ir_table.lock().is_some()
    }

    /// Get the number of fault recording registers.
    pub fn num_fault_regs(&self) -> usize {
        // CAP.NFR is zero-based, so add 1
        (((self.cap >> CAP_NFR_SHIFT) & CAP_NFR_MASK) as usize) + 1
    }

    /// Allocation-free timer/IRQ capture. Hardware records are acknowledged
    /// only after the source bitmap (and, when available, raw detail slot) has
    /// been published with Release ordering.
    pub(crate) fn capture_faults_irq(&self) -> bool {
        if !self.pending_faults.try_claim_capture() {
            self.pending_faults.request_recapture();
            return true;
        }
        self.pending_faults.begin_capture();
        let summary = unsafe {
            crate::fault::capture_fault_records_mmio(
                self.reg_base,
                self.fault_offset,
                self.num_fault_regs(),
                |record, lo, hi| self.pending_faults.publish(record, lo, hi),
                || {
                    self.pending_faults.mark_overflow();
                    self.pending_faults.mark_interrupt_masked();
                },
            )
        };
        self.pending_faults.release_capture();
        summary.captured != 0
            || summary.overflow
            || summary.incomplete
            || self.pending_faults.has_work()
    }

    /// Bounded process-context drain. A failed consumer keeps the SID claimed
    /// and pending for the next pass; overflow is re-published when complete-unit
    /// quarantine cannot be acknowledged.
    pub(crate) fn drain_fault_work<O, F>(
        &self,
        max_attempts: usize,
        mut contain_overflow: O,
        consume: F,
    ) -> usize
    where
        O: FnMut() -> bool,
        F: FnMut(u16, Option<FaultRecord>) -> bool,
    {
        if !self.pending_faults.try_claim_drain() {
            return 0;
        }
        self.pending_faults.begin_drain();
        if self.pending_faults.take_overflow() && !contain_overflow() {
            self.pending_faults.mark_overflow();
        }
        let completed = self.pending_faults.drain_with(max_attempts, consume);
        self.pending_faults.release_drain();
        completed
    }

    pub(crate) fn has_pending_fault_work(&self) -> bool {
        self.pending_faults.has_work()
    }

    pub(crate) fn fault_interrupt_masked(&self) -> bool {
        self.pending_faults.interrupt_masked.load(Ordering::Acquire)
    }

    /// Enable or disable fault event interrupts.
    ///
    /// When enabled, the IOMMU will generate an interrupt when a DMA fault occurs.
    /// The interrupt vector and destination should be configured in the Fault Event
    /// registers (FEDATA, FEADDR) before enabling.
    ///
    /// # Arguments
    ///
    /// * `enable` - True to enable fault interrupts, false to disable
    pub fn set_fault_interrupt_enabled(&self, enable: bool) -> IommuResult<()> {
        // Serialize the FECTL RMW with capture's overflow masking. IRQ capture
        // never waits on this owner; process callers receive a retryable error.
        if !self.pending_faults.try_claim_capture() {
            return Err(IommuError::WouldBlock);
        }
        let result = if fault_interrupt_update_allowed(
            enable,
            self.pending_faults.interrupt_masked.load(Ordering::Acquire),
        ) {
            unsafe { crate::fault::set_fault_interrupt_enabled(self.reg_base, enable) };
            Ok(())
        } else {
            // Overflow/detail loss destroys source identity. Its mask is sticky
            // for the unit lifetime; re-enabling would recreate an IRQ storm
            // before full containment can be proven.
            Err(IommuError::PermissionDenied)
        };
        self.pending_faults.release_capture();
        result
    }

    // ========================================================================
    // Register Access
    // ========================================================================

    #[inline]
    unsafe fn read_reg32(base: u64, offset: usize) -> u32 {
        read_volatile((base + offset as u64) as *const u32)
    }

    #[inline]
    unsafe fn read_reg64(base: u64, offset: usize) -> u64 {
        read_volatile((base + offset as u64) as *const u64)
    }

    #[inline]
    unsafe fn write_reg32(base: u64, offset: usize, value: u32) {
        write_volatile((base + offset as u64) as *mut u32, value);
    }

    #[inline]
    unsafe fn write_reg64(base: u64, offset: usize, value: u64) {
        write_volatile((base + offset as u64) as *mut u64, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fault(source_id: u16) -> (FaultRecord, u64, u64) {
        let lo = 0x4000;
        let hi = (1u64 << 63) | u64::from(source_id) | (5u64 << 32);
        (
            FaultRecord::from_raw(lo, hi).expect("valid test FRCD"),
            lo,
            hi,
        )
    }

    #[test]
    fn attach_invalidation_faults_never_commit_live() {
        assert_eq!(
            attach_completion_state(false, true),
            AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown)
        );
        assert_eq!(
            attach_completion_state(true, false),
            AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown)
        );
        assert_eq!(
            attach_completion_state(false, false),
            AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown)
        );
        assert_eq!(attach_completion_state(true, true), AttachmentState::Live);
    }

    #[test]
    fn detach_retry_preserves_cleared_ownership() {
        assert_eq!(
            detach_completion_state(false, true),
            Some(AttachmentState::Poisoned(
                ContextDisposition::ClearedNeedsFlush
            ))
        );
        let retry = begin_detach_state(AttachmentState::Poisoned(
            ContextDisposition::ClearedNeedsFlush,
        ));
        assert_eq!(retry, Some((AttachmentState::DetachingCleared, true)));
        assert_eq!(detach_completion_state(true, true), None);
    }

    #[test]
    fn only_stable_or_poisoned_records_can_begin_detach() {
        assert_eq!(
            begin_detach_state(AttachmentState::Live),
            Some((AttachmentState::DetachingPresent, false))
        );
        assert_eq!(begin_detach_state(AttachmentState::Preparing), None);
        assert_eq!(begin_detach_state(AttachmentState::DetachingPresent), None);
        assert_eq!(begin_detach_state(AttachmentState::DetachingCleared), None);
        assert_eq!(
            begin_detach_state(AttachmentState::FaultQuarantined),
            Some((AttachmentState::DetachingCleared, true))
        );
    }

    #[test]
    fn all_transitional_records_participate_in_domain_scans() {
        let domain_id = 9;
        let records = [
            AttachmentRecord {
                domain_id,
                domain: None,
                state: AttachmentState::Preparing,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: 1,
                bme_disabled: false,
                first_fault_logged: false,
            },
            AttachmentRecord {
                domain_id,
                domain: None,
                state: AttachmentState::DetachingPresent,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: 2,
                bme_disabled: false,
                first_fault_logged: false,
            },
            AttachmentRecord {
                domain_id,
                domain: None,
                state: AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush),
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: 3,
                bme_disabled: false,
                first_fault_logged: false,
            },
        ];
        assert!(attachment_records_have_domain(records.iter(), domain_id));
        assert!(!attachment_records_have_domain(
            records.iter(),
            domain_id + 1
        ));
    }

    #[test]
    fn qi_tail_wraps_at_the_owned_queue_extent() {
        assert_eq!(qi_descriptor_index(0), Some(0));
        assert_eq!(qi_descriptor_index(4080), Some(QI_QUEUE_ENTRIES - 1));
        assert_eq!(qi_next_tail(4080), Some(0));
        assert_eq!(qi_next_tail(1), None);
        assert_eq!(qi_next_tail(QI_QUEUE_BYTES as u16), None);
    }

    #[test]
    fn qi_completion_requires_an_exact_legal_head() {
        assert_eq!(qi_decode_pointer(0x20), Some(0x20));
        assert_eq!(qi_decode_pointer(0x1000), None);
        assert!(qi_poll_completion(0x20, 1, || (0x20, 1, 0)));
        assert!(!qi_poll_completion(0x20, 1, || (0x30, 1, 0)));
        // A larger architectural pointer must not be truncated into a false
        // match for this 4 KiB queue.
        assert!(!qi_poll_completion(0, 1, || (0x1000, 1, 0)));
    }

    #[test]
    fn qi_head_without_status_write_or_with_error_never_completes() {
        assert!(!qi_poll_completion(32, 7, || (32, 0, 0)));
        assert!(!qi_poll_completion(32, 7, || (32, 6, 0)));
        assert!(!qi_poll_completion(32, 7, || (32, 7, 0x10)));
        let mut polls = 0;
        assert!(qi_poll_completion(32, 7, || {
            polls += 1;
            (32, if polls > 2 { 7 } else { 0 }, 0)
        }));
        assert_eq!(polls, 3);
    }

    #[test]
    fn qi_descriptors_match_legacy_raw_words() {
        assert_eq!(
            CacheInvalidation::ContextDevice {
                domain_id: 0,
                source_id: 0x28,
            }
            .descriptor()
            .lo,
            0x0000_0028_0000_0031
        );
        assert_eq!(
            CacheInvalidation::ContextDevice {
                domain_id: 0x1234,
                source_id: 0x0028,
            }
            .descriptor()
            .lo,
            0x0000_0028_1234_0031
        );
        assert_eq!(CacheInvalidation::ContextGlobal.descriptor().lo, 0x11);
        let psi = CacheInvalidation::IotlbPage {
            domain_id: 0x1234,
            iova: 0x0000_0000_1234_5000,
            addr_mask: 2,
        }
        .descriptor();
        assert_eq!((psi.lo, psi.hi), (0x1234_00f2, 0x0000_0000_1234_5002));
        assert_eq!(
            CacheInvalidation::IotlbDomain(0x1234).descriptor().lo,
            0x1234_00e2
        );
        assert_eq!(CacheInvalidation::IotlbGlobal.descriptor().lo, 0xd2);
        let wait = QiDescriptor::wait(0x1234_5000, 7);
        assert_eq!((wait.lo, wait.hi), (0x0000_0007_0000_0065, 0x1234_5000));
        assert_eq!(
            gsts_to_gcmd(GSTS_IRTPS | GSTS_IRES | GSTS_QIES),
            GCMD_IRE | GCMD_QIE
        );
    }

    #[test]
    fn select_iotlb_invalidation_uses_psi_within_mamv_and_falls_back() {
        let cap_psi_mamv9 = CAP_PSI | (9u64 << CAP_MAMV_SHIFT);
        assert_eq!(
            select_iotlb_invalidation(cap_psi_mamv9, 3, 0x0010_5000, 4096),
            CacheInvalidation::IotlbPage {
                domain_id: 3,
                iova: 0x0010_5000,
                addr_mask: 0,
            }
        );
        // Two pages crossing an 8 KiB boundary require addr_mask = 2 (16 KiB aligned).
        assert_eq!(
            select_iotlb_invalidation(cap_psi_mamv9, 3, 0x1000, 8192),
            CacheInvalidation::IotlbPage {
                domain_id: 3,
                iova: 0x0000,
                addr_mask: 2,
            }
        );
        // Exceeds MAMV=9 (> 512 pages) -> falls back to domain-wide flush.
        assert_eq!(
            select_iotlb_invalidation(cap_psi_mamv9, 3, 0x0020_0000, 1024 * 4096),
            CacheInvalidation::IotlbDomain(3)
        );
        // Without CAP.PSI -> always domain-wide flush.
        assert_eq!(
            select_iotlb_invalidation(9u64 << CAP_MAMV_SHIFT, 3, 0x0010_5000, 4096),
            CacheInvalidation::IotlbDomain(3)
        );
    }

    #[test]
    fn qi_timeout_sets_sticky_poison() {
        let poisoned = AtomicBool::new(false);
        assert_eq!(
            qi_complete_or_poison(&poisoned, false),
            Err(IommuError::HardwareInitFailed)
        );
        assert!(poisoned.load(Ordering::Acquire));
        assert_eq!(qi_complete_or_poison(&poisoned, true), Ok(()));
        assert!(poisoned.load(Ordering::Acquire));
    }

    #[test]
    fn repeated_fault_sid_coalesces_without_losing_pending_ownership() {
        let queue = PendingFaultQueue::new();
        let (record, lo, hi) = test_fault(0x4321);
        assert!(queue.publish(record, lo, hi));
        assert!(queue.publish(record, lo + 0x1000, hi));
        queue.begin_drain();
        let mut seen = 0usize;
        let completed = queue.drain_with(4, |source_id, detail| {
            assert_eq!(source_id, 0x4321);
            assert_eq!(detail.expect("retained detail").source_id, source_id);
            seen += 1;
            true
        });
        queue.release_drain();
        assert_eq!(completed, 1);
        assert_eq!(seen, 1);
        assert!(!queue.has_work());
    }

    #[test]
    fn capture_and_drain_share_one_nonblocking_pipeline_owner() {
        let queue = PendingFaultQueue::new();
        assert!(queue.try_claim_capture());
        assert!(!queue.try_claim_drain());
        queue.release_capture();

        assert!(queue.try_claim_drain());
        assert!(!queue.try_claim_capture());
        queue.release_drain();
        assert!(queue.try_claim_capture());
        queue.release_capture();
    }

    #[test]
    fn capture_contention_rearms_level_triggered_recapture() {
        let queue = PendingFaultQueue::new();
        assert!(queue.try_claim_drain());
        queue.request_recapture();
        queue.release_drain();
        assert!(queue.has_work());

        assert!(queue.try_claim_capture());
        queue.begin_capture();
        queue.release_capture();
        // The soft progress callback performs capture then drain. The drain's
        // clear-first level handoff consumes the recapture-only wake only after
        // the capture owner has had a chance to inspect hardware.
        assert!(queue.try_claim_drain());
        queue.begin_drain();
        queue.release_drain();
        assert!(!queue.has_work());
    }

    #[test]
    fn failed_fault_consumer_retries_without_republication() {
        let queue = PendingFaultQueue::new();
        let (record, lo, hi) = test_fault(9);
        assert!(queue.publish(record, lo, hi));

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |_, _| false), 0);
        queue.release_drain();
        assert!(queue.has_work());

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |source_id, _| source_id == 9), 1);
        queue.release_drain();
        assert!(!queue.has_work());
    }

    #[test]
    fn fault_drain_cursor_prevents_same_word_republication_starvation() {
        let queue = PendingFaultQueue::new();
        let (low, low_lo, low_hi) = test_fault(1);
        let (high, high_lo, high_hi) = test_fault(2);
        assert!(queue.publish(low, low_lo, low_hi));
        assert!(queue.publish(high, high_lo, high_hi));

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |source_id, _| source_id == 1), 1);
        queue.release_drain();

        assert!(queue.publish(low, low_lo, low_hi));
        let mut second = None;
        queue.begin_drain();
        assert_eq!(
            queue.drain_with(1, |source_id, _| {
                second = Some(source_id);
                true
            }),
            1
        );
        queue.release_drain();
        assert_eq!(second, Some(2));
    }

    #[test]
    fn failed_lower_sid_retry_does_not_starve_same_word_peer() {
        let queue = PendingFaultQueue::new();
        let (low, low_lo, low_hi) = test_fault(1);
        let (high, high_lo, high_hi) = test_fault(2);
        assert!(queue.publish(low, low_lo, low_hi));
        assert!(queue.publish(high, high_lo, high_hi));

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |source_id, _| source_id != 1), 0);
        queue.release_drain();

        let mut second = None;
        queue.begin_drain();
        assert_eq!(
            queue.drain_with(1, |source_id, _| {
                second = Some(source_id);
                true
            }),
            1
        );
        queue.release_drain();
        assert_eq!(second, Some(2));

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |source_id, _| source_id == 1), 1);
        queue.release_drain();
        assert!(!queue.has_work());
    }

    #[test]
    fn detail_exhaustion_escalates_to_unit_overflow_quarantine() {
        let queue = PendingFaultQueue::new();
        for source_id in 0..FAULT_DETAIL_SLOTS as u16 {
            let (record, lo, hi) = test_fault(source_id);
            assert!(queue.publish(record, lo, hi));
        }
        let source_id = FAULT_DETAIL_SLOTS as u16;
        let (record, lo, hi) = test_fault(source_id);
        assert!(
            !queue.publish(record, lo, hi),
            "detail loss must prevent FRCD W1C and force capture masking"
        );
        assert!(queue.take_overflow());
        assert!(queue.has_pending_sources());
    }

    #[test]
    fn incomplete_registry_never_skips_global_retirement() {
        assert_eq!(
            iotlb_retirement_scope(false, false),
            IotlbRetirementScope::Global
        );
        assert_eq!(
            iotlb_retirement_scope(false, true),
            IotlbRetirementScope::Global
        );
        assert_eq!(
            iotlb_retirement_scope(true, false),
            IotlbRetirementScope::Skip
        );
        assert_eq!(
            iotlb_retirement_scope(true, true),
            IotlbRetirementScope::Domain
        );
    }

    #[test]
    fn translation_disable_state_machine_is_fail_closed() {
        assert_eq!(
            translation_disable_action(true, true, true, false, false),
            TranslationDisableAction::AlreadyDisabled
        );
        assert_eq!(
            translation_disable_action(true, true, true, true, true),
            TranslationDisableAction::ClearTe
        );
        for rejected in [
            translation_disable_action(false, true, true, true, true),
            translation_disable_action(true, false, true, true, true),
            translation_disable_action(true, true, false, true, true),
            translation_disable_action(true, true, true, true, false),
            translation_disable_action(true, true, true, false, true),
        ] {
            assert_eq!(rejected, TranslationDisableAction::Reject);
        }
    }

    #[test]
    fn translation_enable_rejects_software_hardware_divergence() {
        assert_eq!(
            translation_enable_action(false, false),
            TranslationEnableAction::SetTe
        );
        assert_eq!(
            translation_enable_action(true, true),
            TranslationEnableAction::AlreadyEnabled
        );
        assert_eq!(
            translation_enable_action(false, true),
            TranslationEnableAction::Reject
        );
        assert_eq!(
            translation_enable_action(true, false),
            TranslationEnableAction::Reject
        );
    }

    #[test]
    fn context_table_pointer_rejects_null_and_out_of_window() {
        assert!(!valid_context_table_phys(0));
        assert!(valid_context_table_phys(0x1000));
        assert!(!valid_context_table_phys(max_direct_map_phys()));
        assert!(!valid_context_table_phys(u64::MAX - 0xfff));
    }

    #[test]
    fn sticky_fault_mask_cannot_be_reenabled() {
        assert!(fault_interrupt_update_allowed(true, false));
        assert!(fault_interrupt_update_allowed(false, false));
        assert!(fault_interrupt_update_allowed(false, true));
        assert!(!fault_interrupt_update_allowed(true, true));
    }

    #[test]
    fn quarantine_sets_fpd_and_second_pass_issues_no_invalidation() {
        mm::publish_heap_budgets();
        let mut registry = AttachmentRegistry::new();
        let sid: u16 = 0x0108;
        let domain_id: DomainId = 5;
        registry.records.ensure_capacity_for(1).unwrap();
        let _ = registry.records.insert_unique_reserved(
            sid,
            AttachmentRecord {
                domain_id,
                domain: None,
                state: AttachmentState::Live,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: 1,
                bme_disabled: false,
                first_fault_logged: false,
            },
        );
        let mut entry = ContextEntry::new_passthrough(domain_id);
        assert!(entry.is_present());
        assert!(!entry.is_fpd());

        let mut inv_count = 0usize;
        let mut rl = crate::fault::FaultLogRateLimiter::new();

        // Pass 1: clears P, sets FPD=1, invalidates device context + global IOTLB, emits full log.
        let outcome1 = apply_context_quarantine_entry(&mut entry);
        assert!(!entry.is_present());
        assert!(entry.is_fpd());
        let plan1 = plan_fault_quarantine(&mut registry, sid, outcome1);
        assert_eq!(plan1.disposition, QuarantineDisposition::NewlyQuarantined);
        assert_eq!(
            plan1.invalidation,
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(domain_id)
        );
        assert!(!plan1.ownership_mismatch);
        assert!(registry.complete);
        if plan1.invalidation != QuarantineInvalidation::None {
            inv_count += 1;
        }
        // Simulate hardware invalidation failure on pass 1: retry must preserve
        // both the pending invalidation AND NewlyQuarantined disposition so the
        // first fault log is never suppressed before invalidation succeeds.
        let retry_outcome = apply_context_quarantine_entry(&mut entry);
        let retry_plan = plan_fault_quarantine(&mut registry, sid, retry_outcome);
        assert_eq!(
            retry_plan.disposition,
            QuarantineDisposition::NewlyQuarantined
        );
        assert_eq!(
            retry_plan.invalidation,
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(domain_id)
        );
        assert!(retry_plan.needs_bme_disable);
        // Acknowledge invalidation and verify stale BME epoch is ignored before
        // acknowledging with the matching epoch.
        registry.complete_quarantine_invalidation(sid, retry_plan.invalidation);
        registry.mark_bme_disabled(sid, retry_plan.bme_epoch.wrapping_add(1));
        assert!(
            !registry.records.get(&sid).unwrap().bme_disabled,
            "stale BME epoch must not mark a replacement attachment disabled"
        );
        registry.mark_bme_disabled(sid, retry_plan.bme_epoch);
        assert_eq!(
            rl.decide(
                0,
                sid,
                plan1.disposition == QuarantineDisposition::NewlyQuarantined
            ),
            crate::fault::FaultLogDecision::EmitFull
        );
        assert_eq!(inv_count, 1);

        // Pass 2: entry is already P=0, FPD=1 -> zero invalidations and at most one rate-limited log.
        let outcome2 = apply_context_quarantine_entry(&mut entry);
        assert!(!entry.is_present());
        assert!(entry.is_fpd());
        assert!(outcome2.already_fpd_silent);
        assert!(!outcome2.fpd_written);
        let plan2 = plan_fault_quarantine(&mut registry, sid, outcome2);
        assert_eq!(plan2.disposition, QuarantineDisposition::AlreadyQuarantined);
        assert_eq!(plan2.invalidation, QuarantineInvalidation::None);
        assert!(!plan2.needs_bme_disable);
        if plan2.invalidation != QuarantineInvalidation::None {
            inv_count += 1;
        }
        assert_eq!(inv_count, 1);
        assert_eq!(
            rl.decide(
                0,
                sid,
                plan2.disposition == QuarantineDisposition::NewlyQuarantined
            ),
            crate::fault::FaultLogDecision::EmitSuppressedNotice
        );

        // Pass 3: still zero invalidations and log suppressed completely.
        let outcome3 = apply_context_quarantine_entry(&mut entry);
        let plan3 = plan_fault_quarantine(&mut registry, sid, outcome3);
        assert_eq!(plan3.invalidation, QuarantineInvalidation::None);
        assert_eq!(
            rl.decide(
                0,
                sid,
                plan3.disposition == QuarantineDisposition::NewlyQuarantined
            ),
            crate::fault::FaultLogDecision::Suppress
        );
    }

    #[test]
    fn unattached_sid_fault_keeps_registry_complete_and_preserves_selective_iotlb() {
        mm::publish_heap_budgets();
        let mut registry = AttachmentRegistry::new();
        // One legitimate device attached to domain 7.
        registry.records.ensure_capacity_for(1).unwrap();
        let _ = registry.records.insert_unique_reserved(
            0x0010,
            AttachmentRecord {
                domain_id: 7,
                domain: None,
                state: AttachmentState::Live,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: 1,
                bme_disabled: false,
                first_fault_logged: false,
            },
        );
        assert!(registry.complete);

        // Unattached SID 0x0200 faults with no hardware context (P=0, FPD=0).
        let mut unattached_entry = ContextEntry::empty();
        let outcome1 = apply_context_quarantine_entry(&mut unattached_entry);
        assert!(!unattached_entry.is_present());
        assert!(unattached_entry.is_fpd());
        let plan1 = plan_fault_quarantine(&mut registry, 0x0200, outcome1);
        assert!(!plan1.ownership_mismatch);
        registry.complete_quarantine_invalidation(0x0200, plan1.invalidation);
        assert!(
            registry.complete,
            "fault from an unattached SID with no hardware context must not mark registry incomplete"
        );
        assert_eq!(
            iotlb_retirement_scope(
                registry.complete,
                attachment_records_have_domain(registry.records.values(), 7)
            ),
            IotlbRetirementScope::Domain
        );

        // Second fault from the same unattached SID issues zero invalidations.
        let outcome2 = apply_context_quarantine_entry(&mut unattached_entry);
        let plan2 = plan_fault_quarantine(&mut registry, 0x0200, outcome2);
        assert_eq!(plan2.disposition, QuarantineDisposition::AlreadyQuarantined);
        assert_eq!(plan2.invalidation, QuarantineInvalidation::None);
        assert!(registry.complete);

        // Cycling 65+ distinct unattached SIDs without FPD hardware support:
        // every genuinely unseen SID gets NewlyQuarantined once, while any
        // previously quarantined SID (even after 64-slot ring eviction) stays
        // AlreadyQuarantined via the exact 65536-bit bitmap.
        let no_fpd_outcome = QuarantinedContextOutcome {
            prev_domain: None,
            fpd_written: false,
            already_fpd_silent: false,
        };
        for idx in 0..=MAX_QUARANTINED_UNATTACHED_SIDS {
            let sid = 0x1000u16.wrapping_add(idx as u16);
            let p = plan_fault_quarantine(&mut registry, sid, no_fpd_outcome);
            assert_eq!(p.disposition, QuarantineDisposition::NewlyQuarantined);
            registry.complete_quarantine_invalidation(sid, p.invalidation);
        }
        let repeat_evicted = plan_fault_quarantine(&mut registry, 0x1000, no_fpd_outcome);
        assert_eq!(
            repeat_evicted.disposition,
            QuarantineDisposition::AlreadyQuarantined
        );
        let brand_new_66 = plan_fault_quarantine(&mut registry, 0x2000, no_fpd_outcome);
        assert_eq!(
            brand_new_66.disposition,
            QuarantineDisposition::NewlyQuarantined
        );
    }

    #[test]
    fn unattached_sid_with_present_hw_context_still_marks_incomplete_fail_closed() {
        let mut registry = AttachmentRegistry::new();
        assert!(registry.complete);
        let mut rogue_entry = ContextEntry::new_passthrough(9);
        let outcome = apply_context_quarantine_entry(&mut rogue_entry);
        assert!(!rogue_entry.is_present());
        assert!(rogue_entry.is_fpd());
        let plan = plan_fault_quarantine(&mut registry, 0x0300, outcome);
        assert!(plan.ownership_mismatch);
        assert!(!registry.complete);
        assert_eq!(plan.invalidation, QuarantineInvalidation::GlobalBoth);
    }
}
