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
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, Ordering};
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

/// Compatibility Format Interrupt (GCMD.CFI).
const GCMD_CFI: u32 = 1 << 23;

/// Translation Enable Status (GSTS.TES).
const GSTS_TES: u32 = 1 << 31;

/// Root Table Pointer Status (GSTS.RTPS).
const GSTS_RTPS: u32 = 1 << 30;

/// Write Buffer Flush Status (GSTS.WBFS).
const GSTS_WBFS: u32 = 1 << 27;

/// Interrupt Remapping Enable Status (GSTS.IRES).
const GSTS_IRES: u32 = 1 << 25;
const GSTS_IRTPS: u32 = 1 << 24;

/// Compatibility Format Interrupt Status (GSTS.CFIS) — mirror of GCMD.CFI.
const GSTS_CFIS: u32 = 1 << 23;

/// Queued Invalidation Enable Status (GSTS.QIES) — mirror of GCMD.QIE.
const GSTS_QIES: u32 = 1 << 26;

/// Root Table Address Register Translation Table Mode (RTADDR.TTM, bits 11:10).
/// `00b` = Legacy mode; `01b` = Scalable mode; `11b` = Abort DMA mode.
const RTADDR_TTM_MASK: u64 = 0b11 << 10;

/// Sentinel stored in `VtdUnit::qi_expected_tail` when no QI submission is in flight.
const QI_NO_INFLIGHT_TAIL: u16 = u16::MAX;

/// Map persistent GSTS feature status bits back to GCMD enables.
///
/// GCMD is write-only; software must reconstruct the desired command from GSTS
/// before OR-ing new bits, or previously enabled features (IRE/CFI) are cleared.
/// One-shot commands such as SRTP, WBF, and SIRTP must never be reconstructed
/// from acknowledgement bits and silently resubmitted by a later GCMD update.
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
    if gsts & GSTS_CFIS != 0 {
        gcmd |= GCMD_CFI;
    }
    gcmd
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handoff {
    Takeover,
    Shutdown,
}

/// Clear active GCMD enables one control field at a time (Intel VT-d §11.4.4.1).
///
/// Intel VT-d §6.9 requires each GCMD command to complete before the next is
/// issued, so both takeover and shutdown stop issuing further GCMD writes to
/// this unit on the first timeout and propagate the error to the caller.
fn quiesce_engines(
    status: u32,
    _mode: Handoff,
    mut queue_idle: impl FnMut() -> bool,
    mut command: impl FnMut(u32, u32) -> Result<(), VtdError>,
) -> Result<(), VtdError> {
    let mut desired = gsts_to_gcmd(status);
    // CFI only applies while interrupt remapping is enabled; clear it
    // separately before disabling IRE so neither GCMD write modifies two fields.
    if desired & (GCMD_IRE | GCMD_CFI) == (GCMD_IRE | GCMD_CFI) {
        desired &= !GCMD_CFI;
        command(desired, GSTS_CFIS)?;
    }
    for (enable, ack) in [
        (GCMD_IRE, GSTS_IRES),
        (GCMD_QIE, GSTS_QIES),
        (GCMD_TE, GSTS_TES),
    ] {
        if desired & enable == 0 {
            continue;
        }
        if enable == GCMD_QIE && !queue_idle() {
            return Err(VtdError::HardwareTimeout);
        }
        desired &= !enable;
        command(desired, ack)?;
    }
    Ok(())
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

/// Caching Mode (CAP.CM): hardware may cache non-present contexts and translations.
const CAP_CM: u64 = 1 << 7;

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

/// IOTLB Actual Invalidation Granularity (IAIG, bits 58:57).
const IOTLB_IAIG_SHIFT: u64 = 57;
const IOTLB_IAIG_MASK: u64 = 0x3;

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

/// Context Actual Invalidation Granularity (CAIG, bits 60:59).
const CCMD_CAIG_SHIFT: u64 = 59;
const CCMD_CAIG_MASK: u64 = 0x3;

/// Validate hardware-reported Context Actual Invalidation Granularity (CAIG)
/// against the requested context invalidation scope (Intel VT-d §11.4.6.1).
/// `CAIG == 0` indicates hardware failed to perform the invalidation; coarser
/// granularity (`1 = Global`, `2 = Domain`, `3 = Device`) satisfies narrower requests.
#[inline]
fn context_caig_satisfies(ccmd: u64, request: CacheInvalidation) -> bool {
    let caig = (ccmd >> CCMD_CAIG_SHIFT) & CCMD_CAIG_MASK;
    match request {
        CacheInvalidation::ContextGlobal => caig == 1,
        CacheInvalidation::ContextDevice { .. } => caig == 1 || caig == 2 || caig == 3,
        _ => false,
    }
}

/// Validate hardware-reported IOTLB Actual Invalidation Granularity (IAIG)
/// against the requested IOTLB invalidation scope (Intel VT-d §11.4.6.2).
/// `IAIG == 0` indicates hardware failed to perform the invalidation; coarser
/// granularity (`1 = Global`, `2 = Domain`, `3 = Page`) satisfies narrower requests.
#[inline]
fn iotlb_iaig_satisfies(iotlb: u64, request: CacheInvalidation) -> bool {
    let iaig = (iotlb >> IOTLB_IAIG_SHIFT) & IOTLB_IAIG_MASK;
    match request {
        CacheInvalidation::IotlbGlobal => iaig == 1,
        CacheInvalidation::IotlbDomain(_) => iaig == 1 || iaig == 2,
        CacheInvalidation::IotlbPage { .. } => iaig == 1 || iaig == 2 || iaig == 3,
        _ => false,
    }
}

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
        #[cfg(test)]
        if self.phys_base == 0 {
            // A hosted unit borrows its register page from the test.
            self.mapped_bytes = 0;
        }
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
    /// Same as `ClearedNeedsFlush`, originated specifically from a failed
    /// `detach_quarantined_after_reset` so the driver may retry reset recovery.
    ResetClearedNeedsFlush,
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
    /// True while a background BME sweep should attempt PCI BME disable for
    /// this quarantined attachment. Cleared on `DeviceNotFound`/`PermissionDenied`
    /// so sweeps do not repeatedly probe absent functions, while keeping
    /// `bme_disabled == false` so future live faults still disable BME if a
    /// device later appears at this SID.
    bme_sweep_pending: bool,
    /// True once at least one fault quarantine pass completed hardware
    /// invalidation and reached logging for this attachment.
    first_fault_logged: bool,
}

const MAX_QUARANTINED_UNATTACHED_SIDS: usize = 64;
const UNATTACHED_SID_BITMAP_WORDS: usize = 65536 / 64;
/// Reserved `bme_epoch` value for live-fault BME verification on an unattached
/// SID whose initial quarantine and BME disable already completed, avoiding
/// 64-slot ring churn while still rejecting any concurrent replacement attach.
const UNATTACHED_RECHECK_BME_EPOCH: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnattachedQuarantineEntry {
    source_id: u16,
    pending_inv: QuarantineInvalidation,
    bme_epoch: u64,
}

struct AttachmentRegistry {
    records: AdmittedMap<u16, AttachmentRecord>,
    /// Fixed-capacity ring tracking transient `pending_inv` and active
    /// `bme_epoch` for unattached faulting SIDs awaiting invalidation or BME disable.
    quarantined_unattached_sids:
        [Option<UnattachedQuarantineEntry>; MAX_QUARANTINED_UNATTACHED_SIDS],
    quarantined_unattached_cursor: usize,
    /// Boot-allocated exact 65536-bit membership bitmap covering every possible
    /// 16-bit PCI Source ID (`0x0000..=0xFFFF`) with zero eviction and zero
    /// runtime allocation during fault handling. A bit is set only after
    /// quarantine invalidation completes and cleared on attach or new rogue context.
    quarantined_unattached_bitmap: alloc::vec::Vec<u64>,
    /// Boot-allocated exact 65536-bit BME-disabled bitmap for unattached SIDs.
    /// Cleared on attach, rogue present context, or newly written FPD transition.
    bme_disabled_unattached_bitmap: alloc::vec::Vec<u64>,
    /// Boot-allocated exact 65536-bit bitmap of unattached SIDs awaiting BME
    /// disable so full-unit overflow sweeps never lose pending BME targets even
    /// if >64 unattached SIDs overflow `quarantined_unattached_sids`.
    bme_pending_unattached_bitmap: alloc::vec::Vec<u64>,
    /// Boot-allocated exact 65536-bit bitmap of unattached SIDs that have an
    /// unacknowledged quarantine invalidation (including SIDs evicted from the
    /// 64-slot ring into `overflow_quarantine_inv`).
    pending_inv_unattached_bitmap: alloc::vec::Vec<u64>,
    /// Aggregated pending invalidation from any evicted unattached slot so a
    /// failed invalidation is never dropped on 64-slot overflow.
    overflow_quarantine_inv: QuarantineInvalidation,
    /// True only while a full-unit `quarantine_all_fault_contexts` pass is
    /// retrying after a failure (kept separate from `overflow_quarantine_inv`
    /// so a failed bus-root fallback cannot suppress BME re-arming on a fresh
    /// full-unit overflow).
    full_overflow_retry_pending: bool,
    /// Monotonic epoch counter for `AttachmentRecord`/`UnattachedQuarantineEntry`
    /// BME-disable tracking (starts at 1; 0 is reserved for unmatched fallback).
    next_bme_epoch: u64,
    /// True only while software can prove that every hardware-present context
    /// was published in `records`. Once lost, completeness is never restored by
    /// opportunistically discovering or detaching one context.
    complete: bool,
}

impl AttachmentRegistry {
    fn try_new() -> Result<Self, VtdError> {
        let mut q_words = alloc::vec::Vec::new();
        q_words
            .try_reserve_exact(UNATTACHED_SID_BITMAP_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        q_words.resize(UNATTACHED_SID_BITMAP_WORDS, 0);
        let mut b_words = alloc::vec::Vec::new();
        b_words
            .try_reserve_exact(UNATTACHED_SID_BITMAP_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        b_words.resize(UNATTACHED_SID_BITMAP_WORDS, 0);
        let mut p_words = alloc::vec::Vec::new();
        p_words
            .try_reserve_exact(UNATTACHED_SID_BITMAP_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        p_words.resize(UNATTACHED_SID_BITMAP_WORDS, 0);
        let mut inv_words = alloc::vec::Vec::new();
        inv_words
            .try_reserve_exact(UNATTACHED_SID_BITMAP_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        inv_words.resize(UNATTACHED_SID_BITMAP_WORDS, 0);
        Ok(Self {
            records: AdmittedMap::new(HeapClass::Device),
            quarantined_unattached_sids: [None; MAX_QUARANTINED_UNATTACHED_SIDS],
            quarantined_unattached_cursor: 0,
            quarantined_unattached_bitmap: q_words,
            bme_disabled_unattached_bitmap: b_words,
            bme_pending_unattached_bitmap: p_words,
            pending_inv_unattached_bitmap: inv_words,
            overflow_quarantine_inv: QuarantineInvalidation::None,
            full_overflow_retry_pending: false,
            next_bme_epoch: 1,
            complete: true,
        })
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::try_new().expect("allocate 65536-bit unattached SID bitmaps")
    }

    fn bitmap_get(bitmap: &[u64], source_id: u16) -> bool {
        let idx = (source_id as usize) >> 6;
        let bit = 1u64 << (source_id & 63);
        bitmap.get(idx).is_some_and(|w| (w & bit) != 0)
    }

    fn bitmap_set(bitmap: &mut [u64], source_id: u16) {
        let idx = (source_id as usize) >> 6;
        let bit = 1u64 << (source_id & 63);
        if let Some(w) = bitmap.get_mut(idx) {
            *w |= bit;
        }
    }

    fn bitmap_clear(bitmap: &mut [u64], source_id: u16) -> bool {
        let idx = (source_id as usize) >> 6;
        let bit = 1u64 << (source_id & 63);
        if let Some(w) = bitmap.get_mut(idx) {
            let was_set = (*w & bit) != 0;
            *w &= !bit;
            return was_set;
        }
        false
    }

    fn alloc_bme_epoch(&mut self) -> u64 {
        let epoch = self.next_bme_epoch;
        let next = self.next_bme_epoch.wrapping_add(1);
        self.next_bme_epoch = if next == 0 || next == UNATTACHED_RECHECK_BME_EPOCH {
            1
        } else {
            next
        };
        epoch
    }

    fn alloc_bme_epoch_after(&mut self, prev: u64) -> u64 {
        let mut epoch = self.alloc_bme_epoch();
        if epoch == prev {
            epoch = self.alloc_bme_epoch();
        }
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
        refresh_bme_epoch: bool,
        arm_bme_pending: bool,
    ) -> u64 {
        if arm_bme_pending && !Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id) {
            Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
        }
        if pending_inv != QuarantineInvalidation::None {
            Self::bitmap_set(&mut self.pending_inv_unattached_bitmap, source_id);
        } else {
            let _ = Self::bitmap_clear(&mut self.pending_inv_unattached_bitmap, source_id);
        }
        if let Some(pos) = self
            .quarantined_unattached_sids
            .iter()
            .position(|slot| slot.is_some_and(|e| e.source_id == source_id))
        {
            let prev_epoch = self.quarantined_unattached_sids[pos]
                .map(|e| e.bme_epoch)
                .unwrap_or(0);
            let new_epoch = if refresh_bme_epoch {
                self.alloc_bme_epoch_after(prev_epoch)
            } else {
                prev_epoch
            };
            if let Some(slot) = self.quarantined_unattached_sids[pos].as_mut() {
                slot.pending_inv = pending_inv;
                slot.bme_epoch = new_epoch;
                return slot.bme_epoch;
            }
        }
        let bme_epoch = self.alloc_bme_epoch();
        let entry = UnattachedQuarantineEntry {
            source_id,
            pending_inv,
            bme_epoch,
        };
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .find(|slot| slot.is_none())
        {
            *slot = Some(entry);
            return bme_epoch;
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

    /// Re-insert an evicted unattached SID for an active BME-disable batch
    /// without evicting any other SID already selected in `protected`.
    fn upsert_unattached_quarantined_preserving(
        &mut self,
        source_id: u16,
        pending_inv: QuarantineInvalidation,
        protected: &[(u16, u64)],
    ) -> u64 {
        if !Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id) {
            Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
        }
        let effective_inv = if Self::bitmap_get(&self.pending_inv_unattached_bitmap, source_id) {
            merge_quarantine_invalidation(pending_inv, self.overflow_quarantine_inv)
        } else {
            pending_inv
        };
        if effective_inv != QuarantineInvalidation::None {
            Self::bitmap_set(&mut self.pending_inv_unattached_bitmap, source_id);
        }
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .flatten()
            .find(|e| e.source_id == source_id)
        {
            slot.pending_inv = merge_quarantine_invalidation(slot.pending_inv, effective_inv);
            return slot.bme_epoch;
        }
        let bme_epoch = self.alloc_bme_epoch();
        let entry = UnattachedQuarantineEntry {
            source_id,
            pending_inv: effective_inv,
            bme_epoch,
        };
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .find(|slot| slot.is_none())
        {
            *slot = Some(entry);
            return bme_epoch;
        }
        let mut idx = self.quarantined_unattached_cursor % MAX_QUARANTINED_UNATTACHED_SIDS;
        for _ in 0..MAX_QUARANTINED_UNATTACHED_SIDS {
            let is_protected = self.quarantined_unattached_sids[idx]
                .is_some_and(|e| protected.iter().any(|&(sid, _)| sid == e.source_id));
            if !is_protected {
                break;
            }
            idx = (idx + 1) % MAX_QUARANTINED_UNATTACHED_SIDS;
        }
        if let Some(evicted) = self.quarantined_unattached_sids[idx] {
            self.overflow_quarantine_inv =
                merge_quarantine_invalidation(self.overflow_quarantine_inv, evicted.pending_inv);
        }
        self.quarantined_unattached_sids[idx] = Some(entry);
        self.quarantined_unattached_cursor = (idx + 1) % MAX_QUARANTINED_UNATTACHED_SIDS;
        bme_epoch
    }

    fn transfer_detached_bme_retry(
        &mut self,
        source_id: u16,
        record: &AttachmentRecord,
        was_quarantined: bool,
        bus_master_disabled: bool,
        permanent_bme_error: bool,
    ) -> bool {
        if !bus_master_disabled
            && !permanent_bme_error
            && (record.bme_sweep_pending || was_quarantined)
        {
            let _ = self.upsert_unattached_quarantined(
                source_id,
                QuarantineInvalidation::None,
                true,
                true,
            );
            return true;
        }
        false
    }

    fn clear_unattached_quarantined(
        &mut self,
        source_id: u16,
    ) -> (bool, QuarantineInvalidation, bool) {
        let mut found = Self::bitmap_clear(&mut self.quarantined_unattached_bitmap, source_id);
        let _ = Self::bitmap_clear(&mut self.bme_disabled_unattached_bitmap, source_id);
        let had_bme_pending =
            Self::bitmap_clear(&mut self.bme_pending_unattached_bitmap, source_id);
        let had_pending_inv =
            Self::bitmap_clear(&mut self.pending_inv_unattached_bitmap, source_id);
        let mut pending_inv = if had_pending_inv {
            self.overflow_quarantine_inv
        } else {
            QuarantineInvalidation::None
        };
        for slot in &mut self.quarantined_unattached_sids {
            if let Some(entry) = *slot {
                if entry.source_id == source_id {
                    pending_inv = merge_quarantine_invalidation(pending_inv, entry.pending_inv);
                    *slot = None;
                    found = true;
                }
            }
        }
        (found, pending_inv, had_bme_pending)
    }

    fn retire_all_unattached_invalidations(&mut self) {
        for word in &mut self.pending_inv_unattached_bitmap {
            *word = 0;
        }
        for entry in self.quarantined_unattached_sids.iter_mut().flatten() {
            entry.pending_inv = QuarantineInvalidation::None;
        }
        self.overflow_quarantine_inv = QuarantineInvalidation::None;
    }

    fn mark_all_unattached_invalidations_pending(&mut self) {
        for (p, q) in self
            .pending_inv_unattached_bitmap
            .iter_mut()
            .zip(self.quarantined_unattached_bitmap.iter())
        {
            *p |= *q;
        }
        for entry in self.quarantined_unattached_sids.iter_mut().flatten() {
            entry.pending_inv = QuarantineInvalidation::GlobalBoth;
            Self::bitmap_set(&mut self.pending_inv_unattached_bitmap, entry.source_id);
        }
        self.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
    }

    fn clear_overflow_quarantine_invalidation(&mut self, completed: QuarantineInvalidation) {
        match (self.overflow_quarantine_inv, completed) {
            (_, QuarantineInvalidation::GlobalBoth) => {
                self.retire_all_unattached_invalidations();
            }
            (QuarantineInvalidation::None, _) => {}
            (
                QuarantineInvalidation::ContextGlobalOnly,
                QuarantineInvalidation::ContextGlobalOnly,
            ) => {
                self.overflow_quarantine_inv = QuarantineInvalidation::None;
                for word in &mut self.pending_inv_unattached_bitmap {
                    *word = 0;
                }
                for entry in self.quarantined_unattached_sids.iter_mut().flatten() {
                    if entry.pending_inv == QuarantineInvalidation::ContextGlobalOnly {
                        entry.pending_inv = QuarantineInvalidation::None;
                    } else if entry.pending_inv != QuarantineInvalidation::None {
                        Self::bitmap_set(&mut self.pending_inv_unattached_bitmap, entry.source_id);
                    }
                }
            }
            _ => {}
        }
    }

    fn complete_quarantine_invalidation(
        &mut self,
        source_id: u16,
        completed: QuarantineInvalidation,
    ) {
        self.complete_quarantine_invalidation_inner(source_id, completed, true);
    }

    fn complete_quarantine_invalidation_inner(
        &mut self,
        source_id: u16,
        completed: QuarantineInvalidation,
        mark_logged: bool,
    ) {
        if let Some(record) = self.records.get_mut(&source_id) {
            record.pending_quarantine_inv = QuarantineInvalidation::None;
            if mark_logged {
                record.first_fault_logged = true;
            }
        } else {
            if mark_logged {
                Self::bitmap_set(&mut self.quarantined_unattached_bitmap, source_id);
            }
            let _ = Self::bitmap_clear(&mut self.pending_inv_unattached_bitmap, source_id);
        }
        if let Some(slot) = self
            .quarantined_unattached_sids
            .iter_mut()
            .flatten()
            .find(|e| e.source_id == source_id)
        {
            slot.pending_inv = QuarantineInvalidation::None;
        }
        self.clear_overflow_quarantine_invalidation(completed);
    }

    fn bme_epoch_still_active(&self, source_id: u16, expected_epoch: u64) -> bool {
        if expected_epoch == 0 {
            return false;
        }
        if let Some(record) = self.records.get(&source_id) {
            if record.bme_epoch != expected_epoch {
                return false;
            }
            return match record.state {
                AttachmentState::FaultQuarantined => {
                    record.bme_sweep_pending || record.bme_disabled
                }
                AttachmentState::Poisoned(_) => record.bme_sweep_pending,
                AttachmentState::Preparing
                | AttachmentState::Live
                | AttachmentState::DetachingPresent
                | AttachmentState::DetachingCleared => false,
            };
        }
        if expected_epoch == UNATTACHED_RECHECK_BME_EPOCH {
            return Self::bitmap_get(&self.quarantined_unattached_bitmap, source_id)
                && (Self::bitmap_get(&self.bme_pending_unattached_bitmap, source_id)
                    || Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id));
        }
        self.quarantined_unattached_sids
            .iter()
            .flatten()
            .any(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
            && (Self::bitmap_get(&self.bme_pending_unattached_bitmap, source_id)
                || Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id))
    }

    fn is_bme_disabled(&self, source_id: u16, expected_epoch: u64) -> bool {
        if expected_epoch == 0 {
            return false;
        }
        if let Some(record) = self.records.get(&source_id) {
            return record.bme_epoch == expected_epoch && record.bme_disabled;
        }
        Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id)
    }

    fn mark_bme_disabled(&mut self, source_id: u16, expected_epoch: u64) {
        if expected_epoch == 0 {
            return;
        }
        if let Some(record) = self.records.get_mut(&source_id) {
            if record.bme_epoch == expected_epoch {
                record.bme_disabled = true;
                record.bme_sweep_pending = false;
            }
            return;
        }
        if expected_epoch == UNATTACHED_RECHECK_BME_EPOCH {
            if Self::bitmap_get(&self.quarantined_unattached_bitmap, source_id) {
                Self::bitmap_set(&mut self.bme_disabled_unattached_bitmap, source_id);
                let _ = Self::bitmap_clear(&mut self.bme_pending_unattached_bitmap, source_id);
            }
            return;
        }
        if self
            .quarantined_unattached_sids
            .iter()
            .flatten()
            .any(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
        {
            Self::bitmap_set(&mut self.bme_disabled_unattached_bitmap, source_id);
            let _ = Self::bitmap_clear(&mut self.bme_pending_unattached_bitmap, source_id);
        }
    }

    /// Re-arm background BME retry state after a transient PCI config failure
    /// or failed cache invalidation while preserving `bme_disabled` so
    /// steady-state re-verification only reports progress if BME actually
    /// transitions `1 -> 0`.
    fn requeue_bme_sweep(&mut self, source_id: u16, expected_epoch: u64) {
        if expected_epoch == 0 {
            return;
        }
        if let Some(record) = self.records.get_mut(&source_id) {
            if record.bme_epoch == expected_epoch && is_bme_sweepable_state(record.state) {
                record.bme_sweep_pending = true;
            }
            return;
        }
        if expected_epoch == UNATTACHED_RECHECK_BME_EPOCH {
            if Self::bitmap_get(&self.quarantined_unattached_bitmap, source_id) {
                Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
            }
            return;
        }
        if self
            .quarantined_unattached_sids
            .iter()
            .flatten()
            .any(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
        {
            Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
        }
    }

    /// Re-arm background BME verification on a failed cache invalidation ONLY
    /// when this SID is a verified live device (`bme_disabled == true`). A
    /// first-time fault already armed `bme_sweep_pending`/`bme_pending`, while
    /// an absent function retired by `DeviceNotFound` stays retired across
    /// retries of the same failing invalidation.
    fn requeue_bme_sweep_if_live(&mut self, source_id: u16, expected_epoch: u64) {
        if expected_epoch == 0 {
            return;
        }
        if let Some(record) = self.records.get_mut(&source_id) {
            if record.bme_epoch == expected_epoch
                && record.state == AttachmentState::FaultQuarantined
                && record.bme_disabled
            {
                record.bme_sweep_pending = true;
            }
            return;
        }
        if !Self::bitmap_get(&self.bme_disabled_unattached_bitmap, source_id) {
            return;
        }
        if expected_epoch == UNATTACHED_RECHECK_BME_EPOCH {
            if Self::bitmap_get(&self.quarantined_unattached_bitmap, source_id) {
                Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
            }
            return;
        }
        if self
            .quarantined_unattached_sids
            .iter()
            .flatten()
            .any(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
        {
            Self::bitmap_set(&mut self.bme_pending_unattached_bitmap, source_id);
        }
    }

    /// Retire `source_id` from background BME retry sweeps after a permanent
    /// `DeviceNotFound`/`PermissionDenied` result and clear `bme_disabled` so
    /// failing overflow retries do not re-probe absent functions while a device
    /// that later appears at this SID and faults still triggers BME isolation.
    fn clear_bme_sweep_pending(&mut self, source_id: u16, expected_epoch: u64) {
        if expected_epoch == 0 {
            return;
        }
        if let Some(record) = self.records.get_mut(&source_id) {
            if record.bme_epoch == expected_epoch {
                record.bme_sweep_pending = false;
                record.bme_disabled = false;
            }
            return;
        }
        if expected_epoch == UNATTACHED_RECHECK_BME_EPOCH {
            let _ = Self::bitmap_clear(&mut self.bme_pending_unattached_bitmap, source_id);
            let _ = Self::bitmap_clear(&mut self.bme_disabled_unattached_bitmap, source_id);
            return;
        }
        if self
            .quarantined_unattached_sids
            .iter()
            .flatten()
            .any(|e| e.source_id == source_id && e.bme_epoch == expected_epoch)
        {
            let _ = Self::bitmap_clear(&mut self.bme_pending_unattached_bitmap, source_id);
            let _ = Self::bitmap_clear(&mut self.bme_disabled_unattached_bitmap, source_id);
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
pub(crate) enum QuarantineWorkResult {
    /// Quarantine executed (or verified) for `source_id`.
    Quarantined(QuarantineSourceOutcome),
    /// The hardware fault's isolation was already superseded or retired (by
    /// a clean `Live` replacement attach, clean detach, or a full-unit global
    /// flush), but its fault audit/console record has not yet been emitted.
    LogOnlyRetired,
    /// A stale invalidation retry was already retired and already logged.
    StaleRetired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BmeSweepOutcome {
    pub(crate) processed: usize,
    pub(crate) more_remaining: bool,
    pub(crate) error: Option<IommuError>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetachContextAction {
    Unchanged,
    ClearedPresent,
    ClearedFpd,
}

/// Clear a hardware context entry during `detach_device` under `table_lock`.
/// Even on a `ClearedNeedsFlush` retry (`context_already_cleared == true`),
/// clears any `FPD=1` bit left by a concurrent `quarantine_fault_source` back
/// to a clean absent entry (`P=0, FPD=0`) and returns `ClearedFpd` so the caller
/// flushes `DID=0`.
fn clear_context_entry_for_detach(
    entry: &mut ContextEntry,
    domain_id: DomainId,
    context_already_cleared: bool,
) -> IommuResult<DetachContextAction> {
    if entry.is_present() {
        if context_already_cleared || entry.domain_id() != domain_id {
            return Err(IommuError::HardwareInitFailed);
        }
        // Clear PRESENT first, then metadata.
        unsafe {
            write_volatile(&mut entry.lo, ContextEntry::empty().lo);
            core::sync::atomic::fence(Ordering::Release);
            write_volatile(&mut entry.hi, 0);
        }
        Ok(DetachContextAction::ClearedPresent)
    } else if entry.is_fpd() {
        // Explicit detach after BME disable retires fault-quarantine silencing
        // (`FPD=1`) back to a clean absent context (`P=0, FPD=0`) so any
        // unexpected DMA from a detached device still reports an initial
        // context-not-present fault (reason 2) and re-quarantines.
        unsafe {
            write_volatile(&mut entry.lo, ContextEntry::empty().lo);
            core::sync::atomic::fence(Ordering::Release);
            write_volatile(&mut entry.hi, 0);
        }
        Ok(DetachContextAction::ClearedFpd)
    } else {
        Ok(DetachContextAction::Unchanged)
    }
}

/// Record quarantine metadata for `source_id` on the bus-root revocation
/// fallback path, allocating a non-zero `bme_epoch` even when `source_id` is
/// unattached so `disable_quarantined_bme` still disables PCI Bus Mastering.
fn record_bus_root_fallback_quarantine(
    registry: &mut AttachmentRegistry,
    source_id: u16,
    retirement_ok: bool,
    fresh_hw_fault: bool,
) -> (u64, bool) {
    if let Some(record) = registry.records.get_mut(&source_id) {
        if retirement_ok {
            record.first_fault_logged = true;
        }
        let needs_bme = fresh_hw_fault || record.bme_sweep_pending || record.bme_disabled;
        return (record.bme_epoch, needs_bme);
    }
    let prev_bme_disabled =
        AttachmentRegistry::bitmap_get(&registry.bme_disabled_unattached_bitmap, source_id);
    if !retirement_ok {
        let _ = AttachmentRegistry::bitmap_clear(
            &mut registry.quarantined_unattached_bitmap,
            source_id,
        );
    }
    let bme_epoch = if prev_bme_disabled && retirement_ok {
        AttachmentRegistry::bitmap_set(&mut registry.quarantined_unattached_bitmap, source_id);
        UNATTACHED_RECHECK_BME_EPOCH
    } else {
        let arm_bme_pending = fresh_hw_fault || prev_bme_disabled;
        let epoch = registry.upsert_unattached_quarantined(
            source_id,
            if retirement_ok {
                QuarantineInvalidation::None
            } else {
                QuarantineInvalidation::GlobalBoth
            },
            false,
            arm_bme_pending,
        );
        if retirement_ok {
            AttachmentRegistry::bitmap_set(&mut registry.quarantined_unattached_bitmap, source_id);
        }
        epoch
    };
    let needs_bme = fresh_hw_fault
        || prev_bme_disabled
        || AttachmentRegistry::bitmap_get(&registry.bme_pending_unattached_bitmap, source_id);
    (bme_epoch, needs_bme)
}

/// Update quarantine metadata when the overflow walk revokes a `PRESENT`
/// hardware context entry (`P=1 -> P=0, FPD=1`).
///
/// Resets prior completion/BME flags and advances `bme_epoch` so subsequent
/// fault processing still logs the new fault and re-disables PCI Bus Mastering
/// instead of treating the now-`FPD=1` entry as already handled.
fn record_overflow_revoked_context(
    registry: &mut AttachmentRegistry,
    source_id: u16,
    hardware_domain: DomainId,
) {
    if registry.records.contains_key(&source_id) {
        let prev = registry.records.get(&source_id).map_or(0, |r| r.bme_epoch);
        let new_epoch = registry.alloc_bme_epoch_after(prev);
        let ownership_mismatch = {
            let record = registry.records.get_mut(&source_id).unwrap();
            let mismatch = record.domain_id != hardware_domain;
            record.state = AttachmentState::FaultQuarantined;
            record.bme_disabled = false;
            record.bme_sweep_pending = true;
            record.first_fault_logged = false;
            record.bme_epoch = new_epoch;
            mismatch
        };
        if ownership_mismatch {
            registry.mark_incomplete();
        }
        return;
    }

    registry.mark_incomplete();
    let _ =
        AttachmentRegistry::bitmap_clear(&mut registry.quarantined_unattached_bitmap, source_id);
    let _ =
        AttachmentRegistry::bitmap_clear(&mut registry.bme_disabled_unattached_bitmap, source_id);
    let _ = registry.upsert_unattached_quarantined(
        source_id,
        QuarantineInvalidation::GlobalBoth,
        true,
        true,
    );
}

/// Reset prior quarantine completion/BME metadata for every SID on `bus` when
/// an invalid root entry forces bus-wide root revocation during overflow or
/// per-SID fallback. When `retrying_bus_fallback` is true (a pure retry with
/// no fresh hardware fault), keep absent `DeviceNotFound` siblings retired
/// while still re-arming verified live devices (`bme_disabled == true`).
fn reset_quarantine_state_for_revoked_bus(
    registry: &mut AttachmentRegistry,
    bus: u8,
    retrying_bus_fallback: bool,
) {
    let bus_prefix = (bus as u16) << 8;
    let first_word = (bus as usize) * 4;
    for word in 0..4 {
        let prev_q = registry
            .quarantined_unattached_bitmap
            .get(first_word + word)
            .copied()
            .unwrap_or(0);
        let prev_bme = registry
            .bme_disabled_unattached_bitmap
            .get(first_word + word)
            .copied()
            .unwrap_or(0);
        if let Some(w) = registry
            .bme_pending_unattached_bitmap
            .get_mut(first_word + word)
        {
            *w |= if retrying_bus_fallback {
                prev_bme
            } else {
                prev_q | prev_bme
            };
        }
        if let Some(w) = registry
            .quarantined_unattached_bitmap
            .get_mut(first_word + word)
        {
            *w = 0;
        }
    }
    let mut next_epoch = registry.next_bme_epoch;
    for (&sid, record) in registry.records.iter_mut() {
        if (sid & 0xff00) == bus_prefix {
            let was_isolated = is_bme_sweepable_state(record.state);
            record.state = AttachmentState::FaultQuarantined;
            if !retrying_bus_fallback || !was_isolated || record.bme_disabled {
                record.bme_sweep_pending = true;
            }
            record.first_fault_logged = false;
            if next_epoch == record.bme_epoch
                || next_epoch == 0
                || next_epoch == UNATTACHED_RECHECK_BME_EPOCH
            {
                next_epoch = next_epoch.wrapping_add(1);
                if next_epoch == 0 || next_epoch == UNATTACHED_RECHECK_BME_EPOCH {
                    next_epoch = 1;
                }
            }
            record.bme_epoch = next_epoch;
            next_epoch = next_epoch.wrapping_add(1);
            if next_epoch == 0 || next_epoch == UNATTACHED_RECHECK_BME_EPOCH {
                next_epoch = 1;
            }
        }
    }
    for slot in registry.quarantined_unattached_sids.iter_mut().flatten() {
        if (slot.source_id & 0xff00) == bus_prefix {
            if next_epoch == slot.bme_epoch
                || next_epoch == 0
                || next_epoch == UNATTACHED_RECHECK_BME_EPOCH
            {
                next_epoch = next_epoch.wrapping_add(1);
                if next_epoch == 0 || next_epoch == UNATTACHED_RECHECK_BME_EPOCH {
                    next_epoch = 1;
                }
            }
            slot.bme_epoch = next_epoch;
            next_epoch = next_epoch.wrapping_add(1);
            if next_epoch == 0 || next_epoch == UNATTACHED_RECHECK_BME_EPOCH {
                next_epoch = 1;
            }
            if !retrying_bus_fallback
                || AttachmentRegistry::bitmap_get(
                    &registry.bme_disabled_unattached_bitmap,
                    slot.source_id,
                )
            {
                AttachmentRegistry::bitmap_set(
                    &mut registry.bme_pending_unattached_bitmap,
                    slot.source_id,
                );
            }
        }
    }
    registry.next_bme_epoch = next_epoch;
}

/// Re-arm background BME verification for every attached record and every
/// previously quarantined/disabled unattached SID when fault overflow loses
/// source identity, ensuring a device whose BME was re-enabled while
/// `P=0, FPD=1` cannot escape containment.
///
/// Preserves `bme_disabled` / `bme_disabled_unattached_bitmap` so the sweep
/// distinguishes first-time isolation (progress on completion) from steady-state
/// re-verification (progress only if BME actually transitioned `1 -> 0`),
/// preventing infinite fake progress while global invalidation keeps failing.
fn rearm_all_quarantined_bme_for_overflow(
    registry: &mut AttachmentRegistry,
    retrying_full_overflow: bool,
) {
    for record in registry.records.values_mut() {
        let was_isolated = is_bme_sweepable_state(record.state);
        record.state = AttachmentState::FaultQuarantined;
        if !retrying_full_overflow || !was_isolated || record.bme_disabled {
            record.bme_sweep_pending = true;
        }
    }
    for word_idx in 0..registry.bme_pending_unattached_bitmap.len() {
        let prev_bme = registry.bme_disabled_unattached_bitmap[word_idx];
        let rearm = if retrying_full_overflow {
            prev_bme
        } else {
            prev_bme | registry.quarantined_unattached_bitmap[word_idx]
        };
        registry.bme_pending_unattached_bitmap[word_idx] |= rearm;
    }
}

#[inline]
fn is_bme_sweepable_state(state: AttachmentState) -> bool {
    matches!(
        state,
        AttachmentState::FaultQuarantined | AttachmentState::Poisoned(_)
    )
}

/// Collect up to `out.len()` pending `(source_id, bme_epoch)` BME-disable
/// targets with `source_id as u32 >= min_sid`, sorted ascending by `source_id`.
///
/// Scans both attached `FaultQuarantined` records and the full 65536-bit
/// `bme_pending_unattached_bitmap` so >64 revoked unattached contexts can never
/// lose pending BME disables on ring eviction. Any evicted unattached SID
/// selected for this batch is re-registered in `quarantined_unattached_sids`
/// with an active `bme_epoch` before returning.
fn collect_pending_bme_targets(
    registry: &mut AttachmentRegistry,
    min_sid: u32,
    out: &mut [(u16, u64)],
) -> usize {
    if out.is_empty() || min_sid > u16::MAX as u32 {
        return 0;
    }
    fn insert_sorted(out: &mut [(u16, u64)], len: &mut usize, min_sid: u32, sid: u16, epoch: u64) {
        if (sid as u32) < min_sid {
            return;
        }
        let mut pos = 0usize;
        while pos < *len && out[pos].0 < sid {
            pos += 1;
        }
        if pos < *len && out[pos].0 == sid {
            return;
        }
        if *len < out.len() {
            let mut j = *len;
            while j > pos {
                out[j] = out[j - 1];
                j -= 1;
            }
            out[pos] = (sid, epoch);
            *len += 1;
        } else if pos < out.len() {
            let mut j = out.len() - 1;
            while j > pos {
                out[j] = out[j - 1];
                j -= 1;
            }
            out[pos] = (sid, epoch);
        }
    }

    let mut len = 0usize;
    for entry in registry.records.iter() {
        let (&sid, record) = entry;
        if is_bme_sweepable_state(record.state) && record.bme_sweep_pending && record.bme_epoch != 0
        {
            insert_sorted(out, &mut len, min_sid, sid, record.bme_epoch);
        }
    }

    let start_word = (min_sid as usize) >> 6;
    let first_bit = (min_sid as usize) & 63;
    for word_idx in start_word..registry.bme_pending_unattached_bitmap.len() {
        let mut word = registry.bme_pending_unattached_bitmap[word_idx];
        if word_idx == start_word && first_bit != 0 {
            word &= !0u64 << first_bit;
        }
        if word == 0 {
            continue;
        }
        let base_sid = (word_idx << 6) as u16;
        if len == out.len() && base_sid >= out[len - 1].0 {
            break;
        }
        while word != 0 {
            let tz = word.trailing_zeros() as u16;
            word &= word - 1;
            let sid = base_sid | tz;
            if len == out.len() && sid >= out[len - 1].0 {
                break;
            }
            if registry.records.contains_key(&sid) {
                continue;
            }
            let epoch = registry
                .find_unattached_quarantined(sid)
                .map_or(0, |e| e.bme_epoch);
            insert_sorted(out, &mut len, min_sid, sid, epoch);
        }
    }

    let mut i = 0usize;
    while i < len {
        if out[i].1 == 0 {
            let sid = out[i].0;
            let epoch = registry.upsert_unattached_quarantined_preserving(
                sid,
                QuarantineInvalidation::None,
                &out[..len],
            );
            out[i].1 = epoch;
        }
        i += 1;
    }
    len
}

/// Read-only check for whether any quarantined attached or unattached SID still
/// awaits PCI Bus Master Enable isolation in a background sweep (optionally
/// excluding `skip_sid` when the caller will handle `skip_sid` inline).
fn has_pending_bme_target_other_than(registry: &AttachmentRegistry, skip_sid: Option<u16>) -> bool {
    if registry.records.iter().any(|(&sid, record)| {
        skip_sid != Some(sid)
            && is_bme_sweepable_state(record.state)
            && record.bme_sweep_pending
            && record.bme_epoch != 0
    }) {
        return true;
    }
    for (word_idx, &pending_word) in registry.bme_pending_unattached_bitmap.iter().enumerate() {
        let mut word = pending_word;
        while word != 0 {
            let tz = word.trailing_zeros() as u16;
            word &= word - 1;
            let sid = ((word_idx << 6) as u16) | tz;
            if skip_sid != Some(sid) && !registry.records.contains_key(&sid) {
                return true;
            }
        }
    }
    false
}

fn has_any_pending_bme_target(registry: &AttachmentRegistry) -> bool {
    has_pending_bme_target_other_than(registry, None)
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

/// Decide whether a queued quarantine attempt with `!fresh_hw_fault` has
/// already been superseded by a clean detach or `Live` replacement attachment.
///
/// - Clean `Live` replacement with `pending_quarantine_inv == None`: returns
/// Returns `false` only for a late pre-attach `RootEntryNotPresent` /
/// `ContextEntryNotPresent` fault matching `attached_source_id` captured right
/// after `attach_device` completed context invalidation (so it cannot have been
/// generated by the newly published `PRESENT` context). All other faults remain
/// fresh and trigger full containment.
#[inline]
fn should_mark_fault_fresh_after_attach(attached_source_id: u16, record: &FaultRecord) -> bool {
    !(record.source_id == attached_source_id
        && matches!(
            record.fault_reason,
            crate::fault::FaultReason::RootEntryNotPresent
                | crate::fault::FaultReason::ContextEntryNotPresent
        ))
}

/// Decide whether a non-fresh (`!fresh_hw_fault`) quarantine work item has
/// already been retired by a clean attach, clean detach, or full-unit flush:
/// - Clean `Live` replacement attachment (`pending_quarantine_inv == None`) or
///   cleanly detached / already-flushed unattached SID (`has_pending_unattached
///   == false`): returns `Some(QuarantineWorkResult::LogOnlyRetired)` when
///   `has_pending_audit_log` is true so the fault's audit/console record is
///   never dropped, or `Some(QuarantineWorkResult::StaleRetired)` otherwise.
fn try_retire_stale_quarantine_retry(
    registry: &AttachmentRegistry,
    source_id: u16,
    fresh_hw_fault: bool,
    has_pending_audit_log: bool,
) -> Option<QuarantineWorkResult> {
    if fresh_hw_fault {
        return None;
    }
    if let Some(record) = registry.records.get(&source_id) {
        if record.state == AttachmentState::Live
            && record.pending_quarantine_inv == QuarantineInvalidation::None
        {
            return Some(if has_pending_audit_log {
                QuarantineWorkResult::LogOnlyRetired
            } else {
                QuarantineWorkResult::StaleRetired
            });
        }
        return None;
    }
    let has_pending_unattached = registry
        .find_unattached_quarantined(source_id)
        .is_some_and(|e| e.pending_inv != QuarantineInvalidation::None)
        || (AttachmentRegistry::bitmap_get(&registry.pending_inv_unattached_bitmap, source_id)
            && registry.overflow_quarantine_inv != QuarantineInvalidation::None);
    if !has_pending_unattached {
        return Some(if has_pending_audit_log {
            QuarantineWorkResult::LogOnlyRetired
        } else {
            QuarantineWorkResult::StaleRetired
        });
    }
    None
}

/// Update `registry` and decide the minimal sound cache invalidation for a
/// fault from `source_id` given the hardware context transition `outcome`.
///
/// - Fixes `iommu-4`: an unattached SID with `prev_domain == None` is NOT an
///   ownership mismatch and MUST leave `registry.complete` intact.
/// - Fixes `iommu-3`: a repeat fault from an already-quarantined SID with no
///   present context requires zero cache invalidations.
fn plan_fault_quarantine_with_fresh(
    registry: &mut AttachmentRegistry,
    source_id: u16,
    outcome: QuarantinedContextOutcome,
    fresh_hw_fault: bool,
) -> QuarantinePlan {
    if registry.records.contains_key(&source_id) {
        let already_quarantined = registry
            .records
            .get(&source_id)
            .is_some_and(|r| r.state == AttachmentState::FaultQuarantined);
        let already_isolated = registry
            .records
            .get(&source_id)
            .is_some_and(|r| is_bme_sweepable_state(r.state));
        let fresh_epoch = if already_isolated
            && (outcome.prev_domain.is_some() || (outcome.fpd_written && fresh_hw_fault))
        {
            let prev = registry.records.get(&source_id).map_or(0, |r| r.bme_epoch);
            Some(registry.alloc_bme_epoch_after(prev))
        } else {
            None
        };
        let record = registry.records.get_mut(&source_id).unwrap();
        let ownership_mismatch = outcome
            .prev_domain
            .is_some_and(|domain| domain != record.domain_id);
        record.state = AttachmentState::FaultQuarantined;
        let retrying_same_inv =
            !fresh_hw_fault && already_isolated && outcome.prev_domain.is_none();
        if let Some(new_epoch) = fresh_epoch {
            // A present or FPD=0 hardware context reappeared for an already
            // quarantined attachment: reset prior completion/BME flags and
            // advance `bme_epoch` so BME is re-disabled and any retry after a
            // failed invalidation still reports `NewlyQuarantined`.
            record.bme_disabled = false;
            record.bme_sweep_pending = true;
            record.first_fault_logged = false;
            record.bme_epoch = new_epoch;
        }
        if !retrying_same_inv && (fresh_hw_fault || !record.bme_disabled) {
            record.bme_sweep_pending = true;
        }
        // Verify/re-disable BME on live faults and live devices, while keeping
        // pure invalidation retries (`retrying_same_inv`) whose absent function
        // was already retired by `DeviceNotFound`/`PermissionDenied` from
        // touching a different PCI function that later appears at this SID.
        let needs_bme_disable =
            !retrying_same_inv || record.bme_sweep_pending || record.bme_disabled;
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
        // genuine ownership mismatch -> fail closed, mark incomplete, and clear
        // any prior unattached completion/BME bits so retries after a failed
        // GlobalBoth invalidation still log and re-disable BME.
        registry.mark_incomplete();
        let _ = AttachmentRegistry::bitmap_clear(
            &mut registry.quarantined_unattached_bitmap,
            source_id,
        );
        let _ = AttachmentRegistry::bitmap_clear(
            &mut registry.bme_disabled_unattached_bitmap,
            source_id,
        );
        let bme_epoch = registry.upsert_unattached_quarantined(
            source_id,
            QuarantineInvalidation::GlobalBoth,
            true,
            true,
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
    if outcome.fpd_written && fresh_hw_fault {
        // Hardware transitioned from FPD=0 -> FPD=1 on a fresh fault; treat as
        // a fresh quarantine pass so logging and BME isolation run cleanly.
        let _ = AttachmentRegistry::bitmap_clear(
            &mut registry.quarantined_unattached_bitmap,
            source_id,
        );
        let _ = AttachmentRegistry::bitmap_clear(
            &mut registry.bme_disabled_unattached_bitmap,
            source_id,
        );
    }
    let existing = registry.find_unattached_quarantined(source_id);
    let already_logged =
        AttachmentRegistry::bitmap_get(&registry.quarantined_unattached_bitmap, source_id);
    let prev_bme_disabled =
        AttachmentRegistry::bitmap_get(&registry.bme_disabled_unattached_bitmap, source_id);
    let prev_inv = existing.map_or(QuarantineInvalidation::None, |e| e.pending_inv);
    let overflow_inv =
        if AttachmentRegistry::bitmap_get(&registry.pending_inv_unattached_bitmap, source_id) {
            registry.overflow_quarantine_inv
        } else {
            QuarantineInvalidation::None
        };
    let step_inv = if outcome.fpd_written {
        QuarantineInvalidation::ContextGlobalOnly
    } else {
        QuarantineInvalidation::None
    };
    let invalidation = merge_quarantine_invalidation(
        merge_quarantine_invalidation(prev_inv, overflow_inv),
        step_inv,
    );
    if already_logged && prev_bme_disabled && invalidation == QuarantineInvalidation::None {
        // Already quarantined with no pending cache invalidation: exit early
        // with zero ring churn and zero invalidations, while still verifying
        // BME via `UNATTACHED_RECHECK_BME_EPOCH` in case bus mastering was
        // re-enabled while the context stayed `P=0, FPD=1`.
        return QuarantinePlan {
            disposition: QuarantineDisposition::AlreadyQuarantined,
            invalidation: QuarantineInvalidation::None,
            ownership_mismatch: false,
            needs_bme_disable: true,
            bme_epoch: UNATTACHED_RECHECK_BME_EPOCH,
        };
    }
    let already_tracked_unattached = existing.is_some()
        || already_logged
        || AttachmentRegistry::bitmap_get(&registry.pending_inv_unattached_bitmap, source_id);
    let retrying_same_inv = !fresh_hw_fault && already_tracked_unattached;
    let bme_epoch = registry.upsert_unattached_quarantined(
        source_id,
        invalidation,
        outcome.fpd_written && fresh_hw_fault,
        !retrying_same_inv,
    );
    let needs_bme_disable = !retrying_same_inv
        || AttachmentRegistry::bitmap_get(&registry.bme_pending_unattached_bitmap, source_id)
        || prev_bme_disabled;
    QuarantinePlan {
        disposition: if already_logged {
            QuarantineDisposition::AlreadyQuarantined
        } else {
            QuarantineDisposition::NewlyQuarantined
        },
        invalidation,
        ownership_mismatch: false,
        needs_bme_disable,
        bme_epoch,
    }
}

#[cfg(test)]
fn plan_fault_quarantine(
    registry: &mut AttachmentRegistry,
    source_id: u16,
    outcome: QuarantinedContextOutcome,
) -> QuarantinePlan {
    plan_fault_quarantine_with_fresh(registry, source_id, outcome, false)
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
    /// Set only on a persistent hardware overflow (`mark_overflow`)
    /// and cleared by `quarantine_all_fault_contexts`, distinguishing a brand-new
    /// overflow from a retry queued by `requeue_overflow_retry`.
    fresh_overflow: AtomicBool,
    work_pending: AtomicBool,
    /// Serializes the hardware-capture producer against process-context
    /// completion. IRQ capture never waits: while drain owns the pipeline the
    /// FRCD F bits remain the durable queue and are retried on the next tick.
    pipeline_claim: AtomicBool,
    recapture_needed: AtomicBool,
    interrupt_masked: AtomicBool,
    cursor: AtomicU32,
    /// Boot-allocated exact 65536-bit per-SID bitmap set on every hardware
    /// fault `publish()` and consumed by `quarantine_fault_source` so pure
    /// invalidation retries never re-probe `DeviceNotFound` SIDs while a fresh
    /// hardware fault from THAT exact SID always re-arms BME isolation.
    fresh_fault: alloc::vec::Vec<AtomicU64>,
    /// Boot-allocated exact 65536-bit per-SID bitmap set on every hardware
    /// fault `publish()` and cleared only when `quarantine_fault_source`
    /// succeeds or retires the fault into audit logging. Survives attach,
    /// attach-then-detach, and full-unit overflow flushes so no fault audit
    /// record is ever silently dropped.
    pending_audit_log: alloc::vec::Vec<AtomicU64>,
}

impl PendingFaultQueue {
    fn try_new() -> Result<Self, VtdError> {
        let mut fresh_fault = alloc::vec::Vec::new();
        fresh_fault
            .try_reserve_exact(FAULT_SOURCE_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        for _ in 0..FAULT_SOURCE_WORDS {
            fresh_fault.push(AtomicU64::new(0));
        }
        let mut pending_audit_log = alloc::vec::Vec::new();
        pending_audit_log
            .try_reserve_exact(FAULT_SOURCE_WORDS)
            .map_err(|_| VtdError::HardwareInitFailed)?;
        for _ in 0..FAULT_SOURCE_WORDS {
            pending_audit_log.push(AtomicU64::new(0));
        }
        Ok(Self {
            claimed: [const { AtomicU64::new(0) }; FAULT_SOURCE_WORDS],
            pending: [const { AtomicU64::new(0) }; FAULT_SOURCE_WORDS],
            details: [const { PendingFaultDetail::new() }; FAULT_DETAIL_SLOTS],
            overflow: AtomicBool::new(false),
            fresh_overflow: AtomicBool::new(false),
            work_pending: AtomicBool::new(false),
            pipeline_claim: AtomicBool::new(false),
            recapture_needed: AtomicBool::new(false),
            interrupt_masked: AtomicBool::new(false),
            cursor: AtomicU32::new(0),
            fresh_fault,
            pending_audit_log,
        })
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::try_new().expect("allocate 65536-bit fresh fault bitmap")
    }

    fn take_fresh_fault(&self, source_id: u16) -> bool {
        let (word, bit) = Self::source_word(source_id);
        self.fresh_fault
            .get(word)
            .is_some_and(|w| (w.fetch_and(!bit, Ordering::AcqRel) & bit) != 0)
    }

    /// Atomically extract any pending fault detail for `source_id`, clear its
    /// queue ownership (`pending`, `claimed`, detail slot, `fresh_fault`, and
    /// `pending_audit_log`), and return `Some(detail)` when an audit record was
    /// owed. Caller must hold `pipeline_claim`.
    fn retire_source_for_lifecycle(&self, source_id: u16) -> Option<Option<FaultRecord>> {
        let _ = self.take_fresh_fault(source_id);
        let had_audit = self.take_pending_audit_log(source_id);
        let detail = if had_audit {
            self.detail(source_id)
        } else {
            None
        };
        let (word, bit) = Self::source_word(source_id);
        self.pending[word].fetch_and(!bit, Ordering::AcqRel);
        self.complete(source_id);
        if had_audit {
            Some(detail)
        } else {
            None
        }
    }

    fn has_pending_audit_log(&self, source_id: u16) -> bool {
        let (word, bit) = Self::source_word(source_id);
        self.pending_audit_log
            .get(word)
            .is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
    }

    fn take_pending_audit_log(&self, source_id: u16) -> bool {
        let (word, bit) = Self::source_word(source_id);
        self.pending_audit_log
            .get(word)
            .is_some_and(|w| (w.fetch_and(!bit, Ordering::AcqRel) & bit) != 0)
    }

    /// Consume `pending_audit_log` for `source_id` on a failed quarantine pass
    /// and unconditionally release any held detail slot for `source_id` so
    /// persistently failing SIDs neither re-audit stale details nor pin slots
    /// in the shared detail pool.
    fn take_pending_audit_log_and_release_detail(&self, source_id: u16) -> bool {
        let was_pending = self.take_pending_audit_log(source_id);
        let ready_state = u32::from(source_id) + FAULT_SLOT_READY_BASE;
        for slot in &self.details {
            if slot.state.load(Ordering::Acquire) == ready_state {
                slot.state.store(FAULT_SLOT_EMPTY, Ordering::Release);
                break;
            }
        }
        was_pending
    }

    #[inline]
    fn source_word(source_id: u16) -> (usize, u64) {
        let source = usize::from(source_id);
        (source / 64, 1u64 << (source % 64))
    }

    fn publish(&self, record: FaultRecord, lo: u64, hi: u64) {
        let (word, bit) = Self::source_word(record.source_id);
        if let Some(w) = self.fresh_fault.get(word) {
            w.fetch_or(bit, Ordering::Release);
        }
        let ready_state = u32::from(record.source_id) + FAULT_SLOT_READY_BASE;
        if self.claimed[word].fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            // Capture and drain share `pipeline_claim`, so completion cannot run
            // concurrently. Repeated SIDs within one hardware scan or while an
            // isolation transaction is still retrying coalesce into the
            // already-owned transaction without re-arming `pending_audit_log`
            // or consuming additional detail slots.
            self.pending[word].fetch_or(bit, Ordering::Release);
            self.work_pending.store(true, Ordering::Release);
            return;
        }
        if let Some(w) = self.pending_audit_log.get(word) {
            w.fetch_or(bit, Ordering::Release);
        }

        // Raw diagnostics are best effort. The bitmap always owns the SID.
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
                break;
            }
        }
        self.pending[word].fetch_or(bit, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn mark_overflow(&self) {
        self.fresh_overflow.store(true, Ordering::Release);
        self.overflow.store(true, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn requeue_overflow_retry(&self) {
        self.overflow.store(true, Ordering::Release);
        self.work_pending.store(true, Ordering::Release);
    }

    fn take_fresh_overflow(&self) -> bool {
        self.fresh_overflow.swap(false, Ordering::AcqRel)
    }

    fn has_overflow(&self) -> bool {
        self.overflow.load(Ordering::Acquire)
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
}

struct FaultPipelineGuard<'a> {
    queue: &'a PendingFaultQueue,
}

impl Drop for FaultPipelineGuard<'_> {
    fn drop(&mut self) {
        self.queue.release_capture();
    }
}

impl PendingFaultQueue {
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

fn select_unmap_invalidation(
    cap: u64,
    domain_id: DomainId,
    ranges: &[(u64, usize)],
) -> Option<CacheInvalidation> {
    match ranges {
        [] => None,
        &[(iova, size)] => Some(select_iotlb_invalidation(cap, domain_id, iova, size)),
        _ => Some(CacheInvalidation::IotlbDomain(domain_id)),
    }
}

struct QueuedInvalidationQueue {
    phys: u64,
    virt: *mut QiDescriptor,
    tail: u16,
    status: *mut u32,
    marker: u32,
    #[cfg(test)]
    _drop_probe: Option<Arc<()>>,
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

fn start_detach(
    record: &mut AttachmentRecord,
    after_reset: bool,
) -> IommuResult<(AttachmentState, bool, bool)> {
    let previous = record.state;
    if after_reset
        && !matches!(
            previous,
            AttachmentState::FaultQuarantined
                | AttachmentState::Poisoned(ContextDisposition::ResetClearedNeedsFlush)
        )
    {
        return Err(IommuError::DeviceNotAttached);
    }
    let (next, already_cleared) =
        begin_detach_state(previous).ok_or(IommuError::HardwareInitFailed)?;
    record.state = next;
    Ok((previous, already_cleared, record.fpd_flush_pending))
}

fn begin_detach_state(state: AttachmentState) -> Option<(AttachmentState, bool)> {
    match state {
        AttachmentState::Live | AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown) => {
            Some((AttachmentState::DetachingPresent, false))
        }
        AttachmentState::Poisoned(
            ContextDisposition::ClearedNeedsFlush | ContextDisposition::ResetClearedNeedsFlush,
        ) => Some((AttachmentState::DetachingCleared, true)),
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

fn detach_completion_state_for(
    context_ok: bool,
    iotlb_ok: bool,
    after_reset: bool,
) -> Option<AttachmentState> {
    if context_ok && iotlb_ok {
        None
    } else if after_reset {
        Some(AttachmentState::Poisoned(
            ContextDisposition::ResetClearedNeedsFlush,
        ))
    } else {
        Some(AttachmentState::Poisoned(
            ContextDisposition::ClearedNeedsFlush,
        ))
    }
}

#[cfg(test)]
fn detach_completion_state(context_ok: bool, iotlb_ok: bool) -> Option<AttachmentState> {
    detach_completion_state_for(context_ok, iotlb_ok, false)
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

fn sync_new_mapping(
    cap: u64,
    invalidate: impl FnOnce() -> IommuResult<()>,
    flush_write_buffer: impl FnOnce() -> IommuResult<()>,
) -> IommuResult<()> {
    if cap & CAP_CM != 0 {
        invalidate()
    } else if cap & CAP_RWBF != 0 {
        flush_write_buffer()
    } else {
        Ok(())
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

    /// True iff `include_pci_all` is set or every PCI-DMA scope in the DRHD
    /// resolved cleanly during construction. When false, takeover refuses to
    /// disable active translation because software cannot prove all scoped
    /// endpoints had bus mastering cleared.
    device_scopes_complete: bool,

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
    /// Lock-free QI wait-completion state read by terminal `shutdown()` when
    /// `qi_queue` may be held by a halted peer CPU. `qi_status_ptr` is null
    /// until this driver allocates and publishes its own queue.
    qi_status_ptr: AtomicPtr<u32>,
    qi_prev_tail: AtomicU16,
    qi_expected_tail: AtomicU16,
    qi_expected_marker: AtomicU32,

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

    /// Pending PCI Bus Master Enable retry for already-quarantined devices.
    /// Kept separate from `pending_faults` so transient BME failures retry ONLY
    /// BME disable on still-quarantined records without re-running context
    /// revocation against replacement or newly attached devices.
    bme_retry_pending: AtomicBool,

    /// Next Source ID cursor (`0..=65535`) for bounded per-pass BME sweeps so
    /// large batches make fair forward progress across passes without starving
    /// mandatory fault-context revocation.
    bme_retry_cursor: core::sync::atomic::AtomicU32,

    /// Serializes complete IOTLB, CCMD, and GCMD
    /// command/acknowledgement transactions so one completion cannot satisfy a
    /// competing submitter and pending GCMD commands cannot clobber each other.
    cmd_lock: Mutex<()>,

    /// Lock-free crash-visible GCMD transaction state (Intel VT-d §6.9).
    /// `gcmd_in_flight` is true while a CPU is between writing `GCMD` and
    /// observing its `GSTS` acknowledgement; `gcmd_ambiguous` latches true if
    /// any GCMD acknowledgement timed out. Terminal `shutdown()` refuses to
    /// issue new GCMD writes or report verified quiescence if either is set.
    gcmd_in_flight: AtomicBool,
    gcmd_ambiguous: AtomicBool,

    /// Armed at boot once kexec preflight proves this unit's nonzero PCI segment
    /// has full permanent ECAM coverage (`0..=255`) so `quiesce_pci_bus_masters()`
    /// stops all DMA on `self.segment` before terminal VT-d shutdown runs.
    pub(crate) ecam_segment_quiesceable: AtomicBool,

    /// Whole-heap charge for the production `Arc<VtdUnit>` allocation.
    _arc_heap_charge: Option<HeapCharge>,
}

impl Drop for VtdUnit {
    fn drop(&mut self) {
        // A timeout can retire late, even if GSTS currently reads as idle.
        // The register mapping is still owned here, before field destructors run.
        const ACTIVE: u32 = GSTS_TES | GSTS_RTPS | GSTS_IRES | GSTS_IRTPS | GSTS_QIES;
        let uncertain = self.translation_enabled.load(Ordering::Acquire)
            || self.root_pointer_loaded.load(Ordering::Acquire)
            || self.root_pointer_poisoned.load(Ordering::Acquire)
            || self.ir_poisoned.load(Ordering::Acquire)
            || self.qi_poisoned.load(Ordering::Acquire)
            || self.cache_poisoned.load(Ordering::Acquire)
            || self.gcmd_in_flight.load(Ordering::Acquire)
            || self.gcmd_ambiguous.load(Ordering::Acquire)
            || self.qi_expected_tail.load(Ordering::Acquire) != QI_NO_INFLIGHT_TAIL;
        if !uncertain
            && self.reg_base != 0
            && self.reg_base == self._register_mapping.virt_base
            && self._register_mapping.mapped_bytes >= VTD_REG_GSTS + size_of::<u32>()
            // SAFETY: the live mapping covers GSTS and Drop has exclusive ownership.
            && unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & ACTIVE == 0
        {
            return;
        }

        // No proof of quiescence. Retain exactly the DMA owners, including
        // every SLPT root, while allowing ordinary registry storage to drop.
        core::mem::forget(self.qi_queue.get_mut().take());
        core::mem::forget(self.ir_table.get_mut().take());
        for record in self.attached_devices.get_mut().records.values_mut() {
            core::mem::forget(record.domain.take());
        }
    }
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
    pub(crate) fn new(drhd: &DrhdEntry) -> Result<Self, VtdError> {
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
        // and walking multi-hop bridge hierarchies). Track whether every
        // PCI-DMA scope resolved cleanly so takeover never disables active
        // translation over an unresolved hardware scope.
        let segment = drhd.segment();
        let mut device_scopes = AdmittedVec::new(HeapClass::Device);
        device_scopes
            .try_reserve_exact(drhd.device_scopes().len())
            .map_err(|_| VtdError::HardwareInitFailed)?;
        let mut device_scopes_complete = true;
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
                    } else {
                        device_scopes_complete = false;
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
                    } else {
                        device_scopes_complete = false;
                    }
                }
                crate::dmar::DeviceScopeType::AcpiNamespace => {
                    device_scopes_complete = false;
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
            device_scopes_complete: drhd.include_pci_all() || device_scopes_complete,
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
            qi_status_ptr: AtomicPtr::new(ptr::null_mut()),
            qi_prev_tail: AtomicU16::new(0),
            qi_expected_tail: AtomicU16::new(QI_NO_INFLIGHT_TAIL),
            qi_expected_marker: AtomicU32::new(0),
            attached_devices: Mutex::new(AttachmentRegistry::try_new()?),
            cache_poisoned: AtomicBool::new(false),
            iotlb_offset,
            fault_offset,
            pending_faults: PendingFaultQueue::try_new()?,
            bme_retry_pending: AtomicBool::new(false),
            bme_retry_cursor: core::sync::atomic::AtomicU32::new(0),
            cmd_lock: Mutex::new(()),
            gcmd_in_flight: AtomicBool::new(false),
            gcmd_ambiguous: AtomicBool::new(false),
            ecam_segment_quiesceable: AtomicBool::new(false),
            _arc_heap_charge: None,
        })
    }

    pub(crate) fn try_new_arc(drhd: &DrhdEntry) -> Result<Arc<Self>, VtdError> {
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

    /// Record that boot preflight verified permanent full-bus ECAM coverage for
    /// this nonzero PCI segment, so terminal kexec `shutdown()` (called strictly
    /// after `quiesce_pci_bus_masters()` succeeds) may disable translation/IR.
    #[inline]
    pub(crate) fn allow_kexec_nonzero_segment_shutdown(&self) {
        self.ecam_segment_quiesceable.store(true, Ordering::Release);
    }

    /// True if a prior GCMD command timed out ambiguously (VT-d §6.9).
    #[inline]
    pub(crate) fn is_gcmd_ambiguous(&self) -> bool {
        self.gcmd_ambiguous.load(Ordering::Acquire)
    }

    /// True if hardware reports Queued Invalidation active (`GSTS.QIES`) while
    /// this driver does not own the QI status page (e.g., inherited QI after a
    /// failed takeover), which would force terminal `shutdown()` to fail.
    #[inline]
    pub(crate) fn has_unowned_active_qi(&self) -> bool {
        let status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        (status & GSTS_QIES) != 0 && self.qi_status_ptr.load(Ordering::Acquire).is_null()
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

        // Intel VT-d §6.5.2: ensure any inherited register-based invalidation
        // requests have completed before enabling Queued Invalidation.
        if !self.requires_queued_invalidation()
            && (self.wait_context_idle().is_err() || self.wait_iotlb_idle().is_err())
        {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(VtdError::HardwareTimeout);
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
        let status_ptr = (virt.as_u64() + QI_QUEUE_BYTES as u64) as *mut u32;
        *slot = Some(QueuedInvalidationQueue {
            phys,
            virt: virt.as_mut_ptr::<QiDescriptor>(),
            tail: 0,
            status: status_ptr,
            marker: 0,
            #[cfg(test)]
            _drop_probe: None,
        });
        // Publish crash-readable QI status storage before enabling QIE so
        // terminal shutdown can distinguish a driver-owned queue from an
        // inherited queue and verify wait-descriptor completion lock-free.
        self.qi_prev_tail.store(0, Ordering::Relaxed);
        self.qi_expected_marker.store(0, Ordering::Relaxed);
        self.qi_expected_tail
            .store(QI_NO_INFLIGHT_TAIL, Ordering::Relaxed);
        self.qi_status_ptr.store(status_ptr, Ordering::Release);

        // Intel VT-d §6.5.2: initialize IQT to 0 before programming IQA, then enable QIE.
        core::sync::atomic::fence(Ordering::SeqCst);
        unsafe {
            Self::write_reg64(self.reg_base, VTD_REG_IQT, 0);
            Self::write_reg64(self.reg_base, VTD_REG_IQA, phys);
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
        let prev_tail = queue.tail;
        // Clear any prior in-flight expectation before zeroing status so a peer
        // halted before writing IQT leaves shutdown seeing no in-flight marker.
        self.qi_expected_tail
            .store(QI_NO_INFLIGHT_TAIL, Ordering::Release);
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
        self.qi_prev_tail.store(prev_tail, Ordering::Relaxed);
        self.qi_expected_marker
            .store(queue.marker, Ordering::Relaxed);
        self.qi_expected_tail.store(next, Ordering::Release);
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
        if completed {
            self.qi_expected_tail
                .store(QI_NO_INFLIGHT_TAIL, Ordering::Release);
        }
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
        if let Some(queue) = slot.as_mut() {
            // submit_qi_locked checks GSTS.QIES under these same locks.
            return self.submit_qi_locked(queue, request.descriptor());
        }
        if self.requires_queued_invalidation()
            || unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) } & GSTS_QIES != 0
        {
            self.qi_poisoned.store(true, Ordering::Release);
            return Err(IommuError::HardwareInitFailed);
        }
        match request {
            CacheInvalidation::ContextDevice { .. } | CacheInvalidation::ContextGlobal => {
                self.wait_context_idle()?;
                self.wait_iotlb_idle()?;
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
                self.wait_context_complete(request)
            }
            CacheInvalidation::IotlbPage {
                domain_id,
                iova,
                addr_mask,
            } => {
                self.wait_context_idle()?;
                self.wait_iotlb_idle()?;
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
                self.wait_iotlb_complete(request)
            }
            CacheInvalidation::IotlbDomain(_) | CacheInvalidation::IotlbGlobal => {
                self.wait_context_idle()?;
                self.wait_iotlb_idle()?;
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
                self.wait_iotlb_complete(request)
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

    fn preserve_detach_bme_retry_on_poison(
        &self,
        source_id: u16,
        bus_master_disabled: bool,
        permanent_bme_error: bool,
    ) {
        let mut devices = self.attached_devices.lock();
        let prev_epoch = match devices.records.get(&source_id) {
            Some(record) if is_bme_sweepable_state(record.state) => record.bme_epoch,
            _ => return,
        };
        let retired_epoch = if bus_master_disabled || permanent_bme_error {
            Some(devices.alloc_bme_epoch_after(prev_epoch))
        } else {
            None
        };
        if let Some(record) = devices.records.get_mut(&source_id) {
            if !is_bme_sweepable_state(record.state) {
                return;
            }
            if bus_master_disabled {
                record.bme_disabled = true;
                record.bme_sweep_pending = false;
                if let Some(epoch) = retired_epoch {
                    record.bme_epoch = epoch;
                }
            } else if permanent_bme_error {
                // Device is absent (`DeviceNotFound`) or on a non-zero segment
                // (`PermissionDenied`): retire any stale pending BME sweep and
                // advance `bme_epoch` so in-flight sweep targets or queued
                // invalidation retries cannot disable a replacement function.
                record.bme_disabled = false;
                record.bme_sweep_pending = false;
                if let Some(epoch) = retired_epoch {
                    record.bme_epoch = epoch;
                }
            } else {
                record.bme_sweep_pending = true;
                drop(devices);
                self.mark_bme_retry_pending();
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

    /// Check platform requirements before changing any unit's hardware.
    pub(crate) fn preflight_interrupt_remapping(&self, required: bool) -> Result<(), VtdError> {
        if self.ir_poisoned.load(Ordering::Acquire) || self.qi_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        if (required && !self.supports_interrupt_remapping())
            || ((self.supports_interrupt_remapping() || self.requires_queued_invalidation())
                && !self.supports_qi())
        {
            return Err(VtdError::MissingCapability);
        }
        if self.supports_qi()
            && unsafe { Self::read_reg32(self.reg_base, VTD_REG_FSTS) } & QI_ERROR_MASK != 0
        {
            return Err(VtdError::HardwareInitFailed);
        }
        Ok(())
    }

    fn owned_qi_quiescent(&self) -> bool {
        let status_ptr = self.qi_status_ptr.load(Ordering::Acquire);
        if status_ptr.is_null() {
            // Queue was not allocated by this driver (e.g. inherited active QI
            // before takeover); completion of its final wait descriptor cannot
            // be proven without owning its status storage (Intel VT-d §6.5.2).
            return false;
        }
        let expected_tail = self.qi_expected_tail.load(Ordering::Acquire);
        let prev_tail = self.qi_prev_tail.load(Ordering::Acquire);
        let expected_marker = self.qi_expected_marker.load(Ordering::Acquire);
        poll_until_budget(QI_COMPLETION_POLL_LIMIT, || unsafe {
            if Self::read_reg32(self.reg_base, VTD_REG_FSTS) & QI_ERROR_MASK != 0 {
                return Some(false);
            }
            let Some(iqh) = qi_decode_pointer(Self::read_reg64(self.reg_base, VTD_REG_IQH)) else {
                return Some(false);
            };
            let Some(iqt) = qi_decode_pointer(Self::read_reg64(self.reg_base, VTD_REG_IQT)) else {
                return Some(false);
            };
            let done = if expected_tail != QI_NO_INFLIGHT_TAIL {
                if iqt == expected_tail {
                    iqh == iqt && read_volatile(status_ptr) == expected_marker
                } else if iqt == prev_tail {
                    // Peer halted before writing IQT; prior submission already completed.
                    iqh == iqt
                } else {
                    return Some(false);
                }
            } else {
                iqh == iqt
            };
            if !done {
                return None;
            }
            // Re-check QI error flags after observing completion so a late
            // fault cannot slip past quiescence.
            if Self::read_reg32(self.reg_base, VTD_REG_FSTS) & QI_ERROR_MASK != 0 {
                return Some(false);
            }
            Some(true)
        })
    }

    fn quiesce_hardware(&self, status: u32, mode: Handoff) -> Result<(), VtdError> {
        quiesce_engines(
            status,
            mode,
            || match mode {
                // Intel VT-d §6.5.2 requires both an empty queue and completion
                // of the final invalidation wait descriptor before disabling QI.
                // Inherited active QI cannot prove wait completion without
                // owning the previous OS's queue/status storage, so fail closed.
                Handoff::Takeover => false,
                Handoff::Shutdown => self.owned_qi_quiescent(),
            },
            |desired, ack| {
                if self.gcmd_ambiguous.load(Ordering::Acquire) {
                    return Err(VtdError::HardwareTimeout);
                }
                self.gcmd_in_flight.store(true, Ordering::Release);
                core::sync::atomic::fence(Ordering::SeqCst);
                unsafe { Self::write_reg32(self.reg_base, VTD_REG_GCMD, desired) };
                #[cfg(test)]
                if self._register_mapping.phys_base == 0 {
                    // Hosted handoff fixture uses RAM instead of a mapped device.
                    unsafe { Self::write_reg32(self.reg_base, VTD_REG_GSTS, desired) };
                }
                let result = self.wait_status_clear(ack);
                if result.is_err() {
                    self.gcmd_ambiguous.store(true, Ordering::Release);
                }
                self.gcmd_in_flight.store(false, Ordering::Release);
                result
            },
        )
    }

    /// Program the legacy (`TTM = 00b`) root-table pointer via `RTADDR` and
    /// `GCMD.SRTP`, waiting for `GSTS.RTPS`. Caller must hold `cmd_lock` (or
    /// execute exclusively during single-threaded boot takeover) with `TE == 0`.
    fn load_legacy_root_pointer_locked(&self, root_phys: u64) -> Result<(), VtdError> {
        if self.root_pointer_poisoned.load(Ordering::Acquire) {
            return Err(VtdError::HardwareInitFailed);
        }
        unsafe {
            Self::write_reg64(self.reg_base, VTD_REG_RTADDR, root_phys);
        }
        if let Err(error) =
            self.write_gcmd_and_wait_locked(GcmdUpdate::Set(GCMD_SRTP), GcmdAck::Set(GSTS_RTPS))
        {
            self.root_pointer_poisoned.store(true, Ordering::Release);
            return Err(error);
        }
        self.root_pointer_loaded.store(true, Ordering::Release);
        Ok(())
    }

    /// Drain and clear any primary fault records and `FSTS.PFO` left over from
    /// firmware or a previous kexec'd kernel while delivery is masked and
    /// `TE == 0`, without publishing them into the new kernel's quarantine queue.
    fn drain_inherited_primary_faults(&self) -> Result<(), VtdError> {
        let mut overflow = false;
        let summary = unsafe {
            crate::fault::capture_fault_records_mmio(
                self.reg_base,
                self.fault_offset,
                self.num_fault_regs(),
                |_, _, _| {},
                || overflow = true,
            )
        };
        let fsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_FSTS) };
        if summary.incomplete
            || summary.overflow
            || overflow
            || (fsts & (crate::fault::FSTS_PFO | crate::fault::FSTS_PPF)) != 0
        {
            return Err(VtdError::HardwareInitFailed);
        }
        Ok(())
    }

    fn handles_any_function_on_slot(&self, bus: u8, dev: u8) -> bool {
        if self.segment != 0 {
            return false;
        }
        if self.include_pci_all {
            return true;
        }
        (0..8u8).any(|func| self.handles_device(&PciDeviceId::from_bdf(bus, dev, func)))
    }

    fn pci_slot_max_functions(bus: u8, dev: u8) -> Option<u8> {
        let probe = || -> Option<u8> {
            let _pci_lock = crate::PCI_CONFIG_LOCK.lock();
            let id0 = crate::pci_cfg_read32(bus, dev, 0, 0x00);
            if (id0 & 0xFFFF) as u16 == crate::PCI_VENDOR_INVALID {
                return None;
            }
            let hdr0 = crate::pci_cfg_read32(bus, dev, 0, 0x0C);
            if ((hdr0 >> 16) & 0x80) != 0 {
                Some(8)
            } else {
                Some(1)
            }
        };
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::without_interrupts(probe)
        }
        #[cfg(not(target_os = "none"))]
        {
            probe()
        }
    }

    /// Boot only, before any table or queue is installed by this driver.
    /// Quiesces inherited hardware engines, switches any inherited scalable or
    /// abort-DMA `RTADDR.TTM` back to legacy mode before 128-bit QI setup, and
    /// clears inherited primary fault records before runtime publication.
    pub(crate) fn take_over(&self) -> Result<(), VtdError> {
        let status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        // Intel VT-d §6.5.2: inherited active QI cannot prove completion of its
        // final wait descriptor without owning the previous OS's queue memory.
        if status & GSTS_QIES != 0 {
            return Err(VtdError::HardwareInitFailed);
        }
        // Never open a DMA bypass window for a still-running firmware device.
        // Legacy PCI config access cannot verify nonzero segments, and
        // unresolved DRHD PCI scopes cannot prove complete endpoint quiescence.
        if status & (GSTS_TES | GSTS_IRES) != 0 {
            if self.segment != 0 || (!self.include_pci_all && !self.device_scopes_complete) {
                return Err(VtdError::HardwareInitFailed);
            }
            for bus in 0..=255u8 {
                for dev in 0..32u8 {
                    if !self.handles_any_function_on_slot(bus, dev) {
                        continue;
                    }
                    let Some(max_func) = Self::pci_slot_max_functions(bus, dev) else {
                        continue;
                    };
                    for func in 0..max_func {
                        let device = PciDeviceId::from_bdf(bus, dev, func);
                        if self.handles_device(&device) {
                            match self.disable_bus_mastering_inner(&device, true) {
                                Ok(_) | Err(IommuError::DeviceNotFound) => {}
                                Err(_) => return Err(VtdError::HardwareInitFailed),
                            }
                        }
                    }
                }
            }
        }
        // Intel VT-d §6.9: ensure any inherited write-buffer flush or
        // register-based invalidation completes before issuing GCMD updates.
        if status & GSTS_WBFS != 0 {
            self.wait_status_clear(GSTS_WBFS)?;
        }
        if !self.requires_queued_invalidation()
            && (self.wait_context_idle().is_err() || self.wait_iotlb_idle().is_err())
        {
            return Err(VtdError::HardwareTimeout);
        }
        if gsts_to_gcmd(status) != 0 {
            self.quiesce_hardware(status, Handoff::Takeover)?;
        }

        // Intel VT-d Table 26: 128-bit QI descriptors (IQA.DW = 0) are invalid
        // while RTADDR.TTM selects Scalable (01b) or Abort-DMA (11b) mode, even
        // when TE/IRE/QIE are already disabled. Re-establish a legacy (00b)
        // root pointer via SRTP before setup_interrupt_remapping() submits QI.
        let rtaddr = unsafe { Self::read_reg64(self.reg_base, VTD_REG_RTADDR) };
        if (rtaddr & RTADDR_TTM_MASK) != 0 {
            self.init_root_table()?;
            let root_phys = self.root_table_phys.load(Ordering::Acquire);
            if root_phys == 0 || root_phys >= max_direct_map_phys() {
                return Err(VtdError::RootTableAllocFailed);
            }
            let _cmd_guard = self.cmd_lock.lock();
            self.load_legacy_root_pointer_locked(root_phys)?;
        }

        // Retire inherited FRCD records and PFO while delivery is masked and
        // translation is disabled so stale faults from a prior kernel never
        // quarantine devices in this boot.
        self.drain_inherited_primary_faults()?;
        Ok(())
    }

    /// Terminal kexec shutdown for one VT-d unit.
    ///
    /// Returns `true` iff fault delivery is masked, any in-flight invalidation
    /// completed, and all active engines (`CFIS`/`IRES`/`QIES`/`TES`) were
    /// acknowledged clear. Returns `false` on any timeout, unquiesced nonzero
    /// segment, or unverified inherited QI so the caller refuses relocation.
    pub(crate) fn shutdown(&self) -> bool {
        // Always mask fault interrupt delivery first (idempotent, lock-free).
        unsafe { crate::fault::set_fault_interrupt_enabled(self.reg_base, false) };

        // A halted CPU can own any of these. The terminal coordinator has
        // exclusive hardware access even when a guard cannot be acquired.
        let _table = self.table_lock.try_lock();
        let _queue = self.qi_queue.try_lock();
        let _cmd = self.cmd_lock.try_lock();

        // Intel VT-d §6.9: if a peer CPU was halted mid-GCMD transaction or a
        // prior GCMD timed out ambiguously, hardware may still apply a delayed
        // enable or reject subsequent GCMD writes. Fail closed without writing GCMD.
        if self.gcmd_in_flight.load(Ordering::Acquire)
            || self.gcmd_ambiguous.load(Ordering::Acquire)
        {
            return false;
        }

        let status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        // Legacy PCI config quiescence only covers segment 0; never disable
        // translation or IR on a nonzero segment unless boot preflight verified
        // full permanent ECAM coverage (quiesced before `shutdown()` runs).
        if self.segment != 0
            && !self.ecam_segment_quiesceable.load(Ordering::Acquire)
            && (status & (GSTS_TES | GSTS_IRES)) != 0
        {
            return false;
        }
        // Wait for any in-flight write-buffer flush before issuing GCMD writes.
        if status & GSTS_WBFS != 0 && self.wait_status_clear(GSTS_WBFS).is_err() {
            return false;
        }
        // On legacy register-invalidation hardware with QI disabled, wait for
        // any in-flight register invalidation started by a halted peer CPU.
        if !self.requires_queued_invalidation()
            && (status & GSTS_QIES) == 0
            && (self.wait_context_idle().is_err() || self.wait_iotlb_idle().is_err())
        {
            return false;
        }

        if self.quiesce_hardware(status, Handoff::Shutdown).is_err() {
            return false;
        }
        let final_status = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        (final_status & (GSTS_TES | GSTS_IRES | GSTS_QIES)) == 0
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
    /// 4. Set SIRTP and await IRTPS
    /// 5. Submit global Interrupt Entry Cache (IEC) invalidation via QI
    ///    (returns `Err(VtdError::InvalidationFailed)` if IEC fails)
    /// 6. Set IRE and poll GSTS.IRES until set (hardware acknowledgment)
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
        let mut slot = self.qi_queue.lock();
        let queue = slot.as_mut().ok_or(VtdError::HardwareInitFailed)?;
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
                // An inherited interrupt-entry cache may refer to the old IRTA.
                self.submit_qi_locked(
                    queue,
                    QiDescriptor {
                        lo: QI_DESC_IEC_GLOBAL,
                        hi: 0,
                    },
                )
                .map_err(|_| VtdError::InvalidationFailed)
            })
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

        // Serialize fault pipeline capture/drain before table programming so
        // pre-attach hardware FRCD records are drained and retired before the
        // new PRESENT context is published (strict order: pipeline_claim ->
        // table_lock -> attached_devices).
        let pipeline_guard = if !pre_translation {
            Some(self.claim_fault_pipeline())
        } else {
            None
        };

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
                        bme_sweep_pending: false,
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
        // Drain any already-latched hardware FRCD records before modifying
        // software ownership or publishing PRESENT. If a unit-wide hardware
        // fault overflow is already pending (or detected by this scan), fail
        // closed so the pre-existing overflow quarantines the unit rather than
        // allowing a new attachment to publish and immediately get revoked.
        if pipeline_guard.is_some() {
            let summary = self.capture_hardware_faults_claimed();
            if summary.incomplete {
                self.pending_faults.request_recapture();
            }
            if summary.incomplete || summary.overflow || self.pending_faults.has_overflow() {
                return Err(IommuError::HardwareInitFailed);
            }
        }
        let had_pre_attach_fault =
            pipeline_guard.is_some() && self.pending_faults.has_pending_audit_log(source_id);

        let had_fpd = entry.is_fpd();
        let (was_unattached_quarantined, unattached_pending_inv, _had_unattached_bme_pending) = {
            let mut devices = self.attached_devices.lock();
            if devices.records.contains_key(&source_id) {
                return Err(IommuError::DeviceAlreadyAttached);
            }
            let bme_epoch = devices.alloc_bme_epoch();
            let (was_q, pending_inv, had_bme_pending) =
                devices.clear_unattached_quarantined(source_id);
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
                        pending_quarantine_inv: if pre_translation {
                            QuarantineInvalidation::None
                        } else {
                            pending_inv
                        },
                        fpd_flush_pending: false,
                        bme_epoch,
                        bme_disabled: false,
                        bme_sweep_pending: false,
                        first_fault_logged: false,
                    },
                )
                .is_err()
            {
                if pending_inv != QuarantineInvalidation::None {
                    devices.overflow_quarantine_inv =
                        merge_quarantine_invalidation(devices.overflow_quarantine_inv, pending_inv);
                }
                devices.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                return Err(IommuError::HardwareInitFailed);
            }
            (was_q, pending_inv, had_bme_pending)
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

        // Execute all context-cache invalidations strictly BEFORE IOTLB
        // invalidations (Intel VT-d §§6.2.2.1 & 6.5.2.1).
        let mut context_result = self.invalidate_context_device_raw(domain.id(), device);
        if (had_fpd
            || was_unattached_quarantined
            || had_pre_attach_fault
            || (self.cap & CAP_CM) != 0)
            && domain.id() != 0
            && !matches!(
                unattached_pending_inv,
                QuarantineInvalidation::ContextGlobalOnly | QuarantineInvalidation::GlobalBoth
            )
        {
            // Prior quarantine (`P=0, FPD=1`) or a pre-attach fault on
            // Caching-Mode (`CAP.CM=1`) hardware may have cached a non-present
            // context entry under `hi=0 (DID=0)`; retire `DID=0` as well.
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
        let pending_ctx_res = match unattached_pending_inv {
            QuarantineInvalidation::None => Ok(()),
            QuarantineInvalidation::ContextGlobalOnly | QuarantineInvalidation::GlobalBoth => {
                let r = self.invalidate_context_global_raw();
                context_result = context_result.and(r);
                r
            }
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(q_did) => {
                if q_did != domain.id() {
                    let cr = self.invalidate_context_device_raw(q_did, device);
                    context_result = context_result.and(cr);
                    cr
                } else {
                    Ok(())
                }
            }
        };
        let mut iotlb_result = self.invalidate_iotlb_domain_raw(domain.id());
        let pending_iotlb_res = match unattached_pending_inv {
            QuarantineInvalidation::None => Ok(()),
            QuarantineInvalidation::ContextGlobalOnly
            | QuarantineInvalidation::DeviceContextAndGlobalIotlb(_)
            | QuarantineInvalidation::GlobalBoth => {
                let ir = self.invalidate_iotlb_global_raw();
                iotlb_result = iotlb_result.and(ir);
                ir
            }
        };
        let pending_inv_res = pending_ctx_res.and(pending_iotlb_res);
        if unattached_pending_inv != QuarantineInvalidation::None && pending_inv_res.is_ok() {
            let mut devices = self.attached_devices.lock();
            if let Some(record) = devices.records.get_mut(&source_id) {
                if record.domain_id == domain.id() {
                    record.pending_quarantine_inv = QuarantineInvalidation::None;
                }
            }
            devices.clear_overflow_quarantine_invalidation(unattached_pending_inv);
        }
        let completion = attach_completion_state(context_result.is_ok(), iotlb_result.is_ok());
        if let AttachmentState::Poisoned(_) = completion {
            // Attach failed post-publication invalidation (including
            // Caching-Mode DID=0 or prior quarantine invalidations):
            // immediately revoke the newly published PRESENT context
            // (`P=0, FPD=1`), synchronously flush caches and disable PCI Bus
            // Mastering while still holding `table_lock`, and enqueue retry
            // work only for whichever step failed transiently.
            let _ = apply_context_quarantine_entry(entry);
            self.flush_cache_if_needed(
                entry as *const ContextEntry as *const u8,
                size_of::<ContextEntry>(),
            );
            let inv_ok = self.invalidate_global_caches_raw().is_ok();
            let (bus_master_disabled, permanent_bme_error) =
                match self.disable_bus_mastering(device) {
                    Ok(_) => (true, false),
                    Err(error) => (
                        false,
                        matches!(
                            error,
                            IommuError::DeviceNotFound | IommuError::PermissionDenied
                        ),
                    ),
                };
            self.poison_attachment(
                source_id,
                domain.id(),
                ContextDisposition::ClearedNeedsFlush,
            );
            {
                let mut devices = self.attached_devices.lock();
                if let Some(record) = devices.records.get_mut(&source_id) {
                    if is_bme_sweepable_state(record.state) {
                        record.pending_quarantine_inv = if inv_ok {
                            QuarantineInvalidation::None
                        } else {
                            QuarantineInvalidation::GlobalBoth
                        };
                        record.fpd_flush_pending = true;
                    }
                }
            }
            self.preserve_detach_bme_retry_on_poison(
                source_id,
                bus_master_disabled,
                permanent_bme_error,
            );
            let retired_fault = self.retire_stale_fault_if_bme_settled(
                source_id,
                pipeline_guard.is_some(),
                bus_master_disabled,
                permanent_bme_error,
            );
            if !inv_ok {
                self.pending_faults.retry(source_id);
            }
            drop(_table_guard);
            drop(pipeline_guard);
            if let Some(detail) = retired_fault {
                crate::log_retired_fault_for_unit(self, source_id, detail);
            }
            return context_result.and(iotlb_result);
        }

        self.set_attachment_state(source_id, domain.id(), completion)?;

        // Attachment is now Live and context invalidation has retired any
        // cached `P=0` entry in VT-d hardware. Retire any queued pre-attach
        // fault for `source_id` now (freeing its detail slot for any future
        // post-attach fault) and absorb any late pre-attach
        // `RootEntryNotPresent` / `ContextEntryNotPresent` FRCD record directly
        // for immediate audit logging without queueing it, while publishing
        // genuine post-attach translation faults normally so they quarantine
        // the new attachment.
        let retired_pre_attach = if pipeline_guard.is_some() {
            self.pending_faults.retire_source_for_lifecycle(source_id)
        } else {
            None
        };
        let mut late_pre_attach: Option<FaultRecord> = None;
        if pipeline_guard.is_some() {
            let summary = self.capture_hardware_faults_retiring_pre_attach(source_id, |rec| {
                if late_pre_attach.is_none() {
                    late_pre_attach = Some(rec);
                }
            });
            if summary.incomplete || summary.overflow || self.pending_faults.has_overflow() {
                // Fault capture was incomplete or overflow persisted before attach
                // completed: revoke the just-published context and retire
                // context/IOTLB caches immediately before failing closed.
                let _ = apply_context_quarantine_entry(entry);
                self.flush_cache_if_needed(
                    entry as *const ContextEntry as *const u8,
                    size_of::<ContextEntry>(),
                );
                let inv_ok = self.invalidate_global_caches_raw().is_ok();
                let (bus_master_disabled, permanent_bme_error) =
                    match self.disable_bus_mastering(device) {
                        Ok(_) => (true, false),
                        Err(error) => (
                            false,
                            matches!(
                                error,
                                IommuError::DeviceNotFound | IommuError::PermissionDenied
                            ),
                        ),
                    };
                self.poison_attachment(
                    source_id,
                    domain.id(),
                    ContextDisposition::ClearedNeedsFlush,
                );
                {
                    let mut devices = self.attached_devices.lock();
                    if let Some(record) = devices.records.get_mut(&source_id) {
                        if is_bme_sweepable_state(record.state) {
                            record.pending_quarantine_inv = if inv_ok {
                                QuarantineInvalidation::None
                            } else {
                                QuarantineInvalidation::GlobalBoth
                            };
                            record.fpd_flush_pending = true;
                        }
                    }
                }
                self.preserve_detach_bme_retry_on_poison(
                    source_id,
                    bus_master_disabled,
                    permanent_bme_error,
                );
                let retired_post_attach = self.retire_stale_fault_if_bme_settled(
                    source_id,
                    pipeline_guard.is_some(),
                    bus_master_disabled,
                    permanent_bme_error,
                );
                if !inv_ok {
                    self.pending_faults.retry(source_id);
                }
                drop(_table_guard);
                drop(pipeline_guard);
                if let Some(detail) = retired_pre_attach {
                    crate::log_retired_fault_for_unit(self, source_id, detail);
                }
                if let Some(rec) = late_pre_attach {
                    crate::log_retired_fault_for_unit(self, source_id, Some(rec));
                }
                if let Some(detail) = retired_post_attach {
                    crate::log_retired_fault_for_unit(self, source_id, detail);
                }
                return Err(IommuError::HardwareInitFailed);
            }
        }
        drop(_table_guard);
        drop(pipeline_guard);

        if let Some(detail) = retired_pre_attach {
            crate::log_retired_fault_for_unit(self, source_id, detail);
        }
        if let Some(rec) = late_pre_attach {
            crate::log_retired_fault_for_unit(self, source_id, Some(rec));
        }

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
        self.detach_device_internal(device, domain_id, false)
    }

    pub(crate) fn detach_device_internal(
        &self,
        device: &PciDeviceId,
        domain_id: DomainId,
        after_reset: bool,
    ) -> IommuResult<()> {
        let source_id = device.source_id();

        // Fail-closed: require root table and translation to be enabled
        if self.root_table_phys.load(Ordering::Acquire) == 0 || !self.translation_enabled() {
            return Err(IommuError::NotInitialized);
        }

        // Serialize with fault capture/drain and table lifecycle strictly BEFORE
        // transitioning the attachment record to `Detaching*`, preventing a
        // concurrent quarantine or second detach/reattach from interleaving
        // with teardown (strict order: pipeline_claim -> table_lock ->
        // attached_devices / PCI_CONFIG_LOCK).
        let _pipeline_guard = self.claim_fault_pipeline();
        let _table_guard = self.table_lock.lock();
        if !self.translation_enabled() {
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
            // Validate recovery while holding both lifecycle locks. A stale
            // reset request must never tear down a replacement Live context.
            start_detach(record, after_reset)?
        };

        // Disable bus mastering BEFORE clearing the context entry
        // This prevents any DMA from completing after we remove the translation
        // Continue with detach even if bus mastering disable fails on non-zero segments
        let (bus_master_disabled, permanent_bme_error) = match self.disable_bus_mastering(device) {
            Ok(_) => (true, false),
            Err(error) => {
                // Context retirement is the alternate containment boundary.
                // Never abandon teardown merely because PCI config access or
                // BME read-back failed.
                kprintln!(
                    "[IOMMU] WARNING: BME disable failed for {:02x}:{:02x}.{}: {:?}; proceeding with context retirement",
                    device.bus, device.device, device.function, error
                );
                (
                    false,
                    matches!(
                        error,
                        IommuError::DeviceNotFound | IommuError::PermissionDenied
                    ),
                )
            }
        };

        // Always inspect the context entry under `table_lock` (even on a
        // `ClearedNeedsFlush` retry) so a concurrent `quarantine_fault_source`
        // that wrote `P=0, FPD=1` before `table_lock` was acquired cannot leave
        // `FPD=1` set after detach completes.
        {
            // Locate and validate the hardware context before the point of no
            // return. Structural inconsistency is itself ambiguous and poisonable.
            let root_phys = self.root_table_phys.load(Ordering::Acquire);
            if root_phys == 0 || root_phys >= max_direct_map_phys() {
                self.poison_attachment(source_id, domain_id, ContextDisposition::PresentOrUnknown);
                self.preserve_detach_bme_retry_on_poison(
                    source_id,
                    bus_master_disabled,
                    permanent_bme_error,
                );
                let retired_fault = self.retire_stale_fault_if_bme_settled(
                    source_id,
                    true,
                    bus_master_disabled,
                    permanent_bme_error,
                );
                self.pending_faults.retry(source_id);
                drop(_table_guard);
                drop(_pipeline_guard);
                if let Some(detail) = retired_fault {
                    crate::log_retired_fault_for_unit(self, source_id, detail);
                }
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
                    self.preserve_detach_bme_retry_on_poison(
                        source_id,
                        bus_master_disabled,
                        permanent_bme_error,
                    );
                    let retired_fault = self.retire_stale_fault_if_bme_settled(
                        source_id,
                        true,
                        bus_master_disabled,
                        permanent_bme_error,
                    );
                    self.pending_faults.retry(source_id);
                    drop(_table_guard);
                    drop(_pipeline_guard);
                    if let Some(detail) = retired_fault {
                        crate::log_retired_fault_for_unit(self, source_id, detail);
                    }
                    return Err(IommuError::HardwareInitFailed);
                }
                let ctx_virt = phys_to_virt(PhysAddr::new(ctx_phys));
                let context_table = unsafe { &mut *ctx_virt.as_mut_ptr::<ContextTable>() };
                let ctx_index = ((device.device as usize) << 3) | (device.function as usize);
                let entry = &mut context_table.entries[ctx_index];
                match clear_context_entry_for_detach(entry, domain_id, context_already_cleared) {
                    Ok(DetachContextAction::Unchanged) => {}
                    Ok(DetachContextAction::ClearedPresent) => {
                        self.flush_cache_if_needed(
                            entry as *const ContextEntry as *const u8,
                            size_of::<ContextEntry>(),
                        );
                    }
                    Ok(DetachContextAction::ClearedFpd) => {
                        self.flush_cache_if_needed(
                            entry as *const ContextEntry as *const u8,
                            size_of::<ContextEntry>(),
                        );
                        need_fpd_flush = true;
                    }
                    Err(err) => {
                        // Ownership mismatch on a PRESENT context: immediately
                        // revoke `entry` (`P=0, FPD=1`) and flush global caches
                        // synchronously so DMA stops now and any retry after a
                        // failed flush sees `prev_domain == None` without
                        // re-arming BME on an absent (`DeviceNotFound`) SID.
                        let _ = apply_context_quarantine_entry(entry);
                        self.flush_cache_if_needed(
                            entry as *const ContextEntry as *const u8,
                            size_of::<ContextEntry>(),
                        );
                        let inv_ok = self.invalidate_global_caches_raw().is_ok();
                        self.poison_attachment(
                            source_id,
                            domain_id,
                            ContextDisposition::ClearedNeedsFlush,
                        );
                        {
                            let mut devices = self.attached_devices.lock();
                            devices.mark_incomplete();
                            if let Some(record) = devices.records.get_mut(&source_id) {
                                if is_bme_sweepable_state(record.state) {
                                    record.pending_quarantine_inv = if inv_ok {
                                        QuarantineInvalidation::None
                                    } else {
                                        QuarantineInvalidation::GlobalBoth
                                    };
                                    record.fpd_flush_pending = true;
                                }
                            }
                        }
                        self.preserve_detach_bme_retry_on_poison(
                            source_id,
                            bus_master_disabled,
                            permanent_bme_error,
                        );
                        let retired_fault = self.retire_stale_fault_if_bme_settled(
                            source_id,
                            true,
                            bus_master_disabled,
                            permanent_bme_error,
                        );
                        if !inv_ok {
                            self.pending_faults.retry(source_id);
                        }
                        drop(_table_guard);
                        drop(_pipeline_guard);
                        if let Some(detail) = retired_fault {
                            crate::log_retired_fault_for_unit(self, source_id, detail);
                        }
                        return Err(err);
                    }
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
        // register becomes idle. Execute all context-cache invalidations before
        // IOTLB invalidations (Intel VT-d §§6.2.2.1 & 6.5.2.1) and retain the
        // cleared disposition on any ambiguous acknowledgement.
        let mut context_result = self.invalidate_context_device_raw(domain_id, device);
        if need_fpd_flush && domain_id != 0 {
            // Quarantine wrote `hi = 0` (`did = 0`) with `FPD = 1`; retire any
            // caching-mode context entry tagged with `did = 0` as well (persisted
            // across retries via `record.fpd_flush_pending`).
            let fpd_res = self.invalidate_context_device_raw(0, device);
            context_result = context_result.and(fpd_res);
        }
        match pending_q_inv {
            QuarantineInvalidation::None => {}
            QuarantineInvalidation::ContextGlobalOnly | QuarantineInvalidation::GlobalBoth => {
                context_result = context_result.and(self.invalidate_context_global_raw());
            }
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(q_did) => {
                if q_did != domain_id {
                    context_result =
                        context_result.and(self.invalidate_context_device_raw(q_did, device));
                }
            }
        }
        let mut iotlb_result = self.invalidate_iotlb_domain_raw(domain_id);
        match pending_q_inv {
            QuarantineInvalidation::None => {}
            QuarantineInvalidation::ContextGlobalOnly
            | QuarantineInvalidation::DeviceContextAndGlobalIotlb(_)
            | QuarantineInvalidation::GlobalBoth => {
                iotlb_result = iotlb_result.and(self.invalidate_iotlb_global_raw());
            }
        }
        if let Some(AttachmentState::Poisoned(disposition)) =
            detach_completion_state_for(context_result.is_ok(), iotlb_result.is_ok(), after_reset)
        {
            self.poison_attachment(source_id, domain_id, disposition);
            self.preserve_detach_bme_retry_on_poison(
                source_id,
                bus_master_disabled,
                permanent_bme_error,
            );
            let retired_fault = self.retire_stale_fault_if_bme_settled(
                source_id,
                true,
                bus_master_disabled,
                permanent_bme_error,
            );
            if pending_q_inv != QuarantineInvalidation::None
                || matches!(
                    disposition,
                    ContextDisposition::ClearedNeedsFlush
                        | ContextDisposition::ResetClearedNeedsFlush
                )
            {
                self.pending_faults.retry(source_id);
            }
            drop(_table_guard);
            drop(_pipeline_guard);
            if let Some(detail) = retired_fault {
                crate::log_retired_fault_for_unit(self, source_id, detail);
            }
            return context_result.and(iotlb_result);
        }

        // Hardware context is now `P=0, FPD=0` and VT-d caches have been
        // invalidated. Drain latched pre-detach FRCD records and retire
        // `source_id` before removing the record so stale pre-detach faults are
        // audited without reinstalling `FPD=1` on the detached context, while
        // any transient BME failure transfers BME isolation retry ownership to
        // unattached tracking (including when fault overflow lost source IDs).
        let detach_fault_summary = self.capture_hardware_faults_claimed();
        let retired_pre_detach = self.pending_faults.retire_source_for_lifecycle(source_id);
        let overflow_active = detach_fault_summary.incomplete
            || detach_fault_summary.overflow
            || self.pending_faults.has_overflow();

        // Software ownership is forgotten only after hardware can no longer use
        // either the context or stale translations. Removal is allocation-free;
        // every earlier error returns with the exact tracking entry retained.
        let transfer_bme_retry = {
            let mut devices = self.attached_devices.lock();
            match devices.records.remove_retaining_capacity(&source_id) {
                Some(record) if record.domain_id == domain_id => {
                    devices.records.reclaim_empty_capacity();
                    // If a quarantined, faulting, or overflow-ambiguous device
                    // still needed BME isolation and detach hit a transient BME
                    // failure, transfer the BME retry target to unattached
                    // tracking so background sweeps still isolate it after
                    // removal.
                    devices.transfer_detached_bme_retry(
                        source_id,
                        &record,
                        is_bme_sweepable_state(previous_state)
                            || retired_pre_detach.is_some()
                            || overflow_active,
                        bus_master_disabled,
                        permanent_bme_error,
                    )
                }
                _ => {
                    devices.mark_incomplete();
                    self.cache_poisoned.store(true, Ordering::Release);
                    drop(devices);
                    drop(_table_guard);
                    drop(_pipeline_guard);
                    if let Some(detail) = retired_pre_detach {
                        crate::log_retired_fault_for_unit(self, source_id, detail);
                    }
                    return Err(IommuError::HardwareInitFailed);
                }
            }
        };

        if transfer_bme_retry {
            self.mark_bme_retry_pending();
        }

        drop(_table_guard);
        drop(_pipeline_guard);

        if let Some(detail) = retired_pre_detach {
            crate::log_retired_fault_for_unit(self, source_id, detail);
        }

        Ok(())
    }

    /// Drain latched hardware FRCD records and retire `source_id`'s queued
    /// fault slot when BME was disabled or permanently unavailable
    /// (`DeviceNotFound`/`PermissionDenied`), preventing stale pre-lifecycle
    /// faults from reinstalling `FPD=1` or disabling bus mastering on a
    /// replacement PCI function at the same SID.
    fn retire_stale_fault_if_bme_settled(
        &self,
        source_id: u16,
        has_pipeline_claim: bool,
        bus_master_disabled: bool,
        permanent_bme_error: bool,
    ) -> Option<Option<FaultRecord>> {
        if !has_pipeline_claim || !(bus_master_disabled || permanent_bme_error) {
            return None;
        }
        let _ = self.capture_hardware_faults_claimed();
        self.pending_faults.retire_source_for_lifecycle(source_id)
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
    /// Disable PCI Bus Master Enable for `device`.
    ///
    /// Returns `Ok(true)` if BME was enabled and cleared (`1 -> 0`), or
    /// `Ok(false)` if BME was already clear (zero PCI config writes).
    pub(crate) fn disable_bus_mastering(&self, device: &PciDeviceId) -> IommuResult<bool> {
        self.disable_bus_mastering_inner(device, false)
    }

    fn disable_bus_mastering_inner(
        &self,
        device: &PciDeviceId,
        takeover: bool,
    ) -> IommuResult<bool> {
        // Legacy PCI I/O only supports segment 0
        if device.segment != self.segment || device.segment != 0 {
            return Err(IommuError::PermissionDenied);
        }

        // Serialize PCI config space access (IRQ-safe on bare metal so fault
        // containment cannot deadlock with process-context PCI scans).
        let run_bme_disable = || -> IommuResult<Option<u16>> {
            let _pci_lock = crate::PCI_CONFIG_LOCK.lock();

            // Validate device exists by checking vendor ID
            let vendor_device =
                crate::pci_cfg_read32(device.bus, device.device, device.function, 0x00);
            let vendor = (vendor_device & 0xFFFF) as u16;
            if vendor == crate::PCI_VENDOR_INVALID {
                return Err(IommuError::DeviceNotFound);
            }

            if takeover {
                // Quiesce endpoints without disabling forwarding through host
                // or PCI-to-PCI bridges needed by the next kernel's drivers.
                let class = crate::pci_cfg_read32(device.bus, device.device, device.function, 0x08);
                if matches!(class >> 16, 0x0600 | 0x0604) {
                    return Ok(None);
                }
            }

            // Read current command register; if BME is already clear, skip the
            // write so live-fault verification performs zero PCI config writes.
            let command = crate::pci_cfg_read16(
                device.bus,
                device.device,
                device.function,
                crate::PCI_COMMAND_OFFSET,
            );
            if command & crate::PCI_COMMAND_BUS_MASTER == 0 {
                return Ok(None);
            }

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
            Ok(Some(crate::pci_cfg_read16(
                device.bus,
                device.device,
                device.function,
                crate::PCI_COMMAND_OFFSET,
            )))
        };

        #[cfg(target_os = "none")]
        let verify = x86_64::instructions::interrupts::without_interrupts(run_bme_disable)?;
        #[cfg(not(target_os = "none"))]
        let verify = run_bme_disable()?;

        match verify {
            None => Ok(false),
            Some(cmd) if cmd & crate::PCI_COMMAND_BUS_MASTER == 0 => Ok(true),
            Some(_) => Err(IommuError::HardwareInitFailed),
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
        let was_disabled = {
            let registry = self.attached_devices.lock();
            if !registry.bme_epoch_still_active(source_id, expected_epoch) {
                return Ok(false);
            }
            registry.is_bme_disabled(source_id, expected_epoch)
        };
        match self.disable_bus_mastering(device) {
            Ok(changed) => {
                self.attached_devices
                    .lock()
                    .mark_bme_disabled(source_id, expected_epoch);
                Ok(changed || !was_disabled)
            }
            Err(err @ (IommuError::DeviceNotFound | IommuError::PermissionDenied)) => {
                // Absent PCI function or non-zero segment cannot become
                // bus-master-controllable via legacy PCI I/O right now; retire
                // it from background retry sweeps while keeping `bme_disabled`
                // false so a device that later appears at this SID and faults
                // still triggers BME isolation.
                self.attached_devices
                    .lock()
                    .clear_bme_sweep_pending(source_id, expected_epoch);
                Err(err)
            }
            Err(err) => {
                self.attached_devices
                    .lock()
                    .requeue_bme_sweep(source_id, expected_epoch);
                Err(err)
            }
        }
    }

    /// Defer BME isolation for `source_id` while `isolate_devices` is disabled:
    /// arm the per-SID pending sweep state (including `UNATTACHED_RECHECK_BME_EPOCH`)
    /// and set the unit-wide retry flag so re-enabling isolation sweeps it.
    pub(crate) fn defer_quarantined_bme(&self, source_id: u16, expected_epoch: u64) {
        self.attached_devices
            .lock()
            .requeue_bme_sweep(source_id, expected_epoch);
        self.mark_bme_retry_pending();
    }

    /// Disable PCI Bus Master Enable for up to `max_targets` currently
    /// quarantined devices on this unit, advancing `bme_retry_cursor` across
    /// passes so BME sweeps remain strictly bounded and never starve mandatory
    /// fault-context revocation.
    ///
    /// Preserves partial `processed` progress even when another target in the
    /// batch hits a retryable hardware error.
    pub(crate) fn disable_quarantined_bme_budget(&self, max_targets: usize) -> BmeSweepOutcome {
        if self.segment != 0 || max_targets == 0 {
            return BmeSweepOutcome {
                processed: 0,
                more_remaining: false,
                error: None,
            };
        }
        let cap = max_targets.min(32);
        let mut batch = [(0u16, 0u64); 32];
        let start_cursor = self.bme_retry_cursor.load(Ordering::Acquire);
        let cursor = if start_cursor > u16::MAX as u32 {
            0
        } else {
            start_cursor
        };
        let count = {
            let mut registry = self.attached_devices.lock();
            let n = collect_pending_bme_targets(&mut registry, cursor, &mut batch[..cap]);
            if n == 0 && cursor > 0 {
                collect_pending_bme_targets(&mut registry, 0, &mut batch[..cap])
            } else {
                n
            }
        };
        if count == 0 {
            self.bme_retry_cursor.store(0, Ordering::Release);
            return BmeSweepOutcome {
                processed: 0,
                more_remaining: false,
                error: None,
            };
        }
        let mut processed = 0usize;
        let mut retryable_err: Option<IommuError> = None;
        for &(sid, epoch) in &batch[..count] {
            let device = PciDeviceId::new(
                self.segment,
                (sid >> 8) as u8,
                ((sid >> 3) & 0x1f) as u8,
                (sid & 0x7) as u8,
            );
            match self.disable_quarantined_bme(sid, epoch, &device) {
                Ok(true) => processed = processed.saturating_add(1),
                Ok(false) | Err(IommuError::DeviceNotFound | IommuError::PermissionDenied) => {}
                Err(err) => {
                    if retryable_err.is_none() {
                        retryable_err = Some(err);
                    }
                }
            }
        }
        let next_cursor = (batch[count - 1].0 as u32) + 1;
        let wrapped_cursor = if next_cursor > u16::MAX as u32 {
            0
        } else {
            next_cursor
        };
        self.bme_retry_cursor
            .store(wrapped_cursor, Ordering::Release);
        let more_remaining = {
            let registry = self.attached_devices.lock();
            has_any_pending_bme_target(&registry)
        };
        if !more_remaining && retryable_err.is_none() {
            self.bme_retry_cursor.store(0, Ordering::Release);
        }
        BmeSweepOutcome {
            processed,
            more_remaining,
            error: retryable_err,
        }
    }

    /// Process-context containment for one durable fault SID. Writes `P=0, FPD=1`
    /// to silence hardware fault recording, skips redundant cache invalidations
    /// for already-quarantined SIDs with no present context, and preserves
    /// `registry.complete` when an unattached SID has no hardware context.
    ///
    /// Retires stale retries (`!fresh_hw_fault`) that were already superseded
    /// by a clean detach or `Live` replacement attachment without touching
    /// hardware context entries.
    pub(crate) fn quarantine_fault_source(
        &self,
        source_id: u16,
    ) -> IommuResult<QuarantineWorkResult> {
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
        let fresh_hw_fault = self.pending_faults.take_fresh_fault(source_id);
        let has_pending_audit_log = self.pending_faults.has_pending_audit_log(source_id);
        if let Some(retired) = try_retire_stale_quarantine_retry(
            &registry,
            source_id,
            fresh_hw_fault,
            has_pending_audit_log,
        ) {
            if retired == QuarantineWorkResult::LogOnlyRetired {
                let _ = self.pending_faults.take_pending_audit_log(source_id);
                if !registry.records.contains_key(&source_id)
                    && (registry.find_unattached_quarantined(source_id).is_some()
                        || AttachmentRegistry::bitmap_get(
                            &registry.bme_pending_unattached_bitmap,
                            source_id,
                        )
                        || AttachmentRegistry::bitmap_get(
                            &registry.bme_disabled_unattached_bitmap,
                            source_id,
                        ))
                {
                    // This unattached SID had its failed invalidation retired
                    // by a global flush and is now emitting its first-fault
                    // audit record; mark it logged so subsequent repeat faults
                    // are rate-limited as `AlreadyQuarantined`.
                    AttachmentRegistry::bitmap_set(
                        &mut registry.quarantined_unattached_bitmap,
                        source_id,
                    );
                }
            }
            return Ok(retired);
        }
        let outcome = match self.quarantine_context_for_source_locked(source_id) {
            Ok(outcome) => outcome,
            Err(error) => {
                registry.mark_incomplete();
                self.cache_poisoned.store(true, Ordering::Release);
                let source_bus = source_id >> 8;
                if self.clear_root_for_source_bus_locked(source_id).is_err() {
                    // Even when both context and bus-root revocation fail
                    // (e.g. invalid root table pointer), still register the
                    // faulting SID and any bus siblings for PCI BME isolation
                    // so the post-drain sweep stops DMA at the PCIe source,
                    // while keeping affected attachments `Poisoned(PresentOrUnknown)`
                    // with mandatory `GlobalBoth` cache invalidation.
                    reset_quarantine_state_for_revoked_bus(
                        &mut registry,
                        source_bus as u8,
                        !fresh_hw_fault,
                    );
                    for (&record_source, record) in registry.records.iter_mut() {
                        if record_source >> 8 == source_bus {
                            record.state =
                                AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown);
                            record.pending_quarantine_inv = QuarantineInvalidation::GlobalBoth;
                        }
                    }
                    registry.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
                    let _ = record_bus_root_fallback_quarantine(
                        &mut registry,
                        source_id,
                        false,
                        fresh_hw_fault,
                    );
                    return Err(error);
                }
                reset_quarantine_state_for_revoked_bus(
                    &mut registry,
                    source_bus as u8,
                    !fresh_hw_fault,
                );
                for (&record_source, record) in registry.records.iter_mut() {
                    if record_source >> 8 == source_bus {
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
                    registry.retire_all_unattached_invalidations();
                    let _ = self.pending_faults.take_pending_audit_log(source_id);
                } else {
                    self.cache_poisoned.store(true, Ordering::Release);
                }
                let (bme_epoch, needs_bme_disable) = record_bus_root_fallback_quarantine(
                    &mut registry,
                    source_id,
                    retirement.is_ok(),
                    fresh_hw_fault,
                );
                // If `has_pending_audit_log` is false, this is either a
                // synthetic invalidation retry or a fault transaction already
                // audited on a previous failed pass (whose detail slot was
                // released). Suppress duplicate/source-only audit emission
                // while still scheduling background BME isolation if armed.
                let suppress_audit = !has_pending_audit_log;
                if suppress_audit && fresh_hw_fault {
                    registry.requeue_bme_sweep_if_live(source_id, bme_epoch);
                }
                if (suppress_audit && has_any_pending_bme_target(&registry))
                    || has_pending_bme_target_other_than(&registry, Some(source_id))
                {
                    // Schedule a bounded background BME sweep for sibling
                    // devices quarantined by the bus-root revocation (and for
                    // `source_id` itself when audit/inline BME is skipped),
                    // even if global cache retirement must be retried.
                    self.mark_bme_retry_pending();
                }
                return retirement.map(|()| {
                    if suppress_audit {
                        QuarantineWorkResult::StaleRetired
                    } else {
                        QuarantineWorkResult::Quarantined(QuarantineSourceOutcome {
                            disposition: QuarantineDisposition::NewlyQuarantined,
                            needs_bme_disable,
                            bme_epoch,
                        })
                    }
                });
            }
        };

        let plan =
            plan_fault_quarantine_with_fresh(&mut registry, source_id, outcome, fresh_hw_fault);
        let result = match plan.invalidation {
            QuarantineInvalidation::None => Ok(()),
            // Intel VT-d §§6.2.2.1 & 6.5.2.1 require serial context-cache
            // invalidation followed by IOTLB invalidation of matching scope;
            // skip the second command if the first times out.
            QuarantineInvalidation::ContextGlobalOnly | QuarantineInvalidation::GlobalBoth => self
                .invalidate_context_global_raw()
                .and_then(|()| self.invalidate_iotlb_global_raw()),
            QuarantineInvalidation::DeviceContextAndGlobalIotlb(did) => self
                .invalidate_context_device_raw(did, &device)
                .and_then(|()| self.invalidate_iotlb_global_raw()),
        };
        let suppress_audit = !has_pending_audit_log && outcome.prev_domain.is_none();
        let mark_logged = has_pending_audit_log || fresh_hw_fault || outcome.prev_domain.is_some();
        if result.is_ok() {
            registry.complete_quarantine_invalidation_inner(
                source_id,
                plan.invalidation,
                mark_logged,
            );
            let _ = self.pending_faults.take_pending_audit_log(source_id);
            if suppress_audit {
                if fresh_hw_fault {
                    registry.requeue_bme_sweep_if_live(source_id, plan.bme_epoch);
                }
                if has_any_pending_bme_target(&registry) {
                    self.mark_bme_retry_pending();
                }
            }
        } else {
            // Re-arm post-drain BME verification for verified live devices
            // (`bme_disabled == true`) while keeping absent functions retired
            // by `DeviceNotFound` out of repeated invalidation retries.
            registry.requeue_bme_sweep_if_live(source_id, plan.bme_epoch);
            self.cache_poisoned.store(true, Ordering::Release);
        }
        result.map(|()| {
            if suppress_audit {
                QuarantineWorkResult::StaleRetired
            } else {
                QuarantineWorkResult::Quarantined(QuarantineSourceOutcome {
                    disposition: plan.disposition,
                    needs_bme_disable: plan.needs_bme_disable,
                    bme_epoch: plan.bme_epoch,
                })
            }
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
        let fresh_hw_overflow = self.pending_faults.take_fresh_overflow();
        let retrying_full_overflow = registry.full_overflow_retry_pending && !fresh_hw_overflow;
        let root_phys = self.root_table_phys.load(Ordering::Acquire);
        if root_phys == 0 || root_phys >= max_direct_map_phys() {
            rearm_all_quarantined_bme_for_overflow(&mut registry, retrying_full_overflow);
            for record in registry.records.values_mut() {
                record.state = AttachmentState::Poisoned(ContextDisposition::PresentOrUnknown);
                record.pending_quarantine_inv = QuarantineInvalidation::GlobalBoth;
            }
            registry.mark_all_unattached_invalidations_pending();
            registry.full_overflow_retry_pending = true;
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
                reset_quarantine_state_for_revoked_bus(
                    &mut registry,
                    bus as u8,
                    retrying_full_overflow,
                );
                continue;
            }
            let context_virt = phys_to_virt(PhysAddr::new(context_phys));
            let context_table = unsafe { &mut *context_virt.as_mut_ptr::<ContextTable>() };
            for index in 0..context_table.entries.len() {
                let entry = &mut context_table.entries[index];
                let source_id = ((bus as u16) << 8) | index as u16;
                if !entry.is_present() {
                    if !retrying_full_overflow
                        && entry.is_fpd()
                        && !registry.records.contains_key(&source_id)
                    {
                        // A hardware FPD=1 entry silences future faults from
                        // this unattached SID; re-arm its pending BME check on
                        // a fresh overflow even if an earlier `DeviceNotFound`
                        // retired background sweeps, without re-probing absent
                        // functions on every retry of a failing global flush.
                        AttachmentRegistry::bitmap_set(
                            &mut registry.bme_pending_unattached_bitmap,
                            source_id,
                        );
                    }
                    continue;
                }
                let hardware_domain = entry.domain_id();
                // Revoke hardware PRESENT and set FPD=1 before metadata claims
                // the context is quarantined so faulting devices stop flooding.
                let _ = apply_context_quarantine_entry(entry);
                self.flush_cache_if_needed(
                    entry as *const ContextEntry as *const u8,
                    size_of::<ContextEntry>(),
                );
                record_overflow_revoked_context(&mut registry, source_id, hardware_domain);
            }
        }
        rearm_all_quarantined_bme_for_overflow(&mut registry, retrying_full_overflow);

        let result = self.invalidate_global_caches_raw();
        if result.is_ok() {
            // A complete table walk plus both global acknowledgements restores
            // the proof that every remaining record is an explicit tombstone.
            for record in registry.records.values_mut() {
                record.pending_quarantine_inv = QuarantineInvalidation::None;
            }
            registry.retire_all_unattached_invalidations();
            registry.full_overflow_retry_pending = false;
            registry.complete = true;
        } else {
            for record in registry.records.values_mut() {
                record.pending_quarantine_inv = QuarantineInvalidation::GlobalBoth;
            }
            registry.mark_all_unattached_invalidations_pending();
            registry.full_overflow_retry_pending = true;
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

    /// Only for absent-to-present leaf installs. Unmap and replacement
    /// must retire positive translations even on non-caching-mode units.
    pub(crate) fn sync_new_mapping_if_attached(
        &self,
        domain_id: DomainId,
        iova: u64,
        size: usize,
    ) -> IommuResult<()> {
        if !self.cache_healthy() {
            return Err(IommuError::HardwareInitFailed);
        }
        sync_new_mapping(
            self.cap,
            || self.invalidate_iotlb_range_if_attached(domain_id, iova, size),
            || {
                let _table_guard = self.table_lock.lock();
                if !self.cache_healthy() {
                    return Err(IommuError::HardwareInitFailed);
                }
                let (complete, attached) = self.attachment_registry_state(domain_id);
                if complete && !attached {
                    return Ok(());
                }
                self.write_gcmd_and_wait(GcmdUpdate::Set(GCMD_WBF), GcmdAck::Clear(GSTS_WBFS))
                    .map_err(|_| {
                        self.cache_poisoned.store(true, Ordering::Release);
                        IommuError::HardwareInitFailed
                    })
            },
        )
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
        self.retire_iotlb_batch_if_attached(domain_id, &[(iova, size)])
    }

    /// Flush prepared unmaps with one domain invalidation for multiple ranges.
    /// Callers must retain every tombstone until all relevant units succeed.
    pub fn retire_iotlb_batch_if_attached(
        &self,
        domain_id: DomainId,
        ranges: &[(u64, usize)],
    ) -> IommuResult<()> {
        let Some(request) = select_unmap_invalidation(self.cap, domain_id, ranges) else {
            return Ok(());
        };
        let _table_guard = self.table_lock.lock();
        let (complete, attached) = self.attachment_registry_state(domain_id);
        let result = match iotlb_retirement_scope(complete, attached) {
            IotlbRetirementScope::Skip => return Ok(()),
            IotlbRetirementScope::Domain => self.invalidate_cache_raw(request, false),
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

    /// Wait for the context-command register to become idle (`CCMD.ICC == 0`).
    fn wait_context_idle(&self) -> IommuResult<()> {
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

    /// Wait for a submitted context-cache invalidation to complete and verify
    /// that hardware-reported `CCMD.CAIG` satisfied `request` (VT-d §11.4.6.1).
    fn wait_context_complete(&self, request: CacheInvalidation) -> IommuResult<()> {
        let mut observed = 0u64;
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let val = unsafe { Self::read_reg64(self.reg_base, VTD_REG_CCMD) };
            if val & CCMD_ICC == 0 {
                observed = val;
                Some(true)
            } else {
                None
            }
        }) && context_caig_satisfies(observed, request)
        {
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
                self.load_legacy_root_pointer_locked(root_phys)?;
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

        // Intel VT-d §6.6 requires a fresh Set Root Table Pointer (SRTP)
        // operation before re-enabling translation after TE was disabled.
        self.root_pointer_loaded.store(false, Ordering::Release);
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
        if self.gcmd_ambiguous.load(Ordering::Acquire) {
            return Err(VtdError::HardwareTimeout);
        }
        let gsts = unsafe { Self::read_reg32(self.reg_base, VTD_REG_GSTS) };
        let gcmd = match update {
            GcmdUpdate::Set(bits) => gsts_to_gcmd(gsts) | bits,
            GcmdUpdate::Clear(bits) => gsts_to_gcmd(gsts) & !bits,
        };
        self.gcmd_in_flight.store(true, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        unsafe {
            Self::write_reg32(self.reg_base, VTD_REG_GCMD, gcmd);
        }

        #[cfg(test)]
        if self._register_mapping.phys_base == 0 {
            // Hosted handoff fixture uses RAM instead of a mapped device:
            // reflect persistent GCMD bits plus one-shot SRTP ack into GSTS.
            let mut next_gsts = gcmd & (GCMD_TE | GCMD_IRE | GCMD_QIE | GCMD_CFI);
            if gcmd & GCMD_SRTP != 0 {
                next_gsts |= GSTS_RTPS;
            }
            unsafe { Self::write_reg32(self.reg_base, VTD_REG_GSTS, next_gsts) };
        }

        #[cfg(feature = "init_probe")]
        if init_probes::reject_ack(self.reg_base, &update, &ack) {
            self.gcmd_ambiguous.store(true, Ordering::Release);
            self.gcmd_in_flight.store(false, Ordering::Release);
            return Err(VtdError::HardwareTimeout);
        }

        let result = match ack {
            GcmdAck::Set(bit) => self.wait_status(bit),
            GcmdAck::Clear(bit) => self.wait_status_clear(bit),
        };
        if result.is_err() {
            self.gcmd_ambiguous.store(true, Ordering::Release);
        }
        self.gcmd_in_flight.store(false, Ordering::Release);
        result
    }

    /// Wait for the IOTLB command register to become idle (`IOTLB.IVT == 0`).
    fn wait_iotlb_idle(&self) -> IommuResult<()> {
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

    /// Wait for a submitted IOTLB invalidation to complete and verify that
    /// hardware-reported `IOTLB.IAIG` satisfied `request` (VT-d §11.4.6.2).
    fn wait_iotlb_complete(&self, request: CacheInvalidation) -> IommuResult<()> {
        let mut observed = 0u64;
        if poll_until_budget(VTD_REG_POLL_LIMIT, || {
            let val = unsafe { Self::read_reg64(self.reg_base, self.iotlb_offset + 8) };
            if val & IOTLB_IVT == 0 {
                observed = val;
                Some(true)
            } else {
                None
            }
        }) && iotlb_iaig_satisfies(observed, request)
        {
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

    fn claim_fault_pipeline(&self) -> FaultPipelineGuard<'_> {
        while !self.pending_faults.try_claim_capture() {
            core::hint::spin_loop();
        }
        FaultPipelineGuard {
            queue: &self.pending_faults,
        }
    }

    fn capture_hardware_faults_claimed(&self) -> crate::fault::FaultCaptureSummary {
        self.pending_faults.begin_capture();
        unsafe {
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
        }
    }

    fn capture_hardware_faults_retiring_pre_attach<F>(
        &self,
        attached_source_id: u16,
        mut on_retired_pre_attach: F,
    ) -> crate::fault::FaultCaptureSummary
    where
        F: FnMut(FaultRecord),
    {
        self.pending_faults.begin_capture();
        unsafe {
            crate::fault::capture_fault_records_mmio(
                self.reg_base,
                self.fault_offset,
                self.num_fault_regs(),
                |record, lo, hi| {
                    if !should_mark_fault_fresh_after_attach(attached_source_id, &record) {
                        on_retired_pre_attach(record);
                        return;
                    }
                    self.pending_faults.publish(record, lo, hi)
                },
                || {
                    self.pending_faults.mark_overflow();
                    self.pending_faults.mark_interrupt_masked();
                },
            )
        }
    }

    /// Allocation-free timer/IRQ capture. Hardware records are acknowledged
    /// only after the source bitmap (and, when available, raw detail slot) has
    /// been published with Release ordering.
    ///
    /// On claim contention, records `recapture_needed` for the active claim
    /// owner and returns `false` so contending CPUs do not trigger redundant
    /// soft-progress or reschedule requests (`iommu-9`).
    pub(crate) fn capture_faults_irq(&self) -> bool {
        Self::capture_faults_irq_with(&self.pending_faults, || {
            self.capture_hardware_faults_claimed()
        })
    }

    fn capture_faults_irq_with<F>(queue: &PendingFaultQueue, mut capture_once: F) -> bool
    where
        F: FnMut() -> crate::fault::FaultCaptureSummary,
    {
        if !queue.try_claim_capture() {
            queue.request_recapture();
            return false;
        }
        let mut any_captured = false;
        let mut any_overflow = false;
        let mut any_incomplete = false;
        // Bounded second pass services a contender's recapture request that
        // arrived while we held the claim, without unbounded IRQ looping.
        for pass in 0..2 {
            let summary = capture_once();
            any_captured |= summary.captured != 0;
            any_overflow |= summary.overflow;
            any_incomplete |= summary.incomplete;
            if summary.incomplete {
                queue.request_recapture();
                break;
            }
            if pass == 0 && queue.recapture_needed.load(Ordering::Acquire) {
                continue;
            }
            break;
        }
        queue.release_capture();
        any_captured
            || any_overflow
            || any_incomplete
            || queue.has_pending_sources()
            || queue.overflow.load(Ordering::Acquire)
            || queue.recapture_needed.load(Ordering::Acquire)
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
            self.pending_faults.requeue_overflow_retry();
        }
        let completed = self.pending_faults.drain_with(max_attempts, consume);
        self.pending_faults.release_drain();
        completed
    }

    pub(crate) fn take_pending_audit_log(&self, source_id: u16) -> bool {
        let was_pending = self
            .pending_faults
            .take_pending_audit_log_and_release_detail(source_id);
        if was_pending {
            // The caller is about to emit the initial fault audit record on
            // this failed quarantine pass; mark it logged now so a subsequent
            // retry that completes silently (`StaleRetired`) leaves the SID
            // rate-limited as `AlreadyQuarantined` on future repeat faults.
            let mut devices = self.attached_devices.lock();
            if let Some(record) = devices.records.get_mut(&source_id) {
                record.first_fault_logged = true;
            } else {
                AttachmentRegistry::bitmap_set(
                    &mut devices.quarantined_unattached_bitmap,
                    source_id,
                );
            }
        }
        was_pending
    }

    pub(crate) fn has_pending_fault_work(&self) -> bool {
        self.has_pending_fault_work_for(true)
    }

    pub(crate) fn has_pending_fault_work_for(&self, include_bme_retry: bool) -> bool {
        self.pending_faults.has_work()
            || (include_bme_retry && self.bme_retry_pending.load(Ordering::Acquire))
    }

    pub(crate) fn mark_bme_retry_pending(&self) {
        self.bme_retry_pending.store(true, Ordering::Release);
    }

    pub(crate) fn take_bme_retry_pending(&self) -> bool {
        self.bme_retry_pending.swap(false, Ordering::AcqRel)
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
            // Persistent PFO destroys source identity. Its mask is sticky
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
                bme_sweep_pending: false,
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
                bme_sweep_pending: false,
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
                bme_sweep_pending: false,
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
            gsts_to_gcmd(GSTS_IRTPS | GSTS_IRES | GSTS_QIES | GSTS_CFIS),
            GCMD_IRE | GCMD_QIE | GCMD_CFI
        );
        // CAIG/IAIG register completion granularity checks (VT-d §§11.4.6.1–2).
        assert!(!context_caig_satisfies(0, CacheInvalidation::ContextGlobal));
        assert!(context_caig_satisfies(
            1u64 << CCMD_CAIG_SHIFT,
            CacheInvalidation::ContextGlobal
        ));
        assert!(!context_caig_satisfies(
            3u64 << CCMD_CAIG_SHIFT,
            CacheInvalidation::ContextGlobal
        ));
        assert!(context_caig_satisfies(
            1u64 << CCMD_CAIG_SHIFT,
            CacheInvalidation::ContextDevice {
                domain_id: 1,
                source_id: 0x10
            }
        ));
        assert!(!iotlb_iaig_satisfies(0, CacheInvalidation::IotlbDomain(1)));
        assert!(iotlb_iaig_satisfies(
            1u64 << IOTLB_IAIG_SHIFT,
            CacheInvalidation::IotlbDomain(1)
        ));
        assert!(iotlb_iaig_satisfies(
            2u64 << IOTLB_IAIG_SHIFT,
            CacheInvalidation::IotlbDomain(1)
        ));
        assert!(!iotlb_iaig_satisfies(
            3u64 << IOTLB_IAIG_SHIFT,
            CacheInvalidation::IotlbDomain(1)
        ));
        assert!(iotlb_iaig_satisfies(
            3u64 << IOTLB_IAIG_SHIFT,
            CacheInvalidation::IotlbPage {
                domain_id: 1,
                iova: 0x1000,
                addr_mask: 0
            }
        ));
    }

    #[test]
    fn new_mapping_obeys_caching_mode_and_write_buffer_requirements() {
        for (cap, expected) in [
            (0, (0, 0)),
            (CAP_RWBF, (0, 1)),
            (CAP_CM, (1, 0)),
            (CAP_CM | CAP_RWBF, (1, 0)),
        ] {
            let mut invalidations = 0;
            let mut flushes = 0;
            sync_new_mapping(
                cap,
                || {
                    invalidations += 1;
                    Ok(())
                },
                || {
                    flushes += 1;
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!((invalidations, flushes), expected);
        }
    }

    #[test]
    fn unmap_batches_retire_positive_entries_even_without_caching_mode() {
        let ranges = [(0x1000, 4096), (0x9000, 4096)];
        for cap in [CAP_PSI, CAP_PSI | CAP_CM] {
            assert_eq!(select_unmap_invalidation(cap, 3, &[]), None);
            assert_eq!(
                select_unmap_invalidation(cap, 3, &ranges[..1]),
                Some(CacheInvalidation::IotlbPage {
                    domain_id: 3,
                    iova: 0x1000,
                    addr_mask: 0,
                })
            );
            assert_eq!(
                select_unmap_invalidation(cap, 3, &ranges),
                Some(CacheInvalidation::IotlbDomain(3))
            );
        }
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
        queue.publish(record, lo, hi);
        queue.publish(record, lo + 0x1000, hi);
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
    fn capture_faults_irq_returns_false_on_contention_and_rescans_for_owner() {
        let queue = PendingFaultQueue::new();
        // While another owner holds the pipeline claim, a contending IRQ must
        // record recapture_needed but return false (no spurious resched/soft-progress).
        assert!(queue.try_claim_drain());
        let contended_pending = VtdUnit::capture_faults_irq_with(&queue, || {
            panic!("contending caller must not access hardware");
        });
        assert!(!contended_pending);
        assert!(queue.recapture_needed.load(Ordering::Acquire));
        queue.release_drain();
        assert!(queue.has_work());

        // When a contender arrives during pass 0 of capture, the owner runs
        // one bounded recapture pass before releasing.
        let mut passes = 0usize;
        let idle_queue = PendingFaultQueue::new();
        let pending = VtdUnit::capture_faults_irq_with(&idle_queue, || {
            idle_queue.begin_capture();
            passes += 1;
            if passes == 1 {
                // Simulate a contender failing try_claim_capture during pass 0.
                assert!(!VtdUnit::capture_faults_irq_with(&idle_queue, || {
                    panic!("nested capture must contend");
                }));
            }
            crate::fault::FaultCaptureSummary {
                captured: 0,
                overflow: false,
                incomplete: false,
            }
        });
        assert_eq!(passes, 2);
        // Pass 1 re-checked hardware cleanly with zero faults and no further
        // contender, so no spurious soft-progress/reschedule wake is needed.
        assert!(!pending);
        assert!(!idle_queue.recapture_needed.load(Ordering::Acquire));
    }

    #[test]
    fn failed_fault_consumer_retries_without_republication() {
        let queue = PendingFaultQueue::new();
        let (record, lo, hi) = test_fault(9);
        queue.publish(record, lo, hi);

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
        queue.publish(low, low_lo, low_hi);
        queue.publish(high, high_lo, high_hi);

        queue.begin_drain();
        assert_eq!(queue.drain_with(1, |source_id, _| source_id == 1), 1);
        queue.release_drain();

        queue.publish(low, low_lo, low_hi);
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
        queue.publish(low, low_lo, low_hi);
        queue.publish(high, high_lo, high_hi);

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

    // The hosted inventory uses the historical bug name. Exhausting raw
    // detail slots must never escalate or lose the source-only audit record.
    #[test]
    fn detail_exhaustion_escalates_to_unit_overflow_quarantine() {
        let queue = PendingFaultQueue::new();
        let last = FAULT_DETAIL_SLOTS as u16;
        for sid in 0..=last {
            let (record, lo, hi) = test_fault(sid);
            queue.publish(record, lo, hi);
        }

        assert!(!queue.take_overflow());
        assert!(!queue.take_fresh_overflow());
        assert!(queue.detail(last - 1).is_some());
        assert!(queue.detail(last).is_none());
        assert!(queue.claim_pending_attempt(last));
        assert!(queue.take_fresh_fault(last));
        assert!(queue.take_pending_audit_log(last));
        queue.complete(last);
        assert!(!queue.claim_pending_attempt(last));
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
                bme_sweep_pending: false,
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

        // Pass 2: entry is already P=0, FPD=1 -> zero invalidations and at most
        // one rate-limited log, while still verifying BME with the live epoch.
        let outcome2 = apply_context_quarantine_entry(&mut entry);
        assert!(!entry.is_present());
        assert!(entry.is_fpd());
        assert!(outcome2.already_fpd_silent);
        assert!(!outcome2.fpd_written);
        let plan2 = plan_fault_quarantine(&mut registry, sid, outcome2);
        assert_eq!(plan2.disposition, QuarantineDisposition::AlreadyQuarantined);
        assert_eq!(plan2.invalidation, QuarantineInvalidation::None);
        assert!(plan2.needs_bme_disable);
        assert_eq!(plan2.bme_epoch, retry_plan.bme_epoch);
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
                bme_sweep_pending: false,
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

#[cfg(test)]
#[path = "regression_tests/quarantine_fpd.rs"]
mod quarantine_fpd_regression_tests;

#[cfg(test)]
#[path = "regression_tests/handoff.rs"]
mod handoff_tests;
