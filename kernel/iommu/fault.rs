//! VT-d Fault Handling and Recovery for Zero-OS
//!
//! This module provides IOMMU fault detection, logging, and device isolation
//! capabilities. DMA faults indicate potential security issues such as:
//! - Misconfigured device drivers
//! - Malicious devices attempting to access unauthorized memory
//! - Translation table corruption
//!
//! # Architecture
//!
//! ```text
//! +------------------+
//! |   DMA Request    |
//! +--------+---------+
//!          |
//!          v
//! +------------------+     Fault
//! |   VT-d IOMMU     |------------+
//! | (Translation)    |            |
//! +--------+---------+            |
//!          |                      v
//!          | Success     +------------------+
//!          v             | Fault Recording  |
//! +------------------+   | Registers (FRCD) |
//! | Physical Memory  |   +------------------+
//! +------------------+            |
//!                                 v
//!                        +------------------+
//!                        | Fault Handler    |
//!                        | - Log to audit   |
//!                        | - Isolate device |
//!                        +------------------+
//! ```
//!
//! # Security Model
//!
//! - **Audit logging**: All faults are logged with device ID, domain, address
//! - **Device isolation**: Option to disable bus mastering on faulting device
//! - **Bounded processing**: Complete CAP.NFR scan, bounded to 256 records
//! - **Fail-closed**: Faults default to audit + warn, optionally isolate
//!
//! # References
//!
//! - Intel VT-d Specification, Chapter 7 (Fault Logging)
//! - Intel VT-d Specification, Section 10.4.7 (Fault Recording Registers)

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

// ============================================================================
// Constants
// ============================================================================

/// Architectural maximum number of primary fault-recording registers.
/// CAP.NFR is an eight-bit zero-based count, so a complete bounded scan is at
/// most 256 entries. Scanning the complete hardware-owned set avoids clearing
/// PPF while an unvisited record still contains the sole durable source ID.
pub const MAX_FAULT_RECORDS: usize = 256;

/// Fault Recording entry size (128 bits = 16 bytes).
const FRCD_ENTRY_SIZE: usize = 16;

/// Fault-record valid / W1C bit in the high 64-bit word.
const FRCD_FAULT_VALID: u64 = 1 << 63;

/// Fault Status Register - Primary Fault Overflow (PFO) bit.
pub(crate) const FSTS_PFO: u32 = 1 << 0;

/// Fault Status Register - Primary Pending Fault (PPF) bit.
pub(crate) const FSTS_PPF: u32 = 1 << 1;

/// Fault Status Register - Fault Record Index mask (bits 15:8).
const FSTS_FRI_MASK: u32 = 0xFF << 8;
const FSTS_FRI_SHIFT: u32 = 8;

/// Fault Event Control Register - Interrupt Mask (IM) bit.
const FECTL_IM: u32 = 1 << 31;

// ============================================================================
// Fault Record Structure
// ============================================================================

/// VT-d fault reason codes.
///
/// These correspond to the FR (Fault Reason) field in fault recording registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultReason {
    /// Reserved or unknown fault code.
    Reserved,
    /// Root table entry not present.
    RootEntryNotPresent,
    /// Context entry not present.
    ContextEntryNotPresent,
    /// Context entry invalid.
    ContextEntryInvalid,
    /// Address beyond MGAW (Maximum Guest Address Width).
    AddressBeyondMgaw,
    /// Write request to read-only page.
    WriteToReadOnly,
    /// Read request to no-read page.
    ReadNotPermitted,
    /// Page table entry invalid.
    PageEntryInvalid,
    /// Root table memory could not be read.
    RootTableInvalid,
    /// Context table memory could not be read.
    ContextTableInvalid,
    /// Root table entry reserved bit set.
    RootEntryReserved,
    /// Context entry reserved bit set.
    ContextEntryReserved,
    /// Page table entry reserved bit set.
    PageEntryReserved,
    /// Invalid translation type.
    InvalidTranslationType,
    /// Unknown fault reason.
    Unknown(u8),
}

impl FaultReason {
    /// Decode fault reason from hardware code.
    pub fn from_code(code: u8) -> Self {
        match code {
            0x0 => Self::Reserved,
            0x1 => Self::RootEntryNotPresent,
            0x2 => Self::ContextEntryNotPresent,
            0x3 => Self::ContextEntryInvalid,
            0x4 => Self::AddressBeyondMgaw,
            0x5 => Self::WriteToReadOnly,
            0x6 => Self::ReadNotPermitted,
            0x7 => Self::PageEntryInvalid,
            0x8 => Self::RootTableInvalid,
            0x9 => Self::ContextTableInvalid,
            0xA => Self::RootEntryReserved,
            0xB => Self::ContextEntryReserved,
            0xC => Self::PageEntryReserved,
            0xD => Self::InvalidTranslationType,
            other => Self::Unknown(other),
        }
    }

    /// Check if this fault indicates a potential security issue.
    pub fn is_security_relevant(&self) -> bool {
        matches!(
            self,
            Self::WriteToReadOnly
                | Self::ReadNotPermitted
                | Self::AddressBeyondMgaw
                | Self::InvalidTranslationType
        )
    }
}

/// Fault type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultType {
    /// Primary (DMA) fault.
    Primary,
    /// Page request fault (ATS).
    PageRequest,
    /// Interrupt remapping fault.
    InterruptRemap,
    /// Unknown fault type.
    Unknown(u8),
}

impl FaultType {
    /// Decode fault type from hardware code.
    pub fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Primary,
            1 => Self::PageRequest,
            2 => Self::InterruptRemap,
            other => Self::Unknown(other),
        }
    }
}

/// Parsed VT-d fault record.
///
/// Contains all relevant information extracted from a fault recording register.
#[derive(Debug, Clone, Copy)]
pub struct FaultRecord {
    /// PCI Source ID (bus << 8 | device << 3 | function).
    pub source_id: u16,
    /// Domain ID associated with the fault.
    pub domain_id: u16,
    /// Fault reason code.
    pub fault_reason: FaultReason,
    /// Faulting address (page-aligned).
    pub fault_address: u64,
    /// Fault type (Primary, PageRequest, InterruptRemap).
    pub fault_type: FaultType,
    /// Whether this was a read (false) or write (true) request.
    pub is_write: bool,
    /// Whether the request was an execute request.
    pub is_execute: bool,
    /// Pasid present (for scalable mode).
    pub pasid_present: bool,
    /// PASID value (if present).
    pub pasid: u32,
}

impl FaultRecord {
    /// Decode one architecturally valid FRCD entry. The caller must retain the
    /// raw words until any required durable publication is complete; clearing
    /// the hardware F bit before publication loses the only source identity.
    pub fn from_raw(lo: u64, hi: u64) -> Option<Self> {
        if hi & FRCD_FAULT_VALID == 0 {
            return None;
        }
        let source_id = (hi & 0xFFFF) as u16;
        // P3-2-F4: supported legacy FRCD has FR at 39:32 and T at 62.
        // Scalable PASID/execute fields are not part of the accepted format.
        let reason = ((hi >> 32) & 0xFF) as u8;
        let fault_reason = FaultReason::from_code(reason);
        Some(Self {
            source_id,
            domain_id: 0,
            fault_reason,
            fault_address: lo & !0xFFF,
            fault_type: if (0x20..=0x26).contains(&reason) {
                FaultType::InterruptRemap
            } else {
                FaultType::Primary
            },
            is_write: hi & (1 << 62) == 0,
            is_execute: false,
            pasid_present: false,
            pasid: 0,
        })
    }

    /// Get the PCI bus number from source ID.
    #[inline]
    pub fn bus(&self) -> u8 {
        (self.source_id >> 8) as u8
    }

    /// Get the PCI device number from source ID.
    #[inline]
    pub fn device(&self) -> u8 {
        ((self.source_id >> 3) & 0x1F) as u8
    }

    /// Get the PCI function number from source ID.
    #[inline]
    pub fn function(&self) -> u8 {
        (self.source_id & 0x7) as u8
    }

    /// Format as BDF string for logging.
    pub fn bdf_string(&self) -> ([u8; 10], usize) {
        format_source_id_bdf(self.source_id)
    }
}

/// Format a 16-bit PCI Source ID (`bus << 8 | device << 3 | function`) as `bb:dd.f`.
pub(crate) fn format_source_id_bdf(source_id: u16) -> ([u8; 10], usize) {
    let mut buf = [0u8; 10];
    let bus = (source_id >> 8) as u8;
    let device_num = ((source_id >> 3) & 0x1F) as u8;
    let func = (source_id & 0x7) as u8;

    buf[0] = hex_char((bus >> 4) & 0xF);
    buf[1] = hex_char(bus & 0xF);
    buf[2] = b':';
    buf[3] = hex_char((device_num >> 4) & 0xF);
    buf[4] = hex_char(device_num & 0xF);
    buf[5] = b'.';
    buf[6] = hex_char(func & 0xF);

    (buf, 7)
}

/// Convert nibble to hex character.
fn hex_char(n: u8) -> u8 {
    if n < 10 {
        b'0' + n
    } else {
        b'a' + (n - 10)
    }
}

// ============================================================================
// Fault Handler Implementation
// ============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FaultCaptureSummary {
    pub captured: usize,
    pub overflow: bool,
    pub incomplete: bool,
}

/// Backend seam used by the IRQ capture path and deterministic hosted tests.
/// Implementations must preserve program order for MMIO reads/W1C writes.
pub(crate) trait FaultRegisterBackend {
    fn read_status(&mut self) -> u32;
    /// Return one stable record snapshot. MMIO implementations must inspect the
    /// high word first: hardware publishes the F bit last and retains the entry
    /// until software clears it, so reading the low word first can pair stale
    /// address bits with a newly-arrived high word.
    fn read_record(&mut self, index: usize) -> Option<(u64, u64)>;
    fn clear_record(&mut self, index: usize);
    fn clear_status(&mut self, mask: u32);
    fn mask_interrupts(&mut self);
}

struct MmioFaultBackend {
    reg_base: u64,
    fault_offset: usize,
}

impl MmioFaultBackend {
    fn record_base(&self, index: usize) -> Option<u64> {
        self.reg_base
            .checked_add(self.fault_offset as u64)
            .and_then(|base| {
                index
                    .checked_mul(FRCD_ENTRY_SIZE)
                    .and_then(|offset| base.checked_add(offset as u64))
            })
    }
}

impl FaultRegisterBackend for MmioFaultBackend {
    fn read_status(&mut self) -> u32 {
        unsafe { read_volatile((self.reg_base + 0x34) as *const u32) }
    }

    fn read_record(&mut self, index: usize) -> Option<(u64, u64)> {
        let base = self.record_base(index)?;
        let hi = unsafe { read_volatile((base + 8) as *const u64) };
        if hi & FRCD_FAULT_VALID == 0 {
            return Some((0, hi));
        }

        // Once F is observed, hardware owns an immutable record until the W1C.
        // Re-reading the high word rejects a malformed/torn aperture rather
        // than acknowledging a source ID paired with the wrong address.
        let lo = unsafe { read_volatile(base as *const u64) };
        let verify_hi = unsafe { read_volatile((base + 8) as *const u64) };
        if verify_hi != hi {
            return None;
        }
        Some((lo, hi))
    }

    fn clear_record(&mut self, index: usize) {
        if let Some(base) = self.record_base(index) {
            unsafe { write_volatile((base + 8) as *mut u64, FRCD_FAULT_VALID) };
        }
    }

    fn clear_status(&mut self, mask: u32) {
        if mask != 0 {
            unsafe { write_volatile((self.reg_base + 0x34) as *mut u32, mask) };
        }
    }

    fn mask_interrupts(&mut self) {
        unsafe { set_fault_interrupt_enabled(self.reg_base, false) };
    }
}

/// Capture bounded FRCD state without allocation or locks. Every accepted
/// source/detail publication happens before the corresponding FRCD F-bit W1C,
/// and only PFO is acknowledged in FSTS (PPF and FRI are read-only).
pub(crate) fn capture_fault_records_with_backend<B, P, O>(
    backend: &mut B,
    num_fault_regs: usize,
    mut publish: P,
    mut publish_overflow: O,
) -> FaultCaptureSummary
where
    B: FaultRegisterBackend,
    P: FnMut(FaultRecord, u64, u64),
    O: FnMut(),
{
    // Hardware may have dropped records while PFO was set. Drain every
    // identifiable SID, verify all FRCD.F bits cleared (PPF == 0) before
    // acknowledging PFO per Intel VT-d §7.2.1, then rescan even if PPF cleared.
    // Re-read FSTS after each scan so mid-scan PFO reassertion is never missed.
    // Only persistent overflow after bounded recovery warrants revoking
    // unrelated contexts. Bound total work even under continuous faults.
    const PFO_RESCANS: usize = 2;
    let mut summary = FaultCaptureSummary::default();
    let mut status = backend.read_status();
    if status & (FSTS_PFO | FSTS_PPF) == 0 {
        return summary;
    }
    if !(1..=MAX_FAULT_RECORDS).contains(&num_fault_regs) {
        summary.incomplete = true;
        return summary;
    }
    for pass in 0..=PFO_RESCANS {
        let mut pass_incomplete = false;
        let mut index = ((status & FSTS_FRI_MASK) >> FSTS_FRI_SHIFT) as usize % num_fault_regs;
        for _ in 0..num_fault_regs {
            let Some((lo, hi)) = backend.read_record(index) else {
                // Leave unstable evidence intact for the next capture.
                pass_incomplete = true;
                summary.incomplete = true;
                index = (index + 1) % num_fault_regs;
                continue;
            };
            if let Some(record) = FaultRecord::from_raw(lo, hi) {
                publish(record, lo, hi);
                fence(Ordering::SeqCst);
                backend.clear_record(index);
                summary.captured += 1;
            }
            index = (index + 1) % num_fault_regs;
        }
        if pass_incomplete {
            // Retain PFO until every FRCD entry can be read and cleared cleanly.
            break;
        }
        status = backend.read_status();
        if status & FSTS_PFO == 0 {
            if status & FSTS_PPF != 0 {
                // New record arrived in an already-visited slot; request recapture.
                summary.incomplete = true;
            }
            break;
        }
        if status & FSTS_PPF != 0 {
            // Intel VT-d §7.2.1 requires clearing all pending FRCD.F bits
            // (PPF == 0) before acknowledging PFO.
            if pass == PFO_RESCANS {
                summary.overflow = true;
                summary.incomplete = true;
                publish_overflow();
                fence(Ordering::SeqCst);
                backend.mask_interrupts();
            }
            continue;
        }
        fence(Ordering::SeqCst);
        backend.clear_status(FSTS_PFO);
        status = backend.read_status();
        if pass == PFO_RESCANS {
            if status & FSTS_PFO != 0 {
                summary.overflow = true;
                publish_overflow();
                fence(Ordering::SeqCst);
                backend.mask_interrupts();
            }
            if status & FSTS_PPF != 0 {
                summary.incomplete = true;
            }
        }
    }
    summary
}

/// MMIO entry for [`capture_fault_records_with_backend`].
///
/// # Safety
/// `reg_base`, `fault_offset`, and the CAP-derived register count must describe
/// one mapped VT-d register aperture that remains valid for the call.
pub(crate) unsafe fn capture_fault_records_mmio<P, O>(
    reg_base: u64,
    fault_offset: usize,
    num_fault_regs: usize,
    publish: P,
    publish_overflow: O,
) -> FaultCaptureSummary
where
    P: FnMut(FaultRecord, u64, u64),
    O: FnMut(),
{
    let mut backend = MmioFaultBackend {
        reg_base,
        fault_offset,
    };
    capture_fault_records_with_backend(&mut backend, num_fault_regs, publish, publish_overflow)
}

/// Fault handler configuration.
#[derive(Debug, Clone, Copy)]
pub struct FaultConfig {
    /// Whether to isolate (disable bus mastering) faulting devices.
    pub isolate_devices: bool,
    /// Whether to log faults to audit subsystem.
    pub audit_logging: bool,
    /// Whether to print faults to console.
    pub console_logging: bool,
}

impl Default for FaultConfig {
    fn default() -> Self {
        Self {
            isolate_devices: true,
            audit_logging: true,
            console_logging: true,
        }
    }
}

/// Rate-limit decision for console and audit output on a faulting source ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaultLogDecision {
    /// Emit full fault record to console and audit.
    EmitFull,
    /// Emit a single rate-limited suppression notice for a repeating quarantined SID.
    EmitSuppressedNotice,
    /// Suppress console and audit output completely.
    Suppress,
}

const FAULT_LOG_RL_SLOTS: usize = 64;

#[derive(Debug, Clone, Copy)]
struct FaultLogRlSlot {
    occupied: bool,
    unit_index: u16,
    source_id: u16,
    suppressed: u32,
}

impl FaultLogRlSlot {
    const fn empty() -> Self {
        Self {
            occupied: false,
            unit_index: 0,
            source_id: 0,
            suppressed: 0,
        }
    }
}

/// Zero-allocation per-`(unit, source_id)` fault log and audit rate limiter.
///
/// Prevents a faulty or hostile quarantined device that keeps triggering DMA
/// faults (for example hardware that ignores `ContextEntry::FPD`) from
/// flooding the kernel console or evicting the audit ring.
pub(crate) struct FaultLogRateLimiter {
    slots: [FaultLogRlSlot; FAULT_LOG_RL_SLOTS],
    overflow_notice_emitted: bool,
}

impl FaultLogRateLimiter {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { FaultLogRlSlot::empty() }; FAULT_LOG_RL_SLOTS],
            overflow_notice_emitted: false,
        }
    }

    pub(crate) fn decide(
        &mut self,
        unit_index: usize,
        source_id: u16,
        newly_quarantined: bool,
    ) -> FaultLogDecision {
        let unit_u16 = unit_index.min(u16::MAX as usize) as u16;
        if let Some(pos) = self
            .slots
            .iter()
            .position(|s| s.occupied && s.unit_index == unit_u16 && s.source_id == source_id)
        {
            let slot = &mut self.slots[pos];
            if newly_quarantined {
                slot.suppressed = 0;
                return FaultLogDecision::EmitFull;
            }
            let prev = slot.suppressed;
            slot.suppressed = prev.saturating_add(1);
            return if prev == 0 {
                FaultLogDecision::EmitSuppressedNotice
            } else {
                FaultLogDecision::Suppress
            };
        }

        if let Some(free) = self.slots.iter().position(|s| !s.occupied) {
            self.slots[free] = FaultLogRlSlot {
                occupied: true,
                unit_index: unit_u16,
                source_id,
                suppressed: if newly_quarantined { 0 } else { 1 },
            };
            return if newly_quarantined {
                FaultLogDecision::EmitFull
            } else {
                FaultLogDecision::EmitSuppressedNotice
            };
        }

        // All 64 per-SID slots are occupied. Never evict an existing slot for a
        // repeat fault (which would reset its suppression counter and allow a
        // 65-SID flood to bypass rate limiting); emit at most one global
        // overflow notice for repeats and suppress thereafter.
        if newly_quarantined {
            return FaultLogDecision::EmitFull;
        }
        if !self.overflow_notice_emitted {
            self.overflow_notice_emitted = true;
            FaultLogDecision::EmitSuppressedNotice
        } else {
            FaultLogDecision::Suppress
        }
    }

    pub(crate) fn should_log_retry(
        &mut self,
        unit_index: usize,
        source_id: u16,
        first_failure: bool,
    ) -> bool {
        let unit_u16 = unit_index.min(u16::MAX as usize) as u16;
        if let Some(pos) = self
            .slots
            .iter()
            .position(|s| s.occupied && s.unit_index == unit_u16 && s.source_id == source_id)
        {
            let slot = &mut self.slots[pos];
            if first_failure {
                slot.suppressed = 1;
                return true;
            }
            slot.suppressed = slot.suppressed.saturating_add(1);
            return false;
        }

        if let Some(free) = self.slots.iter().position(|s| !s.occupied) {
            self.slots[free] = FaultLogRlSlot {
                occupied: true,
                unit_index: unit_u16,
                source_id,
                suppressed: 1,
            };
            return true;
        }

        if first_failure {
            return true;
        }
        if !self.overflow_notice_emitted {
            self.overflow_notice_emitted = true;
            true
        } else {
            false
        }
    }

    pub(crate) fn clear(&mut self, unit_index: usize, source_id: u16) {
        let unit_u16 = unit_index.min(u16::MAX as usize) as u16;
        let mut freed = false;
        for slot in &mut self.slots {
            if slot.occupied && slot.unit_index == unit_u16 && slot.source_id == source_id {
                *slot = FaultLogRlSlot::empty();
                freed = true;
            }
        }
        if freed {
            self.overflow_notice_emitted = false;
        }
    }
}

static FAULT_LOG_RATE_LIMITER: spin::Mutex<FaultLogRateLimiter> =
    spin::Mutex::new(FaultLogRateLimiter::new());

static RETRY_LOG_RATE_LIMITER: spin::Mutex<FaultLogRateLimiter> =
    spin::Mutex::new(FaultLogRateLimiter::new());

static FULL_QUARANTINE_RETRY_LOGGED_MASK: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static FULL_QUARANTINE_RETRY_OVERFLOW_LOGGED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static BME_RETRY_LOGGED_MASK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static BME_RETRY_OVERFLOW_LOGGED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Decide whether console/audit output should be emitted for `(unit_index, source_id)`.
pub(crate) fn decide_fault_log(
    unit_index: usize,
    source_id: u16,
    newly_quarantined: bool,
) -> FaultLogDecision {
    FAULT_LOG_RATE_LIMITER
        .lock()
        .decide(unit_index, source_id, newly_quarantined)
}

/// Rate-limit repeated console error logs when per-SID quarantine invalidation
/// keeps failing across retries. `first_failure` is true when this SID's
/// pending hardware fault record is being audited for the first time, ensuring
/// the initial failure of a 65th+ distinct SID is never silently suppressed.
pub(crate) fn should_log_quarantine_retry(
    unit_index: usize,
    source_id: u16,
    first_failure: bool,
) -> bool {
    RETRY_LOG_RATE_LIMITER
        .lock()
        .should_log_retry(unit_index, source_id, first_failure)
}

/// Clear per-SID retry log suppression once quarantine succeeds again.
pub(crate) fn clear_quarantine_retry_log(unit_index: usize, source_id: u16) {
    RETRY_LOG_RATE_LIMITER.lock().clear(unit_index, source_id);
}

/// Rate-limit repeated console error logs when full-unit overflow quarantine
/// keeps failing across retries.
pub(crate) fn should_log_full_quarantine_retry(unit_index: usize) -> bool {
    if unit_index < 64 {
        let bit = 1u64 << unit_index;
        (FULL_QUARANTINE_RETRY_LOGGED_MASK.fetch_or(bit, core::sync::atomic::Ordering::AcqRel)
            & bit)
            == 0
    } else {
        !FULL_QUARANTINE_RETRY_OVERFLOW_LOGGED.swap(true, core::sync::atomic::Ordering::AcqRel)
    }
}

/// Clear full-unit retry log suppression once overflow quarantine succeeds.
pub(crate) fn clear_full_quarantine_retry_log(unit_index: usize) {
    if unit_index < 64 {
        let bit = 1u64 << unit_index;
        FULL_QUARANTINE_RETRY_LOGGED_MASK.fetch_and(!bit, core::sync::atomic::Ordering::AcqRel);
    } else {
        FULL_QUARANTINE_RETRY_OVERFLOW_LOGGED.store(false, core::sync::atomic::Ordering::Release);
    }
}

/// Rate-limit repeated console error logs when background BME isolation sweeps
/// keep failing across retries (tracked separately from full-unit cache
/// invalidation failures so neither suppresses the other).
pub(crate) fn should_log_bme_retry(unit_index: usize) -> bool {
    if unit_index < 64 {
        let bit = 1u64 << unit_index;
        (BME_RETRY_LOGGED_MASK.fetch_or(bit, core::sync::atomic::Ordering::AcqRel) & bit) == 0
    } else {
        !BME_RETRY_OVERFLOW_LOGGED.swap(true, core::sync::atomic::Ordering::AcqRel)
    }
}

/// Clear background BME retry log suppression once all pending BME disables
/// succeed for `unit_index`.
pub(crate) fn clear_bme_retry_log(unit_index: usize) {
    if unit_index < 64 {
        let bit = 1u64 << unit_index;
        BME_RETRY_LOGGED_MASK.fetch_and(!bit, core::sync::atomic::Ordering::AcqRel);
    } else {
        BME_RETRY_OVERFLOW_LOGGED.store(false, core::sync::atomic::Ordering::Release);
    }
}

/// Enable or disable fault event interrupts.
///
/// # Arguments
///
/// * `reg_base` - VT-d register base address
/// * `enable` - true to enable interrupts, false to disable
///
/// # Safety
///
/// Caller must ensure `reg_base` is a valid MMIO address.
pub(crate) unsafe fn set_fault_interrupt_enabled(reg_base: u64, enable: bool) {
    const VTD_REG_FECTL: usize = 0x38;

    let mut ctl = read_volatile((reg_base + VTD_REG_FECTL as u64) as *const u32);

    if enable {
        ctl &= !FECTL_IM; // Clear interrupt mask
    } else {
        ctl |= FECTL_IM; // Set interrupt mask
    }

    write_volatile((reg_base + VTD_REG_FECTL as u64) as *mut u32, ctl);
}

/// Log a fault record to the kernel console.
pub fn log_fault_to_console(record: &FaultRecord, unit_index: usize) {
    let (bdf, _len) = record.bdf_string();
    let bdf_str = core::str::from_utf8(&bdf[..7]).unwrap_or("??:??.?");

    kprintln!(
        "[IOMMU] Unit {}: DMA fault from {} addr={:#x} reason={:?} type={:?}{}{}",
        unit_index,
        bdf_str,
        record.fault_address,
        record.fault_reason,
        record.fault_type,
        if record.is_write { " [W]" } else { " [R]" },
        if record.fault_reason.is_security_relevant() {
            " [SECURITY]"
        } else {
            ""
        }
    );
}

/// Log a source-only fault when raw FRCD detail slots were exhausted, without
/// fabricating a zero fault address or read/write direction.
pub(crate) fn log_source_only_fault_to_console(source_id: u16, unit_index: usize) {
    let (bdf, _len) = format_source_id_bdf(source_id);
    let _bdf_str = core::str::from_utf8(&bdf[..7]).unwrap_or("??:??.?");
    let _ = unit_index;
    kprintln!(
        "[IOMMU] Unit {}: DMA fault from {} addr=unknown access=unknown (raw fault details unavailable)",
        unit_index,
        _bdf_str
    );
}

/// Log a fault record to the audit subsystem.
#[cfg(feature = "audit")]
pub fn log_fault_to_audit(record: &FaultRecord, unit_index: usize) {
    use audit::{emit_security_event, AuditEventType, AuditSecurityClass};

    emit_security_event(
        AuditEventType::IommuFault,
        AuditSecurityClass::DmaViolation,
        record.source_id as u64,
        record.fault_address,
        unit_index as u64,
    );
}

#[cfg(not(feature = "audit"))]
pub fn log_fault_to_audit(_record: &FaultRecord, _unit_index: usize) {
    // Audit disabled at compile time
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::rc::Rc;
    use alloc::vec;
    use core::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Published(u16),
        OverflowPublished,
        RecordCleared(usize),
        InterruptMasked,
        StatusCleared(u32),
    }

    struct FakeBackend {
        status: u32,
        records: alloc::vec::Vec<(u64, u64)>,
        events: Rc<RefCell<alloc::vec::Vec<Event>>>,
    }

    impl FaultRegisterBackend for FakeBackend {
        fn read_status(&mut self) -> u32 {
            // Model hardware PPF as the logical OR of valid FRCD entries while
            // retaining explicit PPF when testing empty/unreadable record banks.
            let has_valid = self
                .records
                .iter()
                .any(|(_, hi)| hi & FRCD_FAULT_VALID != 0);
            let ppf = if has_valid || (self.records.is_empty() && (self.status & FSTS_PPF != 0)) {
                FSTS_PPF
            } else {
                0
            };
            (self.status & !FSTS_PPF) | ppf
        }

        fn read_record(&mut self, index: usize) -> Option<(u64, u64)> {
            self.records.get(index).copied()
        }

        fn clear_record(&mut self, index: usize) {
            self.records[index] = (0, 0);
            self.events.borrow_mut().push(Event::RecordCleared(index));
        }

        fn clear_status(&mut self, mask: u32) {
            self.events.borrow_mut().push(Event::StatusCleared(mask));
        }

        fn mask_interrupts(&mut self) {
            self.events.borrow_mut().push(Event::InterruptMasked);
        }
    }

    fn raw_fault(source_id: u16) -> (u64, u64) {
        (
            0x1234_5000,
            (1u64 << 63) | u64::from(source_id) | (5u64 << 32),
        )
    }

    #[test]
    fn test_fault_reason_decode() {
        assert_eq!(
            FaultReason::from_code(0x1),
            FaultReason::RootEntryNotPresent
        );
        assert_eq!(FaultReason::from_code(0x5), FaultReason::WriteToReadOnly);
        assert!(matches!(
            FaultReason::from_code(0xFF),
            FaultReason::Unknown(0xFF)
        ));
    }

    #[test]
    fn legacy_frcd_literal_records_decode_direction_independently_of_reason() {
        for (hi, reason, write) in [
            (0x8000_0005_0000_0028, FaultReason::WriteToReadOnly, true),
            (0xc000_0006_0000_0028, FaultReason::ReadNotPermitted, false),
            (
                0x8000_0002_0000_0028,
                FaultReason::ContextEntryNotPresent,
                true,
            ),
            (
                0xc000_0002_0000_0028,
                FaultReason::ContextEntryNotPresent,
                false,
            ),
        ] {
            let record = FaultRecord::from_raw(0x1234_5678, hi).unwrap();
            assert_eq!(record.source_id, 0x28);
            assert_eq!(record.fault_address, 0x1234_5000);
            assert_eq!(record.fault_reason, reason);
            assert_eq!(record.is_write, write);
            assert_eq!(record.fault_type, FaultType::Primary);
            assert!(!record.pasid_present && !record.is_execute);
            assert_eq!(record.pasid, 0);
        }
        assert!(FaultRecord::from_raw(0, 0x4000_0006_0000_0028).is_none());
        assert_eq!(
            FaultRecord::from_raw(0, 0x8000_0022_0000_0028)
                .unwrap()
                .fault_type,
            FaultType::InterruptRemap
        );
        for (code, reason) in [
            (8, FaultReason::RootTableInvalid),
            (9, FaultReason::ContextTableInvalid),
            (10, FaultReason::RootEntryReserved),
            (11, FaultReason::ContextEntryReserved),
            (12, FaultReason::PageEntryReserved),
            (13, FaultReason::InvalidTranslationType),
        ] {
            assert_eq!(FaultReason::from_code(code), reason);
        }
    }

    #[test]
    fn test_fault_record_bdf() {
        let record = FaultRecord {
            source_id: 0x1234, // bus=0x12, dev=0x06, func=0x4
            domain_id: 0,
            fault_reason: FaultReason::WriteToReadOnly,
            fault_address: 0x1000,
            fault_type: FaultType::Primary,
            is_write: true,
            is_execute: false,
            pasid_present: false,
            pasid: 0,
        };

        assert_eq!(record.bus(), 0x12);
        assert_eq!(record.device(), 0x06);
        assert_eq!(record.function(), 0x04);
    }

    #[test]
    fn test_security_relevant() {
        assert!(FaultReason::WriteToReadOnly.is_security_relevant());
        assert!(FaultReason::AddressBeyondMgaw.is_security_relevant());
        assert!(!FaultReason::RootEntryNotPresent.is_security_relevant());
    }

    #[test]
    fn fault_publication_precedes_record_w1c() {
        let events = Rc::new(RefCell::new(alloc::vec::Vec::new()));
        let mut backend = FakeBackend {
            status: FSTS_PPF,
            records: vec![raw_fault(0x1234)],
            events: Rc::clone(&events),
        };
        let publish_events = Rc::clone(&events);
        let overflow_events = Rc::clone(&events);
        let summary = capture_fault_records_with_backend(
            &mut backend,
            1,
            move |record, _, _| {
                publish_events
                    .borrow_mut()
                    .push(Event::Published(record.source_id));
            },
            move || {
                overflow_events.borrow_mut().push(Event::OverflowPublished);
            },
        );
        assert_eq!(summary.captured, 1);
        let events = events.borrow();
        let published = events
            .iter()
            .position(|event| *event == Event::Published(0x1234))
            .expect("publication event");
        let cleared = events
            .iter()
            .position(|event| *event == Event::RecordCleared(0))
            .expect("record W1C event");
        assert!(published < cleared);
    }

    // Keep the hosted inventory name. Only persistent PFO triggers the
    // software overflow and mask, after bounded W1C/rescan attempts.
    #[test]
    fn overflow_is_published_and_masked_before_status_w1c() {
        let events = Rc::new(RefCell::new(alloc::vec::Vec::new()));
        let mut backend = FakeBackend {
            status: FSTS_PFO | FSTS_PPF,
            records: vec![raw_fault(7)],
            events: Rc::clone(&events),
        };
        let overflow_events = Rc::clone(&events);
        let summary = capture_fault_records_with_backend(
            &mut backend,
            1,
            |_, _, _| {},
            move || {
                overflow_events.borrow_mut().push(Event::OverflowPublished);
            },
        );
        assert!(summary.overflow);
        let events = events.borrow();
        let published = events
            .iter()
            .position(|event| *event == Event::OverflowPublished)
            .expect("overflow publication");
        let masked = events
            .iter()
            .position(|event| *event == Event::InterruptMasked)
            .expect("interrupt mask");
        assert!(published < masked);
        assert_eq!(events[published - 1], Event::StatusCleared(FSTS_PFO));
        assert_eq!(summary.captured, 1);
        assert_eq!(
            events
                .iter()
                .filter(|e| **e == Event::StatusCleared(FSTS_PFO))
                .count(),
            3
        );
    }

    // Keep the hosted inventory name. SID publication is now infallible.
    // An unstable read retains the FRCD for retry without masking the unit.
    #[test]
    fn rejected_publication_retains_frcd_and_masks_capture() {
        let events = Rc::new(RefCell::new(alloc::vec::Vec::new()));
        let mut backend = FakeBackend {
            status: FSTS_PPF,
            records: vec![],
            events: Rc::clone(&events),
        };
        let summary =
            capture_fault_records_with_backend(&mut backend, 1, |_, _, _| panic!(), || panic!());
        assert!(!summary.overflow);
        assert!(summary.incomplete);
        assert!(events.borrow().is_empty());

        backend.records.push(raw_fault(7));
        let retry = capture_fault_records_with_backend(
            &mut backend,
            1,
            |record, _, _| assert_eq!(record.source_id, 7),
            || panic!(),
        );
        assert_eq!(retry.captured, 1);
        assert!(!retry.incomplete && !retry.overflow);
        assert_eq!(&*events.borrow(), &[Event::RecordCleared(0)]);
    }

    #[test]
    fn fault_log_rate_limiter_caps_repeated_quarantined_sid_logs() {
        assert!(FaultConfig::default().isolate_devices);
        let mut rl = FaultLogRateLimiter::new();
        // First quarantine emits the full record.
        assert_eq!(rl.decide(0, 0x0108, true), FaultLogDecision::EmitFull);
        // First repeat while already quarantined emits at most one suppression notice.
        assert_eq!(
            rl.decide(0, 0x0108, false),
            FaultLogDecision::EmitSuppressedNotice
        );
        // Subsequent repeats are completely suppressed.
        for _ in 0..100 {
            assert_eq!(rl.decide(0, 0x0108, false), FaultLogDecision::Suppress);
        }
        // An independent SID on the same unit still gets its own full log.
        assert_eq!(rl.decide(0, 0x0200, true), FaultLogDecision::EmitFull);

        // Overflowing past 64 distinct SIDs must never reset suppression via eviction.
        let mut rl_over = FaultLogRateLimiter::new();
        for sid in 0..80u16 {
            assert_eq!(rl_over.decide(0, sid, true), FaultLogDecision::EmitFull);
        }
        let mut notices = 0usize;
        for _round in 0..3 {
            for sid in 0..80u16 {
                match rl_over.decide(0, sid, false) {
                    FaultLogDecision::EmitSuppressedNotice => notices += 1,
                    FaultLogDecision::Suppress => {}
                    FaultLogDecision::EmitFull => panic!("repeat must never emit full"),
                }
            }
        }
        assert_eq!(
            notices,
            FAULT_LOG_RL_SLOTS + 1,
            "repeats across >64 SIDs must emit at most 64 per-SID + 1 overflow notice"
        );
    }

    #[test]
    fn incomplete_scan_does_not_acknowledge_pfo() {
        let events = Rc::new(RefCell::new(alloc::vec::Vec::new()));
        let mut backend = FakeBackend {
            status: FSTS_PFO | FSTS_PPF,
            records: vec![],
            events: Rc::clone(&events),
        };
        let summary =
            capture_fault_records_with_backend(&mut backend, 1, |_, _, _| panic!(), || panic!());
        assert!(summary.incomplete);
        assert!(!summary.overflow);
        assert!(
            events.borrow().is_empty(),
            "incomplete FRCD pass must retain PFO and avoid masking"
        );
    }

    #[test]
    fn mid_scan_pfo_and_new_record_drains_ppf_before_pfo_w1c() {
        struct MidScanOverflowBackend {
            pfo: bool,
            records: alloc::vec::Vec<(u64, u64)>,
            injected: bool,
            events: alloc::vec::Vec<Event>,
        }

        impl FaultRegisterBackend for MidScanOverflowBackend {
            fn read_status(&mut self) -> u32 {
                let ppf = if self
                    .records
                    .iter()
                    .any(|(_, hi)| hi & FRCD_FAULT_VALID != 0)
                {
                    FSTS_PPF
                } else {
                    0
                };
                (if self.pfo { FSTS_PFO } else { 0 }) | ppf
            }

            fn read_record(&mut self, index: usize) -> Option<(u64, u64)> {
                let val = self.records[index];
                // After slot 0 is read & cleared, inject a late record into
                // slot 0 alongside PFO while scanning slot 1.
                if index == 1 && !self.injected {
                    self.injected = true;
                    self.records[0] = raw_fault(0x22);
                    self.pfo = true;
                }
                Some(val)
            }

            fn clear_record(&mut self, index: usize) {
                self.records[index] = (0, 0);
                self.events.push(Event::RecordCleared(index));
            }

            fn clear_status(&mut self, mask: u32) {
                assert_eq!(mask, FSTS_PFO);
                assert!(
                    self.records
                        .iter()
                        .all(|(_, hi)| hi & FRCD_FAULT_VALID == 0),
                    "VT-d §7.2.1 forbids clearing PFO while any FRCD.F bit (PPF) is still set"
                );
                self.pfo = false;
                self.events.push(Event::StatusCleared(mask));
            }

            fn mask_interrupts(&mut self) {
                self.events.push(Event::InterruptMasked);
            }
        }

        let mut backend = MidScanOverflowBackend {
            pfo: false,
            records: vec![raw_fault(0x11), (0, 0)],
            injected: false,
            events: alloc::vec::Vec::new(),
        };
        let mut seen = alloc::vec::Vec::new();
        let summary = capture_fault_records_with_backend(
            &mut backend,
            2,
            |rec, _, _| seen.push(rec.source_id),
            || panic!("recovered mid-scan PFO must not escalate to unit overflow"),
        );
        assert_eq!(seen, alloc::vec![0x11, 0x22]);
        assert_eq!(summary.captured, 2);
        assert!(!summary.overflow && !summary.incomplete);
        assert!(!backend.pfo);
        assert_eq!(
            backend.events,
            alloc::vec![
                Event::RecordCleared(0),
                Event::RecordCleared(0),
                Event::StatusCleared(FSTS_PFO),
            ]
        );
    }
}
