//! AHCI 1.3.1 / SATA & ATAPI storage driver (`PCI class 01:06:01`).
//!
//! Discovers AHCI Host Bus Adapters via PCIe ECAM / legacy PCI configuration space,
//! enforces fail-closed IOMMU attachment before BAR5 (ABAR) mapping and Bus Master
//! activation, allocates IOMMU-backed DMA buffers (`clb`, `fb`, `ctba`, `io_bounce`),
//! probes active SATA disk ports (`PxSIG == 0x0000_0101` -> `/dev/sd*`) and ATAPI
//! optical ports (`PxSIG == 0xEB14_0101` -> `/dev/sr*`), executes `IDENTIFY DEVICE`,
//! `READ/WRITE DMA EXT`, `FLUSH CACHE EXT`, and SCSI-over-ATAPI `PACKET` commands
//! (`TEST UNIT READY`, `REQUEST SENSE`, `INQUIRY`, `READ CAPACITY (10)`, `READ (10)`),
//! and exposes them through [`BlockDevice`] with RAII quiescence/quarantine rollback.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::{addr_of, read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering};
use spin::Mutex;

use iommu::IommuError;
use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};

use crate::pcie::{self, PciBdf};
#[cfg(test)]
use crate::SCSI_ASC_MEDIUM_MAY_HAVE_CHANGED;
use crate::{
    parse_scsi_sense, ScsiSenseInfo, SCSI_ASC_POWER_ON_OR_RESET, SCSI_SENSE_UNIT_ATTENTION,
};
use crate::{
    Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee, MappedMmioWindow,
    ProbedBlockDevice, BLOCK_DEV_MAJOR, SR_DEV_MAJOR,
};

// ============================================================================
// PCI & AHCI 1.3.1 Constants
// ============================================================================

const PCI_REG_VENDOR_ID: u16 = 0x00;
const PCI_REG_CLASS_REV: u16 = 0x08;
const PCI_REG_HEADER_TYPE: u16 = 0x0E;
const PCI_REG_SECONDARY_BUS: u16 = 0x19;

const PCI_CLASS_STORAGE: u8 = 0x01;
const PCI_SUBCLASS_SATA: u8 = 0x06;
const PCI_PROGIF_AHCI: u8 = 0x01;
const PCI_CLASS_BRIDGE: u8 = 0x06;
const PCI_SUBCLASS_PCI_BRIDGE: u8 = 0x04;

/// AHCI ABAR is PCI BAR5 (offset 0x24).
const AHCI_ABAR_INDEX: u8 = 5;
/// Minimum ABAR size covering Generic Host Control (`0x000..0x100`) and all 32 ports (`0x100..0x1100`).
const AHCI_MIN_ABAR_BYTES: u64 = 0x1000;
const AHCI_MAX_MAPPED_ABAR_BYTES: usize = 0x2000;

/// HBA Generic Host Control registers (offsets from ABAR).
const HBA_REG_CAP: usize = 0x00;
const HBA_REG_GHC: usize = 0x04;
const HBA_REG_IS: usize = 0x08;
const HBA_REG_PI: usize = 0x0C;
const HBA_REG_VS: usize = 0x10;

const HBA_CAP_S64A: u32 = 1 << 31; // Supports 64-bit Addressing
const HBA_GHC_AE: u32 = 1 << 31; // AHCI Enable
const HBA_GHC_IE: u32 = 1 << 1; // Interrupt Enable
const HBA_GHC_HR: u32 = 1 << 0; // HBA Reset

/// Port register base: `0x100 + port * 0x80`.
const AHCI_PORT_BASE: usize = 0x100;
const AHCI_PORT_STRIDE: usize = 0x80;

/// Per-port register offsets relative to `AHCI_PORT_BASE + port * AHCI_PORT_STRIDE`.
const PORT_REG_CLB: usize = 0x00; // Command List Base Address (1 KiB aligned)
const PORT_REG_CLBU: usize = 0x04; // Command List Base Address Upper 32 bits
const PORT_REG_FB: usize = 0x08; // FIS Base Address (256 B aligned)
const PORT_REG_FBU: usize = 0x0C; // FIS Base Address Upper 32 bits
const PORT_REG_IS: usize = 0x10; // Interrupt Status
const PORT_REG_IE: usize = 0x14; // Interrupt Enable
const PORT_REG_CMD: usize = 0x18; // Command and Status
const PORT_REG_TFD: usize = 0x20; // Task File Data
const PORT_REG_SIG: usize = 0x24; // Signature
const PORT_REG_SSTS: usize = 0x28; // SATA Status (SCR0: SStatus)
const PORT_REG_SERR: usize = 0x30; // SATA Error (SCR1: SError)
const PORT_REG_CI: usize = 0x38; // Command Issue

const PORT_CMD_ST: u32 = 1 << 0; // Start
const PORT_CMD_FRE: u32 = 1 << 4; // FIS Receive Enable
const PORT_CMD_FR: u32 = 1 << 14; // FIS Receive Running
const PORT_CMD_CR: u32 = 1 << 15; // Command List Running

const PORT_IS_TFES: u32 = 1 << 30; // Task File Error Status
const PORT_TFD_ERR: u32 = 1 << 0; // ATA Error
const PORT_TFD_DRQ: u32 = 1 << 3; // Data Transfer Requested
const PORT_TFD_DF: u32 = 1 << 5; // Device Fault
const PORT_TFD_BSY: u32 = 1 << 7; // Interface Busy

/// Standard SATA disk signature (`PxSIG`).
pub const SATA_SIG_ATA: u32 = 0x0000_0101;
/// Standard SATAPI / ATAPI optical drive signature (`PxSIG`).
pub const SATA_SIG_ATAPI: u32 = 0xEB14_0101;
const SSTS_DET_PRESENT: u32 = 0x03;
const SSTS_IPM_ACTIVE: u32 = 0x01;

/// Command Header ATAPI flag bit (`A`, bit 5).
const CMD_HDR_ATAPI: u16 = 1 << 5;

/// FIS & ATA commands.
const FIS_TYPE_REG_H2D: u8 = 0x27;
const ATA_CMD_READ_DMA_EXT: u8 = 0x25;
const ATA_CMD_WRITE_DMA_EXT: u8 = 0x35;
const ATA_CMD_PACKET: u8 = 0xA0;
const ATA_CMD_FLUSH_CACHE_EXT: u8 = 0xEA;
const ATA_CMD_IDENTIFY: u8 = 0xEC;

/// ATAPI SCSI opcodes sent via `ATA_CMD_PACKET` (12-byte CDB at `CTBA + 0x40`).
const SCSI_CMD_TEST_UNIT_READY: u8 = 0x00;
const SCSI_CMD_REQUEST_SENSE: u8 = 0x03;
const SCSI_CMD_INQUIRY: u8 = 0x12;
const SCSI_CMD_READ_CAPACITY_10: u8 = 0x25;
const SCSI_CMD_READ_10: u8 = 0x28;

const ATAPI_SECTOR_SIZE: u32 = 2048;
const AHCI_PAGE_SIZE: usize = 4096;
/// Bounce buffer size (128 KiB = 256 512-byte, 32 4Kn, or 64 ATAPI sectors).
/// Fits inside a single AHCI PRDT entry (max 4 MiB) and cuts optical/SATA I/O
/// command overhead by 8x during large offline ISO reads.
const AHCI_IO_BOUNCE_BYTES: usize = 128 * 1024;
const ATAPI_MAX_SECTORS_PER_CMD: u32 = (AHCI_IO_BOUNCE_BYTES / ATAPI_SECTOR_SIZE as usize) as u32;

const MAX_PORTS_PER_HBA: usize = 8;
const SATA_DEV_NAMES: [&str; 4] = ["sda", "sdb", "sdc", "sdd"];
const ATAPI_DEV_NAMES: [&str; 4] = ["sr0", "sr1", "sr2", "sr3"];

const PORT_STOP_MAX_POLLS: usize = 500_000;
const HBA_RESET_MAX_POLLS: usize = 1_000_000;
const CMD_COMPLETE_MAX_POLLS: usize = 10_000_000;

// ============================================================================
// AHCI Hardware DMA Structures (AHCI 1.3.1 §4.2)
// ============================================================================

/// Received Command Header (32 bytes, slot 0..31 inside `PxCLB`).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default)]
pub struct AhciCommandHeader {
    /// Bits 4:0 = CFL (Command FIS length in dwords), bit 6 = W (Write), bit 10 = C (Clear BSY).
    pub flags: u16,
    /// Physical Region Descriptor Table Length (number of PRDT entries).
    pub prdtl: u16,
    /// Physical Region Descriptor Byte Count transferred (written by HBA).
    pub prdbc: u32,
    /// Command Table Descriptor Base Address (128-byte aligned).
    pub ctba: u32,
    /// Command Table Descriptor Base Address Upper 32 bits.
    pub ctbau: u32,
    pub reserved: [u32; 4],
}

/// Physical Region Descriptor Table Entry (16 bytes, inside Command Table at offset 0x80).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct AhciPrdtEntry {
    /// Data Base Address (even/2-byte aligned).
    pub dba: u32,
    /// Data Base Address Upper 32 bits.
    pub dbau: u32,
    pub reserved: u32,
    /// Bits 21:0 = Byte Count - 1 (odd, max 4 MiB); bit 31 = Interrupt on Completion.
    pub dbc: u32,
}

/// Host-to-Device Register FIS (20 bytes = 5 dwords, placed at Command Table offset 0x00).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FisRegH2D {
    pub fis_type: u8,
    pub pmport_c: u8,
    pub command: u8,
    pub featurel: u8,
    pub lba0: u8,
    pub lba1: u8,
    pub lba2: u8,
    pub device: u8,
    pub lba3: u8,
    pub lba4: u8,
    pub lba5: u8,
    pub featureh: u8,
    pub countl: u8,
    pub counth: u8,
    pub icc: u8,
    pub control: u8,
    pub reserved: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<AhciCommandHeader>() == 32);
const _: () = assert!(core::mem::size_of::<AhciPrdtEntry>() == 16);
const _: () = assert!(core::mem::size_of::<FisRegH2D>() == 20);

impl FisRegH2D {
    /// Build an LBA48 Host-to-Device Register FIS for `READ/WRITE DMA EXT`, `IDENTIFY`, or `FLUSH`.
    pub fn build(command: u8, lba: u64, sector_count: u16, lba_mode: bool) -> Self {
        Self {
            fis_type: FIS_TYPE_REG_H2D,
            pmport_c: 1 << 7, // Command update (C = 1)
            command,
            featurel: 0,
            lba0: (lba & 0xFF) as u8,
            lba1: ((lba >> 8) & 0xFF) as u8,
            lba2: ((lba >> 16) & 0xFF) as u8,
            device: if lba_mode { 1 << 6 } else { 0 },
            lba3: ((lba >> 24) & 0xFF) as u8,
            lba4: ((lba >> 32) & 0xFF) as u8,
            lba5: ((lba >> 40) & 0xFF) as u8,
            featureh: 0,
            countl: (sector_count & 0xFF) as u8,
            counth: ((sector_count >> 8) & 0xFF) as u8,
            icc: 0,
            control: 0,
            reserved: [0; 4],
        }
    }
}

/// Decode total addressable logical sectors from a 512-byte ATA `IDENTIFY DEVICE` payload.
///
/// Requires LBA48 support (`word(83) & (1 << 10)`) because the driver issues
/// 48-bit `READ/WRITE DMA EXT` commands, and rejects drives whose reported
/// sector count exceeds the 48-bit LBA address space (`word(103) != 0`).
pub fn parse_ata_identify_sectors(identify_bytes: &[u8]) -> Option<u64> {
    if identify_bytes.len() < 512 {
        return None;
    }
    let word = |idx: usize| -> u16 {
        let off = idx * 2;
        u16::from_le_bytes([identify_bytes[off], identify_bytes[off + 1]])
    };
    let cmd_set_supported_83 = word(83);
    if (cmd_set_supported_83 & (1 << 10)) == 0 {
        return None;
    }
    // ATA ACS-3: LBA48 max addressable sector count fits in words 100..=102
    // (48 bits). Reject non-zero word 103 to prevent silent LBA48 truncation.
    if word(103) != 0 {
        return None;
    }
    let w0 = word(100) as u64;
    let w1 = word(101) as u64;
    let w2 = word(102) as u64;
    let lba48 = w0 | (w1 << 16) | (w2 << 32);
    if lba48 == 0 {
        None
    } else {
        Some(lba48)
    }
}

/// ATA IDENTIFY itself is always 512 bytes. Word 106 distinguishes longer
/// logical sectors from 512e media with a larger physical sector only.
fn parse_ata_identify_geometry(identify: &[u8]) -> Result<BlockGeometry, BlockError> {
    let sectors = parse_ata_identify_sectors(identify).ok_or(BlockError::Invalid)?;
    let word = |idx: usize| u16::from_le_bytes([identify[2 * idx], identify[2 * idx + 1]]);
    let flags = word(106);
    let sector_size = if flags & 0xc000 == 0x4000 && flags & (1 << 12) != 0 {
        let logical_words = (u32::from(word(118)) << 16) | u32::from(word(117));
        logical_words
            .checked_mul(2)
            .filter(|size| (512..=4096).contains(size) && size.is_power_of_two())
            .ok_or(BlockError::NotSupported)?
    } else {
        512
    };
    BlockGeometry::from_logical(sector_size, sectors)
}

/// Split a range already checked against the disk geometry. FIS LBAs and
/// counts are in logical sectors, while PRDT and buffer offsets are in bytes.
fn ata_dma_chunks(
    geometry: BlockGeometry,
    command: u8,
    sector: u64,
    byte_len: usize,
) -> impl Iterator<Item = (FisRegH2D, core::ops::Range<usize>)> {
    let size = geometry.sector_size() as usize;
    (0..byte_len)
        .step_by(AHCI_IO_BOUNCE_BYTES)
        .map(move |start| {
            let len = (byte_len - start).min(AHCI_IO_BOUNCE_BYTES);
            let lba = sector + (start / size) as u64;
            let fis = FisRegH2D::build(command, lba, (len / size) as u16, true);
            (fis, start..start + len)
        })
}

/// Check whether ATA `IDENTIFY DEVICE` advertises `FLUSH CACHE EXT` support
/// (ACS-3 word 83 bit 13).
pub fn parse_ata_identify_flush_ext(identify_bytes: &[u8]) -> bool {
    if identify_bytes.len() < 512 {
        return false;
    }
    let word83 = u16::from_le_bytes([identify_bytes[83 * 2], identify_bytes[83 * 2 + 1]]);
    (word83 & (1 << 13)) != 0
}

/// Extract the trimmed ASCII model name from ATA `IDENTIFY DEVICE` words 27..47 (byte-swapped).
pub fn parse_ata_identify_model(identify_bytes: &[u8]) -> ([u8; 40], usize) {
    let mut out = [b' '; 40];
    if identify_bytes.len() < 94 {
        return (out, 0);
    }
    for w in 0..20usize {
        let off = (27 + w) * 2;
        let hi = identify_bytes[off + 1];
        let lo = identify_bytes[off];
        out[w * 2] = if hi.is_ascii_graphic() || hi == b' ' {
            hi
        } else {
            b' '
        };
        out[w * 2 + 1] = if lo.is_ascii_graphic() || lo == b' ' {
            lo
        } else {
            b' '
        };
    }
    let mut len = 40usize;
    while len > 0 && out[len - 1] == b' ' {
        len -= 1;
    }
    (out, len)
}

/// Active AHCI port classification from `PxSIG`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AhciPortKind {
    Sata,
    Atapi,
}

/// Classify a present, active AHCI port from its `PxSIG` register.
#[inline]
pub const fn classify_ahci_signature(sig: u32) -> Option<AhciPortKind> {
    match sig {
        SATA_SIG_ATA => Some(AhciPortKind::Sata),
        SATA_SIG_ATAPI => Some(AhciPortKind::Atapi),
        _ => None,
    }
}

/// Build a 12-byte ATAPI `TEST UNIT READY` (0x00) CDB.
#[inline]
pub const fn build_atapi_test_unit_ready_cdb() -> [u8; 12] {
    [SCSI_CMD_TEST_UNIT_READY, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Build a 12-byte ATAPI `REQUEST SENSE` (0x03) CDB.
#[inline]
pub const fn build_atapi_request_sense_cdb(alloc_len: u8) -> [u8; 12] {
    [
        SCSI_CMD_REQUEST_SENSE,
        0,
        0,
        0,
        alloc_len,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// Build a 12-byte ATAPI `INQUIRY` (0x12) CDB.
#[inline]
pub const fn build_atapi_inquiry_cdb(alloc_len: u8) -> [u8; 12] {
    [SCSI_CMD_INQUIRY, 0, 0, 0, alloc_len, 0, 0, 0, 0, 0, 0, 0]
}

/// Build a 12-byte ATAPI `READ CAPACITY (10)` (0x25) CDB.
#[inline]
pub const fn build_atapi_read_capacity10_cdb() -> [u8; 12] {
    [SCSI_CMD_READ_CAPACITY_10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Build a 12-byte ATAPI `READ (10)` (0x28) CDB for 2048-byte CD-ROM logical blocks.
#[inline]
pub const fn build_atapi_read10_cdb(lba: u32, block_count: u16) -> [u8; 12] {
    let l = lba.to_be_bytes();
    let n = block_count.to_be_bytes();
    [
        SCSI_CMD_READ_10,
        0,
        l[0],
        l[1],
        l[2],
        l[3],
        0,
        n[0],
        n[1],
        0,
        0,
        0,
    ]
}

/// Parse an 8-byte SCSI `READ CAPACITY (10)` response into `(total_sectors, block_size)`.
///
/// Rejects `last_lba == u32::MAX` (overflow sentinel requiring `READ CAPACITY (16)`)
/// and non-2048-byte optical logical block sizes.
pub fn parse_scsi_read_capacity10(raw: &[u8]) -> Option<(u64, u32)> {
    if raw.len() < 8 {
        return None;
    }
    let last_lba = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let block_len = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if last_lba == u32::MAX || block_len != ATAPI_SECTOR_SIZE {
        return None;
    }
    Some((u64::from(last_lba) + 1, block_len))
}

/// Parse a trimmed ASCII product string from a 36-byte SCSI `INQUIRY` response.
pub fn parse_scsi_inquiry_model(raw: &[u8]) -> ([u8; 25], usize) {
    let mut out = [b' '; 25];
    if raw.len() < 32 {
        return (out, 0);
    }
    let mut pos = 0usize;
    let copy_trimmed = |src: &[u8], dst: &mut [u8], pos: &mut usize| {
        let mut end = src.len();
        while end > 0 && (src[end - 1] == b' ' || src[end - 1] == 0) {
            end -= 1;
        }
        let mut start = 0usize;
        while start < end && (src[start] == b' ' || src[start] == 0) {
            start += 1;
        }
        for &b in &src[start..end] {
            if *pos >= dst.len() {
                break;
            }
            dst[*pos] = if b.is_ascii_graphic() || b == b' ' {
                b
            } else {
                b' '
            };
            *pos += 1;
        }
    };
    copy_trimmed(&raw[8..16], &mut out, &mut pos);
    if pos > 0 && pos < out.len() {
        out[pos] = b' ';
        pos += 1;
    }
    let before_prod = pos;
    copy_trimmed(&raw[16..32], &mut out, &mut pos);
    if pos == before_prod && pos > 0 && out[pos - 1] == b' ' {
        pos -= 1;
    }
    (out, pos)
}

// ============================================================================
// Port Register & Command Helpers
// ============================================================================

#[inline]
fn reg_read32(abar_virt: u64, offset: usize) -> u32 {
    // SAFETY: ABAR MMIO mapping was validated and mapped UC.
    unsafe { read_volatile((abar_virt + offset as u64) as *const u32) }
}

#[inline]
fn reg_write32(abar_virt: u64, offset: usize, val: u32) {
    // SAFETY: ABAR MMIO mapping was validated and mapped UC.
    unsafe { write_volatile((abar_virt + offset as u64) as *mut u32, val) }
}

#[inline]
const fn port_reg(port: usize, reg: usize) -> usize {
    AHCI_PORT_BASE + port * AHCI_PORT_STRIDE + reg
}

fn stop_ahci_port(abar_virt: u64, port: usize) -> bool {
    let cmd_off = port_reg(port, PORT_REG_CMD);
    let mut cmd = reg_read32(abar_virt, cmd_off);
    cmd &= !(PORT_CMD_ST | PORT_CMD_FRE);
    reg_write32(abar_virt, cmd_off, cmd);
    fence(Ordering::SeqCst);

    for _ in 0..PORT_STOP_MAX_POLLS {
        let cur = reg_read32(abar_virt, cmd_off);
        if (cur & (PORT_CMD_CR | PORT_CMD_FR)) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn start_ahci_port(abar_virt: u64, port: usize) -> Result<(), BlockError> {
    let tfd_off = port_reg(port, PORT_REG_TFD);
    let mut ready = false;
    for _ in 0..PORT_STOP_MAX_POLLS {
        if (reg_read32(abar_virt, tfd_off) & (PORT_TFD_BSY | PORT_TFD_DRQ)) == 0 {
            ready = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !ready {
        return Err(BlockError::Io);
    }

    let cmd_off = port_reg(port, PORT_REG_CMD);
    let mut cmd = reg_read32(abar_virt, cmd_off);
    cmd |= PORT_CMD_FRE;
    reg_write32(abar_virt, cmd_off, cmd);
    cmd |= PORT_CMD_ST;
    reg_write32(abar_virt, cmd_off, cmd);
    fence(Ordering::SeqCst);
    Ok(())
}

/// Recover a port from a non-fatal AHCI TFES / task-file error (e.g. ATAPI
/// `TEST UNIT READY` returning `CHECK CONDITION` / `UNIT ATTENTION`) per
/// AHCI 1.3.1 §6.2.2.1: clear `PxCMD.ST`, wait for `PxCMD.CR == 0`, clear
/// error status, and restart `PxCMD.ST`.
fn recover_ahci_port_after_tfes(abar_virt: u64, port: usize) -> Result<(), BlockError> {
    let cmd_off = port_reg(port, PORT_REG_CMD);
    let mut cmd = reg_read32(abar_virt, cmd_off);
    cmd &= !PORT_CMD_ST;
    reg_write32(abar_virt, cmd_off, cmd);
    fence(Ordering::SeqCst);

    let mut cr_cleared = false;
    for _ in 0..PORT_STOP_MAX_POLLS {
        if (reg_read32(abar_virt, cmd_off) & PORT_CMD_CR) == 0 {
            cr_cleared = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !cr_cleared {
        return Err(BlockError::Io);
    }

    reg_write32(abar_virt, port_reg(port, PORT_REG_IS), u32::MAX);
    reg_write32(abar_virt, port_reg(port, PORT_REG_SERR), u32::MAX);

    let tfd_off = port_reg(port, PORT_REG_TFD);
    let mut idle = false;
    for _ in 0..PORT_STOP_MAX_POLLS {
        if (reg_read32(abar_virt, tfd_off) & (PORT_TFD_BSY | PORT_TFD_DRQ)) == 0 {
            idle = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !idle {
        return Err(BlockError::Io);
    }

    let mut cmd = reg_read32(abar_virt, cmd_off);
    cmd |= PORT_CMD_FRE | PORT_CMD_ST;
    reg_write32(abar_virt, cmd_off, cmd);
    fence(Ordering::SeqCst);
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Slot0Error {
    err: BlockError,
    /// True when the command terminated cleanly with a task-file error (e.g.
    /// ATAPI `CHECK CONDITION`), rather than timing out in flight.
    task_file_error: bool,
}

/// Poll interval (iterations) between periodic `PxIS` error checks while
/// waiting for `PxCI` slot 0 to clear (must be a power of two). Polling only
/// `PxCI` in the hot loop cuts MMIO reads / VM exits in half while still
/// detecting `TFES` promptly if the HBA halts with `PxCI` bit 0 set.
const AHCI_PXIS_POLL_STRIDE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot0PollOutcome {
    Completed,
    TaskFileError,
    TimedOut,
}

fn poll_slot0_completion(
    max_polls: usize,
    mut read_ci: impl FnMut() -> u32,
    mut read_is: impl FnMut() -> u32,
    mut clear_is: impl FnMut(u32),
) -> Slot0PollOutcome {
    for iter in 0..max_polls {
        if (read_ci() & 1) == 0 {
            return Slot0PollOutcome::Completed;
        }
        if ((iter + 1) & (AHCI_PXIS_POLL_STRIDE - 1)) == 0 {
            let is = read_is();
            if (is & PORT_IS_TFES) != 0 {
                clear_is(is);
                return Slot0PollOutcome::TaskFileError;
            }
        }
        core::hint::spin_loop();
    }
    Slot0PollOutcome::TimedOut
}

/// Issue one synchronous ATA or ATAPI PACKET command on slot 0 of `port` and
/// wait for completion.
#[allow(clippy::too_many_arguments)]
fn execute_slot0_raw(
    abar_virt: u64,
    port: usize,
    clb_dma: &DmaBuffer,
    ctba_dma: &DmaBuffer,
    fis: FisRegH2D,
    atapi_cdb: Option<&[u8; 12]>,
    data_iova: Option<u64>,
    byte_len: usize,
    min_expected_bytes: usize,
    is_write: bool,
) -> Result<usize, Slot0Error> {
    let fail = |err: BlockError| Slot0Error {
        err,
        task_file_error: false,
    };
    if byte_len > 0 && (data_iova.is_none() || (byte_len & 1) != 0 || byte_len > 4 * 1024 * 1024) {
        return Err(fail(BlockError::Invalid));
    }
    if min_expected_bytes > byte_len {
        return Err(fail(BlockError::Invalid));
    }
    if let Some(iova) = data_iova {
        if byte_len > 0 && (iova & 1) != 0 {
            return Err(fail(BlockError::Invalid));
        }
    }

    // Fail closed if slot 0 is still active in hardware — never overwrite a
    // live Command Header / Command Table while the HBA may still be reading it.
    let ci_off = port_reg(port, PORT_REG_CI);
    if (reg_read32(abar_virt, ci_off) & 1) != 0 {
        return Err(fail(BlockError::Io));
    }

    // Clear stale port interrupt/error bits.
    reg_write32(abar_virt, port_reg(port, PORT_REG_IS), u32::MAX);
    reg_write32(abar_virt, port_reg(port, PORT_REG_SERR), u32::MAX);

    // Wait for port idle (BSY/DRQ clear).
    let tfd_off = port_reg(port, PORT_REG_TFD);
    let mut idle = false;
    for _ in 0..PORT_STOP_MAX_POLLS {
        if (reg_read32(abar_virt, tfd_off) & (PORT_TFD_BSY | PORT_TFD_DRQ)) == 0 {
            idle = true;
            break;
        }
        core::hint::spin_loop();
    }
    if !idle {
        return Err(fail(BlockError::Io));
    }

    // Populate Command Table (CFIS at +0x00, ACMD at +0x40, PRDT[0] at +0x80).
    unsafe {
        core::ptr::write_bytes(ctba_dma.virt_ptr(), 0, 256);
        write_volatile(ctba_dma.virt_ptr() as *mut FisRegH2D, fis);
        if let Some(cdb) = atapi_cdb {
            core::ptr::copy_nonoverlapping(cdb.as_ptr(), ctba_dma.virt_ptr().add(0x40), 12);
        }
        if let Some(iova) = data_iova {
            if byte_len > 0 {
                let prdt = AhciPrdtEntry {
                    dba: iova as u32,
                    dbau: (iova >> 32) as u32,
                    reserved: 0,
                    dbc: ((byte_len - 1) as u32) | (1u32 << 31),
                };
                write_volatile(ctba_dma.virt_ptr().add(0x80) as *mut AhciPrdtEntry, prdt);
            }
        }

        // Populate Command Header slot 0.
        let ctba_iova = ctba_dma.iova();
        let mut flags: u16 = 5; // CFL = 5 dwords (20-byte FIS)
        if atapi_cdb.is_some() {
            flags |= CMD_HDR_ATAPI;
        }
        if is_write {
            flags |= 1 << 6; // W = Host-to-Device write
        }
        let hdr = AhciCommandHeader {
            flags,
            prdtl: if byte_len > 0 { 1 } else { 0 },
            prdbc: 0,
            ctba: ctba_iova as u32,
            ctbau: (ctba_iova >> 32) as u32,
            reserved: [0; 4],
        };
        write_volatile(clb_dma.virt_ptr() as *mut AhciCommandHeader, hdr);
    }

    fence(Ordering::Release);
    // Issue command on slot 0.
    reg_write32(abar_virt, ci_off, 1);

    let is_off = port_reg(port, PORT_REG_IS);
    let outcome = poll_slot0_completion(
        CMD_COMPLETE_MAX_POLLS,
        || reg_read32(abar_virt, ci_off),
        || reg_read32(abar_virt, is_off),
        |is| reg_write32(abar_virt, is_off, is),
    );
    let completed = outcome == Slot0PollOutcome::Completed;
    let saw_tfes = outcome == Slot0PollOutcome::TaskFileError;
    fence(Ordering::Acquire);

    let is = reg_read32(abar_virt, is_off);
    if is != 0 {
        reg_write32(abar_virt, is_off, is);
    }
    if saw_tfes || (is & PORT_IS_TFES) != 0 {
        return Err(Slot0Error {
            err: BlockError::Io,
            task_file_error: true,
        });
    }
    if !completed {
        return Err(fail(BlockError::Io));
    }
    let tfd = reg_read32(abar_virt, tfd_off);
    if (tfd & (PORT_TFD_ERR | PORT_TFD_DF)) != 0 {
        return Err(Slot0Error {
            err: BlockError::Io,
            task_file_error: true,
        });
    }
    if byte_len > 0 {
        // Verify HBA's Physical Region Descriptor Byte Count covers the
        // requested transfer so short DMA completions cannot silently leak
        // uninitialized or stale bounce memory.
        let hdr_ptr = clb_dma.virt_ptr() as *const AhciCommandHeader;
        let transferred = unsafe { read_volatile(addr_of!((*hdr_ptr).prdbc)) } as usize;
        if transferred < min_expected_bytes {
            return Err(fail(BlockError::Io));
        }
        Ok(transferred)
    } else {
        Ok(0)
    }
}

/// Only retry a `UNIT ATTENTION` caused by power-on/reset (`ASC=0x29`), never
/// media-change (`ASC=0x28`) or unknown ASC so a read never silently mixes
/// sectors from a newly inserted disc with the previous disc.
#[inline]
fn is_retryable_atapi_unit_attention(sense: &[u8]) -> bool {
    matches!(
        parse_scsi_sense(sense),
        Some(ScsiSenseInfo {
            key: SCSI_SENSE_UNIT_ATTENTION,
            asc: Some(SCSI_ASC_POWER_ON_OR_RESET),
        })
    )
}

/// True when `REQUEST SENSE` reports a non-reset `UNIT ATTENTION` (such as
/// media change `ASC=0x28` or an ambiguous/truncated UA whose ASC is absent).
/// Because `AhciAtapiDevice` publishes a fixed boot-time `BlockGeometry` and
/// mounted filesystems (e.g. ISO9660) cache inode extents without media-change
/// invalidation, leaving the handle online after a medium swap would silently
/// serve sectors from replacement media.
#[inline]
fn is_media_invalidating_unit_attention(sense: &[u8]) -> bool {
    matches!(
        parse_scsi_sense(sense),
        Some(ScsiSenseInfo {
            key: SCSI_SENSE_UNIT_ATTENTION,
            asc,
        }) if asc != Some(SCSI_ASC_POWER_ON_OR_RESET)
    )
}

/// Handle a runtime ATA slot-0 error: recover the port command engine on
/// task-file errors (bad sector / media error) while keeping the port online,
/// and quiesce/quarantine only on timeouts or failed TFES recovery.
fn handle_ata_slot0_error<Ctx, FRecover, FScrub, FQuiesce>(
    ctx: &mut Ctx,
    err: Slot0Error,
    recover: FRecover,
    scrub: FScrub,
    quiesce: FQuiesce,
) -> BlockError
where
    FRecover: FnOnce(&mut Ctx) -> Result<(), BlockError>,
    FScrub: FnOnce(&mut Ctx),
    FQuiesce: FnOnce(&mut Ctx),
{
    if err.task_file_error && recover(ctx).is_ok() {
        scrub(ctx);
        return BlockError::Io;
    }
    quiesce(ctx);
    err.err
}

/// Execute one ATAPI `READ(10)` chunk with AHCI TFES recovery, `REQUEST SENSE`
/// inspection, and a single retry on reset `UNIT ATTENTION` (`ASC=0x29`).
/// Media-change `UNIT ATTENTION` (`ASC=0x28`) keeps the port online but returns
/// `BlockError::Io` so callers never silently mix media.
/// Quiesces the port only on command timeout or failed TFES recovery.
fn execute_atapi_chunk_with_retry<Ctx, FRead, FRecover, FScrub, FSense, FQuiesce>(
    ctx: &mut Ctx,
    mut issue_read: FRead,
    mut recover: FRecover,
    mut scrub: FScrub,
    mut request_sense: FSense,
    mut quiesce: FQuiesce,
) -> Result<(), BlockError>
where
    FRead: FnMut(&mut Ctx) -> Result<usize, Slot0Error>,
    FRecover: FnMut(&mut Ctx) -> Result<(), BlockError>,
    FScrub: FnMut(&mut Ctx),
    FSense: FnMut(&mut Ctx) -> Result<([u8; 18], usize), Slot0Error>,
    FQuiesce: FnMut(&mut Ctx),
{
    for attempt in 0..2 {
        match issue_read(ctx) {
            Ok(_) => return Ok(()),
            Err(err) if err.task_file_error => {
                if recover(ctx).is_err() {
                    quiesce(ctx);
                    return Err(err.err);
                }
                scrub(ctx);
                match request_sense(ctx) {
                    Ok((sense, sense_len)) => {
                        let valid_len = sense_len.min(sense.len());
                        let valid_sense = &sense[..valid_len];
                        if attempt == 0 && is_retryable_atapi_unit_attention(valid_sense) {
                            continue;
                        }
                        // Retire the stale media handle on media-change/ambiguous
                        // UNIT ATTENTION or any unrecognized sense response so a
                        // lost media-change notification cannot serve replacement
                        // media through cached ISO9660 extents.
                        if parse_scsi_sense(valid_sense).is_none()
                            || is_media_invalidating_unit_attention(valid_sense)
                        {
                            quiesce(ctx);
                        }
                        return Err(BlockError::Io);
                    }
                    Err(serr) => {
                        // Even if REQUEST SENSE failed with a recoverable TFES,
                        // the original CHECK CONDITION may have been a media
                        // change whose notification was lost: fail closed.
                        if serr.task_file_error && recover(ctx).is_ok() {
                            scrub(ctx);
                        }
                        quiesce(ctx);
                        return Err(if serr.task_file_error {
                            BlockError::Io
                        } else {
                            serr.err
                        });
                    }
                }
            }
            Err(err) => {
                quiesce(ctx);
                return Err(err.err);
            }
        }
    }
    Err(BlockError::Io)
}

/// Issue one synchronous ATA command on slot 0 of `port` and wait for completion.
#[allow(clippy::too_many_arguments)]
fn execute_slot0_command(
    abar_virt: u64,
    port: usize,
    clb_dma: &DmaBuffer,
    ctba_dma: &DmaBuffer,
    fis: FisRegH2D,
    data_iova: Option<u64>,
    byte_len: usize,
    is_write: bool,
) -> Result<(), Slot0Error> {
    execute_slot0_raw(
        abar_virt, port, clb_dma, ctba_dma, fis, None, data_iova, byte_len, byte_len, is_write,
    )
    .map(|_| ())
}

/// Issue one synchronous ATAPI `PACKET` command (12-byte SCSI CDB) on slot 0.
#[allow(clippy::too_many_arguments)]
fn execute_slot0_atapi_packet(
    abar_virt: u64,
    port: usize,
    clb_dma: &DmaBuffer,
    ctba_dma: &DmaBuffer,
    cdb: &[u8; 12],
    data_iova: Option<u64>,
    byte_len: usize,
    min_expected_bytes: usize,
) -> Result<usize, Slot0Error> {
    let clamped = byte_len.min(0xFFFE);
    let fis = FisRegH2D {
        fis_type: FIS_TYPE_REG_H2D,
        pmport_c: 1 << 7,
        command: ATA_CMD_PACKET,
        featurel: if byte_len > 0 { 1 } else { 0 }, // bit 0 = DMA
        lba0: 0,
        lba1: (clamped & 0xFF) as u8,
        lba2: ((clamped >> 8) & 0xFF) as u8,
        device: 0,
        lba3: 0,
        lba4: 0,
        lba5: 0,
        featureh: 0,
        countl: 0,
        counth: 0,
        icc: 0,
        control: 0,
        reserved: [0; 4],
    };
    execute_slot0_raw(
        abar_virt,
        port,
        clb_dma,
        ctba_dma,
        fis,
        Some(cdb),
        data_iova,
        byte_len,
        min_expected_bytes,
        false,
    )
}

// ============================================================================
// Shared AHCI HBA Ownership & Per-Port Quiescence
// ============================================================================

/// Shared ownership of an AHCI Host Bus Adapter's ABAR MMIO mapping, PCI
/// bus-mastering state, and IOMMU attachment across all bound ports (e.g.
/// `/dev/sda` SATA disk + `/dev/sr0` ATAPI optical drive on one ICH9 HBA).
struct AhciHba {
    bdf: PciBdf,
    abar_virt: u64,
    abar_mapping: Mutex<Option<MappedMmioWindow>>,
    iommu_attached: bool,
    ecam_pinned: AtomicBool,
    quarantined: AtomicBool,
    active_ports: AtomicUsize,
    pci_disabled: AtomicBool,
}

// SAFETY: `abar_virt` is valid for the lifetime of `self.abar_mapping` (only
// unmapped inside `Drop`), and hardware ports are disjoint per device.
unsafe impl Send for AhciHba {}
unsafe impl Sync for AhciHba {}

impl AhciHba {
    /// Disable PCI MSE/BME once when no active ports remain on this HBA.
    fn disable_pci_once(&self) {
        if !self.pci_disabled.swap(true, Ordering::AcqRel) {
            if !pcie::disable_memory_and_bus_master(self.bdf) {
                self.quarantined.store(true, Ordering::Release);
            }
            fence(Ordering::SeqCst);
        }
    }

    /// Retire one configured port. When the last active port retires, shut down
    /// PCI MSE/BME immediately even if the failing device's `Arc<AhciHba>` will
    /// be deliberately leaked for DMA quarantine by `ProbedBlockDevice::drop`.
    fn retire_port(&self) {
        if self.active_ports.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.disable_pci_once();
        }
    }
}

impl Drop for AhciHba {
    fn drop(&mut self) {
        self.disable_pci_once();
        let quiescent = !self.quarantined.load(Ordering::Acquire);

        let mut abar_guard = self.abar_mapping.lock();
        if quiescent {
            abar_guard.take();
            if self.iommu_attached {
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            if !self.ecam_pinned.load(Ordering::Acquire) {
                pcie::release_unused_ecam_bus(self.bdf.segment, self.bdf.bus);
            }
        } else if let Some(mut m) = abar_guard.take() {
            // Quarantine live MMIO VA & IOMMU mapping when any port or PCI
            // teardown could not prove DMA quiescence.
            m.commit();
        }
    }
}

struct AhciPortState {
    clb_dma: Option<DmaBuffer>,
    fb_dma: Option<DmaBuffer>,
    ctba_dma: Option<DmaBuffer>,
    io_bounce_dma: Option<DmaBuffer>,
    offline: bool,
    retired: bool,
}

impl AhciPortState {
    /// Fail-closed per-port hardware quiescence and DMA buffer teardown/quarantine.
    ///
    /// Stops only `port` (leaving sibling ports on the same HBA unaffected). If
    /// `PxCMD.CR`/`PxCMD.FR` fail to clear, marks the shared HBA quarantined and
    /// leaks this port's DMA buffers so they are never recycled while live DMA
    /// could still reference them. When the last active port on the HBA retires,
    /// PCI MSE/BME is disabled immediately regardless of quarantine leaks.
    fn quiesce_or_quarantine(&mut self, hba: &AhciHba, port: usize) -> bool {
        if self.offline
            && self.retired
            && self.clb_dma.is_none()
            && self.fb_dma.is_none()
            && self.ctba_dma.is_none()
            && self.io_bounce_dma.is_none()
        {
            return true;
        }
        self.offline = true;
        reg_write32(hba.abar_virt, port_reg(port, PORT_REG_IE), 0);
        let port_stopped = stop_ahci_port(hba.abar_virt, port);
        fence(Ordering::SeqCst);
        if port_stopped {
            if let Some(ref bounce) = self.io_bounce_dma {
                unsafe {
                    core::ptr::write_bytes(bounce.virt_ptr(), 0, bounce.size());
                }
            }
            self.io_bounce_dma.take();
            self.ctba_dma.take();
            self.fb_dma.take();
            self.clb_dma.take();
        } else {
            hba.quarantined.store(true, Ordering::Release);
            if let Some(b) = self.io_bounce_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = self.ctba_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = self.fb_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = self.clb_dma.take() {
                core::mem::forget(b);
            }
        }
        if !self.retired {
            self.retired = true;
            hba.retire_port();
        }
        port_stopped
    }
}

// ============================================================================
// AHCI BlockDevice Implementations (SATA Disk & ATAPI Optical)
// ============================================================================

/// Published AHCI / SATA block device (e.g., `/dev/sda`).
pub struct AhciBlockDevice {
    name: &'static str,
    hba: Arc<AhciHba>,
    port: usize,
    geometry: BlockGeometry,
    flush_ext_supported: bool,
    published: AtomicBool,
    state: Mutex<AhciPortState>,
}

// SAFETY: All hardware port and DMA buffer mutations are serialized by `self.state`.
unsafe impl Send for AhciBlockDevice {}
unsafe impl Sync for AhciBlockDevice {}

impl AhciBlockDevice {
    fn quiesce_or_quarantine_locked(&self, state: &mut AhciPortState) -> bool {
        state.quiesce_or_quarantine(&self.hba, self.port)
    }

    fn check_range(&self, sector: u64, byte_len: usize) -> Result<(), BlockError> {
        self.geometry.request_start(sector, byte_len).map(|_| ())
    }

    fn read_internal(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.check_range(sector, buf.len())?;
        let mut state = self.state.lock();
        if state.offline {
            return Err(BlockError::Offline);
        }

        for (fis, range) in ata_dma_chunks(self.geometry, ATA_CMD_READ_DMA_EXT, sector, buf.len()) {
            let chunk_bytes = range.len();
            let cmd_res = {
                let clb = state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
                let ctba = state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                // The bounce buffer is allocated zeroed and scrubbed after every
                // completed read/write (so no prior data remains), avoiding a
                // redundant pre-read 128 KiB memset under `self.state` spinlock.
                execute_slot0_command(
                    self.hba.abar_virt,
                    self.port,
                    clb,
                    ctba,
                    fis,
                    Some(bounce.iova()),
                    chunk_bytes,
                    false,
                )
            };
            if let Err(err) = cmd_res {
                let abar_virt = self.hba.abar_virt;
                let port = self.port;
                let ret = handle_ata_slot0_error(
                    &mut *state,
                    err,
                    |_| recover_ahci_port_after_tfes(abar_virt, port),
                    |st| {
                        if let Some(ref bounce) = st.io_bounce_dma {
                            // SAFETY: `chunk_bytes <= bounce.size()`.
                            unsafe {
                                core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
                            }
                        }
                    },
                    |st| {
                        let _ = self.quiesce_or_quarantine_locked(st);
                    },
                );
                return Err(ret);
            }
            let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
            // SAFETY: `chunk_bytes <= bounce.size()` and `range` covers exactly this chunk.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bounce.virt_ptr(),
                    buf[range].as_mut_ptr(),
                    chunk_bytes,
                );
                core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
            }
        }
        Ok(buf.len())
    }

    fn write_internal(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.check_range(sector, buf.len())?;
        let mut state = self.state.lock();
        if state.offline {
            return Err(BlockError::Offline);
        }

        for (fis, range) in ata_dma_chunks(self.geometry, ATA_CMD_WRITE_DMA_EXT, sector, buf.len())
        {
            let chunk_bytes = range.len();
            let cmd_res = {
                let clb = state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
                let ctba = state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                // SAFETY: `chunk_bytes <= bounce.size()` and `range` covers exactly this chunk.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        buf[range].as_ptr(),
                        bounce.virt_ptr(),
                        chunk_bytes,
                    );
                }
                let res = execute_slot0_command(
                    self.hba.abar_virt,
                    self.port,
                    clb,
                    ctba,
                    fis,
                    Some(bounce.iova()),
                    chunk_bytes,
                    true,
                );
                if res.is_ok() {
                    // Scrub sensitive write payload from DMA bounce buffer once
                    // hardware has finished reading it.
                    unsafe {
                        core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
                    }
                }
                res
            };
            if let Err(err) = cmd_res {
                let abar_virt = self.hba.abar_virt;
                let port = self.port;
                let ret = handle_ata_slot0_error(
                    &mut *state,
                    err,
                    |_| recover_ahci_port_after_tfes(abar_virt, port),
                    |st| {
                        if let Some(ref bounce) = st.io_bounce_dma {
                            // SAFETY: `chunk_bytes <= bounce.size()`.
                            unsafe {
                                core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
                            }
                        }
                    },
                    |st| {
                        let _ = self.quiesce_or_quarantine_locked(st);
                    },
                );
                return Err(ret);
            }
        }
        Ok(buf.len())
    }

    fn flush_internal(&self) -> Result<(), BlockError> {
        if !self.flush_ext_supported {
            return Err(BlockError::NotSupported);
        }
        let mut state = self.state.lock();
        if state.offline {
            return Err(BlockError::Offline);
        }
        let cmd_res = {
            let clb = state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
            let ctba = state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
            let fis = FisRegH2D::build(ATA_CMD_FLUSH_CACHE_EXT, 0, 0, true);
            execute_slot0_command(
                self.hba.abar_virt,
                self.port,
                clb,
                ctba,
                fis,
                None,
                0,
                false,
            )
        };
        if let Err(err) = cmd_res {
            let abar_virt = self.hba.abar_virt;
            let port = self.port;
            let ret = handle_ata_slot0_error(
                &mut *state,
                err,
                |_| recover_ahci_port_after_tfes(abar_virt, port),
                |_| {},
                |st| {
                    let _ = self.quiesce_or_quarantine_locked(st);
                },
            );
            return Err(ret);
        }
        Ok(())
    }
}

impl Drop for AhciBlockDevice {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        let _ = self.quiesce_or_quarantine_locked(&mut state);
    }
}

impl BlockDevice for AhciBlockDevice {
    fn name(&self) -> &str {
        self.name
    }

    fn dev_major(&self) -> u32 {
        BLOCK_DEV_MAJOR
    }

    fn sector_size(&self) -> u32 {
        self.geometry.sector_size()
    }

    fn max_sectors_per_bio(&self) -> u32 {
        AHCI_IO_BOUNCE_BYTES as u32 / self.geometry.sector_size()
    }

    fn capacity_sectors(&self) -> u64 {
        self.geometry.capacity_sectors()
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        Ok(self.geometry)
    }

    fn durability(&self) -> DurabilityGuarantee {
        if self.flush_ext_supported {
            DurabilityGuarantee::FlushBarrier
        } else {
            DurabilityGuarantee::Unsupported
        }
    }

    fn supports_coalesced_write(&self) -> bool {
        true
    }

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        if let Err(error) = bio.validate(
            self.sector_size(),
            self.max_sectors_per_bio(),
            self.capacity_sectors(),
        ) {
            bio.complete(Err(error));
            return Err(error);
        }
        if let Some(tag) = bio.sec_tag {
            let task = lsm::ProcessCtx::new(
                tag.pid as usize,
                tag.pid as usize,
                tag.uid,
                tag.uid,
                tag.uid,
                tag.uid,
            );
            let access_mask = match bio.op {
                BioOp::Read => 0x04,
                BioOp::Write | BioOp::Discard | BioOp::Flush => 0x02,
            };
            let file_ctx = lsm::FileCtx::new(tag.ino, tag.mode, tag.path_hash);
            if lsm::hook_file_permission(&task, file_ctx.inode, access_mask).is_err() {
                bio.complete(Err(BlockError::PermissionDenied));
                return Err(BlockError::PermissionDenied);
            }
        }

        let result = match bio.op {
            BioOp::Read => {
                let mut total = 0usize;
                let mut cur_sector = bio.sector;
                let sector_size = self.geometry.sector_size() as u64;
                let mut err = None;
                for vec in &mut bio.vecs {
                    match self.read_sync(cur_sector, vec.as_mut_slice()) {
                        Ok(n) => {
                            total = match total.checked_add(n) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                            cur_sector = match cur_sector.checked_add((n as u64) / sector_size) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(total),
                }
            }
            BioOp::Write => {
                let mut total = 0usize;
                let mut cur_sector = bio.sector;
                let sector_size = self.geometry.sector_size() as u64;
                let mut err = None;
                for vec in &bio.vecs {
                    match self.write_sync(cur_sector, vec.as_slice()) {
                        Ok(n) => {
                            total = match total.checked_add(n) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                            cur_sector = match cur_sector.checked_add((n as u64) / sector_size) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(total),
                }
            }
            BioOp::Flush => self.flush().map(|()| 0),
            BioOp::Discard => Err(BlockError::NotSupported),
        };
        bio.complete(result);
        Ok(())
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.read_internal(sector, buf)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.write_internal(sector, buf)
    }

    fn flush(&self) -> Result<(), BlockError> {
        self.flush_internal()
    }

    fn commit_published(&self) {
        self.published.store(true, Ordering::Release);
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        let mut state = self.state.lock();
        if self.quiesce_or_quarantine_locked(&mut state) {
            Ok(())
        } else {
            Err(BlockError::Io)
        }
    }
}

/// Published read-only AHCI / ATAPI optical drive (e.g., `/dev/sr0`, 2048-byte sectors).
pub struct AhciAtapiDevice {
    name: &'static str,
    dev_minor: u32,
    hba: Arc<AhciHba>,
    port: usize,
    geometry: BlockGeometry,
    published: AtomicBool,
    state: Mutex<AhciPortState>,
}

// SAFETY: All hardware port and DMA buffer mutations are serialized by `self.state`.
unsafe impl Send for AhciAtapiDevice {}
unsafe impl Sync for AhciAtapiDevice {}

impl AhciAtapiDevice {
    fn quiesce_or_quarantine_locked(&self, state: &mut AhciPortState) -> bool {
        state.quiesce_or_quarantine(&self.hba, self.port)
    }

    fn check_range(&self, sector: u64, byte_len: usize) -> Result<u64, BlockError> {
        if byte_len == 0 {
            return Ok(0);
        }
        if byte_len % (ATAPI_SECTOR_SIZE as usize) != 0 {
            return Err(BlockError::Invalid);
        }
        let sectors = (byte_len / (ATAPI_SECTOR_SIZE as usize)) as u64;
        let end = sector.checked_add(sectors).ok_or(BlockError::Invalid)?;
        if end > self.geometry.capacity_sectors() {
            return Err(BlockError::Invalid);
        }
        Ok(sectors)
    }

    fn read_internal(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let total_sectors = self.check_range(sector, buf.len())?;
        if total_sectors == 0 {
            return Ok(0);
        }
        let mut state = self.state.lock();
        if state.offline {
            return Err(BlockError::Offline);
        }

        let mut done_sectors = 0u64;
        while done_sectors < total_sectors {
            let chunk_sectors =
                (total_sectors - done_sectors).min(ATAPI_MAX_SECTORS_PER_CMD as u64) as u16;
            let chunk_bytes = (chunk_sectors as usize) * (ATAPI_SECTOR_SIZE as usize);
            let lba32 = u32::try_from(sector + done_sectors).map_err(|_| BlockError::Invalid)?;
            let cdb = build_atapi_read10_cdb(lba32, chunk_sectors);
            let abar_virt = self.hba.abar_virt;
            let port = self.port;
            let chunk_res = execute_atapi_chunk_with_retry(
                &mut *state,
                |st| {
                    let clb = st.clb_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    let ctba = st.ctba_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    let bounce = st.io_bounce_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    // Bounce buffer is zeroed at allocation and scrubbed after every
                    // completed read, avoiding redundant pre-read memset under lock.
                    execute_slot0_atapi_packet(
                        abar_virt,
                        port,
                        clb,
                        ctba,
                        &cdb,
                        Some(bounce.iova()),
                        chunk_bytes,
                        chunk_bytes,
                    )
                },
                |_| recover_ahci_port_after_tfes(abar_virt, port),
                |st| {
                    if let Some(ref bounce) = st.io_bounce_dma {
                        // SAFETY: `chunk_bytes <= bounce.size()`.
                        unsafe {
                            core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
                        }
                    }
                },
                |st| {
                    let clb = st.clb_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    let ctba = st.ctba_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    let bounce = st.io_bounce_dma.as_ref().ok_or(Slot0Error {
                        err: BlockError::Offline,
                        task_file_error: false,
                    })?;
                    let sense_cdb = build_atapi_request_sense_cdb(18);
                    // SAFETY: `bounce.size() >= 18`.
                    unsafe {
                        core::ptr::write_bytes(bounce.virt_ptr(), 0, 18);
                    }
                    // Allow short valid fixed/descriptor sense responses (minimum 3 bytes
                    // for response code + sense key / descriptor ASC) rather than forcing 18.
                    let transferred = execute_slot0_atapi_packet(
                        abar_virt,
                        port,
                        clb,
                        ctba,
                        &sense_cdb,
                        Some(bounce.iova()),
                        18,
                        3,
                    )?;
                    let mut sense = [0u8; 18];
                    let valid_len = transferred.min(sense.len());
                    // SAFETY: `valid_len <= 18 <= bounce.size()`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            bounce.virt_ptr(),
                            sense.as_mut_ptr(),
                            valid_len,
                        );
                        core::ptr::write_bytes(bounce.virt_ptr(), 0, 18);
                    }
                    Ok((sense, valid_len))
                },
                |st| {
                    let _ = self.quiesce_or_quarantine_locked(st);
                },
            );
            if let Err(err) = chunk_res {
                return Err(err);
            }
            let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
            let byte_off = (done_sectors as usize) * (ATAPI_SECTOR_SIZE as usize);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bounce.virt_ptr(),
                    buf.as_mut_ptr().add(byte_off),
                    chunk_bytes,
                );
                core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
            }
            done_sectors += chunk_sectors as u64;
        }
        Ok(buf.len())
    }
}

impl Drop for AhciAtapiDevice {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        let _ = self.quiesce_or_quarantine_locked(&mut state);
    }
}

impl BlockDevice for AhciAtapiDevice {
    fn name(&self) -> &str {
        self.name
    }

    fn dev_major(&self) -> u32 {
        SR_DEV_MAJOR
    }

    fn dev_minor_override(&self) -> Option<u32> {
        Some(self.dev_minor)
    }

    fn sector_size(&self) -> u32 {
        self.geometry.sector_size()
    }

    fn max_sectors_per_bio(&self) -> u32 {
        ATAPI_MAX_SECTORS_PER_CMD
    }

    fn capacity_sectors(&self) -> u64 {
        self.geometry.capacity_sectors()
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        Ok(self.geometry)
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn durability(&self) -> DurabilityGuarantee {
        DurabilityGuarantee::WriteThrough
    }

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        if let Err(error) = bio.validate(
            self.sector_size(),
            self.max_sectors_per_bio(),
            self.capacity_sectors(),
        ) {
            bio.complete(Err(error));
            return Err(error);
        }
        if let Some(tag) = bio.sec_tag {
            let task = lsm::ProcessCtx::new(
                tag.pid as usize,
                tag.pid as usize,
                tag.uid,
                tag.uid,
                tag.uid,
                tag.uid,
            );
            let access_mask = match bio.op {
                BioOp::Read => 0x04,
                BioOp::Write | BioOp::Discard | BioOp::Flush => 0x02,
            };
            let file_ctx = lsm::FileCtx::new(tag.ino, tag.mode, tag.path_hash);
            if lsm::hook_file_permission(&task, file_ctx.inode, access_mask).is_err() {
                bio.complete(Err(BlockError::PermissionDenied));
                return Err(BlockError::PermissionDenied);
            }
        }

        let result = match bio.op {
            BioOp::Read => {
                let mut total = 0usize;
                let mut cur_sector = bio.sector;
                let sector_size = self.geometry.sector_size() as u64;
                let mut err = None;
                for vec in &mut bio.vecs {
                    match self.read_sync(cur_sector, vec.as_mut_slice()) {
                        Ok(n) => {
                            total = match total.checked_add(n) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                            cur_sector = match cur_sector.checked_add((n as u64) / sector_size) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(total),
                }
            }
            BioOp::Write => Err(BlockError::ReadOnly),
            BioOp::Flush => Ok(0),
            BioOp::Discard => Err(BlockError::NotSupported),
        };
        bio.complete(result);
        Ok(())
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.read_internal(sector, buf)
    }

    fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, BlockError> {
        Err(BlockError::ReadOnly)
    }

    fn flush(&self) -> Result<(), BlockError> {
        Ok(())
    }

    fn commit_published(&self) {
        self.published.store(true, Ordering::Release);
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        let mut state = self.state.lock();
        if self.quiesce_or_quarantine_locked(&mut state) {
            Ok(())
        } else {
            Err(BlockError::Io)
        }
    }
}

// ============================================================================
// PCI Discovery & Fail-Closed Bring-Up Guard
// ============================================================================

fn mark_bus_visited(visited: &mut [u64; 4], bus: u8) -> bool {
    let idx = (bus as usize) / 64;
    let bit = 1u64 << ((bus as usize) % 64);
    if (visited[idx] & bit) != 0 {
        false
    } else {
        visited[idx] |= bit;
        true
    }
}

fn scan_ahci_controllers(out: &mut [PciBdf; 8]) -> usize {
    let mut count = 0usize;
    let (ecam_segs, seg_count) = pcie::ecam_segments();
    let mut ranges = [(0u16, 0u8, 7u8); 8];
    let scan_count = if seg_count > 0 {
        for (idx, seg) in ecam_segs[..seg_count].iter().enumerate() {
            ranges[idx] = (seg.segment_group, seg.start_bus, seg.end_bus);
        }
        seg_count
    } else {
        1
    };

    for &(segment, min_bus, max_bus) in &ranges[..scan_count] {
        let mut visited = [0u64; 4];
        let mut worklist = [0u8; 256];
        let mut head = 0usize;
        let mut tail = 0usize;
        if mark_bus_visited(&mut visited, min_bus) {
            worklist[tail] = min_bus;
            tail += 1;
        }
        while head < tail {
            let bus = worklist[head];
            head += 1;
            let mut found_on_bus = false;
            for device in 0u8..32 {
                let bdf0 = PciBdf::new(segment, bus, device, 0);
                let id0 = pcie::config_read32(bdf0, PCI_REG_VENDOR_ID);
                if (id0 & 0xFFFF) == 0xFFFF {
                    continue;
                }
                let hdr = pcie::config_read8(bdf0, PCI_REG_HEADER_TYPE);
                let max_func = if (hdr & 0x80) != 0 { 8 } else { 1 };
                for function in 0u8..max_func {
                    let bdf = PciBdf::new(segment, bus, device, function);
                    let id = pcie::config_read32(bdf, PCI_REG_VENDOR_ID);
                    if (id & 0xFFFF) == 0xFFFF {
                        continue;
                    }
                    let class_rev = pcie::config_read32(bdf, PCI_REG_CLASS_REV);
                    let class = ((class_rev >> 24) & 0xFF) as u8;
                    let subclass = ((class_rev >> 16) & 0xFF) as u8;
                    let prog_if = ((class_rev >> 8) & 0xFF) as u8;
                    if class == PCI_CLASS_STORAGE
                        && subclass == PCI_SUBCLASS_SATA
                        && prog_if == PCI_PROGIF_AHCI
                    {
                        found_on_bus = true;
                        if count < out.len() {
                            out[count] = bdf;
                            count += 1;
                        }
                    } else if class == PCI_CLASS_BRIDGE
                        && subclass == PCI_SUBCLASS_PCI_BRIDGE
                        && (pcie::config_read8(bdf, PCI_REG_HEADER_TYPE) & 0x7F) == 1
                    {
                        let sec = pcie::config_read8(bdf, PCI_REG_SECONDARY_BUS);
                        if sec >= min_bus
                            && sec <= max_bus
                            && sec != bus
                            && tail < worklist.len()
                            && mark_bus_visited(&mut visited, sec)
                        {
                            worklist[tail] = sec;
                            tail += 1;
                        }
                    }
                }
            }
            // Release transient ECAM bus mapping after scan; `init_ahci_controller`
            // pins the bus only if an AHCI controller actually binds a SATA disk.
            let _ = found_on_bus;
            pcie::release_unused_ecam_bus(segment, bus);
        }
    }
    count
}

struct AhciEarlyGuard {
    bdf: PciBdf,
    abar_mapping: Option<MappedMmioWindow>,
    iommu_attached: bool,
    pci_enabled: bool,
    disarmed: bool,
}

impl Drop for AhciEarlyGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut quiescent = true;
        if self.pci_enabled && !pcie::disable_memory_and_bus_master(self.bdf) {
            quiescent = false;
        }
        fence(Ordering::SeqCst);

        if quiescent {
            self.abar_mapping.take();
            if self.iommu_attached {
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            pcie::release_unused_ecam_bus(self.bdf.segment, self.bdf.bus);
        } else if let Some(mut m) = self.abar_mapping.take() {
            m.commit();
        }
    }
}

struct PendingPort {
    port: usize,
    kind: AhciPortKind,
    state: AhciPortState,
}

/// Owns candidate port DMA rings during multi-port HBA bring-up.
/// Any port not moved into a published device is cleanly stopped (or
/// quarantined) before `hba` drops.
struct PendingPorts {
    slots: [Option<PendingPort>; MAX_PORTS_PER_HBA],
    hba: Arc<AhciHba>,
}

impl Drop for PendingPorts {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some(mut p) = slot.take() {
                let _ = p.state.quiesce_or_quarantine(&self.hba, p.port);
            }
        }
    }
}

fn alloc_port_dma_state(
    supports_64bit: bool,
    dma_domain: DomainId,
) -> Result<AhciPortState, BlockError> {
    // CLB: device reads command headers and writes `prdbc` -> Bidirectional.
    // FB: device writes received FIS structures -> FromDevice.
    // CTBA: device only reads command FIS + PRDT -> ToDevice (read-only in IOMMU).
    // Bounce: shared staging buffer for sector reads/writes -> Bidirectional.
    let clb_dma =
        alloc_dma_buffer_for_domain(dma_domain, AHCI_PAGE_SIZE, DmaDirection::Bidirectional)
            .map_err(|_| BlockError::NoMem)?;
    let fb_dma = alloc_dma_buffer_for_domain(dma_domain, AHCI_PAGE_SIZE, DmaDirection::FromDevice)
        .map_err(|_| BlockError::NoMem)?;
    let ctba_dma = alloc_dma_buffer_for_domain(dma_domain, AHCI_PAGE_SIZE, DmaDirection::ToDevice)
        .map_err(|_| BlockError::NoMem)?;
    let io_bounce_dma = alloc_dma_buffer_for_domain(
        dma_domain,
        AHCI_IO_BOUNCE_BYTES,
        DmaDirection::Bidirectional,
    )
    .map_err(|_| BlockError::NoMem)?;

    for dma in [&clb_dma, &fb_dma, &ctba_dma, &io_bounce_dma] {
        let base = dma.iova();
        let size = dma.size() as u64;
        if size == 0 || (base & 1) != 0 {
            return Err(BlockError::Invalid);
        }
        let end = base.checked_add(size - 1).ok_or(BlockError::Invalid)?;
        if !supports_64bit && (end >> 32) != 0 {
            return Err(BlockError::NotSupported);
        }
    }

    unsafe {
        core::ptr::write_bytes(clb_dma.virt_ptr(), 0, AHCI_PAGE_SIZE);
        core::ptr::write_bytes(fb_dma.virt_ptr(), 0, AHCI_PAGE_SIZE);
        core::ptr::write_bytes(ctba_dma.virt_ptr(), 0, AHCI_PAGE_SIZE);
        core::ptr::write_bytes(io_bounce_dma.virt_ptr(), 0, AHCI_IO_BOUNCE_BYTES);
    }

    Ok(AhciPortState {
        clb_dma: Some(clb_dma),
        fb_dma: Some(fb_dma),
        ctba_dma: Some(ctba_dma),
        io_bounce_dma: Some(io_bounce_dma),
        offline: false,
        retired: false,
    })
}

fn probe_sata_port(
    hba: &Arc<AhciHba>,
    vs: u32,
    dev_name: &'static str,
    pending: &mut PendingPort,
) -> Result<ProbedBlockDevice, BlockError> {
    let abar_virt = hba.abar_virt;
    let port = pending.port;
    start_ahci_port(abar_virt, port)?;

    let fis = FisRegH2D::build(ATA_CMD_IDENTIFY, 0, 0, false);
    {
        let clb = pending.state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
        let ctba = pending.state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
        let bounce = pending
            .state
            .io_bounce_dma
            .as_ref()
            .ok_or(BlockError::Offline)?;
        execute_slot0_command(
            abar_virt,
            port,
            clb,
            ctba,
            fis,
            Some(bounce.iova()),
            512,
            false,
        )
        .map_err(|e| e.err)?;
    }

    let mut identify_buf = [0u8; 512];
    unsafe {
        let bounce = pending
            .state
            .io_bounce_dma
            .as_ref()
            .ok_or(BlockError::Offline)?;
        core::ptr::copy_nonoverlapping(bounce.virt_ptr(), identify_buf.as_mut_ptr(), 512);
        core::ptr::write_bytes(bounce.virt_ptr(), 0, 512);
    }
    let geometry = parse_ata_identify_geometry(&identify_buf)?;
    let flush_ext_supported = parse_ata_identify_flush_ext(&identify_buf);
    let (model_buf, model_len) = parse_ata_identify_model(&identify_buf);
    let model = core::str::from_utf8(&model_buf[..model_len]).unwrap_or("SATA");

    // Initialize placeholder as offline+retired so an `Arc::try_new` OOM drop
    // never retires `pending`'s active port slot a second time.
    let device = Arc::try_new(AhciBlockDevice {
        name: dev_name,
        hba: Arc::clone(hba),
        port,
        geometry,
        flush_ext_supported,
        published: AtomicBool::new(false),
        state: Mutex::new(AhciPortState {
            clb_dma: None,
            fb_dma: None,
            ctba_dma: None,
            io_bounce_dma: None,
            offline: true,
            retired: true,
        }),
    })
    .map_err(|_| BlockError::NoMem)?;

    {
        let mut st = device.state.lock();
        st.clb_dma = pending.state.clb_dma.take();
        st.fb_dma = pending.state.fb_dma.take();
        st.ctba_dma = pending.state.ctba_dma.take();
        st.io_bounce_dma = pending.state.io_bounce_dma.take();
        st.offline = false;
        st.retired = false;
        pending.state.offline = true;
        pending.state.retired = true;
    }

    klog_always!(
        "      ✓ AHCI {:04x}:{:02x}:{:02x}.{} v{}.{} port {} -> /dev/{} model=\"{}\" sectors={} sector_size={} ({} MiB)",
        hba.bdf.segment,
        hba.bdf.bus,
        hba.bdf.device,
        hba.bdf.function,
        (vs >> 16) & 0xFFFF,
        (vs >> 8) & 0xFF,
        port,
        dev_name,
        model,
        geometry.capacity_sectors(),
        geometry.sector_size(),
        geometry.capacity_bytes() / (1024 * 1024)
    );

    Ok(ProbedBlockDevice::new(
        device as Arc<dyn BlockDevice>,
        dev_name,
    ))
}

fn probe_atapi_port(
    hba: &Arc<AhciHba>,
    vs: u32,
    dev_name: &'static str,
    dev_minor: u32,
    pending: &mut PendingPort,
) -> Result<ProbedBlockDevice, BlockError> {
    let abar_virt = hba.abar_virt;
    let port = pending.port;
    start_ahci_port(abar_virt, port)?;

    let clb = pending.state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
    let ctba = pending.state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
    let bounce = pending
        .state
        .io_bounce_dma
        .as_ref()
        .ok_or(BlockError::Offline)?;

    // 1. Clear initial UNIT ATTENTION via TEST UNIT READY + REQUEST SENSE retries.
    let mut ready = false;
    for _ in 0..4 {
        let tur = build_atapi_test_unit_ready_cdb();
        match execute_slot0_atapi_packet(abar_virt, port, clb, ctba, &tur, None, 0, 0) {
            Ok(_) => {
                ready = true;
                break;
            }
            Err(err) if err.task_file_error => {
                recover_ahci_port_after_tfes(abar_virt, port)?;
                let sense_cdb = build_atapi_request_sense_cdb(18);
                unsafe {
                    core::ptr::write_bytes(bounce.virt_ptr(), 0, 18);
                }
                let sense_res = execute_slot0_atapi_packet(
                    abar_virt,
                    port,
                    clb,
                    ctba,
                    &sense_cdb,
                    Some(bounce.iova()),
                    18,
                    18,
                );
                if let Err(serr) = sense_res {
                    if serr.task_file_error {
                        recover_ahci_port_after_tfes(abar_virt, port)?;
                    } else {
                        return Err(serr.err);
                    }
                }
            }
            Err(err) => return Err(err.err),
        }
    }
    if !ready {
        return Err(BlockError::NotFound);
    }

    // 2. Best-effort SCSI INQUIRY (36 bytes) for model identification.
    let mut model_buf = [b' '; 25];
    let mut model_len = 0usize;
    {
        let inq_cdb = build_atapi_inquiry_cdb(36);
        unsafe {
            core::ptr::write_bytes(bounce.virt_ptr(), 0, 36);
        }
        match execute_slot0_atapi_packet(
            abar_virt,
            port,
            clb,
            ctba,
            &inq_cdb,
            Some(bounce.iova()),
            36,
            36,
        ) {
            Ok(_) => {
                let mut inq = [0u8; 36];
                unsafe {
                    core::ptr::copy_nonoverlapping(bounce.virt_ptr(), inq.as_mut_ptr(), 36);
                    core::ptr::write_bytes(bounce.virt_ptr(), 0, 36);
                }
                (model_buf, model_len) = parse_scsi_inquiry_model(&inq);
            }
            Err(err) if err.task_file_error => {
                recover_ahci_port_after_tfes(abar_virt, port)?;
            }
            Err(err) => return Err(err.err),
        }
    }

    // 3. SCSI READ CAPACITY (10) (8 bytes) for exact 2048-byte sector geometry.
    let cap_cdb = build_atapi_read_capacity10_cdb();
    unsafe {
        core::ptr::write_bytes(bounce.virt_ptr(), 0, 8);
    }
    execute_slot0_atapi_packet(
        abar_virt,
        port,
        clb,
        ctba,
        &cap_cdb,
        Some(bounce.iova()),
        8,
        8,
    )
    .map_err(|e| e.err)?;

    let mut cap_buf = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping(bounce.virt_ptr(), cap_buf.as_mut_ptr(), 8);
        core::ptr::write_bytes(bounce.virt_ptr(), 0, 8);
    }
    let (capacity_sectors, sector_size) =
        parse_scsi_read_capacity10(&cap_buf).ok_or(BlockError::Invalid)?;
    let geometry = BlockGeometry::from_logical(sector_size, capacity_sectors)?;
    let model = if model_len > 0 {
        core::str::from_utf8(&model_buf[..model_len]).unwrap_or("ATAPI CD-ROM")
    } else {
        "ATAPI CD-ROM"
    };

    // Initialize placeholder as offline+retired so an `Arc::try_new` OOM drop
    // never retires `pending`'s active port slot a second time.
    let device = Arc::try_new(AhciAtapiDevice {
        name: dev_name,
        dev_minor,
        hba: Arc::clone(hba),
        port,
        geometry,
        published: AtomicBool::new(false),
        state: Mutex::new(AhciPortState {
            clb_dma: None,
            fb_dma: None,
            ctba_dma: None,
            io_bounce_dma: None,
            offline: true,
            retired: true,
        }),
    })
    .map_err(|_| BlockError::NoMem)?;

    {
        let mut st = device.state.lock();
        st.clb_dma = pending.state.clb_dma.take();
        st.fb_dma = pending.state.fb_dma.take();
        st.ctba_dma = pending.state.ctba_dma.take();
        st.io_bounce_dma = pending.state.io_bounce_dma.take();
        st.offline = false;
        st.retired = false;
        pending.state.offline = true;
        pending.state.retired = true;
    }

    klog_always!(
        "      ✓ AHCI-ATAPI {:04x}:{:02x}:{:02x}.{} v{}.{} port {} -> /dev/{} model=\"{}\" sectors={}x{} ({} MiB)",
        hba.bdf.segment,
        hba.bdf.bus,
        hba.bdf.device,
        hba.bdf.function,
        (vs >> 16) & 0xFFFF,
        (vs >> 8) & 0xFF,
        port,
        dev_name,
        model,
        capacity_sectors,
        sector_size,
        (capacity_sectors * u64::from(sector_size)) / (1024 * 1024)
    );

    Ok(ProbedBlockDevice::new(
        device as Arc<dyn BlockDevice>,
        dev_name,
    ))
}

fn init_ahci_controller(
    bdf: PciBdf,
    sata_idx: &mut usize,
    sr_idx: &mut usize,
    iommu_required: bool,
) -> Result<Vec<ProbedBlockDevice>, BlockError> {
    // 1. Disable MSE/BME BEFORE IOMMU attach or BAR5 sizing.
    if !pcie::disable_memory_and_bus_master(bdf) {
        return Err(BlockError::PermissionDenied);
    }

    // 2. Fail-closed per-device isolated IOMMU attachment.
    let (iommu_attached, dma_domain) = match iommu::attach_device_isolated(bdf.to_iommu_id()) {
        Ok(domain_id) => (true, domain_id),
        Err(IommuError::NotAvailable) if !iommu_required => (false, 0),
        Err(err) => {
            klog!(
                Error,
                "    ! AHCI {:04x}:{:02x}:{:02x}.{} IOMMU attach refused: {:?}",
                bdf.segment,
                bdf.bus,
                bdf.device,
                bdf.function,
                err
            );
            return Err(BlockError::PermissionDenied);
        }
    };

    let mut early_guard = AhciEarlyGuard {
        bdf,
        abar_mapping: None,
        iommu_attached,
        pci_enabled: false,
        disarmed: false,
    };

    // 3. Size ABAR (BAR5) while MSE/BME disabled, then map UC MMIO.
    let abar = pcie::probe_mmio_bar(bdf, AHCI_ABAR_INDEX).ok_or(BlockError::Invalid)?;
    if abar.size < AHCI_MIN_ABAR_BYTES {
        return Err(BlockError::Invalid);
    }
    let map_len = (abar.size as usize).min(AHCI_MAX_MAPPED_ABAR_BYTES);
    let abar_mapping = crate::map_single_mmio_window(abar.phys_base, map_len)?;
    let abar_virt = abar_mapping.virt_base();
    early_guard.abar_mapping = Some(abar_mapping);

    early_guard.pci_enabled = true;
    // Enable ONLY Memory Space Enable (MSE=1, BME=0) while resetting/stopping
    // all ports and programming fresh DMA addresses. Bus Master Enable is
    // deferred until right before starting bound ports so no firmware-left
    // DMA engine on any port can fire against stale physical addresses.
    if !pcie::enable_memory_space_only(bdf) {
        return Err(BlockError::Io);
    }

    // 4. Enable AHCI mode (`GHC.AE = 1`), keep global interrupts masked (`GHC.IE = 0`),
    //    and stop EVERY implemented port before BME is ever enabled.
    let ghc = reg_read32(abar_virt, HBA_REG_GHC);
    reg_write32(abar_virt, HBA_REG_GHC, (ghc | HBA_GHC_AE) & !HBA_GHC_IE);
    let mut pi = reg_read32(abar_virt, HBA_REG_PI);
    let mut all_ports_stopped = true;
    for p in 0..32usize {
        if (pi & (1u32 << p)) == 0 {
            continue;
        }
        if port_reg(p, PORT_REG_CI) + 4 > map_len {
            break;
        }
        reg_write32(abar_virt, port_reg(p, PORT_REG_IE), 0);
        if !stop_ahci_port(abar_virt, p) {
            all_ports_stopped = false;
        }
        reg_write32(abar_virt, port_reg(p, PORT_REG_IS), u32::MAX);
        reg_write32(abar_virt, port_reg(p, PORT_REG_SERR), u32::MAX);
    }
    if !all_ports_stopped {
        // Issue full HBA reset (`GHC.HR = 1`) to halt any wedged firmware port.
        let ghc_cur = reg_read32(abar_virt, HBA_REG_GHC);
        reg_write32(abar_virt, HBA_REG_GHC, ghc_cur | HBA_GHC_AE | HBA_GHC_HR);
        fence(Ordering::SeqCst);
        let mut reset_done = false;
        for _ in 0..HBA_RESET_MAX_POLLS {
            if (reg_read32(abar_virt, HBA_REG_GHC) & HBA_GHC_HR) == 0 {
                reset_done = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !reset_done {
            return Err(BlockError::Io);
        }
        let ghc_post = reg_read32(abar_virt, HBA_REG_GHC);
        reg_write32(
            abar_virt,
            HBA_REG_GHC,
            (ghc_post | HBA_GHC_AE) & !HBA_GHC_IE,
        );
        pi = reg_read32(abar_virt, HBA_REG_PI);
        for p in 0..32usize {
            if (pi & (1u32 << p)) == 0 {
                continue;
            }
            if port_reg(p, PORT_REG_CI) + 4 > map_len {
                break;
            }
            reg_write32(abar_virt, port_reg(p, PORT_REG_IE), 0);
            if !stop_ahci_port(abar_virt, p) {
                return Err(BlockError::Io);
            }
            reg_write32(abar_virt, port_reg(p, PORT_REG_IS), u32::MAX);
            reg_write32(abar_virt, port_reg(p, PORT_REG_SERR), u32::MAX);
        }
    }
    reg_write32(abar_virt, HBA_REG_IS, u32::MAX);

    let cap = reg_read32(abar_virt, HBA_REG_CAP);
    let vs = reg_read32(abar_virt, HBA_REG_VS);
    let supports_64bit = (cap & HBA_CAP_S64A) != 0;

    // 5. Discover all active SATA disk and ATAPI optical ports on this HBA.
    let mut candidates: [(usize, AhciPortKind); MAX_PORTS_PER_HBA] =
        [(0, AhciPortKind::Sata); MAX_PORTS_PER_HBA];
    let mut cand_count = 0usize;
    let mut local_sata = *sata_idx;
    let mut local_sr = *sr_idx;
    for port in 0..32usize {
        if cand_count >= MAX_PORTS_PER_HBA {
            break;
        }
        if (pi & (1u32 << port)) == 0 {
            continue;
        }
        if port_reg(port, PORT_REG_CI) + 4 > map_len {
            break;
        }
        let ssts = reg_read32(abar_virt, port_reg(port, PORT_REG_SSTS));
        let det = ssts & 0x0F;
        let ipm = (ssts >> 8) & 0x0F;
        if det != SSTS_DET_PRESENT || ipm != SSTS_IPM_ACTIVE {
            continue;
        }
        let sig = reg_read32(abar_virt, port_reg(port, PORT_REG_SIG));
        match classify_ahci_signature(sig) {
            Some(AhciPortKind::Sata) if local_sata < SATA_DEV_NAMES.len() => {
                candidates[cand_count] = (port, AhciPortKind::Sata);
                cand_count += 1;
                local_sata += 1;
            }
            Some(AhciPortKind::Atapi) if local_sr < ATAPI_DEV_NAMES.len() => {
                candidates[cand_count] = (port, AhciPortKind::Atapi);
                cand_count += 1;
                local_sr += 1;
            }
            _ => {}
        }
    }
    if cand_count == 0 {
        return Err(BlockError::NotFound);
    }

    // Transfer ABAR & IOMMU ownership to shared `Arc<AhciHba>`.
    let hba = Arc::try_new(AhciHba {
        bdf,
        abar_virt,
        abar_mapping: Mutex::new(None),
        iommu_attached,
        ecam_pinned: AtomicBool::new(false),
        quarantined: AtomicBool::new(false),
        active_ports: AtomicUsize::new(0),
        pci_disabled: AtomicBool::new(false),
    })
    .map_err(|_| BlockError::NoMem)?;
    *hba.abar_mapping.lock() = early_guard.abar_mapping.take();
    early_guard.disarmed = true;

    let mut pending = PendingPorts {
        slots: [const { None }; MAX_PORTS_PER_HBA],
        hba: Arc::clone(&hba),
    };

    // 6 & 7. Allocate DMA rings and program `PxCLB`/`PxFB` for every candidate
    // port while `BME == 0` and all ports are stopped.
    for (slot_idx, &(port, kind)) in candidates[..cand_count].iter().enumerate() {
        let state = match alloc_port_dma_state(supports_64bit, dma_domain) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let clb_iova = state.clb_dma.as_ref().unwrap().iova();
        let fb_iova = state.fb_dma.as_ref().unwrap().iova();
        reg_write32(abar_virt, port_reg(port, PORT_REG_CLB), clb_iova as u32);
        reg_write32(
            abar_virt,
            port_reg(port, PORT_REG_CLBU),
            (clb_iova >> 32) as u32,
        );
        reg_write32(abar_virt, port_reg(port, PORT_REG_FB), fb_iova as u32);
        reg_write32(
            abar_virt,
            port_reg(port, PORT_REG_FBU),
            (fb_iova >> 32) as u32,
        );
        reg_write32(abar_virt, port_reg(port, PORT_REG_IS), u32::MAX);
        reg_write32(abar_virt, port_reg(port, PORT_REG_SERR), u32::MAX);
        reg_write32(abar_virt, port_reg(port, PORT_REG_IE), 0);
        hba.active_ports.fetch_add(1, Ordering::AcqRel);
        pending.slots[slot_idx] = Some(PendingPort { port, kind, state });
    }
    reg_write32(abar_virt, HBA_REG_IS, u32::MAX);
    fence(Ordering::SeqCst);

    // 8. Only NOW enable PCI Bus Master Enable and probe each configured port.
    if !pcie::enable_memory_and_bus_master(bdf) {
        return Err(BlockError::Io);
    }

    let mut probed = Vec::new();
    probed
        .try_reserve_exact(cand_count)
        .map_err(|_| BlockError::NoMem)?;

    for slot in &mut pending.slots {
        let Some(mut p) = slot.take() else {
            continue;
        };
        let dev_name = match p.kind {
            AhciPortKind::Sata => {
                if *sata_idx >= SATA_DEV_NAMES.len() {
                    let _ = p.state.quiesce_or_quarantine(&hba, p.port);
                    continue;
                }
                SATA_DEV_NAMES[*sata_idx]
            }
            AhciPortKind::Atapi => {
                if *sr_idx >= ATAPI_DEV_NAMES.len() {
                    let _ = p.state.quiesce_or_quarantine(&hba, p.port);
                    continue;
                }
                ATAPI_DEV_NAMES[*sr_idx]
            }
        };
        let res = match p.kind {
            AhciPortKind::Sata => probe_sata_port(&hba, vs, dev_name, &mut p),
            AhciPortKind::Atapi => probe_atapi_port(&hba, vs, dev_name, *sr_idx as u32, &mut p),
        };
        match res {
            Ok(dev) => {
                match p.kind {
                    AhciPortKind::Sata => *sata_idx += 1,
                    AhciPortKind::Atapi => *sr_idx += 1,
                }
                // lint-fallible: PREALLOCATED(try_reserve_exact(cand_count) above)
                probed.push(dev);
            }
            Err(err) => {
                let _ = p.state.quiesce_or_quarantine(&hba, p.port);
                if err != BlockError::NotFound {
                    klog!(
                        Warn,
                        "      ! AHCI {:04x}:{:02x}:{:02x}.{} port {} ({:?}) probe failed: {:?}",
                        bdf.segment,
                        bdf.bus,
                        bdf.device,
                        bdf.function,
                        p.port,
                        p.kind,
                        err
                    );
                }
            }
        }
    }

    if probed.is_empty() {
        return Err(BlockError::NotFound);
    }

    // Pin ECAM bus only for a controller that actually bound at least one port.
    pcie::pin_ecam_bus(bdf.segment, bdf.bus);
    hba.ecam_pinned.store(true, Ordering::Release);
    Ok(probed)
}

/// Probe PCIe / PCI buses for AHCI controllers and expose all active SATA disks
/// (`/dev/sd*`) and ATAPI optical drives (`/dev/sr*`).
pub fn probe_ahci_devices(iommu_required: bool) -> Vec<ProbedBlockDevice> {
    let mut bdfs = [PciBdf::new(0, 0, 0, 0); 8];
    let count = scan_ahci_controllers(&mut bdfs);
    let mut results = Vec::new();
    let mut sata_idx = 0usize;
    let mut sr_idx = 0usize;
    for &bdf in &bdfs[..count] {
        match init_ahci_controller(bdf, &mut sata_idx, &mut sr_idx, iommu_required) {
            Ok(devs) => {
                if results.try_reserve(devs.len()).is_err() {
                    break;
                }
                for dev in devs {
                    // lint-fallible: PREALLOCATED(try_reserve(devs.len()) above)
                    results.push(dev);
                }
            }
            Err(BlockError::NotFound) => {
                // Controller present (e.g. Q35 built-in ICH9 AHCI) with no attached media.
            }
            Err(err) => {
                klog!(
                    Warn,
                    "      ! AHCI {:04x}:{:02x}:{:02x}.{} probe failed: {:?}",
                    bdf.segment,
                    bdf.bus,
                    bdf.device,
                    bdf.function,
                    err
                );
            }
        }
    }
    results
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ahci_identify_logical_sector_sizes_and_4kn_dma_chunks() {
        let identify = |flags: u16, words: u32| {
            let mut id = [0u8; 512];
            id[83 * 2..84 * 2].copy_from_slice(&(1u16 << 10).to_le_bytes());
            id[100 * 2..104 * 2].copy_from_slice(&256u64.to_le_bytes());
            id[106 * 2..107 * 2].copy_from_slice(&flags.to_le_bytes());
            id[117 * 2..119 * 2].copy_from_slice(&words.to_le_bytes());
            parse_ata_identify_geometry(&id)
        };
        for flags in [0, 0x1000, 0x6003, 0x9000, 0xffff] {
            assert_eq!(identify(flags, 2048).unwrap().sector_size(), 512);
        }
        for words in [256, 512, 1024, 2048] {
            assert_eq!(identify(0x5000, words).unwrap().sector_size(), words * 2);
        }
        for words in [0, 128, 768, 4096, 0x1_0800, 0x8000_0800] {
            assert_eq!(identify(0x5000, words), Err(BlockError::NotSupported));
        }
        let geom = identify(0x5000, 2048).unwrap();
        assert_eq!(geom.capacity_bytes(), 256 * 4096);
        assert_eq!(geom.request_start(255, 4096), Ok(255 * 4096));
        assert_eq!(geom.request_start(255, 8192), Err(BlockError::Invalid));
        assert_eq!(geom.request_start(1, 512), Err(BlockError::Invalid));
        for cmd in [ATA_CMD_READ_DMA_EXT, ATA_CMD_WRITE_DMA_EXT] {
            let mut chunks = ata_dma_chunks(geom, cmd, 7, 35 * 4096);
            assert_eq!(
                chunks.next(),
                Some((FisRegH2D::build(cmd, 7, 32, true), 0..32 * 4096))
            );
            assert_eq!(
                chunks.next(),
                Some((FisRegH2D::build(cmd, 39, 3, true), 32 * 4096..35 * 4096))
            );
            assert!(chunks.next().is_none());
        }
    }

    #[test]
    fn ahci_fis_and_identify_parsing() {
        let fis = FisRegH2D::build(ATA_CMD_READ_DMA_EXT, 0x0012_3456_789A, 16, true);
        assert_eq!(fis.fis_type, FIS_TYPE_REG_H2D);
        assert_eq!(fis.pmport_c, 0x80);
        assert_eq!(fis.command, ATA_CMD_READ_DMA_EXT);
        assert_eq!(fis.lba0, 0x9A);
        assert_eq!(fis.lba1, 0x78);
        assert_eq!(fis.lba2, 0x56);
        assert_eq!(fis.lba3, 0x34);
        assert_eq!(fis.lba4, 0x12);
        assert_eq!(fis.lba5, 0x00);
        assert_eq!(fis.device, 1 << 6);
        assert_eq!(fis.countl, 16);
        assert_eq!(fis.counth, 0);

        let mut id = [0u8; 512];
        // LBA28-only drive must be rejected since we issue LBA48 `*_EXT` commands.
        id[60 * 2..60 * 2 + 4].copy_from_slice(&1024u32.to_le_bytes());
        assert_eq!(parse_ata_identify_sectors(&id), None);
        assert!(!parse_ata_identify_flush_ext(&id));

        // Enable LBA48 (bit 10) + FLUSH CACHE EXT (bit 13) in word 83
        id[83 * 2..83 * 2 + 2].copy_from_slice(&((1u16 << 10) | (1u16 << 13)).to_le_bytes());
        // LBA48 sector count in words 100..104: 65536 sectors (32 MiB)
        let sectors: u64 = 65_536;
        id[100 * 2..100 * 2 + 8].copy_from_slice(&sectors.to_le_bytes());
        // Byte-swapped model string "QEMU HARDDISK" at word 27 (pairs: QE,MU, H,AR,DD,IS,K )
        let model_raw = b"EQUMH RADDSI K  ";
        id[27 * 2..27 * 2 + model_raw.len()].copy_from_slice(model_raw);

        assert_eq!(parse_ata_identify_sectors(&id), Some(65_536));
        assert!(parse_ata_identify_flush_ext(&id));
        let (model_buf, model_len) = parse_ata_identify_model(&id);
        assert_eq!(
            core::str::from_utf8(&model_buf[..model_len]).unwrap(),
            "QEMU HARDDISK"
        );

        // Non-zero word 103 (> 48-bit LBA space) must be rejected.
        id[103 * 2..103 * 2 + 2].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(parse_ata_identify_sectors(&id), None);
    }

    #[test]
    fn ahci_atapi_cdb_builders_and_signature_classification() {
        assert_eq!(
            classify_ahci_signature(SATA_SIG_ATA),
            Some(AhciPortKind::Sata)
        );
        assert_eq!(
            classify_ahci_signature(SATA_SIG_ATAPI),
            Some(AhciPortKind::Atapi)
        );
        assert_eq!(classify_ahci_signature(0xFFFF_FFFF), None);

        assert_eq!(
            build_atapi_test_unit_ready_cdb()[0],
            SCSI_CMD_TEST_UNIT_READY
        );
        assert_eq!(
            build_atapi_request_sense_cdb(18),
            [SCSI_CMD_REQUEST_SENSE, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            build_atapi_inquiry_cdb(36),
            [SCSI_CMD_INQUIRY, 0, 0, 0, 36, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            build_atapi_read_capacity10_cdb(),
            [SCSI_CMD_READ_CAPACITY_10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            build_atapi_read10_cdb(0x0102_0304, 0x0008),
            [
                SCSI_CMD_READ_10,
                0,
                0x01,
                0x02,
                0x03,
                0x04,
                0,
                0x00,
                0x08,
                0,
                0,
                0
            ]
        );
    }

    #[test]
    fn ahci_atapi_read_capacity10_and_inquiry_parsing() {
        // Valid 16 MiB CD-ROM: last_lba = 8191, block_len = 2048 -> 8192 sectors.
        let mut cap = [0u8; 8];
        cap[0..4].copy_from_slice(&8191u32.to_be_bytes());
        cap[4..8].copy_from_slice(&2048u32.to_be_bytes());
        assert_eq!(parse_scsi_read_capacity10(&cap), Some((8192, 2048)));

        // Non-2048 optical sector size must be rejected.
        cap[4..8].copy_from_slice(&512u32.to_be_bytes());
        assert_eq!(parse_scsi_read_capacity10(&cap), None);

        // Overflow sentinel last_lba == u32::MAX must be rejected.
        cap[0..4].copy_from_slice(&u32::MAX.to_be_bytes());
        cap[4..8].copy_from_slice(&2048u32.to_be_bytes());
        assert_eq!(parse_scsi_read_capacity10(&cap), None);

        // Short buffer rejected.
        assert_eq!(parse_scsi_read_capacity10(&cap[..7]), None);

        // SCSI INQUIRY vendor + product formatting.
        let mut inq = [b' '; 36];
        inq[0] = 0x05; // CD/DVD peripheral type
        inq[8..12].copy_from_slice(b"QEMU");
        inq[16..31].copy_from_slice(b"QEMU DVD-ROM   ");
        let (buf, len) = parse_scsi_inquiry_model(&inq);
        assert_eq!(
            core::str::from_utf8(&buf[..len]).unwrap(),
            "QEMU QEMU DVD-ROM"
        );
    }

    #[test]
    fn block3_ata_tfes_recovers_port_and_timeout_quiesces() {
        // 1) Task-file error (e.g. bad sector) recovers port, scrubs bounce,
        //    and returns BlockError::Io while keeping the port online.
        let mut recovered = 0usize;
        let mut scrubbed = 0usize;
        let mut quiesced = 0usize;
        let mut ctx = ();
        let err = handle_ata_slot0_error(
            &mut ctx,
            Slot0Error {
                err: BlockError::Io,
                task_file_error: true,
            },
            |_| {
                recovered += 1;
                Ok(())
            },
            |_| scrubbed += 1,
            |_| quiesced += 1,
        );
        assert_eq!(err, BlockError::Io);
        assert_eq!(recovered, 1);
        assert_eq!(scrubbed, 1);
        assert_eq!(quiesced, 0);

        // 2) Failed TFES recovery quiesces the port.
        let mut quiesced_failed_rec = 0usize;
        let mut scrubbed_failed_rec = 0usize;
        let err2 = handle_ata_slot0_error(
            &mut ctx,
            Slot0Error {
                err: BlockError::Io,
                task_file_error: true,
            },
            |_| Err(BlockError::Io),
            |_| scrubbed_failed_rec += 1,
            |_| quiesced_failed_rec += 1,
        );
        assert_eq!(err2, BlockError::Io);
        assert_eq!(scrubbed_failed_rec, 0);
        assert_eq!(quiesced_failed_rec, 1);

        // 3) Command timeout (task_file_error = false) skips recovery and quiesces.
        let mut recovered_timeout = 0usize;
        let mut quiesced_timeout = 0usize;
        let err3 = handle_ata_slot0_error(
            &mut ctx,
            Slot0Error {
                err: BlockError::Io,
                task_file_error: false,
            },
            |_| {
                recovered_timeout += 1;
                Ok(())
            },
            |_| {},
            |_| quiesced_timeout += 1,
        );
        assert_eq!(err3, BlockError::Io);
        assert_eq!(recovered_timeout, 0);
        assert_eq!(quiesced_timeout, 1);
    }

    #[test]
    fn block3_atapi_unit_attention_retries_once_and_medium_error_keeps_port_online() {
        // Sense parser covers fixed (0x70/0x71) with byte-7 length check and
        // short descriptor (0x72/0x73) formats.
        let mut ua_reset_sense = [0u8; 18];
        ua_reset_sense[0] = 0x70;
        ua_reset_sense[2] = SCSI_SENSE_UNIT_ATTENTION;
        ua_reset_sense[7] = 10; // Additional Sense Length -> bytes 8..18 valid
        ua_reset_sense[12] = SCSI_ASC_POWER_ON_OR_RESET;
        assert_eq!(
            parse_scsi_sense(&ua_reset_sense),
            Some(ScsiSenseInfo {
                key: SCSI_SENSE_UNIT_ATTENTION,
                asc: Some(SCSI_ASC_POWER_ON_OR_RESET),
            })
        );
        assert!(is_retryable_atapi_unit_attention(&ua_reset_sense));

        // Padded fixed-format response declaring Additional Sense Length < 5
        // must NOT read stale byte 12 as ASC=0x29.
        let mut short_fixed_sense = ua_reset_sense;
        short_fixed_sense[7] = 4;
        assert_eq!(
            parse_scsi_sense(&short_fixed_sense),
            Some(ScsiSenseInfo {
                key: SCSI_SENSE_UNIT_ATTENTION,
                asc: None,
            })
        );
        assert!(!is_retryable_atapi_unit_attention(&short_fixed_sense));
        assert!(is_media_invalidating_unit_attention(&short_fixed_sense));

        // Short 4-byte descriptor-format reset UA is accepted and retryable.
        assert!(is_retryable_atapi_unit_attention(&[
            0x72,
            SCSI_SENSE_UNIT_ATTENTION,
            SCSI_ASC_POWER_ON_OR_RESET,
            0x00,
        ]));
        // Media-change UA (ASC=0x28) must NOT be retried and must invalidate
        // the stale media handle so mounted filesystems cannot read replacement media.
        let mut ua_media_change = [0u8; 18];
        ua_media_change[0] = 0x70;
        ua_media_change[2] = SCSI_SENSE_UNIT_ATTENTION;
        ua_media_change[7] = 10;
        ua_media_change[12] = SCSI_ASC_MEDIUM_MAY_HAVE_CHANGED;
        assert!(!is_retryable_atapi_unit_attention(&ua_media_change));
        assert!(is_media_invalidating_unit_attention(&ua_media_change));
        assert_eq!(
            parse_scsi_sense(&[0x72, 0x03]),
            Some(ScsiSenseInfo {
                key: 0x03,
                asc: None,
            })
        );
        assert_eq!(parse_scsi_sense(&[0x00, 0x06, 0x06]), None);

        // 1) CHECK CONDITION with reset UNIT ATTENTION (ASC=0x29) recovers,
        //    issues REQUEST SENSE, retries READ(10) once, and succeeds without quiescing.
        let mut read_calls = 0usize;
        let mut recover_calls = 0usize;
        let mut scrub_calls = 0usize;
        let mut sense_calls = 0usize;
        let mut quiesce_calls = 0usize;
        let mut ctx = ();
        let res = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                read_calls += 1;
                if read_calls == 1 {
                    Err(Slot0Error {
                        err: BlockError::Io,
                        task_file_error: true,
                    })
                } else {
                    Ok(2048)
                }
            },
            |_| {
                recover_calls += 1;
                Ok(())
            },
            |_| scrub_calls += 1,
            |_| {
                sense_calls += 1;
                Ok((ua_reset_sense, 18))
            },
            |_| quiesce_calls += 1,
        );
        assert_eq!(res, Ok(()));
        assert_eq!(read_calls, 2);
        assert_eq!(recover_calls, 1);
        assert_eq!(scrub_calls, 1);
        assert_eq!(sense_calls, 1);
        assert_eq!(quiesce_calls, 0);

        // 1b) Media-change UNIT ATTENTION (ASC=0x28) retires the stale media
        //     handle (quiesce) and returns Io so mounted filesystems never
        //     silently read sectors from replacement media using old extents.
        let mut mc_reads = 0usize;
        let mut mc_quiesces = 0usize;
        let res_mc = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                mc_reads += 1;
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: true,
                })
            },
            |_| Ok(()),
            |_| {},
            |_| Ok((ua_media_change, 18)),
            |_| mc_quiesces += 1,
        );
        assert_eq!(res_mc, Err(BlockError::Io));
        assert_eq!(mc_reads, 1);
        assert_eq!(mc_quiesces, 1);

        // 1c) Unrecognized sense response or failed REQUEST SENSE (even TFES)
        //     must also quiesce fail-closed so a lost media-change cannot slip past.
        let mut bad_sense_quiesces = 0usize;
        let res_bad_sense = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: true,
                })
            },
            |_| Ok(()),
            |_| {},
            |_| Ok(([0u8; 18], 18)),
            |_| bad_sense_quiesces += 1,
        );
        assert_eq!(res_bad_sense, Err(BlockError::Io));
        assert_eq!(bad_sense_quiesces, 1);

        let mut sense_err_quiesces = 0usize;
        let res_sense_err = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: true,
                })
            },
            |_| Ok(()),
            |_| {},
            |_| {
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: true,
                })
            },
            |_| sense_err_quiesces += 1,
        );
        assert_eq!(res_sense_err, Err(BlockError::Io));
        assert_eq!(sense_err_quiesces, 1);

        // 2) CHECK CONDITION with MEDIUM ERROR (0x03) recovers and returns Io
        //    without retrying and without quiescing the port.
        let mut med_sense = [0u8; 18];
        med_sense[0] = 0x70;
        med_sense[2] = 0x03;
        let mut med_reads = 0usize;
        let mut med_quiesces = 0usize;
        let res2 = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                med_reads += 1;
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: true,
                })
            },
            |_| Ok(()),
            |_| {},
            |_| Ok((med_sense, 18)),
            |_| med_quiesces += 1,
        );
        assert_eq!(res2, Err(BlockError::Io));
        assert_eq!(med_reads, 1);
        assert_eq!(med_quiesces, 0);

        // 3) Timeout quiesces immediately without issuing REQUEST SENSE.
        let mut timeout_sense = 0usize;
        let mut timeout_quiesce = 0usize;
        let res3 = execute_atapi_chunk_with_retry(
            &mut ctx,
            |_| {
                Err(Slot0Error {
                    err: BlockError::Io,
                    task_file_error: false,
                })
            },
            |_| Ok(()),
            |_| {},
            |_| {
                timeout_sense += 1;
                Ok((ua_reset_sense, 18))
            },
            |_| timeout_quiesce += 1,
        );
        assert_eq!(res3, Err(BlockError::Io));
        assert_eq!(timeout_sense, 0);
        assert_eq!(timeout_quiesce, 1);
    }

    #[test]
    fn block6_ahci_poll_loop_reads_only_pxci_and_checks_pxis_periodically_for_tfes() {
        // 1) Normal completion within < AHCI_PXIS_POLL_STRIDE iterations performs
        //    ZERO PxIS reads inside the hot poll loop (1 MMIO read per iteration).
        let mut ci_reads = 0usize;
        let mut is_reads = 0usize;
        let mut is_clears = 0usize;
        let out = poll_slot0_completion(
            1024,
            || {
                ci_reads += 1;
                if ci_reads < 30 {
                    1
                } else {
                    0
                }
            },
            || {
                is_reads += 1;
                0
            },
            |_| {
                is_clears += 1;
            },
        );
        assert_eq!(out, Slot0PollOutcome::Completed);
        assert_eq!(ci_reads, 30);
        assert_eq!(
            is_reads, 0,
            "hot loop must poll only PxCI before stride boundary"
        );
        assert_eq!(is_clears, 0);

        // 2) Longer normal completion checks PxIS strictly once per AHCI_PXIS_POLL_STRIDE.
        let mut ci_reads = 0usize;
        let mut is_reads = 0usize;
        let out = poll_slot0_completion(
            1024,
            || {
                ci_reads += 1;
                if ci_reads < 150 {
                    1
                } else {
                    0
                }
            },
            || {
                is_reads += 1;
                0
            },
            |_| {},
        );
        assert_eq!(out, Slot0PollOutcome::Completed);
        assert_eq!(ci_reads, 150);
        assert_eq!(is_reads, 150 / AHCI_PXIS_POLL_STRIDE);

        // 3) TFES with stuck PxCI=1 is detected on the very first periodic PxIS
        //    check (iteration 64) and clears PxIS.
        let mut ci_reads = 0usize;
        let mut is_reads = 0usize;
        let mut cleared_val = 0u32;
        let out = poll_slot0_completion(
            1024,
            || {
                ci_reads += 1;
                1
            },
            || {
                is_reads += 1;
                PORT_IS_TFES | 1
            },
            |val| {
                cleared_val = val;
            },
        );
        assert_eq!(out, Slot0PollOutcome::TaskFileError);
        assert_eq!(ci_reads, AHCI_PXIS_POLL_STRIDE);
        assert_eq!(is_reads, 1);
        assert_eq!(cleared_val, PORT_IS_TFES | 1);

        // 4) Persistent stuck PxCI=1 with PxIS=0 times out cleanly at max_polls.
        let mut ci_reads = 0usize;
        let mut is_reads = 0usize;
        let out = poll_slot0_completion(
            200,
            || {
                ci_reads += 1;
                1
            },
            || {
                is_reads += 1;
                0
            },
            |_| {},
        );
        assert_eq!(out, Slot0PollOutcome::TimedOut);
        assert_eq!(ci_reads, 200);
        assert_eq!(is_reads, 200 / AHCI_PXIS_POLL_STRIDE);
    }
}
