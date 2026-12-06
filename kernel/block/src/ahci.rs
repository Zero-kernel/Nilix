//! AHCI 1.3.1 / SATA storage driver (`PCI class 01:06:01`).
//!
//! Discovers AHCI Host Bus Adapters via PCIe ECAM / legacy PCI configuration space,
//! enforces fail-closed IOMMU attachment before BAR5 (ABAR) mapping and Bus Master
//! activation, allocates IOMMU-backed DMA buffers (`clb`, `fb`, `ctba`, `io_bounce`),
//! probes active SATA disk ports (`PxSIG == 0x0000_0101`), executes `IDENTIFY DEVICE`,
//! `READ DMA EXT`, `WRITE DMA EXT`, and `FLUSH CACHE EXT`, and exposes `/dev/sda`
//! through [`BlockDevice`] with RAII quiescence/quarantine rollback.

use alloc::sync::Arc;
use core::ptr::{addr_of, read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, Ordering};
use spin::Mutex;

use iommu::IommuError;
use mm::dma::{alloc_dma_buffer, DmaBuffer};

use crate::pcie::{self, PciBdf};
use crate::{
    Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee, MappedMmioWindow,
    ProbedBlockDevice, BLOCK_DEV_MAJOR,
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
const SSTS_DET_PRESENT: u32 = 0x03;
const SSTS_IPM_ACTIVE: u32 = 0x01;

/// FIS & ATA commands.
const FIS_TYPE_REG_H2D: u8 = 0x27;
const ATA_CMD_READ_DMA_EXT: u8 = 0x25;
const ATA_CMD_WRITE_DMA_EXT: u8 = 0x35;
const ATA_CMD_FLUSH_CACHE_EXT: u8 = 0xEA;
const ATA_CMD_IDENTIFY: u8 = 0xEC;

const AHCI_SECTOR_SIZE: u32 = 512;
const AHCI_PAGE_SIZE: usize = 4096;
/// Bounce buffer size (16 KiB = 32 sectors per command; gentle on low-RAM buddy pools).
const AHCI_IO_BOUNCE_BYTES: usize = 16 * 1024;
const AHCI_MAX_SECTORS_PER_CMD: u32 = (AHCI_IO_BOUNCE_BYTES / AHCI_SECTOR_SIZE as usize) as u32;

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

/// Decode total addressable 512-byte sectors from a 512-byte ATA `IDENTIFY DEVICE` payload.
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
) -> Result<(), BlockError> {
    if byte_len > 0 && (data_iova.is_none() || (byte_len & 1) != 0 || byte_len > 4 * 1024 * 1024) {
        return Err(BlockError::Invalid);
    }
    if let Some(iova) = data_iova {
        if byte_len > 0 && (iova & 1) != 0 {
            return Err(BlockError::Invalid);
        }
    }

    // Fail closed if slot 0 is still active in hardware — never overwrite a
    // live Command Header / Command Table while the HBA may still be reading it.
    let ci_off = port_reg(port, PORT_REG_CI);
    if (reg_read32(abar_virt, ci_off) & 1) != 0 {
        return Err(BlockError::Io);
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
        return Err(BlockError::Io);
    }

    // Populate Command Table (CFIS at +0x00, PRDT[0] at +0x80).
    unsafe {
        core::ptr::write_bytes(ctba_dma.virt_ptr(), 0, 256);
        write_volatile(ctba_dma.virt_ptr() as *mut FisRegH2D, fis);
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
    let mut completed = false;
    for _ in 0..CMD_COMPLETE_MAX_POLLS {
        let is = reg_read32(abar_virt, is_off);
        if (is & PORT_IS_TFES) != 0 {
            reg_write32(abar_virt, is_off, is);
            return Err(BlockError::Io);
        }
        if (reg_read32(abar_virt, ci_off) & 1) == 0 {
            completed = true;
            break;
        }
        core::hint::spin_loop();
    }
    fence(Ordering::Acquire);

    let is = reg_read32(abar_virt, is_off);
    if is != 0 {
        reg_write32(abar_virt, is_off, is);
    }
    if !completed {
        return Err(BlockError::Io);
    }
    let tfd = reg_read32(abar_virt, tfd_off);
    if (is & PORT_IS_TFES) != 0 || (tfd & (PORT_TFD_ERR | PORT_TFD_DF)) != 0 {
        return Err(BlockError::Io);
    }
    if byte_len > 0 {
        // Verify HBA's Physical Region Descriptor Byte Count covers the full
        // requested transfer so short DMA completions cannot silently leak
        // uninitialized or stale bounce memory.
        let hdr_ptr = clb_dma.virt_ptr() as *const AhciCommandHeader;
        let transferred = unsafe { read_volatile(addr_of!((*hdr_ptr).prdbc)) } as usize;
        if transferred < byte_len {
            return Err(BlockError::Io);
        }
    }
    Ok(())
}

// ============================================================================
// AHCI BlockDevice Implementation
// ============================================================================

struct AhciPortState {
    clb_dma: Option<DmaBuffer>,
    fb_dma: Option<DmaBuffer>,
    ctba_dma: Option<DmaBuffer>,
    io_bounce_dma: Option<DmaBuffer>,
    offline: bool,
}

/// Published AHCI / SATA block device (e.g., `/dev/sda`).
pub struct AhciBlockDevice {
    name: &'static str,
    bdf: PciBdf,
    abar_virt: u64,
    port: usize,
    geometry: BlockGeometry,
    flush_ext_supported: bool,
    iommu_attached: bool,
    published: AtomicBool,
    state: Mutex<AhciPortState>,
}

// SAFETY: All hardware port and DMA buffer mutations are serialized by `self.state`.
unsafe impl Send for AhciBlockDevice {}
unsafe impl Sync for AhciBlockDevice {}

impl AhciBlockDevice {
    /// Fail-closed hardware quiescence and DMA buffer teardown/quarantine.
    ///
    /// Called on unrecovered I/O error (timeout / TFES), `rollback_unpublished`,
    /// and `Drop`. Marks the device permanently offline, attempts to stop the
    /// port and disable PCI MSE/BME, and quarantines (`core::mem::forget`) all
    /// DMA buffers if quiescence cannot be proven.
    fn quiesce_or_quarantine_locked(&self, state: &mut AhciPortState) -> bool {
        if state.offline
            && state.clb_dma.is_none()
            && state.fb_dma.is_none()
            && state.ctba_dma.is_none()
            && state.io_bounce_dma.is_none()
        {
            return true;
        }
        state.offline = true;
        reg_write32(self.abar_virt, port_reg(self.port, PORT_REG_IE), 0);
        let port_stopped = stop_ahci_port(self.abar_virt, self.port);
        let pci_stopped = pcie::disable_memory_and_bus_master(self.bdf);
        fence(Ordering::SeqCst);
        let quiescent = port_stopped && pci_stopped;
        if quiescent {
            if let Some(ref bounce) = state.io_bounce_dma {
                unsafe {
                    core::ptr::write_bytes(bounce.virt_ptr(), 0, bounce.size());
                }
            }
            state.io_bounce_dma.take();
            state.ctba_dma.take();
            state.fb_dma.take();
            state.clb_dma.take();
            if self.iommu_attached {
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
        } else {
            // Leak DMA buffers to preserve quarantine if quiescence could not be proven.
            if let Some(b) = state.io_bounce_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = state.ctba_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = state.fb_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = state.clb_dma.take() {
                core::mem::forget(b);
            }
        }
        quiescent
    }

    fn check_range(&self, sector: u64, byte_len: usize) -> Result<u64, BlockError> {
        if byte_len == 0 {
            return Ok(0);
        }
        if byte_len % (AHCI_SECTOR_SIZE as usize) != 0 {
            return Err(BlockError::Invalid);
        }
        let sectors = (byte_len / (AHCI_SECTOR_SIZE as usize)) as u64;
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
                (total_sectors - done_sectors).min(AHCI_MAX_SECTORS_PER_CMD as u64) as u16;
            let chunk_bytes = (chunk_sectors as usize) * (AHCI_SECTOR_SIZE as usize);
            let fis = FisRegH2D::build(
                ATA_CMD_READ_DMA_EXT,
                sector + done_sectors,
                chunk_sectors,
                true,
            );
            let cmd_res = {
                let clb = state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
                let ctba = state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                // Scrub bounce window prior to DMA read.
                unsafe {
                    core::ptr::write_bytes(bounce.virt_ptr(), 0, chunk_bytes);
                }
                execute_slot0_command(
                    self.abar_virt,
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
                // Fail closed: a timed-out or TFES-faulted slot 0 may still have
                // live DMA in flight; offline and quiesce/quarantine immediately.
                let _ = self.quiesce_or_quarantine_locked(&mut state);
                return Err(err);
            }
            let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
            let byte_off = (done_sectors as usize) * (AHCI_SECTOR_SIZE as usize);
            // SAFETY: `chunk_bytes <= bounce.size()` and `byte_off + chunk_bytes <= buf.len()`.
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

    fn write_internal(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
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
                (total_sectors - done_sectors).min(AHCI_MAX_SECTORS_PER_CMD as u64) as u16;
            let chunk_bytes = (chunk_sectors as usize) * (AHCI_SECTOR_SIZE as usize);
            let byte_off = (done_sectors as usize) * (AHCI_SECTOR_SIZE as usize);
            let fis = FisRegH2D::build(
                ATA_CMD_WRITE_DMA_EXT,
                sector + done_sectors,
                chunk_sectors,
                true,
            );
            let cmd_res = {
                let clb = state.clb_dma.as_ref().ok_or(BlockError::Offline)?;
                let ctba = state.ctba_dma.as_ref().ok_or(BlockError::Offline)?;
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                // SAFETY: `chunk_bytes <= bounce.size()` and `byte_off + chunk_bytes <= buf.len()`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        buf.as_ptr().add(byte_off),
                        bounce.virt_ptr(),
                        chunk_bytes,
                    );
                }
                let res = execute_slot0_command(
                    self.abar_virt,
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
                let _ = self.quiesce_or_quarantine_locked(&mut state);
                return Err(err);
            }
            done_sectors += chunk_sectors as u64;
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
            execute_slot0_command(self.abar_virt, self.port, clb, ctba, fis, None, 0, false)
        };
        if let Err(err) = cmd_res {
            let _ = self.quiesce_or_quarantine_locked(&mut state);
            return Err(err);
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
        AHCI_MAX_SECTORS_PER_CMD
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

struct AhciInitGuard {
    bdf: PciBdf,
    abar_mapping: Option<MappedMmioWindow>,
    iommu_attached: bool,
    pci_enabled: bool,
    active_port: Option<usize>,
    clb_dma: Option<DmaBuffer>,
    fb_dma: Option<DmaBuffer>,
    ctba_dma: Option<DmaBuffer>,
    io_bounce_dma: Option<DmaBuffer>,
    disarmed: bool,
}

impl Drop for AhciInitGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut quiescent = true;
        if let (Some(port), Some(ref abar)) = (self.active_port, &self.abar_mapping) {
            reg_write32(abar.virt_base(), port_reg(port, PORT_REG_IE), 0);
            if !stop_ahci_port(abar.virt_base(), port) {
                quiescent = false;
            }
        }
        if self.pci_enabled && !pcie::disable_memory_and_bus_master(self.bdf) {
            quiescent = false;
        }
        fence(Ordering::SeqCst);

        if quiescent {
            self.io_bounce_dma.take();
            self.ctba_dma.take();
            self.fb_dma.take();
            self.clb_dma.take();
            self.abar_mapping.take();
            if self.iommu_attached {
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            pcie::release_unused_ecam_bus(self.bdf.segment, self.bdf.bus);
        } else {
            // Quarantine live DMA/MMIO resources if quiescence could not be proven.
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
            if let Some(mut m) = self.abar_mapping.take() {
                m.commit();
            }
        }
    }
}

fn init_ahci_controller(
    bdf: PciBdf,
    dev_name: &'static str,
    iommu_required: bool,
) -> Result<ProbedBlockDevice, BlockError> {
    // 1. Disable MSE/BME BEFORE IOMMU attach or BAR5 sizing.
    if !pcie::disable_memory_and_bus_master(bdf) {
        return Err(BlockError::PermissionDenied);
    }

    // 2. Fail-closed IOMMU attachment.
    let iommu_attached = match iommu::attach_device(bdf.to_iommu_id()) {
        Ok(()) => true,
        Err(IommuError::NotAvailable) if !iommu_required => false,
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

    let mut guard = AhciInitGuard {
        bdf,
        abar_mapping: None,
        iommu_attached,
        pci_enabled: false,
        active_port: None,
        clb_dma: None,
        fb_dma: None,
        ctba_dma: None,
        io_bounce_dma: None,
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
    guard.abar_mapping = Some(abar_mapping);

    guard.pci_enabled = true;
    // Enable ONLY Memory Space Enable (MSE=1, BME=0) while resetting/stopping
    // all ports and programming fresh DMA addresses. Bus Master Enable is
    // deferred until right before starting the bound port so no firmware-left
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

    // 5. Find the first active SATA disk port (`DET=3, IPM=1, PxSIG=SATA_SIG_ATA`).
    let mut selected_port: Option<usize> = None;
    for port in 0..32usize {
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
        if sig == SATA_SIG_ATA {
            selected_port = Some(port);
            break;
        }
    }
    let port = selected_port.ok_or(BlockError::NotFound)?;
    guard.active_port = Some(port);

    // 6. Allocate IOMMU-backed DMA structures (4 KiB page alignment satisfies 1024B/256B/128B/2B).
    let clb_dma = alloc_dma_buffer(AHCI_PAGE_SIZE).map_err(|_| BlockError::NoMem)?;
    let fb_dma = alloc_dma_buffer(AHCI_PAGE_SIZE).map_err(|_| BlockError::NoMem)?;
    let ctba_dma = alloc_dma_buffer(AHCI_PAGE_SIZE).map_err(|_| BlockError::NoMem)?;
    let io_bounce_dma = alloc_dma_buffer(AHCI_IO_BOUNCE_BYTES).map_err(|_| BlockError::NoMem)?;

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

    guard.clb_dma = Some(clb_dma);
    guard.fb_dma = Some(fb_dma);
    guard.ctba_dma = Some(ctba_dma);
    guard.io_bounce_dma = Some(io_bounce_dma);

    // 7. Program `PxCLB`/`PxFB` while `BME == 0` and all ports are stopped.
    let clb_iova = guard.clb_dma.as_ref().unwrap().iova();
    let fb_iova = guard.fb_dma.as_ref().unwrap().iova();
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
    reg_write32(abar_virt, HBA_REG_IS, u32::MAX);
    fence(Ordering::SeqCst);

    // 8. Only NOW enable PCI Bus Master Enable, start the bound port, and run `IDENTIFY`.
    if !pcie::enable_memory_and_bus_master(bdf) {
        return Err(BlockError::Io);
    }
    start_ahci_port(abar_virt, port)?;

    let fis = FisRegH2D::build(ATA_CMD_IDENTIFY, 0, 0, false);
    execute_slot0_command(
        abar_virt,
        port,
        guard.clb_dma.as_ref().unwrap(),
        guard.ctba_dma.as_ref().unwrap(),
        fis,
        Some(guard.io_bounce_dma.as_ref().unwrap().iova()),
        512,
        false,
    )?;

    let mut identify_buf = [0u8; 512];
    unsafe {
        let bounce = guard.io_bounce_dma.as_ref().unwrap();
        core::ptr::copy_nonoverlapping(bounce.virt_ptr(), identify_buf.as_mut_ptr(), 512);
        core::ptr::write_bytes(bounce.virt_ptr(), 0, 512);
    }
    let capacity_sectors = parse_ata_identify_sectors(&identify_buf).ok_or(BlockError::Invalid)?;
    let flush_ext_supported = parse_ata_identify_flush_ext(&identify_buf);
    let geometry = BlockGeometry::from_logical(AHCI_SECTOR_SIZE, capacity_sectors)?;
    let (model_buf, model_len) = parse_ata_identify_model(&identify_buf);
    let model = core::str::from_utf8(&model_buf[..model_len]).unwrap_or("SATA");

    let device = Arc::try_new(AhciBlockDevice {
        name: dev_name,
        bdf,
        abar_virt,
        port,
        geometry,
        flush_ext_supported,
        iommu_attached,
        published: AtomicBool::new(false),
        state: Mutex::new(AhciPortState {
            clb_dma: None,
            fb_dma: None,
            ctba_dma: None,
            io_bounce_dma: None,
            offline: false,
        }),
    })
    .map_err(|_| BlockError::NoMem)?;

    {
        let mut st = device.state.lock();
        st.clb_dma = guard.clb_dma.take();
        st.fb_dma = guard.fb_dma.take();
        st.ctba_dma = guard.ctba_dma.take();
        st.io_bounce_dma = guard.io_bounce_dma.take();
    }
    // Pin ECAM bus only for a controller that actually bound a SATA disk.
    pcie::pin_ecam_bus(bdf.segment, bdf.bus);
    let abar_mapping = guard.abar_mapping.take().expect("ABAR mapping present");
    guard.disarmed = true;

    klog_always!(
        "      ✓ AHCI {:04x}:{:02x}:{:02x}.{} v{}.{} port {} -> /dev/{} model=\"{}\" sectors={} ({} MiB)",
        bdf.segment,
        bdf.bus,
        bdf.device,
        bdf.function,
        (vs >> 16) & 0xFFFF,
        (vs >> 8) & 0xFF,
        port,
        dev_name,
        model,
        capacity_sectors,
        (capacity_sectors * AHCI_SECTOR_SIZE as u64) / (1024 * 1024)
    );

    Ok(ProbedBlockDevice::new_single_mmio(
        device as Arc<dyn BlockDevice>,
        dev_name,
        abar_mapping,
    ))
}

/// Probe PCIe / PCI buses for an AHCI/SATA controller and expose its active SATA disk as `/dev/sda`.
pub fn probe_ahci_device(iommu_required: bool) -> Option<ProbedBlockDevice> {
    let mut bdfs = [PciBdf::new(0, 0, 0, 0); 8];
    let count = scan_ahci_controllers(&mut bdfs);
    for &bdf in &bdfs[..count] {
        match init_ahci_controller(bdf, "sda", iommu_required) {
            Ok(probed) => return Some(probed),
            Err(BlockError::NotFound) => {
                // Controller present (e.g. Q35 built-in ICH9 AHCI) with no attached SATA disk.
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
    None
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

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
}
