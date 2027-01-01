//! USB Mass Storage Class (Bulk-Only Transport / BOT) [`BlockDevice`] driver.
//!
//! Implements the SCSI-over-USB-BOT protocol (USB Mass Storage Bulk-Only
//! Transport 1.0 + SPC-4 / SBC-3 / MMC-5) on top of an abstract bulk endpoint
//! transport ([`UsbBulkTransport`]), reusing [`drivers::usb_xhci`] 31-byte CBW
//! and 13-byte CSW wire codecs:
//! - Probe sequence: `INQUIRY (0x12)`, `TEST UNIT READY (0x00)` with
//!   `REQUEST SENSE (0x03)` unit-attention clearing, and `READ CAPACITY (10) (0x25)`
//! - Runtime I/O: chunked `READ (10) (0x28)`, `WRITE (10) (0x2A)`, and
//!   `SYNCHRONIZE CACHE (10) (0x35)` with serialized `REQUEST SENSE`,
//!   one reset retry, and an offline latch for changed or absent media.
//! - Fail-closed CSW signature, tag, residue, and status validation with
//!   Bulk-Only Mass Storage Reset Recovery on phase/protocol errors.

use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

use drivers::usb_xhci::{decode_msc_csw, encode_msc_cbw};

use crate::{
    parse_scsi_sense, Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee,
    ScsiSenseInfo, BLOCK_DEV_MAJOR, SCSI_ASC_MEDIUM_MAY_HAVE_CHANGED, SCSI_ASC_POWER_ON_OR_RESET,
    SCSI_SENSE_UNIT_ATTENTION, SR_DEV_MAJOR,
};

/// USB Mass Storage BOT Command Block Wrapper length (bytes).
pub const USB_MSC_CBW_LEN: usize = 31;
/// USB Mass Storage BOT Command Status Wrapper length (bytes).
pub const USB_MSC_CSW_LEN: usize = 13;

/// BOT CSW `bCSWStatus` codes.
const CSW_STATUS_PASSED: u8 = 0x00;
const CSW_STATUS_FAILED: u8 = 0x01;
const CSW_STATUS_PHASE_ERROR: u8 = 0x02;

/// SCSI opcodes used by USB Mass Storage BOT.
const SCSI_TEST_UNIT_READY: u8 = 0x00;
const SCSI_REQUEST_SENSE: u8 = 0x03;
const SCSI_INQUIRY: u8 = 0x12;
const SCSI_READ_CAPACITY_10: u8 = 0x25;
const SCSI_READ_10: u8 = 0x28;
const SCSI_WRITE_10: u8 = 0x2A;
const SCSI_SYNCHRONIZE_CACHE_10: u8 = 0x35;

/// NOT READY with MEDIUM NOT PRESENT invalidates the cached geometry.
const SCSI_SENSE_NOT_READY: u8 = 0x02;
const SCSI_ASC_MEDIUM_NOT_PRESENT: u8 = 0x3A;

/// SCSI INQUIRY peripheral device types supported as block devices.
const SCSI_PDT_DIRECT_ACCESS: u8 = 0x00;
const SCSI_PDT_CDROM: u8 = 0x05;

/// Maximum single BOT data-stage transfer size (32 KiB).
const USB_MSC_MAX_XFER_BYTES: usize = 32 * 1024;

/// Outcome of a single USB Bulk-IN or Bulk-OUT transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsbBulkError {
    /// Endpoint returned a USB STALL handshake (recoverable via ClearFeature HALT).
    Stalled,
    /// Non-STALL transport error.
    Other(BlockError),
}

impl From<BlockError> for UsbBulkError {
    #[inline]
    fn from(err: BlockError) -> Self {
        Self::Other(err)
    }
}

/// Low-level USB Bulk-IN / Bulk-OUT endpoint transport for a Mass Storage
/// Bulk-Only Transport interface.
pub trait UsbBulkTransport: Send + Sync {
    /// Transmit `data` over the Bulk-OUT endpoint, returning bytes transferred.
    fn bulk_out(&self, data: &[u8]) -> Result<usize, UsbBulkError>;
    /// Receive into `buf` from the Bulk-IN endpoint, returning bytes transferred.
    fn bulk_in(&self, buf: &mut [u8]) -> Result<usize, UsbBulkError>;
    /// Clear a USB STALL (endpoint HALT) condition on Bulk-IN (`dir_in == true`)
    /// or Bulk-OUT (`dir_in == false`) per USB BOT §6.7.2.
    fn clear_endpoint_halt(&self, dir_in: bool) -> Result<(), BlockError>;
    /// Execute USB BOT Bulk-Only Mass Storage Reset Recovery (BOMSR + ClearFeature HALT).
    fn reset_recovery(&self) -> Result<(), BlockError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BotDirection {
    None,
    In,
    Out,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BotError {
    CommandFailed,
    Block(BlockError),
}

struct UsbMscState<T: UsbBulkTransport> {
    transport: T,
    next_tag: u32,
    needs_recovery: bool,
    // The boot-time geometry and cached extents cannot follow a medium swap.
    offline: bool,
}

impl<T: UsbBulkTransport> UsbMscState<T> {
    fn next_cbw_tag(&mut self) -> u32 {
        let tag = self.next_tag;
        self.next_tag = self.next_tag.wrapping_add(1);
        if self.next_tag == 0 {
            self.next_tag = 1;
        }
        tag
    }

    /// Attempt Bulk-Only Mass Storage Reset Recovery; if recovery fails, latch
    /// `needs_recovery` so subsequent commands cannot issue CBWs against an
    /// indeterminate transport state until recovery succeeds.
    fn trigger_reset_recovery(&mut self) {
        self.needs_recovery = self.transport.reset_recovery().is_err();
    }

    fn request_sense(&mut self, lun: u8) -> Result<Option<ScsiSenseInfo>, BotError> {
        let mut sense = [0u8; 18];
        let cdb = [SCSI_REQUEST_SENSE, 0, 0, 0, sense.len() as u8, 0];
        let n = self.execute_bot(lun, &cdb, BotDirection::In, Some(&mut sense), None, false)?;
        Ok(parse_scsi_sense(&sense[..n]))
    }

    /// Keep CHECK CONDITION, REQUEST SENSE and any retry under the same
    /// state lock. Another CBW could otherwise consume the pending sense.
    fn execute_runtime(
        &mut self,
        lun: u8,
        cdb: &[u8],
        dir: BotDirection,
        mut data: Option<&mut [u8]>,
        data_out: Option<&[u8]>,
    ) -> Result<(), BlockError> {
        let mut retried = false;
        loop {
            match self.execute_bot(lun, cdb, dir, data.as_deref_mut(), data_out, true) {
                Ok(_) => return Ok(()),
                Err(BotError::Block(err)) => return Err(err),
                Err(BotError::CommandFailed) => {}
            }
            let sense = match self.request_sense(lun) {
                Ok(Some(info)) => info,
                Ok(None) | Err(BotError::CommandFailed) => return Err(BlockError::Io),
                Err(BotError::Block(err)) => return Err(err),
            };
            match (sense.key, sense.asc) {
                (SCSI_SENSE_UNIT_ATTENTION, Some(SCSI_ASC_POWER_ON_OR_RESET)) if !retried => {
                    retried = true;
                }
                (SCSI_SENSE_UNIT_ATTENTION, Some(SCSI_ASC_MEDIUM_MAY_HAVE_CHANGED))
                | (SCSI_SENSE_NOT_READY, Some(SCSI_ASC_MEDIUM_NOT_PRESENT)) => {
                    self.offline = true;
                    return Err(BlockError::Offline);
                }
                _ => return Err(BlockError::Io),
            }
        }
    }

    /// Execute one complete BOT CBW -> optional Data -> CSW transaction.
    fn execute_bot(
        &mut self,
        lun: u8,
        cdb: &[u8],
        dir: BotDirection,
        data: Option<&mut [u8]>,
        data_out: Option<&[u8]>,
        require_exact_data: bool,
    ) -> Result<usize, BotError> {
        if self.needs_recovery {
            if self.transport.reset_recovery().is_err() {
                return Err(BotError::Block(BlockError::Offline));
            }
            self.needs_recovery = false;
        }
        let transfer_len = match dir {
            BotDirection::None => 0usize,
            BotDirection::In => data.as_ref().map(|b| b.len()).unwrap_or(0),
            BotDirection::Out => data_out.map(|b| b.len()).unwrap_or(0),
        };
        let transfer_len_u32 =
            u32::try_from(transfer_len).map_err(|_| BotError::Block(BlockError::Invalid))?;
        let tag = self.next_cbw_tag();
        let cbw = encode_msc_cbw(tag, transfer_len_u32, dir == BotDirection::In, lun, cdb)
            .ok_or(BotError::Block(BlockError::Invalid))?;

        match self.transport.bulk_out(&cbw) {
            Ok(n) if n == USB_MSC_CBW_LEN => {}
            _ => {
                self.trigger_reset_recovery();
                return Err(BotError::Block(BlockError::Io));
            }
        }

        let mut transferred = 0usize;
        match dir {
            BotDirection::None => {}
            BotDirection::In => {
                if let Some(buf) = data {
                    if !buf.is_empty() {
                        match self.transport.bulk_in(buf) {
                            Ok(n) if n <= buf.len() => {
                                transferred = n;
                            }
                            Err(UsbBulkError::Stalled) => {
                                // USB BOT §6.7.2: clear Bulk-IN halt and proceed to read CSW.
                                if self.transport.clear_endpoint_halt(true).is_err() {
                                    self.trigger_reset_recovery();
                                    return Err(BotError::Block(BlockError::Io));
                                }
                            }
                            _ => {
                                self.trigger_reset_recovery();
                                return Err(BotError::Block(BlockError::Io));
                            }
                        }
                    }
                }
            }
            BotDirection::Out => {
                if let Some(src) = data_out {
                    while transferred < src.len() {
                        let remaining = &src[transferred..];
                        match self.transport.bulk_out(remaining) {
                            Ok(n) if n != 0 && n <= remaining.len() => {
                                transferred += n;
                            }
                            Err(UsbBulkError::Stalled) => {
                                // USB BOT §6.7.3: clear Bulk-OUT halt and proceed to read CSW.
                                if self.transport.clear_endpoint_halt(false).is_err() {
                                    self.trigger_reset_recovery();
                                    return Err(BotError::Block(BlockError::Io));
                                }
                                break;
                            }
                            _ => {
                                self.trigger_reset_recovery();
                                return Err(BotError::Block(BlockError::Io));
                            }
                        }
                    }
                }
            }
        }

        // USB BOT §6.7.2: if the first CSW read returns STALL, clear Bulk-IN
        // HALT and retry reading the CSW once before performing Reset Recovery.
        let mut csw_raw = [0u8; USB_MSC_CSW_LEN];
        match self.transport.bulk_in(&mut csw_raw) {
            Ok(n) if n == USB_MSC_CSW_LEN => {}
            Err(UsbBulkError::Stalled) => {
                if self.transport.clear_endpoint_halt(true).is_err() {
                    self.trigger_reset_recovery();
                    return Err(BotError::Block(BlockError::Io));
                }
                match self.transport.bulk_in(&mut csw_raw) {
                    Ok(n) if n == USB_MSC_CSW_LEN => {}
                    _ => {
                        self.trigger_reset_recovery();
                        return Err(BotError::Block(BlockError::Io));
                    }
                }
            }
            _ => {
                self.trigger_reset_recovery();
                return Err(BotError::Block(BlockError::Io));
            }
        }

        let Some(csw) = decode_msc_csw(&csw_raw) else {
            self.trigger_reset_recovery();
            return Err(BotError::Block(BlockError::Io));
        };
        if csw.tag != tag {
            self.trigger_reset_recovery();
            return Err(BotError::Block(BlockError::Io));
        }

        let residue = csw.data_residue as usize;
        match csw.status {
            CSW_STATUS_PASSED => {
                if residue > transfer_len {
                    self.trigger_reset_recovery();
                    return Err(BotError::Block(BlockError::Io));
                }
                let expected = transfer_len - residue;
                // Even a variable-length response must agree with the CSW.
                if transferred != expected || (require_exact_data && residue != 0) {
                    self.trigger_reset_recovery();
                    return Err(BotError::Block(BlockError::Io));
                }
                Ok(expected)
            }
            CSW_STATUS_FAILED => {
                // USB BOT §6.3.2 bounds data_residue by dCBWDataTransferLength
                // for both Passed and Failed commands.
                if residue > transfer_len {
                    self.trigger_reset_recovery();
                    return Err(BotError::Block(BlockError::Io));
                }
                Err(BotError::CommandFailed)
            }
            CSW_STATUS_PHASE_ERROR => {
                self.trigger_reset_recovery();
                Err(BotError::Block(BlockError::Io))
            }
            _ => {
                self.trigger_reset_recovery();
                Err(BotError::Block(BlockError::Io))
            }
        }
    }
}

/// Build a 10-byte SCSI `READ (10)` (0x28) CDB.
#[inline]
pub const fn build_scsi_read10(lba: u32, block_count: u16) -> [u8; 10] {
    let l = lba.to_be_bytes();
    let n = block_count.to_be_bytes();
    [SCSI_READ_10, 0, l[0], l[1], l[2], l[3], 0, n[0], n[1], 0]
}

/// Build a 10-byte SCSI `WRITE (10)` (0x2A) CDB.
#[inline]
pub const fn build_scsi_write10(lba: u32, block_count: u16) -> [u8; 10] {
    let l = lba.to_be_bytes();
    let n = block_count.to_be_bytes();
    [SCSI_WRITE_10, 0, l[0], l[1], l[2], l[3], 0, n[0], n[1], 0]
}

/// Build a 10-byte SCSI `SYNCHRONIZE CACHE (10)` (0x35) CDB.
#[inline]
pub const fn build_scsi_sync_cache10() -> [u8; 10] {
    [SCSI_SYNCHRONIZE_CACHE_10, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Parse an 8-byte SCSI `READ CAPACITY (10)` response for USB storage media.
///
/// Accepts standard power-of-two logical sector sizes (`512`, `1024`, `2048`,
/// `4096`) and rejects `last_lba == u32::MAX` overflow sentinels.
pub fn parse_usb_read_capacity10(raw: &[u8]) -> Option<(u64, u32)> {
    if raw.len() < 8 {
        return None;
    }
    let last_lba = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let block_len = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if last_lba == u32::MAX {
        return None;
    }
    if !matches!(block_len, 512 | 1024 | 2048 | 4096) {
        return None;
    }
    Some((u64::from(last_lba) + 1, block_len))
}

/// USB Mass Storage Bulk-Only Transport [`BlockDevice`].
pub struct UsbMscBlockDevice<T: UsbBulkTransport> {
    name: &'static str,
    lun: u8,
    dev_major: u32,
    dev_minor_override: Option<u32>,
    geometry: BlockGeometry,
    max_sectors_per_cmd: u32,
    read_only: bool,
    published: AtomicBool,
    state: Mutex<UsbMscState<T>>,
}

impl<T: UsbBulkTransport> UsbMscBlockDevice<T> {
    /// Probe a USB Mass Storage BOT logical unit via `INQUIRY`, `TEST UNIT READY`
    /// (+ `REQUEST SENSE` retry), and `READ CAPACITY (10)`.
    pub fn probe(
        transport: T,
        name: &'static str,
        lun: u8,
        force_read_only: bool,
    ) -> Result<Self, BlockError> {
        if lun > 15 {
            return Err(BlockError::Invalid);
        }
        let mut st = UsbMscState {
            transport,
            next_tag: 1,
            needs_recovery: false,
            offline: false,
        };

        // 1. SCSI INQUIRY (36 bytes) to verify supported peripheral device type.
        let mut inq = [0u8; 36];
        let inq_cdb = [SCSI_INQUIRY, 0, 0, 0, 36, 0];
        let inq_len = st
            .execute_bot(lun, &inq_cdb, BotDirection::In, Some(&mut inq), None, false)
            .map_err(|e| match e {
                BotError::CommandFailed => BlockError::Io,
                BotError::Block(b) => b,
            })?;
        if inq_len < 8 {
            return Err(BlockError::Invalid);
        }
        // Reject disconnected/unsupported LUNs via SCSI Peripheral Qualifier (bits 7:5).
        let pq = (inq[0] >> 5) & 0x07;
        if pq != 0 {
            return Err(BlockError::NotFound);
        }
        let pdt = inq[0] & 0x1F;
        let (dev_major, read_only) = match pdt {
            SCSI_PDT_DIRECT_ACCESS => (BLOCK_DEV_MAJOR, force_read_only),
            SCSI_PDT_CDROM => (SR_DEV_MAJOR, true),
            _ => return Err(BlockError::NotSupported),
        };

        // 2. TEST UNIT READY with REQUEST SENSE retries to clear UNIT ATTENTION.
        let tur_cdb = [SCSI_TEST_UNIT_READY, 0, 0, 0, 0, 0];
        let mut ready = false;
        for _ in 0..4 {
            match st.execute_bot(lun, &tur_cdb, BotDirection::None, None, None, true) {
                Ok(_) => {
                    ready = true;
                    break;
                }
                Err(BotError::CommandFailed) => {
                    if let Err(BotError::Block(err)) = st.request_sense(lun) {
                        return Err(err);
                    }
                }
                Err(BotError::Block(err)) => return Err(err),
            }
        }
        if !ready {
            return Err(BlockError::NotFound);
        }

        // 3. READ CAPACITY (10) (8 bytes).
        let mut cap = [0u8; 8];
        let cap_cdb = [SCSI_READ_CAPACITY_10, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        st.execute_bot(lun, &cap_cdb, BotDirection::In, Some(&mut cap), None, true)
            .map_err(|e| match e {
                BotError::CommandFailed => BlockError::Io,
                BotError::Block(b) => b,
            })?;

        let (capacity_sectors, sector_size) =
            parse_usb_read_capacity10(&cap).ok_or(BlockError::Invalid)?;
        let geometry = BlockGeometry::from_logical(sector_size, capacity_sectors)?;
        let max_sectors_per_cmd = ((USB_MSC_MAX_XFER_BYTES / (sector_size as usize)).max(1)) as u32;

        let dev_minor_override = if dev_major == SR_DEV_MAJOR {
            name.strip_prefix("sr").and_then(|s| s.parse::<u32>().ok())
        } else {
            None
        };

        Ok(Self {
            name,
            lun,
            dev_major,
            dev_minor_override,
            geometry,
            max_sectors_per_cmd,
            read_only,
            published: AtomicBool::new(false),
            state: Mutex::new(st),
        })
    }

    fn lock_online(&self) -> Result<spin::MutexGuard<'_, UsbMscState<T>>, BlockError> {
        let st = self.state.lock();
        if st.offline {
            return Err(BlockError::Offline);
        }
        Ok(st)
    }

    fn check_range(&self, sector: u64, byte_len: usize) -> Result<u64, BlockError> {
        if byte_len == 0 {
            return Ok(0);
        }
        let ss = self.geometry.sector_size() as usize;
        if byte_len % ss != 0 {
            return Err(BlockError::Invalid);
        }
        let sectors = (byte_len / ss) as u64;
        let end = sector.checked_add(sectors).ok_or(BlockError::Invalid)?;
        if end > self.geometry.capacity_sectors() {
            return Err(BlockError::Invalid);
        }
        Ok(sectors)
    }
}

impl<T: UsbBulkTransport + 'static> BlockDevice for UsbMscBlockDevice<T> {
    fn name(&self) -> &str {
        self.name
    }

    fn dev_major(&self) -> u32 {
        self.dev_major
    }

    fn dev_minor_override(&self) -> Option<u32> {
        self.dev_minor_override
    }

    fn sector_size(&self) -> u32 {
        self.geometry.sector_size()
    }

    fn max_sectors_per_bio(&self) -> u32 {
        self.max_sectors_per_cmd
    }

    fn capacity_sectors(&self) -> u64 {
        self.geometry.capacity_sectors()
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        Ok(self.geometry)
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn durability(&self) -> DurabilityGuarantee {
        if self.read_only {
            DurabilityGuarantee::WriteThrough
        } else {
            DurabilityGuarantee::FlushBarrier
        }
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
                if self.read_only {
                    Err(BlockError::ReadOnly)
                } else {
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
                                cur_sector = match cur_sector.checked_add((n as u64) / sector_size)
                                {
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
            }
            BioOp::Flush => self.flush().map(|()| 0),
            BioOp::Discard => Err(BlockError::NotSupported),
        };
        bio.complete(result);
        Ok(())
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let mut st = self.lock_online()?;
        let total_sectors = self.check_range(sector, buf.len())?;
        if total_sectors == 0 {
            return Ok(0);
        }
        let ss = self.geometry.sector_size() as usize;
        let mut done_sectors = 0u64;
        while done_sectors < total_sectors {
            let chunk_sectors =
                (total_sectors - done_sectors).min(self.max_sectors_per_cmd as u64) as u16;
            let lba32 = u32::try_from(sector + done_sectors).map_err(|_| BlockError::Invalid)?;
            let byte_off = (done_sectors as usize) * ss;
            let byte_len = (chunk_sectors as usize) * ss;
            let cdb = build_scsi_read10(lba32, chunk_sectors);
            st.execute_runtime(
                self.lun,
                &cdb,
                BotDirection::In,
                Some(&mut buf[byte_off..byte_off + byte_len]),
                None,
            )?;
            done_sectors += chunk_sectors as u64;
        }
        Ok(buf.len())
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let mut st = self.lock_online()?;
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_sectors = self.check_range(sector, buf.len())?;
        if total_sectors == 0 {
            return Ok(0);
        }
        let ss = self.geometry.sector_size() as usize;
        let mut done_sectors = 0u64;
        while done_sectors < total_sectors {
            let chunk_sectors =
                (total_sectors - done_sectors).min(self.max_sectors_per_cmd as u64) as u16;
            let lba32 = u32::try_from(sector + done_sectors).map_err(|_| BlockError::Invalid)?;
            let byte_off = (done_sectors as usize) * ss;
            let byte_len = (chunk_sectors as usize) * ss;
            let cdb = build_scsi_write10(lba32, chunk_sectors);
            st.execute_runtime(
                self.lun,
                &cdb,
                BotDirection::Out,
                None,
                Some(&buf[byte_off..byte_off + byte_len]),
            )?;
            done_sectors += chunk_sectors as u64;
        }
        Ok(buf.len())
    }

    fn flush(&self) -> Result<(), BlockError> {
        let mut st = self.lock_online()?;
        if self.read_only {
            return Ok(());
        }
        let cdb = build_scsi_sync_cache10();
        st.execute_runtime(self.lun, &cdb, BotDirection::None, None, None)
    }

    fn commit_published(&self) {
        self.published.store(true, Ordering::Release);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use drivers::usb_xhci::{USB_MSC_CBW_SIGNATURE, USB_MSC_CSW_SIGNATURE};

    #[derive(Clone, Copy)]
    enum FaultMode {
        None,
        CorruptCswSig,
        WrongCswTag,
        NonZeroResidue,
        PhaseError,
    }

    struct MockBotState {
        pdt: u8,
        sector_size: u32,
        storage: Vec<u8>,
        unit_attention: bool,
        sync_count: usize,
        reset_count: usize,
        clear_halt_count: usize,
        stall_next_csw: bool,
        fail_reset: bool,
        cbw_count: usize,
        fault: FaultMode,
        // Byte offset, remaining length and CBW tag for the data-out phase.
        pending_write: Option<(usize, usize, u32)>,
        max_out: usize,
        out_error: Option<UsbBulkError>,
        out_calls: usize,
        sense_queue: Vec<(u8, u8)>,
        sense_count: usize,
        descriptor_sense: bool,
        in_queue: Vec<Vec<u8>>,
    }

    struct MockUsbBotTransport {
        inner: Arc<Mutex<MockBotState>>,
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test mock transport)
    fn make_csw(sig: u32, tag: u32, residue: u32, status: u8) -> Vec<u8> {
        let mut csw = vec![0u8; USB_MSC_CSW_LEN];
        csw[0..4].copy_from_slice(&sig.to_le_bytes());
        csw[4..8].copy_from_slice(&tag.to_le_bytes());
        csw[8..12].copy_from_slice(&residue.to_le_bytes());
        csw[12] = status;
        csw
    }

    impl MockUsbBotTransport {
        // lint-fallible-fn: INFALLIBLE-OK(hosted unit test mock transport)
        fn new(pdt: u8, sector_size: u32, sectors: usize, unit_attention: bool) -> Self {
            Self {
                inner: Arc::new(Mutex::new(MockBotState {
                    pdt,
                    sector_size,
                    storage: vec![0u8; sectors * sector_size as usize],
                    unit_attention,
                    sync_count: 0,
                    reset_count: 0,
                    clear_halt_count: 0,
                    stall_next_csw: false,
                    fail_reset: false,
                    cbw_count: 0,
                    fault: FaultMode::None,
                    pending_write: None,
                    max_out: usize::MAX,
                    out_error: None,
                    out_calls: 0,
                    sense_queue: Vec::new(),
                    sense_count: 0,
                    descriptor_sense: false,
                    in_queue: Vec::new(),
                })),
            }
        }
    }

    impl UsbBulkTransport for MockUsbBotTransport {
        // lint-fallible-fn: INFALLIBLE-OK(hosted unit test mock transport)
        fn bulk_out(&self, data: &[u8]) -> Result<usize, UsbBulkError> {
            let mut st = self.inner.lock();
            if let Some((off, len, tag)) = st.pending_write.take() {
                st.out_calls += 1;
                if let Some(err) = st.out_error.take() {
                    return Err(err);
                }
                assert_eq!(data.len(), len);
                let n = len.min(st.max_out);
                let failed = !st.sense_queue.is_empty() || off + len > st.storage.len();
                if !failed {
                    st.storage[off..off + n].copy_from_slice(&data[..n]);
                }
                if n < len {
                    st.pending_write = Some((off + n, len - n, tag));
                } else {
                    let status = if failed {
                        CSW_STATUS_FAILED
                    } else {
                        CSW_STATUS_PASSED
                    };
                    st.in_queue
                        .push(make_csw(USB_MSC_CSW_SIGNATURE, tag, 0, status));
                }
                return Ok(n);
            }

            assert_eq!(data.len(), USB_MSC_CBW_LEN);
            st.cbw_count += 1;
            assert_eq!(
                u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                USB_MSC_CBW_SIGNATURE
            );
            let tag = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            let cdb_len = data[14] as usize;
            let cdb = &data[15..15 + cdb_len];

            let push_csw = |st: &mut MockBotState, residue: u32, status: u8| {
                let csw = match st.fault {
                    FaultMode::None => make_csw(USB_MSC_CSW_SIGNATURE, tag, residue, status),
                    FaultMode::CorruptCswSig => make_csw(0xDEAD_BEEF, tag, residue, status),
                    FaultMode::WrongCswTag => {
                        make_csw(USB_MSC_CSW_SIGNATURE, tag ^ 0x55, residue, status)
                    }
                    FaultMode::NonZeroResidue => {
                        make_csw(USB_MSC_CSW_SIGNATURE, tag, 1, CSW_STATUS_PASSED)
                    }
                    FaultMode::PhaseError => {
                        make_csw(USB_MSC_CSW_SIGNATURE, tag, 0, CSW_STATUS_PHASE_ERROR)
                    }
                };
                st.in_queue.push(csw);
            };

            match cdb[0] {
                SCSI_INQUIRY => {
                    let mut resp = vec![b' '; 36];
                    resp[0] = st.pdt;
                    resp[8..13].copy_from_slice(b"NILIX");
                    resp[16..24].copy_from_slice(b"USB-DISK");
                    st.in_queue.push(resp);
                    push_csw(&mut st, 0, CSW_STATUS_PASSED);
                }
                SCSI_TEST_UNIT_READY => {
                    if st.unit_attention {
                        push_csw(&mut st, 0, CSW_STATUS_FAILED);
                    } else {
                        push_csw(&mut st, 0, CSW_STATUS_PASSED);
                    }
                }
                SCSI_REQUEST_SENSE => {
                    st.sense_count += 1;
                    let (key, asc) = st.sense_queue.pop().unwrap_or((0x06, 0x29));
                    st.unit_attention = false;
                    let sense = if st.descriptor_sense {
                        vec![0x72, key, asc, 0, 0, 0, 0, 0]
                    } else {
                        let mut sense = vec![0u8; 18];
                        sense[0] = 0x70;
                        sense[2] = key;
                        sense[7] = 10;
                        sense[12] = asc;
                        sense
                    };
                    let residue = 18 - sense.len() as u32;
                    st.in_queue.push(sense);
                    push_csw(&mut st, residue, CSW_STATUS_PASSED);
                }
                SCSI_READ_CAPACITY_10 => {
                    let total_sectors = (st.storage.len() / st.sector_size as usize) as u32;
                    let mut cap = vec![0u8; 8];
                    cap[0..4].copy_from_slice(&(total_sectors - 1).to_be_bytes());
                    cap[4..8].copy_from_slice(&st.sector_size.to_be_bytes());
                    st.in_queue.push(cap);
                    push_csw(&mut st, 0, CSW_STATUS_PASSED);
                }
                SCSI_READ_10 => {
                    let lba = u32::from_be_bytes([cdb[2], cdb[3], cdb[4], cdb[5]]) as usize;
                    let cnt = u16::from_be_bytes([cdb[7], cdb[8]]) as usize;
                    let off = lba * (st.sector_size as usize);
                    let len = cnt * (st.sector_size as usize);
                    if st.sense_queue.is_empty() {
                        let payload = st.storage[off..off + len].to_vec();
                        st.in_queue.push(payload);
                        push_csw(&mut st, 0, CSW_STATUS_PASSED);
                    } else {
                        st.in_queue.push(Vec::new());
                        push_csw(&mut st, len as u32, CSW_STATUS_FAILED);
                    }
                }
                SCSI_WRITE_10 => {
                    let lba = u32::from_be_bytes([cdb[2], cdb[3], cdb[4], cdb[5]]);
                    let cnt = u16::from_be_bytes([cdb[7], cdb[8]]);
                    let ss = st.sector_size as usize;
                    st.pending_write = Some((lba as usize * ss, cnt as usize * ss, tag));
                }
                SCSI_SYNCHRONIZE_CACHE_10 => {
                    st.sync_count += 1;
                    let status = if st.sense_queue.is_empty() {
                        CSW_STATUS_PASSED
                    } else {
                        CSW_STATUS_FAILED
                    };
                    push_csw(&mut st, 0, status);
                }
                _ => {
                    push_csw(&mut st, 0, CSW_STATUS_FAILED);
                }
            }
            Ok(data.len())
        }

        fn bulk_in(&self, buf: &mut [u8]) -> Result<usize, UsbBulkError> {
            let mut st = self.inner.lock();
            if st.stall_next_csw && buf.len() == USB_MSC_CSW_LEN {
                st.stall_next_csw = false;
                return Err(UsbBulkError::Stalled);
            }
            if st.in_queue.is_empty() {
                return Err(UsbBulkError::Other(BlockError::Io));
            }
            let pkt = st.in_queue.remove(0);
            let n = pkt.len().min(buf.len());
            buf[..n].copy_from_slice(&pkt[..n]);
            Ok(n)
        }

        fn clear_endpoint_halt(&self, _dir_in: bool) -> Result<(), BlockError> {
            let mut st = self.inner.lock();
            st.clear_halt_count += 1;
            Ok(())
        }

        fn reset_recovery(&self) -> Result<(), BlockError> {
            let mut st = self.inner.lock();
            st.reset_count += 1;
            if st.fail_reset {
                return Err(BlockError::Io);
            }
            st.in_queue.clear();
            st.pending_write = None;
            Ok(())
        }
    }

    #[test]
    fn usb_msc_short_out_continues_at_the_unsent_suffix_and_rejects_no_progress() {
        let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 4, false);
        let state = transport.inner.clone();
        let dev = UsbMscBlockDevice::probe(transport, "sdx", 0, false).unwrap();
        let data = core::array::from_fn::<_, 512, _>(|i| i as u8);
        state.lock().max_out = 127;
        assert_eq!(dev.write_sync(1, &data), Ok(512));
        {
            let st = state.lock();
            assert_eq!(st.out_calls, 5);
            assert_eq!(st.reset_count, 0);
            assert_eq!(&st.storage[512..1024], &data);
        }
        state.lock().max_out = 0;
        assert_eq!(dev.write_sync(1, &data), Err(BlockError::Io));
        assert_eq!(state.lock().reset_count, 1);
        state.lock().out_error = Some(UsbBulkError::Stalled);
        // No CSW follows the stall in this fixture. Clear the halt then reset.
        assert_eq!(dev.write_sync(1, &data), Err(BlockError::Io));
        assert_eq!(state.lock().clear_halt_count, 1);
        assert_eq!(state.lock().reset_count, 2);
        state.lock().out_error = Some(UsbBulkError::Other(BlockError::Io));
        assert_eq!(dev.write_sync(1, &data), Err(BlockError::Io));
        assert_eq!(state.lock().reset_count, 3);
    }

    #[test]
    fn usb_msc_case7_rejects_babble_on_variable_length_inquiry() {
        let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 4, false);
        let state = transport.inner.clone();
        // INQUIRY allows short data, but the CSW claims 35 of the 36 received bytes.
        state.lock().fault = FaultMode::NonZeroResidue;
        assert!(matches!(
            UsbMscBlockDevice::probe(transport, "sdx", 0, false),
            Err(BlockError::Io)
        ));
        assert_eq!(state.lock().reset_count, 1);
        assert_eq!(state.lock().cbw_count, 1);
    }

    #[test]
    fn usb_msc_runtime_reset_attention_retries_each_command_only_once() {
        let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 4, false);
        let state = transport.inner.clone();
        let dev = UsbMscBlockDevice::probe(transport, "sdx", 0, false).unwrap();
        let data = [0x5a; 512];
        let mut read = [0; 512];
        state.lock().sense_queue.push((0x06, 0x29));
        assert_eq!(dev.write_sync(1, &data), Ok(512));
        state.lock().descriptor_sense = true;
        state.lock().sense_queue.push((0x06, 0x29));
        assert_eq!(dev.read_sync(1, &mut read), Ok(512));
        assert_eq!(read, data);
        state.lock().sense_queue.push((0x06, 0x29));
        assert_eq!(dev.flush(), Ok(()));
        assert_eq!(state.lock().sync_count, 2);
        assert_eq!(state.lock().sense_count, 3);
        state.lock().sense_queue = vec![(0x06, 0x29); 2];
        assert_eq!(dev.flush(), Err(BlockError::Io));
        assert_eq!(state.lock().sync_count, 4);
        assert_eq!(state.lock().sense_count, 5);
        state.lock().sense_queue.push((0x03, 0x11));
        assert_eq!(dev.read_sync(0, &mut read), Err(BlockError::Io));
        assert_eq!(dev.flush(), Ok(()));
        assert_eq!(state.lock().reset_count, 0);
    }

    #[test]
    fn usb_msc_runtime_changed_or_absent_medium_latches_offline() {
        for (key, asc) in [(0x06, 0x28), (0x02, 0x3a)] {
            for op in [BioOp::Read, BioOp::Write, BioOp::Flush] {
                let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 4, false);
                let state = transport.inner.clone();
                let dev = UsbMscBlockDevice::probe(transport, "sdx", 0, false).unwrap();
                state.lock().descriptor_sense = key == 2;
                state.lock().sense_queue.push((key, asc));
                let mut sec = [0x11; 512];
                let err = match op {
                    BioOp::Read => dev.read_sync(0, &mut sec).map(|_| ()),
                    BioOp::Write => dev.write_sync(0, &sec).map(|_| ()),
                    BioOp::Flush => dev.flush(),
                    BioOp::Discard => unreachable!(),
                };
                assert_eq!(err, Err(BlockError::Offline));
                let cbws = state.lock().cbw_count;
                assert_eq!(state.lock().sense_count, 1);
                assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Offline));
                assert_eq!(dev.write_sync(0, &sec), Err(BlockError::Offline));
                assert_eq!(dev.flush(), Err(BlockError::Offline));
                assert_eq!(state.lock().cbw_count, cbws);
                assert_eq!(state.lock().reset_count, 0);
                assert!(state.lock().storage.iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn usb_msc_bot_probe_read_write_flush_and_readonly() {
        // 1. Read-write 512B USB flash disk with initial UNIT ATTENTION.
        let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 160, true);
        let state_ref = Arc::clone(&transport.inner);
        let dev = UsbMscBlockDevice::probe(transport, "sdb", 0, false).expect("probe usb disk");
        assert_eq!(dev.name(), "sdb");
        assert_eq!(dev.dev_major(), BLOCK_DEV_MAJOR);
        assert_eq!(dev.sector_size(), 512);
        assert_eq!(dev.capacity_sectors(), 160);
        assert!(!dev.is_read_only());
        assert_eq!(dev.durability(), DurabilityGuarantee::FlushBarrier);

        // Multi-chunk write/read spanning > 32 KiB (70 sectors = 35,840 B).
        let mut payload = vec![0u8; 70 * 512];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        assert_eq!(
            dev.write_sync(10, &payload).expect("write 70 sectors"),
            70 * 512
        );
        dev.flush().expect("sync cache");
        assert_eq!(state_ref.lock().sync_count, 1);

        let mut readback = vec![0u8; 70 * 512];
        assert_eq!(
            dev.read_sync(10, &mut readback).expect("read 70 sectors"),
            70 * 512
        );
        assert_eq!(readback, payload);

        // 2. Optical USB CD-ROM (PDT = 0x05, 2048B sectors) forced read-only + SR_DEV_MAJOR.
        let cd_transport = MockUsbBotTransport::new(SCSI_PDT_CDROM, 2048, 32, false);
        cd_transport.inner.lock().storage[2048..2053].copy_from_slice(b"CD001");
        let cd = UsbMscBlockDevice::probe(cd_transport, "sr1", 0, false).expect("probe usb cdrom");
        assert_eq!(cd.dev_major(), SR_DEV_MAJOR);
        assert_eq!(cd.dev_minor_override(), Some(1));
        assert!(cd.is_read_only());
        assert_eq!(cd.sector_size(), 2048);
        assert_eq!(cd.write_sync(0, &[0u8; 2048]), Err(BlockError::ReadOnly));
        let mut sec = [0u8; 2048];
        assert_eq!(cd.read_sync(1, &mut sec).expect("read cd sector"), 2048);
        assert_eq!(&sec[..5], b"CD001");
    }

    #[test]
    fn usb_msc_bot_rejects_bad_csw_tag_residue_and_recovers_phase_error() {
        let transport = MockUsbBotTransport::new(SCSI_PDT_DIRECT_ACCESS, 512, 32, false);
        let state_ref = Arc::clone(&transport.inner);
        let dev = UsbMscBlockDevice::probe(transport, "sdc", 0, false).expect("probe");

        // Out-of-bounds and unaligned reads rejected before touching transport.
        let mut sec = [0u8; 512];
        assert_eq!(dev.read_sync(32, &mut sec), Err(BlockError::Invalid));
        assert_eq!(dev.read_sync(0, &mut sec[..256]), Err(BlockError::Invalid));

        // Corrupt CSW signature triggers reset_recovery.
        state_ref.lock().fault = FaultMode::CorruptCswSig;
        assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Io));
        assert_eq!(state_ref.lock().reset_count, 1);

        // Tag mismatch triggers reset_recovery.
        state_ref.lock().fault = FaultMode::WrongCswTag;
        assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Io));
        assert_eq!(state_ref.lock().reset_count, 2);

        // Nonzero residue on READ (10) rejected fail-closed and triggers reset_recovery.
        state_ref.lock().fault = FaultMode::NonZeroResidue;
        assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Io));
        assert_eq!(state_ref.lock().reset_count, 3);

        // Phase Error (CSW status = 2) with failed reset_recovery latches
        // recovery state and blocks further CBWs until reset succeeds.
        state_ref.lock().fault = FaultMode::PhaseError;
        state_ref.lock().fail_reset = true;
        assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Io));
        assert_eq!(state_ref.lock().reset_count, 4);
        let cbws_after_phase = state_ref.lock().cbw_count;

        // Next command must NOT send a CBW while reset still fails.
        state_ref.lock().fault = FaultMode::None;
        assert_eq!(dev.read_sync(0, &mut sec), Err(BlockError::Offline));
        assert_eq!(state_ref.lock().cbw_count, cbws_after_phase);
        assert_eq!(state_ref.lock().reset_count, 5);

        // Once reset_recovery succeeds, transport resumes cleanly.
        state_ref.lock().fail_reset = false;
        assert_eq!(dev.read_sync(0, &mut sec), Ok(512));
        assert_eq!(state_ref.lock().reset_count, 6);

        // Recoverable Bulk-IN STALL on first CSW read clears halt and succeeds
        // without triggering full Reset Recovery.
        state_ref.lock().stall_next_csw = true;
        assert_eq!(dev.read_sync(0, &mut sec), Ok(512));
        assert_eq!(state_ref.lock().clear_halt_count, 1);
        assert_eq!(state_ref.lock().reset_count, 6);
    }
}
