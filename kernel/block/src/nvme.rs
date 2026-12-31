//! NVM Express (NVMe 1.4) PCIe Block Device Driver.
//!
//! Discovers PCIe NVMe controllers (class `0x01`, subclass `0x08`, prog_if `0x02`)
//! via PCIe ECAM (or legacy CF8/CFC fallback including behind PCI-to-PCI bridges),
//! enforces fail-closed IOMMU isolation, maps BAR0 MMIO registers, initializes
//! Admin and I/O submission/completion queues over IOMMU-safe DMA buffers, enables
//! PCI MSI-X / MSI interrupt delivery (with bounded polling fallback), identifies
//! controller (`MDTS`) & namespace 1 geometry, and implements [`BlockDevice`] with
//! LSM enforcement, real `READ`/`WRITE`/`FLUSH` commands, and DMA-quiescent rollback.

use alloc::sync::Arc;
use core::mem::size_of;
use core::ptr::{self, read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use iommu::IommuError;
use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::Mutex;

use crate::pcie::{
    self, MsiAllocation, PciBdf, PCI_REG_CLASS_REV, PCI_REG_HEADER_TYPE, PCI_REG_SECONDARY_BUS,
    PCI_REG_VENDOR_ID,
};
use crate::request_wait::{RequestWait, REQUEST_WAIT_TIMEOUT_NS};
use crate::{
    Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee, MappedMmioWindow,
    ProbedBlockDevice,
};

// ============================================================================
// Constants & NVMe 1.4 Register / Command Definitions
// ============================================================================

/// PCI class/subclass/prog_if for NVM Express controllers.
const PCI_CLASS_STORAGE: u8 = 0x01;
const PCI_SUBCLASS_NVM: u8 = 0x08;
const PCI_PROGIF_NVME: u8 = 0x02;

/// PCI class/subclass for PCI-to-PCI bridges (for recursive bus discovery).
const PCI_CLASS_BRIDGE: u8 = 0x06;
const PCI_SUBCLASS_PCI_BRIDGE: u8 = 0x04;

/// Minimum BAR0 MMIO size required to cover controller registers + QID 0/1 doorbells.
const NVME_MIN_BAR0_BYTES: u64 = 0x2000;

/// Maximum BAR0 MMIO size we map for controller registers + doorbells (64 KiB).
const NVME_MAX_MAPPED_BAR0_BYTES: usize = 0x10000;

/// NVMe host memory page size (4 KiB, `CC.MPS = 0`).
pub const NVME_PAGE_SIZE: usize = 4096;

/// Target Admin and I/O queue depth (clamped to controller `CAP.MQES + 1` and 1-page SQ limit).
const NVME_DESIRED_QUEUE_DEPTH: usize = 64;

/// Contiguous DMA staging buffer size per controller (64 KiB = 16 pages).
const NVME_IO_BOUNCE_BYTES: usize = 64 * 1024;

/// Device node name exposed in `/dev` for the primary NVMe namespace.
const NVME_DEVICE_NAME: &str = "nvme0n1";

// NVMe Controller BAR0 Register Offsets (NVMe 1.4 §3.1)
const NVME_REG_CAP: usize = 0x00;
const NVME_REG_VS: usize = 0x08;
const NVME_REG_INTMS: usize = 0x0C;
const NVME_REG_INTMC: usize = 0x10;
const NVME_REG_CC: usize = 0x14;
const NVME_REG_CSTS: usize = 0x1C;
const NVME_REG_AQA: usize = 0x24;
const NVME_REG_ASQ: usize = 0x28;
const NVME_REG_ACQ: usize = 0x30;
const NVME_REG_DOORBELL_BASE: usize = 0x1000;

// CAP bits
const NVME_CAP_CSS_NVM_BIT: u64 = 1 << 37;

// Controller Configuration (`CC`) bits
const NVME_CC_ENABLE: u32 = 1 << 0;
const NVME_CC_CSS_NVM: u32 = 0 << 4;
const NVME_CC_MPS_4K: u32 = 0 << 7;
const NVME_CC_AMS_RR: u32 = 0 << 11;
const NVME_CC_SHN_NONE: u32 = 0 << 14;
const NVME_CC_IOSQES_64B: u32 = 6 << 16;
const NVME_CC_IOCQES_16B: u32 = 4 << 20;

// Controller Status (`CSTS`) bits
const NVME_CSTS_RDY: u32 = 1 << 0;
const NVME_CSTS_CFS: u32 = 1 << 1;

// Admin Command Opcodes
pub const NVME_ADMIN_CREATE_IO_SQ: u8 = 0x01;
pub const NVME_ADMIN_CREATE_IO_CQ: u8 = 0x05;
pub const NVME_ADMIN_IDENTIFY: u8 = 0x06;

// Identify `CNS` values
const NVME_IDENTIFY_CNS_NAMESPACE: u32 = 0x00;
const NVME_IDENTIFY_CNS_CONTROLLER: u32 = 0x01;

// NVM I/O Command Opcodes
pub const NVME_IO_FLUSH: u8 = 0x00;
pub const NVME_IO_WRITE: u8 = 0x01;
pub const NVME_IO_READ: u8 = 0x02;

/// Early-boot fallback budgets before the kernel publishes its monotonic clock.
const NVME_READY_POLL_LIMIT: u32 = 5_000_000;
const NVME_CMD_POLL_LIMIT: u32 = 20_000_000;

/// Global IRQ counter incremented by the lock-free NVMe MSI/MSI-X handler.
static NVME_MSI_IRQ_EVENTS: AtomicU64 = AtomicU64::new(0);

fn nvme_msi_irq_handler(_vector: u8) {
    let _ = NVME_MSI_IRQ_EVENTS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
        Some(v.wrapping_add(1))
    });
}

/// Return cumulative NVMe MSI/MSI-X interrupts observed across all controllers.
pub fn nvme_msi_irq_events() -> u64 {
    NVME_MSI_IRQ_EVENTS.load(Ordering::Acquire)
}

// ============================================================================
// Pure NVMe Protocol Wire Structures & Helpers (Host-Testable)
// ============================================================================

/// NVMe Submission Queue Entry (64 bytes, NVMe 1.4 Figure 11).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvmeSubmissionEntry {
    /// Command Dword 0: `[7:0]` opcode, `[9:8]` fuse, `[15:14]` psdt, `[31:16]` cid.
    pub cdw0: u32,
    pub nsid: u32,
    pub cdw2: u32,
    pub cdw3: u32,
    pub mptr: u64,
    pub prp1: u64,
    pub prp2: u64,
    pub cdw10: u32,
    pub cdw11: u32,
    pub cdw12: u32,
    pub cdw13: u32,
    pub cdw14: u32,
    pub cdw15: u32,
}

const _: () = assert!(size_of::<NvmeSubmissionEntry>() == 64);

impl NvmeSubmissionEntry {
    #[inline]
    pub const fn new(opcode: u8, cid: u16, nsid: u32) -> Self {
        Self {
            cdw0: (opcode as u32) | ((cid as u32) << 16),
            nsid,
            cdw2: 0,
            cdw3: 0,
            mptr: 0,
            prp1: 0,
            prp2: 0,
            cdw10: 0,
            cdw11: 0,
            cdw12: 0,
            cdw13: 0,
            cdw14: 0,
            cdw15: 0,
        }
    }

    pub const fn identify(cid: u16, nsid: u32, cns: u32, prp1: u64) -> Self {
        let mut cmd = Self::new(NVME_ADMIN_IDENTIFY, cid, nsid);
        cmd.prp1 = prp1;
        cmd.cdw10 = cns;
        cmd
    }

    pub const fn create_io_cq(
        cid: u16,
        qid: u16,
        qsize: u16,
        prp1: u64,
        irq_vector: u16,
        irq_enable: bool,
    ) -> Self {
        let mut cmd = Self::new(NVME_ADMIN_CREATE_IO_CQ, cid, 0);
        cmd.prp1 = prp1;
        cmd.cdw10 = (((qsize.saturating_sub(1)) as u32) << 16) | (qid as u32);
        // Bit 0 = Physically Contiguous (PC), Bit 1 = Interrupts Enabled (IEN), Bits 31:16 = IV.
        cmd.cdw11 = 1u32 | ((irq_enable as u32) << 1) | ((irq_vector as u32) << 16);
        cmd
    }

    pub const fn create_io_sq(cid: u16, qid: u16, qsize: u16, cqid: u16, prp1: u64) -> Self {
        let mut cmd = Self::new(NVME_ADMIN_CREATE_IO_SQ, cid, 0);
        cmd.prp1 = prp1;
        cmd.cdw10 = (((qsize.saturating_sub(1)) as u32) << 16) | (qid as u32);
        // Bit 0 = Physically Contiguous (PC), Bits 31:16 = CQID.
        cmd.cdw11 = 1u32 | ((cqid as u32) << 16);
        cmd
    }

    pub const fn rw(
        opcode: u8,
        cid: u16,
        nsid: u32,
        start_lba: u64,
        block_count: u16,
        prp1: u64,
        prp2: u64,
    ) -> Self {
        let mut cmd = Self::new(opcode, cid, nsid);
        cmd.prp1 = prp1;
        cmd.prp2 = prp2;
        cmd.cdw10 = start_lba as u32;
        cmd.cdw11 = (start_lba >> 32) as u32;
        // NLB is 0-based number of logical blocks.
        cmd.cdw12 = (block_count.saturating_sub(1)) as u32;
        cmd
    }

    pub const fn flush(cid: u16, nsid: u32) -> Self {
        Self::new(NVME_IO_FLUSH, cid, nsid)
    }
}

/// NVMe Completion Queue Entry (16 bytes, NVMe 1.4 Figure 25).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvmeCompletionEntry {
    pub dw0: u32,
    pub dw1: u32,
    pub sq_head: u16,
    pub sq_id: u16,
    pub cid: u16,
    /// Bit 0 = Phase Tag (`P`), Bits 15:1 = Status Field (`SF`).
    pub status: u16,
}

const _: () = assert!(size_of::<NvmeCompletionEntry>() == 16);

impl NvmeCompletionEntry {
    #[inline]
    pub const fn phase(self) -> bool {
        (self.status & 1) != 0
    }

    #[inline]
    pub const fn status_code(self) -> u16 {
        (self.status >> 1) & 0x7FFF
    }

    #[inline]
    pub const fn is_success(self) -> bool {
        self.status_code() == 0
    }
}

/// Parsed geometry of an NVMe namespace from Identify Namespace (`CNS = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeNamespaceGeometry {
    pub capacity_sectors: u64,
    pub sector_size: u32,
}

/// Parse `MDTS` (byte 77) from a 4 KiB Identify Controller page (`CNS = 1`) into
/// the maximum transfer size in bytes (`None` if unlimited, i.e., `MDTS == 0`).
pub fn parse_identify_controller_mdts(page: &[u8; 4096]) -> Option<usize> {
    let mdts = page[77];
    if mdts == 0 {
        None
    } else {
        // Maximum transfer size is `(2^MDTS) * CAP.MPSMIN` (4 KiB when MPSMIN=0).
        Some(NVME_PAGE_SIZE << (mdts.min(20) as u32))
    }
}

/// Parse a 4 KiB Identify Namespace response (`CNS = 0`, NVMe 1.4 Figure 249).
/// Rejects namespaces with non-zero metadata size (`MS != 0`) because `MPTR = 0`.
pub fn parse_identify_namespace(page: &[u8; 4096]) -> Result<NvmeNamespaceGeometry, BlockError> {
    let nsze = u64::from_le_bytes([
        page[0], page[1], page[2], page[3], page[4], page[5], page[6], page[7],
    ]);
    if nsze == 0 {
        return Err(BlockError::Invalid);
    }
    // FLBAS byte 26: low 4 bits select active LBA Format (0..=15).
    let flbas_idx = (page[26] & 0x0F) as usize;
    let lbaf_off = 128 + flbas_idx * 4;
    let metadata_size = u16::from_le_bytes([page[lbaf_off], page[lbaf_off + 1]]);
    if metadata_size != 0 {
        return Err(BlockError::NotSupported);
    }
    let lbads = page[lbaf_off + 2];
    // Require logical block size between 512B (2^9) and 4096B (2^12).
    if !(9..=12).contains(&lbads) {
        return Err(BlockError::NotSupported);
    }
    let sector_size = 1u32 << lbads;
    // Validate against BlockGeometry invariants.
    let _ = BlockGeometry::from_logical(sector_size, nsze)?;
    Ok(NvmeNamespaceGeometry {
        capacity_sectors: nsze,
        sector_size,
    })
}

/// Construct NVMe `(PRP1, PRP2)` pointers for a contiguous DMA transfer of
/// `byte_len` bytes starting at 4 KiB-aligned `data_iova`.
pub fn build_prp_plan(
    data_iova: u64,
    byte_len: usize,
    prp_list_entries: &mut [u64; 512],
    prp_list_iova: u64,
) -> Result<(u64, u64), BlockError> {
    if byte_len == 0
        || (data_iova & (NVME_PAGE_SIZE as u64 - 1)) != 0
        || (prp_list_iova & (NVME_PAGE_SIZE as u64 - 1)) != 0
    {
        return Err(BlockError::Invalid);
    }
    let pages = byte_len.div_ceil(NVME_PAGE_SIZE);
    if pages == 1 {
        return Ok((data_iova, 0));
    }
    let second_page = data_iova
        .checked_add(NVME_PAGE_SIZE as u64)
        .ok_or(BlockError::Invalid)?;
    if pages == 2 {
        return Ok((data_iova, second_page));
    }
    let extra_pages = pages - 1;
    if extra_pages > prp_list_entries.len() {
        return Err(BlockError::TooLarge);
    }
    for (i, slot) in prp_list_entries.iter_mut().take(extra_pages).enumerate() {
        let page_off = ((i + 1) as u64)
            .checked_mul(NVME_PAGE_SIZE as u64)
            .ok_or(BlockError::Invalid)?;
        let addr = data_iova.checked_add(page_off).ok_or(BlockError::Invalid)?;
        *slot = addr;
    }
    Ok((data_iova, prp_list_iova))
}

// ============================================================================
// Queue Pair & Controller State
// ============================================================================

// CAP.TO is in units of 500 ms. Give controllers that advertise zero
// one interval. Check for a missing MMIO mapping before using CAP.
fn ready_timeout_ns(cap: u64) -> u64 {
    ((cap >> 24) & 0xff).max(1) * 500_000_000
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CommandFailure {
    Completed,
    Timeout,
    UnexpectedCompletion,
}

/// Observe only the phase tag until it changes. This acquire precedes
/// reads of the remaining CQE fields and any device-written payload.
fn wait_for_phase(
    mut wait: RequestWait,
    phase: bool,
    mut read_status: impl FnMut() -> u16,
) -> Result<u16, (BlockError, CommandFailure)> {
    loop {
        let status = read_status();
        if ((status & 1) != 0) == phase {
            fence(Ordering::Acquire);
            return Ok(status);
        }
        if !wait.spend() {
            return Err((BlockError::Io, CommandFailure::Timeout));
        }
        core::hint::spin_loop();
    }
}

const NVME_NSFEAT_UIDREUSE: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NvmeIdentity {
    serial: [u8; 20],
    namespace: [u8; 24],
    /// `NSFEAT.UIDREUSE` (Identify Namespace byte 24 bit 3): true when the
    /// controller guarantees non-zero NGUID/EUI-64 values are never reused
    /// across namespace deletion/recreation (NVMe 1.4 §5.15.2.1 / §7.11).
    uid_no_reuse: bool,
}

impl NvmeIdentity {
    /// Live controller recovery may only resume I/O on a mounted namespace when
    /// the controller serial is populated, the namespace identifier (NGUID or
    /// EUI-64) is non-zero, and the controller guarantees non-reuse (`UIDREUSE`).
    /// Otherwise a recreated namespace at NSID 1 with matching geometry could
    /// silently receive writes meant for the original mounted disk.
    fn supports_live_recovery(&self) -> bool {
        self.uid_no_reuse
            && self.serial.iter().any(|&b| b != 0 && b != b' ')
            && self.namespace.iter().any(|&b| b != 0)
    }

    fn matches_for_recovery(&self, observed: &Self) -> bool {
        self.supports_live_recovery() && self == observed
    }
}

struct NvmeQueuePair {
    qid: u16,
    depth: u16,
    sq_dma: DmaBuffer,
    cq_dma: DmaBuffer,
    sq_tail: u16,
    cq_head: u16,
    cq_phase: bool,
    next_cid: u16,
}

impl NvmeQueuePair {
    fn try_new(qid: u16, depth: u16, dma_domain: DomainId) -> Result<Self, BlockError> {
        let sq_bytes = (depth as usize)
            .checked_mul(size_of::<NvmeSubmissionEntry>())
            .ok_or(BlockError::Invalid)?;
        let cq_bytes = (depth as usize)
            .checked_mul(size_of::<NvmeCompletionEntry>())
            .ok_or(BlockError::Invalid)?;
        if depth < 2 || sq_bytes > NVME_PAGE_SIZE || cq_bytes > NVME_PAGE_SIZE {
            return Err(BlockError::Invalid);
        }
        // SQ: host writes commands, controller only reads -> ToDevice (RO in IOMMU).
        // CQ: controller writes completion entries -> FromDevice.
        let sq_dma =
            alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::ToDevice)
                .map_err(|_| BlockError::NoMem)?;
        let cq_dma =
            alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::FromDevice)
                .map_err(|_| BlockError::NoMem)?;
        Ok(Self {
            qid,
            depth,
            sq_dma,
            cq_dma,
            sq_tail: 0,
            cq_head: 0,
            cq_phase: true,
            next_cid: 1,
        })
    }

    /// Both rings are one page each. This is only called after the
    /// controller has acknowledged disable and all old DMA has stopped.
    fn reset_disabled(&mut self) {
        // SAFETY: exclusive ownership under io_state and CSTS.RDY == 0.
        unsafe {
            ptr::write_bytes(self.sq_dma.virt_ptr(), 0, NVME_PAGE_SIZE);
            ptr::write_bytes(self.cq_dma.virt_ptr(), 0, NVME_PAGE_SIZE);
        }
        self.sq_tail = 0;
        self.cq_head = 0;
        self.cq_phase = true;
        self.next_cid = 1;
    }

    fn program_admin(&self, bar: u64) {
        let size = self.depth as u32 - 1;
        NvmeNamespaceDevice::reg_write32(bar, NVME_REG_AQA, (size << 16) | size);
        NvmeNamespaceDevice::reg_write64(bar, NVME_REG_ASQ, self.sq_dma.iova());
        NvmeNamespaceDevice::reg_write64(bar, NVME_REG_ACQ, self.cq_dma.iova());
    }

    fn create_io_pair(
        &mut self,
        bar: u64,
        stride: usize,
        io: &Self,
        irq_enable: bool,
    ) -> Result<(), BlockError> {
        let cq = NvmeSubmissionEntry::create_io_cq(
            self.alloc_cid(),
            io.qid,
            io.depth,
            io.cq_dma.iova(),
            0,
            irq_enable,
        );
        self.submit_and_wait(bar, stride, cq)
            .map_err(|(err, _)| err)?;
        let sq = NvmeSubmissionEntry::create_io_sq(
            self.alloc_cid(),
            io.qid,
            io.depth,
            io.qid,
            io.sq_dma.iova(),
        );
        self.submit_and_wait(bar, stride, sq)
            .map_err(|(err, _)| err)?;
        Ok(())
    }

    fn identify_device(
        &mut self,
        bar: u64,
        stride: usize,
        scratch: &mut DmaBuffer,
    ) -> Result<(NvmeIdentity, BlockGeometry, usize), BlockError> {
        let mut identify = |nsid, cns| {
            // SAFETY: there is no outstanding request when this page is
            // cleared. No CPU view into it survives a new submission.
            unsafe {
                ptr::write_bytes(scratch.virt_ptr(), 0, NVME_PAGE_SIZE);
            }
            let cmd = NvmeSubmissionEntry::identify(self.alloc_cid(), nsid, cns, scratch.iova());
            self.submit_and_wait(bar, stride, cmd)
                .map_err(|(err, _)| err)?;
            Ok::<(), BlockError>(())
        };
        identify(0, NVME_IDENTIFY_CNS_CONTROLLER)?;
        // SAFETY: the command completed with the expected phase and CID.
        let ctrl = unsafe { &*scratch.virt_ptr().cast::<[u8; NVME_PAGE_SIZE]>() };
        let mdts = parse_identify_controller_mdts(ctrl);
        let mut serial = [0; 20];
        serial.copy_from_slice(&ctrl[4..24]);
        identify(1, NVME_IDENTIFY_CNS_NAMESPACE)?;
        // SAFETY: the namespace command has completed on the same page.
        let ns = unsafe { &*scratch.virt_ptr().cast::<[u8; NVME_PAGE_SIZE]>() };
        let parsed = parse_identify_namespace(ns)?;
        let mut namespace = [0; 24];
        namespace.copy_from_slice(&ns[104..128]); // NGUID followed by EUI64
        let uid_no_reuse = (ns[24] & NVME_NSFEAT_UIDREUSE) != 0;
        let geometry = BlockGeometry::from_logical(parsed.sector_size, parsed.capacity_sectors)?;
        let sector = geometry.sector_size() as usize;
        let max_bytes = mdts.map_or(NVME_IO_BOUNCE_BYTES, |m| NVME_IO_BOUNCE_BYTES.min(m));
        let aligned = max_bytes - (max_bytes % sector);
        if aligned < sector {
            return Err(BlockError::NotSupported);
        }
        Ok((
            NvmeIdentity {
                serial,
                namespace,
                uid_no_reuse,
            },
            geometry,
            aligned,
        ))
    }

    fn alloc_cid(&mut self) -> u16 {
        let cid = self.next_cid;
        self.next_cid = self.next_cid.wrapping_add(1);
        if self.next_cid == 0 {
            self.next_cid = 1;
        }
        cid
    }

    /// Submit one command and wait for completion using strict NVMe 1.4 §4.6
    /// phase-first volatile polling followed by an Acquire fence before reading
    /// the remaining CQE fields or DMA payload.
    ///
    /// Distinguish completed errors from a deadline or an unexpected CQE.
    /// The latter two require stopping DMA before any queue reuse.
    fn submit_and_wait(
        &mut self,
        bar0_virt: u64,
        doorbell_stride: usize,
        cmd: NvmeSubmissionEntry,
    ) -> Result<NvmeCompletionEntry, (BlockError, CommandFailure)> {
        let expected_cid = (cmd.cdw0 >> 16) as u16;
        let sq_idx = self.sq_tail as usize;
        let sq_ptr = unsafe { (self.sq_dma.virt_ptr() as *mut NvmeSubmissionEntry).add(sq_idx) };
        unsafe {
            write_volatile(sq_ptr, cmd);
        }
        fence(Ordering::SeqCst);

        self.sq_tail = (self.sq_tail + 1) % self.depth;
        let sq_db = bar0_virt
            .checked_add(NVME_REG_DOORBELL_BASE as u64)
            .and_then(|base| base.checked_add(((2 * self.qid as usize) * doorbell_stride) as u64))
            .ok_or((BlockError::Invalid, CommandFailure::UnexpectedCompletion))?;
        unsafe {
            write_volatile(sq_db as *mut u32, self.sq_tail as u32);
        }

        // Poll ONLY DW3 (`status` containing the Phase Tag bit 0) first; once
        // the phase matches, issue `fence(Ordering::Acquire)` BEFORE reading
        // `dw0`/`dw1`/`sq_head`/`sq_id`/`cid` or DMA payload buffers.
        let cq_idx = self.cq_head as usize;
        let cq_ptr = unsafe { (self.cq_dma.virt_ptr() as *const NvmeCompletionEntry).add(cq_idx) };
        let status_ptr = unsafe { ptr::addr_of!((*cq_ptr).status) };
        let wait = RequestWait::with_deadline(REQUEST_WAIT_TIMEOUT_NS, NVME_CMD_POLL_LIMIT);
        let observed_status =
            wait_for_phase(wait, self.cq_phase, || unsafe { read_volatile(status_ptr) })?;

        let cqe = unsafe {
            NvmeCompletionEntry {
                dw0: read_volatile(ptr::addr_of!((*cq_ptr).dw0)),
                dw1: read_volatile(ptr::addr_of!((*cq_ptr).dw1)),
                sq_head: read_volatile(ptr::addr_of!((*cq_ptr).sq_head)),
                sq_id: read_volatile(ptr::addr_of!((*cq_ptr).sq_id)),
                cid: read_volatile(ptr::addr_of!((*cq_ptr).cid)),
                status: observed_status,
            }
        };

        // Advance CQ head and flip expected phase on wrap.
        self.cq_head += 1;
        if self.cq_head >= self.depth {
            self.cq_head = 0;
            self.cq_phase = !self.cq_phase;
        }
        let cq_db = bar0_virt
            .checked_add(NVME_REG_DOORBELL_BASE as u64)
            .and_then(|base| {
                base.checked_add(((2 * self.qid as usize + 1) * doorbell_stride) as u64)
            })
            .ok_or((BlockError::Invalid, CommandFailure::UnexpectedCompletion))?;
        unsafe {
            write_volatile(cq_db as *mut u32, self.cq_head as u32);
        }

        if cqe.cid != expected_cid || cqe.sq_id != self.qid {
            // A mismatched completion ID means the command we submitted may
            // still be executing DMA against our shared bounce/PRP buffers;
            // callers must take the namespace offline and
            // disable the controller (`CC.EN = 0`) before reusing DMA memory.
            return Err((BlockError::Io, CommandFailure::UnexpectedCompletion));
        }
        if !cqe.is_success() {
            return Err((BlockError::Io, CommandFailure::Completed));
        }
        Ok(cqe)
    }
}

/// Owned controller hardware I/O resources.
/// `msi` is declared FIRST so if `Drop` ever runs in normal order, MSI is
/// disabled before DMA queue buffers are released.
struct NvmeIoState {
    msi: Option<MsiAllocation>,
    admin_q: Option<NvmeQueuePair>,
    io_q: Option<NvmeQueuePair>,
    prp_list_dma: Option<DmaBuffer>,
    io_bounce_dma: Option<DmaBuffer>,
    iommu_attached: bool,
}

impl NvmeIoState {
    fn quarantine_all(&mut self) {
        if let Some(msi) = self.msi.take() {
            msi.quarantine();
        }
        if let Some(q) = self.admin_q.take() {
            core::mem::forget(q);
        }
        if let Some(q) = self.io_q.take() {
            core::mem::forget(q);
        }
        if let Some(buf) = self.prp_list_dma.take() {
            core::mem::forget(buf);
        }
        if let Some(buf) = self.io_bounce_dma.take() {
            core::mem::forget(buf);
        }
    }
}

/// Active NVMe namespace block device (`/dev/nvme0n1`).
pub struct NvmeNamespaceDevice {
    name: &'static str,
    bdf: PciBdf,
    bar0_virt: u64,
    doorbell_stride: usize,
    max_chunk_bytes: usize,
    cap: u64,
    identity: NvmeIdentity,
    nsid: u32,
    geometry: BlockGeometry,
    online: AtomicBool,
    io_state: Mutex<NvmeIoState>,
    /// Kept last so controller state drops before heap admission uncharges.
    _heap_charge: HeapCharge,
}

// SAFETY: All hardware registers and DMA buffers are exclusively owned by this
// controller and serialized through `self.io_state: Mutex<NvmeIoState>`.
unsafe impl Send for NvmeNamespaceDevice {}
unsafe impl Sync for NvmeNamespaceDevice {}

impl NvmeNamespaceDevice {
    #[inline]
    fn reg_read32(bar0_virt: u64, offset: usize) -> u32 {
        unsafe { read_volatile((bar0_virt + offset as u64) as *const u32) }
    }

    #[inline]
    fn reg_write32(bar0_virt: u64, offset: usize, val: u32) {
        unsafe { write_volatile((bar0_virt + offset as u64) as *mut u32, val) }
    }

    #[inline]
    fn reg_read64(bar0_virt: u64, offset: usize) -> u64 {
        let lo = Self::reg_read32(bar0_virt, offset) as u64;
        let hi = Self::reg_read32(bar0_virt, offset + 4) as u64;
        lo | (hi << 32)
    }

    #[inline]
    fn reg_write64(bar0_virt: u64, offset: usize, val: u64) {
        Self::reg_write32(bar0_virt, offset, val as u32);
        Self::reg_write32(bar0_virt, offset + 4, (val >> 32) as u32);
    }

    fn wait_csts_rdy(bar0_virt: u64, want_ready: bool) -> Result<(), BlockError> {
        let cap = Self::reg_read64(bar0_virt, NVME_REG_CAP);
        if cap == u64::MAX {
            return Err(BlockError::Io);
        }
        let mut wait = RequestWait::with_deadline(ready_timeout_ns(cap), NVME_READY_POLL_LIMIT);
        loop {
            let csts = Self::reg_read32(bar0_virt, NVME_REG_CSTS);
            if csts == u32::MAX || (want_ready && (csts & NVME_CSTS_CFS) != 0) {
                return Err(BlockError::Io);
            }
            let is_ready = (csts & NVME_CSTS_RDY) != 0;
            if is_ready == want_ready {
                return Ok(());
            }
            if !wait.spend() {
                return Err(BlockError::Io);
            }
            core::hint::spin_loop();
        }
    }

    /// Disable the NVMe controller per NVMe 1.4 §7.6.1: if `CC.EN == 1` and
    /// `CSTS.RDY == 0` (controller still transitioning ready from firmware), wait
    /// for `CSTS.RDY == 1` before clearing `CC.EN`, then observe `RDY == 0`.
    /// If startup never finishes, an unchanged zero cannot prove DMA stopped.
    fn disable_controller(bar0_virt: u64) -> Result<(), BlockError> {
        let cc = Self::reg_read32(bar0_virt, NVME_REG_CC);
        if cc == u32::MAX {
            return Err(BlockError::Io);
        }
        if (cc & NVME_CC_ENABLE) != 0 {
            let csts = Self::reg_read32(bar0_virt, NVME_REG_CSTS);
            if csts == u32::MAX {
                return Err(BlockError::Io);
            }
            if (csts & NVME_CSTS_RDY) == 0 {
                Self::wait_csts_rdy(bar0_virt, true)?;
            }
            Self::reg_write32(bar0_virt, NVME_REG_CC, cc & !NVME_CC_ENABLE);
        }
        Self::wait_csts_rdy(bar0_virt, false)
    }

    /// Attempt to prove DMA quiescence: disable controller (`CSTS.RDY == 0`),
    /// clear & verify PCI MSE/BME, fence, disable MSI, and detach IOMMU.
    /// Quarantines DMA buffers if hardware quiescence cannot be proven.
    fn quiesce_locked(&self, state: &mut NvmeIoState) -> Result<(), BlockError> {
        self.online.store(false, Ordering::Release);
        let reset_ok = Self::disable_controller(self.bar0_virt).is_ok();
        let pci_off = pcie::disable_memory_and_bus_master(self.bdf);
        fence(Ordering::SeqCst);
        if reset_ok && pci_off {
            if let Some(msi) = state.msi.take() {
                msi.disable();
            }
            // Drop all domain-scoped DMA buffers before detaching so the
            // isolated IOMMU domain reaches `mapping_count() == 0` and can be
            // reclaimed immediately on detach.
            drop(state.admin_q.take());
            drop(state.io_q.take());
            drop(state.prp_list_dma.take());
            drop(state.io_bounce_dma.take());
            if state.iommu_attached {
                state.iommu_attached = false;
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            Ok(())
        } else {
            state.quarantine_all();
            Err(BlockError::Io)
        }
    }

    // MSI-X uses its own table. The controller interrupt mask registers
    // may only be touched here when MSI-X is disabled.
    fn enable_controller(bar: u64, msi: Option<pcie::MsiMode>) -> Result<(), BlockError> {
        if msi != Some(pcie::MsiMode::MsiX) {
            Self::reg_write32(bar, NVME_REG_INTMS, u32::MAX);
        }
        let cc = NVME_CC_ENABLE
            | NVME_CC_CSS_NVM
            | NVME_CC_MPS_4K
            | NVME_CC_AMS_RR
            | NVME_CC_SHN_NONE
            | NVME_CC_IOSQES_64B
            | NVME_CC_IOCQES_16B;
        Self::reg_write32(bar, NVME_REG_CC, cc);
        Self::wait_csts_rdy(bar, true)?;
        if msi == Some(pcie::MsiMode::Msi) {
            Self::reg_write32(bar, NVME_REG_INTMC, 1);
        }
        Ok(())
    }

    /// One outstanding command per controller, serialized by io_state.
    /// Never resubmit it. A failed write or flush has an unknown outcome.
    fn handle_failure_locked(&self, state: &mut NvmeIoState, failure: CommandFailure) {
        match failure {
            CommandFailure::Completed => return,
            CommandFailure::Timeout if self.recover_locked(state).is_ok() => return,
            _ => {}
        }
        // Ambiguous completions and failed resets keep the original
        // offline and quarantine path. No other submitter can enter yet.
        let _ = self.quiesce_locked(state);
    }

    fn recover_locked(&self, state: &mut NvmeIoState) -> Result<(), BlockError> {
        if !self.identity.supports_live_recovery() {
            return Err(BlockError::Io);
        }
        let bar = self.bar0_virt;
        let mode = state.msi.as_ref().map(MsiAllocation::mode);
        let admin = state.admin_q.as_mut().ok_or(BlockError::Offline)?;
        let io = state.io_q.as_mut().ok_or(BlockError::Offline)?;
        // Use the Bidirectional `io_bounce_dma` (not the ToDevice `prp_list_dma`)
        // so the controller can DMA-write Identify data under directional VT-d SLPT.
        let scratch = state.io_bounce_dma.as_mut().ok_or(BlockError::Offline)?;
        if Self::reg_read32(bar, NVME_REG_CC) & NVME_CC_ENABLE == 0 {
            return Err(BlockError::Io);
        }
        Self::disable_controller(bar)?;
        if Self::reg_read64(bar, NVME_REG_CAP) != self.cap
            || Self::reg_read32(bar, NVME_REG_CC) & NVME_CC_ENABLE != 0
        {
            return Err(BlockError::Io);
        }
        // The old commands can no longer DMA. Reuse only the original
        // pinned mappings and keep PCI bus mastering and the domain intact.
        fence(Ordering::SeqCst);
        admin.reset_disabled();
        io.reset_disabled();
        fence(Ordering::SeqCst);
        admin.program_admin(bar);
        Self::enable_controller(bar, mode)?;

        // No user I/O can reference `io_bounce_dma` under `&mut NvmeIoState`.
        // Scrub the first page strictly after confirmed completion so we never
        // overlap outstanding DMA on timeout (failed recovery quiesces/scrubs).
        let (identity, geometry, max_bytes) =
            admin.identify_device(bar, self.doorbell_stride, scratch)?;
        unsafe {
            core::ptr::write_bytes(scratch.virt_ptr(), 0, NVME_PAGE_SIZE);
        }
        if !self.identity.matches_for_recovery(&identity)
            || geometry != self.geometry
            || max_bytes < self.max_chunk_bytes
        {
            return Err(BlockError::Io);
        }
        admin.create_io_pair(bar, self.doorbell_stride, io, mode.is_some())
    }

    fn execute_rw_locked(
        &self,
        state: &mut NvmeIoState,
        is_write: bool,
        start_sector: u64,
        mut buf_ptr: *mut u8,
        total_bytes: usize,
    ) -> Result<usize, BlockError> {
        if !self.online.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        let sector_size = self.geometry.sector_size() as usize;
        if total_bytes == 0 {
            return Ok(0);
        }
        if total_bytes % sector_size != 0 {
            return Err(BlockError::Invalid);
        }
        let total_sectors = (total_bytes / sector_size) as u64;
        let end_sector = start_sector
            .checked_add(total_sectors)
            .ok_or(BlockError::Invalid)?;
        if end_sector > self.geometry.capacity_sectors() {
            return Err(BlockError::Invalid);
        }

        let mut remaining = total_bytes;
        let mut cur_lba = start_sector;
        let opcode = if is_write {
            NVME_IO_WRITE
        } else {
            NVME_IO_READ
        };

        while remaining > 0 {
            let chunk_bytes = remaining.min(self.max_chunk_bytes);
            let chunk_blocks = (chunk_bytes / sector_size) as u16;

            let bounce_iova = {
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                if is_write {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            buf_ptr as *const u8,
                            bounce.virt_ptr(),
                            chunk_bytes,
                        );
                    }
                }
                bounce.iova()
            };

            let (prp1, prp2) = {
                let prp_buf = state.prp_list_dma.as_ref().ok_or(BlockError::Offline)?;
                let prp_entries = unsafe { &mut *(prp_buf.virt_ptr() as *mut [u64; 512]) };
                build_prp_plan(bounce_iova, chunk_bytes, prp_entries, prp_buf.iova())?
            };

            let io_res = {
                let io_q = state.io_q.as_mut().ok_or(BlockError::Offline)?;
                let cid = io_q.alloc_cid();
                let cmd = NvmeSubmissionEntry::rw(
                    opcode,
                    cid,
                    self.nsid,
                    cur_lba,
                    chunk_blocks,
                    prp1,
                    prp2,
                );
                io_q.submit_and_wait(self.bar0_virt, self.doorbell_stride, cmd)
            };

            if let Err((err, failure)) = io_res {
                self.handle_failure_locked(state, failure);
                return Err(err);
            }

            if !is_write {
                let bounce = state.io_bounce_dma.as_ref().ok_or(BlockError::Offline)?;
                unsafe {
                    ptr::copy_nonoverlapping(bounce.virt_ptr() as *const u8, buf_ptr, chunk_bytes);
                }
            }

            buf_ptr = unsafe { buf_ptr.add(chunk_bytes) };
            cur_lba = cur_lba
                .checked_add(chunk_blocks as u64)
                .ok_or(BlockError::Invalid)?;
            remaining -= chunk_bytes;
        }

        Ok(total_bytes)
    }
}

impl Drop for NvmeNamespaceDevice {
    fn drop(&mut self) {
        if self.online.load(Ordering::Acquire) {
            let mut state = self.io_state.lock();
            let _ = self.quiesce_locked(&mut state);
        }
    }
}

impl BlockDevice for NvmeNamespaceDevice {
    fn name(&self) -> &str {
        self.name
    }

    fn sector_size(&self) -> u32 {
        self.geometry.sector_size()
    }

    fn max_sectors_per_bio(&self) -> u32 {
        crate::MAX_BIO_SECTORS
    }

    fn capacity_sectors(&self) -> u64 {
        self.geometry.capacity_sectors()
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        Ok(self.geometry)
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
        // Enforce LSM file-permission hook identically to VirtioBlkDevice.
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
                BioOp::Read => 0x04,                                  // MAY_READ
                BioOp::Write | BioOp::Discard | BioOp::Flush => 0x02, // MAY_WRITE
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
        let mut state = self.io_state.lock();
        self.execute_rw_locked(&mut state, false, sector, buf.as_mut_ptr(), buf.len())
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let mut state = self.io_state.lock();
        self.execute_rw_locked(&mut state, true, sector, buf.as_ptr() as *mut u8, buf.len())
    }

    fn flush(&self) -> Result<(), BlockError> {
        let mut state = self.io_state.lock();
        if !self.online.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        let io_res = {
            let io_q = state.io_q.as_mut().ok_or(BlockError::Offline)?;
            let cid = io_q.alloc_cid();
            let cmd = NvmeSubmissionEntry::flush(cid, self.nsid);
            io_q.submit_and_wait(self.bar0_virt, self.doorbell_stride, cmd)
        };
        if let Err((err, failure)) = io_res {
            self.handle_failure_locked(&mut state, failure);
            return Err(err);
        }
        Ok(())
    }

    fn durability(&self) -> DurabilityGuarantee {
        DurabilityGuarantee::FlushBarrier
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        let mut state = self.io_state.lock();
        self.quiesce_locked(&mut state)
    }

    fn commit_published(&self) {
        let mut state = self.io_state.lock();
        if let Some(ref mut msi) = state.msi {
            msi.commit_mmio();
        }
    }
}

// ============================================================================
// PCIe Probing & Controller Bring-Up
// ============================================================================

/// Scan PCIe / legacy PCI topology (following PCI-to-PCI bridges) for NVMe
/// controllers (`01:08:02`) and initialize namespace 1 into a transactional
/// [`ProbedBlockDevice`].
pub fn probe_nvme_device(iommu_required: bool) -> Option<ProbedBlockDevice> {
    let mut candidate_bdfs = [PciBdf::new(0, 0, 0, 0); 4];
    let mut candidate_count = 0usize;

    let (segments, seg_count) = pcie::ecam_segments();
    if seg_count > 0 {
        for seg in &segments[..seg_count] {
            scan_bus_topology(
                seg.segment_group,
                seg.start_bus,
                seg.end_bus,
                &mut candidate_bdfs,
                &mut candidate_count,
            );
        }
    } else {
        scan_bus_topology(0, 0, 255, &mut candidate_bdfs, &mut candidate_count);
    }

    for &bdf in &candidate_bdfs[..candidate_count] {
        match init_nvme_controller(bdf, NVME_DEVICE_NAME, iommu_required) {
            Ok(probed) => return Some(probed),
            Err(err) => {
                klog!(
                    Warn,
                    "    ! NVMe init failed at {:04x}:{:02x}:{:02x}.{}: {:?}",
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

fn mark_bus_visited(bitmap: &mut [u64; 4], bus: u8) -> bool {
    let word = (bus / 64) as usize;
    let bit = 1u64 << (bus % 64);
    if (bitmap[word] & bit) != 0 {
        return false;
    }
    bitmap[word] |= bit;
    true
}

fn scan_bus_topology(
    segment: u16,
    min_bus: u8,
    max_bus: u8,
    out: &mut [PciBdf],
    count: &mut usize,
) {
    let mut visited_buses = [0u64; 4]; // 256-bit bitmap per segment
    let mut worklist = [0u8; 256];
    let mut wl_head = 0usize;
    let mut wl_tail = 0usize;

    if mark_bus_visited(&mut visited_buses, min_bus) {
        worklist[wl_tail] = min_bus;
        wl_tail += 1;
    }

    while wl_head < wl_tail {
        let bus = worklist[wl_head];
        wl_head += 1;

        let mut found_nvme_on_bus = false;
        for device in 0u8..32 {
            let bdf0 = PciBdf::new(segment, bus, device, 0);
            let id0 = pcie::config_read32(bdf0, PCI_REG_VENDOR_ID);
            if (id0 & 0xFFFF) == 0xFFFF {
                continue;
            }
            let header_type = pcie::config_read8(bdf0, PCI_REG_HEADER_TYPE);
            let max_func = if (header_type & 0x80) != 0 { 8 } else { 1 };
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
                    && subclass == PCI_SUBCLASS_NVM
                    && prog_if == PCI_PROGIF_NVME
                {
                    found_nvme_on_bus = true;
                    if *count < out.len() {
                        out[*count] = bdf;
                        *count += 1;
                    }
                } else if class == PCI_CLASS_BRIDGE
                    && subclass == PCI_SUBCLASS_PCI_BRIDGE
                    && (pcie::config_read8(bdf, PCI_REG_HEADER_TYPE) & 0x7F) == 1
                {
                    let sec_bus = pcie::config_read8(bdf, PCI_REG_SECONDARY_BUS);
                    if sec_bus >= min_bus
                        && sec_bus <= max_bus
                        && sec_bus != bus
                        && wl_tail < worklist.len()
                        && mark_bus_visited(&mut visited_buses, sec_bus)
                    {
                        worklist[wl_tail] = sec_bus;
                        wl_tail += 1;
                    }
                }
            }
        }

        if found_nvme_on_bus {
            pcie::pin_ecam_bus(segment, bus);
        } else {
            pcie::release_unused_ecam_bus(segment, bus);
        }
    }
}

/// Fail-closed RAII bring-up guard: ensures any error path during `init_nvme_controller`
/// either proves full controller quiescence (`CSTS.RDY == 0` + `BME/MSE == 0` + `fence`)
/// before releasing DMA buffers and detaching IOMMU, OR quarantines all DMA buffers
/// and MMIO mappings if quiescence cannot be proven.
struct NvmeInitGuard {
    bdf: PciBdf,
    bar0_mapping: Option<MappedMmioWindow>,
    iommu_attached: bool,
    controller_enabled: bool,
    pci_enabled: bool,
    msi: Option<MsiAllocation>,
    admin_q: Option<NvmeQueuePair>,
    io_q: Option<NvmeQueuePair>,
    prp_list_dma: Option<DmaBuffer>,
    io_bounce_dma: Option<DmaBuffer>,
    identify_dma: Option<DmaBuffer>,
    disarmed: bool,
}

impl Drop for NvmeInitGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let mut quiesced = true;
        if self.controller_enabled {
            if let Some(ref bar0) = self.bar0_mapping {
                if NvmeNamespaceDevice::disable_controller(bar0.virt_base()).is_err() {
                    quiesced = false;
                }
            } else {
                quiesced = false;
            }
        }
        if self.pci_enabled && !pcie::disable_memory_and_bus_master(self.bdf) {
            quiesced = false;
        }
        fence(Ordering::SeqCst);

        if quiesced {
            if let Some(msi) = self.msi.take() {
                msi.disable();
            }
            // Drop DMA buffers before detaching so `detach_device` sees
            // `mapping_count() == 0` and reclaims the isolated domain & SLPT.
            drop(self.admin_q.take());
            drop(self.io_q.take());
            drop(self.prp_list_dma.take());
            drop(self.io_bounce_dma.take());
            drop(self.identify_dma.take());
            if self.iommu_attached {
                self.iommu_attached = false;
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            // `bar0_mapping` now drops safely after quiescence is proven.
        } else {
            // Quarantine live DMA buffers and MMIO mappings so hardware can never corrupt freed RAM.
            if let Some(msi) = self.msi.take() {
                msi.quarantine();
            }
            if let Some(q) = self.admin_q.take() {
                core::mem::forget(q);
            }
            if let Some(q) = self.io_q.take() {
                core::mem::forget(q);
            }
            if let Some(b) = self.prp_list_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = self.io_bounce_dma.take() {
                core::mem::forget(b);
            }
            if let Some(b) = self.identify_dma.take() {
                core::mem::forget(b);
            }
            if let Some(ref mut bar0) = self.bar0_mapping {
                bar0.commit();
            }
        }
    }
}

fn init_nvme_controller(
    bdf: PciBdf,
    dev_name: &'static str,
    iommu_required: bool,
) -> Result<ProbedBlockDevice, BlockError> {
    // 1. Clear and verify MSE/BME FIRST before touching IOMMU or sizing BARs
    // (closes warm-boot firmware DMA window, matching block::pci::probe_virtio_blk).
    if !pcie::disable_memory_and_bus_master(bdf) {
        return Err(BlockError::PermissionDenied);
    }

    // 2. Unconditionally attach to an isolated per-device IOMMU domain; continue
    // ONLY on `Ok(domain_id)` or (`Err(NotAvailable)` when `!iommu_required`),
    // failing closed on all IOMMU failures (including `NotInitialized` when DMAR init failed).
    let (iommu_attached, dma_domain) = match iommu::attach_device_isolated(bdf.to_iommu_id()) {
        Ok(domain_id) => (true, domain_id),
        Err(IommuError::NotAvailable) if !iommu_required => (false, 0),
        Err(err) => {
            klog!(
                Error,
                "    ! NVMe {:04x}:{:02x}:{:02x}.{} IOMMU attach refused: {:?}",
                bdf.segment,
                bdf.bus,
                bdf.device,
                bdf.function,
                err
            );
            return Err(BlockError::PermissionDenied);
        }
    };

    let mut guard = NvmeInitGuard {
        bdf,
        bar0_mapping: None,
        iommu_attached,
        controller_enabled: false,
        pci_enabled: false,
        msi: None,
        admin_q: None,
        io_q: None,
        prp_list_dma: None,
        io_bounce_dma: None,
        identify_dma: None,
        disarmed: false,
    };

    // 3. Size BAR0 AND pre-probe any MSI-X BAR while MSE/BME are still disabled.
    let bar0 = pcie::probe_mmio_bar(bdf, 0).ok_or(BlockError::Invalid)?;
    if bar0.size < NVME_MIN_BAR0_BYTES {
        return Err(BlockError::Invalid);
    }
    let preprobed_msix_bar = pcie::preprobe_msix_bar(bdf);

    let map_len = (bar0.size as usize).min(NVME_MAX_MAPPED_BAR0_BYTES);
    let bar0_mapping = crate::map_single_mmio_window(bar0.phys_base, map_len)?;
    let bar0_virt = bar0_mapping.virt_base();
    guard.bar0_mapping = Some(bar0_mapping);

    // Mark `pci_enabled` BEFORE writing Command so even a partial enable is
    // cleared on rollback. Enable ONLY Memory Space before resetting `CC.EN=0`
    // so a warm-boot controller with stale firmware queue pointers cannot DMA
    // before we quiesce it and install freshly allocated ASQ/ACQ addresses.
    guard.pci_enabled = true;
    if !pcie::enable_memory_space_only(bdf) {
        return Err(BlockError::Io);
    }

    // 4. Read CAP / VS and validate NVM Command Set, 4 KiB page support, & doorbells.
    let cap = NvmeNamespaceDevice::reg_read64(bar0_virt, NVME_REG_CAP);
    let vs = NvmeNamespaceDevice::reg_read32(bar0_virt, NVME_REG_VS);
    if (cap & NVME_CAP_CSS_NVM_BIT) == 0 {
        return Err(BlockError::NotSupported);
    }
    let mqes = ((cap & 0xFFFF) as usize) + 1;
    let dstrd = ((cap >> 32) & 0xF) as usize;
    let mpsmin = ((cap >> 48) & 0xF) as u32;
    if mpsmin != 0 {
        return Err(BlockError::NotSupported);
    }
    let doorbell_stride = 4usize
        .checked_shl(dstrd as u32)
        .ok_or(BlockError::Invalid)?;
    let cq1_db_end = NVME_REG_DOORBELL_BASE
        .checked_add(3 * doorbell_stride)
        .and_then(|o| o.checked_add(4))
        .ok_or(BlockError::Invalid)?;
    if cq1_db_end > map_len {
        return Err(BlockError::Invalid);
    }
    let qdepth = mqes.min(NVME_DESIRED_QUEUE_DEPTH);
    if qdepth < 2 {
        return Err(BlockError::NotSupported);
    }

    // 5. Reset controller (`CC.EN = 0`, wait `CSTS.RDY == 0`).
    NvmeNamespaceDevice::disable_controller(bar0_virt)?;

    // 6. Allocate Admin + I/O queue pairs and DMA staging buffers in this device's domain.
    guard.admin_q = Some(NvmeQueuePair::try_new(0, qdepth as u16, dma_domain)?);
    guard.io_q = Some(NvmeQueuePair::try_new(1, qdepth as u16, dma_domain)?);
    guard.prp_list_dma = Some(
        alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::ToDevice)
            .map_err(|_| BlockError::NoMem)?,
    );
    guard.io_bounce_dma = Some(
        alloc_dma_buffer_for_domain(
            dma_domain,
            NVME_IO_BOUNCE_BYTES,
            DmaDirection::Bidirectional,
        )
        .map_err(|_| BlockError::NoMem)?,
    );
    guard.identify_dma = Some(
        alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::FromDevice)
            .map_err(|_| BlockError::NoMem)?,
    );

    // 7. Program Admin Queue attributes & base addresses, then enable Bus Master
    // and controller (`CC.EN = 1`) only after `CSTS.RDY == 0` and fresh ASQ/ACQ
    // addresses are installed.
    guard.admin_q.as_ref().unwrap().program_admin(bar0_virt);
    if !pcie::enable_memory_and_bus_master(bdf) {
        return Err(BlockError::Io);
    }

    guard.controller_enabled = true;
    NvmeNamespaceDevice::enable_controller(bar0_virt, None)?;

    // 8. Enable PCI MSI-X (preferred) or MSI (fallback); never write INTMC under MSI-X (NVMe 1.4 §3.1.4).
    if let Ok(alloc) = pcie::enable_device_msi(
        bdf,
        Some(nvme_msi_irq_handler),
        Some((bar0.phys_base, bar0_virt, map_len)),
        preprobed_msix_bar,
    ) {
        if alloc.mode() == pcie::MsiMode::Msi {
            NvmeNamespaceDevice::reg_write32(bar0_virt, NVME_REG_INTMC, 1);
        }
        guard.msi = Some(alloc);
    }

    // 9-11. Keep discovery and recovery on the same command sequence.
    let admin = guard.admin_q.as_mut().unwrap();
    let (identity, geometry, max_chunk_bytes) = admin.identify_device(
        bar0_virt,
        doorbell_stride,
        guard.identify_dma.as_mut().unwrap(),
    )?;
    admin.create_io_pair(
        bar0_virt,
        doorbell_stride,
        guard.io_q.as_ref().unwrap(),
        guard.msi.is_some(),
    )?;

    let charge_bytes = arc_charge_bytes::<NvmeNamespaceDevice>().map_err(|_| BlockError::NoMem)?;
    let reservation =
        try_reserve_heap(HeapClass::Device, charge_bytes).map_err(|_| BlockError::NoMem)?;
    let heap_charge = reservation.commit().map_err(|_| BlockError::NoMem)?;

    // Allocate device Arc BEFORE disarming guard (so OOM still triggers full quiescence!).
    let msi_desc = match &guard.msi {
        Some(m) => match m.mode() {
            pcie::MsiMode::MsiX => "MSI-X",
            pcie::MsiMode::Msi => "MSI",
        },
        None => "polling",
    };
    let msi_vec = guard.msi.as_ref().map(|m| m.vector()).unwrap_or(0);

    // Allocate device Arc BEFORE moving any hardware/DMA resources out of `guard`.
    // On OOM, the empty `NvmeNamespaceDevice` drops as a no-op (`online == false`)
    // and `guard` retains full ownership to prove quiescence or quarantine DMA + MMIO.
    let device = Arc::try_new(NvmeNamespaceDevice {
        name: dev_name,
        bdf,
        bar0_virt,
        doorbell_stride,
        max_chunk_bytes,
        cap,
        identity,
        nsid: 1,
        geometry,
        online: AtomicBool::new(false),
        io_state: Mutex::new(NvmeIoState {
            msi: None,
            admin_q: None,
            io_q: None,
            prp_list_dma: None,
            io_bounce_dma: None,
            iommu_attached: false,
        }),
        _heap_charge: heap_charge,
    })
    .map_err(|_| BlockError::NoMem)?;

    // Infallible ownership transfer from `guard` into `device`.
    {
        let mut state = device.io_state.lock();
        state.msi = guard.msi.take();
        state.admin_q = guard.admin_q.take();
        state.io_q = guard.io_q.take();
        state.prp_list_dma = guard.prp_list_dma.take();
        state.io_bounce_dma = guard.io_bounce_dma.take();
        state.iommu_attached = guard.iommu_attached;
    }
    device.online.store(true, Ordering::Release);

    let bar0_mapping = guard.bar0_mapping.take().unwrap();
    // Temporary `identify_dma` is no longer referenced by any in-flight command.
    drop(guard.identify_dma.take());
    guard.disarmed = true;

    klog_always!(
        "      ✓ NVMe {:04x}:{:02x}:{:02x}.{} v{}.{} ({}, vec={:#x}): /dev/{} {} sectors x {}B (chunk={}B)",
        bdf.segment,
        bdf.bus,
        bdf.device,
        bdf.function,
        (vs >> 16) & 0xFFFF,
        (vs >> 8) & 0xFF,
        msi_desc,
        msi_vec,
        dev_name,
        geometry.capacity_sectors(),
        geometry.sector_size(),
        max_chunk_bytes
    );

    Ok(ProbedBlockDevice::new_single_mmio(
        device as Arc<dyn BlockDevice>,
        dev_name,
        bar0_mapping,
    ))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvme_phase_wait_uses_elapsed_time_and_fallback_only_before_clock() {
        static NOW: AtomicU64 = AtomicU64::new(0);
        fn now() -> u64 {
            NOW.load(Ordering::Relaxed)
        }
        let start = || RequestWait::new(Some(now), REQUEST_WAIT_TIMEOUT_NS, NVME_CMD_POLL_LIMIT);
        NOW.store(0, Ordering::Relaxed);
        let mut polls = 0;
        let mut cqe = NvmeCompletionEntry {
            dw0: 0,
            dw1: 0,
            sq_head: 1,
            sq_id: 1,
            cid: 1,
            status: 0,
        };
        let status = wait_for_phase(start(), true, || {
            polls += 1;
            if polls == NVME_CMD_POLL_LIMIT {
                NOW.store(10_000_000_000, Ordering::Relaxed);
            }
            if polls > NVME_CMD_POLL_LIMIT + 4096 {
                cqe.status = 1;
            }
            cqe.status
        });
        assert_eq!(status, Ok(1));
        assert!(polls > NVME_CMD_POLL_LIMIT);
        let mut steps = 0;
        let expired = wait_for_phase(start(), false, || {
            steps += 1;
            NOW.store(40_000_000_000, Ordering::Relaxed);
            cqe.status
        });
        assert_eq!(expired, Err((BlockError::Io, CommandFailure::Timeout)));
        assert_eq!(steps, crate::request_wait::REQUEST_WAIT_CLOCK_CHECK_STRIDE);
        let mut early = 0;
        assert!(wait_for_phase(
            RequestWait::new(None, REQUEST_WAIT_TIMEOUT_NS, 3),
            false,
            || {
                early += 1;
                1
            }
        )
        .is_err());
        assert_eq!(early, 3);
    }

    #[test]
    fn nvme_ready_deadline_follows_cap_and_rejects_controller_fatal() {
        assert_eq!(ready_timeout_ns(0), 500_000_000);
        assert_eq!(ready_timeout_ns((12 << 24) | 0xffff), 6_000_000_000);
        assert_eq!(ready_timeout_ns(255 << 24), 127_500_000_000);
        // An aligned scratch register bank is sufficient for immediate
        // transitions. These tests never map or touch a PCI controller.
        let mut registers = [0u64; 8];
        let bar = registers.as_mut_ptr() as u64;
        NvmeNamespaceDevice::reg_write64(bar, NVME_REG_CAP, 1 << 24);
        assert_eq!(NvmeNamespaceDevice::wait_csts_rdy(bar, false), Ok(()));
        NvmeNamespaceDevice::reg_write32(bar, NVME_REG_CSTS, NVME_CSTS_RDY);
        assert_eq!(NvmeNamespaceDevice::wait_csts_rdy(bar, true), Ok(()));
        NvmeNamespaceDevice::reg_write32(bar, NVME_REG_CSTS, NVME_CSTS_CFS | NVME_CSTS_RDY);
        assert_eq!(
            NvmeNamespaceDevice::wait_csts_rdy(bar, true),
            Err(BlockError::Io)
        );
        // RDY already clear on an enabled, failed controller is not a
        // disable acknowledgment. The reuse path must stop before reset.
        NvmeNamespaceDevice::reg_write32(bar, NVME_REG_CC, NVME_CC_ENABLE);
        NvmeNamespaceDevice::reg_write32(bar, NVME_REG_CSTS, NVME_CSTS_CFS);
        assert_eq!(
            NvmeNamespaceDevice::disable_controller(bar),
            Err(BlockError::Io)
        );
        assert_eq!(
            NvmeNamespaceDevice::reg_read32(bar, NVME_REG_CC),
            NVME_CC_ENABLE
        );
        NvmeNamespaceDevice::reg_write64(bar, NVME_REG_CAP, u64::MAX);
        assert_eq!(
            NvmeNamespaceDevice::wait_csts_rdy(bar, false),
            Err(BlockError::Io)
        );
    }

    #[test]
    fn nvme_sqe_and_cqe_layout_and_status_decoding() {
        let cmd = NvmeSubmissionEntry::rw(NVME_IO_READ, 7, 1, 0x1_0000_0002, 8, 0x2000, 0x3000);
        assert_eq!(cmd.cdw0 & 0xFF, NVME_IO_READ as u32);
        assert_eq!((cmd.cdw0 >> 16) as u16, 7);
        assert_eq!(cmd.nsid, 1);
        assert_eq!(cmd.cdw10, 2);
        assert_eq!(cmd.cdw11, 1);
        assert_eq!(cmd.cdw12, 7); // 0-based NLB

        let ok_cqe = NvmeCompletionEntry {
            dw0: 0,
            dw1: 0,
            sq_head: 1,
            sq_id: 1,
            cid: 7,
            status: 1, // phase=1, status_code=0
        };
        assert!(ok_cqe.phase());
        assert!(ok_cqe.is_success());

        let err_cqe = NvmeCompletionEntry {
            status: (0x02 << 1) | 1,
            ..ok_cqe
        };
        assert!(!err_cqe.is_success());
        assert_eq!(err_cqe.status_code(), 0x02);
    }

    #[test]
    fn nvme_identify_namespace_and_controller_mdts_parsing() {
        let mut page = [0u8; 4096];
        // NSZE = 32768 sectors
        page[0..8].copy_from_slice(&32768u64.to_le_bytes());
        // FLBAS = format index 1
        page[26] = 1;
        // LBAF[1]: MS = 0, LBADS = 12 (4096-byte sectors)
        page[128 + 4 + 2] = 12;

        let geom = parse_identify_namespace(&page).expect("valid identify ns");
        assert_eq!(geom.capacity_sectors, 32768);
        assert_eq!(geom.sector_size, 4096);

        // Non-zero metadata size (MS = 8) rejected.
        page[128 + 4..128 + 6].copy_from_slice(&8u16.to_le_bytes());
        assert_eq!(
            parse_identify_namespace(&page),
            Err(BlockError::NotSupported)
        );
        page[128 + 4..128 + 6].copy_from_slice(&0u16.to_le_bytes());

        // Zero capacity rejected.
        page[0..8].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(parse_identify_namespace(&page), Err(BlockError::Invalid));

        // Unsupported LBADS (< 9) rejected.
        page[0..8].copy_from_slice(&1024u64.to_le_bytes());
        page[128 + 4 + 2] = 8;
        assert_eq!(
            parse_identify_namespace(&page),
            Err(BlockError::NotSupported)
        );

        // Controller MDTS parsing: 0 = unlimited, 2 = 16 KiB (2^2 * 4 KiB).
        let mut ctrl = [0u8; 4096];
        assert_eq!(parse_identify_controller_mdts(&ctrl), None);
        ctrl[77] = 2;
        assert_eq!(parse_identify_controller_mdts(&ctrl), Some(16384));

        // Live recovery identity checks must fail closed on all-zero namespace
        // identity (NGUID/EUI-64), blank controller serial, or missing
        // NSFEAT.UIDREUSE non-reuse guarantee.
        let mut valid_serial = [b' '; 20];
        valid_serial[..6].copy_from_slice(b"SN1234");
        let mut valid_ns = [0u8; 24];
        valid_ns[0] = 0xAB; // NGUID non-zero

        let no_ns_id = NvmeIdentity {
            serial: valid_serial,
            namespace: [0u8; 24],
            uid_no_reuse: true,
        };
        assert!(!no_ns_id.supports_live_recovery());
        assert!(!no_ns_id.matches_for_recovery(&no_ns_id));

        let reusable_id = NvmeIdentity {
            serial: valid_serial,
            namespace: valid_ns,
            uid_no_reuse: false,
        };
        assert!(!reusable_id.supports_live_recovery());
        assert!(!reusable_id.matches_for_recovery(&reusable_id));

        let blank_serial = NvmeIdentity {
            serial: [b' '; 20],
            namespace: valid_ns,
            uid_no_reuse: true,
        };
        assert!(!blank_serial.supports_live_recovery());
        assert!(!blank_serial.matches_for_recovery(&blank_serial));

        let zero_serial = NvmeIdentity {
            serial: [0u8; 20],
            namespace: valid_ns,
            uid_no_reuse: true,
        };
        assert!(!zero_serial.supports_live_recovery());

        let valid = NvmeIdentity {
            serial: valid_serial,
            namespace: valid_ns,
            uid_no_reuse: true,
        };
        assert!(valid.supports_live_recovery());
        assert!(valid.matches_for_recovery(&valid));
        assert!(!valid.matches_for_recovery(&reusable_id));

        let mut eui64_only = NvmeIdentity {
            serial: valid_serial,
            namespace: [0u8; 24],
            uid_no_reuse: true,
        };
        eui64_only.namespace[23] = 0x01; // EUI-64 non-zero
        assert!(eui64_only.supports_live_recovery());
        assert!(eui64_only.matches_for_recovery(&eui64_only));
        assert!(!valid.matches_for_recovery(&eui64_only));
    }

    #[test]
    fn nvme_prp_plan_single_double_list_and_overflow() {
        let mut prp_list = [0u64; 512];

        assert_eq!(
            build_prp_plan(0x10_0000, 4096, &mut prp_list, 0x20_0000).unwrap(),
            (0x10_0000, 0)
        );
        assert_eq!(
            build_prp_plan(0x10_0000, 8192, &mut prp_list, 0x20_0000).unwrap(),
            (0x10_0000, 0x10_1000)
        );
        assert_eq!(
            build_prp_plan(0x10_0000, 16384, &mut prp_list, 0x20_0000).unwrap(),
            (0x10_0000, 0x20_0000)
        );
        assert_eq!(prp_list[0], 0x10_1000);
        assert_eq!(prp_list[1], 0x10_2000);
        assert_eq!(prp_list[2], 0x10_3000);

        // Unaligned IOVA and huge usize::MAX byte_len rejected without overflow.
        assert_eq!(
            build_prp_plan(0x10_0100, 4096, &mut prp_list, 0x20_0000),
            Err(BlockError::Invalid)
        );
        assert_eq!(
            build_prp_plan(0x10_0000, usize::MAX, &mut prp_list, 0x20_0000),
            Err(BlockError::TooLarge)
        );
    }
}
