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
use alloc::vec::Vec;
use core::mem::size_of;
use core::ptr::{self, read_volatile, write_volatile};
use core::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicU8, Ordering};
use iommu::IommuError;
use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};
use mm::{arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass};
use spin::Mutex;

use crate::pcie::{
    self, MsiAllocation, PciBdf, PCI_REG_CLASS_REV, PCI_REG_HEADER_TYPE, PCI_REG_SECONDARY_BUS,
    PCI_REG_VENDOR_ID,
};
use crate::request_wait::{
    can_sleep_for_io, current_cpu_id, io_wake_epoch, online_cpu_count,
    signal_io_wake_range_from_irq, wait_io_since, wake_io_waiters, IoWaitMode, RequestWait,
    IO_SLEEP_QUANTUM_NS, NVME_WAIT_CHANNEL_BASE, REQUEST_WAIT_TIMEOUT_NS,
};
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

/// Maximum per-CPU I/O submission/completion queue pairs created per controller.
/// Bounded to 8 so wait channels `NVME_WAIT_CHANNEL_BASE + 0..8` fit comfortably
/// within the 16 kernel block I/O waitqueue channels.
const NVME_MAX_IO_QUEUES: usize = 8;

/// Contiguous DMA staging buffer size cap per command (64 KiB = 16 pages).
const NVME_IO_BOUNCE_BYTES: usize = 64 * 1024;

/// Persistent DMA bounce-pool capacities (active in both Legacy and IOMMU modes).
const NVME_POOL_DATA_4K_SLOTS: usize = 16;
const NVME_POOL_DATA_64K_SLOTS: usize = 4;
const NVME_POOL_PRP_4K_SLOTS: usize = 4;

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
pub const NVME_ADMIN_SET_FEATURES: u8 = 0x09;

// Set Features Feature Identifiers (NVMe 1.4 §5.21.1)
pub const NVME_FEAT_NUMBER_OF_QUEUES: u32 = 0x07;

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
    // Hard-IRQ safe wakeup: latch wait channels lock-free and raise
    // `SoftirqVec::Block` to wake any sleeping waiters without taking locks.
    signal_io_wake_range_from_irq(NVME_WAIT_CHANNEL_BASE, NVME_MAX_IO_QUEUES);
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

    pub const fn set_features_num_queues(cid: u16, requested_queues: u16) -> Self {
        let mut cmd = Self::new(NVME_ADMIN_SET_FEATURES, cid, 0);
        let zero_based = requested_queues.saturating_sub(1) as u32;
        cmd.cdw10 = NVME_FEAT_NUMBER_OF_QUEUES;
        // Bits 15:0 = NSQR (0-based), Bits 31:16 = NCQR (0-based) (NVMe 1.4 §5.21.1.7).
        cmd.cdw11 = (zero_based << 16) | zero_based;
        cmd
    }

    pub const fn flush(cid: u16, nsid: u32) -> Self {
        Self::new(NVME_IO_FLUSH, cid, nsid)
    }
}

/// Decode `Set Features (Number of Queues)` CQE `DW0` (0-based `NSQA` in `[15:0]`,
/// `NCQA` in `[31:16]`) clamped to `[1, requested]`.
pub fn parse_set_features_num_queues(dw0: u32, requested: usize) -> usize {
    let nsqa = ((dw0 & 0xFFFF) as usize).saturating_add(1);
    let ncqa = (((dw0 >> 16) & 0xFFFF) as usize).saturating_add(1);
    nsqa.min(ncqa).min(requested).max(1)
}

/// Compute the maximum number of I/O queue pairs (QID `1..=N`) whose SQ and CQ
/// doorbells fit inside `map_len` bytes of BAR0 MMIO space, capped at
/// `NVME_MAX_IO_QUEUES`.
pub fn max_doorbell_io_queues(map_len: usize, doorbell_stride: usize) -> usize {
    if doorbell_stride == 0 || map_len <= NVME_REG_DOORBELL_BASE {
        return 0;
    }
    let mut supported = 0usize;
    for qid in 1..=NVME_MAX_IO_QUEUES {
        let cq_db_end = NVME_REG_DOORBELL_BASE
            .checked_add((2 * qid + 1).saturating_mul(doorbell_stride))
            .and_then(|o| o.checked_add(4));
        match cq_db_end {
            Some(end) if end <= map_len => supported = qid,
            _ => break,
        }
    }
    supported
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
        // SAFETY: exclusive ownership under controller_lock and CSTS.RDY == 0.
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

    /// Request `requested` I/O SQ/CQ pairs via `Set Features (Number of Queues)`
    /// (FID `0x07`). If the controller cleanly rejects the command with a
    /// completion error, fall back to a single I/O queue pair (`Ok(1)`).
    fn set_features_num_queues(
        &mut self,
        bar: u64,
        stride: usize,
        requested: usize,
    ) -> Result<usize, BlockError> {
        let clamped = requested.clamp(1, NVME_MAX_IO_QUEUES);
        let cmd = NvmeSubmissionEntry::set_features_num_queues(self.alloc_cid(), clamped as u16);
        match self.submit_and_wait(bar, stride, cmd) {
            Ok(cqe) => Ok(parse_set_features_num_queues(cqe.dw0, clamped)),
            Err((_, CommandFailure::Completed)) => Ok(1),
            Err((err, _)) => Err(err),
        }
    }

    fn create_io_pair(
        &mut self,
        bar: u64,
        stride: usize,
        io: &NvmeIoQueue,
        irq_enable: bool,
    ) -> Result<(), BlockError> {
        let (sq_iova, cq_iova) = io.ring_iovas()?;
        let cq = NvmeSubmissionEntry::create_io_cq(
            self.alloc_cid(),
            io.qid,
            io.depth,
            cq_iova,
            0,
            irq_enable,
        );
        self.submit_and_wait(bar, stride, cq)
            .map_err(|(err, _)| err)?;
        let sq =
            NvmeSubmissionEntry::create_io_sq(self.alloc_cid(), io.qid, io.depth, io.qid, sq_iova);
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

// ============================================================================
// Multi-In-Flight Per-CID I/O Queue & Persistent DMA Pool
// ============================================================================

const NVME_CID_SLOT_MASK: u16 = 0x003F;

const NVME_SLOT_FREE: u8 = 0;
const NVME_SLOT_IN_FLIGHT: u8 = 1;
const NVME_SLOT_COMPLETED: u8 = 2;

/// Encode `(slot, tag)` into a 16-bit NVMe Command Identifier:
/// low 6 bits carry the O(1) slot index (`0..63`), upper 10 bits carry a
/// non-zero monotonic sequence tag to reject stale/ABA or fabricated CQEs.
#[inline]
pub(crate) const fn encode_cid(slot: usize, tag: u16) -> u16 {
    let masked_tag = tag & 0x03FF;
    let non_zero_tag = if masked_tag == 0 { 1 } else { masked_tag };
    (non_zero_tag << 6) | ((slot as u16) & NVME_CID_SLOT_MASK)
}

#[inline]
pub(crate) const fn decode_cid_slot(cid: u16) -> usize {
    (cid & NVME_CID_SLOT_MASK) as usize
}

/// Volatile zero-scrub helper preventing compiler dead-store elimination.
#[inline]
unsafe fn scrub_volatile_zero(ptr: *mut u8, len: usize) {
    let mut i = 0usize;
    while i < len {
        write_volatile(ptr.add(i), 0);
        i += 1;
    }
    fence(Ordering::SeqCst);
}

trait NvmePoolDmaBuf: Send {
    fn iova(&self) -> u64;
    fn virt_ptr(&self) -> *mut u8;
    fn size(&self) -> usize;
    fn is_iommu_mapped(&self) -> bool;
    fn domain_id(&self) -> DomainId;
    fn scrub_all(&self);
}

impl NvmePoolDmaBuf for DmaBuffer {
    #[inline]
    fn iova(&self) -> u64 {
        DmaBuffer::iova(self)
    }

    #[inline]
    fn virt_ptr(&self) -> *mut u8 {
        DmaBuffer::virt_ptr(self)
    }

    #[inline]
    fn size(&self) -> usize {
        DmaBuffer::size(self)
    }

    #[inline]
    fn is_iommu_mapped(&self) -> bool {
        DmaBuffer::is_iommu_mapped(self)
    }

    #[inline]
    fn domain_id(&self) -> DomainId {
        DmaBuffer::domain_id(self)
    }

    #[inline]
    fn scrub_all(&self) {
        // SAFETY: Buffer is exclusively owned and detached from hardware before scrub.
        unsafe { scrub_volatile_zero(self.virt_ptr(), self.size()) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvmeDmaPoolMode {
    Legacy,
    IommuActive,
    Bypass,
}

#[inline]
fn current_nvme_dma_pool_mode() -> NvmeDmaPoolMode {
    if mm::dma::is_iommu_enabled() {
        NvmeDmaPoolMode::IommuActive
    } else if mm::dma::is_iommu_legacy() {
        NvmeDmaPoolMode::Legacy
    } else {
        NvmeDmaPoolMode::Bypass
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvmeBufKind {
    /// Read bounce buffer: controller DMA-writes sector data -> `FromDevice` (RW in IOMMU).
    ReadData,
    /// Write bounce buffer: controller only DMA-reads sector data -> `ToDevice` (RO in IOMMU).
    WriteData,
    /// PRP list page: controller only DMA-reads PRP entries -> `ToDevice` (RO in IOMMU).
    PrpList,
}

impl NvmeBufKind {
    #[inline]
    const fn dma_direction(self) -> DmaDirection {
        match self {
            Self::ReadData => DmaDirection::FromDevice,
            Self::WriteData | Self::PrpList => DmaDirection::ToDevice,
        }
    }
}

/// Bounded persistent DMA bounce/PRP buffer pool active in BOTH Legacy and
/// IOMMU-active modes. Buffers are segregated by transfer direction (`ReadData`
/// `FromDevice` vs `WriteData`/`PrpList` `ToDevice`) and verified against this
/// controller's isolated `dma_domain`, so a read-only `ToDevice` write page can
/// never be handed to a read DMA (causing a VT-d write fault) and a writable
/// `FromDevice` page can never weaken outbound write isolation. Buffers are
/// scrubbed outside locks before returning to the pool, so read commands need
/// no redundant pre-DMA zeroing and concurrent in-flight commands each own
/// independent DMA staging pages.
struct NvmeDmaPool<B> {
    dma_domain: DomainId,
    mode_iommu: bool,
    quarantined: bool,
    read_4k: [Option<B>; NVME_POOL_DATA_4K_SLOTS],
    read_64k: [Option<B>; NVME_POOL_DATA_64K_SLOTS],
    write_4k: [Option<B>; NVME_POOL_DATA_4K_SLOTS],
    write_64k: [Option<B>; NVME_POOL_DATA_64K_SLOTS],
    prp_4k: [Option<B>; NVME_POOL_PRP_4K_SLOTS],
}

impl<B: NvmePoolDmaBuf> NvmeDmaPool<B> {
    const fn new(dma_domain: DomainId) -> Self {
        Self {
            dma_domain,
            mode_iommu: false,
            quarantined: false,
            read_4k: [const { None }; NVME_POOL_DATA_4K_SLOTS],
            read_64k: [const { None }; NVME_POOL_DATA_64K_SLOTS],
            write_4k: [const { None }; NVME_POOL_DATA_4K_SLOTS],
            write_64k: [const { None }; NVME_POOL_DATA_64K_SLOTS],
            prp_4k: [const { None }; NVME_POOL_PRP_4K_SLOTS],
        }
    }

    fn clear(&mut self) {
        if self.quarantined {
            self.quarantine();
            return;
        }
        for slot in &mut self.read_4k {
            *slot = None;
        }
        for slot in &mut self.read_64k {
            *slot = None;
        }
        for slot in &mut self.write_4k {
            *slot = None;
        }
        for slot in &mut self.write_64k {
            *slot = None;
        }
        for slot in &mut self.prp_4k {
            *slot = None;
        }
    }

    fn quarantine(&mut self) {
        self.quarantined = true;
        for slot in &mut self.read_4k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.read_64k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.write_4k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.write_64k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.prp_4k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
    }

    fn try_pop(&mut self, mode: NvmeDmaPoolMode, size: usize, kind: NvmeBufKind) -> Option<B> {
        if self.quarantined {
            return None;
        }
        let want_iommu = match mode {
            NvmeDmaPoolMode::Legacy => false,
            NvmeDmaPoolMode::IommuActive => true,
            NvmeDmaPoolMode::Bypass => {
                self.clear();
                return None;
            }
        };
        if self.mode_iommu != want_iommu {
            self.clear();
            self.mode_iommu = want_iommu;
        }
        let tier: &mut [Option<B>] = match kind {
            NvmeBufKind::PrpList if size <= NVME_PAGE_SIZE => &mut self.prp_4k,
            NvmeBufKind::ReadData if size <= NVME_PAGE_SIZE => &mut self.read_4k,
            NvmeBufKind::ReadData if size <= NVME_IO_BOUNCE_BYTES => &mut self.read_64k,
            NvmeBufKind::WriteData if size <= NVME_PAGE_SIZE => &mut self.write_4k,
            NvmeBufKind::WriteData if size <= NVME_IO_BOUNCE_BYTES => &mut self.write_64k,
            _ => return None,
        };
        for slot in tier.iter_mut() {
            if let Some(buf) = slot.take() {
                let domain_ok = !want_iommu || buf.domain_id() == self.dma_domain;
                if buf.is_iommu_mapped() == want_iommu && domain_ok && buf.size() >= size {
                    return Some(buf);
                }
                drop(buf);
            }
        }
        None
    }

    fn can_accept(
        &self,
        mode: NvmeDmaPoolMode,
        buf_size: usize,
        buf_iommu: bool,
        buf_domain: DomainId,
        kind: NvmeBufKind,
    ) -> bool {
        if self.quarantined {
            return false;
        }
        let want_iommu = match mode {
            NvmeDmaPoolMode::Legacy => false,
            NvmeDmaPoolMode::IommuActive => true,
            NvmeDmaPoolMode::Bypass => return false,
        };
        if buf_iommu != want_iommu || (want_iommu && buf_domain != self.dma_domain) {
            return false;
        }
        match kind {
            NvmeBufKind::PrpList if buf_size == NVME_PAGE_SIZE => {
                self.prp_4k.iter().any(Option::is_none)
            }
            NvmeBufKind::ReadData if buf_size == NVME_PAGE_SIZE => {
                self.read_4k.iter().any(Option::is_none)
            }
            NvmeBufKind::ReadData if buf_size == NVME_IO_BOUNCE_BYTES => {
                self.read_64k.iter().any(Option::is_none)
            }
            NvmeBufKind::WriteData if buf_size == NVME_PAGE_SIZE => {
                self.write_4k.iter().any(Option::is_none)
            }
            NvmeBufKind::WriteData if buf_size == NVME_IO_BOUNCE_BYTES => {
                self.write_64k.iter().any(Option::is_none)
            }
            _ => false,
        }
    }

    fn push_scrubbed(&mut self, mode: NvmeDmaPoolMode, buf: B, kind: NvmeBufKind) {
        if self.quarantined {
            core::mem::forget(buf);
            return;
        }
        let want_iommu = match mode {
            NvmeDmaPoolMode::Legacy => false,
            NvmeDmaPoolMode::IommuActive => true,
            NvmeDmaPoolMode::Bypass => {
                drop(buf);
                return;
            }
        };
        if buf.is_iommu_mapped() != want_iommu || (want_iommu && buf.domain_id() != self.dma_domain)
        {
            drop(buf);
            return;
        }
        if self.mode_iommu != want_iommu {
            self.clear();
            self.mode_iommu = want_iommu;
        }
        let tier: Option<&mut [Option<B>]> = match kind {
            NvmeBufKind::PrpList if buf.size() == NVME_PAGE_SIZE => Some(&mut self.prp_4k),
            NvmeBufKind::ReadData if buf.size() == NVME_PAGE_SIZE => Some(&mut self.read_4k),
            NvmeBufKind::ReadData if buf.size() == NVME_IO_BOUNCE_BYTES => Some(&mut self.read_64k),
            NvmeBufKind::WriteData if buf.size() == NVME_PAGE_SIZE => Some(&mut self.write_4k),
            NvmeBufKind::WriteData if buf.size() == NVME_IO_BOUNCE_BYTES => {
                Some(&mut self.write_64k)
            }
            _ => None,
        };
        if let Some(slots) = tier {
            for slot in slots.iter_mut() {
                if slot.is_none() {
                    *slot = Some(buf);
                    return;
                }
            }
        }
        drop(buf);
    }
}

#[derive(Clone, Copy, Default)]
struct NvmeSlotMeta {
    expected_cid: u16,
    tag: u16,
    in_use: bool,
    completed: bool,
    cqe: NvmeCompletionEntry,
}

struct NvmeIoQueueInner {
    qid: u16,
    depth: u16,
    sq_base: *mut NvmeSubmissionEntry,
    cq_base: *const NvmeCompletionEntry,
    sq_db: *mut u32,
    cq_db: *mut u32,
    sq_dma: Option<DmaBuffer>,
    cq_dma: Option<DmaBuffer>,
    sq_tail: u16,
    sq_head: u16,
    cq_head: u16,
    cq_phase: bool,
    in_flight: usize,
    fatal: bool,
    slots: [NvmeSlotMeta; NVME_DESIRED_QUEUE_DEPTH],
}

// SAFETY: Access to raw SQ/CQ/doorbell pointers is serialized by `NvmeIoQueue::inner`.
unsafe impl Send for NvmeIoQueueInner {}

/// Multi-in-flight NVMe I/O submission/completion queue pair.
///
/// Holds `inner` ONLY while claiming a CID slot, writing the 64-byte SQE, and
/// ringing the SQ doorbell (or briefly reaping a batch of ready CQEs and
/// ringing the CQ head doorbell once). The lock is NEVER held across device
/// waits, allowing up to `depth - 1` concurrent out-of-order commands per queue.
struct NvmeIoQueue {
    qid: u16,
    depth: u16,
    wait_channel: u64,
    queue_epoch: AtomicU64,
    slot_states: [AtomicU8; NVME_DESIRED_QUEUE_DEPTH],
    inner: Mutex<NvmeIoQueueInner>,
}

// SAFETY: All interior state is guarded by `Mutex` or atomic operations.
unsafe impl Send for NvmeIoQueue {}
unsafe impl Sync for NvmeIoQueue {}

impl NvmeIoQueue {
    fn empty(qid: u16, depth: u16, wait_channel: u64) -> Self {
        Self {
            qid,
            depth,
            wait_channel,
            queue_epoch: AtomicU64::new(0),
            slot_states: [const { AtomicU8::new(NVME_SLOT_FREE) }; NVME_DESIRED_QUEUE_DEPTH],
            inner: Mutex::new(NvmeIoQueueInner {
                qid,
                depth,
                sq_base: ptr::null_mut(),
                cq_base: ptr::null(),
                sq_db: ptr::null_mut(),
                cq_db: ptr::null_mut(),
                sq_dma: None,
                cq_dma: None,
                sq_tail: 0,
                sq_head: 0,
                cq_head: 0,
                cq_phase: true,
                in_flight: 0,
                fatal: false,
                slots: [NvmeSlotMeta::default(); NVME_DESIRED_QUEUE_DEPTH],
            }),
        }
    }

    fn try_new(
        qid: u16,
        depth: u16,
        dma_domain: DomainId,
        bar0_virt: u64,
        doorbell_stride: usize,
        wait_channel: u64,
    ) -> Result<Self, BlockError> {
        let sq_bytes = (depth as usize)
            .checked_mul(size_of::<NvmeSubmissionEntry>())
            .ok_or(BlockError::Invalid)?;
        let cq_bytes = (depth as usize)
            .checked_mul(size_of::<NvmeCompletionEntry>())
            .ok_or(BlockError::Invalid)?;
        if qid == 0
            || depth < 2
            || (depth as usize) > NVME_DESIRED_QUEUE_DEPTH
            || sq_bytes > NVME_PAGE_SIZE
            || cq_bytes > NVME_PAGE_SIZE
        {
            return Err(BlockError::Invalid);
        }
        let sq_db = bar0_virt
            .checked_add(NVME_REG_DOORBELL_BASE as u64)
            .and_then(|base| base.checked_add(((2 * qid as usize) * doorbell_stride) as u64))
            .ok_or(BlockError::Invalid)? as *mut u32;
        let cq_db = bar0_virt
            .checked_add(NVME_REG_DOORBELL_BASE as u64)
            .and_then(|base| base.checked_add(((2 * qid as usize + 1) * doorbell_stride) as u64))
            .ok_or(BlockError::Invalid)? as *mut u32;
        // SQ: host writes commands, controller only reads -> ToDevice (RO in IOMMU).
        // CQ: controller writes completion entries -> FromDevice.
        let sq_dma =
            alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::ToDevice)
                .map_err(|_| BlockError::NoMem)?;
        let cq_dma =
            alloc_dma_buffer_for_domain(dma_domain, NVME_PAGE_SIZE, DmaDirection::FromDevice)
                .map_err(|_| BlockError::NoMem)?;
        let sq_base = sq_dma.virt_ptr() as *mut NvmeSubmissionEntry;
        let cq_base = cq_dma.virt_ptr() as *const NvmeCompletionEntry;
        Ok(Self {
            qid,
            depth,
            wait_channel,
            queue_epoch: AtomicU64::new(0),
            slot_states: [const { AtomicU8::new(NVME_SLOT_FREE) }; NVME_DESIRED_QUEUE_DEPTH],
            inner: Mutex::new(NvmeIoQueueInner {
                qid,
                depth,
                sq_base,
                cq_base,
                sq_db,
                cq_db,
                sq_dma: Some(sq_dma),
                cq_dma: Some(cq_dma),
                sq_tail: 0,
                sq_head: 0,
                cq_head: 0,
                cq_phase: true,
                in_flight: 0,
                fatal: false,
                slots: [NvmeSlotMeta::default(); NVME_DESIRED_QUEUE_DEPTH],
            }),
        })
    }

    #[cfg(test)]
    unsafe fn new_for_test(
        qid: u16,
        depth: u16,
        sq_base: *mut NvmeSubmissionEntry,
        cq_base: *const NvmeCompletionEntry,
        sq_db: *mut u32,
        cq_db: *mut u32,
        wait_channel: u64,
    ) -> Self {
        Self {
            qid,
            depth,
            wait_channel,
            queue_epoch: AtomicU64::new(0),
            slot_states: [const { AtomicU8::new(NVME_SLOT_FREE) }; NVME_DESIRED_QUEUE_DEPTH],
            inner: Mutex::new(NvmeIoQueueInner {
                qid,
                depth,
                sq_base,
                cq_base,
                sq_db,
                cq_db,
                sq_dma: None,
                cq_dma: None,
                sq_tail: 0,
                sq_head: 0,
                cq_head: 0,
                cq_phase: true,
                in_flight: 0,
                fatal: false,
                slots: [NvmeSlotMeta::default(); NVME_DESIRED_QUEUE_DEPTH],
            }),
        }
    }

    /// Infallibly transfer owned DMA rings and doorbell pointers from a probe
    /// guard queue into the published device queue.
    fn take_backing_from(&self, src: &Self) {
        let mut s = src.inner.lock();
        let mut d = self.inner.lock();
        d.sq_base = s.sq_base;
        d.cq_base = s.cq_base;
        d.sq_db = s.sq_db;
        d.cq_db = s.cq_db;
        d.sq_dma = s.sq_dma.take();
        d.cq_dma = s.cq_dma.take();
        s.sq_base = ptr::null_mut();
        s.cq_base = ptr::null();
    }

    fn ring_iovas(&self) -> Result<(u64, u64), BlockError> {
        let inner = self.inner.lock();
        let sq = inner.sq_dma.as_ref().ok_or(BlockError::Offline)?.iova();
        let cq = inner.cq_dma.as_ref().ok_or(BlockError::Offline)?.iova();
        Ok((sq, cq))
    }

    #[inline]
    fn bump_epoch(&self) {
        let _ = self
            .queue_epoch
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |e| {
                Some(e.wrapping_add(1))
            });
    }

    /// Reset ring memory and software slot state ONLY after `CSTS.RDY == 0`
    /// has been proven and all concurrent submitters/reapers are fenced out.
    fn reset_disabled(&self) {
        let mut inner = self.inner.lock();
        if let Some(ref sq_dma) = inner.sq_dma {
            // SAFETY: controller disabled (`CSTS.RDY == 0`) and queue locked.
            unsafe { ptr::write_bytes(sq_dma.virt_ptr(), 0, NVME_PAGE_SIZE) };
        }
        if let Some(ref cq_dma) = inner.cq_dma {
            // SAFETY: controller disabled (`CSTS.RDY == 0`) and queue locked.
            unsafe { ptr::write_bytes(cq_dma.virt_ptr(), 0, NVME_PAGE_SIZE) };
        }
        inner.sq_tail = 0;
        inner.sq_head = 0;
        inner.cq_head = 0;
        inner.cq_phase = true;
        inner.in_flight = 0;
        inner.fatal = false;
        for (idx, slot) in inner.slots.iter_mut().enumerate() {
            slot.in_use = false;
            slot.completed = false;
            slot.expected_cid = 0;
            self.slot_states[idx].store(NVME_SLOT_FREE, Ordering::Release);
        }
        self.bump_epoch();
    }

    /// Drop SQ/CQ DMA ring buffers after full hardware quiescence
    /// (`CSTS.RDY == 0` and PCI MSE/BME disabled) is proven so the isolated
    /// IOMMU domain reaches `mapping_count() == 0` before `detach_device`.
    fn release_disabled(&self) {
        let mut inner = self.inner.lock();
        inner.sq_base = ptr::null_mut();
        inner.cq_base = ptr::null();
        drop(inner.sq_dma.take());
        drop(inner.cq_dma.take());
        inner.sq_tail = 0;
        inner.sq_head = 0;
        inner.cq_head = 0;
        inner.cq_phase = true;
        inner.in_flight = 0;
        inner.fatal = true;
        for (idx, slot) in inner.slots.iter_mut().enumerate() {
            slot.in_use = false;
            slot.completed = false;
            slot.expected_cid = 0;
            self.slot_states[idx].store(NVME_SLOT_FREE, Ordering::Release);
        }
        self.bump_epoch();
    }

    /// Mark queue dead and quarantine its SQ/CQ DMA pages permanently when
    /// controller quiescence cannot be proven.
    fn quarantine(&self) {
        let mut inner = self.inner.lock();
        inner.fatal = true;
        if let Some(sq) = inner.sq_dma.take() {
            core::mem::forget(sq);
        }
        if let Some(cq) = inner.cq_dma.take() {
            core::mem::forget(cq);
        }
        inner.sq_base = ptr::null_mut();
        inner.cq_base = ptr::null();
        self.bump_epoch();
    }

    /// Reap all currently ready CQEs in one batch, writing the CQ head doorbell
    /// once at the end. Supports arbitrary out-of-order completion across all
    /// in-flight CIDs on this queue.
    fn drain_cq_locked(&self, inner: &mut NvmeIoQueueInner) -> (usize, bool) {
        if inner.fatal || inner.cq_base.is_null() {
            return (0, inner.fatal);
        }
        let depth = inner.depth as usize;
        let mut reaped = 0usize;
        let mut completed_live = 0usize;

        while reaped < depth {
            let cq_idx = inner.cq_head as usize;
            // SAFETY: `cq_idx < depth <= 64` within the mapped 4 KiB CQ page.
            let cq_ptr = unsafe { inner.cq_base.add(cq_idx) };
            let status_ptr = unsafe { ptr::addr_of!((*cq_ptr).status) };
            // Strict NVMe 1.4 §4.6 phase-first volatile load before Acquire fence.
            let observed_status = unsafe { read_volatile(status_ptr) };
            if ((observed_status & 1) != 0) != inner.cq_phase {
                break;
            }
            fence(Ordering::Acquire);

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

            inner.cq_head += 1;
            if inner.cq_head >= inner.depth {
                inner.cq_head = 0;
                inner.cq_phase = !inner.cq_phase;
            }
            reaped += 1;

            let slot_idx = decode_cid_slot(cqe.cid);
            if cqe.sq_head >= inner.depth
                || cqe.sq_id != inner.qid
                || slot_idx >= depth
                || !inner.slots[slot_idx].in_use
                || inner.slots[slot_idx].completed
                || inner.slots[slot_idx].expected_cid != cqe.cid
            {
                inner.fatal = true;
                break;
            }
            inner.sq_head = cqe.sq_head;

            inner.slots[slot_idx].cqe = cqe;
            inner.slots[slot_idx].completed = true;
            // Command completed in hardware; decrement hardware-active count
            // immediately so free slots are not starved behind parked sleepers.
            inner.in_flight = inner.in_flight.saturating_sub(1);
            self.slot_states[slot_idx].store(NVME_SLOT_COMPLETED, Ordering::Release);
            completed_live += 1;
        }

        if reaped > 0 && !inner.cq_db.is_null() {
            // Single CQ head doorbell write for the entire reaped batch.
            unsafe { write_volatile(inner.cq_db, inner.cq_head as u32) };
        }

        (completed_live, inner.fatal)
    }

    /// Reap ready CQEs without holding `self.inner` across waitqueue wakeups.
    fn drain_cq(&self, blocking: bool, resetting: &AtomicBool) -> (usize, bool) {
        let (completed, fatal) = if blocking {
            let mut inner = self.inner.lock();
            if resetting.load(Ordering::Acquire) {
                return (0, inner.fatal);
            }
            self.drain_cq_locked(&mut inner)
        } else if let Some(mut inner) = self.inner.try_lock() {
            if resetting.load(Ordering::Acquire) {
                return (0, inner.fatal);
            }
            self.drain_cq_locked(&mut inner)
        } else {
            return (0, false);
        };
        if completed > 0 || fatal {
            wake_io_waiters(self.wait_channel);
        }
        (completed, fatal)
    }

    fn harvest_completed_slot(
        &self,
        slot_idx: usize,
        expected_cid: u16,
        submit_epoch: u64,
        submit_gen: u64,
        online: &AtomicBool,
    ) -> Option<Result<NvmeCompletionEntry, (BlockError, CommandFailure, u64)>> {
        let mut inner = self.inner.lock();
        if self.queue_epoch.load(Ordering::Acquire) != submit_epoch {
            let err = if online.load(Ordering::Acquire) {
                BlockError::Io
            } else {
                BlockError::Offline
            };
            return Some(Err((err, CommandFailure::Completed, submit_gen)));
        }
        let slot = &mut inner.slots[slot_idx];
        if !slot.in_use || !slot.completed || slot.expected_cid != expected_cid {
            return None;
        }
        let cqe = slot.cqe;
        slot.in_use = false;
        slot.completed = false;
        slot.expected_cid = 0;
        self.slot_states[slot_idx].store(NVME_SLOT_FREE, Ordering::Release);
        drop(inner);
        // Wake any submitter waiting for a queue slot to open.
        wake_io_waiters(self.wait_channel);
        if cqe.is_success() {
            Some(Ok(cqe))
        } else {
            Some(Err((BlockError::Io, CommandFailure::Completed, submit_gen)))
        }
    }

    /// Submit one NVMe I/O command and wait for its completion WITHOUT holding
    /// `self.inner` across the wait so up to `depth - 1` concurrent commands
    /// run in flight and complete out of order.
    ///
    /// Captures `recovery_gen` strictly inside `self.inner.lock()` after
    /// verifying `!resetting` so any ambiguous failure reports the exact
    /// controller generation in which the command was submitted (never a stale
    /// pre-recovery generation that could skip quiescence and UAF live DMA).
    fn submit_and_wait(
        &self,
        online: &AtomicBool,
        resetting: &AtomicBool,
        recovery_gen: &AtomicU64,
        wait_mode: IoWaitMode,
        make_cmd: impl FnOnce(u16) -> NvmeSubmissionEntry,
    ) -> Result<NvmeCompletionEntry, (BlockError, CommandFailure, u64)> {
        let mut submit_wait =
            RequestWait::with_deadline(REQUEST_WAIT_TIMEOUT_NS, NVME_CMD_POLL_LIMIT);
        let mut make_cmd = Some(make_cmd);

        // Phase 1: Claim a free CID slot, write SQE, ring SQ doorbell, then RELEASE `inner`.
        let (slot_idx, cid, submit_epoch, submit_gen) = loop {
            if !online.load(Ordering::Acquire) {
                return Err((
                    BlockError::Offline,
                    CommandFailure::Completed,
                    recovery_gen.load(Ordering::Acquire),
                ));
            }
            if resetting.load(Ordering::Acquire) {
                if !submit_wait.spend() {
                    return Err((
                        BlockError::Io,
                        CommandFailure::Completed,
                        recovery_gen.load(Ordering::Acquire),
                    ));
                }
                if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                    let epoch = io_wake_epoch(self.wait_channel);
                    if resetting.load(Ordering::Acquire) && online.load(Ordering::Acquire) {
                        if submit_wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS) {
                            let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                        }
                        if !submit_wait.check_clock_now() {
                            return Err((
                                BlockError::Io,
                                CommandFailure::Completed,
                                recovery_gen.load(Ordering::Acquire),
                            ));
                        }
                    }
                } else {
                    core::hint::spin_loop();
                }
                continue;
            }

            let wake_after = {
                let mut inner = self.inner.lock();
                if !online.load(Ordering::Acquire) || inner.sq_base.is_null() {
                    return Err((
                        BlockError::Offline,
                        CommandFailure::Completed,
                        recovery_gen.load(Ordering::Acquire),
                    ));
                }
                if resetting.load(Ordering::Acquire) {
                    false
                } else if inner.fatal {
                    let gen = recovery_gen.load(Ordering::Acquire);
                    return Err((BlockError::Io, CommandFailure::UnexpectedCompletion, gen));
                } else {
                    let submit_gen = recovery_gen.load(Ordering::Acquire);
                    let depth = inner.depth as usize;
                    let max_inflight = depth.saturating_sub(1);
                    let mut reaped_any = false;
                    let sq_next = (inner.sq_tail + 1) % inner.depth;
                    if inner.in_flight >= max_inflight || sq_next == inner.sq_head {
                        let (c, fatal) = self.drain_cq_locked(&mut inner);
                        reaped_any = c > 0;
                        if fatal {
                            drop(inner);
                            wake_io_waiters(self.wait_channel);
                            return Err((
                                BlockError::Io,
                                CommandFailure::UnexpectedCompletion,
                                submit_gen,
                            ));
                        }
                    }

                    let sq_next = (inner.sq_tail + 1) % inner.depth;
                    if inner.in_flight < max_inflight && sq_next != inner.sq_head {
                        if let Some(idx) = inner.slots[..depth].iter().position(|s| !s.in_use) {
                            let next_tag = {
                                let t = inner.slots[idx].tag.wrapping_add(1) & 0x03FF;
                                if t == 0 {
                                    1
                                } else {
                                    t
                                }
                            };
                            let cid = encode_cid(idx, next_tag);
                            let cmd = (make_cmd.take().unwrap())(cid);
                            inner.slots[idx].tag = next_tag;
                            inner.slots[idx].expected_cid = cid;
                            inner.slots[idx].in_use = true;
                            inner.slots[idx].completed = false;
                            inner.in_flight += 1;
                            self.slot_states[idx].store(NVME_SLOT_IN_FLIGHT, Ordering::Release);

                            let sq_idx = inner.sq_tail as usize;
                            // SAFETY: `sq_idx < depth` within mapped SQ ring.
                            unsafe {
                                write_volatile(inner.sq_base.add(sq_idx), cmd);
                            }
                            fence(Ordering::SeqCst);
                            inner.sq_tail = sq_next;
                            unsafe {
                                write_volatile(inner.sq_db, inner.sq_tail as u32);
                            }
                            let epoch = self.queue_epoch.load(Ordering::Acquire);
                            drop(inner);
                            if reaped_any {
                                wake_io_waiters(self.wait_channel);
                            }
                            break (idx, cid, epoch, submit_gen);
                        }
                    }
                    reaped_any
                }
            };
            if wake_after {
                wake_io_waiters(self.wait_channel);
            }
            if !submit_wait.spend() {
                return Err((
                    BlockError::Busy,
                    CommandFailure::Completed,
                    recovery_gen.load(Ordering::Acquire),
                ));
            }
            if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                let epoch = io_wake_epoch(self.wait_channel);
                let (drained, fatal) = self.drain_cq(true, resetting);
                let ready_or_stopping = drained > 0
                    || fatal
                    || !online.load(Ordering::Acquire)
                    || resetting.load(Ordering::Acquire)
                    || {
                        let inner = self.inner.lock();
                        inner.sq_base.is_null() || inner.depth == 0 || inner.fatal || {
                            let depth = (inner.depth as usize).min(inner.slots.len());
                            let max_inflight = depth.saturating_sub(1);
                            let sq_next = (inner.sq_tail + 1) % inner.depth;
                            inner.in_flight < max_inflight
                                && sq_next != inner.sq_head
                                && inner.slots[..depth].iter().any(|s| !s.in_use)
                        }
                    };
                if !ready_or_stopping && submit_wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS) {
                    let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                }
                if !submit_wait.check_clock_now() {
                    return Err((
                        BlockError::Busy,
                        CommandFailure::Completed,
                        recovery_gen.load(Ordering::Acquire),
                    ));
                }
            } else {
                core::hint::spin_loop();
            }
        };
        // `self.inner` is RELEASED here! Wait concurrently for our CID slot with a fresh budget.
        let mut wait = RequestWait::with_deadline(REQUEST_WAIT_TIMEOUT_NS, NVME_CMD_POLL_LIMIT);

        let mut observed_fatal = false;
        loop {
            if self.queue_epoch.load(Ordering::Acquire) != submit_epoch {
                let err = if online.load(Ordering::Acquire) {
                    BlockError::Io
                } else {
                    BlockError::Offline
                };
                return Err((err, CommandFailure::Completed, submit_gen));
            }
            if self.slot_states[slot_idx].load(Ordering::Acquire) == NVME_SLOT_COMPLETED {
                if let Some(res) =
                    self.harvest_completed_slot(slot_idx, cid, submit_epoch, submit_gen, online)
                {
                    return res;
                }
            }

            let (_, fatal) = self.drain_cq(false, resetting);
            if fatal {
                observed_fatal = true;
            }

            if self.queue_epoch.load(Ordering::Acquire) != submit_epoch {
                let err = if online.load(Ordering::Acquire) {
                    BlockError::Io
                } else {
                    BlockError::Offline
                };
                return Err((err, CommandFailure::Completed, submit_gen));
            }
            if self.slot_states[slot_idx].load(Ordering::Acquire) == NVME_SLOT_COMPLETED {
                if let Some(res) =
                    self.harvest_completed_slot(slot_idx, cid, submit_epoch, submit_gen, online)
                {
                    return res;
                }
            }
            if observed_fatal {
                break;
            }
            if !wait.spend() {
                break;
            }

            if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                let epoch = io_wake_epoch(self.wait_channel);
                let (_, fatal_blk) = self.drain_cq(true, resetting);
                if fatal_blk {
                    observed_fatal = true;
                }
                if self.queue_epoch.load(Ordering::Acquire) != submit_epoch {
                    let err = if online.load(Ordering::Acquire) {
                        BlockError::Io
                    } else {
                        BlockError::Offline
                    };
                    return Err((err, CommandFailure::Completed, submit_gen));
                }
                if self.slot_states[slot_idx].load(Ordering::Acquire) == NVME_SLOT_COMPLETED {
                    if let Some(res) =
                        self.harvest_completed_slot(slot_idx, cid, submit_epoch, submit_gen, online)
                    {
                        return res;
                    }
                }
                if observed_fatal {
                    break;
                }
                if !wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS) {
                    break;
                }
                let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                if !wait.check_clock_now() {
                    break;
                }
            } else {
                core::hint::spin_loop();
            }
        }

        // One final blocking drain before declaring timeout/fatal so a CQE that
        // raced with timeout expiry does not trigger an unnecessary reset.
        let (_, fatal_final) = self.drain_cq(true, resetting);
        if fatal_final {
            observed_fatal = true;
        }
        if self.queue_epoch.load(Ordering::Acquire) != submit_epoch {
            let err = if online.load(Ordering::Acquire) {
                BlockError::Io
            } else {
                BlockError::Offline
            };
            return Err((err, CommandFailure::Completed, submit_gen));
        }
        if self.slot_states[slot_idx].load(Ordering::Acquire) == NVME_SLOT_COMPLETED {
            if let Some(res) =
                self.harvest_completed_slot(slot_idx, cid, submit_epoch, submit_gen, online)
            {
                return res;
            }
        }

        let failure = if observed_fatal {
            CommandFailure::UnexpectedCompletion
        } else {
            CommandFailure::Timeout
        };
        Err((BlockError::Io, failure, submit_gen))
    }
}

/// Owned controller-level resources serialized ONLY during probe, recovery,
/// publication commit/rollback, and shutdown. NEVER touched by normal I/O.
/// `msi` is declared FIRST so if `Drop` ever runs in normal order, MSI is
/// disabled before DMA queue buffers are released.
struct NvmeControllerState {
    msi: Option<MsiAllocation>,
    admin_q: Option<NvmeQueuePair>,
    admin_scratch_dma: Option<DmaBuffer>,
    iommu_attached: bool,
}

impl NvmeControllerState {
    fn quarantine_all(&mut self) {
        if let Some(msi) = self.msi.take() {
            msi.quarantine();
        }
        if let Some(q) = self.admin_q.take() {
            core::mem::forget(q);
        }
        if let Some(buf) = self.admin_scratch_dma.take() {
            core::mem::forget(buf);
        }
    }
}

/// Quarantine (leak) DMA buffers when hardware quiescence could not be proven
/// (`dma_quarantined == true`), or scrub and drop them once DMA is proven
/// stopped.
fn dispose_dma_buf_with_quarantine<B: NvmePoolDmaBuf>(
    dma_quarantined: &AtomicBool,
    bounce: B,
    prp_buf: Option<B>,
) {
    if dma_quarantined.load(Ordering::Acquire) {
        core::mem::forget(bounce);
        if let Some(p) = prp_buf {
            core::mem::forget(p);
        }
    } else {
        bounce.scrub_all();
        drop(bounce);
        if let Some(p) = prp_buf {
            p.scrub_all();
            drop(p);
        }
    }
}

/// Active NVMe namespace block device (`/dev/nvme0n1`).
pub struct NvmeNamespaceDevice {
    name: &'static str,
    bdf: PciBdf,
    /// Per-device isolated IOMMU DMA domain ID (`0` in Legacy mode).
    dma_domain: DomainId,
    bar0_virt: u64,
    doorbell_stride: usize,
    max_chunk_bytes: usize,
    cap: u64,
    identity: NvmeIdentity,
    nsid: u32,
    geometry: BlockGeometry,
    online: AtomicBool,
    /// Set during controller reset/quiesce to fence out new SQ/CQ touches.
    resetting: AtomicBool,
    /// Set permanently when hardware quiescence fails so no DMA page from this
    /// controller can ever be freed back to the page allocator.
    dma_quarantined: AtomicBool,
    /// Monotonic controller recovery generation preventing duplicate resets.
    recovery_gen: AtomicU64,
    /// Controller-level lock (Level 1: admin queue, MSI, reset/quiesce).
    controller_lock: Mutex<NvmeControllerState>,
    /// Per-CPU I/O queue pairs (Level 2: independent lock per queue, unlocked across waits).
    io_queues: Vec<NvmeIoQueue>,
    /// Persistent DMA bounce/PRP buffer pool (Level 3: active in Legacy & IOMMU modes).
    dma_pool: Mutex<NvmeDmaPool<DmaBuffer>>,
    /// Kept last so controller state drops before heap admission uncharges.
    _heap_charge: HeapCharge,
}

// SAFETY: Hardware registers and DMA buffers are exclusively owned by this
// controller and synchronized via acyclic locking (`controller_lock` ->
// `io_queues[0..N]` -> `dma_pool`).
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

    /// Wake all NVMe I/O queue wait channels (caller must hold zero queue locks).
    fn wake_all_io_queues(&self) {
        for q in &self.io_queues {
            wake_io_waiters(q.wait_channel);
        }
    }

    /// Acquire a zeroed DMA staging or PRP-list buffer from the persistent pool
    /// (both Legacy and IOMMU-active modes), allocating on miss in this
    /// controller's isolated IOMMU domain with least-privilege direction.
    fn acquire_dma_buffer(&self, size: usize, kind: NvmeBufKind) -> Result<DmaBuffer, BlockError> {
        let mode = current_nvme_dma_pool_mode();
        if let Some(buf) = self.dma_pool.lock().try_pop(mode, size, kind) {
            return Ok(buf);
        }
        let alloc_size = match kind {
            NvmeBufKind::PrpList => NVME_PAGE_SIZE,
            NvmeBufKind::ReadData | NvmeBufKind::WriteData
                if mode != NvmeDmaPoolMode::Bypass && size <= NVME_PAGE_SIZE =>
            {
                NVME_PAGE_SIZE
            }
            NvmeBufKind::ReadData | NvmeBufKind::WriteData
                if mode != NvmeDmaPoolMode::Bypass && size <= NVME_IO_BOUNCE_BYTES =>
            {
                NVME_IO_BOUNCE_BYTES
            }
            NvmeBufKind::ReadData | NvmeBufKind::WriteData => size,
        };
        alloc_dma_buffer_for_domain(self.dma_domain, alloc_size, kind.dma_direction())
            .map_err(|_| BlockError::NoMem)
    }

    /// Scrub outside locks and return a cleanly retired DMA buffer to the pool,
    /// or quarantine/drop it if unsafe.
    fn recycle_dma_buffer(&self, buf: DmaBuffer, kind: NvmeBufKind) {
        if self.dma_quarantined.load(Ordering::Acquire) {
            core::mem::forget(buf);
            return;
        }
        let mode = current_nvme_dma_pool_mode();
        if !self.online.load(Ordering::Acquire) || mode == NvmeDmaPoolMode::Bypass {
            drop(buf);
            return;
        }
        let can_pool = self.dma_pool.lock().can_accept(
            mode,
            buf.size(),
            buf.is_iommu_mapped(),
            buf.domain_id(),
            kind,
        );
        if can_pool {
            buf.scrub_all();
            if self.dma_quarantined.load(Ordering::Acquire) {
                core::mem::forget(buf);
                return;
            }
            self.dma_pool.lock().push_scrubbed(mode, buf, kind);
        } else {
            drop(buf);
        }
    }

    /// Dispose of DMA buffers held across an error/timeout AFTER controller
    /// recovery or quiesce has either proven `CSTS.RDY == 0` or raised
    /// `self.dma_quarantined`.
    fn dispose_dma_after_error(&self, bounce: DmaBuffer, prp_buf: Option<DmaBuffer>) {
        dispose_dma_buf_with_quarantine(&self.dma_quarantined, bounce, prp_buf);
    }

    /// Attempt to prove DMA quiescence: disable controller (`CSTS.RDY == 0`),
    /// clear & verify PCI MSE/BME, fence, disable MSI, and detach IOMMU.
    /// Quarantines all DMA buffers (controller, I/O queues, and pool) if
    /// hardware quiescence cannot be proven.
    fn quiesce_locked(&self, state: &mut NvmeControllerState) -> Result<(), BlockError> {
        self.online.store(false, Ordering::Release);
        self.resetting.store(true, Ordering::SeqCst);
        // Fence out any in-progress submit/reap critical sections across all queues.
        for q in &self.io_queues {
            let _g = q.inner.lock();
        }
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
            drop(state.admin_scratch_dma.take());
            self.dma_pool.lock().clear();
            for q in &self.io_queues {
                q.release_disabled();
            }
            if state.iommu_attached {
                state.iommu_attached = false;
                let _ = iommu::detach_device(self.bdf.to_iommu_id());
            }
            self.resetting.store(false, Ordering::Release);
            Ok(())
        } else {
            // Raise `dma_quarantined` BEFORE bumping queue epochs so every
            // concurrently waking waiter observes quarantine and forgets its DMA.
            self.dma_quarantined.store(true, Ordering::Release);
            fence(Ordering::SeqCst);
            state.quarantine_all();
            self.dma_pool.lock().quarantine();
            for q in &self.io_queues {
                q.quarantine();
            }
            self.resetting.store(false, Ordering::Release);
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

    /// Coordinate controller recovery or fail-closed quiescence across concurrent
    /// waiters. Never resubmit a failed command; deduplicate concurrent failures
    /// via `recovery_gen`.
    fn handle_io_failure(&self, failure: CommandFailure, observed_gen: u64) {
        if failure == CommandFailure::Completed {
            return;
        }
        {
            let mut state = self.controller_lock.lock();
            if !self.online.load(Ordering::Acquire)
                || self.recovery_gen.load(Ordering::Acquire) != observed_gen
            {
                return;
            }
            self.resetting.store(true, Ordering::SeqCst);
            // Synchronize with every queue so no SQ/CQ/doorbell access runs during reset.
            for q in &self.io_queues {
                let _g = q.inner.lock();
            }
            let recovered = match failure {
                CommandFailure::Timeout => self.recover_locked(&mut state).is_ok(),
                CommandFailure::UnexpectedCompletion | CommandFailure::Completed => false,
            };
            if recovered {
                let _ = self
                    .recovery_gen
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |g| {
                        Some(g.wrapping_add(1))
                    });
                self.resetting.store(false, Ordering::Release);
            } else {
                let _ = self.quiesce_locked(&mut state);
                let _ = self
                    .recovery_gen
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |g| {
                        Some(g.wrapping_add(1))
                    });
            }
        }
        self.wake_all_io_queues();
    }

    fn recover_locked(&self, state: &mut NvmeControllerState) -> Result<(), BlockError> {
        if !self.identity.supports_live_recovery() {
            return Err(BlockError::Io);
        }
        let bar = self.bar0_virt;
        let mode = state.msi.as_ref().map(MsiAllocation::mode);
        let admin = state.admin_q.as_mut().ok_or(BlockError::Offline)?;
        // `admin_scratch_dma` is mapped `FromDevice` in this controller's
        // isolated IOMMU domain so Identify DMA writes succeed under VT-d.
        let scratch = state
            .admin_scratch_dma
            .as_mut()
            .ok_or(BlockError::Offline)?;
        if Self::reg_read32(bar, NVME_REG_CC) & NVME_CC_ENABLE == 0 {
            return Err(BlockError::Io);
        }
        Self::disable_controller(bar)?;
        if Self::reg_read64(bar, NVME_REG_CAP) != self.cap
            || Self::reg_read32(bar, NVME_REG_CC) & NVME_CC_ENABLE != 0
        {
            return Err(BlockError::Io);
        }
        // The old commands can no longer DMA (`CSTS.RDY == 0` proven above).
        // Reuse only the original pinned mappings and keep PCI bus mastering
        // and the IOMMU domain intact.
        fence(Ordering::SeqCst);
        self.dma_pool.lock().clear();
        admin.reset_disabled();
        for q in &self.io_queues {
            q.reset_disabled();
        }
        fence(Ordering::SeqCst);
        admin.program_admin(bar);
        Self::enable_controller(bar, mode)?;

        // Scrub `admin_scratch_dma` strictly after confirmed completion so we
        // never overlap outstanding DMA on timeout (failed recovery quiesces/quarantines).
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
        if self.io_queues.len() > 1 {
            let granted =
                admin.set_features_num_queues(bar, self.doorbell_stride, self.io_queues.len())?;
            if granted < self.io_queues.len() {
                return Err(BlockError::Io);
            }
        }
        for q in &self.io_queues {
            admin.create_io_pair(bar, self.doorbell_stride, q, mode.is_some())?;
        }
        Ok(())
    }

    #[inline]
    fn select_io_queue(&self) -> Option<&NvmeIoQueue> {
        let len = self.io_queues.len();
        if len == 0 {
            return None;
        }
        Some(&self.io_queues[current_cpu_id() % len])
    }

    fn execute_rw(
        &self,
        is_write: bool,
        start_sector: u64,
        mut buf_ptr: *mut u8,
        total_bytes: usize,
        wait_mode: IoWaitMode,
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

        let io_q = self.select_io_queue().ok_or(BlockError::Offline)?;
        let alloc_chunk = total_bytes.min(self.max_chunk_bytes);
        let data_kind = if is_write {
            NvmeBufKind::WriteData
        } else {
            NvmeBufKind::ReadData
        };
        let bounce = self.acquire_dma_buffer(alloc_chunk, data_kind)?;
        let prp_buf = if alloc_chunk > 2 * NVME_PAGE_SIZE {
            match self.acquire_dma_buffer(NVME_PAGE_SIZE, NvmeBufKind::PrpList) {
                Ok(p) => Some(p),
                Err(e) => {
                    self.recycle_dma_buffer(bounce, data_kind);
                    return Err(e);
                }
            }
        } else {
            None
        };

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

            if is_write {
                unsafe {
                    ptr::copy_nonoverlapping(buf_ptr as *const u8, bounce.virt_ptr(), chunk_bytes);
                }
            }

            let (prp1, prp2) = if chunk_bytes <= NVME_PAGE_SIZE {
                (bounce.iova(), 0u64)
            } else if chunk_bytes <= 2 * NVME_PAGE_SIZE {
                let second = bounce
                    .iova()
                    .checked_add(NVME_PAGE_SIZE as u64)
                    .ok_or(BlockError::Invalid)?;
                (bounce.iova(), second)
            } else {
                let p = prp_buf.as_ref().ok_or(BlockError::Invalid)?;
                let prp_entries = unsafe { &mut *(p.virt_ptr() as *mut [u64; 512]) };
                build_prp_plan(bounce.iova(), chunk_bytes, prp_entries, p.iova())?
            };

            let nsid = self.nsid;
            let io_res = io_q.submit_and_wait(
                &self.online,
                &self.resetting,
                &self.recovery_gen,
                wait_mode,
                |cid| NvmeSubmissionEntry::rw(opcode, cid, nsid, cur_lba, chunk_blocks, prp1, prp2),
            );

            if let Err((err, failure, submit_gen)) = io_res {
                // Keep `bounce` and `prp_buf` alive across `handle_io_failure`
                // so hardware DMA is either proven stopped or quarantined first.
                self.handle_io_failure(failure, submit_gen);
                self.dispose_dma_after_error(bounce, prp_buf);
                return Err(err);
            }

            if !is_write {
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

        self.recycle_dma_buffer(bounce, data_kind);
        if let Some(p) = prp_buf {
            self.recycle_dma_buffer(p, NvmeBufKind::PrpList);
        }
        Ok(total_bytes)
    }

    fn execute_flush(&self, wait_mode: IoWaitMode) -> Result<(), BlockError> {
        if !self.online.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        let io_q = self.select_io_queue().ok_or(BlockError::Offline)?;
        let nsid = self.nsid;
        let io_res = io_q.submit_and_wait(
            &self.online,
            &self.resetting,
            &self.recovery_gen,
            wait_mode,
            |cid| NvmeSubmissionEntry::flush(cid, nsid),
        );
        if let Err((err, failure, submit_gen)) = io_res {
            self.handle_io_failure(failure, submit_gen);
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for NvmeNamespaceDevice {
    fn drop(&mut self) {
        if self.online.load(Ordering::Acquire) {
            let mut state = self.controller_lock.lock();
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
        self.execute_rw(
            false,
            sector,
            buf.as_mut_ptr(),
            buf.len(),
            IoWaitMode::PollOnly,
        )
    }

    fn read_sync_sleepable(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.execute_rw(
            false,
            sector,
            buf.as_mut_ptr(),
            buf.len(),
            IoWaitMode::SleepIfPreemptible,
        )
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.execute_rw(
            true,
            sector,
            buf.as_ptr() as *mut u8,
            buf.len(),
            IoWaitMode::PollOnly,
        )
    }

    fn write_sync_sleepable(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.execute_rw(
            true,
            sector,
            buf.as_ptr() as *mut u8,
            buf.len(),
            IoWaitMode::SleepIfPreemptible,
        )
    }

    fn flush(&self) -> Result<(), BlockError> {
        self.execute_flush(IoWaitMode::PollOnly)
    }

    fn flush_sleepable(&self) -> Result<(), BlockError> {
        self.execute_flush(IoWaitMode::SleepIfPreemptible)
    }

    fn durability(&self) -> DurabilityGuarantee {
        DurabilityGuarantee::FlushBarrier
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        let mut state = self.controller_lock.lock();
        self.quiesce_locked(&mut state)
    }

    fn commit_published(&self) {
        let mut state = self.controller_lock.lock();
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
    io_queues: Vec<NvmeIoQueue>,
    admin_scratch_dma: Option<DmaBuffer>,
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
            // Drop all domain-scoped DMA buffers before detaching so
            // `detach_device` sees `mapping_count() == 0` and reclaims the
            // isolated domain & SLPT.
            drop(self.admin_q.take());
            self.io_queues.clear();
            drop(self.admin_scratch_dma.take());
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
            for q in &self.io_queues {
                q.quarantine();
            }
            if let Some(b) = self.admin_scratch_dma.take() {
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
        io_queues: Vec::new(),
        admin_scratch_dma: None,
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

    // 6. Allocate Admin queue pair and persistent 4 KiB Admin Identify scratch
    //    page in this controller's isolated IOMMU domain.
    guard.admin_q = Some(NvmeQueuePair::try_new(0, qdepth as u16, dma_domain)?);
    guard.admin_scratch_dma = Some(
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

    // 9-11. Identify controller/namespace and negotiate per-CPU I/O queue pairs.
    let admin = guard.admin_q.as_mut().unwrap();
    let (identity, geometry, max_chunk_bytes) = admin.identify_device(
        bar0_virt,
        doorbell_stride,
        guard.admin_scratch_dma.as_mut().unwrap(),
    )?;

    let doorbell_max_queues = max_doorbell_io_queues(map_len, doorbell_stride);
    if doorbell_max_queues == 0 {
        return Err(BlockError::Invalid);
    }
    let desired_io_queues = online_cpu_count()
        .clamp(1, NVME_MAX_IO_QUEUES)
        .min(doorbell_max_queues)
        .max(1);
    let num_io_queues = if desired_io_queues > 1 {
        admin
            .set_features_num_queues(bar0_virt, doorbell_stride, desired_io_queues)?
            .clamp(1, desired_io_queues)
    } else {
        1
    };

    guard
        .io_queues
        .try_reserve_exact(num_io_queues)
        .map_err(|_| BlockError::NoMem)?;
    for idx in 0..num_io_queues {
        let qid = (idx + 1) as u16;
        let wait_ch = NVME_WAIT_CHANNEL_BASE + idx as u64;
        let io_q = NvmeIoQueue::try_new(
            qid,
            qdepth as u16,
            dma_domain,
            bar0_virt,
            doorbell_stride,
            wait_ch,
        )?;
        // Transfer queue ownership into `guard` BEFORE issuing CREATE_IO_CQ/SQ
        // so any partial failure or ambiguous timeout disables/quarantines the
        // controller before `io_q`'s ring DMA buffers can ever drop.
        guard.io_queues.push(io_q);
        admin.create_io_pair(
            bar0_virt,
            doorbell_stride,
            guard.io_queues.last().unwrap(),
            guard.msi.is_some(),
        )?;
    }

    // Pre-build empty placeholder queue slots for `NvmeNamespaceDevice` before
    // transferring hardware DMA ownership out of `guard`, so any OOM still
    // triggers full fail-closed quiescence/quarantine inside `guard::drop`.
    let mut device_io_queues = Vec::new();
    device_io_queues
        .try_reserve_exact(num_io_queues)
        .map_err(|_| BlockError::NoMem)?;
    for idx in 0..num_io_queues {
        let qid = (idx + 1) as u16;
        let wait_ch = NVME_WAIT_CHANNEL_BASE + idx as u64;
        device_io_queues.push(NvmeIoQueue::empty(qid, qdepth as u16, wait_ch));
    }

    let charge_bytes = arc_charge_bytes::<NvmeNamespaceDevice>()
        .and_then(|arc_bytes| {
            vec_charge_bytes::<NvmeIoQueue>(device_io_queues.capacity()).and_then(|vec_bytes| {
                arc_bytes
                    .checked_add(vec_bytes)
                    .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
            })
        })
        .map_err(|_| BlockError::NoMem)?;
    let reservation =
        try_reserve_heap(HeapClass::Device, charge_bytes).map_err(|_| BlockError::NoMem)?;
    let heap_charge = reservation.commit().map_err(|_| BlockError::NoMem)?;

    // Allocate device Arc BEFORE moving any hardware/DMA resources out of `guard`.
    // On OOM, the empty `NvmeNamespaceDevice` drops as a no-op (`online == false`)
    // and `guard` retains full ownership to prove quiescence or quarantine DMA + MMIO.
    let msi_desc = match &guard.msi {
        Some(m) => match m.mode() {
            pcie::MsiMode::MsiX => "MSI-X",
            pcie::MsiMode::Msi => "MSI",
        },
        None => "polling",
    };
    let msi_vec = guard.msi.as_ref().map(|m| m.vector()).unwrap_or(0);

    let device = Arc::try_new(NvmeNamespaceDevice {
        name: dev_name,
        bdf,
        dma_domain,
        bar0_virt,
        doorbell_stride,
        max_chunk_bytes,
        cap,
        identity,
        nsid: 1,
        geometry,
        online: AtomicBool::new(false),
        resetting: AtomicBool::new(false),
        dma_quarantined: AtomicBool::new(false),
        recovery_gen: AtomicU64::new(0),
        controller_lock: Mutex::new(NvmeControllerState {
            msi: None,
            admin_q: None,
            admin_scratch_dma: None,
            iommu_attached: false,
        }),
        io_queues: device_io_queues,
        dma_pool: Mutex::new(NvmeDmaPool::new(dma_domain)),
        _heap_charge: heap_charge,
    })
    .map_err(|_| BlockError::NoMem)?;

    // Infallible ownership transfer from `guard` into `device`.
    {
        let mut state = device.controller_lock.lock();
        state.msi = guard.msi.take();
        state.admin_q = guard.admin_q.take();
        state.admin_scratch_dma = guard.admin_scratch_dma.take();
        state.iommu_attached = guard.iommu_attached;
        for (dst, src) in device.io_queues.iter().zip(guard.io_queues.iter()) {
            dst.take_backing_from(src);
        }
    }
    device.online.store(true, Ordering::Release);

    let bar0_mapping = guard.bar0_mapping.take().unwrap();
    guard.disarmed = true;

    klog_always!(
        "      ✓ NVMe {:04x}:{:02x}:{:02x}.{} v{}.{} ({}, vec={:#x}, queues={}x{}): /dev/{} {} sectors x {}B (chunk={}B)",
        bdf.segment,
        bdf.bus,
        bdf.device,
        bdf.function,
        (vs >> 16) & 0xFFFF,
        (vs >> 8) & 0xFF,
        msi_desc,
        msi_vec,
        num_io_queues,
        qdepth,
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
    extern crate std;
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

    #[test]
    fn block6_nvme_set_features_num_queues_and_doorbell_bounds() {
        let cmd = NvmeSubmissionEntry::set_features_num_queues(42, 4);
        assert_eq!(cmd.cdw0 & 0xFF, NVME_ADMIN_SET_FEATURES as u32);
        assert_eq!((cmd.cdw0 >> 16) as u16, 42);
        assert_eq!(cmd.cdw10, NVME_FEAT_NUMBER_OF_QUEUES);
        // 4 requested queues -> 0-based NSQR=3, NCQR=3 -> 0x0003_0003.
        assert_eq!(cmd.cdw11, 0x0003_0003);

        // Asymmetric controller allocation (NSQA=2 -> 3 SQs, NCQA=5 -> 6 CQs) clamps to min=3.
        assert_eq!(parse_set_features_num_queues((5 << 16) | 2, 4), 3);
        // Controller granting more than requested clamps to requested.
        assert_eq!(parse_set_features_num_queues((15 << 16) | 15, 4), 4);
        // Zero-based 0 -> 1 queue.
        assert_eq!(parse_set_features_num_queues(0, 4), 1);

        // BAR0 = 0x2000 (4 KiB doorbells), stride = 4: supports all NVME_MAX_IO_QUEUES (8).
        assert_eq!(max_doorbell_io_queues(0x2000, 4), NVME_MAX_IO_QUEUES);
        // Tight BAR0 with large stride (512B): 0x1000 + (2*q + 1)*512 + 4 <= 0x2000 -> q <= 3.
        assert_eq!(max_doorbell_io_queues(0x2000, 512), 3);
    }

    #[test]
    fn block6_nvme_multi_inflight_out_of_order_and_phase_wrap() {
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::{Duration, Instant};

        // Use depth=8 so 3 waves of 4 concurrent commands (12 total) exercise
        // BOTH queue depth > 1 (4 simultaneous CIDs) AND CQ/SQ wrap + phase flip!
        const DEPTH: u16 = 8;
        let mut sq_mem =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut cq_mem =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db = alloc::boxed::Box::new(0u32);
        let mut cq_db = alloc::boxed::Box::new(0u32);

        let sq_ptr = sq_mem.as_mut_ptr();
        let cq_ptr = cq_mem.as_mut_ptr();
        let sq_db_ptr: *mut u32 = &mut *sq_db;
        let cq_db_ptr: *mut u32 = &mut *cq_db;

        let io_q = Arc::new(unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_ptr,
                cq_ptr as *const NvmeCompletionEntry,
                sq_db_ptr,
                cq_db_ptr,
                NVME_WAIT_CHANNEL_BASE,
            )
        });
        let online = Arc::new(AtomicBool::new(true));
        let resetting = Arc::new(AtomicBool::new(false));
        let max_concurrent_seen = Arc::new(AtomicUsize::new(0));

        // Send raw pointers into mock NVMe controller thread via usize.
        let sq_addr = sq_ptr as usize;
        let cq_addr = cq_ptr as usize;
        let sq_db_addr = sq_db_ptr as usize;
        let max_seen_dev = Arc::clone(&max_concurrent_seen);

        let dev_thread = thread::spawn(move || {
            let sq = sq_addr as *const NvmeSubmissionEntry;
            let cq = cq_addr as *mut NvmeCompletionEntry;
            let sq_db = sq_db_addr as *const u32;
            let deadline = Instant::now() + Duration::from_secs(5);

            let mut dev_sq_head = 0u16;
            let mut dev_cq_tail = 0u16;
            let mut dev_phase = true;

            for _wave in 0..3 {
                // Wait until ALL 4 concurrent commands in this wave are posted to SQ
                // before writing ANY CQE. If `io_q.inner` were held across wait,
                // only 1 command could ever enter and this wait would time out!
                loop {
                    let tail = unsafe { read_volatile(sq_db) } as u16;
                    let pending = (tail + DEPTH - dev_sq_head) % DEPTH;
                    if pending >= 4 {
                        max_seen_dev.fetch_max(pending as usize, Ordering::SeqCst);
                        break;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for 4 simultaneous in-flight NVMe CIDs (pending={})",
                        pending
                    );
                    thread::yield_now();
                }

                let mut cmds = [NvmeSubmissionEntry::default(); 4];
                for cmd in &mut cmds {
                    *cmd = unsafe { read_volatile(sq.add(dev_sq_head as usize)) };
                    dev_sq_head = (dev_sq_head + 1) % DEPTH;
                }

                // Complete in OUT-OF-ORDER permutation: [2, 0, 3, 1].
                for &idx in &[2usize, 0, 3, 1] {
                    let cid = (cmds[idx].cdw0 >> 16) as u16;
                    let tag_lba = cmds[idx].cdw10;
                    let cqe = NvmeCompletionEntry {
                        dw0: tag_lba ^ 0xA5A5_0000,
                        dw1: 0,
                        sq_head: dev_sq_head,
                        sq_id: 1,
                        cid,
                        status: if dev_phase { 1 } else { 0 },
                    };
                    unsafe {
                        // Write fields before phase-bearing status, matching real NVMe DMA.
                        let dst = cq.add(dev_cq_tail as usize);
                        write_volatile(ptr::addr_of_mut!((*dst).dw0), cqe.dw0);
                        write_volatile(ptr::addr_of_mut!((*dst).dw1), cqe.dw1);
                        write_volatile(ptr::addr_of_mut!((*dst).sq_head), cqe.sq_head);
                        write_volatile(ptr::addr_of_mut!((*dst).sq_id), cqe.sq_id);
                        write_volatile(ptr::addr_of_mut!((*dst).cid), cqe.cid);
                        fence(Ordering::Release);
                        write_volatile(ptr::addr_of_mut!((*dst).status), cqe.status);
                    }
                    dev_cq_tail += 1;
                    if dev_cq_tail >= DEPTH {
                        dev_cq_tail = 0;
                        dev_phase = !dev_phase;
                    }
                }
            }
        });

        let recovery_gen = Arc::new(AtomicU64::new(7));
        for wave in 0..3u32 {
            let mut handles = Vec::new();
            for lane in 0..4u32 {
                let q = Arc::clone(&io_q);
                let on = Arc::clone(&online);
                let rst = Arc::clone(&resetting);
                let rg = Arc::clone(&recovery_gen);
                let lba = (wave * 100 + lane + 1) as u64;
                handles.push(thread::spawn(move || {
                    let res = q.submit_and_wait(&on, &rst, &rg, IoWaitMode::PollOnly, |cid| {
                        NvmeSubmissionEntry::rw(NVME_IO_READ, cid, 1, lba, 1, 0x4000, 0)
                    });
                    (lba, res)
                }));
            }
            for h in handles {
                let (lba, res) = h.join().unwrap();
                let cqe = res.expect("concurrent out-of-order NVMe command must succeed");
                assert_eq!(
                    cqe.dw0,
                    (lba as u32) ^ 0xA5A5_0000,
                    "thread for LBA {} received mismatched completion",
                    lba
                );
            }
        }
        dev_thread.join().unwrap();

        assert!(
            max_concurrent_seen.load(Ordering::SeqCst) >= 4,
            "expected >= 4 concurrent in-flight NVMe CIDs simultaneously"
        );
        // After 12 completions on depth=8, CQ head must have wrapped to 4 with phase flipped.
        assert_eq!(unsafe { read_volatile(cq_db_ptr) }, 4);
        assert!(!io_q.inner.lock().cq_phase);

        // Verify unexpected/fabricated CID marks the queue fatal and fails closed,
        // reporting the exact in-lock `recovery_gen`.
        recovery_gen.store(9, Ordering::Release);
        let bad_cqe = NvmeCompletionEntry {
            dw0: 0,
            dw1: 0,
            sq_head: 4,
            sq_id: 1,
            cid: 0xBEEF, // matches no in-flight slot
            status: 0,   // matches flipped phase=false!
        };
        unsafe {
            write_volatile(cq_ptr.add(4), bad_cqe);
        }
        let (_, fatal) = io_q.drain_cq(true, &resetting);
        assert!(fatal, "fabricated CID must quarantine queue as fatal");
        let err = io_q.submit_and_wait(
            &online,
            &resetting,
            &recovery_gen,
            IoWaitMode::PollOnly,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        );
        assert_eq!(
            err,
            Err((BlockError::Io, CommandFailure::UnexpectedCompletion, 9))
        );
    }

    #[test]
    fn nvme_stalled_clock_bounds_reset_submission_and_completion_sleeps() {
        use crate::request_wait::check_frozen_sleep_budget;

        let mut sq = [NvmeSubmissionEntry::default(); 2];
        let cq = [NvmeCompletionEntry::default(); 2];
        let (mut sq_db, mut cq_db) = (0, 0);
        // SAFETY: both two-entry rings and the doorbells outlive this queue.
        let queue = unsafe {
            NvmeIoQueue::new_for_test(
                1,
                2,
                sq.as_mut_ptr(),
                cq.as_ptr(),
                &mut sq_db,
                &mut cq_db,
                NVME_WAIT_CHANNEL_BASE,
            )
        };
        let submit = |resetting| {
            check_frozen_sleep_budget(REQUEST_WAIT_TIMEOUT_NS / IO_SLEEP_QUANTUM_NS, || {
                queue.submit_and_wait(
                    &AtomicBool::new(true),
                    &AtomicBool::new(resetting),
                    &AtomicU64::new(7),
                    IoWaitMode::SleepIfPreemptible,
                    |cid| NvmeSubmissionEntry::flush(cid, 1),
                )
            })
        };
        assert_eq!(
            submit(true),
            Err((BlockError::Io, CommandFailure::Completed, 7))
        );
        // No CQE arrives. The timed-out command still owns the sole slot, so
        // the following request must hit the independent backpressure budget.
        assert_eq!(
            submit(false),
            Err((BlockError::Io, CommandFailure::Timeout, 7))
        );
        assert_eq!(
            submit(false),
            Err((BlockError::Busy, CommandFailure::Completed, 7))
        );
    }

    #[test]
    fn block6_nvme_sleepable_wait_wakes_from_irq_and_poll_only_never_sleeps() {
        use crate::request_wait::{
            drain_pending_irq_io_wakes, install_test_wait_hooks, BlockIoWaitHooks, BlockWaitStep,
        };
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Condvar, Mutex as StdMutex};
        use std::thread;
        use std::time::{Duration, Instant};

        static NVME_MOCK_EPOCH: AtomicU64 = AtomicU64::new(0);
        static NVME_MOCK_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static NVME_MOCK_CV: std::sync::LazyLock<(StdMutex<u64>, Condvar)> =
            std::sync::LazyLock::new(|| (StdMutex::new(0), Condvar::new()));

        fn can_sleep() -> bool {
            true
        }
        fn wake_epoch(_ch: u64) -> u64 {
            NVME_MOCK_EPOCH.load(Ordering::Acquire)
        }
        fn wait_since(_ch: u64, expected: u64, _timeout_ns: u64) -> BlockWaitStep {
            NVME_MOCK_WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
            let (lock, cv) = &*NVME_MOCK_CV;
            let mut guard = lock.lock().unwrap();
            if *guard == expected {
                let (g, _) = cv.wait_timeout(guard, Duration::from_millis(50)).unwrap();
                guard = g;
            }
            if *guard != expected {
                BlockWaitStep::Woken
            } else {
                BlockWaitStep::TimedOut
            }
        }
        fn wake_all(_ch: u64) {
            let (lock, cv) = &*NVME_MOCK_CV;
            let mut guard = lock.lock().unwrap();
            *guard = guard.wrapping_add(1);
            NVME_MOCK_EPOCH.store(*guard, Ordering::Release);
            cv.notify_all();
        }

        NVME_MOCK_WAIT_CALLS.store(0, Ordering::SeqCst);
        let _guard = install_test_wait_hooks(BlockIoWaitHooks {
            can_sleep,
            wake_epoch,
            wait_since,
            wake_all,
        });

        const DEPTH: u16 = 8;
        let mut sq_mem =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut cq_mem =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db = alloc::boxed::Box::new(0u32);
        let mut cq_db = alloc::boxed::Box::new(0u32);
        let sq_ptr = sq_mem.as_mut_ptr();
        let cq_ptr = cq_mem.as_mut_ptr();
        let sq_db_ptr: *mut u32 = &mut *sq_db;
        let cq_db_ptr: *mut u32 = &mut *cq_db;

        let io_q = Arc::new(unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_ptr,
                cq_ptr as *const NvmeCompletionEntry,
                sq_db_ptr,
                cq_db_ptr,
                NVME_WAIT_CHANNEL_BASE,
            )
        });
        let online = Arc::new(AtomicBool::new(true));
        let resetting = Arc::new(AtomicBool::new(false));
        let recovery_gen = AtomicU64::new(0);

        // 1) PollOnly never calls wait_since.
        let sq_addr = sq_ptr as usize;
        let cq_addr = cq_ptr as usize;
        let sq_db_addr = sq_db_ptr as usize;
        let dev1 = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while unsafe { read_volatile(sq_db_addr as *const u32) } < 1 {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(2));
            let cmd = unsafe { read_volatile(sq_addr as *const NvmeSubmissionEntry) };
            let cid = (cmd.cdw0 >> 16) as u16;
            let cqe = NvmeCompletionEntry {
                dw0: 0,
                dw1: 0,
                sq_head: 1,
                sq_id: 1,
                cid,
                status: 1,
            };
            unsafe {
                write_volatile(cq_addr as *mut NvmeCompletionEntry, cqe);
            }
        });
        io_q.submit_and_wait(
            &online,
            &resetting,
            &recovery_gen,
            IoWaitMode::PollOnly,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        )
        .expect("PollOnly flush must succeed");
        dev1.join().unwrap();
        assert_eq!(NVME_MOCK_WAIT_CALLS.load(Ordering::SeqCst), 0);

        // 2) SleepIfPreemptible parks and wakes when `nvme_msi_irq_handler` +
        //    `drain_pending_irq_io_wakes()` run.
        let dev2 = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while NVME_MOCK_WAIT_CALLS.load(Ordering::SeqCst) == 0 {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            let cmd = unsafe { read_volatile((sq_addr as *const NvmeSubmissionEntry).add(1)) };
            let cid = (cmd.cdw0 >> 16) as u16;
            let cqe = NvmeCompletionEntry {
                dw0: 0,
                dw1: 0,
                sq_head: 2,
                sq_id: 1,
                cid,
                status: 1,
            };
            unsafe {
                write_volatile((cq_addr as *mut NvmeCompletionEntry).add(1), cqe);
            }
            nvme_msi_irq_handler(0x40);
            drain_pending_irq_io_wakes();
        });
        io_q.submit_and_wait(
            &online,
            &resetting,
            &recovery_gen,
            IoWaitMode::SleepIfPreemptible,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        )
        .expect("SleepIfPreemptible flush must wake on NVMe IRQ");
        dev2.join().unwrap();
        assert!(NVME_MOCK_WAIT_CALLS.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn block6_nvme_dma_pool_reuses_iommu_buffers_and_quarantines_safely() {
        use std::sync::atomic::AtomicUsize;

        struct FakeNvmeBuf {
            mem: alloc::boxed::Box<[u8]>,
            iommu: bool,
            domain_id: DomainId,
            scrubs: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        }
        impl NvmePoolDmaBuf for FakeNvmeBuf {
            fn iova(&self) -> u64 {
                self.mem.as_ptr() as u64
            }
            fn virt_ptr(&self) -> *mut u8 {
                self.mem.as_ptr() as *mut u8
            }
            fn size(&self) -> usize {
                self.mem.len()
            }
            fn is_iommu_mapped(&self) -> bool {
                self.iommu
            }
            fn domain_id(&self) -> DomainId {
                self.domain_id
            }
            fn scrub_all(&self) {
                self.scrubs.fetch_add(1, Ordering::SeqCst);
                unsafe { scrub_volatile_zero(self.virt_ptr(), self.size()) };
            }
        }
        impl Drop for FakeNvmeBuf {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        const TEST_DOMAIN: DomainId = 5;
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let mut pool = NvmeDmaPool::<FakeNvmeBuf>::new(TEST_DOMAIN);

        let b1 = FakeNvmeBuf {
            mem: alloc::vec![0xCCu8; NVME_PAGE_SIZE].into_boxed_slice(),
            iommu: true,
            domain_id: TEST_DOMAIN,
            scrubs: Arc::clone(&scrubs),
            drops: Arc::clone(&drops),
        };
        assert!(pool.can_accept(
            NvmeDmaPoolMode::IommuActive,
            b1.size(),
            true,
            b1.domain_id,
            NvmeBufKind::ReadData
        ));
        b1.scrub_all();
        pool.push_scrubbed(NvmeDmaPoolMode::IommuActive, b1, NvmeBufKind::ReadData);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Directional segregation: a ReadData (`FromDevice`) buffer must NEVER
        // satisfy a WriteData (`ToDevice`) or PrpList pop.
        assert!(pool
            .try_pop(NvmeDmaPoolMode::IommuActive, 4096, NvmeBufKind::WriteData)
            .is_none());
        assert!(pool
            .try_pop(NvmeDmaPoolMode::IommuActive, 4096, NvmeBufKind::PrpList)
            .is_none());

        // Per-device domain guard: a buffer from a foreign domain is rejected.
        let foreign = FakeNvmeBuf {
            mem: alloc::vec![0u8; NVME_PAGE_SIZE].into_boxed_slice(),
            iommu: true,
            domain_id: TEST_DOMAIN + 1,
            scrubs: Arc::clone(&scrubs),
            drops: Arc::clone(&drops),
        };
        assert!(!pool.can_accept(
            NvmeDmaPoolMode::IommuActive,
            foreign.size(),
            true,
            foreign.domain_id,
            NvmeBufKind::WriteData
        ));
        pool.push_scrubbed(
            NvmeDmaPoolMode::IommuActive,
            foreign,
            NvmeBufKind::WriteData,
        );
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let reused = pool
            .try_pop(NvmeDmaPoolMode::IommuActive, 4096, NvmeBufKind::ReadData)
            .expect("IOMMU 4KiB NVMe buffer must be reused from persistent pool");
        assert!(reused.mem.iter().all(|&x| x == 0));

        // Return and quarantine: must never drop back to allocator.
        pool.push_scrubbed(NvmeDmaPoolMode::IommuActive, reused, NvmeBufKind::ReadData);
        pool.quarantine();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(pool
            .try_pop(NvmeDmaPoolMode::IommuActive, 4096, NvmeBufKind::ReadData)
            .is_none());
    }

    #[test]
    fn audit_432_nvme_malformed_sq_head_marks_fatal_without_updating_sq_head() {
        const DEPTH: u16 = 8;
        let mut sq_mem =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut cq_mem =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db = alloc::boxed::Box::new(0u32);
        let mut cq_db = alloc::boxed::Box::new(0u32);
        let sq_ptr = sq_mem.as_mut_ptr();
        let cq_ptr = cq_mem.as_mut_ptr();
        let sq_db_ptr: *mut u32 = &mut *sq_db;
        let cq_db_ptr: *mut u32 = &mut *cq_db;

        let io_q = unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_ptr,
                cq_ptr as *const NvmeCompletionEntry,
                sq_db_ptr,
                cq_db_ptr,
                NVME_WAIT_CHANNEL_BASE,
            )
        };
        let resetting = AtomicBool::new(false);

        // Seed slot 0 in-flight at sq_head=0, then complete validly with sq_head=2.
        let cid0 = encode_cid(0, 1);
        {
            let mut inner = io_q.inner.lock();
            inner.slots[0].in_use = true;
            inner.slots[0].completed = false;
            inner.slots[0].expected_cid = cid0;
            inner.slots[0].tag = 1;
            inner.sq_tail = 2;
            inner.in_flight = 1;
            io_q.slot_states[0].store(NVME_SLOT_IN_FLIGHT, Ordering::Release);
        }
        unsafe {
            write_volatile(
                cq_ptr,
                NvmeCompletionEntry {
                    dw0: 0,
                    dw1: 0,
                    sq_head: 2,
                    sq_id: 1,
                    cid: cid0,
                    status: 1, // phase=true, SC=0
                },
            );
        }
        let (completed, fatal) = io_q.drain_cq(true, &resetting);
        assert_eq!(completed, 1);
        assert!(!fatal);
        assert_eq!(io_q.inner.lock().sq_head, 2);
        assert!(!io_q.inner.lock().fatal);

        // Now seed slot 1 in-flight and inject a CQE with malformed `sq_head == DEPTH`
        // (even though `sq_id`, `cid`, and `phase` are all otherwise valid).
        let cid1 = encode_cid(1, 1);
        {
            let mut inner = io_q.inner.lock();
            inner.slots[1].in_use = true;
            inner.slots[1].completed = false;
            inner.slots[1].expected_cid = cid1;
            inner.slots[1].tag = 1;
            inner.sq_tail = 3;
            inner.in_flight = 1;
            io_q.slot_states[1].store(NVME_SLOT_IN_FLIGHT, Ordering::Release);
        }
        unsafe {
            write_volatile(
                cq_ptr.add(1),
                NvmeCompletionEntry {
                    dw0: 0,
                    dw1: 0,
                    sq_head: DEPTH, // invalid: >= inner.depth
                    sq_id: 1,
                    cid: cid1,
                    status: 1, // phase=true
                },
            );
        }
        let (completed_bad, fatal_bad) = io_q.drain_cq(true, &resetting);
        assert_eq!(completed_bad, 0);
        assert!(
            fatal_bad,
            "cqe.sq_head >= inner.depth must mark queue fatal"
        );
        {
            let inner = io_q.inner.lock();
            assert!(inner.fatal);
            assert_eq!(
                inner.sq_head, 2,
                "malformed cqe.sq_head must leave inner.sq_head unchanged"
            );
            assert!(
                !inner.slots[1].completed,
                "malformed CQE must not mark slot completed"
            );
        }
    }

    #[test]
    fn audit_432_nvme_submission_backpressure_waits_and_times_out_busy() {
        use crate::request_wait::{
            install_test_thread_clock, install_test_wait_hooks, BlockIoWaitHooks, BlockWaitStep,
        };
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::{Duration, Instant};

        // Part 1: Filling all `depth - 1` (3) submission slots exercises the
        // submission backpressure loop; a 4th concurrent submitter waits until
        // a slot frees and then completes cleanly.
        const DEPTH: u16 = 4; // max_inflight = depth - 1 = 3
        let mut sq_mem =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut cq_mem =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db = alloc::boxed::Box::new(0u32);
        let mut cq_db = alloc::boxed::Box::new(0u32);
        let sq_ptr = sq_mem.as_mut_ptr();
        let cq_ptr = cq_mem.as_mut_ptr();
        let sq_db_ptr: *mut u32 = &mut *sq_db;
        let cq_db_ptr: *mut u32 = &mut *cq_db;

        let io_q = Arc::new(unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_ptr,
                cq_ptr as *const NvmeCompletionEntry,
                sq_db_ptr,
                cq_db_ptr,
                NVME_WAIT_CHANNEL_BASE,
            )
        });
        let online = Arc::new(AtomicBool::new(true));
        let resetting = Arc::new(AtomicBool::new(false));
        let recovery_gen = Arc::new(AtomicU64::new(3));

        let sq_addr = sq_ptr as usize;
        let cq_addr = cq_ptr as usize;
        let sq_db_addr = sq_db_ptr as usize;
        let dev_thread = thread::spawn(move || {
            let sq = sq_addr as *const NvmeSubmissionEntry;
            let cq = cq_addr as *mut NvmeCompletionEntry;
            let sq_db_p = sq_db_addr as *const u32;
            let deadline = Instant::now() + Duration::from_secs(5);

            // Wait until all `depth - 1 = 3` slots are saturated (`sq_db == 3`).
            while unsafe { read_volatile(sq_db_p) } != 3 {
                assert!(
                    Instant::now() < deadline,
                    "timed out saturating 3 NVMe slots"
                );
                thread::yield_now();
            }
            // Brief pause to ensure the 4th submitter hits the full-queue backpressure path
            // and cannot advance `sq_db` past 3 while all 3 slots are occupied.
            thread::sleep(Duration::from_millis(2));
            assert_eq!(unsafe { read_volatile(sq_db_p) }, 3);

            // Complete slot 0 only (advancing sq_head=1) so the 4th submitter can claim slot 0
            // and wrap `sq_tail` from 3 -> 0.
            let cmd0 = unsafe { read_volatile(sq.add(0)) };
            let cid0 = (cmd0.cdw0 >> 16) as u16;
            unsafe {
                write_volatile(
                    cq.add(0),
                    NvmeCompletionEntry {
                        dw0: cmd0.cdw10 ^ 0x1111_0000,
                        dw1: 0,
                        sq_head: 1,
                        sq_id: 1,
                        cid: cid0,
                        status: 1,
                    },
                );
            }

            // Wait for the 4th submitter to submit (wrapping `sq_db` from 3 -> 0).
            while unsafe { read_volatile(sq_db_p) } != 0 {
                assert!(
                    Instant::now() < deadline,
                    "4th submitter did not exit backpressure after slot freed"
                );
                thread::yield_now();
            }

            // Complete remaining 3 commands (SQ indices 1, 2, 3).
            for (i, sq_idx) in [1usize, 2, 3].into_iter().enumerate() {
                let cmd = unsafe { read_volatile(sq.add(sq_idx)) };
                let cid = (cmd.cdw0 >> 16) as u16;
                let cq_idx = i + 1;
                let next_sq_head = ((sq_idx + 1) % (DEPTH as usize)) as u16;
                unsafe {
                    write_volatile(
                        cq.add(cq_idx),
                        NvmeCompletionEntry {
                            dw0: cmd.cdw10 ^ 0x1111_0000,
                            dw1: 0,
                            sq_head: next_sq_head,
                            sq_id: 1,
                            cid,
                            status: 1,
                        },
                    );
                }
            }
        });

        let mut handles = Vec::new();
        for lane in 0..4u64 {
            let q = Arc::clone(&io_q);
            let on = Arc::clone(&online);
            let rst = Arc::clone(&resetting);
            let rg = Arc::clone(&recovery_gen);
            let lba = 500 + lane;
            handles.push(thread::spawn(move || {
                let res = q.submit_and_wait(&on, &rst, &rg, IoWaitMode::PollOnly, |cid| {
                    NvmeSubmissionEntry::rw(NVME_IO_READ, cid, 1, lba, 1, 0x4000, 0)
                });
                (lba, res)
            }));
        }
        for h in handles {
            let (lba, res) = h.join().unwrap();
            let cqe = res.expect("all 4 commands must succeed across depth-1=3 backpressure");
            assert_eq!(cqe.dw0, (lba as u32) ^ 0x1111_0000);
        }
        dev_thread.join().unwrap();

        // Part 2: Saturated queue (`in_flight == depth - 1`) with no completions
        // returns `Err((BlockError::Busy, CommandFailure::Completed, current_gen))`
        // on submit timeout in both PollOnly and SleepIfPreemptible modes.
        let mut sq_mem2 =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let cq_mem2 =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db2 = alloc::boxed::Box::new(0u32);
        let mut cq_db2 = alloc::boxed::Box::new(0u32);
        let io_q2 = unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_mem2.as_mut_ptr(),
                cq_mem2.as_ptr(),
                &mut *sq_db2,
                &mut *cq_db2,
                NVME_WAIT_CHANNEL_BASE,
            )
        };
        {
            let mut inner = io_q2.inner.lock();
            for slot in 0..((DEPTH - 1) as usize) {
                inner.slots[slot].in_use = true;
                inner.slots[slot].expected_cid = encode_cid(slot, 1);
                io_q2.slot_states[slot].store(NVME_SLOT_IN_FLIGHT, Ordering::Release);
            }
            inner.sq_tail = DEPTH - 1;
            inner.sq_head = 0;
            inner.in_flight = (DEPTH - 1) as usize;
        }
        let online2 = AtomicBool::new(true);
        let resetting2 = AtomicBool::new(false);
        let recovery_gen2 = AtomicU64::new(42);

        static BUSY_CLOCK_NS: AtomicU64 = AtomicU64::new(0);
        fn advancing_timeout_clock() -> u64 {
            BUSY_CLOCK_NS.fetch_add(
                crate::request_wait::REQUEST_WAIT_TIMEOUT_NS + 1,
                Ordering::SeqCst,
            )
        }
        BUSY_CLOCK_NS.store(1_000, Ordering::SeqCst);
        let _clk = install_test_thread_clock(advancing_timeout_clock);

        let err_poll = io_q2.submit_and_wait(
            &online2,
            &resetting2,
            &recovery_gen2,
            IoWaitMode::PollOnly,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        );
        assert_eq!(
            err_poll,
            Err((BlockError::Busy, CommandFailure::Completed, 42))
        );

        static SLEEP_BUSY_WAITS: AtomicUsize = AtomicUsize::new(0);
        fn busy_can_sleep() -> bool {
            true
        }
        fn busy_epoch(_ch: u64) -> u64 {
            0
        }
        fn busy_wait_since(_ch: u64, _expected: u64, _timeout_ns: u64) -> BlockWaitStep {
            SLEEP_BUSY_WAITS.fetch_add(1, Ordering::SeqCst);
            BlockWaitStep::TimedOut
        }
        fn busy_wake_all(_ch: u64) {}

        SLEEP_BUSY_WAITS.store(0, Ordering::SeqCst);
        let _hooks = install_test_wait_hooks(BlockIoWaitHooks {
            can_sleep: busy_can_sleep,
            wake_epoch: busy_epoch,
            wait_since: busy_wait_since,
            wake_all: busy_wake_all,
        });
        let err_sleep = io_q2.submit_and_wait(
            &online2,
            &resetting2,
            &recovery_gen2,
            IoWaitMode::SleepIfPreemptible,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        );
        assert_eq!(
            err_sleep,
            Err((BlockError::Busy, CommandFailure::Completed, 42))
        );
        assert!(SLEEP_BUSY_WAITS.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn audit_432_nvme_recovery_gen_mismatch_and_dma_quarantine() {
        use crate::request_wait::install_test_thread_clock;
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::{Duration, Instant};

        struct TrackedNvmeBuf {
            mem: alloc::boxed::Box<[u8]>,
            scrubs: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        }
        impl NvmePoolDmaBuf for TrackedNvmeBuf {
            fn iova(&self) -> u64 {
                self.mem.as_ptr() as u64
            }
            fn virt_ptr(&self) -> *mut u8 {
                self.mem.as_ptr() as *mut u8
            }
            fn size(&self) -> usize {
                self.mem.len()
            }
            fn is_iommu_mapped(&self) -> bool {
                true
            }
            fn domain_id(&self) -> DomainId {
                0
            }
            fn scrub_all(&self) {
                self.scrubs.fetch_add(1, Ordering::SeqCst);
                unsafe { scrub_volatile_zero(self.virt_ptr(), self.size()) };
            }
        }
        impl Drop for TrackedNvmeBuf {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        const DEPTH: u16 = 8;

        // Part 1: Bumping `recovery_gen` while a command is in-flight
        // (`submit_gen != recovery_gen`) during a failed quiesce aborts the
        // waiter with the exact submission generation (`submit_gen = 10`,
        // live `recovery_gen = 11`) and routes its DMA buffers to quarantine
        // rather than reusing or freeing them unsafely.
        let mut sq_mem =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let cq_mem = alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db = alloc::boxed::Box::new(0u32);
        let mut cq_db = alloc::boxed::Box::new(0u32);
        let sq_db_ptr: *mut u32 = &mut *sq_db;
        let io_q = Arc::new(unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_mem.as_mut_ptr(),
                cq_mem.as_ptr(),
                sq_db_ptr,
                &mut *cq_db,
                NVME_WAIT_CHANNEL_BASE,
            )
        });
        let online = Arc::new(AtomicBool::new(true));
        let resetting = Arc::new(AtomicBool::new(false));
        let dma_quarantined = Arc::new(AtomicBool::new(false));
        let recovery_gen = Arc::new(AtomicU64::new(10));
        let dma_pool = Arc::new(Mutex::new(NvmeDmaPool::<TrackedNvmeBuf>::new(0)));

        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let bounce = TrackedNvmeBuf {
            mem: alloc::vec![0xABu8; NVME_PAGE_SIZE].into_boxed_slice(),
            scrubs: Arc::clone(&scrubs),
            drops: Arc::clone(&drops),
        };
        let prp = TrackedNvmeBuf {
            mem: alloc::vec![0xCDu8; NVME_PAGE_SIZE].into_boxed_slice(),
            scrubs: Arc::clone(&scrubs),
            drops: Arc::clone(&drops),
        };

        let sq_db_addr = sq_db_ptr as usize;
        let q_quiesce = Arc::clone(&io_q);
        let on_quiesce = Arc::clone(&online);
        let dq_quiesce = Arc::clone(&dma_quarantined);
        let rg_quiesce = Arc::clone(&recovery_gen);
        let pool_quiesce = Arc::clone(&dma_pool);
        let killer = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while unsafe { read_volatile(sq_db_addr as *const u32) } < 1 {
                assert!(Instant::now() < deadline, "command never submitted");
                thread::yield_now();
            }
            // Mirror `quiesce_locked` + `handle_io_failure` fail-closed ordering:
            // raise `dma_quarantined` and quarantine pool/queue BEFORE bumping
            // `recovery_gen` from 10 -> 11.
            on_quiesce.store(false, Ordering::Release);
            dq_quiesce.store(true, Ordering::Release);
            fence(Ordering::SeqCst);
            pool_quiesce.lock().quarantine();
            q_quiesce.quarantine();
            rg_quiesce.fetch_add(1, Ordering::SeqCst);
        });

        let io_res = io_q.submit_and_wait(
            &online,
            &resetting,
            &recovery_gen,
            IoWaitMode::PollOnly,
            |cid| NvmeSubmissionEntry::rw(NVME_IO_READ, cid, 1, 0, 1, bounce.iova(), 0),
        );
        killer.join().unwrap();

        let (err, failure, submit_gen) = io_res.expect_err("quarantined in-flight I/O must fail");
        assert_eq!(err, BlockError::Offline);
        assert_eq!(failure, CommandFailure::Completed);
        assert_eq!(submit_gen, 10);
        assert_ne!(
            submit_gen,
            recovery_gen.load(Ordering::Acquire),
            "in-flight submission must observe submit_gen != live recovery_gen"
        );
        assert!(dma_quarantined.load(Ordering::Acquire));

        // Route aborted bounce + PRP buffers through quarantine disposal:
        // must NOT scrub or drop them back to the allocator, and late pool
        // pushes must also quarantine rather than reuse.
        dispose_dma_buf_with_quarantine(&dma_quarantined, bounce, Some(prp));
        let late_buf = TrackedNvmeBuf {
            mem: alloc::vec![0xEFu8; NVME_PAGE_SIZE].into_boxed_slice(),
            scrubs: Arc::clone(&scrubs),
            drops: Arc::clone(&drops),
        };
        dma_pool.lock().push_scrubbed(
            NvmeDmaPoolMode::IommuActive,
            late_buf,
            NvmeBufKind::ReadData,
        );
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "quarantined DMA buffers must never be freed back to allocator"
        );
        assert_eq!(
            scrubs.load(Ordering::SeqCst),
            0,
            "quarantined DMA buffers must not be touched/scrubbed while device may still DMA"
        );
        assert!(dma_pool
            .lock()
            .try_pop(
                NvmeDmaPoolMode::IommuActive,
                NVME_PAGE_SIZE,
                NvmeBufKind::ReadData
            )
            .is_none());

        // Part 2: When `recovery_gen` bumps while waiting in Phase 1 (`resetting`),
        // `submit_and_wait` captures the post-recovery generation strictly inside
        // `self.inner.lock()` (never reporting the stale pre-reset generation).
        let mut sq_mem2 =
            alloc::vec![NvmeSubmissionEntry::default(); DEPTH as usize].into_boxed_slice();
        let cq_mem2 =
            alloc::vec![NvmeCompletionEntry::default(); DEPTH as usize].into_boxed_slice();
        let mut sq_db2 = alloc::boxed::Box::new(0u32);
        let mut cq_db2 = alloc::boxed::Box::new(0u32);
        let sq_db2_ptr: *mut u32 = &mut *sq_db2;
        let io_q2 = Arc::new(unsafe {
            NvmeIoQueue::new_for_test(
                1,
                DEPTH,
                sq_mem2.as_mut_ptr(),
                cq_mem2.as_ptr(),
                sq_db2_ptr,
                &mut *cq_db2,
                NVME_WAIT_CHANNEL_BASE,
            )
        });
        let online2 = Arc::new(AtomicBool::new(true));
        let resetting2 = Arc::new(AtomicBool::new(true));
        let recovery_gen2 = Arc::new(AtomicU64::new(5));

        static GEN2_PHASE1_ENTERED: AtomicBool = AtomicBool::new(false);
        static GEN2_SQ_DB_PTR: AtomicUsize = AtomicUsize::new(0);
        static GEN2_CLOCK_NS: AtomicU64 = AtomicU64::new(0);
        GEN2_PHASE1_ENTERED.store(false, Ordering::SeqCst);
        GEN2_SQ_DB_PTR.store(sq_db2_ptr as usize, Ordering::SeqCst);
        GEN2_CLOCK_NS.store(1_000, Ordering::SeqCst);

        fn gen_timeout_clock() -> u64 {
            GEN2_PHASE1_ENTERED.store(true, Ordering::Release);
            let db_ptr = GEN2_SQ_DB_PTR.load(Ordering::Acquire) as *const u32;
            if !db_ptr.is_null() && unsafe { read_volatile(db_ptr) } >= 1 {
                GEN2_CLOCK_NS.fetch_add(
                    crate::request_wait::REQUEST_WAIT_TIMEOUT_NS / 2 + 1,
                    Ordering::SeqCst,
                )
            } else {
                GEN2_CLOCK_NS.load(Ordering::SeqCst)
            }
        }

        let rst2 = Arc::clone(&resetting2);
        let rg2 = Arc::clone(&recovery_gen2);
        let unblocker = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !GEN2_PHASE1_ENTERED.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline, "Phase 1 never entered");
                thread::yield_now();
            }
            rg2.store(6, Ordering::SeqCst);
            rst2.store(false, Ordering::Release);
        });

        let _clk = install_test_thread_clock(gen_timeout_clock);

        let res2 = io_q2.submit_and_wait(
            &online2,
            &resetting2,
            &recovery_gen2,
            IoWaitMode::PollOnly,
            |cid| NvmeSubmissionEntry::flush(cid, 1),
        );
        unblocker.join().unwrap();
        GEN2_SQ_DB_PTR.store(0, Ordering::SeqCst);
        assert_eq!(
            res2,
            Err((BlockError::Io, CommandFailure::Timeout, 6)),
            "in-lock capture must report post-reset submit_gen=6, never stale pre-reset gen=5"
        );

        // Contrast: when `dma_quarantined == false` (quiescence proven),
        // `dispose_dma_buf_with_quarantine` scrubs and drops cleanly.
        let safe_q = AtomicBool::new(false);
        let safe_scrubs = Arc::new(AtomicUsize::new(0));
        let safe_drops = Arc::new(AtomicUsize::new(0));
        let safe_buf = TrackedNvmeBuf {
            mem: alloc::vec![0x99u8; NVME_PAGE_SIZE].into_boxed_slice(),
            scrubs: Arc::clone(&safe_scrubs),
            drops: Arc::clone(&safe_drops),
        };
        dispose_dma_buf_with_quarantine(&safe_q, safe_buf, None);
        assert_eq!(safe_scrubs.load(Ordering::SeqCst), 1);
        assert_eq!(safe_drops.load(Ordering::SeqCst), 1);
    }
}
