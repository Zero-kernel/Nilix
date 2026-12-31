//! VirtIO Block Device Driver for Zero-OS
//!
//! This module implements a virtio-blk driver supporting both MMIO and PCI transports.
//! It provides a simple synchronous interface for block I/O.
//!
//! # Features
//! - MMIO transport for embedded/virtio-mmio setups
//! - PCI modern transport for standard x86 VMs
//! - Synchronous read/write operations
//! - Proper feature negotiation
//! - Integration with Block Layer

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use spin::Mutex;

use iommu::PciDeviceId;
use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};
use mm::{arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass};

use super::{
    blk_features, blk_status, blk_types, mb, rmb, wmb, MmioTransport, VirtioBlkReqHeader,
    VirtioPciAddrs, VirtioPciTransport, VirtioTransport, VringAvail, VringDesc, VringUsed,
    VringUsedElem, VIRTIO_DEVICE_BLK, VIRTIO_F_VERSION_1, VIRTIO_STATUS_ACKNOWLEDGE,
    VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FAILED, VIRTIO_STATUS_FEATURES_OK,
    VIRTIO_VERSION_MODERN, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE,
};
use crate::{Bio, BioOp, BioResult, BlockDevice, BlockError, BlockGeometry};

#[path = "completion.rs"]
mod completion;
use completion::{
    copy_read_result, finish_request_with_recycle, CompletedIo, RequestCompletion, RequestKind,
};

// ============================================================================
// Constants
// ============================================================================

/// Default queue size.
const DEFAULT_QUEUE_SIZE: u16 = 128;

/// Maximum pending requests.
const MAX_PENDING: usize = 64;

const SUPPORTED_FEATURES: u64 = VIRTIO_F_VERSION_1
    | blk_features::VIRTIO_BLK_F_RO
    | blk_features::VIRTIO_BLK_F_FLUSH
    | blk_features::VIRTIO_BLK_F_BLK_SIZE
    | blk_features::VIRTIO_BLK_F_TOPOLOGY;

// ============================================================================
// Timeout Resource Tracking
// ============================================================================
//
// When a request times out, we keep DMA buffers pinned to prevent UAF (the
// device may complete later, DMAing into freed memory). R106-3 adds a reset &
// recovery path to reclaim the descriptors and buffers by quiescing the device
// and re-initializing it.
//
// This counter tracks how many request resources are currently pinned due to
// timeouts (should return to 0 after successful recovery).
use core::sync::atomic::AtomicUsize;
static TIMEOUT_LEAKED_REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// Get the number of requests that have leaked due to timeouts.
/// Each leaked request holds: 3 descriptors + header buffer + status buffer + data buffer.
pub fn timeout_leaked_count() -> usize {
    TIMEOUT_LEAKED_REQUESTS.load(Ordering::Relaxed)
}

use crate::request_wait::RequestWait;
pub use crate::request_wait::{register_monotonic_ns_clock, MonotonicNsClock};
#[cfg(test)]
use crate::request_wait::{
    REQUEST_WAIT_CLOCK_CHECK_STRIDE, REQUEST_WAIT_MAX_SPINS, REQUEST_WAIT_TIMEOUT_NS,
};

/// Continue a synchronous wait only while the request can still be
/// completed: it is still pending, the used ring is not quarantined, and the
/// no-progress budget is not spent.
///
/// The first argument is the *pending* predicate (`completion.is_none()`) at both
/// call sites. The R189-1 refactor instead named it `completed` and negated it,
/// so both wait loops skipped their bodies and abandoned every healthy request on
/// the first poll (instrumented serial: `budget=50000000 left=50000000 spent=0
/// fatal=false`, then `request wait budget expired ... spins=0`).
///
/// A quarantined queue can never deliver a completion until reset_device
/// rebuilds the ring, so waiting on one would only hold the device lock and
/// re-emit the SECURITY diagnostic once per poll iteration.
#[inline]
fn wait_should_continue(pending: bool, quarantined: bool, budget_expired: bool) -> bool {
    pending && !quarantined && !budget_expired
}

/// Release-visible attribution for a synchronous request failure.
///
/// `kprintln!` is compiled out of release builds, which left the retained CI
/// serial log with a bare `EIO` and no device-level explanation.
fn log_request_failure(op: &str, sector: u64, bytes: usize, error: BlockError) -> BlockError {
    klog!(
        Error,
        "[virtio-blk] {} failed sector={} bytes={} error={:?}",
        op,
        sector,
        bytes,
        error
    );
    error
}

#[inline]
fn request_op_name(is_write: bool) -> &'static str {
    if is_write {
        "write"
    } else {
        "read"
    }
}

// ============================================================================
// DMA Address Translation
// ============================================================================

/// Translate a kernel virtual address to a DMA-safe physical address.
///
/// **NOTE**: This function only works correctly for addresses in the direct-mapped
/// kernel region (PHYSICAL_MEMORY_OFFSET). It does NOT work for heap allocations
/// which are mapped via the page table at different physical addresses.
/// For heap buffers, use `alloc_dma_memory` to get physically contiguous DMA-safe memory.
///
/// # Arguments
/// * `ptr` - Virtual address pointer
/// * `len` - Length of the buffer (must be > 0)
///
/// # Returns
/// Physical address suitable for DMA, or BlockError::Invalid if translation fails.
///
/// # Safety
/// The caller must ensure the buffer is in kernel address space (high-half direct map).
#[allow(dead_code)]
fn virt_to_phys_dma(ptr: *const u8, len: usize) -> Result<u64, BlockError> {
    if len == 0 {
        return Err(BlockError::Invalid);
    }

    let virt = x86_64::VirtAddr::try_new(ptr as u64).map_err(|_| BlockError::Invalid)?;
    let phys = mm::virt_to_phys_direct(virt, len as u64).ok_or(BlockError::Invalid)?;
    Ok(phys.as_u64())
}

// ============================================================================
// VirtQueue Implementation
// ============================================================================

/// A single virtqueue for the device.
pub struct VirtQueue {
    /// Queue size (number of descriptors).
    size: u16,
    /// Queue notify offset (for PCI transport).
    notify_off: u16,
    /// Descriptor table (DMA-able memory).
    desc: *mut VringDesc,
    /// Available ring.
    avail: *mut VringAvail,
    /// Used ring.
    used: *mut VringUsed,
    /// Free descriptor list (simple stack).
    free_head: AtomicU16,
    /// Free descriptor stack.
    free_list: Mutex<Vec<u16>>,
    /// Allocation bitmap for double-free detection.
    /// True = descriptor is allocated, False = descriptor is free.
    alloc_bitmap: Mutex<Vec<bool>>,
    /// Last seen used index.
    last_used_idx: AtomicU16,
    /// Physical address of descriptor table.
    desc_phys: u64,
    /// Physical address of available ring.
    avail_phys: u64,
    /// Physical address of used ring.
    used_phys: u64,
    /// Malformed device-controlled ring state quarantines the queue until a
    /// full reset/reinitialization; this prevents forward-jump resync from
    /// orphaning in-flight descriptor chains.
    fatal: AtomicBool,
}

// SAFETY: VirtQueue contains raw pointers to DMA-able memory
// which is only accessed within synchronized contexts.
unsafe impl Send for VirtQueue {}
unsafe impl Sync for VirtQueue {}

impl VirtQueue {
    /// Calculate the size needed for a virtqueue.
    fn calc_size(queue_size: u16) -> usize {
        let desc_size = core::mem::size_of::<VringDesc>() * queue_size as usize;
        // Include +2 for used_event/avail_event per VirtIO spec
        let avail_size = 4 + 2 * queue_size as usize + 2; // flags + idx + ring + used_event
        let used_size = 4 + 8 * queue_size as usize + 2; // flags + idx + ring + avail_event

        // Align each section to 4KB for DMA
        let desc_pages = (desc_size + 4095) / 4096;
        let avail_pages = (avail_size + 4095) / 4096;
        let used_pages = (used_size + 4095) / 4096;

        (desc_pages + avail_pages + used_pages) * 4096
    }

    /// Actual ordinary-heap capacity retained by queue-side indices.
    fn heap_charge_bytes(&self) -> Result<usize, BlockError> {
        let free_capacity = self.free_list.lock().capacity();
        let bitmap_capacity = self.alloc_bitmap.lock().capacity();
        let free = vec_charge_bytes::<u16>(free_capacity).map_err(|_| BlockError::NoMem)?;
        let bitmap = vec_charge_bytes::<bool>(bitmap_capacity).map_err(|_| BlockError::NoMem)?;
        free.checked_add(bitmap).ok_or(BlockError::NoMem)
    }

    /// Create a new virtqueue at the given physical address.
    ///
    /// # Safety
    /// The caller must ensure the memory region is valid and DMA-able.
    /// DMA memory is accessed via the kernel's high-half mapping (PHYSICAL_MEMORY_OFFSET).
    unsafe fn try_new(
        base_phys: u64,
        queue_size: u16,
        _virt_offset: u64,
        notify_off: u16,
    ) -> Result<Self, BlockError> {
        let desc_size = core::mem::size_of::<VringDesc>() * queue_size as usize;
        // Include +2 for used_event per VirtIO spec
        let avail_size = 4 + 2 * queue_size as usize + 2;

        // Calculate aligned offsets
        let desc_pages = (desc_size + 4095) / 4096;
        let avail_pages = (avail_size + 4095) / 4096;

        let desc_phys = base_phys;
        let avail_phys = desc_phys + (desc_pages * 4096) as u64;
        let used_phys = avail_phys + (avail_pages * 4096) as u64;

        // Convert to virtual addresses using kernel's high-half mapping
        // DMA memory from buddy allocator uses PHYSICAL_MEMORY_OFFSET, not the MMIO virt_offset
        let desc = (desc_phys + mm::PHYSICAL_MEMORY_OFFSET) as *mut VringDesc;
        let avail = (avail_phys + mm::PHYSICAL_MEMORY_OFFSET) as *mut VringAvail;
        let used = (used_phys + mm::PHYSICAL_MEMORY_OFFSET) as *mut VringUsed;

        // Construct every heap-backed queue index before device
        // publication. Length/capacity are then fixed for the queue lifetime.
        let mut free_list = Vec::new();
        free_list
            .try_reserve_exact(queue_size as usize)
            .map_err(|_| BlockError::NoMem)?;
        for i in (0..queue_size).rev() {
            free_list.push(i);
        }

        let mut alloc_bitmap = Vec::new();
        alloc_bitmap
            .try_reserve_exact(queue_size as usize)
            .map_err(|_| BlockError::NoMem)?;
        alloc_bitmap.resize(queue_size as usize, false);

        // Zero out entire ring structures, not just 1 byte.
        // Previously only 1 byte was zeroed, leaving uninitialized memory
        // exposed to device DMA (info leak) and causing random ring state.
        core::ptr::write_bytes(desc, 0, queue_size as usize);
        // avail ring: flags(2) + idx(2) + ring[queue_size](2*N) + used_event(2)
        let avail_bytes = 4 + 2 * queue_size as usize + 2;
        core::ptr::write_bytes(avail as *mut u8, 0, avail_bytes);
        // used ring: flags(2) + idx(2) + ring[queue_size](8*N) + avail_event(2)
        let used_bytes = 4 + 8 * queue_size as usize + 2;
        core::ptr::write_bytes(used as *mut u8, 0, used_bytes);

        Ok(Self {
            size: queue_size,
            notify_off,
            desc,
            avail,
            used,
            free_head: AtomicU16::new(0),
            free_list: Mutex::new(free_list),
            alloc_bitmap: Mutex::new(alloc_bitmap),
            last_used_idx: AtomicU16::new(0),
            desc_phys,
            avail_phys,
            used_phys,
            fatal: AtomicBool::new(false),
        })
    }

    /// Allocate a descriptor from the free list.
    /// Track allocation in bitmap for double-free detection.
    fn alloc_desc(&self) -> Option<u16> {
        if self.fatal.load(Ordering::Acquire) {
            return None;
        }
        let mut alloc = self.alloc_bitmap.lock();
        let mut free = self.free_list.lock();
        let idx = free.pop()?;
        // Mark as allocated
        if let Some(slot) = alloc.get_mut(idx as usize) {
            *slot = true;
        }
        Some(idx)
    }

    /// Free a descriptor back to the free list.
    /// Check bitmap to detect and prevent double-free.
    fn free_desc(&self, idx: u16) {
        // Bounds check
        if idx >= self.size {
            klog!(
                Error,
                "[virtio-blk] R66-6: free_desc called with OOB index {}",
                idx
            );
            return;
        }

        // Keep the established alloc_bitmap -> free_list lock order used by
        // alloc_desc. Preflight fixed capacity before changing allocation state
        // so even metadata corruption cannot make the final push allocate or
        // leave the descriptor lost.
        let mut alloc = self.alloc_bitmap.lock();
        let mut free = self.free_list.lock();
        if free.len() >= self.size as usize || free.len() >= free.capacity() {
            klog!(
                Error,
                "[virtio-blk] descriptor free-list invariant violated for {}",
                idx
            );
            return;
        }
        let Some(slot) = alloc.get_mut(idx as usize) else {
            return;
        };
        if !*slot {
            klog!(
                Error,
                "[virtio-blk] R66-6 SECURITY: double-free detected for descriptor {}",
                idx
            );
            return;
        }
        *slot = false;
        free.push(idx);
    }

    /// Get available descriptor count.
    fn available_descs(&self) -> usize {
        self.free_list.lock().len()
    }

    /// Push a descriptor chain to the available ring.
    unsafe fn push_avail(&self, head: u16) {
        // Runtime bounds check (defense-in-depth).
        if self.fatal.load(Ordering::Acquire) || self.size == 0 || head >= self.size {
            return;
        }
        let avail = &mut *self.avail;
        let idx = read_volatile(&avail.idx);
        let ring_idx = (idx % self.size) as usize;

        // Write to ring
        let ring_ptr = avail.ring.as_mut_ptr();
        write_volatile(ring_ptr.add(ring_idx), head);

        // Memory barrier before updating idx
        wmb();

        // Update index
        write_volatile(&mut avail.idx, idx.wrapping_add(1));
    }

    /// Pop a used entry.
    /// Validate used.idx to detect malicious device behavior:
    /// - Large jumps (more entries than queue size)
    /// - Rollback attacks (used_idx going backwards)
    fn pop_used(&self) -> Option<VringUsedElem> {
        // A quarantined queue yields no completions until
        // reset_device rebuilds the ring state. Short-circuit before touching
        // the malformed device-controlled state, so a persistent violation
        // cannot re-emit its SECURITY diagnostic on every poll iteration.
        if self.fatal.load(Ordering::Acquire) {
            return None;
        }

        unsafe {
            let used = &*self.used;
            let used_idx = read_volatile(&used.idx);
            let last = self.last_used_idx.load(Ordering::Relaxed);

            if used_idx == last {
                return None;
            }

            // Calculate pending entries with wrapping arithmetic
            // pending = used_idx - last (handling u16 wrap)
            let pending = used_idx.wrapping_sub(last);

            // Validate that pending entries don't exceed queue size
            // A malicious device could set used_idx to arbitrary values
            if pending > self.size {
                // Possible attack: device reported too many completions or rolled back
                klog!(
                    Error,
                    "[virtio-blk] R66-5 SECURITY: invalid used.idx jump detected! \
                     used_idx={}, last={}, pending={}, size={}",
                    used_idx,
                    last,
                    pending,
                    self.size
                );
                // Do not resynchronize past the skipped entries: that would
                // strand every descriptor in the interval.  Quarantine until
                // reset_device rebuilds the complete software state.
                self.fatal.store(true, Ordering::Release);
                return None;
            }

            rmb();

            let ring_idx = (last % self.size) as usize;
            let ring_ptr = used.ring.as_ptr();
            let elem = read_volatile(ring_ptr.add(ring_idx));

            // Validate that the returned descriptor ID is within bounds
            if elem.id >= self.size as u32 {
                klog!(
                    Error,
                    "[virtio-blk] R66-5 SECURITY: invalid used.id={} exceeds queue size={}",
                    elem.id,
                    self.size
                );
                // The entry cannot be reconciled with request metadata.
                // Quarantine the queue and leave the cursor unchanged so the
                // timeout/reset path can reclaim every outstanding request.
                self.fatal.store(true, Ordering::Release);
                return None;
            }

            self.last_used_idx
                .store(last.wrapping_add(1), Ordering::Relaxed);

            Some(elem)
        }
    }

    /// Get descriptor at index.
    #[allow(clippy::mut_from_ref)] // virtio ring descriptor: &self->&mut via raw pointer is the deliberate unsafe contract
    unsafe fn desc(&self, idx: u16) -> &mut VringDesc {
        if idx >= self.size || self.fatal.load(Ordering::Acquire) {
            panic!("virtio-blk descriptor index outside a live queue");
        }
        &mut *self.desc.add(idx as usize)
    }

    #[inline]
    fn clear_fatal(&self) {
        self.fatal.store(false, Ordering::Release);
    }

    #[inline]
    fn is_fatal(&self) -> bool {
        self.fatal.load(Ordering::Acquire)
    }

    /// Reject a used-ring entry that cannot be reconciled with any
    /// in-flight request and quarantine the queue until `reset_device` rebuilds
    /// the ring state.
    ///
    /// Every legitimate completion echoes a head descriptor this driver
    /// published, so an in-bounds `used.id` with no matching request is only
    /// reachable if the device fabricates completions.  Ignoring such an entry
    /// is not safe: both synchronous waits charge their watchdog budget once per
    /// *outer* poll and drain the used ring in an inner loop, so a device that
    /// keeps publishing unreconcilable completions would hold the device lock
    /// and keep re-emitting the release-visible diagnostic without ever
    /// reaching the budget or the reset path.
    fn reject_unknown_completion(&self, used_id: u32) {
        klog!(
            Error,
            "[virtio-blk] R189-2 SECURITY: completion for unknown descriptor head={}; \
             quarantining the queue until reset",
            used_id
        );
        self.fatal.store(true, Ordering::Release);
    }
}

// ============================================================================
// VirtIO Block Device
// ============================================================================

/// Read only negotiated fields, so a capacity-only config needs just eight bytes.
/// The physical size is a topology hint and never changes logical or wire LBAs.
///
/// Wraps the multi-field / 64-bit configuration reads in a VirtIO 1.2 §2.5.1
/// `config_generation` consistency loop with a bounded retry budget, using
/// aligned 32-bit loads for capacity halves and `blk_size` (VirtIO 1.2
/// §§4.1.3.1 & 4.2.2.2) and a byte read for `physical_block_exp`.
fn read_geometry(
    features: u64,
    config_gen: impl Fn() -> u32,
    read_u32: impl Fn(usize) -> Option<u32>,
    read_u8: impl Fn(usize) -> Option<u8>,
) -> Result<(BlockGeometry, u32), BlockError> {
    const MAX_CONFIG_GEN_RETRIES: usize = 32;
    for _ in 0..MAX_CONFIG_GEN_RETRIES {
        let gen_before = config_gen();
        core::sync::atomic::fence(Ordering::Acquire);
        let cap_lo = read_u32(0).ok_or(BlockError::NotSupported)?;
        let cap_hi = read_u32(4).ok_or(BlockError::NotSupported)?;
        let capacity = u64::from(cap_lo) | (u64::from(cap_hi) << 32);
        let logical = if features & blk_features::VIRTIO_BLK_F_BLK_SIZE != 0 {
            read_u32(20).ok_or(BlockError::NotSupported)?
        } else {
            crate::DEFAULT_SECTOR_SIZE
        };
        // VirtIO 1.2 §5.2.4 gives log2(logical blocks per physical block).
        let physical_block_exp = if features & blk_features::VIRTIO_BLK_F_TOPOLOGY != 0 {
            read_u8(24).ok_or(BlockError::NotSupported)?
        } else {
            0
        };
        core::sync::atomic::fence(Ordering::Acquire);
        if config_gen() != gen_before {
            core::hint::spin_loop();
            continue;
        }
        let geometry = BlockGeometry::from_virtio(capacity, logical)?;
        let physical = 1u32
            .checked_shl(u32::from(physical_block_exp))
            .and_then(|blocks| logical.checked_mul(blocks))
            .ok_or(BlockError::Invalid)?;
        return Ok((geometry, physical));
    }
    Err(BlockError::Io)
}

/// VirtIO block device.
pub struct VirtioBlkDevice {
    /// Device name.
    name: String,
    /// Transport layer (MMIO or PCI).
    transport: VirtioTransport,
    /// PCI identity retained for fail-closed bus-master shutdown on reset failure.
    /// MMIO transports have no PCI command register and store `None`.
    pci_id: Option<PciDeviceId>,
    /// Whether this PCI device was attached to the IOMMU during discovery so
    /// unacknowledged reset / stuck-BME containment can retire its context entry.
    iommu_attached: bool,
    /// Per-device isolated IOMMU DMA domain ID (`0` in Legacy / MMIO mode).
    dma_domain: DomainId,
    /// Owned DMA buffer for virtqueue memory.
    /// Keeps the IOMMU mapping alive for the device's lifetime without mem::forget,
    /// and can be permanently quarantined on unacknowledged runtime reset so a
    /// final `Arc<VirtioBlkDevice>` drop never returns live ring pages to the buddy.
    virtqueue_dma: Mutex<Option<DmaBuffer>>,
    /// Virtqueue for requests.
    queue: VirtQueue,
    /// Checked byte capacity and logical-sector units.
    geometry: BlockGeometry,
    /// Physical block size in bytes, validated alongside the logical geometry.
    physical_block_size: u32,
    /// Read-only flag.
    read_only: bool,
    /// Negotiated features.
    features: u64,
    /// Lock for synchronous operations.
    lock: Mutex<()>,
    /// Set when the device has failed or is being reset to reject new I/O quickly.
    device_failed: AtomicBool,
    /// Request buffers (header + status).
    req_buffers: Mutex<Vec<RequestBuffer>>,
    /// Legacy-only (no IOMMU active) single-slot reusable DMA bounce buffers
    /// avoiding per-I/O buddy alloc/scrub/free when `mm::dma::is_iommu_legacy()`.
    /// Cleared and bypassed immediately whenever IOMMU is probing/active/failed.
    legacy_dma_pool: Mutex<LegacyDmaPool>,
    /// Aggregate charge for every ordinary-heap allocation owned
    /// by this device. Kept last so owned buffers are destroyed first.
    _heap_charge: HeapCharge,
}

struct LegacyDmaPool {
    headers: [Option<DmaBuffer>; 2],
    data_4k: Option<DmaBuffer>,
    /// Reusable 64 KiB (16 x 4 KiB) bounce buffer for coalesced multi-block
    /// journal/checkpoint writes (e.g., 9-10 block `FileCreate`/`unlink` JBD2
    /// precommits) in Legacy mode (`mm::dma::is_iommu_legacy()`).
    data_64k: Option<DmaBuffer>,
}

impl LegacyDmaPool {
    const fn new() -> Self {
        Self {
            headers: [None, None],
            data_4k: None,
            data_64k: None,
        }
    }

    fn clear(&mut self) {
        self.headers[0] = None;
        self.headers[1] = None;
        self.data_4k = None;
        self.data_64k = None;
    }
}

/// Buffer for a single request.
struct RequestSlot<M = RequestMeta> {
    /// Request header.
    header: VirtioBlkReqHeader,
    /// Status byte.
    status: u8,
    /// In use flag.
    in_use: bool,
    /// In-flight tracking metadata for safe completion handling.
    pending: Option<M>,
}

type RequestBuffer = RequestSlot<RequestMeta>;

/// Metadata tracked per in-flight request to safely pair completions.
///
/// This structure stores all information needed to correctly free resources
/// when a completion arrives, preventing UAF on stale completions.
///
/// Enhancement: Uses DmaBuffer for automatic IOMMU mapping management.
/// When DmaBuffer is dropped, the IOMMU mapping is automatically removed.
struct RequestMeta {
    /// Head descriptor index (matches used.id from the device).
    head: u16,
    /// Descriptor indices used by this request.
    desc_chain: [u16; 3],
    /// Number of valid descriptors in desc_chain.
    desc_count: usize,
    /// DMA buffer for header + status (replaces raw phys/virt addresses).
    header_status_dma: DmaBuffer,
    /// Size of the request header in bytes.
    header_size: usize,
    /// Request kind (I/O or flush) with data buffer tracking.
    kind: RequestKind<DmaBuffer>,
    /// Marked when timed out so late completions are treated as stale.
    abandoned: bool,
}

/// direction-safe borrowed payload for synchronous I/O.
/// Writes stay immutable and no longer require an infallible caller-buffer clone.
enum SyncRequestData<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8]),
}

impl SyncRequestData<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Read(buf) => buf.len(),
            Self::Write(buf) => buf.len(),
        }
    }

    #[inline]
    fn is_write(&self) -> bool {
        matches!(self, Self::Write(_))
    }
}

// SAFETY: VirtioBlkDevice is designed for single-threaded access
// with internal locking for synchronization.
unsafe impl Send for VirtioBlkDevice {}
unsafe impl Sync for VirtioBlkDevice {}

/// Verify that geometry read after device reset still matches the published
/// `(geometry, physical_block_size)` before restoring `DRIVER_OK`.
fn validate_reset_geometry(
    expected: (BlockGeometry, u32),
    observed: Result<(BlockGeometry, u32), BlockError>,
) -> Result<(), BlockError> {
    if observed == Ok(expected) {
        return Ok(());
    }
    Err(match observed {
        Err(BlockError::NotSupported) => BlockError::NotSupported,
        _ => BlockError::Offline,
    })
}

impl VirtioBlkDevice {
    /// Probe for a virtio-blk device using MMIO transport.
    ///
    /// # Arguments
    /// * `mmio_phys` - Physical address of the MMIO region
    /// * `virt_offset` - Offset to add for virtual address conversion
    /// * `name` - Device name (e.g., "vda")
    ///
    /// # Safety
    /// Caller must ensure the MMIO address is valid and mapped.
    pub unsafe fn probe_mmio(
        mmio_phys: u64,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        let virt = mmio_phys
            .checked_add(virt_offset)
            .ok_or(BlockError::NotFound)?;
        // The fixed platform addresses are only hints. A missing direct-map
        // page must not turn optional device discovery into a kernel #PF.
        // Keep the header read under PT_LOCK, but release it before DMA/page
        // allocation in probe_with_transport to avoid recursive lock acquisition.
        let transport =
            match mm::page_table::with_kernel_mmio_mapping(virt, mmio_phys, 4096, || {
                MmioTransport::probe(mmio_phys, virt_offset)
            }) {
                Ok(transport) => transport.ok_or(BlockError::NotFound)?,
                Err(reason) => {
                    klog::klog_always!("[BLOCK-PROBE] mmio mapping rejected: {:?}", reason);
                    return Err(BlockError::NotFound);
                }
            };
        Self::probe_with_transport(
            VirtioTransport::Mmio(transport),
            None,
            false,
            0,
            virt_offset,
            name,
        )
    }

    /// Probe for a virtio-blk device using virtio-pci modern transport.
    ///
    /// # Arguments
    /// * `pci_id` - PCI bus/device/function identity used for fail-closed shutdown
    /// * `iommu_attached` - Whether `pci_id` is attached to an active IOMMU domain
    /// * `pci_addrs` - Parsed PCI capability addresses
    /// * `virt_offset` - Offset to add for virtual address conversion
    /// * `name` - Device name (e.g., "vda")
    ///
    /// # Safety
    /// Caller must ensure the MMIO windows are mapped (identity mapped low memory).
    pub unsafe fn probe_pci(
        pci_id: PciDeviceId,
        iommu_attached: bool,
        dma_domain: DomainId,
        pci_addrs: VirtioPciAddrs,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        let transport = VirtioPciTransport::from_addrs(pci_addrs, virt_offset)
            .ok_or(BlockError::NotSupported)?;
        Self::probe_with_transport(
            VirtioTransport::Pci(transport),
            Some(pci_id),
            iommu_attached,
            dma_domain,
            virt_offset,
            name,
        )
    }

    /// Common probe logic for any transport.
    unsafe fn probe_with_transport(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        dma_domain: DomainId,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        // Check device type
        let device_id = transport.device_id();
        if device_id != VIRTIO_DEVICE_BLK {
            return Err(BlockError::NotFound);
        }

        // Check version: modern VirtIO 1.0+ registers only.
        let version = transport.version();
        if version != VIRTIO_VERSION_MODERN {
            return Err(BlockError::NotSupported);
        }

        Self::init_device(
            transport,
            pci_id,
            iommu_attached,
            dma_domain,
            virt_offset,
            name,
        )
    }

    /// Initialize the device.
    unsafe fn init_device(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        dma_domain: DomainId,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        // BME is already enabled when PCI probing reaches this
        // function.  Do not negotiate against a device that merely accepted a
        // one-shot status=0 write: require the reset acknowledgement before any
        // queue ownership is constructed or published.
        Self::reset_initial_probe_transport(transport, pci_id, iommu_attached, "initialization")?;

        // Acknowledge device
        transport.set_status(VIRTIO_STATUS_ACKNOWLEDGE);

        // Set DRIVER status
        let status = transport.status();
        transport.set_status(status | VIRTIO_STATUS_DRIVER);

        // Read device features
        let device_features = transport.device_features();

        // Modern virtio devices (1.0+) MUST offer VIRTIO_F_VERSION_1.
        if device_features & VIRTIO_F_VERSION_1 == 0 {
            Self::reset_probe_transport(
                transport,
                pci_id,
                iommu_attached,
                "missing VIRTIO_F_VERSION_1",
            )?;
            return Err(BlockError::NotSupported);
        }
        let driver_features = device_features & SUPPORTED_FEATURES;

        // Write driver features
        transport.write_driver_features(driver_features);

        // Set FEATURES_OK
        let status = transport.status();
        transport.set_status(status | VIRTIO_STATUS_FEATURES_OK);

        // Verify FEATURES_OK
        let status = transport.status();
        if status & VIRTIO_STATUS_FEATURES_OK == 0 {
            Self::reset_probe_transport(transport, pci_id, iommu_attached, "FEATURES_OK refusal")?;
            return Err(BlockError::NotSupported);
        }

        let (geometry, physical_block_size) = match read_geometry(
            driver_features,
            || transport.config_generation(),
            |offset| transport.read_config_u32(offset),
            |offset| {
                let mut byte = [0u8; 1];
                transport
                    .read_config_bytes(offset, &mut byte)
                    .then_some(byte[0])
            },
        ) {
            Ok(sizes) => sizes,
            Err(error) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "invalid block geometry",
                )?;
                return Err(error);
            }
        };
        let read_only = driver_features & blk_features::VIRTIO_BLK_F_RO != 0;

        // Setup queue 0
        let queue_size_max = transport.queue_max(0);
        let queue_size = queue_size_max.min(DEFAULT_QUEUE_SIZE);

        if queue_size == 0 {
            Self::reset_probe_transport(transport, pci_id, iommu_attached, "invalid queue size")?;
            return Err(BlockError::NotSupported);
        }

        // Reserve the complete ordinary-heap ownership set
        // before the first allocation. The estimate is reconciled with actual
        // allocator capacities while every object is still private.
        let estimated_heap_bytes = arc_charge_bytes::<Self>()
            .and_then(|total| {
                vec_charge_bytes::<u8>(name.len()).and_then(|name_bytes| {
                    total
                        .checked_add(name_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .and_then(|total| {
                vec_charge_bytes::<RequestBuffer>(MAX_PENDING).and_then(|request_bytes| {
                    total
                        .checked_add(request_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .and_then(|total| {
                vec_charge_bytes::<u16>(queue_size as usize).and_then(|free_bytes| {
                    total
                        .checked_add(free_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .and_then(|total| {
                vec_charge_bytes::<bool>(queue_size as usize).and_then(|bitmap_bytes| {
                    total
                        .checked_add(bitmap_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            });
        let estimated_heap_bytes = match estimated_heap_bytes {
            Ok(bytes) => bytes,
            Err(_) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "heap estimate failure",
                )?;
                return Err(BlockError::NoMem);
            }
        };
        let mut heap_reservation = match try_reserve_heap(HeapClass::Device, estimated_heap_bytes) {
            Ok(reservation) => reservation,
            Err(_) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "heap admission failure",
                )?;
                return Err(BlockError::NoMem);
            }
        };

        // Finish every fallible ordinary-heap allocation before the
        // queue is published to the device.  Both containers retain fixed
        // capacity for the device lifetime, so request completion and
        // descriptor return never need to grow them under pressure.
        let mut owned_name = String::new();
        if owned_name.try_reserve_exact(name.len()).is_err() {
            Self::reset_probe_transport(
                transport,
                pci_id,
                iommu_attached,
                "name allocation failure",
            )?;
            return Err(BlockError::NoMem);
        }
        owned_name.push_str(name);

        let mut req_buffers = Vec::new();
        if req_buffers.try_reserve_exact(MAX_PENDING).is_err() {
            Self::reset_probe_transport(
                transport,
                pci_id,
                iommu_attached,
                "request allocation failure",
            )?;
            return Err(BlockError::NoMem);
        }
        for _ in 0..MAX_PENDING {
            req_buffers.push(RequestBuffer {
                header: VirtioBlkReqHeader::default(),
                status: 0,
                in_use: false,
                pending: None,
            });
        }

        // Allocate queue memory (simplified: use high physical memory)
        // In a real implementation, this would use a proper DMA allocator
        let queue_mem_size = VirtQueue::calc_size(queue_size);
        // Keep DmaBuffer ownership instead of extracting phys + forget.
        let virtqueue_dma =
            match Self::alloc_dma_memory(dma_domain, queue_mem_size, DmaDirection::Bidirectional) {
                Ok(dma) => dma,
                Err(error) => {
                    Self::reset_probe_transport(
                        transport,
                        pci_id,
                        iommu_attached,
                        "queue DMA allocation failure",
                    )?;
                    return Err(error);
                }
            };
        // Program DMA/IOMMU bus address (IOVA) for virtqueue rings.
        let queue_phys = virtqueue_dma.iova();

        // Get notify offset for PCI transport
        let notify_off = transport.queue_notify_off(0);

        // Create virtqueue
        let queue = match VirtQueue::try_new(queue_phys, queue_size, virt_offset, notify_off) {
            Ok(queue) => queue,
            Err(error) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "virtqueue construction failure",
                )?;
                return Err(error);
            }
        };

        let actual_heap_bytes = arc_charge_bytes::<Self>()
            .and_then(|total| {
                vec_charge_bytes::<u8>(owned_name.capacity()).and_then(|name_bytes| {
                    total
                        .checked_add(name_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .and_then(|total| {
                vec_charge_bytes::<RequestBuffer>(req_buffers.capacity()).and_then(
                    |request_bytes| {
                        total
                            .checked_add(request_bytes)
                            .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                    },
                )
            })
            .map_err(|_| BlockError::NoMem)
            .and_then(|total| {
                queue
                    .heap_charge_bytes()
                    .and_then(|queue_bytes| total.checked_add(queue_bytes).ok_or(BlockError::NoMem))
            });
        let actual_heap_bytes = match actual_heap_bytes {
            Ok(bytes) => bytes,
            Err(error) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "heap reconciliation failure",
                )?;
                return Err(error);
            }
        };
        if heap_reservation.resize(actual_heap_bytes).is_err() {
            Self::reset_probe_transport(
                transport,
                pci_id,
                iommu_attached,
                "heap reservation resize failure",
            )?;
            return Err(BlockError::NoMem);
        }
        let heap_charge = match heap_reservation.commit() {
            Ok(charge) => charge,
            Err(_) => {
                Self::reset_probe_transport(
                    transport,
                    pci_id,
                    iommu_attached,
                    "heap reservation commit failure",
                )?;
                return Err(BlockError::NoMem);
            }
        };

        // Allocate the published owner before exposing any DMA address or
        // setting DRIVER_OK. VirtioTransport is a copyable MMIO capability, so
        // retain a reset handle for the allocation-failure path after the value
        // itself has moved into `Self`.
        let reset_transport = transport;
        let device = match Arc::try_new(Self {
            name: owned_name,
            transport,
            pci_id,
            iommu_attached,
            dma_domain,
            virtqueue_dma: Mutex::new(Some(virtqueue_dma)),
            queue,
            geometry,
            physical_block_size,
            read_only,
            features: driver_features,
            lock: Mutex::new(()),
            device_failed: AtomicBool::new(false),
            req_buffers: Mutex::new(req_buffers),
            legacy_dma_pool: Mutex::new(LegacyDmaPool::new()),
            _heap_charge: heap_charge,
        }) {
            Ok(device) => device,
            Err(_) => {
                Self::reset_probe_transport(
                    reset_transport,
                    pci_id,
                    iommu_attached,
                    "device owner allocation failure",
                )?;
                return Err(BlockError::NoMem);
            }
        };

        // Only now publish queue addresses and readiness to the device.
        device.transport.setup_queue(
            0,
            queue_size,
            device.queue.desc_phys,
            device.queue.avail_phys,
            device.queue.used_phys,
        );
        device.transport.queue_ready(0, true);

        // DRIVER_OK is the final publication step. Read it back so a transport
        // or device that refuses the transition cannot escape as a usable block
        // device. If reset is not acknowledged, quarantine the Arc (and thus
        // its DMA/IOMMU mapping) rather than returning those pages to the buddy.
        let status = device.transport.status();
        device
            .transport
            .set_status(status | VIRTIO_STATUS_DRIVER_OK);
        mb();
        let final_status = device.transport.status();
        if final_status & VIRTIO_STATUS_DRIVER_OK == 0 || final_status & VIRTIO_STATUS_FAILED != 0 {
            device.device_failed.store(true, Ordering::Release);
            const INIT_RESET_ACK_SPINS: u32 = 1_000_000;
            let reset_acked = device.transport.reset_and_await_ack(INIT_RESET_ACK_SPINS);
            mb();
            if !reset_acked {
                let pci_id = device.pci_id;
                let teardown = contain_unacked_pci_reset(
                    pci_id,
                    device.iommu_attached,
                    "initialization DRIVER_OK failure",
                    crate::pci::disable_bus_master,
                    crate::pci::detach_or_verify_iommu_isolated,
                );
                core::mem::forget(device);
                if let (Some(id), Some((outcome, iommu_detached))) = (pci_id, teardown) {
                    crate::pci::panic_if_uncontained_bme(
                        id,
                        outcome,
                        iommu_detached,
                        "initialization DRIVER_OK failure",
                    );
                }
                return Err(BlockError::Offline);
            }
            return Err(BlockError::Io);
        }

        Ok(device)
    }

    /// Quiesce a probe that has not returned a published device owner.
    ///
    /// A failed reset on PCI is contained by clearing MSE/BME, detaching the
    /// IOMMU context entry when attached, and returning `Offline` without
    /// panicking the kernel. All call sites execute before `setup_queue`, so
    /// no DMA rings have been exposed to the device yet.
    /// Initial probe reset before any reset has succeeded on this transport.
    /// For MMIO transports (which have neither PCI BME control nor IOMMU
    /// attachment here), an unacknowledged initial reset fails closed via panic
    /// because firmware or a prior driver may still have an active DMA queue.
    unsafe fn reset_initial_probe_transport(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        phase: &'static str,
    ) -> Result<(), BlockError> {
        unsafe { Self::reset_probe_transport_inner(transport, pci_id, iommu_attached, phase, true) }
    }

    /// Bounded probe/cleanup reset after the initial reset has already been
    /// acknowledged and before `setup_queue` exposes any DMA rings to hardware.
    /// An unacknowledged MMIO cleanup reset has no outstanding queue ownership
    /// and therefore marks the device offline without halting the kernel.
    unsafe fn reset_probe_transport(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        phase: &'static str,
    ) -> Result<(), BlockError> {
        unsafe {
            Self::reset_probe_transport_inner(transport, pci_id, iommu_attached, phase, false)
        }
    }

    unsafe fn reset_probe_transport_inner(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        phase: &'static str,
        panic_on_mmio_unacked: bool,
    ) -> Result<(), BlockError> {
        const PROBE_RESET_ACK_SPINS: u32 = 1_000_000;

        if unsafe { transport.reset_and_await_ack(PROBE_RESET_ACK_SPINS) } {
            mb();
            return Ok(());
        }

        let teardown = contain_unacked_pci_reset(
            pci_id,
            iommu_attached,
            phase,
            crate::pci::disable_bus_master,
            crate::pci::detach_or_verify_iommu_isolated,
        );
        mb();
        match (pci_id, teardown) {
            (Some(id), Some((outcome, iommu_detached))) => {
                crate::pci::panic_if_uncontained_bme(id, outcome, iommu_detached, phase);
            }
            (None, _) if panic_on_mmio_unacked => {
                // MMIO transports have neither PCI BME control nor IOMMU
                // attachment here; an already-active device that refuses initial
                // reset can retain a prior queue configuration and continue DMA.
                panic!(
                    "SECURITY: virtio-blk MMIO transport did not acknowledge reset during {}",
                    phase
                );
            }
            _ => {}
        }
        Err(BlockError::Offline)
    }

    /// Allocate DMA-able memory using the unified DMA allocator with IOMMU mapping.
    ///
    /// Returns the `DmaBuffer` directly so ownership can be retained
    /// by the caller, avoiding `core::mem::forget` and ensuring the IOMMU mapping
    /// is automatically cleaned up when the device is dropped.
    fn alloc_dma_memory(
        dma_domain: DomainId,
        size: usize,
        direction: DmaDirection,
    ) -> Result<DmaBuffer, BlockError> {
        alloc_dma_buffer_for_domain(dma_domain, size, direction).map_err(|_| BlockError::NoMem)
    }

    /// Notify the device of new available descriptors.
    fn notify(&self) {
        unsafe {
            self.transport.notify(0, self.queue.notify_off);
        }
    }

    /// Match a used ring entry to the correct request and complete it.
    ///
    /// This method finds the request that corresponds to the given `used.id`,
    /// frees its resources correctly, and returns the completion result.
    /// For abandoned (timed-out) requests, it cleans up silently and returns None.
    ///
    /// Enhancement: DmaBuffer is now dropped automatically when RequestMeta
    /// goes out of scope, ensuring IOMMU mappings are cleaned up properly.
    fn complete_used_entry(&self, used: VringUsedElem) -> Option<RequestCompletion<DmaBuffer>> {
        let mut buffers = self.req_buffers.lock();

        // Find the request buffer matching this completion's head descriptor
        let (_idx, buffer) = match buffers.iter_mut().enumerate().find(|(_, b)| {
            b.in_use
                && b.pending
                    .as_ref()
                    .map(|meta| meta.head as u32 == used.id)
                    .unwrap_or(false)
        }) {
            Some(entry) => entry,
            None => {
                // An unreconcilable completion is a device protocol
                // violation, not something to skip.  Skipping it drains the
                // inner used-ring loop without charging the watchdog, so a
                // hostile device could hold this loop (and the device lock)
                // forever instead of failing closed into the reset path.
                self.queue.reject_unknown_completion(used.id);
                return None;
            }
        };

        // Take ownership of the metadata (DmaBuffers will be dropped when meta goes out of scope)
        let meta = match buffer.pending.take() {
            Some(m) => m,
            None => {
                klog!(
                    Error,
                    "[virtio-blk] completion for descriptor head={} without metadata",
                    used.id
                );
                return None;
            }
        };

        // Detach metadata and release the slot before any DMA owner is dropped.
        // All callers hold the synchronous device lock, so no new live request
        // can reuse the slot while this completed chain is retired.
        buffer.in_use = false;
        drop(buffers);

        let RequestMeta {
            head,
            desc_chain,
            desc_count,
            header_status_dma,
            header_size,
            kind,
            abandoned,
        } = meta;

        // Ensure DMA writes from the device are observed before reading the
        // device-written status byte with volatile semantics, and validate
        // `used.len` against the descriptor writable span.
        rmb();
        let raw_status =
            unsafe { core::ptr::read_volatile(header_status_dma.virt_ptr().add(header_size)) };
        let (status, protocol_violation) =
            completion::validate_used_len(&kind, raw_status, used.len);
        if protocol_violation {
            klog!(
                Error,
                "[virtio-blk] SECURITY: used.len={} exceeded writable span for head={}; quarantining queue",
                used.len,
                head
            );
            self.queue.reject_unknown_completion(used.id);
        }

        // Only owned DMA leaves completion. Caller copy-back happens
        // later through do_request's still-live mutable slice, never a raw address.
        let completion = finish_request_with_recycle(kind, status, abandoned, |data_dma| {
            self.recycle_dma_buffer(data_dma, false);
        });

        // Free descriptors back to the pool
        for idx in desc_chain.iter().take(desc_count) {
            self.queue.free_desc(*idx);
        }

        // Recycle header DMA buffer in Legacy mode on clean completion; otherwise
        // drop immediately so IOMMU unmapping + scrub run.
        if !abandoned && status == 0 {
            self.recycle_dma_buffer(header_status_dma, true);
        } else {
            drop(header_status_dma);
        }

        // Handle abandoned requests (late completions)
        if abandoned {
            // Decrement leaked counter since we've now recovered the resources
            let _ =
                TIMEOUT_LEAKED_REQUESTS
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1));
            klog!(
                Warn,
                "[virtio-blk] late completion for abandoned request head={} status={}",
                head,
                status
            );
            return None;
        }

        completion
    }

    /// Reset and reinitialize the virtio-blk device to recover from timeouts.
    ///
    /// This is called when an I/O request times out. It:
    /// 1. Sets `device_failed` to block new I/O
    /// 2. Resets the device via VirtIO status register (writing 0)
    /// 3. Reclaims all in-flight DMA buffers (scrubbed for security)
    /// 4. Resets virtqueue descriptor/ring state
    /// 5. Re-initializes the device through the standard VirtIO init sequence
    /// 6. Clears `device_failed` on successful recovery
    ///
    /// Caller must hold `self.lock` (enforced by the guard parameter).
    fn reset_device(&self, _lock_proof: &spin::MutexGuard<'_, ()>) -> Result<(), BlockError> {
        // Block new I/O immediately.
        self.device_failed.store(true, Ordering::Release);

        klog!(
            Warn,
            "[virtio-blk] R106-3: initiating device reset for {}",
            self.name
        );

        // VirtIO reset must be acknowledged before DMA pages are
        // scrubbed/dropped. The DMA contract (mm/dma.rs) states unmap does not
        // drain in-flight device writes — freeing after a one-shot status=0
        // write races a slow device. Poll status==0 with a bounded spin; if
        // quiescence cannot be proven, leave buffers abandoned (leaked) rather
        // than reusable, and keep device_failed sticky.
        const RESET_ACK_SPINS: u32 = 1_000_000;
        let reset_acked = unsafe { self.transport.reset_and_await_ack(RESET_ACK_SPINS) };
        mb();
        if !reset_acked {
            // A failed or surprise-removed device that ignores the VirtIO reset
            // must be contained without panicking the whole kernel: keep
            // `device_failed` sticky, attempt PCI MSE/BME clear, retire its
            // IOMMU context entry if attached, quarantine all in-flight DMA
            // buffers permanently, and return `BlockError::Offline`.
            let outcome = contain_unacked_pci_reset(
                self.pci_id,
                self.iommu_attached,
                "runtime reset timeout",
                crate::pci::disable_bus_master,
                crate::pci::detach_or_verify_iommu_isolated,
            );
            klog!(
                Error,
                "[virtio-blk] reset not acknowledged for {} (pci_teardown={:?}) — quarantining virtqueue + in-flight DMA and marking offline",
                self.name,
                outcome
            );
            // Permanently quarantine the virtqueue ring DMA buffer and any
            // cached legacy bounce buffers so dropping the final Arc never
            // returns DMA-reachable pages to the buddy allocator.
            if let Some(ring_dma) = self.virtqueue_dma.lock().take() {
                core::mem::forget(ring_dma);
            }
            {
                let mut pool = self.legacy_dma_pool.lock();
                for hdr in &mut pool.headers {
                    if let Some(dma) = hdr.take() {
                        core::mem::forget(dma);
                    }
                }
                if let Some(dma) = pool.data_4k.take() {
                    core::mem::forget(dma);
                }
                if let Some(dma) = pool.data_64k.take() {
                    core::mem::forget(dma);
                }
            }
            // Quarantine: forget RequestMeta so DmaBuffers are never Drop'd into
            // the buddy. Leave in_use=true so slots are not refilled while the
            // device is sticky-failed (descriptor indices stay allocated too —
            // correct because device_failed blocks new I/O permanently here).
            let mut buffers = self.req_buffers.lock();
            quarantine_in_flight_buffers(&mut buffers);
            drop(buffers);
            if let (Some(id), Some((bme_outcome, iommu_detached))) = (self.pci_id, outcome) {
                crate::pci::panic_if_uncontained_bme(
                    id,
                    bme_outcome,
                    iommu_detached,
                    "runtime reset timeout",
                );
            }
            return Err(BlockError::Offline);
        }

        // Reclaim all in-use request buffers and their DMA resources.
        self.legacy_dma_pool.lock().clear();
        let mut recovered_leaked = 0usize;
        {
            let mut buffers = self.req_buffers.lock();
            for buffer in buffers.iter_mut() {
                if !buffer.in_use {
                    continue;
                }

                let meta = match buffer.pending.take() {
                    Some(m) => m,
                    None => {
                        // No metadata — just release the slot.
                        buffer.in_use = false;
                        continue;
                    }
                };

                let RequestMeta {
                    desc_chain,
                    desc_count,
                    header_status_dma,
                    kind,
                    abandoned,
                    ..
                } = meta;

                if abandoned {
                    recovered_leaked += 1;
                }

                // Scrub DMA buffers before dropping (prevent data leakage).
                unsafe {
                    core::ptr::write_bytes(
                        header_status_dma.virt_ptr(),
                        0,
                        header_status_dma.size(),
                    );
                }

                match kind {
                    RequestKind::Read { data_dma, .. } | RequestKind::Write { data_dma, .. } => unsafe {
                        core::ptr::write_bytes(data_dma.virt_ptr(), 0, data_dma.size());
                        // data_dma dropped here → IOMMU unmap
                    },
                    RequestKind::Flush => {}
                }
                // header_status_dma dropped here → IOMMU unmap

                // Free descriptors back to the queue pool.
                for idx in desc_chain.iter().take(desc_count) {
                    self.queue.free_desc(*idx);
                }

                buffer.in_use = false;
            }
        }

        // Reset virtqueue software state: used index, descriptor allocation.
        self.queue.last_used_idx.store(0, Ordering::Relaxed);
        self.queue.clear_fatal();

        {
            let qsz = self.queue.size as usize;

            // Lock ordering: alloc_bitmap → free_list (consistent with alloc/free paths).
            let mut alloc = self.queue.alloc_bitmap.lock();
            alloc.clear();
            alloc.resize(qsz, false);

            let mut free = self.queue.free_list.lock();
            free.clear();
            free.reserve(qsz);
            for i in (0..self.queue.size).rev() {
                free.push(i);
            }
        }

        // Clear ring memory so used/avail indices restart from 0.
        unsafe {
            let qsz = self.queue.size;
            core::ptr::write_bytes(self.queue.desc, 0, qsz as usize);
            let avail_bytes = 4 + 2 * qsz as usize + 2;
            core::ptr::write_bytes(self.queue.avail as *mut u8, 0, avail_bytes);
            let used_bytes = 4 + 8 * qsz as usize + 2;
            core::ptr::write_bytes(self.queue.used as *mut u8, 0, used_bytes);
        }

        // Decrement global leaked counter for resources we recovered.
        if recovered_leaked != 0 {
            let _ =
                TIMEOUT_LEAKED_REQUESTS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    v.checked_sub(recovered_leaked)
                });
        }

        // Re-initialize the device: ACKNOWLEDGE → DRIVER → features → FEATURES_OK → queue → DRIVER_OK.
        let driver_features = self.features;
        unsafe {
            self.transport.set_status(VIRTIO_STATUS_ACKNOWLEDGE);

            let status = self.transport.status();
            self.transport.set_status(status | VIRTIO_STATUS_DRIVER);

            // Re-read authoritative device features after reset and ensure the
            // device did not drop negotiated features or toggle read-only state.
            let reset_device_features = self.transport.device_features();
            if (reset_device_features & driver_features) != driver_features
                || (reset_device_features & blk_features::VIRTIO_BLK_F_RO)
                    != (driver_features & blk_features::VIRTIO_BLK_F_RO)
            {
                let status = self.transport.status();
                self.transport.set_status(status | VIRTIO_STATUS_FAILED);
                klog!(
                    Error,
                    "[virtio-blk] post-reset device feature set changed (wanted={:#x}, got={:#x})",
                    driver_features,
                    reset_device_features
                );
                return Err(BlockError::NotSupported);
            }

            self.transport.write_driver_features(driver_features);

            let status = self.transport.status();
            self.transport
                .set_status(status | VIRTIO_STATUS_FEATURES_OK);

            let status = self.transport.status();
            if status & VIRTIO_STATUS_FEATURES_OK == 0 {
                self.transport.set_status(status | VIRTIO_STATUS_FAILED);
                klog!(
                    Error,
                    "[virtio-blk] R106-3: FEATURES_OK not accepted after reset"
                );
                return Err(BlockError::NotSupported);
            }

            // Revalidate the entire published geometry before restoring DRIVER_OK.
            let reset_geometry = read_geometry(
                driver_features,
                || self.transport.config_generation(),
                |offset| self.transport.read_config_u32(offset),
                |offset| {
                    let mut byte = [0u8; 1];
                    self.transport
                        .read_config_bytes(offset, &mut byte)
                        .then_some(byte[0])
                },
            );
            if let Err(err) =
                validate_reset_geometry((self.geometry, self.physical_block_size), reset_geometry)
            {
                let status = self.transport.status();
                self.transport.set_status(status | VIRTIO_STATUS_FAILED);
                klog!(
                    Error,
                    "[virtio-blk] geometry changed or became invalid across reset"
                );
                return Err(err);
            }

            // Validate queue size is still compatible.
            let queue_size_max = self.transport.queue_max(0);
            if self.queue.size == 0 || self.queue.size > queue_size_max {
                let status = self.transport.status();
                self.transport.set_status(status | VIRTIO_STATUS_FAILED);
                klog!(
                    Error,
                    "[virtio-blk] R106-3: queue size {} exceeds max {} after reset",
                    self.queue.size,
                    queue_size_max
                );
                return Err(BlockError::NotSupported);
            }

            self.transport.setup_queue(
                0,
                self.queue.size,
                self.queue.desc_phys,
                self.queue.avail_phys,
                self.queue.used_phys,
            );
            self.transport.queue_ready(0, true);

            let status = self.transport.status();
            self.transport.set_status(status | VIRTIO_STATUS_DRIVER_OK);
        }

        // The status write is a request, not evidence that the
        // device accepted the recovered queue. Keep failure sticky unless a
        // readback proves DRIVER_OK and proves FAILED clear.
        mb();
        let recovered_status = unsafe { self.transport.status() };
        if recovered_status & VIRTIO_STATUS_DRIVER_OK == 0
            || recovered_status & VIRTIO_STATUS_FAILED != 0
        {
            if recovered_status & VIRTIO_STATUS_FAILED == 0 {
                unsafe {
                    self.transport
                        .set_status(recovered_status | VIRTIO_STATUS_FAILED);
                }
            }
            klog!(
                Error,
                "[virtio-blk] RF180-21: device {} rejected DRIVER_OK after reset (status={:#x})",
                self.name,
                recovered_status
            );
            return Err(BlockError::Io);
        }

        // Recovery is hardware-acknowledged; only this point may reopen I/O.
        self.device_failed.store(false, Ordering::Release);
        klog!(
            Warn,
            "[virtio-blk] R106-3: device {} reset successful, recovered {} abandoned requests",
            self.name,
            recovered_leaked
        );
        Ok(())
    }

    /// Acquire a DMA bounce buffer, reusing a cached Legacy-mode buffer when
    /// IOMMU is strictly inactive (`mm::dma::is_iommu_legacy()`). Any IOMMU
    /// probing/active/failed state drops cached buffers and delegates to
    /// on-demand `alloc_dma_buffer()`.
    fn acquire_dma_buffer(
        &self,
        size: usize,
        is_header: bool,
        direction: DmaDirection,
    ) -> Result<DmaBuffer, mm::dma::DmaError> {
        const LARGE_POOL_BYTES: usize = 64 * 1024;
        if mm::dma::is_iommu_legacy() {
            if is_header && size <= 4096 {
                let mut pool = self.legacy_dma_pool.lock();
                for slot in &mut pool.headers {
                    if let Some(buf) = slot.take() {
                        if !buf.is_iommu_mapped() && buf.size() >= size {
                            return Ok(buf);
                        }
                        drop(buf);
                    }
                }
            } else if !is_header && size <= 4096 {
                let mut pool = self.legacy_dma_pool.lock();
                if let Some(buf) = pool.data_4k.take() {
                    if !buf.is_iommu_mapped() && buf.size() >= size {
                        return Ok(buf);
                    }
                    drop(buf);
                }
            } else if !is_header && size <= LARGE_POOL_BYTES {
                let mut pool = self.legacy_dma_pool.lock();
                if let Some(buf) = pool.data_64k.take() {
                    if !buf.is_iommu_mapped() && buf.size() >= size {
                        return Ok(buf);
                    }
                    drop(buf);
                }
                drop(pool);
                // Allocate the full 64 KiB pool size so coalesced multi-block
                // journal/checkpoint writes up to 16 blocks (including 9-10
                // block FileCreate/unlink precommits) hit the cached slot.
                return alloc_dma_buffer_for_domain(self.dma_domain, LARGE_POOL_BYTES, direction);
            }
        } else {
            self.legacy_dma_pool.lock().clear();
        }
        alloc_dma_buffer_for_domain(self.dma_domain, size, direction)
    }

    /// Return a cleanly retired Legacy-mode 4 KiB or 64 KiB DMA buffer to the
    /// pool. IOMMU-mapped or other-sized buffers are always dropped so
    /// `DmaBuffer::drop()` unmaps and scrubs them immediately.
    fn recycle_dma_buffer(&self, buf: DmaBuffer, is_header: bool) {
        const LARGE_POOL_BYTES: usize = 64 * 1024;
        if !buf.is_iommu_mapped() && mm::dma::is_iommu_legacy() {
            if is_header && buf.size() == 4096 {
                let mut pool = self.legacy_dma_pool.lock();
                for slot in &mut pool.headers {
                    if slot.is_none() {
                        *slot = Some(buf);
                        return;
                    }
                }
            } else if !is_header && buf.size() == 4096 {
                let mut pool = self.legacy_dma_pool.lock();
                if pool.data_4k.is_none() {
                    pool.data_4k = Some(buf);
                    return;
                }
            } else if !is_header && buf.size() == LARGE_POOL_BYTES {
                let mut pool = self.legacy_dma_pool.lock();
                if pool.data_64k.is_none() {
                    pool.data_64k = Some(buf);
                    return;
                }
            }
        }
        drop(buf);
    }

    /// Process a single synchronous request.
    fn do_request(&self, sector: u64, mut data: SyncRequestData<'_>) -> Result<usize, BlockError> {
        // Reject I/O immediately if device is failed/resetting.
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        let is_write = data.is_write();
        let buf_len = data.len();
        if is_write && self.read_only {
            return Err(BlockError::ReadOnly);
        }

        if buf_len > u32::MAX as usize {
            return Err(BlockError::Invalid);
        }
        // One checked conversion from public logical LBA to wire units.
        let header_sector = self.geometry.virtio_header_sector(sector, buf_len)?;

        let _lock = self.lock.lock();
        // Pair the optimistic fast rejection above with a serialized check.
        // A publication rollback/reset can set the sticky failure bit while a
        // request waits for this lock; it must not submit after reset completes.
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }

        // A malformed used-ring entry poisons the queue even
        // when no request is currently outstanding. Reset before allocating a
        // new request so a fatal queue cannot degrade into a permanent Busy
        // response with no recovery trigger.
        if self.queue.is_fatal() {
            self.reset_device(&_lock)?;
        }

        // Get a request buffer
        let buf_idx = {
            let mut buffers = self.req_buffers.lock();
            let idx = buffers.iter().position(|b| !b.in_use);
            match idx {
                Some(i) => {
                    buffers[i].in_use = true;
                    buffers[i].header.req_type = if is_write {
                        blk_types::VIRTIO_BLK_T_OUT
                    } else {
                        blk_types::VIRTIO_BLK_T_IN
                    };
                    buffers[i].header.reserved = 0;
                    buffers[i].header.sector = header_sector; // Use 512-byte sector units
                    buffers[i].status = 0xFF; // Invalid status
                    i
                }
                None => return Err(BlockError::Busy),
            }
        };

        // DMA bounce buffer for header/status with on-demand IOMMU mapping
        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = if header_size + 1 < 32 {
            32
        } else {
            header_size + 1
        };
        let header_status_dma = match self.acquire_dma_buffer(
            header_status_dma_size,
            true,
            DmaDirection::Bidirectional,
        ) {
            Ok(buf) => buf,
            Err(_) => {
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(log_request_failure(
                    request_op_name(is_write),
                    sector,
                    buf_len,
                    BlockError::NoMem,
                ));
            }
        };

        // Copy header to DMA buffer and initialize status to 0xFF (invalid)
        unsafe {
            let header = {
                let buffers = self.req_buffers.lock();
                buffers[buf_idx].header
            };
            core::ptr::write(
                header_status_dma.virt_ptr() as *mut VirtioBlkReqHeader,
                header,
            );
            core::ptr::write(header_status_dma.virt_ptr().add(header_size), 0xFFu8);
        }
        let header_phys = header_status_dma.iova();
        let status_phys = header_status_dma.iova() + header_size as u64;

        // DMA bounce buffer for data with per-device IOMMU domain & direction
        // (writes are read-only `ToDevice`, reads are `FromDevice`).
        let data_dir = if is_write {
            DmaDirection::ToDevice
        } else {
            DmaDirection::FromDevice
        };
        let data_dma = match self.acquire_dma_buffer(buf_len, false, data_dir) {
            Ok(dma) => dma,
            Err(_) => {
                // header_status_dma is dropped automatically here, unmapping from IOMMU
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(log_request_failure(
                    request_op_name(is_write),
                    sector,
                    buf_len,
                    BlockError::NoMem,
                ));
            }
        };

        // For writes: copy caller bytes and zero any unused tail bytes.
        // For reads: zero the target range so a partial device write cannot
        // expose prior sector data from a recycled Legacy buffer.
        match &data {
            SyncRequestData::Write(buf) => unsafe {
                core::ptr::copy_nonoverlapping(buf.as_ptr(), data_dma.virt_ptr(), buf_len);
                if buf_len < data_dma.size() {
                    core::ptr::write_bytes(
                        data_dma.virt_ptr().add(buf_len),
                        0,
                        data_dma.size() - buf_len,
                    );
                }
            },
            SyncRequestData::Read(_) => unsafe {
                core::ptr::write_bytes(data_dma.virt_ptr(), 0, buf_len);
            },
        }

        // Allocate 3 descriptors
        let desc0 = match self.queue.alloc_desc() {
            Some(d) => d,
            None => {
                // DmaBuffers are dropped automatically here
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(BlockError::Busy);
            }
        };
        let desc1 = match self.queue.alloc_desc() {
            Some(d) => d,
            None => {
                self.queue.free_desc(desc0);
                // DmaBuffers are dropped automatically here
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(BlockError::Busy);
            }
        };
        let desc2 = match self.queue.alloc_desc() {
            Some(d) => d,
            None => {
                self.queue.free_desc(desc0);
                self.queue.free_desc(desc1);
                // DmaBuffers are dropped automatically here
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(BlockError::Busy);
            }
        };

        unsafe {
            // Descriptor 0: Header (device reads)
            let d0 = self.queue.desc(desc0);
            d0.addr = header_phys;
            d0.len = core::mem::size_of::<VirtioBlkReqHeader>() as u32;
            d0.flags = VRING_DESC_F_NEXT;
            d0.next = desc1;

            // Descriptor 1: Data buffer (use DMA bounce buffer)
            let d1 = self.queue.desc(desc1);
            d1.addr = data_dma.iova();
            d1.len = buf_len as u32;
            d1.flags = VRING_DESC_F_NEXT | if is_write { 0 } else { VRING_DESC_F_WRITE };
            d1.next = desc2;

            // Descriptor 2: Status (device writes)
            let d2 = self.queue.desc(desc2);
            d2.addr = status_phys;
            d2.len = 1;
            d2.flags = VRING_DESC_F_WRITE;
            d2.next = 0;
        }

        let request_kind = match &mut data {
            SyncRequestData::Read(buf) => RequestKind::Read {
                data_dma,
                data_len: buf_len,
            },
            SyncRequestData::Write(_) => RequestKind::Write {
                data_dma,
                data_len: buf_len,
            },
        };

        // Store request metadata BEFORE pushing to available ring.
        // DmaBuffers are moved into RequestMeta, ownership transferred.
        {
            let mut buffers = self.req_buffers.lock();
            buffers[buf_idx].pending = Some(RequestMeta {
                head: desc0,
                desc_chain: [desc0, desc1, desc2],
                desc_count: 3,
                header_status_dma,
                header_size,
                kind: request_kind,
                abandoned: false,
            });
        }

        unsafe {
            // Push to available ring
            self.queue.push_avail(desc0);
        }

        // Notify device
        mb();
        self.notify();

        // Poll for completion using proper request matching
        let mut wait = RequestWait::start();
        let mut completion: Option<Result<usize, BlockError>> = None;

        while wait_should_continue(completion.is_none(), self.queue.is_fatal(), wait.expired()) {
            // Process all pending completions
            while let Some(used) = self.queue.pop_used() {
                match self.complete_used_entry(used) {
                    Some(RequestCompletion::Io(res)) => {
                        completion = Some(res.and_then(|completed| match (&mut data, completed) {
                            (
                                SyncRequestData::Read(destination),
                                CompletedIo::Read { data_dma, data_len },
                            ) => {
                                if data_len > data_dma.size() {
                                    klog!(
                                        Error,
                                        "[virtio-blk] read completion exceeds DMA payload data_len={} dma_size={}",
                                        data_len,
                                        data_dma.size()
                                    );
                                    return Err(BlockError::Io);
                                }
                                // SAFETY: the used chain retired before this owned
                                // buffer was returned; no device/caller alias remains.
                                let bytes = unsafe { data_dma.as_slice() };
                                let copied = copy_read_result(destination, &bytes[..data_len]).inspect_err(|error| {
                                    klog!(
                                        Error,
                                        "[virtio-blk] read completion length mismatch data_len={} expected={}",
                                        data_len,
                                        destination.len()
                                    );
                                });
                                if copied.is_ok() {
                                    self.recycle_dma_buffer(data_dma, false);
                                }
                                copied
                            }
                            (SyncRequestData::Write(_), CompletedIo::Write(count)) => Ok(count),
                            _ => {
                                klog!(
                                    Error,
                                    "[virtio-blk] completion kind does not match the submitted request"
                                );
                                Err(BlockError::Io)
                            }
                        }));
                        break;
                    }
                    Some(RequestCompletion::Flush(_)) => {
                        // Unexpected flush completion during I/O wait
                        klog!(Error,
                            "[virtio-blk] unexpected flush completion while waiting for I/O head={}",
                            desc0
                        );
                    }
                    None => {
                        // Stale completion handled, continue polling
                    }
                }
            }

            if completion.is_some() {
                break;
            }

            let _ = wait.spend();
            core::hint::spin_loop();
        }

        // Handle timeout by marking request as abandoned
        let result = match completion {
            Some(res) => res,
            None => {
                // Timeout - mark request as abandoned (resources freed on late completion)
                let leaked = TIMEOUT_LEAKED_REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
                {
                    let mut buffers = self.req_buffers.lock();
                    if let Some(meta) = buffers[buf_idx].pending.as_mut() {
                        meta.abandoned = true;
                    }
                }
                let spins_spent = wait.spins_spent();
                if self.queue.is_fatal() {
                    klog!(
                        Error,
                        "[virtio-blk] request aborted by used-ring quarantine head={} sector={} bytes={} spins={}, \
                         buffers pinned (reset required, total leaked={})",
                        desc0,
                        sector,
                        buf_len,
                        spins_spent,
                        leaked
                    );
                } else {
                    klog!(
                        Error,
                        "[virtio-blk] request wait budget expired head={} sector={} bytes={} spins={}, \
                         buffers pinned (reset required, total leaked={})",
                        desc0,
                        sector,
                        buf_len,
                        spins_spent,
                        leaked
                    );
                }
                // Leave req_buffers[buf_idx].in_use = true to prevent reuse until device completes
                // Attempt device reset to recover resources.
                if let Err(BlockError::Offline) = self.reset_device(&_lock) {
                    return Err(BlockError::Offline);
                }
                return Err(BlockError::Io);
            }
        };

        // Resources are now freed by complete_used_entry()
        // No need to free DMA buffers or release buffer slot here

        result
    }

    /// Pipeline two independent synchronous writes in one virtqueue notify
    /// round-trip (VirtIO 1.2 compliant: both complete before any subsequent
    /// flush barrier is submitted). Falls back cleanly to sequential writes
    /// if resource allocation fails before submission.
    fn do_write_pair(&self, reqs: [(u64, &[u8]); 2]) -> Result<(), BlockError> {
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let mut header_sectors = [0u64; 2];
        for i in 0..2 {
            let (sector, buf) = reqs[i];
            if buf.len() > u32::MAX as usize {
                return Err(BlockError::Invalid);
            }
            header_sectors[i] = self.geometry.virtio_header_sector(sector, buf.len())?;
        }

        let _lock = self.lock.lock();
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if self.queue.is_fatal() {
            self.reset_device(&_lock)?;
        }

        // Acquire two request buffer slots atomically before allocating DMA/descs.
        let mut buf_indices = [0usize; 2];
        {
            let mut buffers = self.req_buffers.lock();
            let mut found = 0usize;
            for (idx, b) in buffers.iter().enumerate() {
                if !b.in_use {
                    buf_indices[found] = idx;
                    found += 1;
                    if found == 2 {
                        break;
                    }
                }
            }
            if found < 2 {
                return Err(BlockError::Busy);
            }
            for i in 0..2 {
                let slot = &mut buffers[buf_indices[i]];
                slot.in_use = true;
                slot.header.req_type = blk_types::VIRTIO_BLK_T_OUT;
                slot.header.reserved = 0;
                slot.header.sector = header_sectors[i];
                slot.status = 0xFF;
            }
        }

        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = if header_size + 1 < 32 {
            32
        } else {
            header_size + 1
        };

        let mut hdr_dmas: [Option<DmaBuffer>; 2] = [None, None];
        let mut data_dmas: [Option<DmaBuffer>; 2] = [None, None];
        let mut descs: [[u16; 3]; 2] = [[0; 3]; 2];
        let mut desc_allocated = [0usize; 2];

        let release_pre_submit =
            |buf_indices: [usize; 2], descs: [[u16; 3]; 2], desc_allocated: [usize; 2]| {
                for i in 0..2 {
                    for k in 0..desc_allocated[i] {
                        self.queue.free_desc(descs[i][k]);
                    }
                }
                let mut buffers = self.req_buffers.lock();
                for i in 0..2 {
                    buffers[buf_indices[i]].in_use = false;
                }
            };

        for i in 0..2 {
            let hdr = match self.acquire_dma_buffer(
                header_status_dma_size,
                true,
                DmaDirection::Bidirectional,
            ) {
                Ok(b) => b,
                Err(_) => {
                    release_pre_submit(buf_indices, descs, desc_allocated);
                    return Err(BlockError::NoMem);
                }
            };
            let data_buf = reqs[i].1;
            let data = match self.acquire_dma_buffer(data_buf.len(), false, DmaDirection::ToDevice)
            {
                Ok(b) => b,
                Err(_) => {
                    drop(hdr);
                    release_pre_submit(buf_indices, descs, desc_allocated);
                    return Err(BlockError::NoMem);
                }
            };
            for k in 0..3 {
                match self.queue.alloc_desc() {
                    Some(d) => {
                        descs[i][k] = d;
                        desc_allocated[i] = k + 1;
                    }
                    None => {
                        drop(data);
                        drop(hdr);
                        release_pre_submit(buf_indices, descs, desc_allocated);
                        return Err(BlockError::Busy);
                    }
                }
            }
            hdr_dmas[i] = Some(hdr);
            data_dmas[i] = Some(data);
        }

        // Populate headers, copy payloads, wire descriptor chains, and publish metadata.
        for i in 0..2 {
            let hdr_dma = hdr_dmas[i].take().unwrap();
            let data_dma = data_dmas[i].take().unwrap();
            let buf = reqs[i].1;
            let buf_len = buf.len();
            unsafe {
                let header = self.req_buffers.lock()[buf_indices[i]].header;
                core::ptr::write(hdr_dma.virt_ptr() as *mut VirtioBlkReqHeader, header);
                core::ptr::write(hdr_dma.virt_ptr().add(header_size), 0xFFu8);
                core::ptr::copy_nonoverlapping(buf.as_ptr(), data_dma.virt_ptr(), buf_len);
                if buf_len < data_dma.size() {
                    core::ptr::write_bytes(
                        data_dma.virt_ptr().add(buf_len),
                        0,
                        data_dma.size() - buf_len,
                    );
                }
                let [desc0, desc1, desc2] = descs[i];
                let d0 = self.queue.desc(desc0);
                d0.addr = hdr_dma.iova();
                d0.len = header_size as u32;
                d0.flags = VRING_DESC_F_NEXT;
                d0.next = desc1;

                let d1 = self.queue.desc(desc1);
                d1.addr = data_dma.iova();
                d1.len = buf_len as u32;
                d1.flags = VRING_DESC_F_NEXT;
                d1.next = desc2;

                let d2 = self.queue.desc(desc2);
                d2.addr = hdr_dma.iova() + header_size as u64;
                d2.len = 1;
                d2.flags = VRING_DESC_F_WRITE;
                d2.next = 0;
            }
            let mut buffers = self.req_buffers.lock();
            buffers[buf_indices[i]].pending = Some(RequestMeta {
                head: descs[i][0],
                desc_chain: descs[i],
                desc_count: 3,
                header_status_dma: hdr_dma,
                header_size,
                kind: RequestKind::Write {
                    data_dma,
                    data_len: buf_len,
                },
                abandoned: false,
            });
        }

        // Push both chains to avail ring and ring doorbell ONCE.
        unsafe {
            self.queue.push_avail(descs[0][0]);
            self.queue.push_avail(descs[1][0]);
        }
        mb();
        self.notify();

        let mut wait = RequestWait::start();
        let mut completed_count = 0usize;
        let mut first_err: Option<BlockError> = None;

        while wait_should_continue(completed_count < 2, self.queue.is_fatal(), wait.expired()) {
            while let Some(used) = self.queue.pop_used() {
                match self.complete_used_entry(used) {
                    Some(RequestCompletion::Io(res)) => {
                        completed_count += 1;
                        match res {
                            Ok(CompletedIo::Write(_)) => {}
                            Ok(_) => {
                                if first_err.is_none() {
                                    first_err = Some(BlockError::Io);
                                }
                            }
                            Err(e) => {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                        }
                    }
                    Some(RequestCompletion::Flush(_)) => {
                        klog!(
                            Error,
                            "[virtio-blk] unexpected flush completion during batched write wait"
                        );
                    }
                    None => {}
                }
            }
            if completed_count >= 2 {
                break;
            }
            let _ = wait.spend();
            core::hint::spin_loop();
        }

        if completed_count < 2 {
            let mut abandoned_now = 0usize;
            {
                let mut buffers = self.req_buffers.lock();
                for &idx in &buf_indices {
                    if let Some(meta) = buffers[idx].pending.as_mut() {
                        if !meta.abandoned {
                            meta.abandoned = true;
                            abandoned_now += 1;
                        }
                    }
                }
            }
            if abandoned_now > 0 {
                let _ = TIMEOUT_LEAKED_REQUESTS.fetch_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |v| v.checked_add(abandoned_now),
                );
            }
            if let Err(BlockError::Offline) = self.reset_device(&_lock) {
                return Err(BlockError::Offline);
            }
            return Err(BlockError::Io);
        }

        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl BlockDevice for VirtioBlkDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.geometry.sector_size()
    }

    fn physical_block_size(&self) -> u32 {
        self.physical_block_size
    }

    fn max_sectors_per_bio(&self) -> u32 {
        // Conservative limit for now
        128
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

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        if let Err(error) = bio.validate(
            self.sector_size(),
            self.max_sectors_per_bio(),
            self.capacity_sectors(),
        ) {
            bio.complete(Err(error));
            return Err(error);
        }
        // A BIO security tag is part of the device boundary, not
        // advisory metadata.  Enforce the same file-permission hook used by
        // VFS before touching DMA buffers or issuing a device request.  A
        // missing tag is treated as an internal/kernel-originated BIO and is
        // left to the caller's higher-level authorization contract; a present
        // tag must never be silently ignored.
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

        // Synchronous fallback: process the BIO immediately using do_request/flush.
        // A proper async implementation would queue the BIO and use interrupt-driven
        // completion. This fallback enables page cache writeback and basic BIO users.
        let result: BioResult = match bio.op {
            BioOp::Read => {
                if bio.vecs.is_empty() {
                    Err(BlockError::Invalid)
                } else if bio.vecs.len() == 1 {
                    // Single vector - use directly
                    // The request exclusively owns its writable destination.
                    let buf = bio.vecs[0].as_mut_slice();
                    self.do_request(bio.sector, SyncRequestData::Read(buf))
                } else {
                    // Multi-vector scatter-gather: process sequentially
                    let mut current_sector = bio.sector;
                    let sector_size = u64::from(self.geometry.sector_size());
                    let mut total_bytes = 0usize;
                    let mut err: Option<BlockError> = None;

                    for bv in bio.vecs.iter_mut() {
                        // Read len before mutable borrow
                        let bv_len = bv.len() as u64;
                        let sectors = match bv_len.checked_div(sector_size) {
                            Some(s) if s > 0 => s,
                            _ => {
                                err = Some(BlockError::Invalid);
                                break;
                            }
                        };

                        // This vector remains owned by the request across the call.
                        let buf = bv.as_mut_slice();
                        match self.do_request(current_sector, SyncRequestData::Read(buf)) {
                            Ok(n) => {
                                total_bytes += n;
                                match current_sector.checked_add(sectors) {
                                    Some(next) => current_sector = next,
                                    None => {
                                        err = Some(BlockError::Invalid);
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }

                    err.map_or(Ok(total_bytes), Err)
                }
            }
            BioOp::Write => {
                if bio.vecs.is_empty() {
                    Err(BlockError::Invalid)
                } else if bio.vecs.len() == 1 {
                    // Borrow initialized bytes from the owned vector.
                    let buf = bio.vecs[0].as_slice();
                    self.do_request(bio.sector, SyncRequestData::Write(buf))
                } else {
                    // Multi-vector scatter-gather: process sequentially
                    let mut current_sector = bio.sector;
                    let sector_size = u64::from(self.geometry.sector_size());
                    let mut total_bytes = 0usize;
                    let mut err: Option<BlockError> = None;

                    for bv in bio.vecs.iter_mut() {
                        // Read len before mutable borrow
                        let bv_len = bv.len() as u64;
                        let sectors = match bv_len.checked_div(sector_size) {
                            Some(s) if s > 0 => s,
                            _ => {
                                err = Some(BlockError::Invalid);
                                break;
                            }
                        };

                        // Borrow initialized bytes from the owned vector.
                        let buf = bv.as_slice();
                        match self.do_request(current_sector, SyncRequestData::Write(buf)) {
                            Ok(n) => {
                                total_bytes += n;
                                match current_sector.checked_add(sectors) {
                                    Some(next) => current_sector = next,
                                    None => {
                                        err = Some(BlockError::Invalid);
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }

                    err.map_or(Ok(total_bytes), Err)
                }
            }
            BioOp::Flush => self.flush().map(|_| 0),
            BioOp::Discard => {
                // TRIM/Discard not supported by this driver
                Err(BlockError::NotSupported)
            }
        };

        // Complete the BIO (calls completion callback if set)
        bio.complete(result);

        // Convert BioResult to submit_bio result
        result.map(|_| ())
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.do_request(sector, SyncRequestData::Read(buf))
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.do_request(sector, SyncRequestData::Write(buf))
    }

    fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
        if writes.len() == 2 && mm::dma::is_iommu_legacy() {
            match self.do_write_pair([writes[0], writes[1]]) {
                Ok(()) => return Ok(()),
                Err(BlockError::Busy | BlockError::NoMem) => {
                    // Fall through to sequential single-request path under pressure.
                }
                Err(e) => return Err(e),
            }
        }
        for (idx, &(sector, buf)) in writes.iter().enumerate() {
            let written = match self.do_request(sector, SyncRequestData::Write(buf)) {
                Ok(written) => written,
                Err(BlockError::NoMem | BlockError::Busy) if idx > 0 => return Err(BlockError::Io),
                Err(e) => return Err(e),
            };
            if written != buf.len() {
                return Err(BlockError::Io);
            }
        }
        Ok(())
    }

    fn durability(&self) -> crate::DurabilityGuarantee {
        // flush() below returns Ok without the feature. The spec lets a
        // driver deduce write-through then, but legacy devices make that unsafe
        // to promise, so only a negotiated barrier counts.
        if self.features & blk_features::VIRTIO_BLK_F_FLUSH != 0 {
            crate::DurabilityGuarantee::FlushBarrier
        } else {
            crate::DurabilityGuarantee::Unsupported
        }
    }

    fn supports_coalesced_write(&self) -> bool {
        true
    }

    fn flush(&self) -> Result<(), BlockError> {
        // Reject I/O immediately if device is failed/resetting.
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }

        if self.features & blk_features::VIRTIO_BLK_F_FLUSH == 0 {
            return Ok(()); // No flush support, assume write-through
        }

        let _lock = self.lock.lock();
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }

        // Recover a poisoned queue before issuing a standalone
        // flush; otherwise a malformed completion with no pending I/O would
        // leave every later flush permanently Busy.
        if self.queue.is_fatal() {
            self.reset_device(&_lock)?;
        }

        // Acquire a request buffer slot
        let buf_idx = {
            let mut buffers = self.req_buffers.lock();
            let idx = buffers.iter().position(|b| !b.in_use);
            match idx {
                Some(i) => {
                    buffers[i].in_use = true;
                    buffers[i].header.req_type = blk_types::VIRTIO_BLK_T_FLUSH;
                    buffers[i].header.reserved = 0;
                    buffers[i].header.sector = 0; // Sector is ignored for flush
                    buffers[i].status = 0xFF;
                    i
                }
                None => return Err(BlockError::Busy),
            }
        };

        // DMA buffer for header + status with on-demand IOMMU mapping
        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = if header_size + 1 < 32 {
            32
        } else {
            header_size + 1
        };
        let header_status_dma = match self.acquire_dma_buffer(
            header_status_dma_size,
            true,
            DmaDirection::Bidirectional,
        ) {
            Ok(buf) => buf,
            Err(_) => {
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(log_request_failure("flush", 0, 0, BlockError::NoMem));
            }
        };

        // Write header and initialize status byte
        unsafe {
            let header = {
                let buffers = self.req_buffers.lock();
                buffers[buf_idx].header
            };
            core::ptr::write(
                header_status_dma.virt_ptr() as *mut VirtioBlkReqHeader,
                header,
            );
            core::ptr::write(header_status_dma.virt_ptr().add(header_size), 0xFFu8);
        }
        let header_phys = header_status_dma.iova();
        let status_phys = header_status_dma.iova() + header_size as u64;

        // Allocate descriptors (header + status, no data buffer for flush)
        let desc0 = match self.queue.alloc_desc() {
            Some(d) => d,
            None => {
                // DmaBuffer is dropped automatically here
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(BlockError::Busy);
            }
        };
        let desc1 = match self.queue.alloc_desc() {
            Some(d) => d,
            None => {
                self.queue.free_desc(desc0);
                // DmaBuffer is dropped automatically here
                self.req_buffers.lock()[buf_idx].in_use = false;
                return Err(BlockError::Busy);
            }
        };

        unsafe {
            // Descriptor 0: Header (device reads)
            let d0 = self.queue.desc(desc0);
            d0.addr = header_phys;
            d0.len = core::mem::size_of::<VirtioBlkReqHeader>() as u32;
            d0.flags = VRING_DESC_F_NEXT;
            d0.next = desc1;

            // Descriptor 1: Status (device writes)
            let d1 = self.queue.desc(desc1);
            d1.addr = status_phys;
            d1.len = 1;
            d1.flags = VRING_DESC_F_WRITE;
            d1.next = 0;
        }

        // Store request metadata BEFORE pushing to available ring
        // DmaBuffer is moved into RequestMeta, ownership transferred
        {
            let mut buffers = self.req_buffers.lock();
            buffers[buf_idx].pending = Some(RequestMeta {
                head: desc0,
                desc_chain: [desc0, desc1, 0], // Only 2 descriptors for flush
                desc_count: 2,
                header_status_dma,
                header_size,
                kind: RequestKind::Flush,
                abandoned: false,
            });
        }

        unsafe {
            // Push to available ring
            self.queue.push_avail(desc0);
        }

        // Notify device
        mb();
        self.notify();

        // Poll for completion using proper request matching
        let mut wait = RequestWait::start();
        let mut completion: Option<Result<(), BlockError>> = None;

        while wait_should_continue(completion.is_none(), self.queue.is_fatal(), wait.expired()) {
            // Process all pending completions
            while let Some(used) = self.queue.pop_used() {
                match self.complete_used_entry(used) {
                    Some(RequestCompletion::Flush(res)) => {
                        completion = Some(res);
                        break;
                    }
                    Some(RequestCompletion::Io(_)) => {
                        // Unexpected I/O completion during flush wait
                        klog!(Error,
                            "[virtio-blk] unexpected I/O completion while waiting for flush head={}",
                            desc0
                        );
                    }
                    None => {
                        // Stale completion handled, continue polling
                    }
                }
            }

            if completion.is_some() {
                break;
            }

            let _ = wait.spend();
            core::hint::spin_loop();
        }

        // Handle timeout by marking request as abandoned
        let result = match completion {
            Some(res) => res,
            None => {
                // Timeout - mark request as abandoned (resources freed on late completion)
                let leaked = TIMEOUT_LEAKED_REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
                {
                    let mut buffers = self.req_buffers.lock();
                    if let Some(meta) = buffers[buf_idx].pending.as_mut() {
                        meta.abandoned = true;
                    }
                }
                let spins_spent = wait.spins_spent();
                if self.queue.is_fatal() {
                    klog!(
                        Error,
                        "[virtio-blk] flush aborted by used-ring quarantine head={} spins={}, buffers pinned (reset required, total leaked={})",
                        desc0,
                        spins_spent,
                        leaked
                    );
                } else {
                    klog!(
                        Error,
                        "[virtio-blk] flush wait budget expired head={} spins={}, buffers pinned (reset required, total leaked={})",
                        desc0,
                        spins_spent,
                        leaked
                    );
                }
                // Attempt device reset to recover resources.
                if let Err(BlockError::Offline) = self.reset_device(&_lock) {
                    return Err(BlockError::Offline);
                }
                return Err(BlockError::Io);
            }
        };

        // Resources are now freed by complete_used_entry()
        // No need to free DMA buffers or release buffer slot here

        result
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        // A probe result is not a completed kernel publication.
        // If block-registry or devfs admission fails after DRIVER_OK, serialize
        // against I/O, make failure sticky, and prove DMA quiescence before the
        // RAII probe guard releases queue/IOMMU ownership.
        let _lock = self.lock.lock();
        self.device_failed.store(true, Ordering::Release);

        const PUBLICATION_RESET_ACK_SPINS: u32 = 1_000_000;
        let reset_acked = unsafe {
            self.transport
                .reset_and_await_ack(PUBLICATION_RESET_ACK_SPINS)
        };
        mb();
        if reset_acked {
            return Ok(());
        }

        // BME clear stops new transactions but cannot prove that
        // posted DMA writes have drained. Reset acknowledgement is the only
        // ownership-release proof, so every unacknowledged reset returns an
        // error and makes the probe guard quarantine the final Arc. We still
        // disable BME, detach any IOMMU entry, and quarantine the ring DMA as
        // defense in depth.
        if let Some(ring_dma) = self.virtqueue_dma.lock().take() {
            core::mem::forget(ring_dma);
        }
        let teardown = contain_unacked_pci_reset(
            self.pci_id,
            self.iommu_attached,
            "unpublished rollback",
            crate::pci::disable_bus_master,
            crate::pci::detach_or_verify_iommu_isolated,
        );
        if let (Some(id), Some((outcome, iommu_detached))) = (self.pci_id, teardown) {
            crate::pci::panic_if_uncontained_bme(
                id,
                outcome,
                iommu_detached,
                "unpublished rollback",
            );
        }

        Err(BlockError::Offline)
    }
}

/// Fail-closed containment for an unacknowledged VirtIO reset.
///
/// Never panics: attempts to clear PCI MSE/BME, classifies `Cleared` /
/// `DeviceGone` / `StillEnabled`, retires the IOMMU context entry when
/// attached so DMA is cut off even if BME sticks on readback, and logs the
/// actual outcome (including any IOMMU detach failure) for operators. Callers
/// must keep `device_failed` sticky and quarantine any in-flight/ring DMA buffers.
fn contain_unacked_pci_reset<FDisable, FDetach>(
    pci_id: Option<PciDeviceId>,
    iommu_attached: bool,
    phase: &'static str,
    disable_bme: FDisable,
    detach_iommu: FDetach,
) -> Option<(crate::pci::BusMasterDisableOutcome, bool)>
where
    FDisable: FnOnce(PciDeviceId) -> crate::pci::BusMasterDisableOutcome,
    FDetach: FnOnce(PciDeviceId) -> bool,
{
    let Some(pci_id) = pci_id else {
        klog!(
            Error,
            "[virtio-blk] MMIO transport did not acknowledge reset during {}; marking device offline",
            phase
        );
        return None;
    };

    let outcome = disable_bme(pci_id);
    let iommu_detached = if iommu_attached {
        let ok = detach_iommu(pci_id);
        if !ok {
            klog!(
                Error,
                "[virtio-blk] IOMMU detach failed for PCI {:02x}:{:02x}.{} during {}; retaining DMA quarantine",
                pci_id.bus,
                pci_id.device,
                pci_id.function,
                phase
            );
        }
        ok
    } else {
        false
    };
    match outcome {
        crate::pci::BusMasterDisableOutcome::Cleared => {}
        crate::pci::BusMasterDisableOutcome::DeviceGone => {
            klog!(
                Warn,
                "[virtio-blk] PCI {:02x}:{:02x}.{} vanished (0xFFFF) during {} (iommu_detached={}); quarantining DMA and taking offline",
                pci_id.bus,
                pci_id.device,
                pci_id.function,
                phase,
                iommu_detached
            );
        }
        crate::pci::BusMasterDisableOutcome::StillEnabled => {
            klog!(
                Error,
                "[virtio-blk] PCI {:02x}:{:02x}.{} kept MSE/BME set during {} (iommu_detached={}); quarantining DMA and taking offline",
                pci_id.bus,
                pci_id.device,
                pci_id.function,
                phase,
                iommu_detached
            );
        }
    }
    Some((outcome, iommu_detached))
}

/// Quarantine every in-flight request slot so its `DmaBuffer`s are never
/// returned to the page allocator while a failed/unacked device might still
/// hold stale references.
fn quarantine_in_flight_buffers<T>(buffers: &mut [RequestSlot<T>]) {
    for buffer in buffers.iter_mut() {
        if !buffer.in_use {
            continue;
        }
        if let Some(m) = buffer.pending.take() {
            core::mem::forget(m);
        }
        // Keep in_use=true: slot must not look free while descs/DMA are
        // quarantined.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn config_geometry(offered: u64, config: &[u8]) -> Result<(BlockGeometry, u32), BlockError> {
        read_geometry(
            offered & SUPPORTED_FEATURES,
            || 0,
            |offset| {
                let bytes: [u8; 4] = config.get(offset..offset + 4)?.try_into().ok()?;
                Some(u32::from_le_bytes(bytes))
            },
            |offset| config.get(offset).copied(),
        )
    }

    #[test]
    fn read_geometry_retries_on_config_generation_change_and_rejects_instability() {
        use blk_features::{VIRTIO_BLK_F_BLK_SIZE, VIRTIO_BLK_F_TOPOLOGY};
        use core::cell::Cell;

        let features = VIRTIO_F_VERSION_1 | VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_TOPOLOGY;
        let mut torn = [0u8; 25];
        torn[..8].copy_from_slice(&0u64.to_le_bytes()); // Invalid if accepted without retry
        torn[20..24].copy_from_slice(&512u32.to_le_bytes());
        torn[24] = 31; // Invalid exponent if accepted without retry

        let mut stable = [0u8; 25];
        stable[..8].copy_from_slice(&256u64.to_le_bytes());
        stable[20..24].copy_from_slice(&512u32.to_le_bytes());
        stable[24] = 3;

        // First snapshot experiences a 32-bit MMIO generation change whose low
        // 8 bits match (0x0000_0001 -> 0x0000_0101); second is stable.
        let gen_reads = Cell::new(0u32);
        let attempt = Cell::new(0u32);
        let (geom, physical) = read_geometry(
            features,
            || {
                let call = gen_reads.get();
                gen_reads.set(call + 1);
                if call == 0 {
                    0x0000_0001
                } else {
                    0x0000_0101
                }
            },
            |offset| {
                let cur = if offset == 0 {
                    let a = attempt.get();
                    attempt.set(a + 1);
                    a
                } else {
                    attempt.get().saturating_sub(1)
                };
                let src = if cur == 0 { &torn } else { &stable };
                let bytes: [u8; 4] = src.get(offset..offset + 4)?.try_into().ok()?;
                Some(u32::from_le_bytes(bytes))
            },
            |offset| {
                let cur = attempt.get().saturating_sub(1);
                let src = if cur == 0 { &torn } else { &stable };
                src.get(offset).copied()
            },
        )
        .expect("retry after 32-bit config_generation change should succeed with stable snapshot");
        assert_eq!(geom.capacity_sectors(), 256);
        assert_eq!((geom.sector_size(), physical), (512, 4096));

        // Persistent instability must fail closed after bounded retries.
        let always_changing = Cell::new(0u32);
        let err = read_geometry(
            features,
            || {
                let g = always_changing.get();
                always_changing.set(g.wrapping_add(0x100));
                g
            },
            |offset| {
                let bytes: [u8; 4] = stable.get(offset..offset + 4)?.try_into().ok()?;
                Some(u32::from_le_bytes(bytes))
            },
            |offset| stable.get(offset).copied(),
        );
        assert_eq!(err, Err(BlockError::Io));
    }

    #[test]
    fn topology_preserves_logical_capacity_and_wire_sectors() {
        use blk_features::{VIRTIO_BLK_F_BLK_SIZE, VIRTIO_BLK_F_TOPOLOGY};

        let mut config = [0; 25];
        config[..8].copy_from_slice(&128u64.to_le_bytes());
        config[20..24].copy_from_slice(&512u32.to_le_bytes());
        config[24] = 3;
        let features = VIRTIO_F_VERSION_1 | VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_TOPOLOGY;
        let (geometry, physical) = config_geometry(features, &config).unwrap();
        assert_eq!((geometry.sector_size(), physical), (512, 4096));
        assert_eq!(geometry.capacity_sectors(), 128);
        assert_eq!(geometry.virtio_header_sector(1, 512), Ok(1));

        // Reset must reject even a change confined to the physical block size.
        config[24] = 0;
        let changed = config_geometry(features, &config);
        assert_eq!(changed, Ok((geometry, 512)));
        assert_eq!(
            validate_reset_geometry((geometry, physical), changed),
            Err(BlockError::Offline)
        );
        assert_eq!(
            validate_reset_geometry((geometry, physical), Ok((geometry, physical))),
            Ok(())
        );
        assert_eq!(
            validate_reset_geometry((geometry, physical), Err(BlockError::NotSupported)),
            Err(BlockError::NotSupported)
        );
        config[20..24].copy_from_slice(&4096u32.to_le_bytes());
        config[24] = 1;
        let (large, physical) = config_geometry(features, &config).unwrap();
        assert_eq!((large.sector_size(), physical), (4096, 8192));
        assert_eq!(large.capacity_sectors(), 16);
        assert_eq!(large.virtio_header_sector(1, 4096), Ok(8));

        // Only read fields negotiated independently of each other.
        let size = VIRTIO_F_VERSION_1 | VIRTIO_BLK_F_BLK_SIZE;
        let topology = VIRTIO_F_VERSION_1 | VIRTIO_BLK_F_TOPOLOGY;
        assert_eq!(config_geometry(size, &config[..24]), Ok((large, 4096)));
        assert_eq!(config_geometry(topology, &config), Ok((geometry, 1024)));
        assert_eq!(
            config_geometry(VIRTIO_F_VERSION_1, &config[..8]),
            Ok((geometry, 512))
        );
    }

    #[test]
    fn topology_rejects_short_config_and_overflow() {
        let mut config = [0; 25];
        config[..8].copy_from_slice(&128u64.to_le_bytes());
        config[20..24].copy_from_slice(&512u32.to_le_bytes());
        for len in [7, 23, 24] {
            assert_eq!(
                config_geometry(SUPPORTED_FEATURES, &config[..len]),
                Err(BlockError::NotSupported)
            );
        }
        for exp in [23, 32, u8::MAX] {
            config[24] = exp;
            assert_eq!(
                config_geometry(SUPPORTED_FEATURES, &config),
                Err(BlockError::Invalid)
            );
        }
    }

    #[test]
    fn wait_budget_is_monotonic_and_bounded() {
        // The synchronous request watchdog is a no-progress iteration budget:
        // it must not expire before the budget is spent, must expire exactly
        // when it is spent, must report a monotonic used count, and must never
        // be revived by a further spend.
        assert!(
            REQUEST_WAIT_MAX_SPINS >= 10_000_000,
            "request watchdog budget must stay far above observed healthy latencies"
        );

        let mut wait = RequestWait::start();
        assert_eq!(wait.spins_spent(), 0);
        assert!(!wait.expired());
        assert!(wait.spend());
        assert_eq!(wait.spins_spent(), 1);

        // Spend the remainder; the last iteration is accepted, then the budget
        // is spent and every later iteration reports exhausted.
        while wait.spend() {}
        assert!(wait.expired());
        assert_eq!(wait.spins_spent(), REQUEST_WAIT_MAX_SPINS);
        assert!(!wait.spend());
        assert!(wait.expired());
        assert_eq!(wait.spins_spent(), REQUEST_WAIT_MAX_SPINS);

        // An exhausted budget is terminal for the wait predicate.
        assert!(!wait_should_continue(true, false, wait.expired()));

        // Request kind naming is part of the attribution contract.
        assert_eq!(request_op_name(true), "write");
        assert_eq!(request_op_name(false), "read");
    }

    #[test]
    fn wait_clock_deadline_survives_high_spin_rate_and_expires_at_timeout() {
        use core::sync::atomic::AtomicU64;

        static MOCK_NOW_NS: AtomicU64 = AtomicU64::new(1_000_000_000);
        fn mock_clock() -> u64 {
            MOCK_NOW_NS.load(Ordering::Relaxed)
        }

        MOCK_NOW_NS.store(1_000_000_000, Ordering::Relaxed);
        let mut wait = RequestWait::start_with_clock(mock_clock);
        assert!(!wait.expired());

        // Simulate a fast KVM CPU spinning rapidly while a healthy host fsync
        // takes 2 seconds (< 30s timeout): the wait must NOT expire.
        MOCK_NOW_NS.store(3_000_000_000, Ordering::Relaxed);
        for _ in 0..(REQUEST_WAIT_CLOCK_CHECK_STRIDE * 4) {
            assert!(wait.spend());
        }
        assert!(!wait.expired());

        // Advance past the 30-second timeout; the next stride boundary must
        // expire deterministically and remain terminal.
        MOCK_NOW_NS.store(1_000_000_000 + REQUEST_WAIT_TIMEOUT_NS, Ordering::Relaxed);
        let mut expired_at = None;
        for step in 1..=REQUEST_WAIT_CLOCK_CHECK_STRIDE {
            if !wait.spend() {
                expired_at = Some(step);
                break;
            }
        }
        assert!(expired_at.is_some());
        assert!(wait.expired());
        assert!(!wait.spend());
        assert!(!wait_should_continue(true, false, wait.expired()));
    }

    /// Build a queue whose used ring lives in host memory, so the drain policy
    /// can be exercised without a physical/DMA direct-map.
    fn queue_with_pending_completion(
        size: u16,
        used_idx: u16,
        first_id: u32,
    ) -> (VirtQueue, Vec<u64>) {
        use crate::virtio::{VringUsed, VringUsedElem};

        // VringUsed is a 4-byte header followed by size 8-byte elements;
        // backing it with u64 keeps the test allocation 8-byte aligned, the
        // same alignment the DMA-backed ring has in the kernel.
        let used_bytes = 4 + 8 * size as usize + 2;
        let mut used_mem = vec![0u64; used_bytes.div_ceil(8)];
        let used = used_mem.as_mut_ptr() as *mut VringUsed;
        // SAFETY: used_mem covers the header plus size ring elements and
        // outlives the returned queue at every call site.
        unsafe {
            (*used).idx = used_idx;
            (*used).ring.as_mut_ptr().write(VringUsedElem {
                id: first_id,
                len: 512,
            });
        }

        let queue = VirtQueue {
            size,
            notify_off: 0,
            desc: core::ptr::null_mut(),
            avail: core::ptr::null_mut(),
            used,
            free_head: AtomicU16::new(0),
            free_list: Mutex::new(Vec::new()),
            alloc_bitmap: Mutex::new(Vec::new()),
            last_used_idx: AtomicU16::new(0),
            desc_phys: 0,
            avail_phys: 0,
            used_phys: 0,
            fatal: AtomicBool::new(false),
        };
        (queue, used_mem)
    }

    #[test]
    fn quarantined_queue_stops_draining_and_ends_the_wait() {
        // A live ring hands its pending completion to the wait loop.
        let (queue, _used_mem) = queue_with_pending_completion(8, 1, 3);
        assert!(!queue.is_fatal());
        assert_eq!(queue.pop_used().map(|elem| elem.id), Some(3));
        assert!(queue.pop_used().is_none());

        // A quarantined ring must yield nothing to the drain loop.
        // Otherwise every poll iteration re-reads the malformed
        // device-controlled state and re-emits its release-visible SECURITY
        // diagnostic until the budget expires, with the device lock held.
        let (queue, _used_mem) = queue_with_pending_completion(8, 1, 3);
        queue.fatal.store(true, Ordering::Release);
        assert!(queue.pop_used().is_none());

        // The wait predicate mirrors its call sites: the first argument is the
        // *pending* state (`completion.is_none()`). Inverting it would abandon
        // every healthy request before the first poll, which is exactly the
        // regression this oracle now pins.
        assert!(
            wait_should_continue(true, false, false),
            "a pending request on a live ring with a fresh budget must keep waiting"
        );

        // Completion, quarantine and budget expiry are each terminal.
        assert!(!wait_should_continue(false, false, false));
        assert!(!wait_should_continue(true, true, false));
        assert!(!wait_should_continue(true, false, true));
        assert!(!wait_should_continue(false, true, true));
    }

    #[test]
    fn unreconcilable_completions_quarantine_instead_of_looping_the_drain() {
        use crate::virtio::{VringUsed, VringUsedElem};

        // A live ring hands its completion to the drain loop.
        let (queue, mut used_mem) = queue_with_pending_completion(8, 1, 3);
        let head = queue
            .pop_used()
            .expect("a live ring yields its pending completion")
            .id;
        assert_eq!(head, 3);
        assert!(!queue.is_fatal());

        // The drain's policy for a completion whose head matches no in-flight
        // request is quarantine.  Skipping it instead was the pre-R189-2
        // behaviour, and it is not safe: the inner drain charges no watchdog
        // budget, so a device that keeps publishing in-bounds but unknown heads
        // keeps the drain, the device lock and the release-visible diagnostic
        // busy forever instead of failing closed into the reset path.
        let mut wait = RequestWait::start();
        queue.reject_unknown_completion(head);
        assert!(queue.is_fatal());

        // A device that keeps publishing cannot restart the drain: the fatal
        // short-circuit runs before any device-controlled state is read.
        // SAFETY: `used_mem` backs this queue's used ring for the whole test and
        // has room for two entries (size = 8).
        unsafe {
            let used = used_mem.as_mut_ptr() as *mut VringUsed;
            (*used).idx = (*used).idx.wrapping_add(1);
            (*used)
                .ring
                .as_mut_ptr()
                .add(1)
                .write(VringUsedElem { id: 7, len: 512 });
        }

        // Reproduce the production iteration shape: the drain ends without
        // yielding anything, the iteration is charged once exactly like
        // `do_request`/`flush` charge after the drain (the real diagnostic
        // therefore reports one spent iteration, not zero), and the predicate
        // then ends the wait.
        let mut drained = 0usize;
        while queue.pop_used().is_some() {
            drained += 1;
            assert!(drained < 2, "a quarantined ring must stop draining");
        }
        assert_eq!(drained, 0);
        assert!(wait.spend());
        assert_eq!(wait.spins_spent(), 1);
        assert!(
            !wait_should_continue(true, queue.is_fatal(), wait.expired()),
            "an unreconcilable completion must end the wait instead of draining on"
        );
    }

    #[test]
    fn block2_unacked_reset_device_gone_and_stuck_bme_contain_without_panic_or_dma_free() {
        use core::sync::atomic::AtomicUsize;

        struct DropTrackedDma<'a>(&'a AtomicUsize);
        impl Drop for DropTrackedDma<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let pci_id = PciDeviceId::from_bdf(0, 4, 0);

        // Case (a): surprise-removed device whose PCI config reads return 0xFFFF.
        let drops_gone = AtomicUsize::new(0);
        let detached_gone = AtomicUsize::new(0);
        let mut slots_gone = [RequestSlot {
            header: VirtioBlkReqHeader::default(),
            status: 0,
            in_use: true,
            pending: Some(DropTrackedDma(&drops_gone)),
        }];
        let outcome_gone = contain_unacked_pci_reset(
            Some(pci_id),
            true,
            "test-device-gone",
            |_id| crate::pci::classify_bus_master_readback(0xFFFF, 0xFFFF),
            |_id| {
                detached_gone.fetch_add(1, Ordering::SeqCst);
                true
            },
        );
        quarantine_in_flight_buffers(&mut slots_gone);
        assert_eq!(
            outcome_gone,
            Some((crate::pci::BusMasterDisableOutcome::DeviceGone, true))
        );
        assert!(!crate::pci::is_uncontained_bme(
            crate::pci::BusMasterDisableOutcome::DeviceGone,
            false
        ));
        assert!(crate::pci::is_uncontained_bme(
            crate::pci::BusMasterDisableOutcome::StillEnabled,
            false
        ));
        assert!(!crate::pci::is_uncontained_bme(
            crate::pci::BusMasterDisableOutcome::StillEnabled,
            true
        ));
        assert!(!crate::pci::is_uncontained_bme(
            crate::pci::BusMasterDisableOutcome::Cleared,
            false
        ));
        assert_eq!(detached_gone.load(Ordering::SeqCst), 1);
        assert!(slots_gone[0].in_use);
        assert!(slots_gone[0].pending.is_none());
        assert_eq!(
            drops_gone.load(Ordering::SeqCst),
            0,
            "quarantined DMA handle must never drop back to allocator"
        );

        // Case (b): hostile/faulty device whose BME stays set on readback and IOMMU detach fails.
        let drops_stuck = AtomicUsize::new(0);
        let detached_stuck = AtomicUsize::new(0);
        let mut slots_stuck = [RequestSlot {
            header: VirtioBlkReqHeader::default(),
            status: 0,
            in_use: true,
            pending: Some(DropTrackedDma(&drops_stuck)),
        }];
        let outcome_stuck = contain_unacked_pci_reset(
            Some(pci_id),
            true,
            "test-bme-stuck",
            |_id| crate::pci::classify_bus_master_readback(0x1AF4, 0x0004),
            |_id| {
                detached_stuck.fetch_add(1, Ordering::SeqCst);
                false
            },
        );
        quarantine_in_flight_buffers(&mut slots_stuck);
        assert_eq!(
            outcome_stuck,
            Some((crate::pci::BusMasterDisableOutcome::StillEnabled, false))
        );
        assert_eq!(detached_stuck.load(Ordering::SeqCst), 1);
        assert!(slots_stuck[0].in_use);
        assert!(slots_stuck[0].pending.is_none());
        assert_eq!(
            drops_stuck.load(Ordering::SeqCst),
            0,
            "quarantined DMA handle must never drop back to allocator"
        );

        // Case (c): MMIO transport unacked reset does not panic either.
        let outcome_mmio = contain_unacked_pci_reset(
            None,
            false,
            "test-mmio-unacked",
            |_id| unreachable!("MMIO has no PCI id"),
            |_id| unreachable!("MMIO has no IOMMU PCI id"),
        );
        assert_eq!(outcome_mmio, None);
    }
}
