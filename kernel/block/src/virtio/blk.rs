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
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{
    compiler_fence, AtomicBool, AtomicU16, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use spin::Mutex;

use iommu::PciDeviceId;
use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};
use mm::{arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass};

use super::{
    blk_features, blk_status, blk_types, mb, rmb, wmb, MmioTransport, VirtioBlkReqHeader,
    VirtioPciAddrs, VirtioPciTransport, VirtioTransport, VringAvail, VringDesc, VringUsed,
    VringUsedElem, VIRTIO_DEVICE_BLK, VIRTIO_F_ACCESS_PLATFORM, VIRTIO_F_VERSION_1,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FAILED,
    VIRTIO_STATUS_FEATURES_OK, VIRTIO_VERSION_MODERN, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE,
};
use crate::pcie::{MsiAllocation, MsiMode, PciBdf, PreprobedMsixBar};
use crate::request_wait::{
    can_sleep_for_io, io_wake_epoch, signal_io_wake_from_irq, wait_io_since, wake_io_waiters,
    IoWaitMode, RequestWait, IO_SLEEP_QUANTUM_NS, VIRTIO_BLK_WAIT_CHANNEL,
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
    | VIRTIO_F_ACCESS_PLATFORM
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
/// VirtIO available-ring interrupt-suppression flag (VirtIO 1.2 §2.7.6).
const VRING_AVAIL_F_NO_INTERRUPT: u16 = 1;

/// Global IRQ counter incremented by the lock-free virtio-blk MSI-X handler.
static VIRTIO_BLK_MSI_IRQ_EVENTS: AtomicU64 = AtomicU64::new(0);

fn virtio_blk_msi_irq_handler(_vector: u8) {
    let _ = VIRTIO_BLK_MSI_IRQ_EVENTS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
        Some(v.wrapping_add(1))
    });
    signal_io_wake_from_irq(VIRTIO_BLK_WAIT_CHANNEL);
}

/// Return cumulative virtio-blk MSI-X interrupts observed across devices.
pub fn virtio_blk_msi_irq_events() -> u64 {
    VIRTIO_BLK_MSI_IRQ_EVENTS.load(Ordering::Acquire)
}

static TIMEOUT_LEAKED_REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// Get the number of requests that have leaked due to timeouts.
/// Each leaked request holds: 3 descriptors + header buffer + status buffer + data buffer.
pub fn timeout_leaked_count() -> usize {
    TIMEOUT_LEAKED_REQUESTS.load(Ordering::Relaxed)
}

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
    /// Device address of descriptor table.
    desc_iova: u64,
    /// Device address of available ring.
    avail_iova: u64,
    /// Device address of used ring.
    used_iova: u64,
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

    /// Build the queue from the CPU and device views of the same DMA buffer.
    ///
    /// # Safety
    /// The caller owns an idle, aligned allocation of at least calc_size(queue_size)
    /// bytes at cpu_base, mapped at base_iova for the lifetime of this queue.
    unsafe fn try_new(
        cpu_base: *mut u8,
        base_iova: u64,
        queue_size: u16,
        notify_off: u16,
    ) -> Result<Self, BlockError> {
        if queue_size == 0 {
            return Err(BlockError::Invalid);
        }
        let desc_size = core::mem::size_of::<VringDesc>() * queue_size as usize;
        // Include +2 for used_event per VirtIO spec
        let avail_size = 4 + 2 * queue_size as usize + 2;

        // Calculate aligned offsets
        let desc_pages = (desc_size + 4095) / 4096;
        let avail_pages = (avail_size + 4095) / 4096;

        let avail_offset = desc_pages * 4096;
        let used_offset = avail_offset + avail_pages * 4096;
        let desc_iova = base_iova;
        let avail_iova = base_iova
            .checked_add(avail_offset as u64)
            .ok_or(BlockError::Invalid)?;
        let used_iova = base_iova
            .checked_add(used_offset as u64)
            .ok_or(BlockError::Invalid)?;

        // CPU pointers come from the allocation even when VT-d translates the IOVA.
        let desc = cpu_base.cast::<VringDesc>();
        let avail = cpu_base.add(avail_offset).cast::<VringAvail>();
        let used = cpu_base.add(used_offset).cast::<VringUsed>();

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
            desc_iova,
            avail_iova,
            used_iova,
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

    #[inline]
    unsafe fn load_avail_flags(&self) -> u16 {
        #[cfg(test)]
        {
            core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.avail).flags))
                .load(Ordering::Acquire)
        }
        #[cfg(not(test))]
        {
            read_volatile(addr_of!((*self.avail).flags))
        }
    }

    #[inline]
    unsafe fn store_avail_flags(&self, flags: u16) {
        #[cfg(test)]
        {
            core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.avail).flags))
                .store(flags, Ordering::Release);
        }
        #[cfg(not(test))]
        {
            write_volatile(addr_of_mut!((*self.avail).flags), flags);
        }
    }

    #[inline]
    unsafe fn load_avail_idx(&self) -> u16 {
        #[cfg(test)]
        {
            core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.avail).idx))
                .load(Ordering::Acquire)
        }
        #[cfg(not(test))]
        {
            read_volatile(addr_of!((*self.avail).idx))
        }
    }

    #[inline]
    unsafe fn store_avail_idx(&self, idx: u16) {
        #[cfg(test)]
        {
            core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.avail).idx))
                .store(idx, Ordering::Release);
        }
        #[cfg(not(test))]
        {
            write_volatile(addr_of_mut!((*self.avail).idx), idx);
        }
    }

    #[inline]
    unsafe fn load_used_idx(&self) -> u16 {
        #[cfg(test)]
        {
            core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.used).idx))
                .load(Ordering::Acquire)
        }
        #[cfg(not(test))]
        {
            read_volatile(addr_of!((*self.used).idx))
        }
    }

    #[cfg(test)]
    #[inline]
    unsafe fn store_used_idx(&self, idx: u16) {
        core::sync::atomic::AtomicU16::from_ptr(addr_of_mut!((*self.used).idx))
            .store(idx, Ordering::Release);
    }

    /// Update `avail.flags` (`VRING_AVAIL_F_NO_INTERRUPT`) to suppress device
    /// interrupts while no task is sleeping and arm them before parking.
    fn set_interrupts_enabled(&self, enabled: bool) {
        if self.avail.is_null() || self.fatal.load(Ordering::Acquire) {
            return;
        }
        let flags = if enabled {
            0
        } else {
            VRING_AVAIL_F_NO_INTERRUPT
        };
        unsafe {
            self.store_avail_flags(flags);
        }
        mb();
    }

    /// Push a descriptor chain to the available ring.
    unsafe fn push_avail(&self, head: u16) {
        // Runtime bounds check (defense-in-depth).
        if self.fatal.load(Ordering::Acquire) || self.size == 0 || head >= self.size {
            return;
        }
        let idx = self.load_avail_idx();
        let ring_idx = (idx % self.size) as usize;

        // The variable-length ring begins after the two u16 header fields.
        let ring_ptr = self.avail.cast::<u8>().add(4).cast::<u16>();
        write_volatile(ring_ptr.add(ring_idx), head);

        // Memory barrier before updating idx
        wmb();

        // Update index
        self.store_avail_idx(idx.wrapping_add(1));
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
            let used_idx = self.load_used_idx();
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
            let ring_ptr = self.used.cast::<u8>().add(4).cast::<VringUsedElem>();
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

    #[inline]
    fn desc_ptr(&self, idx: u16) -> *mut VringDesc {
        if idx >= self.size || self.fatal.load(Ordering::Acquire) {
            panic!("virtio-blk descriptor index outside a live queue");
        }
        // SAFETY: the descriptor table covers exactly size entries.
        unsafe { self.desc.add(idx as usize) }
    }

    /// Fill a descriptor without borrowing device-shared memory.
    ///
    /// # Safety
    /// The caller must own this descriptor until the chain is published.
    unsafe fn write_desc(&self, idx: u16, desc: VringDesc) {
        write_volatile(self.desc_ptr(idx), desc);
    }

    #[cfg(test)]
    /// Read a descriptor by value without borrowing device-shared memory.
    ///
    /// # Safety
    /// The caller must ensure that no concurrent writer owns the descriptor.
    unsafe fn read_desc(&self, idx: u16) -> VringDesc {
        read_volatile(self.desc_ptr(idx))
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

/// Per-slot request lifecycle states stored in lock-free `slot_states`.
const SLOT_FREE: u8 = 0;
const SLOT_IN_FLIGHT: u8 = 1;
const SLOT_COMPLETED: u8 = 2;
const SLOT_ABANDONED: u8 = 3;

/// Persistent DMA buffer pool capacities (fixed-size inline arrays; zero heap).
const DMA_POOL_HEADER_SLOTS: usize = 16;
const DMA_POOL_DATA_4K_SLOTS: usize = 16;
const DMA_POOL_DATA_64K_SLOTS: usize = 4;
const DMA_POOL_LARGE_BYTES: usize = 64 * 1024;

/// Abstract DMA buffer interface enabling the exact same persistent DMA pool
/// and multi-in-flight request core to run over `mm::dma::DmaBuffer` in the
/// kernel and fake DMA buffers in host unit tests.
trait PoolDmaBuf: Sized {
    fn iova(&self) -> u64;
    fn virt_ptr(&self) -> *mut u8;
    fn size(&self) -> usize;
    fn is_iommu_mapped(&self) -> bool;
    fn domain_id(&self) -> DomainId;
    fn scrub_all(&self);
}

#[inline]
unsafe fn scrub_volatile_zero(ptr: *mut u8, len: usize) {
    let mut p = ptr;
    let mut rem = len;
    while rem > 0 && (p as usize) & 7 != 0 {
        write_volatile(p, 0);
        p = p.add(1);
        rem -= 1;
    }
    let mut p64 = p as *mut u64;
    let qwords = rem / 8;
    for _ in 0..qwords {
        write_volatile(p64, 0u64);
        p64 = p64.add(1);
    }
    p = p64 as *mut u8;
    rem &= 7;
    for i in 0..rem {
        write_volatile(p.add(i), 0);
    }
    compiler_fence(Ordering::SeqCst);
}

impl PoolDmaBuf for DmaBuffer {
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
        // SAFETY: `self` exclusively owns `self.size()` mapped bytes at `virt_ptr()`.
        unsafe { scrub_volatile_zero(self.virt_ptr(), self.size()) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DmaPoolMode {
    Legacy,
    IommuActive,
    Bypass,
}

#[inline]
fn current_dma_pool_mode() -> DmaPoolMode {
    if mm::dma::is_iommu_enabled() {
        DmaPoolMode::IommuActive
    } else if mm::dma::is_iommu_legacy() {
        DmaPoolMode::Legacy
    } else {
        DmaPoolMode::Bypass
    }
}

/// Directional DMA buffer class for [`DmaBufferPool`].
///
/// Segregating read (`FromDevice`) and write (`ToDevice`) bounce buffers keeps
/// outbound write buffers mapped read-only in the VT-d second-level page table
/// while ensuring read completions never land on a read-only `ToDevice` page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VirtioBufKind {
    /// Request header + status page: device reads header and writes status -> `Bidirectional`.
    Header,
    /// Read bounce buffer: device DMA-writes sector data -> `FromDevice` (RW in IOMMU).
    ReadData,
    /// Write bounce buffer: device only DMA-reads sector data -> `ToDevice` (RO in IOMMU).
    WriteData,
}

impl VirtioBufKind {
    #[inline]
    const fn dma_direction(self) -> DmaDirection {
        match self {
            Self::Header => DmaDirection::Bidirectional,
            Self::ReadData => DmaDirection::FromDevice,
            Self::WriteData => DmaDirection::ToDevice,
        }
    }
}

/// Bounded persistent DMA bounce-buffer pool active in BOTH Legacy and
/// IOMMU-enabled modes. Buffers are segregated by transfer direction
/// (`Header` `Bidirectional`, `ReadData` `FromDevice`, `WriteData` `ToDevice`)
/// and verified against this device's isolated `dma_domain`. Every buffer
/// returned to the pool is scrubbed to zero before insertion, and freshly
/// allocated buffers are already zeroed by `mm::dma::alloc_dma_buffer_for_domain`,
/// so callers never need redundant pre-read zeroing.
struct DmaBufferPool<B> {
    dma_domain: DomainId,
    mode_iommu: bool,
    quarantined: bool,
    headers: [Option<B>; DMA_POOL_HEADER_SLOTS],
    read_data_4k: [Option<B>; DMA_POOL_DATA_4K_SLOTS],
    read_data_64k: [Option<B>; DMA_POOL_DATA_64K_SLOTS],
    write_data_4k: [Option<B>; DMA_POOL_DATA_4K_SLOTS],
    write_data_64k: [Option<B>; DMA_POOL_DATA_64K_SLOTS],
}

impl<B: PoolDmaBuf> DmaBufferPool<B> {
    const fn new(dma_domain: DomainId) -> Self {
        Self {
            dma_domain,
            mode_iommu: false,
            quarantined: false,
            headers: [const { None }; DMA_POOL_HEADER_SLOTS],
            read_data_4k: [const { None }; DMA_POOL_DATA_4K_SLOTS],
            read_data_64k: [const { None }; DMA_POOL_DATA_64K_SLOTS],
            write_data_4k: [const { None }; DMA_POOL_DATA_4K_SLOTS],
            write_data_64k: [const { None }; DMA_POOL_DATA_64K_SLOTS],
        }
    }

    fn clear(&mut self) {
        if self.quarantined {
            self.quarantine();
            return;
        }
        for slot in &mut self.headers {
            *slot = None;
        }
        for slot in &mut self.read_data_4k {
            *slot = None;
        }
        for slot in &mut self.read_data_64k {
            *slot = None;
        }
        for slot in &mut self.write_data_4k {
            *slot = None;
        }
        for slot in &mut self.write_data_64k {
            *slot = None;
        }
    }

    fn quarantine(&mut self) {
        self.quarantined = true;
        for slot in &mut self.headers {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.read_data_4k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.read_data_64k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.write_data_4k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
        for slot in &mut self.write_data_64k {
            if let Some(buf) = slot.take() {
                core::mem::forget(buf);
            }
        }
    }

    fn try_pop(&mut self, mode: DmaPoolMode, size: usize, kind: VirtioBufKind) -> Option<B> {
        if self.quarantined {
            return None;
        }
        let want_iommu = match mode {
            DmaPoolMode::Legacy => false,
            DmaPoolMode::IommuActive => true,
            DmaPoolMode::Bypass => {
                self.clear();
                return None;
            }
        };
        if self.mode_iommu != want_iommu {
            self.clear();
            self.mode_iommu = want_iommu;
        }
        let tier: &mut [Option<B>] = match kind {
            VirtioBufKind::Header if size <= 4096 => &mut self.headers,
            VirtioBufKind::ReadData if size <= 4096 => &mut self.read_data_4k,
            VirtioBufKind::ReadData if size <= DMA_POOL_LARGE_BYTES => &mut self.read_data_64k,
            VirtioBufKind::WriteData if size <= 4096 => &mut self.write_data_4k,
            VirtioBufKind::WriteData if size <= DMA_POOL_LARGE_BYTES => &mut self.write_data_64k,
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
        mode: DmaPoolMode,
        buf_size: usize,
        buf_iommu: bool,
        buf_domain: DomainId,
        kind: VirtioBufKind,
    ) -> bool {
        if self.quarantined {
            return false;
        }
        let want_iommu = match mode {
            DmaPoolMode::Legacy => false,
            DmaPoolMode::IommuActive => true,
            DmaPoolMode::Bypass => return false,
        };
        if buf_iommu != want_iommu || (want_iommu && buf_domain != self.dma_domain) {
            return false;
        }
        match kind {
            VirtioBufKind::Header if buf_size == 4096 => self.headers.iter().any(Option::is_none),
            VirtioBufKind::ReadData if buf_size == 4096 => {
                self.read_data_4k.iter().any(Option::is_none)
            }
            VirtioBufKind::ReadData if buf_size == DMA_POOL_LARGE_BYTES => {
                self.read_data_64k.iter().any(Option::is_none)
            }
            VirtioBufKind::WriteData if buf_size == 4096 => {
                self.write_data_4k.iter().any(Option::is_none)
            }
            VirtioBufKind::WriteData if buf_size == DMA_POOL_LARGE_BYTES => {
                self.write_data_64k.iter().any(Option::is_none)
            }
            _ => false,
        }
    }

    fn push_scrubbed(&mut self, mode: DmaPoolMode, buf: B, kind: VirtioBufKind) {
        if self.quarantined {
            core::mem::forget(buf);
            return;
        }
        let want_iommu = match mode {
            DmaPoolMode::Legacy => false,
            DmaPoolMode::IommuActive => true,
            DmaPoolMode::Bypass => {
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
            VirtioBufKind::Header if buf.size() == 4096 => Some(&mut self.headers),
            VirtioBufKind::ReadData if buf.size() == 4096 => Some(&mut self.read_data_4k),
            VirtioBufKind::ReadData if buf.size() == DMA_POOL_LARGE_BYTES => {
                Some(&mut self.read_data_64k)
            }
            VirtioBufKind::WriteData if buf.size() == 4096 => Some(&mut self.write_data_4k),
            VirtioBufKind::WriteData if buf.size() == DMA_POOL_LARGE_BYTES => {
                Some(&mut self.write_data_64k)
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

/// Multi-in-flight virtio-blk request core supporting concurrent submissions,
/// out-of-order completions, persistent IOMMU/Legacy DMA pooling, and optional
/// interrupt-driven sleeping waits.
struct VirtioBlkCore<B: PoolDmaBuf> {
    queue: VirtQueue,
    /// Short-held synchronization lock for descriptor/ring submission, brief
    /// used-ring reaping, and device reset. NEVER held while waiting for the
    /// device to complete a request.
    lock: Mutex<()>,
    /// Set when the device has failed or is being reset to reject new I/O quickly.
    device_failed: AtomicBool,
    /// Set permanently on an unacknowledged reset so no DMA page from this
    /// device can ever be returned to the physical page allocator.
    dma_quarantined: AtomicBool,
    /// Monotonic request generation counter preventing slot ABA confusion.
    next_req_gen: AtomicU64,
    /// Number of callers currently parked in sleepable waits on `wait_channel`.
    sleeping_waiters: AtomicUsize,
    /// Per-slot lock-free state array (`SLOT_*`) for fast completion polling.
    slot_states: [AtomicU8; MAX_PENDING],
    /// Request slots (header, metadata while in-flight, completion once reaped).
    req_buffers: Mutex<Vec<RequestSlot<RequestMeta<B>, RequestCompletion<B>>>>,
    /// Persistent DMA bounce buffer pool (active in both Legacy and IOMMU modes).
    dma_pool: Mutex<DmaBufferPool<B>>,
    /// Wait channel ID for `BlockIoWaitHooks`.
    wait_channel: u64,
    /// True when MSI-X queue vector 0 is armed and drives `VIRTIO_BLK_WAIT_CHANNEL`.
    has_msix: AtomicBool,
}

/// RAII guard tracking a sleeping waiter and dynamically enabling virtqueue
/// interrupts while at least one sleeper is parked.
///
/// Serializes `sleeping_waiters` transitions and `avail.flags` publication
/// under `core.lock` so concurrent sleepers and `reset_device()` ring clearing
/// can never race on `avail.flags` or strand `VRING_AVAIL_F_NO_INTERRUPT`.
struct SleepWaiterGuard<'a, B: PoolDmaBuf> {
    core: &'a VirtioBlkCore<B>,
}

impl<'a, B: PoolDmaBuf> SleepWaiterGuard<'a, B> {
    fn enter(core: &'a VirtioBlkCore<B>) -> Self {
        let _lock = core.lock.lock();
        let prev = core
            .sleeping_waiters
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_add(1))
            .unwrap_or(0);
        if prev == 0
            && core.has_msix.load(Ordering::Acquire)
            && !core.device_failed.load(Ordering::Acquire)
        {
            core.queue.set_interrupts_enabled(true);
        }
        Self { core }
    }
}

impl<B: PoolDmaBuf> Drop for SleepWaiterGuard<'_, B> {
    fn drop(&mut self) {
        let _lock = self.core.lock.lock();
        let prev = self
            .core
            .sleeping_waiters
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .unwrap_or(1);
        if prev == 1
            && self.core.has_msix.load(Ordering::Acquire)
            && !self.core.device_failed.load(Ordering::Acquire)
        {
            self.core.queue.set_interrupts_enabled(false);
        }
    }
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
    /// The probe owns cleanup until queue publication. Once armed, the first
    /// terminal path under core.lock transfers or retires all DMA ownership.
    teardown_armed: AtomicBool,
    #[cfg(test)]
    test_io: Option<Arc<teardown_tests::DeviceIo>>,
    /// Per-device isolated IOMMU DMA domain ID (`0` in Legacy / MMIO mode).
    dma_domain: DomainId,
    /// Optional PCI MSI-X allocation (declared BEFORE `virtqueue_dma` and `core`
    /// so normal `Drop` disables interrupts before freeing DMA buffers).
    msi: Mutex<Option<MsiAllocation>>,
    /// Owned DMA buffer for virtqueue memory.
    /// Keeps the IOMMU mapping alive for the device's lifetime without mem::forget,
    /// and can be permanently quarantined on unacknowledged runtime reset so a
    /// final `Arc<VirtioBlkDevice>` drop never returns live ring pages to the buddy.
    virtqueue_dma: Mutex<Option<DmaBuffer>>,
    /// Checked byte capacity and logical-sector units.
    geometry: BlockGeometry,
    /// Physical block size in bytes, validated alongside the logical geometry.
    physical_block_size: u32,
    /// Read-only flag.
    read_only: bool,
    /// Negotiated features.
    features: u64,
    /// Multi-in-flight queue, slot table, and persistent DMA buffer pool.
    core: VirtioBlkCore<DmaBuffer>,
    /// Aggregate charge for every ordinary-heap allocation owned
    /// by this device. Kept last so owned buffers are destroyed first.
    _heap_charge: HeapCharge,
}

/// Buffer for a single request.
struct RequestSlot<M = RequestMeta<DmaBuffer>, C = RequestCompletion<DmaBuffer>> {
    /// Request header.
    header: VirtioBlkReqHeader,
    /// Status byte.
    status: u8,
    /// In use flag.
    in_use: bool,
    /// Monotonic generation tag assigned on submit.
    generation: u64,
    /// In-flight tracking metadata for safe completion handling.
    pending: Option<M>,
    /// Reaped completion awaiting harvest by the submitting thread.
    completion: Option<C>,
}

type RequestBuffer = RequestSlot<RequestMeta<DmaBuffer>, RequestCompletion<DmaBuffer>>;

/// Metadata tracked per in-flight request to safely pair completions.
///
/// This structure stores all information needed to correctly free resources
/// when a completion arrives, preventing UAF on stale completions.
struct RequestMeta<B = DmaBuffer> {
    /// Head descriptor index (matches used.id from the device).
    head: u16,
    /// Descriptor indices used by this request.
    desc_chain: [u16; 3],
    /// Number of valid descriptors in desc_chain.
    desc_count: usize,
    /// DMA buffer for header + status.
    header_status_dma: B,
    /// Size of the request header in bytes.
    header_size: usize,
    /// Request kind (I/O or flush) with data buffer tracking.
    kind: RequestKind<B>,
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

impl<B: PoolDmaBuf> VirtioBlkCore<B> {
    fn new(
        queue: VirtQueue,
        req_buffers: Vec<RequestSlot<RequestMeta<B>, RequestCompletion<B>>>,
        wait_channel: u64,
        dma_domain: DomainId,
    ) -> Self {
        Self {
            queue,
            lock: Mutex::new(()),
            device_failed: AtomicBool::new(false),
            dma_quarantined: AtomicBool::new(false),
            next_req_gen: AtomicU64::new(1),
            sleeping_waiters: AtomicUsize::new(0),
            slot_states: [const { AtomicU8::new(SLOT_FREE) }; MAX_PENDING],
            req_buffers: Mutex::new(req_buffers),
            dma_pool: Mutex::new(DmaBufferPool::new(dma_domain)),
            wait_channel,
            has_msix: AtomicBool::new(false),
        }
    }

    #[inline]
    fn alloc_req_gen(&self) -> u64 {
        self.next_req_gen
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |g| {
                Some(g.wrapping_add(1).max(1))
            })
            .unwrap_or(1)
    }

    /// Acquire a zeroed DMA bounce buffer from the persistent pool (both Legacy
    /// and IOMMU-active modes) or allocate a fresh zeroed buffer on miss with
    /// the exact directional permission required by `kind`.
    fn acquire_dma_buffer<E>(
        &self,
        mode: DmaPoolMode,
        size: usize,
        kind: VirtioBufKind,
        alloc_fn: impl FnOnce(usize, DmaDirection) -> Result<B, E>,
    ) -> Result<B, E> {
        if let Some(buf) = self.dma_pool.lock().try_pop(mode, size, kind) {
            return Ok(buf);
        }
        let alloc_size = if !matches!(kind, VirtioBufKind::Header)
            && mode != DmaPoolMode::Bypass
            && size > 4096
            && size <= DMA_POOL_LARGE_BYTES
        {
            DMA_POOL_LARGE_BYTES
        } else {
            size
        };
        alloc_fn(alloc_size, kind.dma_direction())
    }

    /// Scrub and return a cleanly retired DMA buffer to the persistent pool
    /// (both Legacy and IOMMU-active modes), or quarantine/drop it if unsafe.
    fn recycle_dma_buffer(&self, mode: DmaPoolMode, buf: B, kind: VirtioBufKind) {
        if self.dma_quarantined.load(Ordering::Acquire) {
            core::mem::forget(buf);
            return;
        }
        if self.device_failed.load(Ordering::Acquire) || mode == DmaPoolMode::Bypass {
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
            // Scrub OUTSIDE both `self.lock` and `self.dma_pool` so every buffer
            // sitting in the pool is guaranteed 100% zeroed for the next request
            // without holding any spinlock across a 4 KiB / 64 KiB memset.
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

    /// Reap up to 4 completed used-ring entries while holding `self.lock`,
    /// populating each slot's `completion` (out-of-order safe!) and returning
    /// cleanly retired DMA buffers to be scrubbed/recycled OUTSIDE `self.lock`.
    fn drain_used_batch_locked(
        &self,
        _lock_proof: &spin::MutexGuard<'_, ()>,
    ) -> (usize, usize, [Option<(B, VirtioBufKind)>; 8]) {
        const MAX_BATCH: usize = 4;
        let mut reaped = 0usize;
        let mut completed_live = 0usize;
        let mut to_recycle: [Option<(B, VirtioBufKind)>; 8] = [const { None }; 8];
        let mut recycle_len = 0usize;

        // A concurrent waiter can reach its final drain after terminal teardown.
        // Never consult the device-owned used ring once shutdown has begun.
        if self.device_failed.load(Ordering::Acquire) {
            return (0, 0, to_recycle);
        }

        while reaped < MAX_BATCH {
            let Some(used) = self.queue.pop_used() else {
                break;
            };
            reaped += 1;

            let (slot_idx, meta) = {
                let mut buffers = self.req_buffers.lock();
                let found = buffers.iter_mut().enumerate().find(|(_, b)| {
                    b.in_use
                        && b.pending
                            .as_ref()
                            .map(|meta| meta.head as u32 == used.id)
                            .unwrap_or(false)
                });
                let Some((idx, buffer)) = found else {
                    drop(buffers);
                    self.queue.reject_unknown_completion(used.id);
                    break;
                };
                let Some(meta) = buffer.pending.take() else {
                    klog!(
                        Error,
                        "[virtio-blk] completion for descriptor head={} without metadata",
                        used.id
                    );
                    continue;
                };
                (idx, meta)
            };

            let RequestMeta {
                head,
                desc_chain,
                desc_count,
                header_status_dma,
                header_size,
                kind,
                abandoned,
            } = meta;

            // Ensure device DMA writes are visible before volatile status load.
            rmb();
            let raw_status =
                unsafe { read_volatile(header_status_dma.virt_ptr().add(header_size)) };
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

            let comp = finish_request_with_recycle(kind, status, abandoned, |data_dma| {
                if recycle_len < to_recycle.len() {
                    to_recycle[recycle_len] = Some((data_dma, VirtioBufKind::WriteData));
                    recycle_len += 1;
                } else {
                    drop(data_dma);
                }
            });

            // Free descriptors immediately so concurrent submitters can reuse them.
            for idx in desc_chain.iter().take(desc_count) {
                self.queue.free_desc(*idx);
            }

            if !abandoned && status == 0 && !protocol_violation && recycle_len < to_recycle.len() {
                to_recycle[recycle_len] = Some((header_status_dma, VirtioBufKind::Header));
                recycle_len += 1;
            } else {
                drop(header_status_dma);
            }

            if abandoned {
                let _ = TIMEOUT_LEAKED_REQUESTS.fetch_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |v| v.checked_sub(1),
                );
                klog!(
                    Warn,
                    "[virtio-blk] late completion for abandoned request head={} status={}",
                    head,
                    status
                );
                let mut buffers = self.req_buffers.lock();
                buffers[slot_idx].in_use = false;
                buffers[slot_idx].completion = None;
                self.slot_states[slot_idx].store(SLOT_FREE, Ordering::Release);
            } else {
                let mut buffers = self.req_buffers.lock();
                buffers[slot_idx].completion = comp;
                self.slot_states[slot_idx].store(SLOT_COMPLETED, Ordering::Release);
                completed_live += 1;
            }
        }

        (reaped, completed_live, to_recycle)
    }

    fn finish_recycled_batch(&self, mode: DmaPoolMode, mut batch: [Option<(B, VirtioBufKind)>; 8]) {
        for item in &mut batch {
            if let Some((buf, kind)) = item.take() {
                self.recycle_dma_buffer(mode, buf, kind);
            }
        }
    }

    /// Drain all currently available used-ring entries without holding `self.lock`
    /// across DMA buffer scrubbing or waitqueue wakeups.
    fn drain_used(&self, mode: DmaPoolMode, blocking: bool) -> usize {
        let mut total_live = 0usize;
        loop {
            let (reaped, live, recycled) = if blocking {
                let guard = self.lock.lock();
                self.drain_used_batch_locked(&guard)
            } else if let Some(guard) = self.lock.try_lock() {
                self.drain_used_batch_locked(&guard)
            } else {
                break;
            };
            self.finish_recycled_batch(mode, recycled);
            total_live += live;
            if reaped < 4 {
                break;
            }
        }
        if total_live > 0 || self.queue.is_fatal() {
            wake_io_waiters(self.wait_channel);
        }
        total_live
    }

    /// Harvest a completed slot's owned completion and return the slot to `Free`
    /// (unless permanently quarantined).
    fn harvest_completed_slot(
        &self,
        buf_idx: usize,
        expected_gen: u64,
    ) -> Option<RequestCompletion<B>> {
        let mut buffers = self.req_buffers.lock();
        let slot = buffers.get_mut(buf_idx)?;
        if slot.generation != expected_gen {
            return None;
        }
        let comp = slot.completion.take();
        if comp.is_some() {
            if !self.dma_quarantined.load(Ordering::Acquire) {
                slot.in_use = false;
                self.slot_states[buf_idx].store(SLOT_FREE, Ordering::Release);
            } else {
                // Keep slot unavailable on permanently quarantined device.
                self.slot_states[buf_idx].store(SLOT_ABANDONED, Ordering::Release);
            }
        }
        comp
    }

    /// Wait for `buf_idx` to complete WITHOUT holding `self.lock` so concurrent
    /// requests can submit and complete out of order on the same virtqueue.
    fn wait_for_slot(
        &self,
        buf_idx: usize,
        req_gen: u64,
        wait_mode: IoWaitMode,
        pool_mode: DmaPoolMode,
        wait: &mut RequestWait,
    ) -> Option<RequestCompletion<B>> {
        loop {
            if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                let comp = self.harvest_completed_slot(buf_idx, req_gen);
                if comp.is_some() {
                    wake_io_waiters(self.wait_channel);
                }
                return comp;
            }
            if !wait_should_continue(
                true,
                self.queue.is_fatal() || self.device_failed.load(Ordering::Acquire),
                wait.expired(),
            ) {
                return None;
            }

            let _ = self.drain_used(pool_mode, false);

            if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                let comp = self.harvest_completed_slot(buf_idx, req_gen);
                if comp.is_some() {
                    wake_io_waiters(self.wait_channel);
                }
                return comp;
            }
            if self.queue.is_fatal() || self.device_failed.load(Ordering::Acquire) {
                return None;
            }

            if !wait.spend() {
                return None;
            }

            if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                let _sleep_guard = SleepWaiterGuard::enter(self);
                let epoch = io_wake_epoch(self.wait_channel);
                let _ = self.drain_used(pool_mode, true);
                if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                    let comp = self.harvest_completed_slot(buf_idx, req_gen);
                    if comp.is_some() {
                        wake_io_waiters(self.wait_channel);
                    }
                    return comp;
                }
                if self.queue.is_fatal() || self.device_failed.load(Ordering::Acquire) {
                    return None;
                }
                if !wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS) {
                    return None;
                }
                let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                if !wait.check_clock_now() {
                    return None;
                }
            } else {
                core::hint::spin_loop();
            }
        }
    }

    /// Reclaim all in-flight and abandoned slots after hardware reset is
    /// acknowledged (DMA proven stopped). Any OTHER waiting thread's in-flight
    /// slot is completed with `Err(BlockError::Io)` so it wakes cleanly without
    /// triggering a redundant device reset; already-`Completed` slots retain
    /// their valid payloads for their waiting owners to harvest.
    fn reclaim_on_acked_reset_locked(&self, _lock_proof: &spin::MutexGuard<'_, ()>) -> usize {
        self.dma_pool.lock().clear();
        let mut recovered_leaked = 0usize;
        {
            let mut buffers = self.req_buffers.lock();
            for (idx, buffer) in buffers.iter_mut().enumerate() {
                if !buffer.in_use {
                    continue;
                }
                // Preserve already-reaped completions whose descriptors were
                // already freed so their waiting threads can still harvest them.
                if self.slot_states[idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                    continue;
                }
                let Some(meta) = buffer.pending.take() else {
                    buffer.in_use = false;
                    self.slot_states[idx].store(SLOT_FREE, Ordering::Release);
                    continue;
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
                header_status_dma.scrub_all();
                let is_flush = matches!(kind, RequestKind::Flush);
                match kind {
                    RequestKind::Read { data_dma, .. } | RequestKind::Write { data_dma, .. } => {
                        data_dma.scrub_all();
                        drop(data_dma);
                    }
                    RequestKind::Flush => {}
                }
                drop(header_status_dma);

                for d in desc_chain.iter().take(desc_count) {
                    self.queue.free_desc(*d);
                }

                if abandoned {
                    buffer.in_use = false;
                    buffer.completion = None;
                    self.slot_states[idx].store(SLOT_FREE, Ordering::Release);
                } else {
                    // Another concurrent waiter owns this slot: fail it cleanly
                    // so it wakes and returns `BlockError::Io` without resetting again.
                    buffer.completion = Some(if is_flush {
                        RequestCompletion::Flush(Err(BlockError::Io))
                    } else {
                        RequestCompletion::Io(Err(BlockError::Io))
                    });
                    self.slot_states[idx].store(SLOT_COMPLETED, Ordering::Release);
                }
            }
        }
        recovered_leaked
    }

    /// Quarantine the DMA pool and every in-flight/abandoned request permanently
    /// when a device refuses to acknowledge reset. Waiting concurrent threads
    /// are woken with `Err(BlockError::Offline)` without touching quarantined DMA.
    fn quarantine_on_unacked_reset_locked(
        &self,
        _lock_proof: &spin::MutexGuard<'_, ()>,
        ring_dma: Option<B>,
    ) {
        core::mem::forget(ring_dma);
        self.device_failed.store(true, Ordering::Release);
        self.dma_quarantined.store(true, Ordering::Release);
        self.dma_pool.lock().quarantine();
        let mut buffers = self.req_buffers.lock();
        for (idx, buffer) in buffers.iter_mut().enumerate() {
            if !buffer.in_use {
                continue;
            }
            if let Some(meta) = buffer.pending.take() {
                let is_flush = matches!(meta.kind, RequestKind::Flush);
                let abandoned = meta.abandoned;
                core::mem::forget(meta);
                if !abandoned {
                    buffer.completion = Some(if is_flush {
                        RequestCompletion::Flush(Err(BlockError::Offline))
                    } else {
                        RequestCompletion::Io(Err(BlockError::Offline))
                    });
                    self.slot_states[idx].store(SLOT_COMPLETED, Ordering::Release);
                }
            } else if let Some(comp) = buffer.completion.take() {
                let is_flush = matches!(comp, RequestCompletion::Flush(_));
                core::mem::forget(comp);
                buffer.completion = Some(if is_flush {
                    RequestCompletion::Flush(Err(BlockError::Offline))
                } else {
                    RequestCompletion::Io(Err(BlockError::Offline))
                });
                self.slot_states[idx].store(SLOT_COMPLETED, Ordering::Release);
            }
        }
    }

    /// Submit one synchronous I/O request, releasing `self.lock` across the
    /// hardware wait so multiple requests execute concurrently on the virtqueue.
    #[allow(clippy::too_many_arguments)]
    fn do_request_with<E, FMode, FAlloc, FNotify, FReset>(
        &self,
        sector: u64,
        header_sector: u64,
        mut data: SyncRequestData<'_>,
        wait_mode: IoWaitMode,
        pool_mode_fn: FMode,
        mut alloc_fn: FAlloc,
        notify_fn: FNotify,
        reset_fn: FReset,
    ) -> Result<usize, BlockError>
    where
        FMode: Fn() -> DmaPoolMode,
        FAlloc: FnMut(usize, DmaDirection) -> Result<B, E>,
        FNotify: FnOnce(),
        FReset: Fn(&spin::MutexGuard<'_, ()>) -> Result<(), BlockError>,
    {
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if (self.queue.size as usize) < 3 {
            return Err(BlockError::Busy);
        }
        let is_write = data.is_write();
        let buf_len = data.len();
        let pool_mode = pool_mode_fn();
        let data_kind = if is_write {
            VirtioBufKind::WriteData
        } else {
            VirtioBufKind::ReadData
        };

        // Allocate DMA bounce buffers and stage write data OUTSIDE `self.lock`.
        // Both fresh allocations (`alloc_dma_buffer_for_domain`) and recycled pool
        // buffers are already 100% zeroed, so reads require ZERO pre-DMA memset
        // and writes require ZERO tail zeroing!
        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = (header_size + 1).max(32);
        let header_status_dma = self
            .acquire_dma_buffer(
                pool_mode,
                header_status_dma_size,
                VirtioBufKind::Header,
                &mut alloc_fn,
            )
            .map_err(|_| {
                log_request_failure(
                    request_op_name(is_write),
                    sector,
                    buf_len,
                    BlockError::NoMem,
                )
            })?;
        let data_dma = match self.acquire_dma_buffer(pool_mode, buf_len, data_kind, &mut alloc_fn) {
            Ok(dma) => dma,
            Err(_) => {
                self.recycle_dma_buffer(pool_mode, header_status_dma, VirtioBufKind::Header);
                return Err(log_request_failure(
                    request_op_name(is_write),
                    sector,
                    buf_len,
                    BlockError::NoMem,
                ));
            }
        };

        let header = VirtioBlkReqHeader {
            req_type: if is_write {
                blk_types::VIRTIO_BLK_T_OUT
            } else {
                blk_types::VIRTIO_BLK_T_IN
            },
            reserved: 0,
            sector: header_sector,
        };
        unsafe {
            core::ptr::write(
                header_status_dma.virt_ptr() as *mut VirtioBlkReqHeader,
                header,
            );
            core::ptr::write(header_status_dma.virt_ptr().add(header_size), 0xFFu8);
            if let SyncRequestData::Write(buf) = &data {
                core::ptr::copy_nonoverlapping(buf.as_ptr(), data_dma.virt_ptr(), buf_len);
            }
        }
        let header_phys = header_status_dma.iova();
        let status_phys = header_status_dma.iova() + header_size as u64;
        let data_phys = data_dma.iova();

        let request_kind = match &data {
            SyncRequestData::Read(_) => RequestKind::Read {
                data_dma,
                data_len: buf_len,
            },
            SyncRequestData::Write(_) => RequestKind::Write {
                data_dma,
                data_len: buf_len,
            },
        };

        let mut submit_wait = RequestWait::start();
        let mut header_status_dma = Some(header_status_dma);
        let mut request_kind = Some(request_kind);
        let mut notify_fn = Some(notify_fn);

        // Phase 1: Bounded submission loop with used-ring reaping & backpressure.
        // Never calls `wake_io_waiters()` while holding `self.lock`.
        let (buf_idx, req_gen, desc0) = loop {
            enum SubmitStep {
                Submitted {
                    slot_idx: usize,
                    req_gen: u64,
                    desc0: u16,
                },
                Retry {
                    reaped: usize,
                    fatal: bool,
                },
                Fail(BlockError),
            }

            let mut wake_needed = false;
            let mut recycled: [Option<(B, VirtioBufKind)>; 8] = [const { None }; 8];
            let step = {
                let lock = self.lock.lock();
                if self.device_failed.load(Ordering::Acquire) {
                    SubmitStep::Fail(BlockError::Offline)
                } else {
                    let mut fatal_err: Option<BlockError> = None;
                    if self.queue.is_fatal() {
                        match reset_fn(&lock) {
                            Ok(()) => {
                                wake_needed = true;
                            }
                            Err(e) => {
                                wake_needed = true;
                                fatal_err = Some(e);
                            }
                        }
                    }
                    if let Some(err) = fatal_err {
                        SubmitStep::Fail(err)
                    } else {
                        let mut reaped = 0usize;
                        let has_free_slot = self.req_buffers.lock().iter().any(|b| !b.in_use);
                        if !has_free_slot || self.queue.available_descs() < 3 {
                            let (r, live, batch) = self.drain_used_batch_locked(&lock);
                            reaped = r;
                            recycled = batch;
                            if live > 0 || self.queue.is_fatal() {
                                wake_needed = true;
                            }
                        }

                        if self.queue.is_fatal() {
                            SubmitStep::Retry {
                                reaped,
                                fatal: true,
                            }
                        } else {
                            let mut buffers = self.req_buffers.lock();
                            let free_slot = buffers.iter().position(|b| !b.in_use);
                            if let (Some(slot_idx), true) =
                                (free_slot, self.queue.available_descs() >= 3)
                            {
                                if let Some(desc0) = self.queue.alloc_desc() {
                                    if let Some(desc1) = self.queue.alloc_desc() {
                                        if let Some(desc2) = self.queue.alloc_desc() {
                                            unsafe {
                                                self.queue.write_desc(
                                                    desc0,
                                                    VringDesc {
                                                        addr: header_phys,
                                                        len: header_size as u32,
                                                        flags: VRING_DESC_F_NEXT,
                                                        next: desc1,
                                                    },
                                                );

                                                self.queue.write_desc(
                                                    desc1,
                                                    VringDesc {
                                                        addr: data_phys,
                                                        len: buf_len as u32,
                                                        flags: VRING_DESC_F_NEXT
                                                            | if is_write {
                                                                0
                                                            } else {
                                                                VRING_DESC_F_WRITE
                                                            },
                                                        next: desc2,
                                                    },
                                                );

                                                self.queue.write_desc(
                                                    desc2,
                                                    VringDesc {
                                                        addr: status_phys,
                                                        len: 1,
                                                        flags: VRING_DESC_F_WRITE,
                                                        next: 0,
                                                    },
                                                );
                                            }

                                            let req_gen = self.alloc_req_gen();
                                            let slot = &mut buffers[slot_idx];
                                            slot.in_use = true;
                                            slot.header = header;
                                            slot.status = 0xFF;
                                            slot.generation = req_gen;
                                            slot.completion = None;
                                            slot.pending = Some(RequestMeta {
                                                head: desc0,
                                                desc_chain: [desc0, desc1, desc2],
                                                desc_count: 3,
                                                header_status_dma: header_status_dma
                                                    .take()
                                                    .unwrap(),
                                                header_size,
                                                kind: request_kind.take().unwrap(),
                                                abandoned: false,
                                            });
                                            self.slot_states[slot_idx]
                                                .store(SLOT_IN_FLIGHT, Ordering::Release);
                                            drop(buffers);

                                            unsafe {
                                                self.queue.push_avail(desc0);
                                            }
                                            mb();
                                            (notify_fn.take().unwrap())();
                                            SubmitStep::Submitted {
                                                slot_idx,
                                                req_gen,
                                                desc0,
                                            }
                                        } else {
                                            self.queue.free_desc(desc0);
                                            self.queue.free_desc(desc1);
                                            SubmitStep::Retry {
                                                reaped,
                                                fatal: false,
                                            }
                                        }
                                    } else {
                                        self.queue.free_desc(desc0);
                                        SubmitStep::Retry {
                                            reaped,
                                            fatal: false,
                                        }
                                    }
                                } else {
                                    SubmitStep::Retry {
                                        reaped,
                                        fatal: false,
                                    }
                                }
                            } else {
                                SubmitStep::Retry {
                                    reaped,
                                    fatal: false,
                                }
                            }
                        }
                    }
                }
            };
            // `self.lock` is RELEASED here!

            self.finish_recycled_batch(pool_mode_fn(), recycled);
            if wake_needed {
                wake_io_waiters(self.wait_channel);
            }

            match step {
                SubmitStep::Submitted {
                    slot_idx,
                    req_gen,
                    desc0,
                } => break (slot_idx, req_gen, desc0),
                SubmitStep::Fail(err) => {
                    if let (Some(h), Some(k)) = (header_status_dma.take(), request_kind.take()) {
                        self.recycle_unsubmitted_io(pool_mode_fn(), h, k);
                    }
                    return Err(err);
                }
                SubmitStep::Retry { reaped, fatal } => {
                    if !submit_wait.spend() {
                        if let (Some(h), Some(k)) = (header_status_dma.take(), request_kind.take())
                        {
                            self.recycle_unsubmitted_io(pool_mode_fn(), h, k);
                        }
                        return Err(BlockError::Busy);
                    }
                    if reaped > 0 || fatal {
                        continue;
                    }
                    if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                        let _sleep_guard = SleepWaiterGuard::enter(self);
                        let epoch = io_wake_epoch(self.wait_channel);
                        let _ = self.drain_used(pool_mode_fn(), true);
                        let ready_or_failed = {
                            let _lock = self.lock.lock();
                            self.device_failed.load(Ordering::Acquire)
                                || self.queue.is_fatal()
                                || (self.queue.available_descs() >= 3
                                    && self.req_buffers.lock().iter().any(|b| !b.in_use))
                        };
                        if !ready_or_failed && submit_wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS)
                        {
                            let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                        }
                        if !submit_wait.check_clock_now() {
                            if let (Some(h), Some(k)) =
                                (header_status_dma.take(), request_kind.take())
                            {
                                self.recycle_unsubmitted_io(pool_mode_fn(), h, k);
                            }
                            return Err(BlockError::Busy);
                        }
                    } else {
                        core::hint::spin_loop();
                    }
                }
            }
        };
        // `self.lock` is RELEASED here! Wait concurrently for our slot with a fresh budget.
        let mut wait = RequestWait::start();

        let mut comp = self.wait_for_slot(buf_idx, req_gen, wait_mode, pool_mode_fn(), &mut wait);

        if comp.is_none() {
            // Drain the full used ring outside `self.lock` before deciding to
            // abandon/reset so >4 concurrent completions never cause a false reset.
            let _ = self.drain_used(pool_mode_fn(), true);
            if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                comp = self.harvest_completed_slot(buf_idx, req_gen);
                if comp.is_some() {
                    wake_io_waiters(self.wait_channel);
                }
            }
        }

        if comp.is_none() {
            // Reacquire `self.lock` for final full-ring drain + timeout/reset check.
            let mut final_comp = None;
            let mut reset_err = None;
            let max_drain_batches = (self.queue.size as usize).max(4) / 4 + 1;
            for batch_iter in 0..max_drain_batches {
                let (done, comp_out, err_out, recycled) = {
                    let lock = self.lock.lock();
                    let (reaped, _, recycled) = self.drain_used_batch_locked(&lock);
                    if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                        (
                            true,
                            self.harvest_completed_slot(buf_idx, req_gen),
                            None,
                            recycled,
                        )
                    } else if reaped == 4 && batch_iter + 1 < max_drain_batches {
                        (false, None, None, recycled)
                    } else {
                        let mut should_reset = false;
                        {
                            let mut buffers = self.req_buffers.lock();
                            if buffers[buf_idx].generation == req_gen {
                                if let Some(meta) = buffers[buf_idx].pending.as_mut() {
                                    if !meta.abandoned {
                                        meta.abandoned = true;
                                        self.slot_states[buf_idx]
                                            .store(SLOT_ABANDONED, Ordering::Release);
                                        should_reset = true;
                                    }
                                }
                            }
                        }
                        let err = if should_reset {
                            let leaked = TIMEOUT_LEAKED_REQUESTS
                                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                    Some(v.saturating_add(1))
                                })
                                .unwrap_or(0)
                                + 1;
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
                            if let Err(BlockError::Offline) = reset_fn(&lock) {
                                BlockError::Offline
                            } else {
                                BlockError::Io
                            }
                        } else if self.device_failed.load(Ordering::Acquire) {
                            BlockError::Offline
                        } else {
                            BlockError::Io
                        };
                        (true, None, Some(err), recycled)
                    }
                };
                self.finish_recycled_batch(pool_mode_fn(), recycled);
                if done {
                    final_comp = comp_out;
                    reset_err = err_out;
                    break;
                }
            }
            wake_io_waiters(self.wait_channel);
            if let Some(err) = reset_err {
                return Err(err);
            }
            comp = final_comp;
        }

        match comp {
            Some(RequestCompletion::Io(res)) => res.and_then(|completed| match (&mut data, completed) {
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
                        if self.dma_quarantined.load(Ordering::Acquire) {
                            core::mem::forget(data_dma);
                        }
                        return Err(BlockError::Io);
                    }
                    // SAFETY: the used chain retired before this owned buffer was returned.
                    let bytes = unsafe {
                        core::slice::from_raw_parts(data_dma.virt_ptr() as *const u8, data_len)
                    };
                    let copied = copy_read_result(destination, bytes).inspect_err(|_| {
                        klog!(
                            Error,
                            "[virtio-blk] read completion length mismatch data_len={} expected={}",
                            data_len,
                            destination.len()
                        );
                    });
                    if copied.is_ok() {
                        self.recycle_dma_buffer(pool_mode_fn(), data_dma, VirtioBufKind::ReadData);
                    } else if self.dma_quarantined.load(Ordering::Acquire) {
                        core::mem::forget(data_dma);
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
            }),
            Some(RequestCompletion::Flush(Err(e))) => Err(e),
            _ => Err(BlockError::Io),
        }
    }

    fn recycle_unsubmitted_io(&self, mode: DmaPoolMode, header_dma: B, kind: RequestKind<B>) {
        self.recycle_dma_buffer(mode, header_dma, VirtioBufKind::Header);
        match kind {
            RequestKind::Read { data_dma, .. } => {
                self.recycle_dma_buffer(mode, data_dma, VirtioBufKind::ReadData);
            }
            RequestKind::Write { data_dma, .. } => {
                self.recycle_dma_buffer(mode, data_dma, VirtioBufKind::WriteData);
            }
            RequestKind::Flush => {}
        }
    }

    /// Pipeline two independent synchronous writes in one virtqueue notify
    /// round-trip while releasing `self.lock` across the wait.
    #[allow(clippy::too_many_arguments)]
    fn do_write_pair_with<E, FMode, FAlloc, FNotify, FReset>(
        &self,
        header_sectors: [u64; 2],
        reqs: [(u64, &[u8]); 2],
        wait_mode: IoWaitMode,
        pool_mode_fn: FMode,
        mut alloc_fn: FAlloc,
        notify_fn: FNotify,
        reset_fn: FReset,
    ) -> Result<(), BlockError>
    where
        FMode: Fn() -> DmaPoolMode,
        FAlloc: FnMut(usize, DmaDirection) -> Result<B, E>,
        FNotify: FnOnce(),
        FReset: Fn(&spin::MutexGuard<'_, ()>) -> Result<(), BlockError>,
    {
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if (self.queue.size as usize) < 6 {
            return Err(BlockError::Busy);
        }
        let pool_mode = pool_mode_fn();
        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = (header_size + 1).max(32);

        // Allocate & populate both requests' DMA buffers OUTSIDE `self.lock`.
        let mut hdr_dmas: [Option<B>; 2] = [None, None];
        let mut data_dmas: [Option<B>; 2] = [None, None];
        let mut headers = [VirtioBlkReqHeader::default(); 2];
        for i in 0..2 {
            let hdr = match self.acquire_dma_buffer(
                pool_mode,
                header_status_dma_size,
                VirtioBufKind::Header,
                &mut alloc_fn,
            ) {
                Ok(b) => b,
                Err(_) => {
                    for h in hdr_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(pool_mode, h, VirtioBufKind::Header);
                    }
                    for d in data_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(pool_mode, d, VirtioBufKind::WriteData);
                    }
                    return Err(BlockError::NoMem);
                }
            };
            let data_buf = reqs[i].1;
            let data = match self.acquire_dma_buffer(
                pool_mode,
                data_buf.len(),
                VirtioBufKind::WriteData,
                &mut alloc_fn,
            ) {
                Ok(b) => b,
                Err(_) => {
                    self.recycle_dma_buffer(pool_mode, hdr, VirtioBufKind::Header);
                    for h in hdr_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(pool_mode, h, VirtioBufKind::Header);
                    }
                    for d in data_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(pool_mode, d, VirtioBufKind::WriteData);
                    }
                    return Err(BlockError::NoMem);
                }
            };
            headers[i] = VirtioBlkReqHeader {
                req_type: blk_types::VIRTIO_BLK_T_OUT,
                reserved: 0,
                sector: header_sectors[i],
            };
            unsafe {
                core::ptr::write(hdr.virt_ptr() as *mut VirtioBlkReqHeader, headers[i]);
                core::ptr::write(hdr.virt_ptr().add(header_size), 0xFFu8);
                core::ptr::copy_nonoverlapping(data_buf.as_ptr(), data.virt_ptr(), data_buf.len());
            }
            hdr_dmas[i] = Some(hdr);
            data_dmas[i] = Some(data);
        }

        // Short critical section: claim 2 slots + 6 descriptors, submit both chains, ring doorbell ONCE.
        let mut submit_wait = RequestWait::start();
        let mut notify_fn = Some(notify_fn);
        let (buf_indices, req_gens) = loop {
            enum PairStep {
                Submitted {
                    buf_indices: [usize; 2],
                    req_gens: [u64; 2],
                },
                Retry {
                    reaped: usize,
                    fatal: bool,
                },
                Fail(BlockError),
            }

            let mut wake_needed = false;
            let mut recycled: [Option<(B, VirtioBufKind)>; 8] = [const { None }; 8];
            let step = {
                let lock = self.lock.lock();
                if self.device_failed.load(Ordering::Acquire) {
                    PairStep::Fail(BlockError::Offline)
                } else {
                    let mut fatal_err: Option<BlockError> = None;
                    if self.queue.is_fatal() {
                        match reset_fn(&lock) {
                            Ok(()) => wake_needed = true,
                            Err(e) => {
                                wake_needed = true;
                                fatal_err = Some(e);
                            }
                        }
                    }
                    if let Some(err) = fatal_err {
                        PairStep::Fail(err)
                    } else {
                        let mut reaped = 0usize;
                        let free_count = self
                            .req_buffers
                            .lock()
                            .iter()
                            .filter(|b| !b.in_use)
                            .take(2)
                            .count();
                        if free_count < 2 || self.queue.available_descs() < 6 {
                            let (r, live, batch) = self.drain_used_batch_locked(&lock);
                            reaped = r;
                            recycled = batch;
                            if live > 0 || self.queue.is_fatal() {
                                wake_needed = true;
                            }
                        }
                        if self.queue.is_fatal() {
                            PairStep::Retry {
                                reaped,
                                fatal: true,
                            }
                        } else {
                            let mut buffers = self.req_buffers.lock();
                            let mut buf_indices = [0usize; 2];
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
                            if found < 2 || self.queue.available_descs() < 6 {
                                PairStep::Retry {
                                    reaped,
                                    fatal: false,
                                }
                            } else {
                                let mut descs = [[0u16; 3]; 2];
                                let mut alloc_total = 0usize;
                                let mut alloc_ok = true;
                                for i in 0..2 {
                                    for k in 0..3 {
                                        if let Some(d) = self.queue.alloc_desc() {
                                            descs[i][k] = d;
                                            alloc_total += 1;
                                        } else {
                                            for idx in 0..alloc_total {
                                                self.queue.free_desc(descs[idx / 3][idx % 3]);
                                            }
                                            alloc_ok = false;
                                            break;
                                        }
                                    }
                                    if !alloc_ok {
                                        break;
                                    }
                                }
                                if !alloc_ok {
                                    PairStep::Retry {
                                        reaped,
                                        fatal: false,
                                    }
                                } else {
                                    let mut req_gens = [0u64; 2];
                                    for i in 0..2 {
                                        let hdr_dma = hdr_dmas[i].take().unwrap();
                                        let data_dma = data_dmas[i].take().unwrap();
                                        let buf_len = reqs[i].1.len();
                                        unsafe {
                                            let [desc0, desc1, desc2] = descs[i];
                                            self.queue.write_desc(
                                                desc0,
                                                VringDesc {
                                                    addr: hdr_dma.iova(),
                                                    len: header_size as u32,
                                                    flags: VRING_DESC_F_NEXT,
                                                    next: desc1,
                                                },
                                            );

                                            self.queue.write_desc(
                                                desc1,
                                                VringDesc {
                                                    addr: data_dma.iova(),
                                                    len: buf_len as u32,
                                                    flags: VRING_DESC_F_NEXT,
                                                    next: desc2,
                                                },
                                            );

                                            self.queue.write_desc(
                                                desc2,
                                                VringDesc {
                                                    addr: hdr_dma.iova() + header_size as u64,
                                                    len: 1,
                                                    flags: VRING_DESC_F_WRITE,
                                                    next: 0,
                                                },
                                            );
                                        }
                                        let gen = self.alloc_req_gen();
                                        req_gens[i] = gen;
                                        let slot_idx = buf_indices[i];
                                        let slot = &mut buffers[slot_idx];
                                        slot.in_use = true;
                                        slot.header = headers[i];
                                        slot.status = 0xFF;
                                        slot.generation = gen;
                                        slot.completion = None;
                                        slot.pending = Some(RequestMeta {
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
                                        self.slot_states[slot_idx]
                                            .store(SLOT_IN_FLIGHT, Ordering::Release);
                                    }
                                    drop(buffers);

                                    unsafe {
                                        self.queue.push_avail(descs[0][0]);
                                        self.queue.push_avail(descs[1][0]);
                                    }
                                    mb();
                                    (notify_fn.take().unwrap())();
                                    PairStep::Submitted {
                                        buf_indices,
                                        req_gens,
                                    }
                                }
                            }
                        }
                    }
                }
            };

            self.finish_recycled_batch(pool_mode_fn(), recycled);
            if wake_needed {
                wake_io_waiters(self.wait_channel);
            }

            match step {
                PairStep::Submitted {
                    buf_indices,
                    req_gens,
                } => break (buf_indices, req_gens),
                PairStep::Fail(err) => {
                    let recycle_mode = pool_mode_fn();
                    for h in hdr_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(recycle_mode, h, VirtioBufKind::Header);
                    }
                    for d in data_dmas.into_iter().flatten() {
                        self.recycle_dma_buffer(recycle_mode, d, VirtioBufKind::WriteData);
                    }
                    return Err(err);
                }
                PairStep::Retry { reaped, fatal } => {
                    if !submit_wait.spend() {
                        let recycle_mode = pool_mode_fn();
                        for h in hdr_dmas.into_iter().flatten() {
                            self.recycle_dma_buffer(recycle_mode, h, VirtioBufKind::Header);
                        }
                        for d in data_dmas.into_iter().flatten() {
                            self.recycle_dma_buffer(recycle_mode, d, VirtioBufKind::WriteData);
                        }
                        return Err(BlockError::Busy);
                    }
                    if reaped > 0 || fatal {
                        continue;
                    }
                    if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                        let _sleep_guard = SleepWaiterGuard::enter(self);
                        let epoch = io_wake_epoch(self.wait_channel);
                        let _ = self.drain_used(pool_mode_fn(), true);
                        let ready_or_failed = {
                            let _lock = self.lock.lock();
                            self.device_failed.load(Ordering::Acquire)
                                || self.queue.is_fatal()
                                || (self.queue.available_descs() >= 6
                                    && self
                                        .req_buffers
                                        .lock()
                                        .iter()
                                        .filter(|b| !b.in_use)
                                        .take(2)
                                        .count()
                                        >= 2)
                        };
                        if !ready_or_failed && submit_wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS)
                        {
                            let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                        }
                        if !submit_wait.check_clock_now() {
                            let recycle_mode = pool_mode_fn();
                            for h in hdr_dmas.into_iter().flatten() {
                                self.recycle_dma_buffer(recycle_mode, h, VirtioBufKind::Header);
                            }
                            for d in data_dmas.into_iter().flatten() {
                                self.recycle_dma_buffer(recycle_mode, d, VirtioBufKind::WriteData);
                            }
                            return Err(BlockError::Busy);
                        }
                    } else {
                        core::hint::spin_loop();
                    }
                }
            }
        };
        // `self.lock` is RELEASED here! Wait for both slots with a fresh execution budget.
        let mut wait = RequestWait::start();

        let mut results: [Option<RequestCompletion<B>>; 2] = [None, None];
        for i in 0..2 {
            results[i] = self.wait_for_slot(
                buf_indices[i],
                req_gens[i],
                wait_mode,
                pool_mode_fn(),
                &mut wait,
            );
        }

        if results[0].is_none() || results[1].is_none() {
            let _ = self.drain_used(pool_mode_fn(), true);
            let mut harvested_any = false;
            for i in 0..2 {
                if results[i].is_none()
                    && self.slot_states[buf_indices[i]].load(Ordering::Acquire) == SLOT_COMPLETED
                {
                    results[i] = self.harvest_completed_slot(buf_indices[i], req_gens[i]);
                    harvested_any |= results[i].is_some();
                }
            }
            if harvested_any {
                wake_io_waiters(self.wait_channel);
            }
        }

        if results[0].is_none() || results[1].is_none() {
            let mut reset_err = None;
            let max_drain_batches = (self.queue.size as usize).max(4) / 4 + 1;
            for batch_iter in 0..max_drain_batches {
                let (done, err_out, recycled) = {
                    let lock = self.lock.lock();
                    let (reaped, _, recycled) = self.drain_used_batch_locked(&lock);
                    for i in 0..2 {
                        if results[i].is_none()
                            && self.slot_states[buf_indices[i]].load(Ordering::Acquire)
                                == SLOT_COMPLETED
                        {
                            results[i] = self.harvest_completed_slot(buf_indices[i], req_gens[i]);
                        }
                    }
                    if results[0].is_some() && results[1].is_some() {
                        (true, None, recycled)
                    } else if reaped == 4 && batch_iter + 1 < max_drain_batches {
                        (false, None, recycled)
                    } else {
                        let mut abandoned_now = 0usize;
                        {
                            let mut buffers = self.req_buffers.lock();
                            for i in 0..2 {
                                if results[i].is_none()
                                    && buffers[buf_indices[i]].generation == req_gens[i]
                                {
                                    if let Some(meta) = buffers[buf_indices[i]].pending.as_mut() {
                                        if !meta.abandoned {
                                            meta.abandoned = true;
                                            self.slot_states[buf_indices[i]]
                                                .store(SLOT_ABANDONED, Ordering::Release);
                                            abandoned_now += 1;
                                        }
                                    }
                                }
                            }
                        }
                        let err = if abandoned_now > 0 {
                            let _ = TIMEOUT_LEAKED_REQUESTS.fetch_update(
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                                |v| v.checked_add(abandoned_now),
                            );
                            if let Err(BlockError::Offline) = reset_fn(&lock) {
                                BlockError::Offline
                            } else {
                                BlockError::Io
                            }
                        } else if self.device_failed.load(Ordering::Acquire) {
                            BlockError::Offline
                        } else {
                            BlockError::Io
                        };
                        (true, Some(err), recycled)
                    }
                };
                self.finish_recycled_batch(pool_mode_fn(), recycled);
                if done {
                    reset_err = err_out;
                    break;
                }
            }
            wake_io_waiters(self.wait_channel);
            if let Some(err) = reset_err {
                return Err(err);
            }
        }

        for r in results {
            match r {
                Some(RequestCompletion::Io(Ok(CompletedIo::Write(_)))) => {}
                Some(RequestCompletion::Io(Err(e))) | Some(RequestCompletion::Flush(Err(e))) => {
                    return Err(e);
                }
                _ => return Err(BlockError::Io),
            }
        }
        Ok(())
    }

    /// Submit one synchronous flush request, releasing `self.lock` across the wait.
    fn flush_with<E, FMode, FAlloc, FNotify, FReset>(
        &self,
        wait_mode: IoWaitMode,
        pool_mode_fn: FMode,
        mut alloc_fn: FAlloc,
        notify_fn: FNotify,
        reset_fn: FReset,
    ) -> Result<(), BlockError>
    where
        FMode: Fn() -> DmaPoolMode,
        FAlloc: FnMut(usize, DmaDirection) -> Result<B, E>,
        FNotify: FnOnce(),
        FReset: Fn(&spin::MutexGuard<'_, ()>) -> Result<(), BlockError>,
    {
        if self.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if (self.queue.size as usize) < 2 {
            return Err(BlockError::Busy);
        }
        let pool_mode = pool_mode_fn();
        let header_size = core::mem::size_of::<VirtioBlkReqHeader>();
        let header_status_dma_size = (header_size + 1).max(32);
        let header_status_dma = self
            .acquire_dma_buffer(
                pool_mode,
                header_status_dma_size,
                VirtioBufKind::Header,
                &mut alloc_fn,
            )
            .map_err(|_| log_request_failure("flush", 0, 0, BlockError::NoMem))?;

        let header = VirtioBlkReqHeader {
            req_type: blk_types::VIRTIO_BLK_T_FLUSH,
            reserved: 0,
            sector: 0,
        };
        unsafe {
            core::ptr::write(
                header_status_dma.virt_ptr() as *mut VirtioBlkReqHeader,
                header,
            );
            core::ptr::write(header_status_dma.virt_ptr().add(header_size), 0xFFu8);
        }
        let header_phys = header_status_dma.iova();
        let status_phys = header_status_dma.iova() + header_size as u64;

        let mut submit_wait = RequestWait::start();
        let mut header_status_dma = Some(header_status_dma);
        let mut notify_fn = Some(notify_fn);

        let (buf_idx, req_gen, desc0) = loop {
            enum FlushStep {
                Submitted {
                    slot_idx: usize,
                    req_gen: u64,
                    desc0: u16,
                },
                Retry {
                    reaped: usize,
                    fatal: bool,
                },
                Fail(BlockError),
            }

            let mut wake_needed = false;
            let mut recycled: [Option<(B, VirtioBufKind)>; 8] = [const { None }; 8];
            let step = {
                let lock = self.lock.lock();
                if self.device_failed.load(Ordering::Acquire) {
                    FlushStep::Fail(BlockError::Offline)
                } else {
                    let mut fatal_err: Option<BlockError> = None;
                    if self.queue.is_fatal() {
                        match reset_fn(&lock) {
                            Ok(()) => wake_needed = true,
                            Err(e) => {
                                wake_needed = true;
                                fatal_err = Some(e);
                            }
                        }
                    }
                    if let Some(err) = fatal_err {
                        FlushStep::Fail(err)
                    } else {
                        let mut reaped = 0usize;
                        let has_free_slot = self.req_buffers.lock().iter().any(|b| !b.in_use);
                        if !has_free_slot || self.queue.available_descs() < 2 {
                            let (r, live, batch) = self.drain_used_batch_locked(&lock);
                            reaped = r;
                            recycled = batch;
                            if live > 0 || self.queue.is_fatal() {
                                wake_needed = true;
                            }
                        }
                        if self.queue.is_fatal() {
                            FlushStep::Retry {
                                reaped,
                                fatal: true,
                            }
                        } else {
                            let mut buffers = self.req_buffers.lock();
                            let free_slot = buffers.iter().position(|b| !b.in_use);
                            if let (Some(slot_idx), true) =
                                (free_slot, self.queue.available_descs() >= 2)
                            {
                                if let Some(desc0) = self.queue.alloc_desc() {
                                    if let Some(desc1) = self.queue.alloc_desc() {
                                        unsafe {
                                            self.queue.write_desc(
                                                desc0,
                                                VringDesc {
                                                    addr: header_phys,
                                                    len: header_size as u32,
                                                    flags: VRING_DESC_F_NEXT,
                                                    next: desc1,
                                                },
                                            );

                                            self.queue.write_desc(
                                                desc1,
                                                VringDesc {
                                                    addr: status_phys,
                                                    len: 1,
                                                    flags: VRING_DESC_F_WRITE,
                                                    next: 0,
                                                },
                                            );
                                        }

                                        let req_gen = self.alloc_req_gen();
                                        let slot = &mut buffers[slot_idx];
                                        slot.in_use = true;
                                        slot.header = header;
                                        slot.status = 0xFF;
                                        slot.generation = req_gen;
                                        slot.completion = None;
                                        slot.pending = Some(RequestMeta {
                                            head: desc0,
                                            desc_chain: [desc0, desc1, 0],
                                            desc_count: 2,
                                            header_status_dma: header_status_dma.take().unwrap(),
                                            header_size,
                                            kind: RequestKind::Flush,
                                            abandoned: false,
                                        });
                                        self.slot_states[slot_idx]
                                            .store(SLOT_IN_FLIGHT, Ordering::Release);
                                        drop(buffers);

                                        unsafe {
                                            self.queue.push_avail(desc0);
                                        }
                                        mb();
                                        (notify_fn.take().unwrap())();
                                        FlushStep::Submitted {
                                            slot_idx,
                                            req_gen,
                                            desc0,
                                        }
                                    } else {
                                        self.queue.free_desc(desc0);
                                        FlushStep::Retry {
                                            reaped,
                                            fatal: false,
                                        }
                                    }
                                } else {
                                    FlushStep::Retry {
                                        reaped,
                                        fatal: false,
                                    }
                                }
                            } else {
                                FlushStep::Retry {
                                    reaped,
                                    fatal: false,
                                }
                            }
                        }
                    }
                }
            };

            self.finish_recycled_batch(pool_mode_fn(), recycled);
            if wake_needed {
                wake_io_waiters(self.wait_channel);
            }

            match step {
                FlushStep::Submitted {
                    slot_idx,
                    req_gen,
                    desc0,
                } => break (slot_idx, req_gen, desc0),
                FlushStep::Fail(err) => {
                    if let Some(h) = header_status_dma.take() {
                        self.recycle_dma_buffer(pool_mode_fn(), h, VirtioBufKind::Header);
                    }
                    return Err(err);
                }
                FlushStep::Retry { reaped, fatal } => {
                    if !submit_wait.spend() {
                        if let Some(h) = header_status_dma.take() {
                            self.recycle_dma_buffer(pool_mode_fn(), h, VirtioBufKind::Header);
                        }
                        return Err(BlockError::Busy);
                    }
                    if reaped > 0 || fatal {
                        continue;
                    }
                    if wait_mode == IoWaitMode::SleepIfPreemptible && can_sleep_for_io() {
                        let _sleep_guard = SleepWaiterGuard::enter(self);
                        let epoch = io_wake_epoch(self.wait_channel);
                        let _ = self.drain_used(pool_mode_fn(), true);
                        let ready_or_failed = {
                            let _lock = self.lock.lock();
                            self.device_failed.load(Ordering::Acquire)
                                || self.queue.is_fatal()
                                || (self.queue.available_descs() >= 2
                                    && self.req_buffers.lock().iter().any(|b| !b.in_use))
                        };
                        if !ready_or_failed && submit_wait.spend_sleep_quantum(IO_SLEEP_QUANTUM_NS)
                        {
                            let _ = wait_io_since(self.wait_channel, epoch, IO_SLEEP_QUANTUM_NS);
                        }
                        if !submit_wait.check_clock_now() {
                            if let Some(h) = header_status_dma.take() {
                                self.recycle_dma_buffer(pool_mode_fn(), h, VirtioBufKind::Header);
                            }
                            return Err(BlockError::Busy);
                        }
                    } else {
                        core::hint::spin_loop();
                    }
                }
            }
        };
        // `self.lock` is RELEASED here! Wait for flush completion with a fresh budget.
        let mut wait = RequestWait::start();

        let mut comp = self.wait_for_slot(buf_idx, req_gen, wait_mode, pool_mode_fn(), &mut wait);

        if comp.is_none() {
            let _ = self.drain_used(pool_mode_fn(), true);
            if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                comp = self.harvest_completed_slot(buf_idx, req_gen);
                if comp.is_some() {
                    wake_io_waiters(self.wait_channel);
                }
            }
        }

        if comp.is_none() {
            let mut final_comp = None;
            let mut reset_err = None;
            let max_drain_batches = (self.queue.size as usize).max(4) / 4 + 1;
            for batch_iter in 0..max_drain_batches {
                let (done, comp_out, err_out, recycled) = {
                    let lock = self.lock.lock();
                    let (reaped, _, recycled) = self.drain_used_batch_locked(&lock);
                    if self.slot_states[buf_idx].load(Ordering::Acquire) == SLOT_COMPLETED {
                        (
                            true,
                            self.harvest_completed_slot(buf_idx, req_gen),
                            None,
                            recycled,
                        )
                    } else if reaped == 4 && batch_iter + 1 < max_drain_batches {
                        (false, None, None, recycled)
                    } else {
                        let mut should_reset = false;
                        {
                            let mut buffers = self.req_buffers.lock();
                            if buffers[buf_idx].generation == req_gen {
                                if let Some(meta) = buffers[buf_idx].pending.as_mut() {
                                    if !meta.abandoned {
                                        meta.abandoned = true;
                                        self.slot_states[buf_idx]
                                            .store(SLOT_ABANDONED, Ordering::Release);
                                        should_reset = true;
                                    }
                                }
                            }
                        }
                        let err = if should_reset {
                            let leaked = TIMEOUT_LEAKED_REQUESTS
                                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                    Some(v.saturating_add(1))
                                })
                                .unwrap_or(0)
                                + 1;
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
                            if let Err(BlockError::Offline) = reset_fn(&lock) {
                                BlockError::Offline
                            } else {
                                BlockError::Io
                            }
                        } else if self.device_failed.load(Ordering::Acquire) {
                            BlockError::Offline
                        } else {
                            BlockError::Io
                        };
                        (true, None, Some(err), recycled)
                    }
                };
                self.finish_recycled_batch(pool_mode_fn(), recycled);
                if done {
                    final_comp = comp_out;
                    reset_err = err_out;
                    break;
                }
            }
            wake_io_waiters(self.wait_channel);
            if let Some(err) = reset_err {
                return Err(err);
            }
            comp = final_comp;
        }

        match comp {
            Some(RequestCompletion::Flush(res)) => res,
            Some(RequestCompletion::Io(Err(e))) => Err(e),
            _ => Err(BlockError::Io),
        }
    }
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
    /// The caller must keep the dedicated, uncached device page mapped
    /// through teardown. Platform discovery must exclude usable RAM first.
    pub unsafe fn probe_mmio(
        mmio_phys: u64,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        let virt = mmio_phys
            .checked_add(virt_offset)
            .ok_or(BlockError::NotFound)?;
        // Verify that the active page table maps the expected device page.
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
        Self::probe_with_transport(VirtioTransport::Mmio(transport), None, false, 0, name, None)?
            .activate_queue()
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
    /// The caller transfers ownership of PCI decoding and any device attachment.
    /// The capability windows must remain mapped through teardown.
    pub unsafe fn probe_pci(
        pci_id: PciDeviceId,
        iommu_attached: bool,
        dma_domain: DomainId,
        pci_addrs: VirtioPciAddrs,
        virt_offset: u64,
        name: &str,
    ) -> Result<Arc<Self>, BlockError> {
        Self::probe_pci_with_msix(
            pci_id,
            iommu_attached,
            dma_domain,
            pci_addrs,
            virt_offset,
            name,
            None,
        )
    }

    /// Probe for a virtio-blk device using virtio-pci modern transport with an
    /// optional pre-probed MSI-X BAR for interrupt-driven sleepable waits.
    ///
    /// # Safety
    /// The caller transfers ownership of PCI decoding and any device attachment.
    /// The capability windows must remain mapped through teardown.
    pub unsafe fn probe_pci_with_msix(
        pci_id: PciDeviceId,
        iommu_attached: bool,
        dma_domain: DomainId,
        pci_addrs: VirtioPciAddrs,
        virt_offset: u64,
        name: &str,
        preprobed_msix: Option<PreprobedMsixBar>,
    ) -> Result<Arc<Self>, BlockError> {
        // Own PCI rollback until a fully allocated device can take over.
        // Once queue addresses are exposed, only teardown_locked may detach.
        let prepared = VirtioPciTransport::from_addrs(pci_addrs, virt_offset)
            .ok_or(BlockError::NotSupported)
            .and_then(|transport| {
                Self::probe_with_transport(
                    VirtioTransport::Pci(transport),
                    Some(pci_id),
                    iommu_attached,
                    dma_domain,
                    name,
                    preprobed_msix,
                )
            });
        match prepared {
            Ok(device) => device.activate_queue(),
            Err(error) => {
                let phase = "virtio-blk PCI preparation";
                if let Some((outcome, detached)) = contain_pci_reset(
                    Some(pci_id),
                    iommu_attached,
                    phase,
                    crate::pci::disable_memory_and_bus_master,
                    crate::pci::detach_or_verify_iommu_isolated,
                ) {
                    crate::pci::panic_if_uncontained_bme(pci_id, outcome, detached, phase);
                }
                Err(error)
            }
        }
    }

    /// Common probe logic for any transport.
    unsafe fn probe_with_transport(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        dma_domain: DomainId,
        name: &str,
        preprobed_msix: Option<PreprobedMsixBar>,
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

        // Require acknowledgement before constructing a new queue. An MMIO
        // device may still own firmware DMA and has no PCI containment path.
        let acked = transport.reset_and_await_ack(1_000_000);
        mb();
        if !acked {
            if pci_id.is_none() {
                panic!("SECURITY: virtio-blk MMIO transport did not acknowledge initial reset");
            }
            return Err(BlockError::Offline);
        }

        let prepared = Self::prepare_device(
            transport,
            pci_id,
            iommu_attached,
            dma_domain,
            name,
            preprobed_msix,
        );
        if prepared.is_err() {
            // The initial reset completed and no DMA addresses were published.
            // One bounded reset covers every negotiation and allocation error.
            let acked = transport.reset_and_await_ack(1_000_000);
            mb();
            if !acked {
                return Err(BlockError::Offline);
            }
        }
        prepared
    }

    /// Finish every fallible allocation before exposing any DMA address.
    unsafe fn prepare_device(
        transport: VirtioTransport,
        pci_id: Option<PciDeviceId>,
        iommu_attached: bool,
        dma_domain: DomainId,
        name: &str,
        preprobed_msix: Option<PreprobedMsixBar>,
    ) -> Result<Arc<Self>, BlockError> {
        // Acknowledge device
        transport.set_status(VIRTIO_STATUS_ACKNOWLEDGE);

        // Set DRIVER status
        let status = transport.status();
        transport.set_status(status | VIRTIO_STATUS_DRIVER);

        // Read device features
        let device_features = transport.device_features();

        // Modern virtio devices (1.0+) MUST offer VIRTIO_F_VERSION_1.
        if device_features & VIRTIO_F_VERSION_1 == 0 {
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
            return Err(BlockError::NotSupported);
        }

        let (geometry, physical_block_size) = read_geometry(
            driver_features,
            || transport.config_generation(),
            |offset| transport.read_config_u32(offset),
            |offset| {
                let mut byte = [0u8; 1];
                transport
                    .read_config_bytes(offset, &mut byte)
                    .then_some(byte[0])
            },
        )?;
        let read_only = driver_features & blk_features::VIRTIO_BLK_F_RO != 0;

        // Setup queue 0: an ordinary read/write request requires 3 descriptors
        // (header + data + status).
        let queue_size_max = transport.queue_max(0);
        let queue_size = queue_size_max.min(DEFAULT_QUEUE_SIZE);

        if queue_size < 3 {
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
        let mut heap_reservation = try_reserve_heap(
            HeapClass::Device,
            estimated_heap_bytes.map_err(|_| BlockError::NoMem)?,
        )
        .map_err(|_| BlockError::NoMem)?;

        // Finish every fallible ordinary-heap allocation before the
        // queue is published to the device.  Both containers retain fixed
        // capacity for the device lifetime, so request completion and
        // descriptor return never need to grow them under pressure.
        let mut owned_name = String::new();
        if owned_name.try_reserve_exact(name.len()).is_err() {
            return Err(BlockError::NoMem);
        }
        owned_name.push_str(name);

        let mut req_buffers = Vec::new();
        if req_buffers.try_reserve_exact(MAX_PENDING).is_err() {
            return Err(BlockError::NoMem);
        }
        for _ in 0..MAX_PENDING {
            req_buffers.push(RequestBuffer {
                header: VirtioBlkReqHeader::default(),
                status: 0,
                in_use: false,
                generation: 0,
                pending: None,
                completion: None,
            });
        }

        let queue_mem_size = VirtQueue::calc_size(queue_size);
        let virtqueue_dma =
            Self::alloc_dma_memory(dma_domain, queue_mem_size, DmaDirection::Bidirectional)?;
        // SAFETY: both addresses describe the same private, page-aligned
        // buffer. The device retains that allocation until reset or quarantine.
        let queue = VirtQueue::try_new(
            virtqueue_dma.virt_ptr(),
            virtqueue_dma.iova(),
            queue_size,
            transport.queue_notify_off(0),
        )?;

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
        heap_reservation
            .resize(actual_heap_bytes?)
            .map_err(|_| BlockError::NoMem)?;
        let heap_charge = heap_reservation.commit().map_err(|_| BlockError::NoMem)?;

        // Arc allocation may drop its argument on failure. The staged owner
        // stays disarmed until the probe has transferred cleanup responsibility.
        let core = VirtioBlkCore::new(queue, req_buffers, VIRTIO_BLK_WAIT_CHANNEL, dma_domain);
        // Suppress virtqueue interrupts until a sleepable waiter parks.
        core.queue.set_interrupts_enabled(false);
        let device = Arc::try_new(Self {
            name: owned_name,
            transport,
            pci_id,
            iommu_attached,
            dma_domain,
            teardown_armed: AtomicBool::new(false),
            #[cfg(test)]
            test_io: None,
            msi: Mutex::new(None),
            virtqueue_dma: Mutex::new(Some(virtqueue_dma)),
            geometry,
            physical_block_size,
            read_only,
            features: driver_features,
            core,
            _heap_charge: heap_charge,
        })
        .map_err(|_| BlockError::NoMem)?;

        // Arm optional PCI MSI-X vector 0 for interrupt-driven sleepable waits
        // BEFORE publishing queue readiness and DRIVER_OK (VirtIO 1.2 §4.1.4.3).
        if let Some(id) = pci_id {
            let bdf = PciBdf::new(id.segment, id.bus, id.device, id.function);
            if let Ok(alloc) = crate::pcie::enable_device_msi(
                bdf,
                Some(virtio_blk_msi_irq_handler),
                None,
                preprobed_msix,
            ) {
                if alloc.mode() == MsiMode::MsiX
                    && device.transport.configure_pci_msix_queue_vector(0, 0)
                {
                    *device.msi.lock() = Some(alloc);
                    device.core.has_msix.store(true, Ordering::Release);
                } else {
                    drop(alloc);
                }
            }
        }

        Ok(device)
    }

    /// Hand queue ownership to hardware only after arming terminal teardown.
    unsafe fn activate_queue(self: Arc<Self>) -> Result<Arc<Self>, BlockError> {
        self.teardown_armed.store(true, Ordering::Release);
        self.transport.setup_queue(
            0,
            self.core.queue.size,
            self.core.queue.desc_iova,
            self.core.queue.avail_iova,
            self.core.queue.used_iova,
        );
        self.transport.queue_ready(0, true);
        self.transport
            .set_status(self.transport.status() | VIRTIO_STATUS_DRIVER_OK);
        mb();
        let status = self.status_readback();
        if status & VIRTIO_STATUS_DRIVER_OK == 0 || status & VIRTIO_STATUS_FAILED != 0 {
            let lock = self.core.lock.lock();
            self.teardown_locked(&lock, TeardownReason::ProbeFailed)?;
            return Err(BlockError::Io);
        }
        Ok(self)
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
            self.transport.notify(0, self.core.queue.notify_off);
        }
    }

    /// Reset and reinitialize the virtio-blk device to recover from timeouts.
    ///
    /// This is called when an I/O request times out. It:
    /// 1. Sets `device_failed` to block new I/O
    /// 2. Resets the device via VirtIO status register (writing 0)
    /// 3. Reclaims all in-flight DMA buffers (scrubbed for security) and wakes
    ///    any other concurrent waiters with `Err(BlockError::Io)`
    /// 4. Resets virtqueue descriptor/ring state
    /// 5. Re-initializes the device through the standard VirtIO init sequence
    /// 6. Clears `device_failed` on successful recovery
    ///
    /// Caller must hold `self.core.lock` (enforced by the guard parameter).
    fn reset_device(&self, lock_proof: &spin::MutexGuard<'_, ()>) -> Result<(), BlockError> {
        // A waiter racing a terminal teardown must not access disabled MMIO.
        if !self.teardown_armed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        self.core.device_failed.store(true, Ordering::Release);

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
        if !self.reset_and_await_ack() {
            return self.teardown_locked(lock_proof, TeardownReason::ResetTimedOut);
        }

        // Reclaim all in-use request buffers and clear the persistent DMA pool.
        let recovered_leaked = self.core.reclaim_on_acked_reset_locked(lock_proof);

        // Reset virtqueue software state: used index, descriptor allocation.
        self.core.queue.last_used_idx.store(0, Ordering::Relaxed);
        self.core.queue.clear_fatal();

        {
            let qsz = self.core.queue.size as usize;

            // Lock ordering: alloc_bitmap → free_list (consistent with alloc/free paths).
            // Both vectors already hold pre-allocated capacity `qsz` from init_device.
            let mut alloc = self.core.queue.alloc_bitmap.lock();
            alloc.clear();
            alloc.resize(qsz, false);

            let mut free = self.core.queue.free_list.lock();
            free.clear();
            for i in (0..self.core.queue.size).rev() {
                free.push(i);
            }
        }

        // Clear ring memory so used/avail indices restart from 0.
        unsafe {
            let qsz = self.core.queue.size;
            core::ptr::write_bytes(self.core.queue.desc, 0, qsz as usize);
            let avail_bytes = 4 + 2 * qsz as usize + 2;
            core::ptr::write_bytes(self.core.queue.avail as *mut u8, 0, avail_bytes);
            let used_bytes = 4 + 8 * qsz as usize + 2;
            core::ptr::write_bytes(self.core.queue.used as *mut u8, 0, used_bytes);
        }

        // Restore avail-ring interrupt flag to match current sleepable waiters.
        let enable_irqs = self.core.has_msix.load(Ordering::Acquire)
            && self.core.sleeping_waiters.load(Ordering::Acquire) > 0;
        self.core.queue.set_interrupts_enabled(enable_irqs);

        // Decrement global leaked counter for resources we recovered.
        if recovered_leaked != 0 {
            let _ =
                TIMEOUT_LEAKED_REQUESTS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                    v.checked_sub(recovered_leaked)
                });
        }

        if let Err(error) = self.restore_after_reset() {
            // Even DRIVER_OK rejection may follow a live queue publication.
            // A failed cleanup reset supersedes the negotiation error.
            self.teardown_locked(lock_proof, TeardownReason::RestoreFailed)?;
            return Err(error);
        }

        // Recovery is hardware-acknowledged; only this point may reopen I/O.
        self.core.device_failed.store(false, Ordering::Release);
        klog!(
            Warn,
            "[virtio-blk] R106-3: device {} reset successful, recovered {} abandoned requests",
            self.name,
            recovered_leaked
        );
        Ok(())
    }

    /// Every failure here returns through the same terminal teardown.
    fn restore_after_reset(&self) -> Result<(), BlockError> {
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

            let status = self.status_readback();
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
            if self.core.queue.size == 0 || self.core.queue.size > queue_size_max {
                let status = self.transport.status();
                self.transport.set_status(status | VIRTIO_STATUS_FAILED);
                klog!(
                    Error,
                    "[virtio-blk] R106-3: queue size {} exceeds max {} after reset",
                    self.core.queue.size,
                    queue_size_max
                );
                return Err(BlockError::NotSupported);
            }

            // Re-arm PCI MSI-X queue vector 0 after reset if previously configured.
            if self.core.has_msix.load(Ordering::Acquire)
                && !self.transport.configure_pci_msix_queue_vector(0, 0)
            {
                self.core.has_msix.store(false, Ordering::Release);
                self.core.queue.set_interrupts_enabled(false);
                drop(self.msi.lock().take());
            }

            self.transport.setup_queue(
                0,
                self.core.queue.size,
                self.core.queue.desc_iova,
                self.core.queue.avail_iova,
                self.core.queue.used_iova,
            );
            self.transport.queue_ready(0, true);

            let status = self.transport.status();
            self.transport.set_status(status | VIRTIO_STATUS_DRIVER_OK);
        }

        // The status write is a request, not evidence that the
        // device accepted the recovered queue. Keep failure sticky unless a
        // readback proves DRIVER_OK and proves FAILED clear.
        mb();
        let recovered_status = self.status_readback();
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

        Ok(())
    }

    /// Process a single synchronous request without holding `self.core.lock`
    /// across the hardware wait.
    fn do_request(
        &self,
        sector: u64,
        data: SyncRequestData<'_>,
        wait_mode: IoWaitMode,
    ) -> Result<usize, BlockError> {
        if self.core.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if data.is_write() && self.read_only {
            return Err(BlockError::ReadOnly);
        }
        if data.len() > u32::MAX as usize {
            return Err(BlockError::Invalid);
        }
        let header_sector = self.geometry.virtio_header_sector(sector, data.len())?;
        self.core.do_request_with(
            sector,
            header_sector,
            data,
            wait_mode,
            current_dma_pool_mode,
            |size, dir| alloc_dma_buffer_for_domain(self.dma_domain, size, dir),
            || self.notify(),
            |lock| self.reset_device(lock),
        )
    }

    /// Pipeline two independent synchronous writes in one virtqueue notify
    /// round-trip while releasing `self.core.lock` across the wait.
    fn do_write_pair(
        &self,
        reqs: [(u64, &[u8]); 2],
        wait_mode: IoWaitMode,
    ) -> Result<(), BlockError> {
        if self.core.device_failed.load(Ordering::Acquire) {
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
        self.core.do_write_pair_with(
            header_sectors,
            reqs,
            wait_mode,
            current_dma_pool_mode,
            |size, dir| alloc_dma_buffer_for_domain(self.dma_domain, size, dir),
            || self.notify(),
            |lock| self.reset_device(lock),
        )
    }

    /// Submit a flush barrier with the requested wait mode.
    fn flush_with_mode(&self, wait_mode: IoWaitMode) -> Result<(), BlockError> {
        if self.core.device_failed.load(Ordering::Acquire) {
            return Err(BlockError::Offline);
        }
        if self.features & blk_features::VIRTIO_BLK_F_FLUSH == 0 {
            return Err(BlockError::NotSupported);
        }
        self.core.flush_with(
            wait_mode,
            current_dma_pool_mode,
            |size, dir| alloc_dma_buffer_for_domain(self.dma_domain, size, dir),
            || self.notify(),
            |lock| self.reset_device(lock),
        )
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
                    self.do_request(bio.sector, SyncRequestData::Read(buf), IoWaitMode::PollOnly)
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
                        match self.do_request(
                            current_sector,
                            SyncRequestData::Read(buf),
                            IoWaitMode::PollOnly,
                        ) {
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
                    self.do_request(
                        bio.sector,
                        SyncRequestData::Write(buf),
                        IoWaitMode::PollOnly,
                    )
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
                        match self.do_request(
                            current_sector,
                            SyncRequestData::Write(buf),
                            IoWaitMode::PollOnly,
                        ) {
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
        self.do_request(sector, SyncRequestData::Read(buf), IoWaitMode::PollOnly)
    }

    fn read_sync_sleepable(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.do_request(
            sector,
            SyncRequestData::Read(buf),
            IoWaitMode::SleepIfPreemptible,
        )
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.do_request(sector, SyncRequestData::Write(buf), IoWaitMode::PollOnly)
    }

    fn write_sync_sleepable(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.do_request(
            sector,
            SyncRequestData::Write(buf),
            IoWaitMode::SleepIfPreemptible,
        )
    }

    fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
        if writes.len() == 2 && current_dma_pool_mode() != DmaPoolMode::Bypass {
            match self.do_write_pair([writes[0], writes[1]], IoWaitMode::PollOnly) {
                Ok(()) => return Ok(()),
                Err(BlockError::Busy | BlockError::NoMem) => {
                    // Fall through to sequential single-request path under pressure.
                }
                Err(e) => return Err(e),
            }
        }
        for (idx, &(sector, buf)) in writes.iter().enumerate() {
            let written =
                match self.do_request(sector, SyncRequestData::Write(buf), IoWaitMode::PollOnly) {
                    Ok(written) => written,
                    Err(BlockError::NoMem | BlockError::Busy) if idx > 0 => {
                        return Err(BlockError::Io)
                    }
                    Err(e) => return Err(e),
                };
            if written != buf.len() {
                return Err(BlockError::Io);
            }
        }
        Ok(())
    }

    fn durability(&self) -> crate::DurabilityGuarantee {
        // Legacy devices cannot reliably promise write-through without a
        // negotiated flush barrier.
        if self.features & blk_features::VIRTIO_BLK_F_FLUSH != 0 {
            crate::DurabilityGuarantee::FlushBarrier
        } else {
            crate::DurabilityGuarantee::Unsupported
        }
    }

    fn supports_coalesced_write(&self) -> bool {
        self.core.queue.size >= 6
    }

    fn flush(&self) -> Result<(), BlockError> {
        self.flush_with_mode(IoWaitMode::PollOnly)
    }

    fn flush_sleepable(&self) -> Result<(), BlockError> {
        self.flush_with_mode(IoWaitMode::SleepIfPreemptible)
    }

    fn commit_published(&self) {
        if let Some(msi) = self.msi.lock().as_mut() {
            msi.commit_mmio();
        }
    }

    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        let lock = self.core.lock.lock();
        self.teardown_locked(&lock, TeardownReason::Rollback)
    }
}

impl Drop for VirtioBlkDevice {
    fn drop(&mut self) {
        let lock = self.core.lock.lock();
        // An unacknowledged reset quarantines all DMA owners before returning.
        let _ = self.teardown_locked(&lock, TeardownReason::LastOwner);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TeardownReason {
    ProbeFailed,
    Rollback,
    LastOwner,
    ResetTimedOut,
    RestoreFailed,
}

impl VirtioBlkDevice {
    /// A reset write alone cannot prove that posted DMA has drained.
    fn reset_and_await_ack(&self) -> bool {
        // SAFETY: the caller holds core.lock and still owns live MMIO.
        let acked = unsafe { self.transport.reset_and_await_ack(1_000_000) };
        mb();
        #[cfg(test)]
        if let Some(io) = &self.test_io {
            return acked && io.reset_acked();
        }
        acked
    }

    /// Read a requested status transition during activation or recovery.
    fn status_readback(&self) -> u32 {
        // SAFETY: activation owns the private probe or recovery holds core.lock.
        let status = unsafe { self.transport.status() };
        #[cfg(test)]
        if let Some(io) = &self.test_io {
            return status & !io.refuse_status;
        }
        status
    }

    fn teardown_locked(
        &self,
        lock: &spin::MutexGuard<'_, ()>,
        reason: TeardownReason,
    ) -> Result<(), BlockError> {
        // Rollback can release the MMIO mapping while other Arcs still exist.
        // Never reset or detach a second time, even on the last Arc's Drop.
        if !self.teardown_armed.swap(false, Ordering::AcqRel) {
            return if self.core.dma_quarantined.load(Ordering::Acquire) {
                Err(BlockError::Offline)
            } else {
                Ok(())
            };
        }
        self.core.device_failed.store(true, Ordering::Release);
        self.core.has_msix.store(false, Ordering::Release);
        let msi = self.msi.lock().take();
        if let Some(msi) = &msi {
            msi.disable_msix_source();
        }
        let reset_acked = if reason == TeardownReason::ResetTimedOut {
            // Do not submit another command after an ambiguous runtime reset.
            false
        } else {
            // SAFETY: the publication guard or published device still owns MMIO.
            unsafe { self.transport.queue_ready(0, false) };
            self.reset_and_await_ack()
        };
        if reset_acked {
            drop(msi);
        } else {
            if let Some(msi) = msi {
                msi.quarantine();
            }
            // Neither PCI command readback nor IOMMU detach drains posted DMA.
            let ring_dma = self.virtqueue_dma.lock().take();
            self.core.quarantine_on_unacked_reset_locked(lock, ring_dma);
        }

        let phase = match reason {
            TeardownReason::ProbeFailed => "initialization DRIVER_OK failure",
            TeardownReason::Rollback => "unpublished rollback",
            TeardownReason::LastOwner => "device drop",
            TeardownReason::ResetTimedOut => "runtime reset timeout",
            TeardownReason::RestoreFailed => "post-reset initialization failure",
        };
        let containment = contain_pci_reset(
            self.pci_id,
            self.iommu_attached,
            phase,
            |id| {
                #[cfg(test)]
                if let Some(io) = &self.test_io {
                    return io.disable_pci(id, self.core.dma_quarantined.load(Ordering::Acquire));
                }
                crate::pci::disable_memory_and_bus_master(id)
            },
            |id| {
                #[cfg(test)]
                if let Some(io) = &self.test_io {
                    return io.detach(id);
                }
                crate::pci::detach_or_verify_iommu_isolated(id)
            },
        );
        if let (Some(id), Some((outcome, detached))) = (self.pci_id, containment) {
            crate::pci::panic_if_uncontained_bme(id, outcome, detached, phase);
        }
        if !reset_acked {
            klog!(
                Error,
                "[virtio-blk] {} reset unacknowledged during {}; DMA quarantined",
                self.name,
                phase
            );
            return Err(BlockError::Offline);
        }
        Ok(())
    }
}

/// Disable PCI memory decoding and DMA, then retire the device's IOMMU context.
/// The caller must separately quarantine DMA owners on any unacknowledged reset.
fn contain_pci_reset<FDisable, FDetach>(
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
    let pci_id = pci_id?;

    let outcome = disable_bme(pci_id);
    let iommu_detached = if iommu_attached {
        let ok = detach_iommu(pci_id);
        if !ok {
            klog!(
                Error,
                "[virtio-blk] IOMMU detach failed for PCI {:02x}:{:02x}.{} during {}",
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
                "[virtio-blk] PCI {:02x}:{:02x}.{} vanished (0xFFFF) during {} (iommu_detached={}); taking offline",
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
                "[virtio-blk] PCI {:02x}:{:02x}.{} kept MSE/BME set during {} (iommu_detached={}); taking offline",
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
fn quarantine_in_flight_buffers<M, C>(buffers: &mut [RequestSlot<M, C>]) {
    for buffer in buffers.iter_mut() {
        if !buffer.in_use {
            continue;
        }
        if let Some(m) = buffer.pending.take() {
            core::mem::forget(m);
        }
        if let Some(c) = buffer.completion.take() {
            core::mem::forget(c);
        }
        // Keep in_use=true: slot must not look free while descs/DMA are
        // quarantined.
    }
}

#[cfg(test)]
#[path = "teardown_tests.rs"]
mod teardown_tests;

#[cfg(test)]
mod tests {
    extern crate std;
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
        let (queue, used_mem) = build_host_queue(size);
        let used = queue.used;
        // SAFETY: used_mem covers the header plus size ring elements and
        // outlives the returned queue at every call site.
        unsafe {
            write_volatile(addr_of_mut!((*used).idx), used_idx);
            write_volatile(
                used.cast::<u8>().add(4).cast::<VringUsedElem>(),
                VringUsedElem {
                    id: first_id,
                    len: 512,
                },
            );
        }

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
            let idx = read_volatile(addr_of!((*used).idx));
            write_volatile(addr_of_mut!((*used).idx), idx.wrapping_add(1));
            write_volatile(
                used.cast::<u8>().add(4).cast::<VringUsedElem>().add(1),
                VringUsedElem { id: 7, len: 512 },
            );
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
        let mut slots_gone = [RequestSlot::<_, ()> {
            header: VirtioBlkReqHeader::default(),
            status: 0,
            in_use: true,
            generation: 0,
            pending: Some(DropTrackedDma(&drops_gone)),
            completion: None,
        }];
        let outcome_gone = contain_pci_reset(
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
        let mut slots_stuck = [RequestSlot::<_, ()> {
            header: VirtioBlkReqHeader::default(),
            status: 0,
            in_use: true,
            generation: 0,
            pending: Some(DropTrackedDma(&drops_stuck)),
            completion: None,
        }];
        let outcome_stuck = contain_pci_reset(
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
        let outcome_mmio = contain_pci_reset(
            None,
            false,
            "test-mmio-unacked",
            |_id| unreachable!("MMIO has no PCI id"),
            |_id| unreachable!("MMIO has no IOMMU PCI id"),
        );
        assert_eq!(outcome_mmio, None);
    }

    struct FakeDmaBuf {
        storage: alloc::boxed::Box<[u8]>,
        iommu_mapped: bool,
        domain_id: DomainId,
        direction: DmaDirection,
        scrubs: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    }

    impl FakeDmaBuf {
        fn new(
            size: usize,
            iommu_mapped: bool,
            fill_byte: u8,
            scrubs: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        ) -> Self {
            Self::new_in_domain(
                size,
                iommu_mapped,
                0,
                DmaDirection::Bidirectional,
                fill_byte,
                scrubs,
                drops,
            )
        }

        fn new_in_domain(
            size: usize,
            iommu_mapped: bool,
            domain_id: DomainId,
            direction: DmaDirection,
            fill_byte: u8,
            scrubs: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
        ) -> Self {
            let rounded = size.max(4096).next_multiple_of(4096);
            let storage = vec![fill_byte; rounded].into_boxed_slice();
            Self {
                storage,
                iommu_mapped,
                domain_id,
                direction,
                scrubs,
                drops,
            }
        }
    }

    impl PoolDmaBuf for FakeDmaBuf {
        fn iova(&self) -> u64 {
            self.storage.as_ptr() as u64
        }

        fn virt_ptr(&self) -> *mut u8 {
            self.storage.as_ptr() as *mut u8
        }

        fn size(&self) -> usize {
            self.storage.len()
        }

        fn is_iommu_mapped(&self) -> bool {
            self.iommu_mapped
        }

        fn domain_id(&self) -> DomainId {
            self.domain_id
        }

        fn scrub_all(&self) {
            self.scrubs.fetch_add(1, Ordering::SeqCst);
            unsafe {
                scrub_volatile_zero(self.virt_ptr(), self.size());
            }
        }
    }

    impl Drop for FakeDmaBuf {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub(super) type HostVirtQueueBacking = Vec<u64>;

    fn build_host_queue(size: u16) -> (VirtQueue, HostVirtQueueBacking) {
        let mut storage = vec![0u64; VirtQueue::calc_size(size) / 8];
        // SAFETY: the u64 backing covers the complete ring and remains live
        // with the queue. Use a distinct device address to catch IOVA dereferences.
        let queue = unsafe {
            VirtQueue::try_new(storage.as_mut_ptr().cast(), 0x8000_0000, size, 0).unwrap()
        };
        (queue, storage)
    }

    fn build_host_virtio_core(
        queue_size: u16,
    ) -> (Arc<VirtioBlkCore<FakeDmaBuf>>, HostVirtQueueBacking) {
        let (core, backing) = build_host_core(queue_size);
        (Arc::new(core), backing)
    }

    pub(super) fn build_host_core<B: PoolDmaBuf>(
        queue_size: u16,
    ) -> (VirtioBlkCore<B>, HostVirtQueueBacking) {
        let (queue, backing) = build_host_queue(queue_size);
        let mut slots = Vec::with_capacity(MAX_PENDING);
        for _ in 0..MAX_PENDING {
            slots.push(RequestSlot {
                header: VirtioBlkReqHeader::default(),
                status: 0,
                in_use: false,
                generation: 0,
                pending: None,
                completion: None,
            });
        }
        let core = VirtioBlkCore::new(queue, slots, VIRTIO_BLK_WAIT_CHANNEL, 0);
        core.queue.set_interrupts_enabled(false);
        (core, backing)
    }

    #[test]
    fn volatile_block_ring_wraps_without_overwriting_event_fields() {
        let (core, _backing) = build_host_virtio_core(8);
        let queue = &core.queue;
        assert_eq!(
            (queue.desc_iova, queue.avail_iova, queue.used_iova),
            (0x8000_0000, 0x8000_1000, 0x8000_2000)
        );
        let head = queue.alloc_desc().unwrap();
        // SAFETY: the fixture owns both sides of this idle, aligned split ring.
        unsafe {
            let avail = queue.avail.cast::<u8>().add(4).cast::<u16>();
            let used = queue.used.cast::<u8>().add(4).cast::<VringUsedElem>();
            write_volatile(addr_of_mut!((*queue.avail).idx), u16::MAX);
            write_volatile(avail.add(7), u16::MAX);
            write_volatile(avail.add(8), 123);
            queue.write_desc(
                head,
                VringDesc {
                    addr: 0x1234,
                    len: 16,
                    flags: 0,
                    next: 0,
                },
            );
            queue.push_avail(head);
            assert_eq!(read_volatile(avail.add(7)), head);
            assert_eq!(read_volatile(avail.add(8)), 123);
            assert_eq!(read_volatile(addr_of!((*queue.avail).idx)), 0);
            assert_eq!(queue.read_desc(head).addr, 0x1234);
            queue.last_used_idx.store(u16::MAX, Ordering::Relaxed);
            write_volatile(
                used.add(7),
                VringUsedElem {
                    id: u32::from(head),
                    len: 16,
                },
            );
            write_volatile(addr_of_mut!((*queue.used).idx), 0);
            assert_eq!(queue.pop_used().unwrap().len, 16);
            assert!(queue.pop_used().is_none());
        }
    }

    #[test]
    fn flush_without_negotiated_feature_is_unsupported_in_both_wait_modes() {
        mm::publish_heap_budgets();
        let mut registers = [0u32; 1024];
        registers[0] = ::virtio::VIRTIO_MAGIC;
        registers[1] = VIRTIO_VERSION_MODERN;
        // SAFETY: the aligned register page and queue backing outlive the
        // device. Neither flush path should submit a request or allocate DMA.
        let mmio = unsafe { MmioTransport::probe(registers.as_mut_ptr() as u64, 0) }.unwrap();
        let (core, _backing) = build_host_core(16);
        let dev = VirtioBlkDevice {
            name: String::new(),
            transport: VirtioTransport::Mmio(mmio),
            pci_id: None,
            iommu_attached: false,
            teardown_armed: AtomicBool::new(false),
            test_io: None,
            dma_domain: 0,
            msi: Mutex::new(None),
            virtqueue_dma: Mutex::new(None),
            geometry: BlockGeometry::from_logical(512, 128).unwrap(),
            physical_block_size: 512,
            read_only: false,
            features: VIRTIO_F_VERSION_1,
            core,
            _heap_charge: try_reserve_heap(HeapClass::Device, 0)
                .unwrap()
                .commit()
                .unwrap(),
        };
        assert_eq!(dev.durability(), crate::DurabilityGuarantee::Unsupported);
        assert_eq!(dev.flush(), Err(BlockError::NotSupported));
        assert_eq!(dev.flush_sleepable(), Err(BlockError::NotSupported));
        assert_eq!(dev.core.next_req_gen.load(Ordering::Relaxed), 1);
        dev.core.device_failed.store(true, Ordering::Release);
        assert_eq!(dev.flush(), Err(BlockError::Offline));
    }

    #[test]
    fn block6_virtio_blk_iommu_dma_pool_reuses_and_scrubs_and_quarantines() {
        let (core, _backing) = build_host_virtio_core(32);
        let allocs = Arc::new(AtomicUsize::new(0));
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));

        let make_buf = |sz: usize, dir: DmaDirection| -> Result<FakeDmaBuf, ()> {
            allocs.fetch_add(1, Ordering::SeqCst);
            Ok(FakeDmaBuf::new_in_domain(
                sz,
                true,
                0,
                dir,
                0,
                Arc::clone(&scrubs),
                Arc::clone(&drops),
            ))
        };

        // First acquire in IOMMU-active mode allocates 1 header (Bidirectional)
        // + 1 4KiB read data buffer (FromDevice).
        let hdr = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                32,
                VirtioBufKind::Header,
                make_buf,
            )
            .unwrap();
        assert_eq!(hdr.direction, DmaDirection::Bidirectional);
        let data = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                4096,
                VirtioBufKind::ReadData,
                make_buf,
            )
            .unwrap();
        assert_eq!(data.direction, DmaDirection::FromDevice);
        assert_eq!(allocs.load(Ordering::SeqCst), 2);

        // Dirty both buffers with secret bytes, then recycle into IOMMU pool.
        unsafe {
            core::ptr::write_bytes(hdr.virt_ptr(), 0xA5, hdr.size());
            core::ptr::write_bytes(data.virt_ptr(), 0x5A, data.size());
        }
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, hdr, VirtioBufKind::Header);
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, data, VirtioBufKind::ReadData);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "IOMMU buffers must remain persistently pooled instead of unmapped every request"
        );
        assert_eq!(
            scrubs.load(Ordering::SeqCst),
            2,
            "recycled IOMMU buffers must be scrubbed before re-entering the pool"
        );

        // Directional segregation: WriteData (`ToDevice`) must NOT pop the
        // recycled ReadData (`FromDevice`) buffer; it allocates a dedicated
        // ToDevice buffer instead.
        let write_data = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                4096,
                VirtioBufKind::WriteData,
                make_buf,
            )
            .unwrap();
        assert_eq!(write_data.direction, DmaDirection::ToDevice);
        assert_eq!(allocs.load(Ordering::SeqCst), 3);
        core.recycle_dma_buffer(
            DmaPoolMode::IommuActive,
            write_data,
            VirtioBufKind::WriteData,
        );

        // Per-device domain guard: a buffer from a foreign domain must be dropped
        // instead of entering this device's IOMMU pool.
        let foreign = FakeDmaBuf::new_in_domain(
            4096,
            true,
            99,
            DmaDirection::ToDevice,
            0,
            Arc::clone(&scrubs),
            Arc::clone(&drops),
        );
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, foreign, VirtioBufKind::WriteData);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Re-acquiring must hit the pool (zero new allocations) and yield all-zero buffers
        // with matching directional permissions.
        let hdr2 = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                32,
                VirtioBufKind::Header,
                make_buf,
            )
            .unwrap();
        let data2 = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                4096,
                VirtioBufKind::ReadData,
                make_buf,
            )
            .unwrap();
        let write2 = core
            .acquire_dma_buffer(
                DmaPoolMode::IommuActive,
                4096,
                VirtioBufKind::WriteData,
                make_buf,
            )
            .unwrap();
        assert_eq!(hdr2.direction, DmaDirection::Bidirectional);
        assert_eq!(data2.direction, DmaDirection::FromDevice);
        assert_eq!(write2.direction, DmaDirection::ToDevice);
        assert_eq!(allocs.load(Ordering::SeqCst), 3);
        let hdr_slice = unsafe { core::slice::from_raw_parts(hdr2.virt_ptr(), hdr2.size()) };
        let data_slice = unsafe { core::slice::from_raw_parts(data2.virt_ptr(), data2.size()) };
        assert!(hdr_slice.iter().all(|&b| b == 0));
        assert!(data_slice.iter().all(|&b| b == 0));

        // Return to pool and quarantine: buffers must be forgotten (never dropped/freed).
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, hdr2, VirtioBufKind::Header);
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, data2, VirtioBufKind::ReadData);
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, write2, VirtioBufKind::WriteData);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        {
            let lock = core.lock.lock();
            let ring = FakeDmaBuf::new(12288, true, 0, Arc::clone(&scrubs), Arc::clone(&drops));
            core.quarantine_on_unacked_reset_locked(&lock, Some(ring));
        }
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "quarantined IOMMU pool buffers must never drop back to allocator"
        );
        // Any late recycle after quarantine must also forget instead of dropping.
        let late = FakeDmaBuf::new(4096, true, 0, Arc::clone(&scrubs), Arc::clone(&drops));
        core.recycle_dma_buffer(DmaPoolMode::IommuActive, late, VirtioBufKind::ReadData);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn block6_virtio_blk_multi_inflight_out_of_order_and_no_redundant_read_zeroing() {
        use std::thread;
        use std::time::{Duration, Instant};

        let (core, _backing) = build_host_virtio_core(32);
        let allocs = Arc::new(AtomicUsize::new(0));
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let notifies = Arc::new(AtomicUsize::new(0));

        // Wave 1: 3 concurrent IOMMU-mode reads simultaneously in flight.
        // Stamp freshly allocated buffers with sentinel 0x5E so the mock device
        // can verify `do_request_with` did NOT redundantly memset read bounce
        // buffers before submission (freshly allocated/recycled buffers are
        // already zeroed in production).
        let core_dev = Arc::clone(&core);
        let dev_handle = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut heads = [0u16; 3];
            // Wait until ALL 3 requests are simultaneously posted to the avail ring
            // before publishing ANY completion. This fails if `self.lock` is held
            // across the wait.
            loop {
                let avail_idx = unsafe { core_dev.queue.load_avail_idx() };
                if avail_idx >= 3 {
                    for (i, head) in heads.iter_mut().enumerate() {
                        *head = unsafe {
                            read_volatile(
                                core_dev
                                    .queue
                                    .avail
                                    .cast::<u8>()
                                    .add(4)
                                    .cast::<u16>()
                                    .add(i),
                            )
                        };
                    }
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for 3 simultaneous in-flight virtio-blk requests (avail.idx={})",
                    avail_idx
                );
                thread::yield_now();
            }

            // Verify all 3 chains, confirm read bounce buffers were NOT pre-zeroed,
            // fill unique sector payloads, and complete in REVERSE (out-of-order) sequence!
            for (pos, &head) in heads.iter().rev().enumerate() {
                unsafe {
                    let d0 = core_dev.queue.read_desc(head);
                    let d1 = core_dev.queue.read_desc(d0.next);
                    let d2 = core_dev.queue.read_desc(d1.next);
                    let hdr = read_volatile(d0.addr as *const VirtioBlkReqHeader);
                    assert_eq!(hdr.req_type, blk_types::VIRTIO_BLK_T_IN);
                    let data_ptr = d1.addr as *mut u8;
                    assert_eq!(
                        read_volatile(data_ptr),
                        0x5E,
                        "read path must not redundantly zero pre-cleaned DMA bounce buffer"
                    );
                    let fill = (hdr.sector as u8).wrapping_mul(3).wrapping_add(1);
                    core::ptr::write_bytes(data_ptr, fill, d1.len as usize);
                    write_volatile(d2.addr as *mut u8, 0u8);

                    let used = core_dev.queue.used;
                    let slot = used.cast::<u8>().add(4).cast::<VringUsedElem>().add(pos);
                    write_volatile(
                        slot,
                        VringUsedElem {
                            id: u32::from(head),
                            len: d1.len + 1,
                        },
                    );
                    mb();
                    core_dev.queue.store_used_idx((pos + 1) as u16);
                }
            }

            // Wave 2: 3 more concurrent reads to prove 100% persistent IOMMU pool reuse.
            let mut heads2 = [0u16; 3];
            loop {
                let avail_idx = unsafe { core_dev.queue.load_avail_idx() };
                if avail_idx >= 6 {
                    for (i, head) in heads2.iter_mut().enumerate() {
                        *head = unsafe {
                            read_volatile(
                                core_dev
                                    .queue
                                    .avail
                                    .cast::<u8>()
                                    .add(4)
                                    .cast::<u16>()
                                    .add((3 + i) % core_dev.queue.size as usize),
                            )
                        };
                    }
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for wave-2 requests"
                );
                thread::yield_now();
            }

            for (pos, &head) in heads2.iter().rev().enumerate() {
                unsafe {
                    let d0 = core_dev.queue.read_desc(head);
                    let d1 = core_dev.queue.read_desc(d0.next);
                    let d2 = core_dev.queue.read_desc(d1.next);
                    let hdr = read_volatile(d0.addr as *const VirtioBlkReqHeader);
                    let data_ptr = d1.addr as *mut u8;
                    // Recycled pool buffers were scrubbed to 0x00 on return.
                    assert_eq!(read_volatile(data_ptr), 0x00);
                    let fill = (hdr.sector as u8).wrapping_add(0x40);
                    core::ptr::write_bytes(data_ptr, fill, d1.len as usize);
                    write_volatile(d2.addr as *mut u8, 0u8);

                    let used = core_dev.queue.used;
                    let idx = (3 + pos) % core_dev.queue.size as usize;
                    write_volatile(
                        used.cast::<u8>().add(4).cast::<VringUsedElem>().add(idx),
                        VringUsedElem {
                            id: u32::from(head),
                            len: d1.len + 1,
                        },
                    );
                    mb();
                    core_dev.queue.store_used_idx((4 + pos) as u16);
                }
            }
        });

        let mut wave1 = Vec::new();
        for sector in [10u64, 20, 30] {
            let core_t = Arc::clone(&core);
            let allocs_t = Arc::clone(&allocs);
            let scrubs_t = Arc::clone(&scrubs);
            let drops_t = Arc::clone(&drops);
            let notifies_t = Arc::clone(&notifies);
            wave1.push(thread::spawn(move || {
                let mut buf = [0u8; 512];
                let res = core_t.do_request_with(
                    sector,
                    sector,
                    SyncRequestData::Read(&mut buf),
                    IoWaitMode::PollOnly,
                    || DmaPoolMode::IommuActive,
                    |sz, dir| -> Result<FakeDmaBuf, ()> {
                        allocs_t.fetch_add(1, Ordering::SeqCst);
                        Ok(FakeDmaBuf::new_in_domain(
                            sz,
                            true,
                            0,
                            dir,
                            0x5E,
                            Arc::clone(&scrubs_t),
                            Arc::clone(&drops_t),
                        ))
                    },
                    || {
                        notifies_t.fetch_add(1, Ordering::SeqCst);
                    },
                    |_| Err(BlockError::Offline),
                );
                (sector, res, buf)
            }));
        }

        for handle in wave1 {
            let (sector, res, buf) = handle.join().unwrap();
            assert_eq!(res, Ok(512));
            let expected = (sector as u8).wrapping_mul(3).wrapping_add(1);
            assert!(
                buf.iter().all(|&b| b == expected),
                "sector {} got mismatched payload byte {:#x} (expected {:#x})",
                sector,
                buf[0],
                expected
            );
        }
        let allocs_after_wave1 = allocs.load(Ordering::SeqCst);
        assert_eq!(
            allocs_after_wave1, 6,
            "3 headers + 3 data buffers in wave 1"
        );
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let mut wave2 = Vec::new();
        for sector in [40u64, 50, 60] {
            let core_t = Arc::clone(&core);
            let allocs_t = Arc::clone(&allocs);
            let scrubs_t = Arc::clone(&scrubs);
            let drops_t = Arc::clone(&drops);
            let notifies_t = Arc::clone(&notifies);
            wave2.push(thread::spawn(move || {
                let mut buf = [0u8; 512];
                let res = core_t.do_request_with(
                    sector,
                    sector,
                    SyncRequestData::Read(&mut buf),
                    IoWaitMode::PollOnly,
                    || DmaPoolMode::IommuActive,
                    |sz, dir| -> Result<FakeDmaBuf, ()> {
                        allocs_t.fetch_add(1, Ordering::SeqCst);
                        Ok(FakeDmaBuf::new_in_domain(
                            sz,
                            true,
                            0,
                            dir,
                            0x5E,
                            Arc::clone(&scrubs_t),
                            Arc::clone(&drops_t),
                        ))
                    },
                    || {
                        notifies_t.fetch_add(1, Ordering::SeqCst);
                    },
                    |_| Err(BlockError::Offline),
                );
                (sector, res, buf)
            }));
        }

        for handle in wave2 {
            let (sector, res, buf) = handle.join().unwrap();
            assert_eq!(res, Ok(512));
            let expected = (sector as u8).wrapping_add(0x40);
            assert!(buf.iter().all(|&b| b == expected));
        }
        dev_handle.join().unwrap();

        assert_eq!(
            allocs.load(Ordering::SeqCst),
            allocs_after_wave1,
            "wave 2 must reuse persistent IOMMU DMA pool with ZERO new allocations"
        );
        assert!(scrubs.load(Ordering::SeqCst) >= 12);
    }

    #[test]
    fn block6_virtio_blk_sleepable_wait_uses_msix_and_poll_only_never_sleeps() {
        use crate::request_wait::{install_test_wait_hooks, BlockIoWaitHooks, BlockWaitStep};
        use std::sync::{Condvar, Mutex as StdMutex};
        use std::thread;
        use std::time::{Duration, Instant};

        static MOCK_EPOCH: AtomicU64 = AtomicU64::new(0);
        static MOCK_WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MOCK_WAKE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MOCK_CV: std::sync::LazyLock<(StdMutex<u64>, Condvar)> =
            std::sync::LazyLock::new(|| (StdMutex::new(0), Condvar::new()));

        fn mock_can_sleep() -> bool {
            true
        }
        fn mock_epoch(_ch: u64) -> u64 {
            MOCK_EPOCH.load(Ordering::Acquire)
        }
        fn mock_wait_since(_ch: u64, expected: u64, _timeout_ns: u64) -> BlockWaitStep {
            MOCK_WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
            let (lock, cv) = &*MOCK_CV;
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
        fn mock_wake_all(_ch: u64) {
            MOCK_WAKE_CALLS.fetch_add(1, Ordering::SeqCst);
            let (lock, cv) = &*MOCK_CV;
            let mut guard = lock.lock().unwrap();
            *guard = guard.wrapping_add(1);
            MOCK_EPOCH.store(*guard, Ordering::Release);
            cv.notify_all();
        }

        MOCK_WAIT_CALLS.store(0, Ordering::SeqCst);
        MOCK_WAKE_CALLS.store(0, Ordering::SeqCst);
        let _hook_guard = install_test_wait_hooks(BlockIoWaitHooks {
            can_sleep: mock_can_sleep,
            wake_epoch: mock_epoch,
            wait_since: mock_wait_since,
            wake_all: mock_wake_all,
        });

        let (core, _backing) = build_host_virtio_core(16);
        core.has_msix.store(true, Ordering::Release);
        core.queue.set_interrupts_enabled(false);
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));

        // 1) PollOnly must NEVER sleep or unmask avail interrupts, even when can_sleep() == true.
        let core_poll = Arc::clone(&core);
        let poll_dev = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while unsafe { core_poll.queue.load_avail_idx() } < 1 {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(2));
            let flags = unsafe { core_poll.queue.load_avail_flags() };
            assert_ne!(
                flags & VRING_AVAIL_F_NO_INTERRUPT,
                0,
                "PollOnly must keep VRING_AVAIL_F_NO_INTERRUPT set"
            );
            unsafe {
                let head = read_volatile(core_poll.queue.avail.cast::<u8>().add(4).cast::<u16>());
                let d0 = core_poll.queue.read_desc(head);
                let d1 = core_poll.queue.read_desc(d0.next);
                write_volatile(d1.addr as *mut u8, 0u8);
                write_volatile(
                    core_poll
                        .queue
                        .used
                        .cast::<u8>()
                        .add(4)
                        .cast::<VringUsedElem>(),
                    VringUsedElem {
                        id: u32::from(head),
                        len: 1,
                    },
                );
                mb();
                core_poll.queue.store_used_idx(1);
            }
        });

        let s1 = Arc::clone(&scrubs);
        let d1 = Arc::clone(&drops);
        core.flush_with(
            IoWaitMode::PollOnly,
            || DmaPoolMode::IommuActive,
            move |sz, dir| -> Result<FakeDmaBuf, ()> {
                assert_eq!(dir, DmaDirection::Bidirectional);
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&s1),
                    Arc::clone(&d1),
                ))
            },
            || {},
            |_| Err(BlockError::Offline),
        )
        .expect("PollOnly flush must succeed");
        poll_dev.join().unwrap();
        assert_eq!(
            MOCK_WAIT_CALLS.load(Ordering::SeqCst),
            0,
            "PollOnly must never invoke sleepable wait hooks"
        );

        // 2) SleepIfPreemptible must unmask interrupts while parked, sleep via hook,
        //    wake cleanly on IRQ wake, and re-suppress interrupts afterward.
        let core_sleep = Arc::clone(&core);
        let sleep_dev = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while MOCK_WAIT_CALLS.load(Ordering::SeqCst) == 0 {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for SleepIfPreemptible waiter to park"
                );
                thread::yield_now();
            }
            let flags = unsafe { core_sleep.queue.load_avail_flags() };
            assert_eq!(
                flags & VRING_AVAIL_F_NO_INTERRUPT,
                0,
                "SleepIfPreemptible must unmask MSI-X interrupts while parked"
            );
            // Synchronize-with the submitter's Release store of `avail.idx`
            // before reading the published descriptor chain.
            assert!(unsafe { core_sleep.queue.load_avail_idx() } >= 2);
            unsafe {
                let head = read_volatile(
                    core_sleep
                        .queue
                        .avail
                        .cast::<u8>()
                        .add(4)
                        .cast::<u16>()
                        .add(1),
                );
                let d0 = core_sleep.queue.read_desc(head);
                let d1 = core_sleep.queue.read_desc(d0.next);
                write_volatile(d1.addr as *mut u8, 0u8);
                write_volatile(
                    core_sleep
                        .queue
                        .used
                        .cast::<u8>()
                        .add(4)
                        .cast::<VringUsedElem>()
                        .add(1),
                    VringUsedElem {
                        id: u32::from(head),
                        len: 1,
                    },
                );
                mb();
                core_sleep.queue.store_used_idx(2);
            }
            // Simulate MSI-X IRQ + SoftirqVec::Block wake.
            mock_wake_all(VIRTIO_BLK_WAIT_CHANNEL);
        });

        let s2 = Arc::clone(&scrubs);
        let d2 = Arc::clone(&drops);
        core.flush_with(
            IoWaitMode::SleepIfPreemptible,
            || DmaPoolMode::IommuActive,
            move |sz, dir| -> Result<FakeDmaBuf, ()> {
                assert_eq!(dir, DmaDirection::Bidirectional);
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&s2),
                    Arc::clone(&d2),
                ))
            },
            || {},
            |_| Err(BlockError::Offline),
        )
        .expect("SleepIfPreemptible flush must succeed");
        sleep_dev.join().unwrap();
        assert!(MOCK_WAIT_CALLS.load(Ordering::SeqCst) >= 1);
        let flags_after = unsafe { core.queue.load_avail_flags() };
        assert_ne!(
            flags_after & VRING_AVAIL_F_NO_INTERRUPT,
            0,
            "interrupts must be re-suppressed once no sleepable waiters remain"
        );
    }

    #[test]
    fn virtio_slot_sleep_budget_expires_with_a_frozen_clock() {
        let (core, _backing) = build_host_virtio_core(16);
        core.slot_states[0].store(SLOT_IN_FLIGHT, Ordering::Release);
        crate::request_wait::check_frozen_sleep_budget(16, || {
            let mut wait = RequestWait::with_deadline(16 * IO_SLEEP_QUANTUM_NS, 10_000);
            assert!(core
                .wait_for_slot(
                    0,
                    1,
                    IoWaitMode::SleepIfPreemptible,
                    DmaPoolMode::IommuActive,
                    &mut wait
                )
                .is_none());
            assert!(wait.expired());
        });
    }

    #[test]
    fn audit_432_virtio_blk_submission_backpressure_waits_and_times_out_busy() {
        use crate::request_wait::{
            install_test_thread_clock, install_test_wait_hooks, BlockIoWaitHooks, BlockWaitStep,
        };
        use std::thread;
        use std::time::{Duration, Instant};

        // Part 1: Queue size 16 holds at most `16 / 3 = 5` simultaneous 3-desc I/O
        // chains (15 descriptors, leaving 1 < 3). Submitting 6 concurrent reads
        // forces the 6th through submission backpressure until 1 completes.
        let (core, _backing) = build_host_virtio_core(16);
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));

        let core_dev = Arc::clone(&core);
        let dev_thread = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            // Wait until all 5 slots are saturated (`avail.idx == 5`).
            while unsafe { core_dev.queue.load_avail_idx() } < 5 {
                assert!(
                    Instant::now() < deadline,
                    "timed out saturating 5 virtio-blk request chains"
                );
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(2));
            assert_eq!(unsafe { core_dev.queue.load_avail_idx() }, 5);
            assert!(
                core_dev.queue.available_descs() < 3,
                "5 x 3-desc chains must leave < 3 descriptors available"
            );

            // Complete ONLY chain 0 so the 6th request exits backpressure.
            let complete_avail = |avail_pos: usize, used_pos: usize| unsafe {
                let head = read_volatile(
                    core_dev
                        .queue
                        .avail
                        .cast::<u8>()
                        .add(4)
                        .cast::<u16>()
                        .add(avail_pos % core_dev.queue.size as usize),
                );
                let d0 = core_dev.queue.read_desc(head);
                let d1 = core_dev.queue.read_desc(d0.next);
                let d2 = core_dev.queue.read_desc(d1.next);
                let hdr = read_volatile(d0.addr as *const VirtioBlkReqHeader);
                let fill = (hdr.sector as u8).wrapping_add(0x20);
                core::ptr::write_bytes(d1.addr as *mut u8, fill, d1.len as usize);
                write_volatile(d2.addr as *mut u8, 0u8);
                let used = core_dev.queue.used;
                write_volatile(
                    used.cast::<u8>()
                        .add(4)
                        .cast::<VringUsedElem>()
                        .add(used_pos % core_dev.queue.size as usize),
                    VringUsedElem {
                        id: u32::from(head),
                        len: d1.len + 1,
                    },
                );
                mb();
                core_dev.queue.store_used_idx((used_pos + 1) as u16);
            };
            complete_avail(0, 0);

            // 6th request must now claim the freed chain and post `avail.idx == 6`.
            while unsafe { core_dev.queue.load_avail_idx() } < 6 {
                assert!(
                    Instant::now() < deadline,
                    "6th request did not submit after slot freed"
                );
                thread::yield_now();
            }
            for i in 1..6usize {
                complete_avail(i, i);
            }
        });

        let mut handles = Vec::new();
        for sector in 1..=6u64 {
            let c = Arc::clone(&core);
            let s = Arc::clone(&scrubs);
            let d = Arc::clone(&drops);
            handles.push(thread::spawn(move || {
                let mut buf = [0u8; 512];
                let res = c.do_request_with(
                    sector,
                    sector,
                    SyncRequestData::Read(&mut buf),
                    IoWaitMode::PollOnly,
                    || DmaPoolMode::IommuActive,
                    |sz, dir| -> Result<FakeDmaBuf, ()> {
                        Ok(FakeDmaBuf::new_in_domain(
                            sz,
                            true,
                            0,
                            dir,
                            0,
                            Arc::clone(&s),
                            Arc::clone(&d),
                        ))
                    },
                    || {},
                    |_| Err(BlockError::Offline),
                );
                (sector, res, buf)
            }));
        }
        for h in handles {
            let (sector, res, buf) = h.join().unwrap();
            assert_eq!(res, Ok(512));
            let expected = (sector as u8).wrapping_add(0x20);
            assert!(buf.iter().all(|&b| b == expected));
        }
        dev_thread.join().unwrap();

        // Part 2: Permanently saturated descriptors return `Err(BlockError::Busy)`
        // on submit timeout without triggering a device reset (both PollOnly and
        // SleepIfPreemptible).
        let (full_core, _full_backing) = build_host_virtio_core(16);
        while full_core.queue.available_descs() >= 3 {
            assert!(full_core.queue.alloc_desc().is_some());
        }
        let reset_calls = Arc::new(AtomicUsize::new(0));
        let scrubs2 = Arc::new(AtomicUsize::new(0));
        let drops2 = Arc::new(AtomicUsize::new(0));

        static VIRTIO_BUSY_CLOCK: AtomicU64 = AtomicU64::new(0);
        fn virtio_busy_clock() -> u64 {
            VIRTIO_BUSY_CLOCK.fetch_add(
                crate::request_wait::REQUEST_WAIT_TIMEOUT_NS + 1,
                Ordering::SeqCst,
            )
        }
        VIRTIO_BUSY_CLOCK.store(1_000, Ordering::SeqCst);
        let _clk = install_test_thread_clock(virtio_busy_clock);

        let mut dst = [0u8; 512];
        let rc_poll = Arc::clone(&reset_calls);
        let res_poll = full_core.do_request_with(
            0,
            0,
            SyncRequestData::Read(&mut dst),
            IoWaitMode::PollOnly,
            || DmaPoolMode::IommuActive,
            |sz, dir| -> Result<FakeDmaBuf, ()> {
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&scrubs2),
                    Arc::clone(&drops2),
                ))
            },
            || {},
            |_| {
                rc_poll.fetch_add(1, Ordering::SeqCst);
                Err(BlockError::Offline)
            },
        );
        assert_eq!(res_poll, Err(BlockError::Busy));
        assert_eq!(
            reset_calls.load(Ordering::SeqCst),
            0,
            "submit backpressure timeout must not trigger device reset"
        );

        static VIRTIO_BUSY_SLEEPS: AtomicUsize = AtomicUsize::new(0);
        fn vb_can_sleep() -> bool {
            true
        }
        fn vb_epoch(_ch: u64) -> u64 {
            0
        }
        fn vb_wait_since(_ch: u64, _expected: u64, _timeout_ns: u64) -> BlockWaitStep {
            VIRTIO_BUSY_SLEEPS.fetch_add(1, Ordering::SeqCst);
            BlockWaitStep::TimedOut
        }
        fn vb_wake_all(_ch: u64) {}

        VIRTIO_BUSY_SLEEPS.store(0, Ordering::SeqCst);
        let _hooks = install_test_wait_hooks(BlockIoWaitHooks {
            can_sleep: vb_can_sleep,
            wake_epoch: vb_epoch,
            wait_since: vb_wait_since,
            wake_all: vb_wake_all,
        });
        let rc_sleep = Arc::clone(&reset_calls);
        let res_sleep = full_core.do_request_with(
            0,
            0,
            SyncRequestData::Read(&mut dst),
            IoWaitMode::SleepIfPreemptible,
            || DmaPoolMode::IommuActive,
            |sz, dir| -> Result<FakeDmaBuf, ()> {
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&scrubs2),
                    Arc::clone(&drops2),
                ))
            },
            || {},
            |_| {
                rc_sleep.fetch_add(1, Ordering::SeqCst);
                Err(BlockError::Offline)
            },
        );
        assert_eq!(res_sleep, Err(BlockError::Busy));
        assert!(VIRTIO_BUSY_SLEEPS.load(Ordering::SeqCst) >= 1);
        assert_eq!(reset_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn audit_432_virtio_blk_timeout_drains_full_used_ring_and_quarantines_hang() {
        use crate::request_wait::{
            install_test_thread_clock, install_test_wait_hooks, BlockIoWaitHooks, BlockWaitStep,
        };

        // Part 1: Late completion sitting behind 4 other used-ring entries
        // (5th entry > 4-entry batch size) is recovered by the full post-timeout
        // drain WITHOUT falsely resetting the device.
        let (core, _backing) = build_host_virtio_core(32);
        let scrubs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let reset_calls = Arc::new(AtomicUsize::new(0));

        // Seed 4 synthetic in-flight flush slots (slots 0..4) occupying 2 descs each.
        let mut synthetic_heads = [0u16; 4];
        {
            let mut buffers = core.req_buffers.lock();
            for (slot_idx, head_out) in synthetic_heads.iter_mut().enumerate() {
                let d0 = core.queue.alloc_desc().expect("d0");
                let d1 = core.queue.alloc_desc().expect("d1");
                *head_out = d0;
                let hdr_dma =
                    FakeDmaBuf::new(4096, true, 0, Arc::clone(&scrubs), Arc::clone(&drops));
                let gen = core.next_req_gen.fetch_add(1, Ordering::SeqCst) + 1;
                buffers[slot_idx].in_use = true;
                buffers[slot_idx].generation = gen;
                buffers[slot_idx].completion = None;
                buffers[slot_idx].pending = Some(RequestMeta {
                    head: d0,
                    desc_chain: [d0, d1, 0],
                    desc_count: 2,
                    header_status_dma: hdr_dma,
                    header_size: core::mem::size_of::<VirtioBlkReqHeader>(),
                    kind: RequestKind::Flush,
                    abandoned: false,
                });
                core.slot_states[slot_idx].store(SLOT_IN_FLIGHT, Ordering::Release);
            }
        }

        static LATE_CLOCK_NS: AtomicU64 = AtomicU64::new(0);
        static LATE_POSTED: AtomicBool = AtomicBool::new(false);
        static LATE_CORE_PTR: AtomicUsize = AtomicUsize::new(0);
        static LATE_SYNTH_HEADS: [AtomicU16; 4] = [
            AtomicU16::new(0),
            AtomicU16::new(0),
            AtomicU16::new(0),
            AtomicU16::new(0),
        ];

        for (i, &h) in synthetic_heads.iter().enumerate() {
            LATE_SYNTH_HEADS[i].store(h, Ordering::SeqCst);
        }
        LATE_CLOCK_NS.store(1_000, Ordering::SeqCst);
        LATE_POSTED.store(false, Ordering::SeqCst);
        LATE_CORE_PTR.store(Arc::as_ptr(&core) as usize, Ordering::SeqCst);

        fn late_clock() -> u64 {
            LATE_CLOCK_NS.load(Ordering::SeqCst)
        }
        fn late_can_sleep() -> bool {
            true
        }
        fn late_epoch(_ch: u64) -> u64 {
            0
        }
        fn late_wait_since(_ch: u64, _expected: u64, _timeout_ns: u64) -> BlockWaitStep {
            if !LATE_POSTED.swap(true, Ordering::SeqCst) {
                // SAFETY: `core` stays alive on this thread's stack across `do_request_with`.
                let core_ref = unsafe {
                    &*(LATE_CORE_PTR.load(Ordering::SeqCst) as *const VirtioBlkCore<FakeDmaBuf>)
                };
                unsafe {
                    let used = core_ref.queue.used;
                    // Post 4 synthetic completions first (indices 0..4), then our
                    // target Read completion LAST at index 4 (5th entry > batch size 4).
                    for i in 0..4usize {
                        write_volatile(
                            used.cast::<u8>().add(4).cast::<VringUsedElem>().add(i),
                            VringUsedElem {
                                id: u32::from(LATE_SYNTH_HEADS[i].load(Ordering::SeqCst)),
                                len: 1,
                            },
                        );
                    }
                    let target_head =
                        read_volatile(core_ref.queue.avail.cast::<u8>().add(4).cast::<u16>());
                    let d0 = core_ref.queue.read_desc(target_head);
                    let d1 = core_ref.queue.read_desc(d0.next);
                    let d2 = core_ref.queue.read_desc(d1.next);
                    core::ptr::write_bytes(d1.addr as *mut u8, 0x7A, d1.len as usize);
                    write_volatile(d2.addr as *mut u8, 0u8);
                    write_volatile(
                        used.cast::<u8>().add(4).cast::<VringUsedElem>().add(4),
                        VringUsedElem {
                            id: u32::from(target_head),
                            len: d1.len + 1,
                        },
                    );
                    mb();
                    core_ref.queue.store_used_idx(5);
                }
                // Expire the request wait deadline immediately so `wait_for_slot`
                // returns `None` and forces the post-timeout full-ring drain!
                LATE_CLOCK_NS.store(
                    1_000 + crate::request_wait::REQUEST_WAIT_TIMEOUT_NS + 1_000,
                    Ordering::SeqCst,
                );
            }
            BlockWaitStep::TimedOut
        }
        fn late_wake_all(_ch: u64) {}

        let _clk = install_test_thread_clock(late_clock);
        let _hooks = install_test_wait_hooks(BlockIoWaitHooks {
            can_sleep: late_can_sleep,
            wake_epoch: late_epoch,
            wait_since: late_wait_since,
            wake_all: late_wake_all,
        });

        let mut out = [0u8; 512];
        let rc_late = Arc::clone(&reset_calls);
        let late_res = core.do_request_with(
            7,
            7,
            SyncRequestData::Read(&mut out),
            IoWaitMode::SleepIfPreemptible,
            || DmaPoolMode::IommuActive,
            |sz, dir| -> Result<FakeDmaBuf, ()> {
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&scrubs),
                    Arc::clone(&drops),
                ))
            },
            || {},
            |_| {
                rc_late.fetch_add(1, Ordering::SeqCst);
                Err(BlockError::Offline)
            },
        );
        drop(_hooks);
        LATE_CORE_PTR.store(0, Ordering::SeqCst);

        assert_eq!(
            late_res,
            Ok(512),
            "post-timeout full-ring drain must recover 5th used-ring completion"
        );
        assert!(out.iter().all(|&b| b == 0x7A));
        assert_eq!(
            reset_calls.load(Ordering::SeqCst),
            0,
            "recovered late completion must not trigger device reset"
        );

        // Part 2: Genuine hang (no completion ever posted) triggers reset &
        // quarantine, leaking/protecting in-flight DMA buffers (`drops == 0`).
        let (hang_core, _hang_backing) = build_host_virtio_core(16);
        let hang_scrubs = Arc::new(AtomicUsize::new(0));
        let hang_drops = Arc::new(AtomicUsize::new(0));
        let hang_resets = Arc::new(AtomicUsize::new(0));
        let leaked_before = timeout_leaked_count();

        static HANG_CLOCK_NS: AtomicU64 = AtomicU64::new(0);
        fn hang_clock() -> u64 {
            // First read (submit_wait) + second read (wait start) stay < timeout;
            // subsequent reads jump past REQUEST_WAIT_TIMEOUT_NS.
            HANG_CLOCK_NS.fetch_add(
                crate::request_wait::REQUEST_WAIT_TIMEOUT_NS / 2 + 1,
                Ordering::SeqCst,
            )
        }
        HANG_CLOCK_NS.store(0, Ordering::SeqCst);
        let _hang_clk = install_test_thread_clock(hang_clock);

        let mut hang_out = [0u8; 512];
        let hr = Arc::clone(&hang_resets);
        let hc = Arc::clone(&hang_core);
        let hang_res = hang_core.do_request_with(
            9,
            9,
            SyncRequestData::Read(&mut hang_out),
            IoWaitMode::PollOnly,
            || DmaPoolMode::IommuActive,
            |sz, dir| -> Result<FakeDmaBuf, ()> {
                Ok(FakeDmaBuf::new_in_domain(
                    sz,
                    true,
                    0,
                    dir,
                    0,
                    Arc::clone(&hang_scrubs),
                    Arc::clone(&hang_drops),
                ))
            },
            || {},
            |lock| {
                hr.fetch_add(1, Ordering::SeqCst);
                hc.quarantine_on_unacked_reset_locked(lock, None);
                Err(BlockError::Offline)
            },
        );
        assert_eq!(hang_res, Err(BlockError::Offline));
        assert_eq!(hang_resets.load(Ordering::SeqCst), 1);
        assert!(hang_core.dma_quarantined.load(Ordering::Acquire));
        assert!(hang_core.device_failed.load(Ordering::Acquire));
        assert!(timeout_leaked_count() > leaked_before);
        assert_eq!(
            hang_drops.load(Ordering::SeqCst),
            0,
            "quarantined hang DMA buffers must never be freed back to allocator"
        );
    }

    #[test]
    fn audit_432_virtio_blk_sleep_waiter_guard_serializes_avail_flags() {
        use std::sync::Barrier;
        use std::thread;

        let (core, _backing) = build_host_virtio_core(16);
        core.has_msix.store(true, Ordering::Release);
        core.queue.set_interrupts_enabled(false);

        let is_no_irq = |c: &VirtioBlkCore<FakeDmaBuf>| unsafe {
            (c.queue.load_avail_flags() & VRING_AVAIL_F_NO_INTERRUPT) != 0
        };

        // 1) Nested single-thread transitions: unmask on 0->1, keep unmasked on 1->2->1,
        //    re-mask strictly on 1->0.
        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 0);
        assert!(is_no_irq(&core));

        let g1 = SleepWaiterGuard::enter(&core);
        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 1);
        assert!(!is_no_irq(&core));

        let g2 = SleepWaiterGuard::enter(&core);
        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 2);
        assert!(!is_no_irq(&core));

        drop(g1);
        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 1);
        assert!(
            !is_no_irq(&core),
            "dropping one of two guards must keep interrupts unmasked"
        );

        drop(g2);
        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 0);
        assert!(
            is_no_irq(&core),
            "dropping final guard must re-suppress interrupts"
        );

        // 2) Concurrent serialization stress across 8 worker threads + 1 observer:
        //    under `core.lock`, `NO_INTERRUPT` MUST ALWAYS equal `sleeping_waiters == 0`.
        const WORKERS: usize = 8;
        const ITERS: usize = 400;
        let start = Arc::new(Barrier::new(WORKERS + 1));
        let done = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            let c = Arc::clone(&core);
            let b = Arc::clone(&start);
            handles.push(thread::spawn(move || {
                b.wait();
                for _ in 0..ITERS {
                    let guard = SleepWaiterGuard::enter(&c);
                    {
                        let _lock = c.lock.lock();
                        let sw = c.sleeping_waiters.load(Ordering::Acquire);
                        let no_irq = unsafe {
                            (c.queue.load_avail_flags() & VRING_AVAIL_F_NO_INTERRUPT) != 0
                        };
                        assert!(sw >= 1);
                        assert!(
                            !no_irq,
                            "avail.flags must never be masked while a SleepWaiterGuard is active"
                        );
                    }
                    thread::yield_now();
                    drop(guard);
                }
            }));
        }

        let obs_core = Arc::clone(&core);
        let obs_done = Arc::clone(&done);
        let obs_start = Arc::clone(&start);
        let observer = thread::spawn(move || {
            obs_start.wait();
            let mut checks = 0usize;
            while !obs_done.load(Ordering::Acquire) {
                {
                    let _lock = obs_core.lock.lock();
                    let sw = obs_core.sleeping_waiters.load(Ordering::Acquire);
                    let no_irq = unsafe {
                        (obs_core.queue.load_avail_flags() & VRING_AVAIL_F_NO_INTERRUPT) != 0
                    };
                    assert_eq!(
                        no_irq,
                        sw == 0,
                        "under core.lock, VRING_AVAIL_F_NO_INTERRUPT ({no_irq}) must match sleeping_waiters==0 (sw={sw})"
                    );
                }
                checks += 1;
                thread::yield_now();
            }
            checks
        });

        for h in handles {
            h.join().unwrap();
        }
        done.store(true, Ordering::Release);
        let checks = observer.join().unwrap();
        assert!(checks >= 1);

        assert_eq!(core.sleeping_waiters.load(Ordering::Acquire), 0);
        assert!(
            is_no_irq(&core),
            "after all concurrent SleepWaiterGuards drop, interrupts must be cleanly re-masked"
        );
    }
}
