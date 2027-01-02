//! VirtIO Transport Abstraction Layer
//!
//! This module provides a unified transport interface for VirtIO devices,
//! supporting both virtio-mmio and virtio-pci modern transports.
//!
//! # Transport Variants
//! - **MMIO**: Used for embedded systems and some VM configurations
//! - **PCI Modern**: Standard transport for x86 VMs (QEMU, etc.)
//!
//! # References
//! - VirtIO 1.2 Spec Section 4.1 (PCI Transport)
//! - VirtIO 1.2 Spec Section 4.2 (MMIO Transport)

use core::mem::MaybeUninit;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::{mmio, VIRTIO_MAGIC, VIRTIO_VERSION_MODERN};

// ============================================================================
// Transport Abstraction
// ============================================================================

/// Transport abstraction for VirtIO devices.
///
/// This enum wraps the different transport implementations and provides
/// a unified interface for device drivers.
#[derive(Clone, Copy)]
pub enum VirtioTransport {
    /// virtio-mmio transport
    Mmio(MmioTransport),
    /// virtio-pci modern transport
    Pci(VirtioPciTransport),
}

// SAFETY: VirtioTransport contains pointers to MMIO regions which are
// accessed through volatile operations. The regions are identity-mapped
// in kernel space and remain valid for the lifetime of the device.
unsafe impl Send for VirtioTransport {}
unsafe impl Sync for VirtioTransport {}

impl VirtioTransport {
    /// Returns the transport type name for logging.
    pub fn kind(&self) -> &'static str {
        match self {
            VirtioTransport::Mmio(_) => "mmio",
            VirtioTransport::Pci(_) => "pci",
        }
    }

    /// Read the device ID from the transport.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn device_id(&self) -> u32 {
        match self {
            VirtioTransport::Mmio(t) => t.read_reg(mmio::DEVICE_ID),
            VirtioTransport::Pci(t) => t.virtio_device_type,
        }
    }

    /// Read the VirtIO version.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn version(&self) -> u32 {
        match self {
            VirtioTransport::Mmio(t) => t.version,
            VirtioTransport::Pci(_) => VIRTIO_VERSION_MODERN,
        }
    }

    /// Reset the device.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn reset(&self) {
        match self {
            VirtioTransport::Mmio(t) => t.write_reg(mmio::STATUS, 0),
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).device_status), 0);
            }
        }
    }

    /// write status 0 and poll until the device acknowledges reset
    /// (status reads back as 0), with a bounded spin. Returns false if the
    /// device never quiesced — callers must not free DMA pages for reuse.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn reset_and_await_ack(&self, max_spins: u32) -> bool {
        self.reset();
        for _ in 0..max_spins {
            if self.status() == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        self.status() == 0
    }

    /// Read the device status.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn status(&self) -> u32 {
        match self {
            VirtioTransport::Mmio(t) => t.read_reg(mmio::STATUS),
            VirtioTransport::Pci(t) => {
                read_volatile(addr_of!((*t.common_cfg).device_status)) as u32
            }
        }
    }

    /// Set the device status.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn set_status(&self, status: u32) {
        match self {
            VirtioTransport::Mmio(t) => t.write_reg(mmio::STATUS, status),
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).device_status), status as u8);
            }
        }
    }

    /// Read device features (64-bit).
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn device_features(&self) -> u64 {
        match self {
            VirtioTransport::Mmio(t) => {
                t.write_reg(mmio::DEVICE_FEATURES_SEL, 0);
                let low = t.read_reg(mmio::DEVICE_FEATURES);
                t.write_reg(mmio::DEVICE_FEATURES_SEL, 1);
                let high = t.read_reg(mmio::DEVICE_FEATURES);
                ((high as u64) << 32) | (low as u64)
            }
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).device_feature_select), 0);
                let low = read_volatile(addr_of!((*t.common_cfg).device_feature));
                write_volatile(addr_of_mut!((*t.common_cfg).device_feature_select), 1);
                let high = read_volatile(addr_of!((*t.common_cfg).device_feature));
                ((high as u64) << 32) | (low as u64)
            }
        }
    }

    /// Write driver features (64-bit).
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn write_driver_features(&self, features: u64) {
        match self {
            VirtioTransport::Mmio(t) => {
                t.write_reg(mmio::DRIVER_FEATURES_SEL, 0);
                t.write_reg(mmio::DRIVER_FEATURES, features as u32);
                t.write_reg(mmio::DRIVER_FEATURES_SEL, 1);
                t.write_reg(mmio::DRIVER_FEATURES, (features >> 32) as u32);
            }
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).driver_feature_select), 0);
                write_volatile(
                    addr_of_mut!((*t.common_cfg).driver_feature),
                    features as u32,
                );
                write_volatile(addr_of_mut!((*t.common_cfg).driver_feature_select), 1);
                write_volatile(
                    addr_of_mut!((*t.common_cfg).driver_feature),
                    (features >> 32) as u32,
                );
            }
        }
    }

    /// Get maximum queue size for a queue.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn queue_max(&self, queue: u16) -> u16 {
        match self {
            VirtioTransport::Mmio(t) => {
                t.write_reg(mmio::QUEUE_SEL, queue as u32);
                t.read_reg(mmio::QUEUE_NUM_MAX) as u16
            }
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).queue_select), queue);
                read_volatile(addr_of!((*t.common_cfg).queue_size))
            }
        }
    }

    /// Assign an MSI-X table entry (`vector`) to config changes and a single
    /// queue (`queue`) on VirtIO Modern PCI transport (VirtIO 1.2 §4.1.4.3).
    ///
    /// Must be called AFTER PCI MSI-X is enabled in config space and BEFORE
    /// `VIRTIO_STATUS_DRIVER_OK`. Returns `true` when the device accepts the
    /// queue vector (`readback == vector && vector != 0xFFFF`).
    ///
    /// # Safety
    /// Caller must ensure the transport's common configuration MMIO is mapped.
    pub unsafe fn configure_pci_msix_queue_vector(&self, queue: u16, vector: u16) -> bool {
        const VIRTIO_MSI_NO_VECTOR: u16 = 0xFFFF;
        if vector == VIRTIO_MSI_NO_VECTOR {
            return false;
        }
        match self {
            VirtioTransport::Mmio(_) => false,
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).msix_config), vector);
                let _ = read_volatile(addr_of!((*t.common_cfg).msix_config));
                write_volatile(addr_of_mut!((*t.common_cfg).queue_select), queue);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_msix_vector), vector);
                read_volatile(addr_of!((*t.common_cfg).queue_msix_vector)) == vector
            }
        }
    }

    /// Get queue notify offset for PCI transport.
    ///
    /// For MMIO, this returns the queue index itself.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn queue_notify_off(&self, queue: u16) -> u16 {
        match self {
            VirtioTransport::Mmio(_) => queue,
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).queue_select), queue);
                read_volatile(addr_of!((*t.common_cfg).queue_notify_off))
            }
        }
    }

    /// Setup a virtqueue with descriptor, available, and used ring addresses.
    ///
    /// # Safety
    /// Caller must ensure:
    /// - The transport is properly initialized
    /// - The physical addresses are valid DMA-able memory
    pub unsafe fn setup_queue(
        &self,
        queue: u16,
        size: u16,
        desc_phys: u64,
        avail_phys: u64,
        used_phys: u64,
    ) {
        match self {
            VirtioTransport::Mmio(t) => {
                t.write_reg(mmio::QUEUE_SEL, queue as u32);
                t.write_reg(mmio::QUEUE_NUM, size as u32);
                t.write_reg(mmio::QUEUE_DESC_LOW, desc_phys as u32);
                t.write_reg(mmio::QUEUE_DESC_HIGH, (desc_phys >> 32) as u32);
                t.write_reg(mmio::QUEUE_AVAIL_LOW, avail_phys as u32);
                t.write_reg(mmio::QUEUE_AVAIL_HIGH, (avail_phys >> 32) as u32);
                t.write_reg(mmio::QUEUE_USED_LOW, used_phys as u32);
                t.write_reg(mmio::QUEUE_USED_HIGH, (used_phys >> 32) as u32);
                fence(Ordering::SeqCst);
            }
            VirtioTransport::Pci(t) => {
                write_volatile(addr_of_mut!((*t.common_cfg).queue_select), queue);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_size), size);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_desc), desc_phys);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_avail), avail_phys);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_used), used_phys);
                // Memory barrier to ensure all writes complete
                fence(Ordering::SeqCst);
            }
        }
    }

    /// Publish a configured queue or prepare it for a full device reset.
    ///
    /// # Safety
    /// The caller owns queue configuration. After passing `false` it must
    /// reset the device and await acknowledgement before reclaiming any DMA
    /// memory. PCI queues are disabled by that reset.
    pub unsafe fn queue_ready(&self, queue: u16, ready: bool) {
        // Ensure prior ring setup and descriptor writes are globally visible
        // before publishing QUEUE_READY / queue_enable to the device.
        fence(Ordering::SeqCst);
        match self {
            VirtioTransport::Mmio(t) => {
                t.write_reg(mmio::QUEUE_SEL, queue as u32);
                t.write_reg(mmio::QUEUE_READY, u32::from(ready));
                if !ready {
                    // VirtIO 1.2 §4.2.2 requires readback after stopping a queue.
                    let _ = t.read_reg(mmio::QUEUE_READY);
                }
            }
            VirtioTransport::Pci(t) if ready => {
                write_volatile(addr_of_mut!((*t.common_cfg).queue_select), queue);
                write_volatile(addr_of_mut!((*t.common_cfg).queue_enable), 1);
            }
            // VirtIO 1.2 §4.1.4.3.2 forbids writing 0 to queue_enable.
            // We do not negotiate RING_RESET. Only device reset stops PCI queues.
            VirtioTransport::Pci(_) => {}
        }
        fence(Ordering::SeqCst);
    }

    /// Notify the device that descriptors are available.
    ///
    /// # Arguments
    /// * `queue` - Queue index
    /// * `notify_off` - Notify offset (from queue_notify_off())
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized.
    pub unsafe fn notify(&self, queue: u16, notify_off: u16) {
        match self {
            VirtioTransport::Mmio(t) => {
                // Ensure available-ring and descriptor writes are visible to
                // DMA before kicking the MMIO doorbell.
                fence(Ordering::SeqCst);
                t.write_reg(mmio::QUEUE_NOTIFY, queue as u32);
            }
            VirtioTransport::Pci(t) => {
                // Check for overflow and bounds before MMIO write
                // A malicious device could set notify_off_multiplier to cause overflow
                // or point outside the mapped notify region.
                let offset_bytes = match (notify_off as u32).checked_mul(t.notify_off_multiplier) {
                    Some(off) => off,
                    None => {
                        // Overflow in offset calculation - drop the notify silently
                        return;
                    }
                };
                // Zero-length notify regions are invalid
                if t.notify_len == 0 {
                    return;
                }
                // Bounds check: offset + 2 (u16 write) must fit within notify window.
                //
                // `notify_len` is now an extent the capability walk PROVED
                // lies inside a sized BAR aperture, so this check is aperture-
                // relative. Previously it was relative to the device's own
                // unvalidated claim — a device could declare a 1 GiB notify length
                // and pass this check while writing far outside anything it owns.
                if offset_bytes > t.notify_len.saturating_sub(2) {
                    return;
                }
                // The write is a `*mut u16`; an odd offset would be an
                // unaligned MMIO access. `notify_off_multiplier` is device-supplied
                // and need not be even.
                let Some(notify_addr) = (t.notify_base as usize).checked_add(offset_bytes as usize)
                else {
                    return;
                };
                if notify_addr % core::mem::align_of::<u16>() != 0 {
                    return;
                }
                let notify_ptr = notify_addr as *mut u16;
                // Ensure available-ring and descriptor writes are visible to
                // DMA before writing the PCI doorbell register.
                fence(Ordering::SeqCst);
                write_volatile(notify_ptr, queue);
            }
        }
    }

    /// Base pointer for the device-specific configuration region.
    ///
    /// # Safety
    /// Caller must ensure the transport is properly initialized and the pointer
    /// is accessed with appropriate volatile semantics.
    pub unsafe fn device_config_base(&self) -> *mut u8 {
        match self {
            VirtioTransport::Mmio(t) => t.base.add(mmio::CONFIG),
            VirtioTransport::Pci(t) => t.device_cfg,
        }
    }

    /// Byte length of the device-config window, when one is known.
    ///
    /// `None` for MMIO, whose config region is a fixed spec offset rather than a
    /// device-declared window.
    pub fn device_config_len(&self) -> Option<usize> {
        match self {
            // VirtIO-MMIO exposes the device-specific configuration after the
            // fixed 0x100-byte common register block.  The transport is
            // probed from a page-sized MMIO mapping, so bound reads to the
            // remaining page window instead of treating the pointer as
            // unbounded.
            VirtioTransport::Mmio(t) => Some(t.config_len),
            VirtioTransport::Pci(t) => Some(t.device_cfg_len as usize),
        }
    }

    /// Read the transport configuration generation counter (VirtIO 1.2 §2.5.1).
    ///
    /// Preserves the full 32-bit MMIO `ConfigGeneration` register (`0x0FC`) and
    /// widens the 8-bit PCI `common_cfg.config_generation` field so callers
    /// reading multi-field or >32-bit device configuration values never miss a
    /// generation change in the upper MMIO bits.
    ///
    /// # Safety
    /// Caller must ensure the transport is initialized and its registers are mapped.
    pub unsafe fn config_generation(&self) -> u32 {
        match self {
            VirtioTransport::Mmio(t) => {
                read_volatile(t.base.add(mmio::CONFIG_GENERATION) as *const u32)
            }
            VirtioTransport::Pci(t) => {
                u32::from(read_volatile(addr_of!((*t.common_cfg).config_generation)))
            }
        }
    }

    /// Read a 4-byte-aligned 32-bit little-endian word from the device-specific
    /// configuration region using a single aligned volatile 32-bit load
    /// (VirtIO 1.2 §§4.1.3.1 & 4.2.2.2).
    ///
    /// Returns `None` if `offset` is not 4-byte aligned, the resulting pointer
    /// is not 4-byte aligned (e.g. a byte-aligned PCI device-config BAR window),
    /// or the access exceeds the validated device-config window.
    ///
    /// # Safety
    /// Caller must ensure the transport is initialized and the region is mapped.
    pub unsafe fn read_config_u32(&self, offset: usize) -> Option<u32> {
        if offset & 3 != 0 {
            return None;
        }
        let end = offset.checked_add(4)?;
        if let Some(window) = self.device_config_len() {
            if end > window {
                return None;
            }
        }
        let ptr = self.device_config_base().add(offset).cast::<u32>();
        if !ptr.is_aligned() {
            return None;
        }
        Some(u32::from_le(read_volatile(ptr)))
    }

    /// Read raw bytes from the device-specific configuration region.
    ///
    /// Bounded against the validated device-config window. Previously this
    /// walked `offset + i` with no extent recorded anywhere, so a caller (or a
    /// device that declared a short window) could read past the mapped span. Reads
    /// that would leave the window are refused and reported, never truncated
    /// silently into a partially-filled buffer that the caller would interpret as
    /// device state.
    ///
    /// # Safety
    /// Caller must ensure the transport is initialized and the region is mapped.
    pub unsafe fn read_config_bytes(&self, offset: usize, buf: &mut [u8]) -> bool {
        if let Some(window) = self.device_config_len() {
            let Some(end) = offset.checked_add(buf.len()) else {
                return false;
            };
            if end > window {
                return false;
            }
        }
        let base = self.device_config_base();
        for (i, byte) in buf.iter_mut().enumerate() {
            let Some(index) = offset.checked_add(i) else {
                return false;
            };
            *byte = read_volatile(base.add(index));
        }
        true
    }

    /// Read a device-specific configuration struct using volatile byte copy.
    ///
    /// This is a generic method that reads the device config into any `repr(C)` struct.
    ///
    /// Returns `None` when `size_of::<T>()` exceeds the validated
    /// device-config window rather than reading outside it.
    ///
    /// # Safety
    /// The type `T` must be `repr(C)` and match the device's config layout.
    pub unsafe fn read_config_struct<T: Copy>(&self) -> Option<T> {
        let mut out = MaybeUninit::<T>::uninit();
        let raw =
            core::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, core::mem::size_of::<T>());
        if !self.read_config_bytes(0, raw) {
            return None;
        }
        Some(out.assume_init())
    }
}

// ============================================================================
// MMIO Transport
// ============================================================================

/// virtio-mmio transport implementation.
///
/// This transport uses fixed MMIO offsets as defined in the VirtIO spec.
#[derive(Clone, Copy)]
pub struct MmioTransport {
    /// Base virtual address of MMIO region
    pub(crate) base: *mut u8,
    /// Cached version value
    pub(crate) version: u32,
    /// Validated size of the device-specific config window in the mapped
    /// MMIO page (bytes after `mmio::CONFIG`).
    pub(crate) config_len: usize,
}

// SAFETY: MmioTransport contains raw pointer to MMIO region which is
// accessed through volatile operations only.
unsafe impl Send for MmioTransport {}
unsafe impl Sync for MmioTransport {}

impl MmioTransport {
    /// Probe for a virtio-mmio device at the given physical address.
    ///
    /// # Arguments
    /// * `mmio_phys` - Physical address of the MMIO region
    /// * `virt_offset` - Offset to convert physical to virtual address
    ///
    /// # Returns
    /// `Some(MmioTransport)` if a valid VirtIO device is found.
    ///
    /// # Safety
    /// Caller must ensure the MMIO region is properly mapped.
    pub unsafe fn probe(mmio_phys: u64, virt_offset: u64) -> Option<Self> {
        let base = (mmio_phys + virt_offset) as *mut u8;

        // Check magic value
        let magic = read_volatile(base.add(mmio::MAGIC_VALUE) as *const u32);
        if magic != VIRTIO_MAGIC {
            return None;
        }

        // Check version: setup_queue() / queue_ready() drive VirtIO 1.x modern
        // MMIO registers (QUEUE_READY / QUEUE_DESC_LOW..QUEUE_USED_HIGH), so
        // fail closed on legacy v1 devices instead of writing undefined offsets.
        let version = read_volatile(base.add(mmio::VERSION) as *const u32);
        if version != VIRTIO_VERSION_MODERN {
            return None;
        }

        // The MMIO transport is mapped as one page by the platform probe;
        // reserve the portion after the fixed common register block for
        // device-specific config reads.  Callers still receive an extent
        // check in `read_config_bytes` before any volatile access.
        const MMIO_CONFIG_WINDOW: usize = 0x100;
        Some(Self {
            base,
            version,
            config_len: MMIO_CONFIG_WINDOW,
        })
    }

    /// Read a 32-bit register.
    #[inline]
    pub(crate) unsafe fn read_reg(&self, offset: usize) -> u32 {
        read_volatile(self.base.add(offset) as *const u32)
    }

    /// Write a 32-bit register.
    #[inline]
    pub(crate) unsafe fn write_reg(&self, offset: usize, value: u32) {
        write_volatile(self.base.add(offset) as *mut u32, value);
    }
}

// ============================================================================
// PCI Transport
// ============================================================================

/// A VirtIO PCI capability window bound to the exact sized BAR that authorizes
/// its CPU mapping.
///
/// Construction rejects a capability unless both its byte range and the full
/// page-rounded range that the kernel page table must map are contained in the
/// same BAR. This prevents a sub-page capability at a BAR edge from granting
/// access to adjacent RAM or another device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtioPciWindowAccess {
    Common,
    Notify,
    Isr,
    Device,
}

impl VirtioPciWindowAccess {
    const fn required_alignment(self) -> u64 {
        match self {
            Self::Common => core::mem::align_of::<VirtioPciCommonCfg>() as u64,
            Self::Notify => core::mem::align_of::<u16>() as u64,
            Self::Isr | Self::Device => 1,
        }
    }

    const fn min_len(self) -> u32 {
        match self {
            Self::Common => core::mem::size_of::<VirtioPciCommonCfg>() as u32,
            Self::Notify => core::mem::size_of::<u16>() as u32,
            Self::Isr | Self::Device => 1,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct VirtioPciBarWindow {
    phys: u64,
    len: u32,
    bar_base: u64,
    bar_len: u64,
}

impl VirtioPciBarWindow {
    const PAGE_MASK: u64 = 0xFFF;

    pub fn try_new(
        bar_base: u64,
        bar_len: u64,
        offset: u64,
        len: u32,
        access: VirtioPciWindowAccess,
    ) -> Option<Self> {
        if bar_base == 0 || bar_len == 0 || len < access.min_len() {
            return None;
        }
        let access_align = access.required_alignment();
        let bar_end = bar_base.checked_add(bar_len)?;
        let phys = bar_base.checked_add(offset)?;
        let end = phys.checked_add(u64::from(len))?;
        if end > bar_end || phys & (access_align - 1) != 0 {
            return None;
        }

        let page_start = phys & !Self::PAGE_MASK;
        let page_end = end.checked_add(Self::PAGE_MASK)? & !Self::PAGE_MASK;
        if page_start < bar_base || page_end > bar_end || page_start >= page_end {
            return None;
        }

        Some(Self {
            phys,
            len,
            bar_base,
            bar_len,
        })
    }

    pub const fn is_present(self) -> bool {
        self.phys != 0 && self.len != 0 && self.bar_base != 0 && self.bar_len != 0
    }

    pub const fn phys(self) -> u64 {
        self.phys
    }

    pub const fn len(self) -> u32 {
        self.len
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub fn page_cover(self) -> Option<(u64, u64)> {
        if !self.is_present() {
            return None;
        }
        let bar_end = self.bar_base.checked_add(self.bar_len)?;
        let end = self.phys.checked_add(u64::from(self.len))?;
        let page_start = self.phys & !Self::PAGE_MASK;
        let page_end = end.checked_add(Self::PAGE_MASK)? & !Self::PAGE_MASK;
        if page_start < self.bar_base || page_end > bar_end || page_start >= page_end {
            return None;
        }
        Some((page_start, page_end - page_start))
    }
}

/// Parsed PCI capability addresses for virtio-pci modern transport.
///
/// These addresses are obtained by parsing the PCI capability list
/// and extracting the virtio-specific capabilities (vendor ID 0x09).
#[derive(Clone, Copy, Default, Debug)]
pub struct VirtioPciAddrs {
    /// VirtIO device type derived from the modern PCI ID or transitional subsystem ID.
    pub virtio_device_type: u16,
    /// Common configuration window and its BAR authority.
    pub common_cfg: VirtioPciBarWindow,
    /// Notification window and its BAR authority.
    pub notify: VirtioPciBarWindow,
    /// Notify offset multiplier (from notify capability)
    pub notify_off_multiplier: u32,
    /// ISR status-register window and its BAR authority.
    pub isr: VirtioPciBarWindow,
    /// Device-specific configuration window and its BAR authority.
    pub device_cfg: VirtioPciBarWindow,
}

/// virtio-pci common configuration structure (VirtIO 1.1+).
///
/// This structure is defined in VirtIO spec section 4.1.4.3.
#[repr(C)]
pub struct VirtioPciCommonCfg {
    /// Device feature select (0=low, 1=high)
    pub device_feature_select: u32,
    /// Device features (based on select)
    pub device_feature: u32,
    /// Driver feature select (0=low, 1=high)
    pub driver_feature_select: u32,
    /// Driver features (based on select)
    pub driver_feature: u32,
    /// MSI-X config vector
    pub msix_config: u16,
    /// Number of queues
    pub num_queues: u16,
    /// Device status
    pub device_status: u8,
    /// Configuration generation
    pub config_generation: u8,
    /// Queue select
    pub queue_select: u16,
    /// Queue size
    pub queue_size: u16,
    /// Queue MSI-X vector
    pub queue_msix_vector: u16,
    /// Queue enable
    pub queue_enable: u16,
    /// Queue notify offset
    pub queue_notify_off: u16,
    /// Queue descriptor table address
    pub queue_desc: u64,
    /// Queue available ring address
    pub queue_avail: u64,
    /// Queue used ring address
    pub queue_used: u64,
}

/// virtio-pci modern transport implementation.
#[derive(Clone, Copy)]
pub struct VirtioPciTransport {
    /// VirtIO device type (e.g., 2 for block device)
    pub(crate) virtio_device_type: u32,
    /// Pointer to common configuration
    pub(crate) common_cfg: *mut VirtioPciCommonCfg,
    /// Pointer to notification base
    pub(crate) notify_base: *mut u8,
    /// Size of notification structure (bytes) for bounds checking
    pub(crate) notify_len: u32,
    /// Notify offset multiplier
    pub(crate) notify_off_multiplier: u32,
    /// Pointer to ISR status
    #[allow(dead_code)]
    pub(crate) isr: *mut u8,
    /// Pointer to device configuration
    pub(crate) device_cfg: *mut u8,
    /// Validated byte length of the device-config window, so config reads
    /// can be bounded instead of trusting `size_of::<T>()`.
    pub(crate) device_cfg_len: u32,
}

// SAFETY: VirtioPciTransport contains raw pointers to MMIO regions
// which are accessed through volatile operations only.
unsafe impl Send for VirtioPciTransport {}
unsafe impl Sync for VirtioPciTransport {}

impl VirtioPciTransport {
    /// Create a PCI transport from parsed capability addresses.
    ///
    /// # Arguments
    /// * `addrs` - Parsed PCI capability addresses
    /// * `virt_offset` - Offset to convert physical to virtual address
    ///
    /// # Returns
    /// `Some(VirtioPciTransport)` if all required capabilities are present.
    ///
    /// # Safety
    /// Caller must ensure the MMIO regions are properly mapped.
    pub unsafe fn from_addrs(addrs: VirtioPciAddrs, virt_offset: u64) -> Option<Self> {
        // Validate required capabilities
        // Modern notify capability must advertise a usable window
        // Every window must have arrived with a validated extent. A zero
        // length means the capability walk did not prove containment in a sized
        // BAR, so the address must not become a mapped pointer.
        if addrs.virtio_device_type == 0
            || !addrs.common_cfg.is_present()
            || !addrs.notify.is_present()
            || !addrs.device_cfg.is_present()
            || (addrs.common_cfg.len() as usize) < core::mem::size_of::<VirtioPciCommonCfg>()
            || addrs.notify.len() < 2
            || addrs.common_cfg.phys() % (core::mem::align_of::<VirtioPciCommonCfg>() as u64) != 0
            || addrs.notify.phys() % (core::mem::align_of::<u16>() as u64) != 0
        {
            return None;
        }

        let common_addr = addrs.common_cfg.phys().checked_add(virt_offset)?;
        let notify_addr = addrs.notify.phys().checked_add(virt_offset)?;
        if common_addr % (core::mem::align_of::<VirtioPciCommonCfg>() as u64) != 0
            || notify_addr % (core::mem::align_of::<u16>() as u64) != 0
        {
            return None;
        }
        let common_cfg = common_addr as *mut VirtioPciCommonCfg;
        let notify_base = notify_addr as *mut u8;
        let isr = if addrs.isr.is_present() {
            addrs.isr.phys().checked_add(virt_offset)? as *mut u8
        } else {
            core::ptr::null_mut()
        };
        let device_cfg = addrs.device_cfg.phys().checked_add(virt_offset)? as *mut u8;

        Some(Self {
            virtio_device_type: addrs.virtio_device_type as u32,
            common_cfg,
            notify_base,
            notify_len: addrs.notify.len(),
            notify_off_multiplier: addrs.notify_off_multiplier,
            isr,
            device_cfg,
            device_cfg_len: addrs.device_cfg.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{VirtioPciAddrs, VirtioPciBarWindow, VirtioPciTransport, VirtioPciWindowAccess};

    #[test]
    fn pci_bar_window_requires_page_cover_inside_aperture() {
        let valid =
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 0x120, 0x80, VirtioPciWindowAccess::Common)
                .expect("capability and page cover are within BAR");
        assert_eq!(valid.phys(), 0x4120);
        assert_eq!(valid.page_cover(), Some((0x4000, 0x1000)));

        assert!(
            VirtioPciBarWindow::try_new(0x4800, 0x1800, 0, 0x10, VirtioPciWindowAccess::Device,)
                .is_none(),
            "page rounding before a non-aligned BAR must fail closed"
        );
        assert!(
            VirtioPciBarWindow::try_new(
                0x4000,
                0x1800,
                0x1700,
                0x10,
                VirtioPciWindowAccess::Device,
            )
            .is_none(),
            "page rounding beyond the BAR tail must fail closed"
        );
        assert!(
            VirtioPciBarWindow::try_new(
                u64::MAX - 0x1000,
                0x2000,
                0,
                4,
                VirtioPciWindowAccess::Device,
            )
            .is_none(),
            "BAR arithmetic overflow must fail closed"
        );
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 1, 0x80, VirtioPciWindowAccess::Common,)
                .is_none(),
            "misaligned typed MMIO authority must fail closed"
        );
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 1, 0x80, VirtioPciWindowAccess::Notify,)
                .is_none(),
            "misaligned notify authority must fail closed"
        );

        assert!(VirtioPciBarWindow::try_new(
            0x4000,
            0x2000,
            4,
            0x80,
            VirtioPciWindowAccess::Common,
        )
        .is_none());
        assert!(VirtioPciBarWindow::try_new(
            0x4000,
            0x2000,
            8,
            0x80,
            VirtioPciWindowAccess::Common,
        )
        .is_some());
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 2, 2, VirtioPciWindowAccess::Notify,)
                .is_some()
        );
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 1, 1, VirtioPciWindowAccess::Isr,)
                .is_some()
        );
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x2000, 3, 1, VirtioPciWindowAccess::Device,)
                .is_some()
        );
    }

    #[test]
    fn pci_common_registers_round_trip_with_volatile_access() {
        use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};

        let mut regs = core::mem::MaybeUninit::<super::VirtioPciCommonCfg>::zeroed();
        let cfg = regs.as_mut_ptr();
        let transport = super::VirtioTransport::Pci(VirtioPciTransport {
            virtio_device_type: crate::VIRTIO_DEVICE_BLK,
            common_cfg: cfg,
            notify_base: core::ptr::null_mut(),
            notify_len: 0,
            notify_off_multiplier: 0,
            isr: core::ptr::null_mut(),
            device_cfg: core::ptr::null_mut(),
            device_cfg_len: 0,
        });
        // SAFETY: only the common configuration is accessed in this fixture.
        unsafe {
            write_volatile(addr_of_mut!((*cfg).config_generation), 7);
            write_volatile(addr_of_mut!((*cfg).queue_size), 128);
            write_volatile(addr_of_mut!((*cfg).queue_notify_off), 5);
            transport.set_status(crate::VIRTIO_STATUS_DRIVER);
            assert_eq!(transport.status(), crate::VIRTIO_STATUS_DRIVER);
            assert_eq!(transport.config_generation(), 7);
            transport
                .write_driver_features(crate::VIRTIO_F_VERSION_1 | crate::VIRTIO_F_ACCESS_PLATFORM);
            assert_eq!(read_volatile(addr_of!((*cfg).driver_feature_select)), 1);
            assert_eq!(read_volatile(addr_of!((*cfg).driver_feature)), 3);
            assert_eq!(transport.queue_max(2), 128);
            assert_eq!(transport.queue_notify_off(2), 5);
            assert!(transport.configure_pci_msix_queue_vector(2, 9));
            transport.setup_queue(2, 64, 0x1_0000_1000, 0x2000, 0x3000);
            transport.queue_ready(2, true);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_select)), 2);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_size)), 64);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_desc)), 0x1_0000_1000);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_avail)), 0x2000);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_used)), 0x3000);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_enable)), 1);
            // RAM cannot clear queue_enable autonomously. A zero here would
            // mean the driver attempted a prohibited PCI configuration write.
            transport.queue_ready(2, false);
            assert_eq!(read_volatile(addr_of!((*cfg).queue_enable)), 1);
            assert!(transport.reset_and_await_ack(1));
            assert_eq!(transport.status(), 0);
        }
    }

    #[test]
    fn pci_transport_rejects_misaligned_final_virtual_addresses() {
        let common_cfg =
            VirtioPciBarWindow::try_new(0x4000, 0x1000, 0, 0x80, VirtioPciWindowAccess::Common)
                .expect("aligned common capability");
        let notify =
            VirtioPciBarWindow::try_new(0x5000, 0x1000, 0, 2, VirtioPciWindowAccess::Notify)
                .expect("aligned notify capability");
        let device_cfg =
            VirtioPciBarWindow::try_new(0x6000, 0x1000, 0, 8, VirtioPciWindowAccess::Device)
                .expect("byte device capability");
        let addrs = VirtioPciAddrs {
            virtio_device_type: 1,
            common_cfg,
            notify,
            notify_off_multiplier: 2,
            isr: VirtioPciBarWindow::default(),
            device_cfg,
        };

        let backing = [0u64; 1536];
        let virt_offset = (backing.as_ptr() as u64)
            .checked_sub(0x4000)
            .expect("test buffer address exceeds synthetic physical base")
            + 1;
        assert!(unsafe { VirtioPciTransport::from_addrs(addrs, virt_offset) }.is_none());
    }

    #[test]
    fn pci_common_cfg_window_rejects_short_length() {
        let exact = core::mem::size_of::<super::VirtioPciCommonCfg>() as u32;
        assert!(
            VirtioPciBarWindow::try_new(
                0x4000,
                0x1000,
                0,
                exact - 1,
                VirtioPciWindowAccess::Common
            )
            .is_none(),
            "common_cfg shorter than VirtioPciCommonCfg must fail closed"
        );
        assert!(
            VirtioPciBarWindow::try_new(0x4000, 0x1000, 0, exact, VirtioPciWindowAccess::Common)
                .is_some(),
            "exact-size common_cfg must be accepted"
        );
    }

    #[test]
    fn mmio_probe_rejects_legacy_v1_device() {
        let mut regs = [0u32; 128];
        let ptr = regs.as_mut_ptr();
        unsafe {
            core::ptr::write_volatile(ptr, crate::VIRTIO_MAGIC);
            core::ptr::write_volatile(ptr.add(1), crate::VIRTIO_VERSION_LEGACY);
            assert!(super::MmioTransport::probe(ptr as u64, 0).is_none());

            core::ptr::write_volatile(ptr.add(1), crate::VIRTIO_VERSION_MODERN);
            assert!(super::MmioTransport::probe(ptr as u64, 0).is_some());
        }
    }

    #[test]
    fn pci_read_config_u32_rejects_misaligned_device_config_base() {
        let mut backing = [0u64; 1536];
        let base_addr = backing.as_mut_ptr() as u64;
        // Write a known LE u32 at byte offset 0x2000 (physical 0x6000) in `backing`.
        unsafe {
            let aligned_dev = (base_addr + 0x2000) as *mut u32;
            core::ptr::write_volatile(aligned_dev, 0x1122_3344u32.to_le());
        }
        let common_cfg =
            VirtioPciBarWindow::try_new(0x4000, 0x1000, 0, 0x80, VirtioPciWindowAccess::Common)
                .expect("aligned common capability");
        let notify =
            VirtioPciBarWindow::try_new(0x5000, 0x1000, 0, 2, VirtioPciWindowAccess::Notify)
                .expect("aligned notify capability");
        let virt_offset = base_addr
            .checked_sub(0x4000)
            .expect("test buffer address exceeds synthetic physical base");

        // 1. Byte-aligned (misaligned +1) device_cfg window must return `None`
        //    from `read_config_u32(0)` rather than issuing an unaligned volatile load.
        let misaligned_dev =
            VirtioPciBarWindow::try_new(0x6000, 0x1000, 1, 16, VirtioPciWindowAccess::Device)
                .expect("byte-aligned device capability");
        let misaligned_transport = unsafe {
            VirtioPciTransport::from_addrs(
                VirtioPciAddrs {
                    virtio_device_type: 2,
                    common_cfg,
                    notify,
                    notify_off_multiplier: 2,
                    isr: VirtioPciBarWindow::default(),
                    device_cfg: misaligned_dev,
                },
                virt_offset,
            )
        }
        .expect("PCI transport accepts byte-aligned device_cfg window");
        let wrapped_misaligned = super::VirtioTransport::Pci(misaligned_transport);
        assert_eq!(unsafe { wrapped_misaligned.read_config_u32(0) }, None);

        // 2. 4-byte-aligned device_cfg window succeeds at offset 0 and rejects unaligned offset 2.
        let aligned_dev =
            VirtioPciBarWindow::try_new(0x6000, 0x1000, 0, 16, VirtioPciWindowAccess::Device)
                .expect("aligned device capability");
        let aligned_transport = unsafe {
            VirtioPciTransport::from_addrs(
                VirtioPciAddrs {
                    virtio_device_type: 2,
                    common_cfg,
                    notify,
                    notify_off_multiplier: 2,
                    isr: VirtioPciBarWindow::default(),
                    device_cfg: aligned_dev,
                },
                virt_offset,
            )
        }
        .expect("PCI transport with aligned device_cfg");
        let wrapped_aligned = super::VirtioTransport::Pci(aligned_transport);
        assert_eq!(
            unsafe { wrapped_aligned.read_config_u32(0) },
            Some(0x1122_3344)
        );
        assert_eq!(unsafe { wrapped_aligned.read_config_u32(2) }, None);
    }
}
