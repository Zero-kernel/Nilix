//! Hardware PCI DMA & MMIO Runtime Drivers (VirtIO-GPU 2D `controlq`,
//! Intel AC97 Bus Master BDL DMA Playback, and USB xHCI Operational Runtime).
//!
//! Lives in the top-level `kernel` crate so it can combine `mm::map_mmio` /
//! `mm::FrameAllocator` / `mm::phys_to_virt` with `drivers::*` protocol codecs,
//! `iommu` isolation policy checks, and `kernel_core::evdev` without introducing
//! circular crate dependencies.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};
use spin::Mutex;
use x86_64::structures::paging::FrameAllocator as _;
use x86_64::{PhysAddr, VirtAddr};

// Dedicated non-overlapping PDPT[509] high-half MMIO windows between
// `iommu::device_probe` (0x6200_0000) and `FRAMEBUFFER_VIRT_BASE` (0x6400_0000).
const VIRTIO_GPU_MMIO_VIRT_BASE: u64 = 0xFFFF_FFFF_6300_0000;
const VIRTIO_GPU_MMIO_VIRT_SIZE: usize = 0x0010_0000; // 1 MiB
const VIRTIO_FS_MMIO_VIRT_BASE: u64 = 0xFFFF_FFFF_6310_0000;
const VIRTIO_FS_MMIO_STRIDE: u64 = 0x0010_0000; // 1 MiB per VirtIO-FS PCI device (up to 4)
const VIRTIO_FS_MAX_DEVICES: usize = 4;
const VIRTIO_VSOCK_MMIO_VIRT_BASE: u64 = 0xFFFF_FFFF_6360_0000;
const XHCI_MMIO_VIRT_BASE: u64 = 0xFFFF_FFFF_6380_0000;
const XHCI_MMIO_VIRT_SIZE: usize = 0x0080_0000; // 8 MiB

const _: () = assert!(VIRTIO_GPU_MMIO_VIRT_BASE >= mm::KSTACK_REGION_END);
const _: () = assert!(
    VIRTIO_GPU_MMIO_VIRT_BASE + VIRTIO_GPU_MMIO_VIRT_SIZE as u64 <= VIRTIO_FS_MMIO_VIRT_BASE
);
const _: () = assert!(
    VIRTIO_FS_MMIO_VIRT_BASE + (VIRTIO_FS_MAX_DEVICES as u64) * VIRTIO_FS_MMIO_STRIDE
        <= VIRTIO_VSOCK_MMIO_VIRT_BASE
);
const _: () = assert!(VIRTIO_VSOCK_MMIO_VIRT_BASE + 0x0010_0000 <= XHCI_MMIO_VIRT_BASE);
const _: () = assert!(XHCI_MMIO_VIRT_BASE + XHCI_MMIO_VIRT_SIZE as u64 <= 0xFFFF_FFFF_6400_0000);

/// These drivers program guest physical addresses directly. Legacy is also
/// the initial DMA gate state, so require a completed probe in addition to
/// the absence of translation hooks. A failed probe never grants raw DMA.
#[inline]
pub(super) fn raw_pci_dma_permitted(iommu_required: bool) -> bool {
    !iommu_required && iommu::init_done() && mm::dma::is_iommu_legacy()
}

/// Allocate one zeroed 4 KiB DMA-accessible physical frame and return `(phys, virt)`.
fn alloc_zeroed_dma_page() -> Option<(u64, *mut u8)> {
    let mut alloc = mm::FrameAllocator::new();
    let frame = alloc.allocate_frame()?;
    let phys = frame.start_address().as_u64();
    let virt = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
    // SAFETY: `frame` was freshly allocated and mapped in the linear direct map.
    unsafe {
        ptr::write_bytes(virt, 0, 4096);
    }
    Some((phys, virt))
}

/// Allocate one zeroed 4 KiB physical frame strictly below 4 GiB for 32-bit
/// DMA engines such as Intel AC97 (`BDL` and PCM sample buffer descriptors).
fn alloc_zeroed_dma_page_below_4g() -> Option<(u32, *mut u8)> {
    let frame = mm::buddy_allocator::alloc_physical_pages_below(1, 1u64 << 32)?;
    let phys64 = frame.start_address().as_u64();
    let Ok(phys32) = u32::try_from(phys64) else {
        free_dma_page(phys64);
        return None;
    };
    let virt = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
    // SAFETY: `frame` was freshly allocated and mapped in the linear direct map.
    unsafe {
        ptr::write_bytes(virt, 0, 4096);
    }
    Some((phys32, virt))
}

/// Stack-backed RAII rollback guard that frees recorded single-page DMA
/// allocations on drop unless [`disarm`](Self::disarm) is called after
/// initialization succeeds.
struct DmaPageRollbackGuard<F: FnMut(u64), const N: usize> {
    pages: [u64; N],
    len: usize,
    armed: bool,
    free_fn: F,
}

impl<F: FnMut(u64), const N: usize> DmaPageRollbackGuard<F, N> {
    fn new(free_fn: F) -> Self {
        Self {
            pages: [0u64; N],
            len: 0,
            armed: true,
            free_fn,
        }
    }

    fn record(&mut self, phys: u64) {
        debug_assert!(self.len < N);
        if self.len < N {
            self.pages[self.len] = phys;
            self.len += 1;
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<F: FnMut(u64), const N: usize> Drop for DmaPageRollbackGuard<F, N> {
    fn drop(&mut self) {
        if self.armed {
            for i in (0..self.len).rev() {
                (self.free_fn)(self.pages[i]);
            }
        }
    }
}

/// Reclaim a single 4 KiB physical DMA frame once the hardware has stopped accessing it.
fn free_dma_page(phys: u64) {
    if phys != 0 {
        mm::buddy_allocator::free_physical_pages(
            x86_64::structures::paging::PhysFrame::containing_address(PhysAddr::new(phys)),
            1,
        );
    }
}

/// Reclaim `pages` contiguous 4 KiB physical DMA frames once hardware DMA has stopped.
fn free_contiguous_dma_pages(phys: u64, pages: usize) {
    if phys != 0 && pages > 0 {
        mm::buddy_allocator::free_physical_pages(
            x86_64::structures::paging::PhysFrame::containing_address(PhysAddr::new(phys)),
            pages,
        );
    }
}

/// Enable PCI Command register bits (e.g. `0x05` = IO + BusMaster, `0x06` = Mem + BusMaster).
fn pci_enable_command_bits(bus: u8, dev: u8, func: u8, bits: u16) {
    let cur = drivers::bus::pci_config_read32(bus, dev, func, 0x04);
    let new_val = cur | (bits as u32);
    if new_val != cur {
        // SAFETY: PCI config space command register update on a probed device.
        unsafe {
            drivers::bus::pci_config_write32(bus, dev, func, 0x04, new_val);
        }
    }
}

/// Clear PCI Command Bus Master bit (`0x0004`) to quiesce rogue DMA on error or timeout.
fn pci_disable_bus_master(bus: u8, dev: u8, func: u8) {
    let cur = drivers::bus::pci_config_read32(bus, dev, func, 0x04);
    let new_val = cur & !0x0004u32;
    if new_val != cur {
        // SAFETY: PCI config space command register update to halt bus-master DMA.
        unsafe {
            drivers::bus::pci_config_write32(bus, dev, func, 0x04, new_val);
        }
    }
}

/// RAII rollback guard that clears PCI Bus Master if driver initialization aborts early.
struct BusMasterRollbackGuard {
    bus: u8,
    dev: u8,
    func: u8,
    armed: bool,
}

impl BusMasterRollbackGuard {
    fn new(bus: u8, dev: u8, func: u8) -> Self {
        Self {
            bus,
            dev,
            func,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BusMasterRollbackGuard {
    fn drop(&mut self) {
        if self.armed {
            pci_disable_bus_master(self.bus, self.dev, self.func);
        }
    }
}

/// Probe each referenced BAR once, before enabling or accessing the device.
/// A common BAR can host multiple independently bounded capabilities.
struct VirtioBarProbe {
    bdf: block::pcie::PciBdf,
    bars: [Option<block::pcie::PciBarInfo>; 6],
}

impl VirtioBarProbe {
    fn new(bus: u8, dev: u8, func: u8) -> Self {
        Self {
            bdf: block::pcie::PciBdf::new(0, bus, dev, func),
            bars: [None; 6],
        }
    }

    fn window(
        &mut self,
        cap: VirtioCapLoc,
        required: u64,
        alignment: u32,
    ) -> Option<mm::memory::DeviceMmioWindow> {
        if cap.offset % alignment != 0 {
            return None;
        }
        let entry = self.bars.get_mut(usize::from(cap.bar))?;
        let bar = match *entry {
            Some(bar) => bar,
            None => {
                let bar = block::pcie::probe_mmio_bar(self.bdf, cap.bar)?;
                *entry = Some(bar);
                bar
            }
        };
        mm::memory::checked_device_mmio_window(
            bar.phys_base,
            bar.size,
            u64::from(cap.offset),
            u64::from(cap.length),
            required,
            0x4000,
        )
    }
}

// ============================================================================
// 1. VirtIO-GPU 2D `controlq` Hardware DMA Transport
// ============================================================================

const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

const VGPU_QUEUE_SIZE: u16 = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VringDesc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

#[repr(C)]
struct VringAvail {
    flags: u16,
    idx: u16,
    ring: [u16; VGPU_QUEUE_SIZE as usize],
}

#[path = "virtio_inflight.rs"]
mod virtio_inflight;
use virtio_inflight::{CleanupQueue, GpuCommand, GpuResource, InFlight, VringUsed};
const _: () = assert!(VGPU_QUEUE_SIZE as usize == virtio_inflight::RING_SIZE);

struct VirtioGpuHw {
    bdf: (u8, u8, u8),
    common_va: u64,
    notify_va: u64,
    notify_off_mul: u32,
    queue_notify_off: u16,
    ring_va: *mut u8,
    cmd_phys: u64,
    cmd_va: *mut u8,
    avail_idx: u16,
    control: InFlight<1, 2>,
    pending: Option<GpuCommand>,
    pending_fence: u64,
    next_fence_id: u64,
    fb_phys: u64,
    fb_va: *mut u8,
    fb_bytes: usize,
    resource: GpuResource,
    next_resource_id: u32,
    /// Only invalid completion metadata retires the device.
    poisoned: bool,
}

// SAFETY: One owner, taken from the locked slot during presentation.
unsafe impl Send for VirtioGpuHw {}

static VIRTIO_GPU_HW: Mutex<Option<VirtioGpuHw>> = Mutex::new(None);
static GPU_PENDING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Default)]
struct VirtioCapLoc {
    bar: u8,
    offset: u32,
    length: u32,
    extra: u32,
}

struct VirtioPciCaps {
    common: VirtioCapLoc,
    notify: VirtioCapLoc,
    _isr: Option<VirtioCapLoc>,
    device: Option<VirtioCapLoc>,
}

fn scan_virtio_pci_caps(bus: u8, dev: u8, func: u8) -> Option<VirtioPciCaps> {
    let status = (drivers::bus::pci_config_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & 0x0010) == 0 {
        return None;
    }
    let mut cap_ptr = (drivers::bus::pci_config_read32(bus, dev, func, 0x34) & 0xFC) as u8;
    let mut common = None;
    let mut notify = None;
    let mut isr = None;
    let mut device = None;
    let mut guard = 0usize;
    while cap_ptr != 0 && guard < 48 {
        guard += 1;
        let dw0 = drivers::bus::pci_config_read32(bus, dev, func, cap_ptr);
        let cap_id = (dw0 & 0xFF) as u8;
        let next = ((dw0 >> 8) & 0xFC) as u8;
        let cfg_type = ((dw0 >> 24) & 0xFF) as u8;
        if cap_id == 0x09
            && matches!(
                cfg_type,
                VIRTIO_PCI_CAP_COMMON_CFG
                    | VIRTIO_PCI_CAP_NOTIFY_CFG
                    | VIRTIO_PCI_CAP_ISR_CFG
                    | VIRTIO_PCI_CAP_DEVICE_CFG
            )
        {
            // Check the conventional config-space extent before using u8 offsets.
            let cap_len = ((dw0 >> 16) & 0xff) as u16;
            let required = if cfg_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
                20
            } else {
                16
            };
            if cap_ptr < 0x40 || cap_len < required || u16::from(cap_ptr) + cap_len > 256 {
                return None;
            }
            let dw1 = drivers::bus::pci_config_read32(bus, dev, func, cap_ptr + 4);
            let bar = (dw1 & 0xFF) as u8;
            let offset = drivers::bus::pci_config_read32(bus, dev, func, cap_ptr + 8);
            let length = drivers::bus::pci_config_read32(bus, dev, func, cap_ptr + 12);
            let extra = if cfg_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
                drivers::bus::pci_config_read32(bus, dev, func, cap_ptr + 16)
            } else {
                0
            };
            let loc = VirtioCapLoc {
                bar,
                offset,
                length,
                extra,
            };
            match cfg_type {
                VIRTIO_PCI_CAP_COMMON_CFG => common = Some(loc),
                VIRTIO_PCI_CAP_NOTIFY_CFG => notify = Some(loc),
                VIRTIO_PCI_CAP_ISR_CFG => isr = Some(loc),
                VIRTIO_PCI_CAP_DEVICE_CFG => device = Some(loc),
                _ => {}
            }
        }
        cap_ptr = next;
    }
    Some(VirtioPciCaps {
        common: common?,
        notify: notify?,
        _isr: isr,
        device,
    })
}

/// VirtIO PCI 1.1 §4.1.4.3.1: write status = 0 and poll until the device reads
/// back 0 (confirming reset completion) within a bounded spin budget.
unsafe fn virtio_reset_and_wait(common_va: u64) -> bool {
    ptr::write_volatile((common_va + 0x14) as *mut u8, 0u8);
    for _ in 0..100_000 {
        if ptr::read_volatile((common_va + 0x14) as *const u8) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

impl VirtioGpuHw {
    /// A broken used ring leaves ownership ambiguous. Keep DMA pages pinned.
    unsafe fn quiesce_and_poison(&mut self) {
        self.poisoned = true;
        ptr::write_volatile((self.common_va + 0x16) as *mut u16, 0u16);
        ptr::write_volatile((self.common_va + 0x1C) as *mut u16, 0u16);
        ptr::write_volatile((self.common_va + 0x14) as *mut u8, 0u8);
        let _ = ptr::read_volatile((self.common_va + 0x14) as *const u8);
        fence(Ordering::SeqCst);
        let (bus, dev, func) = self.bdf;
        pci_disable_bus_master(bus, dev, func);
    }

    /// Parse an immediate or late response via the same ordered transition.
    unsafe fn complete_cmd(&mut self, resp: &mut [u8]) -> Option<bool> {
        let cmd = self.pending?;
        let used = self.ring_va.add(2048).cast::<VringUsed>();
        if self.control.reap(used).is_err() {
            self.pending = None;
            self.pending_fence = 0;
            self.quiesce_and_poison();
            return Some(false);
        }
        let len = self.control.take(0)?;
        self.pending = None;
        let expected_fence = self.pending_fence;
        self.pending_fence = 0;
        let limit = if cmd == GpuCommand::Probe { 408 } else { 24 };
        if !(24..=limit).contains(&len) {
            self.quiesce_and_poison();
            return Some(false);
        }
        let n = len.min(resp.len());
        ptr::copy_nonoverlapping(self.cmd_va.add(2048), resp.as_mut_ptr(), n);
        let Some(hdr) = drivers::drm_virtio_gpu::VirtioGpuCtrlHdr::decode(&resp[..24]) else {
            self.quiesce_and_poison();
            return Some(false);
        };
        // VirtIO §5.7.6.5: fenced commands must echo VIRTIO_GPU_FLAG_FENCE (1)
        // and the exact fence_id once GPU execution is complete.
        if expected_fence != 0 && ((hdr.flags & 1) == 0 || hdr.fence_id != expected_fence) {
            self.quiesce_and_poison();
            return Some(false);
        }
        let ok = if cmd == GpuCommand::Probe {
            hdr.cmd_type == drivers::drm_virtio_gpu::VIRTIO_GPU_RESP_OK_DISPLAY_INFO && len == limit
        } else {
            hdr.cmd_type == drivers::drm_virtio_gpu::VIRTIO_GPU_RESP_OK_NODATA
        };
        self.resource.complete(cmd, ok);
        Some(ok)
    }

    fn ready(&mut self) -> bool {
        if self.pending.is_some() {
            // No reader or command may touch the backing before this completes.
            let _ = unsafe { self.complete_cmd(&mut [0u8; 24]) };
        }
        !self.poisoned && self.pending.is_none()
    }

    unsafe fn submit_cmd(&mut self, cmd: GpuCommand, req: &[u8], resp: &mut [u8]) -> bool {
        if self.poisoned
            || self.pending.is_some()
            || req.len() < 24
            || req.len() > 2048
            || resp.len() != if cmd == GpuCommand::Probe { 408 } else { 24 }
            || self.control.claim(false, 0).is_none()
        {
            return false;
        }
        self.pending = Some(cmd);
        let fence_id = if cmd == GpuCommand::Probe {
            0
        } else {
            let id = self.next_fence_id;
            self.next_fence_id = self.next_fence_id.wrapping_add(1).max(1);
            id
        };
        self.pending_fence = fence_id;
        let req_va = self.cmd_va;
        let resp_va = self.cmd_va.add(2048);
        let req_phys = self.cmd_phys;
        let resp_phys = self.cmd_phys + 2048;

        ptr::copy_nonoverlapping(req.as_ptr(), req_va, req.len());
        if fence_id != 0 {
            let flags = 1u32.to_le_bytes(); // VIRTIO_GPU_FLAG_FENCE
            let fid = fence_id.to_le_bytes();
            ptr::copy_nonoverlapping(flags.as_ptr(), req_va.add(4), 4);
            ptr::copy_nonoverlapping(fid.as_ptr(), req_va.add(8), 8);
        }
        ptr::write_bytes(resp_va, 0, resp.len());

        let descs = self.ring_va as *mut VringDesc;
        let avail = self.ring_va.add(512) as *mut VringAvail;

        // Descriptor 0: device-readable request, chained to descriptor 1.
        ptr::write_volatile(
            descs.add(0),
            VringDesc {
                addr: req_phys,
                len: req.len() as u32,
                flags: 1, // VRING_DESC_F_NEXT
                next: 1,
            },
        );
        // Descriptor 1: device-writable response.
        ptr::write_volatile(
            descs.add(1),
            VringDesc {
                addr: resp_phys,
                len: resp.len() as u32,
                flags: 2, // VRING_DESC_F_WRITE
                next: 0,
            },
        );

        let slot = (self.avail_idx as usize) % (VGPU_QUEUE_SIZE as usize);
        ptr::write_volatile(&mut (*avail).ring[slot], 0u16);
        fence(Ordering::SeqCst);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.avail_idx);
        fence(Ordering::SeqCst);

        // Ring queue 0 doorbell.
        let doorbell = (self.notify_va
            + (self.queue_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 0u16);

        // DRM calls with its pixel lock held. Only poll briefly for a fast
        // synchronous acknowledgement. Otherwise return failure to the
        // caller and finish the command in deferred context, without reset.
        let start = kernel_core::time::monotonic_ns();
        let mut polls = 0;
        loop {
            if let Some(ok) = self.complete_cmd(resp) {
                return ok;
            }
            polls += 1;
            if virtio_inflight::gpu_poll_expired(
                polls,
                kernel_core::time::monotonic_ns().saturating_sub(start),
            ) {
                return false;
            }
            core::hint::spin_loop();
        }
    }

    fn ensure_fb_dma(&mut self, needed: usize) -> bool {
        if self.poisoned {
            return false;
        }
        if self.fb_phys != 0 && self.fb_bytes >= needed {
            return true;
        }
        // Only free the previous backing buffer once no device resource references it.
        if self.resource.id != 0 || self.pending.is_some() {
            return false;
        }
        let pages = needed.div_ceil(4096).next_power_of_two();
        let Some(frame) = mm::buddy_allocator::alloc_physical_pages(pages) else {
            return false;
        };
        if self.fb_phys != 0 && self.fb_bytes >= 4096 {
            mm::buddy_allocator::free_physical_pages(
                x86_64::structures::paging::PhysFrame::containing_address(PhysAddr::new(
                    self.fb_phys,
                )),
                self.fb_bytes / 4096,
            );
        }
        let phys = frame.start_address().as_u64();
        let total = pages * 4096;
        let virt = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
        // SAFETY: freshly allocated contiguous physical DMA buffer in direct map.
        unsafe {
            ptr::write_bytes(virt, 0, total);
        }
        self.fb_phys = phys;
        self.fb_va = virt;
        self.fb_bytes = total;
        true
    }

    fn present_2d(&mut self, width: u32, height: u32, pitch: u32, pixels: &[u8]) -> bool {
        let mut reader = |off: usize, dst: &mut [u8]| -> usize {
            if off >= pixels.len() {
                return 0;
            }
            let n = dst.len().min(pixels.len() - off);
            dst[..n].copy_from_slice(&pixels[off..off + n]);
            n
        };
        self.present_2d_reader(width, height, pitch, pixels.len(), &mut reader)
    }

    fn present_2d_reader(
        &mut self,
        width: u32,
        height: u32,
        pitch: u32,
        avail_bytes: usize,
        read_at: &mut dyn FnMut(usize, &mut [u8]) -> usize,
    ) -> bool {
        if !self.ready() {
            return false;
        }
        let row_bytes = (width as usize).saturating_mul(4);
        let needed = row_bytes.saturating_mul(height as usize);
        if width == 0 || height == 0 || needed == 0 || needed > 16 * 1024 * 1024 {
            return false;
        }
        let mut resp = [0u8; 24];
        unsafe {
            // Each confirmed phase is resumable. An unconfirmed UNREF keeps
            // the old backing pinned even if a different mode is requested.
            if self.resource.id != 0
                && (self.resource.width != width || self.resource.height != height)
            {
                let unref = drivers::drm_virtio_gpu::encode_gpu_resource_unref(self.resource.id);
                if !self.submit_cmd(GpuCommand::Unref, &unref, &mut resp) {
                    return false;
                }
            }
            if self.resource.id == 0 {
                if !self.ensure_fb_dma(needed) {
                    return false;
                }
                let id = self.next_resource_id;
                self.next_resource_id = self.next_resource_id.saturating_add(1);
                let create = drivers::drm_virtio_gpu::encode_gpu_resource_create_2d(
                    id,
                    drivers::drm_virtio_gpu::VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
                    width,
                    height,
                );
                if !self.submit_cmd(GpuCommand::Create(id, width, height), &create, &mut resp) {
                    return false;
                }
            }
            if !self.resource.attached {
                let attach = drivers::drm_virtio_gpu::encode_gpu_resource_attach_backing(
                    self.resource.id,
                    self.fb_phys,
                    needed as u32,
                );
                if !self.submit_cmd(GpuCommand::Attach, &attach, &mut resp) {
                    return false;
                }
            }
            if !self.resource.bound {
                let scanout = drivers::drm_virtio_gpu::encode_gpu_set_scanout(
                    0,
                    self.resource.id,
                    width,
                    height,
                );
                if !self.submit_cmd(GpuCommand::Scanout(true), &scanout, &mut resp) {
                    return false;
                }
            }

            // Copy pixel rows (repacking pitch -> width*4) into DMA backing.
            for y in 0..(height as usize) {
                let src_off = y.saturating_mul(pitch as usize);
                if src_off.saturating_add(row_bytes) > avail_bytes {
                    break;
                }
                let dst = core::slice::from_raw_parts_mut(self.fb_va.add(y * row_bytes), row_bytes);
                let _ = read_at(src_off, dst);
            }
            fence(Ordering::SeqCst);

            let xfer = drivers::drm_virtio_gpu::encode_gpu_transfer_to_host_2d(
                self.resource.id,
                width,
                height,
                0,
            );
            if !self.submit_cmd(GpuCommand::Pixels, &xfer, &mut resp) {
                return false;
            }
            let flush =
                drivers::drm_virtio_gpu::encode_gpu_resource_flush(self.resource.id, width, height);
            self.submit_cmd(GpuCommand::Pixels, &flush, &mut resp)
        }
    }
}

/// Take exclusive ownership across a sequence of dependent commands. A
/// contending callback sees Busy. No transport spinlock covers a device wait.
fn with_gpu(action: impl FnOnce(&mut VirtioGpuHw) -> bool) -> bool {
    let Some(mut hw) = VIRTIO_GPU_HW.lock().take() else {
        return false;
    };
    let ok = action(&mut hw);
    let mut guard = VIRTIO_GPU_HW.lock();
    GPU_PENDING.store(hw.pending.is_some(), Ordering::Release);
    *guard = Some(hw);
    ok
}

fn virtio_gpu_disable_scanout_callback() -> bool {
    with_gpu(|hw| {
        if !hw.ready() {
            return false;
        }
        let cmd = drivers::drm_virtio_gpu::encode_gpu_set_scanout(0, 0, 0, 0);
        unsafe { hw.submit_cmd(GpuCommand::Scanout(false), &cmd, &mut [0u8; 24]) }
    })
}

fn virtio_gpu_scanout_callback(width: u32, height: u32, pitch: u32, pixels: &[u8]) -> bool {
    with_gpu(|hw| hw.present_2d(width, height, pitch, pixels))
}

fn virtio_gpu_scanout_reader_callback(
    width: u32,
    height: u32,
    pitch: u32,
    avail_bytes: usize,
    read_at: &mut dyn FnMut(usize, &mut [u8]) -> usize,
) -> bool {
    with_gpu(|hw| hw.present_2d_reader(width, height, pitch, avail_bytes, read_at))
}

/// Initialize the live VirtIO-GPU 2D `controlq` DMA engine if a VirtIO-GPU PCI device exists
/// and raw guest-physical DMA is permitted by the active IOMMU policy.
pub fn init_virtio_gpu_hw(bdf: (u8, u8, u8), iommu_required: bool) -> Option<(u32, u32)> {
    if !raw_pci_dma_permitted(iommu_required) {
        return None;
    }
    let (bus, dev, func) = bdf;
    let caps = scan_virtio_pci_caps(bus, dev, func)?;
    let common_cap = caps.common;
    let notify_cap = caps.notify;
    let mut probe = VirtioBarProbe::new(bus, dev, func);
    let common = probe.window(common_cap, 0x38, 4)?;
    let notify = probe.window(notify_cap, 2, 2)?;
    let notify_in_page = notify.in_page;
    let notify_mapped_len = notify.map_len as u64;

    let mut fa = mm::FrameAllocator::new();
    let common_map_va = VIRTIO_GPU_MMIO_VIRT_BASE;
    let notify_map_va = VIRTIO_GPU_MMIO_VIRT_BASE + 0x1_0000;
    unsafe {
        mm::map_mmio(
            VirtAddr::new(common_map_va),
            common.page,
            common.map_len,
            &mut fa,
        )
        .ok()?;
        mm::map_mmio(
            VirtAddr::new(notify_map_va),
            notify.page,
            notify.map_len,
            &mut fa,
        )
        .ok()?;
    }
    let common_va = common_map_va + common.in_page;
    let notify_va = notify_map_va + notify_in_page;

    let (ring_phys, ring_va) = alloc_zeroed_dma_page()?;
    let Some((cmd_phys, cmd_va)) = alloc_zeroed_dma_page() else {
        free_dma_page(ring_phys);
        return None;
    };

    // Enable Memory Space + Bus Master under an RAII rollback guard.
    pci_enable_command_bits(bus, dev, func, 0x0006);
    let mut bm_guard = BusMasterRollbackGuard::new(bus, dev, func);

    let queue_notify_off = unsafe {
        // Reset device and wait for status == 0 before reinitializing.
        if !virtio_reset_and_wait(common_va) {
            drop(bm_guard);
            free_dma_page(cmd_phys);
            free_dma_page(ring_phys);
            return None;
        }
        // ACKNOWLEDGE (1) | DRIVER (2)
        ptr::write_volatile((common_va + 0x14) as *mut u8, 3u8);
        // Negotiate VIRTIO_F_VERSION_1 (bit 32 = word 1 bit 0)
        ptr::write_volatile((common_va + 0x00) as *mut u32, 0u32);
        let _f0 = ptr::read_volatile((common_va + 0x04) as *const u32);
        ptr::write_volatile((common_va + 0x00) as *mut u32, 1u32);
        let f1 = ptr::read_volatile((common_va + 0x04) as *const u32);
        ptr::write_volatile((common_va + 0x08) as *mut u32, 0u32);
        ptr::write_volatile((common_va + 0x0C) as *mut u32, 0u32);
        ptr::write_volatile((common_va + 0x08) as *mut u32, 1u32);
        ptr::write_volatile((common_va + 0x0C) as *mut u32, f1 & 1u32);
        // FEATURES_OK (8)
        ptr::write_volatile((common_va + 0x14) as *mut u8, 11u8);
        let st = ptr::read_volatile((common_va + 0x14) as *const u8);
        if (st & 8) == 0 {
            let reset_ok = virtio_reset_and_wait(common_va);
            drop(bm_guard);
            if reset_ok {
                free_dma_page(cmd_phys);
                free_dma_page(ring_phys);
            }
            return None;
        }

        // Configure queue 0 (`controlq`)
        ptr::write_volatile((common_va + 0x16) as *mut u16, 0u16);
        let max_q = ptr::read_volatile((common_va + 0x18) as *const u16);
        if max_q < VGPU_QUEUE_SIZE {
            let reset_ok = virtio_reset_and_wait(common_va);
            drop(bm_guard);
            if reset_ok {
                free_dma_page(cmd_phys);
                free_dma_page(ring_phys);
            }
            return None;
        }
        ptr::write_volatile((common_va + 0x18) as *mut u16, VGPU_QUEUE_SIZE);
        let q_notify_off = ptr::read_volatile((common_va + 0x1E) as *const u16);
        // Preserve advertised notify_off_multiplier verbatim (0 selects shared doorbell at offset 0).
        let notify_mul = notify_cap.extra as u64;
        let notify_valid = (q_notify_off as u64)
            .checked_mul(notify_mul)
            .and_then(|notify_rel| {
                let doorbell_off = notify_in_page.checked_add(notify_rel)?;
                if notify_rel & 1 != 0
                    || notify_rel.checked_add(2)? > notify_cap.length as u64
                    || doorbell_off.checked_add(2)? > notify_mapped_len
                {
                    None
                } else {
                    Some(())
                }
            })
            .is_some();
        if !notify_valid {
            let reset_ok = virtio_reset_and_wait(common_va);
            drop(bm_guard);
            if reset_ok {
                free_dma_page(cmd_phys);
                free_dma_page(ring_phys);
            }
            return None;
        }

        let desc_phys = ring_phys;
        let avail_phys = ring_phys + 512;
        let used_phys = ring_phys + 2048;
        ptr::write_volatile((common_va + 0x20) as *mut u32, desc_phys as u32);
        ptr::write_volatile((common_va + 0x24) as *mut u32, (desc_phys >> 32) as u32);
        ptr::write_volatile((common_va + 0x28) as *mut u32, avail_phys as u32);
        ptr::write_volatile((common_va + 0x2C) as *mut u32, (avail_phys >> 32) as u32);
        ptr::write_volatile((common_va + 0x30) as *mut u32, used_phys as u32);
        ptr::write_volatile((common_va + 0x34) as *mut u32, (used_phys >> 32) as u32);
        ptr::write_volatile((common_va + 0x1C) as *mut u16, 1u16); // queue_enable

        // DRIVER_OK (4) -> 1 | 2 | 8 | 4 = 15
        ptr::write_volatile((common_va + 0x14) as *mut u8, 15u8);
        q_notify_off
    };

    let mut hw = VirtioGpuHw {
        bdf,
        common_va,
        notify_va,
        notify_off_mul: notify_cap.extra,
        queue_notify_off,
        ring_va,
        cmd_phys,
        cmd_va,
        avail_idx: 0,
        control: InFlight::new(),
        pending: None,
        pending_fence: 0,
        next_fence_id: 1,
        fb_phys: 0,
        fb_va: ptr::null_mut(),
        fb_bytes: 0,
        resource: GpuResource::default(),
        next_resource_id: 1,
        poisoned: false,
    };

    let get_disp = drivers::drm_virtio_gpu::encode_gpu_get_display_info();
    let mut disp_resp = [0u8; 408];
    let cmd_ok = unsafe { hw.submit_cmd(GpuCommand::Probe, &get_disp, &mut disp_resp) };
    if !cmd_ok && hw.pending.is_none() {
        let reset_ok = !hw.poisoned && unsafe { virtio_reset_and_wait(common_va) };
        drop(bm_guard);
        if reset_ok {
            free_dma_page(cmd_phys);
            free_dma_page(ring_phys);
        }
        return None;
    }
    // A slow probe retains the pinned command page and the existing default
    // mode. Deferred polling or the first scanout will collect its reply.
    let dims = if cmd_ok {
        drivers::drm_virtio_gpu::decode_gpu_display_info(&disp_resp)
    } else {
        None
    };
    if let Some((w, h)) = dims {
        drivers::drm_virtio_gpu::with_drm_device(|drm| drm.set_preferred_mode(w, h));
    }

    bm_guard.disarm();
    GPU_PENDING.store(hw.pending.is_some(), Ordering::Release);
    *VIRTIO_GPU_HW.lock() = Some(hw);
    drivers::drm_virtio_gpu::register_virtio_gpu_scanout_hook(virtio_gpu_scanout_callback);
    drivers::drm_virtio_gpu::register_virtio_gpu_scanout_reader_hook(
        virtio_gpu_scanout_reader_callback,
    );
    drivers::drm_virtio_gpu::register_virtio_gpu_disable_scanout_hook(
        virtio_gpu_disable_scanout_callback,
    );
    Some(dims.unwrap_or((1280, 720)))
}

// ============================================================================
// 2. Intel AC97 Bus Master BDL DMA Playback Engine
// ============================================================================

const AC97_BDL_ENTRIES: usize = 32;
const AC97_MAX_IN_FLIGHT: usize = AC97_BDL_ENTRIES - 1;
const AC97_SLOT_BYTES: usize = 4096; // 2048 16-bit samples = 1024 stereo frames (~21.3 ms @ 48 kHz)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ac97BdlEntry {
    phys_addr: u32,
    samples: u16,
    flags: u16,
}

struct Ac97DmaEngine {
    nam_iobase: u16,
    nabm_iobase: u16,
    bdl_phys: u32,
    bdl_va: *mut Ac97BdlEntry,
    slot_va: [*mut u8; AC97_BDL_ENTRIES],
    slot_phys: [u32; AC97_BDL_ENTRIES],
    write_slot: usize,
    write_off: usize,
    /// Oldest BDL index still owned by the AC97 controller.
    tail_slot: usize,
    /// Number of BDL slots currently queued for DMA playback (<= AC97_MAX_IN_FLIGHT).
    in_flight_slots: usize,
    current_rate: u32,
    running: bool,
    /// True if a hardware reset timed out without clearing the RR bit; blocks new DMA
    /// submissions until a subsequent reset confirms controller readiness.
    reset_faulted: bool,
}

// SAFETY: Access is serialized by `AC97_DMA_ENGINE` spinlock.
unsafe impl Send for Ac97DmaEngine {}

static AC97_DMA_ENGINE: Mutex<Option<Ac97DmaEngine>> = Mutex::new(None);

impl Ac97DmaEngine {
    #[cfg(target_os = "none")]
    unsafe fn configure_rate(&mut self, rate: u32) {
        use x86_64::instructions::port::Port;
        let clamped = rate.clamp(8000, 48000) as u16;
        if self.current_rate == clamped as u32 {
            return;
        }
        // Enable Variable Rate Audio (VRA, Extended Audio Status/Control NAM + 0x2A bit 0)
        let mut ext_ctrl = Port::<u16>::new(self.nam_iobase.wrapping_add(0x2A));
        let v = ext_ctrl.read();
        ext_ctrl.write(v | 0x0001);
        // Set PCM Front DAC Rate (NAM + 0x2C)
        Port::<u16>::new(self.nam_iobase.wrapping_add(0x2C)).write(clamped);
        self.current_rate = clamped as u32;
    }

    #[cfg(not(target_os = "none"))]
    unsafe fn configure_rate(&mut self, rate: u32) {
        self.current_rate = rate.clamp(8000, 48000);
    }

    /// Reclaim completed BDL descriptors by reading hardware `PO_CIV` (`+0x14`)
    /// and `PO_SR` (`+0x16` bit 0 = DCH halted) so we never overwrite an active slot.
    #[cfg(target_os = "none")]
    unsafe fn reclaim_completed_slots(&mut self) {
        use x86_64::instructions::port::Port;
        if self.in_flight_slots == 0 {
            return;
        }
        let sr = Port::<u16>::new(self.nabm_iobase.wrapping_add(0x16)).read();
        if !self.running || (sr & 0x0001) != 0 {
            // DCH (DMA Controller Halted) == 1: all previously submitted descriptors finished.
            self.in_flight_slots = 0;
            self.tail_slot = self.write_slot;
            self.running = false;
            return;
        }
        let civ = (Port::<u8>::new(self.nabm_iobase.wrapping_add(0x14)).read() as usize)
            % AC97_BDL_ENTRIES;
        let completed = ((civ + AC97_BDL_ENTRIES) - self.tail_slot) % AC97_BDL_ENTRIES;
        let reclaimed = completed.min(self.in_flight_slots);
        self.tail_slot = (self.tail_slot + reclaimed) % AC97_BDL_ENTRIES;
        self.in_flight_slots -= reclaimed;
    }

    #[cfg(not(target_os = "none"))]
    unsafe fn reclaim_completed_slots(&mut self) {
        self.in_flight_slots = 0;
        self.tail_slot = self.write_slot;
    }

    #[inline]
    fn has_free_slot(&self) -> bool {
        self.in_flight_slots < AC97_MAX_IN_FLIGHT
    }

    #[cfg(target_os = "none")]
    unsafe fn start_or_kick(&mut self, last_valid_idx: u8) {
        use x86_64::instructions::port::Port;
        // NABM PCM Out offsets: +0x10 BDBAR, +0x14 CIV, +0x15 LVI, +0x16 SR, +0x1B CR
        if !self.running {
            Port::<u32>::new(self.nabm_iobase.wrapping_add(0x10)).write(self.bdl_phys);
            Port::<u8>::new(self.nabm_iobase.wrapping_add(0x15)).write(last_valid_idx);
            // Clear status bits (LVBCI | BCIS | FIFOE = 0x1C) and set Run Bus Master (0x01)
            Port::<u16>::new(self.nabm_iobase.wrapping_add(0x16)).write(0x001C);
            Port::<u8>::new(self.nabm_iobase.wrapping_add(0x1B)).write(0x01);
            self.running = true;
        } else {
            Port::<u8>::new(self.nabm_iobase.wrapping_add(0x15)).write(last_valid_idx);
            let mut cr = Port::<u8>::new(self.nabm_iobase.wrapping_add(0x1B));
            if (cr.read() & 0x01) == 0 {
                Port::<u16>::new(self.nabm_iobase.wrapping_add(0x16)).write(0x001C);
                cr.write(0x01);
            }
        }
    }

    #[cfg(not(target_os = "none"))]
    unsafe fn start_or_kick(&mut self, _last_valid_idx: u8) {
        self.running = true;
    }

    fn feed_pcm(
        &mut self,
        pcm: &[u8],
        sample_rate: u32,
        channels: u16,
        format: drivers::audio::PcmFormat,
    ) -> usize {
        if self.reset_faulted {
            return 0;
        }
        unsafe {
            self.configure_rate(sample_rate);
            self.reclaim_completed_slots();
        }
        if !self.has_free_slot() {
            return 0;
        }

        // Convert/copy incoming samples into 16-bit stereo LE DMA slots without
        // ever overwriting a slot still owned by the AC97 controller.
        let mut consumed = 0usize;
        let mut committed_any = false;
        let mut last_committed = self.write_slot;

        let mut push_s16_stereo = |l: i16, r: i16, engine: &mut Ac97DmaEngine| -> bool {
            if !engine.has_free_slot() {
                return false;
            }
            let dst = engine.slot_va[engine.write_slot];
            let lb = l.to_le_bytes();
            let rb = r.to_le_bytes();
            unsafe {
                ptr::write(dst.add(engine.write_off), lb[0]);
                ptr::write(dst.add(engine.write_off + 1), lb[1]);
                ptr::write(dst.add(engine.write_off + 2), rb[0]);
                ptr::write(dst.add(engine.write_off + 3), rb[1]);
            }
            engine.write_off += 4;
            if engine.write_off >= AC97_SLOT_BYTES {
                unsafe {
                    ptr::write_volatile(
                        engine.bdl_va.add(engine.write_slot),
                        Ac97BdlEntry {
                            phys_addr: engine.slot_phys[engine.write_slot],
                            samples: (AC97_SLOT_BYTES / 2) as u16,
                            flags: 0,
                        },
                    );
                }
                last_committed = engine.write_slot;
                committed_any = true;
                engine.write_slot = (engine.write_slot + 1) % AC97_BDL_ENTRIES;
                engine.write_off = 0;
                engine.in_flight_slots += 1;
            }
            true
        };

        match (format, channels) {
            (drivers::audio::PcmFormat::S16Le, 2) => {
                for frame in pcm.chunks_exact(4) {
                    let l = i16::from_le_bytes([frame[0], frame[1]]);
                    let r = i16::from_le_bytes([frame[2], frame[3]]);
                    if !push_s16_stereo(l, r, self) {
                        break;
                    }
                    consumed += 4;
                }
            }
            (drivers::audio::PcmFormat::S16Le, _) => {
                for sample in pcm.chunks_exact(2) {
                    let s = i16::from_le_bytes([sample[0], sample[1]]);
                    if !push_s16_stereo(s, s, self) {
                        break;
                    }
                    consumed += 2;
                }
            }
            (drivers::audio::PcmFormat::U8, 2) => {
                for frame in pcm.chunks_exact(2) {
                    let l = ((frame[0] as i16) - 128) << 8;
                    let r = ((frame[1] as i16) - 128) << 8;
                    if !push_s16_stereo(l, r, self) {
                        break;
                    }
                    consumed += 2;
                }
            }
            (drivers::audio::PcmFormat::U8, _) => {
                for &b in pcm {
                    let s = ((b as i16) - 128) << 8;
                    if !push_s16_stereo(s, s, self) {
                        break;
                    }
                    consumed += 1;
                }
            }
            (drivers::audio::PcmFormat::S32Le, 2) => {
                for frame in pcm.chunks_exact(8) {
                    let l =
                        (i32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]) >> 16) as i16;
                    let r =
                        (i32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) >> 16) as i16;
                    if !push_s16_stereo(l, r, self) {
                        break;
                    }
                    consumed += 8;
                }
            }
            (drivers::audio::PcmFormat::S32Le, _) => {
                for sample in pcm.chunks_exact(4) {
                    let s = (i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]) >> 16)
                        as i16;
                    if !push_s16_stereo(s, s, self) {
                        break;
                    }
                    consumed += 4;
                }
            }
        }

        // Flush partial slot if caller submitted a smaller audio period (e.g. DOOM 512-sample mix).
        if self.write_off >= 64 && self.has_free_slot() {
            let valid_samples = (self.write_off / 2) as u16;
            unsafe {
                ptr::write_volatile(
                    self.bdl_va.add(self.write_slot),
                    Ac97BdlEntry {
                        phys_addr: self.slot_phys[self.write_slot],
                        samples: valid_samples,
                        flags: 0,
                    },
                );
            }
            last_committed = self.write_slot;
            committed_any = true;
            self.write_slot = (self.write_slot + 1) % AC97_BDL_ENTRIES;
            self.write_off = 0;
            self.in_flight_slots += 1;
        }

        if committed_any {
            fence(Ordering::SeqCst);
            unsafe {
                self.start_or_kick(last_committed as u8);
            }
        }
        consumed
    }

    /// Submit any sub-64-byte partial PCM slot buffered in `write_off` so
    /// `SNDCTL_DSP_SYNC` and `SNDRV_PCM_IOCTL_DRAIN` never strand trailing frames.
    fn flush_partial_slot(&mut self) -> bool {
        if self.write_off == 0 || !self.has_free_slot() {
            return false;
        }
        let valid_samples = (self.write_off / 2) as u16;
        let committed_slot = self.write_slot;
        unsafe {
            ptr::write_volatile(
                self.bdl_va.add(committed_slot),
                Ac97BdlEntry {
                    phys_addr: self.slot_phys[committed_slot],
                    samples: valid_samples,
                    flags: 0,
                },
            );
        }
        self.write_slot = (self.write_slot + 1) % AC97_BDL_ENTRIES;
        self.write_off = 0;
        self.in_flight_slots += 1;
        fence(Ordering::SeqCst);
        unsafe {
            self.start_or_kick(committed_slot as u8);
        }
        true
    }

    /// Halt the AC97 PCM Out bus-master channel and discard all queued descriptors
    /// and partial slot bytes (`SNDCTL_DSP_RESET`, `SNDRV_PCM_IOCTL_DROP`/`RESET`).
    /// Returns `false` if the hardware reset bit fails to clear, keeping the engine
    /// faulted so no new writes are accepted while the controller is still resetting.
    fn reset_and_discard(&mut self) -> bool {
        #[cfg(target_os = "none")]
        unsafe {
            use x86_64::instructions::port::Port;
            let mut po_cr = Port::<u8>::new(self.nabm_iobase.wrapping_add(0x1B));
            // Clear Run Bus Master (bit 0), then assert Reset Registers (bit 1).
            po_cr.write(0x00);
            po_cr.write(0x02);
            let mut cleared = false;
            for _ in 0..10_000 {
                if (po_cr.read() & 0x02) == 0 {
                    cleared = true;
                    break;
                }
                core::hint::spin_loop();
            }
            if !cleared {
                self.reset_faulted = true;
                self.running = false;
                return false;
            }
            // Reprogram BDL base address and clear latched status bits.
            Port::<u32>::new(self.nabm_iobase.wrapping_add(0x10)).write(self.bdl_phys);
            Port::<u16>::new(self.nabm_iobase.wrapping_add(0x16)).write(0x001C);
        }
        self.write_slot = 0;
        self.write_off = 0;
        self.tail_slot = 0;
        self.in_flight_slots = 0;
        self.running = false;
        self.reset_faulted = false;
        true
    }
}

fn ac97_dma_callback(
    pcm: &[u8],
    sample_rate: u32,
    channels: u16,
    format: drivers::audio::PcmFormat,
) -> usize {
    let mut guard = AC97_DMA_ENGINE.lock();
    if let Some(eng) = guard.as_mut() {
        eng.feed_pcm(pcm, sample_rate, channels, format)
    } else {
        0
    }
}

fn ac97_free_bytes_callback(channels: u16, format: drivers::audio::PcmFormat) -> usize {
    let mut guard = AC97_DMA_ENGINE.lock();
    if let Some(eng) = guard.as_mut() {
        if eng.reset_faulted {
            return 0;
        }
        unsafe {
            eng.reclaim_completed_slots();
        }
        let free_slots = AC97_MAX_IN_FLIGHT.saturating_sub(eng.in_flight_slots);
        let free_dma_bytes = free_slots
            .saturating_mul(AC97_SLOT_BYTES)
            .saturating_sub(eng.write_off);
        // AC97 DMA always consumes stereo 16-bit PCM (4 bytes/frame); scale free
        // hardware frames into the caller's configured PCM byte representation.
        let free_dma_frames = free_dma_bytes / 4;
        let caller_frame_bytes = format
            .bytes_per_sample()
            .saturating_mul(channels.max(1) as usize);
        free_dma_frames.saturating_mul(caller_frame_bytes)
    } else {
        0
    }
}

fn ac97_drain_callback() -> drivers::audio::AudioDrainResult {
    // Upper bound (~5 s) covers 32 BDL slots at the lowest 8 kHz AC97 rate even
    // if a caller queued a full ring immediately before calling SYNC/DRAIN.
    let deadline_ns = kernel_core::time::monotonic_ns().saturating_add(5_000_000_000);
    loop {
        let drained = {
            let mut guard = AC97_DMA_ENGINE.lock();
            let Some(eng) = guard.as_mut() else {
                return drivers::audio::AudioDrainResult::Drained;
            };
            if eng.reset_faulted {
                return drivers::audio::AudioDrainResult::TimedOut;
            }
            unsafe {
                eng.reclaim_completed_slots();
            }
            if eng.write_off > 0 && eng.has_free_slot() {
                eng.flush_partial_slot();
            }
            eng.write_off == 0 && eng.in_flight_slots == 0
        };
        if drained {
            return drivers::audio::AudioDrainResult::Drained;
        }
        if let Some(pid) = kernel_core::current_pid() {
            if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                return drivers::audio::AudioDrainResult::Interrupted;
            }
        }
        if kernel_core::time::monotonic_ns() >= deadline_ns {
            return drivers::audio::AudioDrainResult::TimedOut;
        }
        kernel_core::scheduler_hook::force_reschedule();
    }
}

fn ac97_reset_callback() -> bool {
    let mut guard = AC97_DMA_ENGINE.lock();
    if let Some(eng) = guard.as_mut() {
        eng.reset_and_discard()
    } else {
        true
    }
}

/// Allocate and populate the AC97 32-entry BDL page and 32 PCM slot pages
/// strictly below 4 GiB, rolling back all allocated frames on any failure.
fn allocate_ac97_dma_ring<A, F>(
    mut alloc_below_4g: A,
    free_page: F,
) -> Option<(
    u32,
    *mut Ac97BdlEntry,
    [*mut u8; AC97_BDL_ENTRIES],
    [u32; AC97_BDL_ENTRIES],
)>
where
    A: FnMut() -> Option<(u32, *mut u8)>,
    F: FnMut(u64),
{
    let mut rollback = DmaPageRollbackGuard::<F, { AC97_BDL_ENTRIES + 1 }>::new(free_page);

    let (bdl_phys, bdl_va_u8) = alloc_below_4g()?;
    rollback.record(bdl_phys as u64);
    let bdl_va = bdl_va_u8 as *mut Ac97BdlEntry;

    let mut slot_va = [ptr::null_mut::<u8>(); AC97_BDL_ENTRIES];
    let mut slot_phys = [0u32; AC97_BDL_ENTRIES];
    for i in 0..AC97_BDL_ENTRIES {
        let (p32, va) = alloc_below_4g()?;
        rollback.record(p32 as u64);
        slot_va[i] = va;
        slot_phys[i] = p32;
        unsafe {
            ptr::write_volatile(
                bdl_va.add(i),
                Ac97BdlEntry {
                    phys_addr: p32,
                    samples: (AC97_SLOT_BYTES / 2) as u16,
                    flags: 0,
                },
            );
        }
    }

    rollback.disarm();
    Some((bdl_phys, bdl_va, slot_va, slot_phys))
}

/// Initialize the Intel AC97 Bus Master BDL DMA playback engine if AC97 was discovered
/// and raw guest-physical DMA is permitted by the active IOMMU policy.
pub fn init_ac97_dma_hw(iommu_required: bool) -> bool {
    if !raw_pci_dma_permitted(iommu_required) {
        return false;
    }
    let drivers::audio::AudioBackendKind::IntelAc97 {
        bus,
        device,
        function,
        nam_iobase,
        nabm_iobase,
    } = drivers::audio::audio_backend()
    else {
        return false;
    };
    if nam_iobase == 0 || nabm_iobase == 0 {
        return false;
    }

    let Some((bdl_phys, bdl_va, slot_va, slot_phys)) =
        allocate_ac97_dma_ring(alloc_zeroed_dma_page_below_4g, free_dma_page)
    else {
        return false;
    };

    // Enable PCI I/O Space (bit 0) + Bus Master (bit 2) only after all DMA pages exist.
    pci_enable_command_bits(bus, device, function, 0x0005);

    #[cfg(target_os = "none")]
    unsafe {
        use x86_64::instructions::port::Port;
        // Reset PCM Out Bus Master channel (NABM + 0x1B bit 1 = RR)
        let mut po_cr = Port::<u8>::new(nabm_iobase.wrapping_add(0x1B));
        po_cr.write(0x02);
        for _ in 0..10_000 {
            if (po_cr.read() & 0x02) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        // Program BDL base address
        Port::<u32>::new(nabm_iobase.wrapping_add(0x10)).write(bdl_phys);
        // Set full volume on Master (0x02) and PCM Out (0x18)
        Port::<u16>::new(nam_iobase.wrapping_add(0x02)).write(0x0000);
        Port::<u16>::new(nam_iobase.wrapping_add(0x18)).write(0x0000);
    }

    *AC97_DMA_ENGINE.lock() = Some(Ac97DmaEngine {
        nam_iobase,
        nabm_iobase,
        bdl_phys,
        bdl_va,
        slot_va,
        slot_phys,
        write_slot: 0,
        write_off: 0,
        tail_slot: 0,
        in_flight_slots: 0,
        current_rate: 48_000,
        running: false,
        reset_faulted: false,
    });
    drivers::audio::register_audio_dma_hook(ac97_dma_callback);
    drivers::audio::register_audio_free_bytes_hook(ac97_free_bytes_callback);
    drivers::audio::register_audio_drain_hook(ac97_drain_callback);
    drivers::audio::register_audio_reset_hook(ac97_reset_callback);
    true
}

// ============================================================================
// 3. USB xHCI MMIO Operational Init, HID Endpoint Setup & Event Ring Polling
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XhciErstEntry {
    ring_base: u64,
    ring_size: u32,
    reserved: u32,
}

pub struct XhciRuntimeSummary {
    pub hci_version: u16,
    pub max_slots: u8,
    pub max_ports: u8,
    pub connected_ports: u8,
    pub slots_enabled: u8,
    pub hid_endpoints_configured: u8,
}

/// Active Interrupt-IN HID transfer endpoint discovered from USB Configuration Descriptors.
struct XhciHidEndpoint {
    slot_id: u8,
    port_1based: u8,
    dci: u8,
    iface_protocol: u8,
    ring: drivers::usb_xhci::XhciRing,
    ring_va: *mut drivers::usb_xhci::XhciTrb,
    report_phys: u64,
    report_va: *const u8,
    report_len: u32,
}

#[derive(Clone, Copy)]
struct HidEndpointSpec {
    config_val: u8,
    iface_num: u8,
    dci: u8,
    max_packet_size: u16,
    b_interval: u8,
    iface_protocol: u8,
}

/// Parse a USB Configuration Descriptor tree (`bDescriptorType = 2/4/5`) and extract
/// the first HID Boot Interface Subclass (`bInterfaceClass == 3`, `bInterfaceSubClass == 1`,
/// `bInterfaceProtocol` in `{1=Keyboard, 2=Mouse}`) or QEMU USB HID absolute tablet
/// (`allow_tablet && class == 3 && subclass == 0 && proto == 0` -> `iface_protocol = 3`)
/// Interrupt-IN endpoint.
fn parse_hid_interrupt_in_endpoint(desc: &[u8], allow_tablet: bool) -> Option<HidEndpointSpec> {
    let mut off = 0usize;
    let mut config_val = 1u8;
    let mut in_hid_iface = false;
    let mut iface_num = 0u8;
    let mut iface_protocol = 0u8;
    while off + 2 <= desc.len() {
        let len = desc[off] as usize;
        let dtype = desc[off + 1];
        if len < 2 || off + len > desc.len() {
            break;
        }
        match dtype {
            2 if len >= 9 => {
                // USB Configuration Descriptor: bConfigurationValue at offset 5
                config_val = desc[off + 5].max(1);
            }
            4 if len >= 9 => {
                // USB Interface Descriptor: bInterfaceNumber (+2), bInterfaceClass (+5),
                // bInterfaceSubClass (+6), bInterfaceProtocol (+7).
                let class = desc[off + 5];
                let subclass = desc[off + 6];
                let proto = desc[off + 7];
                if class == 3 && subclass == 1 && (proto == 1 || proto == 2) {
                    in_hid_iface = true;
                    iface_protocol = proto;
                } else if allow_tablet && class == 3 && subclass == 0 && proto == 0 {
                    in_hid_iface = true;
                    iface_protocol = 3;
                } else {
                    in_hid_iface = false;
                    iface_protocol = 0;
                }
                iface_num = desc[off + 2];
            }
            5 if len >= 7 && in_hid_iface => {
                // USB Endpoint Descriptor: bEndpointAddress (+2), bmAttributes (+3),
                // wMaxPacketSize (+4..6), bInterval (+6)
                let ep_addr = desc[off + 2];
                let bm_attr = desc[off + 3];
                let ep_num = ep_addr & 0x0F;
                if (ep_addr & 0x80) != 0 && (bm_attr & 0x03) == 3 && (1..=15).contains(&ep_num) {
                    let mps =
                        (u16::from_le_bytes([desc[off + 4], desc[off + 5]]) & 0x07FF).clamp(1, 64);
                    let b_interval = desc[off + 6];
                    return Some(HidEndpointSpec {
                        config_val,
                        iface_num,
                        dci: ep_num * 2 + 1,
                        max_packet_size: mps,
                        b_interval,
                        iface_protocol,
                    });
                }
            }
            _ => {}
        }
        off += len;
    }
    None
}

fn usb_interval_to_xhci(port_speed: u32, b_interval: u8) -> u32 {
    if port_speed >= 3 {
        // High-Speed / SuperSpeed: bInterval is 1..=16 representing 2^(bInterval-1) * 125us
        b_interval.saturating_sub(1).clamp(0, 15) as u32
    } else {
        // Low-Speed / Full-Speed: bInterval is in ms (1..=255) -> convert to 125us exponent
        let microframes = (b_interval.max(1) as u32).saturating_mul(8);
        (31u32.saturating_sub(microframes.leading_zeros())).clamp(3, 10)
    }
}

/// Per-port active xHCI slot & DMA page ownership record so disconnect/failure
/// issues `Disable Slot` and reclaims every DMA frame cleanly.
#[derive(Clone, Copy)]
struct XhciPortSlot {
    slot_id: u8,
    dev_ctx_phys: u64,
    ep0_ring_phys: u64,
    ep1_ring_phys: u64,
}

/// Deferred xHCI slot teardown awaiting a matching `Disable Slot` Command
/// Completion Event before clearing `DCBAA[slot_id]` and reclaiming DMA frames.
/// `disable_cmd_phys == None` marks a quarantined slot whose `Disable Slot`
/// completed with an error (command identity retired so ring wrap can never
/// falsely reclaim it; DMA pages stay out of the allocator until controller reset).
#[derive(Clone, Copy)]
struct XhciPendingTeardown {
    slot_id: u8,
    disable_cmd_phys: Option<u64>,
    dev_ctx_phys: u64,
    ep0_ring_phys: u64,
    ep1_ring_phys: u64,
    in_ctx_phys: u64,
}

struct XhciRuntime {
    op_va: u64,
    rt_va: u64,
    db_va: u64,
    dcbaa_va: *mut u64,
    ctx_size: usize,
    enabled_slots: u8,
    max_ports: u8,
    cmd_ring: drivers::usb_xhci::XhciRing,
    cmd_ring_va: *mut drivers::usb_xhci::XhciTrb,
    evt_ring_phys: u64,
    evt_ring_va: *const drivers::usb_xhci::XhciTrb,
    evt_dequeue: usize,
    evt_cycle: bool,
    events_drained: u64,
    hid_endpoints: Vec<XhciHidEndpoint>,
    /// Active xHCI slot and DMA backing pages indexed by `port_1based - 1`.
    port_slots: [Option<XhciPortSlot>; 32],
    /// Bitmask of ports currently executing `enumerate_connected_port` so reset
    /// completion PSC events never re-queue enumeration of the same port.
    enumerating_ports: u32,
    /// Bitmask of ports that saw a real connect/disconnect change while
    /// `enumerating_ports` was set, re-queued as soon as enumeration finishes.
    pending_port_changes: u32,
    /// Bitmask of ports waiting asynchronously for Port Reset (`PR`) to finish.
    resetting_ports: u32,
    /// Monotonic timestamp (ns) when each port's reset was asserted for timeout bounds.
    reset_start_ns: [u64; 32],
    /// Command ring slot indices (`0..63`) reserved by timed-out commands whose
    /// completions have not yet been observed (prevents ring-wrap TRB aliasing).
    reserved_cmd_mask: u64,
    /// Slots whose `Disable Slot` timed out or completed with an error.
    pending_teardowns: [Option<XhciPendingTeardown>; 32],
    /// Timed-out `Enable Slot` commands `(cmd_trb_phys, port_1based)` awaiting late
    /// completion so any allocated slot ID is reclaimed instead of leaked.
    pending_enables: [Option<(u64, u8)>; 16],
    /// Bitmask of late-completed orphaned slot IDs (`bit (slot_id - 1)`) awaiting
    /// process-context `Disable Slot` reclamation.
    orphaned_slots_to_disable: u64,
}

// SAFETY: Access is serialized by `XHCI_RUNTIME` spinlock.
unsafe impl Send for XhciRuntime {}

static XHCI_RUNTIME: Mutex<Option<XhciRuntime>> = Mutex::new(None);
/// Active PCI MSI / MSI-X interrupt allocation for the primary xHCI controller.
static XHCI_MSI_ALLOC: Mutex<Option<block::pcie::MsiAllocation>> = Mutex::new(None);
/// Set once xHCI PCI MSI/MSI-X has been successfully armed.
static XHCI_MSI_ENABLED: AtomicBool = AtomicBool::new(false);
/// Set when an xHCI MSI IRQ could not immediately acquire `XHCI_RUNTIME` and
/// requested deferred draining in process context or on the next timer tick.
static XHCI_MSI_PENDING: AtomicBool = AtomicBool::new(false);
/// Last monotonic timestamp (ns) when xHCI fallback polling ran.
/// Uses wall-clock monotonic time instead of tick count so `NO_HZ_IDLE`
/// never stretches USB HID polling to 100 ms (10 Hz).
static XHCI_LAST_POLL_NS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Fallback poll cadence (ns) when MSI/MSI-X is not available (250 Hz = 4 ms).
const XHCI_FALLBACK_POLL_NS: u64 = 4_000_000;
/// Safety sweep cadence (ns) when MSI/MSI-X is active (62.5 Hz = 16 ms).
const XHCI_MSI_SWEEP_NS: u64 = 16_000_000;
/// Bitmask of root-hub ports (`bit p => port p + 1`) that experienced a runtime
/// hotplug status change and need process-context teardown/re-enumeration.
static XHCI_PORT_CHANGE_MASK: AtomicU32 = AtomicU32::new(0);
/// Set when one or more timed-out `Enable Slot` commands later completed with a
/// slot ID that must be disabled in process context.
static XHCI_ORPHAN_SLOTS_PENDING: AtomicBool = AtomicBool::new(false);

/// Translate USB HID Usage Page 0x07 keyboard usage code into PS/2 Set 1 make code
/// so USB HID keyboards seamlessly feed `/dev/input/event0`.
fn hid_usage_to_ps2_make(usage: u8) -> Option<u8> {
    let make = match usage {
        0x04 => 0x1E,                       // A
        0x05 => 0x30,                       // B
        0x06 => 0x2E,                       // C
        0x07 => 0x20,                       // D
        0x08 => 0x12,                       // E
        0x09 => 0x21,                       // F
        0x0A => 0x22,                       // G
        0x0B => 0x23,                       // H
        0x0C => 0x17,                       // I
        0x0D => 0x24,                       // J
        0x0E => 0x25,                       // K
        0x0F => 0x26,                       // L
        0x10 => 0x32,                       // M
        0x11 => 0x31,                       // N
        0x12 => 0x18,                       // O
        0x13 => 0x19,                       // P
        0x14 => 0x10,                       // Q
        0x15 => 0x13,                       // R
        0x16 => 0x1F,                       // S
        0x17 => 0x14,                       // T
        0x18 => 0x16,                       // U
        0x19 => 0x2F,                       // V
        0x1A => 0x11,                       // W
        0x1B => 0x2D,                       // X
        0x1C => 0x15,                       // Y
        0x1D => 0x2C,                       // Z
        0x1E..=0x27 => usage - 0x1E + 0x02, // 1..0
        0x28 => 0x1C,                       // Enter
        0x29 => 0x01,                       // Esc
        0x2A => 0x0E,                       // Backspace
        0x2B => 0x0F,                       // Tab
        0x2C => 0x39,                       // Space
        0xE0 => 0x1D,                       // Left Ctrl
        0xE1 => 0x2A,                       // Left Shift
        0xE2 => 0x38,                       // Left Alt
        0xE5 => 0x36,                       // Right Shift
        _ => return None,
    };
    Some(make)
}

fn xhci_hid_key_to_evdev(usage: u8, pressed: bool) {
    if let Some(make) = hid_usage_to_ps2_make(usage) {
        let scancode = if pressed { make } else { make | 0x80 };
        kernel_core::evdev::push_ps2_scancode_irq(scancode);
    }
}

fn xhci_hid_mouse_to_evdev(endpoint_key: u16, dx: i8, dy: i8, wheel: i8, buttons: u8) {
    kernel_core::evdev::push_mouse_packet_for_source_irq(
        endpoint_key,
        buttons,
        i16::from(dx),
        i16::from(dy),
        wheel,
    );
}

fn xhci_hid_tablet_to_evdev(endpoint_key: u16, x: u16, y: u16, wheel: i8, buttons: u8) {
    kernel_core::evdev::push_tablet_packet_for_source_irq(endpoint_key, buttons, x, y, wheel);
}

impl XhciHidEndpoint {
    unsafe fn arm_interrupt_in(&mut self, db_va: u64) {
        // Normal TRB (type 1) with IOC (bit 5) | ISP (bit 2) = 0x24.
        let (idx, _) = self.ring.enqueue(
            self.report_phys,
            self.report_len,
            drivers::usb_xhci::TRB_TYPE_NORMAL,
            (1 << 5) | (1 << 2),
        );
        if let Some(trb) = self.ring.entries().get(idx) {
            ptr::write_volatile(self.ring_va.add(idx), *trb);
        }
        let tail = self.ring.entries().len().saturating_sub(1);
        if let Some(link) = self.ring.entries().get(tail) {
            ptr::write_volatile(self.ring_va.add(tail), *link);
        }
        fence(Ordering::SeqCst);
        let db_slot = (db_va + (self.slot_id as u64) * 4) as *mut u32;
        ptr::write_volatile(db_slot, self.dci as u32);
    }
}

impl XhciRuntime {
    unsafe fn enqueue_cmd_and_ring(
        &mut self,
        param: u64,
        status: u32,
        trb_type: u8,
        flags: u32,
    ) -> Option<(usize, u64)> {
        let next_idx = self.cmd_ring.next_enqueue_index();
        if next_idx < 64 && (self.reserved_cmd_mask & (1u64 << next_idx)) != 0 {
            // Next command ring slot is still reserved by an unaccounted timed-out
            // command; refuse to overwrite or alias its TRB address on ring wrap.
            return None;
        }
        let (idx, cmd_trb_phys) = self.cmd_ring.enqueue(param, status, trb_type, flags);
        if let Some(trb) = self.cmd_ring.entries().get(idx) {
            ptr::write_volatile(self.cmd_ring_va.add(idx), *trb);
        }
        // Keep Link TRB synchronized at ring tail
        let tail = self.cmd_ring.entries().len().saturating_sub(1);
        if let Some(link) = self.cmd_ring.entries().get(tail) {
            ptr::write_volatile(self.cmd_ring_va.add(tail), *link);
        }
        fence(Ordering::SeqCst);
        // Doorbell 0 = Host Controller Command Doorbell
        ptr::write_volatile(self.db_va as *mut u32, 0u32);
        Some((idx, cmd_trb_phys))
    }

    fn cmd_phys_to_index(&self, cmd_trb_phys: u64) -> Option<usize> {
        let off = cmd_trb_phys.checked_sub(self.cmd_ring.ring_phys)?;
        if (off & 0xF) != 0 {
            return None;
        }
        let idx = (off / 16) as usize;
        if idx < 63 {
            Some(idx)
        } else {
            None
        }
    }

    unsafe fn handle_cmd_completion_event(&mut self, cmd_trb_phys: u64, cc: u8, slot_id: u8) {
        if cmd_trb_phys == 0 {
            return;
        }
        if let Some(idx) = self.cmd_phys_to_index(cmd_trb_phys) {
            self.reserved_cmd_mask &= !(1u64 << idx);
        }
        // Check timed-out Disable Slot completions: free on success, or retire the
        // command identity (quarantine) on error so ring wrap never aliases it.
        for entry in &mut self.pending_teardowns {
            if let Some(td) = entry.as_mut() {
                if td.disable_cmd_phys == Some(cmd_trb_phys) {
                    if cc == 1 {
                        let done = *td;
                        *entry = None;
                        ptr::write_volatile(self.dcbaa_va.add(done.slot_id as usize), 0u64);
                        fence(Ordering::SeqCst);
                        free_dma_page(done.dev_ctx_phys);
                        free_dma_page(done.ep0_ring_phys);
                        free_dma_page(done.ep1_ring_phys);
                        free_dma_page(done.in_ctx_phys);
                    } else {
                        td.disable_cmd_phys = None;
                    }
                    return;
                }
            }
        }
        // Check timed-out Enable Slot completions: queue any late-allocated slot ID
        // for process-context Disable Slot reclamation so `MaxSlotsEn` never leaks.
        for entry in &mut self.pending_enables {
            if let Some((phys, port_1based)) = *entry {
                if phys == cmd_trb_phys {
                    *entry = None;
                    if cc == 1 && slot_id >= 1 && slot_id <= 64 && slot_id <= self.enabled_slots {
                        self.orphaned_slots_to_disable |= 1u64 << (slot_id - 1);
                        XHCI_ORPHAN_SLOTS_PENDING.store(true, Ordering::Release);
                        if port_1based >= 1 && port_1based <= self.max_ports.min(32) {
                            let port_bit = 1u32 << (port_1based - 1);
                            if (self.enumerating_ports & port_bit) == 0
                                && self.port_slots[(port_1based - 1) as usize].is_none()
                            {
                                XHCI_PORT_CHANGE_MASK.fetch_or(port_bit, Ordering::Release);
                            }
                        }
                        kernel_core::request_soft_progress_from_irq();
                    }
                    return;
                }
            }
        }
    }

    unsafe fn wait_cmd_completion(
        &mut self,
        cmd_idx: usize,
        expected_trb_phys: u64,
    ) -> Option<(u8, u8)> {
        for _ in 0..80_000 {
            let (evs, count) = self.drain_event_ring();
            if count > 0 {
                // Forward any Interrupt-IN Transfer Events for already-armed HID endpoints
                // and reclaim any late-completing deferred teardowns/enables.
                self.process_transfer_events(&evs[..count]);
                for ev in &evs[..count] {
                    if ev.trb_type() == drivers::usb_xhci::TRB_TYPE_CMD_COMPLETION_EVENT
                        && (ev.param & !0xFu64) == expected_trb_phys
                    {
                        return Some((ev.completion_code(), ev.slot_id()));
                    }
                }
            }
            core::hint::spin_loop();
        }
        // Timed out: reserve this command ring slot until its completion arrives so
        // ring wrap cannot overwrite or alias its TRB address.
        if cmd_idx < 64 {
            self.reserved_cmd_mask |= 1u64 << cmd_idx;
        }
        None
    }

    unsafe fn wait_ep0_transfer(&mut self, slot_id: u8) -> Option<u8> {
        for _ in 0..80_000 {
            let (evs, count) = self.drain_event_ring();
            if count > 0 {
                self.process_transfer_events(&evs[..count]);
                for ev in &evs[..count] {
                    let ep_id = ((ev.control >> 16) & 0x1F) as u8;
                    if ev.trb_type() == drivers::usb_xhci::TRB_TYPE_TRANSFER_EVENT
                        && ev.slot_id() == slot_id
                        && ep_id == 1
                    {
                        return Some(ev.completion_code());
                    }
                }
            }
            core::hint::spin_loop();
        }
        None
    }

    /// Drain up to 32 completed Event Ring TRBs into fixed stack storage with zero
    /// heap allocation (safe to call from timer interrupt context).
    unsafe fn drain_event_ring(&mut self) -> ([drivers::usb_xhci::XhciTrb; 32], usize) {
        let mut out = [drivers::usb_xhci::XhciTrb::default(); 32];
        let mut count = 0usize;
        while count < out.len() {
            let trb = ptr::read_volatile(self.evt_ring_va.add(self.evt_dequeue));
            let trb_cycle = (trb.control & 1) != 0;
            if trb_cycle != self.evt_cycle {
                break;
            }
            out[count] = trb;
            count += 1;
            self.events_drained = self.events_drained.saturating_add(1);
            self.evt_dequeue += 1;
            if self.evt_dequeue >= 64 {
                self.evt_dequeue = 0;
                self.evt_cycle = !self.evt_cycle;
            }
        }
        if count > 0 {
            // Update Interrupter 0 ERDP (rt_va + 0x20 + 0x18), clearing EHB (bit 3),
            // and acknowledge IMAN.IP (bit 0, preserving IE bit 1) + USBSTS.EINT (bit 3)
            // so MSI/MSI-X Interrupter 0 cleanly re-arms for the next HID report.
            let erdp = self.evt_ring_phys + (self.evt_dequeue as u64) * 16;
            ptr::write_volatile((self.rt_va + 0x38) as *mut u64, erdp | 0x08);
            ptr::write_volatile((self.rt_va + 0x20) as *mut u32, 0x03);
            ptr::write_volatile((self.op_va + 0x04) as *mut u32, 0x08);
        }
        (out, count)
    }

    /// Issue `Disable Slot` for `slot_id`, require its matching Command Completion
    /// Event before clearing `DCBAA[slot_id]` and reclaiming DMA pages (including any
    /// still-owned Input Context). If the disable times out, retain it bound to its
    /// reserved command TRB address; if it completes with an error or cannot be queued,
    /// quarantine its pages without a command-TRB match so ring wrap cannot alias it.
    unsafe fn disable_slot_and_free(
        &mut self,
        slot_id: u8,
        dev_ctx_phys: u64,
        ep0_ring_phys: u64,
        ep1_ring_phys: u64,
        in_ctx_phys: u64,
    ) {
        let has_pages =
            dev_ctx_phys != 0 || ep0_ring_phys != 0 || ep1_ring_phys != 0 || in_ctx_phys != 0;
        let Some((cmd_idx, cmd_trb_phys)) = self.enqueue_cmd_and_ring(
            0,
            0,
            drivers::usb_xhci::TRB_TYPE_DISABLE_SLOT_CMD,
            (slot_id as u32) << 24,
        ) else {
            if has_pages {
                if let Some(slot) = self.pending_teardowns.iter_mut().find(|s| s.is_none()) {
                    *slot = Some(XhciPendingTeardown {
                        slot_id,
                        disable_cmd_phys: None,
                        dev_ctx_phys,
                        ep0_ring_phys,
                        ep1_ring_phys,
                        in_ctx_phys,
                    });
                }
            }
            return;
        };
        match self.wait_cmd_completion(cmd_idx, cmd_trb_phys) {
            Some((1, _)) => {
                ptr::write_volatile(self.dcbaa_va.add(slot_id as usize), 0u64);
                fence(Ordering::SeqCst);
                free_dma_page(dev_ctx_phys);
                free_dma_page(ep0_ring_phys);
                free_dma_page(ep1_ring_phys);
                free_dma_page(in_ctx_phys);
            }
            Some((_, _)) => {
                // Command completed with an error: retire its command identity
                // (`disable_cmd_phys: None`) so a later wrapped command at the same
                // TRB address can never free this quarantined slot's DMA pages.
                if has_pages {
                    if let Some(slot) = self.pending_teardowns.iter_mut().find(|s| s.is_none()) {
                        *slot = Some(XhciPendingTeardown {
                            slot_id,
                            disable_cmd_phys: None,
                            dev_ctx_phys,
                            ep0_ring_phys,
                            ep1_ring_phys,
                            in_ctx_phys,
                        });
                    }
                }
            }
            None => {
                // Command timed out: `cmd_idx` stays reserved in `reserved_cmd_mask`
                // and `pending_teardowns` waits for `Some(cmd_trb_phys)`.
                if has_pages {
                    if let Some(slot) = self.pending_teardowns.iter_mut().find(|s| s.is_none()) {
                        *slot = Some(XhciPendingTeardown {
                            slot_id,
                            disable_cmd_phys: Some(cmd_trb_phys),
                            dev_ctx_phys,
                            ep0_ring_phys,
                            ep1_ring_phys,
                            in_ctx_phys,
                        });
                    }
                }
            }
        }
    }

    /// Address a connected USB device, issue `SET_CONFIGURATION` + `SET_PROTOCOL(Boot)`
    /// on EP0, configure its HID Interrupt-IN endpoint, and arm transfer TRBs. Unwinds
    /// `Disable Slot` and frees all DMA pages cleanly on any failure path.
    unsafe fn setup_hid_slot(
        &mut self,
        dcbaa_va: *mut u64,
        slot_id: u8,
        port_1based: u8,
        port_speed: u32,
        ctx_size: usize,
    ) -> bool {
        let Some((dev_ctx_phys, _dev_ctx_va)) = alloc_zeroed_dma_page() else {
            self.disable_slot_and_free(slot_id, 0, 0, 0, 0);
            return false;
        };
        let Some((in_ctx_phys, in_ctx_va)) = alloc_zeroed_dma_page() else {
            self.disable_slot_and_free(slot_id, dev_ctx_phys, 0, 0, 0);
            return false;
        };
        let Some((ep0_ring_phys, ep0_ring_va_u8)) = alloc_zeroed_dma_page() else {
            free_dma_page(in_ctx_phys);
            self.disable_slot_and_free(slot_id, dev_ctx_phys, 0, 0, 0);
            return false;
        };
        let Some((ep1_ring_phys, ep1_ring_va_u8)) = alloc_zeroed_dma_page() else {
            free_dma_page(in_ctx_phys);
            self.disable_slot_and_free(slot_id, dev_ctx_phys, ep0_ring_phys, 0, 0);
            return false;
        };
        let (Some(mut ep0_ring), Some(ep1_ring)) = (
            drivers::usb_xhci::XhciRing::new(64, ep0_ring_phys),
            drivers::usb_xhci::XhciRing::new(64, ep1_ring_phys),
        ) else {
            free_dma_page(in_ctx_phys);
            self.disable_slot_and_free(slot_id, dev_ctx_phys, ep0_ring_phys, ep1_ring_phys, 0);
            return false;
        };

        // Install Device Context pointer in DCBAA[slot_id].
        ptr::write_volatile(dcbaa_va.add(slot_id as usize), dev_ctx_phys);

        let ep0_mps: u32 = match port_speed {
            2 => 8,   // Low-Speed
            1 => 8,   // Full-Speed (conservative default EP0 MPS)
            3 => 64,  // High-Speed
            4 => 512, // SuperSpeed
            _ => 8,
        };

        // Build Input Context for Address Device:
        // Index 0: Input Control Context (Add Context Flags = bit 0 Slot | bit 1 EP0 = 0x03)
        // Index 1: Slot Context
        // Index 2: EP0 Context (DCI = 1)
        let icc = in_ctx_va as *mut u32;
        ptr::write_volatile(icc.add(1), 0x0000_0003u32);

        let slot_ctx = in_ctx_va.add(ctx_size) as *mut u32;
        // DW0: Context Entries = 1 (bits 31:27), Speed (bits 23:20)
        ptr::write_volatile(slot_ctx.add(0), (1u32 << 27) | ((port_speed & 0xF) << 20));
        // DW1: Root Hub Port Number (bits 23:16)
        ptr::write_volatile(slot_ctx.add(1), (port_1based as u32) << 16);

        let ep0_ctx = in_ctx_va.add(ctx_size * 2) as *mut u32;
        // DW1: CErr=3 (bits 2:1), EP Type=4 Control (bits 5:3), Max Packet Size (bits 31:16)
        ptr::write_volatile(ep0_ctx.add(1), (3u32 << 1) | (4u32 << 3) | (ep0_mps << 16));
        // DW2..3: TR Dequeue Pointer | DCS=1
        ptr::write_volatile(ep0_ctx.add(2), (ep0_ring_phys as u32) | 1u32);
        ptr::write_volatile(ep0_ctx.add(3), (ep0_ring_phys >> 32) as u32);
        // DW4: Average TRB Length = 8
        ptr::write_volatile(ep0_ctx.add(4), 8u32);

        fence(Ordering::SeqCst);
        let addr_ok = if let Some((addr_idx, addr_cmd_phys)) = self.enqueue_cmd_and_ring(
            in_ctx_phys,
            0,
            drivers::usb_xhci::TRB_TYPE_ADDRESS_DEV_CMD,
            (slot_id as u32) << 24,
        ) {
            matches!(
                self.wait_cmd_completion(addr_idx, addr_cmd_phys),
                Some((1, _))
            )
        } else {
            false
        };
        if !addr_ok {
            // Keep `in_ctx_phys` owned through Disable Slot completion so the controller
            // can never read a recycled page after an Address Device timeout.
            self.disable_slot_and_free(
                slot_id,
                dev_ctx_phys,
                ep0_ring_phys,
                ep1_ring_phys,
                in_ctx_phys,
            );
            return false;
        }

        // Query USB Configuration Descriptor via EP0 GET_DESCRIPTOR(CONFIGURATION=2, idx=0)
        // so we only configure real HID Interrupt-IN endpoints with their declared DCI/MPS/interval.
        let ep0_ring_va = ep0_ring_va_u8 as *mut drivers::usb_xhci::XhciTrb;
        let desc_phys = ep0_ring_phys + 2048;
        let desc_va = ep0_ring_va_u8.add(2048);

        let fetch_desc = |rt: &mut XhciRuntime,
                          ep0_ring: &mut drivers::usb_xhci::XhciRing,
                          desc_type: u8,
                          req_len: u16|
         -> bool {
            ptr::write_bytes(desc_va, 0, req_len as usize);
            let setup_bytes = [
                0x80u8,
                0x06,
                0x00,
                desc_type,
                0x00,
                0x00,
                (req_len & 0xFF) as u8,
                (req_len >> 8) as u8,
            ];
            let setup_pkt = u64::from_le_bytes(setup_bytes);
            // Setup Stage: IDT (bit 6) | TRT=3 IN Data Stage (bits 17:16)
            let (s0, _) = ep0_ring.enqueue(
                setup_pkt,
                8,
                drivers::usb_xhci::TRB_TYPE_SETUP_STAGE,
                (1 << 6) | (3 << 16),
            );
            ptr::write_volatile(ep0_ring_va.add(s0), ep0_ring.entries()[s0]);
            // Data Stage: DIR=IN (bit 16) | ISP (bit 2)
            let (s1, _) = ep0_ring.enqueue(
                desc_phys,
                req_len as u32,
                drivers::usb_xhci::TRB_TYPE_DATA_STAGE,
                (1 << 16) | (1 << 2),
            );
            ptr::write_volatile(ep0_ring_va.add(s1), ep0_ring.entries()[s1]);
            // Status Stage: DIR=OUT (0) | IOC (bit 5)
            let (s2, _) = ep0_ring.enqueue(0, 0, drivers::usb_xhci::TRB_TYPE_STATUS_STAGE, 1 << 5);
            ptr::write_volatile(ep0_ring_va.add(s2), ep0_ring.entries()[s2]);
            fence(Ordering::SeqCst);
            ptr::write_volatile((rt.db_va + (slot_id as u64) * 4) as *mut u32, 1u32);
            matches!(rt.wait_ep0_transfer(slot_id), Some(1 | 13))
        };

        let mut setup_ok = false;
        'setup: {
            let mut is_qemu_tablet = false;
            if fetch_desc(self, &mut ep0_ring, 1, 18) {
                let mut dev_desc = [0u8; 18];
                for (i, slot) in dev_desc.iter_mut().enumerate() {
                    *slot = ptr::read_volatile(desc_va.add(i));
                }
                if let Some(parsed_dev) = drivers::usb_xhci::parse_usb_device_descriptor(&dev_desc)
                {
                    is_qemu_tablet =
                        parsed_dev.vendor_id == 0x0627 && parsed_dev.product_id == 0x0001;
                }
            }
            if !fetch_desc(self, &mut ep0_ring, 2, 9) {
                break 'setup;
            }
            let cfg_len = ptr::read_volatile(desc_va) as usize;
            let cfg_type = ptr::read_volatile(desc_va.add(1));
            if cfg_len < 9 || cfg_type != 2 {
                break 'setup;
            }
            let total_len = u16::from_le_bytes([
                ptr::read_volatile(desc_va.add(2)),
                ptr::read_volatile(desc_va.add(3)),
            ])
            .clamp(9, 256);
            if total_len > 9 && !fetch_desc(self, &mut ep0_ring, 2, total_len) {
                break 'setup;
            }
            let mut desc_buf = [0u8; 256];
            for i in 0..(total_len as usize) {
                desc_buf[i] = ptr::read_volatile(desc_va.add(i));
            }
            let Some(hid_spec) =
                parse_hid_interrupt_in_endpoint(&desc_buf[..total_len as usize], is_qemu_tablet)
            else {
                break 'setup;
            };

            // Send USB SET_CONFIGURATION(hid_spec.config_val) over EP0.
            let set_cfg_pkt = u64::from_le_bytes([
                0x00,
                0x09,
                hid_spec.config_val,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
            ]);
            let (i0, _) = ep0_ring.enqueue(
                set_cfg_pkt,
                8,
                drivers::usb_xhci::TRB_TYPE_SETUP_STAGE,
                1 << 6, // IDT = Immediate Data
            );
            ptr::write_volatile(ep0_ring_va.add(i0), ep0_ring.entries()[i0]);
            let (i1, _) = ep0_ring.enqueue(
                0,
                0,
                drivers::usb_xhci::TRB_TYPE_STATUS_STAGE,
                (1 << 16) | (1 << 5),
            );
            ptr::write_volatile(ep0_ring_va.add(i1), ep0_ring.entries()[i1]);
            fence(Ordering::SeqCst);
            ptr::write_volatile((self.db_va + (slot_id as u64) * 4) as *mut u32, 1u32);
            if self.wait_ep0_transfer(slot_id) != Some(1) {
                break 'setup;
            }

            // USB HID 1.11 §7.2.6: explicitly select Boot Protocol (`wValue = 0`) on
            // boot keyboard/mouse interfaces (`iface_protocol` 1 or 2). QEMU USB tablet
            // (`iface_protocol == 3`) uses Report Protocol directly.
            if hid_spec.iface_protocol != 3 {
                let set_boot_proto_pkt = u64::from_le_bytes([
                    0x21,
                    0x0B,
                    0x00,
                    0x00,
                    hid_spec.iface_num,
                    0x00,
                    0x00,
                    0x00,
                ]);
                let (p0, _) = ep0_ring.enqueue(
                    set_boot_proto_pkt,
                    8,
                    drivers::usb_xhci::TRB_TYPE_SETUP_STAGE,
                    1 << 6,
                );
                ptr::write_volatile(ep0_ring_va.add(p0), ep0_ring.entries()[p0]);
                let (p1, _) = ep0_ring.enqueue(
                    0,
                    0,
                    drivers::usb_xhci::TRB_TYPE_STATUS_STAGE,
                    (1 << 16) | (1 << 5),
                );
                ptr::write_volatile(ep0_ring_va.add(p1), ep0_ring.entries()[p1]);
                fence(Ordering::SeqCst);
                ptr::write_volatile((self.db_va + (slot_id as u64) * 4) as *mut u32, 1u32);
                if self.wait_ep0_transfer(slot_id) != Some(1) {
                    break 'setup;
                }
            }

            // Build Input Context for Configure Endpoint using the descriptor-declared DCI/MPS/interval.
            let dci = hid_spec.dci;
            let mps = hid_spec.max_packet_size as u32;
            let xhci_interval = usb_interval_to_xhci(port_speed, hid_spec.b_interval);
            ptr::write_bytes(in_ctx_va, 0, 4096);
            ptr::write_volatile(icc.add(1), 1u32 | (1u32 << dci));
            ptr::write_volatile(
                slot_ctx.add(0),
                ((dci as u32) << 27) | ((port_speed & 0xF) << 20),
            );
            ptr::write_volatile(slot_ctx.add(1), (port_1based as u32) << 16);

            let ep_ctx = in_ctx_va.add(ctx_size * (1 + dci as usize)) as *mut u32;
            ptr::write_volatile(ep_ctx.add(0), xhci_interval << 16);
            ptr::write_volatile(ep_ctx.add(1), (3u32 << 1) | (7u32 << 3) | (mps << 16));
            ptr::write_volatile(ep_ctx.add(2), (ep1_ring_phys as u32) | 1u32);
            ptr::write_volatile(ep_ctx.add(3), (ep1_ring_phys >> 32) as u32);
            ptr::write_volatile(ep_ctx.add(4), mps | (mps << 16));

            fence(Ordering::SeqCst);
            let Some((cfg_idx, cfg_cmd_phys)) = self.enqueue_cmd_and_ring(
                in_ctx_phys,
                0,
                drivers::usb_xhci::TRB_TYPE_CONFIGURE_EP_CMD,
                (slot_id as u32) << 24,
            ) else {
                break 'setup;
            };
            if !matches!(
                self.wait_cmd_completion(cfg_idx, cfg_cmd_phys),
                Some((1, _))
            ) {
                break 'setup;
            }

            if self.hid_endpoints.try_reserve(1).is_err() {
                break 'setup;
            }
            let mut hid_ep = XhciHidEndpoint {
                slot_id,
                port_1based,
                dci,
                iface_protocol: hid_spec.iface_protocol,
                ring: ep1_ring,
                ring_va: ep1_ring_va_u8 as *mut drivers::usb_xhci::XhciTrb,
                report_phys: ep1_ring_phys + 2048,
                report_va: ep1_ring_va_u8.add(2048),
                report_len: mps,
            };
            hid_ep.arm_interrupt_in(self.db_va);
            if hid_spec.iface_protocol == 3 {
                kernel_core::evdev::set_abs_tablet_attached(true);
            }
            self.hid_endpoints.push(hid_ep);
            let port_idx = (port_1based as usize).saturating_sub(1);
            if port_idx < self.port_slots.len() {
                self.port_slots[port_idx] = Some(XhciPortSlot {
                    slot_id,
                    dev_ctx_phys,
                    ep0_ring_phys,
                    ep1_ring_phys,
                });
            }
            setup_ok = true;
        }

        if setup_ok {
            // Configure Endpoint completed with a matching Command Completion Event, so
            // hardware is done reading the Input Context.
            free_dma_page(in_ctx_phys);
        } else {
            // Keep `in_ctx_phys` owned across Disable Slot completion in case Configure
            // Endpoint timed out and the controller is still reading it.
            self.disable_slot_and_free(
                slot_id,
                dev_ctx_phys,
                ep0_ring_phys,
                ep1_ring_phys,
                in_ctx_phys,
            );
        }
        setup_ok
    }

    /// Reset a connected root-hub port (`port_1based`), wait for Port Reset (`PR`) to
    /// finish and Port Enabled (`PED`) to assert, allocate an xHCI device slot, and
    /// configure its HID Interrupt-IN endpoint if it is a boot HID device.
    unsafe fn enumerate_connected_port(&mut self, port_1based: u8) -> (bool, bool) {
        const PORT_RESET_TIMEOUT_NS: u64 = 250_000_000;
        let port_idx = port_1based.saturating_sub(1) as usize;
        let port_bit = 1u32 << (port_idx as u32);
        self.enumerating_ports |= port_bit;
        self.pending_port_changes &= !port_bit;
        let port = port_idx as u64;
        let portsc_ptr = (self.op_va + 0x400 + port * 0x10) as *mut u32;
        let mut result = (false, false);
        let portsc = ptr::read_volatile(portsc_ptr);
        if (portsc & 0x01) == 0 {
            self.resetting_ports &= !port_bit;
        } else {
            let was_resetting = (self.resetting_ports & port_bit) != 0;
            if !was_resetting {
                // Reset connected port (PR = bit 4) while preserving PP (bit 9).
                if port_idx < self.reset_start_ns.len() {
                    self.reset_start_ns[port_idx] = kernel_core::time::monotonic_ns();
                }
                ptr::write_volatile(portsc_ptr, (portsc & 0x0000_0200) | (1 << 4));
                for _ in 0..50_000 {
                    if (ptr::read_volatile(portsc_ptr) & (1 << 4)) == 0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
            let post_portsc = ptr::read_volatile(portsc_ptr);
            if (post_portsc & (1 << 4)) != 0 {
                // PR is still asserted (slow USB2 reset): defer Enable Slot / Address
                // Device until the reset-completion PRC event arrives, bounded by a real
                // monotonic timeout so a stuck port does not loop indefinitely.
                let elapsed = if port_idx < self.reset_start_ns.len() {
                    kernel_core::time::monotonic_ns().saturating_sub(self.reset_start_ns[port_idx])
                } else {
                    PORT_RESET_TIMEOUT_NS
                };
                if elapsed < PORT_RESET_TIMEOUT_NS {
                    self.resetting_ports |= port_bit;
                } else {
                    self.resetting_ports &= !port_bit;
                }
            } else {
                self.resetting_ports &= !port_bit;
                // Clear W1C port-reset/connect change bits while preserving PP (bit 9).
                if (post_portsc & 0x00FE_0000) != 0 {
                    ptr::write_volatile(
                        portsc_ptr,
                        (post_portsc & 0x0000_0200) | (post_portsc & 0x00FE_0000),
                    );
                }
                // Require BOTH CCS (bit 0) and PED (bit 1) before allocating/addressing a slot.
                if (post_portsc & 0x03) == 0x03 {
                    let speed = (post_portsc >> 10) & 0xF;
                    if let Some((enable_idx, enable_cmd_phys)) = self.enqueue_cmd_and_ring(
                        0,
                        0,
                        drivers::usb_xhci::TRB_TYPE_ENABLE_SLOT_CMD,
                        0,
                    ) {
                        match self.wait_cmd_completion(enable_idx, enable_cmd_phys) {
                            Some((cc, slot_id)) => {
                                if cc == 1 && slot_id > 0 && slot_id <= self.enabled_slots {
                                    let configured = self.setup_hid_slot(
                                        self.dcbaa_va,
                                        slot_id,
                                        port_1based,
                                        speed,
                                        self.ctx_size,
                                    );
                                    result = (configured, configured);
                                }
                            }
                            None => {
                                // Track timed-out Enable Slot so a late completion is
                                // accounted for and reclaimed instead of leaking a slot ID.
                                if let Some(slot) =
                                    self.pending_enables.iter_mut().find(|s| s.is_none())
                                {
                                    *slot = Some((enable_cmd_phys, port_1based));
                                }
                            }
                        }
                    }
                }
            }
        }
        self.enumerating_ports &= !port_bit;
        if (self.pending_port_changes & port_bit) != 0 {
            self.pending_port_changes &= !port_bit;
            XHCI_PORT_CHANGE_MASK.fetch_or(port_bit, Ordering::Release);
            kernel_core::request_soft_progress_from_irq();
        }
        result
    }

    /// Retire all active HID endpoints on disconnected root-hub `port_1based` and
    /// release any keyboard modifiers/keys and mouse buttons held on those slots.
    fn retire_disconnected_port(&mut self, port_1based: u8) {
        let mut retired_slots = [0u8; 16];
        let mut retired_len = 0usize;
        self.hid_endpoints.retain(|ep| {
            if ep.port_1based == port_1based {
                if !retired_slots[..retired_len].contains(&ep.slot_id)
                    && retired_len < retired_slots.len()
                {
                    retired_slots[retired_len] = ep.slot_id;
                    retired_len += 1;
                }
                false
            } else {
                true
            }
        });
        for &slot_id in &retired_slots[..retired_len] {
            drivers::usb_xhci::disconnect_hid_keyboard_slot(slot_id);
            kernel_core::evdev::disconnect_mouse_slot_irq(slot_id);
        }
        let has_tablet = self.hid_endpoints.iter().any(|ep| ep.iface_protocol == 3);
        kernel_core::evdev::set_abs_tablet_attached(has_tablet);
    }

    unsafe fn process_transfer_events(&mut self, evs: &[drivers::usb_xhci::XhciTrb]) {
        for ev in evs {
            let trb_type = ev.trb_type();
            if trb_type == drivers::usb_xhci::TRB_TYPE_CMD_COMPLETION_EVENT {
                self.handle_cmd_completion_event(
                    ev.param & !0xFu64,
                    ev.completion_code(),
                    ev.slot_id(),
                );
                continue;
            }
            if trb_type == drivers::usb_xhci::TRB_TYPE_PORT_STATUS_CHANGE {
                let port_1based = ((ev.param >> 24) & 0xFF) as u8;
                let max_p = self.max_ports.min(32);
                if port_1based >= 1 && port_1based <= max_p {
                    let portsc_ptr =
                        (self.op_va + 0x400 + ((port_1based - 1) as u64) * 0x10) as *mut u32;
                    let portsc = ptr::read_volatile(portsc_ptr);
                    // Acknowledge W1C status-change bits (CSC/PEC/WRC/OCC/PRC/PLC/CEC = 0x00FE_0000)
                    // while preserving PP (bit 9) and avoiding PED/PR side effects.
                    let ack = (portsc & 0x0000_0200) | (portsc & 0x00FE_0000);
                    if (portsc & 0x00FE_0000) != 0 {
                        ptr::write_volatile(portsc_ptr, ack);
                    }
                    let port_bit = 1u32 << (port_1based - 1);
                    if (portsc & 0x01) == 0 {
                        // Immediately stop polling and release held keys/buttons; also
                        // schedule deferred Disable Slot + DMA reclamation in process context.
                        self.resetting_ports &= !port_bit;
                        self.retire_disconnected_port(port_1based);
                        if (self.enumerating_ports & port_bit) != 0 {
                            self.pending_port_changes |= port_bit;
                        } else if self.port_slots[(port_1based - 1) as usize].is_some() {
                            XHCI_PORT_CHANGE_MASK.fetch_or(port_bit, Ordering::Release);
                            kernel_core::request_soft_progress_from_irq();
                        }
                    } else {
                        let csc = (portsc & (1 << 17)) != 0;
                        let reset_done = (self.resetting_ports & port_bit) != 0
                            && (portsc & (1 << 4)) == 0
                            && (portsc & (1 << 21)) != 0;
                        if csc || reset_done {
                            // Real Connect Status Change (CSC) or completion of a deferred
                            // port reset: preserve during active enumeration or queue now;
                            // spurious PRC events on already-enumerated ports are ignored.
                            if (self.enumerating_ports & port_bit) != 0 {
                                self.pending_port_changes |= port_bit;
                            } else {
                                XHCI_PORT_CHANGE_MASK.fetch_or(port_bit, Ordering::Release);
                                kernel_core::request_soft_progress_from_irq();
                            }
                        }
                    }
                }
                continue;
            }
            if trb_type != drivers::usb_xhci::TRB_TYPE_TRANSFER_EVENT {
                continue;
            }
            let slot_id = ev.slot_id();
            let ep_id = ((ev.control >> 16) & 0x1F) as u8;
            let cc = ev.completion_code();
            let residue = ev.status & 0x00FF_FFFF;
            let db_va = self.db_va;
            let mut disconnected_port: Option<u8> = None;
            if let Some(ep) = self
                .hid_endpoints
                .iter_mut()
                .find(|e| e.slot_id == slot_id && e.dci == ep_id)
            {
                if cc == 1 || cc == 13 {
                    let mut report = [0u8; 64];
                    let transferred =
                        (ep.report_len.saturating_sub(residue) as usize).min(report.len());
                    for (i, b) in report.iter_mut().take(transferred).enumerate() {
                        *b = ptr::read_volatile(ep.report_va.add(i));
                    }
                    let ep_key = ((ep.slot_id as u16) << 8) | (ep.dci as u16);
                    if ep.iface_protocol == 1 {
                        let _ = drivers::usb_xhci::dispatch_hid_keyboard_report_for(
                            ep_key,
                            &report[..transferred],
                        );
                    } else if ep.iface_protocol == 2 {
                        let _ = drivers::usb_xhci::dispatch_hid_mouse_report_for(
                            ep_key,
                            &report[..transferred],
                        );
                    } else if ep.iface_protocol == 3 {
                        let _ = drivers::usb_xhci::dispatch_hid_tablet_report_for(
                            ep_key,
                            &report[..transferred],
                        );
                    }
                    // Re-arm the Interrupt-IN TRB so the next HID key/mouse packet is delivered.
                    ep.arm_interrupt_in(db_va);
                } else {
                    let p = ep.port_1based;
                    let still_connected = p >= 1
                        && p <= self.max_ports.min(32)
                        && (ptr::read_volatile(
                            (self.op_va + 0x400 + ((p - 1) as u64) * 0x10) as *const u32,
                        ) & 0x01)
                            != 0;
                    if still_connected {
                        ep.arm_interrupt_in(db_va);
                    } else {
                        disconnected_port = Some(p);
                    }
                }
            }
            if let Some(port_1based) = disconnected_port {
                self.retire_disconnected_port(port_1based);
                if self.port_slots[(port_1based - 1) as usize].is_some() {
                    XHCI_PORT_CHANGE_MASK.fetch_or(1u32 << (port_1based - 1), Ordering::Release);
                    kernel_core::request_soft_progress_from_irq();
                }
            }
        }
    }
}

/// Initialize the first discovered xHCI USB 3.x host controller in MMIO operational mode,
/// scan root-hub ports, reset connected devices, configure HID Interrupt-IN endpoints,
/// and wire HID-to-evdev forwarding. Refuses bus mastering when IOMMU isolation requires it.
pub fn init_xhci_hw(iommu_required: bool) -> Option<XhciRuntimeSummary> {
    drivers::usb_xhci::register_hid_evdev_forwarders(
        xhci_hid_key_to_evdev,
        xhci_hid_mouse_to_evdev,
    );
    drivers::usb_xhci::register_hid_tablet_forwarder(xhci_hid_tablet_to_evdev);
    if !raw_pci_dma_permitted(iommu_required) {
        return None;
    }
    let controllers = drivers::usb_xhci::xhci_controllers();
    let ctrl = controllers.first().copied()?;
    let xhci_bdf = block::pcie::PciBdf::new(0, ctrl.bus, ctrl.device, ctrl.function);
    let bar = block::pcie::probe_mmio_bar(xhci_bdf, 0)?;
    if ctrl.mmio_base != bar.phys_base {
        return None;
    }
    let window = mm::memory::checked_device_mmio_window(
        bar.phys_base,
        bar.size,
        0,
        bar.size,
        0x20,
        0x1_0000,
    )?;
    let bar_off = window.in_page;
    let mapped_len = window.map_len as u64;
    let mut fa = mm::FrameAllocator::new();
    unsafe {
        mm::map_mmio(
            VirtAddr::new(XHCI_MMIO_VIRT_BASE),
            window.page,
            window.map_len,
            &mut fa,
        )
        .ok()?;
    }
    let cap_va = XHCI_MMIO_VIRT_BASE + bar_off;

    let (dcbaa_phys, dcbaa_va_u8) = alloc_zeroed_dma_page()?;
    let (cmd_phys, cmd_va_u8) = alloc_zeroed_dma_page()?;
    let (evt_phys, evt_va_u8) = alloc_zeroed_dma_page()?;
    let (erst_phys, erst_va_u8) = alloc_zeroed_dma_page()?;

    let preprobed_msix = block::pcie::preprobe_msix_bar(xhci_bdf);

    pci_enable_command_bits(ctrl.bus, ctrl.device, ctrl.function, 0x0006);
    let mut bm_guard = BusMasterRollbackGuard::new(ctrl.bus, ctrl.device, ctrl.function);

    unsafe {
        // Read CAPLENGTH (bits 0..7) and HCIVERSION (bits 16..31) via 32-bit aligned MMIO read.
        let cap0 = ptr::read_volatile(cap_va as *const u32);
        let cap_len = (cap0 & 0xFF) as u64;
        let hci_version = ((cap0 >> 16) & 0xFFFF) as u16;
        let hcsparams1 = ptr::read_volatile((cap_va + 0x04) as *const u32);
        let hcsparams2 = ptr::read_volatile((cap_va + 0x08) as *const u32);
        let hccparams1 = ptr::read_volatile((cap_va + 0x10) as *const u32);
        let ctx_size: usize = if (hccparams1 & (1 << 2)) != 0 { 64 } else { 32 };
        let max_slots = (hcsparams1 & 0xFF) as u8;
        let max_ports = ((hcsparams1 >> 24) & 0xFF) as u8;
        let max_scratchpads =
            ((((hcsparams2 >> 21) & 0x1F) << 5) | ((hcsparams2 >> 27) & 0x1F)) as usize;
        let dboff = (ptr::read_volatile((cap_va + 0x14) as *const u32) & !0x3) as u64;
        let rtsoff = (ptr::read_volatile((cap_va + 0x18) as *const u32) & !0x1F) as u64;

        // Validate all derived MMIO register offsets stay strictly within the actual BAR mapping.
        let ports_checked = (max_ports.min(32) as u64) * 0x10;
        let doorbells_checked = ((max_slots.min(32) as u64) + 1) * 4;
        if cap_len < 0x20
            // CRCR and DCBAAP are accessed through 64-bit volatile stores.
            || cap_len & 7 != 0
            || max_slots == 0
            || bar_off
                .checked_add(cap_len)?
                .checked_add(0x400)?
                .checked_add(ports_checked)?
                > mapped_len
            || bar_off.checked_add(rtsoff)?.checked_add(0x40)? > mapped_len
            || bar_off.checked_add(dboff)?.checked_add(doorbells_checked)? > mapped_len
        {
            return None;
        }

        let op_va = cap_va + cap_len;
        let rt_va = cap_va + rtsoff;
        let db_va = cap_va + dboff;

        // 1. Halt controller (USBCMD.RS = 0)
        let cmd = ptr::read_volatile(op_va as *const u32);
        ptr::write_volatile(op_va as *mut u32, cmd & !1u32);
        for _ in 0..100_000 {
            if (ptr::read_volatile((op_va + 0x04) as *const u32) & 1) != 0 {
                break; // USBSTS.HCH == 1
            }
            core::hint::spin_loop();
        }

        // 2. Host Controller Reset (USBCMD.HCRST = 1)
        ptr::write_volatile(op_va as *mut u32, 0x02);
        for _ in 0..200_000 {
            let cmd_r = ptr::read_volatile(op_va as *const u32);
            let sts_r = ptr::read_volatile((op_va + 0x04) as *const u32);
            if (cmd_r & 0x02) == 0 && (sts_r & (1 << 11)) == 0 {
                break; // HCRST cleared and CNR == 0
            }
            core::hint::spin_loop();
        }

        // 3. Provision Scratchpad Buffer Array (xHCI §4.20) when advertised in HCSPARAMS2,
        // then program CONFIG (MaxSlotsEn), DCBAAP, CRCR, Interrupter 0 ERST.
        if max_scratchpads > 0 {
            let pagesize_reg = ptr::read_volatile((op_va + 0x08) as *const u32);
            if (pagesize_reg & 1) == 0 || max_scratchpads > 512 {
                free_dma_page(dcbaa_phys);
                free_dma_page(cmd_phys);
                free_dma_page(evt_phys);
                free_dma_page(erst_phys);
                return None;
            }
            let Some((sp_arr_phys, sp_arr_va_u8)) = alloc_zeroed_dma_page() else {
                free_dma_page(dcbaa_phys);
                free_dma_page(cmd_phys);
                free_dma_page(evt_phys);
                free_dma_page(erst_phys);
                return None;
            };
            let sp_arr_va = sp_arr_va_u8 as *mut u64;
            let mut alloc_ok = true;
            for i in 0..max_scratchpads {
                if let Some((buf_phys, _)) = alloc_zeroed_dma_page() {
                    ptr::write_volatile(sp_arr_va.add(i), buf_phys);
                } else {
                    for j in 0..i {
                        free_dma_page(ptr::read_volatile(sp_arr_va.add(j)));
                    }
                    alloc_ok = false;
                    break;
                }
            }
            if !alloc_ok {
                free_dma_page(sp_arr_phys);
                free_dma_page(dcbaa_phys);
                free_dma_page(cmd_phys);
                free_dma_page(evt_phys);
                free_dma_page(erst_phys);
                return None;
            }
            ptr::write_volatile(dcbaa_va_u8 as *mut u64, sp_arr_phys);
            fence(Ordering::SeqCst);
        }
        let enabled_slots = max_slots.min(32).max(1);
        ptr::write_volatile((op_va + 0x38) as *mut u32, enabled_slots as u32);
        ptr::write_volatile((op_va + 0x30) as *mut u64, dcbaa_phys);
        ptr::write_volatile((op_va + 0x18) as *mut u64, cmd_phys | 1u64); // RCS = 1

        let erst = erst_va_u8 as *mut XhciErstEntry;
        ptr::write_volatile(
            erst,
            XhciErstEntry {
                ring_base: evt_phys,
                ring_size: 64,
                reserved: 0,
            },
        );
        // Interrupter 0 registers at rt_va + 0x20: ERSTSZ (+0x28), ERSTBA (+0x30), ERDP (+0x38)
        ptr::write_volatile((rt_va + 0x28) as *mut u32, 1u32);
        ptr::write_volatile((rt_va + 0x38) as *mut u64, evt_phys);
        ptr::write_volatile((rt_va + 0x30) as *mut u64, erst_phys);
        // Enable Interrupter 0 (IMAN +0x20 bit 1 = IE)
        ptr::write_volatile((rt_va + 0x20) as *mut u32, 0x02);

        // 4. Start xHCI controller (USBCMD.RS = 1 | INTE = 4)
        ptr::write_volatile(op_va as *mut u32, 0x05);
        for _ in 0..100_000 {
            if (ptr::read_volatile((op_va + 0x04) as *const u32) & 1) == 0 {
                break;
            }
            core::hint::spin_loop();
        }

        let dcbaa_va = dcbaa_va_u8 as *mut u64;
        let cmd_ring = drivers::usb_xhci::XhciRing::new(64, cmd_phys)?;
        let mut rt = XhciRuntime {
            op_va,
            rt_va,
            db_va,
            dcbaa_va,
            ctx_size,
            enabled_slots,
            max_ports,
            cmd_ring,
            cmd_ring_va: cmd_va_u8 as *mut drivers::usb_xhci::XhciTrb,
            evt_ring_phys: evt_phys,
            evt_ring_va: evt_va_u8 as *const drivers::usb_xhci::XhciTrb,
            evt_dequeue: 0,
            evt_cycle: true,
            events_drained: 0,
            hid_endpoints: Vec::new(),
            port_slots: [None; 32],
            enumerating_ports: 0,
            pending_port_changes: 0,
            resetting_ports: 0,
            reset_start_ns: [0; 32],
            reserved_cmd_mask: 0,
            pending_teardowns: [None; 32],
            pending_enables: [None; 16],
            orphaned_slots_to_disable: 0,
        };

        // Reset runtime hotplug flags BEFORE scanning root-hub ports so any real
        // connect change arriving on an already-scanned port while a later port is
        // enumerating is preserved and processed once the runtime is published.
        XHCI_PORT_CHANGE_MASK.store(0, Ordering::Release);
        XHCI_ORPHAN_SLOTS_PENDING.store(false, Ordering::Release);

        // 5. Scan root-hub PORTSC registers (op_va + 0x400 + port * 0x10)
        let mut connected_ports = 0u8;
        let mut slots_enabled = 0u8;
        let mut hid_endpoints_configured = 0u8;
        for port in 0..(max_ports.min(32) as u64) {
            let portsc_ptr = (op_va + 0x400 + port * 0x10) as *mut u32;
            let portsc = ptr::read_volatile(portsc_ptr);
            if (portsc & 0x01) != 0 {
                // CCS (Current Connect Status) == 1
                XHCI_PORT_CHANGE_MASK.fetch_and(!(1u32 << (port as u32)), Ordering::AcqRel);
                connected_ports = connected_ports.saturating_add(1);
                let (slot_ok, hid_ok) = rt.enumerate_connected_port((port + 1) as u8);
                if slot_ok {
                    slots_enabled = slots_enabled.saturating_add(1);
                }
                if hid_ok {
                    hid_endpoints_configured = hid_endpoints_configured.saturating_add(1);
                }
            }
        }

        // Drain any initial Port Status Change events and process any early HID reports.
        let (init_evs, init_count) = rt.drain_event_ring();
        if init_count > 0 {
            rt.process_transfer_events(&init_evs[..init_count]);
        }
        bm_guard.disarm();
        *XHCI_RUNTIME.lock() = Some(rt);

        // Arm PCI MSI-X / MSI for xHCI Interrupter 0 so USB HID tablet & keyboard
        // reports wake evdev/X11 immediately (< 1 ms) instead of waiting on timer ticks.
        let bar0_mapped = Some((window.page.as_u64(), XHCI_MMIO_VIRT_BASE, window.map_len));
        match block::pcie::enable_device_msi(
            xhci_bdf,
            Some(xhci_msi_irq_handler),
            bar0_mapped,
            preprobed_msix,
        ) {
            Ok(mut alloc) => {
                alloc.commit_mmio();
                let vec = alloc.vector();
                let mode = alloc.mode();
                *XHCI_MSI_ALLOC.lock() = Some(alloc);
                XHCI_MSI_ENABLED.store(true, Ordering::Release);
                klog_always!(
                    "      ✓ xHCI {:?} armed @ {:02x}:{:02x}.{} (vector=0x{:02x})",
                    mode,
                    ctrl.bus,
                    ctrl.device,
                    ctrl.function,
                    vec
                );
            }
            Err(_) => {
                XHCI_MSI_ENABLED.store(false, Ordering::Release);
            }
        }

        if XHCI_PORT_CHANGE_MASK.load(Ordering::Acquire) != 0
            || XHCI_ORPHAN_SLOTS_PENDING.load(Ordering::Acquire)
        {
            kernel_core::request_soft_progress_from_irq();
        }

        Some(XhciRuntimeSummary {
            hci_version,
            max_slots,
            max_ports,
            connected_ports,
            slots_enabled,
            hid_endpoints_configured,
        })
    }
}

/// Process-context xHCI root-hub hotplug handler: retires stale endpoints and
/// re-enumerates reconnected USB HID devices safely outside IRQ context.
pub fn poll_xhci_hotplug_deferred() {
    let mask = XHCI_PORT_CHANGE_MASK.swap(0, Ordering::AcqRel);
    let has_orphans = XHCI_ORPHAN_SLOTS_PENDING.swap(false, Ordering::AcqRel);
    if mask == 0 && !has_orphans {
        return;
    }
    let Some(mut guard) = XHCI_RUNTIME.try_lock() else {
        if mask != 0 {
            XHCI_PORT_CHANGE_MASK.fetch_or(mask, Ordering::Release);
        }
        if has_orphans {
            XHCI_ORPHAN_SLOTS_PENDING.store(true, Ordering::Release);
        }
        kernel_core::request_soft_progress_from_irq();
        return;
    };
    let Some(rt) = guard.as_mut() else {
        return;
    };
    // Reclaim any late-completed Enable Slot IDs first so MaxSlotsEn stays available.
    if has_orphans || rt.orphaned_slots_to_disable != 0 {
        let mut orphans = core::mem::take(&mut rt.orphaned_slots_to_disable);
        while orphans != 0 {
            let tz = orphans.trailing_zeros() as u8;
            orphans &= orphans - 1;
            let slot_id = tz + 1;
            unsafe {
                rt.disable_slot_and_free(slot_id, 0, 0, 0, 0);
            }
        }
    }
    let max_p = rt.max_ports.min(32);
    for port in 0..max_p {
        if (mask & (1u32 << port)) == 0 {
            continue;
        }
        let port_1based = port + 1;
        rt.retire_disconnected_port(port_1based);
        if let Some(old_slot) = rt.port_slots[port as usize].take() {
            unsafe {
                rt.disable_slot_and_free(
                    old_slot.slot_id,
                    old_slot.dev_ctx_phys,
                    old_slot.ep0_ring_phys,
                    old_slot.ep1_ring_phys,
                    0,
                );
            }
        }
        unsafe {
            let _ = rt.enumerate_connected_port(port_1based);
        }
    }
}

/// Hardware MSI / MSI-X interrupt handler for xHCI Interrupter 0.
///
/// Runs in hardware IRQ context with IF=0 and performs zero heap allocations:
/// drains completed Event Ring TRBs immediately under `try_lock()`, or sets
/// `XHCI_MSI_PENDING` for immediate process-context draining on contention.
fn xhci_msi_irq_handler(_vector: u8) {
    let Some(mut guard) = XHCI_RUNTIME.try_lock() else {
        XHCI_MSI_PENDING.store(true, Ordering::Release);
        kernel_core::request_soft_progress_from_irq();
        kernel_core::request_resched_from_irq();
        return;
    };
    let Some(rt) = guard.as_mut() else {
        return;
    };
    unsafe {
        let (evs, count) = rt.drain_event_ring();
        if count > 0 {
            rt.process_transfer_events(&evs[..count]);
        } else {
            // Re-arm Interrupter 0 even if an edge IRQ arrived with an already-drained ring.
            ptr::write_volatile((rt.rt_va + 0x20) as *mut u32, 0x03);
            ptr::write_volatile((rt.op_va + 0x04) as *mut u32, 0x08);
        }
    }
    XHCI_LAST_POLL_NS.store(kernel_core::time::monotonic_ns(), Ordering::Relaxed);
}

/// Non-blocking timer-tick fallback draining xHCI Event Ring completions and
/// dispatching completed USB HID Interrupt-IN reports into `/dev/input/event0`
/// & `/dev/input/event1`.
///
/// Gated by monotonic wall-clock time (`4 ms` without MSI, `16 ms` safety sweep
/// with MSI) rather than tick counts so `NO_HZ_IDLE` never degrades pointer
/// responsiveness to 100 ms (10 Hz).
pub fn poll_xhci_events_tick() {
    let forced = XHCI_MSI_PENDING.swap(false, Ordering::AcqRel);
    let now_ns = kernel_core::time::monotonic_ns();
    if !forced {
        let interval_ns = if XHCI_MSI_ENABLED.load(Ordering::Acquire) {
            XHCI_MSI_SWEEP_NS
        } else {
            XHCI_FALLBACK_POLL_NS
        };
        let last_ns = XHCI_LAST_POLL_NS.load(Ordering::Relaxed);
        if last_ns != 0 && now_ns.saturating_sub(last_ns) < interval_ns {
            return;
        }
    }
    let Some(mut guard) = XHCI_RUNTIME.try_lock() else {
        if forced {
            XHCI_MSI_PENDING.store(true, Ordering::Release);
        }
        return;
    };
    let Some(rt) = guard.as_mut() else {
        return;
    };
    XHCI_LAST_POLL_NS.store(now_ns, Ordering::Relaxed);
    unsafe {
        let (evs, count) = rt.drain_event_ring();
        if count > 0 {
            rt.process_transfer_events(&evs[..count]);
        }
    }
}

// ============================================================================
// 4. VirtIO-FS PCI `requestq0` Hardware DMA Transport & VirtIO-vsock Config
// ============================================================================

const VFS_QUEUE_SIZE: u16 = 16;
const VFS_DMA_BUF_PAGES: usize = 16; // 64 KiB request/response bounce buffers
const VFS_DMA_BUF_BYTES: usize = VFS_DMA_BUF_PAGES * 4096;

// Four independent pairs per mount. Keep one available for RELEASE on close.
// FORGET uses 16 disjoint slots in the unused gap between avail and used.
const FUSE_SLOTS: usize = 4;
const FORGET_STRIDE: usize = 64;
const FUSE_CLEANUP_CAP: usize = 256;
const FUSE_SPIN_TIMEOUT_MS: u64 = 500;
const FUSE_SPIN_MAX_POLLS: u32 = 4_000_000;
const _: () = assert!(VFS_QUEUE_SIZE as usize == virtio_inflight::RING_SIZE);
const _: () = assert!(512 + core::mem::size_of::<VringAvail>() + 2 <= 1024);
const _: () = assert!(1024 + VFS_QUEUE_SIZE as usize * FORGET_STRIDE <= 2048);

static FS_HW: [spin::Once<Arc<VirtioFsPciTransport>>; VIRTIO_FS_MAX_DEVICES] =
    [const { spin::Once::new() }; VIRTIO_FS_MAX_DEVICES];
static FS_HW_ACTIVE: AtomicBool = AtomicBool::new(false);

struct VirtioFsPciInner {
    bdf: (u8, u8, u8),
    common_va: u64,
    notify_va: u64,
    notify_off_mul: u32,
    hiprio_queue_notify_off: u16,
    hiprio_ring_va: *mut u8,
    hiprio_avail_idx: u16,
    forget_phys: u64,
    forget_va: *mut u8,
    forgets: InFlight<{ VFS_QUEUE_SIZE as usize }, 1>,
    pending_forgets: CleanupQueue<48, FUSE_CLEANUP_CAP>,
    pending_releases: CleanupQueue<64, FUSE_CLEANUP_CAP>,
    late: [Option<drivers::virtio_fs::FuseInHeader>; FUSE_SLOTS],
    in_flight_fh: [Option<u64>; FUSE_SLOTS],
    in_flight_nodeid: [Option<u64>; FUSE_SLOTS],
    queue_notify_off: u16,
    ring_va: *mut u8,
    req_phys: u64,
    req_va: *mut u8,
    resp_phys: u64,
    resp_va: *mut u8,
    avail_idx: u16,
    requests: InFlight<FUSE_SLOTS, 2>,
    poisoned: bool,
}

// SAFETY: Access is serialized by `VirtioFsPciTransport::inner` spinlock.
unsafe impl Send for VirtioFsPciInner {}

impl VirtioFsPciInner {
    unsafe fn quiesce_and_poison(&mut self) {
        self.poisoned = true;
        ptr::write_volatile((self.common_va + 0x16) as *mut u16, 0u16);
        ptr::write_volatile((self.common_va + 0x1C) as *mut u16, 0u16);
        ptr::write_volatile((self.common_va + 0x16) as *mut u16, 1u16);
        ptr::write_volatile((self.common_va + 0x1C) as *mut u16, 0u16);
        ptr::write_volatile((self.common_va + 0x14) as *mut u8, 0u8);
        let _ = ptr::read_volatile((self.common_va + 0x14) as *const u8);
        fence(Ordering::SeqCst);
        let (bus, dev, func) = self.bdf;
        pci_disable_bus_master(bus, dev, func);
    }

    /// Called from submitting CPUs, waiters and the existing deferred poll.
    /// No DMA slot is recycled before its own used entry has been observed.
    unsafe fn poll(&mut self) -> Result<bool, ()> {
        if self.poisoned {
            return Err(());
        }
        let used = self.ring_va.add(2048).cast::<VringUsed>();
        let hiprio = self.hiprio_ring_va.add(2048).cast::<VringUsed>();
        let (Ok(changed), Ok(_)) = (self.requests.reap(used), self.forgets.reap(hiprio)) else {
            self.quiesce_and_poison();
            return Err(());
        };
        for i in 0..FUSE_SLOTS {
            if !self.requests.is_device_owned(i) {
                self.in_flight_fh[i] = None;
                self.in_flight_nodeid[i] = None;
            }
            if let Some(header) = self.late[i] {
                if let Some(len) = self.requests.take(i) {
                    self.late[i] = None;
                    self.settle_reference(i, len, header, true)?;
                }
            }
        }
        self.post_cleanup();
        Ok(changed)
    }

    unsafe fn post_cleanup(&mut self) {
        if self.requests.can_close() {
            let active_fhs = self.in_flight_fh;
            if let Some(frame) = self.pending_releases.pop_where(|frame| {
                let fh = u64::from_le_bytes(frame[40..48].try_into().unwrap());
                !active_fhs[..FUSE_SLOTS - 1].contains(&Some(fh))
            }) {
                let index = FUSE_SLOTS - 1;
                let nodeid = u64::from_le_bytes(frame[16..24].try_into().unwrap());
                self.requests.claim_fs(index);
                self.in_flight_nodeid[index] = Some(nodeid);
                self.post_request(&frame, index);
            }
        }
        while self.forgets.can_claim(0) {
            let active_nids = self.in_flight_nodeid;
            let pending_releases = &self.pending_releases;
            let Some(frame) = self.pending_forgets.pop_where(|forget| {
                let nid = u64::from_le_bytes(forget[16..24].try_into().unwrap());
                !active_nids.contains(&Some(nid))
                    && !pending_releases
                        .any(|rel| u64::from_le_bytes(rel[16..24].try_into().unwrap()) == nid)
            }) else {
                break;
            };
            let index = self.forgets.claim(true, 0).unwrap();
            self.post_forget(&frame, index);
        }
    }

    /// A successful OPEN/LOOKUP creates cleanup work even if its task has
    /// already timed out. Use the completed request's now-retired wire ID to
    /// close that reference. The host has returned both descriptors.
    unsafe fn settle_reference(
        &mut self,
        i: usize,
        len: usize,
        mut header: drivers::virtio_fs::FuseInHeader,
        late: bool,
    ) -> Result<(), ()> {
        use drivers::virtio_fs::*;
        let lookup = header.opcode == FUSE_LOOKUP;
        if !lookup && !matches!(header.opcode, FUSE_OPEN | FUSE_OPENDIR) {
            return Ok(());
        }
        let min = if lookup { 144 } else { 32 };
        // The slot remains serialized until both the header and first payload
        // word have been copied. No reference escapes the critical section.
        let src = self.resp_va.add(i * VFS_DMA_BUF_BYTES);
        let mut bytes = [0u8; 24];
        if (min..=VFS_DMA_BUF_BYTES).contains(&len) {
            ptr::copy_nonoverlapping(src, bytes.as_mut_ptr(), bytes.len());
        }
        let reply = FuseOutHeader::decode(&bytes).ok_or(())?;
        let value = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        if reply.unique != header.unique
            || reply.error != 0
            || !(min..=len).contains(&(reply.len as usize))
            || (lookup && value == 0)
        {
            if lookup {
                self.pending_forgets.cancel();
            } else {
                self.pending_releases.cancel();
            }
        } else if late && lookup {
            header.opcode = FUSE_FORGET;
            header.len = 48;
            header.nodeid = value;
            let mut forget = [0u8; 48];
            forget[..40].copy_from_slice(&header.encode());
            forget[40..].copy_from_slice(&1u64.to_le_bytes());
            self.pending_forgets.enqueue(forget, 1)?;
        } else if late {
            header.opcode = if header.opcode == FUSE_OPEN {
                FUSE_RELEASE
            } else {
                FUSE_RELEASEDIR
            };
            header.len = 64;
            let mut close = [0u8; 64];
            close[..40].copy_from_slice(&header.encode());
            close[40..48].copy_from_slice(&value.to_le_bytes());
            ptr::copy_nonoverlapping(
                self.req_va.add(i * VFS_DMA_BUF_BYTES + 40),
                close[48..].as_mut_ptr(),
                4,
            );
            self.pending_releases.enqueue(close, 1)?;
        }
        Ok(())
    }

    unsafe fn post_forget(&mut self, req_frame: &[u8; 48], index: usize) {
        let offset = index * FORGET_STRIDE;
        ptr::copy_nonoverlapping(
            req_frame.as_ptr(),
            self.forget_va.add(offset),
            req_frame.len(),
        );

        let descs = self.hiprio_ring_va as *mut VringDesc;
        let avail = self.hiprio_ring_va.add(512) as *mut VringAvail;

        ptr::write_volatile(
            descs.add(index),
            VringDesc {
                addr: self.forget_phys + offset as u64,
                len: req_frame.len() as u32,
                flags: 0,
                next: 0,
            },
        );

        let slot = self.hiprio_avail_idx as usize % VFS_QUEUE_SIZE as usize;
        ptr::write_volatile(&mut (*avail).ring[slot], index as u16);
        fence(Ordering::SeqCst);
        self.hiprio_avail_idx = self.hiprio_avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.hiprio_avail_idx);
        fence(Ordering::SeqCst);

        let doorbell = (self.notify_va
            + (self.hiprio_queue_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 0u16);
    }

    unsafe fn post_request(&mut self, req_frame: &[u8], index: usize) {
        let offset = index * VFS_DMA_BUF_BYTES;
        let head = 2 * index;
        ptr::copy_nonoverlapping(req_frame.as_ptr(), self.req_va.add(offset), req_frame.len());
        ptr::write_bytes(self.resp_va.add(offset), 0, VFS_DMA_BUF_BYTES);
        let descs = self.ring_va as *mut VringDesc;
        let avail = self.ring_va.add(512) as *mut VringAvail;

        ptr::write_volatile(
            descs.add(head),
            VringDesc {
                addr: self.req_phys + offset as u64,
                len: req_frame.len() as u32,
                flags: 1, // VRING_DESC_F_NEXT
                next: (head + 1) as u16,
            },
        );
        ptr::write_volatile(
            descs.add(head + 1),
            VringDesc {
                addr: self.resp_phys + offset as u64,
                len: VFS_DMA_BUF_BYTES as u32,
                flags: 2, // VRING_DESC_F_WRITE
                next: 0,
            },
        );

        let slot = (self.avail_idx as usize) % (VFS_QUEUE_SIZE as usize);
        ptr::write_volatile(&mut (*avail).ring[slot], head as u16);
        fence(Ordering::SeqCst);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.avail_idx);
        fence(Ordering::SeqCst);

        // Ring queue 1 (`requestq0`) doorbell.
        let doorbell = (self.notify_va
            + (self.queue_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 1u16);
    }

    /// The caller owns the returned slot under inner until the copy finishes.
    unsafe fn copy_response(
        &self,
        index: usize,
        used_len: usize,
        unique: u64,
        resp: &mut Vec<u8>,
    ) -> Result<Option<mm::HeapReservation>, ()> {
        if !(16..=VFS_DMA_BUF_BYTES).contains(&used_len) {
            return Err(());
        }
        let source = self.resp_va.add(index * VFS_DMA_BUF_BYTES);
        let mut hdr_raw = [0u8; 16];
        ptr::copy_nonoverlapping(source, hdr_raw.as_mut_ptr(), 16);
        let out_hdr = drivers::virtio_fs::FuseOutHeader::decode(&hdr_raw).ok_or(())?;
        if out_hdr.unique != unique {
            return Err(());
        }
        let frame_len = out_hdr.len as usize;
        if frame_len < 16 || frame_len > used_len {
            return Err(());
        }
        let extra_charge = if frame_len > resp.capacity() {
            let growth =
                mm::vec_growth_charge_bytes::<u8>(resp.capacity(), frame_len).map_err(|_| ())?;
            let charge =
                mm::try_reserve_heap(mm::HeapClass::FilesystemIo, growth).map_err(|_| ())?;
            resp.try_reserve_exact(frame_len - resp.len())
                .map_err(|_| ())?;
            Some(charge)
        } else {
            None
        };
        resp.resize(frame_len, 0);
        ptr::copy_nonoverlapping(source, resp.as_mut_ptr(), frame_len);
        Ok(extra_charge)
    }
}

fn fuse_request_fh(header: &drivers::virtio_fs::FuseInHeader, req_frame: &[u8]) -> Option<u64> {
    use drivers::virtio_fs::*;
    match header.opcode {
        FUSE_READ | FUSE_WRITE | FUSE_FSYNC | FUSE_FSYNCDIR | FUSE_READDIR => {
            if req_frame.len() >= 48 {
                Some(u64::from_le_bytes(req_frame[40..48].try_into().unwrap()))
            } else {
                None
            }
        }
        FUSE_GETATTR => {
            if req_frame.len() >= 56 {
                let flags = u32::from_le_bytes(req_frame[40..44].try_into().unwrap());
                if (flags & 1) != 0 {
                    return Some(u64::from_le_bytes(req_frame[48..56].try_into().unwrap()));
                }
            }
            None
        }
        FUSE_SETATTR => {
            if req_frame.len() >= 56 {
                let valid = u32::from_le_bytes(req_frame[40..44].try_into().unwrap());
                if (valid & (1 << 4)) != 0 {
                    return Some(u64::from_le_bytes(req_frame[48..56].try_into().unwrap()));
                }
            }
            None
        }
        _ => None,
    }
}

fn fuse_response_reserve_bytes(
    header: &drivers::virtio_fs::FuseInHeader,
    req_frame: &[u8],
) -> usize {
    use drivers::virtio_fs::*;
    match header.opcode {
        FUSE_LOOKUP | FUSE_GETATTR | FUSE_SETATTR | FUSE_OPEN | FUSE_OPENDIR | FUSE_WRITE
        | FUSE_RELEASE | FUSE_RELEASEDIR | FUSE_FSYNC | FUSE_FSYNCDIR | FUSE_SYNCFS | FUSE_INIT => {
            256
        }
        FUSE_READ | FUSE_READDIR => {
            if req_frame.len() >= 60 {
                let req_len = u32::from_le_bytes(req_frame[56..60].try_into().unwrap()) as usize;
                req_len.saturating_add(16).clamp(256, VFS_DMA_BUF_BYTES)
            } else {
                VFS_DMA_BUF_BYTES
            }
        }
        FUSE_READLINK => 4096 + 16,
        _ => VFS_DMA_BUF_BYTES,
    }
}

struct VirtioFsPciTransport {
    tag: String,
    num_request_queues: u32,
    inner: Mutex<VirtioFsPciInner>,
    wait: net::WaitQueue,
}

fn can_park_for_device() -> bool {
    kernel_core::scheduler_hook::process_deferred_work_ready()
        && x86_64::instructions::interrupts::are_enabled()
        && arch::current_cpu().preemptible()
        && !arch::current_cpu().in_soft_progress()
        && !kernel_core::softirq::in_softirq()
        && kernel_core::current_pid().is_some()
}

fn poll_virtio_fs_deferred() {
    for transport in FS_HW.iter().filter_map(|entry| entry.get()) {
        let changed = {
            let Some(mut inner) = transport.inner.try_lock() else {
                continue;
            };
            if inner.poisoned {
                continue;
            }
            unsafe { inner.poll() }.unwrap_or(true)
        };
        if changed {
            transport.wait.wake_all();
        }
    }
}

impl drivers::virtio_fs::VirtioFsTransport for VirtioFsPciTransport {
    fn tag(&self) -> &str {
        &self.tag
    }

    fn num_request_queues(&self) -> u32 {
        self.num_request_queues
    }

    fn submit_fuse_request(&self, req_frame: &[u8]) -> Result<Vec<u8>, ()> {
        use drivers::virtio_fs::*;
        let header = FuseInHeader::decode(req_frame).ok_or(())?;
        if req_frame.len() > VFS_DMA_BUF_BYTES || req_frame.len() != header.len as usize {
            return Err(());
        }
        // Only park for operations with sleepable VFS callers. In particular
        // GETATTR and LOOKUP can run under unrelated metadata/namespace locks.
        let sleepable = matches!(
            header.opcode,
            FUSE_FSYNC | FUSE_FSYNCDIR | FUSE_READ | FUSE_WRITE | FUSE_OPEN | FUSE_OPENDIR
        ) && can_park_for_device();
        let timeout_ms = option_env!("NILIX_VIRTIO_FS_TIMEOUT_MS")
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|t| *t > 0)
            .unwrap_or(120_000);
        let effective_timeout_ms = if sleepable {
            timeout_ms
        } else {
            timeout_ms.min(FUSE_SPIN_TIMEOUT_MS)
        };
        let deadline = kernel_core::time::monotonic_ns()
            .saturating_add(effective_timeout_ms.saturating_mul(1_000_000));
        let mut submitted = None;
        let mut resp: Option<(Vec<u8>, mm::HeapReservation)> = None;
        let mut last_clock = kernel_core::time::monotonic_ns();
        let mut stalled = 0u32;
        let mut spin_polls = 0u32;
        loop {
            let epoch = self.wait.wake_epoch();
            {
                let mut inner = self.inner.lock();
                unsafe { inner.poll()? };
                let now = kernel_core::time::monotonic_ns();
                if now == last_clock {
                    stalled += 1;
                } else {
                    stalled = 0;
                    last_clock = now;
                }
                if !sleepable {
                    spin_polls = spin_polls.saturating_add(1);
                }
                let expired = now >= deadline
                    || stalled >= FUSE_SPIN_MAX_POLLS
                    || (!sleepable && spin_polls >= FUSE_SPIN_MAX_POLLS);
                if let Some(index) = submitted {
                    if let Some(len) = inner.requests.take(index) {
                        let (mut buf, _charge) = resp.take().ok_or(())?;
                        unsafe {
                            let copied = inner.copy_response(index, len, header.unique, &mut buf);
                            match copied {
                                Ok(_extra_charge) => {
                                    inner.settle_reference(index, len, header, false)?;
                                    return Ok(buf);
                                }
                                Err(()) => {
                                    let _ = inner.settle_reference(index, len, header, true);
                                    inner.post_cleanup();
                                    return Err(());
                                }
                            }
                        }
                    }
                    if expired {
                        if matches!(header.opcode, FUSE_LOOKUP | FUSE_OPEN | FUSE_OPENDIR) {
                            inner.late[index] = Some(header);
                        } else {
                            inner.requests.abandon(index);
                        }
                        return Err(());
                    }
                } else if expired {
                    return Err(());
                } else if let Some(index) = inner.requests.fs_slot(sleepable) {
                    // Allocate the admitted response buffer only after claiming
                    // a bounded slot so waiting callers consume zero heap and
                    // valid replies need no post-publication allocation.
                    let reserve_bytes = fuse_response_reserve_bytes(&header, req_frame);
                    let charge_bytes = mm::vec_charge_bytes::<u8>(reserve_bytes).map_err(|_| ())?;
                    let charge = mm::try_reserve_heap(mm::HeapClass::FilesystemIo, charge_bytes)
                        .map_err(|_| ())?;
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(reserve_bytes).map_err(|_| ())?;
                    match header.opcode {
                        FUSE_LOOKUP => inner.pending_forgets.reserve()?,
                        FUSE_OPEN | FUSE_OPENDIR => inner.pending_releases.reserve()?,
                        _ => {}
                    }
                    inner.requests.claim_fs(index);
                    inner.in_flight_fh[index] = fuse_request_fh(&header, req_frame);
                    inner.in_flight_nodeid[index] = Some(header.nodeid);
                    unsafe { inner.post_request(req_frame, index) };
                    resp = Some((buf, charge));
                    submitted = Some(index);
                    continue;
                }
            }
            if sleepable && can_park_for_device() {
                // Poll periodically even if a submitter consumed our completion
                // or the device has no interrupt route. Never replay the request.
                let result = self.wait.wait_since(epoch, Some(5_000_000));
                if matches!(
                    result,
                    net::WaitOutcome::Interrupted | net::WaitOutcome::NoProcess
                ) {
                    kernel_core::scheduler_hook::yield_reschedule();
                }
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn submit_fuse_forget(&self, req_frame: &[u8]) -> Result<(), ()> {
        let frame: &[u8; 48] = req_frame.try_into().map_err(|_| ())?;
        let mut inner = self.inner.lock();
        unsafe { inner.poll()? };
        inner.pending_forgets.enqueue(*frame, 1)?;
        unsafe { inner.post_cleanup() };
        Ok(())
    }

    fn release_duplicate_lookup(&self) {
        let mut inner = self.inner.lock();
        inner.pending_forgets.cancel();
    }

    fn submit_fuse_release(&self, req_frame: &[u8]) -> Result<(), ()> {
        let frame: &[u8; 64] = req_frame.try_into().map_err(|_| ())?;
        let mut inner = self.inner.lock();
        unsafe { inner.poll()? };
        inner.pending_releases.enqueue(*frame, 1)?;
        unsafe { inner.post_cleanup() };
        Ok(())
    }
}

fn alloc_contiguous_dma_pages(pages: usize) -> Option<(u64, *mut u8)> {
    let frame = mm::buddy_allocator::alloc_physical_pages(pages)?;
    let phys = frame.start_address().as_u64();
    let virt = mm::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
    unsafe {
        ptr::write_bytes(virt, 0, pages * 4096);
    }
    Some((phys, virt))
}

/// Probe and initialize live VirtIO-FS PCI (`0x1AF4:0x105A`) devices, reading each
/// device's real configured mount tag from `DEVICE_CFG` and registering its
/// `requestq0` DMA transport with `drivers::virtio_fs::register_virtio_fs_transport`.
pub fn init_virtio_fs_hw(iommu_required: bool) -> usize {
    if !raw_pci_dma_permitted(iommu_required) {
        return 0;
    }
    let found = drivers::bus::pci_scan_matching(|d| {
        d.vendor_id == drivers::virtio_fs::VIRTIO_FS_PCI_VENDOR
            && d.device_id == drivers::virtio_fs::VIRTIO_FS_PCI_DEVICE
    });
    let mut registered = 0usize;
    let mut fa = mm::FrameAllocator::new();

    for (idx, dev) in found.iter().take(VIRTIO_FS_MAX_DEVICES).enumerate() {
        let Some(caps) = scan_virtio_pci_caps(dev.bus, dev.device, dev.function) else {
            continue;
        };
        let Some(dev_cap) = caps.device else {
            continue;
        };
        let mut probe = VirtioBarProbe::new(dev.bus, dev.device, dev.function);
        let (Some(common), Some(notify), Some(device)) = (
            probe.window(caps.common, 0x38, 4),
            probe.window(caps.notify, 2, 2),
            probe.window(dev_cap, 40, 1),
        ) else {
            continue;
        };
        let common_in_page = common.in_page;
        let notify_in_page = notify.in_page;
        let dev_in_page = device.in_page;

        let base_va = VIRTIO_FS_MMIO_VIRT_BASE + (idx as u64) * VIRTIO_FS_MMIO_STRIDE;
        let common_map_va = base_va;
        let notify_map_va = base_va + 0x1_0000;
        let dev_map_va = base_va + 0x2_0000;
        let map_ok = unsafe {
            mm::map_mmio(
                VirtAddr::new(common_map_va),
                common.page,
                common.map_len,
                &mut fa,
            )
            .is_ok()
                && mm::map_mmio(
                    VirtAddr::new(notify_map_va),
                    notify.page,
                    notify.map_len,
                    &mut fa,
                )
                .is_ok()
                && mm::map_mmio(
                    VirtAddr::new(dev_map_va),
                    device.page,
                    device.map_len,
                    &mut fa,
                )
                .is_ok()
        };
        if !map_ok {
            continue;
        }

        let common_va = common_map_va + common_in_page;
        let notify_va = notify_map_va + notify_in_page;
        let dev_va = dev_map_va + dev_in_page;

        // Enable PCI Memory Space decoding ONLY before reading BAR MMIO config;
        // keep Bus Master gated until queues and DMA buffers are allocated.
        pci_enable_command_bits(dev.bus, dev.device, dev.function, 0x0002);

        // Read 40-byte VirtIO-FS device config (`tag[36] + num_request_queues`).
        let mut raw_cfg = [0u8; 40];
        unsafe {
            for (i, byte) in raw_cfg.iter_mut().enumerate() {
                *byte = ptr::read_volatile((dev_va + i as u64) as *const u8);
            }
        }
        let Some(cfg) = drivers::virtio_fs::VirtioFsConfig::decode(&raw_cfg) else {
            continue;
        };

        let Some((hiprio_ring_phys, hiprio_ring_va)) = alloc_zeroed_dma_page() else {
            continue;
        };
        let Some((ring_phys, ring_va)) = alloc_zeroed_dma_page() else {
            free_dma_page(hiprio_ring_phys);
            continue;
        };

        pci_enable_command_bits(dev.bus, dev.device, dev.function, 0x0006);
        let mut bm_guard = BusMasterRollbackGuard::new(dev.bus, dev.device, dev.function);

        let notify_mul = caps.notify.extra as u64;
        let setup_ok = unsafe {
            if !virtio_reset_and_wait(common_va) {
                None
            } else {
                ptr::write_volatile((common_va + 0x14) as *mut u8, 3u8);
                ptr::write_volatile((common_va + 0x00) as *mut u32, 0u32);
                let _f0 = ptr::read_volatile((common_va + 0x04) as *const u32);
                ptr::write_volatile((common_va + 0x00) as *mut u32, 1u32);
                let f1 = ptr::read_volatile((common_va + 0x04) as *const u32);
                ptr::write_volatile((common_va + 0x08) as *mut u32, 0u32);
                ptr::write_volatile((common_va + 0x0C) as *mut u32, 0u32);
                ptr::write_volatile((common_va + 0x08) as *mut u32, 1u32);
                ptr::write_volatile((common_va + 0x0C) as *mut u32, f1 & 1u32);
                ptr::write_volatile((common_va + 0x14) as *mut u8, 11u8);
                if (ptr::read_volatile((common_va + 0x14) as *const u8) & 8) == 0 {
                    None
                } else {
                    let config_fs_q = |q_idx: u16, q_ring_phys: u64| -> Option<u16> {
                        ptr::write_volatile((common_va + 0x16) as *mut u16, q_idx);
                        let max_q = ptr::read_volatile((common_va + 0x18) as *const u16);
                        if max_q < VFS_QUEUE_SIZE {
                            return None;
                        }
                        ptr::write_volatile((common_va + 0x18) as *mut u16, VFS_QUEUE_SIZE);
                        let q_off = ptr::read_volatile((common_va + 0x1E) as *const u16);
                        let rel = (q_off as u64).checked_mul(notify_mul)?;
                        let doorbell_off = notify_in_page.checked_add(rel)?;
                        if rel & 1 != 0
                            || rel.checked_add(2)? > caps.notify.length as u64
                            || doorbell_off.checked_add(2)? > notify.map_len as u64
                        {
                            return None;
                        }
                        let desc_phys = q_ring_phys;
                        let avail_phys = q_ring_phys + 512;
                        let used_phys = q_ring_phys + 2048;
                        ptr::write_volatile((common_va + 0x20) as *mut u32, desc_phys as u32);
                        ptr::write_volatile(
                            (common_va + 0x24) as *mut u32,
                            (desc_phys >> 32) as u32,
                        );
                        ptr::write_volatile((common_va + 0x28) as *mut u32, avail_phys as u32);
                        ptr::write_volatile(
                            (common_va + 0x2C) as *mut u32,
                            (avail_phys >> 32) as u32,
                        );
                        ptr::write_volatile((common_va + 0x30) as *mut u32, used_phys as u32);
                        ptr::write_volatile(
                            (common_va + 0x34) as *mut u32,
                            (used_phys >> 32) as u32,
                        );
                        ptr::write_volatile((common_va + 0x1C) as *mut u16, 1u16);
                        Some(q_off)
                    };
                    match (config_fs_q(0, hiprio_ring_phys), config_fs_q(1, ring_phys)) {
                        (Some(q0), Some(q1)) => {
                            ptr::write_volatile((common_va + 0x14) as *mut u8, 15u8); // DRIVER_OK
                            Some((q0, q1))
                        }
                        _ => None,
                    }
                }
            }
        };
        let Some((hiprio_queue_notify_off, queue_notify_off)) = setup_ok else {
            let reset_ok = unsafe { virtio_reset_and_wait(common_va) };
            drop(bm_guard);
            if reset_ok {
                free_dma_page(ring_phys);
                free_dma_page(hiprio_ring_phys);
            }
            continue;
        };

        let (Ok(pending_forgets), Ok(pending_releases)) =
            (CleanupQueue::try_new(), CleanupQueue::try_new())
        else {
            let reset_ok = unsafe { virtio_reset_and_wait(common_va) };
            drop(bm_guard);
            if reset_ok {
                free_dma_page(ring_phys);
                free_dma_page(hiprio_ring_phys);
            }
            continue;
        };

        // No head is published during setup. Allocate bounce pages only after
        // validating the queue layout so a failed probe cannot strand the pool.
        let Some((req_phys, req_va)) =
            alloc_contiguous_dma_pages(2 * FUSE_SLOTS * VFS_DMA_BUF_PAGES)
        else {
            let reset_ok = unsafe { virtio_reset_and_wait(common_va) };
            drop(bm_guard);
            if reset_ok {
                free_dma_page(ring_phys);
                free_dma_page(hiprio_ring_phys);
            }
            continue;
        };
        let resp_phys = req_phys + (FUSE_SLOTS * VFS_DMA_BUF_BYTES) as u64;
        let resp_va = unsafe { req_va.add(FUSE_SLOTS * VFS_DMA_BUF_BYTES) };
        bm_guard.disarm();
        let transport = Arc::new(VirtioFsPciTransport {
            wait: net::WaitQueue::new_const(),
            tag: cfg.tag,
            num_request_queues: cfg.num_request_queues,
            inner: Mutex::new(VirtioFsPciInner {
                bdf: (dev.bus, dev.device, dev.function),
                common_va,
                notify_va,
                notify_off_mul: caps.notify.extra,
                hiprio_queue_notify_off,
                hiprio_ring_va,
                hiprio_avail_idx: 0,
                forget_phys: hiprio_ring_phys + 1024,
                forget_va: unsafe { hiprio_ring_va.add(1024) },
                forgets: InFlight::new(),
                pending_forgets,
                pending_releases,
                late: [None; FUSE_SLOTS],
                in_flight_fh: [None; FUSE_SLOTS],
                in_flight_nodeid: [None; FUSE_SLOTS],
                queue_notify_off,
                ring_va,
                req_phys,
                req_va,
                resp_phys,
                resp_va,
                avail_idx: 0,
                requests: InFlight::new(),
                poisoned: false,
            }),
        });
        FS_HW[idx].call_once(|| Arc::clone(&transport));
        FS_HW_ACTIVE.store(true, Ordering::Release);
        drivers::virtio_fs::register_virtio_fs_transport(transport);
        registered += 1;
    }

    registered
}

const VSOCK_QUEUE_SIZE: u16 = 16;
const _: () = assert!(VSOCK_QUEUE_SIZE as usize == virtio_inflight::RING_SIZE);
const VSOCK_RX_SLOTS: usize = 8;
const VSOCK_EVENT_SLOTS: usize = 4;
const VSOCK_EVENT_STRIDE: usize = 64;
const VSOCK_PKT_BUF_BYTES: usize = 4096;
const VSOCK_CONTROL_CAP: usize = 256;
const VSOCK_NON_RST_CONTROL_LIMIT: usize = 128;
const VIRTIO_VSOCK_EVENT_TRANSPORT_RESET: u32 = 0;

struct VirtioVsockPciState {
    bdf: (u8, u8, u8),
    common_va: u64,
    notify_va: u64,
    dev_va: u64,
    notify_off_mul: u32,
    rx_notify_off: u16,
    tx_notify_off: u16,
    event_notify_off: u16,
    rx_ring_va: *mut u8,
    tx_ring_va: *mut u8,
    event_ring_va: *mut u8,
    rx_buf_phys: [u64; VSOCK_RX_SLOTS],
    rx_buf_va: [*mut u8; VSOCK_RX_SLOTS],
    tx_buf_phys: u64,
    tx_buf_va: *mut u8,
    event_buf_phys: u64,
    event_buf_va: *mut u8,
    rx_avail_idx: u16,
    rx_last_used_idx: u16,
    /// Monotonic sequence number incremented for every consumed RX descriptor so
    /// outgoing handshakes can stamp `rx_completed_seq + pending_used` as their
    /// minimum acceptable RX sequence, rejecting both already-drained and
    /// already-completed-but-undrained pre-handshake RX packets.
    rx_completed_seq: u64,
    tx_avail_idx: u16,
    tx: InFlight<{ VSOCK_QUEUE_SIZE as usize }, 1>,
    controls: alloc::collections::VecDeque<drivers::virtio_vsock::VirtioVsockHdr>,
    event_avail_idx: u16,
    event_last_used_idx: u16,
    poisoned: bool,
    /// Set as soon as a transport-reset event is consumed from the eventq and
    /// cleared only inside `notify_host_transport_reset_with` under
    /// `VSOCK_TRANSPORT_TX_GATE.write()` so concurrent senders cannot post
    /// pre-reset descriptors directly onto the TX ring during the handoff window.
    reset_tx_blocked: bool,
}

// SAFETY: Access is serialized by `VIRTIO_VSOCK_HW` spinlock.
unsafe impl Send for VirtioVsockPciState {}

static VIRTIO_VSOCK_HW: Mutex<Option<VirtioVsockPciState>> = Mutex::new(None);
/// Serializes RX batch draining and callback delivery in strict virtqueue order
/// while keeping `VIRTIO_VSOCK_HW` unlocked during `deliver_host_vsock_packet`.
static VSOCK_RX_DELIVER_LOCK: Mutex<()> = Mutex::new(());
static VSOCK_HW_ACTIVE: AtomicBool = AtomicBool::new(false);
static VSOCK_TX_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static VSOCK_POISON_NOTIFY_PENDING: AtomicBool = AtomicBool::new(false);
static VSOCK_RX_POLL_PENDING: AtomicBool = AtomicBool::new(false);
static VSOCK_POLL_DIVIDER: AtomicU32 = AtomicU32::new(0);

impl VirtioVsockPciState {
    unsafe fn quiesce_and_poison(&mut self) {
        self.poisoned = true;
        VSOCK_HW_ACTIVE.store(false, Ordering::Release);
        for q in 0u16..3u16 {
            ptr::write_volatile((self.common_va + 0x16) as *mut u16, q);
            ptr::write_volatile((self.common_va + 0x1C) as *mut u16, 0u16);
        }
        ptr::write_volatile((self.common_va + 0x14) as *mut u8, 0u8);
        let _ = ptr::read_volatile((self.common_va + 0x14) as *const u8);
        fence(Ordering::SeqCst);
        let (bus, dev, func) = self.bdf;
        pci_disable_bus_master(bus, dev, func);
    }

    unsafe fn post_event_slot(&mut self, slot_idx: usize) {
        let descs = self.event_ring_va as *mut VringDesc;
        let avail = self.event_ring_va.add(512) as *mut VringAvail;
        let off = (slot_idx * VSOCK_EVENT_STRIDE) as u64;
        ptr::write_volatile(
            descs.add(slot_idx),
            VringDesc {
                addr: self.event_buf_phys + off,
                len: 4,   // struct virtio_vsock_event { le32 id; }
                flags: 2, // VRING_DESC_F_WRITE
                next: 0,
            },
        );
        let avail_slot = (self.event_avail_idx as usize) % (VSOCK_QUEUE_SIZE as usize);
        ptr::write_volatile(&mut (*avail).ring[avail_slot], slot_idx as u16);
        fence(Ordering::SeqCst);
        self.event_avail_idx = self.event_avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.event_avail_idx);
        fence(Ordering::SeqCst);
        let doorbell = (self.notify_va
            + (self.event_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 2u16);
    }

    /// Drain queue 2 (`eventq`) buffers, replenish them immediately, and when
    /// `VIRTIO_VSOCK_EVENT_TRANSPORT_RESET` arrives return the refreshed guest CID.
    unsafe fn drain_event_queue(&mut self) -> Option<u64> {
        if self.poisoned {
            return None;
        }
        let used = self.event_ring_va.add(2048) as *mut VringUsed;
        let mut saw_reset = false;
        let mut count = 0usize;
        while ptr::read_volatile(&(*used).idx) != self.event_last_used_idx
            && count < VSOCK_EVENT_SLOTS
        {
            fence(Ordering::SeqCst);
            let used_slot = (self.event_last_used_idx as usize) % (VSOCK_QUEUE_SIZE as usize);
            let elem = ptr::read_volatile(&(*used).ring[used_slot]);
            self.event_last_used_idx = self.event_last_used_idx.wrapping_add(1);
            count += 1;
            let desc_idx = elem.id as usize;
            if desc_idx < VSOCK_EVENT_SLOTS {
                if elem.len >= 4 {
                    let ev_ptr = self.event_buf_va.add(desc_idx * VSOCK_EVENT_STRIDE) as *const u32;
                    let ev_id = u32::from_le(ptr::read_volatile(ev_ptr));
                    if ev_id == VIRTIO_VSOCK_EVENT_TRANSPORT_RESET {
                        saw_reset = true;
                    }
                }
                self.post_event_slot(desc_idx);
            }
        }
        if saw_reset {
            let lo = ptr::read_volatile(self.dev_va as *const u32) as u64;
            let hi = ptr::read_volatile((self.dev_va + 4) as *const u32) as u64;
            Some(lo | (hi << 32))
        } else {
            None
        }
    }

    unsafe fn post_rx_slot(&mut self, slot_idx: usize) {
        let descs = self.rx_ring_va as *mut VringDesc;
        let avail = self.rx_ring_va.add(512) as *mut VringAvail;
        ptr::write_volatile(
            descs.add(slot_idx),
            VringDesc {
                addr: self.rx_buf_phys[slot_idx],
                len: VSOCK_PKT_BUF_BYTES as u32,
                flags: 2, // VRING_DESC_F_WRITE (device-writable RX buffer)
                next: 0,
            },
        );
        let avail_slot = (self.rx_avail_idx as usize) % (VSOCK_QUEUE_SIZE as usize);
        ptr::write_volatile(&mut (*avail).ring[avail_slot], slot_idx as u16);
        fence(Ordering::SeqCst);
        self.rx_avail_idx = self.rx_avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.rx_avail_idx);
        fence(Ordering::SeqCst);
        let doorbell = (self.notify_va + (self.rx_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 0u16);
    }

    /// Report terminal failure once so the caller can wake sockets unlocked.
    unsafe fn reap_tx(&mut self) -> Result<(), bool> {
        if self.poisoned {
            return Err(false);
        }
        let used = self.tx_ring_va.add(2048).cast::<VringUsed>();
        if self.tx.reap(used).is_err() {
            self.quiesce_and_poison();
            return Err(true);
        }
        // Keep one TX descriptor free while flushing secondary credit controls
        // so sustained credit traffic can never starve pending RST or SHUTDOWN
        // retries drained via `service_host_tx`.
        while self.tx.can_claim(1) {
            if self.reset_tx_blocked || self.has_pending_event() {
                if self.has_pending_event() {
                    VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
                }
                break;
            }
            let Some(control) = self.controls.pop_front() else {
                break;
            };
            let index = self.tx.claim(true, 0).unwrap();
            if self.post_tx(index, &control, &[]).is_none() {
                self.controls.push_front(control);
                break;
            }
        }
        Ok(())
    }

    fn publish_writable(&self) {
        let ready = !self.poisoned && self.tx.can_claim(2);
        if kernel_core::syscall::vsock_sock::set_host_tx_ready(ready) {
            VSOCK_TX_WAKE_PENDING.store(true, Ordering::Release);
            VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
            kernel_core::request_soft_progress_from_irq();
        }
    }

    fn enqueue_control(
        &mut self,
        hdr: drivers::virtio_vsock::VirtioVsockHdr,
    ) -> (bool, Option<drivers::virtio_vsock::VirtioVsockHdr>) {
        use drivers::virtio_vsock::{
            VIRTIO_VSOCK_OP_CREDIT_UPDATE, VIRTIO_VSOCK_OP_RST, VIRTIO_VSOCK_OP_SHUTDOWN,
        };
        let same_flow = |other: &drivers::virtio_vsock::VirtioVsockHdr| -> bool {
            other.src_cid == hdr.src_cid
                && other.dst_cid == hdr.dst_cid
                && other.src_port == hdr.src_port
                && other.dst_port == hdr.dst_port
        };
        let merge_newer_credit =
            |dst: &mut drivers::virtio_vsock::VirtioVsockHdr,
             existing: &drivers::virtio_vsock::VirtioVsockHdr| {
                // Preserve the wrapping-forward maximum fwd_cnt so an out-of-order
                // control retry can never regress advertised peer credit progress.
                if (existing.fwd_cnt.wrapping_sub(dst.fwd_cnt) as i32) > 0 {
                    dst.fwd_cnt = existing.fwd_cnt;
                    dst.buf_alloc = existing.buf_alloc;
                }
            };
        match hdr.op {
            VIRTIO_VSOCK_OP_RST => {
                // Remove any superseded non-RST control for this flow; deduplicate RST.
                let mut already_queued = false;
                self.controls.retain(|c| {
                    if !same_flow(c) {
                        return true;
                    }
                    if c.op == VIRTIO_VSOCK_OP_RST {
                        already_queued = true;
                        true
                    } else {
                        false
                    }
                });
                if already_queued {
                    return (true, None);
                }
                if self.controls.len() < VSOCK_CONTROL_CAP {
                    debug_assert!(self.controls.len() < self.controls.capacity());
                    self.controls.push_back(hdr);
                    return (true, None);
                }
                // Evict only the oldest retryable CREDIT_UPDATE (never SHUTDOWN,
                // which must not be re-applied across port reuse) so a terminal
                // RST can still be queued; caller requeues PENDING_CREDIT outside
                // the HW lock.
                if let Some(pos) = self
                    .controls
                    .iter()
                    .position(|c| c.op == VIRTIO_VSOCK_OP_CREDIT_UPDATE)
                {
                    let evicted = self.controls.remove(pos);
                    self.controls.push_back(hdr);
                    return (true, evicted);
                }
                (false, None)
            }
            VIRTIO_VSOCK_OP_CREDIT_UPDATE => {
                // Move coalesced credit updates to the tail with the newest
                // wrapping-forward fwd_cnt across ALL queued controls for this
                // flow so neither retries nor SHUTDOWN entries invert progress.
                let mut merged = hdr;
                let mut replaced = false;
                self.controls.retain(|c| {
                    if !same_flow(c) {
                        return true;
                    }
                    merge_newer_credit(&mut merged, c);
                    if c.op == VIRTIO_VSOCK_OP_CREDIT_UPDATE {
                        replaced = true;
                        false
                    } else {
                        true
                    }
                });
                if replaced || self.controls.len() < VSOCK_NON_RST_CONTROL_LIMIT {
                    debug_assert!(self.controls.len() < self.controls.capacity());
                    self.controls.push_back(merged);
                    return (true, None);
                }
                (false, None)
            }
            VIRTIO_VSOCK_OP_SHUTDOWN => {
                // Merge shutdown flags and move to the tail with the newest
                // wrapping-forward counters across ALL queued controls for this
                // flow so advertised fwd_cnt stays strictly monotonic.
                let mut merged = hdr;
                let mut replaced = false;
                self.controls.retain(|c| {
                    if !same_flow(c) {
                        return true;
                    }
                    merge_newer_credit(&mut merged, c);
                    if c.op == VIRTIO_VSOCK_OP_SHUTDOWN {
                        merged.flags |= c.flags;
                        replaced = true;
                        false
                    } else {
                        true
                    }
                });
                if replaced || self.controls.len() < VSOCK_NON_RST_CONTROL_LIMIT {
                    debug_assert!(self.controls.len() < self.controls.capacity());
                    self.controls.push_back(merged);
                    return (true, None);
                }
                (false, None)
            }
            _ => {
                // Preserve monotonic fwd_cnt across all queued controls for
                // this flow (including CREDIT_REQUEST).
                let mut merged = hdr;
                for queued in self.controls.iter() {
                    if same_flow(queued) {
                        merge_newer_credit(&mut merged, queued);
                    }
                }
                if self.controls.len() < VSOCK_NON_RST_CONTROL_LIMIT {
                    debug_assert!(self.controls.len() < self.controls.capacity());
                    self.controls.push_back(merged);
                    return (true, None);
                }
                (false, None)
            }
        }
    }

    fn clear_non_rst_controls(&mut self, src_cid: u64, dst_cid: u64, src_port: u32, dst_port: u32) {
        self.controls.retain(|c| {
            !(c.op != drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST
                && c.src_cid == src_cid
                && c.dst_cid == dst_cid
                && c.src_port == src_port
                && c.dst_port == dst_port)
        });
    }

    /// Snapshot the exact hardware RX descriptor sequence watermark: every RX
    /// descriptor already drained OR already completed-but-undrained in the RX
    /// used ring has sequence `< watermark`, while any host reply produced
    /// after our next TX doorbell gets `>= watermark`.
    unsafe fn current_rx_watermark(&self) -> u64 {
        if self.poisoned {
            self.rx_completed_seq
        } else {
            let used = self.rx_ring_va.add(2048) as *mut VringUsed;
            let pending_used =
                ptr::read_volatile(&(*used).idx).wrapping_sub(self.rx_last_used_idx) as u64;
            self.rx_completed_seq.saturating_add(pending_used)
        }
    }

    /// True when the VirtIO-vsock eventq already has a completed event waiting
    /// to be processed by `drain_virtio_vsock_rx_process_context`.
    unsafe fn has_pending_event(&self) -> bool {
        if self.poisoned || self.event_ring_va.is_null() {
            return false;
        }
        let used = self.event_ring_va.add(2048) as *mut VringUsed;
        ptr::read_volatile(&(*used).idx) != self.event_last_used_idx
    }

    /// Success means accepted into the queue. A full ring is transient.
    /// Returns `(accepted, rx_watermark_at_post, evicted_control)`.
    unsafe fn send_tx_packet(
        &mut self,
        hdr: &drivers::virtio_vsock::VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<(bool, u64, Option<drivers::virtio_vsock::VirtioVsockHdr>), bool> {
        if self.reset_tx_blocked || self.has_pending_event() {
            if self.has_pending_event() {
                VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
            }
            return Ok((false, 0, None));
        }
        let total = 44usize.checked_add(payload.len()).ok_or(false)?;
        if total > VSOCK_PKT_BUF_BYTES {
            return Err(false);
        }
        if matches!(
            hdr.op,
            drivers::virtio_vsock::VIRTIO_VSOCK_OP_REQUEST
                | drivers::virtio_vsock::VIRTIO_VSOCK_OP_RESPONSE
                | drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST
        ) {
            // A freshly admitted handshake or terminal RST supersedes any stale
            // queued CREDIT controls from an earlier connection on this tuple;
            // purge them BEFORE `reap_tx()` can flush them.
            self.clear_non_rst_controls(hdr.src_cid, hdr.dst_cid, hdr.src_port, hdr.dst_port);
        } else if hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_SHUTDOWN {
            // SHUTDOWN carries the newest `fwd_cnt`, superseding older queued
            // CREDIT_UPDATEs for this flow while keeping any queued
            // CREDIT_REQUEST intact for half-closed (`SHUT_RD`) writers.
            self.controls.retain(|c| {
                !(c.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_CREDIT_UPDATE
                    && c.src_cid == hdr.src_cid
                    && c.dst_cid == hdr.dst_cid
                    && c.src_port == hdr.src_port
                    && c.dst_port == hdr.dst_port)
            });
        }
        self.reap_tx()?;
        // Re-check for a transport-reset event after `reap_tx()` before
        // claiming a TX descriptor or posting a packet.
        if self.reset_tx_blocked || self.has_pending_event() {
            if self.has_pending_event() {
                VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
            }
            return Ok((false, 0, None));
        }
        let is_credit_control = payload.is_empty()
            && matches!(
                hdr.op,
                drivers::virtio_vsock::VIRTIO_VSOCK_OP_CREDIT_UPDATE
                    | drivers::virtio_vsock::VIRTIO_VSOCK_OP_CREDIT_REQUEST
            );
        let is_urgent_teardown = payload.is_empty()
            && matches!(
                hdr.op,
                drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST
                    | drivers::virtio_vsock::VIRTIO_VSOCK_OP_SHUTDOWN
            );
        // Reserve two heads for data, one head for handshakes/credit controls
        // (so neither incoming REQUEST/RESPONSE bursts nor sustained credit
        // traffic can consume the last descriptor reserved for RST/SHUTDOWN),
        // and zero for terminal RST/SHUTDOWN retries.
        // Also keep credit controls ordered behind any already-queued entries in
        // `self.controls` so a newer `fwd_cnt` never overtakes an older queued one.
        let reserve = if !payload.is_empty() {
            2
        } else if is_urgent_teardown {
            0
        } else {
            1
        };
        let claimed = if is_credit_control && !self.controls.is_empty() {
            None
        } else {
            self.tx.claim(true, reserve)
        };
        let Some(index) = claimed else {
            // Never stage REQUEST, RESPONSE, RST, or SHUTDOWN in the secondary
            // hardware control FIFO:
            // - REQUEST retries in userspace;
            // - RESPONSE must reach the TX ring before the accepted socket is
            //   published so data/shutdown can never overtake it;
            // - RST stays in `VSOCK_PENDING_RSTS` (blocking tuple reuse) until
            //   it is posted directly onto the hardware TX ring;
            // - SHUTDOWN retries via `VsockEndpoint::pending_control` under
            //   `(transport_gen, connect_attempt_gen)` validation so a stale
            //   SHUTDOWN can never leak across peer-RST teardown & tuple reuse.
            if is_credit_control {
                let (accepted, evicted) = self.enqueue_control(*hdr);
                let watermark = self.current_rx_watermark();
                return Ok((accepted, watermark, evicted));
            }
            return Ok((false, 0, None));
        };
        let Some(watermark) = self.post_tx(index, hdr, payload) else {
            return Ok((false, 0, None));
        };
        Ok((true, watermark, None))
    }

    unsafe fn post_tx(
        &mut self,
        index: usize,
        hdr: &drivers::virtio_vsock::VirtioVsockHdr,
        payload: &[u8],
    ) -> Option<u64> {
        let total = 44 + payload.len();
        let offset = index * VSOCK_PKT_BUF_BYTES;
        let buffer = self.tx_buf_va.add(offset);
        let hdr_bytes = hdr.encode();
        ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), buffer, 44);
        ptr::copy_nonoverlapping(payload.as_ptr(), buffer.add(44), payload.len());
        let descs = self.tx_ring_va as *mut VringDesc;
        let avail = self.tx_ring_va.add(512) as *mut VringAvail;
        ptr::write_volatile(
            descs.add(index),
            VringDesc {
                addr: self.tx_buf_phys + offset as u64,
                len: total as u32,
                flags: 0, // device-readable TX packet
                next: 0,
            },
        );
        let slot = self.tx_avail_idx as usize % VSOCK_QUEUE_SIZE as usize;
        ptr::write_volatile(&mut (*avail).ring[slot], index as u16);
        fence(Ordering::SeqCst);
        // Re-check for a transport-reset event after copying the payload and
        // writing the descriptor so a reset arriving during the copy never
        // publishes a pre-reset frame into `avail.idx`.
        if self.reset_tx_blocked || self.has_pending_event() {
            if self.has_pending_event() {
                VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
            }
            self.tx.cancel(index);
            return None;
        }
        // Sample the hardware RX watermark immediately before publishing
        // `avail.idx` so buffer copies and descriptor writes cannot widen the
        // pre-doorbell window.
        let watermark = self.current_rx_watermark();
        self.tx_avail_idx = self.tx_avail_idx.wrapping_add(1);
        ptr::write_volatile(&mut (*avail).idx, self.tx_avail_idx);
        fence(Ordering::SeqCst);

        let doorbell = (self.notify_va + (self.tx_notify_off as u64) * (self.notify_off_mul as u64))
            as *mut u16;
        ptr::write_volatile(doorbell, 1u16);
        Some(watermark)
    }

    unsafe fn drain_rx_packets(
        &mut self,
    ) -> Vec<(drivers::virtio_vsock::VirtioVsockHdr, Vec<u8>, u64)> {
        let mut out = Vec::new();
        if self.poisoned {
            return out;
        }
        let used = self.rx_ring_va.add(2048) as *mut VringUsed;
        let mut count = 0usize;
        while ptr::read_volatile(&(*used).idx) != self.rx_last_used_idx && count < VSOCK_RX_SLOTS {
            fence(Ordering::SeqCst);
            let used_slot = (self.rx_last_used_idx as usize) % (VSOCK_QUEUE_SIZE as usize);
            let elem = ptr::read_volatile(&(*used).ring[used_slot]);

            let desc_idx = elem.id as usize;
            let rx_len = (elem.len as usize).min(VSOCK_PKT_BUF_BYTES);
            if desc_idx < VSOCK_RX_SLOTS && rx_len >= 44 {
                let mut hdr_raw = [0u8; 44];
                ptr::copy_nonoverlapping(self.rx_buf_va[desc_idx], hdr_raw.as_mut_ptr(), 44);
                if let Some(hdr) = drivers::virtio_vsock::VirtioVsockHdr::decode(&hdr_raw) {
                    let declared_len = hdr.len as usize;
                    let avail_payload = rx_len - 44;
                    if declared_len > avail_payload {
                        // Truncated RX packet: never deliver a partial prefix. Forward
                        // `(hdr, empty)` so `deliver_host_vsock_packet` detects the length
                        // mismatch and resets the stream cleanly with ECONNRESET + RST.
                        if out.try_reserve(1).is_err() {
                            VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
                            break;
                        }
                        let pkt_seq = self.rx_completed_seq;
                        self.rx_completed_seq = self.rx_completed_seq.saturating_add(1);
                        self.rx_last_used_idx = self.rx_last_used_idx.wrapping_add(1);
                        count += 1;
                        out.push((hdr, Vec::new(), pkt_seq));
                        self.post_rx_slot(desc_idx);
                        continue;
                    }
                    let plen = declared_len;
                    // Reserve BOTH the staging payload and output slot BEFORE advancing
                    // `rx_last_used_idx` or reposting the descriptor so transient OOM
                    // retains the completed entry for retry without losing stream bytes.
                    let mut payload = Vec::new();
                    if payload.try_reserve_exact(plen).is_err() || out.try_reserve(1).is_err() {
                        VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
                        break;
                    }
                    payload.resize(plen, 0);
                    if plen > 0 {
                        ptr::copy_nonoverlapping(
                            self.rx_buf_va[desc_idx].add(44),
                            payload.as_mut_ptr(),
                            plen,
                        );
                    }
                    let pkt_seq = self.rx_completed_seq;
                    self.rx_completed_seq = self.rx_completed_seq.saturating_add(1);
                    self.rx_last_used_idx = self.rx_last_used_idx.wrapping_add(1);
                    count += 1;
                    if hdr.sock_type == drivers::virtio_vsock::VIRTIO_VSOCK_TYPE_STREAM
                        && hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST
                    {
                        // Drop any queued non-RST controls for the reset flow so
                        // a later reconnection on the same port cannot inherit them.
                        self.clear_non_rst_controls(
                            hdr.dst_cid,
                            hdr.src_cid,
                            hdr.dst_port,
                            hdr.src_port,
                        );
                    }
                    out.push((hdr, payload, pkt_seq));
                    self.post_rx_slot(desc_idx);
                    continue;
                }
            }
            self.rx_completed_seq = self.rx_completed_seq.saturating_add(1);
            self.rx_last_used_idx = self.rx_last_used_idx.wrapping_add(1);
            count += 1;
            if desc_idx < VSOCK_RX_SLOTS {
                self.post_rx_slot(desc_idx);
            }
        }
        out
    }
    /// Drain strictly the RX descriptors already completed when a transport
    /// reset was observed using fixed inline stack storage (zero heap
    /// allocation, so OOM can never drop or lose a post-reset REQUEST).
    ///
    /// - When the guest CID changed (`cid_changed == true`), preserve
    ///   zero-payload `VIRTIO_VSOCK_OP_REQUEST` packets addressed to `new_cid`
    ///   in the first fixed array (canceling on a matching `RST` later in the batch).
    /// - When the guest CID did not change (`cid_changed == false`), collect
    ///   discarded zero-payload `VIRTIO_VSOCK_OP_REQUEST` packets addressed to
    ///   `new_cid` in the second fixed array (canceling on a matching `RST`) so
    ///   the caller can promptly reply with `RST` after reset notification.
    unsafe fn drain_rx_packets_on_reset_into<const CAP: usize>(
        &mut self,
        new_cid: u64,
        cid_changed: bool,
        preserved: &mut [Option<(drivers::virtio_vsock::VirtioVsockHdr, u64)>; CAP],
        preserved_len: &mut usize,
        dropped_requests: &mut [Option<drivers::virtio_vsock::VirtioVsockHdr>; CAP],
        dropped_len: &mut usize,
    ) {
        if self.poisoned {
            return;
        }
        let used = self.rx_ring_va.add(2048) as *mut VringUsed;
        let end_used_idx = ptr::read_volatile(&(*used).idx);
        let mut count = 0usize;
        while self.rx_last_used_idx != end_used_idx && count < VSOCK_RX_SLOTS {
            fence(Ordering::SeqCst);
            let used_slot = (self.rx_last_used_idx as usize) % (VSOCK_QUEUE_SIZE as usize);
            let elem = ptr::read_volatile(&(*used).ring[used_slot]);
            let desc_idx = elem.id as usize;
            let rx_len = (elem.len as usize).min(VSOCK_PKT_BUF_BYTES);
            let pkt_seq = self.rx_completed_seq;
            self.rx_completed_seq = self.rx_completed_seq.saturating_add(1);
            if desc_idx < VSOCK_RX_SLOTS && rx_len >= 44 {
                let mut hdr_raw = [0u8; 44];
                ptr::copy_nonoverlapping(self.rx_buf_va[desc_idx], hdr_raw.as_mut_ptr(), 44);
                if let Some(hdr) = drivers::virtio_vsock::VirtioVsockHdr::decode(&hdr_raw) {
                    if hdr.dst_cid == new_cid
                        && hdr.sock_type == drivers::virtio_vsock::VIRTIO_VSOCK_TYPE_STREAM
                    {
                        if hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_REQUEST && hdr.len == 0
                        {
                            if cid_changed && *preserved_len < CAP {
                                preserved[*preserved_len] = Some((hdr, pkt_seq));
                                *preserved_len += 1;
                            } else if !cid_changed && *dropped_len < CAP {
                                dropped_requests[*dropped_len] = Some(hdr);
                                *dropped_len += 1;
                            }
                        } else if hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST {
                            // A matching STREAM RST later in the same reset batch cancels
                            // any tracked inbound REQUEST for that tuple.
                            for slot in preserved.iter_mut().take(*preserved_len) {
                                if let Some((h, _)) = *slot {
                                    if h.src_cid == hdr.src_cid
                                        && h.src_port == hdr.src_port
                                        && h.dst_port == hdr.dst_port
                                    {
                                        *slot = None;
                                    }
                                }
                            }
                            for slot in dropped_requests.iter_mut().take(*dropped_len) {
                                if let Some(h) = *slot {
                                    if h.src_cid == hdr.src_cid
                                        && h.src_port == hdr.src_port
                                        && h.dst_port == hdr.dst_port
                                    {
                                        *slot = None;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.rx_last_used_idx = self.rx_last_used_idx.wrapping_add(1);
            count += 1;
            if desc_idx < VSOCK_RX_SLOTS {
                self.post_rx_slot(desc_idx);
            }
        }
    }

    unsafe fn drain_rx_packets_on_reset<const CAP: usize>(
        &mut self,
        new_cid: u64,
        cid_changed: bool,
    ) -> (
        [Option<(drivers::virtio_vsock::VirtioVsockHdr, u64)>; CAP],
        usize,
        [Option<drivers::virtio_vsock::VirtioVsockHdr>; CAP],
        usize,
    ) {
        let mut preserved = [None; CAP];
        let mut preserved_len = 0usize;
        let mut dropped_requests = [None; CAP];
        let mut dropped_len = 0usize;
        self.drain_rx_packets_on_reset_into(
            new_cid,
            cid_changed,
            &mut preserved,
            &mut preserved_len,
            &mut dropped_requests,
            &mut dropped_len,
        );
        (preserved, preserved_len, dropped_requests, dropped_len)
    }
}

struct VirtioVsockPciTransport;

impl drivers::virtio_vsock::VsockHostTransport for VirtioVsockPciTransport {
    fn max_payload_bytes(&self) -> usize {
        VSOCK_PKT_BUF_BYTES - 44
    }

    fn send_packet(
        &self,
        hdr: &drivers::virtio_vsock::VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<(), ()> {
        self.try_send_packet(hdr, payload)?.then_some(()).ok_or(())
    }

    fn try_send_packet(
        &self,
        hdr: &drivers::virtio_vsock::VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<bool, ()> {
        self.try_send_packet_with_rx_epoch(hdr, payload)
            .map(|opt| opt.is_some())
    }

    fn try_send_packet_with_rx_epoch(
        &self,
        hdr: &drivers::virtio_vsock::VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<Option<u64>, ()> {
        let res = {
            let mut guard = VIRTIO_VSOCK_HW.lock();
            let Some(hw) = guard.as_mut() else {
                return Err(());
            };
            let sent = unsafe { hw.send_tx_packet(hdr, payload) };
            hw.publish_writable();
            sent
        };
        match res {
            Ok((accepted, rx_watermark, evicted)) => {
                if let Some(evicted_hdr) = evicted {
                    kernel_core::syscall::vsock_sock::requeue_evicted_control(&evicted_hdr);
                }
                Ok(accepted.then_some(rx_watermark))
            }
            Err(newly_poisoned) => {
                if newly_poisoned {
                    // Defer poison propagation to process-context soft progress:
                    // callers hold `VSOCK_TRANSPORT_TX_GATE.read()` (and RST
                    // paths hold `VSOCK_PENDING_RSTS`), so synchronous
                    // `notify_host_transport_poisoned()` would self-deadlock.
                    VSOCK_POISON_NOTIFY_PENDING.store(true, Ordering::Release);
                    VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
                    kernel_core::request_soft_progress_from_irq();
                }
                Err(())
            }
        }
    }

    fn poll_rx(&self) {
        drain_virtio_vsock_rx_process_context();
    }
}

/// IRQ-safe timer tick hint: schedules deferred process-context VirtIO-vsock RX
/// draining without acquiring spinlocks or allocating inside interrupt context.
pub fn signal_virtio_vsock_rx_irq_tick() {
    let hw_active = VSOCK_HW_ACTIVE.load(Ordering::Acquire)
        || VSOCK_POISON_NOTIFY_PENDING.load(Ordering::Acquire);
    if !hw_active
        && !GPU_PENDING.load(Ordering::Acquire)
        && !FS_HW_ACTIVE.load(Ordering::Acquire)
        && !kernel_core::syscall::vsock_sock::has_pending_host_connects()
    {
        return;
    }
    if (VSOCK_POLL_DIVIDER.fetch_add(1, Ordering::Relaxed) % 5) == 0 {
        VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
        kernel_core::request_soft_progress_from_irq();
        kernel_core::request_resched_from_irq();
    }
}

/// Combined process-context deferred hardware callback (registered in a single
/// soft-progress slot): services xHCI USB hotplug re-enumeration AND VirtIO-vsock
/// event/RX queues + connect timeouts.
pub fn poll_pci_hw_deferred() {
    if XHCI_MSI_PENDING.swap(false, Ordering::AcqRel) {
        if let Some(mut guard) = XHCI_RUNTIME.try_lock() {
            if let Some(rt) = guard.as_mut() {
                unsafe {
                    let (evs, count) = rt.drain_event_ring();
                    if count > 0 {
                        rt.process_transfer_events(&evs[..count]);
                    }
                }
            }
        } else {
            XHCI_MSI_PENDING.store(true, Ordering::Release);
            kernel_core::request_soft_progress_from_irq();
        }
    }
    kernel_core::evdev::drain_pending_mouse_disconnects();
    poll_xhci_hotplug_deferred();
    if GPU_PENDING.load(Ordering::Acquire) {
        if let Some(mut guard) = VIRTIO_GPU_HW.try_lock() {
            if let Some(hw) = guard.as_mut() {
                hw.ready();
                GPU_PENDING.store(hw.pending.is_some(), Ordering::Release);
            }
        }
    }
    if FS_HW_ACTIVE.load(Ordering::Acquire) {
        poll_virtio_fs_deferred();
    }
    poll_virtio_vsock_rx_deferred();
}

/// Drain completed VirtIO-vsock PCI RX packets strictly in safe process context
/// (invoked from `register_soft_progress_callback` or blocking vsock syscalls).
pub fn poll_virtio_vsock_rx_deferred() {
    if !VSOCK_RX_POLL_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    if VSOCK_HW_ACTIVE.load(Ordering::Acquire)
        || VSOCK_POISON_NOTIFY_PENDING.load(Ordering::Acquire)
    {
        drain_virtio_vsock_rx_process_context();
    }
    kernel_core::syscall::vsock_sock::expire_overdue_host_connects();
}

fn drain_virtio_vsock_rx_process_context() {
    let Some(_deliver_guard) = VSOCK_RX_DELIVER_LOCK.try_lock() else {
        VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
        kernel_core::request_soft_progress_from_irq();
        return;
    };
    const RESET_BATCH_CAP: usize = VSOCK_RX_SLOTS * 2;
    let (
        reset_cid,
        packets,
        preserved_reset_requests,
        preserved_reset_len,
        dropped_reset_requests,
        dropped_reset_len,
        control_ready,
    ) = {
        let Some(mut guard) = VIRTIO_VSOCK_HW.try_lock() else {
            VSOCK_RX_POLL_PENDING.store(true, Ordering::Release);
            kernel_core::request_soft_progress_from_irq();
            return;
        };
        let Some(hw) = guard.as_mut() else {
            return;
        };
        let reset_cid = unsafe { hw.drain_event_queue() };
        if reset_cid.is_some() {
            // Block any new TX ring submissions until `notify_host_transport_reset_with`
            // acquires `VSOCK_TRANSPORT_TX_GATE.write()` and advances
            // `VSOCK_TRANSPORT_GEN`, and clear pre-reset controls BEFORE `reap_tx()`
            // so reaping completed TX descriptors cannot post stale controls.
            hw.reset_tx_blocked = true;
            hw.controls.clear();
        }
        // Drain RX BEFORE `reap_tx()` so any incoming STREAM `OP_REQUEST` purges
        // obsolete queued RST/SHUTDOWN controls for that tuple before `reap_tx()`
        // can flush queued controls onto the TX ring.
        let (effective_reset_cid, packets, preserved, preserved_len, dropped, dropped_len) =
            if let Some(cid) = reset_cid {
                let cid_changed = cid >= 3 && cid != drivers::virtio_vsock::local_cid();
                let (p, p_len, d, d_len) =
                    unsafe { hw.drain_rx_packets_on_reset::<RESET_BATCH_CAP>(cid, cid_changed) };
                (Some(cid), Vec::new(), p, p_len, d, d_len)
            } else {
                let drained = unsafe { hw.drain_rx_packets() };
                // Re-check the event queue AFTER draining RX: if a CID-changing
                // (or same-CID) transport reset arrived between the initial
                // event check and `drain_rx_packets()`, reclassify this batch
                // as a reset batch so a new-CID REQUEST is preserved rather
                // than silently discarded under the obsolete CID.
                if let Some(late_cid) = unsafe { hw.drain_event_queue() } {
                    hw.reset_tx_blocked = true;
                    hw.controls.clear();
                    let cid_changed =
                        late_cid >= 3 && late_cid != drivers::virtio_vsock::local_cid();
                    let mut p = [None; RESET_BATCH_CAP];
                    let mut p_len = 0usize;
                    let mut d = [None; RESET_BATCH_CAP];
                    let mut d_len = 0usize;
                    for (hdr, payload, pkt_seq) in drained {
                        if hdr.dst_cid == late_cid
                            && hdr.sock_type == drivers::virtio_vsock::VIRTIO_VSOCK_TYPE_STREAM
                        {
                            if hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_REQUEST
                                && hdr.len == 0
                                && payload.is_empty()
                            {
                                if cid_changed && p_len < RESET_BATCH_CAP {
                                    p[p_len] = Some((hdr, pkt_seq));
                                    p_len += 1;
                                } else if !cid_changed && d_len < RESET_BATCH_CAP {
                                    d[d_len] = Some(hdr);
                                    d_len += 1;
                                }
                            } else if hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST {
                                for slot in p.iter_mut().take(p_len) {
                                    if let Some((h, _)) = *slot {
                                        if h.src_cid == hdr.src_cid
                                            && h.src_port == hdr.src_port
                                            && h.dst_port == hdr.dst_port
                                        {
                                            *slot = None;
                                        }
                                    }
                                }
                                for slot in d.iter_mut().take(d_len) {
                                    if let Some(h) = *slot {
                                        if h.src_cid == hdr.src_cid
                                            && h.src_port == hdr.src_port
                                            && h.dst_port == hdr.dst_port
                                        {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // If `drain_rx_packets()` stopped early (e.g. under OOM),
                    // also drain any remaining completed RX descriptors
                    // allocation-free into the same `RESET_BATCH_CAP` arrays
                    // so matching RSTs cancel earlier REQUESTs and no pre-reset
                    // descriptor survives.
                    unsafe {
                        hw.drain_rx_packets_on_reset_into(
                            late_cid,
                            cid_changed,
                            &mut p,
                            &mut p_len,
                            &mut d,
                            &mut d_len,
                        );
                    }
                    (Some(late_cid), Vec::new(), p, p_len, d, d_len)
                } else {
                    (
                        None,
                        drained,
                        [None; RESET_BATCH_CAP],
                        0,
                        [None; RESET_BATCH_CAP],
                        0,
                    )
                }
            };
        if let Err(newly_poisoned) = unsafe { hw.reap_tx() } {
            let deferred_poison = VSOCK_POISON_NOTIFY_PENDING.swap(false, Ordering::AcqRel);
            drop(guard);
            if newly_poisoned || deferred_poison {
                kernel_core::syscall::vsock_sock::notify_host_transport_reset_with(None, || {
                    if let Some(hw) = VIRTIO_VSOCK_HW.lock().as_mut() {
                        hw.controls.clear();
                        hw.reset_tx_blocked = false;
                    }
                });
            } else if effective_reset_cid.is_some() {
                if let Some(hw) = VIRTIO_VSOCK_HW.lock().as_mut() {
                    hw.reset_tx_blocked = false;
                }
            }
            return;
        }
        hw.publish_writable();
        // A free TX head allows draining pending RSTs (which post directly to
        // the TX ring) and retryable controls even while data writes block.
        let control_ready = hw.tx.can_claim(0);
        (
            effective_reset_cid,
            packets,
            preserved,
            preserved_len,
            dropped,
            dropped_len,
            control_ready,
        )
    };
    if let Some(cid) = reset_cid {
        // Quiesce all in-flight TX holders under `VSOCK_TRANSPORT_TX_GATE.write()`,
        // advance `VSOCK_TRANSPORT_GEN`, and only then clear the PCI control FIFO
        // and lift `reset_tx_blocked` so no pre-reset sender can post to the TX
        // ring or enqueue a stale RST across the reset.
        kernel_core::syscall::vsock_sock::notify_host_transport_reset_with(Some(cid), || {
            if let Some(hw) = VIRTIO_VSOCK_HW.lock().as_mut() {
                hw.controls.clear();
                hw.reset_tx_blocked = false;
            }
        });
        // Reject any inbound REQUESTs discarded during a same-CID reset window
        // so a racing post-reset peer receives a prompt RST instead of timing out.
        for hdr in dropped_reset_requests
            .into_iter()
            .take(dropped_reset_len)
            .flatten()
        {
            kernel_core::syscall::vsock_sock::reject_dropped_reset_request(&hdr);
        }
        // Deliver any preserved post-reset inbound REQUESTs addressed to a newly
        // migrated guest CID after `local_cid` and `VSOCK_TRANSPORT_GEN` updated.
        for (hdr, pkt_seq) in preserved_reset_requests
            .into_iter()
            .take(preserved_reset_len)
            .flatten()
        {
            kernel_core::syscall::vsock_sock::deliver_host_vsock_packet_at_epoch(
                &hdr,
                &[],
                pkt_seq,
            );
        }
    } else {
        for idx in 0..packets.len() {
            let (hdr, ref payload, pkt_seq) = packets[idx];
            if hdr.sock_type == drivers::virtio_vsock::VIRTIO_VSOCK_TYPE_STREAM
                && ((hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_REQUEST
                    && hdr.len == 0
                    && payload.is_empty())
                    || hdr.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_CREDIT_REQUEST)
            {
                // If a cancelling STREAM RST for the same tuple already arrived
                // in this same RX batch, skip creating a dead accept-queue child
                // or queuing a fresh CREDIT_UPDATE after `drain_rx_packets`
                // already purged queued controls for the reset flow.
                let cancelled_in_batch = packets[idx + 1..].iter().any(|(later, _, _)| {
                    later.sock_type == drivers::virtio_vsock::VIRTIO_VSOCK_TYPE_STREAM
                        && later.op == drivers::virtio_vsock::VIRTIO_VSOCK_OP_RST
                        && later.src_cid == hdr.src_cid
                        && later.dst_cid == hdr.dst_cid
                        && later.src_port == hdr.src_port
                        && later.dst_port == hdr.dst_port
                });
                if cancelled_in_batch {
                    continue;
                }
            }
            kernel_core::syscall::vsock_sock::deliver_host_vsock_packet_at_epoch(
                &hdr, payload, pkt_seq,
            );
        }
    }
    drop(_deliver_guard);
    kernel_core::syscall::vsock_sock::service_host_tx(
        VSOCK_TX_WAKE_PENDING.swap(false, Ordering::AcqRel),
        control_ready,
    );
}

/// Probe a VirtIO-vsock PCI (`0x1AF4:0x1053`) device: read its hypervisor-assigned
/// `guest_cid` from `DEVICE_CFG`, and when raw PCI DMA is permitted, initialize its
/// RX/TX virtqueues and register a live `VsockHostTransport`.
pub fn init_virtio_vsock_hw(iommu_required: bool) -> Option<u64> {
    let found = drivers::bus::pci_scan_matching(|d| {
        d.vendor_id == drivers::virtio_vsock::VIRTIO_VSOCK_PCI_VENDOR
            && d.device_id == drivers::virtio_vsock::VIRTIO_VSOCK_PCI_DEVICE
    });
    let dev = found.first()?;
    let caps = scan_virtio_pci_caps(dev.bus, dev.device, dev.function)?;
    let dev_cap = caps.device?;
    let mut probe = VirtioBarProbe::new(dev.bus, dev.device, dev.function);
    let device = probe.window(dev_cap, 8, 4)?;
    let dev_in_page = device.in_page;
    // Preserve CID-only discovery when queue DMA is disallowed. Complete
    // any additional sizing probes before touching the device config.
    let queue_windows = if raw_pci_dma_permitted(iommu_required) {
        probe
            .window(caps.common, 0x38, 4)
            .zip(probe.window(caps.notify, 2, 2))
    } else {
        None
    };
    let mut fa = mm::FrameAllocator::new();
    let dev_map_va = VIRTIO_VSOCK_MMIO_VIRT_BASE;
    unsafe {
        mm::map_mmio(
            VirtAddr::new(dev_map_va),
            device.page,
            device.map_len,
            &mut fa,
        )
        .ok()?;
    }
    pci_enable_command_bits(dev.bus, dev.device, dev.function, 0x0002); // Memory Space only
    let dev_va = dev_map_va + dev_in_page;
    let lo = unsafe { ptr::read_volatile(dev_va as *const u32) } as u64;
    let hi = unsafe { ptr::read_volatile((dev_va + 4) as *const u32) } as u64;
    let cid = lo | (hi << 32);
    if cid < 3 {
        return None;
    }
    drivers::virtio_vsock::set_local_cid(cid);

    if let Some((common, notify)) = queue_windows {
        let notify_in_page = notify.in_page;
        let common_map_va = VIRTIO_VSOCK_MMIO_VIRT_BASE + 0x1_0000;
        let notify_map_va = VIRTIO_VSOCK_MMIO_VIRT_BASE + 0x2_0000;
        if unsafe {
            mm::map_mmio(
                VirtAddr::new(common_map_va),
                common.page,
                common.map_len,
                &mut fa,
            )
            .is_ok()
                && mm::map_mmio(
                    VirtAddr::new(notify_map_va),
                    notify.page,
                    notify.map_len,
                    &mut fa,
                )
                .is_ok()
        } {
            let common_va = common_map_va + common.in_page;
            let notify_va = notify_map_va + notify_in_page;
            let mut rx_ring = None;
            let mut tx_ring = None;
            let mut tx_buf = None;
            let mut event_ring = None;
            let mut event_buf = None;
            let mut rx_buf_phys = [0u64; VSOCK_RX_SLOTS];
            let mut rx_buf_va = [ptr::null_mut::<u8>(); VSOCK_RX_SLOTS];
            let mut controls = alloc::collections::VecDeque::new();
            let mut alloc_ok = controls.try_reserve_exact(VSOCK_CONTROL_CAP).is_ok();
            if alloc_ok {
                rx_ring = alloc_zeroed_dma_page();
                alloc_ok = rx_ring.is_some();
            }
            if alloc_ok {
                tx_ring = alloc_zeroed_dma_page();
                alloc_ok = tx_ring.is_some();
            }
            if alloc_ok {
                tx_buf = alloc_contiguous_dma_pages(VSOCK_QUEUE_SIZE as usize);
                alloc_ok = tx_buf.is_some();
            }
            if alloc_ok {
                event_ring = alloc_zeroed_dma_page();
                alloc_ok = event_ring.is_some();
            }
            if alloc_ok {
                event_buf = alloc_zeroed_dma_page();
                alloc_ok = event_buf.is_some();
            }
            if alloc_ok {
                for i in 0..VSOCK_RX_SLOTS {
                    if let Some((p, v)) = alloc_zeroed_dma_page() {
                        rx_buf_phys[i] = p;
                        rx_buf_va[i] = v;
                    } else {
                        alloc_ok = false;
                        break;
                    }
                }
            }
            let free_vsock_dma =
                |rx_ring: Option<(u64, *mut u8)>,
                 tx_ring: Option<(u64, *mut u8)>,
                 tx_buf: Option<(u64, *mut u8)>,
                 event_ring: Option<(u64, *mut u8)>,
                 event_buf: Option<(u64, *mut u8)>,
                 rx_buf_phys: &[u64; VSOCK_RX_SLOTS]| {
                    for &p in rx_buf_phys {
                        free_dma_page(p);
                    }
                    if let Some((p, _)) = event_buf {
                        free_dma_page(p);
                    }
                    if let Some((p, _)) = event_ring {
                        free_dma_page(p);
                    }
                    if let Some((p, _)) = tx_buf {
                        free_contiguous_dma_pages(p, VSOCK_QUEUE_SIZE as usize);
                    }
                    if let Some((p, _)) = tx_ring {
                        free_dma_page(p);
                    }
                    if let Some((p, _)) = rx_ring {
                        free_dma_page(p);
                    }
                };
            if !alloc_ok {
                free_vsock_dma(
                    rx_ring,
                    tx_ring,
                    tx_buf,
                    event_ring,
                    event_buf,
                    &rx_buf_phys,
                );
            } else {
                let (rx_ring_phys, rx_ring_va) = rx_ring.unwrap();
                let (tx_ring_phys, tx_ring_va) = tx_ring.unwrap();
                let (tx_buf_phys, tx_buf_va) = tx_buf.unwrap();
                let (event_ring_phys, event_ring_va) = event_ring.unwrap();
                let (event_buf_phys, event_buf_va) = event_buf.unwrap();
                pci_enable_command_bits(dev.bus, dev.device, dev.function, 0x0006);
                let mut bm_guard = BusMasterRollbackGuard::new(dev.bus, dev.device, dev.function);
                let notify_mul = caps.notify.extra as u64;
                let setup_ok = unsafe {
                    if !virtio_reset_and_wait(common_va) {
                        None
                    } else {
                        ptr::write_volatile((common_va + 0x14) as *mut u8, 3u8);
                        ptr::write_volatile((common_va + 0x00) as *mut u32, 0u32);
                        let _f0 = ptr::read_volatile((common_va + 0x04) as *const u32);
                        ptr::write_volatile((common_va + 0x00) as *mut u32, 1u32);
                        let f1 = ptr::read_volatile((common_va + 0x04) as *const u32);
                        ptr::write_volatile((common_va + 0x08) as *mut u32, 0u32);
                        ptr::write_volatile((common_va + 0x0C) as *mut u32, 0u32);
                        ptr::write_volatile((common_va + 0x08) as *mut u32, 1u32);
                        ptr::write_volatile((common_va + 0x0C) as *mut u32, f1 & 1u32);
                        ptr::write_volatile((common_va + 0x14) as *mut u8, 11u8);
                        if (ptr::read_volatile((common_va + 0x14) as *const u8) & 8) == 0 {
                            None
                        } else {
                            let config_q = |q_idx: u16, ring_phys: u64| -> Option<u16> {
                                ptr::write_volatile((common_va + 0x16) as *mut u16, q_idx);
                                let max_q = ptr::read_volatile((common_va + 0x18) as *const u16);
                                if max_q < VSOCK_QUEUE_SIZE {
                                    return None;
                                }
                                ptr::write_volatile(
                                    (common_va + 0x18) as *mut u16,
                                    VSOCK_QUEUE_SIZE,
                                );
                                let q_off = ptr::read_volatile((common_va + 0x1E) as *const u16);
                                let rel = (q_off as u64).checked_mul(notify_mul)?;
                                if rel & 1 != 0
                                    || rel.checked_add(2)? > caps.notify.length as u64
                                    || notify_in_page.checked_add(rel)?.checked_add(2)?
                                        > notify.map_len as u64
                                {
                                    return None;
                                }
                                let desc_phys = ring_phys;
                                let avail_phys = ring_phys + 512;
                                let used_phys = ring_phys + 2048;
                                ptr::write_volatile(
                                    (common_va + 0x20) as *mut u32,
                                    desc_phys as u32,
                                );
                                ptr::write_volatile(
                                    (common_va + 0x24) as *mut u32,
                                    (desc_phys >> 32) as u32,
                                );
                                ptr::write_volatile(
                                    (common_va + 0x28) as *mut u32,
                                    avail_phys as u32,
                                );
                                ptr::write_volatile(
                                    (common_va + 0x2C) as *mut u32,
                                    (avail_phys >> 32) as u32,
                                );
                                ptr::write_volatile(
                                    (common_va + 0x30) as *mut u32,
                                    used_phys as u32,
                                );
                                ptr::write_volatile(
                                    (common_va + 0x34) as *mut u32,
                                    (used_phys >> 32) as u32,
                                );
                                ptr::write_volatile((common_va + 0x1C) as *mut u16, 1u16);
                                Some(q_off)
                            };
                            match (
                                config_q(0, rx_ring_phys),
                                config_q(1, tx_ring_phys),
                                config_q(2, event_ring_phys),
                            ) {
                                (Some(rx_off), Some(tx_off), Some(ev_off)) => {
                                    ptr::write_volatile((common_va + 0x14) as *mut u8, 15u8);
                                    Some((rx_off, tx_off, ev_off))
                                }
                                _ => None,
                            }
                        }
                    }
                };
                if let Some((rx_notify_off, tx_notify_off, event_notify_off)) = setup_ok {
                    let mut state = VirtioVsockPciState {
                        bdf: (dev.bus, dev.device, dev.function),
                        common_va,
                        notify_va,
                        dev_va,
                        notify_off_mul: caps.notify.extra,
                        rx_notify_off,
                        tx_notify_off,
                        event_notify_off,
                        rx_ring_va,
                        tx_ring_va,
                        event_ring_va,
                        rx_buf_phys,
                        rx_buf_va,
                        tx_buf_phys,
                        tx_buf_va,
                        event_buf_phys,
                        event_buf_va,
                        rx_avail_idx: 0,
                        rx_last_used_idx: 0,
                        rx_completed_seq: 1,
                        tx_avail_idx: 0,
                        tx: InFlight::new(),
                        controls,
                        event_avail_idx: 0,
                        event_last_used_idx: 0,
                        poisoned: false,
                        reset_tx_blocked: false,
                    };
                    for i in 0..VSOCK_RX_SLOTS {
                        unsafe {
                            state.post_rx_slot(i);
                        }
                    }
                    for i in 0..VSOCK_EVENT_SLOTS {
                        unsafe {
                            state.post_event_slot(i);
                        }
                    }
                    bm_guard.disarm();
                    *VIRTIO_VSOCK_HW.lock() = Some(state);
                    VSOCK_HW_ACTIVE.store(true, Ordering::Release);
                    drivers::virtio_vsock::register_host_transport(Arc::new(
                        VirtioVsockPciTransport,
                    ));
                } else {
                    let reset_ok = unsafe { virtio_reset_and_wait(common_va) };
                    drop(bm_guard);
                    if reset_ok {
                        free_vsock_dma(
                            rx_ring,
                            tx_ring,
                            tx_buf,
                            event_ring,
                            event_buf,
                            &rx_buf_phys,
                        );
                    }
                }
            }
        }
    }

    Some(cid)
}
