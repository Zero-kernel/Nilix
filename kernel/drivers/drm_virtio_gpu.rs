//! DRM/KMS Mode-Setting Core (`/dev/dri/card0`) & VirtIO-GPU 2D Protocol.
//!
//! Implements:
//! - Linux DRM/KMS dumb-buffer management (`create_dumb`, `destroy_dumb`, stride/size
//!   alignment, bounded pixel storage) and CRTC/Connector mode-setting + page-flip.
//! - VirtIO-GPU 1.1 2D control-queue wire commands (`GET_DISPLAY_INFO`,
//!   `RESOURCE_CREATE_2D`, `RESOURCE_ATTACH_BACKING`, `SET_SCANOUT`,
//!   `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`, `RESOURCE_UNREF`).

use alloc::boxed::Box;
use alloc::format;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use spin::Mutex;

/// VirtIO-GPU PCI vendor/device ID (modern transitional/1.0).
pub const VIRTIO_GPU_PCI_VENDOR: u16 = 0x1AF4;
pub const VIRTIO_GPU_PCI_DEVICE: u16 = 0x1050;

/// VirtIO-GPU 2D control command types (VirtIO Spec §5.7.6.7).
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;

/// VirtIO-GPU 2D pixel format: B8G8R8X8_UNORM.
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;

/// DRM fourcc `XRGB8888` (`'X', 'R', '2', '4'`).
pub const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258;
/// DRM fourcc `ARGB8888` (`'A', 'R', '2', '4'`).
pub const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241;

/// 24-byte VirtIO-GPU control queue header (`struct virtio_gpu_ctrl_hdr`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtioGpuCtrlHdr {
    pub cmd_type: u32,
    pub flags: u32,
    pub fence_id: u64,
    pub ctx_id: u32,
    pub ring_idx: u8,
    pub padding: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<VirtioGpuCtrlHdr>() == 24);

impl VirtioGpuCtrlHdr {
    pub const fn new(cmd_type: u32, fence_id: u64) -> Self {
        Self {
            cmd_type,
            flags: if fence_id != 0 { 1 } else { 0 },
            fence_id,
            ctx_id: 0,
            ring_idx: 0,
            padding: [0; 3],
        }
    }

    pub fn encode(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&self.cmd_type.to_le_bytes());
        out[4..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.fence_id.to_le_bytes());
        out[16..20].copy_from_slice(&self.ctx_id.to_le_bytes());
        out[20] = self.ring_idx;
        out
    }

    /// A fenced request with no response payload can succeed or explicitly
    /// fail. An unrelated or malformed reply says nothing about DMA ownership.
    pub fn nodata_result(&self) -> Option<bool> {
        match self.cmd_type {
            VIRTIO_GPU_RESP_OK_NODATA => Some(true),
            0x1200..=0x1205 => Some(false), // RESP_ERR_UNSPEC .. RESP_ERR_INVALID_PARAMETER
            _ => None,
        }
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 24 {
            return None;
        }
        Some(Self {
            cmd_type: u32::from_le_bytes(raw[0..4].try_into().ok()?),
            flags: u32::from_le_bytes(raw[4..8].try_into().ok()?),
            fence_id: u64::from_le_bytes(raw[8..16].try_into().ok()?),
            ctx_id: u32::from_le_bytes(raw[16..20].try_into().ok()?),
            ring_idx: raw[20],
            padding: [raw[21], raw[22], raw[23]],
        })
    }
}

/// Encode `VIRTIO_GPU_CMD_RESOURCE_CREATE_2D` (40 bytes).
pub fn encode_gpu_resource_create_2d(
    resource_id: u32,
    format: u32,
    width: u32,
    height: u32,
) -> [u8; 40] {
    let mut out = [0u8; 40];
    out[0..24]
        .copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_CREATE_2D, 0).encode());
    out[24..28].copy_from_slice(&resource_id.to_le_bytes());
    out[28..32].copy_from_slice(&format.to_le_bytes());
    out[32..36].copy_from_slice(&width.to_le_bytes());
    out[36..40].copy_from_slice(&height.to_le_bytes());
    out
}

/// Encode `VIRTIO_GPU_CMD_SET_SCANOUT` (48 bytes).
pub fn encode_gpu_set_scanout(
    scanout_id: u32,
    resource_id: u32,
    width: u32,
    height: u32,
) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..24].copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_SET_SCANOUT, 0).encode());
    // rect: x=0, y=0, width, height
    out[32..36].copy_from_slice(&width.to_le_bytes());
    out[36..40].copy_from_slice(&height.to_le_bytes());
    out[40..44].copy_from_slice(&scanout_id.to_le_bytes());
    out[44..48].copy_from_slice(&resource_id.to_le_bytes());
    out
}

/// Encode `VIRTIO_GPU_CMD_GET_DISPLAY_INFO` (24 bytes).
pub fn encode_gpu_get_display_info() -> [u8; 24] {
    VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_GET_DISPLAY_INFO, 0).encode()
}

/// Buddy orders 0..=10 cover up to 1024 contiguous 4 KiB pages.
const GPU_SEGMENT_BYTES: usize = 4096 << 10;
const GPU_MAX_SEGMENTS: usize = 4;
pub const GPU_MAX_SCANOUT_BYTES: usize = GPU_MAX_SEGMENTS * GPU_SEGMENT_BYTES;

fn supported_gpu_mode(width: u32, height: u32) -> bool {
    (320..=DrmKmsDevice::MAX_DIM).contains(&width)
        && (200..=DrmKmsDevice::MAX_DIM).contains(&height)
        && u64::from(width) * u64::from(height) <= (GPU_MAX_SCANOUT_BYTES / 4) as u64
}

/// Decode scanout 0 `(width, height)` from a `VIRTIO_GPU_RESP_OK_DISPLAY_INFO` response.
pub fn decode_gpu_display_info(resp: &[u8]) -> Option<(u32, u32)> {
    let hdr = VirtioGpuCtrlHdr::decode(resp)?;
    if hdr.cmd_type != VIRTIO_GPU_RESP_OK_DISPLAY_INFO || resp.len() < 48 {
        return None;
    }
    // pmodes[0]: rect { x(24..28), y(28..32), width(32..36), height(36..40) }, enabled(40..44)
    let w = u32::from_le_bytes(resp[32..36].try_into().ok()?);
    let h = u32::from_le_bytes(resp[36..40].try_into().ok()?);
    let enabled = u32::from_le_bytes(resp[40..44].try_into().ok()?);
    (enabled != 0 && supported_gpu_mode(w, h)).then_some((w, h))
}

/// The owner of each buddy allocation is kept separately from its wire
/// length. Dropping a partially built backing releases every acquired block.
pub struct GpuBacking<S> {
    segments: [Option<S>; GPU_MAX_SEGMENTS],
    entries: [(u64, u32); GPU_MAX_SEGMENTS],
    count: usize,
}

impl<S> GpuBacking<S> {
    /// Allocate power-of-two page counts, advertising only the pixel bytes.
    pub fn try_new(
        mut bytes: usize,
        mut alloc_seg: impl FnMut(usize) -> Option<(u64, S)>,
    ) -> Option<Self> {
        if !(1..=GPU_MAX_SCANOUT_BYTES).contains(&bytes) {
            return None;
        }
        let mut backing = Self {
            segments: core::array::from_fn(|_| None),
            entries: [(0, 0); GPU_MAX_SEGMENTS],
            count: 0,
        };
        while bytes != 0 {
            let len = bytes.min(GPU_SEGMENT_BYTES);
            let pages = len.div_ceil(4096).next_power_of_two();
            let (phys, segment) = alloc_seg(pages)?;
            backing.segments[backing.count] = Some(segment);
            backing.entries[backing.count] = (phys, len as u32);
            backing.count += 1;
            bytes -= len;
        }
        Some(backing)
    }

    pub fn entries(&self) -> &[(u64, u32)] {
        &self.entries[..self.count]
    }
}

impl<S: AsMut<[u8]>> GpuBacking<S> {
    /// Repack pitched source rows, including rows split across two segments.
    /// The source callback must fill each requested chunk before publication.
    pub fn copy_pixels(
        &mut self,
        row_bytes: usize,
        pitch: usize,
        read_at: &mut dyn FnMut(usize, &mut [u8]) -> usize,
    ) -> bool {
        if row_bytes == 0 || pitch < row_bytes {
            return false;
        }
        let mut offset = 0usize;
        for (segment, &(_, len)) in self.segments.iter_mut().flatten().zip(&self.entries) {
            let Some(mut dst) = segment.as_mut().get_mut(..len as usize) else {
                return false;
            };
            while !dst.is_empty() {
                let x = offset % row_bytes;
                let Some(src) = (offset / row_bytes)
                    .checked_mul(pitch)
                    .and_then(|y| y.checked_add(x))
                else {
                    return false;
                };
                let n = dst.len().min(row_bytes - x);
                if read_at(src, &mut dst[..n]) != n {
                    return false;
                }
                dst = &mut dst[n..];
                offset += n;
            }
        }
        true
    }
}

/// Encode a bounded scatter-gather RESOURCE_ATTACH_BACKING request without
/// allocating. Only the returned prefix belongs in the control descriptor.
pub fn encode_gpu_resource_attach_backing(
    resource_id: u32,
    entries: &[(u64, u32)],
) -> Option<([u8; 32 + 16 * GPU_MAX_SEGMENTS], usize)> {
    if entries.is_empty() || entries.len() > GPU_MAX_SEGMENTS {
        return None;
    }
    let mut out = [0u8; 32 + 16 * GPU_MAX_SEGMENTS];
    out[0..24].copy_from_slice(
        &VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, 0).encode(),
    );
    out[24..28].copy_from_slice(&resource_id.to_le_bytes());
    out[28..32].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for (slot, &(addr, len)) in out[32..].chunks_exact_mut(16).zip(entries) {
        if len == 0 || addr.checked_add(u64::from(len)).is_none() {
            return None;
        }
        slot[..8].copy_from_slice(&addr.to_le_bytes());
        slot[8..12].copy_from_slice(&len.to_le_bytes());
    }
    Some((out, 32 + entries.len() * 16))
}

/// Encode `VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D` (56 bytes).
pub fn encode_gpu_transfer_to_host_2d(
    resource_id: u32,
    width: u32,
    height: u32,
    offset: u64,
) -> [u8; 56] {
    let mut out = [0u8; 56];
    out[0..24]
        .copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, 0).encode());
    // rect: x=0, y=0, width, height
    out[32..36].copy_from_slice(&width.to_le_bytes());
    out[36..40].copy_from_slice(&height.to_le_bytes());
    out[40..48].copy_from_slice(&offset.to_le_bytes());
    out[48..52].copy_from_slice(&resource_id.to_le_bytes());
    out
}

/// Encode `VIRTIO_GPU_CMD_RESOURCE_UNREF` (32 bytes).
pub fn encode_gpu_resource_unref(resource_id: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..24].copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_UNREF, 0).encode());
    out[24..28].copy_from_slice(&resource_id.to_le_bytes());
    out
}

/// Encode `VIRTIO_GPU_CMD_RESOURCE_FLUSH` (48 bytes).
pub fn encode_gpu_resource_flush(resource_id: u32, width: u32, height: u32) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..24].copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_FLUSH, 0).encode());
    out[32..36].copy_from_slice(&width.to_le_bytes());
    out[36..40].copy_from_slice(&height.to_le_bytes());
    out[40..44].copy_from_slice(&resource_id.to_le_bytes());
    out
}

// ============================================================================
// DRM / KMS Dumb Buffer & CRTC Mode-Setting Device
// ============================================================================

/// Display mode advertised by a DRM connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrmModeInfo {
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
}

/// DRM dumb framebuffer handle (`DRM_IOCTL_MODE_CREATE_DUMB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrmDumbBuffer {
    pub handle: u32,
    pub resource_id: u32,
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub pitch: u32,
    pub size: u64,
}

/// Fixed per-handle fake mmap offset stride (128 MiB per dumb buffer slot;
/// MUST remain `>= DRM_MAX_DUMB_BYTES` so adjacent dumb buffer mappings never overlap).
pub const DRM_DUMB_MMAP_STRIDE: u64 = 128 * 1024 * 1024;
/// Maximum pixel bytes per single dumb buffer (128 MiB, covers 8K RGBA buffers).
pub const DRM_MAX_DUMB_BYTES: u64 = 128 * 1024 * 1024;
/// Global hard cap on live dumb-buffer backing objects across handles,
/// registered framebuffers, and exported PRIME/dma-buf file descriptors.
pub const DRM_MAX_LIVE_BACKINGS: usize = 1024;
/// Default for hosted tests. The kernel replaces it with half of managed
/// RAM at boot, even if that is smaller than the default.
pub const DRM_MAX_LIVE_DUMB_BYTES: u64 = 512 * 1024 * 1024;

static RUNTIME_DRM_MAX_LIVE_DUMB_BYTES: AtomicU64 = AtomicU64::new(DRM_MAX_LIVE_DUMB_BYTES);
/// Zero bytes identifies a free slot. A PRIME export can outlive all
/// handles, so each charge follows the physical backing until its last drop.
/// One leaf lock covers reservation and release. No allocator runs under it.
static LIVE_DUMB: Mutex<[(u64, u64); DRM_MAX_LIVE_BACKINGS]> =
    Mutex::new([(0, 0); DRM_MAX_LIVE_BACKINGS]);

pub fn set_runtime_max_live_dumb_bytes(bytes: u64) {
    RUNTIME_DRM_MAX_LIVE_DUMB_BYTES.store(bytes, Ordering::Release);
}

#[inline]
pub fn runtime_max_live_dumb_bytes() -> u64 {
    RUNTIME_DRM_MAX_LIVE_DUMB_BYTES.load(Ordering::Acquire)
}

/// Each open client gets at most a quarter of a table or byte budget.
/// Keep the last quarter for the current master. Count old master objects
/// against normal use after handoff, without revoking live references.
fn share_fits(
    owner_id: u64,
    master: Option<u64>,
    used: impl Iterator<Item = (u64, u64)>,
    limit: u64,
    additional: u64,
) -> bool {
    let mut total = 0u64;
    let mut own = 0u64;
    let mut ordinary = 0u64;
    for (id, amount) in used.chain(core::iter::once((owner_id, additional))) {
        total = total.saturating_add(amount);
        if id == owner_id {
            own = own.saturating_add(amount);
        }
        if Some(id) != master {
            ordinary = ordinary.saturating_add(amount);
        }
    }
    total <= limit
        && own <= limit / 4
        && (master == Some(owner_id) || ordinary <= limit - limit / 4)
}

struct DrmBackingQuota {
    slot: usize,
    as_master: bool,
}

impl DrmBackingQuota {
    fn try_reserve(owner_id: u64, master: Option<u64>, bytes: u64) -> Result<Self, ()> {
        let mut slots = LIVE_DUMB.lock();
        let live = slots.iter().copied().filter(|(_, size)| *size != 0);
        if bytes == 0
            || !share_fits(
                owner_id,
                master,
                live.clone().map(|(id, _)| (id, 1)),
                DRM_MAX_LIVE_BACKINGS as u64,
                1,
            )
            || !share_fits(owner_id, master, live, runtime_max_live_dumb_bytes(), bytes)
        {
            return Err(());
        }
        let slot = slots.iter().position(|(_, size)| *size == 0).ok_or(())?;
        slots[slot] = (owner_id, bytes);
        Ok(Self {
            slot,
            as_master: master == Some(owner_id),
        })
    }
}

impl Drop for DrmBackingQuota {
    fn drop(&mut self) {
        LIVE_DUMB.lock()[self.slot] = (0, 0);
    }
}

pub fn live_dumb_backing_usage() -> (usize, u64) {
    LIVE_DUMB
        .lock()
        .iter()
        .filter(|(_, bytes)| *bytes != 0)
        .fold((0, 0), |(count, sum), (_, bytes)| (count + 1, sum + bytes))
}

/// Preserve the origin cgroup and its charged ancestors without a driver
/// dependency on kernel_core. Dropping the receipt must be lock-free.
pub struct DrmMemoryCharge {
    _receipt: Box<dyn Send + Sync>,
}

impl DrmMemoryCharge {
    pub fn try_new<T: Send + Sync + 'static>(receipt: T) -> Option<Self> {
        Some(Self {
            _receipt: Box::try_new(receipt).ok()?,
        })
    }

    /// Pre-allocate heap storage for a [`DrmMemoryCharge`] receipt so callers
    /// can commit shared quota-ledger reservations as the final infallible step.
    pub fn try_reserve_slot<T: Send + Sync + 'static>() -> Option<DrmMemoryChargeSlot<T>> {
        Some(DrmMemoryChargeSlot {
            slot: Box::try_new_uninit().ok()?,
        })
    }
}

/// Pre-allocated receipt slot returned by [`DrmMemoryCharge::try_reserve_slot`].
pub struct DrmMemoryChargeSlot<T: Send + Sync + 'static> {
    slot: Box<core::mem::MaybeUninit<T>>,
}

impl<T: Send + Sync + 'static> DrmMemoryChargeSlot<T> {
    /// Infallibly initialize the pre-allocated receipt slot into a [`DrmMemoryCharge`].
    pub fn write(self, receipt: T) -> DrmMemoryCharge {
        let boxed: Box<T> = Box::write(self.slot, receipt);
        DrmMemoryCharge { _receipt: boxed }
    }
}

/// Failure reason from [`DrmPageAllocatorHooks::try_charge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrmChargeError {
    /// Per-UID or cgroup backing quota exceeded.
    QuotaExceeded,
    /// Kernel heap or ledger table allocation failed (`ENOMEM`).
    OutOfMemory,
    /// Retryable cgroup registry/limits contention (`EAGAIN`).
    Contended,
}

/// Failure reason from [`create_dumb_owned_global`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrmCreateError {
    /// Invalid buffer geometry.
    Invalid,
    /// Global backing quota, master reserve, handle capacity, or per-UID / cgroup quota exceeded.
    QuotaExceeded,
    /// Backing memory, handle table, or ledger table allocation failed (`ENOMEM`).
    OutOfMemory,
    /// Retryable cgroup registry/limits contention (`EAGAIN`).
    Contended,
}

/// Optional bare-metal order-0 4 KiB physical frame allocator for DRM dumb/PRIME buffers.
///
/// Backing multi-megabyte DRM framebuffers and Mesa `kms_swrast` textures directly with
/// order-0 physical pages avoids exhausting the bounded kernel heap when desktop
/// compositors (Weston/GNOME Shell/KWin) allocate dozens of 4 MiB buffers simultaneously.
#[derive(Clone, Copy)]
pub struct DrmPageAllocatorHooks {
    pub try_charge: fn(u64) -> Result<DrmMemoryCharge, DrmChargeError>,
    pub alloc_zeroed_page: fn() -> Option<u64>,
    pub free_page: fn(u64),
    pub phys_to_virt: fn(u64) -> *mut u8,
}

static DRM_PAGE_ALLOCATOR: Mutex<Option<DrmPageAllocatorHooks>> = Mutex::new(None);

/// Register the kernel physical page allocator for DRM dumb/PRIME backing buffers.
pub fn register_page_allocator(hooks: DrmPageAllocatorHooks) {
    *DRM_PAGE_ALLOCATOR.lock() = Some(hooks);
}

enum DrmPixelBuffer {
    Heap(Vec<u8>),
    Paged {
        frames: Vec<u64>,
        // DrmPixelBuffer::drop frees every page before this field drops.
        _charge: DrmMemoryCharge,
        len: usize,
        free_page: fn(u64),
        phys_to_virt: fn(u64) -> *mut u8,
    },
}

// SAFETY: Physical frame addresses are owned exclusively by `DrmPixelBuffer` until `Drop`
// and accessed through the kernel direct physical map only while holding `DrmDumbBacking::pixels`.
unsafe impl Send for DrmPixelBuffer {}

impl Drop for DrmPixelBuffer {
    fn drop(&mut self) {
        if let Self::Paged {
            frames, free_page, ..
        } = self
        {
            for &phys in frames.iter() {
                free_page(phys);
            }
        }
    }
}

impl DrmPixelBuffer {
    fn try_new_zeroed(len: usize) -> Result<Self, DrmChargeError> {
        let allocator_hooks = *DRM_PAGE_ALLOCATOR.lock();
        if let Some(hooks) = allocator_hooks {
            let page_count = len.div_ceil(4096);
            let charge_bytes = (page_count as u64)
                .checked_mul(4096)
                .ok_or(DrmChargeError::OutOfMemory)?;
            let charge = (hooks.try_charge)(charge_bytes)?;
            let mut frames = Vec::new();
            frames
                .try_reserve_exact(page_count)
                .map_err(|_| DrmChargeError::OutOfMemory)?;
            for _ in 0..page_count {
                match (hooks.alloc_zeroed_page)() {
                    Some(phys) => frames.push(phys),
                    None => {
                        for &p in frames.iter() {
                            (hooks.free_page)(p);
                        }
                        return Err(DrmChargeError::OutOfMemory);
                    }
                }
            }
            return Ok(Self::Paged {
                frames,
                _charge: charge,
                len,
                free_page: hooks.free_page,
                phys_to_virt: hooks.phys_to_virt,
            });
        }
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|_| DrmChargeError::OutOfMemory)?;
        pixels.resize(len, 0);
        Ok(Self::Heap(pixels))
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Heap(v) => v.len(),
            Self::Paged { len, .. } => *len,
        }
    }

    fn read_at(&self, rel: usize, dst: &mut [u8]) -> usize {
        let total = self.len();
        if rel >= total || dst.is_empty() {
            return 0;
        }
        let n = dst.len().min(total - rel);
        match self {
            Self::Heap(v) => {
                dst[..n].copy_from_slice(&v[rel..rel + n]);
                n
            }
            Self::Paged {
                frames,
                phys_to_virt,
                ..
            } => {
                let mut copied = 0usize;
                while copied < n {
                    let pos = rel + copied;
                    let page_idx = pos / 4096;
                    let page_off = pos % 4096;
                    let chunk = (4096 - page_off).min(n - copied);
                    let ptr = phys_to_virt(frames[page_idx]);
                    // SAFETY: `frames[page_idx]` is a valid owned 4 KiB physical page mapped
                    // in the direct physical window, and `page_off + chunk <= 4096`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            ptr.add(page_off),
                            dst.as_mut_ptr().add(copied),
                            chunk,
                        );
                    }
                    copied += chunk;
                }
                n
            }
        }
    }

    fn write_at(&mut self, rel: usize, src: &[u8]) -> usize {
        let total = self.len();
        if rel >= total || src.is_empty() {
            return 0;
        }
        let n = src.len().min(total - rel);
        match self {
            Self::Heap(v) => {
                v[rel..rel + n].copy_from_slice(&src[..n]);
                n
            }
            Self::Paged {
                frames,
                phys_to_virt,
                ..
            } => {
                let mut copied = 0usize;
                while copied < n {
                    let pos = rel + copied;
                    let page_idx = pos / 4096;
                    let page_off = pos % 4096;
                    let chunk = (4096 - page_off).min(n - copied);
                    let ptr = phys_to_virt(frames[page_idx]);
                    // SAFETY: `frames[page_idx]` is a valid owned 4 KiB physical page mapped
                    // in the direct physical window, and `page_off + chunk <= 4096`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            src.as_ptr().add(copied),
                            ptr.add(page_off),
                            chunk,
                        );
                    }
                    copied += chunk;
                }
                n
            }
        }
    }
}

struct DrmDumbBacking {
    backing_id: u64,
    /// Assigned once under the device lock on first read-only GEM import.
    /// All later imports reuse it, including after the last handle closes.
    read_only_offset: AtomicU64,
    meta: DrmDumbBuffer,
    /// Outer serialization for multi-page coherent direct `read_at`/`write_at`
    /// across all GEM and PRIME aliases (`io_lock` -> `page.lock_io()` -> `pixels`).
    io_lock: Mutex<()>,
    pixels: Mutex<DrmPixelBuffer>,
    _quota: DrmBackingQuota,
}

/// Shared PRIME/dma-buf reference to a DRM dumb-buffer backing store.
///
/// Cloning shares the exact underlying pixel buffer and canonical page-cache
/// offset (`backing_id * DRM_DUMB_MMAP_STRIDE`), allowing zero-copy `MAP_SHARED`
/// coherence across `/dev/dri/card0`, `/dev/dri/renderD128`, and exported
/// `dma-buf` file descriptors passed over `SCM_RIGHTS`.
#[derive(Clone)]
pub struct DrmPrimeBuffer {
    backing: Arc<DrmDumbBacking>,
    // Authority follows this reference, never the shared pixel storage.
    writable: bool,
}

impl DrmPrimeBuffer {
    pub fn is_writable(&self) -> bool {
        self.writable
    }

    /// Attenuate this reference without affecting other holders of the backing.
    pub fn into_read_only(mut self) -> Self {
        self.writable = false;
        self
    }

    pub fn backing_id(&self) -> u64 {
        self.backing.backing_id
    }

    /// Canonical page-cache base shared by all DMA-BUF and device aliases.
    pub fn mmap_base_offset(&self) -> u64 {
        self.backing.backing_id * DRM_DUMB_MMAP_STRIDE
    }

    /// Device I/O and MAP_DUMB use one offset per access mode. A read-only
    /// DMA-BUF has no device offset (zero) until first imported as a handle.
    pub fn device_offset(&self) -> u64 {
        if self.writable {
            self.mmap_base_offset()
        } else {
            self.backing.read_only_offset.load(Ordering::Relaxed)
        }
    }

    pub fn contains_device_offset(&self, offset: u64) -> bool {
        let base = self.device_offset();
        base != 0 && offset >= base && offset - base < self.size()
    }

    pub fn size(&self) -> u64 {
        self.backing.meta.size
    }

    pub fn meta(&self) -> DrmDumbBuffer {
        self.backing.meta
    }

    /// Consume a PRIME reference outside the device lock. Like GEM and FB
    /// teardown, atomically claim the eviction range only on the last release.
    #[must_use]
    pub fn release(self) -> Option<(u64, u64)> {
        let range = (self.mmap_base_offset(), self.size());
        Arc::into_inner(self.backing).map(|_| range)
    }

    /// Serialize multi-page direct I/O across all GEM/PRIME aliases of this
    /// backing. Lock order: `prime.lock_io()` -> `page.lock_io()` -> `pixels`.
    pub fn lock_io(&self) -> spin::MutexGuard<'_, ()> {
        self.backing.io_lock.lock()
    }

    pub fn read_at(&self, rel: usize, dst: &mut [u8]) -> usize {
        let pixels = self.backing.pixels.lock();
        pixels.read_at(rel, dst)
    }

    pub fn write_at(&self, rel: usize, src: &[u8]) -> usize {
        if !self.writable {
            return 0;
        }
        self.backing.pixels.lock().write_at(rel, src)
    }

    /// Kernel writeback of an uptodate, locked page from this backing's shared
    /// cache. Even a read-only scanout must see stores by authorized writers.
    pub fn sync_cache_page(&self, rel: usize, page: &[u8; 4096]) {
        self.backing.pixels.lock().write_at(rel, page);
    }

    /// Write `src` at `rel` while holding `backing.pixels` only if `allow()`
    /// returns `true`. Used by direct DRM writes to recheck page-cache
    /// residency under the pixel lock before committing a cache-miss write.
    pub fn write_at_if<F: FnOnce() -> bool>(
        &self,
        rel: usize,
        src: &[u8],
        allow: F,
    ) -> Option<usize> {
        if !self.writable {
            return None;
        }
        let mut pixels = self.backing.pixels.lock();
        if !allow() {
            return None;
        }
        Some(pixels.write_at(rel, src))
    }
}

struct DrmDumbSlot {
    owner_id: u64,
    handle: u32,
    handle_refs: u32,
    prime: DrmPrimeBuffer,
}

/// DRM property blob created via `DRM_IOCTL_MODE_CREATEPROPBLOB` (e.g. `MODE_ID`
/// carrying a 68-byte `drm_mode_modeinfo` for Atomic KMS).
struct DrmPropBlob {
    owner_id: u64,
    blob_id: u32,
    data: Vec<u8>,
}

/// DRM framebuffer object created via `DRM_IOCTL_MODE_ADDFB` / `ADDFB2`.
/// Retains an `Arc` reference to its backing pixel store so `DESTROY_DUMB` /
/// `GEM_CLOSE` can close the handle without invalidating a live registered framebuffer.
pub struct DrmFramebufferObj {
    pub owner_id: u64,
    pub fb_id: u32,
    pub handle: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub bpp: u32,
    pub depth: u32,
    prime: DrmPrimeBuffer,
}

/// Error returned by `DRM_IOCTL_SET_MASTER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrmMasterError {
    Busy,
    PermDenied,
}

/// Error returned by master-gated CRTC scanout mutations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrmScanoutError {
    AccessDenied,
    NotFound,
    Invalid,
    Unsupported,
}

/// Summary of DRM/VirtIO-GPU initialization at boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrmInitReport {
    pub virtio_gpu_pci_found: bool,
    pub pci_bdf: Option<(u8, u8, u8)>,
    pub width: u32,
    pub height: u32,
}

/// DRM/KMS device state (`/dev/dri/card0` & `/dev/dri/renderD128`) backed by VirtIO-GPU or UEFI GOP.
pub struct DrmKmsDevice {
    next_handle: u32,
    next_mmap_id: u64,
    next_fb_id: u32,
    next_blob_id: u32,
    modes: Vec<DrmModeInfo>,
    active_mode: DrmModeInfo,
    active_mode_blob_id: u32,
    /// Only the internal raw flip path uses a GEM handle. Registered scanout
    /// belongs to the unique live framebuffer, even after its GEM handle closes.
    active_raw_handle: Option<(u64, u32)>,
    active_fb_id: u32,
    active_x: u32,
    active_y: u32,
    crtc_enabled: bool,
    /// Connector DPMS power state (`0 = On`, `1 = Standby`, `2 = Suspend`, `3 = Off`).
    dpms_mode: u32,
    /// True if a final-close hardware scanout disable failed and must be retried
    /// before the next client relies on a blanked backend.
    pending_hw_disable: bool,
    /// Open client `owner_id` currently holding DRM master modesetting authority.
    master_owner_id: Option<u64>,
    buffers: Vec<DrmDumbSlot>,
    framebuffers: Vec<DrmFramebufferObj>,
    prop_blobs: Vec<DrmPropBlob>,
    flips: u64,
    virtio_gpu_pci_bdf: Option<(u8, u8, u8)>,
}

impl DrmKmsDevice {
    pub const MAX_BUFFERS: usize = 256;
    pub const MAX_FRAMEBUFFERS: usize = 256;
    pub const MAX_PROP_BLOBS: usize = 64;
    pub const MAX_PROP_BLOB_BYTES: usize = 4096;
    pub const MAX_DIM: u32 = 65536;
    pub const CONNECTOR_ID: u32 = 1;
    pub const ENCODER_ID: u32 = 2;
    pub const CRTC_ID: u32 = 3;

    pub fn new(default_width: u32, default_height: u32) -> Self {
        let mode = DrmModeInfo {
            width: default_width.max(320),
            height: default_height.max(200),
            refresh_hz: 60,
        };
        Self {
            next_handle: 1,
            next_mmap_id: 1,
            next_fb_id: 100,
            next_blob_id: 200,
            modes: alloc::vec![mode],
            active_mode: mode,
            active_mode_blob_id: 0,
            active_raw_handle: None,
            active_fb_id: 0,
            active_x: 0,
            active_y: 0,
            crtc_enabled: true,
            dpms_mode: 0,
            pending_hw_disable: false,
            master_owner_id: None,
            buffers: Vec::new(),
            framebuffers: Vec::new(),
            prop_blobs: Vec::new(),
            flips: 0,
            virtio_gpu_pci_bdf: None,
        }
    }

    pub fn create_dumb(&mut self, width: u32, height: u32, bpp: u32) -> Result<DrmDumbBuffer, ()> {
        self.create_dumb_owned(0, width, height, bpp)
    }

    fn validate_dumb_geometry(width: u32, height: u32, bpp: u32) -> Result<(u32, u64), ()> {
        if width == 0
            || height == 0
            || width > Self::MAX_DIM
            || height > Self::MAX_DIM
            || bpp == 0
            || bpp > 128
        {
            return Err(());
        }
        // Linux drm_mode_create_dumb_ioctl(): cpp = DIV_ROUND_UP(bpp, 8),
        // align pitch to 64 bytes and buffer size up to a 4 KiB page boundary so
        // Mesa kms_swrast / llvmpipe (which uses bpp = 8, 16, 24, 32, 64, 128)
        // can mmap the entire reported dumb size cleanly.
        let cpp = bpp.div_ceil(8);
        let pitch = width
            .checked_mul(cpp)
            .and_then(|p| p.checked_add(63))
            .map(|p| p & !63)
            .ok_or(())?;
        let raw_size = (pitch as u64).checked_mul(height as u64).ok_or(())?;
        let size = raw_size.checked_add(4095).map(|s| s & !4095).ok_or(())?;
        if size == 0 || size > DRM_MAX_DUMB_BYTES {
            return Err(());
        }
        Ok((pitch, size))
    }

    fn has_handle_room(&self, owner_id: u64) -> bool {
        share_fits(
            owner_id,
            self.master_owner_id,
            self.buffers.iter().map(|s| (s.owner_id, 1)),
            Self::MAX_BUFFERS as u64,
            1,
        )
    }

    fn reserve_dumb(&self, owner_id: u64, size: u64) -> Result<DrmBackingQuota, ()> {
        if !self.has_handle_room(owner_id) {
            return Err(());
        }
        DrmBackingQuota::try_reserve(owner_id, self.master_owner_id, size)
    }

    const HANDLE_ID_MIN: u32 = 1;
    const FB_ID_MIN: u32 = 100;
    const BLOB_ID_MIN: u32 = 200;

    fn handle_in_use(&self, id: u32) -> bool {
        self.buffers.iter().any(|s| s.handle == id)
            || self
                .active_raw_handle
                .is_some_and(|(_, handle)| handle == id)
            || self
                .framebuffers
                .iter()
                .any(|f| f.handle == id || f.fb_id == id)
            || self.active_fb_id == id
    }

    fn alloc_free_handle(&mut self) -> Result<u32, ()> {
        let mut cand = self.next_handle.max(Self::HANDLE_ID_MIN);
        // `handle_in_use` checks `buffers` (up to MAX_BUFFERS), both `f.handle`
        // and `f.fb_id` on every framebuffer (up to 2 * MAX_FRAMEBUFFERS when
        // dumb handles were closed after `add_fb`), plus `active_raw_handle` and
        // `active_fb_id`.
        let max_probes = Self::MAX_BUFFERS + 2 * Self::MAX_FRAMEBUFFERS + 4;
        for _ in 0..max_probes {
            if !self.handle_in_use(cand) {
                self.next_handle = if cand == u32::MAX {
                    Self::HANDLE_ID_MIN
                } else {
                    cand + 1
                };
                return Ok(cand);
            }
            cand = if cand == u32::MAX {
                Self::HANDLE_ID_MIN
            } else {
                cand + 1
            };
        }
        Err(())
    }

    fn fb_id_in_use(&self, id: u32) -> bool {
        self.framebuffers.iter().any(|f| f.fb_id == id)
            || self.active_fb_id == id
            || self.buffers.iter().any(|s| s.handle == id)
    }

    fn alloc_free_fb_id(&mut self) -> Result<u32, ()> {
        let mut cand = self.next_fb_id.max(Self::FB_ID_MIN);
        let max_probes = Self::MAX_BUFFERS + 2 * Self::MAX_FRAMEBUFFERS + 4;
        for _ in 0..max_probes {
            if !self.fb_id_in_use(cand) {
                self.next_fb_id = if cand == u32::MAX {
                    Self::FB_ID_MIN
                } else {
                    cand + 1
                };
                return Ok(cand);
            }
            cand = if cand == u32::MAX {
                Self::FB_ID_MIN
            } else {
                cand + 1
            };
        }
        Err(())
    }

    fn blob_id_in_use(&self, id: u32) -> bool {
        self.prop_blobs.iter().any(|b| b.blob_id == id) || self.active_mode_blob_id == id
    }

    fn alloc_free_blob_id(&mut self) -> Result<u32, ()> {
        let mut cand = self.next_blob_id.max(Self::BLOB_ID_MIN);
        let max_probes = Self::MAX_PROP_BLOBS + 4;
        for _ in 0..max_probes {
            if !self.blob_id_in_use(cand) {
                self.next_blob_id = if cand == u32::MAX {
                    Self::BLOB_ID_MIN
                } else {
                    cand + 1
                };
                return Ok(cand);
            }
            cand = if cand == u32::MAX {
                Self::BLOB_ID_MIN
            } else {
                cand + 1
            };
        }
        Err(())
    }

    /// Preflight one complete stride in the signed mmap offset space.
    fn next_mmap_id_after_alloc(&self) -> Option<u64> {
        self.next_mmap_id
            .checked_add(1)
            .filter(|&next| next <= i64::MAX as u64 / DRM_DUMB_MMAP_STRIDE)
    }

    fn insert_preallocated_dumb(
        &mut self,
        owner_id: u64,
        width: u32,
        height: u32,
        bpp: u32,
        pitch: u32,
        size: u64,
        pixels: DrmPixelBuffer,
        quota: DrmBackingQuota,
    ) -> Result<DrmDumbBuffer, DrmCreateError> {
        // Allocation ran outside the global device lock. Check capacity
        // and any master privilege again before publishing a handle.
        if !self.has_handle_room(owner_id) || (quota.as_master && !self.is_master(owner_id)) {
            return Err(DrmCreateError::QuotaExceeded);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| DrmCreateError::OutOfMemory)?;

        let backing_id = self.next_mmap_id;
        let next_mmap_id = self
            .next_mmap_id_after_alloc()
            .ok_or(DrmCreateError::QuotaExceeded)?;
        let prev_next_handle = self.next_handle;
        let handle = self
            .alloc_free_handle()
            .map_err(|_| DrmCreateError::QuotaExceeded)?;
        let buf = DrmDumbBuffer {
            handle,
            resource_id: handle,
            width,
            height,
            bpp,
            pitch,
            size,
        };
        let backing = match Arc::try_new(DrmDumbBacking {
            backing_id,
            read_only_offset: AtomicU64::new(0),
            meta: buf,
            _quota: quota,
            io_lock: Mutex::new(()),
            pixels: Mutex::new(pixels),
        }) {
            Ok(b) => b,
            Err(_) => {
                self.next_handle = prev_next_handle;
                return Err(DrmCreateError::OutOfMemory);
            }
        };
        self.next_mmap_id = next_mmap_id;
        self.buffers.push(DrmDumbSlot {
            owner_id,
            handle,
            handle_refs: 1,
            prime: DrmPrimeBuffer {
                backing,
                writable: true,
            },
        });
        Ok(buf)
    }

    pub fn create_dumb_owned(
        &mut self,
        owner_id: u64,
        width: u32,
        height: u32,
        bpp: u32,
    ) -> Result<DrmDumbBuffer, ()> {
        let (pitch, size) = Self::validate_dumb_geometry(width, height, bpp)?;
        let quota = self.reserve_dumb(owner_id, size)?;
        let pixels = DrmPixelBuffer::try_new_zeroed(size as usize).map_err(|_| ())?;
        self.insert_preallocated_dumb(owner_id, width, height, bpp, pitch, size, pixels, quota)
            .map_err(|_| ())
    }

    /// Export a dumb/GEM handle owned by `owner_id` as a shared [`DrmPrimeBuffer`]
    /// (`DRM_IOCTL_PRIME_HANDLE_TO_FD`).
    pub fn export_prime_backing_owned(&self, owner_id: u64, handle: u32) -> Option<DrmPrimeBuffer> {
        let slot = self
            .buffers
            .iter()
            .find(|s| s.handle == handle && s.owner_id == owner_id)?;
        Some(slot.prime.clone())
    }

    /// Import a [`DrmPrimeBuffer`] into `owner_id`'s GEM handle table
    /// (`DRM_IOCTL_PRIME_FD_TO_HANDLE`). Reuses and refcounts an existing handle
    /// only for the same owner, backing and access mode. A new import must
    /// neither upgrade an existing handle nor return a stronger alias.
    pub fn import_prime_backing_owned(
        &mut self,
        owner_id: u64,
        prime: &DrmPrimeBuffer,
    ) -> Result<u32, DrmScanoutError> {
        if let Some(existing) = self.buffers.iter_mut().find(|s| {
            s.owner_id == owner_id
                && s.prime.is_writable() == prime.is_writable()
                && Arc::ptr_eq(&s.prime.backing, &prime.backing)
        }) {
            existing.handle_refs = existing
                .handle_refs
                .checked_add(1)
                .ok_or(DrmScanoutError::Invalid)?;
            return Ok(existing.handle);
        }
        if !self.has_handle_room(owner_id) {
            return Err(DrmScanoutError::Invalid);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| DrmScanoutError::Invalid)?;
        // A device mmap names an offset. Keep read-only and writable
        // aliases distinct even when the same client holds both handles.
        let new_offset = if !prime.is_writable() && prime.device_offset() == 0 {
            Some(
                self.next_mmap_id_after_alloc()
                    .ok_or(DrmScanoutError::Invalid)?,
            )
        } else {
            None
        };
        let handle = self
            .alloc_free_handle()
            .map_err(|_| DrmScanoutError::Invalid)?;
        if let Some(next) = new_offset {
            // Only the offset itself is published, before the handle becomes visible.
            prime
                .backing
                .read_only_offset
                .store(self.next_mmap_id * DRM_DUMB_MMAP_STRIDE, Ordering::Relaxed);
            self.next_mmap_id = next;
        }
        self.buffers.push(DrmDumbSlot {
            owner_id,
            handle,
            handle_refs: 1,
            prime: prime.clone(),
        });
        Ok(handle)
    }

    /// Return the deterministic page-aligned fake mmap offset for `handle` (`DRM_IOCTL_MODE_MAP_DUMB`).
    pub fn map_dumb_offset(&self, handle: u32) -> Result<u64, ()> {
        self.map_dumb_offset_owned(0, handle)
    }

    pub fn map_dumb_offset_owned(&self, owner_id: u64, handle: u32) -> Result<u64, ()> {
        let slot = self
            .buffers
            .iter()
            .find(|s| s.handle == handle && s.owner_id == owner_id)
            .ok_or(())?;
        Ok(slot.prime.device_offset())
    }

    /// Register a DRM framebuffer ID referencing dumb `handle` (`DRM_IOCTL_MODE_ADDFB`).
    pub fn add_fb(
        &mut self,
        handle: u32,
        width: u32,
        height: u32,
        pitch: u32,
        bpp: u32,
    ) -> Result<u32, ()> {
        self.add_fb_owned(0, handle, width, height, pitch, bpp)
    }

    pub fn add_fb_owned(
        &mut self,
        owner_id: u64,
        handle: u32,
        width: u32,
        height: u32,
        pitch: u32,
        bpp: u32,
    ) -> Result<u32, ()> {
        self.add_fb_with_depth_owned(owner_id, handle, width, height, pitch, bpp, 24)
    }

    pub fn add_fb_with_depth_owned(
        &mut self,
        owner_id: u64,
        handle: u32,
        width: u32,
        height: u32,
        pitch: u32,
        bpp: u32,
        depth: u32,
    ) -> Result<u32, ()> {
        if !share_fits(
            owner_id,
            self.master_owner_id,
            self.framebuffers.iter().map(|f| (f.owner_id, 1)),
            Self::MAX_FRAMEBUFFERS as u64,
            1,
        ) {
            return Err(());
        }
        let slot = self
            .buffers
            .iter()
            .find(|s| s.handle == handle && s.owner_id == owner_id)
            .ok_or(())?;
        let min_pitch = width.checked_mul(4).ok_or(())?;
        let fb_bytes = (pitch as u64).checked_mul(height as u64).ok_or(())?;
        if width == 0
            || height == 0
            || bpp != 32
            || (depth != 24 && depth != 32)
            || pitch < min_pitch
            || fb_bytes > slot.prime.size()
        {
            return Err(());
        }
        let prime = slot.prime.clone();
        self.framebuffers.try_reserve(1).map_err(|_| ())?;
        let fb_id = self.alloc_free_fb_id()?;
        self.framebuffers.push(DrmFramebufferObj {
            owner_id,
            fb_id,
            handle,
            width,
            height,
            pitch,
            bpp,
            depth,
            prime,
        });
        Ok(fb_id)
    }

    /// Register a DRM framebuffer ID using a Linux fourcc pixel format (`DRM_IOCTL_MODE_ADDFB2`).
    pub fn add_fb2_owned(
        &mut self,
        owner_id: u64,
        handle: u32,
        width: u32,
        height: u32,
        pitch: u32,
        pixel_format: u32,
    ) -> Result<u32, ()> {
        let depth = match pixel_format {
            DRM_FORMAT_XRGB8888 => 24,
            DRM_FORMAT_ARGB8888 => 32,
            _ => return Err(()),
        };
        self.add_fb_with_depth_owned(owner_id, handle, width, height, pitch, 32, depth)
    }

    /// Inspect a registered framebuffer owned by `owner_id` (`DRM_IOCTL_MODE_GETFB`).
    /// Returns `(width, height, pitch, bpp, depth, handle)` where `handle` is `0`
    /// because we do not mint an independently closable GEM handle alias.
    pub fn get_fb_owned(
        &self,
        owner_id: u64,
        fb_id: u32,
    ) -> Option<(u32, u32, u32, u32, u32, u32)> {
        let fb = self
            .framebuffers
            .iter()
            .find(|f| f.fb_id == fb_id && f.owner_id == owner_id)?;
        Some((fb.width, fb.height, fb.pitch, fb.bpp, fb.depth, 0))
    }

    /// Inspect a registered framebuffer owned by `owner_id` (`DRM_IOCTL_MODE_GETFB2`).
    /// Returns `(width, height, pixel_format, pitch)`.
    pub fn get_fb2_owned(&self, owner_id: u64, fb_id: u32) -> Option<(u32, u32, u32, u32)> {
        let fb = self
            .framebuffers
            .iter()
            .find(|f| f.fb_id == fb_id && f.owner_id == owner_id)?;
        let fmt = if fb.depth == 32 {
            DRM_FORMAT_ARGB8888
        } else {
            DRM_FORMAT_XRGB8888
        };
        Some((fb.width, fb.height, fmt, fb.pitch))
    }

    /// Create a DRM property blob owned by `owner_id` (`DRM_IOCTL_MODE_CREATEPROPBLOB`).
    pub fn create_prop_blob_owned(&mut self, owner_id: u64, data: &[u8]) -> Result<u32, ()> {
        if data.is_empty()
            || data.len() > Self::MAX_PROP_BLOB_BYTES
            || !share_fits(
                owner_id,
                self.master_owner_id,
                self.prop_blobs.iter().map(|b| (b.owner_id, 1)),
                Self::MAX_PROP_BLOBS as u64,
                1,
            )
        {
            return Err(());
        }
        let mut owned = Vec::new();
        owned.try_reserve_exact(data.len()).map_err(|_| ())?;
        owned.extend_from_slice(data);
        self.prop_blobs.try_reserve(1).map_err(|_| ())?;
        let blob_id = self.alloc_free_blob_id()?;
        self.prop_blobs.push(DrmPropBlob {
            owner_id,
            blob_id,
            data: owned,
        });
        Ok(blob_id)
    }

    /// Destroy a DRM property blob owned by `owner_id` (`DRM_IOCTL_MODE_DESTROYPROPBLOB`).
    pub fn destroy_prop_blob_owned(&mut self, owner_id: u64, blob_id: u32) -> Result<(), ()> {
        let pos = self
            .prop_blobs
            .iter()
            .position(|b| b.blob_id == blob_id && b.owner_id == owner_id)
            .ok_or(())?;
        self.prop_blobs.remove(pos);
        if self.active_mode_blob_id == blob_id {
            self.active_mode_blob_id = 0;
        }
        Ok(())
    }

    /// Read bytes of a registered property blob (`DRM_IOCTL_MODE_GETPROPBLOB`).
    pub fn get_prop_blob(&self, blob_id: u32) -> Option<Vec<u8>> {
        let b = self.prop_blobs.iter().find(|b| b.blob_id == blob_id)?;
        let mut copy = Vec::new();
        copy.try_reserve_exact(b.data.len()).ok()?;
        copy.extend_from_slice(&b.data);
        Some(copy)
    }

    /// Read bytes of a registered property blob authorized for `owner_id`
    /// (either owned by `owner_id` or published as the active CRTC `MODE_ID`).
    pub fn get_prop_blob_owned(&self, owner_id: u64, blob_id: u32) -> Option<Vec<u8>> {
        let b = self.prop_blobs.iter().find(|b| {
            b.blob_id == blob_id
                && (b.owner_id == owner_id || b.blob_id == self.active_mode_blob_id)
        })?;
        let mut copy = Vec::new();
        copy.try_reserve_exact(b.data.len()).ok()?;
        copy.extend_from_slice(&b.data);
        Some(copy)
    }

    pub fn active_mode_blob_id(&self) -> u32 {
        self.active_mode_blob_id
    }

    pub fn set_active_mode_blob_id(&mut self, blob_id: u32) {
        self.active_mode_blob_id = blob_id;
    }

    /// Current connector DPMS power state (`0 = On`, `1 = Standby`, `2 = Suspend`, `3 = Off`).
    pub fn dpms_mode(&self) -> u32 {
        self.dpms_mode
    }

    /// Update connector DPMS state under DRM master authority.
    /// Non-On states blank scanout while preserving CRTC configuration; returning to
    /// `On` (`0`) re-presents the active framebuffer when CRTC 0 is enabled.
    pub fn set_dpms_master_owned(
        &mut self,
        owner_id: u64,
        mode: u32,
    ) -> Result<(), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        if mode > 3 {
            return Err(DrmScanoutError::Invalid);
        }
        if mode != 0 {
            let disable_hook = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock();
            if let Some(hook) = disable_hook {
                if !hook() {
                    return Err(DrmScanoutError::Unsupported);
                }
            } else if VIRTIO_GPU_SCANOUT_READER_HOOK.lock().is_some()
                || VIRTIO_GPU_SCANOUT_HOOK.lock().is_some()
            {
                return Err(DrmScanoutError::Unsupported);
            }
            if crate::framebuffer::is_initialized() {
                crate::framebuffer::clear_black();
            }
            self.dpms_mode = mode;
            return Ok(());
        }
        if self.crtc_enabled && self.active_fb_id != 0 {
            if let Some(fb) = self
                .framebuffers
                .iter()
                .find(|f| f.fb_id == self.active_fb_id)
            {
                let backing = Arc::clone(&fb.prime.backing);
                let (fb_id, fb_width, fb_height, pitch, bpp) =
                    (fb.fb_id, fb.width, fb.height, fb.pitch, fb.bpp);
                let (ax, ay) = (self.active_x, self.active_y);
                self.present_viewport(
                    backing, fb_id, fb_width, fb_height, pitch, bpp, ax, ay, None,
                )
                .map_err(|()| DrmScanoutError::Invalid)?;
            }
        }
        self.dpms_mode = 0;
        Ok(())
    }

    pub fn rm_fb(&mut self, fb_id: u32) -> Result<(), ()> {
        self.rm_fb_owned(0, fb_id).map(|_| ())
    }

    /// Remove registered framebuffer `fb_id` for `owner_id`. If `fb_id` is currently
    /// scanning out on CRTC 0, disables hardware scanout first and propagates any
    /// hardware error without removing the framebuffer. Returns `Some((offset, size))`
    /// if the removed FB was the last reference to a previously closed dumb handle
    /// whose cached pages should now be invalidated.
    pub fn rm_fb_owned(&mut self, owner_id: u64, fb_id: u32) -> Result<Option<(u64, u64)>, ()> {
        let (range, dropped) = self.rm_fb_owned_deferred(owner_id, fb_id)?;
        if let Some(backing) = Arc::into_inner(dropped) {
            drop(backing);
            Ok(Some(range))
        } else {
            Ok(None)
        }
    }

    fn rm_fb_owned_deferred(
        &mut self,
        owner_id: u64,
        fb_id: u32,
    ) -> Result<((u64, u64), Arc<DrmDumbBacking>), ()> {
        let pos = self
            .framebuffers
            .iter()
            .position(|f| f.fb_id == fb_id && f.owner_id == owner_id)
            .ok_or(())?;
        if self.active_fb_id == fb_id {
            if self.crtc_enabled {
                self.disable_crtc()?;
            } else {
                self.active_fb_id = 0;
                self.active_raw_handle = None;
            }
        }
        let removed = self.framebuffers.remove(pos);
        let range = (removed.prime.mmap_base_offset(), removed.prime.size());
        // Caller drops `removed.prime.backing` via `Arc::into_inner` outside
        // `GLOBAL_DRM_DEVICE` so concurrent handle/FB teardowns cannot both
        // observe `strong_count > 1` and skip page-cache eviction.
        Ok((range, removed.prime.backing))
    }

    // Only a live GEM handle can authorize a new device mapping.
    fn mmap_prime_owned(&self, owner_id: u64, offset: u64) -> Option<&DrmPrimeBuffer> {
        self.buffers
            .iter()
            .find(|s| s.owner_id == owner_id && s.prime.contains_device_offset(offset))
            .map(|s| &s.prime)
    }

    /// Return `true` iff `offset` falls inside a live open dumb/PRIME buffer owned by `owner_id`.
    pub fn owns_mmap_offset(&self, owner_id: u64, offset: u64) -> bool {
        self.mmap_prime_owned(owner_id, offset).is_some()
    }

    /// Snapshot access and pin the backing atomically with respect to GEM_CLOSE.
    pub fn clone_mmap_prime_owned(&self, owner_id: u64, offset: u64) -> Option<DrmPrimeBuffer> {
        self.mmap_prime_owned(owner_id, offset).cloned()
    }

    /// Visit each owned handle overlapping `[start_offset, end_offset)`
    /// in a single scan without allocating an intermediate vector.
    pub fn try_for_each_mmap_prime_in_range_owned<E>(
        &self,
        owner_id: u64,
        start_offset: u64,
        end_offset: u64,
        mut on_prime: impl FnMut(DrmPrimeBuffer) -> Result<(), E>,
    ) -> Result<(), E> {
        if start_offset >= end_offset {
            return Ok(());
        }
        for slot in &self.buffers {
            if slot.owner_id != owner_id {
                continue;
            }
            let base = slot.prime.device_offset();
            let buf_end = base.saturating_add(slot.prime.size());
            if buf_end > start_offset && base < end_offset {
                on_prime(slot.prime.clone())?;
            }
        }
        Ok(())
    }

    /// Read bytes from a dumb/PRIME buffer (or surviving FB backing) mapped at
    /// `offset = device_offset + rel`.
    pub fn read_dumb_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ()> {
        self.read_dumb_at_owned(0, offset, dst)
    }

    pub fn read_dumb_at_owned(
        &self,
        owner_id: u64,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, ()> {
        let prime = self
            .clone_prime_by_mmap_offset_owned(owner_id, offset)
            .ok_or(())?;
        Ok(prime.read_at((offset % DRM_DUMB_MMAP_STRIDE) as usize, dst))
    }

    /// Direct I/O and scanout writeback can also use a surviving FB. Its
    /// reference retains the creating handle's permissions after GEM_CLOSE.
    pub fn clone_prime_by_mmap_offset_owned(
        &self,
        owner_id: u64,
        offset: u64,
    ) -> Option<DrmPrimeBuffer> {
        self.mmap_prime_owned(owner_id, offset)
            .or_else(|| {
                self.framebuffers
                    .iter()
                    .find(|fb| fb.owner_id == owner_id && fb.prime.contains_device_offset(offset))
                    .map(|fb| &fb.prime)
            })
            .cloned()
    }

    /// Write bytes into a dumb/PRIME buffer (or surviving FB backing) mapped at
    /// `offset = device_offset + rel`.
    pub fn write_dumb_at(&mut self, offset: u64, src: &[u8]) -> Result<usize, ()> {
        self.write_dumb_at_owned(0, offset, src)
    }

    pub fn write_dumb_at_owned(
        &mut self,
        owner_id: u64,
        offset: u64,
        src: &[u8],
    ) -> Result<usize, ()> {
        let prime = self
            .clone_prime_by_mmap_offset_owned(owner_id, offset)
            .filter(DrmPrimeBuffer::is_writable)
            .ok_or(())?;
        Ok(prime.write_at((offset % DRM_DUMB_MMAP_STRIDE) as usize, src))
    }

    pub fn destroy_dumb(&mut self, handle: u32) -> Result<(), ()> {
        self.destroy_dumb_owned(0, handle).map(|_| ())
    }

    /// Close dumb/GEM `handle` for `owner_id` (`DRM_IOCTL_MODE_DESTROY_DUMB` and
    /// `DRM_IOCTL_GEM_CLOSE`). Decrements `handle_refs` for multiply-imported PRIME
    /// handles and returns `Ok(Some((mmap_offset, size)))` only when the removed
    /// slot held the final reference across all clients, framebuffers, and dma-buf fds.
    pub fn destroy_dumb_owned(
        &mut self,
        owner_id: u64,
        handle: u32,
    ) -> Result<Option<(u64, u64)>, ()> {
        match self.destroy_dumb_owned_deferred(owner_id, handle)? {
            Some((range, dropped)) => {
                if let Some(backing) = Arc::into_inner(dropped) {
                    drop(backing);
                    Ok(Some(range))
                } else {
                    Ok(None)
                }
            }
            None => Ok(None),
        }
    }

    fn destroy_dumb_owned_deferred(
        &mut self,
        owner_id: u64,
        handle: u32,
    ) -> Result<Option<((u64, u64), Arc<DrmDumbBacking>)>, ()> {
        let pos = self
            .buffers
            .iter()
            .position(|b| b.handle == handle && b.owner_id == owner_id)
            .ok_or(())?;
        if self.buffers[pos].handle_refs > 1 {
            self.buffers[pos].handle_refs -= 1;
            return Ok(None);
        }
        let removed = self.buffers.remove(pos);
        let range = (removed.prime.mmap_base_offset(), removed.prime.size());
        if self.active_fb_id == 0 && self.active_raw_handle == Some((owner_id, handle)) {
            self.active_raw_handle = None;
        }
        Ok(Some((range, removed.prime.backing)))
    }

    /// Claim DRM master modesetting authority if no active master exists.
    pub fn claim_master_if_none(&mut self, owner_id: u64) -> bool {
        if self.master_owner_id.is_none() {
            self.master_owner_id = Some(owner_id);
            true
        } else {
            self.master_owner_id == Some(owner_id)
        }
    }

    /// Return `true` iff `owner_id` holds DRM master modesetting authority.
    pub fn is_master(&self, owner_id: u64) -> bool {
        self.master_owner_id == Some(owner_id)
    }

    /// Acquire DRM master authority for `owner_id` (`DRM_IOCTL_SET_MASTER`) when
    /// `permitted` (caller is admin OR this open DRM client previously held master
    /// in the same thread group).
    pub fn set_master_authorized(
        &mut self,
        owner_id: u64,
        permitted: bool,
    ) -> Result<(), DrmMasterError> {
        if self.master_owner_id == Some(owner_id) {
            return Ok(());
        }
        if self.master_owner_id.is_some() {
            return Err(DrmMasterError::Busy);
        }
        if !permitted {
            return Err(DrmMasterError::PermDenied);
        }
        self.master_owner_id = Some(owner_id);
        Ok(())
    }

    /// Release DRM master authority if held by `owner_id` (`DRM_IOCTL_DROP_MASTER`).
    pub fn drop_master(&mut self, owner_id: u64) -> Result<(), ()> {
        if self.master_owner_id == Some(owner_id) {
            self.master_owner_id = None;
            Ok(())
        } else {
            Err(())
        }
    }

    /// Release DRM master authority if held by `owner_id` (close/rollback cleanup).
    pub fn release_master(&mut self, owner_id: u64) {
        if self.master_owner_id == Some(owner_id) {
            self.master_owner_id = None;
        }
    }

    pub const MAX_CLOSE_RANGES: usize = Self::MAX_BUFFERS + Self::MAX_FRAMEBUFFERS;

    /// Reclaim dumb buffers and framebuffers owned by `owner_id` into a caller-provided
    /// bounded slice `out`, returning `(written, has_more)`.
    ///
    /// Using a small caller-provided batch slice avoids allocating a multi-kilobyte
    /// array on kernel stacks during `DrmClientInode::drop()` (which runs on AP idle
    /// deferred-teardown stacks as well as per-task stacks) while remaining completely
    /// allocation-free so close never panics on OOM.
    pub fn destroy_batch_for_owner(
        &mut self,
        owner_id: u64,
        out: &mut [(u64, u64)],
    ) -> (usize, bool) {
        const DEFERRED_CAP: usize = 32;
        let mut deferred: [Option<((u64, u64), Arc<DrmDumbBacking>)>; DEFERRED_CAP] =
            [const { None }; DEFERRED_CAP];
        let max_items = if out.is_empty() {
            DEFERRED_CAP
        } else {
            DEFERRED_CAP.min(out.len())
        };
        let (has_more, deferred_len) =
            self.destroy_batch_for_owner_deferred(owner_id, &mut deferred[..max_items]);
        let count = finalize_deferred_backings(&mut deferred[..deferred_len], out);
        (count, has_more)
    }

    fn destroy_batch_for_owner_deferred(
        &mut self,
        owner_id: u64,
        deferred: &mut [Option<((u64, u64), Arc<DrmDumbBacking>)>],
    ) -> (bool, usize) {
        self.release_master(owner_id);
        let mut deferred_len = 0usize;
        let mut has_more = false;
        let mut active_cleared = false;
        self.prop_blobs.retain(|b| {
            if b.owner_id == owner_id {
                if self.active_mode_blob_id == b.blob_id {
                    self.active_mode_blob_id = 0;
                }
                false
            } else {
                true
            }
        });
        let mut i = 0;
        while i < self.buffers.len() {
            if self.buffers[i].owner_id == owner_id {
                if deferred_len >= deferred.len() {
                    has_more = true;
                    break;
                }
                let removed = self.buffers.swap_remove(i);
                let r = (removed.prime.mmap_base_offset(), removed.prime.size());
                if self.active_fb_id == 0
                    && self.active_raw_handle == Some((owner_id, removed.handle))
                {
                    active_cleared = true;
                }
                deferred[deferred_len] = Some((r, removed.prime.backing));
                deferred_len += 1;
            } else {
                i += 1;
            }
        }
        if !has_more {
            let mut j = 0;
            while j < self.framebuffers.len() {
                if self.framebuffers[j].owner_id == owner_id {
                    if deferred_len >= deferred.len() {
                        has_more = true;
                        break;
                    }
                    let removed = self.framebuffers.swap_remove(j);
                    let r = (removed.prime.mmap_base_offset(), removed.prime.size());
                    if self.active_fb_id == removed.fb_id {
                        active_cleared = true;
                    }
                    deferred[deferred_len] = Some((r, removed.prime.backing));
                    deferred_len += 1;
                } else {
                    j += 1;
                }
            }
        }
        if active_cleared {
            if self.crtc_enabled {
                if self.disable_crtc().is_err() {
                    // Final close has already removed the owner's framebuffers. Detach
                    // software CRTC state, blank any available GOP fallback so the previous
                    // image does not remain visible, and flag the failed backend for retry.
                    if crate::framebuffer::is_initialized() {
                        crate::framebuffer::clear_black();
                    }
                    self.active_raw_handle = None;
                    self.active_fb_id = 0;
                    self.crtc_enabled = false;
                    self.pending_hw_disable = true;
                }
            } else {
                self.active_raw_handle = None;
                self.active_fb_id = 0;
            }
        } else if self.pending_hw_disable {
            let disable_hook = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock();
            if let Some(hook) = disable_hook {
                if hook() {
                    self.pending_hw_disable = false;
                }
            }
        }
        (has_more, deferred_len)
    }

    /// Reclaim every dumb buffer and framebuffer owned by `owner_id` in one call
    /// (test helper; production close paths use [`Self::destroy_batch_for_owner`]).
    #[cfg(test)]
    pub fn destroy_all_for_owner(
        &mut self,
        owner_id: u64,
    ) -> ([(u64, u64); Self::MAX_CLOSE_RANGES], usize) {
        let mut ranges = [(0u64, 0u64); Self::MAX_CLOSE_RANGES];
        let (count, has_more) = self.destroy_batch_for_owner(owner_id, &mut ranges);
        debug_assert!(!has_more);
        (ranges, count)
    }

    /// Perform an atomic CRTC page flip to `fb_or_handle` (accepts either a registered
    /// `fb_id` from `add_fb` or a raw dumb `handle`) and return the encoded VirtIO-GPU
    /// `SET_SCANOUT` and `RESOURCE_FLUSH` commands. Also blits to GOP framebuffer if active.
    pub fn page_flip(&mut self, fb_or_handle: u32) -> Result<([u8; 48], [u8; 48]), ()> {
        self.page_flip_owned(0, fb_or_handle)
    }

    /// Resolve `(backing, fb_id, fb_width, fb_height, pitch, bpp)` strictly from
    /// registered `DrmFramebufferObj`s (used by public KMS `SETCRTC`/`PAGE_FLIP`
    /// ioctls so a raw dumb handle can never masquerade as a framebuffer ID).
    fn resolve_framebuffer_only(
        &self,
        owner_id: u64,
        fb_id: u32,
    ) -> Option<(Arc<DrmDumbBacking>, u32, u32, u32, u32, u32)> {
        let fb = self
            .framebuffers
            .iter()
            .find(|f| f.fb_id == fb_id && f.owner_id == owner_id)?;
        Some((
            Arc::clone(&fb.prime.backing),
            fb.fb_id,
            fb.width,
            fb.height,
            fb.pitch,
            fb.bpp,
        ))
    }

    /// Resolve `(backing, fb_id, fb_width, fb_height, pitch, bpp)` from either a
    /// live registered `DrmFramebufferObj` or a live dumb buffer handle (internal tests).
    fn resolve_scanout_source(
        &self,
        owner_id: u64,
        fb_or_handle: u32,
    ) -> Option<(Arc<DrmDumbBacking>, u32, u32, u32, u32, u32)> {
        if let Some(res) = self.resolve_framebuffer_only(owner_id, fb_or_handle) {
            return Some(res);
        }
        let slot = self
            .buffers
            .iter()
            .find(|b| b.handle == fb_or_handle && b.owner_id == owner_id)?;
        let m = slot.prime.meta();
        Some((
            Arc::clone(&slot.prime.backing),
            0,
            m.width,
            m.height,
            m.pitch,
            m.bpp,
        ))
    }

    /// Return the backing `(mmap_offset, byte_size)` range strictly for a registered
    /// framebuffer `fb_id` owned by `owner_id` (even after `DESTROY_DUMB` closed the
    /// handle so active `MAP_SHARED` mappings still flush before scanout).
    pub fn fb_mmap_range_owned(&self, owner_id: u64, fb_id: u32) -> Option<(u64, u64)> {
        let fb = self
            .framebuffers
            .iter()
            .find(|f| f.fb_id == fb_id && f.owner_id == owner_id)?;
        Some((fb.prime.device_offset(), fb.prime.size()))
    }

    /// Configure CRTC 0 with an explicit viewport `(x, y)` and optional requested
    /// mode `(width, height, refresh_hz)` (`DRM_IOCTL_MODE_SETCRTC`), requiring a
    /// registered framebuffer ID and rechecking DRM master authority under lock.
    pub fn set_crtc_master_owned(
        &mut self,
        owner_id: u64,
        fb_id: u32,
        x: u32,
        y: u32,
        requested_mode: Option<(u32, u32, u32)>,
    ) -> Result<([u8; 48], [u8; 48]), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        let Some((backing, fb_id, fb_width, fb_height, pitch, bpp)) =
            self.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        self.present_viewport(
            backing,
            fb_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            x,
            y,
            requested_mode,
        )
        .map(|res| {
            self.dpms_mode = 0;
            res
        })
        .map_err(|()| DrmScanoutError::Invalid)
    }

    /// Atomically verify DRM master authority and disable CRTC 0 scanout.
    pub fn disable_crtc_master_owned(&mut self, owner_id: u64) -> Result<(), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        self.disable_crtc()
            .map_err(|()| DrmScanoutError::Unsupported)
    }

    /// Validate that `owner_id` can schedule a page flip to `fb_id` on CRTC 0
    /// without presenting yet (used when deferring non-async flips to the next vblank).
    pub fn validate_page_flip_master_owned(
        &self,
        owner_id: u64,
        fb_id: u32,
    ) -> Result<(), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        if !self.crtc_enabled || self.dpms_mode != 0 || self.active_fb_id_for_owner(owner_id) == 0 {
            return Err(DrmScanoutError::Invalid);
        }
        let Some((backing, _fb_id, fb_width, fb_height, pitch, bpp)) =
            self.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        let mode_w = self.active_mode.width;
        let mode_h = self.active_mode.height;
        if bpp != 32
            || mode_w == 0
            || mode_h == 0
            || mode_w > Self::MAX_DIM
            || mode_h > Self::MAX_DIM
        {
            return Err(DrmScanoutError::Invalid);
        }
        let end_x = self
            .active_x
            .checked_add(mode_w)
            .ok_or(DrmScanoutError::Invalid)?;
        let end_y = self
            .active_y
            .checked_add(mode_h)
            .ok_or(DrmScanoutError::Invalid)?;
        if end_x > fb_width || end_y > fb_height {
            return Err(DrmScanoutError::Invalid);
        }
        let min_pitch = fb_width.checked_mul(4).ok_or(DrmScanoutError::Invalid)?;
        let row_bytes = (mode_w as usize)
            .checked_mul(4)
            .ok_or(DrmScanoutError::Invalid)?;
        let start_off = (self.active_y as usize)
            .checked_mul(pitch as usize)
            .and_then(|o| o.checked_add((self.active_x as usize).checked_mul(4)?))
            .ok_or(DrmScanoutError::Invalid)?;
        let last_row_off = ((mode_h - 1) as usize)
            .checked_mul(pitch as usize)
            .and_then(|o| o.checked_add(row_bytes))
            .ok_or(DrmScanoutError::Invalid)?;
        let end_off = start_off
            .checked_add(last_row_off)
            .ok_or(DrmScanoutError::Invalid)?;
        if pitch < min_pitch || end_off > (backing.meta.size as usize) {
            return Err(DrmScanoutError::Invalid);
        }
        Ok(())
    }

    /// Perform an atomic CRTC page flip on an already-enabled CRTC, requiring a
    /// registered framebuffer ID and rechecking DRM master authority under lock.
    pub fn page_flip_master_owned(
        &mut self,
        owner_id: u64,
        fb_id: u32,
    ) -> Result<([u8; 48], [u8; 48]), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        if !self.crtc_enabled || self.dpms_mode != 0 || self.active_fb_id_for_owner(owner_id) == 0 {
            return Err(DrmScanoutError::Invalid);
        }
        let Some((backing, fb_id, fb_width, fb_height, pitch, bpp)) =
            self.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        let (ax, ay) = (self.active_x, self.active_y);
        self.present_viewport(
            backing, fb_id, fb_width, fb_height, pitch, bpp, ax, ay, None,
        )
        .map_err(|()| DrmScanoutError::Invalid)
    }

    /// Flush dirty damage on an owned framebuffer (`DRM_IOCTL_MODE_DIRTYFB`).
    /// If `fb_id` is currently scanning out on CRTC 0, re-presents the active viewport
    /// onto the hardware backend; otherwise validates ownership and returns `Ok(())`.
    pub fn dirty_fb_master_owned(
        &mut self,
        owner_id: u64,
        fb_id: u32,
    ) -> Result<(), DrmScanoutError> {
        if !self.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        let Some((backing, resolved_id, fb_width, fb_height, pitch, bpp)) =
            self.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        if !self.crtc_enabled || self.active_fb_id != resolved_id || self.dpms_mode != 0 {
            return Ok(());
        }
        let (ax, ay) = (self.active_x, self.active_y);
        self.present_viewport(
            backing,
            resolved_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            ax,
            ay,
            None,
        )
        .map(|_| ())
        .map_err(|()| DrmScanoutError::Invalid)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_viewport_presentation(
        &self,
        backing: Arc<DrmDumbBacking>,
        fb_id: u32,
        fb_width: u32,
        fb_height: u32,
        pitch: u32,
        bpp: u32,
        x: u32,
        y: u32,
        requested_mode: Option<(u32, u32, u32)>,
    ) -> Result<PreparedPresentation, ()> {
        let (mode_w, mode_h, refresh_hz) = match requested_mode {
            Some((w, h, hz)) => {
                // Only the advertised 60 Hz refresh rate (or 0 = keep default 60 Hz)
                // is supported so GETCRTC, WAIT_VBLANK, and PAGE_FLIP share one clock.
                if hz != 0 && hz != 60 {
                    return Err(());
                }
                (w, h, 60)
            }
            None => (self.active_mode.width, self.active_mode.height, 60),
        };
        if bpp != 32
            || mode_w == 0
            || mode_h == 0
            || mode_w > Self::MAX_DIM
            || mode_h > Self::MAX_DIM
        {
            return Err(());
        }
        let end_x = x.checked_add(mode_w).ok_or(())?;
        let end_y = y.checked_add(mode_h).ok_or(())?;
        if end_x > fb_width || end_y > fb_height {
            return Err(());
        }
        let min_pitch = fb_width.checked_mul(4).ok_or(())?;
        let row_bytes = (mode_w as usize).checked_mul(4).ok_or(())?;
        let start_off = (y as usize)
            .checked_mul(pitch as usize)
            .and_then(|o| o.checked_add((x as usize).checked_mul(4)?))
            .ok_or(())?;
        let last_row_off = ((mode_h - 1) as usize)
            .checked_mul(pitch as usize)
            .and_then(|o| o.checked_add(row_bytes))
            .ok_or(())?;
        let end_off = start_off.checked_add(last_row_off).ok_or(())?;
        if pitch < min_pitch || end_off > (backing.meta.size as usize) {
            return Err(());
        }
        Ok(PreparedPresentation {
            backing,
            fb_id,
            mode_w,
            mode_h,
            refresh_hz,
            pitch,
            x,
            y,
            start_off,
            end_off,
        })
    }

    fn execute_presentation_unlocked(prep: &PreparedPresentation) -> Result<bool, ()> {
        let _io = prep.backing.io_lock.lock();
        let pixels = prep.backing.pixels.lock();
        let total_len = pixels.len();
        if prep.end_off > total_len {
            return Err(());
        }
        let mut has_backend = false;
        let mut presented = false;
        let mut virtio_presented = false;
        let reader_hook_opt = *VIRTIO_GPU_SCANOUT_READER_HOOK.lock();
        let scanout_hook_opt = if reader_hook_opt.is_none() {
            *VIRTIO_GPU_SCANOUT_HOOK.lock()
        } else {
            None
        };
        if let Some(reader_hook) = reader_hook_opt {
            has_backend = true;
            let start_off = prep.start_off;
            let mut reader = |rel: usize, dst: &mut [u8]| -> usize {
                pixels.read_at(start_off.saturating_add(rel), dst)
            };
            if reader_hook(
                prep.mode_w,
                prep.mode_h,
                prep.pitch,
                total_len - prep.start_off,
                &mut reader,
            ) {
                presented = true;
                virtio_presented = true;
            }
        } else if let Some(hook) = scanout_hook_opt {
            has_backend = true;
            if let DrmPixelBuffer::Heap(ref raw) = *pixels {
                if hook(prep.mode_w, prep.mode_h, prep.pitch, &raw[prep.start_off..]) {
                    presented = true;
                    virtio_presented = true;
                }
            }
        }
        if crate::framebuffer::is_initialized() {
            has_backend = true;
            crate::framebuffer::set_drm_scanout_active(true);
            if crate::framebuffer::blit_bgra32_reader(
                prep.mode_w,
                prep.mode_h,
                prep.pitch,
                prep.start_off,
                total_len,
                |off, dst| pixels.read_at(off, dst),
            ) {
                presented = true;
            }
        }
        drop(pixels);
        #[cfg(not(test))]
        if !presented {
            let _ = has_backend;
            return Err(());
        }
        #[cfg(test)]
        if has_backend && !presented {
            return Err(());
        }
        Ok(virtio_presented)
    }

    fn commit_viewport_presentation(
        &mut self,
        prep: &PreparedPresentation,
        virtio_presented: bool,
    ) -> ([u8; 48], [u8; 48]) {
        let buf = prep.backing.meta;
        // The backing's creation handle may belong to a different PRIME client
        // or have been recycled. Only the presenting client identifies a raw flip.
        self.active_raw_handle = None;
        self.active_fb_id = prep.fb_id;
        self.active_x = prep.x;
        self.active_y = prep.y;
        self.crtc_enabled = true;
        // Clear pending VirtIO disable only once VirtIO itself confirms a replacement scanout.
        if virtio_presented {
            self.pending_hw_disable = false;
        }
        self.active_mode = DrmModeInfo {
            width: prep.mode_w,
            height: prep.mode_h,
            refresh_hz: prep.refresh_hz,
        };
        self.flips = self.flips.saturating_add(1);
        let scanout = encode_gpu_set_scanout(0, buf.resource_id, prep.mode_w, prep.mode_h);
        let flush = encode_gpu_resource_flush(buf.resource_id, prep.mode_w, prep.mode_h);
        (scanout, flush)
    }

    #[allow(clippy::too_many_arguments)]
    fn present_viewport(
        &mut self,
        backing: Arc<DrmDumbBacking>,
        fb_id: u32,
        fb_width: u32,
        fb_height: u32,
        pitch: u32,
        bpp: u32,
        x: u32,
        y: u32,
        requested_mode: Option<(u32, u32, u32)>,
    ) -> Result<([u8; 48], [u8; 48]), ()> {
        let prep = self.prepare_viewport_presentation(
            backing,
            fb_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            x,
            y,
            requested_mode,
        )?;
        let virtio_presented = Self::execute_presentation_unlocked(&prep)?;
        Ok(self.commit_viewport_presentation(&prep, virtio_presented))
    }

    pub fn active_viewport_origin(&self) -> (u32, u32) {
        (self.active_x, self.active_y)
    }

    pub fn page_flip_owned(
        &mut self,
        owner_id: u64,
        fb_or_handle: u32,
    ) -> Result<([u8; 48], [u8; 48]), ()> {
        let (backing, fb_id, fb_width, fb_height, pitch, bpp) = self
            .resolve_scanout_source(owner_id, fb_or_handle)
            .ok_or(())?;
        let commands = self.present_viewport(
            backing,
            fb_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            0,
            0,
            Some((fb_width, fb_height, 60)),
        )?;
        if fb_id == 0 {
            self.active_raw_handle = Some((owner_id, fb_or_handle));
        }
        Ok(commands)
    }

    pub fn active_mode(&self) -> DrmModeInfo {
        self.active_mode
    }

    pub fn is_crtc_enabled(&self) -> bool {
        self.crtc_enabled
    }

    /// Disable the active CRTC scanout (`DRM_IOCTL_MODE_SETCRTC` with `fb_id == 0`,
    /// `mode_valid == 0`), detaching the active framebuffer and blanking/disabling
    /// the live hardware scanout backend.
    pub fn disable_crtc(&mut self) -> Result<(), ()> {
        let disable_hook = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock();
        if let Some(hook) = disable_hook {
            if !hook() {
                return Err(());
            }
        } else if VIRTIO_GPU_SCANOUT_READER_HOOK.lock().is_some()
            || VIRTIO_GPU_SCANOUT_HOOK.lock().is_some()
        {
            return Err(());
        }
        if crate::framebuffer::is_initialized() {
            crate::framebuffer::clear_black();
            crate::framebuffer::set_drm_scanout_active(false);
        }
        self.active_raw_handle = None;
        self.active_fb_id = 0;
        self.crtc_enabled = false;
        self.pending_hw_disable = false;
        Ok(())
    }

    /// Retry a previously failed backend scanout disable when no scanout is active.
    pub fn retry_pending_hw_disable(&mut self) -> bool {
        if !self.pending_hw_disable {
            return true;
        }
        let disable_hook = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock();
        if let Some(hook) = disable_hook {
            if hook() {
                self.pending_hw_disable = false;
                return true;
            }
        }
        false
    }

    /// Enumerate framebuffer IDs owned by `owner_id` into `out` (returns total owned count).
    pub fn list_fbs_for_owner(&self, owner_id: u64, out: &mut [u32]) -> usize {
        let mut total = 0usize;
        for fb in &self.framebuffers {
            if fb.owner_id == owner_id {
                if total < out.len() {
                    out[total] = fb.fb_id;
                }
                total += 1;
            }
        }
        total
    }

    pub fn active_fb_id(&self) -> u32 {
        self.active_fb_id
    }

    pub fn active_fb_id_for_owner(&self, owner_id: u64) -> u32 {
        if self.active_fb_id != 0
            && self
                .framebuffers
                .iter()
                .any(|f| f.fb_id == self.active_fb_id && f.owner_id == owner_id)
        {
            self.active_fb_id
        } else {
            0
        }
    }

    pub fn modes(&self) -> &[DrmModeInfo] {
        &self.modes
    }

    pub fn flip_count(&self) -> u64 {
        self.flips
    }

    pub fn virtio_gpu_pci_bdf(&self) -> Option<(u8, u8, u8)> {
        self.virtio_gpu_pci_bdf
    }

    pub fn set_preferred_mode(&mut self, width: u32, height: u32) {
        if !supported_gpu_mode(width, height) {
            return;
        }
        let mode = DrmModeInfo {
            width,
            height,
            refresh_hz: 60,
        };
        if !self.modes.contains(&mode) {
            self.modes.insert(0, mode);
        }
        self.active_mode = mode;
    }

    /// Return the `(mmap_offset, byte_size)` range of the dumb buffer backing `fb_or_handle`
    /// (accepts either a registered `fb_id` or raw dumb `handle`).
    pub fn dumb_mmap_range(&self, fb_or_handle: u32) -> Option<(u64, u64)> {
        self.dumb_mmap_range_owned(0, fb_or_handle)
    }

    /// Return the live dumb-buffer `(mmap_offset, byte_size)` range strictly by
    /// dumb `handle` (never confusing a framebuffer ID with a dumb handle).
    pub fn dumb_mmap_range_by_handle_owned(
        &self,
        owner_id: u64,
        handle: u32,
    ) -> Option<(u64, u64)> {
        let slot = self
            .buffers
            .iter()
            .find(|b| b.handle == handle && b.owner_id == owner_id)?;
        Some((slot.prime.device_offset(), slot.prime.size()))
    }

    pub fn dumb_mmap_range_owned(&self, owner_id: u64, fb_or_handle: u32) -> Option<(u64, u64)> {
        if let Some(r) = self.fb_mmap_range_owned(owner_id, fb_or_handle) {
            return Some(r);
        }
        self.dumb_mmap_range_by_handle_owned(owner_id, fb_or_handle)
    }

    /// Total virtual mmap aperture size exposed by `/dev/dri/card0` and `/dev/dri/renderD128`.
    pub fn mmap_aperture_bytes(&self) -> u64 {
        self.next_mmap_id
            .max(2)
            .saturating_mul(DRM_DUMB_MMAP_STRIDE)
    }
}

/// Optional hardware VirtIO-GPU 2D controlq scanout callback registered by the kernel.
pub type VirtioGpuScanoutHook = fn(width: u32, height: u32, pitch: u32, pixels: &[u8]) -> bool;
/// Optional hardware VirtIO-GPU 2D controlq scanout callback accepting a paged pixel reader.
pub type VirtioGpuScanoutReaderHook = fn(
    width: u32,
    height: u32,
    pitch: u32,
    avail_bytes: usize,
    read_at: &mut dyn FnMut(usize, &mut [u8]) -> usize,
) -> bool;
/// Optional hardware VirtIO-GPU 2D controlq scanout-disable callback (`SET_SCANOUT` resource_id=0).
pub type VirtioGpuDisableScanoutHook = fn() -> bool;

static VIRTIO_GPU_SCANOUT_HOOK: Mutex<Option<VirtioGpuScanoutHook>> = Mutex::new(None);
static VIRTIO_GPU_SCANOUT_READER_HOOK: Mutex<Option<VirtioGpuScanoutReaderHook>> = Mutex::new(None);
static VIRTIO_GPU_DISABLE_SCANOUT_HOOK: Mutex<Option<VirtioGpuDisableScanoutHook>> =
    Mutex::new(None);

/// Register the hardware VirtIO-GPU 2D controlq submission callback.
pub fn register_virtio_gpu_scanout_hook(hook: VirtioGpuScanoutHook) {
    *VIRTIO_GPU_SCANOUT_HOOK.lock() = Some(hook);
}

/// Register the paged hardware VirtIO-GPU 2D controlq submission callback.
pub fn register_virtio_gpu_scanout_reader_hook(hook: VirtioGpuScanoutReaderHook) {
    *VIRTIO_GPU_SCANOUT_READER_HOOK.lock() = Some(hook);
}

/// Register the hardware VirtIO-GPU 2D scanout-disable callback.
pub fn register_virtio_gpu_disable_scanout_hook(hook: VirtioGpuDisableScanoutHook) {
    *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() = Some(hook);
}

/// Global DRM/KMS device backing `/dev/dri/card0`.
pub static GLOBAL_DRM_DEVICE: Mutex<Option<DrmKmsDevice>> = Mutex::new(None);

static VIRTIO_GPU_DRIVER_IDS: [crate::bus::DriverIdTable; 1] = [crate::bus::DriverIdTable {
    bus: crate::bus::BusType::Pci,
    vendor_id: VIRTIO_GPU_PCI_VENDOR,
    product_id: VIRTIO_GPU_PCI_DEVICE,
    class_code: 0,
}];

/// Probe PCI for VirtIO-GPU (`0x1AF4:0x1050`), initialize `GLOBAL_DRM_DEVICE`
/// (with GOP scanout resolution fallback), and register in `GLOBAL_BUS_REGISTRY`.
pub fn init_drm_subsystem() -> DrmInitReport {
    let found = crate::bus::pci_scan_matching(|d| {
        d.vendor_id == VIRTIO_GPU_PCI_VENDOR && d.device_id == VIRTIO_GPU_PCI_DEVICE
    });
    let pci_bdf = found.first().map(|d| (d.bus, d.device, d.function));

    let (width, height) = crate::framebuffer::fb_info_snapshot()
        .map(|fb| (fb.width, fb.height))
        .filter(|&(w, h)| pci_bdf.is_none() || supported_gpu_mode(w, h))
        .unwrap_or((1280, 720));

    let mut drm = DrmKmsDevice::new(width, height);
    drm.virtio_gpu_pci_bdf = pci_bdf;
    *GLOBAL_DRM_DEVICE.lock() = Some(drm);

    let mut bus = crate::bus::GLOBAL_BUS_REGISTRY.lock();
    bus.register_driver(crate::bus::DriverDescriptor {
        name: "virtio-gpu",
        id_table: &VIRTIO_GPU_DRIVER_IDS,
    });
    if let Some((b, d, f)) = pci_bdf {
        let devpath = format!("/devices/pci0000:{:02x}/{:02x}:{:02x}.{}", b, b, d, f);
        bus.register_device(
            crate::bus::BusType::Pci,
            VIRTIO_GPU_PCI_VENDOR,
            VIRTIO_GPU_PCI_DEVICE,
            0x038000,
            &devpath,
        );
    } else if crate::framebuffer::is_initialized() {
        bus.register_device(
            crate::bus::BusType::Platform,
            0x0001,
            0x0010,
            0x030000,
            "/devices/platform/simple-framebuffer.0",
        );
    }

    DrmInitReport {
        virtio_gpu_pci_found: pci_bdf.is_some(),
        pci_bdf,
        width,
        height,
    }
}

/// Ensure `GLOBAL_DRM_DEVICE` is initialized (lazy fallback for hosted tests / direct calls).
pub fn with_drm_device<R, F: FnOnce(&mut DrmKmsDevice) -> R>(f: F) -> R {
    let mut guard = GLOBAL_DRM_DEVICE.lock();
    if guard.is_none() {
        let (w, h) = crate::framebuffer::fb_info_snapshot()
            .map(|fb| (fb.width, fb.height))
            .unwrap_or((1280, 720));
        *guard = Some(DrmKmsDevice::new(w, h));
    }
    f(guard.as_mut().expect("drm initialized"))
}

/// Snapshot of a validated viewport presentation so the pixel scanout copy,
/// VirtIO-GPU transfer, and GOP framebuffer blit execute completely outside
/// [`GLOBAL_DRM_DEVICE`].
struct PreparedPresentation {
    backing: Arc<DrmDumbBacking>,
    fb_id: u32,
    mode_w: u32,
    mode_h: u32,
    refresh_hz: u32,
    pitch: u32,
    x: u32,
    y: u32,
    start_off: usize,
    end_off: usize,
}

/// Serializes unlocked scanout presentation (`prepare -> copy/blit -> commit`)
/// strictly outside [`GLOBAL_DRM_DEVICE`].
/// Lock order: `DRM_MODESET_LOCK` (in VFS) -> `DRM_PRESENT_LOCK` -> `GLOBAL_DRM_DEVICE`.
static DRM_PRESENT_LOCK: Mutex<()> = Mutex::new(());

/// Allocate and register a DRM dumb buffer on `GLOBAL_DRM_DEVICE` without holding
/// `GLOBAL_DRM_DEVICE` across page allocation and multi-megabyte buffer zeroing.
pub fn create_dumb_owned_global(
    owner_id: u64,
    width: u32,
    height: u32,
    bpp: u32,
) -> Result<DrmDumbBuffer, DrmCreateError> {
    let (pitch, size) = DrmKmsDevice::validate_dumb_geometry(width, height, bpp)
        .map_err(|_| DrmCreateError::Invalid)?;
    let quota = with_drm_device(|drm| drm.reserve_dumb(owner_id, size))
        .map_err(|_| DrmCreateError::QuotaExceeded)?;
    let pixels = DrmPixelBuffer::try_new_zeroed(size as usize).map_err(|err| match err {
        DrmChargeError::QuotaExceeded => DrmCreateError::QuotaExceeded,
        DrmChargeError::OutOfMemory => DrmCreateError::OutOfMemory,
        DrmChargeError::Contended => DrmCreateError::Contended,
    })?;
    with_drm_device(|drm| {
        drm.insert_preallocated_dumb(owner_id, width, height, bpp, pitch, size, pixels, quota)
    })
}

/// Drop each deferred backing outside `GLOBAL_DRM_DEVICE` via `Arc::into_inner`,
/// recording the mmap eviction range strictly for backings whose final strong
/// reference was released here (immune to concurrent `Arc::strong_count` races).
fn finalize_deferred_backings(
    deferred: &mut [Option<((u64, u64), Arc<DrmDumbBacking>)>],
    out: &mut [(u64, u64)],
) -> usize {
    let mut count = 0usize;
    for slot in deferred.iter_mut() {
        if let Some((range, arc)) = slot.take() {
            if let Some(backing) = Arc::into_inner(arc) {
                drop(backing);
                if count < out.len() && !out[..count].contains(&range) {
                    out[count] = range;
                    count += 1;
                }
            }
        }
    }
    count
}

/// Close dumb/GEM `handle` for `owner_id` on `GLOBAL_DRM_DEVICE`, dropping any
/// final `Arc<DrmDumbBacking>` (and freeing all physical pages) strictly outside
/// the global device spin lock.
pub fn destroy_dumb_owned_global(owner_id: u64, handle: u32) -> Result<Option<(u64, u64)>, ()> {
    let dropped = with_drm_device(|drm| drm.destroy_dumb_owned_deferred(owner_id, handle))?;
    match dropped {
        Some((range, arc)) => {
            if let Some(backing) = Arc::into_inner(arc) {
                drop(backing);
                Ok(Some(range))
            } else {
                Ok(None)
            }
        }
        None => Ok(None),
    }
}

/// Remove registered framebuffer `fb_id` for `owner_id` on `GLOBAL_DRM_DEVICE`,
/// dropping any final `Arc<DrmDumbBacking>` strictly outside the global device spin lock.
pub fn rm_fb_owned_global(owner_id: u64, fb_id: u32) -> Result<Option<(u64, u64)>, ()> {
    let (range, dropped) = {
        let _present = DRM_PRESENT_LOCK.lock();
        with_drm_device(|drm| drm.rm_fb_owned_deferred(owner_id, fb_id))?
    };
    if let Some(backing) = Arc::into_inner(dropped) {
        drop(backing);
        Ok(Some(range))
    } else {
        Ok(None)
    }
}

/// Reclaim a bounded batch of buffers and framebuffers owned by `owner_id` on
/// `GLOBAL_DRM_DEVICE`, dropping every reclaimed `Arc<DrmDumbBacking>` strictly
/// outside the global device spin lock.
pub fn destroy_batch_for_owner_global(owner_id: u64, out: &mut [(u64, u64)]) -> (usize, bool) {
    const DEFERRED_CAP: usize = 32;
    let mut deferred: [Option<((u64, u64), Arc<DrmDumbBacking>)>; DEFERRED_CAP] =
        [const { None }; DEFERRED_CAP];
    let max_items = if out.is_empty() {
        DEFERRED_CAP
    } else {
        DEFERRED_CAP.min(out.len())
    };
    let (has_more, deferred_len) = {
        let _present = DRM_PRESENT_LOCK.lock();
        with_drm_device(|drm| {
            drm.destroy_batch_for_owner_deferred(owner_id, &mut deferred[..max_items])
        })
    };
    let count = finalize_deferred_backings(&mut deferred[..deferred_len], out);
    (count, has_more)
}

/// Retry a deferred VirtIO hardware scanout disable without racing an in-flight
/// unlocked scanout presentation. If a presentation currently owns
/// `DRM_PRESENT_LOCK`, it will replace the scanout (clearing `pending_hw_disable`)
/// or leave the retry to a subsequent caller.
pub fn retry_pending_hw_disable_global() -> bool {
    let Some(_present) = DRM_PRESENT_LOCK.try_lock() else {
        return false;
    };
    with_drm_device(|drm| drm.retry_pending_hw_disable())
}

/// Disable CRTC 0 on `GLOBAL_DRM_DEVICE` serialized against unlocked scanout
/// presentations, optionally updating `active_mode_blob_id` only if the blob is
/// still live for `owner_id`.
pub fn disable_crtc_master_owned_global(
    owner_id: u64,
    mode_blob_id: Option<u32>,
) -> Result<(), DrmScanoutError> {
    let _present = DRM_PRESENT_LOCK.lock();
    with_drm_device(|drm| {
        drm.disable_crtc_master_owned(owner_id)?;
        if let Some(bid) = mode_blob_id {
            if bid == 0
                || drm
                    .prop_blobs
                    .iter()
                    .any(|b| b.blob_id == bid && b.owner_id == owner_id)
            {
                drm.active_mode_blob_id = bid;
            } else {
                drm.active_mode_blob_id = 0;
            }
        }
        Ok(())
    })
}

/// Configure CRTC 0 on `GLOBAL_DRM_DEVICE`, executing the scanout pixel copy /
/// VirtIO-GPU transfer / GOP blit strictly outside `GLOBAL_DRM_DEVICE`.
pub fn set_crtc_master_owned_global(
    owner_id: u64,
    fb_id: u32,
    x: u32,
    y: u32,
    requested_mode: Option<(u32, u32, u32)>,
) -> Result<([u8; 48], [u8; 48]), DrmScanoutError> {
    set_crtc_master_owned_global_with_mode_blob(owner_id, fb_id, x, y, requested_mode, None)
}

/// Configure CRTC 0 on `GLOBAL_DRM_DEVICE` and optionally publish `mode_blob_id`
/// atomically on commit, keeping scanout copy work outside `GLOBAL_DRM_DEVICE`.
pub fn set_crtc_master_owned_global_with_mode_blob(
    owner_id: u64,
    fb_id: u32,
    x: u32,
    y: u32,
    requested_mode: Option<(u32, u32, u32)>,
    mode_blob_id: Option<u32>,
) -> Result<([u8; 48], [u8; 48]), DrmScanoutError> {
    let _present = DRM_PRESENT_LOCK.lock();
    let prep = with_drm_device(|drm| {
        if !drm.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        let Some((backing, resolved_id, fb_width, fb_height, pitch, bpp)) =
            drm.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        drm.prepare_viewport_presentation(
            backing,
            resolved_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            x,
            y,
            requested_mode,
        )
        .map_err(|()| DrmScanoutError::Invalid)
    })?;
    let virtio_presented = DrmKmsDevice::execute_presentation_unlocked(&prep)
        .map_err(|()| DrmScanoutError::Invalid)?;
    let cmds = with_drm_device(|drm| {
        let res = drm.commit_viewport_presentation(&prep, virtio_presented);
        drm.dpms_mode = 0;
        if let Some(bid) = mode_blob_id {
            // Re-verify `bid` still exists under `GLOBAL_DRM_DEVICE` so a
            // concurrent `DESTROYPROPBLOB` during unlocked presentation cannot
            // be resurrected as `active_mode_blob_id`.
            if bid == 0
                || drm
                    .prop_blobs
                    .iter()
                    .any(|b| b.blob_id == bid && b.owner_id == owner_id)
            {
                drm.active_mode_blob_id = bid;
            } else {
                drm.active_mode_blob_id = 0;
            }
        }
        res
    });
    drop(prep);
    Ok(cmds)
}

/// Perform an atomic CRTC page flip on `GLOBAL_DRM_DEVICE`, executing the
/// scanout copy/blit outside `GLOBAL_DRM_DEVICE`.
pub fn page_flip_master_owned_global(
    owner_id: u64,
    fb_id: u32,
) -> Result<([u8; 48], [u8; 48]), DrmScanoutError> {
    let _present = DRM_PRESENT_LOCK.lock();
    let prep = with_drm_device(|drm| {
        if !drm.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        if !drm.crtc_enabled || drm.dpms_mode != 0 || drm.active_fb_id_for_owner(owner_id) == 0 {
            return Err(DrmScanoutError::Invalid);
        }
        let Some((backing, resolved_id, fb_width, fb_height, pitch, bpp)) =
            drm.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        let (ax, ay) = (drm.active_x, drm.active_y);
        drm.prepare_viewport_presentation(
            backing,
            resolved_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            ax,
            ay,
            None,
        )
        .map_err(|()| DrmScanoutError::Invalid)
    })?;
    let virtio_presented = DrmKmsDevice::execute_presentation_unlocked(&prep)
        .map_err(|()| DrmScanoutError::Invalid)?;
    let cmds = with_drm_device(|drm| drm.commit_viewport_presentation(&prep, virtio_presented));
    drop(prep);
    Ok(cmds)
}

/// Flush dirty damage on an owned framebuffer on `GLOBAL_DRM_DEVICE`, executing
/// any scanout copy/blit outside `GLOBAL_DRM_DEVICE`.
pub fn dirty_fb_master_owned_global(owner_id: u64, fb_id: u32) -> Result<(), DrmScanoutError> {
    let _present = DRM_PRESENT_LOCK.lock();
    let prep_opt = with_drm_device(|drm| {
        if !drm.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        let Some((backing, resolved_id, fb_width, fb_height, pitch, bpp)) =
            drm.resolve_framebuffer_only(owner_id, fb_id)
        else {
            return Err(DrmScanoutError::NotFound);
        };
        if !drm.crtc_enabled || drm.active_fb_id != resolved_id || drm.dpms_mode != 0 {
            return Ok(None);
        }
        let (ax, ay) = (drm.active_x, drm.active_y);
        drm.prepare_viewport_presentation(
            backing,
            resolved_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            ax,
            ay,
            None,
        )
        .map(Some)
        .map_err(|()| DrmScanoutError::Invalid)
    })?;
    let Some(prep) = prep_opt else {
        return Ok(());
    };
    let virtio_presented = DrmKmsDevice::execute_presentation_unlocked(&prep)
        .map_err(|()| DrmScanoutError::Invalid)?;
    with_drm_device(|drm| {
        let _ = drm.commit_viewport_presentation(&prep, virtio_presented);
    });
    drop(prep);
    Ok(())
}

/// Update connector DPMS state on `GLOBAL_DRM_DEVICE`, executing any wake-up
/// scanout re-presentation outside `GLOBAL_DRM_DEVICE`.
pub fn set_dpms_master_owned_global(owner_id: u64, mode: u32) -> Result<(), DrmScanoutError> {
    let _present = DRM_PRESENT_LOCK.lock();
    if mode != 0 {
        return with_drm_device(|drm| drm.set_dpms_master_owned(owner_id, mode));
    }
    let prep_opt = with_drm_device(|drm| {
        if !drm.is_master(owner_id) {
            return Err(DrmScanoutError::AccessDenied);
        }
        if !drm.crtc_enabled || drm.active_fb_id == 0 {
            drm.dpms_mode = 0;
            return Ok(None);
        }
        let Some(fb) = drm
            .framebuffers
            .iter()
            .find(|f| f.fb_id == drm.active_fb_id)
        else {
            drm.dpms_mode = 0;
            return Ok(None);
        };
        let backing = Arc::clone(&fb.prime.backing);
        let (fb_id, fb_width, fb_height, pitch, bpp) =
            (fb.fb_id, fb.width, fb.height, fb.pitch, fb.bpp);
        let (ax, ay) = (drm.active_x, drm.active_y);
        drm.prepare_viewport_presentation(
            backing, fb_id, fb_width, fb_height, pitch, bpp, ax, ay, None,
        )
        .map(Some)
        .map_err(|()| DrmScanoutError::Invalid)
    })?;
    if let Some(prep) = prep_opt {
        let virtio_presented = DrmKmsDevice::execute_presentation_unlocked(&prep)
            .map_err(|()| DrmScanoutError::Invalid)?;
        with_drm_device(|drm| {
            let _ = drm.commit_viewport_presentation(&prep, virtio_presented);
            drm.dpms_mode = 0;
        });
        drop(prep);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    static DRM_TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn gpu_attach_distinguishes_rejection_from_unknown_dma_ownership() {
        let result = |kind| VirtioGpuCtrlHdr::new(kind, 17).nodata_result();
        assert_eq!(result(VIRTIO_GPU_RESP_OK_NODATA), Some(true));
        for kind in 0x1200..=0x1205 {
            assert_eq!(result(kind), Some(false));
        }
        for kind in [0, VIRTIO_GPU_RESP_OK_DISPLAY_INFO, 0x1206, u32::MAX] {
            assert_eq!(result(kind), None);
        }
    }

    #[test]
    fn gpu_attach_encodes_each_segment_with_exact_length_and_zero_padding() {
        let entries = [(0x1_0000_1000, 4_194_304), (0x9_8765_4000, 2048)];
        let (bytes, len) = encode_gpu_resource_attach_backing(7, &entries).unwrap();
        assert_eq!(len, 64);
        assert_eq!(&bytes[24..28], &7u32.to_le_bytes());
        assert_eq!(&bytes[28..32], &2u32.to_le_bytes());
        for (raw, (addr, len)) in bytes[32..len].chunks_exact(16).zip(entries) {
            assert_eq!(raw[..8], addr.to_le_bytes());
            assert_eq!(raw[8..12], len.to_le_bytes());
            assert_eq!(raw[12..], [0; 4]);
        }
        assert!(encode_gpu_resource_attach_backing(7, &[]).is_none());
        assert!(encode_gpu_resource_attach_backing(7, &[(1, 0)]).is_none());
        assert!(encode_gpu_resource_attach_backing(7, &[(u64::MAX, 2)]).is_none());
        assert!(encode_gpu_resource_attach_backing(7, &[(1, 1); 5]).is_none());
    }

    #[test]
    fn gpu_backing_plans_order_ten_or_smaller_for_every_mode() {
        for (w, h, pages) in [
            (1024, 1024, &[1024][..]),
            (1366, 768, &[1024, 1]),
            (1280, 1024, &[1024, 256]),
            (1920, 1080, &[1024, 1024]),
            (2048, 2048, &[1024; 4]),
        ] {
            let mut requested = Vec::new();
            let bytes = w * h * 4;
            let backing = GpuBacking::try_new(bytes, |n| {
                requested.push(n);
                Some((requested.len() as u64 * 0x100_0000, ()))
            })
            .unwrap();
            assert_eq!(requested, pages);
            let entries = backing.entries();
            assert_eq!(entries.len(), pages.len());
            assert_eq!(
                entries.iter().map(|&(_, n)| n as usize).sum::<usize>(),
                bytes
            );
            assert_eq!(
                encode_gpu_resource_attach_backing(7, entries).unwrap().1,
                32 + 16 * pages.len()
            );
        }
    }

    #[test]
    fn gpu_backing_rolls_back_every_partial_allocation_and_releases_on_drop() {
        use core::cell::Cell;
        struct Block<'a>(&'a Cell<usize>);
        impl Drop for Block<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }
        for fail_at in 0..=4 {
            let live = Cell::new(0);
            let backing = GpuBacking::try_new(GPU_MAX_SCANOUT_BYTES, |pages| {
                assert_eq!(pages, 1024);
                if live.get() == fail_at {
                    return None;
                }
                live.set(live.get() + 1);
                Some((live.get() as u64 * 0x800_000, Block(&live)))
            });
            assert_eq!(backing.is_some(), fail_at == 4);
            assert_eq!(live.get(), if fail_at == 4 { 4 } else { 0 });
            drop(backing);
            assert_eq!(live.get(), 0);
        }
        for size in [0, GPU_MAX_SCANOUT_BYTES + 1, usize::MAX] {
            assert!(GpuBacking::<()>::try_new(size, |_| panic!("oversize allocation")).is_none());
        }
    }

    #[test]
    fn gpu_backing_repacks_padded_rows_across_four_mib_boundary() {
        let row = 1366 * 4;
        let pitch = row + 24;
        let mut backing = GpuBacking::try_new(row * 768, |pages| {
            Some((0, alloc::vec![0xcc; pages * 4096]))
        })
        .unwrap();
        let mut copied = 0usize;
        assert!(backing.copy_pixels(row, pitch, &mut |src, dst| {
            assert_eq!(src, copied / row * pitch + copied % row);
            assert!(src % pitch + dst.len() <= row);
            dst.fill((src / pitch) as u8);
            copied += dst.len();
            dst.len()
        }));
        assert_eq!(copied, row * 768);
        let first = backing.segments[0].as_ref().unwrap();
        let tail = backing.segments[1].as_ref().unwrap();
        assert_eq!(first[GPU_SEGMENT_BYTES - 1], 255);
        assert_eq!(&tail[..2048], &[255; 2048]);
        assert!(tail[2048..].iter().all(|&b| b == 0xcc));
        assert!(!backing.copy_pixels(row, pitch, &mut |_, dst| dst.len() - 1));
    }

    #[test]
    fn gpu_mode_limit_applies_to_display_info_and_preferred_modes() {
        let mut drm = DrmKmsDevice::new(1280, 720);
        let mut resp = [0; 48];
        resp[..24]
            .copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_DISPLAY_INFO, 0).encode());
        resp[40..44].copy_from_slice(&1u32.to_le_bytes());
        for (w, h, valid) in [
            (1920u32, 1080u32, true),
            (2048, 2048, true),
            (2048, 2049, false),
            (3840, 2160, false),
            (65536, 65536, false),
            (u32::MAX, u32::MAX, false),
        ] {
            resp[32..36].copy_from_slice(&w.to_le_bytes());
            resp[36..40].copy_from_slice(&h.to_le_bytes());
            assert_eq!(decode_gpu_display_info(&resp), valid.then_some((w, h)));
            let prev = drm.active_mode();
            drm.set_preferred_mode(w, h);
            assert_eq!(
                drm.modes()
                    .iter()
                    .any(|mode| (mode.width, mode.height) == (w, h)),
                valid
            );
            if !valid {
                assert_eq!(drm.active_mode(), prev);
            }
        }
    }

    #[test]
    fn drm_kms_dumb_buffer_and_virtio_gpu_2d_protocol() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(1280, 720);
        let fb = drm.create_dumb(1280, 720, 32).unwrap();
        assert_eq!(fb.pitch, 1280 * 4);
        assert_eq!(fb.size, (1280 * 4 * 720) as u64);

        let create_cmd = encode_gpu_resource_create_2d(
            fb.resource_id,
            VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM,
            fb.width,
            fb.height,
        );
        let hdr = VirtioGpuCtrlHdr::decode(&create_cmd).unwrap();
        assert_eq!(hdr.cmd_type, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D);

        let (attach_cmd, len) =
            encode_gpu_resource_attach_backing(fb.resource_id, &[(0x1000_0000, 4096)]).unwrap();
        assert_eq!(len, 48);
        assert_eq!(attach_cmd[28..32], 1u32.to_le_bytes());
        assert_eq!(
            VirtioGpuCtrlHdr::decode(&attach_cmd).unwrap().cmd_type,
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING
        );
        let xfer_cmd = encode_gpu_transfer_to_host_2d(fb.resource_id, fb.width, fb.height, 0);
        assert_eq!(
            VirtioGpuCtrlHdr::decode(&xfer_cmd).unwrap().cmd_type,
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D
        );
        let unref_cmd = encode_gpu_resource_unref(fb.resource_id);
        assert_eq!(
            VirtioGpuCtrlHdr::decode(&unref_cmd).unwrap().cmd_type,
            VIRTIO_GPU_CMD_RESOURCE_UNREF
        );
        let mut disp_resp = [0u8; 48];
        disp_resp[0..24]
            .copy_from_slice(&VirtioGpuCtrlHdr::new(VIRTIO_GPU_RESP_OK_DISPLAY_INFO, 0).encode());
        disp_resp[32..36].copy_from_slice(&1280u32.to_le_bytes());
        disp_resp[36..40].copy_from_slice(&800u32.to_le_bytes());
        disp_resp[40..44].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(decode_gpu_display_info(&disp_resp), Some((1280, 800)));

        let (scanout, flush) = drm.page_flip(fb.handle).unwrap();
        assert_eq!(
            VirtioGpuCtrlHdr::decode(&scanout).unwrap().cmd_type,
            VIRTIO_GPU_CMD_SET_SCANOUT
        );
        assert_eq!(
            VirtioGpuCtrlHdr::decode(&flush).unwrap().cmd_type,
            VIRTIO_GPU_CMD_RESOURCE_FLUSH
        );
        assert_eq!(drm.flip_count(), 1);
        drm.destroy_dumb(fb.handle).unwrap();

        // Verify per-FD ownership isolation and close-time reclamation.
        let c1 = drm.create_dumb_owned(10, 320, 200, 32).unwrap();
        let c2 = drm.create_dumb_owned(20, 320, 200, 32).unwrap();
        let off1 = drm.map_dumb_offset_owned(10, c1.handle).unwrap();
        assert!(drm.map_dumb_offset_owned(20, c1.handle).is_err());
        assert!(drm.owns_mmap_offset(10, off1));
        assert!(!drm.owns_mmap_offset(20, off1));
        assert!(drm.destroy_dumb_owned(20, c1.handle).is_err());
        assert!(drm.write_dumb_at_owned(20, off1, &[1, 2, 3, 4]).is_err());
        let (reclaimed, count) = drm.destroy_all_for_owner(10);
        assert_eq!(count, 1);
        assert_eq!(reclaimed[0].0, off1);
        assert!(!drm.owns_mmap_offset(10, off1));
        // Registered framebuffer survives DESTROY_DUMB via shared backing until RMFB.
        let fb2 = drm
            .add_fb_owned(20, c2.handle, c2.width, c2.height, c2.pitch, 32)
            .unwrap();
        // Handle closed while FB still holds backing -> no immediate cache invalidation yet.
        assert_eq!(drm.destroy_dumb_owned(20, c2.handle).unwrap(), None);
        assert!(drm.fb_mmap_range_owned(20, fb2).is_some());
        let rm_range = drm
            .rm_fb_owned(20, fb2)
            .unwrap()
            .expect("last ref invalidated");
        assert_eq!(rm_range.0, (c2.handle as u64) * DRM_DUMB_MMAP_STRIDE);

        // ADDFB2 / GETFB / DIRTYFB coverage
        let c3 = drm.create_dumb_owned(30, 640, 480, 32).unwrap();
        assert!(drm
            .add_fb2_owned(30, c3.handle, 640, 480, c3.pitch, 0x1234_5678)
            .is_err());
        let fb3 = drm
            .add_fb2_owned(30, c3.handle, 640, 480, c3.pitch, DRM_FORMAT_XRGB8888)
            .expect("ADDFB2 XRGB8888 succeeds");
        assert_eq!(
            drm.get_fb_owned(30, fb3),
            Some((640, 480, c3.pitch, 32, 24, 0))
        );
        let fb3_argb = drm
            .add_fb2_owned(30, c3.handle, 640, 480, c3.pitch, DRM_FORMAT_ARGB8888)
            .expect("ADDFB2 ARGB8888 succeeds");
        assert_eq!(
            drm.get_fb_owned(30, fb3_argb),
            Some((640, 480, c3.pitch, 32, 32, 0))
        );
        let _ = drm.rm_fb_owned(30, fb3_argb);
        assert_eq!(drm.get_fb_owned(20, fb3), None);
        drm.set_master_authorized(30, true).unwrap();
        drm.set_crtc_master_owned(30, fb3, 0, 0, Some((640, 480, 60)))
            .unwrap();
        let flips_before = drm.flip_count();
        drm.dirty_fb_master_owned(30, fb3)
            .expect("DIRTYFB on active FB re-presents viewport");
        assert_eq!(drm.flip_count(), flips_before + 1);
        assert_eq!(
            drm.dirty_fb_master_owned(20, fb3),
            Err(DrmScanoutError::AccessDenied)
        );
        let _ = drm.rm_fb_owned(30, fb3);
        let _ = drm.destroy_dumb_owned(30, c3.handle);
        drm.drop_master(30).unwrap();

        // PRIME export/import cross-owner zero-copy sharing + refcounted close + prop blobs.
        let p1 = drm.create_dumb_owned(100, 128, 128, 32).unwrap();
        let off_p1 = drm.map_dumb_offset_owned(100, p1.handle).unwrap();
        let prime = drm
            .export_prime_backing_owned(100, p1.handle)
            .expect("export prime");
        assert_eq!(prime.mmap_base_offset(), off_p1);

        let imp_h1 = drm.import_prime_backing_owned(200, &prime).unwrap();
        let imp_h2 = drm.import_prime_backing_owned(200, &prime).unwrap();
        assert_eq!(imp_h1, imp_h2, "repeated PRIME import reuses handle");
        assert_eq!(drm.map_dumb_offset_owned(200, imp_h1).unwrap(), off_p1);

        assert_eq!(
            drm.write_dumb_at_owned(100, off_p1, &[0xDE, 0xAD, 0xBE, 0xEF]),
            Ok(4)
        );
        let mut rbuf = [0u8; 4];
        assert_eq!(drm.read_dumb_at_owned(200, off_p1, &mut rbuf), Ok(4));
        assert_eq!(rbuf, [0xDE, 0xAD, 0xBE, 0xEF]);
        let mut pbuf = [0u8; 4];
        assert_eq!(prime.read_at(0, &mut pbuf), 4);
        assert_eq!(pbuf, [0xDE, 0xAD, 0xBE, 0xEF]);

        assert_eq!(drm.destroy_dumb_owned(100, p1.handle).unwrap(), None);
        assert_eq!(drm.destroy_dumb_owned(200, imp_h1).unwrap(), None);
        assert!(drm.owns_mmap_offset(200, off_p1));
        assert_eq!(drm.destroy_dumb_owned(200, imp_h1).unwrap(), None);
        assert_eq!(prime.release(), Some((off_p1, p1.size)));

        let blob_id = drm.create_prop_blob_owned(100, &[0x42u8; 68]).unwrap();
        assert_eq!(drm.get_prop_blob(blob_id).unwrap().len(), 68);
        assert!(drm.destroy_prop_blob_owned(200, blob_id).is_err());
        drm.destroy_prop_blob_owned(100, blob_id).unwrap();
        assert!(drm.get_prop_blob(blob_id).is_none());

        // Globally unique DRM mode object IDs (required by libdrm Atomic KMS).
        assert_ne!(DrmKmsDevice::CONNECTOR_ID, DrmKmsDevice::CRTC_ID);
        assert_ne!(DrmKmsDevice::CONNECTOR_ID, DrmKmsDevice::ENCODER_ID);
        assert_ne!(DrmKmsDevice::ENCODER_ID, DrmKmsDevice::CRTC_ID);

        // Multi-bpp dumb buffers (8/16/24/32/64 bpp, 4 KiB page-aligned sizes) + GETFB2 + batch flush handle.
        for bpp in [8u32, 16, 24, 32, 64] {
            let db = drm.create_dumb_owned(300, 128, 64, bpp).unwrap();
            assert_eq!(
                db.size % 4096,
                0,
                "dumb buffer size must be 4 KiB page-aligned"
            );
            let off = drm.map_dumb_offset_owned(300, db.handle).unwrap();
            let cloned = drm
                .clone_prime_by_mmap_offset_owned(300, off)
                .expect("clone prime by mmap offset");
            assert_eq!(cloned.size(), db.size);
            if bpp == 32 {
                let fb_id = drm
                    .add_fb2_owned(300, db.handle, 128, 64, db.pitch, DRM_FORMAT_ARGB8888)
                    .unwrap();
                assert_eq!(
                    drm.get_fb2_owned(300, fb_id),
                    Some((128, 64, DRM_FORMAT_ARGB8888, db.pitch))
                );
                let _ = drm.rm_fb_owned(300, fb_id);
            }
            drop(cloned);
            assert!(drm.destroy_dumb_owned(300, db.handle).unwrap().is_some());
        }
        assert!(drm.create_dumb_owned(300, 64, 64, 0).is_err());
        assert!(drm.create_dumb_owned(300, 64, 64, 256).is_err());

        // Batched close reclamation (`destroy_batch_for_owner`) must drain all buffers
        // and surviving FBs across multiple small fixed-size batches with zero stack bloat.
        let mut expected_offs = alloc::vec::Vec::new();
        for _ in 0..5 {
            let db = drm.create_dumb_owned(400, 64, 64, 32).unwrap();
            expected_offs.push(drm.map_dumb_offset_owned(400, db.handle).unwrap());
        }
        // Also create one FB whose dumb handle is destroyed before close.
        let db_fb = drm.create_dumb_owned(400, 64, 64, 32).unwrap();
        let fb_only_off = drm.map_dumb_offset_owned(400, db_fb.handle).unwrap();
        let _fb_only = drm
            .add_fb_owned(400, db_fb.handle, 64, 64, db_fb.pitch, 32)
            .unwrap();
        assert_eq!(drm.destroy_dumb_owned(400, db_fb.handle).unwrap(), None);
        expected_offs.push(fb_only_off);

        let mut reclaimed_offs = alloc::vec::Vec::new();
        let mut batches = 0usize;
        let mut small_batch = [(0u64, 0u64); 2];
        loop {
            let (n, more) = drm.destroy_batch_for_owner(400, &mut small_batch);
            batches += 1;
            for &(off, _sz) in &small_batch[..n] {
                reclaimed_offs.push(off);
            }
            if !more {
                break;
            }
        }
        assert!(batches >= 3, "6 objects in batch-2 must take >= 3 batches");
        reclaimed_offs.sort_unstable();
        expected_offs.sort_unstable();
        assert_eq!(reclaimed_offs, expected_offs);
        for off in &expected_offs {
            assert!(!drm.owns_mmap_offset(400, *off));
        }
    }

    #[test]
    fn prime_import_deduplicates_only_equal_rights_and_preserves_fb_access() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(320, 200);
        let buf = drm.create_dumb_owned(1, 64, 16, 32).unwrap();
        let rw = drm.export_prime_backing_owned(1, buf.handle).unwrap();
        let ro = rw.clone().into_read_only();
        assert_eq!(rw.write_at(0, &[0x37]), 1);

        let initial_aperture = drm.mmap_aperture_bytes();
        for rw_first in [false, true] {
            let owner = if rw_first { 2 } else { 3 };
            let (first, second) = if rw_first { (&rw, &ro) } else { (&ro, &rw) };
            let a = drm.import_prime_backing_owned(owner, first).unwrap();
            let b = drm.import_prime_backing_owned(owner, second).unwrap();
            assert_ne!(a, b);
            let (reader, writer) = if rw_first { (b, a) } else { (a, b) };
            assert_eq!(drm.import_prime_backing_owned(owner, &ro), Ok(reader));
            let offset = drm.map_dumb_offset_owned(owner, reader).unwrap();
            let rw_offset = drm.map_dumb_offset_owned(owner, writer).unwrap();
            assert_ne!(offset, rw_offset);
            assert_eq!(
                drm.mmap_aperture_bytes(),
                initial_aperture + DRM_DUMB_MMAP_STRIDE
            );
            assert!(drm.write_dumb_at_owned(owner, offset, &[0xff]).is_err());
            assert!(drm
                .clone_mmap_prime_owned(owner, rw_offset)
                .unwrap()
                .is_writable());
            let exported = drm.export_prime_backing_owned(owner, reader).unwrap();
            assert!(!exported.is_writable());
            assert_eq!(exported.mmap_base_offset(), rw.mmap_base_offset());
            assert_eq!(exported.write_at(0, &[0xff]), 0);
            assert_eq!(exported.write_at_if(0, &[0xff], || true), None);
            assert!(drm
                .export_prime_backing_owned(owner, writer)
                .unwrap()
                .is_writable());
            assert_eq!(drm.destroy_dumb_owned(owner, writer), Ok(None));
            assert_eq!(drm.destroy_dumb_owned(owner, reader), Ok(None));
            assert!(!drm
                .clone_mmap_prime_owned(owner, offset)
                .unwrap()
                .is_writable());
            assert!(drm.write_dumb_at_owned(owner, offset, &[0xff]).is_err());
            let fb = drm
                .add_fb_owned(owner, reader, 64, 16, buf.pitch, 32)
                .unwrap();
            assert_eq!(drm.destroy_dumb_owned(owner, reader), Ok(None));
            assert!(!drm.owns_mmap_offset(owner, offset));
            assert!(drm.write_dumb_at_owned(owner, offset, &[0xff]).is_err());
            let mut pixel = [0];
            assert_eq!(drm.read_dumb_at_owned(owner, offset, &mut pixel), Ok(1));
            assert_eq!(pixel, [0x37]);
            assert_eq!(drm.rm_fb_owned(owner, fb), Ok(None));
        }
    }

    #[test]
    fn prime_client_close_preserves_masters_registered_scanout() {
        let _serial = DRM_TEST_SERIAL.lock();
        const EXPORTER: u64 = 1;
        const MASTER: u64 = 2;
        const PEER: u64 = 3;
        for recycle in [false, true] {
            let mut drm = DrmKmsDevice::new(320, 200);
            assert!(drm.claim_master_if_none(MASTER));
            let buf = drm.create_dumb_owned(EXPORTER, 320, 200, 32).unwrap();
            let prime = drm
                .export_prime_backing_owned(EXPORTER, buf.handle)
                .unwrap();
            let handle = drm.import_prime_backing_owned(MASTER, &prime).unwrap();
            assert_ne!(handle, buf.handle);
            let fb = drm
                .add_fb_owned(MASTER, handle, 320, 200, buf.pitch, 32)
                .unwrap();
            // A registered FB alone must keep the scanout alive after GEM_CLOSE.
            assert_eq!(drm.destroy_dumb_owned(MASTER, handle), Ok(None));
            if recycle {
                assert_eq!(drm.destroy_dumb_owned(EXPORTER, buf.handle), Ok(None));
                drm.next_handle = buf.handle;
                let unrelated = drm.create_dumb_owned(PEER, 16, 16, 32).unwrap();
                assert_eq!(unrelated.handle, buf.handle);
            } else {
                drm.import_prime_backing_owned(PEER, &prime).unwrap();
            }
            drm.set_crtc_master_owned(MASTER, fb, 0, 0, None).unwrap();
            for owner in [PEER, EXPORTER] {
                drm.destroy_all_for_owner(owner);
                assert!(drm.is_crtc_enabled());
                assert_eq!(drm.active_fb_id_for_owner(MASTER), fb);
                assert_eq!(drm.active_fb_id_for_owner(owner), 0);
                drm.page_flip_master_owned(MASTER, fb).unwrap();
            }
            drm.destroy_all_for_owner(MASTER);
            assert!(!drm.is_crtc_enabled());
            assert_eq!(drm.active_fb_id(), 0);
            assert!(prime.release().is_some());
        }
    }

    #[test]
    fn prime_raw_flip_tracks_the_presenting_clients_handle() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(320, 200);
        let buf = drm.create_dumb_owned(1, 320, 200, 32).unwrap();
        let prime = drm.export_prime_backing_owned(1, buf.handle).unwrap();
        let imported = drm.import_prime_backing_owned(2, &prime).unwrap();
        let fb = drm
            .add_fb_owned(1, buf.handle, 320, 200, buf.pitch, 32)
            .unwrap();
        drm.page_flip_owned(1, fb).unwrap();
        drm.page_flip_owned(2, imported).unwrap();
        assert_eq!(drm.active_fb_id(), 0);
        drm.destroy_all_for_owner(1);
        assert!(drm.is_crtc_enabled());
        drm.destroy_all_for_owner(2);
        assert!(!drm.is_crtc_enabled());
    }

    #[test]
    fn prime_backing_quota_prop_blob_auth_and_display_max_dim() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(1280, 720);
        let (before_cnt, before_bytes) = live_dumb_backing_usage();
        let db = drm.create_dumb_owned(500, 64, 64, 32).unwrap();
        let prime = drm.export_prime_backing_owned(500, db.handle).unwrap();
        // Destroying the handle while a PRIME reference survives keeps quota charged.
        assert_eq!(drm.destroy_dumb_owned(500, db.handle).unwrap(), None);
        let (mid_cnt, mid_bytes) = live_dumb_backing_usage();
        assert!(mid_cnt > before_cnt);
        assert!(mid_bytes >= before_bytes + db.size);
        drop(prime);
        let (after_cnt, after_bytes) = live_dumb_backing_usage();
        assert_eq!(after_cnt, before_cnt);
        assert_eq!(after_bytes, before_bytes);

        // Property blob authorization: non-owner cannot read private blob,
        // unless it is published as the active CRTC mode blob.
        let blob_id = drm.create_prop_blob_owned(500, &[1, 2, 3, 4]).unwrap();
        assert!(drm.get_prop_blob_owned(500, blob_id).is_some());
        assert!(drm.get_prop_blob_owned(501, blob_id).is_none());
        drm.set_active_mode_blob_id(blob_id);
        assert!(drm.get_prop_blob_owned(501, blob_id).is_some());

        // decode_gpu_display_info rejects dimensions exceeding MAX_DIM.
        let mut resp = [0u8; 48];
        resp[0..4].copy_from_slice(&VIRTIO_GPU_RESP_OK_DISPLAY_INFO.to_le_bytes());
        resp[32..36].copy_from_slice(&(DrmKmsDevice::MAX_DIM + 1).to_le_bytes());
        resp[36..40].copy_from_slice(&1080u32.to_le_bytes());
        resp[40..44].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(decode_gpu_display_info(&resp), None);
    }

    #[test]
    fn drm_client_shares_bound_slots_and_keep_master_room() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(1280, 720);
        assert!(drm.claim_master_if_none(1));
        for id in 2..=4 {
            for _ in 0..DrmKmsDevice::MAX_PROP_BLOBS / 4 {
                drm.create_prop_blob_owned(id, &[1]).unwrap();
            }
            assert!(drm.create_prop_blob_owned(id, &[1]).is_err());
        }
        assert!(drm.create_prop_blob_owned(5, &[1]).is_err());
        drm.create_prop_blob_owned(1, &[1]).unwrap();

        let buf = drm.create_dumb_owned(2, 16, 16, 32).unwrap();
        for _ in 1..DrmKmsDevice::MAX_BUFFERS / 4 {
            drm.create_dumb_owned(2, 16, 16, 32).unwrap();
        }
        assert!(drm.create_dumb_owned(2, 16, 16, 32).is_err());
        let other = drm.create_dumb_owned(3, 16, 16, 32).unwrap();
        let prime = drm.export_prime_backing_owned(3, other.handle).unwrap();
        assert!(drm.import_prime_backing_owned(2, &prime).is_err());
        let existing = drm.export_prime_backing_owned(2, buf.handle).unwrap();
        assert_eq!(
            drm.import_prime_backing_owned(2, &existing).unwrap(),
            buf.handle
        );
        for _ in 0..DrmKmsDevice::MAX_FRAMEBUFFERS / 4 {
            drm.add_fb_owned(2, buf.handle, 16, 16, buf.pitch, 32)
                .unwrap();
        }
        assert!(drm
            .add_fb_owned(2, buf.handle, 16, 16, buf.pitch, 32)
            .is_err());
        drm.add_fb_owned(3, other.handle, 16, 16, other.pitch, 32)
            .unwrap();

        let fourth = drm.create_dumb_owned(4, 16, 16, 32).unwrap();
        for (id, surface) in [(3, &other), (4, &fourth)] {
            for _ in 1..DrmKmsDevice::MAX_BUFFERS / 4 {
                drm.create_dumb_owned(id, 16, 16, 32).unwrap();
            }
            for _ in usize::from(id == 3)..DrmKmsDevice::MAX_FRAMEBUFFERS / 4 {
                drm.add_fb_owned(id, surface.handle, 16, 16, surface.pitch, 32)
                    .unwrap();
            }
        }
        assert!(drm.create_dumb_owned(5, 16, 16, 32).is_err());
        let display = drm.create_dumb_owned(1, 16, 16, 32).unwrap();
        drm.add_fb_owned(1, display.handle, 16, 16, display.pitch, 32)
            .unwrap();

        // A preallocation must not spend a former master's reserved slot.
        let quota = drm.reserve_dumb(1, buf.size).unwrap();
        drm.drop_master(1).unwrap();
        let pixels = DrmPixelBuffer::try_new_zeroed(buf.size as usize).unwrap();
        assert!(drm
            .insert_preallocated_dumb(1, 16, 16, 32, buf.pitch, buf.size, pixels, quota)
            .is_err());
    }

    #[test]
    fn drm_origin_charge_follows_prime_and_rolls_back_partial_allocation() {
        use core::sync::atomic::AtomicUsize;
        let _serial = DRM_TEST_SERIAL.lock();
        static CHARGED: AtomicU64 = AtomicU64::new(0);
        static PAGES: AtomicUsize = AtomicUsize::new(0);
        struct Receipt(u64);
        impl Drop for Receipt {
            fn drop(&mut self) {
                assert_eq!(PAGES.load(Ordering::SeqCst), 0);
                CHARGED.fetch_sub(self.0, Ordering::SeqCst);
            }
        }
        struct Restore(Option<DrmPageAllocatorHooks>, u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                *DRM_PAGE_ALLOCATOR.lock() = self.0;
                set_runtime_max_live_dumb_bytes(self.1);
            }
        }
        let _restore = Restore(*DRM_PAGE_ALLOCATOR.lock(), runtime_max_live_dumb_bytes());
        let before = live_dumb_backing_usage();
        let mut hooks = DrmPageAllocatorHooks {
            try_charge: |_| Err(DrmChargeError::QuotaExceeded),
            alloc_zeroed_page: || {
                assert!(CHARGED.load(Ordering::SeqCst) > 0);
                PAGES
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
                    .ok()
                    .map(|_| 4096)
            },
            free_page: |_| {
                PAGES.fetch_sub(1, Ordering::SeqCst);
            },
            phys_to_virt: |_| unreachable!(),
        };
        register_page_allocator(hooks);
        let mut drm = DrmKmsDevice::new(1280, 720);
        assert!(drm.create_dumb_owned(6, 16, 16, 32).is_err());
        assert_eq!(live_dumb_backing_usage(), before);
        hooks.try_charge = |bytes| {
            CHARGED.fetch_add(bytes, Ordering::SeqCst);
            DrmMemoryCharge::try_new(Receipt(bytes)).ok_or(DrmChargeError::OutOfMemory)
        };
        register_page_allocator(hooks);
        // Two pages required, the second fails. Release the first before refund.
        assert!(drm.create_dumb_owned(6, 64, 32, 32).is_err());
        assert_eq!(CHARGED.load(Ordering::SeqCst), 0);
        assert_eq!(live_dumb_backing_usage(), before);
        set_runtime_max_live_dumb_bytes(4 * 4096);
        let buf = drm.create_dumb_owned(6, 16, 16, 32).unwrap();
        let prime = drm.export_prime_backing_owned(6, buf.handle).unwrap();
        drm.destroy_dumb_owned(6, buf.handle).unwrap();
        assert!(drm.reserve_dumb(6, 4096).is_err());
        let second = drm.reserve_dumb(7, 4096).unwrap();
        let third = drm.reserve_dumb(8, 4096).unwrap();
        assert!(drm.reserve_dumb(9, 4096).is_err());
        assert!(drm.claim_master_if_none(9));
        let old_master = drm.reserve_dumb(9, 4096).unwrap();
        drm.drop_master(9).unwrap();
        assert!(drm.claim_master_if_none(10));
        // Existing physical pages survive master handoff until final release.
        assert!(drm.reserve_dumb(10, 4096).is_err());
        drop(old_master);
        assert!(drm.reserve_dumb(10, 4096).is_ok());
        drop((second, third));
        assert_eq!(CHARGED.load(Ordering::SeqCst), buf.size);
        drop(prime);
        assert_eq!(CHARGED.load(Ordering::SeqCst), 0);
        assert_eq!(live_dumb_backing_usage(), before);
        assert!(drm.reserve_dumb(6, 4096).is_ok());
    }

    #[test]
    fn drm_dumb_128mib_stride_and_runtime_budget_scaling() {
        let _serial = DRM_TEST_SERIAL.lock();
        assert!(
            DRM_MAX_DUMB_BYTES <= DRM_DUMB_MMAP_STRIDE,
            "dumb buffer size ceiling must not exceed fake mmap stride"
        );
        assert_eq!(DRM_MAX_DUMB_BYTES, 128 * 1024 * 1024);
        assert_eq!(DRM_DUMB_MMAP_STRIDE, 128 * 1024 * 1024);
        assert_eq!(DRM_MAX_LIVE_BACKINGS, 1024);

        let prev = runtime_max_live_dumb_bytes();
        // The managed-RAM limit applies on small guests as well.
        set_runtime_max_live_dumb_bytes(1024 * 1024 * 1024);
        assert_eq!(runtime_max_live_dumb_bytes(), 1024 * 1024 * 1024);
        set_runtime_max_live_dumb_bytes(64 * 1024 * 1024);
        assert_eq!(runtime_max_live_dumb_bytes(), 64 * 1024 * 1024);
        set_runtime_max_live_dumb_bytes(prev);
    }

    #[test]
    fn drivers_virtio4_free_page_and_scanout_run_outside_global_drm_lock() {
        use core::sync::atomic::{AtomicU64, AtomicUsize};

        let _serial = DRM_TEST_SERIAL.lock();

        static FREES_SEEN: AtomicUsize = AtomicUsize::new(0);
        static SCANOUTS_SEEN: AtomicUsize = AtomicUsize::new(0);
        static NEXT_PAGE_ADDR: AtomicU64 = AtomicU64::new(0x1000);
        static TEST_PAGE: Mutex<[u8; 4096]> = Mutex::new([0u8; 4096]);

        struct Restore {
            prev_alloc: Option<DrmPageAllocatorHooks>,
            prev_reader: Option<VirtioGpuScanoutReaderHook>,
            prev_disable: Option<VirtioGpuDisableScanoutHook>,
            prev_dev: Option<DrmKmsDevice>,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                *DRM_PAGE_ALLOCATOR.lock() = self.prev_alloc;
                *VIRTIO_GPU_SCANOUT_READER_HOOK.lock() = self.prev_reader;
                *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() = self.prev_disable;
                let old = core::mem::replace(&mut *GLOBAL_DRM_DEVICE.lock(), self.prev_dev.take());
                drop(old);
            }
        }
        let _restore = Restore {
            prev_alloc: *DRM_PAGE_ALLOCATOR.lock(),
            prev_reader: *VIRTIO_GPU_SCANOUT_READER_HOOK.lock(),
            prev_disable: *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock(),
            prev_dev: GLOBAL_DRM_DEVICE.lock().take(),
        };

        FREES_SEEN.store(0, Ordering::SeqCst);
        SCANOUTS_SEEN.store(0, Ordering::SeqCst);
        NEXT_PAGE_ADDR.store(0x1000, Ordering::SeqCst);

        *GLOBAL_DRM_DEVICE.lock() = Some(DrmKmsDevice::new(32, 32));
        register_page_allocator(DrmPageAllocatorHooks {
            try_charge: |_| DrmMemoryCharge::try_new(()).ok_or(DrmChargeError::OutOfMemory),
            alloc_zeroed_page: || Some(NEXT_PAGE_ADDR.fetch_add(4096, Ordering::SeqCst)),
            free_page: |_| {
                assert!(
                    GLOBAL_DRM_DEVICE.try_lock().is_some(),
                    "GLOBAL_DRM_DEVICE must be unlocked when freeing backing pages"
                );
                FREES_SEEN.fetch_add(1, Ordering::SeqCst);
            },
            phys_to_virt: |_| TEST_PAGE.lock().as_mut_ptr(),
        });
        register_virtio_gpu_scanout_reader_hook(|_w, _h, _pitch, _avail, _reader| {
            assert!(
                GLOBAL_DRM_DEVICE.try_lock().is_some(),
                "GLOBAL_DRM_DEVICE must be unlocked during scanout pixel copy"
            );
            SCANOUTS_SEEN.fetch_add(1, Ordering::SeqCst);
            true
        });
        register_virtio_gpu_disable_scanout_hook(|| true);

        let owner = 9001u64;
        assert!(with_drm_device(|drm| drm.claim_master_if_none(owner)));

        // 1) destroy_dumb_owned_global frees pages outside GLOBAL_DRM_DEVICE.
        let b1 = create_dumb_owned_global(owner, 16, 16, 32).expect("create b1");
        assert!(destroy_dumb_owned_global(owner, b1.handle)
            .expect("destroy b1")
            .is_some());
        assert_eq!(FREES_SEEN.load(Ordering::SeqCst), 1);

        // Verify distinct error propagation: ledger/heap OOM vs quota refusal.
        register_page_allocator(DrmPageAllocatorHooks {
            try_charge: |_| Err(DrmChargeError::OutOfMemory),
            alloc_zeroed_page: || Some(NEXT_PAGE_ADDR.fetch_add(4096, Ordering::SeqCst)),
            free_page: |_| {},
            phys_to_virt: |_| TEST_PAGE.lock().as_mut_ptr(),
        });
        assert_eq!(
            create_dumb_owned_global(owner, 16, 16, 32).err(),
            Some(DrmCreateError::OutOfMemory)
        );
        register_page_allocator(DrmPageAllocatorHooks {
            try_charge: |_| Err(DrmChargeError::QuotaExceeded),
            alloc_zeroed_page: || Some(NEXT_PAGE_ADDR.fetch_add(4096, Ordering::SeqCst)),
            free_page: |_| {},
            phys_to_virt: |_| TEST_PAGE.lock().as_mut_ptr(),
        });
        assert_eq!(
            create_dumb_owned_global(owner, 16, 16, 32).err(),
            Some(DrmCreateError::QuotaExceeded)
        );
        register_page_allocator(DrmPageAllocatorHooks {
            try_charge: |_| Err(DrmChargeError::Contended),
            alloc_zeroed_page: || Some(NEXT_PAGE_ADDR.fetch_add(4096, Ordering::SeqCst)),
            free_page: |_| {},
            phys_to_virt: |_| TEST_PAGE.lock().as_mut_ptr(),
        });
        assert_eq!(
            create_dumb_owned_global(owner, 16, 16, 32).err(),
            Some(DrmCreateError::Contended)
        );
        register_page_allocator(DrmPageAllocatorHooks {
            try_charge: |_| DrmMemoryCharge::try_new(()).ok_or(DrmChargeError::OutOfMemory),
            alloc_zeroed_page: || Some(NEXT_PAGE_ADDR.fetch_add(4096, Ordering::SeqCst)),
            free_page: |_| {
                assert!(
                    GLOBAL_DRM_DEVICE.try_lock().is_some(),
                    "GLOBAL_DRM_DEVICE must be unlocked when freeing backing pages"
                );
                FREES_SEEN.fetch_add(1, Ordering::SeqCst);
            },
            phys_to_virt: |_| TEST_PAGE.lock().as_mut_ptr(),
        });

        // 2) set_crtc / page_flip / dirty_fb / dpms present outside GLOBAL_DRM_DEVICE,
        //    and rm_fb_owned_global frees final backing outside GLOBAL_DRM_DEVICE.
        let b2 = create_dumb_owned_global(owner, 32, 32, 32).expect("create b2");
        let fb2 = with_drm_device(|drm| {
            drm.add_fb_owned(owner, b2.handle, b2.width, b2.height, b2.pitch, 32)
        })
        .expect("add fb2");
        set_crtc_master_owned_global(owner, fb2, 0, 0, Some((32, 32, 60))).expect("set_crtc");
        page_flip_master_owned_global(owner, fb2).expect("page_flip");
        dirty_fb_master_owned_global(owner, fb2).expect("dirty_fb");
        assert_eq!(SCANOUTS_SEEN.load(Ordering::SeqCst), 3);

        assert_eq!(
            destroy_dumb_owned_global(owner, b2.handle).expect("close b2 handle"),
            None
        );
        assert_eq!(FREES_SEEN.load(Ordering::SeqCst), 1);
        assert!(rm_fb_owned_global(owner, fb2).expect("rm_fb fb2").is_some());
        assert_eq!(FREES_SEEN.load(Ordering::SeqCst), 2);

        // 3) Batched close (destroy_batch_for_owner_global) frees both dumb and
        //    FB-only backings outside GLOBAL_DRM_DEVICE and reports exact eviction ranges.
        let b3 = create_dumb_owned_global(owner, 16, 16, 32).expect("create b3");
        let b4 = create_dumb_owned_global(owner, 16, 16, 32).expect("create b4");
        let _fb4 = with_drm_device(|drm| {
            drm.add_fb_owned(owner, b4.handle, b4.width, b4.height, b4.pitch, 32)
        })
        .expect("add fb4");
        let mut ranges = [(0u64, 0u64); 8];
        let (written, has_more) = destroy_batch_for_owner_global(owner, &mut ranges);
        assert!(!has_more);
        assert_eq!(written, 2);
        let _ = b3;
        assert_eq!(FREES_SEEN.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn drivers_virtio7_ids_wrap_and_reuse_freed_values_past_u32_max() {
        let _serial = DRM_TEST_SERIAL.lock();
        let mut drm = DrmKmsDevice::new(64, 64);

        // Anchor live objects at the wrap floor IDs (handle=1, fb_id=100, blob_id=200)
        // so wrap-around must skip them rather than colliding.
        let pinned_buf = drm.create_dumb_owned(1, 16, 16, 32).expect("pinned buf");
        assert_eq!(pinned_buf.handle, 1);
        let pinned_fb = drm
            .add_fb_owned(
                1,
                pinned_buf.handle,
                pinned_buf.width,
                pinned_buf.height,
                pinned_buf.pitch,
                32,
            )
            .expect("pinned fb");
        assert_eq!(pinned_fb, 100);
        let pinned_blob = drm
            .create_prop_blob_owned(1, &[1, 2, 3, 4])
            .expect("pinned blob");
        assert_eq!(pinned_blob, 200);

        // Fast-forward all three 32-bit cursors to u32::MAX - 1 and run multiple
        // create/destroy cycles past the 32-bit boundary.
        drm.next_handle = u32::MAX - 1;
        drm.next_fb_id = u32::MAX - 1;
        drm.next_blob_id = u32::MAX - 1;

        let mut seen_handles = Vec::new();
        let mut seen_fbs = Vec::new();
        let mut seen_blobs = Vec::new();
        for _ in 0..5 {
            let b = drm.create_dumb_owned(2, 16, 16, 32).expect("wrap handle");
            assert_ne!(b.handle, pinned_buf.handle);
            assert_ne!(b.handle, pinned_fb);
            let fb = drm
                .add_fb_owned(2, b.handle, b.width, b.height, b.pitch, 32)
                .expect("wrap fb_id");
            assert_ne!(fb, pinned_fb);
            assert_ne!(fb, pinned_buf.handle);
            let blob = drm
                .create_prop_blob_owned(2, &[9, 8, 7, 6])
                .expect("wrap blob_id");
            assert_ne!(blob, pinned_blob);

            seen_handles.push(b.handle);
            seen_fbs.push(fb);
            seen_blobs.push(blob);

            drm.rm_fb_owned(2, fb).expect("rm wrapped fb");
            drm.destroy_dumb_owned(2, b.handle)
                .expect("destroy wrapped buf");
            drm.destroy_prop_blob_owned(2, blob)
                .expect("destroy wrapped blob");
        }

        assert_eq!(seen_handles, alloc::vec![u32::MAX - 1, u32::MAX, 2, 3, 4]);
        // Iteration 0 allocates handle == u32::MAX - 1 first, so fb_id skips it
        // to remain disjoint from live handles and wraps from u32::MAX to 101.
        assert_eq!(seen_fbs, alloc::vec![u32::MAX, 101, 102, 103, 104]);
        assert_eq!(
            seen_blobs,
            alloc::vec![u32::MAX - 1, u32::MAX, 201, 202, 203]
        );
    }
}
