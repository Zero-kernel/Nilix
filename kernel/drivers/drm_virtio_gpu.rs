//! DRM/KMS Mode-Setting Core (`/dev/dri/card0`) & VirtIO-GPU 2D Protocol.
//!
//! Implements:
//! - Linux DRM/KMS dumb-buffer management (`create_dumb`, `destroy_dumb`, stride/size
//!   alignment, bounded pixel storage) and CRTC/Connector mode-setting + page-flip.
//! - VirtIO-GPU 1.1 2D control-queue wire commands (`GET_DISPLAY_INFO`,
//!   `RESOURCE_CREATE_2D`, `RESOURCE_ATTACH_BACKING`, `SET_SCANOUT`,
//!   `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`, `RESOURCE_UNREF`).

use alloc::format;
use alloc::sync::Arc;
use alloc::vec::Vec;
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
    if enabled != 0 && w >= 320 && h >= 200 {
        Some((w, h))
    } else {
        None
    }
}

/// Encode `VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING` with 1 contiguous DMA mem entry (48 bytes).
pub fn encode_gpu_resource_attach_backing(
    resource_id: u32,
    phys_addr: u64,
    byte_len: u32,
) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..24].copy_from_slice(
        &VirtioGpuCtrlHdr::new(VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, 0).encode(),
    );
    out[24..28].copy_from_slice(&resource_id.to_le_bytes());
    out[28..32].copy_from_slice(&1u32.to_le_bytes()); // nr_entries = 1
    out[32..40].copy_from_slice(&phys_addr.to_le_bytes());
    out[40..44].copy_from_slice(&byte_len.to_le_bytes());
    out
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

/// Fixed per-handle fake mmap offset stride (16 MiB per dumb buffer slot).
pub const DRM_DUMB_MMAP_STRIDE: u64 = 16 * 1024 * 1024;
/// Maximum pixel bytes per single dumb buffer (16 MiB).
pub const DRM_MAX_DUMB_BYTES: u64 = 16 * 1024 * 1024;

struct DrmDumbBacking {
    meta: DrmDumbBuffer,
    pixels: Mutex<Vec<u8>>,
}

struct DrmDumbSlot {
    owner_id: u64,
    backing: Arc<DrmDumbBacking>,
}

/// DRM framebuffer object created via `DRM_IOCTL_MODE_ADDFB`.
/// Retains an `Arc` reference to its backing pixel store so `DESTROY_DUMB`
/// can close the dumb handle without invalidating a live registered framebuffer.
pub struct DrmFramebufferObj {
    pub owner_id: u64,
    pub fb_id: u32,
    pub handle: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub bpp: u32,
    pub depth: u32,
    backing: Arc<DrmDumbBacking>,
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

/// DRM/KMS device state (`/dev/dri/card0`) backed by VirtIO-GPU or UEFI GOP.
pub struct DrmKmsDevice {
    next_handle: u32,
    next_fb_id: u32,
    modes: Vec<DrmModeInfo>,
    active_mode: DrmModeInfo,
    active_fb_handle: Option<u32>,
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
    flips: u64,
    virtio_gpu_pci_bdf: Option<(u8, u8, u8)>,
}

impl DrmKmsDevice {
    pub const MAX_BUFFERS: usize = 32;
    pub const MAX_FRAMEBUFFERS: usize = 64;
    pub const MAX_DIM: u32 = 7680;
    pub const CONNECTOR_ID: u32 = 1;
    pub const CRTC_ID: u32 = 1;
    pub const ENCODER_ID: u32 = 1;

    pub fn new(default_width: u32, default_height: u32) -> Self {
        let mode = DrmModeInfo {
            width: default_width.max(320),
            height: default_height.max(200),
            refresh_hz: 60,
        };
        Self {
            next_handle: 1,
            next_fb_id: 100,
            modes: alloc::vec![mode],
            active_mode: mode,
            active_fb_handle: None,
            active_fb_id: 0,
            active_x: 0,
            active_y: 0,
            crtc_enabled: true,
            dpms_mode: 0,
            pending_hw_disable: false,
            master_owner_id: None,
            buffers: Vec::new(),
            framebuffers: Vec::new(),
            flips: 0,
            virtio_gpu_pci_bdf: None,
        }
    }

    pub fn create_dumb(&mut self, width: u32, height: u32, bpp: u32) -> Result<DrmDumbBuffer, ()> {
        self.create_dumb_owned(0, width, height, bpp)
    }

    pub fn create_dumb_owned(
        &mut self,
        owner_id: u64,
        width: u32,
        height: u32,
        bpp: u32,
    ) -> Result<DrmDumbBuffer, ()> {
        if width == 0
            || height == 0
            || width > Self::MAX_DIM
            || height > Self::MAX_DIM
            || bpp != 32
            || self.buffers.len() >= Self::MAX_BUFFERS
        {
            return Err(());
        }
        let pitch = width
            .checked_mul(bpp / 8)
            .and_then(|p| p.checked_add(63))
            .map(|p| p & !63)
            .ok_or(())?;
        let size = (pitch as u64).checked_mul(height as u64).ok_or(())?;
        if size == 0 || size > DRM_MAX_DUMB_BYTES {
            return Err(());
        }
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(size as usize).map_err(|_| ())?;
        pixels.resize(size as usize, 0);
        self.buffers.try_reserve(1).map_err(|_| ())?;

        let handle = self.next_handle;
        let next_handle = self.next_handle.checked_add(1).ok_or(())?;
        let buf = DrmDumbBuffer {
            handle,
            resource_id: handle,
            width,
            height,
            bpp,
            pitch,
            size,
        };
        let backing = Arc::try_new(DrmDumbBacking {
            meta: buf,
            pixels: Mutex::new(pixels),
        })
        .map_err(|_| ())?;
        self.next_handle = next_handle;
        self.buffers.push(DrmDumbSlot { owner_id, backing });
        Ok(buf)
    }

    /// Return the deterministic page-aligned fake mmap offset for `handle` (`DRM_IOCTL_MODE_MAP_DUMB`).
    pub fn map_dumb_offset(&self, handle: u32) -> Result<u64, ()> {
        self.map_dumb_offset_owned(0, handle)
    }

    pub fn map_dumb_offset_owned(&self, owner_id: u64, handle: u32) -> Result<u64, ()> {
        if !self
            .buffers
            .iter()
            .any(|s| s.backing.meta.handle == handle && s.owner_id == owner_id)
        {
            return Err(());
        }
        (handle as u64).checked_mul(DRM_DUMB_MMAP_STRIDE).ok_or(())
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
        if self.framebuffers.len() >= Self::MAX_FRAMEBUFFERS {
            return Err(());
        }
        let slot = self
            .buffers
            .iter()
            .find(|s| s.backing.meta.handle == handle && s.owner_id == owner_id)
            .ok_or(())?;
        let min_pitch = width.checked_mul(4).ok_or(())?;
        let fb_bytes = (pitch as u64).checked_mul(height as u64).ok_or(())?;
        if width == 0
            || height == 0
            || bpp != 32
            || (depth != 24 && depth != 32)
            || pitch < min_pitch
            || fb_bytes > slot.backing.meta.size
        {
            return Err(());
        }
        let backing = Arc::clone(&slot.backing);
        self.framebuffers.try_reserve(1).map_err(|_| ())?;
        let fb_id = self.next_fb_id;
        self.next_fb_id = self.next_fb_id.checked_add(1).ok_or(())?;
        self.framebuffers.push(DrmFramebufferObj {
            owner_id,
            fb_id,
            handle,
            width,
            height,
            pitch,
            bpp,
            depth,
            backing,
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
            if let Some(hook) = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() {
                if !hook() {
                    return Err(DrmScanoutError::Unsupported);
                }
            } else if VIRTIO_GPU_SCANOUT_HOOK.lock().is_some() {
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
                let backing = Arc::clone(&fb.backing);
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
                self.active_fb_handle = None;
            }
        }
        let removed = self.framebuffers.remove(pos);
        let handle = removed.handle;
        let still_live_handle = self
            .buffers
            .iter()
            .any(|b| b.backing.meta.handle == handle && b.owner_id == owner_id);
        let still_live_fb = self
            .framebuffers
            .iter()
            .any(|f| f.handle == handle && f.owner_id == owner_id);
        if !still_live_handle && !still_live_fb {
            Ok(Some((
                (handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
                removed.backing.meta.size,
            )))
        } else {
            Ok(None)
        }
    }

    fn find_backing_by_handle_owned(
        &self,
        owner_id: u64,
        handle: u32,
    ) -> Option<Arc<DrmDumbBacking>> {
        if let Some(slot) = self
            .buffers
            .iter()
            .find(|s| s.backing.meta.handle == handle && s.owner_id == owner_id)
        {
            return Some(Arc::clone(&slot.backing));
        }
        self.framebuffers
            .iter()
            .find(|f| f.handle == handle && f.owner_id == owner_id)
            .map(|f| Arc::clone(&f.backing))
    }

    /// Return `true` iff `offset` falls inside a live open dumb buffer owned by `owner_id`.
    pub fn owns_mmap_offset(&self, owner_id: u64, offset: u64) -> bool {
        let Ok(handle) = u32::try_from(offset / DRM_DUMB_MMAP_STRIDE) else {
            return false;
        };
        let rel = offset % DRM_DUMB_MMAP_STRIDE;
        self.buffers.iter().any(|s| {
            s.backing.meta.handle == handle && s.owner_id == owner_id && rel < s.backing.meta.size
        })
    }

    /// Read bytes from a dumb buffer (or surviving FB backing) mapped at
    /// `offset = handle * DRM_DUMB_MMAP_STRIDE + rel`.
    pub fn read_dumb_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ()> {
        self.read_dumb_at_owned(0, offset, dst)
    }

    pub fn read_dumb_at_owned(
        &self,
        owner_id: u64,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize, ()> {
        let handle = u32::try_from(offset / DRM_DUMB_MMAP_STRIDE).map_err(|_| ())?;
        let rel = (offset % DRM_DUMB_MMAP_STRIDE) as usize;
        let backing = self
            .find_backing_by_handle_owned(owner_id, handle)
            .ok_or(())?;
        let pixels = backing.pixels.lock();
        if rel >= pixels.len() {
            return Ok(0);
        }
        let n = dst.len().min(pixels.len() - rel);
        dst[..n].copy_from_slice(&pixels[rel..rel + n]);
        Ok(n)
    }

    /// Write bytes into a dumb buffer (or surviving FB backing) mapped at
    /// `offset = handle * DRM_DUMB_MMAP_STRIDE + rel`.
    pub fn write_dumb_at(&mut self, offset: u64, src: &[u8]) -> Result<usize, ()> {
        self.write_dumb_at_owned(0, offset, src)
    }

    pub fn write_dumb_at_owned(
        &mut self,
        owner_id: u64,
        offset: u64,
        src: &[u8],
    ) -> Result<usize, ()> {
        let handle = u32::try_from(offset / DRM_DUMB_MMAP_STRIDE).map_err(|_| ())?;
        let rel = (offset % DRM_DUMB_MMAP_STRIDE) as usize;
        let backing = self
            .find_backing_by_handle_owned(owner_id, handle)
            .ok_or(())?;
        let mut pixels = backing.pixels.lock();
        if rel >= pixels.len() {
            return Ok(0);
        }
        let n = src.len().min(pixels.len() - rel);
        pixels[rel..rel + n].copy_from_slice(&src[..n]);
        Ok(n)
    }

    pub fn destroy_dumb(&mut self, handle: u32) -> Result<(), ()> {
        self.destroy_dumb_owned(0, handle).map(|_| ())
    }

    /// Close dumb `handle` for `owner_id`. Returns `Ok(Some((mmap_offset, size)))`
    /// when no registered framebuffer references `handle` (so its cached pages can
    /// be invalidated immediately), or `Ok(None)` when at least one framebuffer
    /// keeps the backing alive (preserving existing `MAP_SHARED` writeback until `RMFB`).
    pub fn destroy_dumb_owned(
        &mut self,
        owner_id: u64,
        handle: u32,
    ) -> Result<Option<(u64, u64)>, ()> {
        let pos = self
            .buffers
            .iter()
            .position(|b| b.backing.meta.handle == handle && b.owner_id == owner_id)
            .ok_or(())?;
        let removed = self.buffers.remove(pos);
        let range = (
            (removed.backing.meta.handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
            removed.backing.meta.size,
        );
        if self.active_fb_id == 0 && self.active_fb_handle == Some(handle) {
            self.active_fb_handle = None;
        }
        let still_referenced_by_fb = self
            .framebuffers
            .iter()
            .any(|f| f.handle == handle && f.owner_id == owner_id);
        if still_referenced_by_fb {
            Ok(None)
        } else {
            Ok(Some(range))
        }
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

    /// Reclaim every dumb buffer and framebuffer owned by `owner_id` when a DRM client FD closes.
    /// Returns a fixed stack array `(ranges, count)` with zero heap allocation covering both
    /// live dumb handles and handle-closed-but-FB-alive backings so close never panics on OOM.
    pub fn destroy_all_for_owner(
        &mut self,
        owner_id: u64,
    ) -> ([(u64, u64); Self::MAX_CLOSE_RANGES], usize) {
        self.release_master(owner_id);
        let mut ranges = [(0u64, 0u64); Self::MAX_CLOSE_RANGES];
        let mut count = 0usize;
        let mut active_cleared = false;
        self.buffers.retain(|b| {
            if b.owner_id == owner_id {
                let r = (
                    (b.backing.meta.handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
                    b.backing.meta.size,
                );
                if count < ranges.len() && !ranges[..count].contains(&r) {
                    ranges[count] = r;
                    count += 1;
                }
                if self.active_fb_handle == Some(b.backing.meta.handle) {
                    active_cleared = true;
                }
                false
            } else {
                true
            }
        });
        self.framebuffers.retain(|f| {
            if f.owner_id == owner_id {
                let r = (
                    (f.handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
                    f.backing.meta.size,
                );
                if count < ranges.len() && !ranges[..count].contains(&r) {
                    ranges[count] = r;
                    count += 1;
                }
                if self.active_fb_id == f.fb_id {
                    active_cleared = true;
                }
                false
            } else {
                true
            }
        });
        if active_cleared {
            if self.crtc_enabled {
                if self.disable_crtc().is_err() {
                    // Final close has already removed the owner's framebuffers. Detach
                    // software CRTC state, blank any available GOP fallback so the previous
                    // image does not remain visible, and flag the failed backend for retry.
                    if crate::framebuffer::is_initialized() {
                        crate::framebuffer::clear_black();
                    }
                    self.active_fb_handle = None;
                    self.active_fb_id = 0;
                    self.crtc_enabled = false;
                    self.pending_hw_disable = true;
                }
            } else {
                self.active_fb_handle = None;
                self.active_fb_id = 0;
            }
        } else if self.pending_hw_disable {
            if let Some(hook) = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() {
                if hook() {
                    self.pending_hw_disable = false;
                }
            }
        }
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
            Arc::clone(&fb.backing),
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
            .find(|b| b.backing.meta.handle == fb_or_handle && b.owner_id == owner_id)?;
        let m = slot.backing.meta;
        Some((
            Arc::clone(&slot.backing),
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
        Some((
            (fb.handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
            fb.backing.meta.size,
        ))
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
        let buf = backing.meta;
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
        let pixels = backing.pixels.lock();
        if pitch < min_pitch || end_off > pixels.len() {
            return Err(());
        }
        let viewport_pixels = &pixels[start_off..];
        let mut has_backend = false;
        let mut presented = false;
        let mut virtio_presented = false;
        if let Some(hook) = *VIRTIO_GPU_SCANOUT_HOOK.lock() {
            has_backend = true;
            if hook(mode_w, mode_h, pitch, viewport_pixels) {
                presented = true;
                virtio_presented = true;
            }
        }
        if crate::framebuffer::is_initialized() {
            has_backend = true;
            if crate::framebuffer::blit_bgra32(mode_w, mode_h, pitch, viewport_pixels) {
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
        self.active_fb_handle = Some(buf.handle);
        if fb_id != 0 {
            self.active_fb_id = fb_id;
        }
        self.active_x = x;
        self.active_y = y;
        self.crtc_enabled = true;
        // Clear pending VirtIO disable only once VirtIO itself confirms a replacement scanout.
        if virtio_presented {
            self.pending_hw_disable = false;
        }
        self.active_mode = DrmModeInfo {
            width: mode_w,
            height: mode_h,
            refresh_hz,
        };
        self.flips = self.flips.saturating_add(1);
        let scanout = encode_gpu_set_scanout(0, buf.resource_id, mode_w, mode_h);
        let flush = encode_gpu_resource_flush(buf.resource_id, mode_w, mode_h);
        Ok((scanout, flush))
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
        self.present_viewport(
            backing,
            fb_id,
            fb_width,
            fb_height,
            pitch,
            bpp,
            0,
            0,
            Some((fb_width, fb_height, 60)),
        )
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
        if let Some(hook) = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() {
            if !hook() {
                return Err(());
            }
        } else if VIRTIO_GPU_SCANOUT_HOOK.lock().is_some() {
            return Err(());
        }
        if crate::framebuffer::is_initialized() {
            crate::framebuffer::clear_black();
        }
        self.active_fb_handle = None;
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
        if let Some(hook) = *VIRTIO_GPU_DISABLE_SCANOUT_HOOK.lock() {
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
        if width < 320 || height < 200 || width > Self::MAX_DIM || height > Self::MAX_DIM {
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
            .find(|b| b.backing.meta.handle == handle && b.owner_id == owner_id)?;
        Some((
            (slot.backing.meta.handle as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE),
            slot.backing.meta.size,
        ))
    }

    pub fn dumb_mmap_range_owned(&self, owner_id: u64, fb_or_handle: u32) -> Option<(u64, u64)> {
        let handle = self
            .framebuffers
            .iter()
            .find(|f| f.fb_id == fb_or_handle && f.owner_id == owner_id)
            .map(|f| f.handle)
            .unwrap_or(fb_or_handle);
        self.dumb_mmap_range_by_handle_owned(owner_id, handle)
    }

    /// Total virtual mmap aperture size exposed by `/dev/dri/card0`.
    pub fn mmap_aperture_bytes(&self) -> u64 {
        (self.next_handle.max(2) as u64).saturating_mul(DRM_DUMB_MMAP_STRIDE)
    }
}

/// Optional hardware VirtIO-GPU 2D controlq scanout callback registered by the kernel.
pub type VirtioGpuScanoutHook = fn(width: u32, height: u32, pitch: u32, pixels: &[u8]) -> bool;
/// Optional hardware VirtIO-GPU 2D controlq scanout-disable callback (`SET_SCANOUT` resource_id=0).
pub type VirtioGpuDisableScanoutHook = fn() -> bool;

static VIRTIO_GPU_SCANOUT_HOOK: Mutex<Option<VirtioGpuScanoutHook>> = Mutex::new(None);
static VIRTIO_GPU_DISABLE_SCANOUT_HOOK: Mutex<Option<VirtioGpuDisableScanoutHook>> =
    Mutex::new(None);

/// Register the hardware VirtIO-GPU 2D controlq submission callback.
pub fn register_virtio_gpu_scanout_hook(hook: VirtioGpuScanoutHook) {
    *VIRTIO_GPU_SCANOUT_HOOK.lock() = Some(hook);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_kms_dumb_buffer_and_virtio_gpu_2d_protocol() {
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

        let attach_cmd = encode_gpu_resource_attach_backing(fb.resource_id, 0x1000_0000, 4096);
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
    }
}
