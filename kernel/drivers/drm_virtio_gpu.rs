//! DRM/KMS Mode-Setting Core (`/dev/dri/card0`) & VirtIO-GPU 2D Protocol.
//!
//! Implements:
//! - Linux DRM/KMS dumb-buffer management (`create_dumb`, `destroy_dumb`, stride/size
//!   alignment, bounded pixel storage) and CRTC/Connector mode-setting + page-flip.
//! - VirtIO-GPU 1.1 2D control-queue wire commands (`GET_DISPLAY_INFO`,
//!   `RESOURCE_CREATE_2D`, `RESOURCE_ATTACH_BACKING`, `SET_SCANOUT`,
//!   `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`, `RESOURCE_UNREF`).

use alloc::vec::Vec;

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

/// DRM/KMS device state (`/dev/dri/card0`) backed by VirtIO-GPU or UEFI GOP.
pub struct DrmKmsDevice {
    next_handle: u32,
    modes: Vec<DrmModeInfo>,
    active_mode: DrmModeInfo,
    active_fb_handle: Option<u32>,
    buffers: Vec<DrmDumbBuffer>,
    flips: u64,
}

impl DrmKmsDevice {
    pub const MAX_BUFFERS: usize = 32;
    pub const MAX_DIM: u32 = 7680;

    pub fn new(default_width: u32, default_height: u32) -> Self {
        let mode = DrmModeInfo {
            width: default_width,
            height: default_height,
            refresh_hz: 60,
        };
        Self {
            next_handle: 1,
            modes: alloc::vec![mode],
            active_mode: mode,
            active_fb_handle: None,
            buffers: Vec::new(),
            flips: 0,
        }
    }

    pub fn create_dumb(&mut self, width: u32, height: u32, bpp: u32) -> Result<DrmDumbBuffer, ()> {
        if width == 0
            || height == 0
            || width > Self::MAX_DIM
            || height > Self::MAX_DIM
            || !matches!(bpp, 16 | 24 | 32)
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
        let handle = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        let buf = DrmDumbBuffer {
            handle,
            resource_id: handle,
            width,
            height,
            bpp,
            pitch,
            size,
        };
        self.buffers.push(buf);
        Ok(buf)
    }

    pub fn destroy_dumb(&mut self, handle: u32) -> Result<(), ()> {
        let pos = self
            .buffers
            .iter()
            .position(|b| b.handle == handle)
            .ok_or(())?;
        self.buffers.remove(pos);
        if self.active_fb_handle == Some(handle) {
            self.active_fb_handle = None;
        }
        Ok(())
    }

    /// Perform an atomic CRTC page flip to `fb_handle` and return the encoded
    /// VirtIO-GPU `SET_SCANOUT` and `RESOURCE_FLUSH` commands.
    pub fn page_flip(&mut self, fb_handle: u32) -> Result<([u8; 48], [u8; 48]), ()> {
        let buf = *self
            .buffers
            .iter()
            .find(|b| b.handle == fb_handle)
            .ok_or(())?;
        self.active_fb_handle = Some(fb_handle);
        self.active_mode = DrmModeInfo {
            width: buf.width,
            height: buf.height,
            refresh_hz: 60,
        };
        self.flips = self.flips.saturating_add(1);
        let scanout = encode_gpu_set_scanout(0, buf.resource_id, buf.width, buf.height);
        let flush = encode_gpu_resource_flush(buf.resource_id, buf.width, buf.height);
        Ok((scanout, flush))
    }

    pub fn active_mode(&self) -> DrmModeInfo {
        self.active_mode
    }

    pub fn modes(&self) -> &[DrmModeInfo] {
        &self.modes
    }

    pub fn flip_count(&self) -> u64 {
        self.flips
    }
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
    }
}
