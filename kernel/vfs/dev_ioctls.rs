//! Linux Device `ioctl(2)` Dispatch for Graphics (`/dev/fb0`, `/dev/dri/card0`),
//! Audio (`/dev/dsp`, `/dev/snd/*`), VirtIO-vsock (`/dev/vsock`),
//! Device Mapper (`/dev/mapper/control`), RTC (`/dev/rtc0`), and Watchdog (`/dev/watchdog`).
//!
//! All userspace memory transfers use `kernel_core::usercopy::{copy_from_user_safe,
//! copy_to_user_safe}` and explicit little-endian byte serialization (satisfying
//! `lint-smap` and `lint-repr-c-copy`).

use kernel_core::syscall::{SyscallError, SyscallResult};
use kernel_core::usercopy::{copy_from_user_safe, copy_to_user_safe};

use crate::traits::FileHandle;

/// Check whether the current caller holds `CAP_SYS_ADMIN` in the root user
/// namespace (or `CapRights::ADMIN`). Fails closed when credentials cannot be
/// read in production builds; permits credential-less hosted `#[cfg(test)]` callers only.
pub(crate) fn caller_is_dev_admin() -> bool {
    #[cfg(test)]
    if kernel_core::current_pid().is_none() {
        return true;
    }
    kernel_core::process::current_has_root_cap_or_admin(kernel_core::process::CAP_SYS_ADMIN)
}

/// Require `CAP_SYS_ADMIN` in the initial user namespace (or `CapRights::ADMIN`)
/// for privileged device-control ioctls (`DM_*` mutations, `RTC_ALM_SET`,
/// `WDIOC_*`, `KDSETMODE`).
fn require_dev_admin() -> Result<(), SyscallError> {
    if caller_is_dev_admin() {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

/// Require `CAP_SYS_TIME` in the initial user namespace (or `CapRights::ADMIN`)
/// for `RTC_SET_TIME`, matching Linux `rtc(4)` and `clock_settime(2)`.
fn require_rtc_time_admin() -> Result<(), SyscallError> {
    #[cfg(test)]
    if kernel_core::current_pid().is_none() {
        return Ok(());
    }
    const CAP_SYS_TIME: u32 = 25;
    let has_root_cap_time = kernel_core::current_pid()
        .and_then(|pid| {
            kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                proc.user_ns.is_root()
                    && proc
                        .try_credentials_read()
                        .map(|c| c.has_cap(CAP_SYS_TIME))
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    if has_root_cap_time || kernel_core::current_has_cap_rights(kernel_core::CapRights::ADMIN) {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

// ============================================================================
// Linux fbdev (`/dev/fb0`) ioctl constants
// ============================================================================

pub const FBIOGET_VSCREENINFO: u32 = 0x4600;
pub const FBIOPUT_VSCREENINFO: u32 = 0x4601;
pub const FBIOGET_FSCREENINFO: u32 = 0x4602;
pub const FBIOGETCMAP: u32 = 0x4604;
pub const FBIOPUTCMAP: u32 = 0x4605;
pub const FBIOPAN_DISPLAY: u32 = 0x4606;
pub const FBIOBLANK: u32 = 0x4611;
pub const FBIO_WAITFORVSYNC: u32 = 0x4004_4620;

// Linux Virtual Terminal (`/dev/tty0`, `/dev/tty1`) ioctl constants
pub const KDSETMODE: u32 = 0x4B3A;
pub const KDGETMODE: u32 = 0x4B3B;
pub const KDGKBMODE: u32 = 0x4B44;
pub const KDSKBMODE: u32 = 0x4B45;
pub const VT_OPENQRY: u32 = 0x5600;
pub const VT_GETMODE: u32 = 0x5601;
pub const VT_SETMODE: u32 = 0x5602;
pub const VT_GETSTATE: u32 = 0x5603;
pub const VT_RELDISP: u32 = 0x5605;
pub const VT_ACTIVATE: u32 = 0x5606;
pub const VT_WAITACTIVE: u32 = 0x5607;
pub const KD_TEXT: i32 = 0;
pub const KD_GRAPHICS: i32 = 1;
pub const K_RAW: i32 = 0;
pub const K_XLATE: i32 = 1;
pub const K_MEDIUMRAW: i32 = 2;
pub const K_UNICODE: i32 = 3;
pub const K_OFF: i32 = 4;
pub const VT_AUTO: u8 = 0;
pub const VT_PROCESS: u8 = 1;

// ============================================================================
// Linux DRM/KMS (`/dev/dri/card0`) ioctl constants (x86-64)
// ============================================================================

pub const DRM_IOCTL_VERSION: u32 = 0xC040_6400;
pub const DRM_IOCTL_GET_UNIQUE: u32 = 0xC010_6401;
pub const DRM_IOCTL_GET_MAGIC: u32 = 0x8004_6402;
pub const DRM_IOCTL_GEM_CLOSE: u32 = 0x4008_6409;
pub const DRM_IOCTL_GET_CAP: u32 = 0xC010_640C;
pub const DRM_IOCTL_SET_CLIENT_CAP: u32 = 0x4010_640D;
pub const DRM_IOCTL_AUTH_MAGIC: u32 = 0x4004_6411;
pub const DRM_IOCTL_SET_MASTER: u32 = 0x0000_641E;
pub const DRM_IOCTL_DROP_MASTER: u32 = 0x0000_641F;
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u32 = 0xC00C_642D;
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: u32 = 0xC00C_642E;
pub const DRM_IOCTL_WAIT_VBLANK: u32 = 0xC018_643A;
pub const DRM_IOCTL_MODE_GETRESOURCES: u32 = 0xC040_64A0;
pub const DRM_IOCTL_MODE_GETCRTC: u32 = 0xC068_64A1;
pub const DRM_IOCTL_MODE_SETCRTC: u32 = 0xC068_64A2;
pub const DRM_IOCTL_MODE_GETENCODER: u32 = 0xC014_64A6;
pub const DRM_IOCTL_MODE_GETCONNECTOR: u32 = 0xC050_64A7;
pub const DRM_IOCTL_MODE_GETPROPERTY: u32 = 0xC040_64AA;
pub const DRM_IOCTL_MODE_SETPROPERTY: u32 = 0xC010_64AB;
pub const DRM_IOCTL_MODE_GETPROPBLOB: u32 = 0xC010_64AC;
pub const DRM_IOCTL_MODE_GETFB: u32 = 0xC01C_64AD;
pub const DRM_IOCTL_MODE_ADDFB: u32 = 0xC01C_64AE;
pub const DRM_IOCTL_MODE_RMFB: u32 = 0xC004_64AF;
pub const DRM_IOCTL_MODE_PAGE_FLIP: u32 = 0xC018_64B0;
pub const DRM_IOCTL_MODE_DIRTYFB: u32 = 0xC018_64B1;
pub const DRM_IOCTL_MODE_CREATE_DUMB: u32 = 0xC020_64B2;
pub const DRM_IOCTL_MODE_MAP_DUMB: u32 = 0xC010_64B3;
pub const DRM_IOCTL_MODE_DESTROY_DUMB: u32 = 0xC004_64B4;
pub const DRM_IOCTL_MODE_GETPLANERESOURCES: u32 = 0xC010_64B5;
pub const DRM_IOCTL_MODE_GETPLANE: u32 = 0xC020_64B6;
pub const DRM_IOCTL_MODE_ADDFB2: u32 = 0xC068_64B8;
pub const DRM_IOCTL_MODE_OBJ_GETPROPERTIES: u32 = 0xC020_64B9;
pub const DRM_IOCTL_MODE_OBJ_SETPROPERTY: u32 = 0xC018_64BA;
pub const DRM_IOCTL_MODE_ATOMIC: u32 = 0xC038_64BC;
pub const DRM_IOCTL_MODE_CREATEPROPBLOB: u32 = 0xC010_64BD;
pub const DRM_IOCTL_MODE_DESTROYPROPBLOB: u32 = 0xC004_64BE;
pub const DRM_IOCTL_MODE_GETFB2: u32 = 0xC068_64CE;
pub const DRM_IOCTL_MODE_CLOSEFB: u32 = 0xC008_64D0;
pub const DMA_BUF_IOCTL_SYNC: u32 = 0x4008_6200;

const DRM_PRIMARY_PLANE_ID: u32 = 31;
const DRM_PROP_PLANE_TYPE_ID: u32 = 100;
const DRM_PROP_DPMS_ID: u32 = 101;
const DRM_PROP_CONN_CRTC_ID: u32 = 102;
const DRM_PROP_CRTC_ACTIVE_ID: u32 = 110;
const DRM_PROP_CRTC_MODE_ID: u32 = 111;
const DRM_PROP_PLANE_FB_ID: u32 = 120;
const DRM_PROP_PLANE_CRTC_ID: u32 = 121;
const DRM_PROP_PLANE_SRC_X_ID: u32 = 122;
const DRM_PROP_PLANE_SRC_Y_ID: u32 = 123;
const DRM_PROP_PLANE_SRC_W_ID: u32 = 124;
const DRM_PROP_PLANE_SRC_H_ID: u32 = 125;
const DRM_PROP_PLANE_CRTC_X_ID: u32 = 126;
const DRM_PROP_PLANE_CRTC_Y_ID: u32 = 127;
const DRM_PROP_PLANE_CRTC_W_ID: u32 = 128;
const DRM_PROP_PLANE_CRTC_H_ID: u32 = 129;
const DRM_PROP_PLANE_IN_FORMATS_ID: u32 = 130;
const DRM_IN_FORMATS_BLOB_ID: u32 = 1000;
const DRM_MODE_OBJECT_CRTC: u32 = 0xCCCC_CCCC;
const DRM_MODE_OBJECT_CONNECTOR: u32 = 0xC0C0_C0C0;
const DRM_MODE_OBJECT_PLANE: u32 = 0xEEEE_EEEE;
const DRM_MODE_OBJECT_FB: u32 = 0xFBFB_FBFB;
const DRM_MODE_PROP_RANGE: u32 = 1 << 1;
const DRM_MODE_PROP_IMMUTABLE: u32 = 1 << 2;
const DRM_MODE_PROP_ENUM: u32 = 1 << 3;
const DRM_MODE_PROP_BLOB: u32 = 1 << 4;
const DRM_MODE_PROP_OBJECT: u32 = 1 << 6;
const DRM_MODE_PROP_SIGNED_RANGE: u32 = 1 << 7;
const DRM_MODE_PROP_ATOMIC: u32 = 0x8000_0000;
const DRM_MODE_PAGE_FLIP_EVENT: u32 = 0x1;
const DRM_MODE_ATOMIC_TEST_ONLY: u32 = 0x100;
const DRM_MODE_ATOMIC_NONBLOCK: u32 = 0x200;
const DRM_MODE_ATOMIC_ALLOW_MODESET: u32 = 0x400;
const DRM_CLOEXEC: u32 = 0x80000;
const DRM_RDWR: u32 = 0x2;
pub(crate) const DRM_EVENT_FLIP_COMPLETE: u32 = 0x2;

const DRM_MODE_FB_MODIFIERS: u32 = 1 << 1;
const DRM_VBLANK_NEXTONMISS: u32 = 0x1000_0000;
const DRM_VBLANK_RELATIVE: u32 = 0x0000_0001;
const DRM_VBLANK_TYPE_MASK: u32 = 0x0000_0003;
const DRM_DIRTYFB_MAX_CLIPS: u32 = 256;

/// Top-level dispatcher called from `loopdev::handle_vfs_device_ioctl`.
pub fn try_handle_dev_ioctl(handle: &FileHandle, cmd: u32, arg: u64) -> Option<SyscallResult> {
    let inode = handle.inode().as_ref();
    if crate::devfs::is_fb_dev_inode(inode) {
        return Some(dispatch_fb_ioctl_with_writable(
            cmd,
            arg,
            handle.flags().is_writable(),
        ));
    }
    if crate::devfs::is_tty0_dev_inode(inode) {
        return Some(dispatch_vt_ioctl(cmd, arg));
    }
    if crate::devfs::is_dmabuf_inode(inode) {
        return Some(dispatch_dmabuf_ioctl(handle, cmd, arg));
    }
    if let Some((owner_id, opener_tgid, was_master)) = crate::devfs::drm_card_client_info(inode) {
        let res = dispatch_drm_ioctl_inner(
            Some(inode),
            cmd,
            arg,
            owner_id,
            opener_tgid,
            was_master,
            handle.flags().is_writable(),
        );
        if cmd == DRM_IOCTL_SET_MASTER && res.is_ok() {
            crate::devfs::drm_card_mark_was_master(inode);
        }
        return Some(res);
    }
    if crate::devfs::is_drm_card_inode(inode) {
        return Some(Err(SyscallError::EBADF));
    }
    if crate::devfs::is_mouse_evdev_inode(inode) {
        if let Some(client_id) =
            <FileHandle as kernel_core::process::FileOps>::evdev_client_id(handle)
        {
            return Some(kernel_core::evdev::handle_evdev_ioctl(
                client_id, cmd as u64, arg,
            ));
        }
        // A handle without an evdev client can never own a grab.
        return Some(kernel_core::evdev::handle_mouse_evdev_ioctl(
            0, cmd as u64, arg,
        ));
    }
    if let Some(owner_id) = crate::devfs::audio_dsp_owner_id(inode) {
        return Some(dispatch_oss_dsp_ioctl(
            cmd,
            arg,
            owner_id,
            handle.flags().is_writable(),
        ));
    }
    if crate::devfs::is_audio_dsp_inode(inode) {
        return Some(Err(SyscallError::EBADF));
    }
    if crate::devfs::is_alsa_control_inode(inode) {
        return Some(dispatch_alsa_control_ioctl(cmd, arg));
    }
    if let Some(owner_id) = crate::devfs::alsa_pcm_owner_id(inode) {
        return Some(dispatch_alsa_pcm_ioctl(
            cmd,
            arg,
            owner_id,
            handle.flags().is_writable(),
        ));
    }
    if crate::devfs::is_alsa_pcm_inode(inode) {
        return Some(Err(SyscallError::EBADF));
    }
    if crate::devfs::is_vsock_dev_inode(inode) {
        return Some(dispatch_vsock_dev_ioctl(cmd, arg));
    }
    if crate::devfs::is_dm_control_inode(inode) {
        return Some(dispatch_dm_control_ioctl(cmd, arg));
    }
    if crate::devfs::is_rtc_dev_inode(inode) {
        return Some(dispatch_rtc_ioctl(cmd, arg));
    }
    if crate::devfs::is_watchdog_dev_inode(inode) {
        return Some(dispatch_watchdog_ioctl(cmd, arg));
    }
    None
}

// ============================================================================
// `/dev/fb0` fbdev ioctl implementation
// ============================================================================

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn active_fb_geometry() -> drivers::framebuffer::FramebufferSnapshot {
    drivers::framebuffer::fb_info_snapshot().unwrap_or(drivers::framebuffer::FramebufferSnapshot {
        width: 800,
        height: 600,
        stride_bytes: 800 * 4,
        bpp: 32,
        size: 800 * 600 * 4,
        phys_base: 0,
        pixel_format: drivers::framebuffer::PixelFormat::Bgr,
    })
}

fn encode_fb_var_screeninfo(fb: &drivers::framebuffer::FramebufferSnapshot) -> [u8; 160] {
    let mut out = [0u8; 160];
    // xres, yres, xres_virtual, yres_virtual
    put_u32(&mut out, 0, fb.width);
    put_u32(&mut out, 4, fb.height);
    put_u32(&mut out, 8, fb.stride_bytes / 4);
    put_u32(&mut out, 12, fb.height);
    // bits_per_pixel at offset 24
    put_u32(&mut out, 24, fb.bpp);
    // red (offset 32), green (44), blue (56), transp (68): each { offset, length, msb_right }
    let (r_off, g_off, b_off) = match fb.pixel_format {
        drivers::framebuffer::PixelFormat::Rgb => (0u32, 8u32, 16u32),
        _ => (16u32, 8u32, 0u32),
    };
    put_u32(&mut out, 32, r_off);
    put_u32(&mut out, 36, 8);
    put_u32(&mut out, 44, g_off);
    put_u32(&mut out, 48, 8);
    put_u32(&mut out, 56, b_off);
    put_u32(&mut out, 60, 8);
    put_u32(&mut out, 68, 24);
    put_u32(&mut out, 72, 8);
    out
}

fn encode_fb_fix_screeninfo(
    fb: &drivers::framebuffer::FramebufferSnapshot,
    expose_phys_base: bool,
) -> [u8; 80] {
    let mut out = [0u8; 80];
    // id[16] = "nilix-gopfb"
    let id = b"nilix-gopfb";
    out[0..id.len()].copy_from_slice(id);
    // smem_start (u64 at offset 16 on x86_64): Linux redacts physical address
    // to 0 for non-CAP_SYS_ADMIN callers to prevent KASLR/phys-layout leaks.
    put_u64(
        &mut out,
        16,
        if expose_phys_base { fb.phys_base } else { 0 },
    );
    // smem_len (u32 at offset 24)
    put_u32(&mut out, 24, fb.size.min(u32::MAX as usize) as u32);
    // type = FB_TYPE_PACKED_PIXELS (0) at offset 28
    // visual = FB_VISUAL_TRUECOLOR (2) at offset 36
    put_u32(&mut out, 36, 2);
    // line_length (u32 at offset 48)
    put_u32(&mut out, 48, fb.stride_bytes);
    out
}

pub fn dispatch_fb_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    dispatch_fb_ioctl_with_writable(cmd, arg, true)
}

pub fn dispatch_fb_ioctl_with_writable(cmd: u32, arg: u64, is_writable: bool) -> SyscallResult {
    match cmd {
        FBIOGET_VSCREENINFO => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let fb = active_fb_geometry();
            let raw = encode_fb_var_screeninfo(&fb);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        FBIOPUT_VSCREENINFO => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut req = [0u8; 160];
            copy_from_user_safe(&mut req, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            // Return active GOP geometry back to caller (mode is fixed to firmware GOP).
            let fb = active_fb_geometry();
            let raw = encode_fb_var_screeninfo(&fb);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        FBIOGET_FSCREENINFO => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let fb = active_fb_geometry();
            let raw = encode_fb_fix_screeninfo(&fb, caller_is_dev_admin());
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        FBIOGETCMAP => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            // struct fb_cmap (40 bytes on x86_64):
            //   0: start(u32), 4: len(u32), 8: red(*u16), 16: green(*u16),
            //  24: blue(*u16), 32: transp(*u16)
            let mut raw = [0u8; 40];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let start = get_u32(&raw, 0) as usize;
            let len = get_u32(&raw, 4) as usize;
            let red_ptr = get_u64(&raw, 8);
            let green_ptr = get_u64(&raw, 16);
            let blue_ptr = get_u64(&raw, 24);
            let transp_ptr = get_u64(&raw, 32);
            let end = start.checked_add(len).ok_or(SyscallError::EINVAL)?;
            if end > FB_CMAP_ENTRIES {
                return Err(SyscallError::EINVAL);
            }
            if len == 0 {
                return Ok(0);
            }
            let (mut red_b, mut green_b, mut blue_b, mut transp_b) =
                ([0u8; 512], [0u8; 512], [0u8; 512], [0u8; 512]);
            {
                let cmap = FB_CMAP_STATE.lock();
                for i in 0..len {
                    let off = i * 2;
                    red_b[off..off + 2].copy_from_slice(&cmap.red[start + i].to_le_bytes());
                    green_b[off..off + 2].copy_from_slice(&cmap.green[start + i].to_le_bytes());
                    blue_b[off..off + 2].copy_from_slice(&cmap.blue[start + i].to_le_bytes());
                    transp_b[off..off + 2].copy_from_slice(&cmap.transp[start + i].to_le_bytes());
                }
            }
            let byte_len = len * 2;
            if red_ptr != 0 {
                copy_to_user_safe(red_ptr as *mut u8, &red_b[..byte_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            if green_ptr != 0 {
                copy_to_user_safe(green_ptr as *mut u8, &green_b[..byte_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            if blue_ptr != 0 {
                copy_to_user_safe(blue_ptr as *mut u8, &blue_b[..byte_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            if transp_ptr != 0 {
                copy_to_user_safe(transp_ptr as *mut u8, &transp_b[..byte_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(0)
        }
        FBIOPUTCMAP => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 40];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let start = get_u32(&raw, 0) as usize;
            let len = get_u32(&raw, 4) as usize;
            let red_ptr = get_u64(&raw, 8);
            let green_ptr = get_u64(&raw, 16);
            let blue_ptr = get_u64(&raw, 24);
            let transp_ptr = get_u64(&raw, 32);
            let end = start.checked_add(len).ok_or(SyscallError::EINVAL)?;
            if end > FB_CMAP_ENTRIES {
                return Err(SyscallError::EINVAL);
            }
            if len == 0 {
                return Ok(0);
            }
            if red_ptr == 0 || green_ptr == 0 || blue_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            let byte_len = len * 2;
            let (mut red_b, mut green_b, mut blue_b, mut transp_b) =
                ([0u8; 512], [0u8; 512], [0u8; 512], [0u8; 512]);
            copy_from_user_safe(&mut red_b[..byte_len], red_ptr as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            copy_from_user_safe(&mut green_b[..byte_len], green_ptr as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            copy_from_user_safe(&mut blue_b[..byte_len], blue_ptr as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            if transp_ptr != 0 {
                copy_from_user_safe(&mut transp_b[..byte_len], transp_ptr as *const u8)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            let mut cmap = FB_CMAP_STATE.lock();
            for i in 0..len {
                let off = i * 2;
                cmap.red[start + i] = u16::from_le_bytes([red_b[off], red_b[off + 1]]);
                cmap.green[start + i] = u16::from_le_bytes([green_b[off], green_b[off + 1]]);
                cmap.blue[start + i] = u16::from_le_bytes([blue_b[off], blue_b[off + 1]]);
                if transp_ptr != 0 {
                    cmap.transp[start + i] = u16::from_le_bytes([transp_b[off], transp_b[off + 1]]);
                }
            }
            Ok(0)
        }
        FBIOPAN_DISPLAY => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            drivers::framebuffer::flush_now();
            Ok(0)
        }
        FBIOBLANK => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            Ok(0)
        }
        FBIO_WAITFORVSYNC => Ok(0),
        _ => Err(SyscallError::ENOTTY),
    }
}

const FB_CMAP_ENTRIES: usize = 256;

struct FbCmapState {
    red: [u16; FB_CMAP_ENTRIES],
    green: [u16; FB_CMAP_ENTRIES],
    blue: [u16; FB_CMAP_ENTRIES],
    transp: [u16; FB_CMAP_ENTRIES],
}

impl FbCmapState {
    const fn identity() -> Self {
        let mut red = [0u16; FB_CMAP_ENTRIES];
        let mut green = [0u16; FB_CMAP_ENTRIES];
        let mut blue = [0u16; FB_CMAP_ENTRIES];
        let mut i = 0usize;
        while i < FB_CMAP_ENTRIES {
            let v = (i as u16) * 0x0101;
            red[i] = v;
            green[i] = v;
            blue[i] = v;
            i += 1;
        }
        Self {
            red,
            green,
            blue,
            transp: [0u16; FB_CMAP_ENTRIES],
        }
    }
}

static FB_CMAP_STATE: spin::Mutex<FbCmapState> = spin::Mutex::new(FbCmapState::identity());
static VT_MODE_STATE: spin::Mutex<[u8; 8]> = spin::Mutex::new([VT_AUTO, 0, 0, 0, 0, 0, 0, 0]);

pub fn dispatch_vt_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    match cmd {
        KDGETMODE => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mode: i32 = if drivers::framebuffer::is_graphics_mode() {
                KD_GRAPHICS
            } else {
                KD_TEXT
            };
            copy_to_user_safe(arg as *mut u8, &mode.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        KDSETMODE => {
            require_dev_admin()?;
            let mode = arg as i32;
            match mode {
                KD_TEXT => {
                    drivers::framebuffer::set_graphics_mode(false);
                    Ok(0)
                }
                KD_GRAPHICS => {
                    drivers::framebuffer::set_graphics_mode(true);
                    Ok(0)
                }
                _ => Err(SyscallError::EINVAL),
            }
        }
        KDGKBMODE => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mode: i32 = drivers::keyboard::console_kb_mode();
            copy_to_user_safe(arg as *mut u8, &mode.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        KDSKBMODE => {
            require_dev_admin()?;
            let mode = arg as i32;
            match mode {
                K_XLATE | K_UNICODE | K_OFF => {
                    drivers::keyboard::set_console_kb_mode(mode);
                    Ok(0)
                }
                K_RAW | K_MEDIUMRAW => Err(SyscallError::EOPNOTSUPP),
                _ => Err(SyscallError::EINVAL),
            }
        }
        VT_OPENQRY => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let vt_num: i32 = 1;
            copy_to_user_safe(arg as *mut u8, &vt_num.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        VT_GETMODE => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let raw = *VT_MODE_STATE.lock();
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        VT_SETMODE => {
            require_dev_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 8];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            if raw[0] != VT_AUTO && raw[0] != VT_PROCESS {
                return Err(SyscallError::EINVAL);
            }
            *VT_MODE_STATE.lock() = raw;
            Ok(0)
        }
        VT_RELDISP => {
            require_dev_admin()?;
            match arg {
                0..=2 => Ok(0),
                _ => Err(SyscallError::EINVAL),
            }
        }
        VT_ACTIVATE | VT_WAITACTIVE => {
            if cmd != VT_WAITACTIVE {
                require_dev_admin()?;
            }
            Ok(0)
        }
        VT_GETSTATE => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            // struct vt_stat { u16 v_active, v_signal, v_state }
            let mut raw = [0u8; 6];
            raw[0..2].copy_from_slice(&1u16.to_le_bytes());
            raw[2..4].copy_from_slice(&0u16.to_le_bytes());
            raw[4..6].copy_from_slice(&2u16.to_le_bytes());
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

// ============================================================================
// `/dev/dri/card0` DRM/KMS ioctl implementation
// ============================================================================

fn copy_drm_string_out(ptr: u64, max_len: u64, value: &str) -> Result<u64, SyscallError> {
    let bytes = value.as_bytes();
    if ptr != 0 && max_len > 0 {
        let n = bytes.len().min(max_len as usize);
        copy_to_user_safe(ptr as *mut u8, &bytes[..n]).map_err(|_| SyscallError::EFAULT)?;
    }
    Ok(bytes.len() as u64)
}

/// Encode Linux x86-64 `struct drm_mode_modeinfo` (68 bytes):
///  0: clock (u32), 4: hdisplay (u16), 6: hsync_start (u16), 8: hsync_end (u16),
/// 10: htotal (u16), 12: hskew (u16), 14: vdisplay (u16), 16: vsync_start (u16),
/// 18: vsync_end (u16), 20: vtotal (u16), 22: vscan (u16), 24: vrefresh (u32),
/// 28: flags (u32), 32: type (u32), 36..68: name ([u8; 32]).
fn encode_drm_modeinfo(mode: drivers::drm_virtio_gpu::DrmModeInfo) -> [u8; 68] {
    let mut m = [0u8; 68];
    let w = mode.width as u16;
    let h = mode.height as u16;
    let htotal = (mode.width as u64).saturating_add(160);
    let vtotal = (mode.height as u64).saturating_add(24);
    let clock_khz = htotal
        .saturating_mul(vtotal)
        .saturating_mul(mode.refresh_hz.max(60) as u64)
        / 1000;
    put_u32(&mut m, 0, clock_khz.max(25_175) as u32);
    m[4..6].copy_from_slice(&w.to_le_bytes());
    m[6..8].copy_from_slice(&w.saturating_add(16).to_le_bytes());
    m[8..10].copy_from_slice(&w.saturating_add(80).to_le_bytes());
    m[10..12].copy_from_slice(&w.saturating_add(160).to_le_bytes());
    // hskew = 0 at 12..14
    m[14..16].copy_from_slice(&h.to_le_bytes());
    m[16..18].copy_from_slice(&h.saturating_add(3).to_le_bytes());
    m[18..20].copy_from_slice(&h.saturating_add(8).to_le_bytes());
    m[20..22].copy_from_slice(&h.saturating_add(24).to_le_bytes());
    // vscan = 0 at 22..24
    put_u32(&mut m, 24, mode.refresh_hz);
    put_u32(&mut m, 28, 0); // flags
    put_u32(&mut m, 32, 0x48); // DRM_MODE_TYPE_PREFERRED (0x08) | DRM_MODE_TYPE_DRIVER (0x40)
    let mut name_buf = [0u8; 32];
    let name_str = alloc::format!("{}x{}", mode.width, mode.height);
    let n = name_str.len().min(31);
    name_buf[..n].copy_from_slice(&name_str.as_bytes()[..n]);
    m[36..68].copy_from_slice(&name_buf);
    m
}

fn drm_prime_handle_to_fd(
    vfs: &crate::manager::Vfs,
    owner_id: u64,
    handle: u32,
    flags: u32,
) -> Result<kernel_core::FileDescriptor, SyscallError> {
    if (flags & !(DRM_CLOEXEC | DRM_RDWR)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let prime = drivers::drm_virtio_gpu::with_drm_device(|drm| {
        drm.export_prime_backing_owned(owner_id, handle)
    })
    .ok_or(SyscallError::ENOENT)?;
    crate::devfs::create_dmabuf_file_descriptor(vfs, prime, flags & DRM_RDWR != 0).map_err(|err| {
        match err {
            crate::types::FsError::PermDenied => SyscallError::EACCES,
            _ => SyscallError::ENOMEM,
        }
    })
}

fn drm_prime_fd_to_handle(owner_id: u64, fh: &FileHandle) -> Result<u32, SyscallError> {
    if !fh.flags().is_readable() {
        return Err(SyscallError::EBADF);
    }
    let prime = crate::devfs::extract_dmabuf_prime(fh).ok_or(SyscallError::EINVAL)?;
    drivers::drm_virtio_gpu::with_drm_device(|drm| drm.import_prime_backing_owned(owner_id, &prime))
        .map_err(|_| SyscallError::ENOMEM)
}

pub fn dispatch_drm_ioctl(
    cmd: u32,
    arg: u64,
    owner_id: u64,
    opener_tgid: u64,
    was_master: bool,
    writable: bool,
) -> SyscallResult {
    dispatch_drm_ioctl_inner(None, cmd, arg, owner_id, opener_tgid, was_master, writable)
}

fn dispatch_drm_ioctl_inner(
    client_inode: Option<&dyn crate::traits::Inode>,
    cmd: u32,
    arg: u64,
    owner_id: u64,
    opener_tgid: u64,
    was_master: bool,
    writable: bool,
) -> SyscallResult {
    // Handle no-argument master arbitration ioctls BEFORE the `arg == 0` check.
    let is_render_node = client_inode.is_some_and(crate::devfs::drm_card_is_render_node);
    let caller_tgid = kernel_core::process::current_tgid().unwrap_or(0) as u64;
    // Render clients may query capabilities and exchange existing PRIME
    // objects. New modesetting commands default to card-only.
    if is_render_node
        && !matches!(
            cmd,
            DRM_IOCTL_VERSION
                | DRM_IOCTL_GET_CAP
                | DRM_IOCTL_GEM_CLOSE
                | DRM_IOCTL_PRIME_HANDLE_TO_FD
                | DRM_IOCTL_PRIME_FD_TO_HANDLE
        )
    {
        return Err(SyscallError::EACCES);
    }
    match cmd {
        DRM_IOCTL_SET_MASTER => {
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let permitted = caller_is_dev_admin() || (was_master && caller_tgid == opener_tgid);
            return drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.set_master_authorized(owner_id, permitted)
            })
            .map_err(|e| match e {
                drivers::drm_virtio_gpu::DrmMasterError::Busy => SyscallError::EBUSY,
                drivers::drm_virtio_gpu::DrmMasterError::PermDenied => SyscallError::EPERM,
            })
            .map(|()| 0);
        }
        DRM_IOCTL_DROP_MASTER => {
            if !writable {
                return Err(SyscallError::EACCES);
            }
            // Linux drm_dropmaster_ioctl(): require CAP_SYS_ADMIN or an open client fd
            // whose opener TGID matches the caller and that held master, preventing a
            // child inheriting the writable master fd from revoking the compositor's master.
            let permitted = caller_is_dev_admin() || (was_master && caller_tgid == opener_tgid);
            if !permitted {
                return Err(SyscallError::EPERM);
            }
            return crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                drivers::drm_virtio_gpu::with_drm_device(|drm| drm.drop_master(owner_id))
                    .map_err(|_| SyscallError::EINVAL)
                    .map(|()| 0)
            });
        }
        _ => {}
    }
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    match cmd {
        DRM_IOCTL_VERSION => {
            // struct drm_version (64 bytes on x86_64)
            let mut raw = [0u8; 64];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            put_u32(&mut raw, 0, 1); // version_major
            put_u32(&mut raw, 4, 0); // version_minor
            put_u32(&mut raw, 8, 0); // version_patchlevel
            let drv_name = if drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.virtio_gpu_pci_bdf().is_some()
            }) {
                "virtio_gpu"
            } else {
                "simpledrm"
            };
            let name_len = copy_drm_string_out(get_u64(&raw, 24), get_u64(&raw, 16), drv_name)?;
            let date_len = copy_drm_string_out(get_u64(&raw, 40), get_u64(&raw, 32), "20261207")?;
            let desc_len = copy_drm_string_out(
                get_u64(&raw, 56),
                get_u64(&raw, 48),
                "Nilix VirtIO-GPU/GOP DRM/KMS",
            )?;
            put_u64(&mut raw, 16, name_len);
            put_u64(&mut raw, 32, date_len);
            put_u64(&mut raw, 48, desc_len);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_GET_UNIQUE => {
            // struct drm_unique { u64 unique_len; u64 unique_ptr; } (16 bytes)
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req_len = get_u64(&raw, 0);
            let ptr = get_u64(&raw, 8);
            let unique_len = copy_drm_string_out(ptr, req_len, "platform:simple-framebuffer.0")?;
            put_u64(&mut raw, 0, unique_len);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_GET_MAGIC => {
            // struct drm_auth { u32 magic; } (4 bytes)
            let magic = (owner_id as u32).max(1);
            copy_to_user_safe(arg as *mut u8, &magic.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_AUTH_MAGIC => {
            // struct drm_auth { u32 magic; } (4 bytes)
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let is_master = drivers::drm_virtio_gpu::with_drm_device(|drm| drm.is_master(owner_id));
            if !is_master {
                return Err(SyscallError::EACCES);
            }
            Ok(0)
        }
        DRM_IOCTL_GEM_CLOSE => {
            // struct drm_gem_close { u32 handle; u32 pad; } (8 bytes)
            let mut raw = [0u8; 8];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let handle = get_u32(&raw, 0);
            if let Some((off, size)) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.dumb_mmap_range_by_handle_owned(owner_id, handle)
            }) {
                crate::devfs::flush_drm_dumb_pages(owner_id, off, size);
            }
            let evict_range = drivers::drm_virtio_gpu::destroy_dumb_owned_global(owner_id, handle)
                .map_err(|_| SyscallError::EINVAL)?;
            if let Some((off, size)) = evict_range {
                crate::devfs::invalidate_drm_dumb_pages(off, size);
            }
            Ok(0)
        }
        DRM_IOCTL_PRIME_HANDLE_TO_FD => {
            // struct drm_prime_handle { u32 handle; u32 flags; i32 fd; } (12 bytes)
            let mut raw = [0u8; 12];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let handle = get_u32(&raw, 0);
            let flags = get_u32(&raw, 4);
            let cloexec = (flags & DRM_CLOEXEC) != 0;
            let mut desc = Some(drm_prime_handle_to_fd(
                &crate::manager::VFS,
                owner_id,
                handle,
                flags,
            )?);
            let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
            let new_fd = kernel_core::process::with_process_ref(pid, |p| {
                let mut proc = p.lock();
                proc.reserve_fd_with_cloexec(cloexec)
                    .ok_or(SyscallError::EMFILE)
            })
            .ok_or(SyscallError::ESRCH)??;
            put_u32(&mut raw, 8, new_fd as u32);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                let _ = kernel_core::process::with_process_ref(pid, |p| {
                    let mut proc = p.lock();
                    let _ = proc.cancel_fd_reservation(new_fd);
                });
                drop(desc);
                return Err(SyscallError::EFAULT);
            }
            let installed = kernel_core::process::with_process_ref(pid, |p| {
                let mut proc = p.lock();
                let d = desc.take().expect("dmabuf descriptor present");
                if let Err(returned) = proc.install_reserved_fd(new_fd, d) {
                    desc = Some(returned);
                    false
                } else {
                    true
                }
            })
            .unwrap_or(false);
            if !installed {
                drop(desc);
                return Err(SyscallError::ESRCH);
            }
            Ok(0)
        }
        DRM_IOCTL_PRIME_FD_TO_HANDLE => {
            // struct drm_prime_handle { u32 handle; u32 flags; i32 fd; } (12 bytes)
            let mut raw = [0u8; 12];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fd = get_u32(&raw, 8) as i32;
            if fd < 0 {
                return Err(SyscallError::EBADF);
            }
            let pid = kernel_core::current_pid().ok_or(SyscallError::ESRCH)?;
            let fh = kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
                desc.as_any()
                    .downcast_ref::<FileHandle>()
                    .cloned()
                    .ok_or(SyscallError::EINVAL)
            })
            .ok_or(SyscallError::ESRCH)??;
            let handle = drm_prime_fd_to_handle(owner_id, &fh)?;
            put_u32(&mut raw, 0, handle);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                if let Ok(Some((off, size))) =
                    drivers::drm_virtio_gpu::destroy_dumb_owned_global(owner_id, handle)
                {
                    crate::devfs::invalidate_drm_dumb_pages(off, size);
                }
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        DRM_IOCTL_GET_CAP => {
            // struct drm_get_cap { u64 capability; u64 value; }
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let cap = get_u64(&raw, 0);
            let value = match cap {
                0x1 => 1,  // DRM_CAP_DUMB_BUFFER
                0x3 => 24, // DRM_CAP_DUMB_PREFERRED_DEPTH
                0x4 => 0,  // DRM_CAP_DUMB_PREFER_SHADOW
                0x5 => 3,  // DRM_CAP_PRIME (IMPORT | EXPORT)
                0x6 => 1,  // DRM_CAP_TIMESTAMP_MONOTONIC
                0x7 => 0,  // DRM_CAP_ASYNC_PAGE_FLIP
                0x8 => 64, // DRM_CAP_CURSOR_WIDTH
                0x9 => 64, // DRM_CAP_CURSOR_HEIGHT
                0x10 => 1, // DRM_CAP_ADDFB2_MODIFIERS (DRM_FORMAT_MOD_LINEAR)
                0x12 => 1, // DRM_CAP_CRTC_IN_VBLANK_EVENT
                _ => 0,
            };
            put_u64(&mut raw, 8, value);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_SET_CLIENT_CAP => {
            // struct drm_set_client_cap { u64 capability; u64 value; }
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let cap = get_u64(&raw, 0);
            let value = get_u64(&raw, 8);
            match cap {
                2 => {
                    // UNIVERSAL_PLANES (2)
                    if value <= 1 {
                        if let Some(inode) = client_inode {
                            crate::devfs::drm_card_set_universal_planes(inode, value != 0);
                        }
                        Ok(0)
                    } else {
                        Err(SyscallError::EINVAL)
                    }
                }
                3 => {
                    // ATOMIC (3) — enables atomic properties & implicitly UNIVERSAL_PLANES
                    if value <= 1 {
                        if let Some(inode) = client_inode {
                            crate::devfs::drm_card_set_atomic(inode, value != 0);
                        }
                        Ok(0)
                    } else {
                        Err(SyscallError::EINVAL)
                    }
                }
                4 => {
                    // ASPECT_RATIO (4)
                    if value <= 1 {
                        Ok(0)
                    } else {
                        Err(SyscallError::EINVAL)
                    }
                }
                1 | 5 => {
                    // STEREO_3D (1), WRITEBACK_CONNECTORS (5)
                    if value == 0 {
                        Ok(0)
                    } else {
                        Err(SyscallError::EOPNOTSUPP)
                    }
                }
                _ => Err(SyscallError::EINVAL),
            }
        }
        DRM_IOCTL_WAIT_VBLANK => {
            // union drm_wait_vblank (24 bytes):
            //   request: type(u32@0), sequence(u32@4), signal(u64@8)
            //   reply:   type(u32@0), sequence(u32@4), tval_sec(i64@8), tval_usec(i64@16)
            let mut raw = [0u8; 24];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req_type = get_u32(&raw, 0);
            let req_seq = get_u32(&raw, 4);
            // Single-CRTC synchronous implementation: accept only ABSOLUTE (0),
            // DRM_VBLANK_RELATIVE, and optional DRM_VBLANK_NEXTONMISS.
            if (req_type & !(DRM_VBLANK_RELATIVE | DRM_VBLANK_NEXTONMISS)) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let base_type = req_type & DRM_VBLANK_TYPE_MASK;
            let now_ns = kernel_core::time::monotonic_ns();
            let (current_seq, _) = crate::devfs::drm_vblank_seq_and_ts(now_ns);
            let mut target_seq = if base_type == DRM_VBLANK_RELATIVE {
                current_seq
                    .checked_add(req_seq)
                    .ok_or(SyscallError::EINVAL)?
            } else {
                req_seq
            };
            if req_type & DRM_VBLANK_NEXTONMISS != 0 && target_seq <= current_seq {
                target_seq = current_seq.saturating_add(1);
            }
            let mut reply_now_ns = now_ns;
            if target_seq > current_seq {
                const MAX_VBLANK_WAIT_NS: u64 = 3_000_000_000;
                let deadline_ns = now_ns.saturating_add(MAX_VBLANK_WAIT_NS);
                let target_ns = crate::devfs::drm_vblank_ts_for_seq(target_seq);
                let wk = kernel_core::wait_key::WaitKey::DrmClient(owner_id);
                loop {
                    let cur_ns = kernel_core::time::monotonic_ns();
                    if cur_ns >= target_ns {
                        reply_now_ns = cur_ns;
                        break;
                    }
                    if cur_ns >= deadline_ns {
                        return Err(SyscallError::EBUSY);
                    }
                    if kernel_core::current_pid()
                        .is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
                    {
                        return Err(SyscallError::EINTR);
                    }
                    let rem_ns = target_ns.min(deadline_ns).saturating_sub(cur_ns);
                    if let Some(wait_guard) =
                        kernel_core::wait_key::PollWaitGuard::try_acquire(&[wk])
                    {
                        wait_guard.prepare_scan();
                        let _ = wait_guard.wait_with_timeout(Some(rem_ns));
                    } else {
                        kernel_core::scheduler_hook::force_reschedule();
                    }
                    if kernel_core::current_pid()
                        .is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
                    {
                        return Err(SyscallError::EINTR);
                    }
                }
            }
            let (cur_reply_seq, _) = crate::devfs::drm_vblank_seq_and_ts(reply_now_ns);
            let reply_seq = cur_reply_seq.max(target_seq.max(1));
            let reply_ts_ns = crate::devfs::drm_vblank_ts_for_seq(reply_seq);
            let tval_sec = reply_ts_ns / 1_000_000_000;
            let tval_usec = (reply_ts_ns % 1_000_000_000) / 1_000;
            put_u32(&mut raw, 0, base_type);
            put_u32(&mut raw, 4, reply_seq);
            put_u64(&mut raw, 8, tval_sec);
            put_u64(&mut raw, 16, tval_usec);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETRESOURCES => {
            // struct drm_mode_card_res (64 bytes)
            let mut raw = [0u8; 64];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_ptr = get_u64(&raw, 0);
            let crtc_ptr = get_u64(&raw, 8);
            let conn_ptr = get_u64(&raw, 16);
            let enc_ptr = get_u64(&raw, 24);
            let cap_fbs = get_u32(&raw, 32) as usize;
            let count_crtcs = get_u32(&raw, 36);
            let count_conns = get_u32(&raw, 40);
            let count_encs = get_u32(&raw, 44);
            let mut fb_ids = [0u32; drivers::drm_virtio_gpu::DrmKmsDevice::MAX_FRAMEBUFFERS];
            let _ = drivers::drm_virtio_gpu::retry_pending_hw_disable_global();
            let total_fbs = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.list_fbs_for_owner(owner_id, &mut fb_ids)
            });
            if fb_ptr != 0 && cap_fbs > 0 && total_fbs > 0 {
                let to_copy = total_fbs.min(cap_fbs).min(fb_ids.len());
                for (i, &fb_id) in fb_ids[..to_copy].iter().enumerate() {
                    let dst = fb_ptr
                        .checked_add((i as u64).saturating_mul(4))
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &fb_id.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            if crtc_ptr != 0 && count_crtcs >= 1 {
                let id = drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID.to_le_bytes();
                copy_to_user_safe(crtc_ptr as *mut u8, &id).map_err(|_| SyscallError::EFAULT)?;
            }
            if conn_ptr != 0 && count_conns >= 1 {
                let id = drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID.to_le_bytes();
                copy_to_user_safe(conn_ptr as *mut u8, &id).map_err(|_| SyscallError::EFAULT)?;
            }
            if enc_ptr != 0 && count_encs >= 1 {
                let id = drivers::drm_virtio_gpu::DrmKmsDevice::ENCODER_ID.to_le_bytes();
                copy_to_user_safe(enc_ptr as *mut u8, &id).map_err(|_| SyscallError::EFAULT)?;
            }
            put_u32(&mut raw, 32, total_fbs as u32); // count_fbs
            put_u32(&mut raw, 36, 1); // count_crtcs
            put_u32(&mut raw, 40, 1); // count_connectors
            put_u32(&mut raw, 44, 1); // count_encoders
            put_u32(&mut raw, 48, 320); // min_width
            put_u32(&mut raw, 52, drivers::drm_virtio_gpu::DrmKmsDevice::MAX_DIM);
            put_u32(&mut raw, 56, 200); // min_height
            put_u32(&mut raw, 60, drivers::drm_virtio_gpu::DrmKmsDevice::MAX_DIM);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETENCODER => {
            // struct drm_mode_get_encoder (20 bytes):
            //   0: encoder_id (u32), 4: encoder_type (u32), 8: crtc_id (u32),
            //  12: possible_crtcs (u32), 16: possible_clones (u32)
            let mut raw = [0u8; 20];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req_id = get_u32(&raw, 0);
            if req_id != drivers::drm_virtio_gpu::DrmKmsDevice::ENCODER_ID {
                return Err(SyscallError::ENOENT);
            }
            put_u32(
                &mut raw,
                0,
                drivers::drm_virtio_gpu::DrmKmsDevice::ENCODER_ID,
            );
            put_u32(&mut raw, 4, 5); // DRM_MODE_ENCODER_VIRTUAL
            put_u32(&mut raw, 8, drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID);
            put_u32(&mut raw, 12, 1); // bit 0 -> CRTC_ID
            put_u32(&mut raw, 16, 0); // possible_clones
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETCRTC => {
            crate::devfs::drain_pending_drm_flip();
            let mut raw = [0u8; 104];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let (mode, fb_id, (x, y), enabled) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                (
                    drm.active_mode(),
                    drm.active_fb_id_for_owner(owner_id),
                    drm.active_viewport_origin(),
                    drm.is_crtc_enabled(),
                )
            });
            put_u32(&mut raw, 12, drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID);
            put_u32(&mut raw, 16, if enabled { fb_id } else { 0 });
            put_u32(&mut raw, 20, if enabled { x } else { 0 });
            put_u32(&mut raw, 24, if enabled { y } else { 0 });
            put_u32(&mut raw, 32, u32::from(enabled)); // mode_valid
                                                       // struct drm_mode_modeinfo (68 bytes) embedded at offset 36..104
            if enabled {
                let modeinfo = encode_drm_modeinfo(mode);
                raw[36..104].copy_from_slice(&modeinfo);
            } else {
                raw[36..104].fill(0);
            }
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_SETCRTC => {
            // Modesetting requires a writable card descriptor AND active DRM master authority
            // (rechecked atomically under the DRM device lock during the actual scanout commit).
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let mut raw = [0u8; 104];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let crtc_id = get_u32(&raw, 12);
            if crtc_id != drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID {
                return Err(SyscallError::ENOENT);
            }
            let fb_id = get_u32(&raw, 16);
            let x = get_u32(&raw, 20);
            let y = get_u32(&raw, 24);
            let mode_valid = get_u32(&raw, 32);
            crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                if fb_id != 0 {
                    let requested_mode = if mode_valid != 0 {
                        // struct drm_mode_modeinfo at offset 36: hdisplay (+4 = 40), vdisplay (+14 = 50), vrefresh (+24 = 60).
                        let hdisplay = u16::from_le_bytes([raw[40], raw[41]]) as u32;
                        let vdisplay = u16::from_le_bytes([raw[50], raw[51]]) as u32;
                        let vrefresh = get_u32(&raw, 60);
                        Some((hdisplay, vdisplay, vrefresh))
                    } else {
                        None
                    };
                    let (off, size) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                        drm.fb_mmap_range_owned(owner_id, fb_id)
                    })
                    .ok_or(SyscallError::ENOENT)?;
                    crate::devfs::flush_drm_dumb_pages(owner_id, off, size);
                    drivers::drm_virtio_gpu::set_crtc_master_owned_global(
                        owner_id,
                        fb_id,
                        x,
                        y,
                        requested_mode,
                    )
                    .map_err(|e| match e {
                        drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                            SyscallError::EACCES
                        }
                        drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                        drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                        drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                            SyscallError::EOPNOTSUPP
                        }
                    })?;
                } else if mode_valid != 0 {
                    return Err(SyscallError::EINVAL);
                } else {
                    drivers::drm_virtio_gpu::disable_crtc_master_owned_global(owner_id, None)
                        .map_err(|e| match e {
                            drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                                SyscallError::EACCES
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::NotFound => {
                                SyscallError::ENOENT
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::Invalid => {
                                SyscallError::EINVAL
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                                SyscallError::EOPNOTSUPP
                            }
                        })?;
                }
                Ok(0)
            })
        }
        DRM_IOCTL_MODE_GETCONNECTOR => {
            // Linux x86-64 struct drm_mode_get_connector (80 bytes):
            //  0: encoders_ptr (u64)
            //  8: modes_ptr (u64)
            // 16: props_ptr (u64)
            // 24: prop_values_ptr (u64)
            // 32: count_modes (u32)
            // 36: count_props (u32)
            // 40: count_encoders (u32)
            // 44: encoder_id (u32)
            // 48: connector_id (u32)
            // 52: connector_type (u32)
            // 56: connector_type_id (u32)
            // 60: connection (u32)
            // 64: mm_width (u32)
            // 68: mm_height (u32)
            // 72: subpixel (u32)
            // 76: pad (u32)
            let mut raw = [0u8; 80];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let encoders_ptr = get_u64(&raw, 0);
            let modes_ptr = get_u64(&raw, 8);
            let props_ptr = get_u64(&raw, 16);
            let prop_values_ptr = get_u64(&raw, 24);
            let req_count_modes = get_u32(&raw, 32);
            let req_count_props = get_u32(&raw, 36);
            let req_count_encoders = get_u32(&raw, 40);
            let atomic_enabled = client_inode.is_some_and(crate::devfs::drm_card_atomic);
            let (mode, dpms_mode, crtc_enabled) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                (
                    drm.active_mode(),
                    drm.dpms_mode() as u64,
                    drm.is_crtc_enabled(),
                )
            });
            if encoders_ptr != 0 && req_count_encoders >= 1 {
                let enc = drivers::drm_virtio_gpu::DrmKmsDevice::ENCODER_ID.to_le_bytes();
                copy_to_user_safe(encoders_ptr as *mut u8, &enc)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            if modes_ptr != 0 && req_count_modes >= 1 {
                let modeinfo = encode_drm_modeinfo(mode);
                copy_to_user_safe(modes_ptr as *mut u8, &modeinfo)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            let conn_props: [(u32, u64); 2] = [
                (DRM_PROP_DPMS_ID, dpms_mode),
                (
                    DRM_PROP_CONN_CRTC_ID,
                    if crtc_enabled {
                        drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID as u64
                    } else {
                        0
                    },
                ),
            ];
            let prop_count = if atomic_enabled { 2 } else { 1 };
            let to_copy_props = prop_count.min(req_count_props as usize);
            for (i, &(pid, val)) in conn_props[..to_copy_props].iter().enumerate() {
                if props_ptr != 0 {
                    let dst = props_ptr
                        .checked_add((i as u64) * 4)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &pid.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
                if prop_values_ptr != 0 {
                    let dst = prop_values_ptr
                        .checked_add((i as u64) * 8)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &val.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            put_u32(&mut raw, 32, 1); // count_modes
            put_u32(&mut raw, 36, prop_count as u32); // count_props (DPMS [+ CRTC_ID])
            put_u32(&mut raw, 40, 1); // count_encoders
            put_u32(
                &mut raw,
                44,
                drivers::drm_virtio_gpu::DrmKmsDevice::ENCODER_ID,
            );
            put_u32(
                &mut raw,
                48,
                drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID,
            );
            put_u32(&mut raw, 52, 15); // DRM_MODE_CONNECTOR_VIRTUAL
            put_u32(&mut raw, 56, 1); // connector_type_id
            put_u32(&mut raw, 60, 1); // connection = DRM_MODE_CONNECTED
            put_u32(&mut raw, 64, 0); // mm_width
            put_u32(&mut raw, 68, 0); // mm_height
            put_u32(&mut raw, 72, 1); // subpixel = DRM_MODE_SUBPIXEL_UNKNOWN
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_CREATE_DUMB => {
            // struct drm_mode_create_dumb (32 bytes): height, width, bpp, flags, handle, pitch, size
            let mut raw = [0u8; 32];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let height = get_u32(&raw, 0);
            let width = get_u32(&raw, 4);
            let bpp = get_u32(&raw, 8);
            let buf =
                drivers::drm_virtio_gpu::create_dumb_owned_global(owner_id, width, height, bpp)
                    .map_err(|err| match err {
                        drivers::drm_virtio_gpu::DrmCreateError::Invalid => SyscallError::EINVAL,
                        drivers::drm_virtio_gpu::DrmCreateError::QuotaExceeded => {
                            SyscallError::ENOSPC
                        }
                        drivers::drm_virtio_gpu::DrmCreateError::OutOfMemory => {
                            SyscallError::ENOMEM
                        }
                        drivers::drm_virtio_gpu::DrmCreateError::Contended => SyscallError::EAGAIN,
                    })?;
            put_u32(&mut raw, 16, buf.handle);
            put_u32(&mut raw, 20, buf.pitch);
            put_u64(&mut raw, 24, buf.size);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                if let Ok(Some((off, size))) =
                    drivers::drm_virtio_gpu::destroy_dumb_owned_global(owner_id, buf.handle)
                {
                    crate::devfs::invalidate_drm_dumb_pages(off, size);
                }
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_MAP_DUMB => {
            // struct drm_mode_map_dumb (16 bytes): handle, pad, offset
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let handle = get_u32(&raw, 0);
            let offset = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.map_dumb_offset_owned(owner_id, handle)
            })
            .map_err(|_| SyscallError::ENOENT)?;
            put_u64(&mut raw, 8, offset);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_DESTROY_DUMB => {
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let handle = get_u32(&raw, 0);
            // Flush any dirty mmap'd pages strictly by dumb handle into the shared backing
            // store BEFORE closing the handle so surviving framebuffers see the latest pixels.
            if let Some((off, size)) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.dumb_mmap_range_by_handle_owned(owner_id, handle)
            }) {
                crate::devfs::flush_drm_dumb_pages(owner_id, off, size);
            }
            // Only invalidate cached pages when no registered framebuffer still keeps
            // the backing alive (otherwise existing MAP_SHARED mappings stay attached
            // and flush into the shared backing until RMFB / close).
            let evict_range = drivers::drm_virtio_gpu::destroy_dumb_owned_global(owner_id, handle)
                .map_err(|_| SyscallError::ENOENT)?;
            if let Some((off, size)) = evict_range {
                crate::devfs::invalidate_drm_dumb_pages(off, size);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_GETFB => {
            // struct drm_mode_fb_cmd (28 bytes): fb_id, width, height, pitch, bpp, depth, handle
            let mut raw = [0u8; 28];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_id = get_u32(&raw, 0);
            let (width, height, pitch, bpp, depth, handle) =
                drivers::drm_virtio_gpu::with_drm_device(|drm| drm.get_fb_owned(owner_id, fb_id))
                    .ok_or(SyscallError::ENOENT)?;
            put_u32(&mut raw, 4, width);
            put_u32(&mut raw, 8, height);
            put_u32(&mut raw, 12, pitch);
            put_u32(&mut raw, 16, bpp);
            put_u32(&mut raw, 20, depth);
            put_u32(&mut raw, 24, handle);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_ADDFB => {
            // struct drm_mode_fb_cmd (28 bytes): fb_id, width, height, pitch, bpp, depth, handle
            let mut raw = [0u8; 28];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let width = get_u32(&raw, 4);
            let height = get_u32(&raw, 8);
            let pitch = get_u32(&raw, 12);
            let bpp = get_u32(&raw, 16);
            let depth = get_u32(&raw, 20);
            let handle = get_u32(&raw, 24);
            let fb_id = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.add_fb_with_depth_owned(owner_id, handle, width, height, pitch, bpp, depth)
            })
            .map_err(|_| SyscallError::EINVAL)?;
            put_u32(&mut raw, 0, fb_id);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                if let Ok(Some((off, size))) =
                    crate::devfs::with_drm_modeset_serialized(owner_id, Some(fb_id), || {
                        drivers::drm_virtio_gpu::rm_fb_owned_global(owner_id, fb_id)
                            .map_err(|_| SyscallError::ENOENT)
                    })
                {
                    crate::devfs::invalidate_drm_dumb_pages(off, size);
                }
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_RMFB => {
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_id = get_u32(&raw, 0);
            let evict_range =
                crate::devfs::with_drm_modeset_serialized(owner_id, Some(fb_id), || {
                    drivers::drm_virtio_gpu::rm_fb_owned_global(owner_id, fb_id)
                        .map_err(|_| SyscallError::ENOENT)
                })?;
            if let Some((off, size)) = evict_range {
                crate::devfs::invalidate_drm_dumb_pages(off, size);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_CLOSEFB => {
            // struct drm_mode_closefb (8 bytes): u32 fb_id, u32 pad
            let mut raw = [0u8; 8];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_id = get_u32(&raw, 0);
            let pad = get_u32(&raw, 4);
            if pad != 0 {
                return Err(SyscallError::EINVAL);
            }
            let evict_range =
                crate::devfs::with_drm_modeset_serialized(owner_id, Some(fb_id), || {
                    drivers::drm_virtio_gpu::rm_fb_owned_global(owner_id, fb_id)
                        .map_err(|_| SyscallError::ENOENT)
                })?;
            if let Some((off, size)) = evict_range {
                crate::devfs::invalidate_drm_dumb_pages(off, size);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_GETPLANERESOURCES => {
            // struct drm_mode_get_plane_res (16 bytes): plane_id_ptr(u64@0), count_planes(u32@8)
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let ptr = get_u64(&raw, 0);
            let cap = get_u32(&raw, 8);
            if client_inode.is_some_and(crate::devfs::drm_card_universal_planes) {
                if ptr != 0 && cap >= 1 {
                    copy_to_user_safe(ptr as *mut u8, &DRM_PRIMARY_PLANE_ID.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
                put_u32(&mut raw, 8, 1);
            } else {
                put_u32(&mut raw, 8, 0);
            }
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETPLANE => {
            // struct drm_mode_get_plane (32 bytes):
            //   0: plane_id, 4: crtc_id, 8: fb_id, 12: possible_crtcs,
            //  16: gamma_size, 20: count_format_types, 24: format_type_ptr
            let mut raw = [0u8; 32];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req_id = get_u32(&raw, 0);
            if req_id != DRM_PRIMARY_PLANE_ID {
                return Err(SyscallError::ENOENT);
            }
            let cap = get_u32(&raw, 20) as usize;
            let fmt_ptr = get_u64(&raw, 24);
            let (fb_id, enabled) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                (drm.active_fb_id_for_owner(owner_id), drm.is_crtc_enabled())
            });
            const FORMATS: [u32; 2] = [
                drivers::drm_virtio_gpu::DRM_FORMAT_XRGB8888,
                drivers::drm_virtio_gpu::DRM_FORMAT_ARGB8888,
            ];
            if fmt_ptr != 0 && cap > 0 {
                let to_copy = cap.min(FORMATS.len());
                for (i, &fmt) in FORMATS[..to_copy].iter().enumerate() {
                    let dst = fmt_ptr
                        .checked_add((i as u64) * 4)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &fmt.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            put_u32(&mut raw, 0, DRM_PRIMARY_PLANE_ID);
            put_u32(
                &mut raw,
                4,
                if enabled {
                    drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID
                } else {
                    0
                },
            );
            put_u32(&mut raw, 8, if enabled { fb_id } else { 0 });
            put_u32(&mut raw, 12, 1); // possible_crtcs bit 0 -> CRTC_ID
            put_u32(&mut raw, 16, 0); // gamma_size
            put_u32(&mut raw, 20, FORMATS.len() as u32);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_OBJ_GETPROPERTIES => {
            // struct drm_mode_obj_get_properties (32 bytes):
            //   0: props_ptr(u64), 8: prop_values_ptr(u64), 16: count_props(u32),
            //  20: obj_id(u32), 24: obj_type(u32)
            let mut raw = [0u8; 32];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let props_ptr = get_u64(&raw, 0);
            let vals_ptr = get_u64(&raw, 8);
            let cap = get_u32(&raw, 16) as usize;
            let obj_id = get_u32(&raw, 20);
            let obj_type = get_u32(&raw, 24);
            let atomic_enabled = client_inode.is_some_and(crate::devfs::drm_card_atomic);
            let mut prop_pairs = [(0u32, 0u64); 12];
            let count: usize = if obj_id == DRM_PRIMARY_PLANE_ID
                && (obj_type == 0 || obj_type == DRM_MODE_OBJECT_PLANE)
            {
                prop_pairs[0] = (DRM_PROP_PLANE_TYPE_ID, 1); // DRM_PLANE_TYPE_PRIMARY = 1
                if atomic_enabled {
                    let (mode, fb_id, (ax, ay), enabled) =
                        drivers::drm_virtio_gpu::with_drm_device(|drm| {
                            (
                                drm.active_mode(),
                                drm.active_fb_id_for_owner(owner_id),
                                drm.active_viewport_origin(),
                                drm.is_crtc_enabled(),
                            )
                        });
                    let active_crtc = if enabled {
                        drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID as u64
                    } else {
                        0
                    };
                    prop_pairs[1] = (DRM_PROP_PLANE_FB_ID, if enabled { fb_id as u64 } else { 0 });
                    prop_pairs[2] = (DRM_PROP_PLANE_CRTC_ID, active_crtc);
                    prop_pairs[3] = (DRM_PROP_PLANE_SRC_X_ID, (ax as u64) << 16);
                    prop_pairs[4] = (DRM_PROP_PLANE_SRC_Y_ID, (ay as u64) << 16);
                    prop_pairs[5] = (DRM_PROP_PLANE_SRC_W_ID, (mode.width as u64) << 16);
                    prop_pairs[6] = (DRM_PROP_PLANE_SRC_H_ID, (mode.height as u64) << 16);
                    prop_pairs[7] = (DRM_PROP_PLANE_CRTC_X_ID, 0);
                    prop_pairs[8] = (DRM_PROP_PLANE_CRTC_Y_ID, 0);
                    prop_pairs[9] = (DRM_PROP_PLANE_CRTC_W_ID, mode.width as u64);
                    prop_pairs[10] = (DRM_PROP_PLANE_CRTC_H_ID, mode.height as u64);
                    prop_pairs[11] = (DRM_PROP_PLANE_IN_FORMATS_ID, DRM_IN_FORMATS_BLOB_ID as u64);
                    12
                } else {
                    1
                }
            } else if obj_id == drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID
                && (obj_type == 0 || obj_type == DRM_MODE_OBJECT_CONNECTOR)
            {
                let (dpms, enabled) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                    (drm.dpms_mode() as u64, drm.is_crtc_enabled())
                });
                prop_pairs[0] = (DRM_PROP_DPMS_ID, dpms);
                if atomic_enabled {
                    prop_pairs[1] = (
                        DRM_PROP_CONN_CRTC_ID,
                        if enabled {
                            drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID as u64
                        } else {
                            0
                        },
                    );
                    2
                } else {
                    1
                }
            } else if obj_id == drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID
                && (obj_type == 0 || obj_type == DRM_MODE_OBJECT_CRTC)
            {
                if atomic_enabled {
                    let (enabled, dpms, mode_blob) =
                        drivers::drm_virtio_gpu::with_drm_device(|drm| {
                            (
                                drm.is_crtc_enabled(),
                                drm.dpms_mode(),
                                drm.active_mode_blob_id(),
                            )
                        });
                    prop_pairs[0] = (DRM_PROP_CRTC_ACTIVE_ID, u64::from(enabled && dpms == 0));
                    prop_pairs[1] = (DRM_PROP_CRTC_MODE_ID, mode_blob as u64);
                    2
                } else {
                    0
                }
            } else {
                return Err(SyscallError::ENOENT);
            };
            let to_copy = count.min(cap);
            for (i, &(pid, val)) in prop_pairs[..to_copy].iter().enumerate() {
                if props_ptr != 0 {
                    let dst = props_ptr
                        .checked_add((i as u64) * 4)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &pid.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
                if vals_ptr != 0 {
                    let dst = vals_ptr
                        .checked_add((i as u64) * 8)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &val.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            put_u32(&mut raw, 16, count as u32);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETPROPERTY => {
            // struct drm_mode_get_property (64 bytes):
            //   0: values_ptr(u64), 8: enum_blob_ptr(u64), 16: prop_id(u32), 20: flags(u32),
            //  24..56: name([u8; 32]), 56: count_values(u32), 60: count_enum_blobs(u32)
            let mut raw = [0u8; 64];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let vals_ptr = get_u64(&raw, 0);
            let enum_ptr = get_u64(&raw, 8);
            let prop_id = get_u32(&raw, 16);
            let cap_vals = get_u32(&raw, 56) as usize;
            let cap_enums = get_u32(&raw, 60) as usize;
            let (name, flags, values, enums): (&[u8], u32, &[u64], &[(u64, &[u8])]) = match prop_id
            {
                DRM_PROP_PLANE_TYPE_ID => (
                    b"type",
                    DRM_MODE_PROP_ENUM | DRM_MODE_PROP_IMMUTABLE,
                    &[],
                    &[(0, b"Overlay"), (1, b"Primary"), (2, b"Cursor")],
                ),
                DRM_PROP_DPMS_ID => (
                    b"DPMS",
                    DRM_MODE_PROP_ENUM,
                    &[],
                    &[(0, b"On"), (1, b"Standby"), (2, b"Suspend"), (3, b"Off")],
                ),
                DRM_PROP_CONN_CRTC_ID => (
                    b"CRTC_ID",
                    DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
                    &[DRM_MODE_OBJECT_CRTC as u64],
                    &[],
                ),
                DRM_PROP_CRTC_ACTIVE_ID => (
                    b"ACTIVE",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, 1],
                    &[],
                ),
                DRM_PROP_CRTC_MODE_ID => (
                    b"MODE_ID",
                    DRM_MODE_PROP_BLOB | DRM_MODE_PROP_ATOMIC,
                    &[],
                    &[],
                ),
                DRM_PROP_PLANE_FB_ID => (
                    b"FB_ID",
                    DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
                    &[DRM_MODE_OBJECT_FB as u64],
                    &[],
                ),
                DRM_PROP_PLANE_CRTC_ID => (
                    b"CRTC_ID",
                    DRM_MODE_PROP_OBJECT | DRM_MODE_PROP_ATOMIC,
                    &[DRM_MODE_OBJECT_CRTC as u64],
                    &[],
                ),
                DRM_PROP_PLANE_SRC_X_ID => (
                    b"SRC_X",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, u32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_SRC_Y_ID => (
                    b"SRC_Y",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, u32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_SRC_W_ID => (
                    b"SRC_W",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, u32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_SRC_H_ID => (
                    b"SRC_H",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, u32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_CRTC_X_ID => (
                    b"CRTC_X",
                    DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[i32::MIN as i64 as u64, i32::MAX as i64 as u64],
                    &[],
                ),
                DRM_PROP_PLANE_CRTC_Y_ID => (
                    b"CRTC_Y",
                    DRM_MODE_PROP_SIGNED_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[i32::MIN as i64 as u64, i32::MAX as i64 as u64],
                    &[],
                ),
                DRM_PROP_PLANE_CRTC_W_ID => (
                    b"CRTC_W",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, i32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_CRTC_H_ID => (
                    b"CRTC_H",
                    DRM_MODE_PROP_RANGE | DRM_MODE_PROP_ATOMIC,
                    &[0, i32::MAX as u64],
                    &[],
                ),
                DRM_PROP_PLANE_IN_FORMATS_ID => (
                    b"IN_FORMATS",
                    DRM_MODE_PROP_BLOB | DRM_MODE_PROP_IMMUTABLE,
                    &[],
                    &[],
                ),
                _ => return Err(SyscallError::ENOENT),
            };
            put_u32(&mut raw, 20, flags);
            raw[24..56].fill(0);
            raw[24..24 + name.len()].copy_from_slice(name);
            put_u32(&mut raw, 56, values.len() as u32);
            put_u32(&mut raw, 60, enums.len() as u32);
            if vals_ptr != 0 && cap_vals > 0 {
                let to_copy = cap_vals.min(values.len());
                for (i, &v) in values[..to_copy].iter().enumerate() {
                    let dst = vals_ptr
                        .checked_add((i as u64) * 8)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &v.to_le_bytes())
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            if enum_ptr != 0 && cap_enums > 0 {
                let to_copy = cap_enums.min(enums.len());
                for (i, &(val, ename)) in enums[..to_copy].iter().enumerate() {
                    let mut entry = [0u8; 40];
                    put_u64(&mut entry, 0, val);
                    let n = ename.len().min(31);
                    entry[8..8 + n].copy_from_slice(&ename[..n]);
                    let dst = enum_ptr
                        .checked_add((i as u64) * 40)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst as *mut u8, &entry).map_err(|_| SyscallError::EFAULT)?;
                }
            }
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_SETPROPERTY => {
            // struct drm_mode_connector_set_property (16 bytes):
            //   0: value(u64), 8: prop_id(u32), 12: connector_id(u32)
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let value = get_u64(&raw, 0);
            let prop_id = get_u32(&raw, 8);
            let connector_id = get_u32(&raw, 12);
            if connector_id != drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID {
                return Err(SyscallError::ENOENT);
            }
            if prop_id != DRM_PROP_DPMS_ID {
                return Err(SyscallError::ENOENT);
            }
            let dpms = u32::try_from(value).map_err(|_| SyscallError::EINVAL)?;
            crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                drivers::drm_virtio_gpu::set_dpms_master_owned_global(owner_id, dpms).map_err(|e| {
                    match e {
                        drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                            SyscallError::EACCES
                        }
                        drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                        drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                        drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                            SyscallError::EOPNOTSUPP
                        }
                    }
                })
            })?;
            Ok(0)
        }
        DRM_IOCTL_MODE_OBJ_SETPROPERTY => {
            // struct drm_mode_obj_set_property (24 bytes):
            //   0: value(u64), 8: prop_id(u32), 12: obj_id(u32), 16: obj_type(u32)
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let mut raw = [0u8; 24];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let value = get_u64(&raw, 0);
            let prop_id = get_u32(&raw, 8);
            let obj_id = get_u32(&raw, 12);
            let obj_type = get_u32(&raw, 16);
            if obj_id == DRM_PRIMARY_PLANE_ID
                && (obj_type == 0 || obj_type == DRM_MODE_OBJECT_PLANE)
                && prop_id == DRM_PROP_PLANE_TYPE_ID
            {
                // Plane `type` property is immutable.
                return Err(SyscallError::EINVAL);
            }
            if obj_id == drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID
                && (obj_type == 0 || obj_type == DRM_MODE_OBJECT_CONNECTOR)
                && prop_id == DRM_PROP_DPMS_ID
            {
                let dpms = u32::try_from(value).map_err(|_| SyscallError::EINVAL)?;
                crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                    drivers::drm_virtio_gpu::set_dpms_master_owned_global(owner_id, dpms).map_err(
                        |e| match e {
                            drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                                SyscallError::EACCES
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::NotFound => {
                                SyscallError::ENOENT
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::Invalid => {
                                SyscallError::EINVAL
                            }
                            drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                                SyscallError::EOPNOTSUPP
                            }
                        },
                    )
                })?;
                return Ok(0);
            }
            Err(SyscallError::ENOENT)
        }
        DRM_IOCTL_MODE_GETPROPBLOB => {
            // struct drm_mode_get_blob { u32 blob_id; u32 length; u64 data; } (16 bytes)
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let blob_id = get_u32(&raw, 0);
            let cap = get_u32(&raw, 4) as usize;
            let data_ptr = get_u64(&raw, 8);
            if blob_id == DRM_IN_FORMATS_BLOB_ID {
                let blob = encode_in_formats_blob();
                if data_ptr != 0 && cap >= blob.len() {
                    copy_to_user_safe(data_ptr as *mut u8, &blob)
                        .map_err(|_| SyscallError::EFAULT)?;
                }
                put_u32(&mut raw, 4, blob.len() as u32);
                copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
                return Ok(0);
            }
            let blob = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.get_prop_blob_owned(owner_id, blob_id)
            })
            .ok_or(SyscallError::ENOENT)?;
            if data_ptr != 0 && cap >= blob.len() {
                copy_to_user_safe(data_ptr as *mut u8, &blob).map_err(|_| SyscallError::EFAULT)?;
            }
            put_u32(&mut raw, 4, blob.len() as u32);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_CREATEPROPBLOB => {
            // struct drm_mode_create_blob { u64 data; u32 length; u32 blob_id; } (16 bytes)
            let mut raw = [0u8; 16];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let data_ptr = get_u64(&raw, 0);
            let length = get_u32(&raw, 8) as usize;
            if data_ptr == 0
                || length == 0
                || length > drivers::drm_virtio_gpu::DrmKmsDevice::MAX_PROP_BLOB_BYTES
            {
                return Err(SyscallError::EINVAL);
            }
            let mut buf = alloc::vec::Vec::new();
            buf.try_reserve_exact(length)
                .map_err(|_| SyscallError::ENOMEM)?;
            // lint-fallible: PREALLOCATED(exact try_reserve_exact above)
            buf.resize(length, 0);
            copy_from_user_safe(&mut buf, data_ptr as *const u8)
                .map_err(|_| SyscallError::EFAULT)?;
            let blob_id = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.create_prop_blob_owned(owner_id, &buf)
            })
            .map_err(|_| SyscallError::ENOSPC)?;
            put_u32(&mut raw, 12, blob_id);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                let _ = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                    drm.destroy_prop_blob_owned(owner_id, blob_id)
                });
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_DESTROYPROPBLOB => {
            // struct drm_mode_destroy_blob { u32 blob_id; } (4 bytes)
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let blob_id = get_u32(&raw, 0);
            drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.destroy_prop_blob_owned(owner_id, blob_id)
            })
            .map_err(|_| SyscallError::ENOENT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_GETFB2 => {
            // struct drm_mode_fb_cmd2 (104 bytes)
            let mut raw = [0u8; 104];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_id = get_u32(&raw, 0);
            let (width, height, pixel_format, pitch) =
                drivers::drm_virtio_gpu::with_drm_device(|drm| drm.get_fb2_owned(owner_id, fb_id))
                    .ok_or(SyscallError::ENOENT)?;
            raw[4..104].fill(0);
            put_u32(&mut raw, 4, width);
            put_u32(&mut raw, 8, height);
            put_u32(&mut raw, 12, pixel_format);
            put_u32(&mut raw, 16, DRM_MODE_FB_MODIFIERS);
            put_u32(&mut raw, 36, pitch);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DRM_IOCTL_MODE_ATOMIC => dispatch_drm_mode_atomic(client_inode, owner_id, writable, arg),
        DRM_IOCTL_MODE_PAGE_FLIP => {
            // Modesetting page flips require a writable card descriptor AND DRM master authority
            // (rechecked atomically under the DRM device lock during the flip).
            if !writable {
                return Err(SyscallError::EACCES);
            }
            // struct drm_mode_crtc_page_flip (24 bytes): crtc_id, fb_id, flags, reserved, user_data
            let mut raw = [0u8; 24];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let crtc_id = get_u32(&raw, 0);
            if crtc_id != drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID {
                return Err(SyscallError::ENOENT);
            }
            let fb_id = get_u32(&raw, 4);
            let flags = get_u32(&raw, 8);
            let user_data = get_u64(&raw, 16);
            if (flags & !DRM_MODE_PAGE_FLIP_EVENT) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let event_reservation = if (flags & DRM_MODE_PAGE_FLIP_EVENT) != 0 {
                match client_inode {
                    Some(inode) => crate::devfs::drm_card_try_reserve_event(inode)?,
                    None => None,
                }
            } else {
                None
            };
            crate::devfs::schedule_drm_page_flip(
                owner_id,
                fb_id,
                crtc_id,
                user_data,
                event_reservation,
            )?;
            Ok(0)
        }
        DRM_IOCTL_MODE_ADDFB2 => {
            // struct drm_mode_fb_cmd2 (104 bytes on x86-64):
            //   0: fb_id, 4: width, 8: height, 12: pixel_format, 16: flags,
            //  20: handles[4], 36: pitches[4], 52: offsets[4], 72: modifier[4]
            let mut raw = [0u8; 104];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let width = get_u32(&raw, 4);
            let height = get_u32(&raw, 8);
            let pixel_format = get_u32(&raw, 12);
            let flags = get_u32(&raw, 16);
            if flags & !DRM_MODE_FB_MODIFIERS != 0 {
                return Err(SyscallError::EINVAL);
            }
            let handle = get_u32(&raw, 20);
            let pitch = get_u32(&raw, 36);
            // Single linear plane at offset 0 only.
            for plane in 1..4 {
                if get_u32(&raw, 20 + plane * 4) != 0
                    || get_u32(&raw, 36 + plane * 4) != 0
                    || get_u32(&raw, 52 + plane * 4) != 0
                {
                    return Err(SyscallError::EINVAL);
                }
            }
            if get_u32(&raw, 52) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if flags & DRM_MODE_FB_MODIFIERS != 0 {
                // Only DRM_FORMAT_MOD_LINEAR (0) is supported.
                for plane in 0..4 {
                    if get_u64(&raw, 72 + plane * 8) != 0 {
                        return Err(SyscallError::EINVAL);
                    }
                }
            }
            let fb_id = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.add_fb2_owned(owner_id, handle, width, height, pitch, pixel_format)
            })
            .map_err(|_| SyscallError::EINVAL)?;
            put_u32(&mut raw, 0, fb_id);
            if copy_to_user_safe(arg as *mut u8, &raw).is_err() {
                if let Ok(Some((off, size))) =
                    crate::devfs::with_drm_modeset_serialized(owner_id, Some(fb_id), || {
                        drivers::drm_virtio_gpu::rm_fb_owned_global(owner_id, fb_id)
                            .map_err(|_| SyscallError::ENOENT)
                    })
                {
                    crate::devfs::invalidate_drm_dumb_pages(off, size);
                }
                return Err(SyscallError::EFAULT);
            }
            Ok(0)
        }
        DRM_IOCTL_MODE_DIRTYFB => {
            // struct drm_mode_fb_dirty_cmd (24 bytes):
            //   0: fb_id, 4: flags, 8: color, 12: num_clips, 16: clips_ptr
            if !writable {
                return Err(SyscallError::EACCES);
            }
            let mut raw = [0u8; 24];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let fb_id = get_u32(&raw, 0);
            let flags = get_u32(&raw, 4);
            let num_clips = get_u32(&raw, 12);
            let clips_ptr = get_u64(&raw, 16);
            if flags & !0x3 != 0 || num_clips > DRM_DIRTYFB_MAX_CLIPS {
                return Err(SyscallError::EINVAL);
            }
            if num_clips > 0 {
                if clips_ptr == 0 {
                    return Err(SyscallError::EINVAL);
                }
                let mut clip_buf = [0u8; 8];
                for i in 0..num_clips {
                    let src = clips_ptr
                        .checked_add((i as u64).saturating_mul(8))
                        .ok_or(SyscallError::EFAULT)?;
                    copy_from_user_safe(&mut clip_buf, src as *const u8)
                        .map_err(|_| SyscallError::EFAULT)?;
                }
            }
            let (off, size) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.fb_mmap_range_owned(owner_id, fb_id)
            })
            .ok_or(SyscallError::ENOENT)?;
            crate::devfs::flush_drm_dumb_pages(owner_id, off, size);
            crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                drivers::drm_virtio_gpu::dirty_fb_master_owned_global(owner_id, fb_id).map_err(
                    |e| match e {
                        drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                            SyscallError::EACCES
                        }
                        drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                        drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                        drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                            SyscallError::EOPNOTSUPP
                        }
                    },
                )
            })?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

/// Encode the static 56-byte `drm_format_modifier_blob` for the primary plane's
/// `IN_FORMATS` property (advertising `XRGB8888` + `ARGB8888` with `DRM_FORMAT_MOD_LINEAR`).
fn encode_in_formats_blob() -> [u8; 56] {
    let mut out = [0u8; 56];
    put_u32(&mut out, 0, 1); // version = FORMAT_BLOB_CURRENT (1)
    put_u32(&mut out, 4, 0); // flags
    put_u32(&mut out, 8, 2); // count_formats
    put_u32(&mut out, 12, 24); // formats_offset
    put_u32(&mut out, 16, 1); // count_modifiers
    put_u32(&mut out, 20, 32); // modifiers_offset
    put_u32(&mut out, 24, drivers::drm_virtio_gpu::DRM_FORMAT_XRGB8888);
    put_u32(&mut out, 28, drivers::drm_virtio_gpu::DRM_FORMAT_ARGB8888);
    // struct drm_format_modifier { formats(u64), offset(u32), pad(u32), modifier(u64) }
    put_u64(&mut out, 32, 0b11); // supports formats 0 and 1
    put_u32(&mut out, 40, 0); // offset
    put_u32(&mut out, 44, 0); // pad
    put_u64(&mut out, 48, 0); // DRM_FORMAT_MOD_LINEAR = 0
    out
}

/// Handle `DMA_BUF_IOCTL_SYNC` on an exported PRIME dma-buf fd.
fn dispatch_dmabuf_ioctl(fh: &FileHandle, cmd: u32, arg: u64) -> SyscallResult {
    if cmd != DMA_BUF_IOCTL_SYNC {
        return Err(SyscallError::ENOTTY);
    }
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; 8];
    copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
    let flags = get_u64(&raw, 0);
    // Valid flags: DMA_BUF_SYNC_READ (1), WRITE (2), RW (3), START (0), END (4)
    if (flags & !0x7) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if flags & 0x2 != 0 {
        let prime = crate::devfs::extract_dmabuf_prime(fh).ok_or(SyscallError::EINVAL)?;
        if !prime.is_writable() {
            return Err(SyscallError::EACCES);
        }
        if flags & 0x4 != 0 {
            crate::devfs::flush_drm_prime_pages(&prime);
        }
    }
    Ok(0)
}

/// Handle single-CRTC / single-Primary-Plane `DRM_IOCTL_MODE_ATOMIC` (`0xC038_64BC`).
fn dispatch_drm_mode_atomic(
    client_inode: Option<&dyn crate::traits::Inode>,
    owner_id: u64,
    writable: bool,
    arg: u64,
) -> SyscallResult {
    if !writable {
        return Err(SyscallError::EACCES);
    }
    if !client_inode.is_some_and(crate::devfs::drm_card_atomic) {
        return Err(SyscallError::EINVAL);
    }
    let mut raw = [0u8; 56];
    copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
    let flags = get_u32(&raw, 0);
    let count_objs = get_u32(&raw, 4) as usize;
    let objs_ptr = get_u64(&raw, 8);
    let count_props_ptr = get_u64(&raw, 16);
    let props_ptr = get_u64(&raw, 24);
    let prop_values_ptr = get_u64(&raw, 32);
    let reserved = get_u64(&raw, 40);
    let user_data = get_u64(&raw, 48);

    const ALLOWED_FLAGS: u32 = DRM_MODE_PAGE_FLIP_EVENT
        | DRM_MODE_ATOMIC_TEST_ONLY
        | DRM_MODE_ATOMIC_NONBLOCK
        | DRM_MODE_ATOMIC_ALLOW_MODESET;
    if reserved != 0 || (flags & !ALLOWED_FLAGS) != 0 || count_objs > 16 {
        return Err(SyscallError::EINVAL);
    }
    let test_only = (flags & DRM_MODE_ATOMIC_TEST_ONLY) != 0;
    let allow_modeset = (flags & DRM_MODE_ATOMIC_ALLOW_MODESET) != 0;
    let wants_event = (flags & DRM_MODE_PAGE_FLIP_EVENT) != 0;
    if test_only && wants_event {
        return Err(SyscallError::EINVAL);
    }

    let mut req_active: Option<bool> = None;
    let mut req_mode_blob: Option<u32> = None;
    let mut req_fb_id: Option<u32> = None;
    let mut req_plane_crtc_id: Option<u32> = None;
    let mut req_conn_crtc_id: Option<u32> = None;
    let mut req_src_x: Option<u32> = None;
    let mut req_src_y: Option<u32> = None;
    let mut req_dpms: Option<u32> = None;

    let mut prop_cursor = 0usize;
    for obj_i in 0..count_objs {
        if objs_ptr == 0 || count_props_ptr == 0 {
            return Err(SyscallError::EFAULT);
        }
        let mut obj_id_b = [0u8; 4];
        let mut cnt_b = [0u8; 4];
        copy_from_user_safe(
            &mut obj_id_b,
            objs_ptr
                .checked_add((obj_i as u64) * 4)
                .ok_or(SyscallError::EFAULT)? as *const u8,
        )
        .map_err(|_| SyscallError::EFAULT)?;
        copy_from_user_safe(
            &mut cnt_b,
            count_props_ptr
                .checked_add((obj_i as u64) * 4)
                .ok_or(SyscallError::EFAULT)? as *const u8,
        )
        .map_err(|_| SyscallError::EFAULT)?;
        let obj_id = u32::from_le_bytes(obj_id_b);
        let obj_prop_cnt = u32::from_le_bytes(cnt_b) as usize;
        if obj_prop_cnt > 32 {
            return Err(SyscallError::EINVAL);
        }
        for _ in 0..obj_prop_cnt {
            if props_ptr == 0 || prop_values_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut pid_b = [0u8; 4];
            let mut val_b = [0u8; 8];
            copy_from_user_safe(
                &mut pid_b,
                props_ptr
                    .checked_add((prop_cursor as u64) * 4)
                    .ok_or(SyscallError::EFAULT)? as *const u8,
            )
            .map_err(|_| SyscallError::EFAULT)?;
            copy_from_user_safe(
                &mut val_b,
                prop_values_ptr
                    .checked_add((prop_cursor as u64) * 8)
                    .ok_or(SyscallError::EFAULT)? as *const u8,
            )
            .map_err(|_| SyscallError::EFAULT)?;
            prop_cursor += 1;
            let prop_id = u32::from_le_bytes(pid_b);
            let val = u64::from_le_bytes(val_b);

            if obj_id == drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID {
                match prop_id {
                    DRM_PROP_CRTC_ACTIVE_ID => {
                        if val > 1 {
                            return Err(SyscallError::EINVAL);
                        }
                        req_active = Some(val != 0);
                    }
                    DRM_PROP_CRTC_MODE_ID => {
                        req_mode_blob = Some(u32::try_from(val).map_err(|_| SyscallError::EINVAL)?);
                    }
                    _ => return Err(SyscallError::ENOENT),
                }
            } else if obj_id == DRM_PRIMARY_PLANE_ID {
                match prop_id {
                    DRM_PROP_PLANE_FB_ID => {
                        req_fb_id = Some(u32::try_from(val).map_err(|_| SyscallError::EINVAL)?);
                    }
                    DRM_PROP_PLANE_CRTC_ID => {
                        let cid = u32::try_from(val).map_err(|_| SyscallError::EINVAL)?;
                        if cid != 0 && cid != drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID {
                            return Err(SyscallError::EINVAL);
                        }
                        req_plane_crtc_id = Some(cid);
                    }
                    DRM_PROP_PLANE_SRC_X_ID => req_src_x = Some((val >> 16) as u32),
                    DRM_PROP_PLANE_SRC_Y_ID => req_src_y = Some((val >> 16) as u32),
                    DRM_PROP_PLANE_SRC_W_ID
                    | DRM_PROP_PLANE_SRC_H_ID
                    | DRM_PROP_PLANE_CRTC_X_ID
                    | DRM_PROP_PLANE_CRTC_Y_ID
                    | DRM_PROP_PLANE_CRTC_W_ID
                    | DRM_PROP_PLANE_CRTC_H_ID => {}
                    DRM_PROP_PLANE_TYPE_ID | DRM_PROP_PLANE_IN_FORMATS_ID => {
                        return Err(SyscallError::EINVAL);
                    }
                    _ => return Err(SyscallError::ENOENT),
                }
            } else if obj_id == drivers::drm_virtio_gpu::DrmKmsDevice::CONNECTOR_ID {
                match prop_id {
                    DRM_PROP_DPMS_ID => {
                        let d = u32::try_from(val).map_err(|_| SyscallError::EINVAL)?;
                        if d > 3 {
                            return Err(SyscallError::EINVAL);
                        }
                        req_dpms = Some(d);
                    }
                    DRM_PROP_CONN_CRTC_ID => {
                        let cid = u32::try_from(val).map_err(|_| SyscallError::EINVAL)?;
                        if cid != 0 && cid != drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID {
                            return Err(SyscallError::EINVAL);
                        }
                        req_conn_crtc_id = Some(cid);
                    }
                    _ => return Err(SyscallError::ENOENT),
                }
            } else {
                return Err(SyscallError::ENOENT);
            }
        }
    }

    let requested_mode: Option<(u32, u32, u32)> = match req_mode_blob {
        Some(0) => None,
        Some(blob_id) => {
            let blob = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.get_prop_blob_owned(owner_id, blob_id)
            })
            .ok_or(SyscallError::ENOENT)?;
            if blob.len() < 68 {
                return Err(SyscallError::EINVAL);
            }
            let hdisplay = u16::from_le_bytes([blob[4], blob[5]]) as u32;
            let vdisplay = u16::from_le_bytes([blob[14], blob[15]]) as u32;
            let vrefresh = u32::from_le_bytes([blob[24], blob[25], blob[26], blob[27]]);
            if hdisplay == 0 || vdisplay == 0 || vrefresh > 240 {
                return Err(SyscallError::EINVAL);
            }
            Some((hdisplay, vdisplay, vrefresh))
        }
        None => None,
    };

    let (is_master, cur_enabled, cur_fb, (cur_x, cur_y)) =
        drivers::drm_virtio_gpu::with_drm_device(|drm| {
            (
                drm.is_master(owner_id),
                drm.is_crtc_enabled(),
                drm.active_fb_id_for_owner(owner_id),
                drm.active_viewport_origin(),
            )
        });
    if !is_master {
        return Err(SyscallError::EACCES);
    }

    let disable_requested = req_active == Some(false)
        || req_conn_crtc_id == Some(0)
        || req_plane_crtc_id == Some(0)
        || req_fb_id == Some(0);
    let target_fb = req_fb_id.unwrap_or(cur_fb);
    let target_x = req_src_x.unwrap_or(cur_x);
    let target_y = req_src_y.unwrap_or(cur_y);

    if !disable_requested && target_fb != 0 {
        drivers::drm_virtio_gpu::with_drm_device(|drm| {
            drm.fb_mmap_range_owned(owner_id, target_fb)
        })
        .ok_or(SyscallError::ENOENT)?;
    }

    if test_only {
        return Ok(0);
    }

    let event_reservation = if wants_event {
        match client_inode {
            Some(inode) => crate::devfs::drm_card_try_reserve_event(inode)?,
            None => None,
        }
    } else {
        None
    };

    let commit_immediate_flip_event = |reservation: crate::devfs::DrmEventReservation| {
        let now_ns = kernel_core::time::monotonic_ns();
        let (seq, ts_ns) = crate::devfs::drm_vblank_seq_and_ts(now_ns);
        let mut ev = [0u8; 32];
        put_u32(&mut ev, 0, DRM_EVENT_FLIP_COMPLETE);
        put_u32(&mut ev, 4, 32);
        put_u64(&mut ev, 8, user_data);
        put_u32(&mut ev, 16, (ts_ns / 1_000_000_000) as u32);
        put_u32(&mut ev, 20, ((ts_ns % 1_000_000_000) / 1_000) as u32);
        put_u32(&mut ev, 24, seq);
        put_u32(&mut ev, 28, drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID);
        reservation.commit(ev);
    };

    if disable_requested {
        crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
            drivers::drm_virtio_gpu::disable_crtc_master_owned_global(owner_id, req_mode_blob)
                .map_err(|e| match e {
                    drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => SyscallError::EACCES,
                    drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                    drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                    drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                        SyscallError::EOPNOTSUPP
                    }
                })
        })?;
        if let Some(reservation) = event_reservation {
            commit_immediate_flip_event(reservation);
        }
        return Ok(0);
    }

    if let Some(dpms) = req_dpms {
        if dpms != 0 {
            crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
                drivers::drm_virtio_gpu::set_dpms_master_owned_global(owner_id, dpms).map_err(|e| {
                    match e {
                        drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
                            SyscallError::EACCES
                        }
                        drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                        drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                        drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
                            SyscallError::EOPNOTSUPP
                        }
                    }
                })
            })?;
            if let Some(reservation) = event_reservation {
                commit_immediate_flip_event(reservation);
            }
            return Ok(0);
        }
    }

    if target_fb == 0 {
        if let Some(reservation) = event_reservation {
            commit_immediate_flip_event(reservation);
        }
        return Ok(0);
    }

    let needs_modeset = allow_modeset
        || !cur_enabled
        || cur_fb == 0
        || requested_mode.is_some()
        || target_x != cur_x
        || target_y != cur_y;

    if needs_modeset {
        crate::devfs::with_drm_modeset_serialized(owner_id, None, || {
            let (off, size) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                drm.fb_mmap_range_owned(owner_id, target_fb)
            })
            .ok_or(SyscallError::ENOENT)?;
            crate::devfs::flush_drm_dumb_pages(owner_id, off, size);
            drivers::drm_virtio_gpu::set_crtc_master_owned_global_with_mode_blob(
                owner_id,
                target_fb,
                target_x,
                target_y,
                requested_mode,
                req_mode_blob,
            )
            .map(|_| ())
            .map_err(|e| match e {
                drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => SyscallError::EACCES,
                drivers::drm_virtio_gpu::DrmScanoutError::NotFound => SyscallError::ENOENT,
                drivers::drm_virtio_gpu::DrmScanoutError::Invalid => SyscallError::EINVAL,
                drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => SyscallError::EOPNOTSUPP,
            })
        })?;
        if let Some(reservation) = event_reservation {
            commit_immediate_flip_event(reservation);
        }
        Ok(0)
    } else {
        crate::devfs::schedule_drm_page_flip(
            owner_id,
            target_fb,
            drivers::drm_virtio_gpu::DrmKmsDevice::CRTC_ID,
            user_data,
            event_reservation,
        )
        .map(|()| 0)
    }
}

// ============================================================================
// OSS (`/dev/dsp`) & ALSA (`/dev/snd/{controlC0,pcmC0D0p}`) Audio ioctls
// ============================================================================

pub const SNDCTL_DSP_RESET: u32 = 0x0000_5000;
pub const SNDCTL_DSP_SYNC: u32 = 0x0000_5001;
pub const SNDCTL_DSP_SPEED: u32 = 0xC004_5002;
pub const SNDCTL_DSP_STEREO: u32 = 0xC004_5003;
pub const SNDCTL_DSP_SETFMT: u32 = 0xC004_5005;
pub const SNDCTL_DSP_CHANNELS: u32 = 0xC004_5006;
pub const SNDCTL_DSP_GETOSPACE: u32 = 0x8010_500C;

pub const SNDRV_CTL_IOCTL_PVERSION: u32 = 0x8004_5500;
pub const SNDRV_CTL_IOCTL_CARD_INFO: u32 = 0x8178_5501;
pub const SNDRV_PCM_IOCTL_PVERSION: u32 = 0x8004_4100;
pub const SNDRV_PCM_IOCTL_PREPARE: u32 = 0x0000_4140;
pub const SNDRV_PCM_IOCTL_RESET: u32 = 0x0000_4141;
pub const SNDRV_PCM_IOCTL_START: u32 = 0x0000_4142;
pub const SNDRV_PCM_IOCTL_DROP: u32 = 0x0000_4143;
pub const SNDRV_PCM_IOCTL_DRAIN: u32 = 0x0000_4144;
pub const SNDRV_PCM_IOCTL_WRITEI_FRAMES: u32 = 0x4018_4150;

fn dispatch_oss_dsp_ioctl(cmd: u32, arg: u64, owner_id: u64, is_writable: bool) -> SyscallResult {
    if !drivers::audio::GLOBAL_AUDIO
        .lock()
        .is_playback_owner(owner_id)
    {
        return Err(SyscallError::EBUSY);
    }
    match cmd {
        SNDCTL_DSP_RESET => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
            if !audio.is_playback_owner(owner_id) {
                return Err(SyscallError::EBUSY);
            }
            audio.reset().map_err(|_| SyscallError::EIO)?;
            Ok(0)
        }
        SNDCTL_DSP_SYNC => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            match drivers::audio::drain_audio_hardware() {
                drivers::audio::AudioDrainResult::Drained => Ok(0),
                drivers::audio::AudioDrainResult::Interrupted => Err(SyscallError::EINTR),
                drivers::audio::AudioDrainResult::TimedOut => Err(SyscallError::EIO),
            }
        }
        SNDCTL_DSP_SPEED => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req = u32::from_le_bytes(raw);
            if req != 0 && !is_writable {
                return Err(SyscallError::EBADF);
            }
            let actual = {
                let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
                if req == 0 {
                    audio.sample_rate
                } else {
                    audio.set_rate(req).unwrap_or(audio.sample_rate)
                }
            };
            copy_to_user_safe(arg as *mut u8, &actual.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDCTL_DSP_STEREO => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let stereo = i32::from_le_bytes(raw) != 0;
            let ch = if stereo { 2 } else { 1 };
            let _ = drivers::audio::GLOBAL_AUDIO.lock().set_channels(ch);
            let out: i32 = if stereo { 1 } else { 0 };
            copy_to_user_safe(arg as *mut u8, &out.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDCTL_DSP_CHANNELS => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req = u32::from_le_bytes(raw);
            if req != 0 && !is_writable {
                return Err(SyscallError::EBADF);
            }
            let actual = {
                let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
                if req == 0 {
                    audio.channels
                } else {
                    audio.set_channels(req).unwrap_or(audio.channels)
                }
            };
            copy_to_user_safe(arg as *mut u8, &actual.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDCTL_DSP_SETFMT => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let req = i32::from_le_bytes(raw);
            if req != 0 && !is_writable {
                return Err(SyscallError::EBADF);
            }
            let actual = {
                let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
                if let Some(fmt) = drivers::audio::PcmFormat::from_oss_fmt(req) {
                    audio.set_format(fmt);
                }
                audio.format.oss_fmt()
            };
            copy_to_user_safe(arg as *mut u8, &actual.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDCTL_DSP_GETOSPACE => {
            // struct audio_buf_info { int fragments, fragstotal, fragsize, bytes; }
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let free = drivers::audio::GLOBAL_AUDIO.lock().free_bytes();
            let fragsize = drivers::audio::AudioDeviceState::FRAG_SIZE;
            let fragstotal = drivers::audio::AudioDeviceState::MAX_RING_BYTES / fragsize;
            let fragments = free / fragsize;
            let mut out = [0u8; 16];
            put_u32(&mut out, 0, fragments as u32);
            put_u32(&mut out, 4, fragstotal as u32);
            put_u32(&mut out, 8, fragsize as u32);
            put_u32(&mut out, 12, free as u32);
            copy_to_user_safe(arg as *mut u8, &out).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

fn dispatch_alsa_control_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    match cmd {
        SNDRV_CTL_IOCTL_PVERSION => {
            // ALSA control protocol 2.0.9 (0x0002_0009)
            let ver: i32 = 0x0002_0009;
            copy_to_user_safe(arg as *mut u8, &ver.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDRV_CTL_IOCTL_CARD_INFO => {
            // struct snd_ctl_card_info (376 bytes)
            let mut out = [0u8; 376];
            let drv = drivers::audio::GLOBAL_AUDIO.lock().backend.driver_name();
            let id = b"NilixAudio";
            let name = b"Nilix PCM Sound Card 0";
            out[8..8 + id.len()].copy_from_slice(id);
            let drv_b = drv.as_bytes();
            out[24..24 + drv_b.len().min(15)].copy_from_slice(&drv_b[..drv_b.len().min(15)]);
            out[40..40 + name.len()].copy_from_slice(name);
            copy_to_user_safe(arg as *mut u8, &out).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

fn dispatch_alsa_pcm_ioctl(cmd: u32, arg: u64, owner_id: u64, is_writable: bool) -> SyscallResult {
    match cmd {
        SNDRV_PCM_IOCTL_PVERSION => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let ver: i32 = 0x0002_000F;
            copy_to_user_safe(arg as *mut u8, &ver.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        SNDRV_PCM_IOCTL_PREPARE | SNDRV_PCM_IOCTL_START => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
            if !audio.is_playback_owner(owner_id) {
                return Err(SyscallError::EBUSY);
            }
            audio.prepared = true;
            Ok(0)
        }
        SNDRV_PCM_IOCTL_DRAIN => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            if !drivers::audio::GLOBAL_AUDIO
                .lock()
                .is_playback_owner(owner_id)
            {
                return Err(SyscallError::EBUSY);
            }
            match drivers::audio::drain_audio_hardware() {
                drivers::audio::AudioDrainResult::Drained => {}
                drivers::audio::AudioDrainResult::Interrupted => return Err(SyscallError::EINTR),
                drivers::audio::AudioDrainResult::TimedOut => return Err(SyscallError::EIO),
            }
            let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
            if audio.is_playback_owner(owner_id) {
                audio.prepared = true;
            }
            Ok(0)
        }
        SNDRV_PCM_IOCTL_RESET | SNDRV_PCM_IOCTL_DROP => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
            if !audio.is_playback_owner(owner_id) {
                return Err(SyscallError::EBUSY);
            }
            audio.reset().map_err(|_| SyscallError::EIO)?;
            Ok(0)
        }
        SNDRV_PCM_IOCTL_WRITEI_FRAMES => {
            if !is_writable {
                return Err(SyscallError::EBADF);
            }
            // struct snd_xferi (24 bytes): s64 result, u64 buf, u64 frames
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 24];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let buf_ptr = get_u64(&raw, 8);
            let frames = get_u64(&raw, 16);
            let frame_bytes = {
                let audio = drivers::audio::GLOBAL_AUDIO.lock();
                if !audio.is_playback_owner(owner_id) {
                    return Err(SyscallError::EBUSY);
                }
                audio.frame_bytes().max(1)
            };
            let total_bytes = (frames as usize).saturating_mul(frame_bytes).min(64 * 1024);
            if total_bytes > 0 && buf_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut tmp = [0u8; 4096];
            let mut done = 0usize;
            while done < total_bytes {
                let chunk = (total_bytes - done).min(tmp.len());
                let src_addr = (buf_ptr as usize)
                    .checked_add(done)
                    .ok_or(SyscallError::EFAULT)?;
                copy_from_user_safe(&mut tmp[..chunk], src_addr as *const u8)
                    .map_err(|_| SyscallError::EFAULT)?;
                let accepted = {
                    let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
                    if !audio.is_playback_owner(owner_id) {
                        return Err(SyscallError::EBUSY);
                    }
                    audio.write_pcm(&tmp[..chunk])
                };
                done += accepted;
                if accepted < chunk {
                    break;
                }
            }
            if done == 0 && total_bytes > 0 {
                return Err(SyscallError::EAGAIN);
            }
            let written_frames = (done / frame_bytes) as i64;
            raw[0..8].copy_from_slice(&written_frames.to_le_bytes());
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

// ============================================================================
// `/dev/vsock` (`IOCTL_VM_SOCKETS_GET_LOCAL_CID`)
// ============================================================================

pub const IOCTL_VM_SOCKETS_GET_LOCAL_CID: u32 = 0x0000_07B9;

fn dispatch_vsock_dev_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    match cmd {
        IOCTL_VM_SOCKETS_GET_LOCAL_CID => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let cid = drivers::virtio_vsock::local_cid() as u32;
            copy_to_user_safe(arg as *mut u8, &cid.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

// ============================================================================
// `/dev/mapper/control` Linux Device-Mapper ioctls
// ============================================================================

pub const DM_VERSION: u32 = 0xC138_FD00;
pub const DM_REMOVE_ALL: u32 = 0xC138_FD01;
pub const DM_LIST_DEVICES: u32 = 0xC138_FD02;
pub const DM_DEV_CREATE: u32 = 0xC138_FD03;
pub const DM_DEV_REMOVE: u32 = 0xC138_FD04;
pub const DM_DEV_SUSPEND: u32 = 0xC138_FD06;
pub const DM_DEV_STATUS: u32 = 0xC138_FD07;
pub const DM_TABLE_LOAD: u32 = 0xC138_FD09;
pub const DM_TABLE_CLEAR: u32 = 0xC138_FD0A;
pub const DM_TABLE_STATUS: u32 = 0xC138_FD0C;

const DM_IOCTL_HDR_SIZE: usize = 312;
const DM_READONLY_FLAG: u32 = 1 << 0;
const DM_SUSPEND_FLAG: u32 = 1 << 1;
const DM_ACTIVE_PRESENT_FLAG: u32 = 1 << 5;
const DM_STATUS_TABLE_FLAG: u32 = 1 << 4;
const DM_INACTIVE_PRESENT_FLAG: u32 = 1 << 6;
const DM_BUFFER_FULL_FLAG: u32 = 1 << 8;
/// Linux `<linux/dm-ioctl.h>`: `DM_QUERY_INACTIVE_TABLE_FLAG = (1 << 12)`.
const DM_QUERY_INACTIVE_TABLE_FLAG: u32 = 1 << 12;

/// Serializes DM device creation/publication against concurrent removal across
/// `GLOBAL_DM_REGISTRY`, `block`, and `devfs`.
static DM_LIFECYCLE_LOCK: spin::Mutex<()> = spin::Mutex::new(());

// Linux x86-64 `struct dm_ioctl` exact field offsets (verified against <linux/dm-ioctl.h>):
//   0: version[3] (12 bytes)
//  12: data_size (u32)
//  16: data_start (u32)
//  20: target_count (u32)
//  24: open_count (i32)
//  28: flags (u32)
//  32: event_nr (u32)
//  36: padding (u32)
//  40: dev (u64)
//  48: name[128]
// 176: uuid[129]
const DM_OFF_DATA_SIZE: usize = 12;
const DM_OFF_DATA_START: usize = 16;
const DM_OFF_TARGET_COUNT: usize = 20;
const DM_OFF_OPEN_COUNT: usize = 24;
const DM_OFF_FLAGS: usize = 28;
const DM_OFF_DEV: usize = 40;

fn dm_cstr(slice: &[u8]) -> &str {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    core::str::from_utf8(&slice[..end]).unwrap_or("")
}

#[inline]
fn dm_zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusively borrowed byte in `buf`.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[derive(Debug, PartialEq, Eq)]
struct ZeroizingDmBuf<const N: usize>([u8; N]);

impl<const N: usize> ZeroizingDmBuf<N> {
    const fn zeroed() -> Self {
        Self([0u8; N])
    }
}

impl<const N: usize> core::ops::Deref for ZeroizingDmBuf<N> {
    type Target = [u8; N];
    fn deref(&self) -> &[u8; N] {
        &self.0
    }
}

impl<const N: usize> Drop for ZeroizingDmBuf<N> {
    fn drop(&mut self) {
        dm_zeroize_bytes(&mut self.0);
    }
}

fn decode_hex_key_32(hex: &str) -> Result<ZeroizingDmBuf<32>, SyscallError> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(SyscallError::EINVAL);
    }
    let hex_nibble = |b: u8| -> Result<u8, SyscallError> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(SyscallError::EINVAL),
        }
    };
    let mut key = ZeroizingDmBuf::<32>::zeroed();
    for (i, slot) in key.0.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(key)
}

fn decode_dm_crypt_key(
    cipher: block::dm::DmCryptCipher,
    hex: &str,
) -> Result<(ZeroizingDmBuf<64>, u8), SyscallError> {
    let bytes = hex.as_bytes();
    if (bytes.len() & 1) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let key_bytes = bytes.len() / 2;
    if !cipher.accepts_key_len(key_bytes) || key_bytes > 64 {
        return Err(SyscallError::EINVAL);
    }
    let hex_nibble = |b: u8| -> Result<u8, SyscallError> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(SyscallError::EINVAL),
        }
    };
    let mut key = ZeroizingDmBuf::<64>::zeroed();
    for (i, slot) in key.0[..key_bytes].iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok((key, key_bytes as u8))
}

fn resolve_dm_backing_device(
    dev_tok: &str,
) -> Result<alloc::sync::Arc<dyn block::BlockDevice>, SyscallError> {
    if !dev_tok.contains('/') {
        if let Some((maj_s, min_s)) = dev_tok.split_once(':') {
            let maj: u32 = maj_s.parse().map_err(|_| SyscallError::EINVAL)?;
            let min: u32 = min_s.parse().map_err(|_| SyscallError::EINVAL)?;
            return block::get_device_by_major_minor(maj, min).ok_or(SyscallError::ENOENT);
        }
    }
    if let Some(dm_name) = dev_tok.strip_prefix("/dev/mapper/") {
        let dev_name = block::dm::GLOBAL_DM_REGISTRY
            .lock()
            .try_dev_name_for(dm_name)
            .map_err(|_| SyscallError::ENOMEM)?
            .ok_or(SyscallError::ENOENT)?;
        return block::get_device(&dev_name).ok_or(SyscallError::ENOENT);
    }
    let dev_short = dev_tok.strip_prefix("/dev/").unwrap_or(dev_tok);
    block::get_device(dev_short).ok_or(SyscallError::ENOENT)
}

fn encode_dm_table_status_record(
    sp: &block::dm::DmTargetSpecInfo,
    next_off: u32,
    rec: &mut [u8; 384],
) -> Option<usize> {
    let param_bytes = sp.params.as_bytes();
    let rec_len = (40 + param_bytes.len() + 1 + 7) & !7;
    if rec_len > rec.len() {
        return None;
    }
    rec[..rec_len].fill(0);
    put_u64(rec, 0, sp.sector_start_512);
    put_u64(rec, 8, sp.length_512);
    put_u32(rec, 16, 0);
    put_u32(rec, 20, next_off);
    let tt = sp.target_type.as_bytes();
    let tlen = tt.len().min(15);
    rec[24..24 + tlen].copy_from_slice(&tt[..tlen]);
    rec[40..40 + param_bytes.len()].copy_from_slice(param_bytes);
    Some(rec_len)
}

struct ParsedDmCryptParams {
    cipher: block::dm::DmCryptCipher,
    key: ZeroizingDmBuf<64>,
    key_len: u8,
    iv_offset: u64,
    target: alloc::sync::Arc<dyn block::BlockDevice>,
    loop_gen: Option<u64>,
    backing_start_512: u64,
}

fn parse_dm_crypt_params(params: &str) -> Result<ParsedDmCryptParams, SyscallError> {
    // params: "<cipher> <64-or-128-hex-key> <iv_offset> <dev> <start_sector>"
    let mut parts = params.split_whitespace();
    let cipher_str = parts.next().ok_or(SyscallError::EINVAL)?;
    let cipher = block::dm::DmCryptCipher::parse(cipher_str).ok_or(SyscallError::EOPNOTSUPP)?;
    let key_str = parts.next().ok_or(SyscallError::EINVAL)?;
    let (key, key_len) = decode_dm_crypt_key(cipher, key_str)?;
    let iv_offset: u64 = parts
        .next()
        .ok_or(SyscallError::EINVAL)?
        .parse()
        .map_err(|_| SyscallError::EINVAL)?;
    let dev_tok = parts.next().ok_or(SyscallError::EINVAL)?;
    let backing_start_512: u64 = parts
        .next()
        .ok_or(SyscallError::EINVAL)?
        .parse()
        .map_err(|_| SyscallError::EINVAL)?;
    if parts.next().is_some() {
        return Err(SyscallError::EINVAL);
    }
    let target = resolve_dm_backing_device(dev_tok)?;
    let loop_gen = crate::loopdev::loop_binding_generation(&target);
    let tssz = target.sector_size();
    if tssz < block::DEFAULT_SECTOR_SIZE || !tssz.is_power_of_two() {
        return Err(SyscallError::EINVAL);
    }
    Ok(ParsedDmCryptParams {
        cipher,
        key,
        key_len,
        iv_offset,
        target,
        loop_gen,
        backing_start_512,
    })
}

fn fill_dm_hdr_status(
    hdr: &mut [u8; DM_IOCTL_HDR_SIZE],
    info: &block::dm::DmSlotInfo,
    query_inactive: bool,
) {
    // version = 4.48.0
    put_u32(hdr, 0, 4);
    put_u32(hdr, 4, 48);
    put_u32(hdr, 8, 0);
    // target_count at offset 20 (matches requested active vs inactive table)
    let target_count = if query_inactive {
        info.inactive_targets
    } else {
        info.active_targets
    };
    put_u32(hdr, DM_OFF_TARGET_COUNT, target_count);
    // open_count at offset 24
    put_u32(hdr, DM_OFF_OPEN_COUNT, info.open_count);
    // flags at offset 28
    let mut flags = 0u32;
    if info.read_only {
        flags |= DM_READONLY_FLAG;
    }
    if info.suspended {
        flags |= DM_SUSPEND_FLAG;
    }
    if query_inactive {
        flags |= DM_QUERY_INACTIVE_TABLE_FLAG;
    }
    if info.active_targets > 0 {
        flags |= DM_ACTIVE_PRESENT_FLAG;
    }
    if info.inactive_targets > 0 {
        flags |= DM_INACTIVE_PRESENT_FLAG;
    }
    put_u32(hdr, DM_OFF_FLAGS, flags);
    // dev (u64 at offset 40): Linux new_encode_dev(253, minor), matching devfs stat.rdev.
    let rdev = crate::devfs::make_dev(block::dm::DM_DEV_MAJOR, info.minor) as u64;
    put_u64(hdr, DM_OFF_DEV, rdev);
}

// lint-fallible-fn: BOUNDED(Linux DM ioctl header <= 312B, targets <= DM_MAX_TARGETS)
fn dispatch_dm_control_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut hdr = [0u8; DM_IOCTL_HDR_SIZE];
    copy_from_user_safe(&mut hdr, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
    // Version is always reported back as 4.48.0.
    put_u32(&mut hdr, 0, 4);
    put_u32(&mut hdr, 4, 48);
    put_u32(&mut hdr, 8, 0);

    match cmd {
        DM_VERSION => {
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_DEV_CREATE => {
            require_dev_admin()?;
            let _lifecycle = DM_LIFECYCLE_LOCK.lock();
            let name = dm_cstr(&hdr[48..176]);
            // Insert slot in unpublished `creating` state so concurrent lookup,
            // status, table-load, and removal operations cannot observe a
            // half-registered device before both block and devfs registrations succeed.
            let (info, dm_dev) = block::dm::GLOBAL_DM_REGISTRY
                .lock()
                .create_pending(name)
                .map_err(|e| match e {
                    block::BlockError::Busy => SyscallError::EBUSY,
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    _ => SyscallError::EINVAL,
                })?;
            let blk_arc: alloc::sync::Arc<dyn block::BlockDevice> =
                alloc::sync::Arc::clone(&dm_dev) as alloc::sync::Arc<dyn block::BlockDevice>;
            if block::register_device(alloc::sync::Arc::clone(&blk_arc)).is_err() {
                let rolled = block::dm::GLOBAL_DM_REGISTRY
                    .lock()
                    .rollback_created(name, &dm_dev);
                drop(rolled);
                return Err(SyscallError::ENOMEM);
            }
            if crate::register_block_device(&info.dev_name, blk_arc).is_err() {
                let _ = block::unregister_device(&info.dev_name);
                let rolled = block::dm::GLOBAL_DM_REGISTRY
                    .lock()
                    .rollback_created(name, &dm_dev);
                drop(rolled);
                return Err(SyscallError::ENOMEM);
            }
            let _ = block::dm::GLOBAL_DM_REGISTRY
                .lock()
                .publish_created(name, &dm_dev);
            fill_dm_hdr_status(&mut hdr, &info, false);
            drop(_lifecycle);
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_DEV_REMOVE => {
            require_dev_admin()?;
            let name = dm_cstr(&hdr[48..176]);
            // Two-phase removal: serialize reservation with `DM_DEV_CREATE` under
            // `DM_LIFECYCLE_LOCK`, release ALL locks (including `DM_LIFECYCLE_LOCK`)
            // across `drain()`, then reacquire `DM_LIFECYCLE_LOCK` to finalize and
            // unregister ONLY if the identity-matched slot was removed.
            let reservation = {
                let _lifecycle = DM_LIFECYCLE_LOCK.lock();
                block::dm::registry_reserve_removal(name).map_err(|e| match e {
                    block::BlockError::Busy => SyscallError::EBUSY,
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    _ => SyscallError::ENOENT,
                })?
            };
            let drained = reservation.drain();
            let retired = {
                let _lifecycle = DM_LIFECYCLE_LOCK.lock();
                let (removed_dev_name, retired) = block::dm::registry_finalize_removal(drained);
                if let Some(dev_name) = removed_dev_name {
                    let _ = crate::unregister_block_device(&dev_name);
                    let _ = block::unregister_device(&dev_name);
                }
                retired
            };
            drop(retired);
            crate::loopdev::retry_pending_autoclears();
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_REMOVE_ALL => {
            require_dev_admin()?;
            // Repeatedly reserve eligible leaf devices under `DM_LIFECYCLE_LOCK`,
            // drain outside all locks, finalize + unregister if identity-matched,
            // and drop retired tables so lower DM devices become eligible on
            // subsequent passes without stalling unrelated traffic.
            loop {
                let reservation = {
                    let _lifecycle = DM_LIFECYCLE_LOCK.lock();
                    block::dm::registry_reserve_next_removable().map_err(|e| match e {
                        block::BlockError::NoMem => SyscallError::ENOMEM,
                        _ => SyscallError::EIO,
                    })?
                };
                let Some(reservation) = reservation else {
                    break;
                };
                let drained = reservation.drain();
                let retired = {
                    let _lifecycle = DM_LIFECYCLE_LOCK.lock();
                    let (removed_dev_name, retired) = block::dm::registry_finalize_removal(drained);
                    if let Some(dev_name) = removed_dev_name {
                        let _ = crate::unregister_block_device(&dev_name);
                        let _ = block::unregister_device(&dev_name);
                    }
                    retired
                };
                drop(retired);
                crate::loopdev::retry_pending_autoclears();
            }
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_DEV_SUSPEND => {
            require_dev_admin()?;
            let name = dm_cstr(&hdr[48..176]);
            let suspend = (get_u32(&hdr, DM_OFF_FLAGS) & DM_SUSPEND_FLAG) != 0;
            let (info, retired_any) = block::dm::registry_set_suspended_with_retired(name, suspend)
                .map_err(|e| match e {
                    block::BlockError::NotFound => SyscallError::ENOENT,
                    block::BlockError::Busy | block::BlockError::Suspended => SyscallError::EBUSY,
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    block::BlockError::ReadOnly => SyscallError::EROFS,
                    block::BlockError::NotSupported => SyscallError::EOPNOTSUPP,
                    block::BlockError::Io => SyscallError::EIO,
                    _ => SyscallError::EINVAL,
                })?;
            if retired_any {
                crate::loopdev::retry_pending_autoclears();
            }
            fill_dm_hdr_status(&mut hdr, &info, false);
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_TABLE_CLEAR => {
            require_dev_admin()?;
            let name = dm_cstr(&hdr[48..176]);
            let (info, retired_any) =
                block::dm::registry_clear_table_with_retired(name).map_err(|e| match e {
                    block::BlockError::NotFound => SyscallError::ENOENT,
                    block::BlockError::Busy => SyscallError::EBUSY,
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    _ => SyscallError::EINVAL,
                })?;
            if retired_any {
                crate::loopdev::retry_pending_autoclears();
            }
            fill_dm_hdr_status(&mut hdr, &info, false);
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_DEV_STATUS => {
            let name = dm_cstr(&hdr[48..176]);
            let query_inactive = (get_u32(&hdr, DM_OFF_FLAGS) & DM_QUERY_INACTIVE_TABLE_FLAG) != 0;
            let info = block::dm::GLOBAL_DM_REGISTRY
                .lock()
                .status_for(name, query_inactive)
                .map_err(|e| match e {
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    _ => SyscallError::ENOENT,
                })?;
            fill_dm_hdr_status(&mut hdr, &info, query_inactive);
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_TABLE_STATUS => {
            let name = dm_cstr(&hdr[48..176]);
            let hdr_flags = get_u32(&hdr, DM_OFF_FLAGS);
            let query_inactive = (hdr_flags & DM_QUERY_INACTIVE_TABLE_FLAG) != 0;
            let want_table = (hdr_flags & DM_STATUS_TABLE_FLAG) != 0;
            let (info, specs) = block::dm::registry_table_status(name, query_inactive, want_table)
                .map_err(|e| match e {
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    _ => SyscallError::ENOENT,
                })?;
            let data_size = get_u32(&hdr, DM_OFF_DATA_SIZE) as usize;
            let data_start = (get_u32(&hdr, DM_OFF_DATA_START) as usize).max(DM_IOCTL_HDR_SIZE);
            fill_dm_hdr_status(&mut hdr, &info, query_inactive);
            let mut buffer_full = false;
            if !specs.is_empty() {
                let mut cursor = data_start;
                for (i, sp) in specs.iter().enumerate() {
                    let param_bytes = sp.params.as_bytes();
                    let rec_len = (40 + param_bytes.len() + 1 + 7) & !7;
                    if data_size < cursor.saturating_add(rec_len) {
                        buffer_full = true;
                        break;
                    }
                    let mut rec = [0u8; 384];
                    // Linux dm_target_spec.next is the cumulative offset from `data_start`
                    // (the start of the first record) to the next record, or 0 for the final record.
                    let next_off = if i + 1 < specs.len() {
                        (cursor - data_start + rec_len) as u32
                    } else {
                        0
                    };
                    let Some(encoded_len) = encode_dm_table_status_record(sp, next_off, &mut rec)
                    else {
                        buffer_full = true;
                        break;
                    };
                    let dst_addr = (arg as usize)
                        .checked_add(cursor)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_to_user_safe(dst_addr as *mut u8, &rec[..encoded_len])
                        .map_err(|_| SyscallError::EFAULT)?;
                    cursor += encoded_len;
                }
            }
            if buffer_full {
                let cur_flags = get_u32(&hdr, DM_OFF_FLAGS);
                put_u32(&mut hdr, DM_OFF_FLAGS, cur_flags | DM_BUFFER_FULL_FLAG);
            }
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_LIST_DEVICES => {
            let list = block::dm::GLOBAL_DM_REGISTRY
                .lock()
                .try_list()
                .map_err(|_| SyscallError::ENOMEM)?;
            let data_size = get_u32(&hdr, DM_OFF_DATA_SIZE) as usize;
            let data_start = (get_u32(&hdr, DM_OFF_DATA_START) as usize).max(DM_IOCTL_HDR_SIZE);
            let mut buffer_full = false;
            if !list.is_empty() {
                if data_size <= data_start {
                    buffer_full = true;
                } else {
                    let mut cursor = data_start;
                    for (i, item) in list.iter().enumerate() {
                        let name_bytes = item.name.as_bytes();
                        let entry_len = (12 + name_bytes.len() + 1 + 7) & !7;
                        let mut entry = [0u8; 160];
                        if entry_len > entry.len() || cursor.saturating_add(entry_len) > data_size {
                            buffer_full = true;
                            break;
                        }
                        let rdev =
                            crate::devfs::make_dev(block::dm::DM_DEV_MAJOR, item.minor) as u64;
                        put_u64(&mut entry, 0, rdev);
                        let next_off = if i + 1 < list.len() {
                            entry_len as u32
                        } else {
                            0
                        };
                        put_u32(&mut entry, 8, next_off);
                        let copy_n = name_bytes.len().min(127);
                        entry[12..12 + copy_n].copy_from_slice(&name_bytes[..copy_n]);
                        let dst_addr = (arg as usize)
                            .checked_add(cursor)
                            .ok_or(SyscallError::EFAULT)?;
                        copy_to_user_safe(dst_addr as *mut u8, &entry[..entry_len])
                            .map_err(|_| SyscallError::EFAULT)?;
                        cursor += entry_len;
                    }
                }
            }
            if buffer_full {
                let cur_flags = get_u32(&hdr, DM_OFF_FLAGS);
                put_u32(&mut hdr, DM_OFF_FLAGS, cur_flags | DM_BUFFER_FULL_FLAG);
            }
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        DM_TABLE_LOAD => {
            require_dev_admin()?;
            let name = dm_cstr(&hdr[48..176]);
            // Resolve and pin the exact destination `Arc<DmDevice>` BEFORE private
            // preparation so concurrent remove+recreate of the same logical name
            // cannot silently publish this table onto a brand-new device instance.
            let dest_device =
                block::dm::registry_lookup_device(name).map_err(|_| SyscallError::ENOENT)?;
            let raw_data_size = get_u32(&hdr, DM_OFF_DATA_SIZE) as usize;
            let data_start = get_u32(&hdr, DM_OFF_DATA_START) as usize;
            let target_count = get_u32(&hdr, DM_OFF_TARGET_COUNT) as usize;
            let read_only = (get_u32(&hdr, DM_OFF_FLAGS) & DM_READONLY_FLAG) != 0;
            if data_start < DM_IOCTL_HDR_SIZE
                || raw_data_size < data_start
                || raw_data_size > 64 * 1024
                || target_count == 0
                || target_count > block::dm::DM_MAX_TARGETS
            {
                return Err(SyscallError::EINVAL);
            }
            let data_size = raw_data_size;
            // Linux dm_target_spec always expresses sector_start, length, and backing
            // start_sector in 512-byte sectors. Validate strict u64 parsing and convert
            // cleanly when backing devices use >512-byte logical sectors (e.g. 4 KiB NVMe).
            struct ParsedTarget {
                logical_start_512: u64,
                sector_count_512: u64,
                backing_start_512: u64,
                kind_tag: u8,
                target: Option<alloc::sync::Arc<dyn block::BlockDevice>>,
                loop_gen: Option<u64>,
                cipher: block::dm::DmCryptCipher,
                key: ZeroizingDmBuf<64>,
                key_len: u8,
                iv_offset: u64,
            }
            let mut parsed = alloc::vec::Vec::new();
            parsed
                .try_reserve_exact(target_count)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut off = data_start;
            let mut common_sector_size: Option<u32> = None;
            for target_idx in 0..target_count {
                // struct dm_target_spec (40 bytes): sector_start(8), length(8), status(4), next(4), target_type[16]
                let spec_end = off.checked_add(40).ok_or(SyscallError::EINVAL)?;
                if spec_end > data_size {
                    return Err(SyscallError::EINVAL);
                }
                let mut spec = [0u8; 40];
                let spec_addr = (arg as usize)
                    .checked_add(off)
                    .ok_or(SyscallError::EFAULT)?;
                copy_from_user_safe(&mut spec, spec_addr as *const u8)
                    .map_err(|_| SyscallError::EFAULT)?;
                let logical_start_512 = get_u64(&spec, 0);
                let sector_count_512 = get_u64(&spec, 8);
                let next_field = get_u32(&spec, 20) as usize;
                let ttype = dm_cstr(&spec[24..40]);

                let is_last = target_idx + 1 == target_count;
                let next_abs = if is_last {
                    data_size
                } else {
                    if next_field == 0 {
                        return Err(SyscallError::EINVAL);
                    }
                    // Linux DM_TABLE_LOAD ABI defines dm_target_spec.next relative to
                    // the start of the current target record (`off`).
                    let abs = off.checked_add(next_field).ok_or(SyscallError::EINVAL)?;
                    if abs <= spec_end || abs > data_size {
                        return Err(SyscallError::EINVAL);
                    }
                    abs
                };
                let params_avail = next_abs - spec_end;
                let copy_len = params_avail.min(384);
                let mut params_buf = ZeroizingDmBuf::<384>::zeroed();
                if copy_len > 0 {
                    let params_addr = (arg as usize)
                        .checked_add(spec_end)
                        .ok_or(SyscallError::EFAULT)?;
                    copy_from_user_safe(&mut params_buf.0[..copy_len], params_addr as *const u8)
                        .map_err(|_| SyscallError::EFAULT)?;
                }
                // Allow trailing unused buffer space/padding as long as the parameter
                // string itself is NUL-terminated within the 384-byte limit.
                if params_avail > 384 && !params_buf.0[..copy_len].contains(&0) {
                    return Err(SyscallError::EINVAL);
                }
                let params = dm_cstr(&params_buf.0[..copy_len]);

                let item = match ttype {
                    "zero" => ParsedTarget {
                        logical_start_512,
                        sector_count_512,
                        backing_start_512: 0,
                        kind_tag: 0,
                        target: None,
                        loop_gen: None,
                        cipher: block::dm::DmCryptCipher::AesXtsPlain64,
                        key: ZeroizingDmBuf::zeroed(),
                        key_len: 0,
                        iv_offset: 0,
                    },
                    "error" => ParsedTarget {
                        logical_start_512,
                        sector_count_512,
                        backing_start_512: 0,
                        kind_tag: 1,
                        target: None,
                        loop_gen: None,
                        cipher: block::dm::DmCryptCipher::AesXtsPlain64,
                        key: ZeroizingDmBuf::zeroed(),
                        key_len: 0,
                        iv_offset: 0,
                    },
                    "linear" => {
                        let mut parts = params.split_whitespace();
                        let dev_tok = parts.next().ok_or(SyscallError::EINVAL)?;
                        let start_sec_512: u64 = parts
                            .next()
                            .ok_or(SyscallError::EINVAL)?
                            .parse()
                            .map_err(|_| SyscallError::EINVAL)?;
                        if parts.next().is_some() {
                            return Err(SyscallError::EINVAL);
                        }
                        let target = resolve_dm_backing_device(dev_tok)?;
                        let loop_gen = crate::loopdev::loop_binding_generation(&target);
                        let tssz = target.sector_size();
                        if tssz < block::DEFAULT_SECTOR_SIZE || !tssz.is_power_of_two() {
                            return Err(SyscallError::EINVAL);
                        }
                        if let Some(prev) = common_sector_size {
                            if prev != tssz {
                                return Err(SyscallError::EINVAL);
                            }
                        } else {
                            common_sector_size = Some(tssz);
                        }
                        ParsedTarget {
                            logical_start_512,
                            sector_count_512,
                            backing_start_512: start_sec_512,
                            kind_tag: 2,
                            target: Some(target),
                            loop_gen,
                            cipher: block::dm::DmCryptCipher::AesXtsPlain64,
                            key: ZeroizingDmBuf::zeroed(),
                            key_len: 0,
                            iv_offset: 0,
                        }
                    }
                    "crypt" => {
                        let parsed_crypt = parse_dm_crypt_params(params)?;
                        let tssz = parsed_crypt.target.sector_size();
                        if let Some(prev) = common_sector_size {
                            if prev != tssz {
                                return Err(SyscallError::EINVAL);
                            }
                        } else {
                            common_sector_size = Some(tssz);
                        }
                        ParsedTarget {
                            logical_start_512,
                            sector_count_512,
                            backing_start_512: parsed_crypt.backing_start_512,
                            kind_tag: 3,
                            target: Some(parsed_crypt.target),
                            loop_gen: parsed_crypt.loop_gen,
                            cipher: parsed_crypt.cipher,
                            key: parsed_crypt.key,
                            key_len: parsed_crypt.key_len,
                            iv_offset: parsed_crypt.iv_offset,
                        }
                    }
                    _ => return Err(SyscallError::EINVAL),
                };
                parsed.push(item);
                off = next_abs;
            }
            if parsed.len() != target_count {
                return Err(SyscallError::EINVAL);
            }

            let sector_size = common_sector_size.unwrap_or(block::DEFAULT_SECTOR_SIZE);
            let factor = (sector_size / block::DEFAULT_SECTOR_SIZE) as u64;
            let mut entries = alloc::vec::Vec::new();
            entries
                .try_reserve_exact(parsed.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            let mut loop_gens: alloc::vec::Vec<(usize, u64)> = alloc::vec::Vec::new();
            loop_gens
                .try_reserve_exact(parsed.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            for item in &mut parsed {
                if (item.logical_start_512 % factor) != 0
                    || (item.sector_count_512 % factor) != 0
                    || (item.backing_start_512 % factor) != 0
                {
                    return Err(SyscallError::EINVAL);
                }
                let kind = match item.kind_tag {
                    0 => block::dm::DmTargetKind::Zero,
                    1 => block::dm::DmTargetKind::Error,
                    2 => {
                        let target = item.target.take().ok_or(SyscallError::EINVAL)?;
                        if let Some(gen) = item.loop_gen {
                            let ptr = alloc::sync::Arc::as_ptr(&target) as *const () as usize;
                            // lint-fallible: PREALLOCATED(try_reserve_exact(parsed.len()) above)
                            loop_gens.push((ptr, gen));
                        }
                        block::dm::DmTargetKind::Linear {
                            target,
                            start_sector: item.backing_start_512 / factor,
                        }
                    }
                    _ => {
                        let target = item.target.take().ok_or(SyscallError::EINVAL)?;
                        if let Some(gen) = item.loop_gen {
                            let ptr = alloc::sync::Arc::as_ptr(&target) as *const () as usize;
                            // lint-fallible: PREALLOCATED(try_reserve_exact(parsed.len()) above)
                            loop_gens.push((ptr, gen));
                        }
                        let crypt_key = match item.key_len {
                            32 => {
                                let mut raw = [0u8; 32];
                                raw.copy_from_slice(&item.key.0[..32]);
                                block::dm::DmCryptKey::Aes128Xts(raw)
                            }
                            64 => block::dm::DmCryptKey::Aes256Xts(item.key.0),
                            _ => return Err(SyscallError::EINVAL),
                        };
                        block::dm::DmTargetKind::Crypt {
                            target,
                            start_sector: item.backing_start_512 / factor,
                            cipher: item.cipher,
                            key: crypt_key,
                            iv_offset: item.iv_offset,
                        }
                    }
                };
                entries.push(block::dm::DmTableEntry {
                    logical_start: item.logical_start_512 / factor,
                    sector_count: item.sector_count_512 / factor,
                    kind,
                });
            }
            // Drop `parsed` in-place so `ZeroizingDmBuf::drop` wipes every original
            // heap slot before preparing the table.
            drop(parsed);

            // Prepare validated table and expand any AES-128-XTS key schedules
            // privately BEFORE acquiring `BLOCK_RESCAN_LOCK` or DM graph locks.
            let prepared = block::dm::DmPreparedTable::try_prepare(sector_size, read_only, entries)
                .map_err(|e| match e {
                    block::BlockError::NoMem => SyscallError::ENOMEM,
                    block::BlockError::Busy => SyscallError::EBUSY,
                    _ => SyscallError::EINVAL,
                })?;

            // Serialize with `O_EXCL` / `BLKRRPART`, reject mounted/exclusive targets
            // AND indirect loop->filesystem->DM cycles, then commit atomically.
            // Both displaced and rejected tables are dropped strictly OUTSIDE
            // `BLOCK_RESCAN_LOCK` and all DM locks.
            let commit_res = {
                let _rescan_guard = crate::loopdev::lock_block_rescan();
                let mut precheck_err = None;
                for target in prepared.backing_devices() {
                    // Revalidate live block-registry identity under `BLOCK_RESCAN_LOCK`
                    // so concurrently unregistered or replaced partition/loop objects
                    // cannot be published from a privately prepared table.
                    if target.as_dm_device().is_none() {
                        let live_match = block::get_device(target.name()).is_some_and(|live| {
                            core::ptr::eq(
                                alloc::sync::Arc::as_ptr(&live) as *const (),
                                alloc::sync::Arc::as_ptr(target) as *const (),
                            )
                        });
                        if !live_match {
                            precheck_err = Some(SyscallError::ENOENT);
                            break;
                        }
                    }
                    let target_key = alloc::sync::Arc::as_ptr(target) as *const () as usize;
                    if let Some(&(_, expected_gen)) =
                        loop_gens.iter().find(|&&(ptr, _)| ptr == target_key)
                    {
                        if crate::loopdev::loop_binding_generation(target) != Some(expected_gen) {
                            precheck_err = Some(SyscallError::EBUSY);
                            break;
                        }
                    }
                    if crate::ext2::BlockMountLease::is_tree_mounted(target_key) {
                        precheck_err = Some(SyscallError::EBUSY);
                        break;
                    }
                    if let Some(parent) = target.parent_name().and_then(block::get_device) {
                        let parent_key = alloc::sync::Arc::as_ptr(&parent) as *const () as usize;
                        // Allow mapping an unmounted sibling partition while another
                        // partition on the same disk is mounted, while still blocking
                        // when the whole disk itself is mounted or exclusively claimed.
                        if crate::ext2::BlockMountLease::is_device_mounted(parent_key) {
                            precheck_err = Some(SyscallError::EBUSY);
                            break;
                        }
                    }
                    match crate::loopdev::target_depends_on_dm_via_loop(target, &dest_device) {
                        Ok(true) => {
                            precheck_err = Some(SyscallError::ELOOP);
                            break;
                        }
                        Ok(false) => {}
                        Err(_) => {
                            precheck_err = Some(SyscallError::ENOMEM);
                            break;
                        }
                    }
                }
                if let Some(err) = precheck_err {
                    Err((err, Some(prepared)))
                } else {
                    match block::dm::registry_commit_prepared_table(name, &dest_device, prepared) {
                        Ok((info, retired)) => Ok((info, retired)),
                        Err((e, rejected)) => {
                            let syserr = match e {
                                block::BlockError::NotFound => SyscallError::ENOENT,
                                block::BlockError::Busy => SyscallError::EBUSY,
                                block::BlockError::NoMem => SyscallError::ENOMEM,
                                block::BlockError::ReadOnly => SyscallError::EROFS,
                                _ => SyscallError::EINVAL,
                            };
                            Err((syserr, Some(rejected)))
                        }
                    }
                }
            };
            let info = match commit_res {
                Ok((info, retired)) => {
                    let retired_any = retired.has_tables();
                    drop(retired);
                    if retired_any {
                        crate::loopdev::retry_pending_autoclears();
                    }
                    info
                }
                Err((err, rejected)) => {
                    drop(rejected);
                    crate::loopdev::retry_pending_autoclears();
                    return Err(err);
                }
            };

            fill_dm_hdr_status(&mut hdr, &info, false);
            copy_to_user_safe(arg as *mut u8, &hdr).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

// ============================================================================
// `/dev/rtc0` Linux RTC ioctls & `/dev/watchdog` WDIOC ioctls
// ============================================================================

pub const RTC_ALM_SET: u32 = 0x4024_7007;
pub const RTC_ALM_READ: u32 = 0x8024_7008;
pub const RTC_RD_TIME: u32 = 0x8024_7009;
pub const RTC_SET_TIME: u32 = 0x4024_700A;

pub const WDIOC_GETSUPPORT: u32 = 0x8028_5700;
pub const WDIOC_SETOPTIONS: u32 = 0x8004_5704;
pub const WDIOC_KEEPALIVE: u32 = 0x8004_5705;
pub const WDIOC_SETTIMEOUT: u32 = 0xC004_5706;
pub const WDIOC_GETTIMEOUT: u32 = 0x8004_5707;

fn encode_rtc_time(dt: drivers::bus::RtcDateTime) -> [u8; 36] {
    // struct rtc_time { int tm_sec, tm_min, tm_hour, tm_mday, tm_mon(0..11), tm_year(year-1900), tm_wday, tm_yday, tm_isdst; }
    let mut out = [0u8; 36];
    put_u32(&mut out, 0, dt.second as u32);
    put_u32(&mut out, 4, dt.minute as u32);
    put_u32(&mut out, 8, dt.hour as u32);
    put_u32(&mut out, 12, dt.day as u32);
    put_u32(&mut out, 16, dt.month.saturating_sub(1) as u32);
    put_u32(&mut out, 20, dt.year.saturating_sub(1900) as u32);
    out
}

fn decode_rtc_time(raw: &[u8; 36]) -> Result<drivers::bus::RtcDateTime, SyscallError> {
    let second = u8::try_from(get_u32(raw, 0)).map_err(|_| SyscallError::EINVAL)?;
    let minute = u8::try_from(get_u32(raw, 4)).map_err(|_| SyscallError::EINVAL)?;
    let hour = u8::try_from(get_u32(raw, 8)).map_err(|_| SyscallError::EINVAL)?;
    let day = u8::try_from(get_u32(raw, 12)).map_err(|_| SyscallError::EINVAL)?;
    let month_raw = u8::try_from(get_u32(raw, 16)).map_err(|_| SyscallError::EINVAL)?;
    let month = month_raw.checked_add(1).ok_or(SyscallError::EINVAL)?;
    let year_raw = u16::try_from(get_u32(raw, 20)).map_err(|_| SyscallError::EINVAL)?;
    let year = year_raw.checked_add(1900).ok_or(SyscallError::EINVAL)?;
    Ok(drivers::bus::RtcDateTime {
        second,
        minute,
        hour,
        day,
        month,
        year,
    })
}

/// Decode `struct rtc_time` for `RTC_ALM_SET`, which per `rtc(4)` uses only
/// `tm_hour`, `tm_min`, and `tm_sec` while ignoring calendar date fields
/// (commonly passed as `-1` wildcards by userspace).
fn decode_rtc_alarm_time(raw: &[u8; 36]) -> Result<drivers::bus::RtcDateTime, SyscallError> {
    let second = u8::try_from(get_u32(raw, 0)).map_err(|_| SyscallError::EINVAL)?;
    let minute = u8::try_from(get_u32(raw, 4)).map_err(|_| SyscallError::EINVAL)?;
    let hour = u8::try_from(get_u32(raw, 8)).map_err(|_| SyscallError::EINVAL)?;
    let day = u8::try_from(get_u32(raw, 12)).unwrap_or(0);
    let month = u8::try_from(get_u32(raw, 16))
        .ok()
        .and_then(|m| m.checked_add(1))
        .unwrap_or(0);
    let year = u16::try_from(get_u32(raw, 20))
        .ok()
        .and_then(|y| y.checked_add(1900))
        .unwrap_or(0);
    Ok(drivers::bus::RtcDateTime {
        second,
        minute,
        hour,
        day,
        month,
        year,
    })
}

fn dispatch_rtc_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    match cmd {
        RTC_RD_TIME => {
            let dt = drivers::bus::read_live_cmos_rtc().ok_or(SyscallError::EIO)?;
            let raw = encode_rtc_time(dt);
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        RTC_SET_TIME => {
            require_rtc_time_admin()?;
            let mut raw = [0u8; 36];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let dt = decode_rtc_time(&raw)?;
            drivers::bus::set_rtc_time(dt).map_err(|_| SyscallError::EINVAL)?;
            Ok(0)
        }
        RTC_ALM_READ => {
            let raw = encode_rtc_time(drivers::bus::read_rtc_alarm());
            copy_to_user_safe(arg as *mut u8, &raw).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        RTC_ALM_SET => {
            require_dev_admin()?;
            let mut raw = [0u8; 36];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let dt = decode_rtc_alarm_time(&raw)?;
            drivers::bus::set_rtc_alarm(dt).map_err(|_| SyscallError::EINVAL)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

fn dispatch_watchdog_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    match cmd {
        WDIOC_GETSUPPORT => {
            // struct watchdog_info { u32 options, u32 firmware_version, u8 identity[32] } = 40 bytes
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut out = [0u8; 40];
            // WDIOF_SETTIMEOUT (0x0080) | WDIOF_MAGICCLOSE (0x0100) | WDIOF_KEEPALIVEPING (0x8000)
            put_u32(&mut out, 0, 0x8180);
            put_u32(&mut out, 4, 1);
            let ident = b"Nilix Hardware Watchdog";
            out[8..8 + ident.len()].copy_from_slice(ident);
            copy_to_user_safe(arg as *mut u8, &out).map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        WDIOC_KEEPALIVE => {
            require_dev_admin()?;
            drivers::bus::GLOBAL_HW_WATCHDOG.lock().ping();
            Ok(0)
        }
        WDIOC_SETTIMEOUT => {
            require_dev_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let secs = u32::from_le_bytes(raw);
            let ms = secs.saturating_mul(1_000);
            drivers::bus::GLOBAL_HW_WATCHDOG
                .lock()
                .set_timeout_ms(ms)
                .map_err(|_| SyscallError::EINVAL)?;
            copy_to_user_safe(arg as *mut u8, &secs.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        WDIOC_GETTIMEOUT => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let secs = drivers::bus::GLOBAL_HW_WATCHDOG.lock().timeout_ms / 1_000;
            copy_to_user_safe(arg as *mut u8, &secs.to_le_bytes())
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        WDIOC_SETOPTIONS => {
            require_dev_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            copy_from_user_safe(&mut raw, arg as *const u8).map_err(|_| SyscallError::EFAULT)?;
            let opts = u32::from_le_bytes(raw);
            let mut wdt = drivers::bus::GLOBAL_HW_WATCHDOG.lock();
            if (opts & 0x0001) != 0 {
                // WDIOS_DISABLECARD
                wdt.disable().map_err(|_| SyscallError::EBUSY)?;
            }
            if (opts & 0x0002) != 0 {
                // WDIOS_ENABLECARD
                wdt.enable();
            }
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_node_rejects_modesetting_before_user_copy() {
        use crate::traits::{FileSystem, PreparedFileHandle};
        use crate::types::OpenFlags;
        let _guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = crate::devfs::DevFs::new();
        let dri = fs.lookup(&fs.root_inode(), "dri").unwrap();
        let node = fs.lookup(&dri, "renderD128").unwrap();
        let prepared = PreparedFileHandle::try_new().unwrap().bind_filesystem(fs);
        let fd = node
            .open(OpenFlags::new(OpenFlags::O_RDWR), prepared)
            .unwrap();
        let handle = fd.as_any().downcast_ref::<FileHandle>().unwrap();
        for cmd in [
            DRM_IOCTL_MODE_CREATE_DUMB,
            DRM_IOCTL_MODE_ADDFB,
            DRM_IOCTL_MODE_ADDFB2,
            DRM_IOCTL_MODE_CREATEPROPBLOB,
            DRM_IOCTL_SET_MASTER,
            DRM_IOCTL_MODE_GETRESOURCES,
            u32::MAX,
        ] {
            assert_eq!(
                try_handle_dev_ioctl(handle, cmd, 0),
                Some(Err(SyscallError::EACCES))
            );
        }
        // A null pointer reaches argument validation for permitted operations.
        for cmd in [
            DRM_IOCTL_VERSION,
            DRM_IOCTL_GET_CAP,
            DRM_IOCTL_GEM_CLOSE,
            DRM_IOCTL_PRIME_HANDLE_TO_FD,
            DRM_IOCTL_PRIME_FD_TO_HANDLE,
        ] {
            assert_eq!(
                try_handle_dev_ioctl(handle, cmd, 0),
                Some(Err(SyscallError::EFAULT))
            );
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn prime_read_only_import_cannot_reexport_writable_on_card_or_render_node() {
        use crate::traits::{FileSystem, PreparedFileHandle};
        use crate::types::{FsError, OpenFlags};
        use drivers::drm_virtio_gpu as drm;

        let _guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = crate::manager::Vfs::new();
        let fs = vfs.install_test_devfs();
        let dri = fs.lookup(&fs.root_inode(), "dri").unwrap();
        let prepared = || {
            PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(fs.clone())
        };
        let open = |node: &str| {
            let fd = fs
                .lookup(&dri, node)
                .unwrap()
                .open(OpenFlags::new(OpenFlags::O_RDWR), prepared())
                .unwrap();
            let fh = fd.as_any().downcast_ref::<FileHandle>().unwrap();
            let (owner, _, _) = crate::devfs::drm_card_client_info(fh.inode().as_ref()).unwrap();
            (fd, owner)
        };
        let (_creator, exporter) = open("card0");
        let buf = drm::create_dumb_owned_global(exporter, 64, 16, 32).unwrap();
        let ro = drm_prime_handle_to_fd(&vfs, exporter, buf.handle, DRM_CLOEXEC).unwrap();
        let rw = drm_prime_handle_to_fd(&vfs, exporter, buf.handle, DRM_RDWR).unwrap();
        let ro_fh = ro.as_any().downcast_ref::<FileHandle>().unwrap();
        let rw_fh = rw.as_any().downcast_ref::<FileHandle>().unwrap();
        assert!(!ro_fh.flags().is_writable());
        assert!(rw_fh.flags().is_writable());
        assert_eq!(ro_fh.inode().write_at(0, &[1]), Err(FsError::PermDenied));
        assert_eq!(
            ro_fh
                .inode()
                .clone()
                .open(OpenFlags::new(OpenFlags::O_RDWR), prepared())
                .err(),
            Some(FsError::PermDenied)
        );
        // The open file description can be weaker than the DMA-BUF inode.
        let reopened = rw_fh
            .inode()
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDONLY), prepared())
            .unwrap();
        let reopened = reopened.as_any().downcast_ref::<FileHandle>().unwrap();

        for node in ["renderD128", "card0"] {
            let (_client, owner) = open(node);
            let handle = drm_prime_fd_to_handle(owner, ro_fh).unwrap();
            assert_eq!(drm_prime_fd_to_handle(owner, reopened), Ok(handle));
            assert_eq!(
                drm_prime_handle_to_fd(&vfs, owner, handle, DRM_RDWR | DRM_CLOEXEC).err(),
                Some(SyscallError::EACCES)
            );
            let reexport = drm_prime_handle_to_fd(&vfs, owner, handle, 0).unwrap();
            let reexport_fh = reexport.as_any().downcast_ref::<FileHandle>().unwrap();
            assert!(!reexport_fh.flags().is_writable());
            assert_eq!(
                reexport.pwrite_file(0, &[1]),
                Some(Err(SyscallError::EBADF))
            );
            assert_eq!(
                reexport.mmap_backing(true).err(),
                Some(SyscallError::EACCES)
            );
            let mapping = reexport.mmap_backing(false).unwrap();
            assert!(!mapping.is_writable());
            assert_eq!(
                mapping.try_on_shared_mmap_upgrade_writable(),
                Err(SyscallError::EACCES)
            );

            let writer = drm_prime_fd_to_handle(owner, rw_fh).unwrap();
            assert_ne!(writer, handle);
            let writable = drm_prime_handle_to_fd(&vfs, owner, writer, DRM_RDWR).unwrap();
            assert!(writable.mmap_backing(true).unwrap().is_writable());
            assert_eq!(writable.pwrite_file(0, &[0x73]), Some(Ok(1)));
            let mut pixel = [0];
            assert_eq!(reexport_fh.inode().read_at(0, &mut pixel), Ok(1));
            assert_eq!(pixel, [0x73]);
            assert_eq!(
                drm_prime_handle_to_fd(&vfs, owner, handle, DRM_RDWR).err(),
                Some(SyscallError::EACCES)
            );
        }
    }

    #[test]
    fn fb_var_and_fix_screeninfo_encoding() {
        let _guard = crate::HEAP_TEST_LOCK.lock();
        let fb = drivers::framebuffer::FramebufferSnapshot {
            width: 1024,
            height: 768,
            stride_bytes: 1024 * 4,
            bpp: 32,
            size: 1024 * 768 * 4,
            phys_base: 0x8000_0000,
            pixel_format: drivers::framebuffer::PixelFormat::Bgr,
        };
        let var = encode_fb_var_screeninfo(&fb);
        assert_eq!(get_u32(&var, 0), 1024);
        assert_eq!(get_u32(&var, 4), 768);
        assert_eq!(get_u32(&var, 24), 32);
        // Exact Linux x86_64 offsets: red=32, green=44, blue=56, transp=68 (BGR: r=16, g=8, b=0)
        assert_eq!(get_u32(&var, 32), 16);
        assert_eq!(get_u32(&var, 44), 8);
        assert_eq!(get_u32(&var, 56), 0);
        assert_eq!(get_u32(&var, 68), 24);
        let fix_admin = encode_fb_fix_screeninfo(&fb, true);
        assert_eq!(fix_admin.len(), 80);
        assert_eq!(&fix_admin[0..11], b"nilix-gopfb");
        assert_eq!(get_u64(&fix_admin, 16), 0x8000_0000);
        assert_eq!(get_u32(&fix_admin, 48), 1024 * 4);
        // P-10: non-admin FBIOGET_FSCREENINFO redacts physical smem_start to 0.
        let fix_unpriv = encode_fb_fix_screeninfo(&fb, false);
        assert_eq!(get_u64(&fix_unpriv, 16), 0);
        assert_eq!(get_u32(&fix_unpriv, 48), 1024 * 4);
        // P-10: mutating fbdev ioctls require a writable FD.
        assert_eq!(
            dispatch_fb_ioctl_with_writable(FBIOPUTCMAP, 0, false),
            Err(SyscallError::EBADF)
        );
        assert_eq!(
            dispatch_fb_ioctl_with_writable(FBIOPUT_VSCREENINFO, 0, false),
            Err(SyscallError::EBADF)
        );
        assert_eq!(
            dispatch_fb_ioctl_with_writable(FBIOPAN_DISPLAY, 0, false),
            Err(SyscallError::EBADF)
        );
        assert_eq!(
            dispatch_fb_ioctl_with_writable(FBIOBLANK, 0, false),
            Err(SyscallError::EBADF)
        );
        // P-10: decode_rtc_time rejects truncating out-of-range u32 values.
        let mut bad_rtc = [0u8; 36];
        put_u32(&mut bad_rtc, 0, 256); // would truncate to 0 under `as u8`
        assert_eq!(decode_rtc_time(&bad_rtc), Err(SyscallError::EINVAL));
        let mut bad_year = [0u8; 36];
        put_u32(&mut bad_year, 20, u32::from(u16::MAX));
        assert_eq!(decode_rtc_time(&bad_year), Err(SyscallError::EINVAL));
        let mut ok_rtc = [0u8; 36];
        put_u32(&mut ok_rtc, 0, 30);
        put_u32(&mut ok_rtc, 4, 15);
        put_u32(&mut ok_rtc, 8, 10);
        put_u32(&mut ok_rtc, 12, 16);
        put_u32(&mut ok_rtc, 16, 11); // December (0-based 11 -> 12)
        put_u32(&mut ok_rtc, 20, 126); // 1900 + 126 = 2026
        let dt = decode_rtc_time(&ok_rtc).expect("valid rtc time");
        assert_eq!(dt.year, 2026);
        assert_eq!(dt.month, 12);
        assert_eq!(dt.day, 16);
        // RTC_ALM_SET ignores unused date fields (commonly -1 wildcards per rtc(4)),
        // while still rejecting truncating overflows in hour/minute/second.
        let mut wildcard_alm = [0u8; 36];
        put_u32(&mut wildcard_alm, 0, 30);
        put_u32(&mut wildcard_alm, 4, 15);
        put_u32(&mut wildcard_alm, 8, 10);
        put_u32(&mut wildcard_alm, 12, u32::MAX); // tm_mday = -1
        put_u32(&mut wildcard_alm, 16, u32::MAX); // tm_mon = -1
        put_u32(&mut wildcard_alm, 20, u32::MAX); // tm_year = -1
        assert_eq!(decode_rtc_time(&wildcard_alm), Err(SyscallError::EINVAL));
        let alm = decode_rtc_alarm_time(&wildcard_alm).expect("RTC_ALM_SET wildcard date");
        assert_eq!((alm.hour, alm.minute, alm.second), (10, 15, 30));
        assert_eq!((alm.day, alm.month, alm.year), (0, 0, 0));
        assert_eq!(decode_rtc_alarm_time(&bad_rtc), Err(SyscallError::EINVAL));

        // VT KD_GRAPHICS / KD_TEXT / KDSKBMODE / VT_RELDISP mode arbitration
        assert_eq!(dispatch_vt_ioctl(KDSETMODE, KD_GRAPHICS as u64), Ok(0));
        assert!(drivers::framebuffer::is_graphics_mode());
        assert_eq!(dispatch_vt_ioctl(KDSETMODE, KD_TEXT as u64), Ok(0));
        assert!(!drivers::framebuffer::is_graphics_mode());
        assert_eq!(dispatch_vt_ioctl(KDSETMODE, 99), Err(SyscallError::EINVAL));
        assert_eq!(dispatch_vt_ioctl(KDSKBMODE, K_OFF as u64), Ok(0));
        assert_eq!(dispatch_vt_ioctl(KDSKBMODE, K_XLATE as u64), Ok(0));
        assert_eq!(dispatch_vt_ioctl(KDSKBMODE, 99), Err(SyscallError::EINVAL));
        assert_eq!(dispatch_vt_ioctl(VT_RELDISP, 1), Ok(0));
        assert_eq!(dispatch_vt_ioctl(VT_RELDISP, 9), Err(SyscallError::EINVAL));

        // Exact Linux x86-64 drm_mode_modeinfo offsets: hdisplay=4, vdisplay=14, vrefresh=24
        let mode = encode_drm_modeinfo(drivers::drm_virtio_gpu::DrmModeInfo {
            width: 1280,
            height: 720,
            refresh_hz: 60,
        });
        assert_eq!(u16::from_le_bytes([mode[4], mode[5]]), 1280);
        assert_eq!(u16::from_le_bytes([mode[14], mode[15]]), 720);
        assert_eq!(get_u32(&mode, 24), 60);

        // Exact Linux x86-64 struct dm_ioctl offsets: target_count=20, open_count=24, flags=28, dev=40
        let mut dm_hdr = [0u8; DM_IOCTL_HDR_SIZE];
        let info = block::dm::DmSlotInfo {
            name: alloc::string::String::from("crypt0"),
            dev_name: alloc::string::String::from("dm-0"),
            minor: 3,
            active_targets: 2,
            inactive_targets: 1,
            open_count: 4,
            suspended: true,
            read_only: true,
        };
        fill_dm_hdr_status(&mut dm_hdr, &info, false);
        assert_eq!(get_u32(&dm_hdr, 20), 2);
        assert_eq!(get_u32(&dm_hdr, 24), 4);
        assert_eq!(
            get_u32(&dm_hdr, 28),
            DM_READONLY_FLAG | DM_SUSPEND_FLAG | DM_ACTIVE_PRESENT_FLAG | DM_INACTIVE_PRESENT_FLAG
        );
        assert_eq!(
            get_u64(&dm_hdr, 40),
            ((block::dm::DM_DEV_MAJOR as u64) << 8) | 3
        );
        fill_dm_hdr_status(&mut dm_hdr, &info, true);
        assert_eq!(DM_STATUS_TABLE_FLAG, 1 << 4);
        assert_eq!(DM_QUERY_INACTIVE_TABLE_FLAG, 1 << 12);
        assert_eq!(get_u32(&dm_hdr, 20), 1);
        assert_eq!(
            get_u32(&dm_hdr, 28),
            DM_READONLY_FLAG
                | DM_SUSPEND_FLAG
                | (1 << 12)
                | DM_ACTIVE_PRESENT_FLAG
                | DM_INACTIVE_PRESENT_FLAG
        );

        // Strict 64-hex-char (32-byte) and 128-hex-char (64-byte) dm-crypt key decoding
        let valid_hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        let decoded = decode_hex_key_32(valid_hex).expect("valid 64-hex key");
        assert_eq!(decoded[0], 0x00);
        assert_eq!(decoded[15], 0x0f);
        assert_eq!(decoded[31], 0x1f);
        assert_eq!(decode_hex_key_32("short"), Err(SyscallError::EINVAL));
        assert_eq!(
            decode_hex_key_32("zz0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"),
            Err(SyscallError::EINVAL)
        );

        let valid_hex_64 = "27182818284590452353602874713526624977572470936999595749669676273141592653589793238462643383279502884197169399375105820974944592";
        let (dec128, len128) =
            decode_dm_crypt_key(block::dm::DmCryptCipher::AesXtsPlain64, valid_hex)
                .expect("aes-xts-plain64 accepts 32-byte key");
        assert_eq!(len128, 32);
        assert_eq!(dec128[31], 0x1f);
        let (dec256, len256) =
            decode_dm_crypt_key(block::dm::DmCryptCipher::AesXtsPlain64, valid_hex_64)
                .expect("aes-xts-plain64 accepts 64-byte key");
        assert_eq!(len256, 64);
        assert_eq!(dec256[0], 0x27);
        assert_eq!(dec256[63], 0x92);
        assert_eq!(
            decode_dm_crypt_key(block::dm::DmCryptCipher::NilixAes128Xts, valid_hex_64),
            Err(SyscallError::EINVAL)
        );
    }

    struct DmCryptTestMemDisk {
        name: &'static str,
        data: spin::Mutex<alloc::vec::Vec<u8>>,
    }

    impl block::BlockDevice for DmCryptTestMemDisk {
        fn name(&self) -> &str {
            self.name
        }
        fn capacity_sectors(&self) -> u64 {
            16
        }
        fn submit_bio(&self, bio: block::Bio) -> Result<(), block::BlockError> {
            bio.complete(Err(block::BlockError::NotSupported));
            Err(block::BlockError::NotSupported)
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
            let d = self.data.lock();
            let off = (sector as usize) * 512;
            buf.copy_from_slice(&d[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, block::BlockError> {
            let mut d = self.data.lock();
            let off = (sector as usize) * 512;
            d[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&self) -> Result<(), block::BlockError> {
            Ok(())
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(host unit test)
    #[test]
    fn dm_crypt_ioctl_loads_aes_xts_plain64_and_legacy_alias_and_reports_real_status() {
        use alloc::sync::Arc;
        use alloc::vec;
        let _guard = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let backing = Arc::new(DmCryptTestMemDisk {
            name: "dm_b8_ioctl_disk",
            data: spin::Mutex::new(vec![0u8; 16 * 512]),
        });
        let _ = block::unregister_device("dm_b8_ioctl_disk");
        block::register_device(backing.clone()).expect("register backing disk");

        let dm_name = "b8-ioctl-crypt";
        let _ = block::dm::registry_remove(dm_name);
        let (_, dm_dev) = block::dm::GLOBAL_DM_REGISTRY
            .lock()
            .create(dm_name)
            .expect("create dm device");

        let stage_crypt_params = |params_str: &str| -> Result<(), SyscallError> {
            let parsed = parse_dm_crypt_params(params_str)?;
            let crypt_key = match parsed.key_len {
                32 => {
                    let mut raw = [0u8; 32];
                    raw.copy_from_slice(&parsed.key.0[..32]);
                    block::dm::DmCryptKey::Aes128Xts(raw)
                }
                64 => block::dm::DmCryptKey::Aes256Xts(parsed.key.0),
                _ => return Err(SyscallError::EINVAL),
            };
            let entry = block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: block::dm::DmTargetKind::Crypt {
                    target: parsed.target,
                    start_sector: parsed.backing_start_512,
                    cipher: parsed.cipher,
                    key: crypt_key,
                    iv_offset: parsed.iv_offset,
                },
            };
            let prepared = block::dm::DmPreparedTable::try_prepare(512, false, vec![entry])
                .map_err(|_| SyscallError::EINVAL)?;
            let (_, retired) =
                block::dm::registry_commit_prepared_table(dm_name, &dm_dev, prepared)
                    .map_err(|_| SyscallError::EINVAL)?;
            drop(retired);
            Ok(())
        };

        let query_encoded_status = |inactive: bool| -> alloc::string::String {
            let (_info, specs) =
                block::dm::registry_table_status(dm_name, inactive, true).expect("table status");
            assert_eq!(specs.len(), 1);
            let mut rec = [0u8; 384];
            let rec_len = encode_dm_table_status_record(&specs[0], 0, &mut rec)
                .expect("status record fits in 384B dm_target_spec buffer");
            assert!(rec_len >= 48 && rec_len <= 384 && (rec_len & 7) == 0);
            assert_eq!(dm_cstr(&rec[24..40]), "crypt");
            alloc::string::String::from(dm_cstr(&rec[40..rec_len]))
        };

        // Unknown cipher is rejected with EOPNOTSUPP.
        let key128 = "2718281828459045235360287471352631415926535897932384626433832795";
        assert_eq!(
            stage_crypt_params(&alloc::format!(
                "chacha20-bogus {} 0 /dev/dm_b8_ioctl_disk 0",
                key128
            )),
            Err(SyscallError::EOPNOTSUPP)
        );

        // 1) Load standard `aes-xts-plain64` (AES-128-XTS), resume, and verify DM_TABLE_STATUS.
        assert_eq!(
            stage_crypt_params(&alloc::format!(
                "aes-xts-plain64 {} 0 /dev/dm_b8_ioctl_disk 0",
                key128
            )),
            Ok(())
        );
        let _ = block::dm::registry_set_suspended_with_retired(dm_name, false).expect("resume");
        assert_eq!(
            query_encoded_status(false),
            "aes-xts-plain64 0000000000000000000000000000000000000000000000000000000000000000 0 /dev/dm_b8_ioctl_disk 0"
        );

        // 2) Load `aes-xts-plain64` with 64-byte (128-hex) AES-256-XTS key into inactive slot.
        let key256 = "27182818284590452353602874713526624977572470936999595749669676273141592653589793238462643383279502884197169399375105820974944592";
        assert_eq!(
            stage_crypt_params(&alloc::format!(
                "aes-xts-plain64 {} 7 /dev/dm_b8_ioctl_disk 0",
                key256
            )),
            Ok(())
        );
        assert_eq!(
            query_encoded_status(true),
            "aes-xts-plain64 00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 7 /dev/dm_b8_ioctl_disk 0"
        );

        // 3) Deprecated `"nilix-chacha20-plain"` alias is still accepted on input,
        //    and DM_TABLE_STATUS reports canonical `"nilix-aes128-xts"`.
        assert_eq!(
            stage_crypt_params(&alloc::format!(
                "nilix-chacha20-plain {} 3 /dev/dm_b8_ioctl_disk 0",
                key128
            )),
            Ok(())
        );
        assert_eq!(
            query_encoded_status(true),
            "nilix-aes128-xts 0000000000000000000000000000000000000000000000000000000000000000 3 /dev/dm_b8_ioctl_disk 0"
        );

        let _ = block::dm::registry_remove(dm_name);
        let _ = block::unregister_device("dm_b8_ioctl_disk");
    }
}
