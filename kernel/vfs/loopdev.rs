//! Linux-compatible loop block devices (`/dev/loop-control`, `/dev/loopN`) and
//! generic block-device `BLK*` ioctl handlers.
//!
//! Allows regular files (e.g. FAT32 or Ext2/Ext4 disk images) to be attached as
//! block devices via `LOOP_SET_FD` / `LOOP_CONFIGURE`, optionally configured with
//! byte offsets, size limits, custom sector sizes, and GPT/MBR partition scans
//! (`LO_FLAGS_PARTSCAN`), and then mounted through standard VFS `mount(2)`.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use block::{
    Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee, LOOP_DEV_MAJOR,
};
use kernel_core::process::current_pid;
use kernel_core::syscall::{SyscallError, SyscallResult};
use kernel_core::usercopy::{copy_from_user_safe, copy_to_user_safe};
use spin::{Mutex, RwLock};

use crate::ext2::BlockMountLease;
use crate::manager::{fs_error_to_syscall, VFS};
use crate::traits::FileHandle;
use crate::types::{FileType, FsError};

/// Maximum number of loop devices (`/dev/loop0`..`/dev/loop15`).
pub const MAX_LOOP_DEVICES: usize = 64;

/// Number of loop devices pre-created at boot (`/dev/loop0`..`/dev/loop3`).
pub const DEFAULT_BOOT_LOOP_DEVICES: u32 = 4;

// Linux `/usr/include/linux/loop.h` ioctl command codes.
pub const LOOP_SET_FD: u32 = 0x4C00;
pub const LOOP_CLR_FD: u32 = 0x4C01;
pub const LOOP_SET_STATUS: u32 = 0x4C02;
pub const LOOP_GET_STATUS: u32 = 0x4C03;
pub const LOOP_SET_STATUS64: u32 = 0x4C04;
pub const LOOP_GET_STATUS64: u32 = 0x4C05;
pub const LOOP_CHANGE_FD: u32 = 0x4C06;
pub const LOOP_SET_CAPACITY: u32 = 0x4C07;
pub const LOOP_SET_DIRECT_IO: u32 = 0x4C08;
pub const LOOP_SET_BLOCK_SIZE: u32 = 0x4C09;
pub const LOOP_CONFIGURE: u32 = 0x4C0A;

pub const LOOP_CTL_ADD: u32 = 0x4C80;
pub const LOOP_CTL_REMOVE: u32 = 0x4C81;
pub const LOOP_CTL_GET_FREE: u32 = 0x4C82;

pub const LO_NAME_SIZE: usize = 64;
pub const LO_KEY_SIZE: usize = 32;

pub const LO_FLAGS_READ_ONLY: u32 = 1;
pub const LO_FLAGS_AUTOCLEAR: u32 = 4;
pub const LO_FLAGS_PARTSCAN: u32 = 8;
pub const LO_FLAGS_DIRECT_IO: u32 = 16;

// Linux `/usr/include/linux/fs.h` block device ioctls.
pub const BLKROSET: u32 = 0x125D;
pub const BLKROGET: u32 = 0x125E;
pub const BLKRRPART: u32 = 0x125F;
pub const BLKGETSIZE: u32 = 0x1260;
pub const BLKFLSBUF: u32 = 0x1261;
pub const BLKSSZGET: u32 = 0x1268;
pub const BLKBSZGET: u32 = 0x8008_1270;
pub const BLKGETSIZE64: u32 = 0x8008_1272;

const LOOP_INFO64_BYTES: usize = 232;
const LOOP_INFO_BYTES: usize = 168;
const LOOP_CONFIG_BYTES: usize = 8 + LOOP_INFO64_BYTES + 64; // 304 bytes

/// Parsed Linux `struct loop_info64` (232 bytes on x86_64).
#[derive(Debug, Clone)]
pub struct LoopInfo64 {
    pub lo_device: u64,
    pub lo_inode: u64,
    pub lo_rdevice: u64,
    pub lo_offset: u64,
    pub lo_sizelimit: u64,
    pub lo_number: u32,
    pub lo_encrypt_type: u32,
    pub lo_encrypt_key_size: u32,
    pub lo_flags: u32,
    pub lo_file_name: [u8; LO_NAME_SIZE],
    pub lo_crypt_name: [u8; LO_NAME_SIZE],
    pub lo_encrypt_key: [u8; LO_KEY_SIZE],
    pub lo_init: [u64; 2],
}

impl Default for LoopInfo64 {
    fn default() -> Self {
        Self {
            lo_device: 0,
            lo_inode: 0,
            lo_rdevice: 0,
            lo_offset: 0,
            lo_sizelimit: 0,
            lo_number: 0,
            lo_encrypt_type: 0,
            lo_encrypt_key_size: 0,
            lo_flags: 0,
            lo_file_name: [0u8; LO_NAME_SIZE],
            lo_crypt_name: [0u8; LO_NAME_SIZE],
            lo_encrypt_key: [0u8; LO_KEY_SIZE],
            lo_init: [0u64; 2],
        }
    }
}

impl LoopInfo64 {
    fn from_bytes(raw: &[u8; LOOP_INFO64_BYTES]) -> Self {
        let mut info = Self::default();
        info.lo_device = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        info.lo_inode = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        info.lo_rdevice = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        info.lo_offset = u64::from_le_bytes(raw[24..32].try_into().unwrap());
        info.lo_sizelimit = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        info.lo_number = u32::from_le_bytes(raw[40..44].try_into().unwrap());
        info.lo_encrypt_type = u32::from_le_bytes(raw[44..48].try_into().unwrap());
        info.lo_encrypt_key_size = u32::from_le_bytes(raw[48..52].try_into().unwrap());
        info.lo_flags = u32::from_le_bytes(raw[52..56].try_into().unwrap());
        info.lo_file_name.copy_from_slice(&raw[56..120]);
        info.lo_crypt_name.copy_from_slice(&raw[120..184]);
        info.lo_encrypt_key.copy_from_slice(&raw[184..216]);
        info.lo_init[0] = u64::from_le_bytes(raw[216..224].try_into().unwrap());
        info.lo_init[1] = u64::from_le_bytes(raw[224..232].try_into().unwrap());
        info
    }

    fn to_bytes(&self) -> [u8; LOOP_INFO64_BYTES] {
        let mut raw = [0u8; LOOP_INFO64_BYTES];
        raw[0..8].copy_from_slice(&self.lo_device.to_le_bytes());
        raw[8..16].copy_from_slice(&self.lo_inode.to_le_bytes());
        raw[16..24].copy_from_slice(&self.lo_rdevice.to_le_bytes());
        raw[24..32].copy_from_slice(&self.lo_offset.to_le_bytes());
        raw[32..40].copy_from_slice(&self.lo_sizelimit.to_le_bytes());
        raw[40..44].copy_from_slice(&self.lo_number.to_le_bytes());
        raw[44..48].copy_from_slice(&self.lo_encrypt_type.to_le_bytes());
        raw[48..52].copy_from_slice(&self.lo_encrypt_key_size.to_le_bytes());
        raw[52..56].copy_from_slice(&self.lo_flags.to_le_bytes());
        raw[56..120].copy_from_slice(&self.lo_file_name);
        raw[120..184].copy_from_slice(&self.lo_crypt_name);
        // Never leak key material back to userspace.
        raw[216..224].copy_from_slice(&self.lo_init[0].to_le_bytes());
        raw[224..232].copy_from_slice(&self.lo_init[1].to_le_bytes());
        raw
    }
}

struct LoopBacking {
    inode: Arc<dyn crate::traits::Inode>,
    /// Retained backing open-file description pinning the underlying mount
    /// (`FileLifetime::Mount`) and writer reservation (`writable_mount_guard`)
    /// so `umount` and `mount -o remount,ro` fail with `EBUSY` while attached,
    /// and routing raw loop `flush()` through `FileHandle::fsync()`.
    backing_handle: Option<Arc<FileHandle>>,
    backing_writable: bool,
    lo_device: u64,
    lo_inode: u64,
    lo_rdevice: u64,
    offset: u64,
    sizelimit: u64,
    flags: u32,
    block_size: u32,
    file_name: [u8; LO_NAME_SIZE],
    crypt_name: [u8; LO_NAME_SIZE],
    init: [u64; 2],
    capacity_sectors: u64,
    partitions: Vec<String>,
}

impl LoopBacking {
    fn compute_effective_bytes(file_size: u64, offset: u64, sizelimit: u64) -> u64 {
        if offset >= file_size {
            return 0;
        }
        let avail = file_size - offset;
        if sizelimit > 0 {
            avail.min(sizelimit)
        } else {
            avail
        }
    }

    fn compute_sectors(file_size: u64, offset: u64, sizelimit: u64, block_size: u32) -> u64 {
        let eff = Self::compute_effective_bytes(file_size, offset, sizelimit);
        eff / u64::from(block_size.max(512))
    }
}

fn format_loop_name(number: u32) -> Result<String, FsError> {
    let mut digits = [0u8; 10];
    let mut pos = digits.len();
    let mut n = number;
    loop {
        pos -= 1;
        digits[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_bytes = &digits[pos..];
    let mut s = String::new();
    s.try_reserve_exact(4 + digit_bytes.len())
        .map_err(|_| FsError::NoMem)?;
    s.push_str("loop");
    let digit_str = core::str::from_utf8(digit_bytes).map_err(|_| FsError::Invalid)?;
    s.push_str(digit_str);
    Ok(s)
}

/// RAII open-file-description reference for `/dev/loopN` implementing
/// Linux `LO_FLAGS_AUTOCLEAR` on close of the last open descriptor.
pub(crate) struct LoopOpenGuard {
    dev: Arc<LoopBlockDevice>,
}

impl Drop for LoopOpenGuard {
    fn drop(&mut self) {
        let prev = self
            .dev
            .open_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                Some(c.saturating_sub(1))
            })
            .unwrap_or(0);
        if prev <= 1 {
            LoopBlockDevice::try_autoclear(&self.dev);
        }
    }
}

/// Loop block device (`/dev/loopN`) backed by a VFS regular file.
pub struct LoopBlockDevice {
    number: u32,
    name: String,
    /// Serializes control transitions (`set_backing`, `clear_backing`,
    /// `set_status64`, `set_block_size`, `rescan_partitions`, `set_read_only`,
    /// `remove_loop_device`).
    /// Lock order: `LOOP_MANAGER` -> `ctl_lock` -> `ACTIVE_BLOCK_MOUNTS` -> `state`.
    ctl_lock: Mutex<()>,
    state: RwLock<Option<LoopBacking>>,
    default_block_size: Mutex<u32>,
    open_count: AtomicU32,
    removed: AtomicBool,
}

impl LoopBlockDevice {
    pub fn try_new(number: u32) -> Result<Arc<Self>, FsError> {
        let name = format_loop_name(number)?;
        Arc::try_new(Self {
            number,
            name,
            ctl_lock: Mutex::new(()),
            state: RwLock::new(None),
            default_block_size: Mutex::new(512),
            open_count: AtomicU32::new(0),
            removed: AtomicBool::new(false),
        })
        .map_err(|_| FsError::NoMem)
    }

    pub fn number(&self) -> u32 {
        self.number
    }

    pub fn is_bound(&self) -> bool {
        self.state.read().is_some()
    }

    pub fn open_count(&self) -> u32 {
        self.open_count.load(Ordering::Acquire)
    }

    #[inline]
    fn device_lease_key(self_arc: &Arc<Self>) -> usize {
        let blk_trait: Arc<dyn BlockDevice> = self_arc.clone();
        Arc::as_ptr(&blk_trait) as *const () as usize
    }

    fn has_active_mount(self_arc: &Arc<Self>) -> bool {
        BlockMountLease::is_tree_mounted(Self::device_lease_key(self_arc))
    }

    /// Acquire an open-file-description reference for `LO_FLAGS_AUTOCLEAR`.
    pub(crate) fn acquire_open_guard(self_arc: &Arc<Self>) -> Option<LoopOpenGuard> {
        self_arc
            .open_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
            .ok()?;
        Some(LoopOpenGuard {
            dev: Arc::clone(self_arc),
        })
    }

    /// Best-effort automatic detach when `LO_FLAGS_AUTOCLEAR` is set and both
    /// `open_count == 0` and no mounts remain on this loop device or its partitions.
    pub(crate) fn try_autoclear(self_arc: &Arc<Self>) {
        let should_clear = {
            if self_arc.open_count.load(Ordering::Acquire) != 0 {
                return;
            }
            let guard = self_arc.state.read();
            guard
                .as_ref()
                .is_some_and(|b| (b.flags & LO_FLAGS_AUTOCLEAR) != 0)
        };
        if !should_clear {
            return;
        }
        let ctl = self_arc.ctl_lock.lock();
        if self_arc.open_count.load(Ordering::Acquire) != 0 {
            return;
        }
        let dev_key = Self::device_lease_key(self_arc);
        // Extract the full `LoopBacking` and drop it strictly AFTER releasing
        // `state.write()`, `ACTIVE_BLOCK_MOUNTS`, and `ctl_lock` so dropping
        // `_backing_handle` (e.g. a lazily unmounted block FS) cannot re-enter
        // `BlockMountLease::drop` -> `ACTIVE_BLOCK_MOUNTS.lock()` on this CPU.
        let detached = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return None;
            }
            let mut guard = self_arc.state.write();
            let autoclear = guard
                .as_ref()
                .is_some_and(|b| (b.flags & LO_FLAGS_AUTOCLEAR) != 0);
            if !autoclear {
                return None;
            }
            guard.take()
        });
        if let Some(backing) = detached {
            Self::unregister_partition_names(&backing.partitions);
            drop(ctl);
            drop(backing);
        }
    }

    fn unregister_partition_names(part_names: &[String]) {
        for part_name in part_names {
            let _ = VFS.unregister_block_device(part_name.as_str());
            let _ = block::unregister_device(part_name.as_str());
        }
    }

    /// Attach a regular file inode (and optional pinned `FileHandle`) as the backing
    /// store for this loop device.
    pub fn set_backing(
        self_arc: &Arc<Self>,
        backing_inode: Arc<dyn crate::traits::Inode>,
        readonly: bool,
        initial_info: Option<&LoopInfo64>,
        requested_block_size: Option<u32>,
    ) -> Result<(), FsError> {
        Self::set_backing_with_handle(
            self_arc,
            backing_inode,
            None,
            !readonly,
            readonly,
            initial_info,
            requested_block_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_backing_with_handle(
        self_arc: &Arc<Self>,
        backing_inode: Arc<dyn crate::traits::Inode>,
        backing_handle: Option<FileHandle>,
        backing_writable: bool,
        readonly: bool,
        initial_info: Option<&LoopInfo64>,
        requested_block_size: Option<u32>,
    ) -> Result<(), FsError> {
        // Reject FUSE-backed and loop-on-loop backing files to prevent kernel
        // I/O recursion and userspace-daemon deadlocks.
        if crate::fuse::is_fuse_inode(backing_inode.as_ref())
            || crate::virtiofs::is_virtiofs_inode(backing_inode.as_ref())
        {
            return Err(FsError::Invalid);
        }
        if let Some(ref handle) = backing_handle {
            if let Some(mount) = handle.pinned_mount() {
                if mount.fs.is_userspace_blocking() || mount.fs.is_loop_backed() {
                    return Err(FsError::Invalid);
                }
            }
        }

        let st = backing_inode.stat()?;
        if st.mode.file_type != FileType::Regular {
            return Err(FsError::Invalid);
        }

        let _ctl = self_arc.ctl_lock.lock();
        if self_arc.removed.load(Ordering::Acquire) {
            return Err(FsError::NoDevice);
        }

        let block_size = match requested_block_size {
            Some(0) | None => *self_arc.default_block_size.lock(),
            Some(bs) => {
                if !(512..=4096).contains(&bs) || !bs.is_power_of_two() {
                    return Err(FsError::Invalid);
                }
                bs
            }
        };

        let mut offset = 0u64;
        let mut sizelimit = 0u64;
        let mut flags = if readonly { LO_FLAGS_READ_ONLY } else { 0 };
        let mut file_name = [0u8; LO_NAME_SIZE];
        let mut crypt_name = [0u8; LO_NAME_SIZE];
        let mut init = [0u64; 2];

        if let Some(info) = initial_info {
            if info.lo_encrypt_type != 0 {
                return Err(FsError::Invalid);
            }
            offset = info.lo_offset;
            sizelimit = info.lo_sizelimit;
            flags |= info.lo_flags
                & (LO_FLAGS_READ_ONLY
                    | LO_FLAGS_AUTOCLEAR
                    | LO_FLAGS_PARTSCAN
                    | LO_FLAGS_DIRECT_IO);
            file_name = info.lo_file_name;
            crypt_name = info.lo_crypt_name;
            init = info.lo_init;
        }

        let capacity_sectors = LoopBacking::compute_sectors(st.size, offset, sizelimit, block_size);

        let backing_handle_arc = match backing_handle {
            Some(h) => Some(Arc::try_new(h).map_err(|_| FsError::NoMem)?),
            None => None,
        };
        let backing = LoopBacking {
            inode: backing_inode,
            backing_handle: backing_handle_arc,
            backing_writable,
            lo_device: st.dev,
            lo_inode: st.ino,
            lo_rdevice: u64::from(st.rdev),
            offset,
            sizelimit,
            flags,
            block_size,
            file_name,
            crypt_name,
            init,
            capacity_sectors,
            partitions: Vec::new(),
        };

        {
            let mut guard = self_arc.state.write();
            if guard.is_some() {
                drop(guard);
                drop(_ctl);
                drop(backing);
                return Err(FsError::Busy);
            }
            *guard = Some(backing);
        }

        if (flags & LO_FLAGS_PARTSCAN) != 0 {
            let _ = Self::rescan_partitions_locked(self_arc);
        }
        Ok(())
    }

    /// Detach the backing file from this loop device, unregistering any partitions.
    pub fn clear_backing(self_arc: &Arc<Self>) -> Result<(), FsError> {
        let ctl = self_arc.ctl_lock.lock();
        let dev_key = Self::device_lease_key(self_arc);
        // Extract the full `LoopBacking` and drop it strictly AFTER releasing
        // `state.write()`, `ACTIVE_BLOCK_MOUNTS`, and `ctl_lock` to prevent
        // re-entrant `BlockMountLease::drop` self-deadlock on MNT_DETACH mounts.
        let backing = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            let mut guard = self_arc.state.write();
            guard.take().ok_or(FsError::NoDevice)
        })?;

        Self::unregister_partition_names(&backing.partitions);
        drop(ctl);
        drop(backing);
        Ok(())
    }

    pub fn set_read_only(self_arc: &Arc<Self>, readonly: bool) -> Result<(), FsError> {
        let _ctl = self_arc.ctl_lock.lock();
        let dev_key = Self::device_lease_key(self_arc);
        BlockMountLease::with_table_lock(|slots| {
            let mut guard = self_arc.state.write();
            let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
            if !readonly && !backing.backing_writable {
                return Err(FsError::PermDenied);
            }
            let currently_ro = (backing.flags & LO_FLAGS_READ_ONLY) != 0;
            if currently_ro != readonly && BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            if readonly {
                backing.flags |= LO_FLAGS_READ_ONLY;
            } else {
                backing.flags &= !LO_FLAGS_READ_ONLY;
            }
            Ok(())
        })
    }

    pub fn get_status64(&self) -> Result<LoopInfo64, FsError> {
        let guard = self.state.read();
        let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
        Ok(LoopInfo64 {
            lo_device: backing.lo_device,
            lo_inode: backing.lo_inode,
            lo_rdevice: backing.lo_rdevice,
            lo_offset: backing.offset,
            lo_sizelimit: backing.sizelimit,
            lo_number: self.number,
            lo_encrypt_type: 0,
            lo_encrypt_key_size: 0,
            lo_flags: backing.flags,
            lo_file_name: backing.file_name,
            lo_crypt_name: backing.crypt_name,
            lo_encrypt_key: [0u8; LO_KEY_SIZE],
            lo_init: backing.init,
        })
    }

    pub fn set_status64(self_arc: &Arc<Self>, info: &LoopInfo64) -> Result<(), FsError> {
        if info.lo_encrypt_type != 0 {
            return Err(FsError::Invalid);
        }
        let _ctl = self_arc.ctl_lock.lock();
        let backing_inode = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            backing.inode.clone()
        };
        let file_size = backing_inode.stat()?.size;
        let dev_key = Self::device_lease_key(self_arc);

        let (old_parts, trigger_partscan) = BlockMountLease::with_table_lock(|slots| {
            let mut guard = self_arc.state.write();
            let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
            if !Arc::ptr_eq(&backing.inode, &backing_inode) {
                return Err(FsError::Again);
            }
            let old_offset = backing.offset;
            let old_sizelimit = backing.sizelimit;
            let geom_changed = old_offset != info.lo_offset || old_sizelimit != info.lo_sizelimit;
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }

            let new_sectors = LoopBacking::compute_sectors(
                file_size,
                info.lo_offset,
                info.lo_sizelimit,
                backing.block_size,
            );

            backing.offset = info.lo_offset;
            backing.sizelimit = info.lo_sizelimit;
            backing.capacity_sectors = new_sectors;
            backing.file_name = info.lo_file_name;
            backing.crypt_name = info.lo_crypt_name;
            backing.init = info.lo_init;

            // Settable flags: AUTOCLEAR, PARTSCAN; clearable: AUTOCLEAR.
            let was_partscan = (backing.flags & LO_FLAGS_PARTSCAN) != 0;
            if (info.lo_flags & LO_FLAGS_AUTOCLEAR) != 0 {
                backing.flags |= LO_FLAGS_AUTOCLEAR;
            } else {
                backing.flags &= !LO_FLAGS_AUTOCLEAR;
            }
            if (info.lo_flags & LO_FLAGS_PARTSCAN) != 0 {
                backing.flags |= LO_FLAGS_PARTSCAN;
            }
            let has_partscan = (backing.flags & LO_FLAGS_PARTSCAN) != 0;
            let stale_parts = if geom_changed {
                core::mem::take(&mut backing.partitions)
            } else {
                Vec::new()
            };
            let need_rescan = (!was_partscan && has_partscan) || (geom_changed && has_partscan);
            Ok((stale_parts, need_rescan))
        })?;

        if !old_parts.is_empty() {
            Self::unregister_partition_names(&old_parts);
        }
        if trigger_partscan {
            let _ = Self::rescan_partitions_locked(self_arc);
        }
        Ok(())
    }

    pub fn refresh_capacity(self_arc: &Arc<Self>) -> Result<(), FsError> {
        let _ctl = self_arc.ctl_lock.lock();
        let inode = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            backing.inode.clone()
        };
        let file_size = inode.stat()?.size;
        let dev_key = Self::device_lease_key(self_arc);
        BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            let mut guard = self_arc.state.write();
            let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
            if !Arc::ptr_eq(&backing.inode, &inode) {
                return Err(FsError::Again);
            }
            backing.capacity_sectors = LoopBacking::compute_sectors(
                file_size,
                backing.offset,
                backing.sizelimit,
                backing.block_size,
            );
            Ok(())
        })
    }

    pub fn set_block_size(self_arc: &Arc<Self>, block_size: u32) -> Result<(), FsError> {
        if !(512..=4096).contains(&block_size) || !block_size.is_power_of_two() {
            return Err(FsError::Invalid);
        }
        let _ctl = self_arc.ctl_lock.lock();
        let inode_opt = self_arc.state.read().as_ref().map(|b| b.inode.clone());
        let file_size_opt = match inode_opt {
            Some(ref inode) => Some(inode.stat()?.size),
            None => None,
        };
        let dev_key = Self::device_lease_key(self_arc);

        let (old_parts, need_rescan) = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            let mut guard = self_arc.state.write();
            let mut old_parts = Vec::new();
            let mut need_rescan = false;
            if let (Some(backing), Some(inode), Some(file_size)) =
                (guard.as_mut(), inode_opt.as_ref(), file_size_opt)
            {
                if !Arc::ptr_eq(&backing.inode, inode) {
                    return Err(FsError::Again);
                }
                if backing.block_size != block_size {
                    backing.block_size = block_size;
                    backing.capacity_sectors = LoopBacking::compute_sectors(
                        file_size,
                        backing.offset,
                        backing.sizelimit,
                        block_size,
                    );
                    old_parts = core::mem::take(&mut backing.partitions);
                    need_rescan = (backing.flags & LO_FLAGS_PARTSCAN) != 0;
                }
            }
            *self_arc.default_block_size.lock() = block_size;
            Ok((old_parts, need_rescan))
        })?;

        if !old_parts.is_empty() {
            Self::unregister_partition_names(&old_parts);
        }
        if need_rescan {
            let _ = Self::rescan_partitions_locked(self_arc);
        }
        Ok(())
    }

    pub fn set_direct_io(&self, enable: bool) -> Result<(), FsError> {
        let _ctl = self.ctl_lock.lock();
        let mut guard = self.state.write();
        let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
        if enable {
            backing.flags |= LO_FLAGS_DIRECT_IO;
        } else {
            backing.flags &= !LO_FLAGS_DIRECT_IO;
        }
        Ok(())
    }

    pub fn rescan_partitions(self_arc: &Arc<Self>) -> Result<(), FsError> {
        let _ctl = self_arc.ctl_lock.lock();
        Self::rescan_partitions_locked(self_arc)
    }

    fn rescan_partitions_locked(self_arc: &Arc<Self>) -> Result<(), FsError> {
        let dev_key = Self::device_lease_key(self_arc);
        let old_parts = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            let mut guard = self_arc.state.write();
            let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
            Ok(core::mem::take(&mut backing.partitions))
        })?;
        Self::unregister_partition_names(&old_parts);

        let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
        let discovered = block::partition::discover_and_register_partitions(&parent_blk)
            .map_err(|_| FsError::Io)?;

        let mut registered = Vec::new();
        if registered.try_reserve_exact(discovered.len()).is_err() {
            for (part_name, _) in &discovered {
                let _ = block::unregister_device(part_name.as_str());
            }
            return Err(FsError::NoMem);
        }
        for (part_name, part_dev) in discovered {
            if VFS
                .register_block_device(part_name.as_str(), part_dev)
                .is_ok()
            {
                registered.push(part_name);
            } else {
                let _ = block::unregister_device(part_name.as_str());
            }
        }

        let mut guard = self_arc.state.write();
        if let Some(backing) = guard.as_mut() {
            backing.partitions = registered;
        } else {
            drop(guard);
            Self::unregister_partition_names(&registered);
        }
        Ok(())
    }
}

impl BlockDevice for LoopBlockDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.state
            .read()
            .as_ref()
            .map(|b| b.block_size)
            .unwrap_or_else(|| *self.default_block_size.lock())
    }

    fn capacity_sectors(&self) -> u64 {
        self.state
            .read()
            .as_ref()
            .map(|b| b.capacity_sectors)
            .unwrap_or(0)
    }

    fn is_read_only(&self) -> bool {
        self.state
            .read()
            .as_ref()
            .map(|b| (b.flags & LO_FLAGS_READ_ONLY) != 0)
            .unwrap_or(false)
    }

    fn dev_major(&self) -> u32 {
        LOOP_DEV_MAJOR
    }

    fn dev_minor_override(&self) -> Option<u32> {
        Some(self.number)
    }

    fn durability(&self) -> DurabilityGuarantee {
        if self.is_bound() {
            DurabilityGuarantee::FlushBarrier
        } else {
            DurabilityGuarantee::Unsupported
        }
    }

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        let res = match bio.op {
            BioOp::Flush => self.flush().map(|_| 0),
            BioOp::Read => {
                let n_vecs = bio.vectors().len();
                if n_vecs == 0 {
                    Err(BlockError::Invalid)
                } else {
                    let mut total = 0usize;
                    let mut cur_sector = bio.sector;
                    let sec_sz = self.sector_size() as usize;
                    let mut err = None;
                    for i in 0..n_vecs {
                        let Some(slice) = bio.vector_mut(i) else {
                            err = Some(BlockError::Invalid);
                            break;
                        };
                        if slice.is_empty() || (slice.len() % sec_sz) != 0 {
                            err = Some(BlockError::Invalid);
                            break;
                        }
                        match self.read_sync(cur_sector, slice) {
                            Ok(n) => {
                                total += n;
                                cur_sector = cur_sector.saturating_add((n / sec_sz) as u64);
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
            }
            BioOp::Write => {
                if bio.vectors().is_empty() {
                    Err(BlockError::Invalid)
                } else {
                    let mut total = 0usize;
                    let mut cur_sector = bio.sector;
                    let sec_sz = self.sector_size() as usize;
                    let mut err = None;
                    for vec in bio.vectors().iter() {
                        let slice = vec.as_slice();
                        if slice.is_empty() || (slice.len() % sec_sz) != 0 {
                            err = Some(BlockError::Invalid);
                            break;
                        }
                        match self.write_sync(cur_sector, slice) {
                            Ok(n) => {
                                total += n;
                                cur_sector = cur_sector.saturating_add((n / sec_sz) as u64);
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
            }
            BioOp::Discard => Err(BlockError::NotSupported),
        };
        let ret = res.map(|_| ());
        bio.complete(res);
        ret
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let (inode, block_size, capacity_sectors, lo_offset) = {
            let guard = self.state.read();
            let backing = guard.as_ref().ok_or(BlockError::Offline)?;
            (
                backing.inode.clone(),
                backing.block_size,
                backing.capacity_sectors,
                backing.offset,
            )
        };

        let geom = BlockGeometry::from_logical(block_size, capacity_sectors)?;
        let rel_byte = geom.request_start(sector, buf.len())?;
        let file_off = lo_offset.checked_add(rel_byte).ok_or(BlockError::Invalid)?;

        let mut done = 0usize;
        while done < buf.len() {
            match inode.read_at(file_off + done as u64, &mut buf[done..]) {
                Ok(0) => {
                    // Sparse / truncated backing file reads back zeroes.
                    buf[done..].fill(0);
                    done = buf.len();
                }
                Ok(n) => done += n,
                Err(FsError::NoMem) => return Err(BlockError::NoMem),
                Err(_) => return Err(BlockError::Io),
            }
        }
        Ok(done)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let (inode, block_size, capacity_sectors, lo_offset, readonly) = {
            let guard = self.state.read();
            let backing = guard.as_ref().ok_or(BlockError::Offline)?;
            (
                backing.inode.clone(),
                backing.block_size,
                backing.capacity_sectors,
                backing.offset,
                (backing.flags & LO_FLAGS_READ_ONLY) != 0,
            )
        };
        if readonly {
            return Err(BlockError::ReadOnly);
        }

        let geom = BlockGeometry::from_logical(block_size, capacity_sectors)?;
        let rel_byte = geom.request_start(sector, buf.len())?;
        let file_off = lo_offset.checked_add(rel_byte).ok_or(BlockError::Invalid)?;

        let mut done = 0usize;
        while done < buf.len() {
            match inode.write_at(file_off + done as u64, &buf[done..]) {
                Ok(0) => return Err(BlockError::Io),
                Ok(n) => done += n,
                Err(FsError::ReadOnly) => return Err(BlockError::ReadOnly),
                Err(FsError::NoMem) => return Err(BlockError::NoMem),
                Err(_) => return Err(BlockError::Io),
            }
        }
        Ok(done)
    }

    fn flush(&self) -> Result<(), BlockError> {
        let (inode, backing_handle) = {
            let guard = self.state.read();
            let backing = guard.as_ref().ok_or(BlockError::Offline)?;
            (backing.inode.clone(), backing.backing_handle.clone())
        };
        let res = if let Some(handle) = backing_handle {
            handle.fsync()
        } else {
            inode.flush_buffered()
        };
        match res {
            Ok(()) => Ok(()),
            Err(FsError::NotSupported) => Err(BlockError::NotSupported),
            Err(FsError::NoMem) => Err(BlockError::NoMem),
            Err(FsError::ReadOnly) => Err(BlockError::ReadOnly),
            Err(_) => Err(BlockError::Io),
        }
    }
}

struct LoopManager {
    slots: [Option<Arc<LoopBlockDevice>>; MAX_LOOP_DEVICES],
}

impl LoopManager {
    const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_LOOP_DEVICES],
        }
    }
}

static LOOP_MANAGER: Mutex<LoopManager> = Mutex::new(LoopManager::new());

/// Create and publish `/dev/loop{number}` in the block registry and `devfs`.
pub fn add_loop_device(number: u32) -> Result<Arc<LoopBlockDevice>, FsError> {
    let idx = usize::try_from(number).map_err(|_| FsError::Invalid)?;
    if idx >= MAX_LOOP_DEVICES {
        return Err(FsError::Invalid);
    }

    let dev = LoopBlockDevice::try_new(number)?;
    {
        let mut mgr = LOOP_MANAGER.lock();
        if mgr.slots[idx].is_some() {
            return Err(FsError::Exists);
        }
        let blk_dev: Arc<dyn BlockDevice> = dev.clone();
        block::register_device(blk_dev.clone()).map_err(|e| match e {
            BlockError::Busy => FsError::Exists,
            BlockError::NoMem => FsError::NoMem,
            _ => FsError::Io,
        })?;
        if let Err(e) = VFS.register_block_device(dev.name(), blk_dev) {
            let _ = block::unregister_device(dev.name());
            return Err(e);
        }
        mgr.slots[idx] = Some(dev.clone());
    }
    Ok(dev)
}

/// Remove an unbound `/dev/loop{number}` device from `devfs` and block registry.
pub fn remove_loop_device(number: u32) -> Result<(), FsError> {
    let idx = usize::try_from(number).map_err(|_| FsError::Invalid)?;
    if idx >= MAX_LOOP_DEVICES {
        return Err(FsError::NotFound);
    }

    let mut mgr = LOOP_MANAGER.lock();
    let dev = mgr.slots[idx].as_ref().ok_or(FsError::NotFound)?.clone();
    let _ctl = dev.ctl_lock.lock();
    if dev.is_bound() || LoopBlockDevice::has_active_mount(&dev) {
        return Err(FsError::Busy);
    }
    dev.removed.store(true, Ordering::Release);
    let _ = VFS.unregister_block_device(dev.name());
    let _ = block::unregister_device(dev.name());
    mgr.slots[idx] = None;
    Ok(())
}

/// Acquire a [`LoopOpenGuard`] if `blk_dev` is a live registered [`LoopBlockDevice`].
pub(crate) fn acquire_loop_open_guard(blk_dev: &Arc<dyn BlockDevice>) -> Option<LoopOpenGuard> {
    if blk_dev.dev_major() != LOOP_DEV_MAJOR {
        return None;
    }
    let loop_dev = get_loop_device_by_name(blk_dev.name())?;
    let live_blk: Arc<dyn BlockDevice> = loop_dev.clone();
    if (Arc::as_ptr(blk_dev) as *const ()) != (Arc::as_ptr(&live_blk) as *const ()) {
        return None;
    }
    LoopBlockDevice::acquire_open_guard(&loop_dev)
}

/// Trigger `LO_FLAGS_AUTOCLEAR` when the last mount on a loop device or one of
/// its partitions is released.
pub(crate) fn on_block_mount_released(dev_key: usize, parent_key: usize) {
    let target = {
        let mgr = LOOP_MANAGER.lock();
        mgr.slots.iter().find_map(|slot| {
            let dev = slot.as_ref()?;
            let key = LoopBlockDevice::device_lease_key(dev);
            if key == dev_key || (parent_key != 0 && key == parent_key) {
                Some(Arc::clone(dev))
            } else {
                None
            }
        })
    };
    if let Some(dev) = target {
        LoopBlockDevice::try_autoclear(&dev);
    }
}

/// Find the lowest free loop device index, creating a new `/dev/loopN` if all
/// existing ones are bound.
pub fn get_free_loop_device() -> Result<u32, FsError> {
    {
        let mgr = LOOP_MANAGER.lock();
        for (i, slot) in mgr.slots.iter().enumerate() {
            if let Some(dev) = slot {
                if !dev.is_bound() {
                    return Ok(i as u32);
                }
            }
        }
        // Find the first uncreated slot.
        for (i, slot) in mgr.slots.iter().enumerate() {
            if slot.is_none() {
                drop(mgr);
                add_loop_device(i as u32)?;
                return Ok(i as u32);
            }
        }
    }
    Err(FsError::NoSpace)
}

/// Look up a registered [`LoopBlockDevice`] by its device name (e.g. `"loop0"`).
pub fn get_loop_device_by_name(name: &str) -> Option<Arc<LoopBlockDevice>> {
    let rest = name.strip_prefix("loop")?;
    let num: usize = rest.parse().ok()?;
    if num >= MAX_LOOP_DEVICES {
        return None;
    }
    LOOP_MANAGER.lock().slots[num].clone()
}

/// Pre-create `/dev/loop0`..`/dev/loop3` during VFS initialization.
pub fn init_default_loop_devices() {
    for i in 0..DEFAULT_BOOT_LOOP_DEVICES {
        let _ = add_loop_device(i);
    }
}

fn require_cap_sys_admin() -> Result<(), SyscallError> {
    let has_root_cap_admin = current_pid()
        .and_then(|pid| {
            kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                proc.user_ns.is_root()
                    && proc
                        .try_credentials_read()
                        .map(|c| c.has_cap(kernel_core::process::CAP_SYS_ADMIN))
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    let has_admin = kernel_core::current_has_cap_rights(kernel_core::CapRights::ADMIN);
    if has_root_cap_admin || has_admin {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

fn clone_process_file_handle(fd: i32) -> Result<FileHandle, SyscallError> {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let handle_res = kernel_core::process::with_process_ref(pid, |p| {
        let proc = p.lock();
        let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        desc.as_any()
            .downcast_ref::<FileHandle>()
            .cloned()
            .ok_or(SyscallError::ENOTTY)
    })
    .ok_or(SyscallError::ESRCH)?;
    handle_res
}

fn read_user_bytes(user_ptr: u64, dst: &mut [u8]) -> Result<(), SyscallError> {
    if user_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    copy_from_user_safe(dst, user_ptr as *const u8).map_err(|()| SyscallError::EFAULT)
}

fn write_user_bytes(user_ptr: u64, src: &[u8]) -> Result<(), SyscallError> {
    if user_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    copy_to_user_safe(user_ptr as *mut u8, src).map_err(|()| SyscallError::EFAULT)
}

fn decode_loop_info_legacy(raw: &[u8; LOOP_INFO_BYTES]) -> Result<LoopInfo64, SyscallError> {
    // Linux x86_64 `struct loop_info` layout (168 bytes):
    //   0..4    lo_number (i32)
    //   4..8    padding
    //   8..16   lo_device (__kernel_old_dev_t = unsigned long)
    //  16..24   lo_inode (unsigned long)
    //  24..32   lo_rdevice (__kernel_old_dev_t = unsigned long)
    //  32..36   lo_offset (i32)
    //  36..40   lo_encrypt_type (i32)
    //  40..44   lo_encrypt_key_size (i32)
    //  44..48   lo_flags (i32)
    //  48..112  lo_name[64]
    // 112..144  lo_encrypt_key[32]
    // 144..160  lo_init[2] (unsigned long[2])
    // 160..164  reserved[4]
    // 164..168  tail padding
    let mut info = LoopInfo64::default();
    info.lo_number = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    info.lo_device = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    info.lo_inode = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    info.lo_rdevice = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let off_i32 = i32::from_le_bytes(raw[32..36].try_into().unwrap());
    if off_i32 < 0 {
        return Err(SyscallError::EINVAL);
    }
    info.lo_offset = off_i32 as u64;
    info.lo_encrypt_type = u32::from_le_bytes(raw[36..40].try_into().unwrap());
    info.lo_encrypt_key_size = u32::from_le_bytes(raw[40..44].try_into().unwrap());
    info.lo_flags = u32::from_le_bytes(raw[44..48].try_into().unwrap());
    info.lo_file_name.copy_from_slice(&raw[48..112]);
    info.lo_encrypt_key.copy_from_slice(&raw[112..144]);
    info.lo_init[0] = u64::from_le_bytes(raw[144..152].try_into().unwrap());
    info.lo_init[1] = u64::from_le_bytes(raw[152..160].try_into().unwrap());
    Ok(info)
}

fn encode_loop_info_legacy(info: &LoopInfo64) -> [u8; LOOP_INFO_BYTES] {
    let mut raw = [0u8; LOOP_INFO_BYTES];
    raw[0..4].copy_from_slice(&info.lo_number.to_le_bytes());
    raw[8..16].copy_from_slice(&info.lo_device.to_le_bytes());
    raw[16..24].copy_from_slice(&info.lo_inode.to_le_bytes());
    raw[24..32].copy_from_slice(&info.lo_rdevice.to_le_bytes());
    let off_i32 = i32::try_from(info.lo_offset).unwrap_or(i32::MAX);
    raw[32..36].copy_from_slice(&off_i32.to_le_bytes());
    raw[36..40].copy_from_slice(&info.lo_encrypt_type.to_le_bytes());
    raw[40..44].copy_from_slice(&info.lo_encrypt_key_size.to_le_bytes());
    raw[44..48].copy_from_slice(&info.lo_flags.to_le_bytes());
    raw[48..112].copy_from_slice(&info.lo_file_name);
    raw[144..152].copy_from_slice(&info.lo_init[0].to_le_bytes());
    raw[152..160].copy_from_slice(&info.lo_init[1].to_le_bytes());
    raw
}

fn read_loop_info_legacy(user_ptr: u64) -> Result<LoopInfo64, SyscallError> {
    if user_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    let mut raw = [0u8; LOOP_INFO_BYTES];
    read_user_bytes(user_ptr, &mut raw)?;
    decode_loop_info_legacy(&raw)
}

fn write_loop_info_legacy(user_ptr: u64, info: &LoopInfo64) -> Result<(), SyscallError> {
    if user_ptr == 0 {
        return Err(SyscallError::EFAULT);
    }
    let raw = encode_loop_info_legacy(info);
    write_user_bytes(user_ptr, &raw)
}

/// Resolve the live [`LoopBlockDevice`] matching `blk_dev` by identity pointer,
/// preventing a stale fd from a removed `/dev/loopN` from hijacking a newly
/// created device with the same name.
fn resolve_live_loop_device(
    blk_dev: &Arc<dyn BlockDevice>,
) -> Result<Option<Arc<LoopBlockDevice>>, SyscallError> {
    if blk_dev.dev_major() != LOOP_DEV_MAJOR {
        return Ok(None);
    }
    let Some(loop_dev) = get_loop_device_by_name(blk_dev.name()) else {
        return Err(SyscallError::ENXIO);
    };
    let live_blk: Arc<dyn BlockDevice> = loop_dev.clone();
    if (Arc::as_ptr(blk_dev) as *const ()) != (Arc::as_ptr(&live_blk) as *const ()) {
        return Err(SyscallError::ENXIO);
    }
    Ok(Some(loop_dev))
}

/// Dispatch device ioctls for `/dev/loop-control`, `/dev/loopN`, `/dev/fuse`,
/// and generic block devices (`BLK*`).
///
/// Returns `None` if `fd` is not handled by any of these VFS device types so
/// `sys_ioctl` can fall through to console TTY ioctls.
pub fn handle_vfs_device_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<SyscallResult> {
    let handle = match clone_process_file_handle(fd) {
        Ok(h) => h,
        Err(_) => return None,
    };
    // POSIX/Linux: `O_PATH` descriptors cannot perform `ioctl(2)`.
    if handle.flags().is_path() {
        return Some(Err(SyscallError::EBADF));
    }
    let cmd32 = cmd as u32;

    // 1. `/dev/loop-control` ioctls
    if crate::devfs::is_loop_control_inode(handle.inode().as_ref()) {
        return Some(dispatch_loop_control_ioctl(cmd32, arg));
    }

    // 2. `/dev/fuse` ioctls (`FUSE_DEV_IOC_CLONE`)
    if crate::devfs::is_fuse_dev_inode(handle.inode().as_ref()) {
        return Some(crate::fuse::handle_fuse_dev_ioctl(&handle, cmd32, arg));
    }

    // 2.5. Char device ioctls (`/dev/fb0`, `/dev/dri/card0`, `/dev/dsp`, `/dev/snd/*`,
    // `/dev/vsock`, `/dev/mapper/control`, `/dev/rtc0`, `/dev/watchdog`).
    if let Some(res) = crate::dev_ioctls::try_handle_dev_ioctl(&handle, cmd32, arg) {
        return Some(res);
    }

    // 3. Block device ioctls (`BLK*` and `LOOP_*`)
    let blk_dev = crate::devfs::block_device_from_inode(handle.inode().as_ref())?;
    Some(dispatch_block_and_loop_ioctl(&handle, &blk_dev, cmd32, arg))
}

fn dispatch_loop_control_ioctl(cmd: u32, arg: u64) -> SyscallResult {
    match cmd {
        LOOP_CTL_GET_FREE => {
            require_cap_sys_admin()?;
            let idx = get_free_loop_device().map_err(fs_error_to_syscall)?;
            Ok(idx as usize)
        }
        LOOP_CTL_ADD => {
            require_cap_sys_admin()?;
            let num = i32::try_from(arg as i64).map_err(|_| SyscallError::EINVAL)?;
            if num < 0 {
                return Err(SyscallError::EINVAL);
            }
            add_loop_device(num as u32).map_err(fs_error_to_syscall)?;
            Ok(num as usize)
        }
        LOOP_CTL_REMOVE => {
            require_cap_sys_admin()?;
            let num = i32::try_from(arg as i64).map_err(|_| SyscallError::EINVAL)?;
            if num < 0 {
                return Err(SyscallError::EINVAL);
            }
            remove_loop_device(num as u32).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

/// Global lock serializing non-loop whole-disk `BLKRRPART` partition rescans
/// and `O_EXCL` whole-disk opens.
pub(crate) static BLOCK_RESCAN_LOCK: Mutex<()> = Mutex::new(());

/// Rescan GPT/MBR partitions on a non-loop whole-disk block device
/// (`/dev/vda`, `/dev/sda`, `/dev/nvme0n1`, etc.) for Linux `BLKRRPART`.
///
/// Serializes against concurrent rescans and acquires (or reuses an `O_EXCL`
/// caller's) whole-disk [`BlockMountLease`] across the rescan window so neither
/// the whole disk nor any of its partitions can be mounted or opened during
/// replacement.
pub(crate) fn rescan_block_device_partitions_in(
    vfs: &crate::manager::Vfs,
    blk_dev: &Arc<dyn BlockDevice>,
) -> Result<usize, FsError> {
    rescan_block_device_partitions_with_inode(vfs, blk_dev, None)
}

pub(crate) fn rescan_block_device_partitions_with_inode(
    vfs: &crate::manager::Vfs,
    blk_dev: &Arc<dyn BlockDevice>,
    caller_inode: Option<&dyn crate::traits::Inode>,
) -> Result<usize, FsError> {
    if blk_dev.parent_name().is_some() {
        return Err(FsError::Invalid);
    }
    if blk_dev.as_dm_device().is_some() {
        return Err(FsError::NotSupported);
    }
    let disk_name = blk_dev.name();
    let live = block::get_device(disk_name).ok_or(FsError::NoDevice)?;
    if !Arc::ptr_eq(&live, blk_dev) {
        return Err(FsError::NoDevice);
    }

    let _rescan_guard = BLOCK_RESCAN_LOCK.lock();
    if block::dm::GLOBAL_DM_REGISTRY
        .lock()
        .is_device_referenced(disk_name)
    {
        return Err(FsError::Busy);
    }

    let dev_key = Arc::as_ptr(blk_dev) as *const () as usize;
    let excl_state =
        caller_inode.and_then(|inode| crate::devfs::excl_whole_disk_state(inode, dev_key));
    let raw_writer_lock =
        caller_inode.and_then(|inode| crate::devfs::raw_writer_whole_disk_lock(inode, dev_key));
    // Serialize discovery through commit against concurrent `write_at` through a
    // duplicated `O_EXCL` or sole `O_RDWR` descriptor.
    let _excl_io_guard = excl_state.map(|(_, _, io_lock)| io_lock.lock());
    let _raw_wr_io_guard = raw_writer_lock.map(|io_lock| io_lock.lock());

    // If the caller already holds an `O_EXCL` whole-disk descriptor for this
    // exact device, reuse its unbroken lease and child-retirement claim;
    // otherwise acquire a transient lease (exempting only the caller's own sole
    // `O_RDWR` raw writer slot if applicable).
    let _transient_lease = if excl_state.is_none() {
        Some(BlockMountLease::acquire_for_rescan(
            dev_key,
            raw_writer_lock.is_some(),
        )?)
    } else {
        None
    };

    let all_names = block::list_devices().map_err(|_| FsError::Io)?;
    let mut old_parts: Vec<(String, Arc<dyn BlockDevice>)> = Vec::new();
    for name in all_names {
        if let Some(dev) = block::get_device(&name) {
            if dev.parent_name() == Some(disk_name) {
                old_parts.try_reserve(1).map_err(|_| FsError::NoMem)?;
                // lint-fallible: PREALLOCATED(try_reserve(1) above)
                old_parts.push((name, dev));
            }
        }
    }

    // For non-`O_EXCL` rescans, atomically close admission on all existing child
    // partitions, failing with `Busy` if any partition still has an open
    // descriptor, mount, or DM table holder. (`O_EXCL` already retired them.)
    if excl_state.is_none() {
        for (idx, (_, dev)) in old_parts.iter().enumerate() {
            if let Some(part) = dev.as_partition_device() {
                if part.try_begin_retire().is_err() {
                    for (_, prev_dev) in &old_parts[..idx] {
                        if let Some(prev_part) = prev_dev.as_partition_device() {
                            prev_part.cancel_retire();
                        }
                    }
                    return Err(FsError::Busy);
                }
            }
        }
    }

    let rollback_old_retire = |parts: &[(String, Arc<dyn BlockDevice>)]| {
        if excl_state.is_none() {
            for (_, dev) in parts {
                if let Some(part) = dev.as_partition_device() {
                    part.cancel_retire();
                }
            }
        }
    };

    // Stage strict partition discovery and staged device construction BEFORE
    // removing old nodes. Staged partitions start closed (`retired = true`) to
    // opens, mounts, and I/O until commit.
    let staged_new = match block::partition::scan_partitions_strict(blk_dev.as_ref())
        .and_then(|descs| block::partition::build_staged_partition_devices(blk_dev, descs))
    {
        Ok(parts) => parts,
        Err(e) => {
            rollback_old_retire(&old_parts);
            return Err(match e {
                BlockError::NoMem => FsError::NoMem,
                BlockError::Invalid => FsError::Invalid,
                _ => FsError::Io,
            });
        }
    };

    // Pre-allocate all replacement devfs entries and slice views BEFORE mutating
    // either `block::BLOCK_REGISTRY` or `devfs`.
    let prepared_devfs = match vfs.prepare_block_device_entries(&staged_new) {
        Ok(entries) => entries,
        Err(err) => {
            rollback_old_retire(&old_parts);
            return Err(err);
        }
    };

    let mut old_name_refs: Vec<&str> = Vec::new();
    let mut new_name_refs: Vec<&str> = Vec::new();
    let mut new_devs: Vec<Arc<dyn BlockDevice>> = Vec::new();
    let mut removed_devfs_scratch: Vec<(Arc<dyn crate::traits::Inode>, Option<u64>)> = Vec::new();
    if old_name_refs.try_reserve_exact(old_parts.len()).is_err()
        || new_name_refs.try_reserve_exact(staged_new.len()).is_err()
        || new_devs.try_reserve_exact(staged_new.len()).is_err()
        || removed_devfs_scratch
            .try_reserve_exact(old_parts.len())
            .is_err()
    {
        rollback_old_retire(&old_parts);
        return Err(FsError::NoMem);
    }
    for (part_name, _) in &old_parts {
        // lint-fallible: PREALLOCATED(try_reserve_exact(old_parts.len()) above)
        old_name_refs.push(part_name.as_str());
    }
    for (part_name, part_dev) in &staged_new {
        // lint-fallible: PREALLOCATED(try_reserve_exact(staged_new.len()) above)
        new_name_refs.push(part_name.as_str());
        // lint-fallible: PREALLOCATED(try_reserve_exact(staged_new.len()) above)
        new_devs.push(Arc::clone(part_dev));
    }

    // If `O_EXCL`, pre-allocate replacement `held_children` vector before swap.
    let mut excl_new_children: Vec<Arc<dyn BlockDevice>> = Vec::new();
    if excl_state.is_some() {
        if excl_new_children
            .try_reserve_exact(staged_new.len())
            .is_err()
        {
            return Err(FsError::NoMem);
        }
        for (_, part_dev) in &staged_new {
            // lint-fallible: PREALLOCATED(try_reserve_exact(staged_new.len()) above)
            excl_new_children.push(Arc::clone(part_dev));
        }
    }

    // Atomically swap entries in `block::BLOCK_REGISTRY` under a single write
    // lock while `staged_new` remain closed.
    let reg_backup = match block::replace_devices(&old_name_refs, &new_devs) {
        Ok(b) => b,
        Err(e) => {
            rollback_old_retire(&old_parts);
            return Err(match e {
                BlockError::NoMem => FsError::NoMem,
                BlockError::Busy => FsError::Busy,
                BlockError::Invalid => FsError::Invalid,
                _ => FsError::Io,
            });
        }
    };

    // Atomically swap `devfs` entries with zero allocations; on failure restore
    // `block` registry entries into their exact original slots and minors.
    if let Err(err) =
        vfs.commit_block_device_replacement(&old_name_refs, prepared_devfs, removed_devfs_scratch)
    {
        block::restore_devices(&new_name_refs, reg_backup);
        rollback_old_retire(&old_parts);
        return Err(err);
    }

    // Commit point: for `O_EXCL`, record the confirmed new children and clear
    // `dirty_since_rescan` so closing the handle publishes them safely;
    // otherwise open admission immediately.
    if let Some((held, dirty_flag, _)) = excl_state {
        *held.lock() = excl_new_children;
        dirty_flag.store(false, Ordering::Release);
    } else {
        for (_, part_dev) in &staged_new {
            if let Some(part) = part_dev.as_partition_device() {
                part.publish();
            }
        }
    }

    Ok(staged_new.len())
}

/// Rescan partitions on a whole-disk block device in the global [`VFS`].
pub fn rescan_block_device_partitions(blk_dev: &Arc<dyn BlockDevice>) -> Result<usize, FsError> {
    rescan_block_device_partitions_in(&VFS, blk_dev)
}

fn dispatch_block_and_loop_ioctl(
    dev_handle: &FileHandle,
    blk_dev: &Arc<dyn BlockDevice>,
    cmd: u32,
    arg: u64,
) -> SyscallResult {
    // Generic Linux block-device ioctls (supported on virtio-blk, NVMe, partitions, loop).
    match cmd {
        BLKGETSIZE64 => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let bytes = blk_dev
                .geometry()
                .map_err(|_| SyscallError::EIO)?
                .capacity_bytes();
            write_user_bytes(arg, &bytes.to_le_bytes())?;
            return Ok(0);
        }
        BLKGETSIZE => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let sectors_512 = blk_dev
                .geometry()
                .map_err(|_| SyscallError::EIO)?
                .capacity_bytes()
                / 512;
            write_user_bytes(arg, &(sectors_512 as u64).to_le_bytes())?;
            return Ok(0);
        }
        BLKSSZGET => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let sz = blk_dev.sector_size() as i32;
            write_user_bytes(arg, &sz.to_le_bytes())?;
            return Ok(0);
        }
        BLKBSZGET => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let sz = blk_dev.sector_size() as i32;
            write_user_bytes(arg, &sz.to_le_bytes())?;
            return Ok(0);
        }
        BLKROSET => {
            require_cap_sys_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; 4];
            read_user_bytes(arg, &mut raw)?;
            let ro = i32::from_le_bytes(raw) != 0;
            if let Some(loop_dev) = resolve_live_loop_device(blk_dev)? {
                LoopBlockDevice::set_read_only(&loop_dev, ro).map_err(fs_error_to_syscall)?;
                return Ok(0);
            }
            return Err(SyscallError::EOPNOTSUPP);
        }
        BLKROGET => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let ro: i32 = if blk_dev.is_read_only() { 1 } else { 0 };
            write_user_bytes(arg, &ro.to_le_bytes())?;
            return Ok(0);
        }
        BLKFLSBUF => {
            require_cap_sys_admin()?;
            match blk_dev.flush() {
                Ok(()) | Err(BlockError::NotSupported) => return Ok(0),
                Err(_) => return Err(SyscallError::EIO),
            }
        }
        BLKRRPART => {
            require_cap_sys_admin()?;
            if let Some(loop_dev) = resolve_live_loop_device(blk_dev)? {
                LoopBlockDevice::rescan_partitions(&loop_dev).map_err(fs_error_to_syscall)?;
                return Ok(0);
            }
            rescan_block_device_partitions_with_inode(
                &VFS,
                blk_dev,
                Some(dev_handle.inode().as_ref()),
            )
            .map_err(fs_error_to_syscall)?;
            return Ok(0);
        }
        _ => {}
    }

    // Loop-specific ioctls (`/dev/loopN`).
    let Some(loop_dev) = resolve_live_loop_device(blk_dev)? else {
        return Err(SyscallError::ENOTTY);
    };

    match cmd {
        LOOP_SET_FD => {
            require_cap_sys_admin()?;
            let backing_fd = i32::try_from(arg as i64).map_err(|_| SyscallError::EBADF)?;
            let backing_handle = clone_process_file_handle(backing_fd)?;
            if backing_handle.flags().is_path() || !backing_handle.flags().is_readable() {
                return Err(SyscallError::EBADF);
            }
            let backing_writable = backing_handle.flags().is_writable();
            let readonly = !backing_writable || !dev_handle.flags().is_writable();
            let backing_inode = backing_handle.inode().clone();
            LoopBlockDevice::set_backing_with_handle(
                &loop_dev,
                backing_inode,
                Some(backing_handle),
                backing_writable,
                readonly,
                None,
                None,
            )
            .map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_CONFIGURE => {
            require_cap_sys_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; LOOP_CONFIG_BYTES];
            read_user_bytes(arg, &mut raw)?;
            if raw[8 + LOOP_INFO64_BYTES..].iter().any(|&b| b != 0) {
                return Err(SyscallError::EINVAL);
            }
            let backing_fd = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as i32;
            let block_size = u32::from_le_bytes(raw[4..8].try_into().unwrap());
            let info_bytes: [u8; LOOP_INFO64_BYTES] =
                raw[8..8 + LOOP_INFO64_BYTES].try_into().unwrap();
            let info = LoopInfo64::from_bytes(&info_bytes);

            let backing_handle = clone_process_file_handle(backing_fd)?;
            if backing_handle.flags().is_path() || !backing_handle.flags().is_readable() {
                return Err(SyscallError::EBADF);
            }
            let backing_writable = backing_handle.flags().is_writable();
            let req_ro = (info.lo_flags & LO_FLAGS_READ_ONLY) != 0;
            if !req_ro && !backing_writable {
                return Err(SyscallError::EACCES);
            }
            let readonly = req_ro || !backing_writable;
            let backing_inode = backing_handle.inode().clone();
            LoopBlockDevice::set_backing_with_handle(
                &loop_dev,
                backing_inode,
                Some(backing_handle),
                backing_writable,
                readonly,
                Some(&info),
                Some(block_size),
            )
            .map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_CLR_FD => {
            require_cap_sys_admin()?;
            LoopBlockDevice::clear_backing(&loop_dev).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_GET_STATUS64 => {
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let info = loop_dev.get_status64().map_err(fs_error_to_syscall)?;
            write_user_bytes(arg, &info.to_bytes())?;
            Ok(0)
        }
        LOOP_SET_STATUS64 => {
            require_cap_sys_admin()?;
            if arg == 0 {
                return Err(SyscallError::EFAULT);
            }
            let mut raw = [0u8; LOOP_INFO64_BYTES];
            read_user_bytes(arg, &mut raw)?;
            let info = LoopInfo64::from_bytes(&raw);
            LoopBlockDevice::set_status64(&loop_dev, &info).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_GET_STATUS => {
            let info = loop_dev.get_status64().map_err(fs_error_to_syscall)?;
            write_loop_info_legacy(arg, &info)?;
            Ok(0)
        }
        LOOP_SET_STATUS => {
            require_cap_sys_admin()?;
            let info = read_loop_info_legacy(arg)?;
            LoopBlockDevice::set_status64(&loop_dev, &info).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_SET_CAPACITY => {
            require_cap_sys_admin()?;
            LoopBlockDevice::refresh_capacity(&loop_dev).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_SET_BLOCK_SIZE => {
            require_cap_sys_admin()?;
            let bs = u32::try_from(arg).map_err(|_| SyscallError::EINVAL)?;
            LoopBlockDevice::set_block_size(&loop_dev, bs).map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_SET_DIRECT_IO => {
            require_cap_sys_admin()?;
            loop_dev
                .set_direct_io(arg != 0)
                .map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fat32::{format_fat32_buffer, Fat32Fs};
    use crate::ramfs::RamFs;
    use crate::topology;
    use crate::traits::FileSystem;
    use crate::types::FileMode;

    #[test]
    fn test_loop_device_bind_fat32_mount_and_busy_detach() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let guard = topology::write();
        let ctx = guard.setup(0, 0);

        let img_file = ram
            .create(&root, "disk.img", FileMode::regular(0o644), &ctx)
            .expect("create disk.img");
        let fat_bytes = format_fat32_buffer(128, 1);
        assert_eq!(
            img_file.write_at(0, &fat_bytes).expect("write img"),
            fat_bytes.len()
        );

        let loop_dev = LoopBlockDevice::try_new(12).expect("new loop");
        assert_eq!(loop_dev.dev_major(), LOOP_DEV_MAJOR);
        assert_eq!(loop_dev.dev_minor_override(), Some(12));
        assert_eq!(loop_dev.capacity_sectors(), 0);

        LoopBlockDevice::set_backing(&loop_dev, img_file.clone(), false, None, None)
            .expect("attach backing");
        assert_eq!(loop_dev.capacity_sectors(), 128);

        // Mount FAT32 directly over the loop block device.
        let blk: Arc<dyn BlockDevice> = loop_dev.clone();
        let fat_fs = Fat32Fs::mount(blk).expect("mount fat32 on loop");

        // Detach must fail with EBUSY while mounted.
        assert!(matches!(
            LoopBlockDevice::clear_backing(&loop_dev),
            Err(FsError::Busy)
        ));

        // Write a file inside the loop-mounted FAT32 filesystem and sync.
        let fat_root = fat_fs.root_inode();
        let f = fat_fs
            .create(&fat_root, "loop_hello.txt", FileMode::regular(0o644), &ctx)
            .expect("create on loop fat32");
        assert_eq!(f.write_at(0, b"via-loop!").expect("write"), 9);
        fat_fs.sync().expect("sync");
        drop(f);
        drop(fat_root);
        drop(fat_fs);

        // Now unmount is complete; detaching succeeds.
        LoopBlockDevice::clear_backing(&loop_dev).expect("clear backing");
        assert!(!loop_dev.is_bound());
        assert_eq!(loop_dev.capacity_sectors(), 0);

        // Re-attach read-only with offset=0 and verify data persisted in the backing file.
        LoopBlockDevice::set_backing(&loop_dev, img_file, true, None, None).expect("reattach ro");
        assert!(loop_dev.is_read_only());
        let blk2: Arc<dyn BlockDevice> = loop_dev.clone();
        let fat_fs2 = Fat32Fs::mount(blk2).expect("remount ro");
        let f2 = fat_fs2
            .lookup(&fat_fs2.root_inode(), "loop_hello.txt")
            .expect("lookup persisted");
        let mut buf = [0u8; 16];
        assert_eq!(f2.read_at(0, &mut buf).expect("read"), 9);
        assert_eq!(&buf[..9], b"via-loop!");
    }

    #[test]
    fn test_loop_device_offset_and_sizelimit() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let guard = topology::write();
        let ctx = guard.setup(0, 0);

        let file = ram
            .create(&root, "sliced.bin", FileMode::regular(0o644), &ctx)
            .expect("create");
        let mut raw = alloc::vec![0u8; 4096];
        for i in 0..512 {
            raw[1024 + i] = 0xAB;
        }
        assert_eq!(file.write_at(0, &raw).expect("write"), raw.len());

        let loop_dev = LoopBlockDevice::try_new(13).expect("new loop");
        let mut info = LoopInfo64::default();
        info.lo_offset = 1024;
        info.lo_sizelimit = 1024; // 2 sectors of 512B
        LoopBlockDevice::set_backing(&loop_dev, file, false, Some(&info), Some(512))
            .expect("attach with offset");
        assert_eq!(loop_dev.capacity_sectors(), 2);

        let mut sec0 = [0u8; 512];
        assert_eq!(loop_dev.read_sync(0, &mut sec0).expect("read sec0"), 512);
        assert!(sec0.iter().all(|&b| b == 0xAB));

        // Reading beyond sizelimit fails with Invalid.
        let mut oob = [0u8; 512];
        assert!(matches!(
            loop_dev.read_sync(2, &mut oob),
            Err(BlockError::Invalid)
        ));
    }

    #[test]
    fn test_loop_info_legacy_x86_64_abi_offsets() {
        let mut info = LoopInfo64::default();
        info.lo_number = 3;
        info.lo_device = 0x1122_3344_5566_7788;
        info.lo_inode = 0xAABB_CCDD_EEFF_0011;
        info.lo_rdevice = 0x0703;
        info.lo_offset = 4096;
        info.lo_flags = LO_FLAGS_AUTOCLEAR | LO_FLAGS_READ_ONLY;
        info.lo_file_name[..5].copy_from_slice(b"a.img");
        info.lo_init = [0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321];

        let raw = encode_loop_info_legacy(&info);
        assert_eq!(raw.len(), 168);
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 3);
        assert_eq!(
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            info.lo_device
        );
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            info.lo_inode
        );
        assert_eq!(
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            info.lo_rdevice
        );
        assert_eq!(i32::from_le_bytes(raw[32..36].try_into().unwrap()), 4096);
        assert_eq!(
            u32::from_le_bytes(raw[44..48].try_into().unwrap()),
            info.lo_flags
        );
        assert_eq!(&raw[48..53], b"a.img");
        assert_eq!(
            u64::from_le_bytes(raw[144..152].try_into().unwrap()),
            info.lo_init[0]
        );
        assert_eq!(
            u64::from_le_bytes(raw[152..160].try_into().unwrap()),
            info.lo_init[1]
        );

        let decoded = decode_loop_info_legacy(&raw).expect("decode");
        assert_eq!(decoded.lo_number, info.lo_number);
        assert_eq!(decoded.lo_device, info.lo_device);
        assert_eq!(decoded.lo_inode, info.lo_inode);
        assert_eq!(decoded.lo_rdevice, info.lo_rdevice);
        assert_eq!(decoded.lo_offset, info.lo_offset);
        assert_eq!(decoded.lo_flags, info.lo_flags);
        assert_eq!(&decoded.lo_file_name[..5], b"a.img");
        assert_eq!(decoded.lo_init, info.lo_init);
    }

    #[test]
    fn test_loop_autoclear_on_last_open_guard_drop() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let guard = topology::write();
        let ctx = guard.setup(0, 0);

        let file = ram
            .create(&root, "auto.img", FileMode::regular(0o644), &ctx)
            .expect("create");
        let raw = alloc::vec![0u8; 1024];
        assert_eq!(file.write_at(0, &raw).expect("write"), raw.len());

        let loop_dev = LoopBlockDevice::try_new(14).expect("new loop");
        let g1 = LoopBlockDevice::acquire_open_guard(&loop_dev).expect("open 1");
        let g2 = LoopBlockDevice::acquire_open_guard(&loop_dev).expect("open 2");
        assert_eq!(loop_dev.open_count(), 2);

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&loop_dev, file, false, Some(&info), None)
            .expect("attach with autoclear");
        assert!(loop_dev.is_bound());

        // Closing one descriptor keeps backing attached while another remains open.
        drop(g1);
        assert!(loop_dev.is_bound());
        assert_eq!(loop_dev.open_count(), 1);

        // Closing the final open descriptor triggers automatic detach.
        drop(g2);
        assert_eq!(loop_dev.open_count(), 0);
        assert!(!loop_dev.is_bound());
    }

    struct MemDisk {
        name: &'static str,
        data: Mutex<Vec<u8>>,
        fail_reads: AtomicBool,
        durability: DurabilityGuarantee,
    }

    impl BlockDevice for MemDisk {
        fn name(&self) -> &str {
            self.name
        }
        fn sector_size(&self) -> u32 {
            512
        }
        fn capacity_sectors(&self) -> u64 {
            (self.data.lock().len() / 512) as u64
        }
        fn is_read_only(&self) -> bool {
            false
        }
        fn durability(&self) -> DurabilityGuarantee {
            self.durability
        }
        fn flush(&self) -> Result<(), BlockError> {
            match self.durability {
                DurabilityGuarantee::WriteThrough | DurabilityGuarantee::FlushBarrier => Ok(()),
                DurabilityGuarantee::Unsupported => Err(BlockError::NotSupported),
            }
        }
        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            if self.fail_reads.load(Ordering::Acquire) {
                return Err(BlockError::Io);
            }
            let off = (sector as usize)
                .checked_mul(512)
                .ok_or(BlockError::Invalid)?;
            let data = self.data.lock();
            if off.checked_add(buf.len()).is_none_or(|e| e > data.len()) {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&data[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            let off = (sector as usize)
                .checked_mul(512)
                .ok_or(BlockError::Invalid)?;
            let mut data = self.data.lock();
            if off.checked_add(buf.len()).is_none_or(|e| e > data.len()) {
                return Err(BlockError::Invalid);
            }
            data[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn test_whole_disk_blkrrpart_rescan_and_busy_guard() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let devfs = vfs.install_test_devfs();

        let mem = Arc::new(MemDisk {
            name: "vdtest0",
            data: Mutex::new(alloc::vec![0u8; 4096 * 512]),
            fail_reads: AtomicBool::new(false),
            durability: DurabilityGuarantee::FlushBarrier,
        });
        let disk: Arc<dyn BlockDevice> = mem.clone();
        block::register_device(disk.clone()).expect("register vdtest0");
        vfs.register_block_device("vdtest0", disk.clone())
            .expect("devfs vdtest0");

        // Initially blank disk has 0 partitions.
        assert_eq!(rescan_block_device_partitions_in(&vfs, &disk), Ok(0));

        // Write a valid single-partition MBR on LBA 0.
        let mut mbr = [0u8; 512];
        mbr[446 + 4] = 0x83; // Linux
        mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        mbr[446 + 12..446 + 16].copy_from_slice(&1024u32.to_le_bytes());
        mbr[510] = 0x55;
        mbr[511] = 0xAA;
        disk.write_sync(0, &mbr).expect("write mbr");

        assert_eq!(rescan_block_device_partitions_in(&vfs, &disk), Ok(1));
        let p1 = block::get_device("vdtest0p1").expect("vdtest0p1 registered");
        assert_eq!(p1.capacity_sectors(), 1024);

        // Rescan on a partition itself must fail with Invalid (EINVAL).
        assert_eq!(
            rescan_block_device_partitions_in(&vfs, &p1),
            Err(FsError::Invalid)
        );

        // Rescan while a child partition has an open descriptor must fail with Busy (EBUSY).
        let p1_inode = devfs
            .lookup(&devfs.root_inode(), "vdtest0p1")
            .expect("lookup vdtest0p1");
        let p1_prepared = crate::PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(devfs.clone());
        let p1_fd = p1_inode
            .open(
                crate::OpenFlags::new(crate::OpenFlags::O_RDONLY),
                p1_prepared,
            )
            .expect("open vdtest0p1");
        assert_eq!(
            rescan_block_device_partitions_in(&vfs, &disk),
            Err(FsError::Busy)
        );
        // fsync on live FlushBarrier partition succeeds.
        assert_eq!(
            p1_fd
                .as_any()
                .downcast_ref::<crate::FileHandle>()
                .expect("FileHandle")
                .fsync(),
            Ok(())
        );
        drop(p1_fd);

        // Transient I/O error during rescan fails with Io and preserves existing partitions.
        mem.fail_reads.store(true, Ordering::Release);
        assert_eq!(
            rescan_block_device_partitions_in(&vfs, &disk),
            Err(FsError::Io)
        );
        mem.fail_reads.store(false, Ordering::Release);
        assert!(block::get_device("vdtest0p1").is_some());

        // Rescan while a child partition holds a mount lease must fail with Busy (EBUSY).
        let p1_key = Arc::as_ptr(&p1) as *const () as usize;
        let disk_key = Arc::as_ptr(&disk) as *const () as usize;
        let lease =
            BlockMountLease::acquire_for_device(&p1, p1_key, disk_key).expect("mount lease");
        assert_eq!(
            rescan_block_device_partitions_in(&vfs, &disk),
            Err(FsError::Busy)
        );
        drop(lease);

        // Wipe MBR and rescan -> old partition removed and retired cleanly.
        disk.write_sync(0, &[0u8; 512]).expect("wipe mbr");
        assert_eq!(rescan_block_device_partitions_in(&vfs, &disk), Ok(0));
        assert!(block::get_device("vdtest0p1").is_none());
        // Retired partition handle rejects subsequent I/O and mount leases.
        let mut scratch = [0u8; 512];
        assert_eq!(p1.read_sync(0, &mut scratch), Err(BlockError::Offline));
        assert_eq!(
            BlockMountLease::acquire_for_device(&p1, p1_key, disk_key).err(),
            Some(FsError::NoDevice)
        );

        // Unsupported durability fails raw fsync with NotSupported.
        let unsup: Arc<dyn BlockDevice> = Arc::new(MemDisk {
            name: "vdunsup0",
            data: Mutex::new(alloc::vec![0u8; 64 * 512]),
            fail_reads: AtomicBool::new(false),
            durability: DurabilityGuarantee::Unsupported,
        });
        vfs.register_block_device("vdunsup0", unsup.clone())
            .expect("devfs vdunsup0");
        let unsup_inode = devfs
            .lookup(&devfs.root_inode(), "vdunsup0")
            .expect("lookup vdunsup0");
        let unsup_prepared = crate::PreparedFileHandle::try_new()
            .expect("prepared")
            .bind_filesystem(devfs.clone());
        let unsup_fd = unsup_inode
            .open(
                crate::OpenFlags::new(crate::OpenFlags::O_RDONLY),
                unsup_prepared,
            )
            .expect("open vdunsup0");
        assert_eq!(
            unsup_fd
                .as_any()
                .downcast_ref::<crate::FileHandle>()
                .expect("FileHandle")
                .fsync(),
            Err(FsError::NotSupported)
        );
        drop(unsup_fd);

        let _ = vfs.unregister_block_device("vdunsup0");
        let _ = vfs.unregister_block_device("vdtest0");
        let _ = block::unregister_device("vdtest0");
    }
}
