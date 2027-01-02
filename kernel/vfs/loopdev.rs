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

/// RAII residency pin preventing a swap-capable backing inode (e.g. `tmpfs`)
/// from being swapped out while bound to a loop device so stacked filesystem
/// I/O beneath spinlocks can never recurse into `swap_in_kernel_page`.
struct LoopSwapPin {
    inode: Arc<dyn crate::traits::Inode>,
}

impl Drop for LoopSwapPin {
    fn drop(&mut self) {
        self.inode.unpin_resident_for_loop();
    }
}

type PinnedLoopBacking = (Arc<dyn crate::traits::Inode>, Option<Arc<LoopSwapPin>>);

/// Resolve any stacked wrapper inode (e.g. OverlayFS) to its concrete regular
/// backing inode and pin swap-capable storage resident in RAM strictly outside
/// all loop/DM/rescan locks.
fn resolve_and_pin_loop_backing(
    mut inode: Arc<dyn crate::traits::Inode>,
    writable: bool,
) -> Result<PinnedLoopBacking, FsError> {
    const MAX_RESOLVE_DEPTH: usize = 8;
    for _ in 0..MAX_RESOLVE_DEPTH {
        match inode.resolve_loop_backing_inode(writable)? {
            Some(next) => inode = next,
            None => break,
        }
    }
    if inode.resolve_loop_backing_inode(writable)?.is_some() {
        return Err(FsError::Invalid);
    }
    if crate::fuse::is_fuse_inode(inode.as_ref())
        || crate::virtiofs::is_virtiofs_inode(inode.as_ref())
    {
        return Err(FsError::Invalid);
    }
    let pin = if inode.pin_resident_for_loop()? {
        let guard = LoopSwapPin {
            inode: Arc::clone(&inode),
        };
        Some(Arc::try_new(guard).map_err(|_| FsError::NoMem)?)
    } else {
        None
    };
    Ok((inode, pin))
}

struct LoopBacking {
    inode: Arc<dyn crate::traits::Inode>,
    /// Retained backing open-file description pinning the underlying mount
    /// (`FileLifetime::Mount`) and writer reservation (`writable_mount_guard`)
    /// so `umount` and `mount -o remount,ro` fail with `EBUSY` while attached,
    /// and routing raw loop `flush()` through `FileHandle::fsync()`.
    backing_handle: Option<Arc<FileHandle>>,
    /// Shared residency pin keeping swap-capable backing inodes (`tmpfs`) in RAM
    /// across both the committed binding and every active request snapshot so
    /// concurrent `LOOP_CLR_FD` can never drop the pin beneath in-flight I/O.
    swap_pin: Option<Arc<LoopSwapPin>>,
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
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
                Some(c.saturating_sub(1))
            })
            .unwrap_or(0);
        if prev <= 1 {
            LoopBlockDevice::try_autoclear(&self.dev);
        }
    }
}

/// Global fast-path indicator that a `try_autoclear` deferred due to
/// `BLOCK_RESCAN_LOCK` contention and needs a retry upon lock release.
static HAS_RESCAN_CONTENTION_RETRY: AtomicBool = AtomicBool::new(false);

/// Persistent global indicator that at least one [`LoopBlockDevice`] has been
/// deferred awaiting DM table retirement (`loop_is_referenced_by_dm`). Never
/// cleared speculatively before scanning so concurrent DM retirements cannot
/// miss an in-flight retry pass.
static DM_DEFERRED_PENDING: AtomicBool = AtomicBool::new(false);

/// Monotonic epoch incremented by every DM table retirement notification
/// (`retry_pending_autoclears`) to close the Dekker window against concurrent
/// `loop_is_referenced_by_dm` checks and in-progress retry scans.
static DM_RETIRE_EPOCH: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// RAII guard for `BLOCK_RESCAN_LOCK` that retries any contention-deferred
/// `LO_FLAGS_AUTOCLEAR` detachments strictly AFTER releasing the lock.
pub(crate) struct RescanAutoclearGuard(Option<spin::MutexGuard<'static, ()>>);

impl RescanAutoclearGuard {
    fn lock() -> Self {
        Self(Some(BLOCK_RESCAN_LOCK.lock()))
    }
}

impl Drop for RescanAutoclearGuard {
    fn drop(&mut self) {
        self.0.take();
        // Dekker barrier paired with `try_autoclear_inner` publishing
        // `autoclear_pending` + `HAS_RESCAN_CONTENTION_RETRY` before `try_lock()`.
        core::sync::atomic::fence(Ordering::SeqCst);
        if HAS_RESCAN_CONTENTION_RETRY.load(Ordering::Acquire) {
            retry_rescan_contention_autoclears();
        }
    }
}

/// Acquire `BLOCK_RESCAN_LOCK` with automatic post-release retry of any
/// `LO_FLAGS_AUTOCLEAR` detachments deferred due to lock contention.
pub(crate) fn lock_block_rescan() -> RescanAutoclearGuard {
    RescanAutoclearGuard::lock()
}

/// Loop block device (`/dev/loopN`) backed by a VFS regular file.
pub struct LoopBlockDevice {
    number: u32,
    name: String,
    /// Serializes control transitions (`set_backing`, `clear_backing`,
    /// `set_status64`, `set_block_size`, `rescan_partitions`, `set_read_only`,
    /// `remove_loop_device`).
    /// Lock order: `BLOCK_RESCAN_LOCK` -> `LOOP_MANAGER` -> `ctl_lock` ->
    /// `ACTIVE_BLOCK_MOUNTS` / `DM_GRAPH_LOCK` -> `GLOBAL_DM_REGISTRY` -> `state`.
    /// `GLOBAL_DM_REGISTRY` is NEVER acquired while holding `state`, and all
    /// `BlockDevice` metadata queries read lock-free atomic mirrors below.
    ctl_lock: Mutex<()>,
    state: RwLock<Option<LoopBacking>>,
    default_block_size: Mutex<u32>,
    open_count: AtomicU32,
    /// Active DM table backing-lifetime leases (incremented under `state.read()`
    /// in `try_acquire_dm_backing_lease` and decremented on `DmTable::drop`),
    /// preventing whole-loop detachment across direct Rust DM publication.
    dm_backing_leases: AtomicU32,
    /// `true` while a transactional loop configuration or partition-replacement
    /// swap is in progress under `ctl_lock` + `BLOCK_RESCAN_LOCK`, rejecting
    /// concurrent `try_acquire_dm_backing_lease()` calls until commit/rollback.
    configuring: AtomicBool,
    removed: AtomicBool,
    autoclear_pending: AtomicBool,
    /// Monotonic generation incremented on every backing bind/detach or
    /// geometry/block-size transition so `DM_TABLE_LOAD` rejects stale tables
    /// prepared across concurrent loop rebinding or resizing.
    binding_gen: core::sync::atomic::AtomicU64,
    /// Seqlock + atomic mirrors for lock-free `BlockDevice` metadata queries
    /// (`sector_size`, `capacity_sectors`, `geometry`, `is_read_only`,
    /// `durability`), eliminating any `GLOBAL_DM_REGISTRY` <-> `state` lock edge.
    cached_geom_seq: core::sync::atomic::AtomicU64,
    cached_bound: AtomicBool,
    cached_sector_size: AtomicU32,
    cached_capacity_sectors: core::sync::atomic::AtomicU64,
    cached_read_only: AtomicBool,
}

impl LoopBlockDevice {
    pub fn try_new(number: u32) -> Result<Arc<Self>, FsError> {
        block::partition::register_partition_holder_released_hook(
            on_loop_partition_holder_released,
        );
        block::partition::register_partition_inflight_drained_hook(
            on_loop_partition_inflight_drained,
        );
        let name = format_loop_name(number)?;
        Arc::try_new(Self {
            number,
            name,
            ctl_lock: Mutex::new(()),
            state: RwLock::new(None),
            default_block_size: Mutex::new(512),
            open_count: AtomicU32::new(0),
            dm_backing_leases: AtomicU32::new(0),
            configuring: AtomicBool::new(false),
            removed: AtomicBool::new(false),
            autoclear_pending: AtomicBool::new(false),
            binding_gen: core::sync::atomic::AtomicU64::new(0),
            cached_geom_seq: core::sync::atomic::AtomicU64::new(0),
            cached_bound: AtomicBool::new(false),
            cached_sector_size: AtomicU32::new(512),
            cached_capacity_sectors: core::sync::atomic::AtomicU64::new(0),
            cached_read_only: AtomicBool::new(false),
        })
        .map_err(|_| FsError::NoMem)
    }

    pub fn number(&self) -> u32 {
        self.number
    }

    pub fn is_bound(&self) -> bool {
        self.cached_bound.load(Ordering::Acquire)
    }

    pub fn open_count(&self) -> u32 {
        self.open_count.load(Ordering::Acquire)
    }

    #[inline]
    fn publish_cached_meta(
        &self,
        bound: bool,
        sector_size: u32,
        capacity_sectors: u64,
        read_only: bool,
    ) {
        // Seqlock writer (serialized under `ctl_lock` + `state.write()`):
        // odd sequence while updating, even once consistent.
        // lint-fetch-add: allow
        self.cached_geom_seq.fetch_add(1, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        self.cached_bound.store(bound, Ordering::Release);
        self.cached_sector_size
            .store(sector_size, Ordering::Release);
        self.cached_capacity_sectors
            .store(capacity_sectors, Ordering::Release);
        self.cached_read_only.store(read_only, Ordering::Release);
        // lint-fetch-add: allow
        self.cached_geom_seq.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn bump_binding_gen(&self) {
        // Monotonic 64-bit generation counter (cannot wrap in practical uptime).
        // lint-fetch-add: allow
        self.binding_gen.fetch_add(1, Ordering::AcqRel);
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
    /// Holds `state.read()` across the `removed` check and `open_count`
    /// increment so concurrent `try_autoclear_inner` (`state.write()`) either
    /// observes `open_count > 0` or completes detaching before this open begins.
    pub(crate) fn acquire_open_guard(self_arc: &Arc<Self>) -> Option<LoopOpenGuard> {
        let _state = self_arc.state.read();
        if self_arc.removed.load(Ordering::Acquire) {
            return None;
        }
        self_arc
            .open_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
            .ok()?;
        Some(LoopOpenGuard {
            dev: Arc::clone(self_arc),
        })
    }

    /// Best-effort automatic detach when `LO_FLAGS_AUTOCLEAR` is set and both
    /// `open_count == 0`, no mounts, and no DM mappings remain on this loop
    /// device or its partitions. When deferred due to `BLOCK_RESCAN_LOCK`
    /// contention or an active/staged DM reference, records `autoclear_pending`
    /// so [`retry_pending_autoclears`] retries once references/locks clear.
    pub(crate) fn try_autoclear(self_arc: &Arc<Self>) {
        let _ = Self::try_autoclear_inner(self_arc, RescanAcquireMode::DirectTry);
    }

    /// Attempt automatic detach according to `mode`, reporting whether the
    /// device finished (or no longer qualifies), remains deferred on a real DM
    /// reference, or hit lock contention / transient OOM and needs an
    /// independent retry.
    fn try_autoclear_inner(self_arc: &Arc<Self>, mode: RescanAcquireMode) -> AutoclearOutcome {
        let should_clear = {
            if self_arc.open_count.load(Ordering::Acquire) != 0 {
                return AutoclearOutcome::Done;
            }
            let guard = self_arc.state.read();
            guard
                .as_ref()
                .is_some_and(|b| (b.flags & LO_FLAGS_AUTOCLEAR) != 0)
        };
        if !should_clear {
            return AutoclearOutcome::Done;
        }
        // Serialize against DM table publication without deadlocking when invoked
        // from `BlockMountLease::drop` during a rescan that already holds
        // `BLOCK_RESCAN_LOCK`. Publish pending flags + SeqCst fence BEFORE
        // `try_lock()` so a concurrent `RescanAutoclearGuard::drop` cannot miss
        // the deferred retry; wrap successful non-worker `try_lock()` in
        // `RescanAutoclearGuard` so a competing concurrent close is serviced on
        // every return path.
        let (rescan_guard, raw_rescan) = match mode {
            RescanAcquireMode::Blocking => (None, Some(BLOCK_RESCAN_LOCK.lock())),
            RescanAcquireMode::DirectTry => {
                self_arc.autoclear_pending.store(true, Ordering::Release);
                HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::Release);
                core::sync::atomic::fence(Ordering::SeqCst);
                let Some(guard) = BLOCK_RESCAN_LOCK.try_lock() else {
                    return AutoclearOutcome::RetryLater;
                };
                (Some(RescanAutoclearGuard(Some(guard))), None)
            }
            RescanAcquireMode::ProcessTry => {
                if let Some(guard) = BLOCK_RESCAN_LOCK.try_lock() {
                    (None, Some(guard))
                } else {
                    self_arc.autoclear_pending.store(true, Ordering::Release);
                    HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::Release);
                    core::sync::atomic::fence(Ordering::SeqCst);
                    let Some(guard) = BLOCK_RESCAN_LOCK.try_lock() else {
                        return AutoclearOutcome::RetryLater;
                    };
                    (None, Some(guard))
                }
            }
        };
        let ctl = match mode {
            RescanAcquireMode::ProcessTry => match self_arc.ctl_lock.try_lock() {
                Some(guard) => guard,
                None => {
                    self_arc.autoclear_pending.store(true, Ordering::Release);
                    HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
                    return AutoclearOutcome::RetryLater;
                }
            },
            RescanAcquireMode::Blocking | RescanAcquireMode::DirectTry => self_arc.ctl_lock.lock(),
        };
        // Clear `autoclear_pending` BEFORE checking `open_count` and `state` so
        // any concurrent close (`open_count 1->0` -> `autoclear_pending = true`)
        // is either observed directly below or preserved for the next retry.
        self_arc.autoclear_pending.store(false, Ordering::SeqCst);
        if self_arc.open_count.load(Ordering::SeqCst) != 0 {
            return AutoclearOutcome::Done;
        }
        let dev_key = Self::device_lease_key(self_arc);
        // Snapshot live child partition handles under brief `state.read()` so
        // `GLOBAL_DM_REGISTRY` and partition retirement never run while holding
        // `self_arc.state.write()`.
        let (has_autoclear, part_devs) = {
            let guard = self_arc.state.read();
            let Some(ref backing) = *guard else {
                return AutoclearOutcome::Done;
            };
            if (backing.flags & LO_FLAGS_AUTOCLEAR) == 0 {
                return AutoclearOutcome::Done;
            }
            (true, snapshot_partition_devices(&backing.partitions))
        };
        if !has_autoclear {
            return AutoclearOutcome::Done;
        }
        let mut deferred_for_dm = false;
        let mut oom_retry = false;
        let default_bs = *self_arc.default_block_size.lock();
        // Extract the full `LoopBacking` and drop it strictly AFTER releasing
        // `state.write()`, `ACTIVE_BLOCK_MOUNTS`, `ctl_lock`, and `BLOCK_RESCAN_LOCK`
        // so dropping `_backing_handle` (e.g. a lazily unmounted block FS) cannot
        // re-enter `BlockMountLease::drop` -> `ACTIVE_BLOCK_MOUNTS.lock()` on this CPU.
        let detached = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return None;
            }
            // Dekker publish BEFORE checking `loop_is_referenced_by_dm_devs_strict`:
            // pairs with `retry_pending_autoclears()` incrementing
            // `DM_RETIRE_EPOCH` (SeqCst) and reading `DM_DEFERRED_PENDING`
            // after DM table retirement.
            self_arc.autoclear_pending.store(true, Ordering::Release);
            DM_DEFERRED_PENDING.store(true, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            match loop_is_referenced_by_dm_devs_strict(self_arc.name()) {
                Ok(true) => {
                    deferred_for_dm = true;
                    return None;
                }
                Ok(false) => {}
                Err(_) => {
                    // Transient allocation failure during stacked-DM dependency
                    // traversal: fail closed against unsafe detachment, AND
                    // arm an independent deferred retry so the loop is not
                    // stranded if no actual DM reference exists.
                    oom_retry = true;
                    return None;
                }
            }
            // Atomically close admission on all child partitions before
            // detaching; if any partition still has an open descriptor, defer
            // autoclear until that partition holder closes.
            if try_retire_partition_devs(&part_devs).is_err() {
                return None;
            }
            let mut guard = self_arc.state.write();
            // Re-check DM backing-lifetime leases under `state.write()` so
            // direct Rust `DmTable` creation (holding `state.read()`) cannot
            // race detachment.
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                deferred_for_dm = true;
                return None;
            }
            // Re-check `open_count == 0` under `state.write()` to close the
            // open-vs-autoclear race with `acquire_open_guard` (`state.read()`).
            if self_arc.open_count.load(Ordering::SeqCst) != 0 {
                // Dekker clear: only clear our speculative pending flag if
                // `open_count` is STILL non-zero afterwards; if a concurrent
                // last-close just raced to 0, re-arm both pending flags so the
                // retry scan cannot miss it.
                self_arc.autoclear_pending.store(false, Ordering::SeqCst);
                if self_arc.open_count.load(Ordering::SeqCst) == 0 {
                    self_arc.autoclear_pending.store(true, Ordering::SeqCst);
                    HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
                }
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return None;
            }
            let Some(ref backing) = *guard else {
                self_arc.autoclear_pending.store(false, Ordering::SeqCst);
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return None;
            };
            if (backing.flags & LO_FLAGS_AUTOCLEAR) == 0 {
                self_arc.autoclear_pending.store(false, Ordering::SeqCst);
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return None;
            }
            self_arc.autoclear_pending.store(false, Ordering::Release);
            let prev = guard.take();
            self_arc.publish_cached_meta(false, default_bs, 0, false);
            self_arc.bump_binding_gen();
            prev
        });
        if oom_retry {
            self_arc.autoclear_pending.store(true, Ordering::Release);
            drop(ctl);
            drop(raw_rescan);
            drop(rescan_guard);
            if mode != RescanAcquireMode::ProcessTry {
                HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
                schedule_deferred_autoclear_handoff();
            }
            return AutoclearOutcome::RetryLater;
        }
        if deferred_for_dm {
            return AutoclearOutcome::DeferredForDm;
        }
        if let Some(backing) = detached {
            Self::unregister_partition_names(&backing.partitions);
            drop(ctl);
            drop(raw_rescan);
            drop(rescan_guard);
            drop(backing);
        }
        AutoclearOutcome::Done
    }

    fn unregister_partition_names(part_names: &[String]) {
        for part_name in part_names {
            let _ = VFS.unregister_block_device(part_name.as_str());
            let _ = block::unregister_device(part_name.as_str());
        }
    }

    /// Test fixtures can bind a detached inode without a filesystem mount.
    #[cfg(test)]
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
        Self::set_backing_with_handle_in(
            &VFS,
            self_arc,
            backing_inode,
            backing_handle,
            backing_writable,
            readonly,
            initial_info,
            requested_block_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_backing_with_handle_in(
        vfs: &crate::manager::Vfs,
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
        // The mount used for the dependency check must own this exact handle.
        // Only detached test fixtures may omit it.
        #[cfg(not(test))]
        if backing_handle.is_none() {
            return Err(FsError::Invalid);
        }
        if let Some(ref handle) = backing_handle {
            let mount = handle.pinned_mount().ok_or(FsError::Invalid)?;
            if !Arc::ptr_eq(handle.inode(), &backing_inode)
                || mount.fs.is_userspace_blocking()
                || mount.fs.is_loop_backed()
            {
                return Err(FsError::Invalid);
            }
        }

        // Enforce write-permission consistency across both ioctl and direct Rust
        // callers: a non-writable backing must always bind read-only so lower
        // OverlayFS layers or read-only descriptors can never be written to.
        let readonly = readonly || !backing_writable;

        // Perform inexpensive metadata and argument validation strictly BEFORE
        // backing resolution, tmpfs residency recall, or partition scanning so
        // invalid or already-bound configurations fail fast without side effects.
        let initial_st = backing_inode.stat()?;
        if initial_st.mode.file_type != FileType::Regular {
            return Err(FsError::Invalid);
        }
        if self_arc.removed.load(Ordering::Acquire) {
            return Err(FsError::NoDevice);
        }

        let used_default_bs = matches!(requested_block_size, Some(0) | None);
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

        // Fast-reject already-bound loops and capture `binding_gen` BEFORE
        // residency recall and partition scanning so an intervening
        // bind/write/detach cycle during unlocked preparation is rejected with
        // `FsError::Again` instead of publishing stale staged partitions.
        let snap_gen = {
            let guard = self_arc.state.read();
            if guard.is_some() {
                return Err(FsError::Busy);
            }
            self_arc.binding_gen.load(Ordering::Acquire)
        };

        // Resolve stacked wrapper inodes (e.g. OverlayFS) and pin swap-capable
        // storage (`tmpfs`) resident in RAM strictly outside all loop/DM/rescan
        // locks. Preserve `initial_st` identity for `LOOP_GET_STATUS64` while
        // sizing and serving I/O against the resolved concrete backing inode.
        let (backing_inode, swap_pin) =
            resolve_and_pin_loop_backing(backing_inode, backing_writable)?;
        let st = backing_inode.stat()?;
        if st.mode.file_type != FileType::Regular {
            return Err(FsError::Invalid);
        }

        let capacity_sectors = LoopBacking::compute_sectors(st.size, offset, sizelimit, block_size);

        // If `LO_FLAGS_PARTSCAN` is requested, scan and stage partitions using a
        // private `LoopScanView` OUTSIDE `BLOCK_RESCAN_LOCK` and `ctl_lock` while
        // `self_arc.state` remains `None` so failed configuration NEVER exposes a
        // tentative binding and never holds a spinlock across backing reads.
        let mut staged = if (flags & LO_FLAGS_PARTSCAN) != 0 {
            let scan_view = LoopScanView {
                name: self_arc.name(),
                inode: backing_inode.clone(),
                offset,
                block_size,
                capacity_sectors,
            };
            let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
            Some(StagedLoopPartitions::prepare(
                vfs,
                &parent_blk,
                &scan_view,
                &[],
            )?)
        } else {
            None
        };

        let backing_handle_arc = match backing_handle {
            Some(h) => Some(Arc::try_new(h).map_err(|_| FsError::NoMem)?),
            None => None,
        };
        let mut backing = LoopBacking {
            inode: backing_inode,
            backing_handle: backing_handle_arc,
            swap_pin,
            backing_writable,
            lo_device: initial_st.dev,
            lo_inode: initial_st.ino,
            lo_rdevice: u64::from(initial_st.rdev),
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

        let is_ro = (flags & LO_FLAGS_READ_ONLY) != 0;
        let dev_key = Self::device_lease_key(self_arc);

        // Lock order: `BLOCK_RESCAN_LOCK` -> `LOOP_MANAGER` -> `ctl_lock` ->
        // `ACTIVE_BLOCK_MOUNTS` / `DM_GRAPH_LOCK` -> `GLOBAL_DM_REGISTRY` -> `state`.
        // Serializing loop binding with `DM_TABLE_LOAD` under `BLOCK_RESCAN_LOCK`
        // closes the concurrent DM->loop->FS->DM cycle-creation race.
        let _rescan = RescanAutoclearGuard::lock();
        if let Some(handle) = &backing.backing_handle {
            let mount = handle.pinned_mount().ok_or(FsError::Invalid)?;
            if mount_depends_on_device(mount, |blk| {
                block_dependency_matches(blk, |cur, _| {
                    cur.dev_major() == LOOP_DEV_MAJOR || cur.name() == self_arc.name()
                })
            })? {
                return Err(FsError::Invalid);
            }
        }
        let _ctl = self_arc.ctl_lock.lock();
        if self_arc.removed.load(Ordering::Acquire) {
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::NoDevice);
        }
        if self_arc.state.read().is_some() {
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::Busy);
        }
        if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen {
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::Again);
        }
        if used_default_bs && *self_arc.default_block_size.lock() != block_size {
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::Again);
        }

        let _mount_guard = match BlockMountLease::acquire_for_loop_transition(dev_key) {
            Ok(g) => g,
            Err(err) => {
                drop(_ctl);
                drop(_rescan);
                drop(backing);
                return Err(err);
            }
        };
        if self_arc.state.read().is_some() {
            drop(_mount_guard);
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::Busy);
        }
        if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen {
            drop(_mount_guard);
            drop(_ctl);
            drop(_rescan);
            drop(backing);
            return Err(FsError::Again);
        }

        // Swap staged (still retired) partitions into `block` + `devfs` BEFORE
        // installing `self_arc.state`. If swap fails, `self_arc.state` was never
        // exposed as bound.
        if let Some(ref mut s) = staged {
            if let Err(err) = s.swap_into_registries(vfs) {
                drop(_mount_guard);
                drop(_ctl);
                drop(_rescan);
                drop(backing);
                return Err(err);
            }
        }

        // Single infallible commit point: install binding + tracked partition
        // names + atomic metadata mirrors, then open partition admission.
        if let Some(ref mut s) = staged {
            backing.partitions = s.take_new_names();
        }
        {
            let mut guard = self_arc.state.write();
            *guard = Some(backing);
            self_arc.publish_cached_meta(true, block_size, capacity_sectors, is_ro);
            self_arc.bump_binding_gen();
        }
        if let Some(s) = staged {
            s.publish();
        }
        Ok(())
    }

    /// Detach the backing file from this loop device, retiring and unregistering
    /// any partitions (rejecting with `Busy` if any partition still has an open
    /// descriptor, mount, or DM reference).
    pub fn clear_backing(self_arc: &Arc<Self>) -> Result<(), FsError> {
        let rescan = RescanAutoclearGuard::lock();
        let ctl = self_arc.ctl_lock.lock();
        let dev_key = Self::device_lease_key(self_arc);
        let part_devs = {
            let guard = self_arc.state.read();
            let cur = guard.as_ref().ok_or(FsError::NoDevice)?;
            snapshot_partition_devices(&cur.partitions)
        };
        let default_bs = *self_arc.default_block_size.lock();
        // Extract the full `LoopBacking` and drop it strictly AFTER releasing
        // `state.write()`, `ACTIVE_BLOCK_MOUNTS`, `ctl_lock`, and `BLOCK_RESCAN_LOCK`
        // to prevent re-entrant `BlockMountLease::drop` self-deadlock on MNT_DETACH mounts.
        let backing = BlockMountLease::with_table_lock(|slots| {
            if BlockMountLease::slots_contain_tree(slots, dev_key) {
                return Err(FsError::Busy);
            }
            if loop_is_referenced_by_dm_devs(self_arc.name()) {
                return Err(FsError::Busy);
            }
            try_retire_partition_devs(&part_devs)?;
            let mut guard = self_arc.state.write();
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Busy);
            }
            let Some(prev) = guard.take() else {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::NoDevice);
            };
            self_arc.publish_cached_meta(false, default_bs, 0, false);
            self_arc.bump_binding_gen();
            Ok(prev)
        })?;

        Self::unregister_partition_names(&backing.partitions);
        drop(ctl);
        drop(rescan);
        drop(backing);
        Ok(())
    }

    pub fn set_read_only(self_arc: &Arc<Self>, readonly: bool) -> Result<(), FsError> {
        let _rescan = RescanAutoclearGuard::lock();
        let _ctl = self_arc.ctl_lock.lock();
        let dev_key = Self::device_lease_key(self_arc);
        let (currently_ro, backing_writable) = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            (
                (backing.flags & LO_FLAGS_READ_ONLY) != 0,
                backing.backing_writable,
            )
        };
        if !readonly && !backing_writable {
            return Err(FsError::PermDenied);
        }
        BlockMountLease::with_table_lock(|slots| {
            if currently_ro != readonly
                && (BlockMountLease::slots_contain_tree(slots, dev_key)
                    || loop_is_referenced_by_dm_devs(self_arc.name()))
            {
                return Err(FsError::Busy);
            }
            let mut guard = self_arc.state.write();
            if currently_ro != readonly && self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                return Err(FsError::Busy);
            }
            let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
            if readonly {
                backing.flags |= LO_FLAGS_READ_ONLY;
            } else {
                backing.flags &= !LO_FLAGS_READ_ONLY;
            }
            self_arc.publish_cached_meta(
                true,
                backing.block_size,
                backing.capacity_sectors,
                readonly,
            );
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
        Self::set_status64_in_with_inode(&VFS, self_arc, info, None)
    }

    pub(crate) fn set_status64_with_inode(
        self_arc: &Arc<Self>,
        info: &LoopInfo64,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        Self::set_status64_in_with_inode(&VFS, self_arc, info, caller_inode)
    }

    pub(crate) fn set_status64_in(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        info: &LoopInfo64,
    ) -> Result<(), FsError> {
        Self::set_status64_in_with_inode(vfs, self_arc, info, None)
    }

    pub(crate) fn set_status64_in_with_inode(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        info: &LoopInfo64,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        if info.lo_encrypt_type != 0 {
            return Err(FsError::Invalid);
        }
        let dev_key = Self::device_lease_key(self_arc);
        let raw_writer_state = caller_inode
            .and_then(|inode| crate::devfs::raw_writer_whole_disk_state(inode, dev_key));
        let (
            backing_inode,
            snap_gen,
            cur_bs,
            cur_off,
            cur_sizelimit,
            cur_sectors,
            was_partscan,
            part_devs,
            old_part_names,
        ) = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            let part_devs = snapshot_partition_devices(&backing.partitions);
            let mut old_part_names = Vec::new();
            old_part_names
                .try_reserve_exact(backing.partitions.len())
                .map_err(|_| FsError::NoMem)?;
            for name in &backing.partitions {
                let mut cloned = String::new();
                cloned
                    .try_reserve_exact(name.len())
                    .map_err(|_| FsError::NoMem)?;
                cloned.push_str(name.as_str());
                // lint-fallible: PREALLOCATED(try_reserve_exact(backing.partitions.len()) above)
                old_part_names.push(cloned);
            }
            (
                backing.inode.clone(),
                self_arc.binding_gen.load(Ordering::Acquire),
                backing.block_size,
                backing.offset,
                backing.sizelimit,
                backing.capacity_sectors,
                (backing.flags & LO_FLAGS_PARTSCAN) != 0,
                part_devs,
                old_part_names,
            )
        };
        let file_size = backing_inode.stat()?.size;
        let new_sectors =
            LoopBacking::compute_sectors(file_size, info.lo_offset, info.lo_sizelimit, cur_bs);
        let geom_changed = cur_off != info.lo_offset
            || cur_sizelimit != info.lo_sizelimit
            || cur_sectors != new_sectors;
        let enabling_partscan = !was_partscan && (info.lo_flags & LO_FLAGS_PARTSCAN) != 0;
        let need_retire = geom_changed || enabling_partscan;
        let will_have_partscan = was_partscan || enabling_partscan;
        let trigger_partscan = will_have_partscan && (enabling_partscan || geom_changed);

        // Non-geometry metadata update (e.g. toggling `LO_FLAGS_AUTOCLEAR`).
        if !need_retire {
            let _rescan = RescanAutoclearGuard::lock();
            let _ctl = self_arc.ctl_lock.lock();
            return BlockMountLease::with_table_lock(|slots| {
                if BlockMountLease::slots_contain_tree(slots, dev_key) {
                    return Err(FsError::Busy);
                }
                let mut guard = self_arc.state.write();
                let backing = guard.as_mut().ok_or(FsError::NoDevice)?;
                if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                    || !Arc::ptr_eq(&backing.inode, &backing_inode)
                {
                    return Err(FsError::Again);
                }
                backing.file_name = info.lo_file_name;
                backing.crypt_name = info.lo_crypt_name;
                backing.init = info.lo_init;
                if (info.lo_flags & LO_FLAGS_AUTOCLEAR) != 0 {
                    backing.flags |= LO_FLAGS_AUTOCLEAR;
                } else {
                    backing.flags &= !LO_FLAGS_AUTOCLEAR;
                }
                Ok(())
            });
        }

        // Early non-mutating eligibility check BEFORE performing partition scan
        // I/O so mounted, DM-referenced, or open-partition loops fail fast with
        // `Busy` instead of scanning first (authoritative checks still run under
        // `_rescan` / `_ctl` / `_mount_guard` / `state.write()` before commit).
        if BlockMountLease::is_tree_mounted(dev_key)
            || crate::devfs::has_overlapping_raw_writer_excluding(
                dev_key,
                0,
                raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire)),
            )
            || loop_is_referenced_by_dm_devs(self_arc.name())
            || self_arc.dm_backing_leases.load(Ordering::Acquire) != 0
            || part_devs.has_any_open_holders()
        {
            return Err(FsError::Busy);
        }

        // Phase 1: scan and stage prospective partitions privately using
        // `LoopScanView` OUTSIDE `BLOCK_RESCAN_LOCK` and `ctl_lock` (never
        // holding a spinlock across potentially scheduling backing inode reads,
        // and never mutating live `self_arc.state` or `cached_*`).
        let mut staged = if trigger_partscan {
            let scan_view = LoopScanView {
                name: self_arc.name(),
                inode: backing_inode.clone(),
                offset: info.lo_offset,
                block_size: cur_bs,
                capacity_sectors: new_sectors,
            };
            let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
            Some(StagedLoopPartitions::prepare(
                vfs,
                &parent_blk,
                &scan_view,
                &old_part_names,
            )?)
        } else {
            None
        };

        // Phase 2: serialize against DM/loop transitions, re-validate snapshot
        // generation, and rebuild the authoritative live partition-handle
        // snapshot under `_rescan` + `_ctl` (excluding any transient window from
        // a concurrent failed registry swap/rollback).
        let _rescan = RescanAutoclearGuard::lock();
        let _raw_wr_io_guard = raw_writer_state.map(|(io_lock, _)| io_lock.lock());
        let _ctl = self_arc.ctl_lock.lock();
        let part_devs = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &backing_inode)
            {
                return Err(FsError::Again);
            }
            snapshot_partition_devices(&backing.partitions)
        };
        let _mount_guard = BlockMountLease::acquire_for_loop_transition(dev_key)?;
        let exclude_self_writer =
            raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire));
        if crate::devfs::has_overlapping_raw_writer_excluding(dev_key, 0, exclude_self_writer) {
            return Err(FsError::Busy);
        }
        if loop_is_referenced_by_dm_devs(self_arc.name()) {
            return Err(FsError::Busy);
        }
        try_retire_partition_devs(&part_devs)?;
        let _cfg_guard = {
            let guard = self_arc.state.write();
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Busy);
            }
            let Some(backing) = guard.as_ref() else {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::NoDevice);
            };
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &backing_inode)
            {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Again);
            }
            self_arc.configuring.store(true, Ordering::Release);
            ConfiguringGuard(&self_arc.configuring)
        };

        // Phase 3: atomically swap block + devfs entries while staged partitions
        // remain retired and `self_arc.state` still exposes only the OLD geometry.
        if let Some(ref mut s) = staged {
            if let Err(err) = s.swap_into_registries(vfs) {
                rollback_retired_partition_devs(&part_devs);
                return Err(err);
            }
        }

        // Phase 4: single infallible commit point under `state.write()`.
        let new_names = staged.as_mut().map(StagedLoopPartitions::take_new_names);
        let old_parts_to_unreg = {
            let mut guard = self_arc.state.write();
            let mut unreg = Vec::new();
            if let Some(backing) = guard.as_mut() {
                backing.offset = info.lo_offset;
                backing.sizelimit = info.lo_sizelimit;
                backing.capacity_sectors = new_sectors;
                backing.file_name = info.lo_file_name;
                backing.crypt_name = info.lo_crypt_name;
                backing.init = info.lo_init;
                if (info.lo_flags & LO_FLAGS_AUTOCLEAR) != 0 {
                    backing.flags |= LO_FLAGS_AUTOCLEAR;
                } else {
                    backing.flags &= !LO_FLAGS_AUTOCLEAR;
                }
                if (info.lo_flags & LO_FLAGS_PARTSCAN) != 0 {
                    backing.flags |= LO_FLAGS_PARTSCAN;
                }
                if let Some(names) = new_names {
                    backing.partitions = names;
                } else if geom_changed {
                    unreg = core::mem::take(&mut backing.partitions);
                }
                let is_ro = (backing.flags & LO_FLAGS_READ_ONLY) != 0;
                self_arc.publish_cached_meta(true, backing.block_size, new_sectors, is_ro);
                self_arc.bump_binding_gen();
            }
            self_arc.configuring.store(false, Ordering::Release);
            unreg
        };

        if let Some(s) = staged {
            s.publish();
        } else if !old_parts_to_unreg.is_empty() {
            Self::unregister_partition_names(&old_parts_to_unreg);
        }
        Ok(())
    }

    pub fn refresh_capacity(self_arc: &Arc<Self>) -> Result<(), FsError> {
        Self::refresh_capacity_in_with_inode(&VFS, self_arc, None)
    }

    pub(crate) fn refresh_capacity_with_inode(
        self_arc: &Arc<Self>,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        Self::refresh_capacity_in_with_inode(&VFS, self_arc, caller_inode)
    }

    pub(crate) fn refresh_capacity_in(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
    ) -> Result<(), FsError> {
        Self::refresh_capacity_in_with_inode(vfs, self_arc, None)
    }

    pub(crate) fn refresh_capacity_in_with_inode(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        let dev_key = Self::device_lease_key(self_arc);
        let raw_writer_state = caller_inode
            .and_then(|inode| crate::devfs::raw_writer_whole_disk_state(inode, dev_key));
        let (
            inode,
            snap_gen,
            cur_off,
            cur_sizelimit,
            cur_bs,
            cur_sectors,
            has_partscan,
            part_devs,
            old_part_names,
        ) = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            let part_devs = snapshot_partition_devices(&backing.partitions);
            let mut old_part_names = Vec::new();
            old_part_names
                .try_reserve_exact(backing.partitions.len())
                .map_err(|_| FsError::NoMem)?;
            for name in &backing.partitions {
                let mut cloned = String::new();
                cloned
                    .try_reserve_exact(name.len())
                    .map_err(|_| FsError::NoMem)?;
                cloned.push_str(name.as_str());
                // lint-fallible: PREALLOCATED(try_reserve_exact(backing.partitions.len()) above)
                old_part_names.push(cloned);
            }
            (
                backing.inode.clone(),
                self_arc.binding_gen.load(Ordering::Acquire),
                backing.offset,
                backing.sizelimit,
                backing.block_size,
                backing.capacity_sectors,
                (backing.flags & LO_FLAGS_PARTSCAN) != 0,
                part_devs,
                old_part_names,
            )
        };
        let file_size = inode.stat()?.size;
        let new_sectors = LoopBacking::compute_sectors(file_size, cur_off, cur_sizelimit, cur_bs);
        let changed = cur_sectors != new_sectors;
        let need_rescan = changed && has_partscan;

        if !changed {
            let _rescan = RescanAutoclearGuard::lock();
            let _ctl = self_arc.ctl_lock.lock();
            {
                let guard = self_arc.state.read();
                let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
                if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                    || !Arc::ptr_eq(&backing.inode, &inode)
                {
                    return Err(FsError::Again);
                }
            }
            return BlockMountLease::with_table_lock(|slots| {
                if BlockMountLease::slots_contain_tree(slots, dev_key)
                    || loop_is_referenced_by_dm_devs(self_arc.name())
                {
                    return Err(FsError::Busy);
                }
                let guard = self_arc.state.read();
                if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                    return Err(FsError::Busy);
                }
                let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
                if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                    || !Arc::ptr_eq(&backing.inode, &inode)
                {
                    return Err(FsError::Again);
                }
                Ok(())
            });
        }

        if BlockMountLease::is_tree_mounted(dev_key)
            || crate::devfs::has_overlapping_raw_writer_excluding(
                dev_key,
                0,
                raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire)),
            )
            || loop_is_referenced_by_dm_devs(self_arc.name())
            || self_arc.dm_backing_leases.load(Ordering::Acquire) != 0
            || part_devs.has_any_open_holders()
        {
            return Err(FsError::Busy);
        }

        // Scan prospective partitions OUTSIDE `BLOCK_RESCAN_LOCK` and `ctl_lock`.
        let mut staged = if need_rescan {
            let scan_view = LoopScanView {
                name: self_arc.name(),
                inode: inode.clone(),
                offset: cur_off,
                block_size: cur_bs,
                capacity_sectors: new_sectors,
            };
            let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
            Some(StagedLoopPartitions::prepare(
                vfs,
                &parent_blk,
                &scan_view,
                &old_part_names,
            )?)
        } else {
            None
        };

        let _rescan = RescanAutoclearGuard::lock();
        let _raw_wr_io_guard = raw_writer_state.map(|(io_lock, _)| io_lock.lock());
        let _ctl = self_arc.ctl_lock.lock();
        let part_devs = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &inode)
            {
                return Err(FsError::Again);
            }
            snapshot_partition_devices(&backing.partitions)
        };
        let _mount_guard = BlockMountLease::acquire_for_loop_transition(dev_key)?;
        let exclude_self_writer =
            raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire));
        if crate::devfs::has_overlapping_raw_writer_excluding(dev_key, 0, exclude_self_writer) {
            return Err(FsError::Busy);
        }
        if loop_is_referenced_by_dm_devs(self_arc.name()) {
            return Err(FsError::Busy);
        }
        try_retire_partition_devs(&part_devs)?;
        let _cfg_guard = {
            let guard = self_arc.state.write();
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Busy);
            }
            let Some(backing) = guard.as_ref() else {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::NoDevice);
            };
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &inode)
            {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Again);
            }
            self_arc.configuring.store(true, Ordering::Release);
            ConfiguringGuard(&self_arc.configuring)
        };

        if let Some(ref mut s) = staged {
            if let Err(err) = s.swap_into_registries(vfs) {
                rollback_retired_partition_devs(&part_devs);
                return Err(err);
            }
        }

        let new_names = staged.as_mut().map(StagedLoopPartitions::take_new_names);
        let old_parts_to_unreg = {
            let mut guard = self_arc.state.write();
            let mut unreg = Vec::new();
            if let Some(backing) = guard.as_mut() {
                let is_ro = (backing.flags & LO_FLAGS_READ_ONLY) != 0;
                backing.capacity_sectors = new_sectors;
                if let Some(names) = new_names {
                    backing.partitions = names;
                } else {
                    unreg = core::mem::take(&mut backing.partitions);
                }
                self_arc.publish_cached_meta(true, backing.block_size, new_sectors, is_ro);
                self_arc.bump_binding_gen();
            }
            self_arc.configuring.store(false, Ordering::Release);
            unreg
        };

        if let Some(s) = staged {
            s.publish();
        } else if !old_parts_to_unreg.is_empty() {
            Self::unregister_partition_names(&old_parts_to_unreg);
        }
        Ok(())
    }

    pub fn set_block_size(self_arc: &Arc<Self>, block_size: u32) -> Result<(), FsError> {
        Self::set_block_size_in_with_inode(&VFS, self_arc, block_size, None)
    }

    pub(crate) fn set_block_size_with_inode(
        self_arc: &Arc<Self>,
        block_size: u32,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        Self::set_block_size_in_with_inode(&VFS, self_arc, block_size, caller_inode)
    }

    pub(crate) fn set_block_size_in(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        block_size: u32,
    ) -> Result<(), FsError> {
        Self::set_block_size_in_with_inode(vfs, self_arc, block_size, None)
    }

    pub(crate) fn set_block_size_in_with_inode(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        block_size: u32,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        if !(512..=4096).contains(&block_size) || !block_size.is_power_of_two() {
            return Err(FsError::Invalid);
        }
        let dev_key = Self::device_lease_key(self_arc);
        let raw_writer_state = caller_inode
            .and_then(|inode| crate::devfs::raw_writer_whole_disk_state(inode, dev_key));
        let (
            inode_opt,
            snap_gen,
            bs_changing,
            cur_off,
            cur_sizelimit,
            has_partscan,
            part_devs,
            old_part_names,
        ) = {
            let guard = self_arc.state.read();
            let snap_gen = self_arc.binding_gen.load(Ordering::Acquire);
            if let Some(backing) = guard.as_ref() {
                let part_devs = snapshot_partition_devices(&backing.partitions);
                let mut old_part_names = Vec::new();
                old_part_names
                    .try_reserve_exact(backing.partitions.len())
                    .map_err(|_| FsError::NoMem)?;
                for name in &backing.partitions {
                    let mut cloned = String::new();
                    cloned
                        .try_reserve_exact(name.len())
                        .map_err(|_| FsError::NoMem)?;
                    cloned.push_str(name.as_str());
                    // lint-fallible: PREALLOCATED(try_reserve_exact(backing.partitions.len()) above)
                    old_part_names.push(cloned);
                }
                (
                    Some(backing.inode.clone()),
                    snap_gen,
                    backing.block_size != block_size,
                    backing.offset,
                    backing.sizelimit,
                    (backing.flags & LO_FLAGS_PARTSCAN) != 0,
                    part_devs,
                    old_part_names,
                )
            } else {
                (
                    None,
                    snap_gen,
                    false,
                    0,
                    0,
                    false,
                    PartDevSnapshot::empty(),
                    Vec::new(),
                )
            }
        };
        let file_size_opt = match inode_opt {
            Some(ref inode) => Some(inode.stat()?.size),
            None => None,
        };

        if !bs_changing {
            let _rescan = RescanAutoclearGuard::lock();
            let _ctl = self_arc.ctl_lock.lock();
            return BlockMountLease::with_table_lock(|slots| {
                if BlockMountLease::slots_contain_tree(slots, dev_key) {
                    return Err(FsError::Busy);
                }
                let guard = self_arc.state.write();
                if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen {
                    return Err(FsError::Again);
                }
                if guard.is_none() {
                    self_arc.publish_cached_meta(false, block_size, 0, false);
                }
                *self_arc.default_block_size.lock() = block_size;
                Ok(())
            });
        }

        let new_sectors = LoopBacking::compute_sectors(
            file_size_opt.ok_or(FsError::Again)?,
            cur_off,
            cur_sizelimit,
            block_size,
        );
        let need_rescan = has_partscan;

        if BlockMountLease::is_tree_mounted(dev_key)
            || crate::devfs::has_overlapping_raw_writer_excluding(
                dev_key,
                0,
                raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire)),
            )
            || loop_is_referenced_by_dm_devs(self_arc.name())
            || self_arc.dm_backing_leases.load(Ordering::Acquire) != 0
            || part_devs.has_any_open_holders()
        {
            return Err(FsError::Busy);
        }

        // Scan prospective partitions OUTSIDE `BLOCK_RESCAN_LOCK` and `ctl_lock`.
        let mut staged = if need_rescan {
            let inode = inode_opt.as_ref().ok_or(FsError::Again)?;
            let scan_view = LoopScanView {
                name: self_arc.name(),
                inode: inode.clone(),
                offset: cur_off,
                block_size,
                capacity_sectors: new_sectors,
            };
            let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
            Some(StagedLoopPartitions::prepare(
                vfs,
                &parent_blk,
                &scan_view,
                &old_part_names,
            )?)
        } else {
            None
        };

        let _rescan = RescanAutoclearGuard::lock();
        let _raw_wr_io_guard = raw_writer_state.map(|(io_lock, _)| io_lock.lock());
        let _ctl = self_arc.ctl_lock.lock();
        let part_devs = {
            let guard = self_arc.state.read();
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen {
                return Err(FsError::Again);
            }
            match (guard.as_ref(), inode_opt.as_ref()) {
                (Some(backing), Some(inode)) if Arc::ptr_eq(&backing.inode, inode) => {
                    snapshot_partition_devices(&backing.partitions)
                }
                _ => return Err(FsError::Again),
            }
        };
        let _mount_guard = BlockMountLease::acquire_for_loop_transition(dev_key)?;
        let exclude_self_writer =
            raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire));
        if crate::devfs::has_overlapping_raw_writer_excluding(dev_key, 0, exclude_self_writer) {
            return Err(FsError::Busy);
        }
        if loop_is_referenced_by_dm_devs(self_arc.name()) {
            return Err(FsError::Busy);
        }
        try_retire_partition_devs(&part_devs)?;
        let _cfg_guard = {
            let guard = self_arc.state.write();
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Busy);
            }
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen {
                drop(guard);
                rollback_retired_partition_devs(&part_devs);
                return Err(FsError::Again);
            }
            match (guard.as_ref(), inode_opt.as_ref()) {
                (Some(backing), Some(inode)) if Arc::ptr_eq(&backing.inode, inode) => {}
                _ => {
                    drop(guard);
                    rollback_retired_partition_devs(&part_devs);
                    return Err(FsError::Again);
                }
            }
            self_arc.configuring.store(true, Ordering::Release);
            ConfiguringGuard(&self_arc.configuring)
        };

        if let Some(ref mut s) = staged {
            if let Err(err) = s.swap_into_registries(vfs) {
                rollback_retired_partition_devs(&part_devs);
                return Err(err);
            }
        }

        let new_names = staged.as_mut().map(StagedLoopPartitions::take_new_names);
        let old_parts_to_unreg = {
            let mut guard = self_arc.state.write();
            let mut unreg = Vec::new();
            if let Some(backing) = guard.as_mut() {
                let is_ro = (backing.flags & LO_FLAGS_READ_ONLY) != 0;
                backing.block_size = block_size;
                backing.capacity_sectors = new_sectors;
                if let Some(names) = new_names {
                    backing.partitions = names;
                } else {
                    unreg = core::mem::take(&mut backing.partitions);
                }
                self_arc.publish_cached_meta(true, block_size, new_sectors, is_ro);
                self_arc.bump_binding_gen();
            }
            *self_arc.default_block_size.lock() = block_size;
            self_arc.configuring.store(false, Ordering::Release);
            unreg
        };

        if let Some(s) = staged {
            s.publish();
        } else if !old_parts_to_unreg.is_empty() {
            Self::unregister_partition_names(&old_parts_to_unreg);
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
        Self::rescan_partitions_in_with_inode(&VFS, self_arc, None).map(|_| ())
    }

    pub(crate) fn rescan_partitions_with_inode(
        self_arc: &Arc<Self>,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<(), FsError> {
        Self::rescan_partitions_in_with_inode(&VFS, self_arc, caller_inode).map(|_| ())
    }

    pub(crate) fn rescan_partitions_in(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
    ) -> Result<usize, FsError> {
        Self::rescan_partitions_in_with_inode(vfs, self_arc, None)
    }

    pub(crate) fn rescan_partitions_in_with_inode(
        vfs: &crate::manager::Vfs,
        self_arc: &Arc<Self>,
        caller_inode: Option<&dyn crate::traits::Inode>,
    ) -> Result<usize, FsError> {
        let dev_key = Self::device_lease_key(self_arc);
        let excl_state =
            caller_inode.and_then(|inode| crate::devfs::excl_whole_disk_state(inode, dev_key));
        let raw_writer_state = caller_inode
            .and_then(|inode| crate::devfs::raw_writer_whole_disk_state(inode, dev_key));
        let (inode, snap_gen, offset, block_size, capacity_sectors, part_devs, old_part_names) = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            let part_devs = snapshot_partition_devices(&backing.partitions);
            let mut old_part_names = Vec::new();
            old_part_names
                .try_reserve_exact(backing.partitions.len())
                .map_err(|_| FsError::NoMem)?;
            for name in &backing.partitions {
                let mut cloned = String::new();
                cloned
                    .try_reserve_exact(name.len())
                    .map_err(|_| FsError::NoMem)?;
                cloned.push_str(name.as_str());
                // lint-fallible: PREALLOCATED(try_reserve_exact(backing.partitions.len()) above)
                old_part_names.push(cloned);
            }
            (
                backing.inode.clone(),
                self_arc.binding_gen.load(Ordering::Acquire),
                backing.offset,
                backing.block_size,
                backing.capacity_sectors,
                part_devs,
                old_part_names,
            )
        };

        if loop_is_referenced_by_dm_devs(self_arc.name())
            || self_arc.dm_backing_leases.load(Ordering::Acquire) != 0
            || (excl_state.is_none()
                && (BlockMountLease::is_tree_mounted(dev_key)
                    || crate::devfs::has_overlapping_raw_writer_excluding(
                        dev_key,
                        0,
                        raw_writer_state
                            .is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire)),
                    )
                    || part_devs.has_any_open_holders()))
        {
            return Err(FsError::Busy);
        }

        // Scan prospective partitions OUTSIDE `BLOCK_RESCAN_LOCK` and `ctl_lock`
        // so potentially scheduling backing inode reads never run under spinlocks.
        let scan_view = LoopScanView {
            name: self_arc.name(),
            inode: inode.clone(),
            offset,
            block_size,
            capacity_sectors,
        };
        let parent_blk: Arc<dyn BlockDevice> = self_arc.clone();
        let mut staged =
            StagedLoopPartitions::prepare(vfs, &parent_blk, &scan_view, &old_part_names)?;

        let _rescan = RescanAutoclearGuard::lock();
        let _excl_io_guard = excl_state.map(|(_, _, io_lock)| io_lock.lock());
        let _raw_wr_io_guard = raw_writer_state.map(|(io_lock, _)| io_lock.lock());
        let _ctl = self_arc.ctl_lock.lock();
        let part_devs = {
            let guard = self_arc.state.read();
            let backing = guard.as_ref().ok_or(FsError::NoDevice)?;
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &inode)
            {
                return Err(FsError::Again);
            }
            snapshot_partition_devices(&backing.partitions)
        };
        let _mount_guard = if excl_state.is_none() {
            let guard = BlockMountLease::acquire_for_loop_transition(dev_key)?;
            // Now that `dev_key` is pinned in `ACTIVE_BLOCK_MOUNTS`, no new
            // `WritableBlockDevInode` can claim a raw-writer slot; reject if
            // any competing raw writer is already active.
            let exclude_self_writer =
                raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire));
            if crate::devfs::has_overlapping_raw_writer_excluding(dev_key, 0, exclude_self_writer) {
                return Err(FsError::Busy);
            }
            Some(guard)
        } else {
            None
        };
        if loop_is_referenced_by_dm_devs(self_arc.name()) {
            return Err(FsError::Busy);
        }
        if excl_state.is_none() {
            try_retire_partition_devs(&part_devs)?;
        }
        let rollback_retired = |devs: &PartDevSnapshot| {
            if excl_state.is_none() {
                rollback_retired_partition_devs(devs);
            }
        };
        let _cfg_guard = {
            let guard = self_arc.state.write();
            if self_arc.dm_backing_leases.load(Ordering::Acquire) != 0 {
                drop(guard);
                rollback_retired(&part_devs);
                return Err(FsError::Busy);
            }
            let Some(backing) = guard.as_ref() else {
                drop(guard);
                rollback_retired(&part_devs);
                return Err(FsError::NoDevice);
            };
            if self_arc.binding_gen.load(Ordering::Acquire) != snap_gen
                || !Arc::ptr_eq(&backing.inode, &inode)
            {
                drop(guard);
                rollback_retired(&part_devs);
                return Err(FsError::Again);
            }
            self_arc.configuring.store(true, Ordering::Release);
            ConfiguringGuard(&self_arc.configuring)
        };

        if let Err(err) = staged.swap_into_registries(vfs) {
            rollback_retired(&part_devs);
            return Err(err);
        }

        let new_names = staged.take_new_names();
        let committed_count = new_names.len();
        {
            let mut guard = self_arc.state.write();
            if let Some(backing) = guard.as_mut() {
                backing.partitions = new_names;
                self_arc.bump_binding_gen();
            }
            self_arc.configuring.store(false, Ordering::Release);
        }
        if let Some((held, dirty_flag, _)) = excl_state {
            // Keep staged replacement partitions closed until the caller's
            // `O_EXCL` descriptor closes and `ExclBlockDevInode::drop` publishes them.
            *held.lock() = staged.take_new_devs();
            dirty_flag.store(false, Ordering::Release);
        } else {
            staged.publish();
        }
        Ok(committed_count)
    }

    fn snapshot_io(&self) -> Result<LoopIoSnapshot, BlockError> {
        let guard = self.state.read();
        let backing = guard.as_ref().ok_or(BlockError::Offline)?;
        Ok(LoopIoSnapshot {
            inode: backing.inode.clone(),
            _backing_handle: backing.backing_handle.clone(),
            _swap_pin: backing.swap_pin.clone(),
            block_size: backing.block_size,
            capacity_sectors: backing.capacity_sectors,
            lo_offset: backing.offset,
            readonly: (backing.flags & LO_FLAGS_READ_ONLY) != 0,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RescanAcquireMode {
    DirectTry,
    Blocking,
    ProcessTry,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AutoclearOutcome {
    Done,
    DeferredForDm,
    RetryLater,
}

/// Request-scoped pinned snapshot of one committed loop binding, geometry,
/// swap-residency pin, and backing mount lifetime so multi-vector BIOs and
/// direct byte-range writes never split across concurrent loop reconfiguration
/// or lose their tmpfs residency pin across concurrent `LOOP_CLR_FD`.
struct LoopIoSnapshot {
    inode: Arc<dyn crate::traits::Inode>,
    _backing_handle: Option<Arc<FileHandle>>,
    _swap_pin: Option<Arc<LoopSwapPin>>,
    block_size: u32,
    capacity_sectors: u64,
    lo_offset: u64,
    readonly: bool,
}

impl LoopIoSnapshot {
    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        BlockGeometry::from_logical(self.block_size, self.capacity_sectors)
    }

    fn read_sector_buf(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let geom = self.geometry()?;
        let rel_byte = geom.request_start(sector, buf.len())?;
        let file_off = self
            .lo_offset
            .checked_add(rel_byte)
            .ok_or(BlockError::Invalid)?;
        // Disable voluntary `cond_resched()` across backing inode reads so any
        // caller holding an outer filesystem, DM, or devfs spinlock (e.g. ext2
        // `write_lock`/`meta_lock` or FAT32 `io_lock`) can never be voluntarily
        // scheduled out during tmpfs swap-in retry paths.
        let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
        let mut done = 0usize;
        while done < buf.len() {
            match self.inode.read_at(file_off + done as u64, &mut buf[done..]) {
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

    fn write_sector_buf(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        if self.readonly {
            return Err(BlockError::ReadOnly);
        }
        let geom = self.geometry()?;
        let rel_byte = geom.request_start(sector, buf.len())?;
        let file_off = self
            .lo_offset
            .checked_add(rel_byte)
            .ok_or(BlockError::Invalid)?;
        // Disable voluntary `cond_resched()` across backing inode writes so
        // stacked callers holding spinlocks cannot schedule on tmpfs swap-in.
        // Conservatively normalize `FsError::NoMem` from `inode.write_at` to
        // `BlockError::Io`: an arbitrary backing filesystem (e.g. FAT32) may
        // mutate an existing data cluster before failing metadata writeback
        // with `NoMem`, so propagating `BlockError::NoMem` would violate
        // `BlockDevice`'s zero-mutation contract.
        let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
        let mut done = 0usize;
        while done < buf.len() {
            match self.inode.write_at(file_off + done as u64, &buf[done..]) {
                Ok(0) => return Err(BlockError::Io),
                Ok(n) => done += n,
                Err(FsError::ReadOnly) if done == 0 => return Err(BlockError::ReadOnly),
                Err(_) => return Err(BlockError::Io),
            }
        }
        Ok(done)
    }
}

struct ConfiguringGuard<'a>(&'a AtomicBool);

impl Drop for ConfiguringGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Private read-only `BlockDevice` view over a prospective `(inode, offset,
/// block_size, capacity_sectors)` mapping used for partition discovery BEFORE
/// mutating live `LoopBlockDevice` state.
struct LoopScanView<'a> {
    name: &'a str,
    inode: Arc<dyn crate::traits::Inode>,
    offset: u64,
    block_size: u32,
    capacity_sectors: u64,
}

impl BlockDevice for LoopScanView<'_> {
    fn name(&self) -> &str {
        self.name
    }
    fn sector_size(&self) -> u32 {
        self.block_size
    }
    fn capacity_sectors(&self) -> u64 {
        self.capacity_sectors
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
        bio.complete(Err(BlockError::NotSupported));
        Err(BlockError::NotSupported)
    }
    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let geom = BlockGeometry::from_logical(self.block_size, self.capacity_sectors)?;
        let rel_byte = geom.request_start(sector, buf.len())?;
        let file_off = self
            .offset
            .checked_add(rel_byte)
            .ok_or(BlockError::Invalid)?;
        let mut done = 0usize;
        while done < buf.len() {
            match self.inode.read_at(file_off + done as u64, &mut buf[done..]) {
                Ok(0) => {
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
    fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, BlockError> {
        Err(BlockError::ReadOnly)
    }
}

/// Pre-scanned, pre-allocated staged partition replacement bundle for a loop
/// device. All fallible I/O and heap allocations occur in [`Self::prepare`]
/// strictly BEFORE mutating `LoopBlockDevice::state`, `block::BLOCK_REGISTRY`,
/// or `devfs`.
struct StagedLoopPartitions {
    old_names: Vec<String>,
    staged_new: Vec<(String, Arc<dyn BlockDevice>)>,
    new_names: Vec<String>,
    new_devs: Vec<Arc<dyn BlockDevice>>,
    prepared_devfs: Option<Vec<crate::devfs::PreparedBlockDevEntry>>,
    removed_devfs_scratch: Vec<(Arc<dyn crate::traits::Inode>, Option<u64>)>,
    needs_swap: bool,
}

impl StagedLoopPartitions {
    fn prepare(
        vfs: &crate::manager::Vfs,
        parent_blk: &Arc<dyn BlockDevice>,
        scan_view: &dyn BlockDevice,
        old_names_src: &[String],
    ) -> Result<Self, FsError> {
        let geom = scan_view.geometry().map_err(|e| match e {
            BlockError::NoMem => FsError::NoMem,
            BlockError::Invalid => FsError::Invalid,
            _ => FsError::Io,
        })?;
        let descs = block::partition::scan_partitions_strict(scan_view).map_err(|e| match e {
            BlockError::NoMem => FsError::NoMem,
            BlockError::Invalid => FsError::Invalid,
            _ => FsError::Io,
        })?;
        let staged_new =
            block::partition::build_staged_partition_devices_for_geometry(parent_blk, geom, descs)
                .map_err(|e| match e {
                    BlockError::NoMem => FsError::NoMem,
                    BlockError::Invalid => FsError::Invalid,
                    _ => FsError::Io,
                })?;

        if old_names_src.is_empty() && staged_new.is_empty() {
            return Ok(Self {
                old_names: Vec::new(),
                staged_new,
                new_names: Vec::new(),
                new_devs: Vec::new(),
                prepared_devfs: None,
                removed_devfs_scratch: Vec::new(),
                needs_swap: false,
            });
        }

        let prepared_devfs = vfs.prepare_block_device_entries(&staged_new)?;
        let mut old_names = Vec::new();
        let mut new_names = Vec::new();
        let mut new_devs = Vec::new();
        let mut removed_devfs_scratch = Vec::new();
        old_names
            .try_reserve_exact(old_names_src.len())
            .map_err(|_| FsError::NoMem)?;
        new_names
            .try_reserve_exact(staged_new.len())
            .map_err(|_| FsError::NoMem)?;
        new_devs
            .try_reserve_exact(staged_new.len())
            .map_err(|_| FsError::NoMem)?;
        removed_devfs_scratch
            .try_reserve_exact(old_names_src.len())
            .map_err(|_| FsError::NoMem)?;
        for name in old_names_src {
            let mut owned = String::new();
            owned
                .try_reserve_exact(name.len())
                .map_err(|_| FsError::NoMem)?;
            owned.push_str(name.as_str());
            // lint-fallible: PREALLOCATED(try_reserve_exact(old_names_src.len()) above)
            old_names.push(owned);
        }
        for (part_name, part_dev) in &staged_new {
            let mut owned = String::new();
            owned
                .try_reserve_exact(part_name.len())
                .map_err(|_| FsError::NoMem)?;
            owned.push_str(part_name.as_str());
            // lint-fallible: PREALLOCATED(try_reserve_exact(staged_new.len()) above)
            new_names.push(owned);
            // lint-fallible: PREALLOCATED(try_reserve_exact(staged_new.len()) above)
            new_devs.push(Arc::clone(part_dev));
        }

        Ok(Self {
            old_names,
            staged_new,
            new_names,
            new_devs,
            prepared_devfs: Some(prepared_devfs),
            removed_devfs_scratch,
            needs_swap: true,
        })
    }

    fn swap_into_registries(&mut self, vfs: &crate::manager::Vfs) -> Result<(), FsError> {
        if !self.needs_swap {
            return Ok(());
        }
        let prepared_devfs = self.prepared_devfs.take().ok_or(FsError::Invalid)?;
        let removed_scratch = core::mem::take(&mut self.removed_devfs_scratch);
        let mut old_refs: [&str; block::partition::MAX_PARTITIONS_PER_DISK] =
            [""; block::partition::MAX_PARTITIONS_PER_DISK];
        let old_len = self.old_names.len().min(old_refs.len());
        for (dst, src) in old_refs[..old_len].iter_mut().zip(self.old_names.iter()) {
            *dst = src.as_str();
        }
        let mut new_refs: [&str; block::partition::MAX_PARTITIONS_PER_DISK] =
            [""; block::partition::MAX_PARTITIONS_PER_DISK];
        let new_len = self.new_names.len().min(new_refs.len());
        for (dst, src) in new_refs[..new_len].iter_mut().zip(self.new_names.iter()) {
            *dst = src.as_str();
        }

        let reg_backup =
            block::replace_devices(&old_refs[..old_len], &self.new_devs).map_err(|e| match e {
                BlockError::NoMem => FsError::NoMem,
                BlockError::Busy => FsError::Busy,
                BlockError::Invalid => FsError::Invalid,
                _ => FsError::Io,
            })?;
        if let Err(err) = vfs.commit_block_device_replacement(
            &old_refs[..old_len],
            prepared_devfs,
            removed_scratch,
        ) {
            block::restore_devices(&new_refs[..new_len], reg_backup);
            return Err(err);
        }
        Ok(())
    }

    fn take_new_names(&mut self) -> Vec<String> {
        core::mem::take(&mut self.new_names)
    }

    fn take_new_devs(&mut self) -> Vec<Arc<dyn BlockDevice>> {
        core::mem::take(&mut self.new_devs)
    }

    fn publish(self) {
        for (_, part_dev) in &self.staged_new {
            if let Some(part) = part_dev.as_partition_device() {
                part.publish();
            }
        }
    }
}

impl BlockDevice for LoopBlockDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.cached_sector_size.load(Ordering::Acquire)
    }

    fn capacity_sectors(&self) -> u64 {
        self.cached_capacity_sectors.load(Ordering::Acquire)
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        loop {
            let seq1 = self.cached_geom_seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let ssz = self.cached_sector_size.load(Ordering::Acquire);
            let cap = self.cached_capacity_sectors.load(Ordering::Acquire);
            core::sync::atomic::fence(Ordering::Acquire);
            let seq2 = self.cached_geom_seq.load(Ordering::Acquire);
            if seq1 == seq2 {
                return BlockGeometry::from_logical(ssz, cap);
            }
        }
    }

    fn is_read_only(&self) -> bool {
        self.cached_read_only.load(Ordering::Acquire)
    }

    fn try_acquire_dm_backing_lease(&self) -> Result<(), BlockError> {
        let guard = self.state.read();
        if guard.is_none() {
            return Err(BlockError::Offline);
        }
        if self.configuring.load(Ordering::Acquire) {
            return Err(BlockError::Busy);
        }
        self.dm_backing_leases
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
            .map_err(|_| BlockError::Busy)?;
        Ok(())
    }

    fn release_dm_backing_lease(&self) {
        let prev = self
            .dm_backing_leases
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
                Some(c.saturating_sub(1))
            })
            .unwrap_or(0);
        if prev == 1 {
            on_loop_partition_holder_released(self.name());
        }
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
                    match self.snapshot_io() {
                        Err(e) => Err(e),
                        Ok(snap) => {
                            // Pre-validate every vector against the single pinned
                            // binding geometry before reading vector 0.
                            let sec_sz = snap.block_size as usize;
                            let mut precheck = Ok(());
                            let mut check_sector = bio.sector;
                            for vec in bio.vectors().iter() {
                                let len = vec.as_slice().len();
                                if len == 0 || (len % sec_sz) != 0 {
                                    precheck = Err(BlockError::Invalid);
                                    break;
                                }
                                let seg_sectors = (len / sec_sz) as u64;
                                let Some(end_sec) = check_sector.checked_add(seg_sectors) else {
                                    precheck = Err(BlockError::Invalid);
                                    break;
                                };
                                if end_sec > snap.capacity_sectors {
                                    precheck = Err(BlockError::Invalid);
                                    break;
                                }
                                check_sector = end_sec;
                            }
                            if let Err(e) = precheck {
                                Err(e)
                            } else {
                                let mut total = 0usize;
                                let mut cur_sector = bio.sector;
                                let mut err = None;
                                for i in 0..n_vecs {
                                    let Some(slice) = bio.vector_mut(i) else {
                                        err = Some(BlockError::Invalid);
                                        break;
                                    };
                                    match snap.read_sector_buf(cur_sector, slice) {
                                        Ok(n) => {
                                            total += n;
                                            cur_sector =
                                                cur_sector.saturating_add((n / sec_sz) as u64);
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
                    }
                }
            }
            BioOp::Write => {
                if bio.vectors().is_empty() {
                    Err(BlockError::Invalid)
                } else {
                    match self.snapshot_io() {
                        Err(e) => Err(e),
                        Ok(snap) => {
                            if snap.readonly {
                                Err(BlockError::ReadOnly)
                            } else {
                                // Pre-validate every vector against the SINGLE pinned
                                // binding/geometry before submitting vector 0 so
                                // concurrent rebinding/offset changes can never split
                                // a BIO across two backing mappings.
                                let sec_sz = snap.block_size as usize;
                                let mut precheck = Ok(());
                                let mut check_sector = bio.sector;
                                for vec in bio.vectors().iter() {
                                    let len = vec.as_slice().len();
                                    if len == 0 || (len % sec_sz) != 0 {
                                        precheck = Err(BlockError::Invalid);
                                        break;
                                    }
                                    let seg_sectors = (len / sec_sz) as u64;
                                    let Some(end_sec) = check_sector.checked_add(seg_sectors)
                                    else {
                                        precheck = Err(BlockError::Invalid);
                                        break;
                                    };
                                    if end_sec > snap.capacity_sectors {
                                        precheck = Err(BlockError::Invalid);
                                        break;
                                    }
                                    check_sector = end_sec;
                                }
                                if let Err(e) = precheck {
                                    Err(e)
                                } else {
                                    let mut total = 0usize;
                                    let mut cur_sector = bio.sector;
                                    let mut err = None;
                                    for vec in bio.vectors().iter() {
                                        let slice = vec.as_slice();
                                        match snap.write_sector_buf(cur_sector, slice) {
                                            Ok(n) => {
                                                total += n;
                                                cur_sector =
                                                    cur_sector.saturating_add((n / sec_sz) as u64);
                                            }
                                            Err(
                                                BlockError::NoMem
                                                | BlockError::ReadOnly
                                                | BlockError::Suspended
                                                | BlockError::Offline
                                                | BlockError::Busy,
                                            ) if total > 0 => {
                                                // Earlier BIO vectors already modified backing
                                                // storage: normalize to Io (never NoMem/ReadOnly/Busy).
                                                err = Some(BlockError::Io);
                                                break;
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
                        }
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
        let snap = self.snapshot_io()?;
        snap.read_sector_buf(sector, buf)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let snap = self.snapshot_io()?;
        snap.write_sector_buf(sector, buf)
    }

    fn read_bytes_at(&self, offset: u64, buf: &mut [u8]) -> Option<Result<usize, BlockError>> {
        let res = (|| -> Result<usize, BlockError> {
            let snap = self.snapshot_io()?;
            let capacity_bytes = snap.geometry()?.capacity_bytes();
            if offset >= capacity_bytes || buf.is_empty() {
                return Ok(0);
            }
            let limit = usize::try_from(capacity_bytes - offset).unwrap_or(usize::MAX);
            let to_read = buf.len().min(limit);
            let file_off = snap
                .lo_offset
                .checked_add(offset)
                .ok_or(BlockError::Invalid)?;
            let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
            let mut done = 0usize;
            while done < to_read {
                match snap
                    .inode
                    .read_at(file_off + done as u64, &mut buf[done..to_read])
                {
                    Ok(0) => {
                        buf[done..to_read].fill(0);
                        done = to_read;
                    }
                    Ok(n) => done += n,
                    Err(FsError::NoMem) => return Err(BlockError::NoMem),
                    Err(_) => return Err(BlockError::Io),
                }
            }
            Ok(done)
        })();
        Some(res)
    }

    fn write_bytes_at(&self, offset: u64, data: &[u8]) -> Option<Result<usize, BlockError>> {
        // Direct byte-range backing inode writes under ONE request-scoped
        // `LoopIoSnapshot`: avoids both holding a spinlock across potentially
        // scheduling backing I/O and stale sector read-modify-write lost updates
        // against concurrent `write_sync` / `submit_bio` / partition writes,
        // while pinning `(inode, lo_offset, capacity, _backing_handle)` across
        // concurrent loop reconfiguration.
        let res = (|| -> Result<usize, BlockError> {
            let snap = self.snapshot_io()?;
            if snap.readonly {
                return Err(BlockError::ReadOnly);
            }
            let capacity_bytes = snap.geometry()?.capacity_bytes();
            if offset >= capacity_bytes {
                return Err(BlockError::TooLarge);
            }
            let limit = usize::try_from(capacity_bytes - offset).unwrap_or(usize::MAX);
            let to_write = data.len().min(limit);
            if to_write == 0 {
                return Ok(0);
            }
            let file_off = snap
                .lo_offset
                .checked_add(offset)
                .ok_or(BlockError::Invalid)?;
            if file_off.checked_add(to_write as u64).is_none() {
                return Err(BlockError::Invalid);
            }
            // Advance `binding_gen` before mutating the backing file AND again
            // on every exit path (including errors) so any concurrent out-of-lock
            // partition scan that snapshotted either before OR during the write
            // observes a generation mismatch and rejects stale descriptors.
            struct BumpGenOnDrop<'a>(&'a LoopBlockDevice);
            impl Drop for BumpGenOnDrop<'_> {
                fn drop(&mut self) {
                    self.0.bump_binding_gen();
                }
            }
            self.bump_binding_gen();
            let _bump_on_exit = BumpGenOnDrop(self);
            // Disable voluntary `cond_resched()` across backing inode writes
            // (dropped strictly before `snap` / `_backing_handle` drops) and
            // conservatively normalize `FsError::NoMem` to `BlockError::Io`
            // because backing filesystems may mutate storage before OOM.
            let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
            let mut done = 0usize;
            while done < to_write {
                match snap
                    .inode
                    .write_at(file_off + done as u64, &data[done..to_write])
                {
                    Ok(0) => return Err(BlockError::Io),
                    Ok(n) => done += n,
                    Err(FsError::ReadOnly) if done == 0 => return Err(BlockError::ReadOnly),
                    Err(_) => return Err(BlockError::Io),
                }
            }
            Ok(done)
        })();
        Some(res)
    }

    fn flush(&self) -> Result<(), BlockError> {
        let (inode, backing_handle, _swap_pin) = {
            let guard = self.state.read();
            let backing = guard.as_ref().ok_or(BlockError::Offline)?;
            (
                backing.inode.clone(),
                backing.backing_handle.clone(),
                backing.swap_pin.clone(),
            )
        };
        let res = {
            let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
            if let Some(ref handle) = backing_handle {
                handle.fsync()
            } else {
                inode.flush_buffered()
            }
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

    let _rescan = RescanAutoclearGuard::lock();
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

/// Bounded, stack-allocated, zero-allocation snapshot of live child partition
/// handles for a loop device (infallible even under extreme heap pressure).
struct PartDevSnapshot {
    devs: [Option<Arc<dyn BlockDevice>>; block::partition::MAX_PARTITIONS_PER_DISK],
    len: usize,
}

impl PartDevSnapshot {
    const fn empty() -> Self {
        Self {
            devs: [const { None }; block::partition::MAX_PARTITIONS_PER_DISK],
            len: 0,
        }
    }

    fn iter(&self) -> impl Iterator<Item = &Arc<dyn BlockDevice>> {
        self.devs[..self.len].iter().flatten()
    }

    fn has_any_open_holders(&self) -> bool {
        self.iter()
            .filter_map(|dev| dev.as_partition_device())
            .any(block::partition::PartitionBlockDevice::has_open_holders)
    }
}

/// Snapshot live registered child partition handles for a loop device with zero
/// heap allocation so deferred `LO_FLAGS_AUTOCLEAR` can never fail on OOM.
fn snapshot_partition_devices(part_names: &[String]) -> PartDevSnapshot {
    let mut snap = PartDevSnapshot::empty();
    for name in part_names {
        if snap.len >= snap.devs.len() {
            break;
        }
        if let Some(dev) = block::get_device(name.as_str()) {
            snap.devs[snap.len] = Some(dev);
            snap.len += 1;
        }
    }
    snap
}

/// Atomically retire every live child `PartitionBlockDevice`, failing with
/// `FsError::Busy` and rolling back if any partition still has an open holder.
fn try_retire_partition_devs(part_devs: &PartDevSnapshot) -> Result<(), FsError> {
    for (idx, dev) in part_devs.devs[..part_devs.len].iter().enumerate() {
        if let Some(part) = dev.as_deref().and_then(BlockDevice::as_partition_device) {
            if part.try_begin_retire().is_err() {
                for prev in &part_devs.devs[..idx] {
                    if let Some(prev_part) =
                        prev.as_deref().and_then(BlockDevice::as_partition_device)
                    {
                        prev_part.cancel_retire();
                    }
                }
                return Err(FsError::Busy);
            }
        }
    }
    Ok(())
}

fn rollback_retired_partition_devs(part_devs: &PartDevSnapshot) {
    for dev in part_devs.iter() {
        if let Some(part) = dev.as_partition_device() {
            part.cancel_retire();
        }
    }
}

/// Return `true` iff any active or staged DM table references this loop device
/// or any of its partitions, even during registration changes. Must NEVER
/// be called while holding `LoopBlockDevice::state`.
fn loop_is_referenced_by_dm_devs(loop_name: &str) -> bool {
    loop_is_referenced_by_dm_devs_strict(loop_name).unwrap_or(true)
}

/// Autoclear can retry on allocation failure. Inspect the actual targets
/// even when a partition is absent from a registry snapshot.
fn loop_is_referenced_by_dm_devs_strict(loop_name: &str) -> Result<bool, BlockError> {
    block::dm::GLOBAL_DM_REGISTRY
        .lock()
        .try_is_disk_tree_referenced(loop_name)
}

/// Keep the first match or traversal error across all layers of a filesystem.
fn mount_depends_on_device(
    mount: &crate::path::Mount,
    mut check: impl FnMut(&Arc<dyn BlockDevice>) -> Result<bool, FsError>,
) -> Result<bool, FsError> {
    let mut result = Ok(false);
    mount.fs.visit_backing_block_devices(&mut |blk| {
        if matches!(result, Ok(false)) {
            result = check(blk);
        }
    });
    result
}

fn partition_parent(dev: &dyn BlockDevice) -> Option<Arc<dyn BlockDevice>> {
    // Partitions pin their real parent even after registry removal or reuse.
    dev.as_partition_device()
        .map(|p| Arc::clone(p.parent()))
        .or_else(|| {
            let name = dev.parent_name()?;
            block::get_device(name)
                .or_else(|| get_loop_device_by_name(name).map(|lo| lo as Arc<dyn BlockDevice>))
        })
}

/// Walk both active and staged DM tables, partition parents, and pinned loop
/// mounts. A shared subtree must be revisited if reached through a loop.
fn block_dependency_matches(
    dev: &Arc<dyn BlockDevice>,
    mut matches: impl FnMut(&Arc<dyn BlockDevice>, bool) -> bool,
) -> Result<bool, FsError> {
    let mut visited = Vec::new();
    let mut work = Vec::new();
    work.try_reserve(8).map_err(|_| FsError::NoMem)?;
    work.push((Arc::clone(dev), false));

    while let Some((cur, via_loop)) = work.pop() {
        if matches(&cur, via_loop) {
            return Ok(true);
        }
        let key = (Arc::as_ptr(&cur) as *const () as usize, via_loop);
        if visited.contains(&key) {
            continue;
        }
        visited.try_reserve(1).map_err(|_| FsError::NoMem)?;
        visited.push(key);

        if let Some(dm) = cur.as_dm_device() {
            let children = dm
                .snapshot_all_backing_devices()
                .map_err(|_| FsError::NoMem)?;
            work.try_reserve(children.len())
                .map_err(|_| FsError::NoMem)?;
            // lint-fallible: PREALLOCATED(all DM children reserved above)
            work.extend(children.into_iter().map(|child| (child, via_loop)));
        } else if cur.dev_major() == LOOP_DEV_MAJOR {
            if let Some(loop_dev) = get_loop_device_by_name(cur.name()) {
                let backing_mount = loop_dev.state.read().as_ref().map(|b| {
                    b.backing_handle
                        .as_ref()
                        .and_then(|h| h.pinned_mount().cloned())
                });
                match backing_mount {
                    Some(Some(mount)) => {
                        mount_depends_on_device(&mount, |blk| {
                            work.try_reserve(1).map_err(|_| FsError::NoMem)?;
                            work.push((Arc::clone(blk), true));
                            Ok(false)
                        })?;
                    }
                    // Bound with no inspectable mount: fail closed.
                    Some(None) => return Ok(true),
                    None => {}
                }
            }
        } else if let Some(parent) = partition_parent(cur.as_ref()) {
            work.try_reserve(1).map_err(|_| FsError::NoMem)?;
            work.push((parent, via_loop));
        }
    }
    Ok(false)
}

fn block_device_depends_on_name(
    dev: &Arc<dyn BlockDevice>,
    target_name: &str,
) -> Result<bool, FsError> {
    block_dependency_matches(dev, |cur, _| cur.name() == target_name)
}

/// Called under BLOCK_RESCAN_LOCK. Refuse cycles and any path with two loops,
/// including when the upper loop was bound before this DM table was loaded.
pub(crate) fn target_depends_on_dm_via_loop(
    target: &Arc<dyn BlockDevice>,
    dest_dm: &Arc<block::dm::DmDevice>,
) -> Result<bool, FsError> {
    let dest_ptr = Arc::as_ptr(dest_dm) as *const ();
    let mut reaches_loop = false;
    if block_dependency_matches(target, |cur, via_loop| {
        let is_loop = cur.dev_major() == LOOP_DEV_MAJOR;
        reaches_loop |= is_loop;
        Arc::as_ptr(cur) as *const () == dest_ptr
            || cur.name() == dest_dm.name()
            || (via_loop && is_loop)
    })? {
        return Ok(true);
    }
    if reaches_loop {
        // A previously safe loop -> FS -> DM dependency must not gain a
        // second loop below that DM. Release manager/state locks before
        // visiting a mount or walking any other device.
        for index in 0..MAX_LOOP_DEVICES {
            let Some(lo) = LOOP_MANAGER.lock().slots[index].clone() else {
                continue;
            };
            let mount = lo
                .state
                .read()
                .as_ref()
                .and_then(|b| b.backing_handle.as_ref()?.pinned_mount().cloned());
            if let Some(mount) = mount {
                if mount_depends_on_device(&mount, |blk| {
                    block_device_depends_on_name(blk, dest_dm.name())
                })? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Return the current monotonic binding generation of a live loop device or
/// loop partition, or `None` if `target` is not backed by a live loop device.
pub(crate) fn loop_binding_generation(target: &Arc<dyn BlockDevice>) -> Option<u64> {
    if target.dev_major() == LOOP_DEV_MAJOR {
        let loop_dev = get_loop_device_by_name(target.name())?;
        let live_blk: Arc<dyn BlockDevice> = loop_dev.clone();
        if (Arc::as_ptr(target) as *const ()) != (Arc::as_ptr(&live_blk) as *const ()) {
            return None;
        }
        return Some(loop_dev.binding_gen.load(Ordering::Acquire));
    }
    if let Some(parent_name) = target.parent_name() {
        if let Some(loop_dev) = get_loop_device_by_name(parent_name) {
            return Some(loop_dev.binding_gen.load(Ordering::Acquire));
        }
    }
    None
}

static AUTOCLEAR_WORK_QUEUED: AtomicBool = AtomicBool::new(false);
static AUTOCLEAR_RETRY_NEEDED: AtomicBool = AtomicBool::new(false);

fn autoclear_workqueue_fn(_arg: usize) {
    AUTOCLEAR_RETRY_NEEDED.store(false, Ordering::SeqCst);
    AUTOCLEAR_WORK_QUEUED.store(false, Ordering::SeqCst);
    // Explicitly queued recovery always performs at least one unconditional
    // device scan (`force_scan = true`) so pending autoclears can never be
    // stranded if global hint flags were cleared across contention.
    retry_pending_autoclears_bounded(false, true, MAX_LOOP_DEVICES);
}

/// Hand off remaining deferred autoclear work asynchronously while strictly
/// preserving a finite synchronous budget on the caller's path.
///
/// 1. Arms [`AUTOCLEAR_RETRY_NEEDED`] and first attempts
///    `kernel_core::workqueue::schedule_work(autoclear_workqueue_fn, 0)`.
/// 2. If `system_wq` is temporarily saturated (`QueueFull`) or uninitialized,
///    notifies `kernel_core::scheduler_hook::request_loop_autoclear_dispatch()`
///    so [`dispatch_deferred_autoclears`] independently retries workqueue
///    submission or performs bounded recovery strictly from full process
///    context (never inside IRQ, HI softirq, or `SoftProgressGuard`).
fn schedule_deferred_autoclear_handoff() {
    AUTOCLEAR_RETRY_NEEDED.store(true, Ordering::SeqCst);
    if !AUTOCLEAR_WORK_QUEUED.swap(true, Ordering::SeqCst) {
        if kernel_core::workqueue::schedule_work(autoclear_workqueue_fn, 0).is_ok() {
            return;
        }
        AUTOCLEAR_WORK_QUEUED.store(false, Ordering::SeqCst);
    }
    kernel_core::scheduler_hook::request_loop_autoclear_dispatch();
}

/// Process-context deferred autoclear recovery callback registered via
/// `kernel_core::scheduler_hook::register_loop_autoclear_dispatch`.
///
/// Invoked strictly at full process-context boundaries (`IF=1`, `!in_irq()`,
/// `!in_softirq()`, `!in_soft_progress()`) — never from HI softirq — so both
/// workqueue submission and backing-filesystem teardown obey kernel context
/// rules. Fast-path lock-free no-op when `AUTOCLEAR_RETRY_NEEDED` is clear.
pub fn dispatch_deferred_autoclears() {
    if !AUTOCLEAR_RETRY_NEEDED.load(Ordering::SeqCst) {
        return;
    }
    if !AUTOCLEAR_WORK_QUEUED.swap(true, Ordering::SeqCst) {
        if kernel_core::workqueue::schedule_work(autoclear_workqueue_fn, 0).is_ok() {
            return;
        }
        AUTOCLEAR_WORK_QUEUED.store(false, Ordering::SeqCst);
    } else {
        return;
    }

    // Workqueue is still saturated/uninitialized; we are in full process
    // context, so perform at most ONE bounded pass using non-blocking
    // `LOOP_MANAGER`/`BLOCK_RESCAN_LOCK`/`ctl_lock` acquisition, preserving
    // `HAS_RESCAN_CONTENTION_RETRY` and `AUTOCLEAR_RETRY_NEEDED` whenever
    // acquisition fails or work remains so neither this fallback nor a later
    // workqueue handoff can lose a pending notification.
    let start_epoch = DM_RETIRE_EPOCH.load(Ordering::SeqCst);
    let mut pending: [Option<Arc<LoopBlockDevice>>; MAX_LOOP_DEVICES] =
        [const { None }; MAX_LOOP_DEVICES];
    let mut count = 0usize;
    {
        let Some(mgr) = LOOP_MANAGER.try_lock() else {
            HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
            AUTOCLEAR_RETRY_NEEDED.store(true, Ordering::SeqCst);
            kernel_core::scheduler_hook::request_loop_autoclear_dispatch();
            return;
        };
        AUTOCLEAR_RETRY_NEEDED.store(false, Ordering::SeqCst);
        let _ = HAS_RESCAN_CONTENTION_RETRY.swap(false, Ordering::SeqCst);
        for dev in mgr.slots.iter().flatten() {
            if dev.autoclear_pending.load(Ordering::Acquire) && count < pending.len() {
                pending[count] = Some(Arc::clone(dev));
                count += 1;
            }
        }
    }
    let mut any_retry_later = false;
    for dev in pending[..count].iter().flatten() {
        if LoopBlockDevice::try_autoclear_inner(dev, RescanAcquireMode::ProcessTry)
            == AutoclearOutcome::RetryLater
        {
            any_retry_later = true;
        }
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    if any_retry_later
        || HAS_RESCAN_CONTENTION_RETRY.load(Ordering::SeqCst)
        || (DM_RETIRE_EPOCH.load(Ordering::SeqCst) != start_epoch
            && DM_DEFERRED_PENDING.load(Ordering::SeqCst))
    {
        HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
        AUTOCLEAR_RETRY_NEEDED.store(true, Ordering::SeqCst);
        kernel_core::scheduler_hook::request_loop_autoclear_dispatch();
    }
}

/// Drain `LO_FLAGS_AUTOCLEAR` retries that deferred due to `BLOCK_RESCAN_LOCK`
/// contention. Strictly bounded to `MAX_LOOP_DEVICES` synchronous passes,
/// handing off any residual work to `system_wq` / process-context fallback.
fn retry_rescan_contention_autoclears() {
    retry_rescan_contention_autoclears_bounded(MAX_LOOP_DEVICES);
}

fn retry_rescan_contention_autoclears_bounded(max_passes: usize) {
    let budget = max_passes.max(1);
    for pass in 0..budget {
        if !HAS_RESCAN_CONTENTION_RETRY.swap(false, Ordering::SeqCst) {
            return;
        }
        let mut pending: [Option<Arc<LoopBlockDevice>>; MAX_LOOP_DEVICES] =
            [const { None }; MAX_LOOP_DEVICES];
        let mut count = 0usize;
        {
            let mgr = LOOP_MANAGER.lock();
            for dev in mgr.slots.iter().flatten() {
                if dev.autoclear_pending.load(Ordering::Acquire) && count < pending.len() {
                    pending[count] = Some(Arc::clone(dev));
                    count += 1;
                }
            }
        }
        for dev in pending[..count].iter().flatten() {
            let _ = LoopBlockDevice::try_autoclear_inner(dev, RescanAcquireMode::Blocking);
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        if !HAS_RESCAN_CONTENTION_RETRY.load(Ordering::SeqCst) {
            return;
        }
        if pass + 1 == budget {
            HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
            schedule_deferred_autoclear_handoff();
            return;
        }
    }
}

/// Retry any deferred `LO_FLAGS_AUTOCLEAR` loop detachments once DM tables
/// have been retired or `BLOCK_RESCAN_LOCK` contention has cleared.
/// Must be called strictly OUTSIDE `BLOCK_RESCAN_LOCK`, `DM_GRAPH_LOCK`,
/// `GLOBAL_DM_REGISTRY`, `LOOP_MANAGER`, and `ACTIVE_BLOCK_MOUNTS`.
pub(crate) fn retry_pending_autoclears() {
    retry_pending_autoclears_bounded(true, false, MAX_LOOP_DEVICES);
}

fn retry_pending_autoclears_bounded(advance_epoch: bool, force_scan: bool, max_passes: usize) {
    if advance_epoch {
        // Record this DM retirement BEFORE checking `DM_DEFERRED_PENDING` so any
        // concurrent `try_autoclear_inner` or in-flight retry scan observes either
        // the retired DM table or this epoch advance.
        // lint-fetch-add: allow
        DM_RETIRE_EPOCH.fetch_add(1, Ordering::SeqCst);
    }
    if !force_scan
        && !DM_DEFERRED_PENDING.load(Ordering::SeqCst)
        && !HAS_RESCAN_CONTENTION_RETRY.load(Ordering::SeqCst)
    {
        return;
    }
    // Strictly bound synchronous retries per ioctl so sustained unrelated DM
    // retirements or closes cannot starve this caller indefinitely. When the
    // synchronous budget is exhausted with pending work, preserve flags and
    // hand off asynchronously (`system_wq` with process-context deferred dispatch).
    let budget = max_passes.max(1);
    for pass in 0..budget {
        let start_epoch = DM_RETIRE_EPOCH.load(Ordering::SeqCst);
        let _ = HAS_RESCAN_CONTENTION_RETRY.swap(false, Ordering::SeqCst);
        let mut pending: [Option<Arc<LoopBlockDevice>>; MAX_LOOP_DEVICES] =
            [const { None }; MAX_LOOP_DEVICES];
        let mut count = 0usize;
        {
            let mgr = LOOP_MANAGER.lock();
            for dev in mgr.slots.iter().flatten() {
                if dev.autoclear_pending.load(Ordering::Acquire) && count < pending.len() {
                    pending[count] = Some(Arc::clone(dev));
                    count += 1;
                }
            }
        }
        let mut any_still_dm_deferred = false;
        for dev in pending[..count].iter().flatten() {
            match LoopBlockDevice::try_autoclear_inner(dev, RescanAcquireMode::Blocking) {
                AutoclearOutcome::DeferredForDm | AutoclearOutcome::RetryLater => {
                    any_still_dm_deferred = true;
                }
                AutoclearOutcome::Done => {}
            }
        }
        // Dekker StoreLoad barrier after releasing the raw `BLOCK_RESCAN_LOCK`
        // inside `try_autoclear_inner`: ensures any unlock store is globally
        // visible before reading `HAS_RESCAN_CONTENTION_RETRY` and
        // `DM_RETIRE_EPOCH` (mirroring `RescanAutoclearGuard::drop`).
        core::sync::atomic::fence(Ordering::SeqCst);
        let epoch_changed = DM_RETIRE_EPOCH.load(Ordering::SeqCst) != start_epoch;
        let contention_retry = HAS_RESCAN_CONTENTION_RETRY.load(Ordering::SeqCst);
        if epoch_changed || contention_retry {
            if pass + 1 < budget {
                continue;
            }
            if epoch_changed {
                DM_DEFERRED_PENDING.store(true, Ordering::SeqCst);
            }
            if contention_retry {
                HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
            }
            schedule_deferred_autoclear_handoff();
            break;
        }
        if !any_still_dm_deferred {
            // Only clear `DM_DEFERRED_PENDING` when no device remains deferred,
            // then re-check both per-device flags and `DM_RETIRE_EPOCH` so a
            // concurrent DM-defer + DM-retire cannot lose its notification.
            DM_DEFERRED_PENDING.store(false, Ordering::SeqCst);
            let any_new_pending = {
                let mgr = LOOP_MANAGER.lock();
                mgr.slots
                    .iter()
                    .flatten()
                    .any(|d| d.autoclear_pending.load(Ordering::Acquire))
            };
            if any_new_pending {
                DM_DEFERRED_PENDING.store(true, Ordering::SeqCst);
                if DM_RETIRE_EPOCH.load(Ordering::SeqCst) != start_epoch {
                    if pass + 1 < budget {
                        continue;
                    }
                    schedule_deferred_autoclear_handoff();
                }
            }
        }
        break;
    }
}

/// Trigger `LO_FLAGS_AUTOCLEAR` when the last open descriptor on a loop
/// partition closes.
pub(crate) fn on_loop_partition_holder_released(parent_name: &str) {
    let target = {
        let mgr = LOOP_MANAGER.lock();
        mgr.slots.iter().find_map(|slot| {
            let dev = slot.as_ref()?;
            if dev.name() == parent_name {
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

/// Non-blocking, allocation-free, IRQ/softirq-safe deferred handoff invoked
/// when the last in-flight partition I/O completes after having blocked
/// retirement on a loop-backed partition. Never acquires blocking locks,
/// never calls `workqueue::schedule_work()` (which locks non-IRQ-safe
/// workqueue state and allocates), and never runs filesystem teardown inline
/// in arbitrary I/O completion context — instead signals the process-context
/// `DEFERRED_BIT_LOOP_AUTOCLEAR` dispatcher directly.
pub(crate) fn on_loop_partition_inflight_drained(parent_name: &str) {
    if let Some(mgr) = LOOP_MANAGER.try_lock() {
        for dev in mgr.slots.iter().flatten() {
            if dev.name() == parent_name && dev.open_count.load(Ordering::Acquire) == 0 {
                dev.autoclear_pending.store(true, Ordering::Release);
            }
        }
    }
    HAS_RESCAN_CONTENTION_RETRY.store(true, Ordering::SeqCst);
    AUTOCLEAR_RETRY_NEEDED.store(true, Ordering::SeqCst);
    kernel_core::scheduler_hook::request_loop_autoclear_dispatch();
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

/// Advance `binding_gen` on a live loop device when an exclusive whole-disk
/// writer initiates a potentially mutating write, ensuring any concurrent
/// out-of-lock partition scan rejects stale staged descriptors.
pub(crate) fn note_loop_exclusive_write(blk_dev: &Arc<dyn BlockDevice>) {
    if let Ok(Some(loop_dev)) = resolve_live_loop_device(blk_dev) {
        loop_dev.bump_binding_gen();
    }
}

/// Synchronize `LoopBacking::partitions` and advance `binding_gen` when a dirty
/// `O_EXCL` whole-disk descriptor closes without a subsequent `BLKRRPART`.
pub(crate) fn on_loop_excl_dirty_close(
    blk_dev: &Arc<dyn BlockDevice>,
    detached_children: &[Arc<dyn BlockDevice>],
) {
    let Ok(Some(loop_dev)) = resolve_live_loop_device(blk_dev) else {
        return;
    };
    let _rescan = RescanAutoclearGuard::lock();
    let _ctl = loop_dev.ctl_lock.lock();
    let mut guard = loop_dev.state.write();
    if let Some(backing) = guard.as_mut() {
        if !detached_children.is_empty() {
            backing.partitions.retain(|name| {
                !detached_children
                    .iter()
                    .any(|child| child.name() == name.as_str())
            });
        }
        loop_dev.bump_binding_gen();
    }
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

/// Global lock serializing non-loop whole-disk `BLKRRPART` partition rescans,
/// `O_EXCL` whole-disk opens, loop backing transitions, and DM table publication.
/// Always acquire via [`lock_block_rescan`] so deferred `LO_FLAGS_AUTOCLEAR`
/// retries fire automatically upon release.
static BLOCK_RESCAN_LOCK: Mutex<()> = Mutex::new(());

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
    // Redirect loop devices into the loop-specific transactional rescan path
    // BEFORE acquiring `BLOCK_RESCAN_LOCK` so loop partition names are always
    // tracked in `LoopBacking::partitions` and retired on detach/rebind.
    if blk_dev.dev_major() == LOOP_DEV_MAJOR {
        let loop_dev = resolve_live_loop_device(blk_dev)
            .map_err(|_| FsError::NoDevice)?
            .ok_or(FsError::NoDevice)?;
        return LoopBlockDevice::rescan_partitions_in_with_inode(vfs, &loop_dev, caller_inode);
    }
    let disk_name = blk_dev.name();
    let _rescan_guard = lock_block_rescan();
    let live = block::get_device(disk_name).ok_or(FsError::NoDevice)?;
    if !Arc::ptr_eq(&live, blk_dev) {
        return Err(FsError::NoDevice);
    }
    if block::dm::GLOBAL_DM_REGISTRY
        .lock()
        .is_disk_tree_referenced(disk_name)
    {
        return Err(FsError::Busy);
    }

    let dev_key = Arc::as_ptr(blk_dev) as *const () as usize;
    let excl_state =
        caller_inode.and_then(|inode| crate::devfs::excl_whole_disk_state(inode, dev_key));
    let raw_writer_state =
        caller_inode.and_then(|inode| crate::devfs::raw_writer_whole_disk_state(inode, dev_key));
    // Serialize discovery through commit against concurrent `write_at` through a
    // duplicated `O_EXCL` or sole `O_RDWR` descriptor.
    let _excl_io_guard = excl_state.map(|(_, _, io_lock)| io_lock.lock());
    let _raw_wr_io_guard = raw_writer_state.map(|(io_lock, _)| io_lock.lock());

    // If the caller already holds an `O_EXCL` whole-disk descriptor for this
    // exact device, reuse its unbroken lease and child-retirement claim;
    // otherwise acquire a transient lease (exempting only the caller's own sole
    // `O_RDWR` raw writer slot if applicable).
    let _transient_lease = if excl_state.is_none() {
        Some(BlockMountLease::acquire_for_rescan(
            dev_key,
            raw_writer_state.is_some_and(|(_, claimed)| claimed.load(Ordering::Acquire)),
        )?)
    } else {
        None
    };

    let all_names = block::list_devices().map_err(|_| FsError::Io)?;
    let mut old_parts: Vec<(String, Arc<dyn BlockDevice>)> = Vec::new();
    for name in all_names {
        if let Some(dev) = block::get_device(&name) {
            if dev.parent_name() == Some(disk_name) {
                if let Some(part) = dev.as_partition_device() {
                    if !Arc::ptr_eq(part.parent(), blk_dev) {
                        continue;
                    }
                }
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
                Err(BlockError::Suspended | BlockError::Busy) => return Err(SyscallError::EBUSY),
                Err(BlockError::NoMem) => return Err(SyscallError::ENOMEM),
                Err(BlockError::ReadOnly) => return Err(SyscallError::EROFS),
                Err(_) => return Err(SyscallError::EIO),
            }
        }
        BLKRRPART => {
            require_cap_sys_admin()?;
            if let Some(loop_dev) = resolve_live_loop_device(blk_dev)? {
                LoopBlockDevice::rescan_partitions_with_inode(
                    &loop_dev,
                    Some(dev_handle.inode().as_ref()),
                )
                .map_err(fs_error_to_syscall)?;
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
            LoopBlockDevice::set_status64_with_inode(
                &loop_dev,
                &info,
                Some(dev_handle.inode().as_ref()),
            )
            .map_err(fs_error_to_syscall)?;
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
            LoopBlockDevice::set_status64_with_inode(
                &loop_dev,
                &info,
                Some(dev_handle.inode().as_ref()),
            )
            .map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_SET_CAPACITY => {
            require_cap_sys_admin()?;
            LoopBlockDevice::refresh_capacity_with_inode(
                &loop_dev,
                Some(dev_handle.inode().as_ref()),
            )
            .map_err(fs_error_to_syscall)?;
            Ok(0)
        }
        LOOP_SET_BLOCK_SIZE => {
            require_cap_sys_admin()?;
            let bs = u32::try_from(arg).map_err(|_| SyscallError::EINVAL)?;
            LoopBlockDevice::set_block_size_with_inode(
                &loop_dev,
                bs,
                Some(dev_handle.inode().as_ref()),
            )
            .map_err(fs_error_to_syscall)?;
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

    struct LoopSlotGuard {
        slot: usize,
        dev: Arc<LoopBlockDevice>,
        skip_clear_on_panic: AtomicBool,
    }

    impl LoopSlotGuard {
        fn install(slot: usize) -> Self {
            let dev = LoopBlockDevice::try_new(slot as u32).expect("create test loop");
            LOOP_MANAGER.lock().slots[slot] = Some(Arc::clone(&dev));
            Self {
                slot,
                dev,
                skip_clear_on_panic: AtomicBool::new(false),
            }
        }

        fn set_skip_clear_on_panic(&self, skip: bool) {
            self.skip_clear_on_panic.store(skip, Ordering::Release);
        }
    }

    impl Drop for LoopSlotGuard {
        fn drop(&mut self) {
            if !self.skip_clear_on_panic.load(Ordering::Acquire) {
                let _ = LoopBlockDevice::clear_backing(&self.dev);
            }
            LOOP_MANAGER.lock().slots[self.slot] = None;
        }
    }

    struct GoReleaseGuard<'a>(&'a AtomicBool);

    impl Drop for GoReleaseGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    struct PartHolderGuard<'a> {
        part: &'a block::partition::PartitionBlockDevice,
        held: bool,
    }

    impl<'a> PartHolderGuard<'a> {
        fn acquire(part: &'a block::partition::PartitionBlockDevice) -> Self {
            part.inc_open_holders().expect("acquire partition holder");
            Self { part, held: true }
        }

        fn release(mut self) {
            if self.held {
                self.held = false;
                self.part.dec_open_holders();
            }
        }
    }

    impl Drop for PartHolderGuard<'_> {
        fn drop(&mut self) {
            if self.held {
                self.held = false;
                self.part.dec_open_holders();
            }
        }
    }

    struct BlockRegCleanup(&'static str);

    impl Drop for BlockRegCleanup {
        fn drop(&mut self) {
            let _ = block::unregister_device(self.0);
        }
    }

    struct DmRegGuard {
        name: &'static str,
    }

    impl DmRegGuard {
        fn create(name: &'static str) -> (Self, Arc<block::dm::DmDevice>) {
            let _ = block::dm::registry_remove(name);
            let (_, dm) = block::dm::GLOBAL_DM_REGISTRY
                .lock()
                .create(name)
                .expect("create test dm");
            (Self { name }, dm)
        }
    }

    impl Drop for DmRegGuard {
        fn drop(&mut self) {
            let _ = block::dm::registry_clear_table(self.name);
            let _ = block::dm::registry_remove(self.name);
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn partition_backed_dm_excludes_whole_disk_but_allows_sibling_mount() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let disk: Arc<dyn BlockDevice> = Arc::new(MemDisk {
            name: "vdtreetest",
            data: Mutex::new(alloc::vec![0; 64 * 512]),
            fail_reads: AtomicBool::new(false),
            durability: DurabilityGuarantee::FlushBarrier,
        });
        check_partition_backed_dm_exclusion("vdtreetest", disk);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn partition_backed_dm_excludes_loop_opens_and_rescans() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ram = RamFs::try_new().unwrap();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            ram.create(
                &ram.root_inode(),
                "dm-tree.img",
                FileMode::regular(0o600),
                &ctx,
            )
            .unwrap()
        };
        img.truncate(64 * 512).unwrap();
        let lo = LoopSlotGuard::install(15);
        LoopBlockDevice::set_backing(&lo.dev, img, false, None, Some(512)).unwrap();
        check_partition_backed_dm_exclusion("loop15", lo.dev.clone());
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn check_partition_backed_dm_exclusion(disk_name: &'static str, disk: Arc<dyn BlockDevice>) {
        let vfs = crate::manager::Vfs::new();
        let devfs = vfs.install_test_devfs();
        assert_eq!(disk.name(), disk_name);
        block::register_device(disk.clone()).unwrap();
        let _cleanup = BlockRegCleanup(disk_name);
        vfs.register_block_device(disk.name(), disk.clone())
            .unwrap();
        // Leave the children out of the device registry so retirement checks
        // cannot mask a missing DM dependency check on the parent.
        let partition = |number, start_lba| -> Arc<dyn BlockDevice> {
            Arc::new(
                block::partition::PartitionBlockDevice::try_new(
                    disk.clone(),
                    block::partition::PartitionDescriptor {
                        number,
                        start_lba,
                        sector_count: 16,
                        scheme: block::partition::PartitionScheme::Mbr,
                        mbr_type: 0x83,
                        gpt_type_guid: [0; 16],
                        gpt_unique_guid: [0; 16],
                    },
                )
                .unwrap(),
            )
        };
        let p1 = partition(1, 8);
        let p2 = partition(2, 32);
        let key = |d: &Arc<dyn BlockDevice>| Arc::as_ptr(d) as *const () as usize;
        let disk_key = key(&disk);
        let open_exclusive = || {
            let inode = devfs.lookup(&devfs.root_inode(), disk.name()).unwrap();
            let prepared = crate::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(devfs.clone());
            inode.open(crate::OpenFlags::new(crate::OpenFlags::O_EXCL), prepared)
        };
        let name = "dm-tree-test";
        let (dm_guard, _) = DmRegGuard::create(name);
        block::dm::registry_load_table(
            name,
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: block::dm::DmTargetKind::Linear {
                    target: p1.clone(),
                    start_sector: 0
                },
            }],
        )
        .unwrap();
        for active in [false, true] {
            if active {
                block::dm::registry_set_suspended(name, false).unwrap();
            }
            assert_eq!(
                BlockMountLease::acquire_for_device(&disk, disk_key, 0).err(),
                Some(FsError::Busy)
            );
            assert_eq!(
                BlockMountLease::acquire_for_device(&p1, key(&p1), disk_key).err(),
                Some(FsError::Busy)
            );
            drop(BlockMountLease::acquire_for_device(&p2, key(&p2), disk_key).unwrap());
            assert_eq!(
                rescan_block_device_partitions_in(&vfs, &disk),
                Err(FsError::Busy)
            );
            assert_eq!(open_exclusive().err(), Some(FsError::Busy));
        }
        drop(dm_guard);
        drop(BlockMountLease::acquire_for_device(&disk, disk_key, 0).unwrap());
        drop(open_exclusive().unwrap());
        vfs.unregister_block_device(disk.name()).unwrap();
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn dm_referenced_loop_defers_autoclear_and_blocks_capacity_change_until_retired() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            ram.create(
                &root,
                "loop-dm-autoclear.img",
                FileMode::regular(0o600),
                &ctx,
            )
            .expect("create img")
        };
        let initial = alloc::vec![0x33u8; 16 * 512];
        assert_eq!(img.write_at(0, &initial), Ok(initial.len()));

        let lo_guard = LoopSlotGuard::install(13);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img.clone(), false, Some(&info), Some(512))
            .expect("bind loop13");
        assert!(lo.is_bound());

        let dm_name = "dm-loop-autoclear-test";
        let (_dm_guard, _) = DmRegGuard::create(dm_name);
        block::dm::registry_load_table(
            dm_name,
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: block::dm::DmTargetKind::Linear {
                    target: lo.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage dm over loop13");

        // While DM references loop13, `clear_backing` and backing-file-size-driven
        // `set_status64` capacity change MUST fail with Busy.
        assert_eq!(LoopBlockDevice::clear_backing(&lo), Err(FsError::Busy));
        assert_eq!(img.truncate(8 * 512), Ok(()));
        let cur_info = lo.get_status64().expect("get status64");
        assert_eq!(
            LoopBlockDevice::set_status64(&lo, &cur_info),
            Err(FsError::Busy)
        );

        // Closing the last loop open defers autoclear while DM still references it.
        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open guard");
        drop(open_guard);
        assert!(
            lo.is_bound(),
            "autoclear must defer while DM references loop"
        );
        assert!(lo.autoclear_pending.load(Ordering::Acquire));

        // Clearing the staged DM table and retrying pending autoclears detaches loop13!
        block::dm::registry_clear_table(dm_name).expect("clear staged dm table");
        retry_pending_autoclears();
        assert!(
            !lo.is_bound(),
            "deferred autoclear must detach loop once last DM reference retires"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_autoclear_contention_retries_on_rescan_guard_drop_and_tracks_binding_gen() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let lo_guard = LoopSlotGuard::install(14);
        let lo = Arc::clone(&lo_guard.dev);

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            ram.create(
                &root,
                "loop-autoclear-contention.img",
                FileMode::regular(0o600),
                &ctx,
            )
            .expect("create img")
        };
        let initial = alloc::vec![0x44u8; 16 * 512];
        assert_eq!(img.write_at(0, &initial), Ok(initial.len()));
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        let blk: Arc<dyn BlockDevice> = lo.clone();
        let gen0 = loop_binding_generation(&blk).expect("loop14 binding gen");
        LoopBlockDevice::set_backing(&lo, img.clone(), false, Some(&info), Some(512))
            .expect("bind loop14");
        let gen1 = loop_binding_generation(&blk).expect("loop14 binding gen after bind");
        assert!(gen1 > gen0, "binding must increment binding_gen");

        // Hold `lock_block_rescan()` while the last loop opener closes so
        // `try_autoclear` defers due to `BLOCK_RESCAN_LOCK` contention.
        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open guard");
        {
            let _rescan = lock_block_rescan();
            drop(open_guard);
            assert!(
                lo.is_bound(),
                "autoclear must defer while BLOCK_RESCAN_LOCK is held"
            );
            assert!(lo.autoclear_pending.load(Ordering::Acquire));
        }
        // Dropping `RescanAutoclearGuard` MUST automatically retry and detach
        // loop14 without any manual `retry_pending_autoclears()` call.
        assert!(
            !lo.is_bound(),
            "dropping RescanAutoclearGuard must automatically detach deferred loop"
        );
        let gen2 = loop_binding_generation(&blk).expect("loop14 binding gen after autoclear");
        assert!(gen2 > gen1, "autoclear detach must increment binding_gen");

        // Rebinding to the exact same size still advances `binding_gen` so a
        // concurrent `DM_TABLE_LOAD` prepared against `gen1` is rejected.
        LoopBlockDevice::set_backing(&lo, img, false, None, Some(512)).expect("rebind loop14");
        let gen3 = loop_binding_generation(&blk).expect("loop14 binding gen after rebind");
        assert!(gen3 > gen2, "rebind must increment binding_gen");
        LoopBlockDevice::clear_backing(&lo).expect("clear loop14");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_concurrent_two_device_autoclear_close_detaches_both_without_manual_retry() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let make_img = |name: &str| {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, name, FileMode::regular(0o600), &ctx)
                .expect("create img");
            assert_eq!(f.write_at(0, &[0x55u8; 4096]), Ok(4096));
            f
        };
        let img_a = make_img("loop-conc-a.img");
        let img_b = make_img("loop-conc-b.img");

        let lo_a_guard = LoopSlotGuard::install(11);
        let lo_b_guard = LoopSlotGuard::install(12);
        let lo_a = Arc::clone(&lo_a_guard.dev);
        let lo_b = Arc::clone(&lo_b_guard.dev);

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;

        for _ in 0..8 {
            LoopBlockDevice::set_backing(&lo_a, img_a.clone(), false, Some(&info), Some(512))
                .expect("bind loop11");
            LoopBlockDevice::set_backing(&lo_b, img_b.clone(), false, Some(&info), Some(512))
                .expect("bind loop12");

            let g_a = LoopBlockDevice::acquire_open_guard(&lo_a).expect("open a");
            let g_b = LoopBlockDevice::acquire_open_guard(&lo_b).expect("open b");
            let ready = Arc::new(core::sync::atomic::AtomicUsize::new(0));
            let go = Arc::new(AtomicBool::new(false));
            let _go_release = GoReleaseGuard(&go);
            lo_a_guard.set_skip_clear_on_panic(true);
            lo_b_guard.set_skip_clear_on_panic(true);
            let (tx_a, rx_a) = std::sync::mpsc::channel();
            let (tx_b, rx_b) = std::sync::mpsc::channel();

            let (r_a, go_a) = (Arc::clone(&ready), Arc::clone(&go));
            let t_a = std::thread::spawn(move || {
                // lint-fetch-add: allow
                r_a.fetch_add(1, Ordering::AcqRel);
                while !go_a.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                drop(g_a);
                let _ = tx_a.send(());
            });
            let (r_b, go_b) = (Arc::clone(&ready), Arc::clone(&go));
            let t_b = std::thread::spawn(move || {
                // lint-fetch-add: allow
                r_b.fetch_add(1, Ordering::AcqRel);
                while !go_b.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                drop(g_b);
                let _ = tx_b.send(());
            });

            let spin_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while ready.load(Ordering::Acquire) < 2 {
                assert!(
                    std::time::Instant::now() < spin_deadline,
                    "timed out waiting for autoclear workers to arm"
                );
                std::thread::yield_now();
            }
            go.store(true, Ordering::Release);

            rx_a.recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: loop11 autoclear worker timed out");
            rx_b.recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: loop12 autoclear worker timed out");
            t_a.join().expect("join a");
            t_b.join().expect("join b");
            lo_a_guard.set_skip_clear_on_panic(false);
            lo_b_guard.set_skip_clear_on_panic(false);

            // Both loops MUST detach via automatic RescanAutoclearGuard handoff
            // without any manual `retry_pending_autoclears()` call.
            assert!(!lo_a.is_bound(), "loop11 must detach on concurrent close");
            assert!(!lo_b.is_bound(), "loop12 must detach on concurrent close");
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_concurrent_dm_retire_during_retry_scan_never_loses_autoclear() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, "loop-dm-race.img", FileMode::regular(0o600), &ctx)
                .expect("create img");
            assert_eq!(f.write_at(0, &[0x77u8; 8192]), Ok(8192));
            f
        };

        let lo_guard = LoopSlotGuard::install(15);
        let lo = Arc::clone(&lo_guard.dev);

        let dm_name = "dm-loop-retire-race";
        let (_dm_guard, _) = DmRegGuard::create(dm_name);

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;

        for _ in 0..8 {
            LoopBlockDevice::set_backing(&lo, img.clone(), false, Some(&info), Some(512))
                .expect("bind loop15");
            block::dm::registry_load_table(
                dm_name,
                512,
                false,
                alloc::vec![block::dm::DmTableEntry {
                    logical_start: 0,
                    sector_count: 16,
                    kind: block::dm::DmTargetKind::Linear {
                        target: lo.clone(),
                        start_sector: 0,
                    },
                }],
            )
            .expect("stage dm");

            let g = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop15");
            drop(g);
            assert!(lo.is_bound());
            assert!(lo.autoclear_pending.load(Ordering::Acquire));

            let ready = Arc::new(core::sync::atomic::AtomicUsize::new(0));
            let go = Arc::new(AtomicBool::new(false));
            let _go_release = GoReleaseGuard(&go);
            lo_guard.set_skip_clear_on_panic(true);
            let (tx_retire, rx_retire) = std::sync::mpsc::channel();
            let (tx_scan, rx_scan) = std::sync::mpsc::channel();

            let (r1, g1) = (Arc::clone(&ready), Arc::clone(&go));
            let t_retire = std::thread::spawn(move || {
                // lint-fetch-add: allow
                r1.fetch_add(1, Ordering::AcqRel);
                while !g1.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                block::dm::registry_clear_table(dm_name).expect("clear staged dm");
                retry_pending_autoclears();
                let _ = tx_retire.send(());
            });
            let (r2, g2) = (Arc::clone(&ready), Arc::clone(&go));
            let t_scan = std::thread::spawn(move || {
                // lint-fetch-add: allow
                r2.fetch_add(1, Ordering::AcqRel);
                while !g2.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                retry_pending_autoclears();
                let _ = tx_scan.send(());
            });

            let spin_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while ready.load(Ordering::Acquire) < 2 {
                assert!(
                    std::time::Instant::now() < spin_deadline,
                    "timed out waiting for dm-retire workers to arm"
                );
                std::thread::yield_now();
            }
            go.store(true, Ordering::Release);

            rx_retire
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: retire worker timed out");
            rx_scan
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: retry-scan worker timed out");
            t_retire.join().expect("join retire");
            t_scan.join().expect("join scan");
            lo_guard.set_skip_clear_on_panic(false);

            assert!(
                !lo.is_bound(),
                "concurrent DM retirement during retry scan must never lose autoclear"
            );
        }
    }

    struct ShortThenNoMemInode {
        size: u64,
        calls: AtomicU32,
    }

    impl crate::traits::Inode for ShortThenNoMemInode {
        fn ino(&self) -> u64 {
            9001
        }
        fn fs_id(&self) -> u64 {
            9001
        }
        fn stat(&self) -> Result<crate::types::Stat, FsError> {
            let mut st = crate::types::Stat::default();
            st.ino = 9001;
            st.mode = FileMode::regular(0o600);
            st.size = self.size;
            st.nlink = 1;
            Ok(st)
        }
        fn open(
            self: Arc<Self>,
            flags: crate::types::OpenFlags,
            prepared: crate::traits::PreparedFileHandle,
        ) -> Result<kernel_core::FileDescriptor, FsError> {
            let inode: Arc<dyn crate::traits::Inode> = self;
            Ok(prepared.finalize(inode, flags, true))
        }
        fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
            buf.fill(0);
            Ok(buf.len())
        }
        fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
            // lint-fetch-add: allow
            if self.calls.fetch_add(1, Ordering::AcqRel) == 0 {
                Ok(data.len().min(4096))
            } else {
                Err(FsError::NoMem)
            }
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_short_write_then_nomem_through_stacked_dm_normalizes_to_io() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let inode: Arc<dyn crate::traits::Inode> = Arc::new(ShortThenNoMemInode {
            size: 16 * 512,
            calls: AtomicU32::new(0),
        });
        let lo = LoopBlockDevice::try_new(10).expect("create loop10");
        LoopBlockDevice::set_backing(&lo, inode, false, None, Some(512)).expect("bind");

        let dm = block::dm::DmDevice::try_new(
            "dm-loop-short-nomem",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: block::dm::DmTargetKind::Linear {
                    target: lo.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm");

        // 8 KiB write: first 4 KiB commits, second 4 KiB returns FsError::NoMem.
        // Because prefix bytes were already modified, BOTH loop and stacked DM
        // MUST return BlockError::Io (never NoMem, which implies zero writes).
        let payload = alloc::vec![0xABu8; 8192];
        assert_eq!(dm.write_sync(0, &payload), Err(BlockError::Io));
        let _ = LoopBlockDevice::clear_backing(&lo);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partition_holder_blocks_detach_and_retires_before_rebind() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Build an MBR-partitioned disk image (200 sectors; p1 = [64..164)).
        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let make_mbr_img = |name: &str, fill: u8| {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, name, FileMode::regular(0o600), &ctx)
                .expect("create mbr img");
            let mut img = alloc::vec![fill; 200 * 512];
            img[0..512].fill(0);
            img[446 + 4] = 0x83; // Linux partition
            img[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            img[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            img[510] = 0x55;
            img[511] = 0xAA;
            assert_eq!(f.write_at(0, &img), Ok(img.len()));
            f
        };
        let img_a = make_mbr_img("loop-part-a.img", 0x11);
        let img_b = make_mbr_img("loop-part-b.img", 0x22);

        let lo_guard = LoopSlotGuard::install(9);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img_a, false, Some(&info), Some(512))
            .expect("bind loop9");
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        let discovered = block::partition::discover_and_register_partitions(&lo_blk)
            .expect("discover loop9 partitions");
        assert_eq!(discovered.len(), 1);
        {
            let mut guard = lo.state.write();
            guard
                .as_mut()
                .expect("bound")
                .partitions
                .push(discovered[0].0.clone());
        }

        let _p1_reg_cleanup = BlockRegCleanup("loop9p1");
        let p1 = block::get_device("loop9p1").expect("loop9p1 registered");
        let p1_part = p1.as_partition_device().expect("partition device");

        // Open holder on loop9p1 MUST block both explicit clear_backing and autoclear.
        let p1_holder = PartHolderGuard::acquire(p1_part);
        assert_eq!(LoopBlockDevice::clear_backing(&lo), Err(FsError::Busy));
        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop9");
        drop(open_guard);
        assert!(
            lo.is_bound(),
            "open partition holder must prevent loop autoclear"
        );

        // Once the partition holder closes, `dec_open_holders()` automatically
        // invokes the registered hook -> autoclear detaches AND permanently
        // retires the old PartitionBlockDevice handle!
        p1_holder.release();
        assert!(
            !lo.is_bound(),
            "releasing last partition holder must allow deferred autoclear"
        );
        assert!(
            p1_part.is_retired(),
            "old PartitionBlockDevice must be retired before rebinding"
        );

        // Rebind file B to the same LoopBlockDevice: writes through the retained
        // stale `p1` handle MUST fail with Offline and NEVER touch file B!
        LoopBlockDevice::set_backing(&lo, img_b, false, None, Some(512)).expect("rebind loop9");
        assert_eq!(p1.write_sync(0, &[0xFFu8; 512]), Err(BlockError::Offline));
        let mut verify = [0u8; 512];
        lo.read_sync(64, &mut verify).expect("read file B");
        assert!(
            verify.iter().all(|&b| b == 0x22),
            "file B must be untouched"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_refresh_capacity_retires_stale_partition_and_blocks_stale_dm() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-shrink-part.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            // Use sparse truncate + single 512-byte MBR sector write so hosted
            // runs never exceed RamFs's 524,288-byte per-class budget when
            // running after other tests that retain RamFs memory.
            assert_eq!(f.truncate(1000 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&800u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&200u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_reg_cleanup = BlockRegCleanup("loop8p1");

        let lo_guard = LoopSlotGuard::install(8);
        let lo = Arc::clone(&lo_guard.dev);
        LoopBlockDevice::set_backing(&lo, img.clone(), false, None, Some(512)).expect("bind loop8");
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        let discovered = block::partition::discover_and_register_partitions(&lo_blk)
            .expect("discover loop8 partitions");
        assert_eq!(discovered.len(), 1);
        {
            let mut guard = lo.state.write();
            guard
                .as_mut()
                .expect("bound")
                .partitions
                .push(discovered[0].0.clone());
        }
        let stale_p1 = block::get_device("loop8p1").expect("loop8p1");
        assert_eq!(stale_p1.capacity_sectors(), 200);

        // Shrink backing file to 850 sectors and refresh capacity.
        assert_eq!(img.truncate(850 * 512), Ok(()));
        LoopBlockDevice::refresh_capacity(&lo).expect("refresh capacity");
        assert_eq!(lo.capacity_sectors(), 850);
        assert!(
            stale_p1.as_partition_device().unwrap().is_retired(),
            "refresh_capacity must retire stale partition"
        );
        assert!(
            block::get_device("loop8p1").is_none(),
            "out-of-bounds partition must not remain registered after shrink"
        );

        // Attempting to build a DM table referencing the retained stale partition
        // handle MUST fail closed.
        let dm_res = block::dm::DmDevice::try_new(
            "dm-stale-part",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 200,
                kind: block::dm::DmTargetKind::Linear {
                    target: stale_p1,
                    start_sector: 0,
                },
            }],
        );
        assert_eq!(dm_res.err(), Some(BlockError::Invalid));
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_rejects_stacking_through_dm_and_unregistered_partition_parent() {
        use crate::types::OpenFlags;
        use block::dm::{DmDevice, DmTableEntry, DmTargetKind};
        use block::partition::{PartitionBlockDevice, PartitionDescriptor, PartitionScheme};
        use kernel_core::ROOT_MNT_NAMESPACE;

        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = crate::manager::Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .unwrap();
        let bind = |lo: &Arc<LoopBlockDevice>, path: &str| {
            let fd = vfs
                .open_trusted(path, OpenFlags::new(OpenFlags::O_RDWR), 0)
                .unwrap();
            let handle = fd.as_any().downcast_ref::<FileHandle>().unwrap().clone();
            LoopBlockDevice::set_backing_with_handle_in(
                &vfs,
                lo,
                handle.inode().clone(),
                Some(handle),
                true,
                false,
                None,
                Some(512),
            )
        };
        let linear = |name: &str, target: Arc<dyn BlockDevice>| {
            DmDevice::try_new(
                name,
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 128,
                    kind: DmTargetKind::Linear {
                        target,
                        start_sector: 0
                    },
                }],
            )
            .unwrap()
        };
        let mount_image = |path: &str, dev: Arc<dyn BlockDevice>| {
            vfs.create_trusted(path, FileMode::directory(0o755))
                .unwrap();
            let fs = Fat32Fs::mount(dev).unwrap();
            assert!(!fs.is_loop_backed());
            vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, path, fs)
                .unwrap();
        };
        let create_image = |path: &str| {
            let file = vfs.create_trusted(path, FileMode::regular(0o600)).unwrap();
            let data = format_fat32_buffer(128, 1);
            assert_eq!(file.write_at(0, &data), Ok(data.len()));
        };
        let a = LoopSlotGuard::install(60);
        let b = LoopSlotGuard::install(61);
        create_image("/a.img");
        bind(&a.dev, "/a.img").unwrap();
        let lower: Arc<dyn BlockDevice> = a.dev.clone();
        assert!(block::get_device(lower.name()).is_none());
        let partition: Arc<dyn BlockDevice> = Arc::try_new(
            PartitionBlockDevice::try_new(
                lower.clone(),
                PartitionDescriptor {
                    number: 1,
                    start_lba: 0,
                    sector_count: 128,
                    scheme: PartitionScheme::Mbr,
                    mbr_type: 0x83,
                    gpt_type_guid: [0; 16],
                    gpt_unique_guid: [0; 16],
                },
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            block_device_depends_on_name(&partition, lower.name()),
            Ok(true)
        );
        let mapped = linear("dm-loop-part", partition.clone());
        mount_image("/nested", mapped);
        let inner = vfs
            .create_trusted("/nested/b.img", FileMode::regular(0o600))
            .unwrap();
        assert_eq!(inner.write_at(0, &[0; 512]), Ok(512));
        assert_eq!(bind(&b.dev, "/nested/b.img"), Err(FsError::Invalid));
        assert!(!b.dev.is_bound());
        // The whole-device mapping points at the same image as partition 1.
        mount_image("/direct", linear("dm-loop-whole", lower.clone()));
        assert_eq!(bind(&b.dev, "/direct/b.img"), Err(FsError::Invalid));
        assert!(!b.dev.is_bound());

        // Reverse order: load a loop target after a loop has bound a file
        // on the destination DM. An unrelated single-loop table remains legal.
        let disk = Arc::try_new(MemDisk {
            name: "loop-depth-disk",
            data: Mutex::new(format_fat32_buffer(128, 1)),
            fail_reads: AtomicBool::new(false),
            durability: DurabilityGuarantee::FlushBarrier,
        })
        .unwrap();
        let dest = linear("dm-lower", disk.clone());
        let unrelated = linear("dm-independent", disk);
        mount_image("/plain", dest.clone());
        let file = vfs
            .create_trusted("/plain/b.img", FileMode::regular(0o600))
            .unwrap();
        assert_eq!(file.write_at(0, &[0; 512]), Ok(512));
        assert_eq!(target_depends_on_dm_via_loop(&partition, &dest), Ok(false));
        bind(&b.dev, "/plain/b.img").unwrap();
        assert_eq!(target_depends_on_dm_via_loop(&partition, &dest), Ok(true));
        assert_eq!(target_depends_on_dm_via_loop(&lower, &dest), Ok(true));
        assert_eq!(target_depends_on_dm_via_loop(&lower, &unrelated), Ok(false));
        let upper: Arc<dyn BlockDevice> = b.dev.clone();
        assert_eq!(target_depends_on_dm_via_loop(&upper, &dest), Ok(true));
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn mounted_fat32_on_dm_blocks_suspend_and_unrelated_reload_but_allows_online_growth() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let make_fat_loop = |slot: usize, name: &str| {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, name, FileMode::regular(0o600), &ctx)
                .expect("create fat img");
            let fat_bytes = format_fat32_buffer(128, 1);
            assert_eq!(f.write_at(0, &fat_bytes), Ok(fat_bytes.len()));
            let lo = LoopBlockDevice::try_new(slot as u32).expect("create loop");
            LoopBlockDevice::set_backing(&lo, f, false, None, Some(512)).expect("bind loop");
            lo
        };

        let lo_orig = make_fat_loop(6, "dm-fat-orig.img");
        let lo_other = make_fat_loop(7, "dm-fat-other.img");

        let dm = block::dm::DmDevice::try_new(
            "dm-mounted-fat32",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 128,
                kind: block::dm::DmTargetKind::Linear {
                    target: lo_orig.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm");

        let dm_blk: Arc<dyn BlockDevice> = dm.clone();
        let fat_fs = Fat32Fs::mount(dm_blk).expect("mount fat32 on dm");
        let fat_root = fat_fs.root_inode();
        {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let file = fat_fs
                .create(&fat_root, "mounted.txt", FileMode::regular(0o644), &ctx)
                .expect("create mounted.txt");
            assert_eq!(file.write_at(0, b"dm-live-ok"), Ok(10));
        }
        fat_fs.sync().expect("sync fat32");

        // 1) Mounted DM rejects suspend.
        assert_eq!(dm.set_suspended(true), Err(BlockError::Busy));

        // 2) Mounted DM rejects unrelated backing swap on existing [0..128).
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 128,
                kind: block::dm::DmTargetKind::Linear {
                    target: lo_other.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage unrelated fat32");
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Busy));

        // 3) Mounted DM allows prefix-preserving online growth [0..128) -> lo_orig,
        //    [128..256) -> lo_other while keeping the live mount intact.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![
                block::dm::DmTableEntry {
                    logical_start: 0,
                    sector_count: 128,
                    kind: block::dm::DmTargetKind::Linear {
                        target: lo_orig.clone(),
                        start_sector: 0,
                    },
                },
                block::dm::DmTableEntry {
                    logical_start: 128,
                    sector_count: 128,
                    kind: block::dm::DmTargetKind::Linear {
                        target: lo_other.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("stage online growth");
        dm.reload_inactive_table()
            .expect("online growth succeeds while mounted");
        assert_eq!(dm.capacity_sectors(), 256);

        let f_back = fat_fs.lookup(&fat_root, "mounted.txt").expect("lookup");
        let mut read_buf = [0u8; 10];
        assert_eq!(f_back.read_at(0, &mut read_buf), Ok(10));
        assert_eq!(&read_buf, b"dm-live-ok");

        drop(f_back);
        drop(fat_root);
        drop(fat_fs);
        assert!(dm.set_suspended(true).is_ok());
        drop(dm);
        let _ = LoopBlockDevice::clear_backing(&lo_orig);
        let _ = LoopBlockDevice::clear_backing(&lo_other);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partition_unmount_releases_holder_before_autoclear() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-part-umount.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(200 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_reg_cleanup = BlockRegCleanup("loop5p1");
        let lo_guard = LoopSlotGuard::install(5);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img, false, Some(&info), Some(512)).expect("bind loop5");
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        let discovered =
            block::partition::discover_and_register_partitions(&lo_blk).expect("discover loop5p1");
        assert_eq!(discovered.len(), 1);
        {
            let mut guard = lo.state.write();
            guard
                .as_mut()
                .expect("bound")
                .partitions
                .push(discovered[0].0.clone());
        }

        let p1 = block::get_device("loop5p1").expect("loop5p1");
        let p1_key = Arc::as_ptr(&p1) as *const () as usize;
        let lo_key = LoopBlockDevice::device_lease_key(&lo);
        let lease = BlockMountLease::acquire_for_device(&p1, p1_key, lo_key)
            .expect("mount lease on loop5p1");

        // Close loop opener while partition is mounted: autoclear defers.
        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop5");
        drop(open_guard);
        assert!(lo.is_bound(), "mounted partition must defer loop autoclear");

        // Unmounting (`BlockMountLease::drop`) MUST release the partition holder
        // BEFORE invoking autoclear so loop5 detaches and loop5p1 retires!
        drop(lease);
        assert!(
            !lo.is_bound(),
            "dropping BlockMountLease on loop partition must trigger autoclear"
        );
        assert!(
            p1.as_partition_device().unwrap().is_retired(),
            "loop5p1 must retire on unmount-triggered autoclear"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_exclusive_open_holds_persistent_mount_lease_and_autoclears_on_close() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, "loop-excl-lease.img", FileMode::regular(0o600), &ctx)
                .expect("create img");
            assert_eq!(f.truncate(64 * 512), Ok(()));
            f
        };

        let _blk_cleanup = BlockRegCleanup("loop6");
        let lo_guard = LoopSlotGuard::install(6);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop6");
        let vfs = crate::manager::Vfs::new();
        let devfs = vfs.install_test_devfs();
        vfs.register_block_device(lo_blk.name(), lo_blk.clone())
            .unwrap();
        let open_excl = || {
            let inode = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
            let prepared = crate::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(devfs.clone());
            inode.open(crate::OpenFlags::new(crate::OpenFlags::O_EXCL), prepared)
        };

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img, false, Some(&info), Some(512)).expect("bind loop6");

        let lo_key = LoopBlockDevice::device_lease_key(&lo);
        assert!(!BlockMountLease::is_tree_mounted(lo_key));

        // Exclusive open of a loop device must hold a persistent BlockMountLease
        // across its open lifetime, blocking competing mounts, DM admission checks,
        // and second O_EXCL opens symmetrically.
        let excl_fd = open_excl().expect("first O_EXCL loop open");
        assert!(
            BlockMountLease::is_tree_mounted(lo_key),
            "O_EXCL loop open must hold persistent BlockMountLease"
        );
        assert_eq!(
            BlockMountLease::acquire_for_device(&lo_blk, lo_key, 0).err(),
            Some(FsError::Busy)
        );
        assert_eq!(open_excl().err(), Some(FsError::Busy));

        // Dropping the O_EXCL descriptor drops ExclBlockDevInode (releasing the
        // mount lease) strictly BEFORE LoopOpenGuard::drop runs try_autoclear.
        drop(excl_fd);
        assert!(!BlockMountLease::is_tree_mounted(lo_key));
        assert!(
            !lo.is_bound(),
            "closing last O_EXCL loop fd must release lease before autoclear"
        );
        let _ = vfs.unregister_block_device(lo_blk.name());
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_exclusive_open_blkrrpart_reuses_lease_and_publishes_on_close() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-excl-rrpart.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(200 * 512), Ok(()));
            f
        };

        let _blk_cleanup = BlockRegCleanup("loop7");
        let _p1_cleanup = BlockRegCleanup("loop7p1");
        let lo_guard = LoopSlotGuard::install(7);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop7");
        let vfs = crate::manager::Vfs::new();
        let devfs = vfs.install_test_devfs();
        vfs.register_block_device(lo_blk.name(), lo_blk.clone())
            .unwrap();

        LoopBlockDevice::set_backing(&lo, img, false, None, Some(512)).expect("bind loop7");

        // Open /dev/loop7 O_EXCL, write a valid MBR, and run BLKRRPART on the
        // SAME O_EXCL descriptor. It must reuse the caller's lease instead of
        // self-conflicting with EBUSY, keep loop7p1 closed until close, and
        // publish loop7p1 when the O_EXCL descriptor closes.
        let inode = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
        let prepared = crate::PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(devfs.clone());
        let excl_fd = inode
            .open(
                crate::OpenFlags::new(crate::OpenFlags::O_RDWR | crate::OpenFlags::O_EXCL),
                prepared,
            )
            .expect("O_EXCL loop open");

        let mut mbr = [0u8; 512];
        mbr[446 + 4] = 0x83;
        mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        mbr[510] = 0x55;
        mbr[511] = 0xAA;
        let gen_before_write = lo.binding_gen.load(Ordering::Acquire);
        let excl_handle = excl_fd
            .as_any()
            .downcast_ref::<crate::FileHandle>()
            .expect("FileHandle");
        assert_eq!(excl_handle.inode().write_at(0, &mbr), Ok(512));
        assert!(
            lo.binding_gen.load(Ordering::Acquire) > gen_before_write,
            "exclusive write on loop device must advance binding_gen"
        );

        let parts = rescan_block_device_partitions_with_inode(
            &vfs,
            &lo_blk,
            Some(excl_handle.inode().as_ref()),
        )
        .expect("BLKRRPART on caller's own O_EXCL loop fd must succeed");
        assert_eq!(parts, 1);

        // Non-exclusive O_RDWR loop control opens succeed (allowing standard
        // `mount -o loop` / `LO_FLAGS_AUTOCLEAR` handoff), but attempting a raw
        // `write_at` while the O_EXCL lease is held must fail with Busy.
        {
            let inode = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
            let prepared = crate::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(devfs.clone());
            let rw_fd = inode
                .open(crate::OpenFlags::new(crate::OpenFlags::O_RDWR), prepared)
                .expect("unwritten O_RDWR loop control open allowed");
            let rw_handle = rw_fd
                .as_any()
                .downcast_ref::<crate::FileHandle>()
                .expect("FileHandle");
            assert_eq!(
                rw_handle.inode().write_at(0, &[0u8; 4]),
                Err(FsError::Busy),
                "raw write through O_RDWR loop fd must fail Busy while O_EXCL is held"
            );
            drop(rw_fd);
        }

        // Staged loop7p1 must stay closed (Busy) until O_EXCL descriptor closes.
        let p1 = block::get_device("loop7p1").expect("loop7p1 registered");
        assert!(p1
            .as_partition_device()
            .unwrap()
            .inc_open_holders()
            .is_err());

        drop(excl_fd);

        // After closing O_EXCL descriptor, loop7p1 is published and usable.
        let p1 = block::get_device("loop7p1").expect("loop7p1 remains registered");
        assert!(p1.as_partition_device().unwrap().inc_open_holders().is_ok());
        p1.as_partition_device().unwrap().dec_open_holders();

        // Symmetrically:
        // (a) An unwritten O_RDWR loop control fd allows `mount()` (standard
        //     `mount -o loop` + `LO_FLAGS_AUTOCLEAR` handoff) while rejecting
        //     raw writes with `Busy` during the mount.
        // (b) Once a non-exclusive O_RDWR loop fd performs a raw write, its
        //     persistent `RAW_BLOCK_WRITERS` claim blocks `O_EXCL` opens,
        //     mounts, and competing geometry rescans until closed (while still
        //     permitting a sole self `O_RDWR` `BLKRRPART`).
        {
            let inode = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
            let prepared = crate::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(devfs.clone());
            let rw_fd = inode
                .open(crate::OpenFlags::new(crate::OpenFlags::O_RDWR), prepared)
                .expect("non-exclusive O_RDWR loop open");
            let rw_handle = rw_fd
                .as_any()
                .downcast_ref::<crate::FileHandle>()
                .expect("FileHandle");

            // (a) Unwritten O_RDWR control fd does NOT block mount lease.
            let lo_key = LoopBlockDevice::device_lease_key(&lo);
            let mnt = BlockMountLease::acquire_for_device(&lo_blk, lo_key, 0)
                .expect("unwritten O_RDWR loop control fd must allow mount handoff");
            assert_eq!(
                rw_handle.inode().write_at(0, &[0u8; 4]),
                Err(FsError::Busy),
                "raw write on O_RDWR loop fd must fail Busy while mounted"
            );
            drop(mnt);

            // (b) After first raw write, RAW_BLOCK_WRITERS claim persists until close.
            assert_eq!(rw_handle.inode().write_at(512, &[0x5A; 4]), Ok(4));
            let inode2 = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
            let prepared2 = crate::PreparedFileHandle::try_new()
                .unwrap()
                .bind_filesystem(devfs.clone());
            assert_eq!(
                inode2
                    .open(
                        crate::OpenFlags::new(crate::OpenFlags::O_RDWR | crate::OpenFlags::O_EXCL),
                        prepared2,
                    )
                    .err(),
                Some(FsError::Busy)
            );
            assert_eq!(
                BlockMountLease::acquire_for_device(&lo_blk, lo_key, 0).err(),
                Some(FsError::Busy)
            );
            // Competing (caller_inode = None) BLKRRPART and LOOP_SET_BLOCK_SIZE
            // fail Busy, while sole self O_RDWR BLKRRPART succeeds.
            assert_eq!(
                rescan_block_device_partitions_with_inode(&vfs, &lo_blk, None),
                Err(FsError::Busy)
            );
            assert_eq!(
                LoopBlockDevice::set_block_size_in_with_inode(&vfs, &lo, 1024, None),
                Err(FsError::Busy)
            );
            assert_eq!(
                rescan_block_device_partitions_with_inode(
                    &vfs,
                    &lo_blk,
                    Some(rw_handle.inode().as_ref()),
                ),
                Ok(1)
            );
            drop(rw_fd);
        }

        // Now open O_EXCL again, issue a write (including a failing/partial
        // beyond-EOF write) WITHOUT BLKRRPART, and close. The dirty close must
        // detach loop7p1, prune LoopBacking::partitions, and advance binding_gen.
        let inode = devfs.lookup(&devfs.root_inode(), lo_blk.name()).unwrap();
        let prepared = crate::PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(devfs.clone());
        let excl_fd2 = inode
            .open(
                crate::OpenFlags::new(crate::OpenFlags::O_RDWR | crate::OpenFlags::O_EXCL),
                prepared,
            )
            .expect("second O_EXCL loop open");
        let gen_before_err_write = lo.binding_gen.load(Ordering::Acquire);
        // Writing past capacity returns NoSpace after marking dirty & bumping gen.
        let excl_handle2 = excl_fd2
            .as_any()
            .downcast_ref::<crate::FileHandle>()
            .expect("FileHandle");
        assert_eq!(
            excl_handle2.inode().write_at(200 * 512, &[0xAB; 16]),
            Err(FsError::NoSpace)
        );
        assert!(
            lo.binding_gen.load(Ordering::Acquire) > gen_before_err_write,
            "even a failing non-empty exclusive write must advance binding_gen"
        );
        drop(excl_fd2);

        assert!(
            block::get_device("loop7p1").is_none(),
            "dirty O_EXCL close without BLKRRPART must detach stale loop7p1"
        );
        {
            let guard = lo.state.read();
            let backing = guard.as_ref().expect("loop7 still bound");
            assert!(
                backing.partitions.is_empty(),
                "dirty O_EXCL close must prune LoopBacking::partitions"
            );
        }

        let _ = vfs.unregister_block_device("loop7p1");
        let _ = vfs.unregister_block_device(lo_blk.name());
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partition_dm_drop_triggers_autoclear_without_manual_retry() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-part-dm-drop.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(200 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_reg_cleanup = BlockRegCleanup("loop4p1");
        let lo_guard = LoopSlotGuard::install(4);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img, false, Some(&info), Some(512)).expect("bind loop4");
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        let discovered =
            block::partition::discover_and_register_partitions(&lo_blk).expect("discover loop4p1");
        assert_eq!(discovered.len(), 1);
        {
            let mut guard = lo.state.write();
            guard
                .as_mut()
                .expect("bound")
                .partitions
                .push(discovered[0].0.clone());
        }
        let p1 = block::get_device("loop4p1").expect("loop4p1");

        // Build a direct DM table over loop4p1 (holding a `PartitionLease`,
        // mirroring a retained `DM_TABLE_STATUS` `Arc<DmTable>` snapshot).
        let dm = block::dm::DmDevice::try_new(
            "dm-loop4p1-snap",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 100,
                kind: block::dm::DmTargetKind::Linear {
                    target: p1.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm over loop4p1");

        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop4");
        drop(open_guard);
        assert!(
            lo.is_bound(),
            "retained DM PartitionLease must defer loop autoclear"
        );

        // Dropping the DM table releases `PartitionLease` -> `dec_open_holders`
        // invokes the registered hook -> loop4 detaches automatically with NO
        // manual `retry_pending_autoclears()` call!
        drop(dm);
        assert!(
            !lo.is_bound(),
            "dropping last DM table over loop partition must automatically trigger autoclear"
        );
        assert!(p1.as_partition_device().unwrap().is_retired());
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn direct_dm_whole_loop_backing_lease_blocks_clear_until_drop() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-direct-dm-lease.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(64 * 512), Ok(()));
            f
        };

        let lo_guard = LoopSlotGuard::install(3);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img, false, Some(&info), Some(512)).expect("bind loop3");

        // Unregistered direct `DmDevice::try_new` (not in `GLOBAL_DM_REGISTRY`)
        // acquires a whole-loop `BackingLease`.
        let dm = block::dm::DmDevice::try_new(
            "dm-direct-loop3",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 64,
                kind: block::dm::DmTargetKind::Linear {
                    target: lo.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create direct dm over loop3");

        // Explicit clear_backing and autoclear MUST both be blocked by the lease.
        assert_eq!(LoopBlockDevice::clear_backing(&lo), Err(FsError::Busy));
        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop3");
        drop(open_guard);
        assert!(
            lo.is_bound(),
            "whole-loop DM BackingLease must defer autoclear"
        );

        // Dropping the direct DM releases `BackingLease` -> automatic autoclear.
        drop(dm);
        assert!(
            !lo.is_bound(),
            "dropping last whole-loop DM BackingLease must automatically trigger autoclear"
        );
    }

    struct GatedScanFailInode {
        size: u64,
        data: Mutex<Vec<u8>>,
        stall_read_off: u64,
        entered: AtomicBool,
        release: AtomicBool,
    }

    impl crate::traits::Inode for GatedScanFailInode {
        fn ino(&self) -> u64 {
            9002
        }
        fn fs_id(&self) -> u64 {
            9002
        }
        fn stat(&self) -> Result<crate::types::Stat, FsError> {
            let mut st = crate::types::Stat::default();
            st.ino = 9002;
            st.mode = FileMode::regular(0o600);
            st.size = self.size;
            st.nlink = 1;
            Ok(st)
        }
        fn open(
            self: Arc<Self>,
            flags: crate::types::OpenFlags,
            prepared: crate::traits::PreparedFileHandle,
        ) -> Result<kernel_core::FileDescriptor, FsError> {
            let inode: Arc<dyn crate::traits::Inode> = self;
            Ok(prepared.finalize(inode, flags, true))
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
            if offset == self.stall_read_off {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
                return Err(FsError::Io);
            }
            let data = self.data.lock();
            let start = offset as usize;
            if start >= data.len() {
                return Ok(0);
            }
            let n = buf.len().min(data.len() - start);
            buf[..n].copy_from_slice(&data[start..start + n]);
            Ok(n)
        }
        fn write_at(&self, offset: u64, src: &[u8]) -> Result<usize, FsError> {
            let mut data = self.data.lock();
            let start = offset as usize;
            if start.checked_add(src.len()).is_none_or(|e| e > data.len()) {
                return Err(FsError::NoSpace);
            }
            data[start..start + src.len()].copy_from_slice(src);
            Ok(src.len())
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn generic_rescan_block_device_partitions_redirects_loop_into_loop_tracking() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let _devfs = vfs.install_test_devfs();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-generic-rescan.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(200 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_reg_cleanup = BlockRegCleanup("loop2p1");
        let _lo_reg_cleanup = BlockRegCleanup("loop2");
        let lo_guard = LoopSlotGuard::install(2);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop2");
        vfs.register_block_device("loop2", lo_blk.clone())
            .expect("devfs loop2");

        // Bind WITHOUT LO_FLAGS_PARTSCAN, then call the generic public rescan
        // helper directly: it MUST redirect into LoopBlockDevice tracking!
        LoopBlockDevice::set_backing(&lo, img, false, None, Some(512)).expect("bind loop2");
        assert_eq!(rescan_block_device_partitions_in(&vfs, &lo_blk), Ok(1));

        let p1 = block::get_device("loop2p1").expect("loop2p1 registered");
        let p1_part = p1.as_partition_device().expect("partition device");
        let holder = PartHolderGuard::acquire(p1_part);
        assert_eq!(
            LoopBlockDevice::clear_backing(&lo),
            Err(FsError::Busy),
            "loop2p1 published via generic rescan must be tracked and block detach"
        );
        holder.release();

        LoopBlockDevice::clear_backing(&lo).expect("clear loop2 after holder release");
        assert!(
            p1_part.is_retired(),
            "loop2p1 published via generic rescan must retire on detach"
        );
        let _ = vfs.unregister_block_device("loop2");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_failed_config_with_partscan_never_exposes_tentative_offset_or_binding() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Part A: failed initial bind with LO_FLAGS_PARTSCAN never exposes bound state.
        let inode_a = Arc::new(GatedScanFailInode {
            size: 16 * 512,
            data: Mutex::new(alloc::vec![0u8; 16 * 512]),
            stall_read_off: 0,
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let lo_guard = LoopSlotGuard::install(1);
        let lo = Arc::clone(&lo_guard.dev);

        {
            let _release_a = GoReleaseGuard(&inode_a.release);
            lo_guard.set_skip_clear_on_panic(true);
            let lo_t = Arc::clone(&lo);
            let ino_t: Arc<dyn crate::traits::Inode> = inode_a.clone();
            let (tx_a, rx_a) = std::sync::mpsc::channel();
            let t_a = std::thread::spawn(move || {
                let mut info = LoopInfo64::default();
                info.lo_flags = LO_FLAGS_PARTSCAN;
                let res = LoopBlockDevice::set_backing(&lo_t, ino_t, false, Some(&info), Some(512));
                let _ = tx_a.send(res);
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode_a.entered.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < deadline, "scan A did not enter");
                std::thread::yield_now();
            }
            let lo_probe_a = Arc::clone(&lo);
            let (tx_pa, rx_pa) = std::sync::mpsc::channel();
            let t_pa = std::thread::spawn(move || {
                let bound = lo_probe_a.is_bound();
                let w_res = lo_probe_a.write_sync(0, &[0x11u8; 512]);
                let lease_err = lo_probe_a.try_acquire_dm_backing_lease().is_err();
                let _ = tx_pa.send((bound, w_res, lease_err));
            });
            let (bound, w_res, lease_err) = rx_pa
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: Part A probe timed out");
            t_pa.join().expect("join probe A");
            assert!(
                !bound,
                "failed initial bind must never expose bound state during scan"
            );
            assert_eq!(w_res, Err(BlockError::Offline));
            assert!(lease_err);
            drop(_release_a);
            assert_eq!(
                rx_a.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("bind A timeout"),
                Err(FsError::Io)
            );
            t_a.join().expect("join A");
            lo_guard.set_skip_clear_on_panic(false);
        }
        assert!(!lo.is_bound());

        // Part B: failed `set_status64` offset change (0 -> 4096) with PARTSCAN
        // keeps concurrent writes strictly at old offset 0 and never writes offset 4096!
        let inode_b = Arc::new(GatedScanFailInode {
            size: 16 * 512,
            data: Mutex::new(alloc::vec![0u8; 16 * 512]),
            stall_read_off: 4096,
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let ino_b_dyn: Arc<dyn crate::traits::Inode> = inode_b.clone();
        LoopBlockDevice::set_backing(&lo, ino_b_dyn, false, None, Some(512))
            .expect("bind loop1 at offset 0");

        {
            let _release_b = GoReleaseGuard(&inode_b.release);
            lo_guard.set_skip_clear_on_panic(true);
            let lo_t2 = Arc::clone(&lo);
            let (tx_b, rx_b) = std::sync::mpsc::channel();
            let t_b = std::thread::spawn(move || {
                let mut info = LoopInfo64::default();
                info.lo_offset = 4096;
                info.lo_flags = LO_FLAGS_PARTSCAN;
                let res = LoopBlockDevice::set_status64(&lo_t2, &info);
                let _ = tx_b.send(res);
            });
            let deadline_b = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode_b.entered.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline_b,
                    "scan B did not enter"
                );
                std::thread::yield_now();
            }
            // Concurrent write while tentative offset=4096 is being scanned MUST
            // target the committed offset 0, NEVER tentative offset 4096!
            let lo_probe_b = Arc::clone(&lo);
            let (tx_pb, rx_pb) = std::sync::mpsc::channel();
            let t_pb = std::thread::spawn(move || {
                let _ = tx_pb.send(lo_probe_b.write_sync(0, &[0xABu8; 512]));
            });
            assert_eq!(
                rx_pb
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("watchdog: Part B write probe timed out"),
                Ok(512)
            );
            t_pb.join().expect("join probe B");
            drop(_release_b);
            assert_eq!(
                rx_b.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("set_status64 timeout"),
                Err(FsError::Io)
            );
            t_b.join().expect("join B");
            lo_guard.set_skip_clear_on_panic(false);
        }

        let data = inode_b.data.lock();
        assert!(
            data[0..512].iter().all(|&b| b == 0xAB),
            "concurrent write must have landed at committed offset 0"
        );
        assert!(
            data[4096..4608].iter().all(|&b| b == 0),
            "tentative offset 4096 must NEVER be written during failed config"
        );
        assert_eq!(lo.get_status64().expect("status").lo_offset, 0);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_autoclear_retry_fallback_drains_when_workqueue_unavailable() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-wq-fallback.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(16 * 512), Ok(()));
            f
        };

        let lo_guard = LoopSlotGuard::install(0);
        let lo = Arc::clone(&lo_guard.dev);
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_AUTOCLEAR;
        LoopBlockDevice::set_backing(&lo, img, false, Some(&info), Some(512)).expect("bind loop0");

        // Defer autoclear by closing while `BLOCK_RESCAN_LOCK` is held, then
        // deterministically verify handoff when `system_wq` is uninitialized
        // (`schedule_work` returns Err):
        // - `schedule_deferred_autoclear_handoff()` MUST arm
        //   `AUTOCLEAR_RETRY_NEEDED` instead of dropping work.
        // - Contended `dispatch_deferred_autoclears()` under `BLOCK_RESCAN_LOCK`
        //   or `LOOP_MANAGER` contention MUST NOT block and MUST preserve both
        //   `AUTOCLEAR_RETRY_NEEDED` and `HAS_RESCAN_CONTENTION_RETRY`.
        // - Uncontended `dispatch_deferred_autoclears()` (with ZERO manual
        //   `retry_pending_autoclears()` calls!) MUST detach `loop0` and clear
        //   `AUTOCLEAR_RETRY_NEEDED`.
        AUTOCLEAR_WORK_QUEUED.store(false, Ordering::SeqCst);
        AUTOCLEAR_RETRY_NEEDED.store(false, Ordering::SeqCst);

        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop0");
        {
            let _raw_rescan = BLOCK_RESCAN_LOCK.lock();
            drop(open_guard);
            assert!(
                lo.is_bound(),
                "autoclear must defer under rescan contention"
            );
            assert!(lo.autoclear_pending.load(Ordering::Acquire));
            assert!(HAS_RESCAN_CONTENTION_RETRY.load(Ordering::Acquire));
            schedule_deferred_autoclear_handoff();
            assert!(
                !AUTOCLEAR_WORK_QUEUED.load(Ordering::Acquire),
                "uninitialized system_wq must not leave AUTOCLEAR_WORK_QUEUED stuck true"
            );
            assert!(
                AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire),
                "workqueue failure must arm independent process-context fallback"
            );
            dispatch_deferred_autoclears();
            assert!(
                lo.is_bound(),
                "contended dispatch pass must not block or detach prematurely"
            );
            assert!(
                AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire),
                "contended dispatch pass must re-arm fallback"
            );
            assert!(
                HAS_RESCAN_CONTENTION_RETRY.load(Ordering::Acquire),
                "contended dispatch pass must preserve contention retry hint"
            );
        }

        // Also verify `LOOP_MANAGER` contention preserves BOTH retry hints
        // rather than dropping the notification before workqueue recovery.
        {
            let _mgr_guard = LOOP_MANAGER.lock();
            dispatch_deferred_autoclears();
            assert!(
                AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire),
                "LOOP_MANAGER contention must keep AUTOCLEAR_RETRY_NEEDED armed"
            );
            assert!(
                HAS_RESCAN_CONTENTION_RETRY.load(Ordering::Acquire),
                "LOOP_MANAGER contention must preserve HAS_RESCAN_CONTENTION_RETRY"
            );
        }

        dispatch_deferred_autoclears();
        assert!(
            !lo.is_bound(),
            "independent process-context fallback must detach deferred autoclear loop"
        );
        assert!(!AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire));

        // Verify explicitly queued workqueue recovery (`autoclear_workqueue_fn`)
        // ALWAYS scans pending devices even if both global hint flags are false!
        let img2 = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-wq-recovery.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img2");
            assert_eq!(f.truncate(16 * 512), Ok(()));
            f
        };
        LoopBlockDevice::set_backing(&lo, img2, false, Some(&info), Some(512))
            .expect("rebind loop0");
        let open_guard2 = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop0 #2");
        {
            let _raw_rescan = BLOCK_RESCAN_LOCK.lock();
            drop(open_guard2);
        }
        assert!(lo.is_bound());
        HAS_RESCAN_CONTENTION_RETRY.store(false, Ordering::SeqCst);
        DM_DEFERRED_PENDING.store(false, Ordering::SeqCst);
        AUTOCLEAR_WORK_QUEUED.store(true, Ordering::SeqCst);
        AUTOCLEAR_RETRY_NEEDED.store(true, Ordering::SeqCst);
        autoclear_workqueue_fn(0);
        assert!(
            !lo.is_bound(),
            "explicitly queued workqueue recovery must scan and detach even when global hints are clear"
        );
        assert!(!AUTOCLEAR_WORK_QUEUED.load(Ordering::Acquire));
        assert!(!AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire));
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_submit_bio_multi_vector_normalizes_second_vec_nomem_to_io() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let inode_raw = Arc::new(ShortThenNoMemInode {
            size: 16 * 512,
            calls: AtomicU32::new(0),
        });
        let inode: Arc<dyn crate::traits::Inode> = inode_raw.clone();
        let lo = LoopBlockDevice::try_new(11).expect("create loop11");
        LoopBlockDevice::set_backing(&lo, inode, false, None, Some(512)).expect("bind loop11");

        // 1) Malformed second vector (out-of-bounds) MUST fail BEFORE writing
        //    vector 0 (zero `write_at` calls).
        let mut bad_bio = Bio::new(BioOp::Write, 12).expect("bio");
        bad_bio
            .push_vec(block::BioVec::from_slice(&[0x11u8; 2048]).expect("vec0"))
            .expect("push vec0");
        bad_bio
            .push_vec(block::BioVec::from_slice(&[0x22u8; 2048]).expect("vec1"))
            .expect("push vec1");
        let _ = lo.submit_bio(bad_bio);
        assert_eq!(
            inode_raw.calls.load(Ordering::Acquire),
            0,
            "preflight must reject OOB second vector before any write"
        );

        // 2) Valid 2-vector BIO where vector 0 succeeds (4096 B) and vector 1
        //    hits `FsError::NoMem`: MUST complete with `BlockError::Io`!
        let completed = Arc::new(Mutex::new(None));
        let comp_cb = Arc::clone(&completed);
        let mut bio =
            Bio::new(BioOp::Write, 0)
                .expect("bio")
                .with_completion(alloc::boxed::Box::new(move |res, _bio| {
                    *comp_cb.lock() = Some(res);
                }));
        bio.push_vec(block::BioVec::from_slice(&[0xAAu8; 4096]).expect("vec0"))
            .expect("push vec0");
        bio.push_vec(block::BioVec::from_slice(&[0xBBu8; 4096]).expect("vec1"))
            .expect("push vec1");
        assert_eq!(lo.submit_bio(bio), Err(BlockError::Io));
        assert_eq!(*completed.lock(), Some(Err(BlockError::Io)));
        let _ = LoopBlockDevice::clear_backing(&lo);
    }

    struct GatedFirstOpInode {
        size: u64,
        data: Mutex<Vec<u8>>,
        stall_on_read: bool,
        stall_on_write: bool,
        stall_before_write: bool,
        short_first_write: bool,
        stalled_once: AtomicBool,
        entered: AtomicBool,
        release: AtomicBool,
    }

    impl crate::traits::Inode for GatedFirstOpInode {
        fn ino(&self) -> u64 {
            9003
        }
        fn fs_id(&self) -> u64 {
            9003
        }
        fn stat(&self) -> Result<crate::types::Stat, FsError> {
            let mut st = crate::types::Stat::default();
            st.ino = 9003;
            st.mode = FileMode::regular(0o600);
            st.size = self.size;
            st.nlink = 1;
            Ok(st)
        }
        fn open(
            self: Arc<Self>,
            flags: crate::types::OpenFlags,
            prepared: crate::traits::PreparedFileHandle,
        ) -> Result<kernel_core::FileDescriptor, FsError> {
            let inode: Arc<dyn crate::traits::Inode> = self;
            Ok(prepared.finalize(inode, flags, true))
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
            let out = {
                let data = self.data.lock();
                let start = offset as usize;
                if start >= data.len() {
                    return Ok(0);
                }
                let n = buf.len().min(data.len() - start);
                buf[..n].copy_from_slice(&data[start..start + n]);
                n
            };
            if self.stall_on_read && !self.stalled_once.swap(true, Ordering::AcqRel) {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
            }
            Ok(out)
        }
        fn write_at(&self, offset: u64, src: &[u8]) -> Result<usize, FsError> {
            let should_stall =
                self.stall_on_write && !self.stalled_once.swap(true, Ordering::AcqRel);
            if should_stall && self.stall_before_write {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
            }
            let write_len = if should_stall && self.short_first_write && src.len() > 1 {
                1
            } else {
                src.len()
            };
            {
                let mut data = self.data.lock();
                let start = offset as usize;
                if start.checked_add(write_len).is_none_or(|e| e > data.len()) {
                    return Err(FsError::NoSpace);
                }
                data[start..start + write_len].copy_from_slice(&src[..write_len]);
            }
            if should_stall && !self.stall_before_write {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
            }
            Ok(write_len)
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partscan_initial_bind_growth_and_sector_size_change_succeed_and_serve_io() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let _devfs = vfs.install_test_devfs();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-partscan-pos.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            // 200 sectors of 512B; MBR partition 1 = [64..164)
            assert_eq!(f.truncate(200 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_cleanup = BlockRegCleanup("loop7p1");
        let _p2_cleanup = BlockRegCleanup("loop7p2");
        let _lo_cleanup = BlockRegCleanup("loop7");
        let lo_guard = LoopSlotGuard::install(7);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop7");
        vfs.register_block_device("loop7", lo_blk.clone())
            .expect("devfs loop7");

        // 1) Initial bind WITH `LO_FLAGS_PARTSCAN` on an unbound (0-capacity)
        //    loop MUST validate staged partitions against prospective geometry
        //    and publish `loop7p1` cleanly!
        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_PARTSCAN;
        LoopBlockDevice::set_backing_with_handle_in(
            &vfs,
            &lo,
            img.clone(),
            None,
            true,
            false,
            Some(&info),
            Some(512),
        )
        .expect("initial PARTSCAN bind must succeed");
        let p1 = block::get_device("loop7p1").expect("loop7p1 published");
        assert_eq!(p1.sector_size(), 512);
        assert_eq!(p1.capacity_sectors(), 100);
        assert_eq!(p1.write_sync(0, &[0x3Au8; 512]), Ok(512));
        let mut r512 = [0u8; 512];
        assert_eq!(p1.read_sync(0, &mut r512), Ok(512));
        assert!(r512.iter().all(|&b| b == 0x3A));

        // 2) Grow backing file to 400 sectors and add partition 2 at [220..360)
        //    (extending beyond old 200-sector capacity); `refresh_capacity_in`
        //    with PARTSCAN MUST succeed and expose `loop7p2`!
        assert_eq!(img.truncate(400 * 512), Ok(()));
        let mut mbr2 = [0u8; 512];
        mbr2[446 + 4] = 0x83;
        mbr2[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        mbr2[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        mbr2[446 + 16 + 4] = 0x83;
        mbr2[446 + 16 + 8..446 + 16 + 12].copy_from_slice(&220u32.to_le_bytes());
        mbr2[446 + 16 + 12..446 + 16 + 16].copy_from_slice(&140u32.to_le_bytes());
        mbr2[510] = 0x55;
        mbr2[511] = 0xAA;
        assert_eq!(img.write_at(0, &mbr2), Ok(mbr2.len()));
        LoopBlockDevice::refresh_capacity_in(&vfs, &lo).expect("capacity growth PARTSCAN succeeds");
        let p2 = block::get_device("loop7p2").expect("loop7p2 published after growth");
        assert_eq!(p2.capacity_sectors(), 140);
        assert_eq!(p2.write_sync(0, &[0x7Cu8; 512]), Ok(512));
        assert_eq!(p2.read_sync(0, &mut r512), Ok(512));
        assert!(r512.iter().all(|&b| b == 0x7C));

        // 3) Change sector size 512 -> 4096 (50 sectors of 4096B; rewrite MBR
        //    for 4096B sectors: p1 = [8..32)); `set_block_size_in` with PARTSCAN
        //    MUST construct `loop7p1` with `sector_size() == 4096` and serve I/O!
        let mut mbr4k = [0u8; 512];
        mbr4k[446 + 4] = 0x83;
        mbr4k[446 + 8..446 + 12].copy_from_slice(&8u32.to_le_bytes());
        mbr4k[446 + 12..446 + 16].copy_from_slice(&24u32.to_le_bytes());
        mbr4k[510] = 0x55;
        mbr4k[511] = 0xAA;
        assert_eq!(img.write_at(0, &mbr4k), Ok(mbr4k.len()));
        LoopBlockDevice::set_block_size_in(&vfs, &lo, 4096)
            .expect("sector-size change PARTSCAN succeeds");
        assert_eq!(lo.sector_size(), 4096);
        let p1_4k = block::get_device("loop7p1").expect("loop7p1 4k published");
        assert_eq!(p1_4k.sector_size(), 4096);
        assert_eq!(p1_4k.capacity_sectors(), 24);
        assert!(p1_4k.as_partition_device().unwrap().fits_parent_geometry());
        assert_eq!(p1_4k.write_sync(0, &[0x9Du8; 4096]), Ok(4096));
        let mut r4k = [0u8; 4096];
        assert_eq!(p1_4k.read_sync(0, &mut r4k), Ok(4096));
        assert!(r4k.iter().all(|&b| b == 0x9D));

        LoopBlockDevice::clear_backing(&lo).expect("clear loop7");
        let _ = vfs.unregister_block_device("loop7");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partial_sector_write_bytes_at_pins_offset_across_concurrent_reconfig() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let mut init_data = alloc::vec![0u8; 16 * 512];
        init_data[0..512].fill(0x11);
        init_data[4096..4608].fill(0x22);
        let inode = Arc::new(GatedFirstOpInode {
            size: 16 * 512,
            data: Mutex::new(init_data),
            stall_on_read: false,
            stall_on_write: true,
            stall_before_write: false,
            short_first_write: true,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let lo_guard = LoopSlotGuard::install(6);
        let lo = Arc::clone(&lo_guard.dev);
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing(&lo, ino_dyn, false, None, Some(512))
            .expect("bind loop6 at offset 0");

        let _release_guard = GoReleaseGuard(&inode.release);
        lo_guard.set_skip_clear_on_panic(true);

        let lo_w = Arc::clone(&lo);
        let (tx_w, rx_w) = std::sync::mpsc::channel();
        let t_w = std::thread::spawn(move || {
            let res = lo_w
                .write_bytes_at(10, &[0xFF, 0xEE])
                .expect("loop byte write");
            let _ = tx_w.send(res);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !inode.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "byte write chunk 0 did not enter"
            );
            std::thread::yield_now();
        }

        // Concurrently commit a successful `set_status64` moving `lo_offset` 0 -> 4096
        // on a watchdog-bounded probe thread!
        let lo_cfg = Arc::clone(&lo);
        let (tx_cfg, rx_cfg) = std::sync::mpsc::channel();
        let t_cfg = std::thread::spawn(move || {
            let mut new_info = LoopInfo64::default();
            new_info.lo_offset = 4096;
            let res = LoopBlockDevice::set_status64(&lo_cfg, &new_info);
            let off = lo_cfg.get_status64().map(|st| st.lo_offset);
            let _ = tx_cfg.send((res, off));
        });
        let (cfg_res, cfg_off) = rx_cfg
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("watchdog: set_status64 timed out");
        t_cfg.join().expect("join set_status64");
        assert_eq!(cfg_res, Ok(()));
        assert_eq!(cfg_off, Ok(4096));

        // Release the stalled byte write: chunk 1 (`0xEE`) MUST land at its
        // pinned offset 11 and NEVER overwrite offset 4096!
        drop(_release_guard);
        assert_eq!(
            rx_w.recv_timeout(std::time::Duration::from_secs(5))
                .expect("byte write timeout"),
            Ok(2)
        );
        t_w.join().expect("join byte writer");
        lo_guard.set_skip_clear_on_panic(false);

        let data = inode.data.lock();
        assert_eq!(data[10], 0xFF, "byte 0 must land at pinned offset 10");
        assert_eq!(data[11], 0xEE, "byte 1 must land at pinned offset 11");
        assert_eq!(data[0], 0x11, "adjacent bytes at offset 0 preserved");
        assert!(
            data[4096..4608].iter().all(|&b| b == 0x22),
            "new offset 4096 must NEVER be corrupted by in-flight byte write from old offset 0"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partial_byte_write_and_concurrent_sector_write_preserve_non_overlapping_bytes() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let mut init_data = alloc::vec![0u8; 16 * 512];
        init_data[0..512].fill(0x11);
        let inode = Arc::new(GatedFirstOpInode {
            size: 16 * 512,
            data: Mutex::new(init_data),
            stall_on_read: false,
            stall_on_write: true,
            stall_before_write: true,
            short_first_write: false,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let lo_guard = LoopSlotGuard::install(4);
        let lo = Arc::clone(&lo_guard.dev);
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing(&lo, ino_dyn, false, None, Some(512))
            .expect("bind loop4 at offset 0");

        let _release_guard = GoReleaseGuard(&inode.release);
        lo_guard.set_skip_clear_on_panic(true);

        // Thread 1 starts a 1-byte `write_bytes_at(10, &[0xFF])` and stalls
        // before mutating backing data.
        let lo_b = Arc::clone(&lo);
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        let t_b = std::thread::spawn(move || {
            let res = lo_b.write_bytes_at(10, &[0xFF]).expect("loop byte write");
            let _ = tx_b.send(res);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !inode.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "byte write did not enter"
            );
            std::thread::yield_now();
        }

        // Thread 2 (watchdog-bounded) executes a full-sector `write_sync` to
        // sector 0 while the byte write is stalled in flight.
        let lo_s = Arc::clone(&lo);
        let (tx_s, rx_s) = std::sync::mpsc::channel();
        let t_s = std::thread::spawn(move || {
            let _ = tx_s.send(lo_s.write_sync(0, &[0x22u8; 512]));
        });
        assert_eq!(
            rx_s.recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: concurrent write_sync timed out"),
            Ok(512)
        );
        t_s.join().expect("join sector writer");

        // Release the 1-byte writer: because `write_bytes_at` writes only the
        // target byte range (no stale sector RMW), byte 10 becomes `0xFF` and
        // ALL other 511 bytes preserve `0x22` (NEVER reverting to stale `0x11`).
        drop(_release_guard);
        assert_eq!(
            rx_b.recv_timeout(std::time::Duration::from_secs(5))
                .expect("byte write timeout"),
            Ok(1)
        );
        t_b.join().expect("join byte writer");
        lo_guard.set_skip_clear_on_panic(false);

        let data = inode.data.lock();
        assert_eq!(data[10], 0xFF, "byte 10 must hold the 1-byte write");
        assert!(
            data[0..10].iter().all(|&b| b == 0x22) && data[11..512].iter().all(|&b| b == 0x22),
            "concurrent full-sector write must NEVER be overwritten by stale RMW bytes"
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_multi_vector_bio_pins_binding_across_concurrent_offset_change() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let inode = Arc::new(GatedFirstOpInode {
            size: 16 * 512,
            data: Mutex::new(alloc::vec![0u8; 16 * 512]),
            stall_on_read: false,
            stall_on_write: true,
            stall_before_write: false,
            short_first_write: false,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let lo_guard = LoopSlotGuard::install(5);
        let lo = Arc::clone(&lo_guard.dev);
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing(&lo, ino_dyn, false, None, Some(512))
            .expect("bind loop5 at offset 0");

        let _release_guard = GoReleaseGuard(&inode.release);
        lo_guard.set_skip_clear_on_panic(true);

        let lo_b = Arc::clone(&lo);
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        let t_b = std::thread::spawn(move || {
            let mut bio = Bio::new(BioOp::Write, 0).expect("bio");
            bio.push_vec(block::BioVec::from_slice(&[0xAAu8; 512]).expect("v0"))
                .expect("push v0");
            bio.push_vec(block::BioVec::from_slice(&[0xBBu8; 512]).expect("v1"))
                .expect("push v1");
            let _ = tx_b.send(lo_b.submit_bio(bio));
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !inode.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "BIO vec0 did not enter"
            );
            std::thread::yield_now();
        }

        // Concurrently shift `lo_offset` 0 -> 4096 between vector 0 and vector 1
        // on a watchdog-bounded probe thread!
        let lo_cfg = Arc::clone(&lo);
        let (tx_cfg, rx_cfg) = std::sync::mpsc::channel();
        let t_cfg = std::thread::spawn(move || {
            let mut new_info = LoopInfo64::default();
            new_info.lo_offset = 4096;
            let _ = tx_cfg.send(LoopBlockDevice::set_status64(&lo_cfg, &new_info));
        });
        assert_eq!(
            rx_cfg
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: set_status64 timed out"),
            Ok(())
        );
        t_cfg.join().expect("join set_status64");

        drop(_release_guard);
        assert_eq!(
            rx_b.recv_timeout(std::time::Duration::from_secs(5))
                .expect("BIO timeout"),
            Ok(())
        );
        t_b.join().expect("join BIO");
        lo_guard.set_skip_clear_on_panic(false);

        let data = inode.data.lock();
        assert!(data[0..512].iter().all(|&b| b == 0xAA), "vec0 at offset 0");
        assert!(
            data[512..1024].iter().all(|&b| b == 0xBB),
            "vec1 must stay on pinned offset 0 mapping (offset 512), NOT split onto 4096"
        );
        assert!(
            data[4096..5120].iter().all(|&b| b == 0),
            "offset 4096 must remain untouched by pinned BIO"
        );
    }

    struct Defer<F: FnOnce()>(Option<F>);

    impl<F: FnOnce()> Drop for Defer<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f();
            }
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_set_backing_rejects_intervening_bind_write_detach_cycle() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = Arc::new(crate::manager::Vfs::new());
        let _devfs = vfs.install_test_devfs();

        // Build an image with MBR partition 1 at [64..164).
        let mut img_bytes = alloc::vec![0u8; 200 * 512];
        img_bytes[446 + 4] = 0x83;
        img_bytes[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        img_bytes[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        img_bytes[510] = 0x55;
        img_bytes[511] = 0xAA;

        let inode = Arc::new(GatedFirstOpInode {
            size: (200 * 512) as u64,
            data: Mutex::new(img_bytes),
            stall_on_read: true,
            stall_on_write: false,
            stall_before_write: false,
            short_first_write: false,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });

        let _p1_cleanup = BlockRegCleanup("loop8p1");
        let _lo_cleanup = BlockRegCleanup("loop8");
        let lo_guard = LoopSlotGuard::install(8);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop8");
        vfs.register_block_device("loop8", lo_blk.clone())
            .expect("devfs loop8");

        // Thread 1 begins `set_backing_with_handle_in` with `LO_FLAGS_PARTSCAN`,
        // scanning the MBR at LBA 0 and stalling before acquiring `BLOCK_RESCAN_LOCK`.
        // Declare `t_a_join` AFTER `_p1_cleanup` / `lo_guard` and BEFORE `_release_guard`
        // so on panic `_release_guard` unblocks Thread 1, `t_a_join` joins Thread 1
        // to completion, and ONLY THEN do `lo_guard` and `_p1_cleanup` run.
        let vfs_t = Arc::clone(&vfs);
        let lo_t = Arc::clone(&lo);
        let ino_t: Arc<dyn crate::traits::Inode> = inode.clone();
        let (tx_a, rx_a) = std::sync::mpsc::channel();
        let t_a_handle = std::thread::spawn(move || {
            let mut info = LoopInfo64::default();
            info.lo_flags = LO_FLAGS_PARTSCAN;
            let res = LoopBlockDevice::set_backing_with_handle_in(
                &vfs_t,
                &lo_t,
                ino_t,
                None,
                true,
                false,
                Some(&info),
                Some(512),
            );
            let _ = tx_a.send(res);
        });
        let mut t_a_join = Defer(Some(move || {
            let _ = t_a_handle.join();
        }));
        // Declare `t_b_join` BEFORE `_release_guard` so on panic/watchdog
        // `_release_guard` ALWAYS unblocks Thread A first before joining
        // either Thread B or Thread A, preventing unwind deadlocks.
        let t_b_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
        let t_b_slot_drop = Arc::clone(&t_b_slot);
        let mut t_b_join = Defer(Some(move || {
            if let Some(h) = t_b_slot_drop.lock().take() {
                let _ = h.join();
            }
        }));
        let _release_guard = GoReleaseGuard(&inode.release);
        lo_guard.set_skip_clear_on_panic(true);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !inode.entered.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() < deadline, "scan did not enter");
            std::thread::yield_now();
        }

        // While Thread 1 is paused mid-scan, Thread 2 performs a full bind ->
        // MBR rewrite (moving partition 1 from LBA 64 to LBA 100) -> detach cycle
        // on the same loop device, bumping `binding_gen` twice and returning the
        // device to unbound state with a modified partition table on disk.
        let lo_b = Arc::clone(&lo);
        let ino_b: Arc<dyn crate::traits::Inode> = inode.clone();
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        *t_b_slot.lock() = Some(std::thread::spawn(move || {
            let bind_res = LoopBlockDevice::set_backing(&lo_b, ino_b, false, None, Some(512));
            let mut new_mbr = [0u8; 512];
            new_mbr[446 + 4] = 0x83;
            new_mbr[446 + 8..446 + 12].copy_from_slice(&100u32.to_le_bytes());
            new_mbr[446 + 12..446 + 16].copy_from_slice(&80u32.to_le_bytes());
            new_mbr[510] = 0x55;
            new_mbr[511] = 0xAA;
            let write_res = lo_b.write_sync(0, &new_mbr);
            let clear_res = LoopBlockDevice::clear_backing(&lo_b);
            let _ = tx_b.send((bind_res, write_res, clear_res));
        }));
        let (bind_res, write_res, clear_res) = rx_b
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("watchdog: intervening bind/write/clear cycle timed out");
        if let Some(join_fn) = t_b_join.0.take() {
            join_fn();
        }
        assert_eq!(bind_res, Ok(()));
        assert_eq!(write_res, Ok(512));
        assert_eq!(clear_res, Ok(()));
        assert!(!lo.is_bound());

        // Release Thread 1: it MUST detect the changed `binding_gen`, return
        // `Err(FsError::Again)`, and NEVER publish stale `loop8p1` (LBA 64)!
        drop(_release_guard);
        assert_eq!(
            rx_a.recv_timeout(std::time::Duration::from_secs(5))
                .expect("Thread 1 bind timeout"),
            Err(FsError::Again)
        );
        if let Some(join_fn) = t_a_join.0.take() {
            join_fn();
        }
        lo_guard.set_skip_clear_on_panic(false);
        assert!(!lo.is_bound());
        assert!(
            block::get_device("loop8p1").is_none(),
            "stale partition must never be published after intervening bind/detach"
        );
        let _ = vfs.unregister_block_device("loop8");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partition_partial_byte_write_and_inflight_io_block_retirement_and_preserve_bytes() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let devfs = vfs.install_test_devfs();

        // Image: 200 sectors of 512B; MBR partition 1 at [64..164); sector 64 filled with 0x11.
        let mut img_bytes = alloc::vec![0u8; 200 * 512];
        img_bytes[446 + 4] = 0x83;
        img_bytes[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        img_bytes[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        img_bytes[510] = 0x55;
        img_bytes[511] = 0xAA;
        img_bytes[64 * 512..65 * 512].fill(0x11);

        let inode = Arc::new(GatedFirstOpInode {
            size: (200 * 512) as u64,
            data: Mutex::new(img_bytes),
            stall_on_read: false,
            stall_on_write: true,
            stall_before_write: true,
            short_first_write: false,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });

        let _p1_cleanup = BlockRegCleanup("loop9p1");
        let _lo_cleanup = BlockRegCleanup("loop9");
        let lo_guard = LoopSlotGuard::install(9);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop9");
        vfs.register_block_device("loop9", lo_blk.clone())
            .expect("devfs loop9");

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_PARTSCAN;
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing_with_handle_in(
            &vfs,
            &lo,
            ino_dyn,
            None,
            true,
            false,
            Some(&info),
            Some(512),
        )
        .expect("bind loop9 with PARTSCAN");

        let p1 = block::get_device("loop9p1").expect("loop9p1 registered");
        let p1_inode = devfs
            .lookup(&devfs.root_inode(), "loop9p1")
            .expect("lookup /dev/loop9p1");

        // Part 1: 1-byte write through `/dev/loop9p1` stalls before writing;
        // concurrent full-sector `write_sync` through whole-loop `loop9` writes
        // 512 bytes of `0x22` to sector 64 AND concurrent `clear_backing` MUST
        // fail with `Busy` because in-flight partition I/O holds `inflight_io`!
        {
            let _release_guard = GoReleaseGuard(&inode.release);
            lo_guard.set_skip_clear_on_panic(true);

            let p1_ino_t = Arc::clone(&p1_inode);
            let (tx_p, rx_p) = std::sync::mpsc::channel();
            let t_p = std::thread::spawn(move || {
                let _ = tx_p.send(p1_ino_t.write_at(10, &[0xFF]));
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode.entered.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "partition byte write did not enter"
                );
                std::thread::yield_now();
            }

            // Watchdog-bounded concurrent whole-loop sector write + `clear_backing` probe.
            let lo_w = Arc::clone(&lo);
            let (tx_w, rx_w) = std::sync::mpsc::channel();
            let t_w = std::thread::spawn(move || {
                let w_res = lo_w.write_sync(64, &[0x22u8; 512]);
                let clr_res = LoopBlockDevice::clear_backing(&lo_w);
                let _ = tx_w.send((w_res, clr_res));
            });
            let (w_res, clr_res) = rx_w
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: concurrent whole-loop write + clear probe timed out");
            t_w.join().expect("join whole-loop probe");
            assert_eq!(w_res, Ok(512));
            assert_eq!(
                clr_res,
                Err(FsError::Busy),
                "in-flight partition I/O must block concurrent retirement / clear_backing"
            );

            drop(_release_guard);
            assert_eq!(
                rx_p.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("partition byte write timeout"),
                Ok(1)
            );
            t_p.join().expect("join partition writer");
            lo_guard.set_skip_clear_on_panic(false);
        }

        // Verify byte 10 of sector 64 is `0xFF` and ALL other 511 bytes remain
        // `0x22` (NEVER reverted to stale `0x11` by a partition-side RMW!).
        {
            let data = inode.data.lock();
            let s64 = &data[64 * 512..65 * 512];
            assert_eq!(
                s64[10], 0xFF,
                "partition 1-byte write landed at sector 64 + 10"
            );
            assert!(
                s64[0..10].iter().all(|&b| b == 0x22) && s64[11..512].iter().all(|&b| b == 0x22),
                "whole-loop sector write must NEVER be overwritten by stale partition RMW"
            );
        }

        // Part 2: Direct Rust `p1.write_sync(0, ...)` (with ZERO open descriptors)
        // also blocks concurrent `clear_backing` via `inflight_io` so retirement
        // cannot rebind the loop beneath an admitted partition write!
        inode.stalled_once.store(false, Ordering::Release);
        inode.entered.store(false, Ordering::Release);
        inode.release.store(false, Ordering::Release);
        {
            let _release_guard = GoReleaseGuard(&inode.release);
            lo_guard.set_skip_clear_on_panic(true);

            let p1_t = Arc::clone(&p1);
            let (tx_d, rx_d) = std::sync::mpsc::channel();
            let t_d = std::thread::spawn(move || {
                let _ = tx_d.send(p1_t.write_sync(0, &[0x44u8; 512]));
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode.entered.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "direct partition write_sync did not enter"
                );
                std::thread::yield_now();
            }

            let lo_c = Arc::clone(&lo);
            let (tx_c, rx_c) = std::sync::mpsc::channel();
            let t_c = std::thread::spawn(move || {
                let _ = tx_c.send(LoopBlockDevice::clear_backing(&lo_c));
            });
            assert_eq!(
                rx_c.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("watchdog: clear_backing timed out"),
                Err(FsError::Busy),
                "direct Rust partition write_sync must block clear_backing until completion"
            );
            t_c.join().expect("join clear probe");

            drop(_release_guard);
            assert_eq!(
                rx_d.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("direct partition write_sync timeout"),
                Ok(512)
            );
            t_d.join().expect("join direct writer");
            lo_guard.set_skip_clear_on_panic(false);
        }

        LoopBlockDevice::clear_backing(&lo).expect("clear loop9 after in-flight I/O drains");
        assert!(p1.as_partition_device().unwrap().is_retired());
        let _ = vfs.unregister_block_device("loop9");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_rebuilds_authoritative_partition_snapshot_after_concurrent_rollback() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = Arc::new(crate::manager::Vfs::new());
        let _devfs = vfs.install_test_devfs();

        // Image: 200 sectors of 512B; MBR partition 1 at [64..164).
        let mut img_bytes = alloc::vec![0u8; 200 * 512];
        img_bytes[446 + 4] = 0x83;
        img_bytes[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        img_bytes[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        img_bytes[510] = 0x55;
        img_bytes[511] = 0xAA;

        let inode = Arc::new(GatedFirstOpInode {
            size: (200 * 512) as u64,
            data: Mutex::new(img_bytes),
            stall_on_read: true,
            stall_on_write: false,
            stall_before_write: false,
            short_first_write: false,
            // Pre-arm `stalled_once = true` so initial bind completes without stalling.
            stalled_once: AtomicBool::new(true),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });

        let _p1_cleanup = BlockRegCleanup("loop10p1");
        let _lo_cleanup = BlockRegCleanup("loop10");
        let lo_guard = LoopSlotGuard::install(10);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop10");
        vfs.register_block_device("loop10", lo_blk.clone())
            .expect("devfs loop10");

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_PARTSCAN;
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing_with_handle_in(
            &vfs,
            &lo,
            ino_dyn,
            None,
            true,
            false,
            Some(&info),
            Some(512),
        )
        .expect("bind loop10 with PARTSCAN");

        let p1 = block::get_device("loop10p1").expect("loop10p1 registered");
        let p1_part = p1.as_partition_device().expect("partition device");

        // Deterministically simulate the transient rollback window:
        // 1) Temporarily remove `loop10p1` from `BLOCK_REGISTRY` (matching the
        //    window during another transaction's `swap_into_registries` before
        //    a devfs failure rolls `BLOCK_REGISTRY` back).
        // 2) Start `set_status64_in` (takes unlocked early `part_devs` while
        //    `loop10p1` is absent, then stalls deterministically in `read_at`).
        // 3) Once `inode.entered` signals the unlocked snapshot is done,
        //    restore `loop10p1` into `BLOCK_REGISTRY` and claim an open holder.
        // 4) Release the scan: the authoritative rebuild under `_rescan` + `_ctl`
        //    MUST observe restored `loop10p1` and fail with `FsError::Busy`!
        block::unregister_device("loop10p1").expect("temporarily hide loop10p1");
        inode.stalled_once.store(false, Ordering::Release);
        inode.entered.store(false, Ordering::Release);
        inode.release.store(false, Ordering::Release);
        {
            let _release_guard = GoReleaseGuard(&inode.release);
            lo_guard.set_skip_clear_on_panic(true);

            let vfs_r = Arc::clone(&vfs);
            let lo_r = Arc::clone(&lo);
            let (tx_r, rx_r) = std::sync::mpsc::channel();
            let t_r = std::thread::spawn(move || {
                let mut next = LoopInfo64::default();
                next.lo_offset = 512;
                let _ = tx_r.send(LoopBlockDevice::set_status64_in(&vfs_r, &lo_r, &next));
            });

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode.entered.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "set_status64 scan did not enter"
                );
                std::thread::yield_now();
            }

            block::register_device(Arc::clone(&p1)).expect("restore loop10p1 after rollback");
            let holder = PartHolderGuard::acquire(p1_part);
            drop(_release_guard);

            assert_eq!(
                rx_r.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("watchdog: set_status64 timed out"),
                Err(FsError::Busy),
                "rebuilt authoritative partition snapshot must detect restored held partition"
            );
            t_r.join().expect("join rescan thread");
            assert!(!p1_part.is_retired());
            assert_eq!(lo.get_status64().expect("status").lo_offset, 0);
            holder.release();
            lo_guard.set_skip_clear_on_panic(false);
        }

        LoopBlockDevice::clear_backing(&lo).expect("clear loop10");
        assert!(p1_part.is_retired());
        let _ = vfs.unregister_block_device("loop10");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_partition_inflight_io_completion_triggers_deferred_autoclear() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let _devfs = vfs.install_test_devfs();

        let mut img_bytes = alloc::vec![0u8; 200 * 512];
        img_bytes[446 + 4] = 0x83;
        img_bytes[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
        img_bytes[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
        img_bytes[510] = 0x55;
        img_bytes[511] = 0xAA;

        let inode = Arc::new(GatedFirstOpInode {
            size: (200 * 512) as u64,
            data: Mutex::new(img_bytes),
            stall_on_read: false,
            stall_on_write: true,
            stall_before_write: true,
            short_first_write: false,
            stalled_once: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });

        let _p1_cleanup = BlockRegCleanup("loop11p1");
        let _lo_cleanup = BlockRegCleanup("loop11");
        let lo_guard = LoopSlotGuard::install(11);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop11");
        vfs.register_block_device("loop11", lo_blk.clone())
            .expect("devfs loop11");

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_PARTSCAN | LO_FLAGS_AUTOCLEAR;
        let ino_dyn: Arc<dyn crate::traits::Inode> = inode.clone();
        LoopBlockDevice::set_backing_with_handle_in(
            &vfs,
            &lo,
            ino_dyn,
            None,
            true,
            false,
            Some(&info),
            Some(512),
        )
        .expect("bind loop11 with PARTSCAN | AUTOCLEAR");
        let p1 = block::get_device("loop11p1").expect("loop11p1 registered");
        let p1_part = p1.as_partition_device().expect("partition device");

        AUTOCLEAR_WORK_QUEUED.store(false, Ordering::SeqCst);
        AUTOCLEAR_RETRY_NEEDED.store(false, Ordering::SeqCst);

        let open_guard = LoopBlockDevice::acquire_open_guard(&lo).expect("open loop11");
        {
            let p1_t = Arc::clone(&p1);
            let (tx_w, rx_w) = std::sync::mpsc::channel();
            let t_w_handle = std::thread::spawn(move || {
                let _ = tx_w.send(p1_t.write_sync(0, &[0x5Au8; 512]));
            });
            // Declare `t_w_join` BEFORE `_release_guard` so on panic
            // `_release_guard` unblocks `t_w`, `t_w_join` joins it cleanly,
            // and only then do outer fixture guards clean up.
            let mut t_w_join = Defer(Some(move || {
                let _ = t_w_handle.join();
            }));
            let _release_guard = GoReleaseGuard(&inode.release);
            lo_guard.set_skip_clear_on_panic(true);

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !inode.entered.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "partition write_sync did not enter"
                );
                std::thread::yield_now();
            }

            // Close the final whole-loop descriptor while direct partition I/O
            // is in flight: autoclear MUST defer because `inflight_io > 0`!
            drop(open_guard);
            assert!(
                lo.is_bound(),
                "autoclear must defer while direct partition I/O is in flight"
            );

            // Release the partition write: `PartitionIoGuard::drop` MUST arm
            // deferred autoclear (`AUTOCLEAR_RETRY_NEEDED`) without inline
            // teardown, and `dispatch_deferred_autoclears()` MUST detach
            // `loop11` with ZERO manual `retry_pending_autoclears()` calls!
            drop(_release_guard);
            assert_eq!(
                rx_w.recv_timeout(std::time::Duration::from_secs(5))
                    .expect("partition write_sync timeout"),
                Ok(512)
            );
            if let Some(join_fn) = t_w_join.0.take() {
                join_fn();
            }
            lo_guard.set_skip_clear_on_panic(false);
        }

        assert!(
            AUTOCLEAR_RETRY_NEEDED.load(Ordering::Acquire),
            "last in-flight partition I/O completion must arm deferred autoclear"
        );
        dispatch_deferred_autoclears();
        assert!(
            !lo.is_bound(),
            "deferred process-context dispatch must detach loop11 after in-flight partition I/O drains"
        );
        assert!(p1_part.is_retired());
        let _ = vfs.unregister_block_device("loop11");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn direct_dm_over_loop_partition_blocks_parent_set_read_only_until_drop() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let _devfs = vfs.install_test_devfs();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, "loop-dm-part-ro.img", FileMode::regular(0o600), &ctx)
                .expect("create img");
            assert_eq!(f.truncate(200 * 512), Ok(()));
            let mut mbr = [0u8; 512];
            mbr[446 + 4] = 0x83;
            mbr[446 + 8..446 + 12].copy_from_slice(&64u32.to_le_bytes());
            mbr[446 + 12..446 + 16].copy_from_slice(&100u32.to_le_bytes());
            mbr[510] = 0x55;
            mbr[511] = 0xAA;
            assert_eq!(f.write_at(0, &mbr), Ok(mbr.len()));
            f
        };

        let _p1_cleanup = BlockRegCleanup("loop12p1");
        let _lo_cleanup = BlockRegCleanup("loop12");
        let lo_guard = LoopSlotGuard::install(12);
        let lo = Arc::clone(&lo_guard.dev);
        let lo_blk: Arc<dyn BlockDevice> = lo.clone();
        block::register_device(lo_blk.clone()).expect("register loop12");
        vfs.register_block_device("loop12", lo_blk.clone())
            .expect("devfs loop12");

        let mut info = LoopInfo64::default();
        info.lo_flags = LO_FLAGS_PARTSCAN;
        LoopBlockDevice::set_backing_with_handle_in(
            &vfs,
            &lo,
            img,
            None,
            true,
            false,
            Some(&info),
            Some(512),
        )
        .expect("bind loop12");
        let p1 = block::get_device("loop12p1").expect("loop12p1 registered");

        // Direct unregistered `DmDevice::try_new` over `loop12p1` MUST acquire
        // a parent loop backing lease and block `set_read_only(&lo, true)`!
        let dm = block::dm::DmDevice::try_new(
            "dm-direct-part-ro-test",
            512,
            false,
            alloc::vec![block::dm::DmTableEntry {
                logical_start: 0,
                sector_count: 64,
                kind: block::dm::DmTargetKind::Linear {
                    target: p1.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create direct unregistered dm over loop12p1");

        assert_eq!(
            LoopBlockDevice::set_read_only(&lo, true),
            Err(FsError::Busy),
            "unregistered DM over loop partition must block parent set_read_only"
        );
        drop(dm);
        assert_eq!(
            LoopBlockDevice::set_read_only(&lo, true),
            Ok(()),
            "parent set_read_only must succeed once direct DM over partition drops"
        );

        LoopBlockDevice::clear_backing(&lo).expect("clear loop12");
        let _ = vfs.unregister_block_device("loop12");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_backing_pins_ramfs_inode_against_swap_and_releases_on_detach() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(&root, "loop-swap-pin.img", FileMode::regular(0o600), &ctx)
                .expect("create img");
            assert_eq!(f.truncate(16 * 512), Ok(()));
            f
        };
        let ram_inode = img
            .as_any()
            .downcast_ref::<crate::ramfs::RamFsInode>()
            .expect("RamFsInode");
        assert_eq!(ram_inode.loop_backing_pin_count(), 0);

        let lo_guard = LoopSlotGuard::install(13);
        let lo = Arc::clone(&lo_guard.dev);
        LoopBlockDevice::set_backing(&lo, img.clone(), false, None, Some(512))
            .expect("bind loop13");
        assert_eq!(ram_inode.loop_backing_pin_count(), 1);

        // Failing re-bind on an already-bound loop must cleanly roll back its
        // temporary pin rather than leaking `loop_backing_pins`.
        assert_eq!(
            LoopBlockDevice::set_backing(&lo, img.clone(), false, None, Some(512)),
            Err(FsError::Busy)
        );
        assert_eq!(ram_inode.loop_backing_pin_count(), 1);

        LoopBlockDevice::clear_backing(&lo).expect("clear loop13");
        assert_eq!(ram_inode.loop_backing_pin_count(), 0);
    }

    struct StallingPinnedRamInode {
        inner: Arc<dyn crate::traits::Inode>,
        entered: AtomicBool,
        release: AtomicBool,
    }

    impl crate::traits::Inode for StallingPinnedRamInode {
        fn ino(&self) -> u64 {
            self.inner.ino()
        }
        fn fs_id(&self) -> u64 {
            self.inner.fs_id()
        }
        fn stat(&self) -> Result<crate::types::Stat, FsError> {
            self.inner.stat()
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
            extern crate std;
            self.entered.store(true, Ordering::Release);
            while !self.release.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            self.inner.read_at(offset, buf)
        }
        fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
            self.inner.write_at(offset, data)
        }
        fn open(
            self: Arc<Self>,
            flags: crate::OpenFlags,
            prepared: crate::traits::PreparedFileHandle,
        ) -> Result<kernel_core::FileDescriptor, FsError> {
            self.inner.clone().open(flags, prepared)
        }
        fn pin_resident_for_loop(&self) -> Result<bool, FsError> {
            self.inner.pin_resident_for_loop()
        }
        fn unpin_resident_for_loop(&self) {
            self.inner.unpin_resident_for_loop();
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn loop_swap_pin_survives_concurrent_detach_until_inflight_io_completes() {
        extern crate std;
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let ram = RamFs::try_new().expect("ramfs");
        let root = ram.root_inode();
        let img = {
            let guard = topology::write();
            let ctx = guard.setup(0, 0);
            let f = ram
                .create(
                    &root,
                    "loop-swap-detach-race.img",
                    FileMode::regular(0o600),
                    &ctx,
                )
                .expect("create img");
            assert_eq!(f.truncate(16 * 512), Ok(()));
            assert_eq!(f.write_at(0, &[0xABu8; 512]), Ok(512));
            f
        };
        let ram_inode = img
            .as_any()
            .downcast_ref::<crate::ramfs::RamFsInode>()
            .expect("RamFsInode");
        let wrapper = Arc::new(StallingPinnedRamInode {
            inner: img.clone(),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });

        let lo_guard = LoopSlotGuard::install(14);
        let lo = Arc::clone(&lo_guard.dev);
        LoopBlockDevice::set_backing(&lo, wrapper.clone(), false, None, Some(512))
            .expect("bind loop14");
        assert_eq!(ram_inode.loop_backing_pin_count(), 1);

        let lo_t = Arc::clone(&lo);
        let (tx_r, rx_r) = std::sync::mpsc::channel();
        let t_r_handle = std::thread::spawn(move || {
            let mut buf = [0u8; 512];
            let res = lo_t.read_sync(0, &mut buf).map(|n| (n, buf[0]));
            let _ = tx_r.send(res);
        });
        let mut t_r_join = Defer(Some(move || {
            let _ = t_r_handle.join();
        }));
        let _release_guard = GoReleaseGuard(&wrapper.release);
        lo_guard.set_skip_clear_on_panic(true);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !wrapper.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "stalled whole-loop read_sync did not enter"
            );
            std::thread::yield_now();
        }

        // Detach the whole loop while `read_sync` holds `LoopIoSnapshot`:
        // `clear_backing` succeeds, yet `LoopIoSnapshot`'s `Arc<LoopSwapPin>`
        // MUST keep `loop_backing_pin_count() == 1` until `read_sync` finishes!
        LoopBlockDevice::clear_backing(&lo).expect("detach loop14 during inflight I/O");
        assert!(!lo.is_bound());
        assert_eq!(
            ram_inode.loop_backing_pin_count(),
            1,
            "inflight whole-loop snapshot must retain tmpfs swap pin across concurrent detach"
        );

        drop(_release_guard);
        assert_eq!(
            rx_r.recv_timeout(std::time::Duration::from_secs(5))
                .expect("read_sync completion timeout"),
            Ok((512, 0xAB))
        );
        if let Some(join_fn) = t_r_join.0.take() {
            join_fn();
        }
        lo_guard.set_skip_clear_on_panic(false);
        assert_eq!(
            ram_inode.loop_backing_pin_count(),
            0,
            "tmpfs swap pin must release once the final inflight snapshot drops"
        );
    }
}
