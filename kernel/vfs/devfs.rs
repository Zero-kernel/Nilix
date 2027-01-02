//! Device filesystem (devfs)
//!
//! Provides /dev virtual filesystem with device files:
//! - /dev/null - Discards all writes, returns EOF on read
//! - /dev/zero - Returns infinite zeros on read, discards writes
//! - /dev/console - Kernel console (serial output)
//! - /dev/tty - Controlling terminal of the current process
//! - /dev/urandom, /dev/random - Cryptographic random byte stream
//! - /dev/vdX - Block devices (virtio-blk, etc.)

use crate::traits::{FileSystem, Inode, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FsError, OpenFlags, Stat, TimeSpec};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use block::BlockDevice;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use drivers::drm_virtio_gpu::DrmPrimeBuffer;
use kernel_core::FileDescriptor;
use mm::fallible_map::FallibleOrderedMap;
use mm::{arc_charge_bytes, try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

/// Pre-allocated `devfs` block-device node prepared prior to committing an
/// atomic partition replacement with zero heap allocations.
pub(crate) struct PreparedBlockDevEntry {
    key: String,
    inode: Arc<dyn Inode>,
}

/// Device filesystem
pub struct DevFs {
    fs_id: u64,
    root: Arc<DevDirInode>,
}

impl DevFs {
    /// Create a new device filesystem with standard devices
    pub fn new() -> Arc<Self> {
        // overflow-safe ID allocation (standardized per R105-5 pattern)
        let fs_id = crate::identity::allocate_fs_id().expect("devfs: filesystem IDs exhausted");

        // Directory entries use the allocation-fallible FallibleOrderedMap
        // (like ramfs) so a runtime insert (register_block_device) returns NoSpace instead of
        // aborting the kernel via handle_alloc_error. DevFs::new() registers a FIXED 3-device
        // boot set in an infallible constructor, so an OOM here is boot-fatal by policy (the
        // `.expect` mirrors the NEXT_FS_ID `.expect` above) — NOT closure of the OOM-abort class.
        let mut devices: FallibleOrderedMap<String, Arc<dyn Inode>> = FallibleOrderedMap::new();
        // Reserve all runtime block-node slots before any device can
        // reach DRIVER_OK. Later publication uses insert_unique_reserved and is
        // therefore allocator-independent.
        devices
            .try_reserve_exact(34 + block::MAX_BLOCK_DEVICES)
            .expect("devfs: boot block-node slot reservation OOM");

        let null_inode = Arc::new(NullDevInode::new(fs_id));
        devices
            .try_insert("null".into(), null_inode)
            .expect("devfs: boot device registration OOM");

        let zero_inode = Arc::new(ZeroDevInode::new(fs_id));
        devices
            .try_insert("zero".into(), zero_inode)
            .expect("devfs: boot device registration OOM");

        let full_inode = Arc::new(FullDevInode::new(fs_id));
        devices
            .try_insert("full".into(), full_inode)
            .expect("devfs: boot device registration OOM");

        let console_inode = Arc::new(ConsoleDevInode::new(fs_id));
        devices
            .try_insert("console".into(), console_inode)
            .expect("devfs: boot device registration OOM");

        let tty_inode = Arc::new(TtyDevInode::new(fs_id));
        devices
            .try_insert("tty".into(), tty_inode)
            .expect("devfs: boot device registration OOM");

        let tty0_inode = Arc::new(Tty0DevInode::new(fs_id));
        devices
            .try_insert("tty0".into(), tty0_inode)
            .expect("devfs: boot /dev/tty0 registration OOM");

        let tty1_inode = Arc::new(Tty0DevInode::new_vt1(fs_id));
        devices
            .try_insert("tty1".into(), tty1_inode)
            .expect("devfs: boot /dev/tty1 registration OOM");

        let urandom_inode = Arc::new(UrandomDevInode::new_urandom(fs_id));
        devices
            .try_insert("urandom".into(), urandom_inode)
            .expect("devfs: boot device registration OOM");

        let random_inode = Arc::new(UrandomDevInode::new_random(fs_id));
        devices
            .try_insert("random".into(), random_inode)
            .expect("devfs: boot device registration OOM");

        let ptmx_inode = Arc::new(PtmxDevInode::new(fs_id));
        devices
            .try_insert("ptmx".into(), ptmx_inode)
            .expect("devfs: boot device registration OOM");

        let pts_dir_inode = Arc::new(DevMountDirInode::new(fs_id, 9));
        devices
            .try_insert("pts".into(), pts_dir_inode)
            .expect("devfs: boot device registration OOM");

        let shm_dir_inode = Arc::new(DevMountDirInode::new(fs_id, 30));
        devices
            .try_insert("shm".into(), shm_dir_inode)
            .expect("devfs: boot /dev/shm registration OOM");

        let mut net_entries: FallibleOrderedMap<String, Arc<dyn Inode>> = FallibleOrderedMap::new();
        net_entries
            .try_reserve_exact(1)
            .expect("devfs: boot /dev/net slot reservation OOM");
        let tun_inode = Arc::new(TunDevInode::new(fs_id));
        net_entries
            .try_insert("tun".into(), tun_inode)
            .expect("devfs: boot /dev/net/tun registration OOM");
        let net_dir_inode = Arc::new(DevDirInode {
            fs_id,
            ino: 10,
            entries: RwLock::new(net_entries),
        });
        devices
            .try_insert("net".into(), net_dir_inode)
            .expect("devfs: boot /dev/net registration OOM");

        let loop_ctl_inode = Arc::new(LoopControlDevInode::new(fs_id));
        devices
            .try_insert("loop-control".into(), loop_ctl_inode)
            .expect("devfs: boot /dev/loop-control registration OOM");

        let fuse_inode = Arc::new(FuseDevInode::new(fs_id));
        devices
            .try_insert("fuse".into(), fuse_inode)
            .expect("devfs: boot /dev/fuse registration OOM");

        let mut input_entries: FallibleOrderedMap<String, Arc<dyn Inode>> =
            FallibleOrderedMap::new();
        input_entries
            .try_reserve_exact(3)
            .expect("devfs: boot /dev/input slot reservation OOM");
        let evdev_inode = Arc::new(EvdevDevInode::new(fs_id));
        input_entries
            .try_insert("event0".into(), evdev_inode)
            .expect("devfs: boot /dev/input/event0 registration OOM");
        let mouse_evdev_inode = Arc::new(MouseEvdevDevInode::new(fs_id));
        input_entries
            .try_insert("event1".into(), mouse_evdev_inode)
            .expect("devfs: boot /dev/input/event1 registration OOM");
        let mice_inode = Arc::new(InputMiceDevInode::new(fs_id));
        input_entries
            .try_insert("mice".into(), mice_inode)
            .expect("devfs: boot /dev/input/mice registration OOM");
        let input_dir_inode = Arc::new(DevDirInode {
            fs_id,
            ino: 14,
            entries: RwLock::new(input_entries),
        });
        devices
            .try_insert("input".into(), input_dir_inode)
            .expect("devfs: boot /dev/input registration OOM");

        // `/dev/fb0` (29:0) UEFI GOP linear framebuffer device
        devices
            .try_insert("fb0".into(), Arc::new(FbDevInode::new(fs_id)))
            .expect("devfs: boot /dev/fb0 registration OOM");

        // `/dev/dri/card0` (226:0) & `/dev/dri/renderD128` (226:128) DRM/KMS & Render nodes
        let mut dri_entries: FallibleOrderedMap<String, Arc<dyn Inode>> = FallibleOrderedMap::new();
        dri_entries
            .try_reserve_exact(2)
            .expect("devfs: boot /dev/dri slot reservation OOM");
        dri_entries
            .try_insert("card0".into(), Arc::new(DrmCardInode::new(fs_id)))
            .expect("devfs: boot /dev/dri/card0 registration OOM");
        dri_entries
            .try_insert("renderD128".into(), Arc::new(DrmRenderInode::new(fs_id)))
            .expect("devfs: boot /dev/dri/renderD128 registration OOM");
        devices
            .try_insert(
                "dri".into(),
                Arc::new(DevDirInode {
                    fs_id,
                    ino: 17,
                    entries: RwLock::new(dri_entries),
                }),
            )
            .expect("devfs: boot /dev/dri registration OOM");

        // `/dev/dsp` (14:3) OSS PCM playback device
        devices
            .try_insert("dsp".into(), Arc::new(AudioDspDevInode::new(fs_id)))
            .expect("devfs: boot /dev/dsp registration OOM");

        // `/dev/snd/{controlC0,pcmC0D0p}` (116:0, 116:16) ALSA sound devices
        let mut snd_entries: FallibleOrderedMap<String, Arc<dyn Inode>> = FallibleOrderedMap::new();
        snd_entries
            .try_reserve_exact(2)
            .expect("devfs: boot /dev/snd slot reservation OOM");
        snd_entries
            .try_insert(
                "controlC0".into(),
                Arc::new(AlsaControlDevInode::new(fs_id)),
            )
            .expect("devfs: boot /dev/snd/controlC0 registration OOM");
        snd_entries
            .try_insert("pcmC0D0p".into(), Arc::new(AlsaPcmDevInode::new(fs_id)))
            .expect("devfs: boot /dev/snd/pcmC0D0p registration OOM");
        devices
            .try_insert(
                "snd".into(),
                Arc::new(DevDirInode {
                    fs_id,
                    ino: 21,
                    entries: RwLock::new(snd_entries),
                }),
            )
            .expect("devfs: boot /dev/snd registration OOM");

        // `/dev/vsock` (10:241) VirtIO-vsock local CID query device
        devices
            .try_insert("vsock".into(), Arc::new(VsockDevInode::new(fs_id)))
            .expect("devfs: boot /dev/vsock registration OOM");

        // `/dev/mapper/control` (10:236) Linux Device-Mapper control device
        let mut mapper_entries: FallibleOrderedMap<String, Arc<dyn Inode>> =
            FallibleOrderedMap::new();
        mapper_entries
            .try_reserve_exact(1)
            .expect("devfs: boot /dev/mapper slot reservation OOM");
        mapper_entries
            .try_insert("control".into(), Arc::new(DmControlDevInode::new(fs_id)))
            .expect("devfs: boot /dev/mapper/control registration OOM");
        devices
            .try_insert(
                "mapper".into(),
                Arc::new(DevDirInode {
                    fs_id,
                    ino: 26,
                    entries: RwLock::new(mapper_entries),
                }),
            )
            .expect("devfs: boot /dev/mapper registration OOM");

        // `/dev/rtc0` (254:0) Hardware MC146818 CMOS RTC
        devices
            .try_insert("rtc0".into(), Arc::new(RtcDevInode::new(fs_id)))
            .expect("devfs: boot /dev/rtc0 registration OOM");

        // `/dev/watchdog` (10:130) Hardware Watchdog Timer
        devices
            .try_insert("watchdog".into(), Arc::new(WatchdogDevInode::new(fs_id)))
            .expect("devfs: boot /dev/watchdog registration OOM");

        // `/dev/fd` per-process open file descriptor directory
        devices
            .try_insert("fd".into(), Arc::new(DevFdDirInode::new(fs_id)))
            .expect("devfs: boot /dev/fd registration OOM");

        let root = Arc::new(DevDirInode {
            fs_id,
            ino: 1,
            entries: RwLock::new(devices),
        });

        Arc::new(Self { fs_id, root })
    }

    /// Pre-allocate a `devfs` block-device entry so atomic replacements never
    /// need to allocate during commit or rollback.
    pub(crate) fn prepare_block_device_entry(
        &self,
        name: &str,
        device: Arc<dyn BlockDevice>,
    ) -> Result<PreparedBlockDevEntry, FsError> {
        static NEXT_BLOCK_INO: AtomicU64 = AtomicU64::new(100);
        let ino = NEXT_BLOCK_INO
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map_err(|_| FsError::NoMem)?;

        let estimated_heap_bytes = arc_charge_bytes::<BlockDevInode>()
            .and_then(|arc_bytes| {
                vec_charge_bytes::<u8>(name.len()).and_then(|key_bytes| {
                    arc_bytes
                        .checked_add(key_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .map_err(|_| FsError::NoMem)?;
        let mut reservation = try_reserve_heap(HeapClass::Device, estimated_heap_bytes)
            .map_err(|_| FsError::NoMem)?;

        let mut key = String::new();
        key.try_reserve(name.len()).map_err(|_| FsError::NoMem)?;
        key.push_str(name);
        let actual_heap_bytes = arc_charge_bytes::<BlockDevInode>()
            .and_then(|arc_bytes| {
                vec_charge_bytes::<u8>(key.capacity()).and_then(|key_bytes| {
                    arc_bytes
                        .checked_add(key_bytes)
                        .ok_or(mm::HeapAdmissionError::ArithmeticOverflow)
                })
            })
            .map_err(|_| FsError::NoMem)?;
        reservation
            .resize(actual_heap_bytes)
            .map_err(|_| FsError::NoMem)?;
        let heap_charge = reservation.commit().map_err(|_| FsError::NoMem)?;

        let minor = block::get_device_minor(name).unwrap_or((ino - 100) as u32);
        let inode: Arc<dyn Inode> = Arc::try_new(BlockDevInode::new(
            self.fs_id,
            ino,
            minor,
            device,
            heap_charge,
        ))
        .map_err(|_| FsError::NoMem)?;
        Ok(PreparedBlockDevEntry { key, inode })
    }

    /// Atomically replace `remove_names` with pre-allocated `prepared` entries
    /// under a single `entries.write()` lock with zero heap allocations.
    pub(crate) fn commit_block_device_replacement(
        &self,
        remove_names: &[&str],
        prepared: Vec<PreparedBlockDevEntry>,
        mut removed_inodes: Vec<(Arc<dyn Inode>, Option<u64>)>,
    ) -> Result<(), FsError> {
        removed_inodes.clear();
        if removed_inodes.capacity() < remove_names.len() {
            return Err(FsError::NoMem);
        }
        {
            let mut entries = self.root.entries.write();
            // Verify capacity and absence of collisions against surviving entries
            // BEFORE mutating `entries`, so any failure leaves devfs completely intact.
            let mut removed_existing = 0usize;
            for &rname in remove_names {
                if entries.contains_key(rname) {
                    removed_existing += 1;
                }
            }
            let final_len = entries
                .len()
                .saturating_sub(removed_existing)
                .checked_add(prepared.len())
                .ok_or(FsError::NoMem)?;
            if final_len > entries.capacity() {
                return Err(FsError::NoMem);
            }
            for (i, entry) in prepared.iter().enumerate() {
                let key = entry.key.as_str();
                if entries.contains_key(key) && !remove_names.contains(&key) {
                    return Err(FsError::Exists);
                }
                if prepared[..i].iter().any(|prev| prev.key.as_str() == key) {
                    return Err(FsError::Exists);
                }
            }
            for &rname in remove_names {
                if let Some(removed) = entries.remove(rname) {
                    let evict_ino = removed
                        .as_any()
                        .downcast_ref::<BlockDevInode>()
                        .map(|bdev| {
                            bdev.unlinked.store(true, Ordering::Release);
                            bdev.ino
                        });
                    // lint-fallible: PREALLOCATED(capacity >= remove_names.len() checked above)
                    removed_inodes.push((removed, evict_ino));
                }
            }
            for entry in prepared {
                let _ = entries.insert_unique_reserved(entry.key, entry.inode);
            }
        }
        for (removed, evict_ino) in removed_inodes {
            drop(removed);
            if let Some(ino) = evict_ino {
                crate::manager::evict_exported_file_handle_unlinked(self.fs_id, ino);
            }
        }
        Ok(())
    }

    /// Register a block device in devfs.
    ///
    /// Creates a device node at /dev/{name} for the given block device.
    pub fn register_block_device(
        &self,
        name: &str,
        device: Arc<dyn BlockDevice>,
    ) -> Result<(), FsError> {
        let prepared = self.prepare_block_device_entry(name, device)?;
        let mut entries = self.root.entries.write();
        if entries.contains_key(prepared.key.as_str()) {
            return Err(FsError::Exists);
        }
        entries
            .insert_unique_reserved(prepared.key, prepared.inode)
            .map_err(|_| FsError::NoMem)?;

        Ok(())
    }

    /// Unregister a block device from devfs.
    pub fn unregister_block_device(&self, name: &str) -> Result<(), FsError> {
        let (removed, evict_ino) = {
            let mut entries = self.root.entries.write();
            let removed = entries.remove(name).ok_or(FsError::NotFound)?;
            let evict_ino = removed
                .as_any()
                .downcast_ref::<BlockDevInode>()
                .map(|bdev| {
                    bdev.unlinked.store(true, Ordering::Release);
                    bdev.ino
                });
            (removed, evict_ino)
        };
        drop(removed);
        if let Some(ino) = evict_ino {
            crate::manager::evict_exported_file_handle_unlinked(self.fs_id, ino);
        }
        Ok(())
    }
}

impl FileSystem for DevFs {
    /// Synthetic and volatile; success says nothing about persistent media.
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "devfs"
    }

    fn supports_file_handle_export(&self, inode: &Arc<dyn Inode>) -> bool {
        // Reject transient per-lookup `/dev/fd/<N>` wrappers and per-open
        // device-client inodes that have no persistent directory owner or
        // reconstruction token.
        let any = inode.as_any();
        any.downcast_ref::<DevFdEntryInode>().is_none()
            && any.downcast_ref::<DevFdPathInode>().is_none()
            && any.downcast_ref::<DevFdSpecialTargetInode>().is_none()
            && any.downcast_ref::<DrmClientInode>().is_none()
            && any.downcast_ref::<DmaBufInode>().is_none()
            && any.downcast_ref::<AudioDspClientInode>().is_none()
            && any.downcast_ref::<AlsaPcmClientInode>().is_none()
    }

    fn is_inode_unlinked(&self, inode: &Arc<dyn Inode>) -> bool {
        let unwrapped = unwrap_block_dev_inode(inode);
        let check = unwrapped.as_ref().unwrap_or(inode);
        check
            .as_any()
            .downcast_ref::<BlockDevInode>()
            .is_some_and(|b| b.unlinked.load(Ordering::Acquire))
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if let Some(fd_dir) = parent.as_any().downcast_ref::<DevFdDirInode>() {
            return fd_dir.lookup_fd(name);
        }
        let dir = parent
            .as_any()
            .downcast_ref::<DevDirInode>()
            .ok_or(FsError::NotDir)?;
        let entries = dir.entries.read();
        entries.get(name).cloned().ok_or(FsError::NotFound)
    }
}

/// Device directory inode (/dev)
struct DevDirInode {
    fs_id: u64,
    ino: u64,
    entries: RwLock<FallibleOrderedMap<String, Arc<dyn Inode>>>,
}

impl Inode for DevDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Directories can only be opened for read-only operations (getdents64)
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let entries = self.entries.read();
        let mut iter = entries.iter();

        // Skip to offset
        for _ in 0..offset {
            if iter.next().is_none() {
                return Ok(None);
            }
        }

        // Return next entry
        if let Some((name, inode)) = iter.next() {
            let stat = inode.stat()?;
            Ok(Some((
                offset + 1,
                DirEntry {
                    // Fallible name copy (was an infallible String::clone).
                    name: crate::types::try_dirent_name(name)?,
                    ino: inode.ino(),
                    file_type: stat.mode.file_type,
                },
            )))
        } else {
            Ok(None)
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/null implementation
// ============================================================================

/// /dev/null inode
struct NullDevInode {
    fs_id: u64,
    ino: u64,
}

impl NullDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 2 }
    }
}

impl Inode for NullDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(1, 3), // major 1, minor 3 = /dev/null
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        // /dev/null always returns EOF
        Ok(0)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // /dev/null discards all data
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/zero implementation
// ============================================================================

/// /dev/zero inode
struct ZeroDevInode {
    fs_id: u64,
    ino: u64,
}

impl ZeroDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 3 }
    }
}

impl Inode for ZeroDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(1, 5), // major 1, minor 5 = /dev/zero
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // /dev/zero returns infinite zeros
        buf.fill(0);
        Ok(buf.len())
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // /dev/zero discards all data
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/full implementation (major 1, minor 7)
// ============================================================================

/// /dev/full inode: reads infinite zeros, writes always fail with `ENOSPC`.
struct FullDevInode {
    fs_id: u64,
    ino: u64,
}

impl FullDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 32 }
    }
}

impl Inode for FullDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(1, 7), // major 1, minor 7 = /dev/full
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        buf.fill(0);
        Ok(buf.len())
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::NoSpace)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/console implementation
// ============================================================================

/// /dev/console inode
pub(crate) struct ConsoleDevInode {
    fs_id: u64,
    ino: u64,
}

impl ConsoleDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 4 }
    }
}

/// Shared console write helper for `/dev/console`, `/dev/tty`, and ramfs `(5,0)/(5,1)`
/// character device nodes. Uses the interruptible/nonblocking `ConsoleWrite` path
/// and reports exact accepted input bytes without over-reporting buffered data.
pub(crate) fn write_console_inode_bytes(data: &[u8], nonblock: bool) -> Result<usize, FsError> {
    if kernel_core::tty::has_tostop() {
        kernel_core::pty::check_console_write_job_control()
            .map_err(crate::devpts::syscall_to_fs_error)?;
    }
    let mut session = drivers::vga_buffer::ConsoleWrite::begin_opt_nonblock(
        kernel_core::current_pid().unwrap_or(0),
        nonblock,
    );
    session.write_latin1_or_utf8_bytes(data);
    session.finish_checked().map_err(|stop| match stop {
        drivers::vga_buffer::ConsoleStop::Interrupted => FsError::Interrupted,
        drivers::vga_buffer::ConsoleStop::WouldBlock => FsError::Again,
    })
}

impl Inode for ConsoleDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o620),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(5, 1), // major 5, minor 1 = /dev/console
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        kernel_core::pty::check_console_job_control(true)
            .map_err(crate::devpts::syscall_to_fs_error)?;
        if !kernel_core::process::console_input_allowed() {
            return Err(FsError::NotPermitted);
        }
        Ok(drivers::keyboard_read(buf))
    }

    fn read_at_with_commit(
        &self,
        _offset: u64,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        kernel_core::pty::check_console_job_control(true)
            .map_err(crate::devpts::syscall_to_fs_error)?;
        if !kernel_core::process::console_input_allowed() {
            return Err(FsError::NotPermitted);
        }
        drivers::keyboard::try_begin_read(None)
            .ok_or(FsError::Again)?
            .read_buf_with_commit(buf, commit)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        write_console_inode_bytes(data, false)
    }

    fn write_at_nonblock(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        write_console_inode_bytes(data, true)
    }

    #[inline]
    fn is_console_device(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/tty implementation
// ============================================================================

/// /dev/tty inode - refers to the controlling terminal of the calling process.
pub(crate) struct TtyDevInode {
    fs_id: u64,
    ino: u64,
}

impl TtyDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 5 }
    }
}

impl Inode for TtyDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(5, 0), // major 5, minor 0 = /dev/tty
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // POSIX/Linux: opening /dev/tty fails with ENXIO when the caller has
        // no controlling terminal (O_PATH is allowed for path-only inspection).
        if !flags.is_path() {
            let pid = kernel_core::current_pid().ok_or(FsError::NoDevice)?;
            let proc_arc = kernel_core::get_process(pid).ok_or(FsError::NoDevice)?;
            let (ctty_raw, caller_sid) = {
                let proc = proc_arc.lock();
                (proc.thread_group.ctty_raw(), proc.thread_group.sid())
            };
            if ctty_raw == kernel_core::process::ThreadGroup::CTTY_NONE {
                return Err(FsError::NoDevice);
            }
            if ctty_raw >= 2 {
                let prepared = prepared.try_reserve_extra()?;
                let endpoint = kernel_core::pty::open_slave_by_generation(ctty_raw, caller_sid)
                    .map_err(crate::devpts::syscall_to_fs_error)?;
                let inode: Arc<dyn Inode> = self;
                return prepared.finalize_pty(inode, flags, endpoint);
            }
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        kernel_core::pty::check_console_job_control(true)
            .map_err(crate::devpts::syscall_to_fs_error)?;
        if !kernel_core::process::console_input_allowed() {
            return Err(FsError::NotPermitted);
        }
        Ok(drivers::keyboard_read(buf))
    }

    fn read_at_with_commit(
        &self,
        _offset: u64,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), FsError>,
    ) -> Result<usize, FsError> {
        kernel_core::pty::check_console_job_control(true)
            .map_err(crate::devpts::syscall_to_fs_error)?;
        if !kernel_core::process::console_input_allowed() {
            return Err(FsError::NotPermitted);
        }
        drivers::keyboard::try_begin_read(None)
            .ok_or(FsError::Again)?
            .read_buf_with_commit(buf, commit)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        write_console_inode_bytes(data, false)
    }

    fn write_at_nonblock(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        write_console_inode_bytes(data, true)
    }

    #[inline]
    fn is_console_device(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/urandom and /dev/random implementation
// ============================================================================

/// /dev/urandom (1:9) and /dev/random (1:8) CSPRNG character device inode.
struct UrandomDevInode {
    fs_id: u64,
    ino: u64,
    minor: u32,
}

impl UrandomDevInode {
    fn new_urandom(fs_id: u64) -> Self {
        Self {
            fs_id,
            ino: 6,
            minor: 9,
        }
    }

    fn new_random(fs_id: u64) -> Self {
        Self {
            fs_id,
            ino: 7,
            minor: 8,
        }
    }
}

impl Inode for UrandomDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(1, self.minor), // major 1, minor 9 (urandom) or 8 (random)
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if buf.is_empty() {
            return Ok(0);
        }
        match security::rng::fill_random(buf) {
            Ok(()) => Ok(buf.len()),
            Err(security::rng::RngError::FipsBlocked) => Err(FsError::NotPermitted),
            Err(security::rng::RngError::NotInitialized) => {
                security::rng::init_global().map_err(|_| FsError::Again)?;
                security::rng::fill_random(buf).map_err(|_| FsError::Io)?;
                Ok(buf.len())
            }
            Err(_) => Err(FsError::Io),
        }
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // Linux accepts writes to /dev/urandom and /dev/random (entropy mixing no-op).
        Ok(data.len())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// /dev/ptmx and /dev/pts mountpoint implementation
// ============================================================================

/// `/dev/ptmx` (5:2) PTY master multiplexer character device inode.
pub(crate) struct PtmxDevInode {
    fs_id: u64,
    ino: u64,
}

impl PtmxDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 8 }
    }
}

impl Inode for PtmxDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(kernel_core::pty::PTMX_MAJOR, kernel_core::pty::PTMX_MINOR),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        mut prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let binding = prepared.take_devpts_binding();
        let (fs, parent_mount, parent_inode, ptmx_inode, ptmx_track, bind_mount) = match binding {
            crate::traits::DevPtsOpenBinding::Instance {
                fs,
                parent_mount,
                parent_inode,
                ptmx_inode,
                ptmx_track,
                bind_mount,
            } => (
                fs,
                parent_mount,
                parent_inode,
                ptmx_inode,
                ptmx_track,
                bind_mount,
            ),
            crate::traits::DevPtsOpenBinding::Error(err) => return Err(err),
            crate::traits::DevPtsOpenBinding::SingleFileParent { .. }
            | crate::traits::DevPtsOpenBinding::Unbound => return Err(FsError::NoSuchDevice),
        };
        let prepared = prepared.try_reserve_extra()?;
        let (uid, gid) =
            crate::context::ptmx_owner(kernel_core::current_pid().ok_or(FsError::PermDenied)?)?;
        let endpoint = fs.allocate_master_external(
            uid,
            gid,
            parent_mount,
            parent_inode,
            ptmx_inode,
            ptmx_track,
            bind_mount,
        )?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_pty(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/net/tun` (10:200) virtual TUN/TAP character device inode.
struct TunDevInode {
    fs_id: u64,
    ino: u64,
}

impl TunDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 11 }
    }
}

impl Inode for TunDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(
                kernel_core::tuntap::TUN_DEV_MAJOR,
                kernel_core::tuntap::TUN_DEV_MINOR,
            ),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = kernel_core::tuntap::open_tuntap_endpoint()
            .map_err(crate::devpts::syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_tuntap(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/loop-control` (10:237) loop device control character device inode.
struct LoopControlDevInode {
    fs_id: u64,
    ino: u64,
}

impl LoopControlDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 12 }
    }
}

impl Inode for LoopControlDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 6,
            rdev: make_dev(10, 237),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/fuse` (10:229) FUSE daemon transport character device inode.
struct FuseDevInode {
    fs_id: u64,
    ino: u64,
}

impl FuseDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 13 }
    }
}

impl Inode for FuseDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(
                kernel_core::fuse_channel::FUSE_DEV_MAJOR,
                kernel_core::fuse_channel::FUSE_DEV_MINOR,
            ),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = kernel_core::fuse_channel::FuseDevEndpoint::open_new()
            .map_err(crate::devpts::syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_fuse_dev(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// True if `inode` is the `/dev/loop-control` character device.
pub(crate) fn is_loop_control_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<LoopControlDevInode>()
}

/// True if `inode` is the `/dev/fuse` character device.
pub(crate) fn is_fuse_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<FuseDevInode>()
}

/// `/dev/fb0` (29:0) Linux linear framebuffer device backed by UEFI GOP.
struct FbDevInode {
    fs_id: u64,
    ino: u64,
}

impl FbDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 16 }
    }
}

impl Inode for FbDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_mmap_capable(&self) -> bool {
        true
    }
    fn mmap_mmio_phys_range(&self) -> Option<(u64, u64)> {
        drivers::framebuffer::fb_info_snapshot()
            .filter(|fb| fb.phys_base != 0 && fb.size != 0)
            .map(|fb| (fb.phys_base, fb.size as u64))
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let size = drivers::framebuffer::fb_info_snapshot()
            .map(|fb| fb.size as u64)
            .unwrap_or(800 * 600 * 4);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(29, 0),
            size,
            blksize: 4096,
            blocks: size.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let off = usize::try_from(offset).map_err(|_| FsError::Invalid)?;
        Ok(drivers::framebuffer::read_fb_bytes(off, buf))
    }
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let off = usize::try_from(offset).map_err(|_| FsError::Invalid)?;
        let written = drivers::framebuffer::write_fb_bytes(off, data);
        if written == 0 && !data.is_empty() && !drivers::framebuffer::is_initialized() {
            return Ok(data.len());
        }
        Ok(written)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_fb_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<FbDevInode>()
}

/// `/dev/tty0` (4:0) and `/dev/tty1` (4:1) Linux virtual terminal devices
/// (`KDGETMODE`/`KDSETMODE`/`KDGKBMODE`/`KDSKBMODE`/`VT_*`).
struct Tty0DevInode {
    fs_id: u64,
    ino: u64,
    minor: u32,
}

impl Tty0DevInode {
    fn new(fs_id: u64) -> Self {
        Self {
            fs_id,
            ino: 31,
            minor: 0,
        }
    }

    fn new_vt1(fs_id: u64) -> Self {
        Self {
            fs_id,
            ino: 33,
            minor: 1,
        }
    }
}

impl Inode for Tty0DevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o620),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(4, self.minor),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(0)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        Ok(data.len())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_tty0_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<Tty0DevInode>()
}

/// Disjoint page-cache inode ID reserved for `/dev/dri/card0` dumb-buffer mappings
/// (Ext2 uses `1..`, RamFS uses `(1 << 63) | 1..`, DRM uses `(1 << 62) | 1`).
const DRM_CARD_PAGE_CACHE_ID: u64 = (1u64 << 62) | 1;

static NEXT_DRM_OWNER_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_drm_owner_id() -> Result<u64, FsError> {
    NEXT_DRM_OWNER_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| FsError::NoSpace)
}

/// Copy bytes out of a resident `PageCacheEntry` frame using relaxed atomic
/// loads so concurrent Ring-3 `MAP_SHARED` writes cannot create a Rust data race.
fn drm_copy_from_page_frame(page: &mm::PageCacheEntry, page_off: usize, dst: &mut [u8]) {
    debug_assert!(page_off.saturating_add(dst.len()) <= mm::PAGE_SIZE);
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        use core::sync::atomic::{AtomicU64, AtomicU8};
        let base = (page.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET) as *const u8;
        let mut i = 0usize;
        let len = dst.len();
        while i < len && ((page_off + i) & 7) != 0 {
            // SAFETY: `page` pins a valid 4 KiB frame in the direct physical map.
            dst[i] =
                unsafe { (&*(base.add(page_off + i) as *const AtomicU8)).load(Ordering::Relaxed) };
            i += 1;
        }
        while i + 8 <= len {
            // SAFETY: `page_off + i` is 8-byte aligned and within the 4 KiB frame.
            let word =
                unsafe { (&*(base.add(page_off + i) as *const AtomicU64)).load(Ordering::Relaxed) };
            dst[i..i + 8].copy_from_slice(&word.to_ne_bytes());
            i += 8;
        }
        while i < len {
            // SAFETY: `page_off + i < mm::PAGE_SIZE`.
            dst[i] =
                unsafe { (&*(base.add(page_off + i) as *const AtomicU8)).load(Ordering::Relaxed) };
            i += 1;
        }
    }
    #[cfg(any(test, feature = "host_harness"))]
    {
        read_hosted_frame(page.pfn(), page_off, dst);
    }
}

/// Copy bytes into a resident `PageCacheEntry` frame using relaxed atomic
/// stores so concurrent Ring-3 `MAP_SHARED` accesses cannot create a Rust data race.
fn drm_copy_to_page_frame(
    page: &mm::PageCacheEntry,
    page_off: usize,
    src: &[u8],
) -> Result<(), FsError> {
    debug_assert!(page_off.saturating_add(src.len()) <= mm::PAGE_SIZE);
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        use core::sync::atomic::{AtomicU64, AtomicU8};
        let base = (page.physical_address() + mm::page_table::PHYSICAL_MEMORY_OFFSET) as *mut u8;
        let mut i = 0usize;
        let len = src.len();
        while i < len && ((page_off + i) & 7) != 0 {
            // SAFETY: `page` pins a valid 4 KiB frame in the direct physical map.
            unsafe {
                (&*(base.add(page_off + i) as *const AtomicU8)).store(src[i], Ordering::Relaxed);
            }
            i += 1;
        }
        while i + 8 <= len {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&src[i..i + 8]);
            // SAFETY: `page_off + i` is 8-byte aligned and within the 4 KiB frame.
            unsafe {
                (&*(base.add(page_off + i) as *const AtomicU64))
                    .store(u64::from_ne_bytes(bytes), Ordering::Relaxed);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: `page_off + i < mm::PAGE_SIZE`.
            unsafe {
                (&*(base.add(page_off + i) as *const AtomicU8)).store(src[i], Ordering::Relaxed);
            }
            i += 1;
        }
        Ok(())
    }
    #[cfg(any(test, feature = "host_harness"))]
    {
        write_hosted_frame(page.pfn(), page_off, src)
    }
}

#[cfg(any(test, feature = "host_harness"))]
static HOSTED_DRM_FRAMES: Mutex<alloc::vec::Vec<(u64, alloc::boxed::Box<[u8; mm::PAGE_SIZE]>)>> =
    Mutex::new(alloc::vec::Vec::new());

#[cfg(any(test, feature = "host_harness"))]
fn read_hosted_frame(pfn: u64, page_off: usize, dst: &mut [u8]) {
    let frames = HOSTED_DRM_FRAMES.lock();
    if let Ok(idx) = frames.binary_search_by_key(&pfn, |&(k, _)| k) {
        dst.copy_from_slice(&frames[idx].1[page_off..page_off + dst.len()]);
    } else {
        dst.fill(0);
    }
}

#[cfg(any(test, feature = "host_harness"))]
fn write_hosted_frame(pfn: u64, page_off: usize, src: &[u8]) -> Result<(), FsError> {
    let mut frames = HOSTED_DRM_FRAMES.lock();
    match frames.binary_search_by_key(&pfn, |&(k, _)| k) {
        Ok(idx) => {
            frames[idx].1[page_off..page_off + src.len()].copy_from_slice(src);
            Ok(())
        }
        Err(pos) => {
            let mut frame =
                alloc::boxed::Box::try_new([0u8; mm::PAGE_SIZE]).map_err(|_| FsError::NoMem)?;
            frames.try_reserve(1).map_err(|_| FsError::NoMem)?;
            frame[page_off..page_off + src.len()].copy_from_slice(src);
            frames.insert(pos, (pfn, frame));
            Ok(())
        }
    }
}

#[cfg(feature = "host_harness")]
pub(crate) fn zero_drm_hosted_page_frame(
    page: &mm::PageCacheEntry,
) -> Result<(), kernel_core::SyscallError> {
    const ZERO_PAGE: [u8; mm::PAGE_SIZE] = [0u8; mm::PAGE_SIZE];
    drm_copy_to_page_frame(page, 0, &ZERO_PAGE).map_err(kernel_core::SyscallError::from)
}

#[cfg(all(test, feature = "host_harness"))]
fn clear_hosted_frames() {
    HOSTED_DRM_FRAMES.lock().clear();
}

/// Read bytes from a pinned DRM PRIME buffer coherently with resident
/// `PAGE_CACHE` pages, preserving canonical `page.lock_io()` -> `pixels` lock
/// order and releasing every temporary `PageCacheEntry` before returning so
/// callers holding `CachedPrime` never orphan cache frames on last close.
fn read_drm_prime_coherent(prime: &DrmPrimeBuffer, rel_off: u64, dst: &mut [u8]) -> usize {
    let _backing_io = prime.lock_io();
    let size = prime.size();
    if rel_off >= size || dst.is_empty() {
        return 0;
    }
    let avail = (size - rel_off).min(dst.len() as u64) as usize;
    let base = prime.mmap_base_offset();
    let mut pos = 0usize;
    while pos < avail {
        let cur_rel = rel_off.saturating_add(pos as u64);
        let abs_off = base.saturating_add(cur_rel);
        let page_index = abs_off / mm::PAGE_SIZE as u64;
        let page_off = (abs_off % mm::PAGE_SIZE as u64) as usize;
        let chunk = (avail - pos).min(mm::PAGE_SIZE - page_off);
        if let Some(page) = mm::PAGE_CACHE.find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index) {
            {
                let _io = page.lock_io();
                if page.is_uptodate() {
                    drm_copy_from_page_frame(&page, page_off, &mut dst[pos..pos + chunk]);
                } else {
                    let _ = prime.read_at(cur_rel as usize, &mut dst[pos..pos + chunk]);
                }
            }
            drop(page);
        } else {
            let _ = prime.read_at(cur_rel as usize, &mut dst[pos..pos + chunk]);
        }
        pos += chunk;
    }
    avail
}

/// Write bytes into a pinned DRM PRIME buffer coherently with resident
/// `PAGE_CACHE` pages, serializing backing writes and page-cache updates under
/// `page.lock_io()` (strictly `page.lock_io()` -> `pixels`) and rechecking
/// page-cache residency under `pixels` before committing a cache-miss write.
fn write_drm_prime_coherent(
    prime: &DrmPrimeBuffer,
    rel_off: u64,
    data: &[u8],
) -> Result<usize, FsError> {
    // Check before copying even one byte into the shared page cache.
    if !prime.is_writable() {
        return Err(FsError::PermDenied);
    }
    let _backing_io = prime.lock_io();
    let size = prime.size();
    if rel_off >= size || data.is_empty() {
        return Ok(0);
    }
    let avail = (size - rel_off).min(data.len() as u64) as usize;
    let base = prime.mmap_base_offset();
    let mut pos = 0usize;
    while pos < avail {
        let cur_rel = rel_off.saturating_add(pos as u64);
        let abs_off = base.saturating_add(cur_rel);
        let page_index = abs_off / mm::PAGE_SIZE as u64;
        let page_off = (abs_off % mm::PAGE_SIZE as u64) as usize;
        let chunk = (avail - pos).min(mm::PAGE_SIZE - page_off);
        let slice = &data[pos..pos + chunk];
        loop {
            if let Some(page) = mm::PAGE_CACHE.find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index) {
                let copy_res = {
                    let _io = page.lock_io();
                    if page.is_uptodate() {
                        drm_copy_to_page_frame(&page, page_off, slice).map(|()| {
                            let _ = prime.write_at(cur_rel as usize, slice);
                        })
                    } else {
                        let _ = prime.write_at(cur_rel as usize, slice);
                        Ok(())
                    }
                };
                drop(page);
                if let Err(err) = copy_res {
                    return if pos > 0 { Ok(pos) } else { Err(err) };
                }
                break;
            }
            // Recheck cache residency under `pixels.lock()` before committing a
            // cache-miss write so a concurrent `read_page` cannot snapshot old
            // pixels and race past us to lose this write.
            if prime
                .write_at_if(cur_rel as usize, slice, || {
                    !mm::PAGE_CACHE.contains_page(DRM_CARD_PAGE_CACHE_ID, page_index)
                })
                .is_some()
            {
                break;
            }
            core::hint::spin_loop();
        }
        pos += chunk;
    }
    Ok(avail)
}

/// `/dev/dri/card0` (226:0) Linux DRM/KMS & VirtIO-GPU display device directory entry.
/// Opening this node creates a per-FD [`DrmClientInode`] with an isolated `owner_id`.
struct DrmCardInode {
    fs_id: u64,
    ino: u64,
}

impl DrmCardInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 18 }
    }
}

impl Inode for DrmCardInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_mmap_capable(&self) -> bool {
        true
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let aperture = drivers::drm_virtio_gpu::with_drm_device(|drm| drm.mmap_aperture_bytes());
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(226, 0),
            size: aperture,
            blksize: 4096,
            blocks: aperture.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let owner_id = alloc_drm_owner_id()?;
        let opener_tgid = kernel_core::process::current_tgid().unwrap_or(0) as u64;
        let claimed_master = if flags.is_writable() {
            drivers::drm_virtio_gpu::with_drm_device(|drm| drm.claim_master_if_none(owner_id))
        } else {
            false
        };
        let events = Arc::try_new(DrmEventRing::new()).map_err(|_| {
            drivers::drm_virtio_gpu::with_drm_device(|drm| drm.release_master(owner_id));
            FsError::NoMem
        })?;
        let client = Arc::try_new(DrmClientInode {
            fs_id: self.fs_id,
            ino: self.ino,
            owner_id,
            opener_tgid,
            is_render_node: false,
            was_master: core::sync::atomic::AtomicBool::new(claimed_master),
            universal_planes: core::sync::atomic::AtomicBool::new(false),
            atomic_cap: core::sync::atomic::AtomicBool::new(false),
            events,
        })
        .map_err(|_| {
            drivers::drm_virtio_gpu::with_drm_device(|drm| drm.release_master(owner_id));
            FsError::NoMem
        })?;
        let inode: Arc<dyn Inode> = client;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/dri/renderD128` (226:128) non-privileged DRM render node for Mesa GBM /
/// EGL / PRIME dma-buf clients. Never claims DRM master authority.
struct DrmRenderInode {
    fs_id: u64,
    ino: u64,
}

impl DrmRenderInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 36 }
    }
}

impl Inode for DrmRenderInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_mmap_capable(&self) -> bool {
        true
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let aperture = drivers::drm_virtio_gpu::with_drm_device(|drm| drm.mmap_aperture_bytes());
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(226, 128),
            size: aperture,
            blksize: 4096,
            blocks: aperture.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let owner_id = alloc_drm_owner_id()?;
        let opener_tgid = kernel_core::process::current_tgid().unwrap_or(0) as u64;
        let events = Arc::try_new(DrmEventRing::new()).map_err(|_| FsError::NoMem)?;
        let client = Arc::try_new(DrmClientInode {
            fs_id: self.fs_id,
            ino: self.ino,
            owner_id,
            opener_tgid,
            is_render_node: true,
            was_master: core::sync::atomic::AtomicBool::new(false),
            universal_planes: core::sync::atomic::AtomicBool::new(false),
            atomic_cap: core::sync::atomic::AtomicBool::new(false),
            events,
        })
        .map_err(|_| FsError::NoMem)?;
        let inode: Arc<dyn Inode> = client;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::PermDenied)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

static NEXT_DMABUF_INO: AtomicU64 = AtomicU64::new(0x1_0000_0001);

/// A PRIME reference that can outlive every GEM handle and framebuffer.
/// Arm this before fallible fd setup and for temporary scanout flushes too.
pub(crate) struct CachedPrime(Option<DrmPrimeBuffer>);

impl CachedPrime {
    pub(crate) fn new(prime: DrmPrimeBuffer) -> Self {
        Self(Some(prime))
    }

    pub(crate) fn clone_ref(&self) -> Self {
        Self(Some((**self).clone()))
    }
}

impl core::ops::Deref for CachedPrime {
    type Target = DrmPrimeBuffer;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("PRIME reference taken only on drop")
    }
}

impl Drop for CachedPrime {
    fn drop(&mut self) {
        if let Some((offset, size)) = self.0.take().and_then(DrmPrimeBuffer::release) {
            invalidate_drm_dumb_pages(offset, size);
        }
    }
}

/// Load a page from a pinned [`DrmPrimeBuffer`] into `DRM_CARD_PAGE_CACHE_ID`,
/// populating the page frame directly from the backing's pixel store without
/// re-acquiring `GLOBAL_DRM_DEVICE`.
fn load_drm_prime_page(
    prime: &DrmPrimeBuffer,
    rel_off: u64,
) -> Result<Arc<mm::PageCacheEntry>, FsError> {
    if rel_off >= prime.size() {
        return Err(FsError::Invalid);
    }
    // The device offset selects the grant. All grants and DMA-BUF fds
    // populate exactly the same page under the backing's canonical index.
    let abs_page_index = prime
        .mmap_base_offset()
        .checked_add(rel_off)
        .ok_or(FsError::Invalid)?
        / mm::PAGE_SIZE as u64;
    let page_cache_owner = kernel_core::process::current_cgroup_id().unwrap_or(0);
    let alloc_pfn = mm::page_cache::alloc_page_cache_pfn;
    let page = mm::page_cache::read_page(
        DRM_CARD_PAGE_CACHE_ID,
        abs_page_index,
        page_cache_owner,
        |cgroup_id, bytes| kernel_core::cgroup::try_charge_memory(cgroup_id, bytes).is_ok(),
        kernel_core::cgroup::uncharge_memory,
        alloc_pfn,
        |page_entry: &mm::PageCacheEntry| {
            let mut tmp = [0u8; mm::PAGE_SIZE];
            let _ = prime.read_at(rel_off as usize, &mut tmp);
            drm_copy_to_page_frame(page_entry, 0, &tmp).map_err(|_| ())
        },
    )
    .ok_or(FsError::NoMem)?;
    Ok(page)
}

/// Synchronize a single resident page-cache frame back to `prime` while holding
/// `page.lock_io()`, skipping non-uptodate pages so uninitialized frames never
/// overwrite valid backing pixels.
fn sync_drm_prime_page(prime: &DrmPrimeBuffer, rel_off: u64, page: &mm::PageCacheEntry) {
    // Writeback is allowed for stores by other holders of this backing,
    // but only from the very same canonical page, even through an RO alias.
    if rel_off >= prime.size()
        || page.inode_id != DRM_CARD_PAGE_CACHE_ID
        || page.index != (prime.mmap_base_offset() + rel_off) / mm::PAGE_SIZE as u64
    {
        return;
    }
    let _io = page.lock_io();
    if !page.is_uptodate() {
        return;
    }
    let mut tmp = [0u8; mm::PAGE_SIZE];
    drm_copy_from_page_frame(page, 0, &mut tmp);
    prime.sync_cache_page(rel_off as usize, &tmp);
}

/// Linux `dma-buf` anonymous file descriptor backing `DRM_IOCTL_PRIME_HANDLE_TO_FD`
/// and `DRM_IOCTL_PRIME_FD_TO_HANDLE`. Maps the exact same page-cache pages in
/// `DRM_CARD_PAGE_CACHE_ID` as `/dev/dri/card0` and `/dev/dri/renderD128` for
/// zero-copy `MAP_SHARED` + `SCM_RIGHTS` buffer sharing across processes.
pub(crate) struct DmaBufInode {
    fs_id: u64,
    ino: u64,
    prime: CachedPrime,
}

impl Inode for DmaBufInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_mmap_capable(&self) -> bool {
        true
    }
    fn try_mmap_shared_attach(&self, writable: bool) -> Result<(), FsError> {
        if writable && !self.prime.is_writable() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }
    fn try_mmap_shared_upgrade_writable(&self) -> Result<(), FsError> {
        self.try_mmap_shared_attach(true)
    }
    fn mmap_get_page(&self, rel_page_index: u64) -> Result<Arc<mm::PageCacheEntry>, FsError> {
        let rel_off = rel_page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        load_drm_prime_page(&self.prime, rel_off)
    }
    fn mmap_sync_page(
        &self,
        rel_page_index: u64,
        page: &mm::PageCacheEntry,
        _sync_to_disk: bool,
    ) -> Result<(), FsError> {
        let rel_off = rel_page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        sync_drm_prime_page(&self.prime, rel_off, page);
        Ok(())
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let size = self.prime.size();
        Ok(Stat {
            dev: DRM_CARD_PAGE_CACHE_ID,
            ino: self.ino,
            mode: FileMode::regular(if self.prime.is_writable() {
                0o600
            } else {
                0o400
            }),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: size.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !self.prime.is_writable() {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(read_drm_prime_coherent(&self.prime, offset, buf))
    }
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        write_drm_prime_coherent(&self.prime, offset, data)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn create_dmabuf_file_descriptor(
    vfs: &crate::manager::Vfs,
    prime: DrmPrimeBuffer,
    rdwr: bool,
) -> Result<FileDescriptor, FsError> {
    // Arm final-release cleanup before any failure, including access denial.
    let prime = CachedPrime::new(if rdwr { prime } else { prime.into_read_only() });
    if rdwr && !prime.is_writable() {
        return Err(FsError::PermDenied);
    }
    let devfs = vfs.devfs_arc().ok_or(FsError::NoDevice)?;
    let fs_id = devfs.fs_id();
    let ino = NEXT_DMABUF_INO
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| FsError::NoSpace)?;
    let dmabuf = Arc::try_new(DmaBufInode { fs_id, ino, prime }).map_err(|_| FsError::NoMem)?;
    let prepared = PreparedFileHandle::try_new()?.bind_filesystem(devfs);
    let raw_flags = if dmabuf.prime.is_writable() {
        OpenFlags::O_RDWR
    } else {
        OpenFlags::O_RDONLY
    };
    let inode: Arc<dyn Inode> = dmabuf;
    Ok(prepared.finalize(inode, OpenFlags(raw_flags), true))
}

pub(crate) fn is_dmabuf_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<DmaBufInode>()
}

pub(crate) fn is_drm_shared_backing(inode: &dyn Inode) -> bool {
    inode.as_any().is::<DrmClientInode>() || inode.as_any().is::<DmaBufInode>()
}

pub(crate) fn extract_dmabuf_prime(fh: &crate::traits::FileHandle) -> Option<CachedPrime> {
    let dmabuf = fh.inode().as_any().downcast_ref::<DmaBufInode>()?;
    // A reopened descriptor can be less privileged than its inode.
    let prime = (*dmabuf.prime).clone();
    Some(CachedPrime::new(if fh.flags().is_writable() {
        prime
    } else {
        prime.into_read_only()
    }))
}

/// Synchronize any resident uptodate `MAP_SHARED` page-cache pages for a PRIME
/// dma-buf back into its shared pixel backing store (`DMA_BUF_IOCTL_SYNC`).
pub(crate) fn flush_drm_prime_pages(prime: &DrmPrimeBuffer) {
    flush_drm_prime_range(prime, 0, prime.size());
}

/// Both DMA-BUF sync and scanout flush the backing's canonical cache pages,
/// even when the caller reached them through a read-only device offset.
fn flush_drm_prime_range(prime: &DrmPrimeBuffer, rel_off: u64, size: u64) {
    let size = size.min(prime.size().saturating_sub(rel_off));
    if size == 0 {
        return;
    }
    let base = prime.mmap_base_offset();
    let start = base + rel_off;
    let last_page = (start + size - 1) / mm::PAGE_SIZE as u64;
    let mut next = start / mm::PAGE_SIZE as u64;
    while let Some(page) = mm::PAGE_CACHE.next_inode_page(DRM_CARD_PAGE_CACHE_ID, next, last_page) {
        next = page.index + 1;
        let _io = page.lock_io();
        if page.is_uptodate() {
            let dirty_gen = page.dirty_generation();
            let rel = page.index * mm::PAGE_SIZE as u64 - base;
            let mut tmp = [0u8; mm::PAGE_SIZE];
            drm_copy_from_page_frame(&page, 0, &mut tmp);
            prime.sync_cache_page(rel as usize, &tmp);
            if let Some(gen) = dirty_gen {
                let _ = mm::PAGE_CACHE.clear_dirty_if_gen(&page, gen);
            }
        }
    }
}

/// Fixed-capacity ring of 32-byte `struct drm_event_vblank` records queued for
/// one open `/dev/dri/card0` client (`DRM_MODE_PAGE_FLIP_EVENT`).
struct DrmEventQueue {
    buf: [[u8; 32]; 16],
    head: usize,
    len: usize,
    reserved: usize,
}

struct DrmEventRing {
    count: core::sync::atomic::AtomicU32,
    read_in_flight: core::sync::atomic::AtomicBool,
    io_error: core::sync::atomic::AtomicBool,
    queue: spin::Mutex<DrmEventQueue>,
}

struct DrmReadInFlightGuard<'a>(&'a core::sync::atomic::AtomicBool);

impl Drop for DrmReadInFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl DrmEventRing {
    const fn new() -> Self {
        Self {
            count: core::sync::atomic::AtomicU32::new(0),
            read_in_flight: core::sync::atomic::AtomicBool::new(false),
            io_error: core::sync::atomic::AtomicBool::new(false),
            queue: spin::Mutex::new(DrmEventQueue {
                buf: [[0u8; 32]; 16],
                head: 0,
                len: 0,
                reserved: 0,
            }),
        }
    }

    fn try_reserve(&self) -> bool {
        let mut q = self.queue.lock();
        if q.len.saturating_add(q.reserved) >= q.buf.len() {
            return false;
        }
        q.reserved += 1;
        true
    }

    fn commit_reserved(&self, ev: [u8; 32]) {
        let mut q = self.queue.lock();
        debug_assert!(q.reserved > 0);
        q.reserved = q.reserved.saturating_sub(1);
        debug_assert!(q.len < q.buf.len());
        let tail = (q.head + q.len) % q.buf.len();
        q.buf[tail] = ev;
        q.len += 1;
        self.count.store(q.len as u32, Ordering::Release);
    }

    fn cancel_reserved(&self) {
        let mut q = self.queue.lock();
        q.reserved = q.reserved.saturating_sub(1);
    }

    fn peek_into(&self, dst: &mut [u8]) -> usize {
        if dst.len() < 32 {
            return 0;
        }
        let q = self.queue.lock();
        let mut written = 0usize;
        let mut idx = 0usize;
        while idx < q.len && written + 32 <= dst.len() {
            let slot = (q.head + idx) % q.buf.len();
            dst[written..written + 32].copy_from_slice(&q.buf[slot]);
            written += 32;
            idx += 1;
        }
        written
    }

    fn consume(&self, event_count: usize) {
        let mut q = self.queue.lock();
        let drop_n = event_count.min(q.len);
        q.head = (q.head + drop_n) % q.buf.len();
        q.len -= drop_n;
        self.count.store(q.len as u32, Ordering::Release);
    }

    fn has_events(&self) -> bool {
        self.count.load(Ordering::Acquire) > 0
    }
}

/// RAII reservation of one slot in a [`DrmClientInode`]'s event ring so a page
/// flip fails with `EBUSY` before mutating scanout if the queue is full and
/// releases the slot automatically if the flip itself fails.
pub(crate) struct DrmEventReservation {
    owner_id: u64,
    ring: Arc<DrmEventRing>,
    committed: bool,
}

impl DrmEventReservation {
    pub(crate) fn commit(mut self, ev: [u8; 32]) {
        self.ring.commit_reserved(ev);
        self.committed = true;
        kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::DrmClient(
            self.owner_id,
        ));
    }

    /// Surface a deferred scanout failure (`EIO`) to a waiting client so
    /// `poll`/`epoll` report `POLLERR` and `read()` returns `EIO` instead of
    /// blocking indefinitely after a failed VirtIO-GPU/GOP flip.
    pub(crate) fn fail(mut self) {
        self.ring.cancel_reserved();
        self.ring.io_error.store(true, Ordering::Release);
        self.committed = true;
        kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::DrmClient(
            self.owner_id,
        ));
    }
}

impl Drop for DrmEventReservation {
    fn drop(&mut self) {
        if !self.committed {
            self.ring.cancel_reserved();
        }
    }
}

/// Per-open DRM client file handle instance scoping dumb buffers, framebuffers,
/// former-master reacquisition state, queued vblank/flip events, and `mmap`/read/write access.
pub(crate) struct DrmClientInode {
    fs_id: u64,
    ino: u64,
    owner_id: u64,
    opener_tgid: u64,
    is_render_node: bool,
    was_master: core::sync::atomic::AtomicBool,
    universal_planes: core::sync::atomic::AtomicBool,
    atomic_cap: core::sync::atomic::AtomicBool,
    events: Arc<DrmEventRing>,
}

/// Per-`SharedFilePages` DRM card backing pin set.
///
/// Associates each pinned [`CachedPrime`] with the exact lifetime of a
/// populated `SharedFilePages` instance: failed `mmap`/`mprotect`/`mremap`
/// population attempts drop the `SharedFilePages` (and this pin set)
/// immediately, while surviving mappings keep the backing alive across GEM/FB
/// close and drop the pins only after all `PageCacheEntry` references release.
pub(crate) struct DrmClientMmapPinSet {
    owner_id: u64,
    pins: spin::Mutex<mm::AdmittedVec<CachedPrime>>,
    // Declared last so `pins` drops its backing allocation and `CachedPrime`
    // refs strictly BEFORE releasing this struct's whole-heap admission charge.
    _self_charge: mm::HeapCharge,
}

impl DrmClientMmapPinSet {
    pub(crate) fn try_new_for_inode(
        inode: &dyn Inode,
    ) -> Result<Option<Arc<dyn kernel_core::process::SharedFilePinSet>>, kernel_core::SyscallError>
    {
        let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() else {
            return Ok(None);
        };
        let self_bytes = mm::heap_admission::arc_charge_bytes::<Self>()
            .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        let self_reservation = mm::try_reserve_heap(mm::HeapClass::Device, self_bytes)
            .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        let self_charge = self_reservation
            .commit()
            .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        let pin_set = Arc::try_new(Self {
            owner_id: client.owner_id,
            pins: spin::Mutex::new(mm::AdmittedVec::new(mm::HeapClass::Device)),
            _self_charge: self_charge,
        })
        .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        Ok(Some(pin_set))
    }
}

impl Drop for DrmClientMmapPinSet {
    fn drop(&mut self) {
        let pins = core::mem::replace(
            self.pins.get_mut(),
            mm::AdmittedVec::new(mm::HeapClass::Device),
        );
        drop(pins);
    }
}

impl kernel_core::process::SharedFilePinSet for DrmClientMmapPinSet {
    fn check_writable(&self) -> Result<(), kernel_core::SyscallError> {
        if self.pins.lock().iter().any(|pin| !pin.is_writable()) {
            return Err(kernel_core::SyscallError::EACCES);
        }
        Ok(())
    }

    fn get_or_load_page(
        &self,
        page_index: u64,
        writable: bool,
    ) -> Result<Arc<mm::PageCacheEntry>, kernel_core::SyscallError> {
        let off = page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(kernel_core::SyscallError::EINVAL)?;
        let existing = {
            let guard = self.pins.lock();
            guard
                .iter()
                .find(|p| p.contains_device_offset(off))
                .map(CachedPrime::clone_ref)
        };
        let already_pinned = existing.is_some();
        let prime = existing
            .or_else(|| {
                drivers::drm_virtio_gpu::with_drm_device(|drm| {
                    drm.clone_mmap_prime_owned(self.owner_id, off)
                })
                .map(CachedPrime::new)
            })
            .ok_or(kernel_core::SyscallError::EACCES)?;
        if writable && !prime.is_writable() {
            return Err(kernel_core::SyscallError::EACCES);
        }
        let rel_off = off
            .checked_sub(prime.device_offset())
            .ok_or(kernel_core::SyscallError::EINVAL)?;
        // Load before committing the pin so failed loads never publish a pin.
        let page = load_drm_prime_page(&prime, rel_off).map_err(kernel_core::SyscallError::from)?;
        if already_pinned {
            return Ok(page);
        }
        let mut redundant: Option<CachedPrime> = None;
        let mut failed_prime: Option<CachedPrime> = None;
        let pin_res = {
            let mut guard = self.pins.lock();
            if guard
                .iter()
                .any(|p| p.device_offset() == prime.device_offset())
            {
                redundant = Some(prime);
                Ok(())
            } else {
                match guard.try_push(prime) {
                    Ok(()) => Ok(()),
                    Err((_, prime)) => {
                        failed_prime = Some(prime);
                        Err(kernel_core::SyscallError::ENOMEM)
                    }
                }
            }
        };
        drop(redundant);
        if let Err(err) = pin_res {
            // Drop `page` BEFORE `failed_prime` so final teardown can evict it.
            drop(page);
            drop(failed_prime);
            return Err(err);
        }
        Ok(page)
    }

    fn sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        _sync_to_disk: bool,
    ) -> Result<(), kernel_core::SyscallError> {
        let off = page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(kernel_core::SyscallError::EINVAL)?;
        let pinned = {
            let guard = self.pins.lock();
            guard
                .iter()
                .find(|p| p.contains_device_offset(off))
                .map(CachedPrime::clone_ref)
        };
        let prime = match pinned {
            Some(p) => p,
            None => {
                let Some(raw) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
                    drm.clone_prime_by_mmap_offset_owned(self.owner_id, off)
                }) else {
                    return Ok(());
                };
                CachedPrime::new(raw)
            }
        };
        let Some(rel_off) = off.checked_sub(prime.device_offset()) else {
            return Ok(());
        };
        sync_drm_prime_page(&prime, rel_off, page);
        Ok(())
    }

    fn inherit_pins_for_range(
        &self,
        source: &dyn kernel_core::process::SharedFilePinSet,
        start_page: u64,
        end_page: u64,
    ) -> Result<(), kernel_core::SyscallError> {
        if start_page >= end_page {
            return Ok(());
        }
        let Some(src) = source.as_any().downcast_ref::<Self>() else {
            return Ok(());
        };
        if core::ptr::eq(self, src) {
            return Ok(());
        }
        // Snapshot matching pins outside `self.pins` so two pin locks are never nested.
        let mut staged: mm::AdmittedVec<CachedPrime> = mm::AdmittedVec::new(mm::HeapClass::Device);
        {
            let guard = src.pins.lock();
            for pin in guard.iter() {
                let base_page = pin.device_offset() / mm::PAGE_SIZE as u64;
                let size_pages = pin.size().div_ceil(mm::PAGE_SIZE as u64);
                let prime_end = base_page.saturating_add(size_pages);
                if prime_end > start_page && base_page < end_page {
                    staged
                        .try_reserve(1)
                        .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
                    let _ = staged.push_reserved(pin.clone_ref());
                }
            }
        }
        if staged.is_empty() {
            return Ok(());
        }
        let mut redundant: mm::AdmittedVec<CachedPrime> =
            mm::AdmittedVec::new(mm::HeapClass::Device);
        redundant
            .try_reserve_exact(staged.len())
            .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        let res = {
            let mut guard = self.pins.lock();
            let mut err = Ok(());
            while let Some(pin) = staged.pop() {
                if guard
                    .iter()
                    .any(|p| p.device_offset() == pin.device_offset())
                {
                    let _ = redundant.push_reserved(pin);
                } else if let Err((_, pin)) = guard.try_push(pin) {
                    let _ = redundant.push_reserved(pin);
                    err = Err(kernel_core::SyscallError::ENOMEM);
                    break;
                }
            }
            err
        };
        drop(redundant);
        drop(staged);
        res
    }

    fn pin_range(
        &self,
        start_page: u64,
        page_count: usize,
    ) -> Result<(), kernel_core::SyscallError> {
        if page_count == 0 {
            return Ok(());
        }
        let start_off = start_page
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(kernel_core::SyscallError::EINVAL)?;
        let byte_len = (page_count as u64)
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(kernel_core::SyscallError::EINVAL)?;
        let end_off = start_off.saturating_add(byte_len);
        let mut staged: mm::AdmittedVec<CachedPrime> = mm::AdmittedVec::new(mm::HeapClass::Device);
        let collect_res = drivers::drm_virtio_gpu::with_drm_device(|drm| {
            drm.try_for_each_mmap_prime_in_range_owned(self.owner_id, start_off, end_off, |raw| {
                if staged
                    .iter()
                    .any(|p| p.device_offset() == raw.device_offset())
                {
                    // `drm.buffers` still owns a strong reference to this backing,
                    // so dropping this duplicate handle cannot run final teardown.
                    return Ok(());
                }
                staged
                    .try_reserve(1)
                    .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
                let _ = staged.push_reserved(CachedPrime::new(raw));
                Ok(())
            })
        });
        if let Err(err) = collect_res {
            // Drop any staged `CachedPrime` handles strictly outside `GLOBAL_DRM_DEVICE`.
            drop(staged);
            return Err(err);
        }
        if staged.is_empty() {
            return Ok(());
        }
        let mut redundant: mm::AdmittedVec<CachedPrime> =
            mm::AdmittedVec::new(mm::HeapClass::Device);
        redundant
            .try_reserve_exact(staged.len())
            .map_err(|_| kernel_core::SyscallError::ENOMEM)?;
        let res = {
            let mut guard = self.pins.lock();
            let mut err = Ok(());
            while let Some(pin) = staged.pop() {
                if guard
                    .iter()
                    .any(|p| p.device_offset() == pin.device_offset())
                {
                    let _ = redundant.push_reserved(pin);
                } else if let Err((_, pin)) = guard.try_push(pin) {
                    let _ = redundant.push_reserved(pin);
                    err = Err(kernel_core::SyscallError::ENOMEM);
                    break;
                }
            }
            err
        };
        drop(redundant);
        drop(staged);
        res
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl Drop for DrmClientInode {
    fn drop(&mut self) {
        let wk = kernel_core::wait_key::WaitKey::DrmClient(self.owner_id);
        kernel_core::wait_key::notify_wait_key(wk);
        kernel_core::epoll::detach_watches_for_wait_key_end(wk, false);
        // Drain reclaimed dumb-buffer/FB ranges in small stack-friendly batches
        // (512 bytes on stack instead of 16 KiB) with zero heap allocation so
        // close stays OOM-safe and never risks kernel/AP-idle stack overflow.
        let mut batch = [(0u64, 0u64); 32];
        loop {
            let (count, has_more) = destroy_drm_client_serialized_batch(self.owner_id, &mut batch);
            for &(off, size) in &batch[..count] {
                invalidate_drm_dumb_pages(off, size);
            }
            if !has_more {
                break;
            }
        }
    }
}

impl Inode for DrmClientInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_mmap_capable(&self) -> bool {
        true
    }
    // DRM card shared mappings MUST load pages through `DrmClientMmapPinSet` so
    // the underlying PRIME backing stays pinned for the mapping's lifetime;
    // direct unpinned `Inode::mmap_get_page` stays unsupported (`NotSupported`).
    fn mmap_sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        _sync_to_disk: bool,
    ) -> Result<(), FsError> {
        let off = page_index
            .checked_mul(mm::PAGE_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        let Some(raw) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
            drm.clone_prime_by_mmap_offset_owned(self.owner_id, off)
        }) else {
            return Ok(());
        };
        let prime = CachedPrime::new(raw);
        let Some(rel_off) = off.checked_sub(prime.device_offset()) else {
            return Ok(());
        };
        sync_drm_prime_page(&prime, rel_off, page);
        Ok(())
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let aperture = drivers::drm_virtio_gpu::with_drm_device(|drm| drm.mmap_aperture_bytes());
        let (mode, minor) = if self.is_render_node {
            (0o666, 128)
        } else {
            (0o660, 0)
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(mode),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(226, minor),
            size: aperture,
            blksize: 4096,
            blocks: aperture.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let raw = drivers::drm_virtio_gpu::with_drm_device(|drm| {
            drm.clone_prime_by_mmap_offset_owned(self.owner_id, offset)
        })
        .ok_or(FsError::PermDenied)?;
        let prime = CachedPrime::new(raw);
        let rel = offset.saturating_sub(prime.device_offset());
        Ok(read_drm_prime_coherent(&prime, rel, buf))
    }
    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let raw = drivers::drm_virtio_gpu::with_drm_device(|drm| {
            drm.clone_prime_by_mmap_offset_owned(self.owner_id, offset)
        })
        .ok_or(FsError::PermDenied)?;
        let prime = CachedPrime::new(raw);
        let rel = offset.saturating_sub(prime.device_offset());
        write_drm_prime_coherent(&prime, rel, data)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Synchronize any resident uptodate `MAP_SHARED` page-cache pages covering
/// `[offset, offset + size)` back into the owner's DRM dumb-buffer backing store
/// before scanout (`PAGE_FLIP` / `SETCRTC`).
pub(crate) fn flush_drm_dumb_pages(owner_id: u64, offset: u64, size: u64) {
    if size == 0 {
        return;
    }
    let Some(prime) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
        drm.clone_prime_by_mmap_offset_owned(owner_id, offset)
    }) else {
        return;
    };
    let prime = CachedPrime::new(prime);
    flush_drm_prime_range(&prime, offset - prime.device_offset(), size);
}

/// Retire cached pages covering a destroyed DRM dumb buffer so reused handles
/// never observe stale frames. Clears obsolete dirty state under `page.lock_io()`,
/// drops our temporary `Arc`, and calls `retire_page_from_cache` to unindex each
/// page immediately while deferring metadata-slot release to `PageCacheEntry::drop`
/// whenever a transient external `Arc` is still alive.
pub(crate) fn invalidate_drm_dumb_pages(offset: u64, size: u64) {
    #[cfg(all(test, feature = "host_harness"))]
    prime_close_tests::record_invalidation(offset, size);

    if size == 0 {
        return;
    }
    let first_page = offset / mm::PAGE_SIZE as u64;
    let last_page = offset.saturating_add(size).saturating_sub(1) / mm::PAGE_SIZE as u64;
    let mut next = first_page;
    while let Some(page) = mm::PAGE_CACHE.next_inode_page(DRM_CARD_PAGE_CACHE_ID, next, last_page) {
        let page_index = page.index;
        {
            let _io = page.lock_io();
            mm::PAGE_CACHE.clear_dirty(&page);
        }
        drop(page);
        let _ = mm::PAGE_CACHE.retire_page_from_cache(DRM_CARD_PAGE_CACHE_ID, page_index);
        match page_index.checked_add(1) {
            Some(n) if n <= last_page => next = n,
            _ => break,
        }
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/drm_prime_close.rs"]
mod prime_close_tests;

pub(crate) fn drm_card_client_info(inode: &dyn Inode) -> Option<(u64, u64, bool)> {
    inode
        .as_any()
        .downcast_ref::<DrmClientInode>()
        .map(|client| {
            (
                client.owner_id,
                client.opener_tgid,
                client.was_master.load(Ordering::Acquire),
            )
        })
}

pub(crate) fn drm_card_mark_was_master(inode: &dyn Inode) {
    if let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() {
        client.was_master.store(true, Ordering::Release);
    }
}

pub(crate) fn drm_card_set_universal_planes(inode: &dyn Inode, enabled: bool) {
    if let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() {
        client.universal_planes.store(enabled, Ordering::Release);
    }
}

pub(crate) fn drm_card_universal_planes(inode: &dyn Inode) -> bool {
    inode
        .as_any()
        .downcast_ref::<DrmClientInode>()
        .is_some_and(|client| client.universal_planes.load(Ordering::Acquire))
}

pub(crate) fn drm_card_is_render_node(inode: &dyn Inode) -> bool {
    inode
        .as_any()
        .downcast_ref::<DrmClientInode>()
        .is_some_and(|client| client.is_render_node)
}

pub(crate) fn drm_card_set_atomic(inode: &dyn Inode, enabled: bool) {
    if let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() {
        client.atomic_cap.store(enabled, Ordering::Release);
        if enabled {
            client.universal_planes.store(true, Ordering::Release);
        }
    }
}

pub(crate) fn drm_card_atomic(inode: &dyn Inode) -> bool {
    inode
        .as_any()
        .downcast_ref::<DrmClientInode>()
        .is_some_and(|client| client.atomic_cap.load(Ordering::Acquire))
}

pub(crate) fn drm_card_try_reserve_event(
    inode: &dyn Inode,
) -> Result<Option<DrmEventReservation>, kernel_core::syscall::SyscallError> {
    let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() else {
        return Ok(None);
    };
    if !client.events.try_reserve() {
        return Err(kernel_core::syscall::SyscallError::EBUSY);
    }
    Ok(Some(DrmEventReservation {
        owner_id: client.owner_id,
        ring: Arc::clone(&client.events),
        committed: false,
    }))
}

/// Emulated 60 Hz vblank interval shared by `WAIT_VBLANK` and deferred `PAGE_FLIP`.
pub(crate) const DRM_VBLANK_PERIOD_NS: u64 = 16_666_667;

/// Derive the monotonic 60 Hz vblank sequence and its exact vblank-boundary timestamp.
#[inline]
pub(crate) fn drm_vblank_seq_and_ts(now_ns: u64) -> (u32, u64) {
    let seq = ((now_ns / DRM_VBLANK_PERIOD_NS) as u32).max(1);
    (seq, drm_vblank_ts_for_seq(seq))
}

/// Exact vblank-boundary monotonic timestamp (ns) for vblank `seq`.
#[inline]
pub(crate) fn drm_vblank_ts_for_seq(seq: u32) -> u64 {
    (seq.max(1) as u64).saturating_mul(DRM_VBLANK_PERIOD_NS)
}

struct PendingDrmFlip {
    owner_id: u64,
    fb_id: u32,
    crtc_id: u32,
    due_ns: u64,
    due_seq: u32,
    user_data: u64,
    reservation: Option<DrmEventReservation>,
}

/// Process-context lock serializing deferred page-flip presentation against
/// `SETCRTC`, `DPMS`, `RMFB`, `DROP_MASTER`, and client close so an in-progress
/// flip never races with or overwrites a subsequent modeset.
static DRM_MODESET_LOCK: spin::Mutex<()> = spin::Mutex::new(());
static PENDING_DRM_FLIP: spin::Mutex<Option<PendingDrmFlip>> = spin::Mutex::new(None);
static PENDING_DRM_FLIP_DUE_NS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static PENDING_DRM_FLIP_OWNER: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Lock-free IRQ timer hook: signals deferred flip completion when the next
/// emulated 60 Hz vblank boundary arrives.
pub fn drm_vblank_timer_tick_irq() {
    let due = PENDING_DRM_FLIP_DUE_NS.load(Ordering::Acquire);
    if due != 0 && kernel_core::time::monotonic_ns() >= due {
        let owner = PENDING_DRM_FLIP_OWNER.load(Ordering::Acquire);
        if owner != 0 {
            kernel_core::wait_key::bump_wait_key_epoch_irq(
                kernel_core::wait_key::WaitKey::DrmClient(owner),
            );
        }
        kernel_core::scheduler_hook::request_soft_progress_from_irq();
        kernel_core::scheduler_hook::notify_deferred_work(
            kernel_core::scheduler_hook::DEFERRED_BIT_SOFT_PROGRESS,
        );
    }
}

/// Complete the queued DRM flip while holding `DRM_MODESET_LOCK` ONLY once
/// `monotonic_ns() >= due_ns`, guaranteeing flip events never carry a future
/// vblank timestamp or sequence ahead of `WAIT_VBLANK`.
fn complete_pending_flip_locked() {
    let flip = {
        let mut slot = PENDING_DRM_FLIP.lock();
        let ready = slot
            .as_ref()
            .is_some_and(|f| kernel_core::time::monotonic_ns() >= f.due_ns);
        if ready {
            PENDING_DRM_FLIP_DUE_NS.store(0, Ordering::Release);
            PENDING_DRM_FLIP_OWNER.store(0, Ordering::Release);
            slot.take()
        } else {
            None
        }
    };
    let Some(flip) = flip else {
        return;
    };
    if let Some((off, size)) = drivers::drm_virtio_gpu::with_drm_device(|drm| {
        drm.fb_mmap_range_owned(flip.owner_id, flip.fb_id)
    }) {
        flush_drm_dumb_pages(flip.owner_id, off, size);
    }
    let presented =
        drivers::drm_virtio_gpu::page_flip_master_owned_global(flip.owner_id, flip.fb_id).is_ok();
    if let Some(reservation) = flip.reservation {
        if presented {
            let (cur_seq, _) = drm_vblank_seq_and_ts(kernel_core::time::monotonic_ns());
            let seq = cur_seq.max(flip.due_seq);
            let ts_ns = drm_vblank_ts_for_seq(seq);
            let tv_sec = (ts_ns / 1_000_000_000) as u32;
            let tv_usec = ((ts_ns % 1_000_000_000) / 1_000) as u32;
            let mut ev = [0u8; 32];
            ev[0..4].copy_from_slice(&crate::dev_ioctls::DRM_EVENT_FLIP_COMPLETE.to_le_bytes());
            ev[4..8].copy_from_slice(&32u32.to_le_bytes());
            ev[8..16].copy_from_slice(&flip.user_data.to_le_bytes());
            ev[16..20].copy_from_slice(&tv_sec.to_le_bytes());
            ev[20..24].copy_from_slice(&tv_usec.to_le_bytes());
            ev[24..28].copy_from_slice(&seq.to_le_bytes());
            ev[28..32].copy_from_slice(&flip.crtc_id.to_le_bytes());
            reservation.commit(ev);
        } else {
            reservation.fail();
        }
    }
}

/// Process/softirq-context completion for any deferred DRM page flip whose
/// emulated vblank deadline has been reached.
pub fn drain_pending_drm_flip() {
    let due = PENDING_DRM_FLIP_DUE_NS.load(Ordering::Acquire);
    if due == 0 || kernel_core::time::monotonic_ns() < due {
        return;
    }
    let _modeset = DRM_MODESET_LOCK.lock();
    complete_pending_flip_locked();
}

/// Run a DRM modeset/master/FB mutation (`SETCRTC`, `DPMS`, `RMFB`, `DROP_MASTER`)
/// serialized under `DRM_MODESET_LOCK`.
///
/// - When `conflict_fb_id` is `Some(fb_id)` (for `RMFB`), unrelated or invalid
///   FB removals do NOT wait on or complete a queued flip; only removing the
///   queued flip FB or the active scanout FB conflicts.
/// - For any genuinely conflicting operation while a flip is still queued before
///   its vblank deadline, waits until `due_ns` (releasing `DRM_MODESET_LOCK`
///   while sleeping) so the flip completes at its real vblank before `f` runs.
pub(crate) fn with_drm_modeset_serialized<T, F>(
    owner_id: u64,
    conflict_fb_id: Option<u32>,
    f: F,
) -> Result<T, kernel_core::syscall::SyscallError>
where
    F: FnOnce() -> Result<T, kernel_core::syscall::SyscallError>,
{
    use kernel_core::syscall::SyscallError;

    let has_sig = || {
        kernel_core::current_pid().is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
    };

    loop {
        let wait_target = {
            let _modeset = DRM_MODESET_LOCK.lock();
            complete_pending_flip_locked();
            let pending_info = {
                let slot = PENDING_DRM_FLIP.lock();
                slot.as_ref().map(|p| (p.owner_id, p.fb_id, p.due_ns))
            };
            let conflicts = match (pending_info, conflict_fb_id) {
                (None, _) => false,
                (Some((p_owner, p_fb, _)), Some(rm_fb)) => {
                    p_owner == owner_id
                        && (p_fb == rm_fb
                            || drivers::drm_virtio_gpu::with_drm_device(|drm| {
                                drm.active_fb_id_for_owner(owner_id) == rm_fb
                            }))
                }
                (Some(_), None) => true,
            };
            if !conflicts {
                return f();
            }
            pending_info.map(|(p_owner, _, due_ns)| (p_owner, due_ns))
        };

        let Some((p_owner, due_ns)) = wait_target else {
            continue;
        };
        let now_ns = kernel_core::time::monotonic_ns();
        if now_ns >= due_ns {
            continue;
        }
        if has_sig() {
            return Err(SyscallError::EINTR);
        }
        let rem_ns = due_ns.saturating_sub(now_ns);
        let wk = kernel_core::wait_key::WaitKey::DrmClient(p_owner);
        if let Some(wait_guard) = kernel_core::wait_key::PollWaitGuard::try_acquire(&[wk]) {
            wait_guard.prepare_scan();
            if PENDING_DRM_FLIP_DUE_NS.load(Ordering::Acquire) == 0
                || kernel_core::time::monotonic_ns() >= due_ns
            {
                continue;
            }
            let _ = wait_guard.wait_with_timeout(Some(rem_ns));
        } else {
            kernel_core::scheduler_hook::force_reschedule();
        }
        if has_sig() {
            return Err(SyscallError::EINTR);
        }
    }
}

/// Schedule a non-async DRM page flip for the next emulated 60 Hz vblank.
/// Serialized under `DRM_MODESET_LOCK`; returns `EBUSY` if another flip is
/// already pending on CRTC 0 without flushing dumb-buffer pages.
pub(crate) fn schedule_drm_page_flip(
    owner_id: u64,
    fb_id: u32,
    crtc_id: u32,
    user_data: u64,
    reservation: Option<DrmEventReservation>,
) -> Result<(), kernel_core::syscall::SyscallError> {
    let _modeset = DRM_MODESET_LOCK.lock();
    complete_pending_flip_locked();
    let mut slot = PENDING_DRM_FLIP.lock();
    if slot.is_some() {
        return Err(kernel_core::syscall::SyscallError::EBUSY);
    }
    drivers::drm_virtio_gpu::with_drm_device(|drm| {
        drm.validate_page_flip_master_owned(owner_id, fb_id)
    })
    .map_err(|e| match e {
        drivers::drm_virtio_gpu::DrmScanoutError::AccessDenied => {
            kernel_core::syscall::SyscallError::EACCES
        }
        drivers::drm_virtio_gpu::DrmScanoutError::NotFound => {
            kernel_core::syscall::SyscallError::ENOENT
        }
        drivers::drm_virtio_gpu::DrmScanoutError::Invalid => {
            kernel_core::syscall::SyscallError::EINVAL
        }
        drivers::drm_virtio_gpu::DrmScanoutError::Unsupported => {
            kernel_core::syscall::SyscallError::EOPNOTSUPP
        }
    })?;
    let (cur_seq, _) = drm_vblank_seq_and_ts(kernel_core::time::monotonic_ns());
    let due_seq = cur_seq.saturating_add(1);
    let due_ns = drm_vblank_ts_for_seq(due_seq);
    *slot = Some(PendingDrmFlip {
        owner_id,
        fb_id,
        crtc_id,
        due_ns,
        due_seq,
        user_data,
        reservation,
    });
    PENDING_DRM_FLIP_OWNER.store(owner_id, Ordering::Release);
    PENDING_DRM_FLIP_DUE_NS.store(due_ns, Ordering::Release);
    Ok(())
}

/// Silently cancel any pending flip owned by `owner_id` and reclaim its DRM
/// buffers/framebuffers atomically under `DRM_MODESET_LOCK` on final FD close.
fn destroy_drm_client_serialized_batch(owner_id: u64, out: &mut [(u64, u64)]) -> (usize, bool) {
    let _modeset = DRM_MODESET_LOCK.lock();
    complete_pending_flip_locked();
    let cancelled = {
        let mut slot = PENDING_DRM_FLIP.lock();
        if slot.as_ref().is_some_and(|f| f.owner_id == owner_id) {
            PENDING_DRM_FLIP_DUE_NS.store(0, Ordering::Release);
            PENDING_DRM_FLIP_OWNER.store(0, Ordering::Release);
            slot.take()
        } else {
            None
        }
    };
    drop(cancelled);
    drivers::drm_virtio_gpu::destroy_batch_for_owner_global(owner_id, out)
}

/// Transactional `read`/`readv` for `/dev/dri/card0` DRM event queues:
/// serializes concurrent readers on the same open file description, blocks on
/// `WaitKey::DrmClient(owner_id)` unless `O_NONBLOCK`, runs `commit` strictly
/// outside all locks, and dequeues events only after `commit` succeeds.
pub(crate) fn drm_card_read_events_with_commit(
    inode: &dyn Inode,
    buf: &mut [u8],
    nonblock: bool,
    commit: &mut dyn FnMut(&[u8]) -> Result<(), kernel_core::syscall::SyscallError>,
) -> Result<usize, kernel_core::syscall::SyscallError> {
    use kernel_core::syscall::SyscallError;

    let Some(client) = inode.as_any().downcast_ref::<DrmClientInode>() else {
        return Err(SyscallError::EACCES);
    };
    if buf.len() < 32 {
        return Err(SyscallError::EINVAL);
    }
    let has_sig = || {
        kernel_core::current_pid().is_some_and(kernel_core::syscall::should_interrupt_blocking_wait)
    };

    let wk = kernel_core::wait_key::WaitKey::DrmClient(client.owner_id);
    loop {
        drain_pending_drm_flip();
        if client
            .events
            .read_in_flight
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            let read_guard = DrmReadInFlightGuard(&client.events.read_in_flight);
            let peeked = client.events.peek_into(buf);
            if peeked > 0 {
                let res = commit(&buf[..peeked]);
                if res.is_ok() {
                    client.events.consume(peeked / 32);
                }
                drop(read_guard);
                kernel_core::wait_key::notify_wait_key(wk);
                res?;
                return Ok(peeked);
            }
            let had_io_err = client.events.io_error.swap(false, Ordering::AcqRel);
            drop(read_guard);
            if had_io_err {
                kernel_core::wait_key::notify_wait_key(wk);
                return Err(SyscallError::EIO);
            }
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
        } else if nonblock {
            return Err(SyscallError::EAGAIN);
        }

        if has_sig() {
            return Err(SyscallError::EINTR);
        }
        if let Some(wait_guard) = kernel_core::wait_key::PollWaitGuard::try_acquire(&[wk]) {
            wait_guard.prepare_scan();
            if (client.events.has_events() || client.events.io_error.load(Ordering::Acquire))
                && !client.events.read_in_flight.load(Ordering::Acquire)
            {
                continue;
            }
            if has_sig() {
                return Err(SyscallError::EINTR);
            }
            let _ = wait_guard.wait_with_timeout(None);
        } else {
            kernel_core::scheduler_hook::force_reschedule();
        }
        if has_sig() {
            return Err(SyscallError::EINTR);
        }
    }
}

pub(crate) fn drm_client_poll_arm(inode: &dyn Inode) -> Option<kernel_core::poll::PollArm> {
    let client = inode.as_any().downcast_ref::<DrmClientInode>()?;
    unsafe fn probe_drm_events(ptr: *const ()) -> kernel_core::poll::PollStatus {
        let ring = unsafe { &*(ptr as *const DrmEventRing) };
        let has_err = ring.io_error.load(Ordering::Acquire);
        kernel_core::poll::PollStatus {
            readable: ring.has_events() || has_err,
            writable: false,
            hup: false,
            err: has_err,
            rdhup: false,
        }
    }
    unsafe fn clone_ring(ptr: *const ()) -> *const () {
        let borrowed =
            core::mem::ManuallyDrop::new(unsafe { Arc::from_raw(ptr as *const DrmEventRing) });
        Arc::into_raw(Arc::clone(&borrowed)) as *const ()
    }
    unsafe fn drop_ring(ptr: *const ()) {
        unsafe {
            drop(Arc::from_raw(ptr as *const DrmEventRing));
        }
    }
    let raw = Arc::into_raw(Arc::clone(&client.events)) as *const ();
    Some(kernel_core::poll::PollArm::Dyn {
        probe: unsafe {
            kernel_core::poll::OwnedPollProbe::from_raw_owned_lockfree(
                raw,
                probe_drm_events,
                probe_drm_events,
                clone_ring,
                drop_ring,
            )
        },
        write_end: false,
        wait_key: Some(kernel_core::wait_key::WaitKey::DrmClient(client.owner_id)),
    })
}

pub(crate) fn is_drm_card_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<DrmClientInode>()
        || inode.as_any().is::<DrmCardInode>()
        || inode.as_any().is::<DrmRenderInode>()
}

/// `/dev/input/event1` (13:65) Linux `evdev` mouse/pointer input device.
struct MouseEvdevDevInode {
    fs_id: u64,
    ino: u64,
}

impl MouseEvdevDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 19 }
    }
}

impl Inode for MouseEvdevDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(
                kernel_core::evdev::INPUT_DEV_MAJOR,
                kernel_core::evdev::EVDEV_MOUSE_MINOR,
            ),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = kernel_core::evdev::EvdevEndpoint::open_new_mouse()
            .map_err(crate::devpts::syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_evdev(inode, flags, endpoint)
    }
    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        kernel_core::evdev::read_mouse_evdev(buf).map_err(crate::devpts::syscall_to_fs_error)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        kernel_core::evdev::write_mouse_evdev(data).map_err(crate::devpts::syscall_to_fs_error)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_mouse_evdev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<MouseEvdevDevInode>()
}

/// `/dev/input/mice` (13:63) multiplexed legacy PS/2 3-byte mouse stream.
struct InputMiceDevInode {
    fs_id: u64,
    ino: u64,
}

impl InputMiceDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 20 }
    }
}

impl Inode for InputMiceDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(
                kernel_core::evdev::INPUT_DEV_MAJOR,
                kernel_core::evdev::INPUT_MICE_MINOR,
            ),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        kernel_core::evdev::read_input_mice(buf).map_err(crate::devpts::syscall_to_fs_error)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        Ok(data.len())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

static NEXT_AUDIO_OWNER_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_audio_owner_id() -> Result<u64, FsError> {
    NEXT_AUDIO_OWNER_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| FsError::NoMem)
}

/// Per-open exclusive OSS `/dev/dsp` playback handle; releases stream ownership on `Drop`.
struct AudioDspClientInode {
    fs_id: u64,
    ino: u64,
    owner_id: u64,
}

impl Drop for AudioDspClientInode {
    fn drop(&mut self) {
        if drivers::audio::GLOBAL_AUDIO
            .lock()
            .is_playback_owner(self.owner_id)
        {
            let _ = drivers::audio::drain_audio_hardware();
        }
        drivers::audio::GLOBAL_AUDIO
            .lock()
            .release_playback_owner(self.owner_id);
    }
}

impl Inode for AudioDspClientInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(14, 3),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(0)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if data.is_empty() {
            return Ok(0);
        }
        let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
        if !audio.is_playback_owner(self.owner_id) {
            return Err(FsError::Busy);
        }
        let n = audio.write_pcm(data);
        if n == 0 {
            Err(FsError::Again)
        } else {
            Ok(n)
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/dsp` (14:3) OSS PCM audio playback device.
struct AudioDspDevInode {
    fs_id: u64,
    ino: u64,
}

impl AudioDspDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 22 }
    }
}

impl Inode for AudioDspDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(14, 3),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let owner_id = alloc_audio_owner_id()?;
        if !drivers::audio::GLOBAL_AUDIO
            .lock()
            .try_acquire_playback_owner(owner_id)
        {
            return Err(FsError::Busy);
        }
        // On OOM, `Arc::try_new` drops `AudioDspClientInode`, whose `Drop` releases ownership.
        let client = Arc::try_new(AudioDspClientInode {
            fs_id: self.fs_id,
            ino: self.ino,
            owner_id,
        })
        .map_err(|_| FsError::NoMem)?;
        let inode: Arc<dyn Inode> = client;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::BadFd)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::BadFd)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn audio_dsp_owner_id(inode: &dyn Inode) -> Option<u64> {
    inode
        .as_any()
        .downcast_ref::<AudioDspClientInode>()
        .map(|c| c.owner_id)
}

pub(crate) fn is_audio_dsp_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<AudioDspClientInode>() || inode.as_any().is::<AudioDspDevInode>()
}

/// `/dev/snd/controlC0` (116:0) ALSA mixer/card control device.
struct AlsaControlDevInode {
    fs_id: u64,
    ino: u64,
}

impl AlsaControlDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 23 }
    }
}

impl Inode for AlsaControlDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(116, 0),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(0)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_alsa_control_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<AlsaControlDevInode>()
}

/// Per-open exclusive ALSA `/dev/snd/pcmC0D0p` playback handle; releases stream ownership on `Drop`.
struct AlsaPcmClientInode {
    fs_id: u64,
    ino: u64,
    owner_id: u64,
}

impl Drop for AlsaPcmClientInode {
    fn drop(&mut self) {
        if drivers::audio::GLOBAL_AUDIO
            .lock()
            .is_playback_owner(self.owner_id)
        {
            let _ = drivers::audio::drain_audio_hardware();
        }
        drivers::audio::GLOBAL_AUDIO
            .lock()
            .release_playback_owner(self.owner_id);
    }
}

impl Inode for AlsaPcmClientInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(116, 16),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(0)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if data.is_empty() {
            return Ok(0);
        }
        let mut audio = drivers::audio::GLOBAL_AUDIO.lock();
        if !audio.is_playback_owner(self.owner_id) {
            return Err(FsError::Busy);
        }
        let n = audio.write_pcm(data);
        if n == 0 {
            Err(FsError::Again)
        } else {
            Ok(n)
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/snd/pcmC0D0p` (116:16) ALSA PCM playback device.
struct AlsaPcmDevInode {
    fs_id: u64,
    ino: u64,
}

impl AlsaPcmDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 24 }
    }
}

impl Inode for AlsaPcmDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(116, 16),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let owner_id = alloc_audio_owner_id()?;
        if !drivers::audio::GLOBAL_AUDIO
            .lock()
            .try_acquire_playback_owner(owner_id)
        {
            return Err(FsError::Busy);
        }
        let client = Arc::try_new(AlsaPcmClientInode {
            fs_id: self.fs_id,
            ino: self.ino,
            owner_id,
        })
        .map_err(|_| FsError::NoMem)?;
        let inode: Arc<dyn Inode> = client;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::BadFd)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::BadFd)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn alsa_pcm_owner_id(inode: &dyn Inode) -> Option<u64> {
    inode
        .as_any()
        .downcast_ref::<AlsaPcmClientInode>()
        .map(|c| c.owner_id)
}

pub(crate) fn is_alsa_pcm_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<AlsaPcmClientInode>() || inode.as_any().is::<AlsaPcmDevInode>()
}

/// `/dev/vsock` (10:241) Linux VirtIO-vsock misc device (`IOCTL_VM_SOCKETS_GET_LOCAL_CID`).
struct VsockDevInode {
    fs_id: u64,
    ino: u64,
}

impl VsockDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 25 }
    }
}

impl Inode for VsockDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o666),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(10, 241),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_vsock_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<VsockDevInode>()
}

/// `/dev/mapper/control` (10:236) Linux Device-Mapper control misc device.
struct DmControlDevInode {
    fs_id: u64,
    ino: u64,
}

impl DmControlDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 27 }
    }
}

impl Inode for DmControlDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o600),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(10, 236),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_dm_control_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<DmControlDevInode>()
}

/// `/dev/rtc0` (254:0) Linux MC146818 CMOS Real-Time Clock character device.
struct RtcDevInode {
    fs_id: u64,
    ino: u64,
}

impl RtcDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 28 }
    }
}

impl Inode for RtcDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(254, 0),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Ok(0)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_rtc_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<RtcDevInode>()
}

/// `/dev/watchdog` (10:130) Linux hardware watchdog timer character device.
struct WatchdogDevInode {
    fs_id: u64,
    ino: u64,
}

impl WatchdogDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 29 }
    }
}

impl Inode for WatchdogDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o600),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(10, 130),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if !flags.is_path() {
            if !crate::dev_ioctls::caller_is_dev_admin() {
                return Err(FsError::PermDenied);
            }
            drivers::bus::GLOBAL_HW_WATCHDOG.lock().enable();
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !crate::dev_ioctls::caller_is_dev_admin() {
            return Err(FsError::PermDenied);
        }
        let mut wdt = drivers::bus::GLOBAL_HW_WATCHDOG.lock();
        if data.contains(&b'V') {
            let _ = wdt.disable();
        } else {
            wdt.ping();
        }
        Ok(data.len())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub(crate) fn is_watchdog_dev_inode(inode: &dyn Inode) -> bool {
    inode.as_any().is::<WatchdogDevInode>()
}

/// `/dev/input/event0` (13:64) Linux `evdev` keyboard input character device inode.
struct EvdevDevInode {
    fs_id: u64,
    ino: u64,
}

impl EvdevDevInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 15 }
    }
}

impl Inode for EvdevDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::char_device(0o660),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: make_dev(
                kernel_core::evdev::INPUT_DEV_MAJOR,
                kernel_core::evdev::EVDEV_DEV_MINOR_BASE,
            ),
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        let prepared = prepared.try_reserve_extra()?;
        let endpoint = kernel_core::evdev::EvdevEndpoint::open_new()
            .map_err(crate::devpts::syscall_to_fs_error)?;
        let inode: Arc<dyn Inode> = self;
        prepared.finalize_evdev(inode, flags, endpoint)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Io)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// `/dev/fd` directory exposing the current process's open file descriptors.
struct DevFdDirInode {
    fs_id: u64,
    ino: u64,
}

impl DevFdDirInode {
    fn new(fs_id: u64) -> Self {
        Self { fs_id, ino: 37 }
    }

    fn lookup_fd(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            return Err(FsError::NotFound);
        }
        let fd_num: i32 = name.parse().map_err(|_| FsError::NotFound)?;
        if fd_num < 0 {
            return Err(FsError::NotFound);
        }
        let pid = kernel_core::current_pid().ok_or(FsError::NotFound)?;
        let exists = kernel_core::process::with_current_process_locked(pid, |proc| {
            proc.get_fd(fd_num).is_some()
        })
        .unwrap_or(false);
        if !exists {
            return Err(FsError::NotFound);
        }
        let entry = Arc::try_new(DevFdEntryInode {
            fs_id: self.fs_id,
            ino: 0x0001_0000_0000u64 | (fd_num as u64),
            fd_num,
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(entry)
    }
}

impl Inode for DevFdDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let Some(pid) = kernel_core::current_pid() else {
            return Ok(None);
        };
        let min_fd = i32::try_from(offset).unwrap_or(i32::MAX);
        let next_fd = kernel_core::process::with_current_process_locked(pid, |proc| {
            proc.next_open_fd_from(min_fd)
        })
        .flatten();
        let Some(fd_num) = next_fd else {
            return Ok(None);
        };
        let next_offset = (fd_num as usize).saturating_add(1);
        let mut digits = [0u8; 10];
        let mut n = fd_num as u32;
        let mut pos = digits.len();
        loop {
            pos -= 1;
            digits[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let s = core::str::from_utf8(&digits[pos..]).unwrap_or("0");
        let mut name = String::new();
        name.try_reserve(s.len()).map_err(|_| FsError::NoMem)?;
        // lint-fallible: PREALLOCATED(try_reserve(s.len()) directly above)
        name.push_str(s);
        Ok(Some((
            next_offset,
            DirEntry {
                name,
                ino: 0x0001_0000_0000u64 | (fd_num as u64),
                file_type: crate::FileType::Symlink,
            },
        )))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Resolved magic-link target of a `/dev/fd/<N>` entry during VFS path traversal.
pub(crate) enum DevFdMagicTarget {
    /// Normal mounted VFS `(mount, inode)` (regular file, directory, named FIFO, device, etc.).
    VfsPath {
        mount: Arc<crate::path::Mount>,
        inode: Arc<dyn Inode>,
        parent_dir: Option<Arc<dyn Inode>>,
        parent_leaf: Option<crate::traits::PinnedLeafName>,
    },
    /// Special/non-mounted FD target (anonymous pipe, PTY, tun/tap, `/dev/fuse`, evdev, etc.)
    /// represented by a non-symlink devfs target inode.
    Special(Arc<dyn Inode>),
}

/// `/dev/fd/<N>` magic-link entry referencing the current process's open FD `N`.
pub(crate) struct DevFdEntryInode {
    fs_id: u64,
    ino: u64,
    fd_num: i32,
}

pub(crate) fn wrap_fd_special_target(
    fs_id: u64,
    ino: u64,
    pinned: FileDescriptor,
) -> Result<DevFdMagicTarget, FsError> {
    let target_ino = pinned
        .pipe_id()
        .map(|id| 0x0003_0000_0000u64 | (id & 0xFFFF_FFFF))
        .unwrap_or(ino | 0x0002_0000_0000u64);
    let special = Arc::try_new(DevFdSpecialTargetInode {
        fs_id,
        ino: target_ino,
        pinned,
    })
    .map_err(|_| FsError::NoMem)?;
    Ok(DevFdMagicTarget::Special(special))
}

impl DevFdEntryInode {
    /// Follow `/dev/fd/<N>` as a Linux magic link to either its pinned `(mount, inode)`
    /// or a non-symlink special-target inode, without performing cross-filesystem I/O
    /// while VFS topology locks are held.
    pub(crate) fn resolve_magic_target(&self) -> Result<DevFdMagicTarget, FsError> {
        let pid = kernel_core::current_pid().ok_or(FsError::NotFound)?;
        let cloned = kernel_core::process::with_current_process_locked(pid, |proc| {
            proc.get_fd(self.fd_num)
                .and_then(|d| d.try_clone_box().ok())
        })
        .flatten()
        .ok_or(FsError::NotFound)?;
        if let Some(src_fh) = cloned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if src_fh.inode.as_any().is::<DevFdEntryInode>()
                || src_fh
                    .inode
                    .as_any()
                    .is::<crate::procfs::ProcPidFdSymlink>()
            {
                return Err(FsError::SymlinkLoop);
            }
            if src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
                || src_fh.inode.as_any().is::<DevFdPathInode>()
            {
                return Ok(DevFdMagicTarget::Special(Arc::clone(&src_fh.inode)));
            }
            if !src_fh.has_special_endpoint() {
                if let Some(mount) = src_fh.pinned_mount() {
                    return Ok(DevFdMagicTarget::VfsPath {
                        mount: Arc::clone(mount),
                        inode: Arc::clone(&src_fh.inode),
                        parent_dir: src_fh.pinned_parent().cloned(),
                        parent_leaf: src_fh
                            .pinned_leaf()
                            .and_then(crate::traits::PinnedLeafName::from_path),
                    });
                }
                // Anonymous unmounted regular files (e.g. `memfd_create`) must stay
                // wrapped in `DevFdSpecialTargetInode` so `open()` calls
                // `PreparedFileHandle::rebind_from_handle` to bind the memfd RamFs owner
                // instead of mismatching `devfs`'s mount `fs_id` against the memfd `fs_id`.
            }
        }
        wrap_fd_special_target(self.fs_id, self.ino, cloned)
    }
}

struct StackLinkBuf {
    buf: [u8; 96],
    len: usize,
}

impl StackLinkBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; 96],
            len: 0,
        }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl core::fmt::Write for StackLinkBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let avail = self.buf.len().saturating_sub(self.len);
        let take = s.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

impl Inode for DevFdEntryInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        None
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        true
    }

    fn is_magiclink(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let pid = kernel_core::current_pid().ok_or(FsError::NotFound)?;
        let (acc, write_sealed) = kernel_core::process::with_current_process_locked(pid, |proc| {
            proc.get_fd(self.fd_num).map(|d| {
                let acc = d.status_flags().unwrap_or(0) & 3;
                let sealed = (d.fcntl_get_seals().unwrap_or(0) & 0x08) != 0;
                (acc, sealed)
            })
        })
        .flatten()
        .ok_or(FsError::NotFound)?;
        let (uid_opt, gid_opt) = match crate::context::active_operation_creds(pid) {
            Some(creds) => creds,
            None => match kernel_core::process::current_host_fsuid_fsgid() {
                Some((u, g)) => (Some(u), Some(g)),
                None => (None, None),
            },
        };
        let (uid, gid) = (uid_opt.unwrap_or(65534), gid_opt.unwrap_or(65534));
        // Keep `/dev/fd/<N>` link metadata strictly local to devfs (`S_IFLNK`, `st_size == 0`)
        // so `lstat` and link classification never invoke cross-filesystem `stat()` (e.g. FUSE)
        // under VFS topology locks.
        let perm = match acc {
            1 if !write_sealed => 0o300,
            2 if !write_sealed => 0o700,
            _ => 0o500,
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::new(crate::FileType::Symlink, perm),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        // Following opens traverse the magic link in `path.rs`; direct `open()` on
        // `DevFdEntryInode` is only reached for `O_PATH | O_NOFOLLOW`.
        if flags.is_path() && flags.is_nofollow() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::SymlinkLoop)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        use core::fmt::Write;
        let pid = kernel_core::current_pid().ok_or(FsError::NotFound)?;
        let cloned = kernel_core::process::with_current_process_locked(pid, |proc| {
            proc.get_fd(self.fd_num)
                .and_then(|d| d.try_clone_box().ok())
        })
        .flatten()
        .ok_or(FsError::NotFound)?;
        if let Some(src_fh) = cloned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if !src_fh.inode.as_any().is::<DevFdEntryInode>()
                && !src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
                && !src_fh.inode.as_any().is::<DevFdPathInode>()
            {
                if let Ok(Some(rendered)) = crate::manager::VFS.render_fd_handle_path(src_fh) {
                    let bytes = rendered.as_bytes();
                    let off = offset as usize;
                    if off >= bytes.len() {
                        return Ok(0);
                    }
                    let n = (bytes.len() - off).min(buf.len());
                    buf[..n].copy_from_slice(&bytes[off..off + n]);
                    return Ok(n);
                }
            }
        }
        let mut target = StackLinkBuf::new();
        if let Some(pipe_id) = cloned.pipe_id() {
            let _ = write!(target, "pipe:[{}]", pipe_id);
        } else if let Some(src_fh) = cloned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if let Some(inner) = src_fh.inode.as_any().downcast_ref::<DevFdEntryInode>() {
                let _ = write!(target, "/dev/fd/{}", inner.fd_num);
            } else if let Some(path_ino) = src_fh.inode.as_any().downcast_ref::<DevFdPathInode>() {
                if path_ino.file_type == crate::FileType::Fifo {
                    let _ = write!(target, "pipe:[{}]", path_ino.ino & 0xFFFF_FFFF);
                } else {
                    let _ = write!(target, "anon_inode:[{}]", path_ino.ino);
                }
            } else {
                let _ = write!(
                    target,
                    "inode:[{}:{}]",
                    src_fh.inode.fs_id(),
                    src_fh.inode.ino()
                );
            }
        } else {
            let _ = write!(target, "anon_inode:[{}]", cloned.type_name());
        }
        let bytes = target.as_bytes();
        let off = offset as usize;
        if off >= bytes.len() {
            return Ok(0);
        }
        let n = (bytes.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&bytes[off..off + n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Stable metadata-only inode pinned inside an `O_PATH` descriptor opened through
/// `/dev/fd/<N>` on an anonymous non-VFS object (pipe, socket, eventfd, etc.).
/// Retains no live fd number or pipe reader/writer refcount so `fstat()` stays
/// accurate even after the original fd closes or its slot is reused.
pub(crate) struct DevFdPathInode {
    fs_id: u64,
    ino: u64,
    file_type: crate::FileType,
    perm: u16,
    uid: u32,
    gid: u32,
    size: u64,
}

impl Inode for DevFdPathInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        None
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        false
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::new(self.file_type, self.perm),
            nlink: 1,
            uid: self.uid,
            gid: self.gid,
            rdev: 0,
            size: self.size,
            blksize: 4096,
            blocks: self.size.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_path() {
            if flags.is_directory() {
                return Err(FsError::NotDir);
            }
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, false));
        }
        Err(FsError::BadFd)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Non-symlink target inode returned after following `/dev/fd/<N>` for a special or
/// non-mounted descriptor (anonymous pipe, PTY, tun/tap, `/dev/fuse`, evdev, etc.).
/// Pins the resolved `FileDescriptor` directly so `stat()` and `open()` never
/// depend on `fd_num` slot reuse or recurse back into `proc.get_fd()`.
pub(crate) struct DevFdSpecialTargetInode {
    fs_id: u64,
    ino: u64,
    pinned: FileDescriptor,
}

impl DevFdSpecialTargetInode {
    /// Return the underlying regular inode when this magic-link wrapper pins an
    /// unmounted anonymous regular file (such as a `memfd_create(2)` descriptor).
    pub(crate) fn unmounted_regular_inode(&self) -> Option<Arc<dyn Inode>> {
        let src_fh = self
            .pinned
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()?;
        if !src_fh.has_special_endpoint()
            && src_fh.pinned_mount().is_none()
            && !src_fh.inode.as_any().is::<DevFdEntryInode>()
            && !src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
            && !src_fh.inode.as_any().is::<DevFdPathInode>()
        {
            Some(Arc::clone(&src_fh.inode))
        } else {
            None
        }
    }
}

impl Inode for DevFdSpecialTargetInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn landlock_generation(&self) -> Option<u64> {
        None
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_symlink(&self) -> bool {
        false
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let cloned = &self.pinned;
        if let Some(src_fh) = cloned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if !src_fh.inode.as_any().is::<DevFdEntryInode>()
                && !src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
            {
                return src_fh.inode.stat();
            }
        }
        let (uid_opt, gid_opt) =
            match kernel_core::current_pid().and_then(crate::context::active_operation_creds) {
                Some(creds) => creds,
                None => match kernel_core::process::current_host_fsuid_fsgid() {
                    Some((u, g)) => (Some(u), Some(g)),
                    None => (None, None),
                },
            };
        let (uid, gid) = (uid_opt.unwrap_or(65534), gid_opt.unwrap_or(65534));
        let acc = cloned.status_flags().unwrap_or(0) & 3;
        let write_sealed = (cloned.fcntl_get_seals().unwrap_or(0) & 0x08) != 0;
        let mut perm = if acc != 0 && !write_sealed {
            0o600
        } else {
            0o400
        };
        // `/dev/fd/<N>` is strictly per-current-task; mirror owner bits into `other`
        // when the calling task's `fsuid` is unmapped in a child user namespace so
        // opening its own `/dev/fd/<pipe_or_socket>` passes generic VFS DAC.
        if uid_opt.is_none() {
            perm |= (perm >> 6) & 0o7;
        }
        let (file_type, size) = if cloned.pipe_id().is_some() {
            (crate::FileType::Fifo, 0)
        } else {
            (
                crate::FileType::Regular,
                cloned.stat().map(|s| s.size.max(0) as u64).unwrap_or(0),
            )
        };
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::new(file_type, perm),
            nlink: 1,
            uid,
            gid,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: size.div_ceil(512),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let pinned = &self.pinned;

        // Following `O_PATH` opens must return a path-only description without granting
        // read/write capabilities on an underlying anonymous pipe or PTY endpoint, and
        // without retaining a live fd number or pipe reader/writer refcount.
        if flags.is_path() {
            if let Some(src_fh) = pinned.as_any().downcast_ref::<crate::traits::FileHandle>() {
                if !src_fh.inode.as_any().is::<DevFdEntryInode>()
                    && !src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
                {
                    let prepared = prepared.rebind_from_handle(src_fh, flags)?;
                    return Ok(prepared.finalize(Arc::clone(&src_fh.inode), flags, false));
                }
            }
            if flags.is_directory() {
                return Err(FsError::NotDir);
            }
            let st = self.stat()?;
            let path_inode: Arc<dyn Inode> = Arc::try_new(DevFdPathInode {
                fs_id: self.fs_id,
                ino: self.ino,
                file_type: st.mode.file_type,
                perm: st.mode.perm,
                uid: st.uid,
                gid: st.gid,
                size: st.size,
            })
            .map_err(|_| FsError::NoMem)?;
            return Ok(prepared.finalize(path_inode, flags, false));
        }

        let acc = pinned.status_flags().unwrap_or(0) & 3;
        let write_sealed = (pinned.fcntl_get_seals().unwrap_or(0) & 0x08) != 0;
        if flags.is_writable() && (acc == 0 || write_sealed) {
            return Err(FsError::PermDenied);
        }
        if flags.is_readable() && acc == 1 {
            return Err(FsError::PermDenied);
        }
        if let Some(src_fh) = pinned.as_any().downcast_ref::<crate::traits::FileHandle>() {
            if src_fh.inode.as_any().is::<DevFdEntryInode>()
                || src_fh.inode.as_any().is::<DevFdSpecialTargetInode>()
                || src_fh.inode.as_any().is::<DevFdPathInode>()
                || src_fh.flags().is_path()
            {
                return Err(FsError::BadFd);
            }
            let prepared = prepared.rebind_from_handle(src_fh, flags)?;
            if !src_fh.has_special_endpoint() {
                return Arc::clone(&src_fh.inode).open(flags, prepared);
            }
            // Finalize a fresh open file description with independent mutable status
            // flags (`O_NONBLOCK`, `F_SETFL`) while retaining `src_fh`'s endpoint.
            return prepared.finalize_reopened_special(src_fh, flags);
        }
        if flags.is_directory() {
            return Err(FsError::NotDir);
        }
        let fresh = pinned.try_clone_box().map_err(|()| FsError::NoMem)?;
        drop(prepared);
        Ok(fresh)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if let Some(inner) = self.unmounted_regular_inode() {
            return inner.read_at(offset, buf);
        }
        Err(FsError::Invalid)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::Invalid)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Empty mountpoint directory inode inside `devfs` (e.g. `/dev/pts`).
struct DevMountDirInode {
    fs_id: u64,
    ino: u64,
}

impl DevMountDirInode {
    fn new(fs_id: u64, ino: u64) -> Self {
        Self { fs_id, ino }
    }
}

impl Inode for DevMountDirInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn readdir(&self, _offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Create device number from major and minor
#[inline]
pub(crate) fn make_dev(major: u32, minor: u32) -> u32 {
    ((major & 0xFFF) << 8) | (minor & 0xFF) | ((minor & 0xFFF00) << 12)
}

/// Decode a Linux `dev_t` (32-bit or 64-bit `gnu_dev_makedev`) into `(major, minor)`.
#[inline]
pub(crate) fn decode_linux_dev(rdev: u64) -> (u32, u32) {
    let major = (((rdev >> 8) & 0xfff) | ((rdev >> 32) & !0xfff)) as u32;
    let minor = ((rdev & 0xff) | ((rdev >> 12) & !0xff)) as u32;
    (major, minor)
}

// ============================================================================
// Block device implementation
// ============================================================================

/// Extract the backing [`BlockDevice`] handle from a `devfs` block-device inode.
pub(crate) fn block_device_from_inode(inode: &dyn Inode) -> Option<Arc<dyn BlockDevice>> {
    if let Some(bdev) = inode.as_any().downcast_ref::<BlockDevInode>() {
        return Some(bdev.device.clone());
    }
    if let Some(dm_open) = inode.as_any().downcast_ref::<DmOpenBlockDevInode>() {
        return Some(dm_open.inner.device.clone());
    }
    if let Some(part_open) = inode.as_any().downcast_ref::<PartitionOpenBlockDevInode>() {
        return Some(part_open.inner.device.clone());
    }
    if let Some(excl_open) = inode.as_any().downcast_ref::<ExclBlockDevInode>() {
        return Some(excl_open.inner.device.clone());
    }
    if let Some(wr_open) = inode.as_any().downcast_ref::<WritableBlockDevInode>() {
        return Some(wr_open.inner.device.clone());
    }
    None
}

/// Unwrap any per-open block-device holder wrapper (`ExclBlockDevInode`,
/// `WritableBlockDevInode`, `PartitionOpenBlockDevInode`, `DmOpenBlockDevInode`)
/// to its underlying `BlockDevInode` so retained inode caches (e.g.
/// `EXPORTED_FILE_HANDLES`) never pin an open claim or writer lease.
pub(crate) fn unwrap_block_dev_inode(inode: &Arc<dyn Inode>) -> Option<Arc<dyn Inode>> {
    if let Some(dm_open) = inode.as_any().downcast_ref::<DmOpenBlockDevInode>() {
        return Some(Arc::clone(&dm_open.inner) as Arc<dyn Inode>);
    }
    if let Some(part_open) = inode.as_any().downcast_ref::<PartitionOpenBlockDevInode>() {
        return Some(Arc::clone(&part_open.inner) as Arc<dyn Inode>);
    }
    if let Some(excl_open) = inode.as_any().downcast_ref::<ExclBlockDevInode>() {
        return Some(Arc::clone(&excl_open.inner) as Arc<dyn Inode>);
    }
    if let Some(wr_open) = inode.as_any().downcast_ref::<WritableBlockDevInode>() {
        return Some(Arc::clone(&wr_open.inner) as Arc<dyn Inode>);
    }
    None
}

/// Active non-`O_EXCL` raw block writers `(dev_key, parent_key, refcount)`.
///
/// Lock order: ALWAYS `ACTIVE_BLOCK_MOUNTS` -> `RAW_BLOCK_WRITERS` so raw
/// writable opens, `O_EXCL` claims, and filesystem mounts cannot race in any order.
static RAW_BLOCK_WRITERS: Mutex<[(usize, usize, u32); 64]> = Mutex::new([(0, 0, 0); 64]);

pub(crate) fn has_overlapping_raw_writer(dev_key: usize, parent_key: usize) -> bool {
    has_overlapping_raw_writer_excluding(dev_key, parent_key, false)
}

pub(crate) fn has_overlapping_raw_writer_excluding(
    dev_key: usize,
    parent_key: usize,
    exclude_single_self_writer: bool,
) -> bool {
    let slots = RAW_BLOCK_WRITERS.lock();
    slots.iter().any(|&(ek, ep, cnt)| {
        if cnt == 0 || ek == 0 {
            return false;
        }
        if exclude_single_self_writer && parent_key == 0 && ek == dev_key && ep == 0 {
            return cnt > 1;
        }
        ek == dev_key || (parent_key != 0 && ek == parent_key) || (ep != 0 && ep == dev_key)
    })
}

/// Return `(io_lock, raw_writer_claimed)` if `inode` is a non-`O_EXCL` raw
/// writable handle for whole disk `disk_key` so `BLKRRPART` and loop geometry
/// transitions serialize against concurrent writes on that descriptor and
/// exempt only an actually claimed self raw-writer slot.
pub(crate) fn raw_writer_whole_disk_state(
    inode: &dyn Inode,
    disk_key: usize,
) -> Option<(&Mutex<()>, &AtomicBool)> {
    let wr = inode.as_any().downcast_ref::<WritableBlockDevInode>()?;
    if wr.dev_key == disk_key && wr.parent_key == 0 {
        Some((&wr.io_lock, &wr.raw_writer_claimed))
    } else {
        None
    }
}

fn acquire_raw_writer_slot(dev_key: usize, parent_key: usize) -> Result<(), FsError> {
    let mut slots = RAW_BLOCK_WRITERS.lock();
    for slot in slots.iter_mut() {
        if slot.0 == dev_key && slot.1 == parent_key && slot.2 > 0 {
            slot.2 = slot.2.checked_add(1).ok_or(FsError::Busy)?;
            return Ok(());
        }
    }
    let Some(empty) = slots.iter_mut().find(|s| s.2 == 0) else {
        return Err(FsError::NoMem);
    };
    *empty = (dev_key, parent_key, 1);
    Ok(())
}

fn release_raw_writer_slot(dev_key: usize, parent_key: usize) {
    let mut slots = RAW_BLOCK_WRITERS.lock();
    for slot in slots.iter_mut() {
        if slot.0 == dev_key && slot.1 == parent_key && slot.2 > 0 {
            slot.2 -= 1;
            if slot.2 == 0 {
                *slot = (0, 0, 0);
            }
            return;
        }
    }
}

/// Per-open non-`O_EXCL` writable raw block handle that tracks active raw writers
/// (and partition open holders when backed by a partition) until `Drop`.
///
/// Non-loop writable opens claim `RAW_BLOCK_WRITERS` eagerly at `open(2)`.
/// Non-`O_EXCL` writable loop opens claim lazily on first `write_at` so
/// unwritten `O_RDWR` loop control descriptors (`mount -o loop` with
/// `LOOP_SET_FD` + `LO_FLAGS_AUTOCLEAR` + `mount()` before `close()`) continue
/// to hand off cleanly while any raw write enforces symmetric exclusion.
struct WritableBlockDevInode {
    inner: Arc<BlockDevInode>,
    dev_key: usize,
    parent_key: usize,
    holds_part_ref: bool,
    raw_writer_claimed: AtomicBool,
    io_lock: Mutex<()>,
}

impl Drop for WritableBlockDevInode {
    fn drop(&mut self) {
        if self.raw_writer_claimed.load(Ordering::Acquire) {
            release_raw_writer_slot(self.dev_key, self.parent_key);
        }
        if self.holds_part_ref {
            if let Some(part) = self.inner.device.as_partition_device() {
                // `dec_open_holders()` invokes the registered loop-autoclear
                // hook outside `holder_gate` when the last holder releases.
                part.dec_open_holders();
            }
        }
    }
}

impl Inode for WritableBlockDevInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        Arc::clone(&self.inner).open(flags, prepared)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
        let _io_guard = self.io_lock.lock();
        if !self.raw_writer_claimed.load(Ordering::Acquire) {
            // Lock order: `io_lock -> ACTIVE_BLOCK_MOUNTS -> RAW_BLOCK_WRITERS`
            // (matches `BLKRRPART` and loop control transitions).
            let dev_key = self.dev_key;
            let parent_key = self.parent_key;
            crate::ext2::BlockMountLease::with_table_lock(|slots| {
                let conflict = slots.iter().any(|&(ek, ep)| {
                    ek != 0
                        && (ek == dev_key
                            || (parent_key != 0 && ek == parent_key)
                            || (ep != 0 && ep == dev_key))
                });
                if conflict {
                    return Err(FsError::Busy);
                }
                acquire_raw_writer_slot(dev_key, parent_key)
            })?;
            self.raw_writer_claimed.store(true, Ordering::Release);
        }
        self.inner.write_at(offset, data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Return the exclusive-claim state `(held_children, dirty_since_rescan, io_lock)`
/// if `inode` is an `O_EXCL` whole-disk handle matching `disk_key`.
pub(crate) fn excl_whole_disk_state(
    inode: &dyn Inode,
    disk_key: usize,
) -> Option<(&Mutex<Vec<Arc<dyn BlockDevice>>>, &AtomicBool, &Mutex<()>)> {
    let excl = inode.as_any().downcast_ref::<ExclBlockDevInode>()?;
    if excl.whole_disk && excl.disk_key == disk_key {
        Some((&excl.held_children, &excl.dirty_since_rescan, &excl.io_lock))
    } else {
        None
    }
}

/// Per-open `O_EXCL` block-device handle pinning an exclusive [`BlockMountLease`]
/// (and, for whole disks, keeping child partitions closed to competing opens)
/// across partition-table updates until the descriptor closes.
struct ExclBlockDevInode {
    inner: Arc<BlockDevInode>,
    _mount_lease: crate::ext2::BlockMountLease,
    disk_key: usize,
    whole_disk: bool,
    dirty_since_rescan: AtomicBool,
    io_lock: Mutex<()>,
    held_children: Mutex<Vec<Arc<dyn BlockDevice>>>,
}

impl Drop for ExclBlockDevInode {
    fn drop(&mut self) {
        if self.whole_disk {
            let dirty = self.dirty_since_rescan.load(Ordering::Acquire);
            let held = core::mem::take(&mut *self.held_children.lock());
            for child in held.iter() {
                if let Some(part) = child.as_partition_device() {
                    if let Some(live) = block::get_device(child.name()) {
                        if Arc::ptr_eq(&live, child) {
                            if dirty {
                                // Disk contents were modified without a subsequent
                                // successful `BLKRRPART`; detach stale unconfirmed
                                // children instead of republishing stale LBA ranges.
                                let _ = crate::VFS.unregister_block_device(child.name());
                                let _ = block::unregister_device(child.name());
                            } else {
                                part.publish();
                            }
                        }
                    }
                }
            }
            if dirty {
                crate::loopdev::on_loop_excl_dirty_close(&self.inner.device, &held);
            }
        }
    }
}

impl Inode for ExclBlockDevInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        Arc::clone(&self.inner).open(flags, prepared)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.whole_disk {
            let _preempt = kernel_core::scheduler_hook::PreemptDisableGuard::new();
            let _io_guard = self.io_lock.lock();
            self.inner
                .write_at_inner(offset, data, Some(&self.dirty_since_rescan))
        } else {
            self.inner.write_at(offset, data)
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open partition block handle tracking active open holders until `Drop`
/// so live `BLKRRPART` cannot retire a partition while descriptors remain open.
struct PartitionOpenBlockDevInode {
    inner: Arc<BlockDevInode>,
}

impl Drop for PartitionOpenBlockDevInode {
    fn drop(&mut self) {
        if let Some(part) = self.inner.device.as_partition_device() {
            // `dec_open_holders()` invokes the registered loop-autoclear hook
            // outside `holder_gate` when the last holder releases.
            part.dec_open_holders();
        }
    }
}

impl Inode for PartitionOpenBlockDevInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        Arc::clone(&self.inner).open(flags, prepared)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.inner.write_at(offset, data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-open device-mapper block handle tracking active open holders until `Drop`.
struct DmOpenBlockDevInode {
    inner: Arc<BlockDevInode>,
}

impl Drop for DmOpenBlockDevInode {
    fn drop(&mut self) {
        if let Some(dm) = self.inner.device.as_dm_device() {
            dm.dec_open_holders();
        }
    }
}

impl Inode for DmOpenBlockDevInode {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.inner.write_at(offset, data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Block device inode (/dev/vdX, /dev/sdX, etc.)
struct BlockDevInode {
    fs_id: u64,
    ino: u64,
    minor: u32,
    unlinked: AtomicBool,
    device: Arc<dyn BlockDevice>,
    /// Lock for serializing read-modify-write operations
    rw_lock: Mutex<()>,
    /// Aggregate charge for the inode Arc and its devfs-owned key. Kept last so
    /// inode state is destroyed before admission is released.
    _heap_charge: HeapCharge,
}

impl BlockDevInode {
    fn new(
        fs_id: u64,
        ino: u64,
        minor: u32,
        device: Arc<dyn BlockDevice>,
        heap_charge: HeapCharge,
    ) -> Self {
        Self {
            fs_id,
            ino,
            minor,
            unlinked: AtomicBool::new(false),
            device,
            rw_lock: Mutex::new(()),
            _heap_charge: heap_charge,
        }
    }
}

fn block_io_error(error: block::BlockError) -> FsError {
    use block::BlockError;
    match error {
        BlockError::ReadOnly => FsError::ReadOnly,
        BlockError::NoMem => FsError::NoMem,
        BlockError::Busy | BlockError::Suspended => FsError::Busy,
        BlockError::PermissionDenied => FsError::PermDenied,
        BlockError::Invalid => FsError::Invalid,
        _ => FsError::Io,
    }
}

enum BlockTransfer<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8], Option<&'a AtomicBool>),
}

impl BlockDevInode {
    fn write_at_inner(
        &self,
        offset: u64,
        data: &[u8],
        dirty_flag: Option<&AtomicBool>,
    ) -> Result<usize, FsError> {
        let prev_dirty = dirty_flag.map(|flag| flag.load(Ordering::Acquire));
        if !data.is_empty() {
            if let Some(flag) = dirty_flag {
                // Mark dirty strictly BEFORE submitting any potentially mutating
                // byte-range write so partial writes followed by an error never
                // allow `ExclBlockDevInode::drop` to republish stale partitions.
                flag.store(true, Ordering::Release);
                crate::loopdev::note_loop_exclusive_write(&self.device);
            }
        }
        if let Some(res) = self.device.write_bytes_at(offset, data) {
            if !data.is_empty() && dirty_flag.is_some() {
                // Advance `binding_gen` again on write exit (including errors)
                // before `ExclBlockDevInode::write_at` releases `io_lock` so a
                // concurrent rescan that snapshotted mid-write rejects stale data.
                crate::loopdev::note_loop_exclusive_write(&self.device);
            }
            return res.map_err(|error| match error {
                block::BlockError::TooLarge => FsError::NoSpace,
                other => block_io_error(other),
            });
        }
        if let (Some(flag), Some(false)) = (dirty_flag, prev_dirty) {
            // `write_bytes_at` is unimplemented on this device; the sector RMW
            // path below sets `dirty_flag` right before each mutating write.
            // Safe because `ExclBlockDevInode::write_at` serializes under `io_lock`.
            flag.store(false, Ordering::Release);
        }
        self.transfer_sectors(offset, BlockTransfer::Write(data, dirty_flag))
    }

    /// Count only bytes delivered to the caller or committed by the device.
    /// After a successful prefix, even a failed tail allocation is a short I/O.
    fn transfer_sectors(
        &self,
        offset: u64,
        mut transfer: BlockTransfer<'_>,
    ) -> Result<usize, FsError> {
        let geometry = self.device.geometry().map_err(block_io_error)?;
        let sector_size = geometry.sector_size() as usize;
        let remaining = geometry.capacity_bytes().saturating_sub(offset);
        let len = match &transfer {
            BlockTransfer::Read(buf) => buf.len(),
            BlockTransfer::Write(_, _) if remaining == 0 => return Err(FsError::NoSpace),
            BlockTransfer::Write(data, _) => data.len(),
        }
        .min(remaining as usize);
        let max_bio =
            (self.device.max_sectors_per_bio().max(1) as usize).saturating_mul(sector_size);
        if len == 0 {
            return Ok(0);
        }

        // Serialize writes only. Disable preemption before taking rw_lock so
        // stacked backing swap-in cannot schedule in the middle of an RMW.
        let writing = matches!(transfer, BlockTransfer::Write(..));
        let _preempt = writing.then(kernel_core::scheduler_hook::PreemptDisableGuard::new);
        let _guard = writing.then(|| self.rw_lock.lock());
        let mut sector_buf = mm::AdmittedVec::new(mm::HeapClass::FilesystemIo);
        let mut pos = 0;
        while pos < len {
            let file_offset = offset + pos as u64;
            let sector = file_offset / sector_size as u64;
            let sector_off = (file_offset % sector_size as u64) as usize;
            let available = len - pos;
            let partial = sector_off != 0 || available < sector_size;
            let count = if partial {
                available.min(sector_size - sector_off)
            } else {
                let batch = available.min(max_bio);
                batch - batch % sector_size
            };
            let result = (|| {
                if partial {
                    if sector_buf.is_empty() {
                        sector_buf =
                            mm::AdmittedVec::try_zeroed(mm::HeapClass::FilesystemIo, sector_size)
                                .map_err(|_| FsError::NoMem)?;
                    }
                    // Only reads may sleep. Writes hold rw_lock across the RMW.
                    let read = match transfer {
                        BlockTransfer::Read(_) => {
                            self.device.read_sync_sleepable(sector, &mut sector_buf)
                        }
                        BlockTransfer::Write(..) => self.device.read_sync(sector, &mut sector_buf),
                    }
                    .map_err(block_io_error)?;
                    if read != sector_size {
                        return Err(FsError::Io);
                    }
                }
                match &mut transfer {
                    BlockTransfer::Read(buf) => {
                        let dst = &mut buf[pos..pos + count];
                        if partial {
                            dst.copy_from_slice(&sector_buf[sector_off..sector_off + count]);
                            Ok(count)
                        } else {
                            self.device
                                .read_sync_sleepable(sector, dst)
                                .map_err(block_io_error)
                        }
                    }
                    BlockTransfer::Write(data, dirty_flag) => {
                        let src = &data[pos..pos + count];
                        let bytes = if partial {
                            sector_buf[sector_off..sector_off + count].copy_from_slice(src);
                            sector_buf.as_slice()
                        } else {
                            src
                        };
                        if let Some(flag) = dirty_flag {
                            flag.store(true, Ordering::Release);
                        }
                        let written = self
                            .device
                            .write_sync(sector, bytes)
                            .map_err(block_io_error)?;
                        if written > bytes.len() {
                            return Err(FsError::Io);
                        }
                        Ok(written.saturating_sub(sector_off).min(count))
                    }
                }
            })();
            match result {
                Ok(n) if n == count => pos += n,
                Ok(n) if n > 0 && n < count => return Ok(pos + n),
                _ if pos > 0 => return Ok(pos),
                Err(error) => return Err(error),
                _ => return Err(FsError::Io),
            }
        }
        Ok(pos)
    }

    fn open_exclusive_whole_disk(self: Arc<Self>) -> Result<Arc<dyn Inode>, FsError> {
        let disk_name = self.device.name();
        let _rescan_guard = crate::loopdev::lock_block_rescan();
        let live = block::get_device(disk_name).ok_or(FsError::NoDevice)?;
        if !Arc::ptr_eq(&live, &self.device) {
            return Err(FsError::NoDevice);
        }
        if block::dm::GLOBAL_DM_REGISTRY
            .lock()
            .is_disk_tree_referenced(disk_name)
        {
            return Err(FsError::Busy);
        }
        let disk_key = Arc::as_ptr(&self.device) as *const () as usize;
        if has_overlapping_raw_writer(disk_key, 0) {
            return Err(FsError::Busy);
        }
        let mount_lease = crate::ext2::BlockMountLease::acquire(disk_key)?;

        let all_names = block::list_devices().map_err(|_| FsError::Io)?;
        let mut held_children: Vec<Arc<dyn BlockDevice>> = Vec::new();
        let cancel_held = |children: &[Arc<dyn BlockDevice>]| {
            for prev in children {
                if let Some(p) = prev.as_partition_device() {
                    p.cancel_retire();
                }
            }
        };
        for name in all_names {
            if let Some(dev) = block::get_device(&name) {
                if dev.parent_name() == Some(disk_name) {
                    if let Some(part) = dev.as_partition_device() {
                        if !Arc::ptr_eq(part.parent(), &self.device) {
                            continue;
                        }
                        if held_children.try_reserve(1).is_err() {
                            cancel_held(&held_children);
                            return Err(FsError::NoMem);
                        }
                        if part.try_begin_retire().is_err() {
                            cancel_held(&held_children);
                            return Err(FsError::Busy);
                        }
                    } else if held_children.try_reserve(1).is_err() {
                        cancel_held(&held_children);
                        return Err(FsError::NoMem);
                    }
                    // lint-fallible: PREALLOCATED(try_reserve(1) above)
                    held_children.push(dev);
                }
            }
        }

        let opened = Arc::try_new(ExclBlockDevInode {
            inner: Arc::clone(&self),
            _mount_lease: mount_lease,
            disk_key,
            whole_disk: true,
            dirty_since_rescan: AtomicBool::new(false),
            io_lock: Mutex::new(()),
            held_children: Mutex::new(held_children),
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(opened)
    }

    fn open_lazy_writable_loop_dev(self: Arc<Self>) -> Result<Arc<dyn Inode>, FsError> {
        let dev_key = Arc::as_ptr(&self.device) as *const () as usize;
        let opened = Arc::try_new(WritableBlockDevInode {
            inner: Arc::clone(&self),
            dev_key,
            parent_key: 0,
            holds_part_ref: false,
            raw_writer_claimed: AtomicBool::new(false),
            io_lock: Mutex::new(()),
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(opened)
    }

    fn open_writable_block_dev(self: Arc<Self>) -> Result<Arc<dyn Inode>, FsError> {
        let _rescan_guard = crate::loopdev::lock_block_rescan();
        let dev_key = Arc::as_ptr(&self.device) as *const () as usize;
        let parent_key = self
            .device
            .parent_name()
            .and_then(block::get_device)
            .map(|p| Arc::as_ptr(&p) as *const () as usize)
            .unwrap_or(0);
        let holds_part_ref = if let Some(part) = self.device.as_partition_device() {
            part.inc_open_holders().map_err(|e| match e {
                block::BlockError::Offline => FsError::NoDevice,
                _ => FsError::Busy,
            })?;
            true
        } else {
            false
        };
        // Atomically check ACTIVE_BLOCK_MOUNTS and record RAW_BLOCK_WRITERS
        // under the same table lock used by `BlockMountLease::acquire_inner`
        // so mounts, `O_EXCL` opens, and raw writers can never race in any order.
        let slot_res = crate::ext2::BlockMountLease::with_table_lock(|slots| {
            let conflict = slots.iter().any(|&(ek, ep)| {
                ek != 0
                    && (ek == dev_key
                        || (parent_key != 0 && ek == parent_key)
                        || (ep != 0 && ep == dev_key))
            });
            if conflict {
                return Err(FsError::Busy);
            }
            acquire_raw_writer_slot(dev_key, parent_key)
        });
        if let Err(err) = slot_res {
            if holds_part_ref {
                if let Some(part) = self.device.as_partition_device() {
                    part.dec_open_holders();
                }
            }
            return Err(err);
        }
        // On OOM, `Arc::try_new` drops `WritableBlockDevInode`, releasing both
        // the writer slot and partition holder reference.
        let opened = Arc::try_new(WritableBlockDevInode {
            inner: Arc::clone(&self),
            dev_key,
            parent_key,
            holds_part_ref,
            raw_writer_claimed: AtomicBool::new(true),
            io_lock: Mutex::new(()),
        })
        .map_err(|_| FsError::NoMem)?;
        Ok(opened)
    }
}

impl Inode for BlockDevInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let geometry = self.device.geometry().map_err(block_io_error)?;
        let minor = self
            .device
            .dev_minor_override()
            .or_else(|| block::get_device_minor(self.device.name()))
            .unwrap_or(self.minor);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::block_device(0o660),
            nlink: if self.unlinked.load(Ordering::Acquire) {
                0
            } else {
                1
            },
            uid: 0,
            gid: 6, // disk group
            rdev: make_dev(self.device.dev_major(), minor),
            size: geometry.capacity_bytes(),
            blksize: geometry.sector_size(),
            blocks: geometry.stat_blocks(),
            atime: TimeSpec::now(),
            mtime: TimeSpec::now(),
            ctime: TimeSpec::now(),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let (prepared, loop_guard) = if !flags.is_path() {
            if flags.is_writable() && self.device.is_read_only() {
                return Err(FsError::ReadOnly);
            }
            let prepared = prepared.try_reserve_extra()?;
            let guard = crate::loopdev::acquire_loop_open_guard(&self.device);
            (prepared, guard)
        } else {
            (prepared, None)
        };
        if let Some(guard) = loop_guard {
            // Loop `O_EXCL` and writable opens acquire the same persistent
            // whole-disk `ExclBlockDevInode` / `WritableBlockDevInode` claims as
            // non-loop disks so concurrent DM table loads, mounts, `O_EXCL` opens,
            // and raw writers enforce symmetric mutual exclusion for the full
            // open lifetime. Because `FileHandle.inode` drops strictly before
            // `FileHandle.offset` (which owns `LoopOpenGuard`), closing the
            // descriptor releases the lease / writer slot before
            // `LoopOpenGuard::drop` evaluates autoclear.
            let inode: Arc<dyn Inode> = if flags.is_exclusive() {
                self.open_exclusive_whole_disk()?
            } else if flags.is_writable() {
                self.open_lazy_writable_loop_dev()?
            } else {
                self
            };
            return prepared.finalize_loop_dev(inode, flags, guard);
        }
        if !flags.is_path() {
            if let Some(dm) = self.device.as_dm_device() {
                dm.inc_open_holders().map_err(|_| FsError::Busy)?;
                // On OOM, `Arc::try_new` drops `DmOpenBlockDevInode`, whose `Drop`
                // releases the single acquired open-holder reference.
                let opened = Arc::try_new(DmOpenBlockDevInode {
                    inner: Arc::clone(&self),
                })
                .map_err(|_| FsError::NoMem)?;
                let inode: Arc<dyn Inode> = opened;
                return Ok(prepared.finalize(inode, flags, true));
            }
            if flags.is_exclusive() {
                if self.device.parent_name().is_none() {
                    let inode = self.open_exclusive_whole_disk()?;
                    return Ok(prepared.finalize(inode, flags, true));
                } else {
                    let _rescan_guard = crate::loopdev::lock_block_rescan();
                    {
                        let dm_reg = block::dm::GLOBAL_DM_REGISTRY.lock();
                        if dm_reg.is_device_referenced(self.device.name())
                            || self
                                .device
                                .parent_name()
                                .is_some_and(|p| dm_reg.is_device_referenced(p))
                        {
                            return Err(FsError::Busy);
                        }
                    }
                    let part_key = Arc::as_ptr(&self.device) as *const () as usize;
                    let parent_key = self
                        .device
                        .parent_name()
                        .and_then(block::get_device)
                        .map(|p| Arc::as_ptr(&p) as *const () as usize)
                        .unwrap_or(0);
                    if has_overlapping_raw_writer(part_key, parent_key) {
                        return Err(FsError::Busy);
                    }
                    let mount_lease = crate::ext2::BlockMountLease::acquire_for_device_locked(
                        &self.device,
                        part_key,
                        parent_key,
                    )?;
                    let opened = Arc::try_new(ExclBlockDevInode {
                        inner: Arc::clone(&self),
                        _mount_lease: mount_lease,
                        disk_key: part_key,
                        whole_disk: false,
                        dirty_since_rescan: AtomicBool::new(false),
                        io_lock: Mutex::new(()),
                        held_children: Mutex::new(Vec::new()),
                    })
                    .map_err(|_| FsError::NoMem)?;
                    let inode: Arc<dyn Inode> = opened;
                    return Ok(prepared.finalize(inode, flags, true));
                }
            }
            if flags.is_writable() {
                let inode = self.open_writable_block_dev()?;
                return Ok(prepared.finalize(inode, flags, true));
            }
            if let Some(part) = self.device.as_partition_device() {
                part.inc_open_holders().map_err(|e| match e {
                    block::BlockError::Offline => FsError::NoDevice,
                    _ => FsError::Busy,
                })?;
                // On OOM, `Arc::try_new` drops `PartitionOpenBlockDevInode`, whose
                // `Drop` releases the single acquired open-holder reference.
                let opened = Arc::try_new(PartitionOpenBlockDevInode {
                    inner: Arc::clone(&self),
                })
                .map_err(|_| FsError::NoMem)?;
                let inode: Arc<dyn Inode> = opened;
                return Ok(prepared.finalize(inode, flags, true));
            }
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if let Some(res) = self.device.read_bytes_at(offset, buf) {
            return res.map_err(block_io_error);
        }
        self.transfer_sectors(offset, BlockTransfer::Read(buf))
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.write_at_inner(offset, data, None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Issue a block-driver flush barrier for `fsync(2)` on a live `devfs` block
/// device node, honoring [`block::DurabilityGuarantee`] just like `Fat32Fs::sync`.
/// Returns `None` for non-block-device handles.
pub(crate) fn fsync_block_dev_inode(inode: &dyn Inode) -> Option<Result<(), FsError>> {
    let device = block_device_from_inode(inode)?;
    let res = match device.durability() {
        block::DurabilityGuarantee::WriteThrough => Ok(()),
        block::DurabilityGuarantee::FlushBarrier => match device.flush_sleepable() {
            Ok(()) => Ok(()),
            Err(block::BlockError::NoMem) => Err(FsError::NoMem),
            Err(block::BlockError::ReadOnly) => Err(FsError::ReadOnly),
            Err(block::BlockError::NotSupported) => Err(FsError::NotSupported),
            Err(block::BlockError::Suspended) => Err(FsError::Busy),
            Err(_) => Err(FsError::Io),
        },
        block::DurabilityGuarantee::Unsupported => Err(FsError::NotSupported),
    };
    Some(res)
}

#[cfg(test)]
pub(crate) mod block_geometry_tests {
    use super::*;
    use block::{Bio, BlockError, BlockGeometry};

    pub(crate) struct GeometryDevice {
        sector_size: u32,
        sectors: u64,
        bytes: Mutex<Vec<u8>>,
        calls: Mutex<Vec<(bool, u64, usize)>>,
        read_only: bool,
    }

    impl GeometryDevice {
        fn new(bytes: Vec<u8>, read_only: bool) -> Self {
            let geometry = BlockGeometry::from_virtio((bytes.len() / 512) as u64, 4096).unwrap();
            Self {
                sector_size: geometry.sector_size(),
                sectors: geometry.capacity_sectors(),
                bytes: Mutex::new(bytes),
                calls: Mutex::new(Vec::new()),
                read_only,
            }
        }
    }

    impl BlockDevice for GeometryDevice {
        fn name(&self) -> &str {
            "geometry-test"
        }
        fn sector_size(&self) -> u32 {
            self.sector_size
        }
        fn capacity_sectors(&self) -> u64 {
            self.sectors
        }
        fn is_read_only(&self) -> bool {
            self.read_only
        }
        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            // lint-fallible: INFALLIBLE-OK(test fixture recorder; OOM fails the hosted test)
            self.calls.lock().push((false, sector, buf.len()));
            let start = self.geometry()?.request_start(sector, buf.len())? as usize;
            let bytes = self.bytes.lock();
            buf.copy_from_slice(
                bytes
                    .get(start..start + buf.len())
                    .ok_or(BlockError::Invalid)?,
            );
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            // lint-fallible: INFALLIBLE-OK(test fixture recorder; OOM fails the hosted test)
            self.calls.lock().push((true, sector, buf.len()));
            if self.read_only {
                return Err(BlockError::ReadOnly);
            }
            let start = self.geometry()?.request_start(sector, buf.len())? as usize;
            self.bytes
                .lock()
                .get_mut(start..start + buf.len())
                .ok_or(BlockError::Invalid)?
                .copy_from_slice(buf);
            Ok(buf.len())
        }
    }

    fn inode(device: Arc<dyn BlockDevice>) -> BlockDevInode {
        let charge = try_reserve_heap(HeapClass::Vfs, 0)
            .unwrap()
            .commit()
            .unwrap();
        BlockDevInode::new(1, 100, 0, device, charge)
    }

    #[test]
    fn issue_910_block_read_only_opens_and_device_errors() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = DevFs::new();
        let mut device_inode = inode(Arc::new(GeometryDevice::new(alloc::vec![0; 4096], true)));
        device_inode.fs_id = fs.fs_id();
        let ro = Arc::new(device_inode);
        let open = |flags| {
            ro.clone().open(
                OpenFlags::new(flags),
                PreparedFileHandle::try_new()
                    .unwrap()
                    .bind_filesystem(fs.clone()),
            )
        };
        assert_eq!(open(OpenFlags::O_WRONLY).err(), Some(FsError::ReadOnly));
        assert_eq!(
            open(OpenFlags::O_RDWR | OpenFlags::O_EXCL).err(),
            Some(FsError::ReadOnly)
        );
        assert!(open(OpenFlags::O_RDONLY).is_ok());
        assert!(open(OpenFlags::O_PATH | OpenFlags::O_WRONLY).is_ok());
        assert_eq!(ro.write_at(0, &[1; 4096]), Err(FsError::ReadOnly));
        assert_eq!(ro.write_at(5, &[1]), Err(FsError::ReadOnly));
        for (error, expected) in [
            (BlockError::ReadOnly, FsError::ReadOnly),
            (BlockError::NoMem, FsError::NoMem),
            (BlockError::Busy, FsError::Busy),
            (BlockError::Suspended, FsError::Busy),
            (BlockError::PermissionDenied, FsError::PermDenied),
            (BlockError::Invalid, FsError::Invalid),
            (BlockError::MediaError, FsError::Io),
        ] {
            assert_eq!(block_io_error(error), expected);
        }
    }

    #[test]
    fn issue_910_block_write_bytes_at_eof_preserves_enospc() {
        struct DirectEofDevice;
        impl block::BlockDevice for DirectEofDevice {
            fn name(&self) -> &str {
                "direct-eof"
            }
            fn capacity_sectors(&self) -> u64 {
                1
            }
            fn geometry(&self) -> Result<block::BlockGeometry, block::BlockError> {
                block::BlockGeometry::from_logical(512, 1)
            }
            fn submit_bio(&self, _bio: block::Bio) -> Result<(), block::BlockError> {
                Err(block::BlockError::NotSupported)
            }
            fn write_bytes_at(
                &self,
                offset: u64,
                data: &[u8],
            ) -> Option<Result<usize, block::BlockError>> {
                if offset >= 512 && !data.is_empty() {
                    Some(Err(block::BlockError::TooLarge))
                } else {
                    Some(Ok(data.len()))
                }
            }
        }
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let file = inode(Arc::try_new(DirectEofDevice).unwrap());
        assert_eq!(file.write_at(512, &[1]), Err(FsError::NoSpace));
        assert_eq!(file.write_at(0, &[1, 2]), Ok(2));
    }

    #[test]
    fn issue_910_block_later_failures_return_only_the_transferred_prefix() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // The second sector is addressable but has no backing bytes.
        let mut dev = GeometryDevice::new(alloc::vec![0x31; 4096], false);
        dev.sectors = 2;
        let dev = Arc::new(dev);
        let file = inode(dev.clone());
        let mut buf = [0xaa; 4097];
        assert_eq!(file.read_at(0, &mut buf), Ok(4096));
        assert_eq!(&buf[..4096], &[0x31; 4096]);
        assert_eq!(buf[4096], 0xaa);
        assert_eq!(file.write_at(0, &[0x22; 4097]), Ok(4096));
        assert_eq!(file.write_at(4095, &[0x55; 4097]), Ok(1));
        assert_eq!(dev.bytes.lock()[4095], 0x55);
        assert_eq!(file.read_at(4095, &mut buf), Ok(1));
        assert_eq!(buf[0], 0x55);
        assert_eq!(file.read_at(4096, &mut buf), Err(FsError::Invalid));
        assert_eq!(file.write_at(4096, &[1; 4096]), Err(FsError::Invalid));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn issue_910_block_aligned_io_avoids_scratch_and_tail_oom_keeps_progress() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let dev = Arc::new(GeometryDevice::new(alloc::vec![0; 8192], false));
        // Exclude the fixture's own recorder from the allocation probe.
        dev.calls.lock().try_reserve(8).unwrap();
        let file = inode(dev);
        let mut buf = [0; 4097];
        // Initialize the hosted thread's preemption state outside the probe.
        assert_eq!(file.write_at(0, &[0; 4096]), Ok(4096));
        assert_eq!(file.read_at(0, &mut buf[..4096]), Ok(4096));
        crate::allocation_probe::begin_counting();
        let written = file.write_at(0, &[0x33; 4096]);
        let read = file.read_at(0, &mut buf[..4096]);
        let allocations = crate::allocation_probe::end_counting();
        assert_eq!((written, read, allocations), (Ok(4096), Ok(4096), 0));
        assert_eq!(buf[0], 0x33);

        crate::allocation_probe::fail_allocations_from(0);
        let written = file.write_at(0, &[0x44; 4097]);
        let read = file.read_at(0, &mut buf);
        let head = file.write_at(1, &[0x55]);
        assert!(crate::allocation_probe::finish_failure());
        assert_eq!(
            (written, read, head),
            (Ok(4096), Ok(4096), Err(FsError::NoMem))
        );
        assert_eq!(buf[0], 0x44);
        assert_eq!(buf[4096], 0);
    }

    #[test]
    fn block_inode_4k_stat_eof_and_last_sector_round_trip() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let device = Arc::new(GeometryDevice::new(alloc::vec![0; 16 * 4096], false));
        let inode = inode(device.clone());
        let stat = inode.stat().unwrap();
        assert_eq!((stat.size, stat.blksize, stat.blocks), (65536, 4096, 128));
        let mut output = [0u8; 4096];
        assert_eq!(inode.write_at(15 * 4096, &[0x71; 4096]), Ok(4096));
        assert_eq!(inode.read_at(15 * 4096, &mut output), Ok(4096));
        assert_eq!(output, [0x71; 4096]);
        assert_eq!(
            device.calls.lock().as_slice(),
            &[(true, 15, 4096), (false, 15, 4096)]
        );
        assert_eq!(inode.read_at(65536, &mut output), Ok(0));
        assert_eq!(inode.write_at(65536, &[1]), Err(FsError::NoSpace));
        assert_eq!(device.calls.lock().len(), 2);
        assert_eq!(inode.write_at(65535, &[0x33, 0x44]), Ok(1));
        let mut tail = [0xff; 2];
        assert_eq!(inode.read_at(65535, &mut tail), Ok(1));
        assert_eq!(tail, [0x33, 0xff]);
        assert_eq!(device.bytes.lock()[65534], 0x71);
    }

    #[test]
    fn block_inode_rejects_invalid_geometry_before_device_access() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        for (sector_size, sectors) in [(0, 1), (513, 1), (4096, u64::MAX)] {
            let device = Arc::new(GeometryDevice {
                sector_size,
                sectors,
                bytes: Mutex::new(Vec::new()),
                calls: Mutex::new(Vec::new()),
                read_only: false,
            });
            let inode = inode(device.clone());
            assert!(matches!(inode.stat(), Err(FsError::Invalid)));
            assert_eq!(inode.read_at(0, &mut [0; 1]), Err(FsError::Invalid));
            assert_eq!(inode.write_at(0, &[1]), Err(FsError::Invalid));
            assert!(device.calls.lock().is_empty());
        }
    }

    fn put32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn ext2_geometry_image() -> Vec<u8> {
        use crate::ext2::{Ext2GroupDesc, Ext2InodeRaw, Ext2Superblock};
        use core::mem::offset_of;
        // lint-fallible: BOUNDED(fixed 64 KiB hosted Ext2 fixture; no runtime caller)
        let mut image = alloc::vec![0u8; 16 * 4096];
        for (offset, value) in [
            (offset_of!(Ext2Superblock, inodes_count), 16),
            (offset_of!(Ext2Superblock, blocks_count), 16),
            (offset_of!(Ext2Superblock, free_blocks_count), 10),
            (offset_of!(Ext2Superblock, free_inodes_count), 15),
            (offset_of!(Ext2Superblock, log_block_size), 2),
            (offset_of!(Ext2Superblock, blocks_per_group), 16),
            (offset_of!(Ext2Superblock, frags_per_group), 16),
            (offset_of!(Ext2Superblock, inodes_per_group), 16),
            (offset_of!(Ext2Superblock, rev_level), 1),
            (offset_of!(Ext2Superblock, first_ino), 11),
            (offset_of!(Ext2Superblock, feature_incompat), 2),
            (offset_of!(Ext2Superblock, feature_ro_compat), 1),
        ] {
            put32(&mut image, 1024 + offset, value);
        }
        put16(&mut image, 1024 + offset_of!(Ext2Superblock, magic), 0xef53);
        put16(&mut image, 1024 + offset_of!(Ext2Superblock, state), 1);
        put16(
            &mut image,
            1024 + offset_of!(Ext2Superblock, inode_size),
            128,
        );
        for (offset, value) in [
            (offset_of!(Ext2GroupDesc, block_bitmap), 2),
            (offset_of!(Ext2GroupDesc, inode_bitmap), 3),
            (offset_of!(Ext2GroupDesc, inode_table), 4),
        ] {
            put32(&mut image, 4096 + offset, value);
        }
        put16(
            &mut image,
            4096 + offset_of!(Ext2GroupDesc, free_blocks_count),
            10,
        );
        put16(
            &mut image,
            4096 + offset_of!(Ext2GroupDesc, free_inodes_count),
            15,
        );
        put16(
            &mut image,
            4096 + offset_of!(Ext2GroupDesc, used_dirs_count),
            1,
        );
        image[2 * 4096] = 0x3f; // super/BGDT/bitmaps/inode table/root directory
        image[3 * 4096] = 2; // root inode 2
        let root = 4 * 4096 + 128;
        put16(&mut image, root + offset_of!(Ext2InodeRaw, mode), 0o040755);
        put16(&mut image, root + offset_of!(Ext2InodeRaw, links_count), 2);
        put32(&mut image, root + offset_of!(Ext2InodeRaw, size_lo), 4096);
        put32(&mut image, root + offset_of!(Ext2InodeRaw, blocks_lo), 8);
        put32(&mut image, root + offset_of!(Ext2InodeRaw, block), 5);
        let dir = &mut image[5 * 4096..6 * 4096];
        put32(dir, 0, 2);
        put16(dir, 4, 12);
        dir[6] = 1;
        dir[7] = 2;
        dir[8] = b'.';
        put32(dir, 12, 2);
        put16(dir, 16, 4084);
        dir[18] = 2;
        dir[19] = 2;
        dir[20..22].copy_from_slice(b"..");
        image
    }

    /// Reuse the real 4K Ext2 memory image/device, adding one empty regular file.
    /// Empty read still upgrades Ext2Inode's Weak<Ext2Fs> before checking EOF.
    pub(crate) fn namespace_fixture(
    ) -> (Arc<crate::ext2::Ext2Fs>, alloc::sync::Weak<GeometryDevice>) {
        use crate::ext2::{Ext2GroupDesc, Ext2InodeRaw, Ext2Superblock};
        use core::mem::offset_of;
        let mut image = ext2_geometry_image();
        put32(
            &mut image,
            1024 + offset_of!(Ext2Superblock, free_inodes_count),
            14,
        );
        put16(
            &mut image,
            4096 + offset_of!(Ext2GroupDesc, free_inodes_count),
            14,
        );
        image[3 * 4096] |= 1 << 2; // inode 3
        let file = 4 * 4096 + 2 * 128;
        put16(&mut image, file + offset_of!(Ext2InodeRaw, mode), 0o100644);
        put16(&mut image, file + offset_of!(Ext2InodeRaw, links_count), 1);
        let directory = &mut image[5 * 4096..6 * 4096];
        put16(directory, 16, 12); // shorten '..' to leave the final record
        put32(directory, 24, 3);
        put16(directory, 28, 4096 - 24);
        directory[30] = 4;
        directory[31] = 1;
        directory[32..36].copy_from_slice(b"held");
        let device = Arc::try_new(GeometryDevice::new(image, true)).unwrap();
        let weak = Arc::downgrade(&device);
        let fs = crate::ext2::Ext2Fs::mount(device).unwrap();
        (fs, weak)
    }

    impl GeometryDevice {
        pub(crate) fn read_count(&self) -> usize {
            self.calls
                .lock()
                .iter()
                .filter(|(write, _, _)| !write)
                .count()
        }
    }

    #[test]
    fn ext2_4k_mount_reads_superblock_and_rejects_oversized_geometry() {
        use crate::ext2::{Ext2Fs, Ext2Superblock};
        use core::mem::offset_of;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let image = ext2_geometry_image();
        // lint-fallible: INFALLIBLE-OK(single hosted fixture device; OOM fails the test)
        let device = Arc::new(GeometryDevice::new(image, true));
        let fs = Ext2Fs::mount(device.clone()).expect("valid 4K ext2 geometry");
        assert_eq!(fs.root_inode().readdir(0).unwrap().unwrap().1.name, ".");
        assert_eq!(
            &device.calls.lock()[..2],
            &[(false, 0, 4096), (false, 1, 4096)]
        );
        drop(fs);
        device.calls.lock().clear();
        put32(
            &mut device.bytes.lock(),
            1024 + offset_of!(Ext2Superblock, blocks_count),
            17,
        );
        assert!(matches!(
            Ext2Fs::mount(device.clone()),
            Err(FsError::Invalid)
        ));
        assert_eq!(device.calls.lock().as_slice(), &[(false, 0, 4096)]);
    }

    #[test]
    fn devfs_exposes_tty_urandom_and_random_with_linux_rdev() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devfs = DevFs::new();
        let root = devfs.root_inode();

        let tty = devfs.lookup(&root, "tty").expect("/dev/tty exists");
        let tty_st = tty.stat().expect("/dev/tty stat");
        assert!(tty_st.mode.is_char_device());
        assert_eq!(tty_st.mode.perm, 0o666);
        assert_eq!(tty_st.rdev, make_dev(5, 0));

        let urandom = devfs.lookup(&root, "urandom").expect("/dev/urandom exists");
        let urandom_st = urandom.stat().expect("/dev/urandom stat");
        assert!(urandom_st.mode.is_char_device());
        assert_eq!(urandom_st.mode.perm, 0o666);
        assert_eq!(urandom_st.rdev, make_dev(1, 9));

        let random = devfs.lookup(&root, "random").expect("/dev/random exists");
        let random_st = random.stat().expect("/dev/random stat");
        assert!(random_st.mode.is_char_device());
        assert_eq!(random_st.mode.perm, 0o666);
        assert_eq!(random_st.rdev, make_dev(1, 8));
    }

    #[test]
    fn devfs_urandom_produces_random_bytes_and_accepts_writes() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devfs = DevFs::new();
        let root = devfs.root_inode();
        let urandom = devfs.lookup(&root, "urandom").expect("/dev/urandom");

        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        assert_eq!(urandom.read_at(0, &mut a), Ok(32));
        assert_eq!(urandom.read_at(0, &mut b), Ok(32));
        assert!(a.iter().any(|&x| x != 0), "urandom output must be non-zero");
        assert_ne!(a, b, "consecutive 32-byte urandom reads must differ");
        assert_eq!(urandom.read_at(0, &mut []), Ok(0));
        assert_eq!(urandom.write_at(0, b"entropy"), Ok(7));
    }

    #[test]
    fn devfs_tty_open_fails_enxio_without_controlling_terminal() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devfs = DevFs::new();
        let root = devfs.root_inode();
        let tty = devfs.lookup(&root, "tty").expect("/dev/tty");

        // Hosted test has no current process with a controlling terminal -> ENXIO.
        let prepared = PreparedFileHandle::try_new()
            .expect("prepared handle")
            .bind_filesystem(devfs.clone());
        let err = tty
            .clone()
            .open(OpenFlags::new(OpenFlags::O_RDWR), prepared)
            .err()
            .expect("/dev/tty open without ctty must fail");
        assert_eq!(err, FsError::NoDevice);
        assert_eq!(err.to_errno(), -6);

        // O_PATH still succeeds for path-only descriptors.
        let prepared_path = PreparedFileHandle::try_new()
            .expect("prepared handle")
            .bind_filesystem(devfs);
        assert!(tty
            .open(OpenFlags::new(OpenFlags::O_PATH), prepared_path)
            .is_ok());
    }

    #[test]
    fn devfs_exposes_graphics_input_audio_vsock_dm_rtc_watchdog_and_shm() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devfs = DevFs::new();
        let root = devfs.root_inode();

        // /dev/fb0 (29:0) & /dev/dri/card0 (226:0)
        let fb0 = devfs.lookup(&root, "fb0").expect("/dev/fb0");
        assert!(fb0.stat().unwrap().mode.is_char_device());
        assert_eq!(fb0.stat().unwrap().rdev, make_dev(29, 0));
        assert!(fb0.is_mmap_capable());

        let dri = devfs.lookup(&root, "dri").expect("/dev/dri");
        let card0 = devfs.lookup(&dri, "card0").expect("/dev/dri/card0");
        assert_eq!(card0.stat().unwrap().rdev, make_dev(226, 0));
        assert!(card0.is_mmap_capable());

        // /dev/input/{event0,event1,mice}
        let input = devfs.lookup(&root, "input").expect("/dev/input");
        assert_eq!(
            devfs.lookup(&input, "event1").unwrap().stat().unwrap().rdev,
            make_dev(13, 65)
        );
        assert_eq!(
            devfs.lookup(&input, "mice").unwrap().stat().unwrap().rdev,
            make_dev(13, 63)
        );

        // /dev/dsp (14:3) & /dev/snd/{controlC0,pcmC0D0p}
        assert_eq!(
            devfs.lookup(&root, "dsp").unwrap().stat().unwrap().rdev,
            make_dev(14, 3)
        );
        let snd = devfs.lookup(&root, "snd").expect("/dev/snd");
        assert_eq!(
            devfs
                .lookup(&snd, "controlC0")
                .unwrap()
                .stat()
                .unwrap()
                .rdev,
            make_dev(116, 0)
        );
        assert_eq!(
            devfs.lookup(&snd, "pcmC0D0p").unwrap().stat().unwrap().rdev,
            make_dev(116, 16)
        );

        // /dev/vsock (10:241), /dev/mapper/control (10:236), /dev/rtc0 (254:0), /dev/watchdog (10:130)
        assert_eq!(
            devfs.lookup(&root, "vsock").unwrap().stat().unwrap().rdev,
            make_dev(10, 241)
        );
        let mapper = devfs.lookup(&root, "mapper").expect("/dev/mapper");
        assert_eq!(
            devfs
                .lookup(&mapper, "control")
                .unwrap()
                .stat()
                .unwrap()
                .rdev,
            make_dev(10, 236)
        );
        assert_eq!(
            devfs.lookup(&root, "rtc0").unwrap().stat().unwrap().rdev,
            make_dev(254, 0)
        );
        assert_eq!(
            devfs
                .lookup(&root, "watchdog")
                .unwrap()
                .stat()
                .unwrap()
                .rdev,
            make_dev(10, 130)
        );

        // /dev/shm mountpoint directory and /dev/tty0 (4:0)
        let shm = devfs.lookup(&root, "shm").expect("/dev/shm");
        assert!(shm.stat().unwrap().mode.is_dir());
        let tty0 = devfs.lookup(&root, "tty0").expect("/dev/tty0");
        assert_eq!(tty0.stat().unwrap().rdev, make_dev(4, 0));
    }

    #[test]
    fn dev_fd_special_target_rebinds_unmounted_memfd_without_fs_id_mismatch() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let devfs = DevFs::new();
        let memfd_fs = crate::ramfs::RamFs::try_new().expect("create memfd ramfs");
        let memfd_inode = memfd_fs
            .create_memfd_inode(true, false, 0, 0)
            .expect("create memfd inode");
        let payload = b"nilix-memfd-reopen-test";
        assert_eq!(
            memfd_inode.write_at(0, payload).expect("write memfd"),
            payload.len()
        );

        let memfd_fs_dyn: Arc<dyn FileSystem> = Arc::clone(&memfd_fs) as Arc<dyn FileSystem>;
        let initial_prepared = PreparedFileHandle::try_new()
            .expect("prepare initial handle")
            .bind_filesystem(memfd_fs_dyn);
        let memfd_fd = Arc::clone(&memfd_inode)
            .open(OpenFlags::new(OpenFlags::O_RDWR), initial_prepared)
            .expect("open initial memfd handle");

        let wrapped =
            wrap_fd_special_target(devfs.fs_id(), 9001, memfd_fd).expect("wrap unmounted memfd");
        let special_inode = match wrapped {
            DevFdMagicTarget::Special(inode) => inode,
            DevFdMagicTarget::VfsPath { .. } => panic!("unmounted memfd must stay Special"),
        };

        let special_ref = special_inode
            .as_any()
            .downcast_ref::<DevFdSpecialTargetInode>()
            .expect("must stay wrapped in DevFdSpecialTargetInode");
        let backing = special_ref
            .unmounted_regular_inode()
            .expect("must expose backing unmounted regular inode");
        assert_eq!(backing.fs_id(), memfd_fs.fs_id());
        assert_eq!(backing.ino(), memfd_inode.ino());

        let mut direct_buf = [0u8; 32];
        let n = special_inode
            .read_at(0, &mut direct_buf)
            .expect("read_at through special target");
        assert_eq!(&direct_buf[..n], payload);

        // Reopen with a PreparedFileHandle initially bound to devfs (simulating
        // open("/dev/fd/N") or open("/proc/self/fd/N")); must rebind to memfd's
        // RamFs lifetime owner without panicking on fs_id mismatch.
        let reopen_prepared = PreparedFileHandle::try_new()
            .expect("prepare reopen handle")
            .bind_filesystem(devfs);
        let reopened = special_inode
            .open(OpenFlags::new(OpenFlags::O_RDONLY), reopen_prepared)
            .expect("reopen memfd via DevFdSpecialTargetInode");
        let reopened_fh = reopened
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("reopened FileHandle");
        assert_eq!(reopened_fh.inode.fs_id(), memfd_fs.fs_id());
        let mut read_buf = [0u8; 32];
        let read_n = reopened_fh
            .read(&mut read_buf)
            .expect("read reopened memfd");
        assert_eq!(&read_buf[..read_n], payload);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test verifying #542 Landlock rejection of synthetic /dev/fd wrappers)
    fn landlock_rejects_synthetic_devfd_wrapper_inodes() {
        use kernel_core::process::FileOps;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let devfs = DevFs::new();
        let memfd_fs = crate::ramfs::RamFs::try_new().expect("create memfd ramfs");
        let memfd_inode = memfd_fs
            .create_memfd_inode(true, false, 0, 0)
            .expect("create memfd inode");
        let memfd_fs_dyn: Arc<dyn FileSystem> = Arc::clone(&memfd_fs) as Arc<dyn FileSystem>;
        let memfd_fd = Arc::clone(&memfd_inode)
            .open(
                OpenFlags::new(OpenFlags::O_RDWR),
                PreparedFileHandle::try_new()
                    .expect("prepare memfd handle")
                    .bind_filesystem(memfd_fs_dyn),
            )
            .expect("open memfd handle");

        let entry_inode: Arc<dyn Inode> = Arc::new(DevFdEntryInode {
            fs_id: devfs.fs_id(),
            ino: 9001,
            fd_num: 3,
        });
        let path_inode: Arc<dyn Inode> = Arc::new(DevFdPathInode {
            fs_id: devfs.fs_id(),
            ino: 9002,
            file_type: crate::FileType::Regular,
            perm: 0o600,
            uid: 0,
            gid: 0,
            size: 0,
        });
        let special_inode: Arc<dyn Inode> =
            match wrap_fd_special_target(devfs.fs_id(), 9003, memfd_fd)
                .expect("wrap unmounted memfd")
            {
                DevFdMagicTarget::Special(inode) => inode,
                DevFdMagicTarget::VfsPath { .. } => panic!("unmounted memfd must stay Special"),
            };

        for (label, inode) in [
            ("DevFdEntryInode", &entry_inode),
            ("DevFdPathInode", &path_inode),
            ("DevFdSpecialTargetInode", &special_inode),
        ] {
            assert_eq!(
                inode.landlock_generation(),
                None,
                "{label} must report landlock_generation() == None"
            );
            let fd = PreparedFileHandle::try_new()
                .expect("prepare wrapper fh")
                .bind_filesystem(devfs.clone())
                .finalize(inode.clone(), OpenFlags::new(OpenFlags::O_RDONLY), true);
            assert_eq!(
                fd.landlock_inode_pin(inode.fs_id(), inode.ino())
                    .map(|_| ()),
                Err(kernel_core::syscall::SyscallError::EBADF),
                "{label} FileHandle::landlock_inode_pin must fail closed with EBADF"
            );
        }
    }
}
