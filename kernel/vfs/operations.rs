use super::*;
use crate::context::OperationContext;
use crate::path::{
    self, FinalLink, Mount, MountView, NamespaceMountTable, Resolution, ResolvedPath,
};
use crate::topology::{self, Retirement};
use core::ops::Deref;
use core::sync::atomic::{AtomicU64, Ordering};
use mm::HeapClass;
use spin::Mutex;

/// One node of a detached mount tree captured by `open_tree(OPEN_TREE_CLONE)`.
struct PinnedMountNode {
    parent_idx: Option<usize>,
    covered_inode: Option<Arc<dyn Inode>>,
    fs: Arc<dyn FileSystem>,
    /// Root inode of this mount (preserves subdirectory/file bind-mount roots
    /// so `open_tree(OPEN_TREE_CLONE)` + `move_mount`/`openat` cannot escape to
    /// the backing filesystem root).
    root_inode: Arc<dyn Inode>,
    fs_state: Arc<crate::path::FsWriteState>,
    source: Option<Arc<crate::path::MountSource>>,
    flags: u64,
    propagation: u32,
    locked: bool,
    idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
}

/// Pinned mount-tree snapshot owned by a detached `MountTreeFile` descriptor.
struct PinnedMountTree {
    nodes: Mutex<mm::AdmittedVec<PinnedMountNode>>,
}

#[inline]
fn fs_type_supports_idmap(fs_type: &str) -> bool {
    matches!(
        fs_type,
        "ramfs"
            | "tmpfs"
            | "ext2"
            | "ext4"
            | "vfat"
            | "fat32"
            | "msdos"
            | "overlay"
            | "fuse"
            | "fuseblk"
            | "virtiofs"
            | "squashfs"
            | "iso9660"
            | "hugetlbfs"
    ) || fs_type.starts_with("fuse.")
}

/// Read-only adapter around a live `BlockDevice` used for `MS_RDONLY` / `-o ro`
/// block-device mounts so the filesystem driver never issues writes or journal
/// upgrades to the underlying device and permits RO-only images.
struct ReadOnlyBlockDevice {
    inner: Arc<dyn block::BlockDevice>,
}

impl block::BlockDevice for ReadOnlyBlockDevice {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn sector_size(&self) -> u32 {
        self.inner.sector_size()
    }
    fn max_sectors_per_bio(&self) -> u32 {
        self.inner.max_sectors_per_bio()
    }
    fn capacity_sectors(&self) -> u64 {
        self.inner.capacity_sectors()
    }
    fn is_read_only(&self) -> bool {
        true
    }
    fn dev_major(&self) -> u32 {
        self.inner.dev_major()
    }
    fn dev_minor_override(&self) -> Option<u32> {
        self.inner.dev_minor_override()
    }
    fn as_dm_device(&self) -> Option<&block::dm::DmDevice> {
        self.inner.as_dm_device()
    }
    fn as_partition_device(&self) -> Option<&block::partition::PartitionBlockDevice> {
        self.inner.as_partition_device()
    }
    fn read_bytes_at(
        &self,
        offset: u64,
        buf: &mut [u8],
    ) -> Option<Result<usize, block::BlockError>> {
        self.inner.read_bytes_at(offset, buf)
    }
    fn write_bytes_at(
        &self,
        _offset: u64,
        _data: &[u8],
    ) -> Option<Result<usize, block::BlockError>> {
        Some(Err(block::BlockError::ReadOnly))
    }
    fn parent_name(&self) -> Option<&str> {
        self.inner.parent_name()
    }
    fn partition_number(&self) -> Option<u32> {
        self.inner.partition_number()
    }
    fn partition_start_lba(&self) -> Option<u64> {
        self.inner.partition_start_lba()
    }
    fn submit_bio(&self, bio: block::Bio) -> Result<(), block::BlockError> {
        if bio.op != block::BioOp::Read {
            return Err(block::BlockError::ReadOnly);
        }
        self.inner.submit_bio(bio)
    }
    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, block::BlockError> {
        self.inner.read_sync(sector, buf)
    }
    fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, block::BlockError> {
        Err(block::BlockError::ReadOnly)
    }
    fn write_batch_sync(&self, _writes: &[(u64, &[u8])]) -> Result<(), block::BlockError> {
        Err(block::BlockError::ReadOnly)
    }
    fn flush(&self) -> Result<(), block::BlockError> {
        Err(block::BlockError::ReadOnly)
    }
}

const OPEN_PATH_CACHE_CPUS: usize = 64;
const OPEN_PATH_CACHE_SLOTS: usize = 4;
const OPEN_PATH_CACHE_MAX_LEN: usize = 64;

struct OpenPathCacheEntry {
    topology_seq: u64,
    view_epoch: u64,
    root_mount_id: u64,
    root_ino: u64,
    uid: u32,
    gid: u32,
    path_len: u8,
    follow: bool,
    all_volatile: bool,
    path: [u8; OPEN_PATH_CACHE_MAX_LEN],
    mount: Arc<Mount>,
    inode: Arc<dyn Inode>,
}

struct OpenPathCacheBank {
    slots: [Option<OpenPathCacheEntry>; OPEN_PATH_CACHE_SLOTS],
    next_evict: usize,
}

impl OpenPathCacheBank {
    const fn new() -> Self {
        Self {
            slots: [const { None }; OPEN_PATH_CACHE_SLOTS],
            next_evict: 0,
        }
    }
}

#[repr(align(64))]
struct PerCpuOpenPathCache {
    bank: Mutex<OpenPathCacheBank>,
}

impl PerCpuOpenPathCache {
    const fn new() -> Self {
        Self {
            bank: Mutex::new(OpenPathCacheBank::new()),
        }
    }
}

static OPEN_PATH_CACHE_DIRTY_MASK: AtomicU64 = AtomicU64::new(0);
static OPEN_PATH_CACHE: [PerCpuOpenPathCache; OPEN_PATH_CACHE_CPUS] =
    [const { PerCpuOpenPathCache::new() }; OPEN_PATH_CACHE_CPUS];

const EXEC_IMAGE_CACHE_SLOTS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ExecCacheKey {
    fs_id: u64,
    dev: u64,
    ino: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

impl ExecCacheKey {
    #[inline]
    fn from_inode_stat(inode: &Arc<dyn Inode>, stat: &Stat) -> Self {
        Self {
            fs_id: inode.fs_id(),
            dev: stat.dev,
            ino: stat.ino,
            size: stat.size,
            mtime_sec: stat.mtime.sec,
            mtime_nsec: stat.mtime.nsec,
            ctime_sec: stat.ctime.sec,
            ctime_nsec: stat.ctime.nsec,
        }
    }
}

struct ExecCacheEntry {
    key: ExecCacheKey,
    image: kernel_core::ExecImage,
    last_use: u64,
}

struct ExecImageCacheState {
    slots: [Option<ExecCacheEntry>; EXEC_IMAGE_CACHE_SLOTS],
    tick: u64,
}

impl ExecImageCacheState {
    const fn new() -> Self {
        Self {
            slots: [const { None }; EXEC_IMAGE_CACHE_SLOTS],
            tick: 0,
        }
    }

    #[inline]
    fn recompute_mask(&self) -> u64 {
        let mut mask = 0u64;
        for entry in self.slots.iter().flatten() {
            mask |= exec_cache_ino_bit(entry.key.ino);
        }
        mask
    }
}

#[inline]
const fn exec_cache_ino_bit(ino: u64) -> u64 {
    1u64 << ((ino.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as u32)
}

static EXEC_CACHE_INO_MASK: AtomicU64 = AtomicU64::new(0);
static EXEC_IMAGE_CACHE: Mutex<ExecImageCacheState> = Mutex::new(ExecImageCacheState::new());

/// Evict any cached immutable executable image matching `ino`.
///
/// Fast path is a single relaxed load + bit test (<1 ns) when `ino` is not cached.
#[inline]
pub(crate) fn invalidate_exec_image_cache_ino(ino: u64) {
    let bit = exec_cache_ino_bit(ino);
    if (EXEC_CACHE_INO_MASK.load(Ordering::Relaxed) & bit) == 0 {
        return;
    }
    invalidate_exec_image_cache_ino_slow(ino);
}

#[cold]
#[inline(never)]
fn invalidate_exec_image_cache_ino_slow(ino: u64) {
    let mut dropped: [Option<ExecCacheEntry>; EXEC_IMAGE_CACHE_SLOTS] =
        [const { None }; EXEC_IMAGE_CACHE_SLOTS];
    let mut drop_count = 0usize;
    {
        let mut cache = EXEC_IMAGE_CACHE.lock();
        let mut changed = false;
        for slot in &mut cache.slots {
            if slot.as_ref().is_some_and(|e| e.key.ino == ino) {
                dropped[drop_count] = slot.take();
                drop_count += 1;
                changed = true;
            }
        }
        if changed {
            EXEC_CACHE_INO_MASK.store(cache.recompute_mask(), Ordering::Release);
        }
    }
    drop(dropped);
}

/// Evict all cached immutable executable images (e.g. on unmount).
pub(crate) fn invalidate_exec_image_cache_all() {
    if EXEC_CACHE_INO_MASK.load(Ordering::Relaxed) == 0 {
        return;
    }
    let drained = {
        let mut cache = EXEC_IMAGE_CACHE.lock();
        EXEC_CACHE_INO_MASK.store(0, Ordering::Release);
        core::mem::replace(&mut cache.slots, [const { None }; EXEC_IMAGE_CACHE_SLOTS])
    };
    drop(drained);
}

fn probe_exec_image_cache(
    key: &ExecCacheKey,
    setid: kernel_core::ExecSetid,
) -> Option<kernel_core::ExecImage> {
    let bit = exec_cache_ino_bit(key.ino);
    if (EXEC_CACHE_INO_MASK.load(Ordering::Acquire) & bit) == 0 {
        return None;
    }
    let mut cache = EXEC_IMAGE_CACHE.lock();
    let tick = cache.tick.wrapping_add(1);
    cache.tick = tick;
    for entry in cache.slots.iter_mut().flatten() {
        if entry.key == *key {
            entry.last_use = tick;
            return entry.image.try_clone_shared_with_setid(setid);
        }
    }
    None
}

fn insert_exec_image_cache(key: ExecCacheKey, image: kernel_core::ExecImage) {
    let evicted = {
        let mut cache = EXEC_IMAGE_CACHE.lock();
        let tick = cache.tick.wrapping_add(1);
        cache.tick = tick;
        let mut target_idx = None;
        let mut oldest_idx = 0usize;
        let mut oldest_tick = u64::MAX;
        for (idx, slot) in cache.slots.iter().enumerate() {
            match slot {
                None => {
                    target_idx = Some(idx);
                    break;
                }
                Some(entry) if entry.key == key => {
                    target_idx = Some(idx);
                    break;
                }
                Some(entry) => {
                    if entry.last_use < oldest_tick {
                        oldest_tick = entry.last_use;
                        oldest_idx = idx;
                    }
                }
            }
        }
        let idx = target_idx.unwrap_or(oldest_idx);
        let old = cache.slots[idx].replace(ExecCacheEntry {
            key,
            image,
            last_use: tick,
        });
        EXEC_CACHE_INO_MASK.store(cache.recompute_mask(), Ordering::Release);
        old
    };
    drop(evicted);
}

/// Minimum regular-file ELF size (64 KiB) to use demand-paged file-backed
/// `PT_LOAD` loading instead of eager full-file frame copy during `execve`.
const DEMAND_ELF_MIN_BYTES: u64 = 64 * 1024;

/// Try to open an eligible mounted regular-file ELF (`>= 64 KiB`) as a
/// demand-paged file-backed `ExecImage`, reading only its leading 4 KiB header
/// prefix up front. Returns `Ok(None)` for small files, non-ELF scripts,
/// userspace-blocking filesystems (FUSE), or files with writable `MAP_SHARED`
/// mappings so the caller falls back to `read_inode_into_exec_image_cached`.
fn try_open_demand_exec_image(
    inode: &Arc<dyn Inode>,
    mount: &Arc<Mount>,
    stat: &Stat,
    setid: kernel_core::ExecSetid,
    max: usize,
) -> Result<Option<kernel_core::ExecImage>, SyscallError> {
    let demand_max = if max >= kernel_core::MAX_EXEC_IMAGE_BYTES {
        max.max(kernel_core::MAX_FILE_BACKED_EXEC_IMAGE_BYTES)
    } else {
        max
    };
    if stat.size > demand_max as u64 {
        return Err(SyscallError::E2BIG);
    }
    if stat.size < DEMAND_ELF_MIN_BYTES
        || mount.fs.is_userspace_blocking()
        || mount.fs.fs_type() == "overlay"
        || setid.setuid.is_some()
        || setid.setgid.is_some()
        || lsm::ima_mode() != lsm::ImaMode::Disabled
        || inode.has_writable_shared_mappings()
    {
        return Ok(None);
    }
    // Acquire Linux `deny_write_access` (`i_writecount < 0`) BEFORE reading
    // the header prefix so no concurrent or subsequent writer/truncator or
    // writable MAP_SHARED mapping can mutate unfaulted pages after execve.
    // Fall back to eager snapshotting if a writable FD is already open (EBUSY)
    // or the filesystem does not implement per-inode write-denial (EOPNOTSUPP).
    let backing = match crate::traits::VfsMmapBacking::try_new_exec_backing(
        Arc::clone(inode),
        Arc::clone(mount),
        stat.size,
    ) {
        Ok(b) => b,
        Err(SyscallError::EBUSY | SyscallError::EOPNOTSUPP | SyscallError::ENOSYS) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let live_stat = inode.stat().map_err(fs_error_to_syscall)?;
    if live_stat.size != stat.size {
        return Ok(None);
    }
    let want = (stat.size as usize).min(4096);
    let mut buf = [0u8; 4096];
    let mut read_total = 0usize;
    while read_total < want {
        let count = inode
            .read_at(read_total as u64, &mut buf[read_total..want])
            .map_err(fs_error_to_syscall)?;
        if count > want - read_total {
            return Err(SyscallError::EIO);
        }
        if count == 0 {
            break;
        }
        read_total += count;
    }
    if read_total < 64 || &buf[..4] != b"\x7fELF" {
        return Ok(None);
    }
    let mut prefix: Vec<u8> = Vec::new();
    prefix
        .try_reserve_exact(read_total)
        .map_err(|_| SyscallError::ENOMEM)?;
    // lint-fallible: PREALLOCATED(try_reserve_exact(read_total))
    prefix.extend_from_slice(&buf[..read_total]);
    Ok(Some(kernel_core::ExecImage::from_file_backing(
        backing,
        stat.size as usize,
        prefix,
        setid,
    )?))
}

fn read_inode_into_exec_image_cached(
    inode: &Arc<dyn Inode>,
    stat: &Stat,
    setid: kernel_core::ExecSetid,
    max: usize,
) -> Result<kernel_core::ExecImage, SyscallError> {
    if stat.size > max as u64 {
        return Err(SyscallError::E2BIG);
    }
    let key = ExecCacheKey::from_inode_stat(inode, stat);
    let cacheable = !inode.has_writable_shared_mappings();
    if cacheable && stat.size <= max as u64 {
        if let Some(hit) = probe_exec_image_cache(&key, setid) {
            return Ok(hit);
        }
    }

    let mut image = kernel_core::ExecImage::new();
    let mut offset = 0u64;
    let mut bytes = [0u8; 4096];
    loop {
        let count = inode
            .read_at(offset, &mut bytes)
            .map_err(fs_error_to_syscall)?;
        if count > bytes.len() {
            return Err(SyscallError::EIO);
        }
        if count == 0 {
            break;
        }
        image.try_append(&bytes[..count], max)?;
        offset += count as u64;
    }
    image.set_setid(setid);

    // Promote paged images into immutable shared page-cache frames so repeat
    // `execve`/`execveat` calls skip file reads, frame copies, and SHA-256 re-hashing.
    // Never cache while any writable `MAP_SHARED` mapping is active (or raced in
    // during the read), and re-check after insertion to pair with `SeqCst`
    // increment + invalidation on writable attach/upgrade.
    if cacheable
        && image.is_paged()
        && image.len() as u64 == stat.size
        && !inode.has_writable_shared_mappings()
    {
        match image.try_into_shared_cacheable() {
            Ok(shared) => {
                if let Some(cache_copy) =
                    shared.try_clone_shared_with_setid(kernel_core::ExecSetid::default())
                {
                    insert_exec_image_cache(key, cache_copy);
                    if inode.has_writable_shared_mappings() {
                        invalidate_exec_image_cache_ino(inode.ino());
                    }
                }
                return Ok(shared);
            }
            Err(Some(unshared)) => return Ok(unshared),
            Err(None) => return Err(SyscallError::ENOMEM),
        }
    }
    Ok(image)
}

#[inline]
fn open_path_cache_cpu() -> usize {
    #[cfg(target_os = "none")]
    {
        kernel_core::current_cpu_id()
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

/// Clear every dirty per-CPU open-path cache bank.
///
/// Called from `topology::write()` while holding the exclusive topology write
/// lock (zero readers active, and before `unlink`/`umount` detaches any live
/// directory/mount edge). Entries are moved onto the stack and dropped AFTER
/// releasing each leaf bank lock.
pub(crate) fn clear_open_path_cache() {
    crate::path::clear_rcu_root_cache();
    if OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut mask = OPEN_PATH_CACHE_DIRTY_MASK.swap(0, Ordering::AcqRel);
    while mask != 0 {
        let cpu = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if cpu >= OPEN_PATH_CACHE_CPUS {
            continue;
        }
        let drained = {
            let mut bank = OPEN_PATH_CACHE[cpu].bank.lock();
            bank.next_evict = 0;
            core::mem::replace(&mut bank.slots, [const { None }; OPEN_PATH_CACHE_SLOTS])
        };
        drop(drained);
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
#[inline]
fn probe_open_path_cache(
    topology_seq: u64,
    view_epoch: u64,
    root_mount_id: u64,
    root_ino: u64,
    uid: u32,
    gid: u32,
    follow: bool,
    require_all_volatile: bool,
    name: &str,
) -> Option<ResolvedPath> {
    let cpu = open_path_cache_cpu();
    if cpu >= OPEN_PATH_CACHE_CPUS {
        return None;
    }
    let bytes = name.as_bytes();
    let len = bytes.len();
    let bank = OPEN_PATH_CACHE[cpu].bank.try_lock()?;
    for entry in bank.slots.iter().flatten() {
        if entry.path_len as usize == len
            && entry.follow == follow
            && (!require_all_volatile || entry.all_volatile)
            && entry.topology_seq == topology_seq
            && entry.view_epoch == view_epoch
            && entry.root_mount_id == root_mount_id
            && entry.root_ino == root_ino
            && entry.uid == uid
            && entry.gid == gid
            && &entry.path[..len] == bytes
        {
            return Some(ResolvedPath {
                mount: Arc::clone(&entry.mount),
                inode: Arc::clone(&entry.inode),
                epoch: view_epoch,
            });
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn insert_open_path_cache(
    topology_seq: u64,
    view_epoch: u64,
    root_mount_id: u64,
    root_ino: u64,
    uid: u32,
    gid: u32,
    follow: bool,
    all_volatile: bool,
    name: &str,
    resolved: &ResolvedPath,
) {
    let cpu = open_path_cache_cpu();
    if cpu >= OPEN_PATH_CACHE_CPUS {
        return;
    }
    let bytes = name.as_bytes();
    if bytes.len() > OPEN_PATH_CACHE_MAX_LEN {
        return;
    }
    let mut path_buf = [0u8; OPEN_PATH_CACHE_MAX_LEN];
    path_buf[..bytes.len()].copy_from_slice(bytes);
    let new_entry = OpenPathCacheEntry {
        topology_seq,
        view_epoch,
        root_mount_id,
        root_ino,
        uid,
        gid,
        path_len: bytes.len() as u8,
        follow,
        all_volatile,
        path: path_buf,
        mount: Arc::clone(&resolved.mount),
        inode: Arc::clone(&resolved.inode),
    };
    let evicted = {
        let Some(mut bank) = OPEN_PATH_CACHE[cpu].bank.try_lock() else {
            return;
        };
        let slot_idx = bank.next_evict % OPEN_PATH_CACHE_SLOTS;
        bank.next_evict = slot_idx.wrapping_add(1);
        let old = bank.slots[slot_idx].replace(new_entry);
        let bit = 1u64 << cpu;
        if (OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Relaxed) & bit) == 0 {
            OPEN_PATH_CACHE_DIRTY_MASK.fetch_or(bit, Ordering::Release);
        }
        old
    };
    drop(evicted);
}

enum NamespaceTableRef<'a> {
    Borrowed(&'a NamespaceMountTable),
    Owned(Arc<NamespaceMountTable>),
}

impl Deref for NamespaceTableRef<'_> {
    type Target = NamespaceMountTable;

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(t) => t,
            Self::Owned(t) => t,
        }
    }
}

impl Vfs {
    pub const fn new() -> Self {
        Self {
            mount_tables: RwLock::new(mm::AdmittedMap::new(HeapClass::Vfs)),
            root_mount_table: spin::Once::new(),
            root_ramfs: spin::Once::new(),
            devfs: RwLock::new(None),
            devfs_write_state: RwLock::new(None),
            devpts: RwLock::new(None),
            retirement: RwLock::new(None),
            exec_handles: RwLock::new(mm::AdmittedVec::new(HeapClass::Vfs)),
        }
    }

    fn register_exec_handle(
        &self,
        handle: &Arc<crate::path::ExecFileHandle>,
    ) -> Result<(), FsError> {
        let mut handles = self.exec_handles.write();
        handles.retain(|w| w.strong_count() > 0);
        handles
            .try_push(Arc::downgrade(handle))
            .map_err(|_| FsError::NoMem)
    }

    fn notify_exec_handles_unlinked(&self, parent: &ResolvedPath, name: &str) {
        let mut handles = self.exec_handles.write();
        handles.retain(|w| {
            let Some(handle) = w.upgrade() else {
                return false;
            };
            handle.mark_unlinked_if_matches(parent, name);
            true
        });
    }

    fn notify_exec_handles_renamed(
        &self,
        old_parent: &ResolvedPath,
        old_name: &str,
        new_parent: &ResolvedPath,
        new_name: &crate::path::ExecEntryName,
        moved_inode: &Arc<dyn Inode>,
    ) {
        let mut handles = self.exec_handles.write();
        handles.retain(|w| {
            let Some(handle) = w.upgrade() else {
                return false;
            };
            handle.apply_rename(old_parent, old_name, new_parent, new_name, moved_inode);
            true
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn notify_exec_handles_exchanged(
        &self,
        parent_a: &ResolvedPath,
        name_a: &str,
        name_a_exec: &crate::path::ExecEntryName,
        inode_a: &Arc<dyn Inode>,
        parent_b: &ResolvedPath,
        name_b: &str,
        name_b_exec: &crate::path::ExecEntryName,
        inode_b: &Arc<dyn Inode>,
    ) {
        let mut handles = self.exec_handles.write();
        handles.retain(|w| {
            let Some(handle) = w.upgrade() else {
                return false;
            };
            handle.apply_rename_exchange(
                parent_a,
                name_a,
                name_a_exec,
                inode_a,
                parent_b,
                name_b,
                name_b_exec,
                inode_b,
            );
            true
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_rename_exchange_notify(
        fs_id: u64,
        src_ino: u64,
        src_is_dir: bool,
        old_mount_id: u64,
        old_parent_ino: u64,
        old_name: &str,
        dest_ino: u64,
        dest_is_dir: bool,
        new_mount_id: u64,
        new_parent_ino: u64,
        new_name: &str,
        src_obj: Option<Arc<dyn core::any::Any + Send + Sync>>,
        dest_obj: Option<Arc<dyn core::any::Any + Send + Sync>>,
    ) {
        for (ino, is_dir, from_mnt, from_dir, from_name, to_mnt, to_dir, to_name, obj) in [
            (
                src_ino,
                src_is_dir,
                old_mount_id,
                old_parent_ino,
                old_name,
                new_mount_id,
                new_parent_ino,
                new_name,
                src_obj,
            ),
            (
                dest_ino,
                dest_is_dir,
                new_mount_id,
                new_parent_ino,
                new_name,
                old_mount_id,
                old_parent_ino,
                old_name,
                dest_obj,
            ),
        ] {
            let cookie = (ino as u32).wrapping_mul(2654435761) | 1;
            let dir_bit = if is_dir {
                kernel_core::fs_notify::IN_ISDIR
            } else {
                0
            };
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                from_mnt,
                ino,
                Some(from_dir),
                kernel_core::fs_notify::IN_MOVED_FROM | dir_bit,
                cookie,
                Some(from_name),
                obj.clone(),
            );
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                to_mnt,
                ino,
                Some(to_dir),
                kernel_core::fs_notify::IN_MOVED_TO | dir_bit,
                cookie,
                Some(to_name),
                obj.clone(),
            );
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                to_mnt,
                ino,
                None,
                kernel_core::fs_notify::IN_MOVE_SELF,
                0,
                None,
                obj,
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn exec_path_test_context(
        &self,
        name: &str,
    ) -> Result<(ResolvedPath, OperationContext), FsError> {
        let context = self.trusted_context(&ROOT_MNT_NAMESPACE)?;
        let path = self.lookup_using(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        Ok((path, context))
    }

    pub(crate) fn render_exec_handle_path(
        &self,
        handle: &crate::path::ExecFileHandle,
        fallback: &str,
    ) -> Result<String, FsError> {
        match OperationContext::current() {
            Ok(context) => self.render_exec_handle_path_using(handle, fallback, &context),
            Err(_) => {
                let unlinked = handle.location().is_some_and(|loc| loc.unlinked);
                let deleted = unlinked
                    || handle
                        .target
                        .inode
                        .stat()
                        .map(|s| s.nlink == 0)
                        .unwrap_or(false);
                Self::format_exec_display_path(fallback, deleted)
            }
        }
    }

    pub(crate) fn render_exec_handle_path_using(
        &self,
        handle: &crate::path::ExecFileHandle,
        fallback: &str,
        context: &OperationContext,
    ) -> Result<String, FsError> {
        let nlink_zero = handle.target.inode.stat()?.nlink == 0;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        let root = path::handle_path(&context.fs.root, locks.view())?;
        let mut deleted = nlink_zero;
        let live_path = if let Some(loc) = handle.location() {
            if loc.unlinked {
                deleted = true;
            } else if !deleted {
                let blocking = loc.parent.mount.fs.is_userspace_blocking();
                match locks.with_released_if(blocking, || {
                    loc.parent
                        .mount
                        .fs
                        .lookup(&loc.parent.inode, loc.name.as_str())
                }) {
                    Ok(ino) => {
                        if ino.fs_id() != handle.target.inode.fs_id()
                            || ino.ino() != handle.target.inode.ino()
                        {
                            deleted = true;
                        }
                    }
                    Err(FsError::NotFound) => deleted = true,
                    Err(err) => return Err(err),
                }
            }
            match path::render_entry_locks(&loc.parent, loc.name.as_str(), &root, &mut locks) {
                Ok(rendered) => Some(rendered),
                Err(FsError::NotFound | FsError::NameTooLong) => None,
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        let base = live_path.as_deref().unwrap_or(fallback);
        Self::format_exec_display_path(base, deleted)
    }

    fn find_entry_name_in_dir(
        mount: &Arc<crate::path::Mount>,
        dir_inode: &Arc<dyn Inode>,
        target: &Arc<dyn Inode>,
        locks: &mut path::ViewLock<'_>,
    ) -> Result<Option<String>, FsError> {
        let blocking = mount.fs.is_userspace_blocking();
        let target_fs_id = target.fs_id();
        let target_ino = target.ino();
        if dir_inode.fs_id() != target_fs_id {
            return Ok(None);
        }
        let mut offset = 0usize;
        let max_entries = if blocking { 4096 } else { usize::MAX };
        for _ in 0..max_entries {
            let step = locks.with_released_if(blocking, || dir_inode.readdir(offset))?;
            let Some((next_off, entry)) = step else {
                break;
            };
            if next_off <= offset {
                break;
            }
            offset = next_off;
            if entry.name == "." || entry.name == ".." {
                continue;
            }
            if entry.ino == target_ino {
                if let Ok(resolved) =
                    locks.with_released_if(blocking, || mount.fs.lookup(dir_inode, &entry.name))
                {
                    if resolved.fs_id() == target_fs_id && resolved.ino() == target_ino {
                        return Ok(Some(entry.name));
                    }
                }
            }
        }
        Ok(None)
    }

    fn find_live_entry_on_mount(
        mount: &Arc<crate::path::Mount>,
        target: &Arc<dyn Inode>,
        locks: &mut path::ViewLock<'_>,
    ) -> Result<Option<(ResolvedPath, String)>, FsError> {
        if mount.fs.is_userspace_blocking() {
            return Ok(None);
        }
        let target_fs_id = target.fs_id();
        let target_ino = target.ino();
        if mount.fs.fs_id() != target_fs_id {
            return Ok(None);
        }
        const MAX_DIRS: usize = 256;
        let mut queue: alloc::collections::VecDeque<Arc<dyn Inode>> =
            alloc::collections::VecDeque::new();
        queue.try_reserve(MAX_DIRS).map_err(|_| FsError::NoMem)?;
        // lint-fallible: PREALLOCATED(try_reserve(MAX_DIRS) above; visited bounded by MAX_DIRS)
        queue.push_back(mount.fs.root_inode());
        let mut visited = 0usize;
        while let Some(dir) = queue.pop_front() {
            visited += 1;
            if visited > MAX_DIRS {
                break;
            }
            let mut offset = 0usize;
            for _ in 0..4096 {
                let Ok(Some((next_off, entry))) = dir.readdir(offset) else {
                    break;
                };
                if next_off <= offset {
                    break;
                }
                offset = next_off;
                if entry.name == "." || entry.name == ".." {
                    continue;
                }
                if entry.ino == target_ino {
                    if let Ok(resolved) = mount.fs.lookup(&dir, &entry.name) {
                        if resolved.fs_id() == target_fs_id && resolved.ino() == target_ino {
                            let parent_rp = ResolvedPath {
                                mount: Arc::clone(mount),
                                inode: dir,
                                epoch: locks.view().epoch,
                            };
                            return Ok(Some((parent_rp, entry.name)));
                        }
                    }
                } else if entry.file_type == FileType::Directory && visited + queue.len() < MAX_DIRS
                {
                    if let Ok(sub) = mount.fs.lookup(&dir, &entry.name) {
                        if sub.is_dir() && sub.fs_id() == target_fs_id {
                            // lint-fallible: PREALLOCATED(try_reserve(MAX_DIRS); visited + queue.len() < MAX_DIRS)
                            queue.push_back(sub);
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    /// Resolve a single live directory entry for IMA. A diagnostic fd name
    /// can include a synthetic deleted suffix or an arbitrary hard link.
    /// Neither can serve as a registered executable identity.
    pub(crate) fn mmap_ima_identity(
        &self,
        handle: &FileHandle,
        context: &OperationContext,
    ) -> Result<u64, FsError> {
        let mount = handle.pinned_mount().ok_or(FsError::NotFound)?;
        let parent = handle.pinned_parent().ok_or(FsError::NotFound)?;
        if mount.fs.is_userspace_blocking() || mount.is_detached() {
            return Err(FsError::NotSupported);
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        let target = handle.resolved_path(locks.view())?;
        if target.inode.stat()?.nlink != 1 {
            return Err(FsError::NotFound);
        }
        let (lookup_mount, lookup_target) = if target.inode.ino() == target.mount.root_inode().ino()
        {
            if let (Some(edge), Some(covered)) =
                (target.mount.parent.as_ref(), target.mount.covered.as_ref())
            {
                (edge.target().clone(), covered.clone())
            } else {
                (target.mount.clone(), target.inode.clone())
            }
        } else {
            (target.mount.clone(), target.inode.clone())
        };
        if lookup_mount.fs.is_userspace_blocking() || lookup_mount.is_detached() {
            return Err(FsError::NotSupported);
        }
        let parent = ResolvedPath {
            mount: lookup_mount,
            inode: parent.clone(),
            epoch: locks.view().epoch,
        };
        let verified_hint = handle.pinned_leaf().and_then(|hint| {
            let resolved = parent.mount.fs.lookup(&parent.inode, hint).ok()?;
            if resolved.fs_id() == lookup_target.fs_id() && resolved.ino() == lookup_target.ino() {
                Some(hint)
            } else {
                None
            }
        });
        let found_leaf;
        let leaf: &str = if let Some(hint) = verified_hint {
            hint
        } else {
            found_leaf = Self::find_entry_name_in_dir(
                &parent.mount,
                &parent.inode,
                &lookup_target,
                &mut locks,
            )?
            .ok_or(FsError::NotFound)?;
            found_leaf.as_str()
        };
        let root = path::handle_path(&context.fs.root, locks.view())?;
        let name = path::render_entry_locks(&parent, leaf, &root, &mut locks)?;
        drop(locks);
        Ok(lsm::hash_ima_path(&name))
    }

    /// Render the namespace-relative pathname of an open `FileHandle` for
    /// `readlink("/dev/fd/<N>")`, reflecting live renames and appending
    /// `" (deleted)"` when unlinked.
    pub(crate) fn render_fd_handle_path(
        &self,
        handle: &FileHandle,
    ) -> Result<Option<String>, FsError> {
        let Some(mount) = handle.pinned_mount() else {
            return Ok(None);
        };
        let Ok(context) = OperationContext::current() else {
            return Ok(None);
        };
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let nlink_zero = handle.inode.stat().map(|s| s.nlink == 0).unwrap_or(false);
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        let root = path::handle_path(&context.fs.root, locks.view())?;
        let target_rp = ResolvedPath {
            mount: Arc::clone(mount),
            inode: Arc::clone(&handle.inode),
            epoch: locks.view().epoch,
        };
        let target_rp = locks
            .view()
            .canonical_same_mount(&target_rp)
            .unwrap_or(target_rp);
        if handle.inode.is_dir() {
            return match path::render_directory_locks(&target_rp, &root, &mut locks) {
                Ok(rendered) => Ok(Some(Self::format_exec_display_path(&rendered, nlink_zero)?)),
                Err(FsError::NotFound | FsError::NameTooLong) => Ok(None),
                Err(err) => Err(err),
            };
        }
        let parent_rp = handle.pinned_parent().map(|p| {
            let rp = ResolvedPath {
                mount: Arc::clone(&target_rp.mount),
                inode: Arc::clone(p),
                epoch: locks.view().epoch,
            };
            locks.view().canonical_same_mount(&rp).unwrap_or(rp)
        });
        if !nlink_zero {
            if let Some(ref p_rp) = parent_rp {
                if let Some(leaf) = Self::find_entry_name_in_dir(
                    &p_rp.mount,
                    &p_rp.inode,
                    &handle.inode,
                    &mut locks,
                )? {
                    match path::render_entry_locks(p_rp, &leaf, &root, &mut locks) {
                        Ok(rendered) => return Ok(Some(rendered)),
                        Err(FsError::NotFound | FsError::NameTooLong) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
            if let Some((live_parent, live_leaf)) =
                Self::find_live_entry_on_mount(&target_rp.mount, &handle.inode, &mut locks)?
            {
                match path::render_entry_locks(&live_parent, &live_leaf, &root, &mut locks) {
                    Ok(rendered) => return Ok(Some(rendered)),
                    Err(FsError::NotFound | FsError::NameTooLong) => {}
                    Err(err) => return Err(err),
                }
            }
        }
        if let Some(ref p_rp) = parent_rp {
            if let Ok(dir) = path::render_directory_locks(p_rp, &root, &mut locks) {
                let mut digits = [0u8; 20];
                let mut n = handle.inode.ino();
                let mut pos = digits.len();
                loop {
                    pos -= 1;
                    digits[pos] = b'0' + (n % 10) as u8;
                    n /= 10;
                    if n == 0 {
                        break;
                    }
                }
                let ino_str = core::str::from_utf8(&digits[pos..]).unwrap_or("0");
                let suffix = " (deleted)";
                let needs_slash = !dir.ends_with('/');
                let extra = usize::from(needs_slash) + ino_str.len() + suffix.len();
                let mut out = dir;
                out.try_reserve(extra).map_err(|_| FsError::NoMem)?;
                if needs_slash {
                    // lint-fallible: PREALLOCATED(try_reserve(extra) above)
                    out.push('/');
                }
                // lint-fallible: PREALLOCATED(try_reserve(extra) above)
                out.push_str(ino_str);
                // lint-fallible: PREALLOCATED(try_reserve(extra) above)
                out.push_str(suffix);
                return Ok(Some(out));
            }
        }
        Ok(None)
    }

    fn format_exec_display_path(base: &str, deleted: bool) -> Result<String, FsError> {
        if base.is_empty() {
            return Err(FsError::NotFound);
        }
        let suffix = if deleted { " (deleted)" } else { "" };
        let len = base
            .len()
            .checked_add(suffix.len())
            .ok_or(FsError::NameTooLong)?;
        let mut out = String::new();
        out.try_reserve_exact(len).map_err(|_| FsError::NoMem)?;
        out.push_str(base);
        out.push_str(suffix);
        Ok(out)
    }

    fn retirement(&self) -> Result<Arc<Retirement<Mount>>, FsError> {
        if let Some(existing) = self.retirement.read().as_ref() {
            return Ok(existing.clone());
        }
        let prepared = Retirement::try_new(HeapClass::Vfs)?;
        Ok(self.retirement.write().get_or_insert(prepared).clone())
    }

    #[inline]
    fn resolve_namespace_table(
        &self,
        context: &OperationContext,
    ) -> Result<NamespaceTableRef<'_>, FsError> {
        if context.is_root_mount_ns() {
            if let Some(table) = self.root_mount_table.get() {
                return Ok(NamespaceTableRef::Borrowed(table));
            }
        }
        self.ensure_namespace_table(context.mount_namespace())
            .map(NamespaceTableRef::Owned)
    }

    fn ensure_namespace_table(
        &self,
        ns: &Arc<MountNamespace>,
    ) -> Result<Arc<NamespaceMountTable>, FsError> {
        let ns_id = ns.id();
        let is_root_ns = ns_id == ROOT_MNT_NAMESPACE.id();
        if is_root_ns {
            if let Some(table) = self.root_mount_table.get() {
                return Ok(Arc::clone(table));
            }
        }
        if let Some(table) = self.mount_tables.read().get(&ns_id) {
            if is_root_ns {
                let _ = self.root_mount_table.call_once(|| Arc::clone(table));
            }
            return Ok(table.clone());
        }
        let parent = ns
            .parent()
            .map(|parent| self.ensure_namespace_table(&parent))
            .transpose()?;
        let retirement = self.retirement()?;
        let lock_inherited = ns.crosses_user_ns_from_parent();
        let prepared = NamespaceMountTable::try_new_with_lock(
            ns_id.0,
            parent.as_deref(),
            lock_inherited,
            &retirement,
        )?;
        let mut registry = self.mount_tables.write();
        if let Some(table) = registry.get(&ns_id) {
            if is_root_ns {
                let _ = self.root_mount_table.call_once(|| Arc::clone(table));
            }
            return Ok(table.clone());
        }
        registry
            .try_insert(ns_id, prepared.clone())
            .map_err(|_| FsError::NoMem)?;
        if is_root_ns {
            let _ = self.root_mount_table.call_once(|| Arc::clone(&prepared));
        }
        Ok(prepared)
    }

    pub fn materialize_namespace(&self, ns: &Arc<MountNamespace>) -> Result<(), FsError> {
        let _topology = topology::read();
        self.ensure_namespace_table(ns).map(|_| ())
    }

    pub fn remove_namespace_id(&self, id: NamespaceId) {
        let removed = self.mount_tables.write().remove(&id);
        if let Some(ref table) = removed {
            let mut fs_ids = [0u64; 64];
            let mut count = 0usize;
            let mut overflow = false;
            {
                let view = table.view.read();
                for mount in view.mounts.values() {
                    if !mount.fs.supports_vfs_cache() {
                        continue;
                    }
                    let fs_id = mount.fs.fs_id();
                    if fs_ids[..count].contains(&fs_id) {
                        continue;
                    }
                    if count < fs_ids.len() {
                        fs_ids[count] = fs_id;
                        count += 1;
                    } else {
                        overflow = true;
                        break;
                    }
                }
            }
            if overflow {
                crate::cache::invalidate_all();
            } else {
                for &fs_id in &fs_ids[..count] {
                    crate::cache::invalidate_fs(fs_id);
                }
            }
        }
        drop(removed);
    }

    pub fn rollback_materialized_namespace(&self, ns: &Arc<MountNamespace>) {
        self.remove_namespace_id(ns.id());
    }

    pub(super) fn trusted_context(
        &self,
        ns: &Arc<MountNamespace>,
    ) -> Result<OperationContext, FsError> {
        let table = self.ensure_namespace_table(ns)?;
        Ok(OperationContext::trusted(
            ns.clone(),
            path::initial_state(&table.root()?)?,
        ))
    }

    pub fn init(&self) {
        let ns = ROOT_MNT_NAMESPACE.clone();
        let ramfs = RamFs::try_new().expect("boot: RAMFS root allocation failed");
        let _ = self.root_ramfs.call_once(|| ramfs.clone());
        self.mount_in_namespace(&ns, "/", ramfs.clone())
            .expect("boot: root mount failed");
        {
            let topology = topology::write();
            let setup = topology.setup(0, 0);
            for name in ["dev", "proc", "sys", "mnt"] {
                ramfs
                    .create(
                        &ramfs.root_inode(),
                        name,
                        FileMode::directory(0o755),
                        &setup,
                    )
                    .expect("boot: mount directory creation failed");
            }
        }
        let devfs = DevFs::new();
        let devfs_fs_state =
            crate::path::FsWriteState::try_new(false).expect("boot: devfs fs_state failed");
        self.mount_in_namespace_with_fs_state(
            &ns,
            "/dev",
            devfs.clone(),
            Some(devfs_fs_state.clone()),
        )
        .expect("boot: devfs mount failed");
        *self.devfs.write() = Some(devfs);
        *self.devfs_write_state.write() = Some(devfs_fs_state);
        let devpts = crate::devpts::DevPtsFs::new();
        self.mount_in_namespace(&ns, "/dev/pts", devpts.clone())
            .expect("boot: devpts mount failed");
        *self.devpts.write() = Some(devpts);
        let shm_fs = RamFs::try_new_tmpfs_with_root_attrs(0o1777, 0, 0)
            .expect("boot: /dev/shm tmpfs allocation failed");
        self.mount_in_namespace(&ns, "/dev/shm", shm_fs)
            .expect("boot: /dev/shm mount failed");
        self.mount_in_namespace(
            &ns,
            "/proc",
            ProcFs::try_new().expect("boot: procfs allocation failed"),
        )
        .expect("boot: procfs mount failed");
        let sysfs = crate::sysfs::SysFs::try_new().expect("boot: sysfs allocation failed");
        self.mount_in_namespace(&ns, "/sys", sysfs)
            .expect("boot: sysfs mount failed");
        self.mount_in_namespace(&ns, "/sys/fs/cgroup", CgroupFs::new())
            .expect("boot: cgroupfs mount failed");
        self.mount_in_namespace(
            &ns,
            "/sys/fs/bpf",
            crate::bpffs::BpfFs::try_new().expect("boot: bpffs allocation failed"),
        )
        .expect("boot: bpffs mount failed");
        self.mount_in_namespace(
            &ns,
            "/sys/kernel/tracing",
            crate::tracefs::TraceFs::try_new().expect("boot: tracefs allocation failed"),
        )
        .expect("boot: tracefs mount failed");
        let root = self
            .ensure_namespace_table(&ns)
            .unwrap()
            .root()
            .unwrap()
            .directory_handle()
            .unwrap();
        kernel_core::fs_context::install_initial_directory(root);
        klog_always!("VFS initialized: ramfs at /, devfs at /dev, procfs at /proc, sysfs at /sys, cgroupfs at /sys/fs/cgroup");
    }

    /// Extract a bootloader-supplied CPIO `newc` initramfs archive directly
    /// into the writable root `RamFs`.
    pub fn extract_initramfs_into_root(&self, archive: &[u8]) -> Result<usize, FsError> {
        let ramfs = self.root_ramfs.get().ok_or(FsError::NotFound)?;
        crate::initramfs::extract_into_ramfs(archive, ramfs)
    }

    /// Explicit kernel setup entrypoint. Syscalls use mount(), with a complete
    /// process context; missing credentials never select this authority.
    pub fn mount_in_namespace(
        &self,
        ns: &Arc<MountNamespace>,
        name: &str,
        fs: Arc<dyn FileSystem>,
    ) -> Result<(), FsError> {
        self.mount_in_namespace_with_fs_state(ns, name, fs, None)
    }

    fn mount_in_namespace_with_fs_state(
        &self,
        ns: &Arc<MountNamespace>,
        name: &str,
        fs: Arc<dyn FileSystem>,
        shared_fs_state: Option<Arc<crate::path::FsWriteState>>,
    ) -> Result<(), FsError> {
        let table = self.ensure_namespace_table(ns)?;
        let retirement = self.retirement()?;
        let topology = topology::write();
        let setup = topology.setup(0, 0);
        setup.defer(&retirement)?;
        let context = if name == "/" && table.view.read().root.is_none() {
            None
        } else {
            Some(self.trusted_context(ns)?)
        };
        let mut view = table.write_view();
        let covered = match context.as_ref() {
            Some(context) => Some(
                path::resolve(
                    context,
                    &view,
                    name,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )?
                .found()?,
            ),
            None => None,
        };
        let flags = if fs.is_inherently_readonly() { 1 } else { 0 };
        self.insert_mount_with_optional_fs_state(
            &table,
            &mut view,
            covered.as_ref(),
            fs,
            flags,
            crate::path::MOUNT_PROP_PRIVATE,
            shared_fs_state,
            None,
            &retirement,
        )
    }

    fn insert_mount(
        &self,
        owner_table: &Arc<NamespaceMountTable>,
        view: &mut MountView,
        covered: Option<&ResolvedPath>,
        fs: Arc<dyn FileSystem>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<(), FsError> {
        self.insert_mount_with_attrs(
            owner_table,
            view,
            covered,
            fs,
            0,
            crate::path::MOUNT_PROP_PRIVATE,
            retirement,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_mount_with_attrs(
        &self,
        owner_table: &Arc<NamespaceMountTable>,
        view: &mut MountView,
        covered: Option<&ResolvedPath>,
        fs: Arc<dyn FileSystem>,
        flags: u64,
        propagation: u32,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<(), FsError> {
        self.insert_mount_with_optional_fs_state(
            owner_table,
            view,
            covered,
            fs,
            flags,
            propagation,
            None,
            None,
            retirement,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_mount_with_optional_fs_state(
        &self,
        owner_table: &Arc<NamespaceMountTable>,
        view: &mut MountView,
        covered: Option<&ResolvedPath>,
        fs: Arc<dyn FileSystem>,
        flags: u64,
        propagation: u32,
        shared_fs_state: Option<Arc<crate::path::FsWriteState>>,
        source: Option<Arc<crate::path::MountSource>>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<(), FsError> {
        self.insert_mount_with_root_and_fs_state(
            owner_table,
            view,
            covered,
            fs,
            None,
            flags,
            propagation,
            shared_fs_state,
            source,
            retirement,
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_mount_with_root_and_fs_state(
        &self,
        owner_table: &Arc<NamespaceMountTable>,
        view: &mut MountView,
        covered: Option<&ResolvedPath>,
        fs: Arc<dyn FileSystem>,
        root_override: Option<Arc<dyn Inode>>,
        flags: u64,
        propagation: u32,
        shared_fs_state: Option<Arc<crate::path::FsWriteState>>,
        source: Option<Arc<crate::path::MountSource>>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Mount>, FsError> {
        self.insert_mount_with_root_fs_state_and_idmap(
            owner_table,
            view,
            covered,
            fs,
            root_override,
            flags,
            propagation,
            shared_fs_state,
            source,
            None,
            retirement,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_mount_with_root_fs_state_and_idmap(
        &self,
        owner_table: &Arc<NamespaceMountTable>,
        view: &mut MountView,
        covered: Option<&ResolvedPath>,
        fs: Arc<dyn FileSystem>,
        root_override: Option<Arc<dyn Inode>>,
        flags: u64,
        propagation: u32,
        shared_fs_state: Option<Arc<crate::path::FsWriteState>>,
        source: Option<Arc<crate::path::MountSource>>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        retirement: &Arc<Retirement<Mount>>,
    ) -> Result<Arc<Mount>, FsError> {
        if view.mounts.len() >= crate::mount_namespace::MAX_MOUNTS_PER_NS {
            return Err(FsError::NoMem);
        }
        let mount_root = match root_override {
            Some(ref r) => r.clone(),
            None => fs.root_inode(),
        };
        if let Some(covered) = covered {
            if !view
                .mounts
                .get(&covered.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &covered.mount))
            {
                return Err(FsError::NotFound);
            }
            if root_override.is_some() {
                if mount_root.is_dir() != covered.inode.is_dir() {
                    return Err(FsError::NotDir);
                }
            } else if !covered.inode.is_dir() {
                return Err(FsError::NotDir);
            }
            if Some(covered.mount.id) == view.root
                && covered.inode.ino() == covered.mount.root_inode().ino()
            {
                return Err(FsError::Busy);
            }
            if view.mounts.values().any(|m| {
                m.parent_id == covered.mount.id
                    && m.covered_fs_id == covered.inode.fs_id()
                    && m.covered_ino == covered.inode.ino()
                    && m.covered.is_some()
            }) {
                return Err(FsError::Busy);
            }
        } else {
            if view.root.is_some() {
                return Err(FsError::Exists);
            }
            if !mount_root.is_dir() {
                return Err(FsError::NotDir);
            }
        }
        if root_override.is_none() && !mount_root.is_dir() {
            return Err(FsError::NotDir);
        }
        let fs_state = match shared_fs_state {
            Some(fs_state) => fs_state,
            None => {
                crate::path::FsWriteState::try_new((flags & crate::path::MOUNT_FLAG_RDONLY) != 0)?
            }
        };
        let mount = Mount::try_new_with_root_fs_state_and_idmap(
            fs,
            mount_root,
            covered,
            flags,
            propagation,
            fs_state,
            source,
            idmap,
            retirement,
        )?;
        mount.bind_owner_table(view.ns_id, owner_table);
        let id = mount.id;
        let ret = mount.clone();
        view.mounts
            .try_insert(id, mount)
            .map_err(|_| FsError::NoMem)?;
        if covered.is_none() {
            view.root = Some(id);
        }
        view.recompute_covered_bloom();
        Ok(ret)
    }

    /// Check whether `candidate` inode resides strictly inside (or equals) the
    /// directory `subdir_ino` within the same filesystem `fs` bounded by `mount_root_ino`.
    /// Returns `Err(FsError::NotSupported)` if the filesystem is userspace-blocking
    /// (unsafe to query under `topology::write()`) or parent links cannot be resolved.
    fn is_inode_under_subdir(
        fs: &Arc<dyn FileSystem>,
        subdir_ino: u64,
        mount_root_ino: u64,
        candidate: &Arc<dyn Inode>,
    ) -> Result<bool, FsError> {
        if candidate.ino() == subdir_ino {
            return Ok(true);
        }
        if fs.is_userspace_blocking() || !candidate.is_dir() {
            return Err(FsError::NotSupported);
        }
        let mut cur = candidate.clone();
        for _ in 0..256 {
            if cur.ino() == mount_root_ino {
                return Ok(false);
            }
            match fs.directory_parent(&cur) {
                Ok(Some(dp)) => {
                    if dp.inode.ino() == subdir_ino {
                        return Ok(true);
                    }
                    if dp.inode.ino() == cur.ino() {
                        return Ok(false);
                    }
                    cur = dp.inode;
                }
                Ok(None) => return Ok(false),
                Err(_) => return Err(FsError::NotSupported),
            }
        }
        Err(FsError::NotSupported)
    }

    /// True if `mount(2)` with `(flags, fstype)` is permitted for a caller with
    /// `CAP_SYS_ADMIN` inside a non-root `UserNamespace` operating on a non-root
    /// `MountNamespace` (Linux `FS_USERNS_MOUNT` + bind/move/propagation semantics).
    fn mount_allowed_in_unpriv_userns(flags: u64, fstype: Option<&str>) -> bool {
        const MS_REMOUNT: u64 = 32;
        const MS_BIND: u64 = 4096;
        const MS_MOVE: u64 = 8192;
        const MS_UNBINDABLE: u64 = 1 << 17;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;
        const MS_PROPAGATION_MASK: u64 = MS_UNBINDABLE | MS_PRIVATE | MS_SLAVE | MS_SHARED;

        // Check MS_REMOUNT BEFORE MS_BIND: unprivileged user namespaces may only
        // perform bind-remounts (and Mode 1 enforces locked flags so existing
        // restrictions like MS_RDONLY/MS_NOSUID/MS_NODEV/MS_NOEXEC cannot be cleared).
        if (flags & MS_REMOUNT) != 0 {
            return (flags & MS_BIND) != 0 && (flags & (MS_MOVE | MS_PROPAGATION_MASK)) == 0;
        }
        if (flags & (MS_BIND | MS_MOVE | MS_PROPAGATION_MASK)) != 0 {
            return true;
        }
        matches!(
            fstype,
            Some(
                "tmpfs" | "ramfs" | "proc" | "sysfs" | "devpts" | "mqueue" | "cgroup2" | "overlay"
            )
        )
    }

    /// Propagate a newly attached mount from a `MOUNT_PROP_SHARED` parent mount
    /// to every peer (`SHARED`) and slave (`SLAVE`) mount in the same peer group
    /// across all active mount namespaces.
    ///
    /// Caller MUST hold `topology::write()` and MUST NOT hold any `table.view` lock.
    #[allow(clippy::too_many_arguments)]
    fn propagate_mount_to_peers(
        &self,
        origin_ns_id: u64,
        origin_parent: &Arc<Mount>,
        covered_inode: &Arc<dyn Inode>,
        created: &Arc<Mount>,
        retirement: &Arc<Retirement<Mount>>,
        caller_is_root_userns: bool,
    ) {
        if origin_parent.propagation() != crate::path::MOUNT_PROP_SHARED {
            return;
        }
        let parent_pg = origin_parent.peer_group();
        if parent_pg == 0 {
            return;
        }

        let mut tables: mm::AdmittedVec<Arc<NamespaceMountTable>> =
            mm::AdmittedVec::new(mm::HeapClass::Vfs);
        {
            let registry = self.mount_tables.read();
            if tables.try_reserve(registry.len()).is_err() {
                return;
            }
            for tbl in registry.values() {
                if tables.try_push(Arc::clone(tbl)).is_err() {
                    return;
                }
            }
        }

        let mut child_pg = created.peer_group();
        for other_table in tables.iter() {
            let mut other_view = other_table.write_view();
            // Non-root user namespaces must NEVER propagate mounts into host
            // ROOT_MNT_NAMESPACE or sibling container mount namespaces.
            if !caller_is_root_userns && other_view.ns_id != origin_ns_id {
                continue;
            }
            let mut matching_peers: mm::AdmittedVec<Arc<Mount>> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            for m in other_view.mounts.values() {
                if m.peer_group() == parent_pg
                    && matches!(
                        m.propagation(),
                        crate::path::MOUNT_PROP_SHARED | crate::path::MOUNT_PROP_SLAVE
                    )
                    && !(other_view.ns_id == origin_ns_id && m.id == origin_parent.id)
                    && m.fs.fs_id() == origin_parent.fs.fs_id()
                {
                    if matching_peers.try_push(Arc::clone(m)).is_err() {
                        break;
                    }
                }
            }
            for peer_mount in matching_peers.iter() {
                let already_covered = other_view.mounts.values().any(|c| {
                    c.parent_id == peer_mount.id
                        && c.covered_fs_id == covered_inode.fs_id()
                        && c.covered_ino == covered_inode.ino()
                        && c.covered.is_some()
                });
                if already_covered {
                    continue;
                }
                if child_pg == 0 {
                    created.set_propagation(crate::path::MOUNT_PROP_SHARED);
                    child_pg = created.peer_group();
                }
                let child_prop = if peer_mount.propagation() == crate::path::MOUNT_PROP_SHARED {
                    crate::path::MOUNT_PROP_SHARED
                } else {
                    crate::path::MOUNT_PROP_SLAVE
                };
                let peer_covered = ResolvedPath {
                    mount: Arc::clone(peer_mount),
                    inode: Arc::clone(covered_inode),
                    epoch: other_view.epoch,
                };
                if let Ok(prop_mount) = self.insert_mount_with_root_fs_state_and_idmap(
                    other_table,
                    &mut other_view,
                    Some(&peer_covered),
                    created.fs.clone(),
                    Some(created.root_inode()),
                    created.flags(),
                    child_prop,
                    Some(Arc::clone(&created.state.fs_state)),
                    created.state.source.clone(),
                    created.state.idmap.clone(),
                    retirement,
                ) {
                    if child_pg != 0 {
                        prop_mount
                            .state
                            .peer_group
                            .store(child_pg, core::sync::atomic::Ordering::Release);
                    }
                    if created.is_locked() {
                        prop_mount.mark_locked();
                    }
                }
            }
        }
    }

    /// Propagate an unmount performed under a `MOUNT_PROP_SHARED` parent mount
    /// to every matching child mount attached under `SHARED`/`SLAVE` peers in
    /// the same peer group across all active mount namespaces.
    ///
    /// Caller MUST hold `topology::write()` and MUST NOT hold any `table.view` lock.
    #[allow(clippy::too_many_arguments)]
    fn propagate_umount_to_peers(
        &self,
        origin_ns_id: u64,
        parent_pg: u64,
        covered_fs_id: u64,
        covered_ino: u64,
        target_fs_id: u64,
        target_root_ino: u64,
        detach: bool,
        detached: &mut mm::AdmittedVec<Arc<Mount>>,
        caller_is_root_userns: bool,
    ) {
        if parent_pg == 0 {
            return;
        }
        let mut tables: mm::AdmittedVec<Arc<NamespaceMountTable>> =
            mm::AdmittedVec::new(mm::HeapClass::Vfs);
        {
            let registry = self.mount_tables.read();
            if tables.try_reserve(registry.len()).is_err() {
                return;
            }
            for tbl in registry.values() {
                if tables.try_push(Arc::clone(tbl)).is_err() {
                    return;
                }
            }
        }

        for other_table in tables.iter() {
            let mut other_view = other_table.write_view();
            // Non-root user namespaces must NEVER propagate unmounts into host
            // ROOT_MNT_NAMESPACE or sibling container mount namespaces.
            if !caller_is_root_userns && other_view.ns_id != origin_ns_id {
                continue;
            }
            let mut victim_ids: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
            for m in other_view.mounts.values() {
                if Some(m.id) == other_view.root {
                    continue;
                }
                if m.covered_fs_id != covered_fs_id
                    || m.covered_ino != covered_ino
                    || m.fs.fs_id() != target_fs_id
                    || m.root_inode().ino() != target_root_ino
                {
                    continue;
                }
                let parent_matches = m.parent.as_ref().is_some_and(|p| {
                    p.peer_group() == parent_pg
                        && matches!(
                            p.propagation(),
                            crate::path::MOUNT_PROP_SHARED | crate::path::MOUNT_PROP_SLAVE
                        )
                });
                if !parent_matches {
                    continue;
                }
                if !detach {
                    let has_children = other_view
                        .mounts
                        .values()
                        .any(|c| c.parent_id == m.id && c.id != m.id);
                    if has_children || Arc::strong_count(m) > 1 || Arc::strong_count(&m.state) > 1 {
                        continue;
                    }
                }
                if victim_ids.try_push(m.id).is_err() {
                    break;
                }
            }
            if victim_ids.is_empty() {
                continue;
            }
            for &vid in victim_ids.iter() {
                let ids = if detach {
                    match Self::collect_mount_subtree_ids(&other_view.mounts, vid) {
                        Ok(sub) => sub,
                        Err(_) => continue,
                    }
                } else {
                    let mut one: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
                    if one.try_push(vid).is_err() {
                        continue;
                    }
                    one
                };
                for &mid in ids.iter() {
                    if let Some(m) = other_view.mounts.remove(&mid) {
                        if detach && mid == vid {
                            m.mark_detached();
                        }
                        let _ = detached.try_push(m);
                    }
                }
            }
            other_view.recompute_covered_bloom();
        }
    }

    pub fn mount(&self, name: &str, fs: Arc<dyn FileSystem>) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        if !context.has_root_cap(kernel_core::process::CAP_SYS_ADMIN) {
            return Err(FsError::PermDenied);
        }
        let (covered, covered_blocking) =
            self.lookup_using_tracked(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        lsm::hook_file_permission(&context.subject, covered.inode.ino(), 1)
            .map_err(|_| FsError::PermDenied)?;
        lsm::hook_file_mount(&context.subject, 0, hash_path(name), 0, 0)
            .map_err(|_| FsError::PermDenied)?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let retirement = self.retirement()?;
        let topology = topology::write();
        let mutation = topology.context(&context);
        mutation.defer(&retirement)?;
        let mut view = table.write_view();
        context.revalidate()?;
        let current = if covered_blocking {
            view.canonical_same_mount(&covered)?
        } else {
            let cur = path::resolve(
                &context,
                &view,
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )?
            .found()?;
            if !cur.same(&covered) {
                return Err(FsError::Again);
            }
            cur
        };
        self.insert_mount(&table, &mut view, Some(&current), fs, &retirement)
    }

    fn umount_using(&self, name: &str, context: OperationContext) -> Result<(), FsError> {
        if !context.has_root_cap(kernel_core::process::CAP_SYS_ADMIN) {
            return Err(FsError::PermDenied);
        }
        let (target, target_blocking) =
            self.lookup_using_tracked(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        lsm::hook_file_umount(&context.subject, hash_path(name), 0)
            .map_err(|_| FsError::PermDenied)?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let removed =
            {
                let _topology = topology::write();
                let mut view = table.write_view();
                context.revalidate()?;
                let parent_blocking = target
                    .mount
                    .parent
                    .as_ref()
                    .is_some_and(|p| p.target().fs.is_userspace_blocking());
                if !target_blocking && !parent_blocking {
                    let current = path::resolve(
                        &context,
                        &view,
                        name,
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        false,
                    )?
                    .found()?;
                    if !current.same(&target) {
                        return Err(FsError::Again);
                    }
                }
                if Some(target.mount.id) == view.root
                    || target.inode.ino() != target.mount.root_inode().ino()
                {
                    return Err(FsError::Busy);
                }
                if view.mounts.values().any(|mount| {
                    mount.parent.as_ref().map(|parent| parent.id) == Some(target.mount.id)
                }) {
                    return Err(FsError::Busy);
                }
                // Flush buffered writes and checkpoint any pending delayed
                // journal epoch while holding the mount topology write lock
                // and BEFORE removing the mount, so any durability/checkpoint
                // failure leaves the filesystem mounted and reachable.
                match target.mount.fs.shutdown_sync() {
                    Ok(()) | Err(FsError::NotSupported) => {}
                    Err(error) => return Err(error),
                }
                let removed = view
                    .mounts
                    .remove(&target.mount.id)
                    .ok_or(FsError::NotFound)?;
                view.recompute_covered_bloom();
                removed
            };
        drop(removed);
        invalidate_exec_image_cache_all();
        Ok(())
    }

    pub fn umount(&self, name: &str) -> Result<(), FsError> {
        self.umount_using(name, OperationContext::current()?)
    }
    pub fn umount_in_namespace(&self, ns: &Arc<MountNamespace>, name: &str) -> Result<(), FsError> {
        self.umount_using(name, self.trusted_context(ns)?)
    }

    /// Path rules walk through mount points. Keep the topology fixed for
    /// callers with filesystem restrictions, including inherited layers.
    fn check_landlock_mount(context: &OperationContext) -> Result<(), FsError> {
        if context
            .landlock_domain
            .as_ref()
            .is_some_and(|domain| domain.has_fs_restrictions())
        {
            return Err(FsError::NotPermitted);
        }
        Ok(())
    }

    fn authorize_mount_tree_change(context: &OperationContext) -> Result<(), FsError> {
        Self::check_landlock_mount(context)?;
        if !context.user_namespace().is_root() || !context.has_cap_sys_admin {
            return Err(FsError::NotPermitted);
        }
        Ok(())
    }

    /// Linux `mount(2)` implementation covering virtual filesystem mounts
    /// (`tmpfs`, `ramfs`, `proc`, `devtmpfs`, `devfs`, `cgroup2`, `cgroup`),
    /// `MS_REMOUNT`, `MS_BIND` (mount-root bind), `MS_MOVE`, and propagation
    /// modes (`MS_PRIVATE`/`MS_UNBINDABLE`; unsupported `MS_SHARED`/`MS_SLAVE`
    /// return `EOPNOTSUPP`).
    pub fn mount_syscall(
        &self,
        source: Option<&str>,
        target: &str,
        fstype: Option<&str>,
        raw_flags: u64,
        data: Option<&str>,
        has_cap_admin: bool,
    ) -> Result<(), kernel_core::SyscallError> {
        self.mount_syscall_with_context(
            source,
            target,
            fstype,
            raw_flags,
            data,
            has_cap_admin,
            None,
        )
    }

    fn mount_syscall_with_context(
        &self,
        source: Option<&str>,
        target: &str,
        fstype: Option<&str>,
        raw_flags: u64,
        data: Option<&str>,
        has_cap_admin: bool,
        context: Option<OperationContext>,
    ) -> Result<(), kernel_core::SyscallError> {
        self.mount_syscall_with_context_and_attrs(
            source,
            target,
            fstype,
            raw_flags,
            data,
            has_cap_admin,
            context,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mount_syscall_with_context_and_attrs(
        &self,
        source: Option<&str>,
        target: &str,
        fstype: Option<&str>,
        raw_flags: u64,
        data: Option<&str>,
        has_cap_admin: bool,
        context: Option<OperationContext>,
        init_propagation: Option<u32>,
        init_idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        init_pid_ns: Option<kernel_core::pid_namespace::PidNamespaceArc>,
    ) -> Result<(), kernel_core::SyscallError> {
        use kernel_core::SyscallError;

        const MS_RDONLY: u64 = 1;
        const MS_NOSUID: u64 = 2;
        const MS_NODEV: u64 = 4;
        const MS_NOEXEC: u64 = 8;
        const MS_SYNCHRONOUS: u64 = 16;
        const MS_REMOUNT: u64 = 32;
        const MS_MANDLOCK: u64 = 64;
        const MS_DIRSYNC: u64 = 128;
        const MS_NOSYMFOLLOW: u64 = 256;
        const MS_NOATIME: u64 = 1024;
        const MS_NODIRATIME: u64 = 2048;
        const MS_BIND: u64 = 4096;
        const MS_MOVE: u64 = 8192;
        const MS_REC: u64 = 16384;
        const MS_SILENT: u64 = 32768;
        const MS_POSIXACL: u64 = 1 << 16;
        const MS_UNBINDABLE: u64 = 1 << 17;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;
        const MS_RELATIME: u64 = 1 << 21;
        const MS_I_VERSION: u64 = 1 << 23;
        const MS_STRICTATIME: u64 = 1 << 24;
        const MS_LAZYTIME: u64 = 1 << 25;
        const MS_MGC_MSK: u64 = 0xffff_0000;
        const MS_MGC_VAL: u64 = 0xc0ed_0000;

        const MS_PROPAGATION_MASK: u64 = MS_UNBINDABLE | MS_PRIVATE | MS_SLAVE | MS_SHARED;
        const MS_UNSUPPORTED_FLAGS: u64 = MS_MANDLOCK
            | MS_POSIXACL
            | MS_I_VERSION
            | MS_SYNCHRONOUS
            | MS_DIRSYNC
            | MS_STRICTATIME
            | MS_RELATIME
            | MS_LAZYTIME;
        const MS_PERSISTENT_MASK: u64 = MS_RDONLY
            | MS_NOSUID
            | MS_NODEV
            | MS_NOEXEC
            | MS_NOSYMFOLLOW
            | MS_NOATIME
            | MS_NODIRATIME;
        const MS_SUPPORTED_MASK: u64 = MS_PERSISTENT_MASK
            | MS_REMOUNT
            | MS_BIND
            | MS_MOVE
            | MS_REC
            | MS_SILENT
            | MS_PROPAGATION_MASK
            | MS_UNSUPPORTED_FLAGS;

        let mut flags = raw_flags;
        if (flags & MS_MGC_MSK) == MS_MGC_VAL {
            flags &= !MS_MGC_MSK;
        }
        if (flags & !MS_SUPPORTED_MASK) != 0 {
            return Err(SyscallError::EINVAL);
        }
        // Only reject unsupported attribute flags on operations that apply them
        // (standard filesystem mounts and `MS_REMOUNT`, including `MS_REMOUNT | MS_BIND`).
        // Initial `MS_BIND` and `MS_MOVE` inherit existing mount attributes verbatim,
        // and propagation-only changes validate their own exact flag set below.
        let applies_attrs =
            (flags & MS_REMOUNT) != 0 || (flags & (MS_BIND | MS_MOVE | MS_PROPAGATION_MASK)) == 0;
        if applies_attrs && (flags & MS_UNSUPPORTED_FLAGS) != 0 {
            return Err(SyscallError::EOPNOTSUPP);
        }
        let prop_bits = flags & MS_PROPAGATION_MASK;
        if prop_bits.count_ones() > 1 {
            return Err(SyscallError::EINVAL);
        }
        if (flags & MS_MOVE) != 0 && (flags & (MS_REMOUNT | MS_BIND | MS_PROPAGATION_MASK)) != 0 {
            return Err(SyscallError::EINVAL);
        }
        if target.is_empty() {
            return Err(SyscallError::ENOENT);
        }

        let context = match context {
            Some(ctx) => ctx,
            None => OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?,
        };
        Self::check_landlock_mount(&context).map_err(crate::manager::fs_error_to_syscall)?;
        let caller_owns_mount_ns = context
            .user_namespace()
            .is_same_or_ancestor_of(context.mount_namespace().owner_user_ns());
        let is_root_userns_priv =
            context.user_namespace().is_root() && (context.has_cap_sys_admin || has_cap_admin);
        let is_unpriv_userns_allowed = !context.user_namespace().is_root()
            && !context.is_root_mount_ns()
            && caller_owns_mount_ns
            && (context.has_cap_sys_admin || has_cap_admin)
            && Self::mount_allowed_in_unpriv_userns(flags, fstype);
        if !is_root_userns_priv && !is_unpriv_userns_allowed {
            return Err(SyscallError::EPERM);
        }

        let (covered, covered_blocking) = self
            .lookup_using_tracked(target, ResolveFlags::empty(), FinalLink::Follow, &context)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let allow_non_dir_target =
            (flags & (MS_BIND | MS_REMOUNT | MS_MOVE | MS_PROPAGATION_MASK)) != 0;
        if !allow_non_dir_target && !covered.inode.is_dir() {
            return Err(SyscallError::ENOTDIR);
        }

        lsm::hook_file_permission(&context.subject, covered.inode.ino(), 1)
            .map_err(|_| SyscallError::EPERM)?;
        let src_hash = source.map(hash_path).unwrap_or(0);
        let fstype_hash = fstype.map(hash_path).unwrap_or(0);
        lsm::hook_file_mount(
            &context.subject,
            src_hash,
            hash_path(target),
            fstype_hash,
            flags,
        )
        .map_err(|_| SyscallError::EPERM)?;

        let table = self
            .ensure_namespace_table(context.mount_namespace())
            .map_err(crate::manager::fs_error_to_syscall)?;
        let retirement = self
            .retirement()
            .map_err(crate::manager::fs_error_to_syscall)?;

        let non_empty_data = data.map(str::trim).filter(|s| !s.is_empty());

        // Mode 1: MS_REMOUNT (atomically update persistent mount flags; refuse RW->RO
        // transition with EBUSY while any writable file description is open on the mount).
        if (flags & MS_REMOUNT) != 0 {
            if prop_bits != 0 {
                return Err(SyscallError::EINVAL);
            }
            let is_bind_remount = (flags & MS_BIND) != 0;
            let mut remount_flags = flags & MS_PERSISTENT_MASK;
            // Linux `mount(2)` ignores filesystem option `data` for bind
            // remounts (`MS_REMOUNT | MS_BIND`) and takes per-mount flags
            // solely from `flags`.
            if !is_bind_remount {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => remount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                remount_flags &= !MS_RDONLY;
                            }
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
            }
            let _topology = topology::write();
            let view = table.view.read();
            context
                .revalidate()
                .map_err(crate::manager::fs_error_to_syscall)?;
            let current = if covered_blocking {
                view.canonical_same_mount(&covered)
                    .map_err(crate::manager::fs_error_to_syscall)?
            } else {
                let cur = path::resolve(
                    &context,
                    &view,
                    target,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )
                .and_then(|r| r.found())
                .map_err(crate::manager::fs_error_to_syscall)?;
                if !cur.same(&covered) {
                    return Err(SyscallError::EAGAIN);
                }
                cur
            };
            if !view
                .mounts
                .get(&current.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &current.mount))
            {
                return Err(SyscallError::EINVAL);
            }
            if current.inode.ino() != current.mount.root_inode().ino() {
                return Err(SyscallError::EINVAL);
            }
            if (remount_flags & MS_RDONLY) == 0 && current.mount.fs.is_inherently_readonly() {
                return Err(SyscallError::EROFS);
            }
            // Linux `mount(2)` remount semantics: when the caller omits all
            // access-time flags, preserve the mount's current access-time bits
            // (`MS_NOATIME` / `MS_NODIRATIME`).
            const MS_ATIME_MASK: u64 = MS_NOATIME | MS_NODIRATIME;
            if (remount_flags & MS_ATIME_MASK) == 0 {
                remount_flags |= current.mount.flags() & MS_ATIME_MASK;
            }
            // Linux user-namespace locked mount flags: a non-root userns may
            // add restrictions on a bind remount, never strip existing flags.
            if !context.user_namespace().is_root() {
                const LOCKED_MASK: u64 = MS_RDONLY
                    | MS_NOSUID
                    | MS_NODEV
                    | MS_NOEXEC
                    | MS_NOSYMFOLLOW
                    | MS_NOATIME
                    | MS_NODIRATIME;
                let existing_locked = current.mount.flags() & LOCKED_MASK;
                if (existing_locked & !remount_flags) != 0 {
                    return Err(SyscallError::EPERM);
                }
            }
            current
                .mount
                .try_set_flags(remount_flags, is_bind_remount)
                .map_err(crate::manager::fs_error_to_syscall)?;
            current.mount.clear_expire_mark();
            return Ok(());
        }

        // Mode 2: MS_BIND (mount-root, subdirectory, single-file, and MS_BIND | MS_REC
        // recursive bind mounts; refuses MS_UNBINDABLE sources).
        // Linux `mount(2)` ignores the `data` option string on initial `MS_BIND`.
        if (flags & MS_BIND) != 0 {
            let recursive = (flags & MS_REC) != 0;
            let src_path = match source {
                Some(s) if !s.is_empty() => s,
                _ => return Err(SyscallError::ENOENT),
            };
            let (src_resolved, src_blocking) = self
                .lookup_using_tracked(src_path, ResolveFlags::empty(), FinalLink::Follow, &context)
                .map_err(crate::manager::fs_error_to_syscall)?;
            if src_resolved.inode.is_dir() != covered.inode.is_dir() {
                return Err(SyscallError::ENOTDIR);
            }
            let topology = topology::write();
            let mutation = topology.context(&context);
            mutation
                .defer(&retirement)
                .map_err(crate::manager::fs_error_to_syscall)?;
            let mut view = table.write_view();
            context
                .revalidate()
                .map_err(crate::manager::fs_error_to_syscall)?;
            let current_src = if src_blocking {
                view.canonical_same_mount(&src_resolved)
                    .map_err(crate::manager::fs_error_to_syscall)?
            } else {
                let cur = path::resolve(
                    &context,
                    &view,
                    src_path,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )
                .and_then(|r| r.found())
                .map_err(crate::manager::fs_error_to_syscall)?;
                if !cur.same(&src_resolved) {
                    return Err(SyscallError::EAGAIN);
                }
                cur
            };
            let current_dst = if covered_blocking {
                view.canonical_same_mount(&covered)
                    .map_err(crate::manager::fs_error_to_syscall)?
            } else {
                let cur = path::resolve(
                    &context,
                    &view,
                    target,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )
                .and_then(|r| r.found())
                .map_err(crate::manager::fs_error_to_syscall)?;
                if !cur.same(&covered) {
                    return Err(SyscallError::EAGAIN);
                }
                cur
            };
            if !view
                .mounts
                .get(&current_src.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &current_src.mount))
            {
                return Err(SyscallError::EINVAL);
            }
            if current_src.inode.is_dir() != current_dst.inode.is_dir() {
                return Err(SyscallError::ENOTDIR);
            }
            if current_src.mount.is_unbindable() {
                return Err(SyscallError::EINVAL);
            }
            // Linux `mount(2)` ignores per-mount flags (including `MS_RDONLY`) on
            // the initial `MS_BIND`, inheriting the source mount's flags verbatim;
            // per-mount flags are updated separately via `MS_REMOUNT | MS_BIND`.
            let bind_flags = current_src.mount.flags();
            let src_is_mount_root = current_src.inode.ino() == current_src.mount.root_inode().ino();
            // Linux `MNT_LOCKED` protection: a less-privileged user namespace must
            // not perform a non-recursive `MS_BIND` that would separate a locked
            // child mount from its parent and expose masked files underneath.
            if !is_root_userns_priv && !recursive {
                let src_root_ino = current_src.mount.root_inode().ino();
                for m in view.mounts.values() {
                    if m.parent_id == current_src.mount.id && m.is_locked() {
                        if src_is_mount_root {
                            return Err(SyscallError::EINVAL);
                        }
                        let Some(cov_inode) = m.covered.as_ref() else {
                            return Err(SyscallError::EINVAL);
                        };
                        match Self::is_inode_under_subdir(
                            &current_src.mount.fs,
                            current_src.inode.ino(),
                            src_root_ino,
                            cov_inode,
                        ) {
                            Ok(false) => {}
                            Ok(true) | Err(_) => return Err(SyscallError::EINVAL),
                        }
                    }
                }
            }
            let src_prop = current_src.mount.propagation();
            let src_pg = current_src.mount.peer_group();
            let bind_prop = if src_prop == crate::path::MOUNT_PROP_SHARED && src_pg != 0 {
                crate::path::MOUNT_PROP_SHARED
            } else {
                crate::path::MOUNT_PROP_PRIVATE
            };
            let root_bind = self
                .insert_mount_with_root_fs_state_and_idmap(
                    &table,
                    &mut view,
                    Some(&current_dst),
                    current_src.mount.fs.clone(),
                    Some(current_src.inode.clone()),
                    bind_flags,
                    bind_prop,
                    Some(Arc::clone(&current_src.mount.state.fs_state)),
                    current_src.mount.state.source.clone(),
                    current_src.mount.state.idmap.clone(),
                    &retirement,
                )
                .map_err(crate::manager::fs_error_to_syscall)?;
            if bind_prop == crate::path::MOUNT_PROP_SHARED && src_pg != 0 {
                root_bind
                    .state
                    .peer_group
                    .store(src_pg, core::sync::atomic::Ordering::Release);
            }
            let bind_parent = current_dst.mount.clone();
            let bind_cov_inode = current_dst.inode.clone();
            let bind_origin_ns_id = view.ns_id;
            let root_bind_for_prop = root_bind.clone();

            // Recursive `MS_BIND | MS_REC`: clone non-unbindable descendant mounts
            // under the bound source (mount root or subdirectory) onto the new subtree,
            // preserving `MNT_LOCKED` on cloned locked descendants and failing closed
            // if subdirectory descendant containment cannot be verified safely.
            if recursive {
                let mut inserted_ids: mm::AdmittedVec<u64> =
                    mm::AdmittedVec::new(mm::HeapClass::Vfs);
                if inserted_ids.try_push(root_bind.id).is_err() {
                    let _ = view.mounts.remove(&root_bind.id);
                    view.recompute_covered_bloom();
                    return Err(SyscallError::ENOMEM);
                }
                let mut queue: mm::AdmittedVec<(u64, Arc<Mount>, bool)> =
                    mm::AdmittedVec::new(mm::HeapClass::Vfs);
                if queue
                    .try_push((current_src.mount.id, root_bind, !src_is_mount_root))
                    .is_err()
                {
                    let _ = view.mounts.remove(&inserted_ids[0]);
                    view.recompute_covered_bloom();
                    return Err(SyscallError::ENOMEM);
                }
                let src_subdir_ino = current_src.inode.ino();
                let src_mount_root_ino = current_src.mount.root_inode().ino();
                let mut q_idx = 0usize;
                let mut clone_err: Option<FsError> = None;
                'bfs: while q_idx < queue.len() {
                    let (src_parent_id, dst_parent_mount, filter_subdir) = queue[q_idx].clone();
                    q_idx += 1;
                    let mut children: mm::AdmittedVec<Arc<Mount>> =
                        mm::AdmittedVec::new(mm::HeapClass::Vfs);
                    for m in view.mounts.values() {
                        if m.parent_id == src_parent_id
                            && m.covered.is_some()
                            && !m.is_unbindable()
                            && !inserted_ids.as_slice().contains(&m.id)
                        {
                            if filter_subdir {
                                let Some(cov_inode) = m.covered.as_ref() else {
                                    continue;
                                };
                                match Self::is_inode_under_subdir(
                                    &current_src.mount.fs,
                                    src_subdir_ino,
                                    src_mount_root_ino,
                                    cov_inode,
                                ) {
                                    Ok(false) => continue,
                                    Ok(true) => {}
                                    Err(e) => {
                                        clone_err = Some(e);
                                        break 'bfs;
                                    }
                                }
                            }
                            if children.try_push(m.clone()).is_err() {
                                clone_err = Some(FsError::NoMem);
                                break 'bfs;
                            }
                        }
                    }
                    for child in children.iter() {
                        let Some(cov_inode) = child.covered.as_ref() else {
                            continue;
                        };
                        let dst_cov = ResolvedPath {
                            mount: dst_parent_mount.clone(),
                            inode: cov_inode.clone(),
                            epoch: view.epoch,
                        };
                        match self.insert_mount_with_root_fs_state_and_idmap(
                            &table,
                            &mut view,
                            Some(&dst_cov),
                            child.fs.clone(),
                            Some(child.root_inode()),
                            child.flags(),
                            crate::path::MOUNT_PROP_PRIVATE,
                            Some(Arc::clone(&child.state.fs_state)),
                            child.state.source.clone(),
                            child.state.idmap.clone(),
                            &retirement,
                        ) {
                            Ok(cloned_child) => {
                                if child.is_locked() {
                                    cloned_child.mark_locked();
                                }
                                let cid = cloned_child.id;
                                if inserted_ids.try_push(cid).is_err()
                                    || queue.try_push((child.id, cloned_child, false)).is_err()
                                {
                                    let _ = view.mounts.remove(&cid);
                                    clone_err = Some(FsError::NoMem);
                                    break 'bfs;
                                }
                            }
                            Err(e) => {
                                clone_err = Some(e);
                                break 'bfs;
                            }
                        }
                    }
                }
                if let Some(err) = clone_err {
                    for &mid in inserted_ids.as_slice().iter().rev() {
                        let _ = view.mounts.remove(&mid);
                    }
                    view.recompute_covered_bloom();
                    return Err(crate::manager::fs_error_to_syscall(err));
                }
            }
            drop(view);
            self.propagate_mount_to_peers(
                bind_origin_ns_id,
                &bind_parent,
                &bind_cov_inode,
                &root_bind_for_prop,
                &retirement,
                context.user_namespace().is_root(),
            );
            return Ok(());
        }

        // Mode 3: Propagation-only change (persists MS_PRIVATE / MS_UNBINDABLE /
        // MS_SLAVE / MS_SHARED with optional MS_REC).
        if prop_bits != 0 && (flags & MS_MOVE) == 0 {
            // Linux `do_change_type` rejects any flag outside the selected
            // propagation mode, `MS_REC`, and `MS_SILENT`, and ignores `data`.
            if (flags & !(prop_bits | MS_REC | MS_SILENT)) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let new_prop = match prop_bits {
                MS_PRIVATE => crate::path::MOUNT_PROP_PRIVATE,
                MS_UNBINDABLE => crate::path::MOUNT_PROP_UNBINDABLE,
                MS_SLAVE => crate::path::MOUNT_PROP_SLAVE,
                MS_SHARED => crate::path::MOUNT_PROP_SHARED,
                _ => return Err(SyscallError::EINVAL),
            };
            let _topology = topology::write();
            let view = table.write_view();
            context
                .revalidate()
                .map_err(crate::manager::fs_error_to_syscall)?;
            let current = if covered_blocking {
                view.canonical_same_mount(&covered)
                    .map_err(crate::manager::fs_error_to_syscall)?
            } else {
                let cur = path::resolve(
                    &context,
                    &view,
                    target,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )
                .and_then(|r| r.found())
                .map_err(crate::manager::fs_error_to_syscall)?;
                if !cur.same(&covered) {
                    return Err(SyscallError::EAGAIN);
                }
                cur
            };
            if !view
                .mounts
                .get(&current.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &current.mount))
            {
                return Err(SyscallError::EINVAL);
            }
            if current.inode.ino() != current.mount.root_inode().ino() {
                return Err(SyscallError::EINVAL);
            }
            if (flags & MS_REC) != 0 {
                // Collect every affected mount ID via a single O(N log N)
                // parent->children edge index BEFORE mutating any propagation
                // mode so an allocation failure leaves the entire subtree unchanged.
                let subtree_ids = Self::collect_mount_subtree_ids(&view.mounts, current.mount.id)?;
                for &mid in subtree_ids.iter() {
                    if let Some(m) = view.mounts.get(&mid) {
                        m.set_propagation(new_prop);
                    }
                }
            } else {
                current.mount.set_propagation(new_prop);
            }
            return Ok(());
        }

        // Mode 4: MS_MOVE (atomically relocate a leaf mount point, preserving flags & propagation).
        // Linux `mount(2)` ignores `data` for `MS_MOVE`.
        if (flags & MS_MOVE) != 0 {
            let src_path = match source {
                Some(s) if !s.is_empty() => s,
                _ => return Err(SyscallError::ENOENT),
            };
            let (src_resolved, src_blocking) = self
                .lookup_using_tracked(src_path, ResolveFlags::empty(), FinalLink::Follow, &context)
                .map_err(crate::manager::fs_error_to_syscall)?;
            let topology = topology::write();
            let mutation = topology.context(&context);
            mutation
                .defer(&retirement)
                .map_err(crate::manager::fs_error_to_syscall)?;
            let old_mount = {
                let mut view = table.write_view();
                context
                    .revalidate()
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let current_src = if src_blocking {
                    view.canonical_same_mount(&src_resolved)
                        .map_err(crate::manager::fs_error_to_syscall)?
                } else {
                    let cur = path::resolve(
                        &context,
                        &view,
                        src_path,
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        false,
                    )
                    .and_then(|r| r.found())
                    .map_err(crate::manager::fs_error_to_syscall)?;
                    if !cur.same(&src_resolved) {
                        return Err(SyscallError::EAGAIN);
                    }
                    cur
                };
                let current_dst = if covered_blocking {
                    view.canonical_same_mount(&covered)
                        .map_err(crate::manager::fs_error_to_syscall)?
                } else {
                    let cur = path::resolve(
                        &context,
                        &view,
                        target,
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        false,
                    )
                    .and_then(|r| r.found())
                    .map_err(crate::manager::fs_error_to_syscall)?;
                    if !cur.same(&covered) {
                        return Err(SyscallError::EAGAIN);
                    }
                    cur
                };
                if !view
                    .mounts
                    .get(&current_src.mount.id)
                    .is_some_and(|m| Arc::ptr_eq(m, &current_src.mount))
                    || !view
                        .mounts
                        .get(&current_dst.mount.id)
                        .is_some_and(|m| Arc::ptr_eq(m, &current_dst.mount))
                {
                    return Err(SyscallError::EINVAL);
                }
                if Some(current_src.mount.id) == view.root
                    || current_src.inode.ino() != current_src.mount.root_inode().ino()
                {
                    return Err(SyscallError::EINVAL);
                }
                if !is_root_userns_priv && current_src.mount.is_locked() {
                    return Err(SyscallError::EINVAL);
                }
                // Reject moving a mount onto itself or inside its own subtree.
                let mut cursor = Some(current_dst.mount.clone());
                while let Some(m) = cursor {
                    if m.id == current_src.mount.id {
                        return Err(SyscallError::EINVAL);
                    }
                    cursor = m.parent.as_ref().map(|e| Arc::clone(e));
                }
                // Reject moving a mount that still has submounts attached (preserves Edge graph).
                if view
                    .mounts
                    .values()
                    .any(|m| m.parent.as_ref().map(|p| p.id) == Some(current_src.mount.id))
                {
                    return Err(SyscallError::EBUSY);
                }
                // Reject moving onto the namespace root `/` or onto a directory
                // already covered by another mount (stacking onto the top mount
                // root of a non-root mount point is allowed).
                if (Some(current_dst.mount.id) == view.root
                    && current_dst.inode.ino() == current_dst.mount.root_inode().ino())
                    || view.mounts.values().any(|m| {
                        m.parent_id == current_dst.mount.id
                            && m.covered_fs_id == current_dst.inode.fs_id()
                            && m.covered_ino == current_dst.inode.ino()
                    })
                {
                    return Err(SyscallError::EBUSY);
                }
                let replacement = Mount::try_represent_with_root_and_state(
                    current_src.mount.id,
                    current_src.mount.fs.clone(),
                    current_src.mount.root.clone(),
                    Some(&current_dst),
                    Arc::clone(&current_src.mount.state),
                    &retirement,
                )
                .map_err(crate::manager::fs_error_to_syscall)?;
                let prev = view.mounts.remove(&current_src.mount.id);
                if view
                    .mounts
                    .try_insert(current_src.mount.id, replacement)
                    .is_err()
                {
                    if let Some(p) = prev {
                        let _ = view.mounts.try_insert(p.id, p);
                    }
                    return Err(SyscallError::ENOMEM);
                }
                view.recompute_covered_bloom();
                prev
            };
            drop(old_mount);
            return Ok(());
        }

        // Mode 5: Standard filesystem mount.
        let fs_name = match fstype {
            Some(ft) if !ft.is_empty() => ft,
            _ => return Err(SyscallError::EINVAL),
        };
        let mut mount_flags = flags & MS_PERSISTENT_MASK;
        if !context.user_namespace().is_root() {
            // Linux SB_I_NODEV | SB_I_NOSUID equivalent for unprivileged userns mounts.
            mount_flags |= MS_NODEV | MS_NOSUID;
        }
        let mut shared_fs_state: Option<Arc<crate::path::FsWriteState>> = None;
        let fs: Arc<dyn FileSystem> = match fs_name {
            "tmpfs" | "ramfs" => {
                // Linux `shmem_fill_super` / `ramfs_fill_super` default the root
                // inode owner to the mounter's filesystem UID/GID unless overridden.
                let mut root_mode: u32 = if fs_name == "tmpfs" { 0o1777 } else { 0o755 };
                let mut root_uid: Option<u32> = context.fsuid;
                let mut root_gid: Option<u32> = context.fsgid;
                let mut max_bytes: Option<usize> = None;
                let mut max_inodes: Option<u64> = None;
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        if let Some(val) = tok.strip_prefix("mode=") {
                            let parsed =
                                u32::from_str_radix(val, 8).map_err(|_| SyscallError::EINVAL)?;
                            if parsed > 0o7777 {
                                return Err(SyscallError::EINVAL);
                            }
                            root_mode = parsed;
                        } else if let Some(val) = tok.strip_prefix("uid=") {
                            let parsed = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
                            root_uid = Some(if context.user_namespace().is_root() {
                                parsed
                            } else {
                                context
                                    .user_namespace()
                                    .map_uid_from_ns(parsed)
                                    .ok_or(SyscallError::EINVAL)?
                            });
                        } else if let Some(val) = tok.strip_prefix("gid=") {
                            let parsed = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
                            root_gid = Some(if context.user_namespace().is_root() {
                                parsed
                            } else {
                                context
                                    .user_namespace()
                                    .map_gid_from_ns(parsed)
                                    .ok_or(SyscallError::EINVAL)?
                            });
                        } else if fs_name == "tmpfs" && tok.starts_with("size=") {
                            let val = &tok["size=".len()..];
                            if val.is_empty() || val.starts_with('+') {
                                return Err(SyscallError::EINVAL);
                            }
                            if let Some(pct_str) = val.strip_suffix('%') {
                                if pct_str.starts_with('+') {
                                    return Err(SyscallError::EINVAL);
                                }
                                let pct =
                                    pct_str.parse::<usize>().map_err(|_| SyscallError::EINVAL)?;
                                if pct > 100 {
                                    return Err(SyscallError::EINVAL);
                                }
                                let pool = crate::ramfs::runtime_tmpfs_percent_base_bytes();
                                max_bytes = Some(if pct == 0 {
                                    pool
                                } else {
                                    let raw = pool
                                        .checked_mul(pct)
                                        .map(|v| v / 100)
                                        .ok_or(SyscallError::EINVAL)?;
                                    raw.div_ceil(4096).saturating_mul(4096)
                                });
                            } else {
                                let (num_str, mult): (&str, usize) = match val.as_bytes().last() {
                                    Some(b'k' | b'K') => (&val[..val.len() - 1], 1024),
                                    Some(b'm' | b'M') => (&val[..val.len() - 1], 1024 * 1024),
                                    Some(b'g' | b'G') => {
                                        (&val[..val.len() - 1], 1024 * 1024 * 1024)
                                    }
                                    _ => (val, 1),
                                };
                                if num_str.is_empty() || num_str.starts_with('+') {
                                    return Err(SyscallError::EINVAL);
                                }
                                let raw =
                                    num_str.parse::<usize>().map_err(|_| SyscallError::EINVAL)?;
                                if raw == 0 {
                                    // Linux tmpfs: size=0 disables per-mount size cap
                                    // (still bounded by global RamFS memory budget).
                                    max_bytes = Some(0);
                                } else {
                                    let bytes =
                                        raw.checked_mul(mult).ok_or(SyscallError::EINVAL)?;
                                    max_bytes = Some(
                                        bytes
                                            .checked_add(4095)
                                            .map(|b| b & !4095)
                                            .ok_or(SyscallError::EINVAL)?,
                                    );
                                }
                            }
                        } else if fs_name == "tmpfs" && tok.starts_with("nr_inodes=") {
                            let val = &tok["nr_inodes=".len()..];
                            if val.is_empty() || val.starts_with('+') {
                                return Err(SyscallError::EINVAL);
                            }
                            let (num_str, mult): (&str, u64) = match val.as_bytes().last() {
                                Some(b'k' | b'K') => (&val[..val.len() - 1], 1024),
                                Some(b'm' | b'M') => (&val[..val.len() - 1], 1024 * 1024),
                                Some(b'g' | b'G') => (&val[..val.len() - 1], 1024 * 1024 * 1024),
                                _ => (val, 1),
                            };
                            if num_str.is_empty() || num_str.starts_with('+') {
                                return Err(SyscallError::EINVAL);
                            }
                            let raw = num_str.parse::<u64>().map_err(|_| SyscallError::EINVAL)?;
                            // Linux tmpfs: nr_inodes=0 means unlimited inodes (passed through as Some(0)).
                            max_inodes = Some(raw.checked_mul(mult).ok_or(SyscallError::EINVAL)?);
                        } else if tok == "ro" {
                            mount_flags |= MS_RDONLY;
                        } else if tok == "rw" {
                            if (flags & MS_RDONLY) != 0 {
                                return Err(SyscallError::EINVAL);
                            }
                            mount_flags &= !MS_RDONLY;
                        } else if tok == "nosuid" {
                            mount_flags |= MS_NOSUID;
                        } else if tok == "nodev" {
                            mount_flags |= MS_NODEV;
                        } else if tok == "noexec" {
                            mount_flags |= MS_NOEXEC;
                        } else if tok == "nosymfollow" {
                            mount_flags |= MS_NOSYMFOLLOW;
                        } else if matches!(
                            tok,
                            "strictatime"
                                | "relatime"
                                | "noatime"
                                | "nodiratime"
                                | "diratime"
                                | "lazytime"
                                | "huge=never"
                                | "huge=always"
                                | "huge=within_size"
                                | "huge=advise"
                        ) || tok.starts_with("mpol=")
                        {
                            // Accepted standard Linux tmpfs/VFS mount options.
                        } else {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                }
                let root_uid = root_uid.ok_or(SyscallError::EOVERFLOW)?;
                let root_gid = root_gid.ok_or(SyscallError::EOVERFLOW)?;
                if fs_name == "tmpfs" {
                    crate::ramfs::RamFs::try_new_tmpfs_with_options(
                        root_mode, root_uid, root_gid, max_bytes, max_inodes,
                    )
                    .map_err(crate::manager::fs_error_to_syscall)?
                } else {
                    crate::ramfs::RamFs::try_new_with_root_attrs(root_mode, root_uid, root_gid)
                        .map_err(crate::manager::fs_error_to_syscall)?
                }
            }
            "mqueue" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "strictatime" | "relatime" | "noatime" | "nodiratime" => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                crate::ramfs::RamFs::try_new_mqueue()
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            "hugetlbfs" => {
                let page_size = crate::hugetlbfs::parse_hugetlbfs_pagesize(non_empty_data)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                crate::hugetlbfs::HugeTlbFs::try_new(page_size)
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            "virtiofs" => {
                let tag = source.unwrap_or("virtiofs0");
                let tag = if tag.is_empty() { "virtiofs0" } else { tag };
                crate::virtiofs::VirtioFs::try_new(tag)
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            "sysfs" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                // SysFs is inherently read-only.
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "strictatime" | "relatime" | "noatime" | "nodiratime" => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                mount_flags |= MS_RDONLY;
                let mount_net_ns = context
                    .with_process(|process| Arc::clone(&process.lock().net_ns))
                    .unwrap_or_else(kernel_core::net_namespace::current_or_root_net_ns);
                crate::sysfs::SysFs::try_new_for_net_ns(mount_net_ns)
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            "proc" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "strictatime" | "relatime" | "noatime" | "nodiratime"
                            | "subset=pid" => {}
                            _ if tok.starts_with("hidepid=") || tok.starts_with("gid=") => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                let mount_pid_ns = init_pid_ns
                    .or_else(|| {
                        context
                            .with_process(|process| {
                                let proc = process.lock();
                                kernel_core::owning_namespace(&proc.pid_ns_chain)
                            })
                            .flatten()
                    })
                    .or_else(|| {
                        kernel_core::current_pid()
                            .and_then(kernel_core::get_process)
                            .and_then(|process| {
                                let proc = process.lock();
                                kernel_core::owning_namespace(&proc.pid_ns_chain)
                            })
                    })
                    .unwrap_or_else(|| Arc::clone(&kernel_core::ROOT_PID_NAMESPACE));
                crate::procfs::ProcFs::try_new_for_pid_ns(mount_pid_ns)
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            "devtmpfs" | "devfs" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "nosymfollow" => mount_flags |= MS_NOSYMFOLLOW,
                            "strictatime" | "relatime" | "noatime" | "nodiratime" => {}
                            _ if tok.starts_with("mode=")
                                || tok.starts_with("size=")
                                || tok.starts_with("nr_inodes=") => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                shared_fs_state = self.devfs_write_state.read().clone();
                let guard = self.devfs.read();
                guard.as_ref().cloned().ok_or(SyscallError::ENODEV)?
            }
            "devpts" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "nosymfollow" => mount_flags |= MS_NOSYMFOLLOW,
                            "newinstance" | "strictatime" | "relatime" | "noatime"
                            | "nodiratime" => {}
                            _ if tok.starts_with("mode=")
                                || tok.starts_with("ptmxmode=")
                                || tok.starts_with("gid=")
                                || tok.starts_with("uid=") => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                if let Some(existing) = self.devpts.read().as_ref() {
                    existing.clone()
                } else {
                    crate::devpts::DevPtsFs::try_new()
                        .map_err(crate::manager::fs_error_to_syscall)?
                }
            }
            "cgroup2" => {
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "strictatime"
                            | "relatime"
                            | "noatime"
                            | "nodiratime"
                            | "nsdelegate"
                            | "memory_recursiveprot"
                            | "memory_localevents"
                            | "favordynmods" => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                crate::cgroupfs::CgroupFs::try_new().map_err(crate::manager::fs_error_to_syscall)?
            }
            "bpf" => {
                if non_empty_data.is_some() {
                    return Err(SyscallError::EINVAL);
                }
                crate::bpffs::BpfFs::try_new().map_err(crate::manager::fs_error_to_syscall)?
            }
            "tracefs" => {
                if non_empty_data.is_some() {
                    return Err(SyscallError::EINVAL);
                }
                crate::tracefs::TraceFs::try_new().map_err(crate::manager::fs_error_to_syscall)?
            }
            "overlay" => {
                let opts = non_empty_data.ok_or(SyscallError::EINVAL)?;
                let mut lowerdir_opt: Option<&str> = None;
                let mut upperdir_opt: Option<&str> = None;
                let mut workdir_opt: Option<&str> = None;
                let mut redirect_dir_explicit: Option<crate::overlayfs::RedirectDirMode> = None;
                let mut metacopy_opt = false;
                let mut userxattr_opt = false;
                for tok in opts.split(',').filter(|t| !t.is_empty()) {
                    if let Some(val) = tok.strip_prefix("lowerdir=") {
                        if val.is_empty() || lowerdir_opt.is_some() {
                            return Err(SyscallError::EINVAL);
                        }
                        lowerdir_opt = Some(val);
                    } else if let Some(val) = tok.strip_prefix("upperdir=") {
                        if val.is_empty() || upperdir_opt.is_some() {
                            return Err(SyscallError::EINVAL);
                        }
                        upperdir_opt = Some(val);
                    } else if let Some(val) = tok.strip_prefix("workdir=") {
                        if val.is_empty() || workdir_opt.is_some() {
                            return Err(SyscallError::EINVAL);
                        }
                        workdir_opt = Some(val);
                    } else if tok == "ro" {
                        mount_flags |= MS_RDONLY;
                    } else if tok == "rw" {
                        if (flags & MS_RDONLY) != 0 {
                            return Err(SyscallError::EINVAL);
                        }
                        mount_flags &= !MS_RDONLY;
                    } else if tok == "nosuid" {
                        mount_flags |= MS_NOSUID;
                    } else if tok == "nodev" {
                        mount_flags |= MS_NODEV;
                    } else if tok == "noexec" {
                        mount_flags |= MS_NOEXEC;
                    } else if tok == "redirect_dir=on" {
                        redirect_dir_explicit = Some(crate::overlayfs::RedirectDirMode::On);
                    } else if tok == "redirect_dir=off" {
                        redirect_dir_explicit = Some(crate::overlayfs::RedirectDirMode::Off);
                    } else if tok == "redirect_dir=follow" {
                        redirect_dir_explicit = Some(crate::overlayfs::RedirectDirMode::Follow);
                    } else if tok == "redirect_dir=nofollow" {
                        redirect_dir_explicit = Some(crate::overlayfs::RedirectDirMode::NoFollow);
                    } else if tok == "metacopy=on" {
                        metacopy_opt = true;
                    } else if tok == "metacopy=off" {
                        metacopy_opt = false;
                    } else if tok == "userxattr" {
                        userxattr_opt = true;
                    } else if matches!(
                        tok,
                        "strictatime"
                            | "relatime"
                            | "noatime"
                            | "nodiratime"
                            | "index=off"
                            | "index=on"
                            | "volatile"
                            | "nfs_export=off"
                            | "xino=auto"
                            | "xino=off"
                            | "xino=on"
                    ) {
                        // Accepted standard Linux overlayfs container mount options.
                    } else {
                        return Err(SyscallError::EINVAL);
                    }
                }
                let lowerdir_raw = lowerdir_opt.ok_or(SyscallError::EINVAL)?;
                if upperdir_opt.is_some() != workdir_opt.is_some() {
                    return Err(SyscallError::EINVAL);
                }
                let is_rw_overlay = upperdir_opt.is_some();
                if !is_rw_overlay {
                    mount_flags |= MS_RDONLY;
                }
                if !context.user_namespace().is_root() {
                    // Unprivileged user namespaces lack CAP_SYS_ADMIN in the initial user
                    // namespace and must never read/write `trusted.overlay.*` xattrs or
                    // enable `metacopy` / redirect creation or following.
                    userxattr_opt = true;
                }
                // Linux `ovl_fs_params_verify`:
                // - `userxattr` is incompatible with `metacopy=on` and any redirect mode
                //   other than `nofollow` (defaults to `nofollow` when unspecified).
                // - `metacopy=on` requires `redirect_dir=on` on writable mounts and
                //   redirect following (`follow` or `on` or RO default) on read-only mounts.
                let redirect_dir_mode = if userxattr_opt {
                    if metacopy_opt {
                        return Err(SyscallError::EINVAL);
                    }
                    match redirect_dir_explicit {
                        None | Some(crate::overlayfs::RedirectDirMode::NoFollow) => {
                            crate::overlayfs::RedirectDirMode::NoFollow
                        }
                        Some(_) => return Err(SyscallError::EINVAL),
                    }
                } else {
                    match (metacopy_opt, redirect_dir_explicit) {
                        (true, Some(crate::overlayfs::RedirectDirMode::NoFollow)) => {
                            return Err(SyscallError::EINVAL);
                        }
                        (
                            true,
                            Some(
                                crate::overlayfs::RedirectDirMode::Off
                                | crate::overlayfs::RedirectDirMode::Follow,
                            ),
                        ) if is_rw_overlay => {
                            return Err(SyscallError::EINVAL);
                        }
                        (true, None) => {
                            if is_rw_overlay {
                                crate::overlayfs::RedirectDirMode::On
                            } else {
                                crate::overlayfs::RedirectDirMode::Follow
                            }
                        }
                        (_, Some(mode)) => mode,
                        (false, None) => {
                            if is_rw_overlay {
                                crate::overlayfs::RedirectDirMode::Off
                            } else {
                                crate::overlayfs::RedirectDirMode::Follow
                            }
                        }
                    }
                };
                let overlay_config = crate::overlayfs::OverlayConfig {
                    redirect_dir: redirect_dir_mode,
                    metacopy: metacopy_opt,
                    userxattr: userxattr_opt,
                };

                let mount_source = match source.filter(|s| !s.is_empty()) {
                    Some(s) => Some(
                        crate::path::MountSource::try_new(s)
                            .map_err(crate::manager::fs_error_to_syscall)?,
                    ),
                    None => None,
                };

                // Pre-resolve overlay layers using releasable locks so any FUSE
                // layer or symlink is rejected BEFORE acquiring `topology::write()`.
                let mut pre_lowers: mm::AdmittedVec<(ResolvedPath, bool)> =
                    mm::AdmittedVec::new(mm::HeapClass::Vfs);
                for raw_lower in lowerdir_raw.split(':') {
                    if raw_lower.is_empty()
                        || pre_lowers.len() >= crate::overlayfs::MAX_LOWER_LAYERS
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    let (lower_path, lower_blocking) = self
                        .lookup_using_tracked(
                            raw_lower,
                            ResolveFlags::empty(),
                            FinalLink::Follow,
                            &context,
                        )
                        .map_err(crate::manager::fs_error_to_syscall)?;
                    if !lower_path.inode.is_dir() {
                        return Err(SyscallError::ENOTDIR);
                    }
                    if lower_path.mount.fs.is_userspace_blocking() {
                        return Err(SyscallError::EINVAL);
                    }
                    pre_lowers
                        .try_push((lower_path, lower_blocking))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                if pre_lowers.is_empty() {
                    return Err(SyscallError::EINVAL);
                }

                let pre_upper_work = match (upperdir_opt, workdir_opt) {
                    (Some(up_str), Some(wk_str)) => {
                        let (up_path, up_blocking) = self
                            .lookup_using_tracked(
                                up_str,
                                ResolveFlags::empty(),
                                FinalLink::Follow,
                                &context,
                            )
                            .map_err(crate::manager::fs_error_to_syscall)?;
                        let (wk_path, wk_blocking) = self
                            .lookup_using_tracked(
                                wk_str,
                                ResolveFlags::empty(),
                                FinalLink::Follow,
                                &context,
                            )
                            .map_err(crate::manager::fs_error_to_syscall)?;
                        if !up_path.inode.is_dir() || !wk_path.inode.is_dir() {
                            return Err(SyscallError::ENOTDIR);
                        }
                        if up_path.mount.fs.is_userspace_blocking()
                            || wk_path.mount.fs.is_userspace_blocking()
                        {
                            return Err(SyscallError::EINVAL);
                        }
                        Some((
                            (up_str, up_path, up_blocking),
                            (wk_str, wk_path, wk_blocking),
                        ))
                    }
                    _ => None,
                };

                // Revalidate non-blocking layers, acquire writer guards, validate
                // overlap/workdir emptiness, and publish atomically under
                // `topology::write()` + `table.view.write()`.
                let topology = topology::write();
                let mutation = topology.context(&context);
                mutation
                    .defer(&retirement)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let mut view = table.write_view();
                context
                    .revalidate()
                    .map_err(crate::manager::fs_error_to_syscall)?;

                const OVERLAY_INHERIT_RESTRICTIVE_FLAGS: u64 =
                    MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_NOSYMFOLLOW;
                let unpriv_userns = !context.user_namespace().is_root();
                if unpriv_userns {
                    // Never allow unprivileged userns overlay mounts to expose device nodes.
                    mount_flags |= MS_NODEV;
                }

                let mut resolved_lowers = mm::AdmittedVec::new(mm::HeapClass::Vfs);
                for (raw_lower, (pre_lower, lower_blocking)) in
                    lowerdir_raw.split(':').zip(pre_lowers.as_slice().iter())
                {
                    let lower_path = if *lower_blocking {
                        view.canonical_same_mount(pre_lower)
                            .map_err(crate::manager::fs_error_to_syscall)?
                    } else {
                        let cur = path::resolve(
                            &context,
                            &view,
                            raw_lower,
                            ResolveFlags::empty(),
                            FinalLink::Follow,
                            false,
                        )
                        .and_then(|r| r.found())
                        .map_err(crate::manager::fs_error_to_syscall)?;
                        if !cur.same(pre_lower) {
                            return Err(SyscallError::EAGAIN);
                        }
                        cur
                    };
                    if !lower_path.inode.is_dir() {
                        return Err(SyscallError::ENOTDIR);
                    }
                    if lower_path.mount.fs.is_userspace_blocking() {
                        return Err(SyscallError::EINVAL);
                    }
                    let lower_stat = lower_path
                        .inode
                        .stat()
                        .map_err(crate::manager::fs_error_to_syscall)?;
                    if !context.permits(&lower_stat, true, false, true) {
                        return Err(SyscallError::EACCES);
                    }
                    mount_flags |= lower_path.mount.flags() & OVERLAY_INHERIT_RESTRICTIVE_FLAGS;
                    resolved_lowers
                        .try_push(crate::overlayfs::OverlayLayer::pinned(
                            Arc::clone(&lower_path.mount.fs),
                            Arc::clone(&lower_path.inode),
                            Arc::clone(&lower_path.mount),
                        ))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }

                let (resolved_upper, resolved_work, upper_guard, work_guard) = match pre_upper_work
                {
                    Some(((up_str, pre_up, up_blocking), (wk_str, pre_wk, wk_blocking))) => {
                        let up_path = if up_blocking {
                            view.canonical_same_mount(&pre_up)
                                .map_err(crate::manager::fs_error_to_syscall)?
                        } else {
                            let cur = path::resolve(
                                &context,
                                &view,
                                up_str,
                                ResolveFlags::empty(),
                                FinalLink::Follow,
                                false,
                            )
                            .and_then(|r| r.found())
                            .map_err(crate::manager::fs_error_to_syscall)?;
                            if !cur.same(&pre_up) {
                                return Err(SyscallError::EAGAIN);
                            }
                            cur
                        };
                        let wk_path = if wk_blocking {
                            view.canonical_same_mount(&pre_wk)
                                .map_err(crate::manager::fs_error_to_syscall)?
                        } else {
                            let cur = path::resolve(
                                &context,
                                &view,
                                wk_str,
                                ResolveFlags::empty(),
                                FinalLink::Follow,
                                false,
                            )
                            .and_then(|r| r.found())
                            .map_err(crate::manager::fs_error_to_syscall)?;
                            if !cur.same(&pre_wk) {
                                return Err(SyscallError::EAGAIN);
                            }
                            cur
                        };
                        if !up_path.inode.is_dir() || !wk_path.inode.is_dir() {
                            return Err(SyscallError::ENOTDIR);
                        }
                        if up_path.mount.fs.is_userspace_blocking()
                            || wk_path.mount.fs.is_userspace_blocking()
                        {
                            return Err(SyscallError::EINVAL);
                        }
                        if up_path.mount.is_readonly() || wk_path.mount.is_readonly() {
                            return Err(SyscallError::EROFS);
                        }
                        let up_stat = up_path
                            .inode
                            .stat()
                            .map_err(crate::manager::fs_error_to_syscall)?;
                        let wk_stat = wk_path
                            .inode
                            .stat()
                            .map_err(crate::manager::fs_error_to_syscall)?;
                        // Enforce full read+write+search DAC permission on both upperdir
                        // and workdir so unprivileged overlay mounts can never target
                        // root-owned directories (e.g. `/etc`) for copy-up writes.
                        if !context.permits(&up_stat, true, true, true)
                            || !context.permits(&wk_stat, true, true, true)
                        {
                            return Err(SyscallError::EACCES);
                        }
                        if unpriv_userns {
                            let user_ns = context.user_namespace();
                            if user_ns.map_uid_to_ns(up_stat.uid).is_none()
                                || user_ns.map_gid_to_ns(up_stat.gid).is_none()
                                || user_ns.map_uid_to_ns(wk_stat.uid).is_none()
                                || user_ns.map_gid_to_ns(wk_stat.gid).is_none()
                            {
                                return Err(SyscallError::EACCES);
                            }
                        }
                        mount_flags |= up_path.mount.flags() & OVERLAY_INHERIT_RESTRICTIVE_FLAGS;
                        mount_flags |= wk_path.mount.flags() & OVERLAY_INHERIT_RESTRICTIVE_FLAGS;
                        if up_path.inode.fs_id() != wk_path.inode.fs_id() {
                            return Err(SyscallError::EINVAL);
                        }
                        if !crate::overlayfs::is_directory_empty(&wk_path.inode)
                            .map_err(crate::manager::fs_error_to_syscall)?
                        {
                            return Err(SyscallError::ENOTEMPTY);
                        }
                        let up_guard = crate::path::MountWriterGuard::try_acquire(&up_path.mount)
                            .map_err(crate::manager::fs_error_to_syscall)?;
                        let wk_guard = if !Arc::ptr_eq(&up_path.mount, &wk_path.mount) {
                            Some(
                                crate::path::MountWriterGuard::try_acquire(&wk_path.mount)
                                    .map_err(crate::manager::fs_error_to_syscall)?,
                            )
                        } else {
                            None
                        };
                        (
                            Some(crate::overlayfs::OverlayLayer::pinned(
                                Arc::clone(&up_path.mount.fs),
                                Arc::clone(&up_path.inode),
                                Arc::clone(&up_path.mount),
                            )),
                            Some(crate::overlayfs::OverlayLayer::pinned(
                                Arc::clone(&wk_path.mount.fs),
                                Arc::clone(&wk_path.inode),
                                Arc::clone(&wk_path.mount),
                            )),
                            Some(up_guard),
                            wk_guard,
                        )
                    }
                    None => (None, None, None, None),
                };

                let overlay_fs = crate::overlayfs::OverlayFs::try_new_with_config_and_guards(
                    resolved_lowers,
                    resolved_upper,
                    resolved_work,
                    overlay_config,
                    upper_guard,
                    work_guard,
                )
                .map_err(crate::manager::fs_error_to_syscall)?;
                if unpriv_userns {
                    let uid = context.fsuid.ok_or(SyscallError::EOVERFLOW)?;
                    let gid = context.fsgid.ok_or(SyscallError::EOVERFLOW)?;
                    overlay_fs.set_unpriv_userns(true, uid, gid);
                }

                let current = if covered_blocking {
                    view.canonical_same_mount(&covered)
                        .map_err(crate::manager::fs_error_to_syscall)?
                } else {
                    let cur = path::resolve(
                        &context,
                        &view,
                        target,
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        false,
                    )
                    .and_then(|r| r.found())
                    .map_err(crate::manager::fs_error_to_syscall)?;
                    if !cur.same(&covered) {
                        return Err(SyscallError::EAGAIN);
                    }
                    cur
                };
                let ovl_origin_ns_id = view.ns_id;
                let ovl_parent = current.mount.clone();
                let ovl_cov_inode = current.inode.clone();
                if init_idmap.is_some() && !overlay_fs.supports_idmap() {
                    return Err(SyscallError::EINVAL);
                }
                let created_ovl = self
                    .insert_mount_with_root_fs_state_and_idmap(
                        &table,
                        &mut view,
                        Some(&current),
                        overlay_fs,
                        None,
                        mount_flags,
                        init_propagation.unwrap_or(crate::path::MOUNT_PROP_PRIVATE),
                        shared_fs_state,
                        mount_source,
                        init_idmap.clone(),
                        &retirement,
                    )
                    .map_err(crate::manager::fs_error_to_syscall)?;
                drop(view);
                self.propagate_mount_to_peers(
                    ovl_origin_ns_id,
                    &ovl_parent,
                    &ovl_cov_inode,
                    &created_ovl,
                    &retirement,
                    context.user_namespace().is_root(),
                );
                return Ok(());
            }
            "ext2" | "ext3" | "ext4" => {
                let mut ext_opts = crate::ext2::Ext2MountOptions {
                    async_commit: true,
                    ..crate::ext2::Ext2MountOptions::default()
                };
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => mount_flags |= MS_RDONLY,
                            "rw" => {
                                if (flags & MS_RDONLY) != 0 {
                                    return Err(SyscallError::EINVAL);
                                }
                                mount_flags &= !MS_RDONLY;
                            }
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "nobarrier" | "barrier=0" => ext_opts.nobarrier = true,
                            "barrier" | "barrier=1" => ext_opts.nobarrier = false,
                            "nojournal" | "noload" => ext_opts.nojournal = true,
                            "journal_async_commit" => ext_opts.async_commit = true,
                            "noasync_commit" | "sync" => ext_opts.async_commit = false,
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                let src_path = source
                    .filter(|s| !s.is_empty())
                    .ok_or(SyscallError::EINVAL)?;
                // Resolve source through the caller's mount namespace and root
                // directory rather than bypassing VFS lookup via global names.
                let src_inode = self
                    .lookup_path(src_path)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let blk_dev = crate::devfs::block_device_from_inode(src_inode.as_ref())
                    .ok_or(SyscallError::EINVAL)?;
                if blk_dev.is_read_only() && (mount_flags & MS_RDONLY) == 0 {
                    return Err(SyscallError::EROFS);
                }
                let lease_key = Arc::as_ptr(&blk_dev) as *const () as usize;
                let parent_lease_key = blk_dev
                    .parent_name()
                    .and_then(block::get_device)
                    .map(|p| Arc::as_ptr(&p) as *const () as usize)
                    .unwrap_or(0);
                let mount_dev: Arc<dyn block::BlockDevice> = if (mount_flags & MS_RDONLY) != 0 {
                    Arc::try_new(ReadOnlyBlockDevice { inner: blk_dev })
                        .map_err(|_| SyscallError::ENOMEM)?
                } else {
                    blk_dev
                };
                crate::ext2::Ext2Fs::mount_with_options(
                    mount_dev,
                    lease_key,
                    parent_lease_key,
                    ext_opts,
                )
                .map_err(crate::manager::fs_error_to_syscall)?
            }
            "vfat" | "fat32" | "msdos" => {
                let mut fat_opts = crate::fat32::Fat32MountOptions::default();
                if (mount_flags & MS_RDONLY) != 0 {
                    fat_opts.readonly = true;
                }
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        if tok == "ro" {
                            mount_flags |= MS_RDONLY;
                            fat_opts.readonly = true;
                        } else if tok == "rw" {
                            if (flags & MS_RDONLY) != 0 {
                                return Err(SyscallError::EINVAL);
                            }
                            mount_flags &= !MS_RDONLY;
                            fat_opts.readonly = false;
                        } else if tok == "nosuid" {
                            mount_flags |= MS_NOSUID;
                        } else if tok == "nodev" {
                            mount_flags |= MS_NODEV;
                        } else if tok == "noexec" {
                            mount_flags |= MS_NOEXEC;
                        } else if let Some(val) = tok.strip_prefix("uid=") {
                            fat_opts.uid = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
                        } else if let Some(val) = tok.strip_prefix("gid=") {
                            fat_opts.gid = val.parse::<u32>().map_err(|_| SyscallError::EINVAL)?;
                        } else if let Some(val) = tok.strip_prefix("umask=") {
                            let m =
                                u16::from_str_radix(val, 8).map_err(|_| SyscallError::EINVAL)?;
                            fat_opts.fmask = m & 0o777;
                            fat_opts.dmask = m & 0o777;
                        } else if let Some(val) = tok.strip_prefix("fmask=") {
                            let m =
                                u16::from_str_radix(val, 8).map_err(|_| SyscallError::EINVAL)?;
                            fat_opts.fmask = m & 0o777;
                        } else if let Some(val) = tok.strip_prefix("dmask=") {
                            let m =
                                u16::from_str_radix(val, 8).map_err(|_| SyscallError::EINVAL)?;
                            fat_opts.dmask = m & 0o777;
                        } else if tok == "utf8"
                            || tok.starts_with("shortname=")
                            || tok.starts_with("iocharset=")
                            || tok.starts_with("codepage=")
                            || tok.starts_with("errors=")
                        {
                            // Accepted standard vfat compatibility options.
                        } else {
                            return Err(SyscallError::EINVAL);
                        }
                    }
                }
                let src_path = source
                    .filter(|s| !s.is_empty())
                    .ok_or(SyscallError::EINVAL)?;
                let src_inode = self
                    .lookup_path(src_path)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let blk_dev = crate::devfs::block_device_from_inode(src_inode.as_ref())
                    .ok_or(SyscallError::EINVAL)?;
                if blk_dev.is_read_only() && (mount_flags & MS_RDONLY) == 0 {
                    return Err(SyscallError::EROFS);
                }
                let lease_key = Arc::as_ptr(&blk_dev) as *const () as usize;
                let parent_lease_key = blk_dev
                    .parent_name()
                    .and_then(block::get_device)
                    .map(|p| Arc::as_ptr(&p) as *const () as usize)
                    .unwrap_or(0);
                let mount_dev: Arc<dyn block::BlockDevice> = if (mount_flags & MS_RDONLY) != 0 {
                    fat_opts.readonly = true;
                    Arc::try_new(ReadOnlyBlockDevice { inner: blk_dev })
                        .map_err(|_| SyscallError::ENOMEM)?
                } else {
                    blk_dev
                };
                crate::fat32::Fat32Fs::mount_with_options_and_parent(
                    mount_dev,
                    lease_key,
                    parent_lease_key,
                    fat_opts,
                )
                .map_err(crate::manager::fs_error_to_syscall)?
            }
            "iso9660" => {
                // ISO 9660 is inherently read-only (Linux `isofs_fill_super` sets SB_RDONLY).
                mount_flags |= MS_RDONLY;
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" | "rock" | "joliet" | "utf8" => {}
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                let src_path = source
                    .filter(|s| !s.is_empty())
                    .ok_or(SyscallError::EINVAL)?;
                let src_inode = self
                    .lookup_path(src_path)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let blk_dev = crate::devfs::block_device_from_inode(src_inode.as_ref())
                    .ok_or(SyscallError::EINVAL)?;
                let lease_key = Arc::as_ptr(&blk_dev) as *const () as usize;
                let parent_lease_key = blk_dev
                    .parent_name()
                    .and_then(block::get_device)
                    .map(|p| Arc::as_ptr(&p) as *const () as usize)
                    .unwrap_or(0);
                let mount_dev: Arc<dyn block::BlockDevice> =
                    Arc::try_new(ReadOnlyBlockDevice { inner: blk_dev })
                        .map_err(|_| SyscallError::ENOMEM)?;
                crate::iso9660::Iso9660Fs::mount_with_lease_keys(
                    mount_dev,
                    lease_key,
                    parent_lease_key,
                )
                .map_err(crate::manager::fs_error_to_syscall)?
            }
            "squashfs" => {
                // SquashFS is inherently read-only (Linux `squashfs_fill_super` sets SB_RDONLY).
                mount_flags |= MS_RDONLY;
                if let Some(opts) = non_empty_data {
                    for tok in opts.split(',').filter(|t| !t.is_empty()) {
                        match tok {
                            "ro" => {}
                            "nosuid" => mount_flags |= MS_NOSUID,
                            "nodev" => mount_flags |= MS_NODEV,
                            "noexec" => mount_flags |= MS_NOEXEC,
                            "errors=continue" | "errors=panic" => {}
                            _ => return Err(SyscallError::EINVAL),
                        }
                    }
                }
                let src_path = source
                    .filter(|s| !s.is_empty())
                    .ok_or(SyscallError::EINVAL)?;
                let src_inode = self
                    .lookup_path(src_path)
                    .map_err(crate::manager::fs_error_to_syscall)?;
                let blk_dev = crate::devfs::block_device_from_inode(src_inode.as_ref())
                    .ok_or(SyscallError::EINVAL)?;
                let lease_key = Arc::as_ptr(&blk_dev) as *const () as usize;
                let parent_lease_key = blk_dev
                    .parent_name()
                    .and_then(block::get_device)
                    .map(|p| Arc::as_ptr(&p) as *const () as usize)
                    .unwrap_or(0);
                let mount_dev: Arc<dyn block::BlockDevice> =
                    Arc::try_new(ReadOnlyBlockDevice { inner: blk_dev })
                        .map_err(|_| SyscallError::ENOMEM)?;
                crate::squashfs::SquashFs::mount_with_lease_keys(
                    mount_dev,
                    lease_key,
                    parent_lease_key,
                )
                .map_err(crate::manager::fs_error_to_syscall)?
            }
            s if s == "fuse" || s == "fuseblk" || s.starts_with("fuse.") => {
                let data_str = non_empty_data.ok_or(SyscallError::EINVAL)?;
                let mut fuse_opts = crate::fuse::parse_fuse_mount_options(data_str)?;
                if (mount_flags & MS_RDONLY) != 0 {
                    fuse_opts.readonly = true;
                } else if fuse_opts.readonly {
                    mount_flags |= MS_RDONLY;
                }
                for tok in data_str.split(',').filter(|t| !t.is_empty()) {
                    match tok {
                        "nosuid" => mount_flags |= MS_NOSUID,
                        "nodev" => mount_flags |= MS_NODEV,
                        "noexec" => mount_flags |= MS_NOEXEC,
                        _ => {}
                    }
                }
                let pid = kernel_core::process::current_pid().ok_or(SyscallError::ESRCH)?;
                let fh = kernel_core::process::with_process_ref(pid, |p| {
                    let proc = p.lock();
                    let desc = proc.get_fd(fuse_opts.fd).ok_or(SyscallError::EBADF)?;
                    desc.as_any()
                        .downcast_ref::<crate::traits::FileHandle>()
                        .cloned()
                        .ok_or(SyscallError::EINVAL)
                })
                .ok_or(SyscallError::ESRCH)??;
                if !fh.flags().is_readable() || !fh.flags().is_writable() {
                    return Err(SyscallError::EINVAL);
                }
                let fuse_end = fh.fuse_endpoint().ok_or(SyscallError::EINVAL)?;
                let channel = fuse_end.channel();
                crate::fuse::FuseFs::mount(channel, fuse_opts)
                    .map_err(crate::manager::fs_error_to_syscall)?
            }
            _ => return Err(SyscallError::ENODEV),
        };

        let mount_source = match source.filter(|s| !s.is_empty()) {
            Some(s) => Some(
                crate::path::MountSource::try_new(s)
                    .map_err(crate::manager::fs_error_to_syscall)?,
            ),
            None => None,
        };

        let topology = topology::write();
        let mutation = topology.context(&context);
        mutation
            .defer(&retirement)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let mut view = table.write_view();
        context
            .revalidate()
            .map_err(crate::manager::fs_error_to_syscall)?;
        let current = if covered_blocking {
            view.canonical_same_mount(&covered)
                .map_err(crate::manager::fs_error_to_syscall)?
        } else {
            let cur = path::resolve(
                &context,
                &view,
                target,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )
            .and_then(|r| r.found())
            .map_err(crate::manager::fs_error_to_syscall)?;
            if !cur.same(&covered) {
                return Err(SyscallError::EAGAIN);
            }
            cur
        };
        let origin_ns_id = view.ns_id;
        let origin_parent = current.mount.clone();
        let cov_inode = current.inode.clone();
        if init_idmap.is_some() && !fs.supports_idmap() {
            return Err(SyscallError::EINVAL);
        }
        let created_mount = self
            .insert_mount_with_root_fs_state_and_idmap(
                &table,
                &mut view,
                Some(&current),
                fs,
                None,
                mount_flags,
                init_propagation.unwrap_or(crate::path::MOUNT_PROP_PRIVATE),
                shared_fs_state,
                mount_source,
                init_idmap,
                &retirement,
            )
            .map_err(crate::manager::fs_error_to_syscall)?;
        drop(view);
        self.propagate_mount_to_peers(
            origin_ns_id,
            &origin_parent,
            &cov_inode,
            &created_mount,
            &retirement,
            context.user_namespace().is_root(),
        );
        Ok(())
    }

    /// Linux `umount2(2)` implementation supporting `MNT_FORCE`, `MNT_DETACH`,
    /// `MNT_EXPIRE`, and `UMOUNT_NOFOLLOW`.
    pub fn umount2_syscall(
        &self,
        name: &str,
        flags: u32,
        has_cap_admin: bool,
    ) -> Result<(), kernel_core::SyscallError> {
        let res = self.umount2_syscall_with_context(name, flags, has_cap_admin, None);
        if res.is_ok() {
            invalidate_exec_image_cache_all();
        }
        res
    }

    fn umount2_syscall_with_context(
        &self,
        name: &str,
        flags: u32,
        has_cap_admin: bool,
        context: Option<OperationContext>,
    ) -> Result<(), kernel_core::SyscallError> {
        use kernel_core::SyscallError;

        const MNT_FORCE: u32 = 1;
        const MNT_DETACH: u32 = 2;
        const MNT_EXPIRE: u32 = 4;
        const UMOUNT_NOFOLLOW: u32 = 8;
        const VALID_FLAGS: u32 = MNT_FORCE | MNT_DETACH | MNT_EXPIRE | UMOUNT_NOFOLLOW;

        if (flags & !VALID_FLAGS) != 0 {
            return Err(SyscallError::EINVAL);
        }
        if (flags & MNT_EXPIRE) != 0 && (flags & (MNT_FORCE | MNT_DETACH)) != 0 {
            return Err(SyscallError::EINVAL);
        }
        if name.is_empty() {
            return Err(SyscallError::ENOENT);
        }

        let context = match context {
            Some(ctx) => ctx,
            None => OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?,
        };
        Self::check_landlock_mount(&context).map_err(crate::manager::fs_error_to_syscall)?;
        let caller_owns_mount_ns = context
            .user_namespace()
            .is_same_or_ancestor_of(context.mount_namespace().owner_user_ns());
        let is_root_userns_priv =
            context.user_namespace().is_root() && (context.has_cap_sys_admin || has_cap_admin);
        let is_unpriv_userns_priv = !context.user_namespace().is_root()
            && !context.is_root_mount_ns()
            && caller_owns_mount_ns
            && (context.has_cap_sys_admin || has_cap_admin);
        if !is_root_userns_priv && !is_unpriv_userns_priv {
            return Err(SyscallError::EPERM);
        }
        if !is_root_userns_priv && (flags & MNT_FORCE) != 0 {
            return Err(SyscallError::EPERM);
        }

        let final_link = if (flags & UMOUNT_NOFOLLOW) != 0 {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let (target, target_blocking) = self
            .lookup_using_raw_tracked(
                name,
                ResolveFlags::empty(),
                final_link,
                &context,
                (flags & MNT_EXPIRE) == 0,
            )
            .map_err(crate::manager::fs_error_to_syscall)?;
        lsm::hook_file_umount(&context.subject, hash_path(name), flags as u64)
            .map_err(|_| SyscallError::EPERM)?;

        let table = self
            .ensure_namespace_table(context.mount_namespace())
            .map_err(crate::manager::fs_error_to_syscall)?;
        let removed_mounts = {
            let _topology = topology::write();
            let mut view = table.write_view();
            context
                .revalidate()
                .map_err(crate::manager::fs_error_to_syscall)?;
            let parent_is_blocking = target
                .mount
                .parent
                .as_ref()
                .is_some_and(|p| p.target().fs.is_userspace_blocking());
            if !target_blocking && !parent_is_blocking {
                let current = path::resolve_with_expire_policy(
                    &context,
                    &view,
                    name,
                    ResolveFlags::empty(),
                    final_link,
                    false,
                    (flags & MNT_EXPIRE) == 0,
                )
                .and_then(|r| r.found())
                .map_err(crate::manager::fs_error_to_syscall)?;
                if !current.same(&target) {
                    return Err(SyscallError::EAGAIN);
                }
            }
            if target.inode.ino() != target.mount.root_inode().ino() {
                return Err(SyscallError::EINVAL);
            }
            if !is_root_userns_priv && target.mount.is_locked() {
                return Err(SyscallError::EINVAL);
            }
            let target_mount_id = target.mount.id;
            if Some(target_mount_id) == view.root {
                return Err(SyscallError::EBUSY);
            }
            if !view
                .mounts
                .get(&target_mount_id)
                .is_some_and(|m| Arc::ptr_eq(m, &target.mount))
            {
                return Err(SyscallError::EINVAL);
            }
            // Release local `ResolvedPath` and `OperationContext` `Arc<Mount>`
            // clones before checking live user refcount (`Arc::strong_count == 1`
            // under `topology::write()`, with per-CPU `OPEN_PATH_CACHE` already
            // cleared by `topology::write()`).
            let caller_mount_ns = Arc::clone(context.mount_namespace());
            let caller_is_root_userns = context.user_namespace().is_root();
            let origin_ns_id = view.ns_id;
            drop(target);
            drop(context);

            let to_remove = if (flags & MNT_DETACH) == 0 {
                if view.mounts.values().any(|m| {
                    m.parent.as_ref().map(|p| p.id) == Some(target_mount_id)
                        && m.id != target_mount_id
                }) {
                    if let Some(tm) = view.mounts.get(&target_mount_id) {
                        tm.clear_expire_mark();
                    }
                    return Err(SyscallError::EBUSY);
                }
                let mut single: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
                single
                    .try_push(target_mount_id)
                    .map_err(|_| SyscallError::ENOMEM)?;
                single
            } else {
                Self::collect_mount_subtree_ids(&view.mounts, target_mount_id)?
            };

            // Ordinary unmount (and MNT_EXPIRE) must reject mounts with active users
            // (open file descriptions, process cwd/root, or live exec handles, including
            // descriptors opened before MS_MOVE/pivot_root that still share `MountState`);
            // detaching an in-use mount is reserved for `MNT_DETACH`.
            if (flags & MNT_DETACH) == 0 {
                let mut is_busy = {
                    let target_mount = view
                        .mounts
                        .get(&target_mount_id)
                        .ok_or(SyscallError::EINVAL)?;
                    Arc::strong_count(target_mount) > 1
                        || Arc::strong_count(&target_mount.state) > 1
                };
                // If `pivot_root` transitions exist in this namespace, rebind any
                // redirected process root/cwd handles (e.g. from a concurrent fork)
                // to the active root so logically-redirected handles never pin `put_old`.
                if is_busy && !view.transitions.is_empty() {
                    if let Ok(new_root_handle) =
                        view.root_path().and_then(|root| root.directory_handle())
                    {
                        let _rebound_init = Self::rebind_redirected_fs_handles_locked(
                            &caller_mount_ns,
                            &view,
                            &new_root_handle,
                        );
                    }
                    let target_mount = view
                        .mounts
                        .get(&target_mount_id)
                        .ok_or(SyscallError::EINVAL)?;
                    is_busy = Arc::strong_count(target_mount) > 1
                        || Arc::strong_count(&target_mount.state) > 1;
                }
                let target_mount = view
                    .mounts
                    .get(&target_mount_id)
                    .ok_or(SyscallError::EINVAL)?;
                if is_busy {
                    target_mount.clear_expire_mark();
                    return Err(SyscallError::EBUSY);
                }
                if (flags & MNT_EXPIRE) != 0 && !target_mount.try_mark_or_consume_expire() {
                    // First MNT_EXPIRE probe on an idle mount: mark and return EAGAIN.
                    return Err(SyscallError::EAGAIN);
                }
            }

            // For ordinary unmount, flush BEFORE mutating `view.mounts` so a
            // durability error leaves the mount table untouched. For `MNT_DETACH`,
            // defer filesystem sync until AFTER dropping the global topology write
            // lock so slow flushes never stall unrelated lookups and I/O errors
            // cannot leave the lazily-detached mount visible.
            if (flags & MNT_DETACH) == 0 {
                for &mid in to_remove.iter() {
                    if let Some(m) = view.mounts.get(&mid) {
                        match m.fs.shutdown_sync() {
                            Ok(()) | Err(FsError::NotSupported) => {}
                            Err(e) => return Err(crate::manager::fs_error_to_syscall(e)),
                        }
                    }
                }
            }

            let mut detached: mm::AdmittedVec<Arc<Mount>> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            detached
                .try_reserve(to_remove.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            let umount_prop_info = view.mounts.get(&target_mount_id).and_then(|tm| {
                let p = tm.parent.as_ref()?;
                if p.propagation() == crate::path::MOUNT_PROP_SHARED && p.peer_group() != 0 {
                    Some((
                        p.peer_group(),
                        tm.covered_fs_id,
                        tm.covered_ino,
                        tm.fs.fs_id(),
                        tm.root_inode().ino(),
                    ))
                } else {
                    None
                }
            });
            for &mid in to_remove.iter() {
                if let Some(m) = view.mounts.remove(&mid) {
                    if (flags & MNT_DETACH) != 0 && mid == target_mount_id {
                        // Disconnect the detached subtree root from its former
                        // parent edge so `..` from retained descriptors stays at
                        // the detached root instead of escaping above the mount.
                        m.mark_detached();
                    }
                    let _ = detached.try_push(m);
                }
            }
            view.recompute_covered_bloom();
            drop(view);
            if let Some((parent_pg, cov_fs, cov_ino, tgt_fs, tgt_root)) = umount_prop_info {
                self.propagate_umount_to_peers(
                    origin_ns_id,
                    parent_pg,
                    cov_fs,
                    cov_ino,
                    tgt_fs,
                    tgt_root,
                    (flags & MNT_DETACH) != 0,
                    &mut detached,
                    caller_is_root_userns,
                );
            }
            detached
        };
        if (flags & MNT_DETACH) != 0 {
            // Only flush mounts whose last reference is held exclusively by this
            // detach list (no open descriptors, no cwd/root, no remaining bind
            // aliases); busy or aliased filesystems defer cleanup until their
            // last reference drops (`Drop for Ext2Fs`), keeping blocking I/O off
            // the busy lazy-detach path.
            for m in removed_mounts.iter() {
                if Arc::strong_count(m) == 1
                    && Arc::strong_count(&m.state) == 1
                    && Arc::strong_count(&m.fs) == 1
                {
                    let _ = m.fs.shutdown_sync();
                }
            }
        }
        drop(removed_mounts);
        Ok(())
    }

    /// Collect `root_id` and every transitive descendant mount ID in `mounts`
    /// using a single sorted `(parent_id, child_id)` edge table so each mount
    /// edge is visited once (`O(N log N)` worst case even near the 4,096-mount
    /// limit) under the global topology write lock.
    fn collect_mount_subtree_ids(
        mounts: &mm::AdmittedMap<u64, Arc<Mount>>,
        root_id: u64,
    ) -> Result<mm::AdmittedVec<u64>, kernel_core::SyscallError> {
        use kernel_core::SyscallError;

        let max_nodes = mounts.len();
        let mut edges: mm::AdmittedVec<(u64, u64)> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        edges
            .try_reserve(max_nodes)
            .map_err(|_| SyscallError::ENOMEM)?;
        for m in mounts.values() {
            if let Some(ref parent) = m.parent {
                if parent.id != m.id {
                    edges
                        .try_push((parent.id, m.id))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
        }
        edges.as_mut_slice().sort_unstable();

        let mut result: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        result.try_push(root_id).map_err(|_| SyscallError::ENOMEM)?;
        let mut idx = 0usize;
        while idx < result.len() {
            let cur_parent = result[idx];
            idx += 1;
            let slice = edges.as_slice();
            let start = slice.partition_point(|&(p, _)| p < cur_parent);
            for &(p, child_id) in &slice[start..] {
                if p != cur_parent {
                    break;
                }
                if result.len() >= max_nodes {
                    break;
                }
                result
                    .try_push(child_id)
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        Ok(result)
    }

    #[inline]
    fn enforce_devfd_resolve_flags(
        inode: &Arc<dyn Inode>,
        flags: OpenFlags,
        resolve: ResolveFlags,
    ) -> Result<(), FsError> {
        if inode.as_any().is::<crate::devfs::DevFdEntryInode>() {
            // Only `O_PATH | O_NOFOLLOW` opens the fd alias inode itself without
            // traversing to the target; ordinary `O_NOFOLLOW` or restricted
            // `openat2` resolution flags must fail closed.
            if flags.is_path() && flags.is_nofollow() {
                return Ok(());
            }
            if flags.is_nofollow() || resolve.no_magiclinks() || resolve.no_symlinks() {
                return Err(FsError::SymlinkLoop);
            }
            if resolve.beneath() || resolve.in_root() || resolve.no_xdev() {
                return Err(FsError::CrossDev);
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn landlock_open_access(flags: OpenFlags, is_dir: bool) -> u64 {
        if flags.is_path() {
            return 0;
        }
        if is_dir {
            return kernel_core::syscall::LANDLOCK_ACCESS_FS_READ_DIR;
        }
        let mut req = 0u64;
        if flags.is_readable() {
            req |= kernel_core::syscall::LANDLOCK_ACCESS_FS_READ_FILE;
        }
        if flags.is_writable() {
            req |= kernel_core::syscall::LANDLOCK_ACCESS_FS_WRITE_FILE;
        }
        if flags.is_truncate() {
            req |= kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE;
        }
        req
    }

    #[inline]
    fn landlock_make_bit(file_type: FileType) -> u64 {
        match file_type {
            FileType::Directory => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_DIR,
            FileType::Regular => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG,
            FileType::Symlink => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SYM,
            FileType::CharDevice => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_CHAR,
            FileType::BlockDevice => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_BLOCK,
            FileType::Fifo => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_FIFO,
            FileType::Socket => kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SOCK,
        }
    }

    #[inline]
    fn landlock_remove_bit(is_dir: bool) -> u64 {
        if is_dir {
            kernel_core::syscall::LANDLOCK_ACCESS_FS_REMOVE_DIR
        } else {
            kernel_core::syscall::LANDLOCK_ACCESS_FS_REMOVE_FILE
        }
    }

    #[inline(never)]
    fn landlock_check_path(
        context: &OperationContext,
        view: &MountView,
        target: &ResolvedPath,
        target_parent: Option<&ResolvedPath>,
        required_access: u64,
    ) -> Result<(), FsError> {
        if required_access == 0 {
            return Ok(());
        }
        let Some(ref domain) = context.landlock_domain else {
            return Ok(());
        };
        if !domain.has_fs_restrictions() {
            return Ok(());
        }
        let mut eval = domain.fs_evaluator();
        path::walk_landlock_ancestors(target, target_parent, view, &mut eval);
        if eval.permits(required_access) {
            Ok(())
        } else {
            Err(FsError::PermDenied)
        }
    }

    /// Evaluate whether `context`'s Landlock domain allows `required_access`
    /// on a pinned `(mount, inode, parent_dir)` target (used when reopening via `/dev/fd/<N>`).
    pub(crate) fn landlock_allows_target_access(
        &self,
        context: &OperationContext,
        mount: &Arc<crate::path::Mount>,
        inode: &Arc<dyn Inode>,
        parent_dir: Option<&Arc<dyn Inode>>,
        required_access: u64,
    ) -> bool {
        if required_access == 0 {
            return true;
        }
        let Some(ref domain) = context.landlock_domain else {
            return true;
        };
        if !domain.has_fs_restrictions() {
            return true;
        }
        self.observe_locks(context, |locks| {
            let view = locks.view();
            let target = ResolvedPath {
                mount: Arc::clone(mount),
                inode: Arc::clone(inode),
                epoch: view.epoch,
            };
            let parent_rp = parent_dir.and_then(|p| {
                if path::parent_still_contains_child(mount, p, inode) {
                    Some(ResolvedPath {
                        mount: Arc::clone(mount),
                        inode: Arc::clone(p),
                        epoch: view.epoch,
                    })
                } else {
                    None
                }
            });
            Ok(Self::landlock_check_path(
                context,
                view,
                &target,
                parent_rp.as_ref(),
                required_access,
            )
            .is_ok())
        })
        .unwrap_or(false)
    }

    fn parse_dev_fd_number(path: &str) -> Option<i32> {
        let rest = path.strip_prefix("/dev/fd/")?;
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let n: i32 = rest.parse().ok()?;
        (n >= 0).then_some(n)
    }

    fn pinned_appraised_script_stat(
        pinned: &FileDescriptor,
        context: &OperationContext,
    ) -> Result<Stat, FsError> {
        let src_fh = pinned
            .as_any()
            .downcast_ref::<FileHandle>()
            .ok_or(FsError::BadFd)?;
        let mut st = src_fh.inode.stat()?;
        st.mode = FileMode::regular(0o400);
        st.uid = context.fsuid.unwrap_or(65534);
        st.gid = context.fsgid.unwrap_or(65534);
        Ok(st)
    }

    #[inline(never)]
    fn landlock_check_reparent(
        context: &OperationContext,
        view: &MountView,
        src_parent: &ResolvedPath,
        dst_parent: &ResolvedPath,
        is_dir: bool,
    ) -> Result<(), FsError> {
        if src_parent.same(dst_parent) {
            return Ok(());
        }
        let Some(ref domain) = context.landlock_domain else {
            return Ok(());
        };
        if !domain.has_fs_restrictions() {
            return Ok(());
        }
        let mut src_eval = domain.fs_evaluator();
        path::walk_landlock_ancestors(src_parent, None, view, &mut src_eval);
        let mut dst_eval = domain.fs_evaluator();
        path::walk_landlock_ancestors(dst_parent, None, view, &mut dst_eval);
        if kernel_core::syscall::LandlockFsEvaluator::permits_reparent(&src_eval, &dst_eval, is_dir)
        {
            Ok(())
        } else {
            Err(FsError::CrossDev)
        }
    }

    fn lookup_using(
        &self,
        name: &str,
        flags: ResolveFlags,
        final_link: FinalLink,
        context: &OperationContext,
    ) -> Result<ResolvedPath, FsError> {
        self.lookup_using_raw(name, flags, final_link, context, true)
    }

    fn lookup_using_tracked(
        &self,
        name: &str,
        flags: ResolveFlags,
        final_link: FinalLink,
        context: &OperationContext,
    ) -> Result<(ResolvedPath, bool), FsError> {
        self.lookup_using_raw_tracked(name, flags, final_link, context, true)
    }

    fn lookup_using_raw(
        &self,
        name: &str,
        flags: ResolveFlags,
        final_link: FinalLink,
        context: &OperationContext,
        clear_expire: bool,
    ) -> Result<ResolvedPath, FsError> {
        self.lookup_using_raw_tracked(name, flags, final_link, context, clear_expire)
            .map(|(resolved, _)| resolved)
    }

    fn lookup_using_raw_tracked(
        &self,
        name: &str,
        flags: ResolveFlags,
        final_link: FinalLink,
        context: &OperationContext,
        clear_expire: bool,
    ) -> Result<(ResolvedPath, bool), FsError> {
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        // Lockless RCU-walk fast path (skips `TOPOLOGY.read()` and `table.view.read()`).
        match path::try_resolve_rcu_walk_context(
            context,
            &table,
            None,
            name,
            flags,
            final_link,
            clear_expire,
        ) {
            path::RcuWalkOutcome::Found(resolved) => {
                let touched_blocking = resolved.mount.fs.is_userspace_blocking();
                return Ok((resolved, touched_blocking));
            }
            path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
            path::RcuWalkOutcome::Err(err) => return Err(err),
            path::RcuWalkOutcome::Fallback => {
                if flags.bits() & ResolveFlags::RESOLVE_CACHED != 0 {
                    return Err(FsError::Again);
                }
            }
        }
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        let resolved = path::resolve_with_expire_policy_locks(
            context,
            &mut locks,
            name,
            flags,
            final_link,
            false,
            clear_expire,
        )?
        .found()?;
        if clear_expire {
            resolved.mount.clear_expire_mark();
        }
        let touched_blocking =
            locks.touched_blocking() || resolved.mount.fs.is_userspace_blocking();
        Ok((resolved, touched_blocking))
    }

    #[allow(clippy::type_complexity)]
    fn lookup_using_with_canonical_path(
        &self,
        name: &str,
        flags: ResolveFlags,
        final_link: FinalLink,
        context: &OperationContext,
    ) -> Result<
        (
            ResolvedPath,
            Option<String>,
            Arc<crate::path::ExecFileHandle>,
        ),
        FsError,
    > {
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        let (resolved, canonical, binding, parent_dir) =
            path::resolve_at_with_canonical_path_and_parent_locks(
                context, &mut locks, None, name, flags, final_link,
            )?;
        Self::landlock_check_path(
            context,
            locks.view(),
            &resolved,
            parent_dir.as_ref(),
            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
        )?;
        let handle = match binding {
            path::ExecBinding::ReusedHandle(existing) => existing,
            path::ExecBinding::NewLocation(location) => {
                let handle = crate::path::ExecFileHandle::try_new(resolved.clone(), location)?;
                self.register_exec_handle(&handle)?;
                handle
            }
        };
        Ok((resolved, canonical, handle))
    }

    fn observe_locks<R>(
        &self,
        context: &OperationContext,
        observe: impl FnOnce(&mut path::ViewLock<'_>) -> Result<R, FsError>,
    ) -> Result<R, FsError> {
        if context.is_root_mount_ns() {
            if let Some(table) = self.root_mount_table.get() {
                let mut locks = path::ViewLock::new_releasable(table);
                context.revalidate()?;
                return observe(&mut locks);
            }
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        observe(&mut locks)
    }

    fn observe<R>(
        &self,
        context: &OperationContext,
        observe: impl FnOnce(&MountView) -> Result<R, FsError>,
    ) -> Result<R, FsError> {
        if context.is_root_mount_ns() {
            if let Some(table) = self.root_mount_table.get() {
                let _topology = topology::read();
                let view = table.view.read();
                context.revalidate()?;
                return observe(&view);
            }
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let _topology = topology::read();
        let view = table.view.read();
        context.revalidate()?;
        observe(&view)
    }

    #[inline]
    fn resolve_abs_root_cached(
        view: &MountView,
        name: &str,
        final_link: FinalLink,
        euid: u32,
        egid: u32,
    ) -> Result<Option<ResolvedPath>, FsError> {
        Self::resolve_abs_root_cached_with_mode(view, name, final_link, euid, egid, false)
    }

    #[inline]
    fn resolve_abs_root_cached_with_mode(
        view: &MountView,
        name: &str,
        final_link: FinalLink,
        euid: u32,
        egid: u32,
        require_all_volatile: bool,
    ) -> Result<Option<ResolvedPath>, FsError> {
        let follow = matches!(final_link, FinalLink::Follow);
        let cache_ok = name.starts_with('/')
            && !name.ends_with('/')
            && name.len() <= OPEN_PATH_CACHE_MAX_LEN
            && !name.contains('\0');
        if cache_ok {
            if let Some((root_mnt_id, root_ino)) = view.root_mount_id_and_ino() {
                let seq = topology::structural_sequence();
                if let Some(hit) = probe_open_path_cache(
                    seq,
                    view.epoch,
                    root_mnt_id,
                    root_ino,
                    euid,
                    egid,
                    follow,
                    require_all_volatile,
                    name,
                ) {
                    return Ok(Some(hit));
                }
                if view.transitions.is_empty() {
                    if let Ok(root) = view.root_path() {
                        if !root.mount.is_detached()
                            && !root.mount.is_idmapped()
                            && !root.mount.fs.is_userspace_blocking()
                            && root.mount.fs.vfs_cache_mode()
                                != crate::traits::VfsCacheMode::Disabled
                            && root.mount.fs.is_cache_healthy()
                        {
                            if let Ok(root_dac) = root.inode.dac_meta() {
                                path::populate_rcu_root_cache(
                                    root.mount.owner_ns_id(),
                                    view.epoch,
                                    &root.mount,
                                    root.inode.ino(),
                                    root_dac,
                                );
                            }
                        }
                    }
                }
                let Some((resolved, all_static, all_volatile)) =
                    path::resolve_abs_root_fast_tracked(view, name, final_link, euid, egid)?
                else {
                    return Ok(None);
                };
                if all_static
                    && !resolved.mount.is_idmapped()
                    && (!require_all_volatile || all_volatile)
                {
                    insert_open_path_cache(
                        seq,
                        view.epoch,
                        root_mnt_id,
                        root_ino,
                        euid,
                        egid,
                        follow,
                        all_volatile,
                        name,
                        &resolved,
                    );
                }
                return Ok(Some(resolved));
            }
        }
        path::resolve_abs_root_fast(view, name, final_link, euid, egid)
    }

    #[inline]
    fn resolve_fast_cached(
        view: &MountView,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        final_link: FinalLink,
        euid: u32,
        egid: u32,
    ) -> Result<Option<ResolvedPath>, FsError> {
        if name.starts_with('/') {
            return Self::resolve_abs_root_cached(view, name, final_link, euid, egid);
        }
        if name.is_empty() {
            return Ok(None);
        }
        let Some(desc) = dir_fd else {
            return Ok(None);
        };
        if desc.as_any().is::<kernel_core::syscall::MountTreeFile>() {
            return Ok(None);
        }
        let handle = desc
            .as_any()
            .downcast_ref::<FileHandle>()
            .ok_or(FsError::NotDir)?;
        if !handle.inode().is_dir() {
            return Err(FsError::NotDir);
        }
        let Some(pinned) = handle.pinned_mount() else {
            return Ok(None);
        };
        if pinned.is_idmapped() {
            return Ok(None);
        }
        let Some(active) = view.mounts.get(&pinned.id) else {
            return Ok(None);
        };
        if active.is_idmapped()
            || !Arc::ptr_eq(&active.state, &pinned.state)
            || !Arc::ptr_eq(&active.fs, &pinned.fs)
            || handle.inode().fs_id() != active.fs.fs_id()
        {
            return Ok(None);
        }
        let follow = matches!(final_link, FinalLink::Follow);
        let cache_ok =
            !name.ends_with('/') && name.len() <= OPEN_PATH_CACHE_MAX_LEN && !name.contains('\0');
        if cache_ok {
            let seq = topology::structural_sequence();
            let base_mnt_id = active.id;
            let base_ino = handle.inode().ino();
            if let Some(hit) = probe_open_path_cache(
                seq,
                view.epoch,
                base_mnt_id,
                base_ino,
                euid,
                egid,
                follow,
                false,
                name,
            ) {
                active.clear_expire_mark();
                return Ok(Some(hit));
            }
            let base = ResolvedPath {
                mount: active.clone(),
                inode: handle.inode().clone(),
                epoch: view.epoch,
            };
            let Some((resolved, all_static, all_volatile)) =
                path::resolve_rel_base_fast_tracked(view, base, name, final_link, euid, egid)?
            else {
                return Ok(None);
            };
            if all_static && !resolved.mount.is_idmapped() {
                insert_open_path_cache(
                    seq,
                    view.epoch,
                    base_mnt_id,
                    base_ino,
                    euid,
                    egid,
                    follow,
                    all_volatile,
                    name,
                    &resolved,
                );
            }
            return Ok(Some(resolved));
        }
        let base = ResolvedPath {
            mount: active.clone(),
            inode: handle.inode().clone(),
            epoch: view.epoch,
        };
        path::resolve_rel_base_fast_tracked(view, base, name, final_link, euid, egid)
            .map(|opt| opt.map(|(resolved, _, _)| resolved))
    }

    /// Lockless seqlock-validated `OPEN_PATH_CACHE` probe (zero `topology::read()`,
    /// zero `table.view.read()`, zero failed RCU-walk overhead on mountpoint-crossing
    /// hot paths like `/tmp/...`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn try_probe_open_path_cache_fast(
        table: &path::NamespaceMountTable,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        final_link: FinalLink,
        euid: u32,
        egid: u32,
        event_seq: u64,
        require_all_volatile: bool,
    ) -> Option<ResolvedPath> {
        if name.is_empty()
            || name.ends_with('/')
            || name.len() > OPEN_PATH_CACHE_MAX_LEN
            || name.contains('\0')
        {
            return None;
        }
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return None;
        }
        let (topo_seq, _dir_meta_gen) = topology::try_begin_rcu_walk()?;
        let struct_seq = topology::structural_sequence();
        let epoch = table.rcu_epoch();
        let (base_mnt_id, base_ino, dir_pinned) = if name.starts_with('/') {
            let root_mnt_id = table.rcu_root_mount_id();
            let root_ino = table.rcu_root_ino();
            if root_mnt_id == 0 || root_ino == 0 {
                return None;
            }
            (root_mnt_id, root_ino, None)
        } else {
            let desc = dir_fd?;
            if desc.as_any().is::<kernel_core::syscall::MountTreeFile>() {
                return None;
            }
            let handle = desc.as_any().downcast_ref::<FileHandle>()?;
            if !handle.inode().is_dir() {
                return None;
            }
            let pinned = handle.pinned_mount()?;
            if pinned.is_detached()
                || pinned.is_idmapped()
                || pinned.owner_ns_id() != table.ns_id()
                || handle.inode().fs_id() != pinned.fs.fs_id()
            {
                return None;
            }
            (pinned.id, handle.inode().ino(), Some(pinned))
        };
        let follow = matches!(final_link, FinalLink::Follow);
        let hit = probe_open_path_cache(
            struct_seq,
            epoch,
            base_mnt_id,
            base_ino,
            euid,
            egid,
            follow,
            require_all_volatile,
            name,
        )?;
        if !topology::validate_rcu_walk(topo_seq)
            || table.rcu_epoch() != epoch
            || kernel_core::process::syscall_slow_event_seq() != event_seq
        {
            return None;
        }
        if let Some(pinned) = dir_pinned {
            pinned.clear_expire_mark();
        }
        Some(hit)
    }

    #[inline]
    fn extract_fast_rcu_dir_base(
        table: &path::NamespaceMountTable,
        dir_fd: Option<&FileDescriptor>,
    ) -> Option<ResolvedPath> {
        let desc = dir_fd?;
        if desc.as_any().is::<kernel_core::syscall::MountTreeFile>() {
            return None;
        }
        let handle = desc.as_any().downcast_ref::<FileHandle>()?;
        if !handle.inode().is_dir() {
            return None;
        }
        let pinned = handle.pinned_mount()?;
        if pinned.is_detached()
            || pinned.is_idmapped()
            || pinned.owner_ns_id() != table.ns_id()
            || handle.inode().fs_id() != pinned.fs.fs_id()
        {
            return None;
        }
        Some(ResolvedPath {
            mount: pinned.clone(),
            inode: handle.inode().clone(),
            epoch: table.rcu_epoch(),
        })
    }

    /// Zero-`OperationContext` fast path for `stat`/`lstat`/`newfstatat`/`statx`
    /// on absolute paths or `dirfd`-relative paths in root mount/user namespace.
    pub fn fast_stat_at(
        &self,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        follow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<(Stat, u64)>, FsError> {
        if !lsm::is_permissive_noop() || Self::parse_dev_fd_number(name).is_some() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        // Lockless seqlock-validated `OPEN_PATH_CACHE` probe first (handles
        // mountpoint-crossing hot paths like `/tmp/...` with zero topology/view
        // locks and zero failed RCU-walk overhead).
        let fast_resolved = if let Some(r) = Self::try_probe_open_path_cache_fast(
            table, dir_fd, name, final_link, euid, egid, event_seq, false,
        ) {
            Some(r)
        } else if !table.rcu_has_transitions() {
            let rcu_base = if name.starts_with('/') {
                None
            } else {
                Self::extract_fast_rcu_dir_base(table, dir_fd)
            };
            match path::try_resolve_rcu_walk_fast(
                table,
                rcu_base.as_ref(),
                name,
                final_link,
                euid,
                egid,
                event_seq,
            ) {
                path::RcuWalkOutcome::Found(r) => Some(r),
                path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
                path::RcuWalkOutcome::Err(err) => return Err(err),
                path::RcuWalkOutcome::Fallback => None,
            }
        } else {
            None
        };
        let resolved = if let Some(r) = fast_resolved {
            r
        } else {
            let _topology = topology::read();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            match Self::resolve_fast_cached(&view, dir_fd, name, final_link, euid, egid)? {
                Some(r) => r,
                None => return Ok(None),
            }
        };
        if resolved.mount.is_idmapped() {
            return Ok(None);
        }
        resolved.mount.clear_expire_mark();
        let stat = resolved.inode.stat()?;
        Ok(Some((stat, resolved.mount.id)))
    }

    /// Zero-`OperationContext` fast path for `stat`/`lstat`/`newfstatat`/`statx`
    /// on absolute paths in root mount/user namespace with default root & empty groups.
    pub fn fast_stat_abs(
        &self,
        name: &str,
        follow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<(Stat, u64)>, FsError> {
        self.fast_stat_at(None, name, follow, euid, egid, event_seq)
    }

    /// Zero-`OperationContext` fast path for `access`/`faccessat`/`faccessat2`
    /// on absolute paths or `dirfd`-relative paths.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_access_at(
        &self,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        mode: i32,
        follow: bool,
        check_uid: u32,
        check_gid: u32,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if mode & !7 != 0 {
            return Err(FsError::Invalid);
        }
        // N-15: When effective and real IDs differ (e.g. setuid / access(2) without
        // AT_EACCESS), fall back to slow-path `access_at` so directory traversal
        // and final DAC checks both run under real UID/GID.
        if check_uid != euid || check_gid != egid {
            return Ok(None);
        }
        if !lsm::is_permissive_noop() || Self::parse_dev_fd_number(name).is_some() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let fast_resolved = if let Some(r) = Self::try_probe_open_path_cache_fast(
            table, dir_fd, name, final_link, euid, egid, event_seq, false,
        ) {
            Some(r)
        } else if !table.rcu_has_transitions() {
            let rcu_base = if name.starts_with('/') {
                None
            } else {
                Self::extract_fast_rcu_dir_base(table, dir_fd)
            };
            match path::try_resolve_rcu_walk_fast(
                table,
                rcu_base.as_ref(),
                name,
                final_link,
                euid,
                egid,
                event_seq,
            ) {
                path::RcuWalkOutcome::Found(r) => Some(r),
                path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
                path::RcuWalkOutcome::Err(err) => return Err(err),
                path::RcuWalkOutcome::Fallback => None,
            }
        } else {
            None
        };
        let resolved = if let Some(r) = fast_resolved {
            r
        } else {
            let _topology = topology::read();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            match Self::resolve_fast_cached(&view, dir_fd, name, final_link, euid, egid)? {
                Some(r) => r,
                None => return Ok(None),
            }
        };
        if resolved.mount.is_idmapped() {
            return Ok(None);
        }
        resolved.mount.clear_expire_mark();
        // `root_abs_fast` guarantees `euid == 0 <=> CAP_DAC_OVERRIDE & CAP_DAC_READ_SEARCH`.
        let has_dac_caps = check_uid == 0;
        // F_OK (mode == 0) only tests existence; R_OK (mode == 4) with
        // CAP_DAC_READ_SEARCH always succeeds on any resolved inode without
        // acquiring inode metadata locks to build a full `Stat`.
        if mode == 0 || (has_dac_caps && (mode & 3) == 0) {
            return Ok(Some(()));
        }
        let stat = resolved.inode.stat()?;
        if (mode & 2 != 0)
            && resolved.mount.is_readonly()
            && !matches!(
                stat.mode.file_type,
                FileType::CharDevice | FileType::BlockDevice | FileType::Fifo | FileType::Socket
            )
        {
            return Err(FsError::ReadOnly);
        }
        if (mode & 1 != 0)
            && stat.mode.is_file()
            && (resolved.mount.is_noexec() || (stat.mode.perm & 0o111) == 0)
        {
            return Err(FsError::PermDenied);
        }
        if !permission_bits_allow_with_caps(
            Some(check_uid),
            Some(check_gid),
            &[],
            &stat,
            mode & 4 != 0,
            mode & 2 != 0,
            mode & 1 != 0,
            has_dac_caps,
            has_dac_caps,
        ) {
            return Err(FsError::PermDenied);
        }
        Ok(Some(()))
    }

    /// Zero-`OperationContext` fast path for `access`/`faccessat2` on absolute paths.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_access_abs(
        &self,
        name: &str,
        mode: i32,
        follow: bool,
        check_uid: u32,
        check_gid: u32,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        self.fast_access_at(
            None, name, mode, follow, check_uid, check_gid, euid, egid, event_seq,
        )
    }

    /// Zero-`OperationContext` fast path for `readlink`/`readlinkat` on absolute
    /// or `dirfd`-relative paths.
    pub fn fast_readlink_at_into(
        &self,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        dst: &mut [u8],
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<usize>, FsError> {
        if !lsm::is_permissive_noop() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let resolved = {
            let _topology = topology::read();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            match Self::resolve_fast_cached(&view, dir_fd, name, FinalLink::Return, euid, egid)? {
                Some(r) => r,
                None => return Ok(None),
            }
        };
        resolved.mount.clear_expire_mark();
        if !resolved.inode.is_symlink() {
            return Err(FsError::Invalid);
        }
        let mut small = [0u8; 256];
        let size = resolved.inode.read_at(0, &mut small)?;
        if size >= small.len() {
            return Ok(None);
        }
        core::str::from_utf8(&small[..size]).map_err(|_| FsError::Invalid)?;
        let copy_len = size.min(dst.len());
        dst[..copy_len].copy_from_slice(&small[..copy_len]);
        Ok(Some(copy_len))
    }

    /// Zero-`OperationContext` fast path for `readlink`/`readlinkat` on absolute paths.
    pub fn fast_readlink_abs_into(
        &self,
        name: &str,
        dst: &mut [u8],
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<usize>, FsError> {
        self.fast_readlink_at_into(None, name, dst, euid, egid, event_seq)
    }

    /// Zero-`OperationContext` fast path for `statfs` on absolute paths.
    pub fn fast_statfs_abs(
        &self,
        name: &str,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<crate::types::FsStat>, FsError> {
        if !lsm::is_permissive_noop() || Self::parse_dev_fd_number(name).is_some() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        // Fast path for root `"/"` (`ustat` / `statfs("/")`): read root mount's
        // `statfs()` directly under `table.view.read()` with zero `Arc` clones
        // and no `topology::read()` or path walk when the root is volatile in-memory.
        if name == "/" {
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            if let Some(root_id) = view.root {
                if let Some(mount) = view.mounts.get(&root_id) {
                    if mount.fs.is_volatile_noop_fsync() {
                        mount.clear_expire_mark();
                        let mut stat = mount.fs.statfs()?;
                        stat.f_flags |= mount.statfs_flags();
                        return Ok(Some(stat));
                    }
                }
            }
        }
        // Lockless seqlock-validated `OPEN_PATH_CACHE` probe first (only for
        // all-volatile mount chains where persistent `io_faulted` cannot occur,
        // preserving `EIO` from `lookup_cached` on unhealthy ext2/ext4 mounts).
        let fast_resolved = if let Some(r) = Self::try_probe_open_path_cache_fast(
            table,
            None,
            name,
            FinalLink::Follow,
            euid,
            egid,
            event_seq,
            true,
        ) {
            Some(r)
        } else if !table.rcu_has_transitions() {
            match path::try_resolve_rcu_walk_fast(
                table,
                None,
                name,
                FinalLink::Follow,
                euid,
                egid,
                event_seq,
            ) {
                path::RcuWalkOutcome::Found(r) if r.mount.fs.is_volatile_noop_fsync() => Some(r),
                path::RcuWalkOutcome::Found(_) => None,
                path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
                path::RcuWalkOutcome::Err(err) => return Err(err),
                path::RcuWalkOutcome::Fallback => None,
            }
        } else {
            None
        };
        let resolved = if let Some(r) = fast_resolved {
            r
        } else {
            let _topology = topology::read();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            match Self::resolve_abs_root_cached_with_mode(
                &view,
                name,
                FinalLink::Follow,
                euid,
                egid,
                true,
            )? {
                Some(r) => r,
                None => return Ok(None),
            }
        };
        resolved.mount.clear_expire_mark();
        let mut stat = resolved.mount.fs.statfs()?;
        stat.f_flags |= resolved.mount.statfs_flags();
        Ok(Some(stat))
    }

    /// Zero-`OperationContext` fast path for pure `O_RDONLY` opens on existing
    /// regular files via absolute or `dirfd`-relative paths in root mount/user namespace.
    pub fn fast_open_rdonly_at(
        &self,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        open_flags: u32,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<(FileDescriptor, u64, u64)>, FsError> {
        if !lsm::is_permissive_noop()
            || lsm::ima_mode() != lsm::ImaMode::Disabled
            || Self::parse_dev_fd_number(name).is_some()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let flags = OpenFlags::new(open_flags);
        // Only handle pure read-only non-creating, non-truncating, non-path,
        // non-directory-only opens of existing regular files.
        const ALLOWED_MASK: u32 = 0o2000000 // O_CLOEXEC
            | OpenFlags::O_NONBLOCK
            | OpenFlags::O_NOFOLLOW
            | 0o1000000 // O_NOATIME
            | 0o100000; // O_LARGEFILE
        if (open_flags & !ALLOWED_MASK) != 0 {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if flags.is_nofollow() {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let fast_resolved = if let Some(r) = Self::try_probe_open_path_cache_fast(
            table, dir_fd, name, final_link, euid, egid, event_seq, false,
        ) {
            Some(r)
        } else if !table.rcu_has_transitions() {
            let rcu_base = if name.starts_with('/') {
                None
            } else {
                Self::extract_fast_rcu_dir_base(table, dir_fd)
            };
            match path::try_resolve_rcu_walk_fast(
                table,
                rcu_base.as_ref(),
                name,
                final_link,
                euid,
                egid,
                event_seq,
            ) {
                path::RcuWalkOutcome::Found(r) => Some(r),
                path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
                path::RcuWalkOutcome::Err(err) => return Err(err),
                path::RcuWalkOutcome::Fallback => None,
            }
        } else {
            None
        };
        let resolved = if let Some(r) = fast_resolved {
            r
        } else {
            let _topology = topology::read();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            match Self::resolve_fast_cached(&view, dir_fd, name, final_link, euid, egid)? {
                Some(r) => r,
                None => return Ok(None),
            }
        };
        if resolved.inode.is_symlink() {
            return Err(FsError::SymlinkLoop);
        }
        // Always route `/dev/fd/<N>` opens through the full credential-aware open path
        // so `DevFdEntryInode` / `DevFdSpecialTargetInode` receive an `OperationContext`.
        if resolved
            .inode
            .as_any()
            .is::<crate::devfs::DevFdEntryInode>()
            || resolved
                .inode
                .as_any()
                .is::<crate::devfs::DevFdSpecialTargetInode>()
        {
            return Ok(None);
        }
        let stat = resolved.inode.stat()?;
        if stat.mode.file_type != FileType::Regular {
            return Ok(None);
        }
        let has_dac_caps = euid == 0;
        if !permission_bits_allow_with_caps(
            Some(euid),
            Some(egid),
            &[],
            &stat,
            true,
            false,
            false,
            has_dac_caps,
            has_dac_caps,
        ) {
            return Err(FsError::PermDenied);
        }
        resolved.mount.clear_expire_mark();
        let prepared = PreparedFileHandle::try_new()?.bind_mount_only_owned(resolved.mount);
        let fd = resolved.inode.open(flags, prepared)?;
        if fd.is_namespace_fd() {
            return Ok(None);
        }
        Ok(Some((fd, stat.dev, stat.ino)))
    }

    /// Zero-`OperationContext` fast path for pure `O_RDONLY` opens on existing
    /// regular files via absolute paths in root mount/user namespace.
    pub fn fast_open_rdonly_abs(
        &self,
        name: &str,
        open_flags: u32,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<(FileDescriptor, u64, u64)>, FsError> {
        self.fast_open_rdonly_at(None, name, open_flags, euid, egid, event_seq)
    }

    /// Zero-`OperationContext` single-lock fast path for creating a brand-new
    /// regular file (`open`/`openat` with `O_CREAT`) on an absolute path.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_open_create_abs(
        &self,
        name: &str,
        open_flags: u32,
        mode: u32,
        umask: u16,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<FileDescriptor>, FsError> {
        if !lsm::is_permissive_noop()
            || lsm::ima_mode() != lsm::ImaMode::Disabled
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let flags = OpenFlags::new(open_flags);
        const ALLOWED_MASK: u32 = OpenFlags::O_ACCMODE
            | OpenFlags::O_CREAT
            | OpenFlags::O_EXCL
            | OpenFlags::O_TRUNC
            | OpenFlags::O_APPEND
            | OpenFlags::O_NONBLOCK
            | OpenFlags::O_NOFOLLOW
            | 0o2000000 // O_CLOEXEC
            | 0o100000; // O_LARGEFILE
        if (open_flags & !ALLOWED_MASK) != 0 || !flags.is_create() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let prepared = PreparedFileHandle::try_new()?;
        let (mount, inode, writer_guard) = {
            let topology = topology::write_targeted();
            let view = table.view.read();
            if kernel_core::process::syscall_slow_event_seq() != event_seq {
                return Ok(None);
            }
            let Some((parent, leaf, trailing)) =
                path::resolve_parent_abs_root_fast(&view, name, euid, egid)?
            else {
                return Ok(None);
            };
            if trailing {
                return Err(FsError::IsDir);
            }
            if parent.mount.fs.lookup(&parent.inode, leaf).is_ok() {
                if flags.is_exclusive() {
                    return Err(FsError::Exists);
                }
                return Ok(None);
            }
            if parent.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let parent_stat = parent.inode.stat()?;
            if (parent_stat.mode.perm & 0o2000) != 0 {
                return Ok(None);
            }
            if !permission_bits_allow_with_caps(
                Some(euid),
                Some(egid),
                &[],
                &parent_stat,
                false,
                true,
                true,
                euid == 0,
                euid == 0,
            ) {
                return Err(FsError::PermDenied);
            }
            let writer_guard = if flags.is_writable() || flags.is_truncate() {
                Some(crate::path::MountWriterGuard::try_acquire(&parent.mount)?)
            } else {
                None
            };
            let mut eff_perm = ((mode as u16) & 0o7777) & !umask;
            if euid != 0 {
                eff_perm &= !0o6000;
            }
            let mutation = topology.setup(euid, egid);
            crate::cache::invalidate_for_create(&parent.mount.fs, parent.inode.ino(), leaf);
            let inode = parent.mount.fs.create(
                &parent.inode,
                leaf,
                FileMode::regular(eff_perm),
                &mutation,
            )?;
            crate::cache::on_inode_created(&parent.mount.fs, inode.ino(), inode.is_dir());
            parent.mount.clear_expire_mark();
            (parent.mount, inode, writer_guard)
        };
        let inode_write_guard = if flags.is_writable() {
            Some(crate::traits::InodeWriteGuard::try_acquire(&inode)?)
        } else {
            None
        };
        let prepared = prepared
            .with_writer_guard(writer_guard)
            .with_inode_write_guard(inode_write_guard)
            .bind_mount_only_owned(mount);
        let fd = inode.open(flags, prepared)?;
        Ok(Some(fd))
    }

    /// Zero-`OperationContext` single-lock fast path for `mkdir`/`mkdirat(AT_FDCWD, abs, mode)`.
    pub fn fast_mkdir_abs(
        &self,
        name: &str,
        mode: u32,
        umask: u16,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let topology = topology::write_targeted();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some((parent, leaf, _trailing)) =
            path::resolve_parent_abs_root_fast(&view, name, euid, egid)?
        else {
            return Ok(None);
        };
        if parent.mount.fs.lookup(&parent.inode, leaf).is_ok() {
            return Err(FsError::Exists);
        }
        if parent.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let parent_stat = parent.inode.stat()?;
        if (parent_stat.mode.perm & 0o2000) != 0 {
            return Ok(None);
        }
        if !permission_bits_allow_with_caps(
            Some(euid),
            Some(egid),
            &[],
            &parent_stat,
            false,
            true,
            true,
            euid == 0,
            euid == 0,
        ) {
            return Err(FsError::PermDenied);
        }
        let eff_perm = ((mode as u16) & 0o7777) & !umask;
        let mutation = topology.setup(euid, egid);
        crate::cache::invalidate_for_create(&parent.mount.fs, parent.inode.ino(), leaf);
        let created = parent.mount.fs.create(
            &parent.inode,
            leaf,
            FileMode::directory(eff_perm),
            &mutation,
        )?;
        crate::cache::on_inode_created(&parent.mount.fs, created.ino(), created.is_dir());
        parent.mount.clear_expire_mark();
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `chmod`/`fchmodat` on
    /// absolute paths in root mount/user namespace with empty groups and
    /// permissive LSM.
    pub fn fast_chmod_abs(
        &self,
        name: &str,
        mode: u32,
        nofollow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop() || kernel_core::fs_notify::has_active_watches() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if nofollow {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let mut topology = topology::write_inode_metadata();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some(resolved) = Self::resolve_abs_root_cached(&view, name, final_link, euid, egid)?
        else {
            return Ok(None);
        };
        resolved.mount.clear_expire_mark();
        if resolved.mount.fs.fs_type() == "overlay" || resolved.inode.is_disk_backed() {
            return Ok(None);
        }
        if resolved.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let stat = resolved.inode.stat()?;
        if stat.mode.is_symlink() {
            return Err(FsError::OpNotSupp);
        }
        if euid != 0 && euid != stat.uid {
            return Err(FsError::NotPermitted);
        }
        if stat.mode.is_dir() {
            topology.mark_structural();
        }
        let mut new_perm = (mode & 0o7777) as u16;
        if euid != 0 && (new_perm & 0o2000 != 0) && egid != stat.gid {
            new_perm &= !0o2000;
        }
        let mutation = topology.setup(euid, egid);
        let attr = crate::types::SetAttr {
            mode: Some(new_perm),
            ..Default::default()
        };
        resolved.inode.setattr(&attr, &mutation)?;
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `chown`/`lchown`/`fchownat(AT_FDCWD, abs, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_chown_abs(
        &self,
        name: &str,
        uid: u32,
        gid: u32,
        nofollow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop() || kernel_core::fs_notify::has_active_watches() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if nofollow {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let mut topology = topology::write_inode_metadata();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some(resolved) = Self::resolve_abs_root_cached(&view, name, final_link, euid, egid)?
        else {
            return Ok(None);
        };
        resolved.mount.clear_expire_mark();
        if resolved.mount.fs.fs_type() == "overlay" || resolved.inode.is_disk_backed() {
            return Ok(None);
        }
        if resolved.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let req_uid = (uid != u32::MAX).then_some(uid);
        let req_gid = (gid != u32::MAX).then_some(gid);
        let stat = resolved.inode.stat()?;
        if euid != 0 {
            if euid != stat.uid {
                return Err(FsError::NotPermitted);
            }
            if let Some(new_u) = req_uid {
                if new_u != stat.uid {
                    return Err(FsError::NotPermitted);
                }
            }
            if let Some(new_g) = req_gid {
                if new_g != stat.gid && new_g != egid {
                    return Err(FsError::NotPermitted);
                }
            }
        }
        if stat.mode.is_dir() {
            topology.mark_structural();
        }
        let mutation = topology.setup(euid, egid);
        let attr = crate::types::SetAttr {
            uid: req_uid,
            gid: req_gid,
            clear_setid: req_uid.is_some() || req_gid.is_some(),
            ..Default::default()
        };
        resolved.inode.setattr(&attr, &mutation)?;
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `truncate(abs, length)`.
    pub fn fast_truncate_abs(
        &self,
        name: &str,
        length: u64,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let _topology = topology::read();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some(resolved) =
            Self::resolve_abs_root_cached(&view, name, FinalLink::Follow, euid, egid)?
        else {
            return Ok(None);
        };
        resolved.mount.clear_expire_mark();
        // Disk truncate can span several reclaim slices. Let the slow path
        // pin the mount and drop the topology/view guards before starting I/O.
        if resolved.mount.fs.fs_type() == "overlay"
            || resolved.inode.as_any().is::<crate::ext2::Ext2Inode>()
        {
            return Ok(None);
        }
        if resolved.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let stat = resolved.inode.stat()?;
        if stat.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        if kernel_core::swap::is_active_swap_inode(stat.dev, stat.ino) {
            return Err(FsError::Busy);
        }
        if (stat.mode.perm & 0o4000) != 0
            || ((stat.mode.perm & 0o2000) != 0 && (stat.mode.perm & 0o0010) != 0)
        {
            return Ok(None);
        }
        if euid != 0 {
            let perm = stat.mode.perm;
            let allowed = if euid == stat.uid {
                (perm & 0o200) != 0
            } else if egid == stat.gid {
                (perm & 0o020) != 0
            } else {
                (perm & 0o002) != 0
            };
            if !allowed {
                return Err(FsError::PermDenied);
            }
        }
        let _inode_write_guard = crate::traits::InodeWriteGuard::try_acquire(&resolved.inode)?;
        resolved.inode.truncate(length)?;
        invalidate_exec_image_cache_ino(stat.ino);
        Ok(Some(()))
    }

    /// Zero-`OperationContext` fast path for `chdir(abs)` in root mount/user namespace.
    pub fn fast_chdir_abs(
        &self,
        name: &str,
        fs_ptr: usize,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if fs_ptr == 0 || !lsm::is_permissive_noop() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let _topology = topology::read();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some(resolved) =
            Self::resolve_abs_root_cached(&view, name, FinalLink::Follow, euid, egid)?
        else {
            return Ok(None);
        };
        resolved.mount.clear_expire_mark();
        let stat = resolved.inode.stat()?;
        if !stat.mode.is_dir() {
            return Err(FsError::NotDir);
        }
        if euid != 0 {
            let perm = stat.mode.perm;
            let allowed = if euid == stat.uid {
                (perm & 0o100) != 0
            } else if egid == stat.gid {
                (perm & 0o010) != 0
            } else {
                (perm & 0o001) != 0
            };
            if !allowed {
                return Err(FsError::PermDenied);
            }
        }
        // Fast no-op when `chdir(abs)` already targets the current working directory.
        let fs_handle = unsafe { &*(fs_ptr as *const kernel_core::fs_context::FsContextHandle) };
        let fs_state = fs_handle.state();
        if let Some(ref cur_cwd) = fs_state.cwd {
            if path::directory_handle_same_inode(cur_cwd, &resolved.inode) {
                return Ok(Some(()));
            }
        }
        Ok(None)
    }

    /// Zero-`OperationContext` single-lock fast path for `utimensat`/`futimesat`/`utimes`/`utime`
    /// on absolute or `dirfd`-relative paths in root mount/user namespace with empty groups
    /// and permissive LSM.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_utimens_at(
        &self,
        dir_fd: Option<&FileDescriptor>,
        name: &str,
        atime: kernel_core::syscall::VfsUtimeSpec,
        mtime: kernel_core::syscall::VfsUtimeSpec,
        nofollow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        use kernel_core::syscall::VfsUtimeSpec;
        if !lsm::is_permissive_noop() || kernel_core::fs_notify::has_active_watches() {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if nofollow {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let both_omit = matches!(atime, VfsUtimeSpec::Omit) && matches!(mtime, VfsUtimeSpec::Omit);
        let mut topology = topology::write_inode_metadata();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some(resolved) =
            Self::resolve_fast_cached(&view, dir_fd, name, final_link, euid, egid)?
        else {
            return Ok(None);
        };
        if resolved.mount.is_idmapped() {
            return Ok(None);
        }
        resolved.mount.clear_expire_mark();
        if both_omit {
            let _ = resolved.inode.stat()?;
            return Ok(Some(()));
        }
        if resolved.mount.fs.fs_type() == "overlay" || resolved.inode.is_disk_backed() {
            return Ok(None);
        }
        if resolved.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let has_explicit_set =
            matches!(atime, VfsUtimeSpec::Set { .. }) || matches!(mtime, VfsUtimeSpec::Set { .. });
        let stat = resolved.inode.stat()?;
        if stat.mode.is_dir() {
            topology.mark_structural();
        }
        if euid != 0 && euid != stat.uid {
            if has_explicit_set {
                return Err(FsError::NotPermitted);
            }
            if !permission_bits_allow_with_caps(
                Some(euid),
                Some(egid),
                &[],
                &stat,
                false,
                true,
                false,
                euid == 0,
                euid == 0,
            ) {
                return Err(FsError::PermDenied);
            }
        }
        let need_now = matches!(atime, VfsUtimeSpec::Now) || matches!(mtime, VfsUtimeSpec::Now);
        let now = if need_now {
            crate::types::TimeSpec::realtime_now()
        } else {
            crate::types::TimeSpec { sec: 0, nsec: 0 }
        };
        let to_ts = |spec: VfsUtimeSpec| -> Option<crate::types::TimeSpec> {
            match spec {
                VfsUtimeSpec::Omit => None,
                VfsUtimeSpec::Now => Some(now),
                VfsUtimeSpec::Set { sec, nsec } => Some(crate::types::TimeSpec { sec, nsec }),
            }
        };
        let mutation = topology.setup(euid, egid);
        let attr = crate::types::SetAttr {
            atime: to_ts(atime),
            mtime: to_ts(mtime),
            ..Default::default()
        };
        resolved.inode.setattr(&attr, &mutation)?;
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `utimensat(AT_FDCWD, abs, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_utimens_abs(
        &self,
        name: &str,
        atime: kernel_core::syscall::VfsUtimeSpec,
        mtime: kernel_core::syscall::VfsUtimeSpec,
        nofollow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        self.fast_utimens_at(None, name, atime, mtime, nofollow, euid, egid, event_seq)
    }

    /// Zero-`OperationContext` single-lock fast path for `unlink`/`unlinkat(AT_FDCWD, abs, 0)`.
    pub fn fast_unlink_abs(
        &self,
        name: &str,
        must_dir: Option<bool>,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let topology = topology::write_targeted();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let Some((parent, leaf, trailing)) =
            path::resolve_parent_abs_root_fast(&view, name, euid, egid)?
        else {
            return Ok(None);
        };
        let victim = parent.mount.fs.lookup(&parent.inode, leaf)?;
        let victim_is_dir = victim.is_dir();
        if trailing && !victim_is_dir {
            return Err(FsError::NotDir);
        }
        if euid != 0 {
            let parent_stat = parent.inode.stat()?;
            let child_stat = victim.stat()?;
            if !permission_bits_allow_with_caps(
                Some(euid),
                Some(egid),
                &[],
                &parent_stat,
                false,
                true,
                true,
                euid == 0,
                euid == 0,
            ) {
                return Err(FsError::PermDenied);
            }
            if parent_stat.mode.perm & 0o1000 != 0
                && euid != parent_stat.uid
                && euid != child_stat.uid
            {
                return Err(FsError::PermDenied);
            }
        }
        if self.covered_in_any_namespace(&victim) {
            return Err(FsError::Busy);
        }
        parent.mount.clear_expire_mark();
        if parent.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let victim_ino = victim.ino();
        crate::cache::invalidate_for_unlink(
            &parent.mount.fs,
            parent.inode.ino(),
            leaf,
            victim_ino,
            victim_is_dir,
        );
        drop(victim);
        let mutation = topology.setup(euid, egid);
        parent
            .mount
            .fs
            .unlink(&parent.inode, leaf, victim_ino, must_dir, &mutation)?;
        invalidate_exec_image_cache_ino(victim_ino);
        if !self.exec_handles.read().is_empty() {
            self.notify_exec_handles_unlinked(&parent, leaf);
        }
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `link`/`linkat(AT_FDCWD, abs, AT_FDCWD, abs, 0)`.
    pub fn fast_link_abs(
        &self,
        oldpath: &str,
        newpath: &str,
        follow: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let topology = topology::write_targeted();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let (target, new_parent, new_name) =
            if let (Some((old_dir, old_leaf)), Some((new_dir, _))) =
                (oldpath.rsplit_once('/'), newpath.rsplit_once('/'))
            {
                if old_dir == new_dir
                    && !old_leaf.is_empty()
                    && old_leaf != "."
                    && old_leaf != ".."
                    && !old_leaf.contains('\0')
                {
                    let Some((new_parent, new_name, trailing)) =
                        path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    if trailing {
                        return Err(FsError::NotDir);
                    }
                    let old_inode = new_parent.mount.fs.lookup(&new_parent.inode, old_leaf)?;
                    if follow && old_inode.is_symlink() {
                        let Some(target) =
                            path::resolve_abs_root_fast(&view, oldpath, final_link, euid, egid)?
                        else {
                            return Ok(None);
                        };
                        (target, new_parent, new_name)
                    } else {
                        let target = ResolvedPath {
                            mount: Arc::clone(&new_parent.mount),
                            inode: old_inode,
                            epoch: new_parent.epoch,
                        };
                        (target, new_parent, new_name)
                    }
                } else {
                    let Some(target) =
                        path::resolve_abs_root_fast(&view, oldpath, final_link, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    let Some((new_parent, new_name, trailing)) =
                        path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    if trailing {
                        return Err(FsError::NotDir);
                    }
                    (target, new_parent, new_name)
                }
            } else {
                let Some(target) =
                    path::resolve_abs_root_fast(&view, oldpath, final_link, euid, egid)?
                else {
                    return Ok(None);
                };
                let Some((new_parent, new_name, trailing)) =
                    path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                else {
                    return Ok(None);
                };
                if trailing {
                    return Err(FsError::NotDir);
                }
                (target, new_parent, new_name)
            };
        if target.mount.id != new_parent.mount.id
            || !Arc::ptr_eq(&target.mount.state, &new_parent.mount.state)
        {
            return Err(FsError::CrossDev);
        }
        if target.inode.is_dir() {
            return Err(FsError::NotPermitted);
        }
        // Linux `fs.protected_hardlinks = 1`: non-owners may only link regular,
        // non-SUID, non-SGID-executable files to which they hold both R+W DAC
        // permission, unless they hold `CAP_FOWNER`. Because this fast path does
        // not carry `CAP_FOWNER` (which a nonzero-EUID process may hold), defer
        // any non-owner file that does not pass `safe_hardlink_source` to `link_at`.
        let target_stat = target.inode.stat()?;
        if target_stat.mode.is_dir() {
            return Err(FsError::NotPermitted);
        }
        if euid != target_stat.uid && !Self::safe_hardlink_source(&target_stat, euid, egid, &[]) {
            return Ok(None);
        }
        let parent_stat = new_parent.inode.stat()?;
        if !permission_bits_allow_with_caps(
            Some(euid),
            Some(egid),
            &[],
            &parent_stat,
            false,
            true,
            true,
            euid == 0,
            euid == 0,
        ) {
            return Err(FsError::PermDenied);
        }
        new_parent.mount.clear_expire_mark();
        if new_parent.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let mutation = topology.setup(euid, egid);
        crate::cache::invalidate_for_create(&new_parent.mount.fs, new_parent.inode.ino(), new_name);
        new_parent
            .mount
            .fs
            .link(&new_parent.inode, new_name, &target.inode, &mutation)?;
        Ok(Some(()))
    }

    /// Zero-`OperationContext` single-lock fast path for `rename`/`renameat(AT_FDCWD, abs, AT_FDCWD, abs)`.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_rename_abs(
        &self,
        oldpath: &str,
        newpath: &str,
        noreplace: bool,
        euid: u32,
        egid: u32,
        event_seq: u64,
    ) -> Result<Option<()>, FsError> {
        if !lsm::is_permissive_noop()
            || kernel_core::fs_notify::has_active_watches()
            || kernel_core::syscall::has_active_landlock_fs_domains()
        {
            return Ok(None);
        }
        let Some(table) = self.root_mount_table.get() else {
            return Ok(None);
        };
        let topology = topology::write_targeted();
        let view = table.view.read();
        if kernel_core::process::syscall_slow_event_seq() != event_seq {
            return Ok(None);
        }
        let (old_parent, old_name, old_trailing, new_parent, new_name, new_trailing) =
            if let (Some((old_dir, old_leaf)), Some((new_dir, _))) =
                (oldpath.rsplit_once('/'), newpath.rsplit_once('/'))
            {
                if old_dir == new_dir
                    && !old_leaf.is_empty()
                    && old_leaf != "."
                    && old_leaf != ".."
                    && !old_leaf.contains('\0')
                {
                    let Some((shared_parent, new_name, new_trailing)) =
                        path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    (
                        shared_parent.clone(),
                        old_leaf,
                        false,
                        shared_parent,
                        new_name,
                        new_trailing,
                    )
                } else {
                    let Some((op, on, ot)) =
                        path::resolve_parent_abs_root_fast(&view, oldpath, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    let Some((np, nn, nt)) =
                        path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    (op, on, ot, np, nn, nt)
                }
            } else {
                let Some((op, on, ot)) =
                    path::resolve_parent_abs_root_fast(&view, oldpath, euid, egid)?
                else {
                    return Ok(None);
                };
                let Some((np, nn, nt)) =
                    path::resolve_parent_abs_root_fast(&view, newpath, euid, egid)?
                else {
                    return Ok(None);
                };
                (op, on, ot, np, nn, nt)
            };
        if old_parent.mount.id != new_parent.mount.id
            || !Arc::ptr_eq(&old_parent.mount.state, &new_parent.mount.state)
        {
            return Err(FsError::CrossDev);
        }
        let fs = &old_parent.mount.fs;
        let source = fs.lookup(&old_parent.inode, old_name)?;
        let dest = match fs.lookup(&new_parent.inode, new_name) {
            Ok(inode) => Some(inode),
            Err(FsError::NotFound) => None,
            Err(error) => return Err(error),
        };
        if (old_trailing || new_trailing) && !source.is_dir() {
            return Err(FsError::NotDir);
        }
        if self.covered_in_any_namespace(&source) {
            return Err(FsError::Busy);
        }
        if euid == 0 {
            if let Some(dest_inode) = &dest {
                if self.covered_in_any_namespace(dest_inode) {
                    return Err(FsError::Busy);
                }
            }
        } else {
            let source_stat = source.stat()?;
            let old_stat = old_parent.inode.stat()?;
            let new_stat = new_parent.inode.stat()?;
            if !permission_bits_allow_with_caps(
                Some(euid),
                Some(egid),
                &[],
                &old_stat,
                false,
                true,
                true,
                false,
                false,
            ) || !permission_bits_allow_with_caps(
                Some(euid),
                Some(egid),
                &[],
                &new_stat,
                false,
                true,
                true,
                false,
                false,
            ) {
                return Err(FsError::PermDenied);
            }
            if old_stat.mode.perm & 0o1000 != 0 && euid != old_stat.uid && euid != source_stat.uid {
                return Err(FsError::PermDenied);
            }
            if let Some(dest_inode) = &dest {
                let dest_stat = dest_inode.stat()?;
                if new_stat.mode.perm & 0o1000 != 0 && euid != new_stat.uid && euid != dest_stat.uid
                {
                    return Err(FsError::PermDenied);
                }
                if self.covered_in_any_namespace(dest_inode) {
                    return Err(FsError::Busy);
                }
            }
        }
        old_parent.mount.clear_expire_mark();
        if old_parent.mount.is_readonly() || new_parent.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let need_exec_notify = !self.exec_handles.read().is_empty();
        let prepared_exec_name = if need_exec_notify {
            Some(crate::path::ExecEntryName::try_new(new_name)?)
        } else {
            None
        };
        let mutation = topology.setup(euid, egid);
        crate::cache::invalidate_for_rename(
            &old_parent.mount.fs,
            old_parent.inode.ino(),
            old_name,
            new_parent.inode.ino(),
            new_name,
            dest.as_ref()
                .filter(|d| d.ino() != source.ino())
                .map(|d| (d.ino(), d.is_dir())),
        );
        old_parent.mount.fs.rename(
            &old_parent.inode,
            old_name,
            &new_parent.inode,
            new_name,
            noreplace,
            source.ino(),
            dest.as_ref().map(|d| d.ino()),
            &mutation,
        )?;
        let same_inode_noop = dest
            .as_ref()
            .is_some_and(|d| d.fs_id() == source.fs_id() && d.ino() == source.ino());
        if !same_inode_noop {
            if let Some(prepared) = prepared_exec_name {
                self.notify_exec_handles_renamed(
                    &old_parent,
                    old_name,
                    &new_parent,
                    &prepared,
                    &source,
                );
            }
        }
        Ok(Some(()))
    }

    /// Zero-heap `getcwd(2)` fast path into a caller stack buffer.
    pub fn fast_getcwd_into(&self, dst: &mut [u8]) -> Result<usize, FsError> {
        let pid = kernel_core::current_pid().ok_or(FsError::PermDenied)?;
        let root_mnt_ns_id = ROOT_MNT_NAMESPACE.id();
        let (fs, is_root_ns, ns_opt) =
            kernel_core::process::with_current_process_locked(pid, |proc| {
                let is_root = proc.mount_ns.id() == root_mnt_ns_id;
                let ns = if is_root {
                    None
                } else {
                    Some(proc.mount_ns.clone())
                };
                (proc.fs.state(), is_root, ns)
            })
            .ok_or(FsError::PermDenied)?;
        if is_root_ns {
            if let Some(table) = self.root_mount_table.get() {
                let mut locks = path::ViewLock::new_releasable(table);
                return path::render_cwd_into_locks(&fs, &mut locks, dst);
            }
        }
        let ns = ns_opt.as_ref().unwrap_or(&*ROOT_MNT_NAMESPACE);
        let table = self.ensure_namespace_table(ns)?;
        let mut locks = path::ViewLock::new_releasable(&table);
        path::render_cwd_into_locks(&fs, &mut locks, dst)
    }

    pub fn lookup_path(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.lookup_path_with_flags(name, ResolveFlags::empty(), true)
    }
    pub fn lookup_path_with_flags(
        &self,
        name: &str,
        flags: ResolveFlags,
        follow: bool,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.lookup_using(
            name,
            flags,
            if follow {
                FinalLink::Follow
            } else {
                FinalLink::Reject
            },
            &OperationContext::current()?,
        )
        .map(|path| path.inode)
    }
    pub fn lookup_symlink(&self, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.lookup_using(
            name,
            ResolveFlags::empty(),
            FinalLink::Return,
            &OperationContext::current()?,
        )
        .map(|path| path.inode)
    }

    pub fn open(&self, name: &str, flags: OpenFlags, mode: u16) -> Result<FileDescriptor, FsError> {
        self.open_with_resolve(name, flags, mode, ResolveFlags::empty())
    }
    pub fn open_trusted(
        &self,
        name: &str,
        flags: OpenFlags,
        mode: u16,
    ) -> Result<FileDescriptor, FsError> {
        let fd = self.open_with_resolve_using(
            name,
            flags,
            mode,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            self.trusted_context(&ROOT_MNT_NAMESPACE)?,
        )?;
        finish_open(fd.as_ref())?;
        Ok(fd)
    }
    pub fn open_with_resolve(
        &self,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
    ) -> Result<FileDescriptor, FsError> {
        let fd = self.open_with_resolve_using(
            name,
            flags,
            mode,
            resolve,
            PreparedFileHandle::try_new,
            OperationContext::current()?,
        )?;
        finish_open(fd.as_ref())?;
        Ok(fd)
    }

    pub(super) fn open_with_resolve_using<P>(
        &self,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
    ) -> Result<FileDescriptor, FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
    {
        self.open_at_with_resolve_using(-100, name, flags, mode, resolve, prepare, context)
    }

    pub(super) fn open_at_with_resolve_using<P>(
        &self,
        dirfd: i32,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
    ) -> Result<FileDescriptor, FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
    {
        self.open_at_with_resolve_using_with_stat(
            dirfd, name, flags, mode, resolve, prepare, context,
        )
        .map(|(fd, _)| fd)
    }

    pub(super) fn open_at_with_resolve_using_with_stat<P>(
        &self,
        dirfd: i32,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
    ) -> Result<(FileDescriptor, Option<(u64, u64, u32)>), FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
    {
        if (resolve.bits() & !0x3f) != 0 || (resolve.beneath() && resolve.in_root()) {
            return Err(FsError::Invalid);
        }
        flags.validate_access_mode()?;
        flags.validate_tmpfile()?;
        if resolve.beneath() && name.starts_with('/') {
            return Err(FsError::CrossDev);
        }
        if let Some(fd_num) = Self::parse_dev_fd_number(name) {
            // `O_PATH | O_NOFOLLOW` opens the `/dev/fd/<N>` alias inode itself without
            // following the pinned appraised script (even under `RESOLVE_NO_MAGICLINKS`);
            // route it through normal devfs resolution instead of this shortcut.
            if !(flags.is_path() && flags.is_nofollow()) {
                if let Some(pinned) =
                    kernel_core::process::lookup_current_appraised_script_fd(fd_num)
                        .map_err(|()| FsError::NoMem)?
                {
                    // Linux openat2(2): `/dev/fd/<N>` is a magic-link traversal, so ordinary
                    // `O_NOFOLLOW`, `RESOLVE_NO_MAGICLINKS`, and `RESOLVE_NO_SYMLINKS` fail with ELOOP.
                    if flags.is_nofollow() || resolve.no_magiclinks() || resolve.no_symlinks() {
                        return Err(FsError::SymlinkLoop);
                    }
                    if resolve.beneath() || resolve.in_root() || resolve.no_xdev() {
                        return Err(FsError::CrossDev);
                    }
                    if flags.is_create() && flags.is_exclusive() {
                        return Err(FsError::Exists);
                    }
                    if flags.is_directory() {
                        return Err(FsError::NotDir);
                    }
                    if flags.is_writable() || flags.is_truncate() {
                        return Err(FsError::PermDenied);
                    }
                    let src_fh = pinned
                        .as_any()
                        .downcast_ref::<FileHandle>()
                        .ok_or(FsError::BadFd)?;
                    let stat = Self::pinned_appraised_script_stat(&pinned, &context)?;
                    // Enforce the caller's LSM and Landlock open policies against the pinned
                    // script (visiting its `(fs_id, ino)` so explicit Landlock grants on the
                    // inherited script fd are honored) before publishing a fresh descriptor.
                    lsm::hook_file_open(
                        &context.subject,
                        stat.ino,
                        LsmOpenFlags(flags.0),
                        &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), hash_path(name)),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                    if !flags.is_path() {
                        if let Some(ref domain) = context.landlock_domain {
                            if domain.has_fs_restrictions() {
                                let required = Self::landlock_open_access(flags, false);
                                let mut eval = domain.fs_evaluator();
                                if let Some(gen) = src_fh.inode.landlock_generation() {
                                    eval.visit_ancestor(
                                        src_fh.inode.fs_id(),
                                        src_fh.inode.ino(),
                                        gen,
                                    );
                                }
                                if !eval.permits(required) {
                                    return Err(FsError::PermDenied);
                                }
                            }
                        }
                    }
                    let prepared = prepare()?
                        .with_landlock_allow_truncate(false)
                        .rebind_from_handle(src_fh, flags)?;
                    let desc = Arc::clone(&src_fh.inode).open(flags, prepared)?;
                    return Ok((desc, None));
                }
            }
        }
        let base_handle = Self::dirfd_base_handle(
            &context,
            dirfd,
            name,
            resolve.beneath() || resolve.in_root(),
        )?;
        self.open_at_authorized_with_stat(
            base_handle.as_ref(),
            name,
            flags,
            mode,
            resolve,
            prepare,
            context,
            lsm::is_permissive_noop(),
            |context, _path, stat| {
                lsm::hook_file_open(
                    &context.subject,
                    stat.ino,
                    LsmOpenFlags(flags.0),
                    &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), hash_path(name)),
                )
                .map_err(|_| FsError::PermDenied)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_tmpfile_authorized_with_stat<P, H>(
        &self,
        base_handle: Option<&FileHandle>,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
        mut authorize: H,
    ) -> Result<(FileDescriptor, Option<(u64, u64, u32)>), FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
        H: FnMut(&OperationContext, &ResolvedPath, &Stat) -> Result<(), FsError>,
    {
        let prepared = prepare()?.try_reserve_extra()?;
        let final_link = if flags.is_nofollow() {
            FinalLink::Reject
        } else {
            FinalLink::Follow
        };
        let table = self.resolve_namespace_table(&context)?;

        // Pass 1: resolve target directory under a releasable shared view lock.
        let (dir, dir_stat, pass1_touched_blocking) = {
            let mut locks = path::ViewLock::new_releasable(&table);
            context.revalidate()?;
            let base = match base_handle {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let resolved = path::resolve_at_locks(
                &context,
                &mut locks,
                base.as_ref(),
                name,
                resolve,
                final_link,
                false,
            )?
            .found()?;
            resolved.mount.clear_expire_mark();
            let dir_stat = locks
                .with_released_if(resolved.mount.fs.is_userspace_blocking(), || {
                    resolved.inode.stat()
                })?;
            if !dir_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if resolved.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            if !resolved.mount.fs.supports_tmpfile() {
                return Err(FsError::OpNotSupp);
            }
            if !context.permits_on_mount(&resolved.mount, &dir_stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                | Self::landlock_open_access(flags, false);
            Self::landlock_check_path(&context, locks.view(), &resolved, None, required)?;
            let touched_blocking = locks.touched_blocking();
            (resolved, dir_stat, touched_blocking)
        };

        let create_mode = context.creation_mode(FileMode::regular(mode & 0o7777));
        lsm::hook_file_create(
            &context.subject,
            dir_stat.ino,
            hash_path(name),
            create_mode.to_raw(),
        )
        .map_err(|_| FsError::PermDenied)?;

        // Pass 2: revalidate directory, acquire writer gate, and create unnamed inode.
        let landlock_allow_truncate;
        let linkable = !flags.is_exclusive();
        let (tmp_resolved, parent_dir_inode, writer_guard) = if dir.mount.fs.is_userspace_blocking()
        {
            let (cur_dir, view_epoch, writer_guard) = {
                let mut locks = path::ViewLock::new_releasable(&table);
                context.revalidate()?;
                let base = match base_handle {
                    Some(h) => Some(h.resolved_path(locks.view())?),
                    None => None,
                };
                let cur_dir = path::resolve_at_locks(
                    &context,
                    &mut locks,
                    base.as_ref(),
                    name,
                    resolve,
                    final_link,
                    false,
                )?
                .found()?;
                if !cur_dir.same(&dir) {
                    return Err(FsError::Again);
                }
                if cur_dir.mount.is_readonly() {
                    return Err(FsError::ReadOnly);
                }
                let cur_stat = locks
                    .with_released_if(cur_dir.mount.fs.is_userspace_blocking(), || {
                        cur_dir.inode.stat()
                    })?;
                if !cur_stat.mode.is_dir() {
                    return Err(FsError::NotDir);
                }
                if !context.permits_on_mount(&cur_dir.mount, &cur_stat, false, true, true) {
                    return Err(FsError::PermDenied);
                }
                let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                    | Self::landlock_open_access(flags, false);
                Self::landlock_check_path(&context, locks.view(), &cur_dir, None, required)?;
                landlock_allow_truncate = Self::landlock_check_path(
                    &context,
                    locks.view(),
                    &cur_dir,
                    None,
                    kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                )
                .is_ok();
                let guard = Some(crate::path::MountWriterGuard::try_acquire(&cur_dir.mount)?);
                let epoch = locks.view().epoch;
                (cur_dir, epoch, guard)
            };
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.try_create_context_on_mount(&context, &cur_dir.mount)?;
            let tmp_inode = cur_dir.mount.fs.create_tmpfile(
                &cur_dir.inode,
                create_mode,
                linkable,
                &mutation,
            )?;
            topology::notify_unlocked_mutation();
            (
                ResolvedPath {
                    mount: cur_dir.mount,
                    inode: tmp_inode,
                    epoch: view_epoch,
                },
                cur_dir.inode,
                writer_guard,
            )
        } else {
            let topology = topology::write_targeted();
            let view = table.view.read();
            context.revalidate()?;
            let cur_dir = if pass1_touched_blocking {
                view.canonical_same_mount(&dir)?
            } else {
                let base = match base_handle {
                    Some(h) => Some(h.resolved_path(&view)?),
                    None => None,
                };
                path::resolve_at(
                    &context,
                    &view,
                    base.as_ref(),
                    name,
                    resolve,
                    final_link,
                    false,
                )?
                .found()?
            };
            if !cur_dir.same(&dir) {
                return Err(FsError::Again);
            }
            if cur_dir.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let cur_stat = cur_dir.inode.stat()?;
            if !cur_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&cur_dir.mount, &cur_stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                | Self::landlock_open_access(flags, false);
            Self::landlock_check_path(&context, &view, &cur_dir, None, required)?;
            landlock_allow_truncate = Self::landlock_check_path(
                &context,
                &view,
                &cur_dir,
                None,
                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
            )
            .is_ok();
            let mutation = topology.try_create_context_on_mount(&context, &cur_dir.mount)?;
            let writer_guard = Some(crate::path::MountWriterGuard::try_acquire(&cur_dir.mount)?);
            let tmp_inode = cur_dir.mount.fs.create_tmpfile(
                &cur_dir.inode,
                create_mode,
                linkable,
                &mutation,
            )?;
            crate::cache::on_inode_created(&cur_dir.mount.fs, tmp_inode.ino(), false);
            (
                ResolvedPath {
                    mount: cur_dir.mount,
                    inode: tmp_inode,
                    epoch: view.epoch,
                },
                cur_dir.inode,
                writer_guard,
            )
        };

        // Run LSM open hook outside topology/fs locks; newly created inode mode
        // bits (e.g. 0000/0444) do not restrict the creator's O_TMPFILE open.
        let tmp_stat = tmp_resolved.inode.stat()?;
        authorize(&context, &tmp_resolved, &tmp_stat)?;

        let notify_info = if kernel_core::fs_notify::has_active_watches() {
            Some((
                tmp_resolved.inode.fs_id(),
                tmp_resolved.mount.id,
                tmp_resolved.inode.ino(),
                crate::traits::make_fanotify_object(&tmp_resolved.mount, &tmp_resolved.inode),
            ))
        } else {
            None
        };

        // Strip O_TRUNC and O_EXCL from the opened fd flags so `finish_open`
        // does not run a redundant DAC truncate check on a newly created 0-byte
        // inode and `F_GETFL` reports `O_TMPFILE` + access/status flags only.
        let fd_flags = OpenFlags::new(flags.0 & !(OpenFlags::O_TRUNC | OpenFlags::O_EXCL));
        let prepared = prepared
            .with_writer_guard(writer_guard)
            .with_landlock_allow_truncate(landlock_allow_truncate)
            .try_with_parent_dir(Some(parent_dir_inode))?
            .bind_mount_only_owned(tmp_resolved.mount);
        let fd = tmp_resolved.inode.open(fd_flags, prepared)?;

        if let Some((fs_id, mount_id, ino, obj)) = notify_info {
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                mount_id,
                ino,
                None,
                kernel_core::fs_notify::IN_OPEN,
                0,
                None,
                obj,
            );
        }

        Ok((
            fd,
            Some((tmp_stat.dev, tmp_stat.ino, tmp_stat.mode.to_raw())),
        ))
    }

    fn open_authorized<P, H>(
        &self,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
        authorize: H,
    ) -> Result<FileDescriptor, FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
        H: FnMut(&OperationContext, &ResolvedPath, &Stat) -> Result<(), FsError>,
    {
        self.open_at_authorized(
            None, name, flags, mode, resolve, prepare, context, authorize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_at_authorized<P, H>(
        &self,
        base_handle: Option<&FileHandle>,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
        authorize: H,
    ) -> Result<FileDescriptor, FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
        H: FnMut(&OperationContext, &ResolvedPath, &Stat) -> Result<(), FsError>,
    {
        self.open_at_authorized_with_stat(
            base_handle,
            name,
            flags,
            mode,
            resolve,
            prepare,
            context,
            false,
            authorize,
        )
        .map(|(fd, _)| fd)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_at_authorized_with_stat<P, H>(
        &self,
        base_handle: Option<&FileHandle>,
        name: &str,
        flags: OpenFlags,
        mode: u16,
        resolve: ResolveFlags,
        prepare: P,
        context: OperationContext,
        authorize_is_noop: bool,
        mut authorize: H,
    ) -> Result<(FileDescriptor, Option<(u64, u64, u32)>), FsError>
    where
        P: FnOnce() -> Result<PreparedFileHandle, FsError>,
        H: FnMut(&OperationContext, &ResolvedPath, &Stat) -> Result<(), FsError>,
    {
        let flags = OpenFlags::new(flags.0 & !OpenFlags::FMODE_NONOTIFY);
        flags.validate_access_mode()?;
        flags.validate_tmpfile()?;
        if resolve.bits() & !0x3f != 0 || (resolve.beneath() && resolve.in_root()) {
            return Err(FsError::Invalid);
        }
        // Linux 5.12 `openat2(RESOLVE_CACHED)` requires `-EAGAIN` whenever
        // `O_CREAT`, `O_TRUNC`, or `O_TMPFILE` is requested, even if the target
        // is warm in dcache/icache, so file contents are never modified on a cached open.
        if (resolve.bits() & ResolveFlags::RESOLVE_CACHED) != 0
            && (flags.is_create() || flags.is_truncate() || flags.is_tmpfile())
        {
            return Err(FsError::Again);
        }
        if flags.is_tmpfile() {
            return self.open_tmpfile_authorized_with_stat(
                base_handle,
                name,
                flags,
                mode,
                resolve,
                prepare,
                context,
                authorize,
            );
        }
        let prepared = prepare()?;
        let final_link = if (flags.is_create() && flags.is_exclusive())
            || (flags.is_path() && flags.is_nofollow())
        {
            FinalLink::Return
        } else if flags.is_nofollow() {
            FinalLink::Reject
        } else {
            FinalLink::Follow
        };
        let check_open = |path: &ResolvedPath, created: bool| {
            path.mount.clear_expire_mark();
            let stat = path.inode.open_stat()?;
            if flags.is_directory() && !stat.is_dir() {
                return Err(FsError::NotDir);
            }
            if stat.is_dir() && flags.is_writable() {
                return Err(FsError::IsDir);
            }
            let is_special = matches!(
                stat.file_type,
                FileType::CharDevice | FileType::BlockDevice | FileType::Fifo | FileType::Socket
            );
            let needs_writer_guard =
                !flags.is_path() && (flags.is_writable() || flags.is_truncate()) && !is_special;
            if needs_writer_guard && path.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            if !flags.is_path()
                && matches!(stat.file_type, FileType::CharDevice | FileType::BlockDevice)
                && path.mount.is_nodev()
            {
                return Err(FsError::PermDenied);
            }
            if !created
                && !flags.is_path()
                && !context.permits_dac_on_mount(
                    &path.mount,
                    &stat.dac,
                    flags.is_readable(),
                    flags.is_writable(),
                    false,
                )
            {
                return Err(FsError::PermDenied);
            }
            // Atomically reserve the mount active-writer slot via
            // `MountState::writer_gate`, serializing lock-free against
            // concurrent `MS_REMOUNT | MS_RDONLY` before `finalize` / `O_TRUNC`.
            let writer_guard = if needs_writer_guard {
                Some(crate::path::MountWriterGuard::try_acquire(&path.mount)?)
            } else {
                None
            };
            Ok((stat, writer_guard))
        };
        let check_file = |path: &ResolvedPath| check_open(path, false);
        let table = self.resolve_namespace_table(&context)?;

        // IMA resolves executable mapping identities from the pinned parent.
        // The non-RCU cache does not retain it.
        let need_open_parent = flags.is_path() || lsm::ima_mode() != lsm::ImaMode::Disabled;

        // Single-pass existing-file open fast path: when `authorize` is proven to
        // be the built-in `PermissivePolicy` no-op and `O_CREAT` is unset, we
        // first attempt lockless RCU-walk (including `O_PATH` and `RESOLVE_CACHED`),
        // then for non-`O_PATH` opens fall back to the single-pass `topology::read()`
        // + `OPEN_PATH_CACHE` fast path.
        if authorize_is_noop
            && !flags.is_create()
            && !crate::fuse::has_active_fuse_mounts()
            && context
                .landlock_domain
                .as_deref()
                .is_none_or(|d| !d.has_fs_restrictions())
        {
            // Lockless RCU-walk attempt (zero `TOPOLOGY.read()`, zero `table.view.read()`).
            // Also handles Linux 5.12 `ResolveFlags::RESOLVE_CACHED` directly: succeeds
            // on cached hits (including `O_PATH`) and returns `FsError::Again` on miss.
            let rcu_base = base_handle.and_then(|h| {
                if !h.inode().is_dir() {
                    return None;
                }
                let pinned = h.pinned_mount()?;
                if pinned.is_detached()
                    || pinned.owner_ns_id() != table.ns_id()
                    || pinned.fs.is_userspace_blocking()
                    || pinned.fs.vfs_cache_mode() == crate::traits::VfsCacheMode::Disabled
                    || h.inode().fs_id() != pinned.fs.fs_id()
                {
                    return None;
                }
                Some(ResolvedPath {
                    mount: pinned.clone(),
                    inode: h.inode().clone(),
                    epoch: table.rcu_epoch(),
                })
            });
            let mut rcu_parent_dir: Option<Arc<dyn Inode>> = None;
            let rcu_hit = if base_handle.is_none() || rcu_base.is_some() {
                match path::try_resolve_rcu_walk_context_with_parent(
                    &context,
                    &table,
                    rcu_base.as_ref(),
                    name,
                    resolve,
                    final_link,
                    true,
                    need_open_parent.then_some(&mut rcu_parent_dir),
                ) {
                    path::RcuWalkOutcome::Found(resolved_path) => {
                        let (open_stat, guard) = check_file(&resolved_path)?;
                        let summary = (open_stat.dev, open_stat.ino, open_stat.mode_raw());
                        Some((resolved_path, summary, guard, rcu_parent_dir))
                    }
                    path::RcuWalkOutcome::NotFound => return Err(FsError::NotFound),
                    path::RcuWalkOutcome::Err(err) => return Err(err),
                    path::RcuWalkOutcome::Fallback => {
                        if resolve.bits() & ResolveFlags::RESOLVE_CACHED != 0 {
                            return Err(FsError::Again);
                        }
                        None
                    }
                }
            } else {
                if resolve.bits() & ResolveFlags::RESOLVE_CACHED != 0 {
                    return Err(FsError::Again);
                }
                None
            };
            let fast_resolved = if let Some(hit) = rcu_hit {
                Some(hit)
            } else if !need_open_parent {
                let _topology = topology::read();
                let view = table.view.read();
                // Re-check after acquiring `topology::read()` so a concurrent
                // `mount -t fuse` cannot race past the pre-lock check.
                if crate::fuse::has_active_fuse_mounts() {
                    None
                } else {
                    context.revalidate()?;
                    const CAP_DAC_OVERRIDE: u32 = 1;
                    const CAP_DAC_READ_SEARCH: u32 = 2;
                    let cache_key =
                        if let (Some(fsuid), Some(fsgid)) = (context.fsuid, context.fsgid) {
                            let fsuid_is_root = fsuid == 0;
                            let caps_match_fsuid = context.has_root_cap(CAP_DAC_OVERRIDE)
                                == fsuid_is_root
                                && context.has_root_cap(CAP_DAC_READ_SEARCH) == fsuid_is_root;
                            let cache_eligible = base_handle.is_none()
                                && resolve == ResolveFlags::empty()
                                && context.is_root_mount_ns()
                                && context.groups.is_empty()
                                && caps_match_fsuid
                                && name.starts_with('/')
                                && !name.ends_with('/')
                                && name.len() <= OPEN_PATH_CACHE_MAX_LEN
                                && !name.contains('\0');
                            if cache_eligible {
                                path::root_identity(&context.fs.root, &view).map(
                                    |(root_mnt_id, root_ino)| {
                                        (topology::sequence(), root_mnt_id, root_ino, fsuid, fsgid)
                                    },
                                )
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let resolved_fast =
                        if let Some((seq, root_mnt_id, root_ino, fsuid, fsgid)) = cache_key {
                            if let Some(hit) = probe_open_path_cache(
                                seq,
                                view.epoch,
                                root_mnt_id,
                                root_ino,
                                fsuid,
                                fsgid,
                                matches!(final_link, FinalLink::Follow),
                                false,
                                name,
                            ) {
                                let (st, g) = check_file(&hit)?;
                                Some((hit, st, g))
                            } else {
                                match path::resolve_at_tracked(
                                    &context, &view, None, name, resolve, final_link, false,
                                ) {
                                    Ok((plan, static_no_symlink)) => {
                                        let resolved_path = plan.found()?;
                                        let (st, g) = check_file(&resolved_path)?;
                                        if static_no_symlink
                                            && !resolved_path.mount.is_idmapped()
                                            && st.file_type == FileType::Regular
                                            && !resolved_path
                                                .inode
                                                .as_any()
                                                .is::<crate::devfs::DevFdEntryInode>()
                                            && !resolved_path
                                                .inode
                                                .as_any()
                                                .is::<crate::devfs::DevFdSpecialTargetInode>()
                                        {
                                            insert_open_path_cache(
                                                seq,
                                                view.epoch,
                                                root_mnt_id,
                                                root_ino,
                                                fsuid,
                                                fsgid,
                                                matches!(final_link, FinalLink::Follow),
                                                false,
                                                name,
                                                &resolved_path,
                                            );
                                        }
                                        Some((resolved_path, st, g))
                                    }
                                    Err(FsError::Again) => None,
                                    Err(e) => return Err(e),
                                }
                            }
                        } else {
                            let base = match base_handle {
                                Some(h) => Some(h.resolved_path(&view)?),
                                None => None,
                            };
                            match path::resolve_at_tracked(
                                &context,
                                &view,
                                base.as_ref(),
                                name,
                                resolve,
                                final_link,
                                false,
                            ) {
                                Ok((plan, _)) => {
                                    let resolved_path = plan.found()?;
                                    let (st, g) = check_file(&resolved_path)?;
                                    Some((resolved_path, st, g))
                                }
                                Err(FsError::Again) => None,
                                Err(e) => return Err(e),
                            }
                        };
                    resolved_fast.map(|(path, open_stat, guard)| {
                        let summary = (open_stat.dev, open_stat.ino, open_stat.mode_raw());
                        (path, summary, guard, None)
                    })
                }
            } else {
                None
            };
            if let Some((resolved, stat_summary, writer_guard, fast_parent_dir)) = fast_resolved {
                Self::enforce_devfd_resolve_flags(&resolved.inode, flags, resolve)?;
                let notify_info =
                    if kernel_core::fs_notify::has_active_watches() && !flags.is_path() {
                        Some((
                            resolved.inode.fs_id(),
                            resolved.mount.id,
                            resolved.inode.ino(),
                            resolved.inode.is_dir(),
                            crate::traits::make_fanotify_object(&resolved.mount, &resolved.inode),
                        ))
                    } else {
                        None
                    };
                let open_leaf = fast_parent_dir
                    .as_ref()
                    .and_then(|_| crate::traits::PinnedLeafName::from_path(name));
                let prepared = prepared
                    .with_writer_guard(writer_guard)
                    .try_with_parent_dir(fast_parent_dir)?
                    .try_with_parent_leaf(open_leaf)?;
                let need_open_context = (flags.is_truncate() && flags.is_writable())
                    || resolved
                        .inode
                        .as_any()
                        .is::<crate::devfs::DevFdSpecialTargetInode>()
                    || (!flags.is_path()
                        && resolved
                            .inode
                            .as_any()
                            .is::<crate::devfs::DevFdEntryInode>());
                let prepared = if need_open_context {
                    prepared.try_bind_path(&resolved, context)?
                } else {
                    prepared.bind_mount_only_owned(resolved.mount)
                };
                let fd = resolved.inode.open(flags, prepared)?;
                if let Some((fs_id, mount_id, ino, is_dir, obj)) = notify_info {
                    let mut open_mask = kernel_core::fs_notify::IN_OPEN;
                    if is_dir {
                        open_mask |= kernel_core::fs_notify::IN_ISDIR;
                    }
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        ino,
                        None,
                        open_mask,
                        0,
                        None,
                        obj.clone(),
                    );
                    if flags.is_truncate() && flags.is_writable() && !is_dir {
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            mount_id,
                            ino,
                            None,
                            kernel_core::fs_notify::IN_MODIFY,
                            0,
                            None,
                            obj,
                        );
                    }
                }
                return Ok((fd, Some(stat_summary)));
            }
        }
        const MAX_CREATE_RACE_RETRIES: usize = 4;
        let mut prepared = prepared;
        let mut reserved_extra = false;
        let mut create_race_retries = 0usize;
        let (
            resolved,
            created,
            created_parent_info,
            writer_guard,
            open_parent_dir,
            landlock_allow_truncate,
            mut authorized_stat_summary,
        ) = loop {
            let (
                plan,
                static_no_symlink,
                seq_before,
                mut open_parent_dir,
                mut landlock_allow_truncate,
                pass1_touched_blocking,
            ) = {
                let mut locks = path::ViewLock::new_releasable(&table);
                let seq = topology::sequence();
                context.revalidate()?;
                let base = match base_handle {
                    Some(h) => Some(h.resolved_path(locks.view())?),
                    None => None,
                };
                let (plan, stable, parent_dir) = path::resolve_at_tracked_with_parent_locks(
                    &context,
                    &mut locks,
                    base.as_ref(),
                    name,
                    resolve,
                    final_link,
                    flags.is_create(),
                    need_open_parent,
                )?;
                let allow_trunc = match &plan {
                    Resolution::Found(path) => {
                        Self::landlock_check_path(
                            &context,
                            locks.view(),
                            path,
                            parent_dir.as_ref(),
                            Self::landlock_open_access(flags, path.inode.is_dir()),
                        )?;
                        if flags.is_path() || path.inode.is_dir() {
                            true
                        } else {
                            Self::landlock_check_path(
                                &context,
                                locks.view(),
                                path,
                                parent_dir.as_ref(),
                                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                            )
                            .is_ok()
                        }
                    }
                    Resolution::Missing { parent, .. } => {
                        let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                            | Self::landlock_open_access(flags, false);
                        Self::landlock_check_path(&context, locks.view(), parent, None, required)?;
                        if flags.is_path() {
                            true
                        } else {
                            Self::landlock_check_path(
                                &context,
                                locks.view(),
                                parent,
                                None,
                                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                            )
                            .is_ok()
                        }
                    }
                };
                let captured_parent = match &plan {
                    Resolution::Found(_) => parent_dir.map(|p| p.inode),
                    Resolution::Missing { parent, .. } => Some(Arc::clone(&parent.inode)),
                };
                let touched_blocking = locks.touched_blocking();
                (
                    plan,
                    stable,
                    seq,
                    captured_parent,
                    allow_trunc,
                    touched_blocking,
                )
            };
            let mut authorized_mode = None;
            let mut authorized_stat_summary: Option<(u64, u64, u32)> = None;
            match &plan {
                Resolution::Found(path) => {
                    path.mount.clear_expire_mark();
                    if flags.is_create() && flags.is_exclusive() {
                        return Err(FsError::Exists);
                    }
                    let stat = path.inode.stat()?;
                    if flags.is_directory() && !stat.mode.is_dir() {
                        return Err(FsError::NotDir);
                    }
                    if stat.mode.is_dir() && flags.is_writable() {
                        return Err(FsError::IsDir);
                    }
                    if !flags.is_path()
                        && (flags.is_writable() || flags.is_truncate())
                        && path.mount.is_readonly()
                        && !matches!(
                            stat.mode.file_type,
                            FileType::CharDevice
                                | FileType::BlockDevice
                                | FileType::Fifo
                                | FileType::Socket
                        )
                    {
                        return Err(FsError::ReadOnly);
                    }
                    if !flags.is_path()
                        && matches!(
                            stat.mode.file_type,
                            FileType::CharDevice | FileType::BlockDevice
                        )
                        && path.mount.is_nodev()
                    {
                        return Err(FsError::PermDenied);
                    }
                    if !flags.is_path()
                        && !context.permits_on_mount(
                            &path.mount,
                            &stat,
                            flags.is_readable(),
                            flags.is_writable(),
                            false,
                        )
                    {
                        return Err(FsError::PermDenied);
                    }
                    authorize(&context, path, &stat)?;
                    authorized_mode = Some(stat.mode.to_raw());
                    authorized_stat_summary = Some((stat.dev, stat.ino, stat.mode.to_raw()));
                }
                Resolution::Missing { parent, name } => {
                    parent.mount.clear_expire_mark();
                    if parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let stat = parent.inode.stat()?;
                    if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                        return Err(FsError::PermDenied);
                    }
                    let mode = context.creation_mode(FileMode::regular(mode & 0o7777));
                    lsm::hook_file_create(
                        &context.subject,
                        stat.ino,
                        hash_path(name),
                        mode.to_raw(),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                }
            }
            // Pre-allocate `SharedFileExtra` before either `O_CREAT` branch creates
            // the directory entry, so `try_with_parent_dir` cannot fail with `NoMem`
            // after externally visible inode creation (which would turn a retried
            // `O_CREAT | O_EXCL` into `EEXIST`).
            if !reserved_extra && matches!(&plan, Resolution::Missing { .. }) {
                prepared = prepared.try_reserve_extra()?;
                reserved_extra = true;
            }
            let (resolved, created, created_parent_info, writer_guard) = if let Resolution::Found(
                expected,
            ) = &plan
            {
                // Existing-file open performs zero topology mutation: revalidate
                // under a shared `topology::read()` lock (releasing around any
                // userspace-blocking FUSE RPC) instead of serializing all CPUs
                // behind `topology::write()`.
                let mut locks = path::ViewLock::new_releasable(&table);
                context.revalidate()?;
                if static_no_symlink
                    && base_handle.is_none()
                    && topology::sequence() == seq_before
                    && locks.view().epoch == expected.epoch
                {
                    let (_, guard) = locks
                        .with_released_if(expected.mount.fs.is_userspace_blocking(), || {
                            check_file(expected)
                        })?;
                    (expected.clone(), false, None, guard)
                } else {
                    let base = match base_handle {
                        Some(h) => Some(h.resolved_path(locks.view())?),
                        None => None,
                    };
                    let (current, cur_parent) = path::resolve_at_with_parent_opt_locks(
                        &context,
                        &mut locks,
                        base.as_ref(),
                        name,
                        resolve,
                        final_link,
                        false,
                        need_open_parent,
                    )?;
                    match current {
                        Resolution::Found(current) if expected.same(&current) => {
                            Self::landlock_check_path(
                                &context,
                                locks.view(),
                                &current,
                                cur_parent.as_ref(),
                                Self::landlock_open_access(flags, current.inode.is_dir()),
                            )?;
                            if !flags.is_path() && !current.inode.is_dir() {
                                landlock_allow_truncate = Self::landlock_check_path(
                                    &context,
                                    locks.view(),
                                    &current,
                                    cur_parent.as_ref(),
                                    kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                                )
                                .is_ok();
                            }
                            if let Some(p) = cur_parent {
                                open_parent_dir = Some(p.inode);
                            }
                            let (stat, guard) = locks.with_released_if(
                                current.mount.fs.is_userspace_blocking(),
                                || check_file(&current),
                            )?;
                            if Some(stat.mode_raw()) != authorized_mode {
                                return Err(FsError::Again);
                            }
                            authorized_stat_summary = Some((stat.dev, stat.ino, stat.mode_raw()));
                            (current, false, None, guard)
                        }
                        _ => return Err(FsError::Again),
                    }
                }
            } else if matches!(&plan, Resolution::Missing { parent, .. } if parent.mount.fs.is_userspace_blocking())
            {
                let (parent, create_name, view_epoch) = {
                    let mut locks = path::ViewLock::new_releasable(&table);
                    context.revalidate()?;
                    let base = match base_handle {
                        Some(h) => Some(h.resolved_path(locks.view())?),
                        None => None,
                    };
                    let current = path::resolve_at_locks(
                        &context,
                        &mut locks,
                        base.as_ref(),
                        name,
                        resolve,
                        final_link,
                        flags.is_create(),
                    )?;
                    match (&plan, current) {
                        (
                            Resolution::Missing {
                                parent: expected,
                                name: expected_name,
                            },
                            Resolution::Missing { parent, name },
                        ) if parent.same(expected) && name == *expected_name => {
                            if parent.mount.is_readonly() {
                                return Err(FsError::ReadOnly);
                            }
                            let parent_stat = locks.with_released_if(
                                parent.mount.fs.is_userspace_blocking(),
                                || parent.inode.stat(),
                            )?;
                            if !context.permits_on_mount(
                                &parent.mount,
                                &parent_stat,
                                false,
                                true,
                                true,
                            ) {
                                return Err(FsError::PermDenied);
                            }
                            let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                                | Self::landlock_open_access(flags, false);
                            Self::landlock_check_path(
                                &context,
                                locks.view(),
                                &parent,
                                None,
                                required,
                            )?;
                            if !flags.is_path() {
                                landlock_allow_truncate = Self::landlock_check_path(
                                    &context,
                                    locks.view(),
                                    &parent,
                                    None,
                                    kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                                )
                                .is_ok();
                            }
                            let epoch = locks.view().epoch;
                            (parent, name, epoch)
                        }
                        (_, Resolution::Found(_)) if flags.is_exclusive() => {
                            return Err(FsError::Exists);
                        }
                        (_, Resolution::Found(_))
                            if create_race_retries < MAX_CREATE_RACE_RETRIES =>
                        {
                            create_race_retries += 1;
                            continue;
                        }
                        _ => return Err(FsError::Again),
                    }
                };
                open_parent_dir = Some(Arc::clone(&parent.inode));
                let mode = context.creation_mode(FileMode::regular(mode & 0o7777));
                let parent_ino = parent.inode.ino();
                let unlocked = topology::unlocked_for_userspace_fs();
                let mutation = unlocked.try_create_context_on_mount(&context, &parent.mount)?;
                let inode =
                    match parent
                        .mount
                        .fs
                        .create(&parent.inode, &create_name, mode, &mutation)
                    {
                        Ok(inode) => inode,
                        Err(FsError::Exists) if !flags.is_exclusive() => {
                            // FUSE_CREATE requests exclusivity internally. When a
                            // competing creator wins the race, retry path resolution
                            // and open the winning file through normal DAC/open checks
                            // instead of exposing a spurious EAGAIN.
                            if create_race_retries < MAX_CREATE_RACE_RETRIES {
                                create_race_retries += 1;
                                continue;
                            }
                            return Err(FsError::Again);
                        }
                        Err(other) => return Err(other),
                    };
                topology::notify_unlocked_mutation();
                (
                    ResolvedPath {
                        mount: parent.mount,
                        inode,
                        epoch: view_epoch,
                    },
                    true,
                    Some((parent_ino, create_name)),
                    None,
                )
            } else {
                let topology = topology::write_targeted();
                let view = table.view.read();
                context.revalidate()?;
                let current = if pass1_touched_blocking {
                    match &plan {
                        Resolution::Missing { parent, name } => {
                            let cur_parent = view.canonical_same_mount(parent)?;
                            if cur_parent.mount.fs.lookup(&cur_parent.inode, name).is_ok() {
                                return Err(FsError::Again);
                            }
                            Resolution::Missing {
                                parent: cur_parent,
                                name: name.clone(),
                            }
                        }
                        _ => return Err(FsError::Again),
                    }
                } else {
                    let base = match base_handle {
                        Some(h) => Some(h.resolved_path(&view)?),
                        None => None,
                    };
                    path::resolve_at(
                        &context,
                        &view,
                        base.as_ref(),
                        name,
                        resolve,
                        final_link,
                        flags.is_create(),
                    )?
                };
                match (&plan, current) {
                    (
                        Resolution::Missing {
                            parent: expected,
                            name: expected_name,
                        },
                        Resolution::Missing { parent, name },
                    ) if parent.same(expected) && name == *expected_name => {
                        if parent.mount.is_readonly() {
                            return Err(FsError::ReadOnly);
                        }
                        if !context.permits_on_mount(
                            &parent.mount,
                            &parent.inode.stat()?,
                            false,
                            true,
                            true,
                        ) {
                            return Err(FsError::PermDenied);
                        }
                        let required = kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_REG
                            | Self::landlock_open_access(flags, false);
                        Self::landlock_check_path(&context, &view, &parent, None, required)?;
                        if !flags.is_path() {
                            landlock_allow_truncate = Self::landlock_check_path(
                                &context,
                                &view,
                                &parent,
                                None,
                                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                            )
                            .is_ok();
                        }
                        let mutation =
                            topology.try_create_context_on_mount(&context, &parent.mount)?;
                        open_parent_dir = Some(Arc::clone(&parent.inode));
                        let mode = context.creation_mode(FileMode::regular(mode & 0o7777));
                        let parent_ino = parent.inode.ino();
                        crate::cache::invalidate_for_create(&parent.mount.fs, parent_ino, &name);
                        let inode =
                            parent
                                .mount
                                .fs
                                .create(&parent.inode, &name, mode, &mutation)?;
                        crate::cache::on_inode_created(
                            &parent.mount.fs,
                            inode.ino(),
                            inode.is_dir(),
                        );
                        (
                            ResolvedPath {
                                mount: parent.mount,
                                inode,
                                epoch: view.epoch,
                            },
                            true,
                            Some((parent_ino, name)),
                            None,
                        )
                    }
                    (Resolution::Missing { .. }, Resolution::Found(found_path))
                        if authorize_is_noop =>
                    {
                        // Another thread/process raced and created the file between
                        // pass 1 and pass 2 (e.g. concurrent `creat()` in `stress-ng --fcntl`).
                        // Enforce `O_EXCL`, validate permissions/landlock, and open the
                        // existing inode directly instead of leaking spurious `EAGAIN`.
                        if flags.is_exclusive() {
                            return Err(FsError::Exists);
                        }
                        found_path.mount.clear_expire_mark();
                        let (found_stat, guard) = check_file(&found_path)?;
                        if !flags.is_path() {
                            let required = Self::landlock_open_access(flags, found_stat.is_dir());
                            Self::landlock_check_path(
                                &context,
                                &view,
                                &found_path,
                                None,
                                required,
                            )?;
                            landlock_allow_truncate = Self::landlock_check_path(
                                &context,
                                &view,
                                &found_path,
                                None,
                                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                            )
                            .is_ok();
                        }
                        authorized_stat_summary =
                            Some((found_stat.dev, found_stat.ino, found_stat.mode_raw()));
                        (found_path, false, None, guard)
                    }
                    _ => return Err(FsError::Again),
                }
            };
            break (
                resolved,
                created,
                created_parent_info,
                writer_guard,
                open_parent_dir,
                landlock_allow_truncate,
                authorized_stat_summary,
            );
        };
        let mut writer_guard = writer_guard;
        if created {
            resolved.mount.clear_expire_mark();
            let stat = resolved.inode.stat()?;
            if flags.is_directory() && !stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            // #464 vfs-core-12: the parent authorized creation. The new mode
            // governs subsequent opens, even when it is 0000. Only a freshly
            // created regular file qualifies, never an O_CREAT lookup hit.
            if !stat.mode.is_file() {
                return Err(FsError::Io);
            }
            // Run the open hook unlocked and revalidate its target before use.
            authorize(&context, &resolved, &stat)?;
            let mut locks = path::ViewLock::new_releasable(&table);
            context.revalidate()?;
            let base = match base_handle {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let current = path::resolve_at_locks(
                &context,
                &mut locks,
                base.as_ref(),
                name,
                resolve,
                final_link,
                false,
            )?
            .found()?;
            if !current.same(&resolved) {
                return Err(FsError::Again);
            }
            let (cur_stat, guard) = locks
                .with_released_if(current.mount.fs.is_userspace_blocking(), || {
                    check_open(&current, created)
                })?;
            if cur_stat.mode_raw() != stat.mode.to_raw() {
                return Err(FsError::Again);
            }
            writer_guard = guard;
            authorized_stat_summary = Some((stat.dev, stat.ino, stat.mode.to_raw()));
        }
        let notify_info = if kernel_core::fs_notify::has_active_watches() {
            Some((
                resolved.inode.fs_id(),
                resolved.mount.id,
                resolved.inode.ino(),
                resolved.inode.is_dir(),
                crate::traits::make_fanotify_object(&resolved.mount, &resolved.inode),
            ))
        } else {
            None
        };
        Self::enforce_devfd_resolve_flags(&resolved.inode, flags, resolve)?;
        let open_leaf = open_parent_dir
            .as_ref()
            .and_then(|_| crate::traits::PinnedLeafName::from_path(name));
        let prepared = prepared
            .with_writer_guard(writer_guard)
            .with_landlock_allow_truncate(landlock_allow_truncate)
            .try_with_parent_dir(open_parent_dir)?
            .try_with_parent_leaf(open_leaf)?;
        // The new file started empty. Do not recheck its mode in finish_open
        // or truncate data written since creation. Policy saw the original flags.
        let flags = if created {
            OpenFlags::new(flags.0 & !OpenFlags::O_TRUNC)
        } else {
            flags
        };
        let need_open_context = (flags.is_truncate() && flags.is_writable())
            || resolved
                .inode
                .as_any()
                .is::<crate::devfs::DevFdSpecialTargetInode>()
            || (!flags.is_path()
                && resolved
                    .inode
                    .as_any()
                    .is::<crate::devfs::DevFdEntryInode>());
        let fd = if need_open_context {
            let prepared = prepared.try_bind_path(&resolved, context)?;
            resolved.inode.open(flags, prepared)?
        } else {
            let prepared = prepared.bind_mount_only_owned(resolved.mount);
            resolved.inode.open(flags, prepared)?
        };
        if let Some((fs_id, mount_id, ino, is_dir, obj)) = notify_info {
            if let Some((parent_ino, leaf_name)) = created_parent_info {
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    mount_id,
                    ino,
                    Some(parent_ino),
                    kernel_core::fs_notify::IN_CREATE,
                    0,
                    Some(&leaf_name),
                    obj.clone(),
                );
            }
            if !flags.is_path() {
                let mut open_mask = kernel_core::fs_notify::IN_OPEN;
                if is_dir {
                    open_mask |= kernel_core::fs_notify::IN_ISDIR;
                }
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    mount_id,
                    ino,
                    None,
                    open_mask,
                    0,
                    None,
                    obj.clone(),
                );
                if !created && flags.is_truncate() && flags.is_writable() && !is_dir {
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        ino,
                        None,
                        kernel_core::fs_notify::IN_MODIFY,
                        0,
                        None,
                        obj,
                    );
                }
            }
        }
        Ok((fd, authorized_stat_summary))
    }

    fn stat_using(
        &self,
        name: &str,
        follow: bool,
        context: OperationContext,
    ) -> Result<Stat, FsError> {
        if let Some(fd_num) = Self::parse_dev_fd_number(name) {
            if let Some(pinned) = kernel_core::process::lookup_current_appraised_script_fd(fd_num)
                .map_err(|()| FsError::NoMem)?
            {
                let stat = Self::pinned_appraised_script_stat(&pinned, &context)?;
                lsm::hook_file_permission(&context.subject, stat.ino, 0)
                    .map_err(|_| FsError::PermDenied)?;
                return Ok(stat);
            }
        }
        let path = self.lookup_using(
            name,
            ResolveFlags::empty(),
            if follow {
                FinalLink::Follow
            } else {
                FinalLink::Return
            },
            &context,
        )?;
        let stat = path.mount.map_stat_from_fs(path.inode.stat()?);
        lsm::hook_file_permission(&context.subject, stat.ino, 0)
            .map_err(|_| FsError::PermDenied)?;
        Ok(stat)
    }
    pub fn stat(&self, name: &str) -> Result<Stat, FsError> {
        self.stat_using(name, true, OperationContext::current_for_path(name)?)
    }
    pub fn stat_nofollow(&self, name: &str) -> Result<Stat, FsError> {
        self.stat_using(name, false, OperationContext::current_for_path(name)?)
    }
    pub fn stat_trusted(&self, name: &str) -> Result<Stat, FsError> {
        self.stat_using(name, true, self.trusted_context(&ROOT_MNT_NAMESPACE)?)
    }

    /// Pin an eBPF object under `path` inside a mounted `bpffs` directory.
    pub fn bpf_pin_object(
        &self,
        path: &str,
        obj: Arc<dyn core::any::Any + Send + Sync>,
    ) -> Result<(), FsError> {
        let context = OperationContext::current_for_path(path)?;
        let (parent, name, trailing) = self.observe_locks(&context, |locks| {
            path::resolve_parent_locks(&context, locks, path)
        })?;
        if trailing {
            return Err(FsError::IsDir);
        }
        if parent.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let stat = parent.inode.stat()?;
        if !context.permits(&stat, false, true, true) {
            return Err(FsError::PermDenied);
        }
        let bpf_dir = parent
            .inode
            .as_any()
            .downcast_ref::<crate::bpffs::BpfDirInode>()
            .ok_or(FsError::Invalid)?;
        bpf_dir.pin_object(&name, obj, context.subject.euid, context.subject.egid)
    }

    /// Retrieve a previously pinned eBPF object from `path` inside `bpffs`.
    pub fn bpf_get_pinned_object(
        &self,
        path: &str,
        want_read: bool,
        want_write: bool,
    ) -> Result<Arc<dyn core::any::Any + Send + Sync>, FsError> {
        let context = OperationContext::current_for_path(path)?;
        let resolved =
            self.lookup_using(path, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        if want_write && resolved.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let stat = resolved.inode.stat()?;
        if !context.permits(&stat, want_read, want_write, false) {
            return Err(FsError::PermDenied);
        }
        let pinned = resolved
            .inode
            .as_any()
            .downcast_ref::<crate::bpffs::BpfPinnedInode>()
            .ok_or(FsError::Invalid)?;
        Ok(pinned.pinned_object())
    }

    /// Resolve a cgroup2 directory FD (`target_fd`) to its `cgroup_id`.
    pub fn cgroup_id_from_fd(&self, fd: i32) -> Result<u64, FsError> {
        if fd < 0 {
            return Err(FsError::BadFd);
        }
        let pid = kernel_core::process::current_pid().ok_or(FsError::PermDenied)?;
        kernel_core::process::with_process_ref(pid, |p| {
            let proc = p.lock();
            let desc = proc.get_fd(fd).ok_or(FsError::BadFd)?;
            let handle = desc
                .as_any()
                .downcast_ref::<crate::traits::FileHandle>()
                .ok_or(FsError::Invalid)?;
            let cg_dir = handle
                .inode()
                .as_any()
                .downcast_ref::<crate::cgroupfs::CgroupDirInode>()
                .ok_or(FsError::Invalid)?;
            Ok(cg_dir.cgroup_id())
        })
        .ok_or(FsError::BadFd)?
    }

    fn create_using(
        &self,
        input: &str,
        mode: FileMode,
        context: OperationContext,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let mode = context.creation_mode(mode);
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (parent, name, trailing, touched_blocking) =
                    self.observe_locks(&context, |locks| {
                        let (parent, name, trailing) =
                            path::resolve_parent_for_create_locks(&context, locks, input)?;
                        Ok((parent, name, trailing, locks.touched_blocking()))
                    })?;
                if trailing && !mode.is_dir() {
                    return Err(FsError::NotDir);
                }
                let stat = parent.inode.stat()?;
                if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                    return Err(FsError::PermDenied);
                }
                if !lsm::is_permissive_noop() {
                    if mode.is_dir() {
                        lsm::hook_file_mkdir(
                            &context.subject,
                            stat.ino,
                            hash_path(&name),
                            mode.to_raw(),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    } else {
                        lsm::hook_file_create(
                            &context.subject,
                            stat.ino,
                            hash_path(&name),
                            mode.to_raw(),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    }
                }
                if parent.mount.fs.is_userspace_blocking() {
                    self.observe_locks(&context, |locks| {
                        Self::landlock_check_path(
                            &context,
                            locks.view(),
                            &parent,
                            None,
                            Self::landlock_make_bit(mode.file_type),
                        )
                    })?;
                    parent.mount.clear_expire_mark();
                    if parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let fs_id = parent.inode.fs_id();
                    let mount_id = parent.mount.id;
                    let parent_ino = parent.inode.ino();
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.try_create_context_on_mount(&context, &parent.mount)?;
                    let created = parent
                        .mount
                        .fs
                        .create(&parent.inode, &name, mode, &mutation)?;
                    topology::notify_unlocked_mutation();
                    let child_ino = created.ino();
                    let obj = crate::traits::make_fanotify_object(&parent.mount, &created);
                    let mut mask = kernel_core::fs_notify::IN_CREATE;
                    if mode.is_dir() {
                        mask |= kernel_core::fs_notify::IN_ISDIR;
                    }
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        child_ino,
                        Some(parent_ino),
                        mask,
                        0,
                        Some(&name),
                        obj,
                    );
                    return Ok(created);
                }
                Some((parent, name, touched_blocking))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let view = table.view.read();
            context.revalidate()?;
            let (current, current_name) = match preflight {
                Some((parent, name, true)) => (view.canonical_same_mount(&parent)?, name),
                preflight => {
                    let (current, current_name, trailing) =
                        match path::resolve_parent_for_create(&context, &view, input) {
                            Ok(v) => v,
                            Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                                drop(view);
                                drop(topology);
                                force_preflight = true;
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                    if trailing && !mode.is_dir() {
                        return Err(FsError::NotDir);
                    }
                    if let Some((parent, name, _)) = preflight {
                        if !current.same(&parent) || current_name != name {
                            return Err(FsError::Again);
                        }
                    }
                    (current, current_name)
                }
            };
            if !context.permits_on_mount(&current.mount, &current.inode.stat()?, false, true, true)
            {
                return Err(FsError::PermDenied);
            }
            Self::landlock_check_path(
                &context,
                &view,
                &current,
                None,
                Self::landlock_make_bit(mode.file_type),
            )?;
            current.mount.clear_expire_mark();
            if current.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let mutation = topology.try_create_context_on_mount(&context, &current.mount)?;
            let fs_id = current.inode.fs_id();
            let mount_id = current.mount.id;
            let parent_ino = current.inode.ino();
            crate::cache::invalidate_for_create(&current.mount.fs, parent_ino, &current_name);
            let created =
                current
                    .mount
                    .fs
                    .create(&current.inode, &current_name, mode, &mutation)?;
            let child_ino = created.ino();
            crate::cache::on_inode_created(&current.mount.fs, child_ino, created.is_dir());
            let obj = crate::traits::make_fanotify_object(&current.mount, &created);
            drop(view);
            drop(mutation);
            drop(topology);
            let mut mask = kernel_core::fs_notify::IN_CREATE;
            if mode.is_dir() {
                mask |= kernel_core::fs_notify::IN_ISDIR;
            }
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                mount_id,
                child_ino,
                Some(parent_ino),
                mask,
                0,
                Some(&current_name),
                obj,
            );
            return Ok(created);
        }
    }
    pub fn create(&self, name: &str, mode: FileMode) -> Result<Arc<dyn Inode>, FsError> {
        self.create_using(name, mode, OperationContext::current_for_path(name)?)
    }
    pub fn create_trusted(&self, name: &str, mode: FileMode) -> Result<Arc<dyn Inode>, FsError> {
        self.create_using(name, mode, self.trusted_context(&ROOT_MNT_NAMESPACE)?)
    }

    fn symlink_using(
        &self,
        input: &str,
        target: &str,
        context: OperationContext,
    ) -> Result<(), FsError> {
        if target.is_empty() {
            return Err(FsError::NotFound);
        }
        if target.len() > 4096 || target.contains('\0') {
            return Err(FsError::NameTooLong);
        }
        let (parent, name, trailing, touched_blocking) = self.observe_locks(&context, |locks| {
            let (parent, name, trailing) = path::resolve_parent_locks(&context, locks, input)?;
            Ok((parent, name, trailing, locks.touched_blocking()))
        })?;
        if trailing {
            return Err(FsError::NotDir);
        }
        let stat = parent.inode.stat()?;
        if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
            return Err(FsError::PermDenied);
        }
        lsm::hook_file_symlink(
            &context.subject,
            stat.ino,
            hash_path(&name),
            hash_path(target),
        )
        .map_err(|_| FsError::PermDenied)?;
        if parent.mount.fs.is_userspace_blocking() {
            self.observe_locks(&context, |locks| {
                Self::landlock_check_path(
                    &context,
                    locks.view(),
                    &parent,
                    None,
                    kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SYM,
                )
            })?;
            parent.mount.clear_expire_mark();
            if parent.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.try_create_context_on_mount(&context, &parent.mount)?;
            parent
                .mount
                .fs
                .symlink(&parent.inode, &name, target, &mutation)?;
            topology::notify_unlocked_mutation();
            return Ok(());
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let topology = topology::write_targeted();
        let view = table.view.read();
        context.revalidate()?;
        let current = if touched_blocking {
            view.canonical_same_mount(&parent)?
        } else {
            let (current, current_name, _) = path::resolve_parent(&context, &view, input)?;
            if !current.same(&parent) || current_name != name {
                return Err(FsError::Again);
            }
            current
        };
        if !context.permits_on_mount(&current.mount, &current.inode.stat()?, false, true, true) {
            return Err(FsError::PermDenied);
        }
        Self::landlock_check_path(
            &context,
            &view,
            &current,
            None,
            kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SYM,
        )?;
        current.mount.clear_expire_mark();
        if current.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let mutation = topology.try_create_context_on_mount(&context, &current.mount)?;
        crate::cache::invalidate_for_create(&current.mount.fs, current.inode.ino(), &name);
        let sym = current
            .mount
            .fs
            .symlink(&current.inode, &name, target, &mutation)?;
        crate::cache::on_inode_created(&current.mount.fs, sym.ino(), false);
        Ok(())
    }
    pub fn symlink(&self, name: &str, target: &str) -> Result<(), FsError> {
        self.symlink_using(name, target, OperationContext::current()?)
    }
    pub fn symlink_trusted(&self, name: &str, target: &str) -> Result<(), FsError> {
        self.symlink_using(name, target, self.trusted_context(&ROOT_MNT_NAMESPACE)?)
    }

    pub fn readlink(&self, name: &str) -> Result<String, FsError> {
        let context = OperationContext::current()?;
        let path = self.lookup_using(name, ResolveFlags::empty(), FinalLink::Return, &context)?;
        path.mount.clear_expire_mark();
        if !path.inode.is_symlink() {
            return Err(FsError::Invalid);
        }
        lsm::hook_file_permission(&context.subject, path.inode.ino(), 0)
            .map_err(|_| FsError::PermDenied)?;
        let mut bytes = try_zeroed_buf(4097)?;
        let size = path.inode.read_at(0, &mut bytes)?;
        if size > 4096 {
            return Err(FsError::NameTooLong);
        }
        try_string_from_utf8_slice(&bytes[..size])
    }

    fn covered_in_any_namespace(&self, inode: &Arc<dyn Inode>) -> bool {
        self.mount_tables.read().values().any(|table| {
            table.view.read().mounts.values().any(|mount| {
                mount
                    .covered
                    .as_ref()
                    .map(|covered| (covered.fs_id(), covered.ino()))
                    == Some((inode.fs_id(), inode.ino()))
            })
        })
    }

    fn sticky(
        context: &OperationContext,
        mount: &Mount,
        parent: &Stat,
        child: &Stat,
    ) -> Result<(), FsError> {
        const CAP_FOWNER: u32 = 3;
        if parent.mode.perm & 0o1000 != 0 {
            let has_fowner = context.has_cap_wrt_inode(mount, child.uid, child.gid, CAP_FOWNER);
            let parent_uid = mount.map_uid_from_fs(parent.uid);
            let child_uid = mount.map_uid_from_fs(child.uid);
            let owner_ok = (parent_uid.is_some() && context.fsuid == parent_uid)
                || (child_uid.is_some() && context.fsuid == child_uid);
            if !has_fowner && !owner_ok {
                return Err(FsError::PermDenied);
            }
        }
        Ok(())
    }

    fn unlink_using(
        &self,
        input: &str,
        must_dir: Option<bool>,
        context: OperationContext,
    ) -> Result<(), FsError> {
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let (parent, name, trailing) = path::resolve_parent_locks(&context, locks, input)?;
            let blocking = parent.mount.fs.is_userspace_blocking();
            let victim = locks
                .with_released_if(blocking, || parent.mount.fs.lookup(&parent.inode, &name))?;
            let stat = locks.with_released_if(blocking, || parent.inode.stat())?;
            let child = locks.with_released_if(blocking, || victim.stat())?;
            if trailing && !child.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &parent.mount, &stat, &child)?;
            Self::landlock_check_path(
                &context,
                locks.view(),
                &parent,
                None,
                Self::landlock_remove_bit(child.mode.is_dir()),
            )?;
            Ok((parent, name, victim, child, locks.touched_blocking()))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (parent, name, victim, child_stat, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    if must_dir == Some(true) {
                        lsm::hook_file_rmdir(
                            &context.subject,
                            parent.inode.ino(),
                            hash_path(&name),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    } else {
                        lsm::hook_file_unlink(
                            &context.subject,
                            parent.inode.ino(),
                            hash_path(&name),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    }
                }
                if parent.mount.fs.is_userspace_blocking() {
                    if self.covered_in_any_namespace(&victim) {
                        return Err(FsError::Busy);
                    }
                    parent.mount.clear_expire_mark();
                    if parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let fs_id = parent.inode.fs_id();
                    let mount_id = parent.mount.id;
                    let parent_ino = parent.inode.ino();
                    let victim_ino = victim.ino();
                    let victim_is_dir = child_stat.mode.is_dir();
                    let last_link = child_stat.nlink <= 1;
                    let victim_exclusive = Arc::strong_count(&victim) == 1;
                    drop(victim);
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.context(&context);
                    parent.mount.fs.unlink(
                        &parent.inode,
                        &name,
                        victim_ino,
                        must_dir,
                        &mutation,
                    )?;
                    topology::notify_unlocked_mutation();
                    invalidate_exec_image_cache_ino(victim_ino);
                    self.notify_exec_handles_unlinked(&parent, &name);
                    let mut mask = kernel_core::fs_notify::IN_DELETE;
                    if victim_is_dir {
                        mask |= kernel_core::fs_notify::IN_ISDIR;
                    }
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        victim_ino,
                        Some(parent_ino),
                        mask,
                        0,
                        Some(&name),
                        None,
                    );
                    if last_link && victim_exclusive {
                        kernel_core::fs_notify::notify_inode_destroyed(fs_id, victim_ino);
                    }
                    return Ok(());
                }
                Some((parent, name, victim, touched_blocking))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let mutation = topology.context(&context);
            let view = table.view.read();
            context.revalidate()?;
            let (current, current_name, current_victim) = match preflight {
                Some((parent, name, victim, true)) => {
                    let current = view.canonical_same_mount(&parent)?;
                    let current_victim = current.mount.fs.lookup(&current.inode, &name)?;
                    if current_victim.ino() != victim.ino() {
                        return Err(FsError::Again);
                    }
                    drop(victim);
                    (current, name, current_victim)
                }
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (current, current_name, current_victim, _, _) =
                        match plan_locks(&mut borrowed) {
                            Ok(v) => v,
                            Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                                drop(borrowed);
                                drop(view);
                                drop(mutation);
                                drop(topology);
                                force_preflight = true;
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                    if let Some((parent, name, victim, _)) = preflight {
                        if !current.same(&parent)
                            || current_name != name
                            || current_victim.ino() != victim.ino()
                        {
                            return Err(FsError::Again);
                        }
                        drop(victim);
                    }
                    (current, current_name, current_victim)
                }
            };
            if self.covered_in_any_namespace(&current_victim) {
                return Err(FsError::Busy);
            }
            // Release the temporary VFS validation pins before invoking the
            // filesystem so unlinked zero-block files with no open descriptors are
            // observed as exclusively referenced and eligible for single-tx
            // `UNLINK_FREE` reclamation. Topology write lock + `victim_ino`
            // preserve identity binding.
            current.mount.clear_expire_mark();
            if current.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let fs_id = current.inode.fs_id();
            let mount_id = current.mount.id;
            let parent_ino = current.inode.ino();
            let victim_ino = current_victim.ino();
            let victim_stat = current_victim.stat().ok();
            let victim_is_dir = victim_stat.as_ref().is_some_and(|s| s.mode.is_dir());
            let last_link = victim_stat.as_ref().is_some_and(|s| s.nlink <= 1);
            let is_in_memory_fs = current.mount.fs.supports_in_memory_xattr();
            crate::cache::invalidate_for_unlink(
                &current.mount.fs,
                parent_ino,
                &current_name,
                victim_ino,
                victim_is_dir,
            );
            let victim_exclusive = Arc::strong_count(&current_victim) == 1;
            drop(current_victim);
            current.mount.fs.unlink(
                &current.inode,
                &current_name,
                victim_ino,
                must_dir,
                &mutation,
            )?;
            invalidate_exec_image_cache_ino(victim_ino);
            self.notify_exec_handles_unlinked(&current, &current_name);
            drop(view);
            drop(mutation);
            drop(topology);
            let mut mask = kernel_core::fs_notify::IN_DELETE;
            if victim_is_dir {
                mask |= kernel_core::fs_notify::IN_ISDIR;
            }
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                mount_id,
                victim_ino,
                Some(parent_ino),
                mask,
                0,
                Some(&current_name),
                None,
            );
            // For RamFs, `RamFsInode::drop` purges xattrs and retires watches at
            // true inode reclamation (preserving xattrs/watches while open FDs
            // still exist). For disk filesystems that freed an uncached inode
            // directly during unlink, retire watches here.
            if !is_in_memory_fs && last_link && victim_exclusive {
                kernel_core::fs_notify::notify_inode_destroyed(fs_id, victim_ino);
            }
            return Ok(());
        }
    }
    pub fn unlink(&self, name: &str, must_dir: Option<bool>) -> Result<(), FsError> {
        self.unlink_using(name, must_dir, OperationContext::current_for_path(name)?)
    }
    pub fn unlink_trusted(&self, name: &str, must_dir: Option<bool>) -> Result<(), FsError> {
        self.unlink_using(name, must_dir, self.trusted_context(&ROOT_MNT_NAMESPACE)?)
    }

    fn rename_using(
        &self,
        old: &str,
        new: &str,
        noreplace: bool,
        context: OperationContext,
    ) -> Result<(), FsError> {
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let (old_parent, old_name, old_trailing) =
                path::resolve_parent_locks(&context, locks, old)?;
            let (new_parent, new_name, new_trailing) =
                path::resolve_parent_locks(&context, locks, new)?;
            if old_parent.mount.id != new_parent.mount.id
                || !Arc::ptr_eq(&old_parent.mount.state, &new_parent.mount.state)
            {
                return Err(FsError::CrossDev);
            }
            let blocking = old_parent.mount.fs.is_userspace_blocking();
            let source = locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&old_parent.inode, &old_name)
            })?;
            let dest = match locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&new_parent.inode, &new_name)
            }) {
                Ok(inode) => Some(inode),
                Err(FsError::NotFound) => None,
                Err(error) => return Err(error),
            };
            let source_stat = locks.with_released_if(blocking, || source.stat())?;
            if (old_trailing || new_trailing) && !source_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            let old_stat = locks.with_released_if(blocking, || old_parent.inode.stat())?;
            let new_stat = locks.with_released_if(blocking, || new_parent.inode.stat())?;
            if !context.permits_on_mount(&old_parent.mount, &old_stat, false, true, true)
                || !context.permits_on_mount(&new_parent.mount, &new_stat, false, true, true)
            {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &old_parent.mount, &old_stat, &source_stat)?;
            let mut dst_req = Self::landlock_make_bit(source_stat.mode.file_type);
            if let Some(dest) = &dest {
                let dest_stat = locks.with_released_if(blocking, || dest.stat())?;
                Self::sticky(&context, &new_parent.mount, &new_stat, &dest_stat)?;
                dst_req |= Self::landlock_remove_bit(dest_stat.mode.is_dir());
            }
            Self::landlock_check_path(
                &context,
                locks.view(),
                &old_parent,
                None,
                Self::landlock_remove_bit(source_stat.mode.is_dir()),
            )?;
            Self::landlock_check_path(&context, locks.view(), &new_parent, None, dst_req)?;
            Self::landlock_check_reparent(
                &context,
                locks.view(),
                &old_parent,
                &new_parent,
                source_stat.mode.is_dir(),
            )?;
            Ok((
                old_parent,
                old_name,
                new_parent,
                new_name,
                source,
                dest,
                locks.touched_blocking(),
            ))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (old_parent, old_name, new_parent, new_name, source, dest, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    lsm::hook_file_rename(
                        &context.subject,
                        old_parent.inode.ino(),
                        hash_path(&old_name),
                        new_parent.inode.ino(),
                        hash_path(&new_name),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                }
                if old_parent.mount.fs.is_userspace_blocking() {
                    if self.covered_in_any_namespace(&source) {
                        return Err(FsError::Busy);
                    }
                    if let Some(dest) = &dest {
                        if self.covered_in_any_namespace(dest) {
                            return Err(FsError::Busy);
                        }
                    }
                    old_parent.mount.clear_expire_mark();
                    if old_parent.mount.is_readonly() || new_parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let prepared_exec_name = crate::path::ExecEntryName::try_new(&new_name)?;
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.context(&context);
                    old_parent.mount.fs.rename(
                        &old_parent.inode,
                        &old_name,
                        &new_parent.inode,
                        &new_name,
                        noreplace,
                        source.ino(),
                        dest.as_ref().map(|d| d.ino()),
                        &mutation,
                    )?;
                    topology::notify_unlocked_mutation();
                    let same_inode_noop = dest.as_ref().is_some_and(|dest_inode| {
                        dest_inode.fs_id() == source.fs_id() && dest_inode.ino() == source.ino()
                    });
                    let fs_id = source.fs_id();
                    let old_mount_id = old_parent.mount.id;
                    let new_mount_id = new_parent.mount.id;
                    let src_ino = source.ino();
                    let src_is_dir = source.is_dir();
                    let old_parent_ino = old_parent.inode.ino();
                    let new_parent_ino = new_parent.inode.ino();
                    let obj = crate::traits::make_fanotify_object(&new_parent.mount, &source);
                    if !same_inode_noop {
                        self.notify_exec_handles_renamed(
                            &old_parent,
                            &old_name,
                            &new_parent,
                            &prepared_exec_name,
                            &source,
                        );
                        let cookie = (src_ino as u32).wrapping_mul(2654435761) | 1;
                        let dir_bit = if src_is_dir {
                            kernel_core::fs_notify::IN_ISDIR
                        } else {
                            0
                        };
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            old_mount_id,
                            src_ino,
                            Some(old_parent_ino),
                            kernel_core::fs_notify::IN_MOVED_FROM | dir_bit,
                            cookie,
                            Some(&old_name),
                            obj.clone(),
                        );
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            new_mount_id,
                            src_ino,
                            Some(new_parent_ino),
                            kernel_core::fs_notify::IN_MOVED_TO | dir_bit,
                            cookie,
                            Some(&new_name),
                            obj.clone(),
                        );
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            new_mount_id,
                            src_ino,
                            None,
                            kernel_core::fs_notify::IN_MOVE_SELF,
                            0,
                            None,
                            obj,
                        );
                    }
                    return Ok(());
                }
                Some((
                    old_parent,
                    old_name,
                    new_parent,
                    new_name,
                    source,
                    dest,
                    touched_blocking,
                ))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let mutation = topology.context(&context);
            let view = table.view.read();
            context.revalidate()?;
            let (
                current_old,
                current_old_name,
                current_new,
                current_new_name,
                current_source,
                current_dest,
            ) = match preflight {
                Some((old_parent, old_name, new_parent, new_name, source, dest, true)) => {
                    let current_old = view.canonical_same_mount(&old_parent)?;
                    let current_new = view.canonical_same_mount(&new_parent)?;
                    let current_source =
                        current_old.mount.fs.lookup(&current_old.inode, &old_name)?;
                    let current_dest =
                        match current_old.mount.fs.lookup(&current_new.inode, &new_name) {
                            Ok(inode) => Some(inode),
                            Err(FsError::NotFound) => None,
                            Err(error) => return Err(error),
                        };
                    if current_source.ino() != source.ino()
                        || current_dest.as_ref().map(|i| i.ino()) != dest.as_ref().map(|i| i.ino())
                    {
                        return Err(FsError::Again);
                    }
                    (
                        current_old,
                        old_name,
                        current_new,
                        new_name,
                        current_source,
                        current_dest,
                    )
                }
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                        _,
                    ) = match plan_locks(&mut borrowed) {
                        Ok(v) => v,
                        Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                            drop(borrowed);
                            drop(view);
                            drop(mutation);
                            drop(topology);
                            force_preflight = true;
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some((old_parent, old_name, new_parent, new_name, source, dest, _)) =
                        preflight
                    {
                        if !current_old.same(&old_parent)
                            || current_old_name != old_name
                            || !current_new.same(&new_parent)
                            || current_new_name != new_name
                            || current_source.ino() != source.ino()
                            || current_dest.as_ref().map(|inode| inode.ino())
                                != dest.as_ref().map(|inode| inode.ino())
                        {
                            return Err(FsError::Again);
                        }
                    }
                    (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                    )
                }
            };
            if self.covered_in_any_namespace(&current_source) {
                return Err(FsError::Busy);
            }
            if let Some(dest) = &current_dest {
                if self.covered_in_any_namespace(dest) {
                    return Err(FsError::Busy);
                }
            }
            // Prepare shared destination-name storage BEFORE committing `fs.rename`
            // so post-commit exec-handle publication cannot fail.
            current_old.mount.clear_expire_mark();
            if current_old.mount.is_readonly() || current_new.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let prepared_exec_name = crate::path::ExecEntryName::try_new(&current_new_name)?;
            crate::cache::invalidate_for_rename(
                &current_old.mount.fs,
                current_old.inode.ino(),
                &current_old_name,
                current_new.inode.ino(),
                &current_new_name,
                current_dest
                    .as_ref()
                    .filter(|d| d.ino() != current_source.ino())
                    .map(|d| (d.ino(), d.is_dir())),
            );
            current_old.mount.fs.rename(
                &current_old.inode,
                &current_old_name,
                &current_new.inode,
                &current_new_name,
                noreplace,
                current_source.ino(),
                current_dest.as_ref().map(|dest| dest.ino()),
                &mutation,
            )?;
            // POSIX rename(2): renaming between two distinct hard links to the same
            // inode is a successful no-op that leaves both directory entries intact.
            let same_inode_noop = current_dest.as_ref().is_some_and(|dest_inode| {
                dest_inode.fs_id() == current_source.fs_id()
                    && dest_inode.ino() == current_source.ino()
            });
            let fs_id = current_source.fs_id();
            let old_mount_id = current_old.mount.id;
            let new_mount_id = current_new.mount.id;
            let src_ino = current_source.ino();
            let src_is_dir = current_source.is_dir();
            let old_parent_ino = current_old.inode.ino();
            let new_parent_ino = current_new.inode.ino();
            let obj = crate::traits::make_fanotify_object(&current_new.mount, &current_source);
            if !same_inode_noop {
                self.notify_exec_handles_renamed(
                    &current_old,
                    &current_old_name,
                    &current_new,
                    &prepared_exec_name,
                    &current_source,
                );
            }
            drop(view);
            drop(mutation);
            drop(topology);
            if !same_inode_noop {
                let cookie = (src_ino as u32).wrapping_mul(2654435761) | 1;
                let dir_bit = if src_is_dir {
                    kernel_core::fs_notify::IN_ISDIR
                } else {
                    0
                };
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    old_mount_id,
                    src_ino,
                    Some(old_parent_ino),
                    kernel_core::fs_notify::IN_MOVED_FROM | dir_bit,
                    cookie,
                    Some(&current_old_name),
                    obj.clone(),
                );
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    new_mount_id,
                    src_ino,
                    Some(new_parent_ino),
                    kernel_core::fs_notify::IN_MOVED_TO | dir_bit,
                    cookie,
                    Some(&current_new_name),
                    obj.clone(),
                );
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    new_mount_id,
                    src_ino,
                    None,
                    kernel_core::fs_notify::IN_MOVE_SELF,
                    0,
                    None,
                    obj,
                );
            }
            return Ok(());
        }
    }
    pub fn rename(&self, old: &str, new: &str, noreplace: bool) -> Result<(), FsError> {
        let context = if old.starts_with('/') && new.starts_with('/') {
            OperationContext::current_for_path(old)?
        } else {
            OperationContext::current()?
        };
        self.rename_using(old, new, noreplace, context)
    }
    pub fn rename_trusted(&self, old: &str, new: &str, noreplace: bool) -> Result<(), FsError> {
        self.rename_using(
            old,
            new,
            noreplace,
            self.trusted_context(&ROOT_MNT_NAMESPACE)?,
        )
    }

    pub fn readdir(&self, name: &str) -> Result<Vec<DirEntry>, FsError> {
        let context = OperationContext::current()?;
        let path = self.observe_locks(&context, |locks| {
            let resolved = path::resolve_at_locks(
                &context,
                locks,
                None,
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )?
            .found()?;
            resolved.mount.clear_expire_mark();
            Self::landlock_check_path(
                &context,
                locks.view(),
                &resolved,
                None,
                kernel_core::syscall::LANDLOCK_ACCESS_FS_READ_DIR,
            )?;
            Ok(resolved)
        })?;
        let stat = path.inode.stat()?;
        if !stat.mode.is_dir() {
            return Err(FsError::NotDir);
        }
        if !context.permits_on_mount(&path.mount, &stat, true, false, true) {
            return Err(FsError::PermDenied);
        }
        lsm::hook_file_permission(&context.subject, stat.ino, 5)
            .map_err(|_| FsError::PermDenied)?;
        let mut result = Vec::new();
        let mut offset = 0;
        while let Some((next, entry)) = path.inode.readdir(offset)? {
            if next <= offset || result.len() >= 4096 {
                return Err(FsError::NoMem);
            }
            result.try_reserve(1).map_err(|_| FsError::NoMem)?;
            // lint-fallible: PREALLOCATED(result reserved one element immediately above; push moves the already owned entry)
            result.push(entry);
            offset = next;
        }
        Ok(result)
    }

    pub fn read_file_for_exec(&self, name: &str, max: usize) -> Result<Vec<u8>, SyscallError> {
        self.read_exec_using(
            name,
            max,
            OperationContext::current().map_err(fs_error_to_syscall)?,
        )
    }

    /// + N4: Read an executable file directly into a page-backed
    /// [`kernel_core::ExecImage`] while capturing `S_ISUID` / `S_ISGID` inode
    /// bits, the symlink-resolved display path, and a pinned VFS file handle
    /// for `/proc/[pid]/exe`.
    pub fn read_file_for_exec_image(
        &self,
        name: &str,
        max: usize,
    ) -> Result<kernel_core::syscall::ExecReadResult, SyscallError> {
        let context = OperationContext::current().map_err(fs_error_to_syscall)?;
        let (path, canonical_path, file_handle) = self
            .lookup_using_with_canonical_path(
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &context,
            )
            .map_err(fs_error_to_syscall)?;
        path.mount.clear_expire_mark();
        let (target_inode, target_mount) = match path
            .inode
            .as_any()
            .downcast_ref::<crate::devfs::DevFdSpecialTargetInode>()
            .and_then(|special| special.unmounted_regular_inode())
        {
            Some(unmounted) => (unmounted, None),
            None => (Arc::clone(&path.inode), Some(Arc::clone(&path.mount))),
        };
        if target_mount.as_ref().is_some_and(|m| m.is_noexec()) {
            return Err(SyscallError::EACCES);
        }
        let stat = target_inode.stat().map_err(fs_error_to_syscall)?;
        if stat.mode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        if !stat.mode.is_file()
            || (stat.mode.perm & 0o111) == 0
            || !target_mount.as_ref().map_or_else(
                || context.permits(&stat, true, false, true),
                |m| context.permits_on_mount(m, &stat, true, false, true),
            )
        {
            return Err(SyscallError::EACCES);
        }
        lsm::hook_file_open(
            &context.subject,
            stat.ino,
            LsmOpenFlags(0),
            &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), hash_path(name)),
        )
        .map_err(|_| SyscallError::EACCES)?;
        let nosuid = target_mount.as_ref().is_some_and(|m| m.is_nosuid());
        let mode_raw = stat.mode.to_raw();
        let setid = kernel_core::ExecSetid {
            setuid: (!nosuid && mode_raw & 0o4000 != 0)
                .then(|| {
                    target_mount
                        .as_ref()
                        .map_or(Some(stat.uid), |m| m.map_uid_from_fs(stat.uid))
                })
                .flatten(),
            setgid: (!nosuid && mode_raw & 0o2000 != 0)
                .then(|| {
                    target_mount
                        .as_ref()
                        .map_or(Some(stat.gid), |m| m.map_gid_from_fs(stat.gid))
                })
                .flatten(),
        };
        let image = match target_mount.as_ref() {
            Some(m) => match try_open_demand_exec_image(&target_inode, m, &stat, setid, max)? {
                Some(demand_img) => demand_img,
                None => read_inode_into_exec_image_cached(&target_inode, &stat, setid, max)?,
            },
            None => read_inode_into_exec_image_cached(&target_inode, &stat, setid, max)?,
        };
        Ok(kernel_core::syscall::ExecReadResult {
            image,
            canonical_path,
            file_handle: Some(file_handle as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
        })
    }

    /// `execveat(322)` VFS reader supporting `dirfd`, `AT_EMPTY_PATH`
    /// (including anonymous `memfd_create` descriptors), and `AT_SYMLINK_NOFOLLOW`.
    pub fn read_file_for_exec_at_image(
        &self,
        dirfd: i32,
        name: &str,
        follow: bool,
        empty_path: bool,
        max: usize,
    ) -> Result<kernel_core::syscall::ExecReadResult, SyscallError> {
        const AT_FDCWD: i32 = -100;
        if follow && !empty_path && (dirfd == AT_FDCWD || name.starts_with('/')) {
            return self.read_file_for_exec_image(name, max);
        }

        let context = OperationContext::current().map_err(fs_error_to_syscall)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };

        // When `AT_EMPTY_PATH` is requested with an empty pathname
        // on an explicit `dirfd`, inspect the descriptor directly so:
        //  - Non-VFS descriptors (pipe/socket/eventfd/pidfd) return `EACCES` (not `ENOTDIR`),
        //  - Unmounted anonymous files (`memfd_create`, where `pinned_mount().is_none()`)
        //    execute directly from `base_handle.inode()` instead of failing `ENOTDIR`.
        let (target_inode, target_mount, canonical_path, file_handle): (
            Arc<dyn Inode>,
            Option<Arc<Mount>>,
            Option<String>,
            Option<Arc<dyn kernel_core::fs_context::FsExecFileHandle>>,
        ) = if name.is_empty() && empty_path && dirfd != AT_FDCWD {
            let handle = match Self::fd_file_handle(&context, dirfd) {
                Ok(h) => h,
                Err(FsError::NotDir) => return Err(SyscallError::EACCES),
                Err(e) => return Err(fs_error_to_syscall(e)),
            };
            if let Some(pinned_mount) = handle.pinned_mount() {
                let (resolved, exec_handle) = self
                    .observe(&context, |view| {
                        let resolved = handle.resolved_path(view)?;
                        let target_parent = handle.pinned_parent().map(|parent_ino| ResolvedPath {
                            mount: Arc::clone(&resolved.mount),
                            inode: Arc::clone(parent_ino),
                            epoch: view.epoch,
                        });
                        Self::landlock_check_path(
                            &context,
                            view,
                            &resolved,
                            target_parent.as_ref(),
                            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                        )?;
                        let exec_handle =
                            crate::path::ExecFileHandle::try_new(resolved.clone(), None)?;
                        self.register_exec_handle(&exec_handle)?;
                        Ok((resolved, exec_handle))
                    })
                    .map_err(fs_error_to_syscall)?;
                // Use the descriptor's own pinned mount (not `resolved.mount`,
                // which substitutes the current namespace's clone by mount ID)
                // so `noexec` and `nosuid` enforce the original mount's policy.
                (
                    resolved.inode,
                    Some(Arc::clone(pinned_mount)),
                    None,
                    Some(exec_handle as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
                )
            } else {
                // Enforce Landlock `EXECUTE` on unmounted anonymous FDs (e.g. `memfd_create`).
                if let Some(ref domain) = context.landlock_domain {
                    let permitted = match handle.inode.landlock_generation() {
                        Some(gen) => domain.permits_fs_access(
                            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                            &[(handle.inode.fs_id(), handle.inode.ino(), gen)],
                        ),
                        None => domain.permits_fs_access(
                            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                            &[],
                        ),
                    };
                    if !permitted {
                        return Err(SyscallError::EACCES);
                    }
                }
                (Arc::clone(&handle.inode), None, None, None)
            }
        } else {
            let base_handle = Self::target_base_handle(&context, dirfd, name, empty_path)
                .map_err(fs_error_to_syscall)?;
            let (resolved, canonical, exec_handle) = self
                .observe_locks(&context, |locks| {
                    let base_resolved = match base_handle.as_ref() {
                        Some(h) => Some(h.resolved_path(locks.view())?),
                        None => None,
                    };
                    if name.is_empty() && empty_path {
                        let resolved = Self::resolve_target_in_locks(
                            &context,
                            locks,
                            dirfd,
                            base_handle.as_ref(),
                            name,
                            final_link,
                            empty_path,
                        )?;
                        Self::landlock_check_path(
                            &context,
                            locks.view(),
                            &resolved,
                            None,
                            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                        )?;
                        let handle = crate::path::ExecFileHandle::try_new(resolved.clone(), None)?;
                        self.register_exec_handle(&handle)?;
                        return Ok((resolved, None, handle));
                    }
                    let (resolved, canonical, binding, parent_dir) =
                        path::resolve_at_with_canonical_path_and_parent_locks(
                            &context,
                            locks,
                            base_resolved.as_ref(),
                            name,
                            ResolveFlags::empty(),
                            final_link,
                        )?;
                    if let Some(unmounted) = resolved
                        .inode
                        .as_any()
                        .downcast_ref::<crate::devfs::DevFdSpecialTargetInode>()
                        .and_then(|special| special.unmounted_regular_inode())
                    {
                        if let Some(ref domain) = context.landlock_domain {
                            let permitted = match unmounted.landlock_generation() {
                                Some(gen) => domain.permits_fs_access(
                                    kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                                    &[(unmounted.fs_id(), unmounted.ino(), gen)],
                                ),
                                None => domain.permits_fs_access(
                                    kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                                    &[],
                                ),
                            };
                            if !permitted {
                                return Err(FsError::PermDenied);
                            }
                        }
                    } else {
                        Self::landlock_check_path(
                            &context,
                            locks.view(),
                            &resolved,
                            parent_dir.as_ref(),
                            kernel_core::syscall::LANDLOCK_ACCESS_FS_EXECUTE,
                        )?;
                    }
                    let handle = match binding {
                        path::ExecBinding::ReusedHandle(existing) => existing,
                        path::ExecBinding::NewLocation(location) => {
                            let handle =
                                crate::path::ExecFileHandle::try_new(resolved.clone(), location)?;
                            self.register_exec_handle(&handle)?;
                            handle
                        }
                    };
                    Ok((resolved, canonical, handle))
                })
                .map_err(fs_error_to_syscall)?;
            let (exec_inode, exec_mount) = match resolved
                .inode
                .as_any()
                .downcast_ref::<crate::devfs::DevFdSpecialTargetInode>()
                .and_then(|special| special.unmounted_regular_inode())
            {
                Some(unmounted) => (unmounted, None),
                None => (resolved.inode, Some(resolved.mount)),
            };
            (
                exec_inode,
                exec_mount,
                canonical,
                Some(exec_handle as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
            )
        };

        if let Some(ref m) = target_mount {
            m.clear_expire_mark();
            if m.is_noexec() {
                return Err(SyscallError::EACCES);
            }
        }
        let stat = target_inode.stat().map_err(fs_error_to_syscall)?;
        // Linux execveat(2) returns ELOOP for both `AT_SYMLINK_NOFOLLOW`
        // on a symlink AND `AT_EMPTY_PATH` on an `O_PATH | O_NOFOLLOW` symlink fd.
        if stat.mode.is_symlink() {
            return Err(SyscallError::ELOOP);
        }
        if stat.mode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        if !stat.mode.is_file()
            || (stat.mode.perm & 0o111) == 0
            || !target_mount.as_ref().map_or_else(
                || context.permits(&stat, true, false, true),
                |m| context.permits_on_mount(m, &stat, true, false, true),
            )
        {
            return Err(SyscallError::EACCES);
        }
        lsm::hook_file_open(
            &context.subject,
            stat.ino,
            LsmOpenFlags(0),
            &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), hash_path(name)),
        )
        .map_err(|_| SyscallError::EACCES)?;
        let nosuid = target_mount.as_ref().is_some_and(|m| m.is_nosuid());
        let mode_raw = stat.mode.to_raw();
        let setid = kernel_core::ExecSetid {
            setuid: (!nosuid && mode_raw & 0o4000 != 0)
                .then(|| {
                    target_mount
                        .as_ref()
                        .map_or(Some(stat.uid), |m| m.map_uid_from_fs(stat.uid))
                })
                .flatten(),
            setgid: (!nosuid && mode_raw & 0o2000 != 0)
                .then(|| {
                    target_mount
                        .as_ref()
                        .map_or(Some(stat.gid), |m| m.map_gid_from_fs(stat.gid))
                })
                .flatten(),
        };
        let image = match target_mount.as_ref() {
            Some(m) => match try_open_demand_exec_image(&target_inode, m, &stat, setid, max)? {
                Some(demand_img) => demand_img,
                None => read_inode_into_exec_image_cached(&target_inode, &stat, setid, max)?,
            },
            None => read_inode_into_exec_image_cached(&target_inode, &stat, setid, max)?,
        };
        Ok(kernel_core::syscall::ExecReadResult {
            image,
            canonical_path,
            file_handle,
        })
    }

    pub fn read_file_for_exec_trusted(
        &self,
        name: &str,
        max: usize,
    ) -> Result<Vec<u8>, SyscallError> {
        self.read_exec_using(
            name,
            max,
            self.trusted_context(&ROOT_MNT_NAMESPACE)
                .map_err(fs_error_to_syscall)?,
        )
    }

    fn read_exec_using(
        &self,
        name: &str,
        max: usize,
        context: OperationContext,
    ) -> Result<Vec<u8>, SyscallError> {
        let mut result = Vec::new();
        let _ = self.read_exec_using_sink(name, context, |chunk| {
            if result
                .len()
                .checked_add(chunk.len())
                .filter(|size| *size <= max)
                .is_none()
            {
                return Err(SyscallError::E2BIG);
            }
            result
                .try_reserve(chunk.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            result.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(result)
    }

    #[allow(clippy::type_complexity)]
    fn read_exec_using_sink<F>(
        &self,
        name: &str,
        context: OperationContext,
        mut sink: F,
    ) -> Result<
        (
            kernel_core::ExecSetid,
            Option<String>,
            Arc<crate::path::ExecFileHandle>,
        ),
        SyscallError,
    >
    where
        F: FnMut(&[u8]) -> Result<(), SyscallError>,
    {
        let (path, canonical_path, file_handle) = self
            .lookup_using_with_canonical_path(
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &context,
            )
            .map_err(fs_error_to_syscall)?;
        path.mount.clear_expire_mark();
        if path.mount.is_noexec() {
            return Err(SyscallError::EACCES);
        }
        let stat = path.inode.stat().map_err(fs_error_to_syscall)?;
        if stat.mode.is_dir() {
            return Err(SyscallError::EISDIR);
        }
        // POSIX / Linux execve(2): even root (CAP_DAC_OVERRIDE) cannot execute
        // a regular file unless at least one execute bit (S_IXUGO = 0o111) is set.
        if !stat.mode.is_file()
            || (stat.mode.perm & 0o111) == 0
            || !context.permits_on_mount(&path.mount, &stat, true, false, true)
        {
            return Err(SyscallError::EACCES);
        }
        lsm::hook_file_open(
            &context.subject,
            stat.ino,
            LsmOpenFlags(0),
            &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), hash_path(name)),
        )
        .map_err(|_| SyscallError::EACCES)?;
        let nosuid = path.mount.is_nosuid();
        let mode_raw = stat.mode.to_raw();
        let setid = kernel_core::ExecSetid {
            setuid: (!nosuid && mode_raw & 0o4000 != 0)
                .then(|| path.mount.map_uid_from_fs(stat.uid))
                .flatten(),
            setgid: (!nosuid && mode_raw & 0o2000 != 0)
                .then(|| path.mount.map_gid_from_fs(stat.gid))
                .flatten(),
        };
        let mut offset = 0;
        let mut bytes = [0; 4096];
        loop {
            let count = path
                .inode
                .read_at(offset, &mut bytes)
                .map_err(fs_error_to_syscall)?;
            if count > bytes.len() {
                return Err(SyscallError::EIO);
            }
            if count == 0 {
                return Ok((setid, canonical_path, file_handle));
            }
            sink(&bytes[..count])?;
            offset += count as u64;
        }
    }

    pub fn getcwd(&self) -> Result<String, FsError> {
        let context = OperationContext::current()?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        path::render_cwd_locks(&context, &mut locks)
    }

    /// Render active mounts in the caller's mount namespace and root view
    /// for `/proc/mounts`.
    pub(crate) fn render_mounts(&self) -> Result<mm::AdmittedString, FsError> {
        let context = OperationContext::current()?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        path::render_mounts_locks(&context, &mut locks)
    }

    /// Render active mounts in Linux `/proc/<pid>/mountinfo` format for a
    /// target process's snapshotted mount namespace and root handle.
    pub(crate) fn render_mountinfo_for_process(
        &self,
        mount_ns: &Arc<MountNamespace>,
        fs_root: &Option<Arc<dyn kernel_core::fs_context::FsDirectoryHandle>>,
    ) -> Result<mm::AdmittedString, FsError> {
        let table = self.ensure_namespace_table(mount_ns)?;
        let mut locks = path::ViewLock::new_releasable(&table);
        path::render_mountinfo_locks(fs_root, &mut locks)
    }

    #[cfg(test)]
    pub(crate) fn render_mounts_in_namespace(
        &self,
        ns: &Arc<MountNamespace>,
    ) -> Result<mm::AdmittedString, FsError> {
        let context = self.trusted_context(ns)?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context.revalidate()?;
        path::render_mounts_locks(&context, &mut locks)
    }

    /// Preserve Zero-OS access()'s effective-ID contract. Resolve, test the raw
    /// host inode owner and mediate the requested mask under one credential span.
    pub fn access(&self, name: &str, mode: i32) -> Result<(), FsError> {
        self.access_authorized_inner(
            name,
            mode,
            OperationContext::current_for_path(name)?,
            lsm::is_permissive_noop(),
            |context, path, mask| {
                lsm::hook_file_permission(&context.subject, path.inode.ino(), mask)
                    .map_err(|_| FsError::PermDenied)
            },
        )
    }

    fn access_authorized<H>(
        &self,
        name: &str,
        mode: i32,
        context: OperationContext,
        authorize: H,
    ) -> Result<(), FsError>
    where
        H: FnOnce(&OperationContext, &ResolvedPath, u32) -> Result<(), FsError>,
    {
        self.access_authorized_inner(name, mode, context, false, authorize)
    }

    fn access_authorized_inner<H>(
        &self,
        name: &str,
        mode: i32,
        context: OperationContext,
        permissive_noop: bool,
        authorize: H,
    ) -> Result<(), FsError>
    where
        H: FnOnce(&OperationContext, &ResolvedPath, u32) -> Result<(), FsError>,
    {
        if mode & !7 != 0 {
            return Err(FsError::Invalid);
        }
        let resolve = |locks: &mut path::ViewLock<'_>| {
            let resolved = path::resolve_locks(
                &context,
                locks,
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )?
            .found()?;
            resolved.mount.clear_expire_mark();
            let stat = locks.with_released_if(resolved.mount.fs.is_userspace_blocking(), || {
                resolved.inode.stat()
            })?;
            if (mode & 2 != 0)
                && resolved.mount.is_readonly()
                && !matches!(
                    stat.mode.file_type,
                    FileType::CharDevice
                        | FileType::BlockDevice
                        | FileType::Fifo
                        | FileType::Socket
                )
            {
                return Err(FsError::ReadOnly);
            }
            if (mode & 1 != 0)
                && stat.mode.is_file()
                && (resolved.mount.is_noexec() || (stat.mode.perm & 0o111) == 0)
            {
                return Err(FsError::PermDenied);
            }
            if !context.permits_on_mount(
                &resolved.mount,
                &stat,
                mode & 4 != 0,
                mode & 2 != 0,
                mode & 1 != 0,
            ) {
                return Err(FsError::PermDenied);
            }
            Ok(resolved)
        };
        let expected = self.observe_locks(&context, resolve)?;
        // Include F_OK (mask zero); missing context or a denied hook is never
        // interpreted as permission. Reentrant hooks run outside topology locks.
        if permissive_noop {
            return Ok(());
        }
        authorize(&context, &expected, mode as u32)?;
        self.observe_locks(&context, |locks| {
            let current = resolve(locks)?;
            if current.same(&expected) {
                Ok(())
            } else {
                Err(FsError::Again)
            }
        })
    }

    /// Linux `fs.protected_hardlinks = 1` non-owner eligibility check:
    /// target must be a regular file, neither SUID nor SGID-executable, and
    /// strictly readable AND writable by the caller's DAC identity.
    #[inline]
    fn safe_hardlink_source(stat: &Stat, euid: u32, egid: u32, groups: &[u32]) -> bool {
        if !stat.mode.is_file() {
            return false;
        }
        if (stat.mode.perm & 0o4000) != 0 {
            return false;
        }
        if (stat.mode.perm & 0o2010) == 0o2010 {
            return false;
        }
        crate::manager::permission_bits_allow_strict(
            Some(euid),
            Some(egid),
            groups,
            stat.mode.perm,
            stat.uid,
            stat.gid,
            true,
            true,
            false,
        )
    }

    /// Linux `fs.protected_hardlinks = 1` non-owner eligibility check with full
    /// `OperationContext` capabilities: preserves regular-file and non-SUID/
    /// non-SGID-exec checks while honoring root `CAP_DAC_OVERRIDE` for R+W.
    #[inline]
    fn safe_hardlink_source_context_on_mount(
        mount: &Mount,
        stat: &Stat,
        context: &OperationContext,
    ) -> bool {
        const CAP_DAC_OVERRIDE: u32 = 1;
        if !stat.mode.is_file() {
            return false;
        }
        if (stat.mode.perm & 0o4000) != 0 {
            return false;
        }
        if (stat.mode.perm & 0o2010) == 0o2010 {
            return false;
        }
        context.has_cap_wrt_inode(mount, stat.uid, stat.gid, CAP_DAC_OVERRIDE)
            || context.permits_strict_on_mount(mount, stat, true, true, false)
    }

    /// Prepare one coherent root, confinement flag and cwd for both pathname
    /// and descriptor entry points. Use the final locked mount view, including
    /// the mount identity when the same inode is visible at multiple roots, and
    /// stamp the target handle with the active view's epoch so inherited
    /// descriptors from another mount namespace cannot trigger stale pivot
    /// transitions in this namespace.
    fn prepare_directory_change(
        context: &OperationContext,
        current: &ResolvedPath,
        locks: &mut path::ViewLock<'_>,
        change_root: bool,
    ) -> Result<kernel_core::fs_context::FsContextState, FsError> {
        let mut replacement = context.fs.clone();
        replacement.generation = replacement
            .generation
            .checked_add(1)
            .ok_or(FsError::Again)?;
        if change_root {
            let before_epoch = locks.view().epoch;
            let cwd = path::handle_path(&context.fs.cwd, locks.view())?;
            let cwd_beneath = path::is_beneath_locks(&cwd, current, locks, false)?;
            if locks.view().epoch != before_epoch {
                return Err(FsError::Again);
            }
            let mut stamped = locks.view().canonical_same_mount(current)?;
            stamped.epoch = locks.view().epoch;
            let handle = stamped.directory_handle()?;
            replacement.chrooted = !locks
                .view()
                .root_path()
                .is_ok_and(|root| stamped.same(&root));
            replacement.root = Some(handle.clone());
            if !cwd_beneath {
                replacement.cwd = Some(handle);
            }
        } else {
            let mut stamped = locks.view().canonical_same_mount(current)?;
            stamped.epoch = locks.view().epoch;
            replacement.cwd = Some(stamped.directory_handle()?);
        }
        Ok(replacement)
    }

    pub fn change_directory(&self, name: &str, change_root: bool) -> Result<(), FsError> {
        const CAP_SYS_CHROOT: u32 = 18;
        let context = OperationContext::current()?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        // Single-pass fast path when LSM is permissive-noop: no unlocked LSM hook
        // runs between lookup and publication, and chdir/chroot never mutate the
        // mount tree, so `topology::read()` avoids global open-cache invalidation.
        if lsm::is_permissive_noop() {
            let old = {
                let mut locks = path::ViewLock::new_releasable(&table);
                context.revalidate()?;
                let current = path::resolve_locks(
                    &context,
                    &mut locks,
                    name,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    false,
                )?
                .found()?;
                current.mount.clear_expire_mark();
                let stat = locks
                    .with_released_if(current.mount.fs.is_userspace_blocking(), || {
                        current.inode.stat()
                    })?;
                if !stat.mode.is_dir() {
                    return Err(FsError::NotDir);
                }
                if !context.permits_on_mount(&current.mount, &stat, false, false, true) {
                    return Err(FsError::PermDenied);
                }
                if change_root && !context.has_root_cap(CAP_SYS_CHROOT) {
                    return Err(FsError::NotPermitted);
                }
                // Fast no-op when `chdir` targets the current working directory.
                if !change_root {
                    if let Some(ref cur_cwd) = context.fs.cwd {
                        if let Ok(cwd_path) =
                            path::handle_path(&Some(cur_cwd.clone()), locks.view())
                        {
                            if cwd_path.same(&current) {
                                return Ok(());
                            }
                        }
                    }
                }
                let replacement =
                    Self::prepare_directory_change(&context, &current, &mut locks, change_root)?;
                let published = context
                    .with_process(|process| {
                        let proc = process.lock();
                        if !Arc::ptr_eq(&proc.mount_ns, context.mount_namespace())
                            || !Arc::ptr_eq(&proc.user_ns, context.user_namespace())
                            || !context
                                .authorization
                                .as_ref()
                                .map(|auth| proc.credentials_match_authorization(auth))
                                .unwrap_or(false)
                        {
                            Err(replacement)
                        } else {
                            proc.fs.replace_if_matches(&context.fs, replacement)
                        }
                    })
                    .ok_or(FsError::PermDenied)?;
                match published {
                    Ok(displaced) => displaced,
                    Err(rejected) => {
                        drop(rejected);
                        return Err(FsError::Again);
                    }
                }
            };
            drop(old);
            return Ok(());
        }
        let resolved =
            self.lookup_using(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        resolved.mount.clear_expire_mark();
        let stat = resolved.inode.stat()?;
        if !stat.mode.is_dir() {
            return Err(FsError::NotDir);
        }
        if !context.permits_on_mount(&resolved.mount, &stat, false, false, true) {
            return Err(FsError::PermDenied);
        }
        if change_root && !context.has_root_cap(CAP_SYS_CHROOT) {
            return Err(FsError::NotPermitted);
        }
        lsm::hook_file_permission(&context.subject, stat.ino, 1)
            .map_err(|_| FsError::PermDenied)?;
        let old = {
            let mut locks = path::ViewLock::new_releasable(&table);
            context.revalidate()?;
            let current = path::resolve_locks(
                &context,
                &mut locks,
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )?
            .found()?;
            if !current.same(&resolved) {
                return Err(FsError::Again);
            }
            let cur_stat = locks
                .with_released_if(current.mount.fs.is_userspace_blocking(), || {
                    current.inode.stat()
                })?;
            if !context.permits_on_mount(&current.mount, &cur_stat, false, false, true) {
                return Err(FsError::PermDenied);
            }
            // Select the handle's epoch in the final guarded view. A pivot
            // during the unlocked hook must not misstamp a preflight handle.
            let replacement =
                Self::prepare_directory_change(&context, &current, &mut locks, change_root)?;
            let published = context
                .with_process(|process| {
                    let proc = process.lock();
                    if !Arc::ptr_eq(&proc.mount_ns, context.mount_namespace())
                        || !Arc::ptr_eq(&proc.user_ns, context.user_namespace())
                        || !context
                            .authorization
                            .as_ref()
                            .map(|auth| proc.credentials_match_authorization(auth))
                            .unwrap_or(false)
                    {
                        Err(replacement)
                    } else {
                        // The snapshot check and the store share one handle
                        // critical section, so a CLONE_FS sharer's chdir cannot interleave.
                        proc.fs.replace_if_matches(&context.fs, replacement)
                    }
                })
                .ok_or(FsError::PermDenied)?;
            // Displaced or rejected directory handles are released only after
            // the PCB lock, so a final directory drop never runs under it.
            match published {
                Ok(displaced) => displaced,
                Err(rejected) => {
                    drop(rejected);
                    return Err(FsError::Again);
                }
            }
        };
        drop(old);
        Ok(())
    }

    // ========================================================================
    // General dirfd resolution, *at family, fchdir, truncate, setattr
    //       (chmod/chown/utimensat), hard links, statx, statfs/fstatfs
    // ========================================================================

    /// Extract a cloned VFS `FileHandle` from `fd` in the calling process.
    ///
    /// Also handles Linux New Mount API `MountTreeFile` FDs (from `fsmount(432)`
    /// or `open_tree(OPEN_TREE_CLONE)`), synthesizing a detached root `FileHandle`
    /// so `openat(mnt_fd, "self/setgroups", ...)` and other `*at` syscalls work
    /// natively on detached mount trees (used by `crun 1.31+`).
    fn fd_file_handle(context: &OperationContext, fd: i32) -> Result<FileHandle, FsError> {
        if fd < 0 {
            return Err(FsError::BadFd);
        }
        enum FdLookup {
            Handle(FileHandle),
            MountTree(Arc<spin::Mutex<kernel_core::syscall::MountTreeState>>),
        }
        let lookup = context
            .with_process(|process| {
                let proc = process.lock();
                let desc = proc.get_fd(fd).ok_or(FsError::BadFd)?;
                if let Some(handle) = desc.as_any().downcast_ref::<FileHandle>() {
                    return Ok(FdLookup::Handle(handle.clone()));
                }
                if let Some(mt) = desc
                    .as_any()
                    .downcast_ref::<kernel_core::syscall::MountTreeFile>()
                {
                    return Ok(FdLookup::MountTree(Arc::clone(&mt.state)));
                }
                Err(FsError::NotDir)
            })
            .ok_or(FsError::BadFd)??;

        match lookup {
            FdLookup::Handle(h) => Ok(h),
            FdLookup::MountTree(mt_state) => {
                // Step 1: inspect `MountTreeState` briefly and drop the spinlock
                // BEFORE any filesystem constructor or process lookup so we never
                // invert `Process -> MountTreeState` (ABBA deadlock) or hold a
                // spinlock across heavy allocations.
                enum MtPrep {
                    Ready {
                        fs: Arc<dyn FileSystem>,
                        root_inode: Arc<dyn Inode>,
                        fs_state: Arc<path::FsWriteState>,
                        source: Option<Arc<path::MountSource>>,
                        flags: u64,
                        propagation: u32,
                        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
                        attr_override: Option<(u64, u64)>,
                    },
                    NeedBuild {
                        fs_type: mm::AdmittedString,
                        source_str: mm::AdmittedString,
                        options: mm::AdmittedString,
                        ms_flags: u64,
                        propagation: u32,
                        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
                        attr_override: Option<(u64, u64)>,
                        creator_pid_ns: Option<kernel_core::pid_namespace::PidNamespaceArc>,
                    },
                }

                let prep = {
                    let st = mt_state.lock();
                    if st.attaching {
                        return Err(FsError::Busy);
                    }
                    if st.attached && st.pinned_tree.is_none() {
                        return Err(FsError::Invalid);
                    }
                    if let Some(ref pinned) = st.pinned_tree {
                        let tree = pinned
                            .downcast_ref::<PinnedMountTree>()
                            .ok_or(FsError::NotDir)?;
                        let nodes = tree.nodes.lock();
                        let root_node = nodes.as_slice().first().ok_or(FsError::NotDir)?;
                        MtPrep::Ready {
                            fs: Arc::clone(&root_node.fs),
                            root_inode: Arc::clone(&root_node.root_inode),
                            fs_state: Arc::clone(&root_node.fs_state),
                            source: root_node.source.clone(),
                            flags: root_node.flags,
                            propagation: root_node.propagation,
                            idmap: root_node.idmap.clone(),
                            attr_override: st.attr_override,
                        }
                    } else {
                        MtPrep::NeedBuild {
                            fs_type: mm::AdmittedString::try_from_str(
                                HeapClass::Vfs,
                                st.fs_type.as_str(),
                            )
                            .map_err(|_| FsError::NoMem)?,
                            source_str: mm::AdmittedString::try_from_str(
                                HeapClass::Vfs,
                                st.source.as_str(),
                            )
                            .map_err(|_| FsError::NoMem)?,
                            options: mm::AdmittedString::try_from_str(
                                HeapClass::Vfs,
                                st.options.as_str(),
                            )
                            .map_err(|_| FsError::NoMem)?,
                            ms_flags: st.ms_flags,
                            propagation: st.propagation.unwrap_or(path::MOUNT_PROP_PRIVATE),
                            idmap: st.idmap.clone(),
                            attr_override: st.attr_override,
                            creator_pid_ns: st.creator_pid_ns.clone(),
                        }
                    }
                };

                let (
                    fs,
                    root_inode_for_mount,
                    base_fs_state,
                    source,
                    base_flags,
                    propagation,
                    idmap,
                    attr_override,
                ) = match prep {
                    MtPrep::Ready {
                        fs,
                        root_inode,
                        fs_state,
                        source,
                        flags,
                        propagation,
                        idmap,
                        attr_override,
                    } => (
                        fs,
                        root_inode,
                        fs_state,
                        source,
                        flags,
                        propagation,
                        idmap,
                        attr_override,
                    ),
                    MtPrep::NeedBuild {
                        fs_type,
                        source_str,
                        options,
                        mut ms_flags,
                        propagation,
                        idmap,
                        attr_override,
                        creator_pid_ns,
                    } => {
                        let built_fs: Arc<dyn FileSystem> = match fs_type.as_str() {
                            "proc" => {
                                let pid_ns = creator_pid_ns.unwrap_or_else(|| {
                                    Arc::clone(&kernel_core::ROOT_PID_NAMESPACE)
                                });
                                crate::procfs::ProcFs::try_new_for_pid_ns(pid_ns)?
                            }
                            "tmpfs" | "ramfs" => {
                                let is_tmpfs = fs_type.as_str() == "tmpfs";
                                let mut root_mode: u32 = if is_tmpfs { 0o1777 } else { 0o755 };
                                let mut root_uid: Option<u32> = context.fsuid;
                                let mut root_gid: Option<u32> = context.fsgid;
                                let mut max_bytes: Option<usize> = None;
                                let mut max_inodes: Option<u64> = None;
                                for tok in options.as_str().split(',').filter(|t| !t.is_empty()) {
                                    if let Some(val) = tok.strip_prefix("mode=") {
                                        let parsed = u32::from_str_radix(val, 8)
                                            .map_err(|_| FsError::Invalid)?;
                                        if parsed > 0o7777 {
                                            return Err(FsError::Invalid);
                                        }
                                        root_mode = parsed;
                                    } else if let Some(val) = tok.strip_prefix("uid=") {
                                        let parsed =
                                            val.parse::<u32>().map_err(|_| FsError::Invalid)?;
                                        root_uid = Some(if context.user_namespace().is_root() {
                                            parsed
                                        } else {
                                            context
                                                .user_namespace()
                                                .map_uid_from_ns(parsed)
                                                .ok_or(FsError::Invalid)?
                                        });
                                    } else if let Some(val) = tok.strip_prefix("gid=") {
                                        let parsed =
                                            val.parse::<u32>().map_err(|_| FsError::Invalid)?;
                                        root_gid = Some(if context.user_namespace().is_root() {
                                            parsed
                                        } else {
                                            context
                                                .user_namespace()
                                                .map_gid_from_ns(parsed)
                                                .ok_or(FsError::Invalid)?
                                        });
                                    } else if is_tmpfs && tok.starts_with("size=") {
                                        let val = &tok["size=".len()..];
                                        if val.is_empty() || val.starts_with('+') {
                                            return Err(FsError::Invalid);
                                        }
                                        if let Some(pct_str) = val.strip_suffix('%') {
                                            if pct_str.starts_with('+') {
                                                return Err(FsError::Invalid);
                                            }
                                            let pct = pct_str
                                                .parse::<usize>()
                                                .map_err(|_| FsError::Invalid)?;
                                            if pct > 100 {
                                                return Err(FsError::Invalid);
                                            }
                                            let pool =
                                                crate::ramfs::runtime_tmpfs_percent_base_bytes();
                                            max_bytes = Some(if pct == 0 {
                                                pool
                                            } else {
                                                let raw = pool
                                                    .checked_mul(pct)
                                                    .map(|v| v / 100)
                                                    .ok_or(FsError::Invalid)?;
                                                raw.div_ceil(4096).saturating_mul(4096)
                                            });
                                        } else {
                                            let (num_str, mult): (&str, usize) = match val
                                                .as_bytes()
                                                .last()
                                            {
                                                Some(b'k' | b'K') => (&val[..val.len() - 1], 1024),
                                                Some(b'm' | b'M') => {
                                                    (&val[..val.len() - 1], 1024 * 1024)
                                                }
                                                Some(b'g' | b'G') => {
                                                    (&val[..val.len() - 1], 1024 * 1024 * 1024)
                                                }
                                                _ => (val, 1),
                                            };
                                            if num_str.is_empty() || num_str.starts_with('+') {
                                                return Err(FsError::Invalid);
                                            }
                                            let raw = num_str
                                                .parse::<usize>()
                                                .map_err(|_| FsError::Invalid)?;
                                            max_bytes = Some(if raw == 0 {
                                                0
                                            } else {
                                                let bytes = raw
                                                    .checked_mul(mult)
                                                    .ok_or(FsError::Invalid)?;
                                                bytes
                                                    .checked_add(4095)
                                                    .map(|b| b & !4095)
                                                    .ok_or(FsError::Invalid)?
                                            });
                                        }
                                    } else if is_tmpfs && tok.starts_with("nr_inodes=") {
                                        let val = &tok["nr_inodes=".len()..];
                                        if val.is_empty() || val.starts_with('+') {
                                            return Err(FsError::Invalid);
                                        }
                                        let (num_str, mult): (&str, u64) =
                                            match val.as_bytes().last() {
                                                Some(b'k' | b'K') => (&val[..val.len() - 1], 1024),
                                                Some(b'm' | b'M') => {
                                                    (&val[..val.len() - 1], 1024 * 1024)
                                                }
                                                Some(b'g' | b'G') => {
                                                    (&val[..val.len() - 1], 1024 * 1024 * 1024)
                                                }
                                                _ => (val, 1),
                                            };
                                        if num_str.is_empty() || num_str.starts_with('+') {
                                            return Err(FsError::Invalid);
                                        }
                                        let raw =
                                            num_str.parse::<u64>().map_err(|_| FsError::Invalid)?;
                                        max_inodes =
                                            Some(raw.checked_mul(mult).ok_or(FsError::Invalid)?);
                                    } else if tok == "ro" {
                                        ms_flags |= path::MOUNT_FLAG_RDONLY;
                                    } else if tok == "nosuid" {
                                        ms_flags |= path::MOUNT_FLAG_NOSUID;
                                    } else if tok == "nodev" {
                                        ms_flags |= path::MOUNT_FLAG_NODEV;
                                    } else if tok == "noexec" {
                                        ms_flags |= path::MOUNT_FLAG_NOEXEC;
                                    } else if tok == "nosymfollow" {
                                        ms_flags |= path::MOUNT_FLAG_NOSYMFOLLOW;
                                    }
                                }
                                let root_uid = root_uid.ok_or(FsError::Overflow)?;
                                let root_gid = root_gid.ok_or(FsError::Overflow)?;
                                if is_tmpfs {
                                    RamFs::try_new_tmpfs_with_options(
                                        root_mode, root_uid, root_gid, max_bytes, max_inodes,
                                    )?
                                } else {
                                    RamFs::try_new_with_root_attrs(root_mode, root_uid, root_gid)?
                                }
                            }
                            "sysfs" => crate::sysfs::SysFs::try_new()?,
                            "cgroup2" => CgroupFs::new(),
                            "devtmpfs" | "devfs" => DevFs::new(),
                            _ => return Err(FsError::NotSupported),
                        };
                        let built_fs_state =
                            path::FsWriteState::try_new((ms_flags & path::MOUNT_FLAG_RDONLY) != 0)?;
                        let built_source = if source_str.as_str().is_empty() {
                            None
                        } else {
                            Some(path::MountSource::try_new(source_str.as_str())?)
                        };
                        let built_root = built_fs.root_inode();
                        let mut nodes: mm::AdmittedVec<PinnedMountNode> =
                            mm::AdmittedVec::new(HeapClass::Vfs);
                        nodes
                            .try_push(PinnedMountNode {
                                parent_idx: None,
                                covered_inode: None,
                                fs: Arc::clone(&built_fs),
                                root_inode: Arc::clone(&built_root),
                                fs_state: Arc::clone(&built_fs_state),
                                source: built_source.clone(),
                                flags: ms_flags,
                                propagation,
                                locked: false,
                                idmap: idmap.clone(),
                            })
                            .map_err(|_| FsError::NoMem)?;
                        let built_tree = Arc::try_new(PinnedMountTree {
                            nodes: Mutex::new(nodes),
                        })
                        .map_err(|_| FsError::NoMem)?;

                        // Step 2: re-lock `MountTreeState` to publish only if still `None`
                        // and not concurrently attaching/attached via `move_mount`.
                        let mut st = mt_state.lock();
                        if st.attaching {
                            return Err(FsError::Busy);
                        }
                        if st.attached && st.pinned_tree.is_none() {
                            return Err(FsError::Invalid);
                        }
                        if let Some(ref existing) = st.pinned_tree {
                            let tree = existing
                                .downcast_ref::<PinnedMountTree>()
                                .ok_or(FsError::NotDir)?;
                            let nodes = tree.nodes.lock();
                            let root_node = nodes.as_slice().first().ok_or(FsError::NotDir)?;
                            (
                                Arc::clone(&root_node.fs),
                                Arc::clone(&root_node.root_inode),
                                Arc::clone(&root_node.fs_state),
                                root_node.source.clone(),
                                root_node.flags,
                                root_node.propagation,
                                root_node.idmap.clone(),
                                st.attr_override,
                            )
                        } else {
                            let live_idmap = st.idmap.clone().or(idmap);
                            let live_prop = st.propagation.unwrap_or(propagation);
                            if let Some(root_node) =
                                built_tree.nodes.lock().as_mut_slice().first_mut()
                            {
                                root_node.idmap = live_idmap.clone();
                                root_node.propagation = live_prop;
                            }
                            st.pinned_tree =
                                Some(built_tree as Arc<dyn core::any::Any + Send + Sync>);
                            (
                                built_fs,
                                built_root,
                                built_fs_state,
                                built_source,
                                ms_flags,
                                live_prop,
                                live_idmap,
                                st.attr_override.or(attr_override),
                            )
                        }
                    }
                };

                // Apply `open_tree_attr(MOUNT_ATTR_*)` overrides so detached
                // `openat(mnt_fd, ...)` honors `MOUNT_ATTR_RDONLY`, `NOEXEC`,
                // `NOSUID`, `NODEV`, `NOSYMFOLLOW`, and `MOUNT_ATTR_IDMAP`.
                let effective_flags = match attr_override {
                    Some((clr, set)) => (base_flags & !clr) | set,
                    None => base_flags,
                };
                let effective_fs_state = if (effective_flags & path::MOUNT_FLAG_RDONLY) != 0
                    && !base_fs_state.is_readonly()
                {
                    path::FsWriteState::try_new(true)?
                } else {
                    base_fs_state
                };
                let retirement = Retirement::try_new(HeapClass::Vfs)?;
                let mount = path::Mount::try_new_with_root_fs_state_and_idmap(
                    fs,
                    root_inode_for_mount,
                    None,
                    effective_flags,
                    propagation,
                    effective_fs_state,
                    source,
                    idmap,
                    &retirement,
                )?;
                let root_inode = Arc::clone(&mount.root);
                let prepared = PreparedFileHandle::try_new()?.bind_mount_only_owned(mount);
                let fd_obj = prepared.finalize(
                    root_inode,
                    OpenFlags::from_bits(OpenFlags::O_RDONLY | OpenFlags::O_PATH),
                    false,
                );
                let handle = fd_obj
                    .as_any()
                    .downcast_ref::<FileHandle>()
                    .ok_or(FsError::NotDir)?
                    .clone();
                Ok(handle)
            }
        }
    }

    /// Resolve an optional base `FileHandle` for a `dirfd` + `path` pair.
    /// Returns `None` when `dirfd == AT_FDCWD` (-100) or when `path` is absolute
    /// (unless `force_base` is set for `RESOLVE_BENEATH` / `RESOLVE_IN_ROOT`).
    fn dirfd_base_handle(
        context: &OperationContext,
        dirfd: i32,
        path: &str,
        force_base: bool,
    ) -> Result<Option<FileHandle>, FsError> {
        const AT_FDCWD: i32 = -100;
        if dirfd == AT_FDCWD || (!force_base && path.starts_with('/')) {
            return Ok(None);
        }
        let handle = Self::fd_file_handle(context, dirfd)?;
        if !handle.inode().is_dir() {
            return Err(FsError::NotDir);
        }
        Ok(Some(handle))
    }

    /// Resolve a `(dirfd, path, empty_path)` target under a releasable `ViewLock`,
    /// also returning the final parent directory when Landlock FS enforcement is active.
    fn resolve_target_in_locks_with_parent(
        context: &OperationContext,
        locks: &mut path::ViewLock<'_>,
        dirfd: i32,
        base_handle: Option<&FileHandle>,
        path: &str,
        final_link: FinalLink,
        empty_path: bool,
    ) -> Result<(ResolvedPath, Option<ResolvedPath>), FsError> {
        const AT_FDCWD: i32 = -100;
        if path.is_empty() {
            if !empty_path {
                return Err(FsError::NotFound);
            }
            if dirfd == AT_FDCWD {
                return Ok((path::handle_path(&context.fs.cwd, locks.view())?, None));
            }
            let handle = base_handle.ok_or(FsError::BadFd)?;
            return Ok((handle.resolved_path(locks.view())?, None));
        }
        let base = match base_handle {
            Some(h) => Some(h.resolved_path(locks.view())?),
            None => None,
        };
        let (res, parent_dir) = path::resolve_at_with_parent_locks(
            context,
            locks,
            base.as_ref(),
            path,
            ResolveFlags::empty(),
            final_link,
            false,
        )?;
        Ok((res.found()?, parent_dir))
    }

    /// Resolve a `(dirfd, path, empty_path)` target under a releasable `ViewLock`.
    fn resolve_target_in_locks(
        context: &OperationContext,
        locks: &mut path::ViewLock<'_>,
        dirfd: i32,
        base_handle: Option<&FileHandle>,
        path: &str,
        final_link: FinalLink,
        empty_path: bool,
    ) -> Result<ResolvedPath, FsError> {
        const AT_FDCWD: i32 = -100;
        if path.is_empty() {
            if !empty_path {
                return Err(FsError::NotFound);
            }
            if dirfd == AT_FDCWD {
                return path::handle_path(&context.fs.cwd, locks.view());
            }
            let handle = base_handle.ok_or(FsError::BadFd)?;
            return handle.resolved_path(locks.view());
        }
        let base = match base_handle {
            Some(h) => Some(h.resolved_path(locks.view())?),
            None => None,
        };
        path::resolve_at_locks(
            context,
            locks,
            base.as_ref(),
            path,
            ResolveFlags::empty(),
            final_link,
            false,
        )?
        .found()
    }

    /// Resolve a `(dirfd, path, empty_path)` target under one `MountView`,
    /// also returning the final parent directory when Landlock FS enforcement is active.
    #[allow(dead_code)]
    fn resolve_target_in_view_with_parent(
        context: &OperationContext,
        view: &MountView,
        dirfd: i32,
        base_handle: Option<&FileHandle>,
        path: &str,
        final_link: FinalLink,
        empty_path: bool,
    ) -> Result<(ResolvedPath, Option<ResolvedPath>), FsError> {
        const AT_FDCWD: i32 = -100;
        if path.is_empty() {
            if !empty_path {
                return Err(FsError::NotFound);
            }
            if dirfd == AT_FDCWD {
                return Ok((path::handle_path(&context.fs.cwd, view)?, None));
            }
            let handle = base_handle.ok_or(FsError::BadFd)?;
            return Ok((handle.resolved_path(view)?, None));
        }
        let base = match base_handle {
            Some(h) => Some(h.resolved_path(view)?),
            None => None,
        };
        let (res, parent_dir) = path::resolve_at_with_parent(
            context,
            view,
            base.as_ref(),
            path,
            ResolveFlags::empty(),
            final_link,
            false,
        )?;
        Ok((res.found()?, parent_dir))
    }

    /// Resolve a `(dirfd, path, empty_path)` target under one `MountView`.
    fn resolve_target_in_view(
        context: &OperationContext,
        view: &MountView,
        dirfd: i32,
        base_handle: Option<&FileHandle>,
        path: &str,
        final_link: FinalLink,
        empty_path: bool,
    ) -> Result<ResolvedPath, FsError> {
        const AT_FDCWD: i32 = -100;
        if path.is_empty() {
            if !empty_path {
                return Err(FsError::NotFound);
            }
            if dirfd == AT_FDCWD {
                return path::handle_path(&context.fs.cwd, view);
            }
            let handle = base_handle.ok_or(FsError::BadFd)?;
            return handle.resolved_path(view);
        }
        let base = match base_handle {
            Some(h) => Some(h.resolved_path(view)?),
            None => None,
        };
        path::resolve_at(
            context,
            view,
            base.as_ref(),
            path,
            ResolveFlags::empty(),
            final_link,
            false,
        )?
        .found()
    }

    /// Extract the base handle when `empty_path` may target a non-directory fd.
    fn target_base_handle(
        context: &OperationContext,
        dirfd: i32,
        path: &str,
        empty_path: bool,
    ) -> Result<Option<FileHandle>, FsError> {
        const AT_FDCWD: i32 = -100;
        if path.is_empty() {
            if !empty_path {
                return Err(FsError::NotFound);
            }
            if dirfd == AT_FDCWD {
                return Ok(None);
            }
            return Ok(Some(Self::fd_file_handle(context, dirfd)?));
        }
        Self::dirfd_base_handle(context, dirfd, path, false)
    }

    pub fn stat_at(
        &self,
        dirfd: i32,
        name: &str,
        follow: bool,
        empty_path: bool,
    ) -> Result<(Stat, u64), FsError> {
        let context = OperationContext::current_for_path(name)?;
        if !(empty_path && name.is_empty()) {
            if let Some(fd_num) = Self::parse_dev_fd_number(name) {
                if let Some(pinned) =
                    kernel_core::process::lookup_current_appraised_script_fd(fd_num)
                        .map_err(|()| FsError::NoMem)?
                {
                    let stat = Self::pinned_appraised_script_stat(&pinned, &context)?;
                    if !lsm::is_permissive_noop() {
                        lsm::hook_file_permission(&context.subject, stat.ino, 0)
                            .map_err(|_| FsError::PermDenied)?;
                    }
                    return Ok((stat, 0));
                }
            }
        }
        let base_handle = Self::target_base_handle(&context, dirfd, name, empty_path)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let resolved = self.observe_locks(&context, |locks| {
            Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                name,
                final_link,
                empty_path,
            )
        })?;
        resolved.mount.clear_expire_mark();
        let stat = resolved.mount.map_stat_from_fs(resolved.inode.stat()?);
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 0)
                .map_err(|_| FsError::PermDenied)?;
        }
        Ok((stat, resolved.mount.id))
    }

    /// Resolve `(dirfd, path_opt, at_flags)` to `(ResolvedPath, Stat, OperationContext)`
    /// for `xattr` and `inotify`/`fanotify` watch registration.
    fn resolve_xattr_or_watch_target(
        &self,
        dirfd: i32,
        path: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<(ResolvedPath, Stat, OperationContext), FsError> {
        let name = path.unwrap_or("");
        let context = OperationContext::current_for_path(name)?;
        self.resolve_xattr_or_watch_target_with_context(context, dirfd, path, follow, empty_path)
    }

    fn resolve_xattr_or_watch_target_with_context(
        &self,
        context: OperationContext,
        dirfd: i32,
        path: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<(ResolvedPath, Stat, OperationContext), FsError> {
        let name = path.unwrap_or("");
        let base_handle = Self::target_base_handle(&context, dirfd, name, empty_path)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let resolved = self.observe_locks(&context, |locks| {
            Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                name,
                final_link,
                empty_path,
            )
        })?;
        resolved.mount.clear_expire_mark();
        let stat = resolved.inode.stat()?;
        Ok((resolved, stat, context))
    }

    /// Resolve a watch target for `inotify_add_watch(2)` / `fanotify_mark(2)`.
    /// Enforces DAC read permission and LSM read mediation (`MAY_READ = 4`) on the
    /// resolved target inode, returning `(fs_id, mount_id, ino, is_dir)`.
    pub fn resolve_watch_target(
        &self,
        dirfd: i32,
        path: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<(u64, u64, u64, bool), FsError> {
        let (resolved, stat, context) =
            self.resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)?;
        if !context.permits_on_mount(&resolved.mount, &stat, true, false, false) {
            return Err(FsError::PermDenied);
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 4)
                .map_err(|_| FsError::PermDenied)?;
        }
        Ok((
            resolved.inode.fs_id(),
            resolved.mount.id,
            stat.ino,
            stat.mode.is_dir(),
        ))
    }

    /// Materialize a read-only `FMODE_NONOTIFY` `FileDescriptor` for
    /// an FD-reporting `fanotify(7)` event.
    pub fn open_fanotify_event_fd(
        &self,
        obj: &Arc<dyn core::any::Any + Send + Sync>,
        event_f_flags: u32,
    ) -> Result<FileDescriptor, kernel_core::syscall::SyscallError> {
        let target = obj
            .downcast_ref::<crate::traits::FanotifyObjectRef>()
            .ok_or(kernel_core::syscall::SyscallError::EINVAL)?;
        let allowed_extra = OpenFlags::O_NONBLOCK | 0o100000; // O_LARGEFILE
        let open_flags = OpenFlags::new(
            OpenFlags::O_RDONLY | (event_f_flags & allowed_extra) | OpenFlags::FMODE_NONOTIFY,
        );
        let prepared = PreparedFileHandle::try_new()
            .map_err(crate::manager::fs_error_to_syscall)?
            .bind_mount_only_owned(Arc::clone(&target.mount));
        Arc::clone(&target.inode)
            .open(open_flags, prepared)
            .map_err(crate::manager::fs_error_to_syscall)
    }

    /// Export an opaque `(fs_id, ino, mnt_id)` file handle for `name_to_handle_at(303)`
    /// and cache its `(inode, mount, parent)` in the bounded VFS handle table.
    pub fn export_file_handle(
        &self,
        dirfd: i32,
        path: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<(u64, u64, i32), kernel_core::syscall::SyscallError> {
        let name = path.unwrap_or("");
        let context = OperationContext::current_for_path(name)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let base_handle = Self::target_base_handle(&context, dirfd, name, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let (resolved, parent_dir) = if empty_path && name.is_empty() {
            let resolved = self
                .observe_locks(&context, |locks| {
                    Self::resolve_target_in_locks(
                        &context,
                        locks,
                        dirfd,
                        base_handle.as_ref(),
                        name,
                        final_link,
                        true,
                    )
                })
                .map_err(crate::manager::fs_error_to_syscall)?;
            let parent = base_handle
                .as_ref()
                .and_then(|h| h.offset.parent_dir().cloned());
            (resolved, parent)
        } else {
            self.observe_locks(&context, |locks| {
                let base = match base_handle.as_ref() {
                    Some(h) => Some(h.resolved_path(locks.view())?),
                    None => None,
                };
                let capture_parent = lsm::ima_mode() != lsm::ImaMode::Disabled
                    || context
                        .landlock_domain
                        .as_deref()
                        .is_some_and(|d| d.has_fs_restrictions());
                let (resolution, parent) = path::resolve_at_with_parent_opt_locks(
                    &context,
                    locks,
                    base.as_ref(),
                    name,
                    ResolveFlags::empty(),
                    final_link,
                    false,
                    capture_parent,
                )?;
                match resolution {
                    Resolution::Found(r) => Ok((r, parent.map(|p| p.inode))),
                    Resolution::Missing { .. } => Err(FsError::NotFound),
                }
            })
            .map_err(crate::manager::fs_error_to_syscall)?
        };
        resolved.mount.clear_expire_mark();
        let stat = resolved
            .inode
            .stat()
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 4)
                .map_err(|_| kernel_core::syscall::SyscallError::EACCES)?;
        }
        let fs_id = resolved.inode.fs_id();
        let ino = stat.ino;
        let mnt_id = resolved.mount.id as i32;
        let export_inode = crate::devfs::unwrap_block_dev_inode(&resolved.inode)
            .unwrap_or_else(|| Arc::clone(&resolved.inode));
        crate::manager::register_exported_file_handle(
            fs_id,
            ino,
            export_inode,
            Arc::clone(&resolved.mount),
            parent_dir,
        )?;
        Ok((fs_id, ino, mnt_id))
    }

    /// Reopen a previously exported `(fs_id, ino)` handle for `open_by_handle_at(304)`.
    pub fn open_exported_file_handle(
        &self,
        mount_fd: i32,
        fs_id: u64,
        ino: u64,
        raw_flags: u32,
        authorization: Option<&kernel_core::process::CredentialAuthorization>,
    ) -> Result<FileDescriptor, kernel_core::syscall::SyscallError> {
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;

        let context = OperationContext::current_using(authorization)
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !context.has_root_cap(CAP_DAC_READ_SEARCH) {
            return Err(kernel_core::syscall::SyscallError::EPERM);
        }

        // If caller supplied a real mount_fd (not AT_FDCWD), verify it belongs to `fs_id`
        // and retain its pinned mount so mount policy (MS_RDONLY, MS_NODEV, detachment,
        // writer reservation) is enforced on the mount the caller actually selected.
        let mount_override: Option<Arc<crate::path::Mount>> = if mount_fd >= 0 {
            let pid =
                kernel_core::current_pid().ok_or(kernel_core::syscall::SyscallError::ESRCH)?;
            let (mount_fs_id, pinned_mount) =
                kernel_core::process::with_process_ref(pid, |process| {
                    let proc = process.lock();
                    let desc = proc.get_fd(mount_fd)?;
                    desc.as_any()
                        .downcast_ref::<FileHandle>()
                        .map(|fh| (fh.inode().fs_id(), fh.pinned_mount().cloned()))
                })
                .ok_or(kernel_core::syscall::SyscallError::ESRCH)?
                .ok_or(kernel_core::syscall::SyscallError::EBADF)?;
            if mount_fs_id != fs_id {
                return Err(kernel_core::syscall::SyscallError::ESTALE);
            }
            let pinned = pinned_mount.ok_or(kernel_core::syscall::SyscallError::ESTALE)?;
            if pinned.is_detached() {
                return Err(kernel_core::syscall::SyscallError::ESTALE);
            }
            Some(pinned)
        } else {
            None
        };

        let Some((inode, cached_mount, parent_dir)) =
            crate::manager::lookup_exported_file_handle(fs_id, ino)
        else {
            return Err(kernel_core::syscall::SyscallError::ESTALE);
        };
        if mount_override.is_none() {
            if cached_mount.is_detached() {
                crate::manager::evict_exported_file_handle_if_matches(
                    fs_id,
                    ino,
                    &inode,
                    &cached_mount,
                );
                return Err(kernel_core::syscall::SyscallError::ESTALE);
            }
            // N-14: When `mount_fd == AT_FDCWD`, verify the cached mount actually
            // belongs to the caller's mount namespace rather than another private ns.
            let table = self
                .ensure_namespace_table(context.mount_namespace())
                .map_err(crate::manager::fs_error_to_syscall)?;
            let in_caller_ns = {
                let view = table.view.read();
                view.mounts
                    .get(&cached_mount.id)
                    .is_some_and(|m| Arc::ptr_eq(m, &cached_mount))
            };
            if !in_caller_ns {
                return Err(kernel_core::syscall::SyscallError::ESTALE);
            }
        }
        let mount = mount_override.unwrap_or_else(|| Arc::clone(&cached_mount));
        let stat = inode.stat().map_err(crate::manager::fs_error_to_syscall)?;
        if stat.nlink == 0 {
            crate::manager::evict_exported_file_handle_if_matches(
                fs_id,
                ino,
                &inode,
                &cached_mount,
            );
            return Err(kernel_core::syscall::SyscallError::ESTALE);
        }

        let open_flags = OpenFlags::new(raw_flags);
        let is_path = open_flags.is_path();
        if (raw_flags & OpenFlags::O_DIRECTORY) != 0 && !stat.mode.is_dir() {
            return Err(kernel_core::syscall::SyscallError::ENOTDIR);
        }
        if !is_path && stat.mode.is_symlink() {
            return Err(kernel_core::syscall::SyscallError::ELOOP);
        }
        let want_write = !is_path && (open_flags.is_writable() || open_flags.is_truncate());
        let want_read = !is_path && open_flags.is_readable();
        let is_special = matches!(
            stat.mode.file_type,
            FileType::CharDevice | FileType::BlockDevice | FileType::Fifo | FileType::Socket
        );
        let needs_writer_guard = want_write && !is_special;
        if want_write {
            if stat.mode.is_dir() {
                return Err(kernel_core::syscall::SyscallError::EISDIR);
            }
            if needs_writer_guard && mount.is_readonly() {
                return Err(kernel_core::syscall::SyscallError::EROFS);
            }
            // `CAP_DAC_READ_SEARCH` only authorizes bypassing read/search checks —
            // opening for write or truncate MUST pass strict DAC write permission
            // or hold `CAP_DAC_OVERRIDE` in the root user namespace.
            if !context.has_cap_wrt_inode(&mount, stat.uid, stat.gid, CAP_DAC_OVERRIDE)
                && !context.permits_strict_on_mount(&mount, &stat, false, true, false)
            {
                return Err(kernel_core::syscall::SyscallError::EACCES);
            }
        }
        if !is_path
            && matches!(
                stat.mode.file_type,
                FileType::CharDevice | FileType::BlockDevice
            )
            && mount.is_nodev()
        {
            return Err(kernel_core::syscall::SyscallError::EACCES);
        }

        if !lsm::is_permissive_noop() {
            let perm_mask = (if want_read { 4 } else { 0 }) | (if want_write { 2 } else { 0 });
            lsm::hook_file_open(
                &context.subject,
                stat.ino,
                LsmOpenFlags(open_flags.0),
                &LsmFileCtx::new(stat.ino, stat.mode.to_raw(), 0),
            )
            .map_err(|_| kernel_core::syscall::SyscallError::EACCES)?;
            if perm_mask != 0 {
                lsm::hook_file_permission(&context.subject, stat.ino, perm_mask)
                    .map_err(|_| kernel_core::syscall::SyscallError::EACCES)?;
            }
        }

        let mut landlock_allow_truncate = true;
        if let Some(ref domain) = context.landlock_domain {
            if domain.has_fs_restrictions() {
                let open_access = Self::landlock_open_access(open_flags, stat.mode.is_dir());
                if open_access != 0
                    && !self.landlock_allows_target_access(
                        &context,
                        &mount,
                        &inode,
                        parent_dir.as_ref(),
                        open_access,
                    )
                {
                    return Err(kernel_core::syscall::SyscallError::EACCES);
                }
                landlock_allow_truncate = self.landlock_allows_target_access(
                    &context,
                    &mount,
                    &inode,
                    parent_dir.as_ref(),
                    kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
                );
            }
        }
        let writer_guard = if needs_writer_guard {
            Some(
                crate::path::MountWriterGuard::try_acquire(&mount)
                    .map_err(crate::manager::fs_error_to_syscall)?,
            )
        } else {
            None
        };
        let verified_parent =
            parent_dir.filter(|p| path::parent_still_contains_child(&mount, p, &inode));
        let prepared = PreparedFileHandle::try_new()
            .map_err(crate::manager::fs_error_to_syscall)?
            .with_writer_guard(writer_guard)
            .with_landlock_allow_truncate(landlock_allow_truncate)
            .try_with_parent_dir(verified_parent)
            .map_err(crate::manager::fs_error_to_syscall)?;
        // Defer `O_TRUNC` to `finish_syscall_open_by_handle` (inside `publish_prepared_open`,
        // after FD reservation succeeds) so EMFILE, active-swap, write-denial, Landlock, and
        // `hook_file_truncate` are all enforced before mutating the inode.
        let need_open_context = !is_path && open_flags.is_truncate() && open_flags.is_writable();
        let prepared = if need_open_context {
            prepared
                .try_bind_mount_owned(mount, context)
                .map_err(crate::manager::fs_error_to_syscall)?
        } else {
            prepared.bind_mount_only_owned(mount)
        };
        inode
            .open(open_flags, prepared)
            .map_err(crate::manager::fs_error_to_syscall)
    }

    /// Fast xattr target metadata resolved without `OperationContext` or heap
    /// allocations when LSM is permissive no-op and the caller runs in the root
    /// user namespace with empty supplementary groups.
    fn try_resolve_xattr_target_fast(
        &self,
        dirfd: i32,
        path: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<Option<(u64, u64, u32, u32, u32, bool, bool, u32, u32, bool)>, FsError> {
        if !lsm::is_permissive_noop() {
            return Ok(None);
        }
        let Some(slot) = kernel_core::process::try_current_fast_leaf_slot() else {
            return Ok(None);
        };
        if !slot.is_root_user_ns()
            || !slot.groups_empty()
            || !slot.fsuid_eq_euid()
            || !slot.fsgid_eq_egid()
        {
            return Ok(None);
        }
        let euid_egid = slot.euid_egid();
        let euid = euid_egid as u32;
        let egid = (euid_egid >> 32) as u32;
        let (cap_eff, _, _) = slot.caps();
        let has_dac_override = (cap_eff & (1u64 << 1)) != 0; // CAP_DAC_OVERRIDE
        let has_dac_read_search = (cap_eff & (1u64 << 2)) != 0; // CAP_DAC_READ_SEARCH
                                                                // N-5: Fall back to OperationContext slow path whenever DAC capabilities
                                                                // diverge from standard root/non-root defaults.
        if (euid == 0 && !(has_dac_override && has_dac_read_search))
            || (euid != 0 && (has_dac_override || has_dac_read_search))
        {
            return Ok(None);
        }
        let is_root_admin = (cap_eff & (1u64 << 21)) != 0; // CAP_SYS_ADMIN
        let files_ptr = slot.files_table_ptr();
        let root_abs_fast = slot.root_abs_fast();
        let event_seq = slot.event_seq;
        if !slot.verify_seqlock() {
            return Ok(None);
        }

        // Fast path A: FD-based (`fgetxattr`/`fsetxattr`/`flistxattr`/`fremovexattr`).
        if path.is_none() && empty_path && files_ptr != 0 {
            let found = unsafe {
                kernel_core::process::try_xattr_fd_target_from_files_ptr(files_ptr, dirfd)
            };
            return match found {
                Some(Ok((fs_id, ino, mode_bits, uid, gid, is_ro, supports))) => Ok(Some((
                    fs_id,
                    ino,
                    mode_bits,
                    uid,
                    gid,
                    is_ro,
                    supports,
                    euid,
                    egid,
                    is_root_admin,
                ))),
                Some(Err(_)) => Err(FsError::BadFd),
                None => Ok(None),
            };
        }

        // Fast path B: Absolute path in root mount namespace (`AT_FDCWD`).
        const AT_FDCWD_I32: i32 = -100;
        if dirfd == AT_FDCWD_I32 && root_abs_fast {
            if let Some(name) = path {
                if name.starts_with('/') {
                    let Some(table) = self.root_mount_table.get() else {
                        return Ok(None);
                    };
                    let final_link = if follow {
                        FinalLink::Follow
                    } else {
                        FinalLink::Return
                    };
                    let _topology = topology::read();
                    let view = table.view.read();
                    if kernel_core::process::syscall_slow_event_seq() != event_seq {
                        return Ok(None);
                    }
                    let Some(resolved) =
                        Self::resolve_abs_root_cached(&view, name, final_link, euid, egid)?
                    else {
                        return Ok(None);
                    };
                    if resolved.mount.is_idmapped() {
                        return Ok(None);
                    }
                    resolved.mount.clear_expire_mark();
                    let stat = resolved.inode.stat()?;
                    return Ok(Some((
                        resolved.inode.fs_id(),
                        stat.ino,
                        stat.mode.to_raw(),
                        stat.uid,
                        stat.gid,
                        resolved.mount.is_readonly(),
                        resolved.mount.fs.supports_in_memory_xattr(),
                        euid,
                        egid,
                        is_root_admin,
                    )));
                }
            }
        }
        Ok(None)
    }

    #[inline]
    fn fast_xattr_dac_allows(
        euid: u32,
        egid: u32,
        mode_bits: u32,
        uid: u32,
        gid: u32,
        need_read: bool,
        need_write: bool,
        allow_dac_override: bool,
    ) -> bool {
        if allow_dac_override {
            return true;
        }
        let shift = if euid == uid {
            6
        } else if egid == gid {
            3
        } else {
            0
        };
        let perms = (mode_bits >> shift) & 0o7;
        (!need_read || (perms & 0o4) != 0) && (!need_write || (perms & 0o2) != 0)
    }

    /// Set an extended attribute via `setxattr` / `lsetxattr` / `fsetxattr` / `setxattrat`.
    pub fn xattr_set_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        name: &str,
        value: &[u8],
        flags: u32,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use crate::xattr::{classify_xattr_name, store_setxattr, XattrNamespace};
        use kernel_core::syscall::SyscallError;

        let ns = classify_xattr_name(name)?;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;

        if !kernel_core::fs_notify::has_active_watches() {
            if let Some((
                fs_id,
                ino,
                mode_bits,
                uid,
                gid,
                is_readonly,
                supports_xattr,
                euid,
                egid,
                is_root_admin,
            )) = self
                .try_resolve_xattr_target_fast(dirfd, path, follow, empty_path)
                .map_err(crate::manager::fs_error_to_syscall)?
            {
                if !supports_xattr {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                if is_readonly {
                    return Err(SyscallError::EROFS);
                }
                match ns {
                    XattrNamespace::Trusted | XattrNamespace::Security | XattrNamespace::System => {
                        if !is_root_admin {
                            return Err(SyscallError::EPERM);
                        }
                    }
                    XattrNamespace::User => {
                        let ftype = mode_bits & 0o170000;
                        if ftype != 0o100000 && ftype != 0o040000 {
                            return Err(SyscallError::EPERM);
                        }
                        if !Self::fast_xattr_dac_allows(
                            euid,
                            egid,
                            mode_bits,
                            uid,
                            gid,
                            false,
                            true,
                            euid == 0,
                        ) {
                            return Err(SyscallError::EACCES);
                        }
                    }
                }
                return store_setxattr(fs_id, ino, name, value, flags);
            }
        }

        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        Self::finish_xattr_set(resolved, stat, context, ns, name, value, flags)
    }

    pub fn xattr_set_at_for_process(
        &self,
        process: &kernel_core::process::ProcessArc,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        name: &str,
        value: &[u8],
        flags: u32,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use crate::xattr::classify_xattr_name;

        let ns = classify_xattr_name(name)?;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;
        let pid = process.lock().pid;
        let context = OperationContext::from_process(pid, Arc::clone(process), None)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target_with_context(context, dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        Self::finish_xattr_set(resolved, stat, context, ns, name, value, flags)
    }

    fn finish_xattr_set(
        resolved: ResolvedPath,
        stat: Stat,
        context: OperationContext,
        ns: crate::xattr::XattrNamespace,
        name: &str,
        value: &[u8],
        flags: u32,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use crate::xattr::{store_setxattr, XattrNamespace};
        use kernel_core::syscall::SyscallError;

        if !resolved.mount.fs.supports_in_memory_xattr() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if resolved.mount.is_readonly() {
            return Err(SyscallError::EROFS);
        }
        let is_root_admin = context.user_namespace().is_root() && context.has_cap_sys_admin;
        match ns {
            XattrNamespace::Trusted | XattrNamespace::Security | XattrNamespace::System => {
                if !is_root_admin {
                    return Err(SyscallError::EPERM);
                }
            }
            XattrNamespace::User => {
                if !(stat.mode.is_file() || stat.mode.is_dir()) {
                    return Err(SyscallError::EPERM);
                }
                if !context.permits_on_mount(&resolved.mount, &stat, false, true, false) {
                    return Err(SyscallError::EACCES);
                }
            }
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 2)
                .map_err(|_| SyscallError::EACCES)?;
        }
        store_setxattr(resolved.inode.fs_id(), stat.ino, name, value, flags)?;
        if kernel_core::fs_notify::has_active_watches() {
            let obj = crate::traits::make_fanotify_object(&resolved.mount, &resolved.inode);
            kernel_core::fs_notify::emit_vfs_event_with_object(
                resolved.inode.fs_id(),
                resolved.mount.id,
                stat.ino,
                None,
                kernel_core::fs_notify::IN_ATTRIB,
                0,
                None,
                obj,
            );
        }
        Ok(())
    }

    /// Read an extended attribute via `getxattr` / `lgetxattr` / `fgetxattr` / `getxattrat`.
    pub fn xattr_get_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        name: &str,
        dst: Option<&mut [u8]>,
    ) -> Result<usize, kernel_core::syscall::SyscallError> {
        use crate::xattr::{classify_xattr_name, store_getxattr, XattrNamespace};
        use kernel_core::syscall::SyscallError;

        let ns = classify_xattr_name(name)?;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;

        if let Some((
            fs_id,
            ino,
            mode_bits,
            uid,
            gid,
            _is_readonly,
            supports_xattr,
            euid,
            egid,
            is_root_admin,
        )) = self
            .try_resolve_xattr_target_fast(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?
        {
            if !supports_xattr {
                return Err(SyscallError::EOPNOTSUPP);
            }
            match ns {
                XattrNamespace::Trusted => {
                    if !is_root_admin {
                        return Err(SyscallError::ENODATA);
                    }
                }
                XattrNamespace::User => {
                    let ftype = mode_bits & 0o170000;
                    if ftype != 0o100000 && ftype != 0o040000 {
                        return Err(SyscallError::ENODATA);
                    }
                    if !Self::fast_xattr_dac_allows(
                        euid,
                        egid,
                        mode_bits,
                        uid,
                        gid,
                        true,
                        false,
                        euid == 0,
                    ) {
                        return Err(SyscallError::EACCES);
                    }
                }
                XattrNamespace::Security | XattrNamespace::System => {}
            }
            return store_getxattr(fs_id, ino, name, dst);
        }

        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        Self::finish_xattr_get(resolved, stat, context, ns, name, dst)
    }

    pub fn xattr_get_at_for_process(
        &self,
        process: &kernel_core::process::ProcessArc,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        name: &str,
        dst: Option<&mut [u8]>,
    ) -> Result<usize, kernel_core::syscall::SyscallError> {
        use crate::xattr::classify_xattr_name;

        let ns = classify_xattr_name(name)?;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;
        let pid = process.lock().pid;
        let context = OperationContext::from_process(pid, Arc::clone(process), None)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target_with_context(context, dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        Self::finish_xattr_get(resolved, stat, context, ns, name, dst)
    }

    fn finish_xattr_get(
        resolved: ResolvedPath,
        stat: Stat,
        context: OperationContext,
        ns: crate::xattr::XattrNamespace,
        name: &str,
        dst: Option<&mut [u8]>,
    ) -> Result<usize, kernel_core::syscall::SyscallError> {
        use crate::xattr::{store_getxattr, XattrNamespace};
        use kernel_core::syscall::SyscallError;

        if !resolved.mount.fs.supports_in_memory_xattr() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        let is_root_admin = context.user_namespace().is_root() && context.has_cap_sys_admin;
        match ns {
            XattrNamespace::Trusted => {
                if !is_root_admin {
                    return Err(SyscallError::ENODATA);
                }
            }
            XattrNamespace::User => {
                if !(stat.mode.is_file() || stat.mode.is_dir()) {
                    return Err(SyscallError::ENODATA);
                }
                if !context.permits_on_mount(&resolved.mount, &stat, true, false, false) {
                    return Err(SyscallError::EACCES);
                }
            }
            XattrNamespace::Security | XattrNamespace::System => {}
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 4)
                .map_err(|_| SyscallError::EACCES)?;
        }
        store_getxattr(resolved.inode.fs_id(), stat.ino, name, dst)
    }

    /// List extended attributes via `listxattr` / `llistxattr` / `flistxattr` / `listxattrat`.
    pub fn xattr_list_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        dst: Option<&mut [u8]>,
    ) -> Result<usize, kernel_core::syscall::SyscallError> {
        use crate::xattr::store_listxattr;
        use kernel_core::syscall::SyscallError;

        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;

        if let Some((
            fs_id,
            ino,
            _mode_bits,
            _uid,
            _gid,
            _is_readonly,
            supports_xattr,
            _euid,
            _egid,
            is_root_admin,
        )) = self
            .try_resolve_xattr_target_fast(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?
        {
            if !supports_xattr {
                return Err(SyscallError::EOPNOTSUPP);
            }
            return store_listxattr(fs_id, ino, is_root_admin, dst);
        }

        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !resolved.mount.fs.supports_in_memory_xattr() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 4)
                .map_err(|_| SyscallError::EACCES)?;
        }
        let include_trusted = context.user_namespace().is_root() && context.has_cap_sys_admin;
        store_listxattr(resolved.inode.fs_id(), stat.ino, include_trusted, dst)
    }

    /// Remove an extended attribute via `removexattr` / `lremovexattr` / `fremovexattr` / `removexattrat`.
    pub fn xattr_remove_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: i32,
        name: &str,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use crate::xattr::{classify_xattr_name, store_removexattr, XattrNamespace};
        use kernel_core::syscall::SyscallError;

        let ns = classify_xattr_name(name)?;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;

        if !kernel_core::fs_notify::has_active_watches() {
            if let Some((
                fs_id,
                ino,
                mode_bits,
                uid,
                gid,
                is_readonly,
                supports_xattr,
                euid,
                egid,
                is_root_admin,
            )) = self
                .try_resolve_xattr_target_fast(dirfd, path, follow, empty_path)
                .map_err(crate::manager::fs_error_to_syscall)?
            {
                if !supports_xattr {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                if is_readonly {
                    return Err(SyscallError::EROFS);
                }
                match ns {
                    XattrNamespace::Trusted | XattrNamespace::Security | XattrNamespace::System => {
                        if !is_root_admin {
                            return Err(SyscallError::EPERM);
                        }
                    }
                    XattrNamespace::User => {
                        let ftype = mode_bits & 0o170000;
                        if ftype != 0o100000 && ftype != 0o040000 {
                            return Err(SyscallError::EPERM);
                        }
                        if !Self::fast_xattr_dac_allows(
                            euid,
                            egid,
                            mode_bits,
                            uid,
                            gid,
                            false,
                            true,
                            euid == 0,
                        ) {
                            return Err(SyscallError::EACCES);
                        }
                    }
                }
                return store_removexattr(fs_id, ino, name);
            }
        }

        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !resolved.mount.fs.supports_in_memory_xattr() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if resolved.mount.is_readonly() {
            return Err(SyscallError::EROFS);
        }
        let is_root_admin = context.user_namespace().is_root() && context.has_cap_sys_admin;
        match ns {
            XattrNamespace::Trusted | XattrNamespace::Security | XattrNamespace::System => {
                if !is_root_admin {
                    return Err(SyscallError::EPERM);
                }
            }
            XattrNamespace::User => {
                if !(stat.mode.is_file() || stat.mode.is_dir()) {
                    return Err(SyscallError::EPERM);
                }
                if !context.permits_on_mount(&resolved.mount, &stat, false, true, false) {
                    return Err(SyscallError::EACCES);
                }
            }
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 2)
                .map_err(|_| SyscallError::EACCES)?;
        }
        store_removexattr(resolved.inode.fs_id(), stat.ino, name)?;
        if kernel_core::fs_notify::has_active_watches() {
            let obj = crate::traits::make_fanotify_object(&resolved.mount, &resolved.inode);
            kernel_core::fs_notify::emit_vfs_event_with_object(
                resolved.inode.fs_id(),
                resolved.mount.id,
                stat.ino,
                None,
                kernel_core::fs_notify::IN_ATTRIB,
                0,
                None,
                obj,
            );
        }
        Ok(())
    }

    /// Resolve a pathname `AF_UNIX` target inode, verify `S_IFSOCK`, and
    /// enforce full Linux DAC write permission (host-mapped UID/GID +
    /// supplementary groups) plus LSM file permission on that exact inode.
    ///
    /// Returns `Ok(None)` if the resolved inode exists but is not a socket
    /// (`S_IFSOCK`), so the syscall layer maps it to `ECONNREFUSED`.
    pub fn resolve_socket_at(&self, dirfd: i32, name: &str) -> Result<Option<Stat>, FsError> {
        let context = OperationContext::current()?;
        let base_handle = Self::target_base_handle(&context, dirfd, name, false)?;
        let resolved = self.observe_locks(&context, |locks| {
            Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                name,
                FinalLink::Follow,
                false,
            )
        })?;
        resolved.mount.clear_expire_mark();
        let stat = resolved.inode.stat()?;
        if !stat.mode.is_socket() {
            return Ok(None);
        }
        if !context.permits_on_mount(&resolved.mount, &stat, false, true, false) {
            return Err(FsError::PermDenied);
        }
        // W_OK = 2
        lsm::hook_file_permission(&context.subject, stat.ino, 2)
            .map_err(|_| FsError::PermDenied)?;
        Ok(Some(stat))
    }

    /// Rollback helper for `AF_UNIX` `bind(2)` — unlink `input` ONLY if
    /// the directory entry still matches the device and inode. If another task has
    /// already removed or replaced the path with a different inode, leave it
    /// untouched and return `Ok(())`.
    pub fn unlink_if_ino_at(
        &self,
        dirfd: i32,
        input: &str,
        expected: kernel_core::unix_socket::FsSocketKey,
    ) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        self.unlink_if_ino_at_with_context(context, dirfd, input, expected)
    }

    pub fn unlink_if_ino_at_for_process(
        &self,
        process: &kernel_core::process::ProcessArc,
        dirfd: i32,
        input: &str,
        expected: kernel_core::unix_socket::FsSocketKey,
    ) -> Result<(), FsError> {
        let pid = process.lock().pid;
        let context = OperationContext::from_process(pid, Arc::clone(process), None)?;
        self.unlink_if_ino_at_with_context(context, dirfd, input, expected)
    }

    fn unlink_if_ino_at_with_context(
        &self,
        context: OperationContext,
        dirfd: i32,
        input: &str,
        expected: kernel_core::unix_socket::FsSocketKey,
    ) -> Result<(), FsError> {
        let base_handle = Self::dirfd_base_handle(&context, dirfd, input, false)?;
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let base = match base_handle.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (parent, name, trailing) =
                path::resolve_parent_at_locks(&context, locks, base.as_ref(), input)?;
            let blocking = parent.mount.fs.is_userspace_blocking();
            let victim = locks
                .with_released_if(blocking, || parent.mount.fs.lookup(&parent.inode, &name))?;
            let stat = locks.with_released_if(blocking, || parent.inode.stat())?;
            let child = locks.with_released_if(blocking, || victim.stat())?;
            if trailing && !child.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &parent.mount, &stat, &child)?;
            Self::landlock_check_path(
                &context,
                locks.view(),
                &parent,
                None,
                Self::landlock_remove_bit(child.mode.is_dir()),
            )?;
            Ok((parent, name, victim, locks.touched_blocking()))
        };
        let (parent, name, victim, touched_blocking) =
            match self.observe_locks(&context, plan_locks) {
                Ok(tuple) => tuple,
                Err(FsError::NotFound) => return Ok(()),
                Err(e) => return Err(e),
            };
        if victim.fs_id() != expected.dev || victim.ino() != expected.ino {
            return Ok(());
        }
        lsm::hook_file_unlink(&context.subject, parent.inode.ino(), hash_path(&name))
            .map_err(|_| FsError::PermDenied)?;
        if parent.mount.fs.is_userspace_blocking() {
            if self.covered_in_any_namespace(&victim) {
                return Err(FsError::Busy);
            }
            parent.mount.clear_expire_mark();
            if parent.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            drop(victim);
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.context(&context);
            parent
                .mount
                .fs
                .unlink(&parent.inode, &name, expected.ino, Some(false), &mutation)?;
            topology::notify_unlocked_mutation();
            return Ok(());
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let topology = topology::write_targeted();
        let mutation = topology.context(&context);
        let view = table.view.read();
        context.revalidate()?;
        let (current, current_name, current_victim) = if touched_blocking {
            let current = view.canonical_same_mount(&parent)?;
            let current_victim = match current.mount.fs.lookup(&current.inode, &name) {
                Ok(v) => v,
                Err(FsError::NotFound) => return Ok(()),
                Err(e) => return Err(e),
            };
            (current, name.clone(), current_victim)
        } else {
            let mut borrowed = path::ViewLock::Borrowed(&view);
            match plan_locks(&mut borrowed) {
                Ok((c, cn, cv, _)) => (c, cn, cv),
                Err(FsError::NotFound) => return Ok(()),
                Err(e) => return Err(e),
            }
        };
        if !current.same(&parent)
            || current_name != name
            || current_victim.fs_id() != expected.dev
            || current_victim.ino() != expected.ino
        {
            return Ok(());
        }
        if self.covered_in_any_namespace(&current_victim) {
            return Err(FsError::Busy);
        }
        current.mount.clear_expire_mark();
        if current.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        crate::cache::invalidate_for_unlink(
            &current.mount.fs,
            current.inode.ino(),
            &name,
            expected.ino,
            false,
        );
        drop(current_victim);
        drop(victim);
        current
            .mount
            .fs
            .unlink(&current.inode, &name, expected.ino, Some(false), &mutation)
    }

    pub fn create_at(
        &self,
        dirfd: i32,
        input: &str,
        mode: FileMode,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.create_at_with_rdev(dirfd, input, mode, None)
    }

    pub fn mknod_at(
        &self,
        dirfd: i32,
        input: &str,
        mode: FileMode,
        rdev: u64,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.create_at_with_rdev(dirfd, input, mode, Some(rdev))
    }

    pub fn create_at_for_process(
        &self,
        process: &kernel_core::process::ProcessArc,
        dirfd: i32,
        input: &str,
        mode: FileMode,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let pid = process.lock().pid;
        let context = OperationContext::from_process(pid, Arc::clone(process), None)?;
        self.create_at_with_context(context, dirfd, input, mode, None)
    }

    fn create_at_with_rdev(
        &self,
        dirfd: i32,
        input: &str,
        mode: FileMode,
        rdev: Option<u64>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let context = OperationContext::current_for_path(input)?;
        self.create_at_with_context(context, dirfd, input, mode, rdev)
    }

    fn create_at_with_context(
        &self,
        context: OperationContext,
        dirfd: i32,
        input: &str,
        mode: FileMode,
        rdev: Option<u64>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        let base_handle = Self::dirfd_base_handle(&context, dirfd, input, false)?;
        let mode = context.creation_mode(mode);
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (parent, name, trailing, touched_blocking) =
                    self.observe_locks(&context, |locks| {
                        let base = match base_handle.as_ref() {
                            Some(h) => Some(h.resolved_path(locks.view())?),
                            None => None,
                        };
                        let (parent, name, trailing) = path::resolve_parent_for_create_at_locks(
                            &context,
                            locks,
                            base.as_ref(),
                            input,
                        )?;
                        Ok((parent, name, trailing, locks.touched_blocking()))
                    })?;
                if trailing && !mode.is_dir() {
                    return Err(FsError::NotDir);
                }
                let stat = parent.inode.stat()?;
                if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                    return Err(FsError::PermDenied);
                }
                if !lsm::is_permissive_noop() {
                    if mode.is_dir() {
                        lsm::hook_file_mkdir(
                            &context.subject,
                            stat.ino,
                            hash_path(&name),
                            mode.to_raw(),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    } else {
                        lsm::hook_file_create(
                            &context.subject,
                            stat.ino,
                            hash_path(&name),
                            mode.to_raw(),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    }
                }
                if parent.mount.fs.is_userspace_blocking() {
                    self.observe_locks(&context, |locks| {
                        Self::landlock_check_path(
                            &context,
                            locks.view(),
                            &parent,
                            None,
                            Self::landlock_make_bit(mode.file_type),
                        )
                    })?;
                    parent.mount.clear_expire_mark();
                    if parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let fs_id = parent.inode.fs_id();
                    let mount_id = parent.mount.id;
                    let parent_ino = parent.inode.ino();
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.try_create_context_on_mount(&context, &parent.mount)?;
                    let created = match rdev {
                        Some(dev) => parent.mount.fs.mknod_device(
                            &parent.inode,
                            &name,
                            mode,
                            dev,
                            &mutation,
                        )?,
                        None => parent
                            .mount
                            .fs
                            .create(&parent.inode, &name, mode, &mutation)?,
                    };
                    topology::notify_unlocked_mutation();
                    let child_ino = created.ino();
                    let obj = crate::traits::make_fanotify_object(&parent.mount, &created);
                    let mut mask = kernel_core::fs_notify::IN_CREATE;
                    if mode.is_dir() {
                        mask |= kernel_core::fs_notify::IN_ISDIR;
                    }
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        child_ino,
                        Some(parent_ino),
                        mask,
                        0,
                        Some(&name),
                        obj,
                    );
                    return Ok(created);
                }
                Some((parent, name, touched_blocking))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let view = table.view.read();
            context.revalidate()?;
            let (current, current_name) = match preflight {
                Some((parent, name, true)) => (view.canonical_same_mount(&parent)?, name),
                preflight => {
                    let base = match base_handle.as_ref() {
                        Some(h) => Some(h.resolved_path(&view)?),
                        None => None,
                    };
                    let (current, current_name, trailing) = match path::resolve_parent_for_create_at(
                        &context,
                        &view,
                        base.as_ref(),
                        input,
                    ) {
                        Ok(v) => v,
                        Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                            drop(view);
                            drop(topology);
                            force_preflight = true;
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if trailing && !mode.is_dir() {
                        return Err(FsError::NotDir);
                    }
                    if let Some((parent, name, _)) = preflight {
                        if !current.same(&parent) || current_name != name {
                            return Err(FsError::Again);
                        }
                    }
                    (current, current_name)
                }
            };
            if !context.permits_on_mount(&current.mount, &current.inode.stat()?, false, true, true)
            {
                return Err(FsError::PermDenied);
            }
            Self::landlock_check_path(
                &context,
                &view,
                &current,
                None,
                Self::landlock_make_bit(mode.file_type),
            )?;
            current.mount.clear_expire_mark();
            if current.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let mutation = topology.try_create_context_on_mount(&context, &current.mount)?;
            let fs_id = current.inode.fs_id();
            let mount_id = current.mount.id;
            let parent_ino = current.inode.ino();
            crate::cache::invalidate_for_create(&current.mount.fs, parent_ino, &current_name);
            let created = match rdev {
                Some(dev) => current.mount.fs.mknod_device(
                    &current.inode,
                    &current_name,
                    mode,
                    dev,
                    &mutation,
                )?,
                None => current
                    .mount
                    .fs
                    .create(&current.inode, &current_name, mode, &mutation)?,
            };
            let child_ino = created.ino();
            crate::cache::on_inode_created(&current.mount.fs, child_ino, created.is_dir());
            let obj = crate::traits::make_fanotify_object(&current.mount, &created);
            drop(view);
            drop(mutation);
            drop(topology);
            let mut mask = kernel_core::fs_notify::IN_CREATE;
            if mode.is_dir() {
                mask |= kernel_core::fs_notify::IN_ISDIR;
            }
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                mount_id,
                child_ino,
                Some(parent_ino),
                mask,
                0,
                Some(&current_name),
                obj,
            );
            return Ok(created);
        }
    }

    pub fn unlink_at(
        &self,
        dirfd: i32,
        input: &str,
        must_dir: Option<bool>,
    ) -> Result<(), FsError> {
        let context = OperationContext::current_for_path(input)?;
        let base_handle = Self::dirfd_base_handle(&context, dirfd, input, false)?;
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let base = match base_handle.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (parent, name, trailing) =
                path::resolve_parent_at_locks(&context, locks, base.as_ref(), input)?;
            let blocking = parent.mount.fs.is_userspace_blocking();
            let victim = locks
                .with_released_if(blocking, || parent.mount.fs.lookup(&parent.inode, &name))?;
            let stat = locks.with_released_if(blocking, || parent.inode.stat())?;
            let child = locks.with_released_if(blocking, || victim.stat())?;
            if trailing && !child.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &parent.mount, &stat, &child)?;
            Self::landlock_check_path(
                &context,
                locks.view(),
                &parent,
                None,
                Self::landlock_remove_bit(child.mode.is_dir()),
            )?;
            Ok((parent, name, victim, child, locks.touched_blocking()))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (parent, name, victim, child_stat, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    if must_dir == Some(true) {
                        lsm::hook_file_rmdir(
                            &context.subject,
                            parent.inode.ino(),
                            hash_path(&name),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    } else {
                        lsm::hook_file_unlink(
                            &context.subject,
                            parent.inode.ino(),
                            hash_path(&name),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    }
                }
                if parent.mount.fs.is_userspace_blocking() {
                    if self.covered_in_any_namespace(&victim) {
                        return Err(FsError::Busy);
                    }
                    parent.mount.clear_expire_mark();
                    if parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let fs_id = parent.inode.fs_id();
                    let mount_id = parent.mount.id;
                    let parent_ino = parent.inode.ino();
                    let victim_ino = victim.ino();
                    let victim_is_dir = child_stat.mode.is_dir();
                    let last_link = child_stat.nlink <= 1;
                    let victim_exclusive = Arc::strong_count(&victim) == 1;
                    drop(victim);
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.context(&context);
                    parent.mount.fs.unlink(
                        &parent.inode,
                        &name,
                        victim_ino,
                        must_dir,
                        &mutation,
                    )?;
                    topology::notify_unlocked_mutation();
                    invalidate_exec_image_cache_ino(victim_ino);
                    self.notify_exec_handles_unlinked(&parent, &name);
                    let mut mask = kernel_core::fs_notify::IN_DELETE;
                    if victim_is_dir {
                        mask |= kernel_core::fs_notify::IN_ISDIR;
                    }
                    kernel_core::fs_notify::emit_vfs_event_with_object(
                        fs_id,
                        mount_id,
                        victim_ino,
                        Some(parent_ino),
                        mask,
                        0,
                        Some(&name),
                        None,
                    );
                    if last_link && victim_exclusive {
                        kernel_core::fs_notify::notify_inode_destroyed(fs_id, victim_ino);
                    }
                    return Ok(());
                }
                Some((parent, name, victim, touched_blocking))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let mutation = topology.context(&context);
            let view = table.view.read();
            context.revalidate()?;
            let (current, current_name, current_victim) = match preflight {
                Some((parent, name, victim, true)) => {
                    let current = view.canonical_same_mount(&parent)?;
                    let current_victim = current.mount.fs.lookup(&current.inode, &name)?;
                    if current_victim.ino() != victim.ino() {
                        return Err(FsError::Again);
                    }
                    drop(victim);
                    (current, name, current_victim)
                }
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (current, current_name, current_victim, _, _) =
                        match plan_locks(&mut borrowed) {
                            Ok(v) => v,
                            Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                                drop(borrowed);
                                drop(view);
                                drop(mutation);
                                drop(topology);
                                force_preflight = true;
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                    if let Some((parent, name, victim, _)) = preflight {
                        if !current.same(&parent)
                            || current_name != name
                            || current_victim.ino() != victim.ino()
                        {
                            return Err(FsError::Again);
                        }
                        drop(victim);
                    }
                    (current, current_name, current_victim)
                }
            };
            if self.covered_in_any_namespace(&current_victim) {
                return Err(FsError::Busy);
            }
            current.mount.clear_expire_mark();
            if current.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let fs_id = current.inode.fs_id();
            let mount_id = current.mount.id;
            let parent_ino = current.inode.ino();
            let victim_ino = current_victim.ino();
            let victim_stat = current_victim.stat().ok();
            let victim_is_dir = victim_stat.as_ref().is_some_and(|s| s.mode.is_dir());
            let last_link = victim_stat.as_ref().is_some_and(|s| s.nlink <= 1);
            let is_in_memory_fs = current.mount.fs.supports_in_memory_xattr();
            crate::cache::invalidate_for_unlink(
                &current.mount.fs,
                parent_ino,
                &current_name,
                victim_ino,
                victim_is_dir,
            );
            let victim_exclusive = Arc::strong_count(&current_victim) == 1;
            drop(current_victim);
            current.mount.fs.unlink(
                &current.inode,
                &current_name,
                victim_ino,
                must_dir,
                &mutation,
            )?;
            invalidate_exec_image_cache_ino(victim_ino);
            self.notify_exec_handles_unlinked(&current, &current_name);
            drop(view);
            drop(mutation);
            drop(topology);
            let mut mask = kernel_core::fs_notify::IN_DELETE;
            if victim_is_dir {
                mask |= kernel_core::fs_notify::IN_ISDIR;
            }
            kernel_core::fs_notify::emit_vfs_event_with_object(
                fs_id,
                mount_id,
                victim_ino,
                Some(parent_ino),
                mask,
                0,
                Some(&current_name),
                None,
            );
            // For RamFs, `RamFsInode::drop` purges xattrs and retires watches at
            // true inode reclamation (preserving xattrs/watches while open FDs
            // still exist). For disk filesystems that freed an uncached inode
            // directly during unlink, retire watches here.
            if !is_in_memory_fs && last_link && victim_exclusive {
                kernel_core::fs_notify::notify_inode_destroyed(fs_id, victim_ino);
            }
            return Ok(());
        }
    }

    pub fn rename_at(
        &self,
        olddirfd: i32,
        old: &str,
        newdirfd: i32,
        new: &str,
        noreplace: bool,
    ) -> Result<(), FsError> {
        self.rename_at_flags(olddirfd, old, newdirfd, new, if noreplace { 1 } else { 0 })
    }

    pub fn rename_at_flags(
        &self,
        olddirfd: i32,
        old: &str,
        newdirfd: i32,
        new: &str,
        flags: u32,
    ) -> Result<(), FsError> {
        const RENAME_NOREPLACE: u32 = 1 << 0;
        const RENAME_EXCHANGE: u32 = 1 << 1;
        const RENAME_WHITEOUT: u32 = 1 << 2;
        if flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE | RENAME_WHITEOUT) != 0 {
            return Err(FsError::Invalid);
        }
        let noreplace = (flags & RENAME_NOREPLACE) != 0;
        let exchange = (flags & RENAME_EXCHANGE) != 0;
        let whiteout = (flags & RENAME_WHITEOUT) != 0;
        if exchange && (noreplace || whiteout) {
            return Err(FsError::Invalid);
        }
        let context = OperationContext::current()?;
        if exchange {
            return self.rename_at_exchange_using(olddirfd, old, newdirfd, new, context);
        }
        self.rename_at_replace_using(olddirfd, old, newdirfd, new, noreplace, whiteout, context)
    }

    fn rename_at_exchange_using(
        &self,
        olddirfd: i32,
        old: &str,
        newdirfd: i32,
        new: &str,
        context: OperationContext,
    ) -> Result<(), FsError> {
        let old_base = Self::dirfd_base_handle(&context, olddirfd, old, false)?;
        let new_base = Self::dirfd_base_handle(&context, newdirfd, new, false)?;
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let ob = match old_base.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let nb = match new_base.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (old_parent, old_name, old_trailing) =
                path::resolve_parent_at_locks(&context, locks, ob.as_ref(), old)?;
            let (new_parent, new_name, new_trailing) =
                path::resolve_parent_at_locks(&context, locks, nb.as_ref(), new)?;
            if old_parent.mount.id != new_parent.mount.id
                || !Arc::ptr_eq(&old_parent.mount.state, &new_parent.mount.state)
            {
                return Err(FsError::CrossDev);
            }
            let blocking = old_parent.mount.fs.is_userspace_blocking();
            let source = locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&old_parent.inode, &old_name)
            })?;
            let dest = locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&new_parent.inode, &new_name)
            })?;
            let source_stat = locks.with_released_if(blocking, || source.stat())?;
            let dest_stat = locks.with_released_if(blocking, || dest.stat())?;
            if old_trailing && !source_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if new_trailing && !dest_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            let old_stat = locks.with_released_if(blocking, || old_parent.inode.stat())?;
            let new_stat = locks.with_released_if(blocking, || new_parent.inode.stat())?;
            if !context.permits_on_mount(&old_parent.mount, &old_stat, false, true, true)
                || !context.permits_on_mount(&new_parent.mount, &new_stat, false, true, true)
            {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &old_parent.mount, &old_stat, &source_stat)?;
            Self::sticky(&context, &new_parent.mount, &new_stat, &dest_stat)?;
            let old_req = Self::landlock_remove_bit(source_stat.mode.is_dir())
                | Self::landlock_make_bit(dest_stat.mode.file_type);
            let new_req = Self::landlock_remove_bit(dest_stat.mode.is_dir())
                | Self::landlock_make_bit(source_stat.mode.file_type);
            Self::landlock_check_path(&context, locks.view(), &old_parent, None, old_req)?;
            Self::landlock_check_path(&context, locks.view(), &new_parent, None, new_req)?;
            Self::landlock_check_reparent(
                &context,
                locks.view(),
                &old_parent,
                &new_parent,
                source_stat.mode.is_dir(),
            )?;
            Self::landlock_check_reparent(
                &context,
                locks.view(),
                &new_parent,
                &old_parent,
                dest_stat.mode.is_dir(),
            )?;
            Ok((
                old_parent,
                old_name,
                new_parent,
                new_name,
                source,
                dest,
                locks.touched_blocking(),
            ))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (old_parent, old_name, new_parent, new_name, source, dest, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    lsm::hook_file_rename(
                        &context.subject,
                        old_parent.inode.ino(),
                        hash_path(&old_name),
                        new_parent.inode.ino(),
                        hash_path(&new_name),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                    lsm::hook_file_rename(
                        &context.subject,
                        new_parent.inode.ino(),
                        hash_path(&new_name),
                        old_parent.inode.ino(),
                        hash_path(&old_name),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                }
                if old_parent.mount.fs.is_userspace_blocking() {
                    if self.covered_in_any_namespace(&source)
                        || self.covered_in_any_namespace(&dest)
                    {
                        return Err(FsError::Busy);
                    }
                    old_parent.mount.clear_expire_mark();
                    if old_parent.mount.is_readonly() || new_parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let prepared_exec_new = crate::path::ExecEntryName::try_new(&new_name)?;
                    let prepared_exec_old = crate::path::ExecEntryName::try_new(&old_name)?;
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.context(&context);
                    old_parent.mount.fs.rename_exchange(
                        &old_parent.inode,
                        &old_name,
                        &new_parent.inode,
                        &new_name,
                        source.ino(),
                        dest.ino(),
                        &mutation,
                    )?;
                    topology::notify_unlocked_mutation();
                    let same_inode_noop =
                        dest.fs_id() == source.fs_id() && dest.ino() == source.ino();
                    if !same_inode_noop {
                        self.notify_exec_handles_exchanged(
                            &old_parent,
                            &old_name,
                            &prepared_exec_old,
                            &source,
                            &new_parent,
                            &new_name,
                            &prepared_exec_new,
                            &dest,
                        );
                        Self::emit_rename_exchange_notify(
                            source.fs_id(),
                            source.ino(),
                            source.is_dir(),
                            old_parent.mount.id,
                            old_parent.inode.ino(),
                            &old_name,
                            dest.ino(),
                            dest.is_dir(),
                            new_parent.mount.id,
                            new_parent.inode.ino(),
                            &new_name,
                            crate::traits::make_fanotify_object(&new_parent.mount, &source),
                            crate::traits::make_fanotify_object(&old_parent.mount, &dest),
                        );
                    }
                    return Ok(());
                }
                Some((
                    old_parent,
                    old_name,
                    new_parent,
                    new_name,
                    source,
                    dest,
                    touched_blocking,
                ))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let mutation = topology.context(&context);
            let view = table.view.read();
            context.revalidate()?;
            let (
                current_old,
                current_old_name,
                current_new,
                current_new_name,
                current_source,
                current_dest,
            ) = match preflight {
                Some((old_parent, old_name, new_parent, new_name, source, dest, true)) => {
                    let current_old = view.canonical_same_mount(&old_parent)?;
                    let current_new = view.canonical_same_mount(&new_parent)?;
                    let current_source =
                        current_old.mount.fs.lookup(&current_old.inode, &old_name)?;
                    let current_dest =
                        current_old.mount.fs.lookup(&current_new.inode, &new_name)?;
                    if current_source.ino() != source.ino() || current_dest.ino() != dest.ino() {
                        return Err(FsError::Again);
                    }
                    (
                        current_old,
                        old_name,
                        current_new,
                        new_name,
                        current_source,
                        current_dest,
                    )
                }
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                        _,
                    ) = match plan_locks(&mut borrowed) {
                        Ok(v) => v,
                        Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                            drop(borrowed);
                            drop(view);
                            drop(mutation);
                            drop(topology);
                            force_preflight = true;
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some((old_parent, old_name, new_parent, new_name, source, dest, _)) =
                        preflight
                    {
                        if !current_old.same(&old_parent)
                            || current_old_name != old_name
                            || !current_new.same(&new_parent)
                            || current_new_name != new_name
                            || current_source.ino() != source.ino()
                            || current_dest.ino() != dest.ino()
                        {
                            return Err(FsError::Again);
                        }
                    }
                    (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                    )
                }
            };
            if self.covered_in_any_namespace(&current_source)
                || self.covered_in_any_namespace(&current_dest)
            {
                return Err(FsError::Busy);
            }
            current_old.mount.clear_expire_mark();
            if current_old.mount.is_readonly() || current_new.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let prepared_exec_new = crate::path::ExecEntryName::try_new(&current_new_name)?;
            let prepared_exec_old = crate::path::ExecEntryName::try_new(&current_old_name)?;
            let src_is_dir = current_source.is_dir();
            let dest_is_dir = current_dest.is_dir();
            crate::cache::invalidate_for_rename_exchange(
                &current_old.mount.fs,
                current_old.inode.ino(),
                &current_old_name,
                current_new.inode.ino(),
                &current_new_name,
                src_is_dir.then(|| current_source.ino()),
                dest_is_dir.then(|| current_dest.ino()),
            );
            current_old.mount.fs.rename_exchange(
                &current_old.inode,
                &current_old_name,
                &current_new.inode,
                &current_new_name,
                current_source.ino(),
                current_dest.ino(),
                &mutation,
            )?;
            let same_inode_noop = current_dest.fs_id() == current_source.fs_id()
                && current_dest.ino() == current_source.ino();
            let fs_id = current_source.fs_id();
            let old_mount_id = current_old.mount.id;
            let new_mount_id = current_new.mount.id;
            let src_ino = current_source.ino();
            let dest_ino = current_dest.ino();
            let old_parent_ino = current_old.inode.ino();
            let new_parent_ino = current_new.inode.ino();
            let src_obj = crate::traits::make_fanotify_object(&current_new.mount, &current_source);
            let dest_obj = crate::traits::make_fanotify_object(&current_old.mount, &current_dest);
            if !same_inode_noop {
                self.notify_exec_handles_exchanged(
                    &current_old,
                    &current_old_name,
                    &prepared_exec_old,
                    &current_source,
                    &current_new,
                    &current_new_name,
                    &prepared_exec_new,
                    &current_dest,
                );
            }
            drop(view);
            drop(mutation);
            drop(topology);
            if !same_inode_noop {
                Self::emit_rename_exchange_notify(
                    fs_id,
                    src_ino,
                    src_is_dir,
                    old_mount_id,
                    old_parent_ino,
                    current_old_name.as_str(),
                    dest_ino,
                    dest_is_dir,
                    new_mount_id,
                    new_parent_ino,
                    current_new_name.as_str(),
                    src_obj,
                    dest_obj,
                );
            }
            return Ok(());
        }
    }

    fn rename_at_replace_using(
        &self,
        olddirfd: i32,
        old: &str,
        newdirfd: i32,
        new: &str,
        noreplace: bool,
        whiteout: bool,
        context: OperationContext,
    ) -> Result<(), FsError> {
        if whiteout && !context.has_root_cap(kernel_core::process::CAP_MKNOD) {
            return Err(FsError::NotPermitted);
        }
        let old_base = Self::dirfd_base_handle(&context, olddirfd, old, false)?;
        let new_base = Self::dirfd_base_handle(&context, newdirfd, new, false)?;
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let ob = match old_base.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let nb = match new_base.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (old_parent, old_name, old_trailing) =
                path::resolve_parent_at_locks(&context, locks, ob.as_ref(), old)?;
            let (new_parent, new_name, new_trailing) =
                path::resolve_parent_at_locks(&context, locks, nb.as_ref(), new)?;
            if old_parent.mount.id != new_parent.mount.id
                || !Arc::ptr_eq(&old_parent.mount.state, &new_parent.mount.state)
            {
                return Err(FsError::CrossDev);
            }
            let blocking = old_parent.mount.fs.is_userspace_blocking();
            let source = locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&old_parent.inode, &old_name)
            })?;
            let dest = match locks.with_released_if(blocking, || {
                old_parent.mount.fs.lookup(&new_parent.inode, &new_name)
            }) {
                Ok(inode) => Some(inode),
                Err(FsError::NotFound) => None,
                Err(error) => return Err(error),
            };
            let source_stat = locks.with_released_if(blocking, || source.stat())?;
            if (old_trailing || new_trailing) && !source_stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            let old_stat = locks.with_released_if(blocking, || old_parent.inode.stat())?;
            let new_stat = locks.with_released_if(blocking, || new_parent.inode.stat())?;
            if !context.permits_on_mount(&old_parent.mount, &old_stat, false, true, true)
                || !context.permits_on_mount(&new_parent.mount, &new_stat, false, true, true)
            {
                return Err(FsError::PermDenied);
            }
            Self::sticky(&context, &old_parent.mount, &old_stat, &source_stat)?;
            let mut dst_req = Self::landlock_make_bit(source_stat.mode.file_type);
            if let Some(dest) = &dest {
                let dest_stat = locks.with_released_if(blocking, || dest.stat())?;
                Self::sticky(&context, &new_parent.mount, &new_stat, &dest_stat)?;
                dst_req |= Self::landlock_remove_bit(dest_stat.mode.is_dir());
            }
            let old_req = Self::landlock_remove_bit(source_stat.mode.is_dir())
                | if whiteout {
                    kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_CHAR
                } else {
                    0
                };
            Self::landlock_check_path(&context, locks.view(), &old_parent, None, old_req)?;
            Self::landlock_check_path(&context, locks.view(), &new_parent, None, dst_req)?;
            Self::landlock_check_reparent(
                &context,
                locks.view(),
                &old_parent,
                &new_parent,
                source_stat.mode.is_dir(),
            )?;
            Ok((
                old_parent,
                old_name,
                new_parent,
                new_name,
                source,
                dest,
                locks.touched_blocking(),
            ))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (old_parent, old_name, new_parent, new_name, source, dest, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    lsm::hook_file_rename(
                        &context.subject,
                        old_parent.inode.ino(),
                        hash_path(&old_name),
                        new_parent.inode.ino(),
                        hash_path(&new_name),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                    if whiteout {
                        lsm::hook_file_create(
                            &context.subject,
                            old_parent.inode.ino(),
                            hash_path(&old_name),
                            FileMode::char_device(0).to_raw(),
                        )
                        .map_err(|_| FsError::PermDenied)?;
                    }
                }
                if old_parent.mount.fs.is_userspace_blocking() {
                    if self.covered_in_any_namespace(&source) {
                        return Err(FsError::Busy);
                    }
                    if let Some(dest) = &dest {
                        if self.covered_in_any_namespace(dest) {
                            return Err(FsError::Busy);
                        }
                    }
                    old_parent.mount.clear_expire_mark();
                    if old_parent.mount.is_readonly() || new_parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let prepared_exec_name = crate::path::ExecEntryName::try_new(&new_name)?;
                    let unlocked = topology::unlocked_for_userspace_fs();
                    if whiteout {
                        let mutation =
                            unlocked.try_create_context_on_mount(&context, &old_parent.mount)?;
                        if let Some(wh) = old_parent.mount.fs.rename_whiteout(
                            &old_parent.inode,
                            &old_name,
                            &new_parent.inode,
                            &new_name,
                            noreplace,
                            source.ino(),
                            dest.as_ref().map(|d| d.ino()),
                            &mutation,
                        )? {
                            crate::cache::on_inode_created(&old_parent.mount.fs, wh.ino(), false);
                        }
                    } else {
                        let mutation = unlocked.context(&context);
                        old_parent.mount.fs.rename(
                            &old_parent.inode,
                            &old_name,
                            &new_parent.inode,
                            &new_name,
                            noreplace,
                            source.ino(),
                            dest.as_ref().map(|d| d.ino()),
                            &mutation,
                        )?;
                    }
                    topology::notify_unlocked_mutation();
                    let same_inode_noop = dest.as_ref().is_some_and(|dest_inode| {
                        dest_inode.fs_id() == source.fs_id() && dest_inode.ino() == source.ino()
                    });
                    let fs_id = source.fs_id();
                    let old_mount_id = old_parent.mount.id;
                    let new_mount_id = new_parent.mount.id;
                    let src_ino = source.ino();
                    let src_is_dir = source.is_dir();
                    let old_parent_ino = old_parent.inode.ino();
                    let new_parent_ino = new_parent.inode.ino();
                    let obj = crate::traits::make_fanotify_object(&new_parent.mount, &source);
                    if !same_inode_noop {
                        self.notify_exec_handles_renamed(
                            &old_parent,
                            &old_name,
                            &new_parent,
                            &prepared_exec_name,
                            &source,
                        );
                        let cookie = (src_ino as u32).wrapping_mul(2654435761) | 1;
                        let dir_bit = if src_is_dir {
                            kernel_core::fs_notify::IN_ISDIR
                        } else {
                            0
                        };
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            old_mount_id,
                            src_ino,
                            Some(old_parent_ino),
                            kernel_core::fs_notify::IN_MOVED_FROM | dir_bit,
                            cookie,
                            Some(&old_name),
                            obj.clone(),
                        );
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            new_mount_id,
                            src_ino,
                            Some(new_parent_ino),
                            kernel_core::fs_notify::IN_MOVED_TO | dir_bit,
                            cookie,
                            Some(&new_name),
                            obj.clone(),
                        );
                        kernel_core::fs_notify::emit_vfs_event_with_object(
                            fs_id,
                            new_mount_id,
                            src_ino,
                            None,
                            kernel_core::fs_notify::IN_MOVE_SELF,
                            0,
                            None,
                            obj,
                        );
                    }
                    return Ok(());
                }
                Some((
                    old_parent,
                    old_name,
                    new_parent,
                    new_name,
                    source,
                    dest,
                    touched_blocking,
                ))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let view = table.view.read();
            context.revalidate()?;
            let (
                current_old,
                current_old_name,
                current_new,
                current_new_name,
                current_source,
                current_dest,
            ) = match preflight {
                Some((old_parent, old_name, new_parent, new_name, source, dest, true)) => {
                    let current_old = view.canonical_same_mount(&old_parent)?;
                    let current_new = view.canonical_same_mount(&new_parent)?;
                    let current_source =
                        current_old.mount.fs.lookup(&current_old.inode, &old_name)?;
                    let current_dest =
                        match current_old.mount.fs.lookup(&current_new.inode, &new_name) {
                            Ok(inode) => Some(inode),
                            Err(FsError::NotFound) => None,
                            Err(error) => return Err(error),
                        };
                    if current_source.ino() != source.ino()
                        || current_dest.as_ref().map(|i| i.ino()) != dest.as_ref().map(|i| i.ino())
                    {
                        return Err(FsError::Again);
                    }
                    (
                        current_old,
                        old_name,
                        current_new,
                        new_name,
                        current_source,
                        current_dest,
                    )
                }
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                        _,
                    ) = match plan_locks(&mut borrowed) {
                        Ok(v) => v,
                        Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                            drop(borrowed);
                            drop(view);
                            drop(topology);
                            force_preflight = true;
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some((old_parent, old_name, new_parent, new_name, source, dest, _)) =
                        preflight
                    {
                        if !current_old.same(&old_parent)
                            || current_old_name != old_name
                            || !current_new.same(&new_parent)
                            || current_new_name != new_name
                            || current_source.ino() != source.ino()
                            || current_dest.as_ref().map(|inode| inode.ino())
                                != dest.as_ref().map(|inode| inode.ino())
                        {
                            return Err(FsError::Again);
                        }
                    }
                    (
                        current_old,
                        current_old_name,
                        current_new,
                        current_new_name,
                        current_source,
                        current_dest,
                    )
                }
            };
            let mutation = if whiteout {
                topology.try_create_context_on_mount(&context, &current_old.mount)?
            } else {
                topology.context(&context)
            };
            if self.covered_in_any_namespace(&current_source) {
                return Err(FsError::Busy);
            }
            if let Some(dest) = &current_dest {
                if self.covered_in_any_namespace(dest) {
                    return Err(FsError::Busy);
                }
            }
            // Prepare shared destination-name storage BEFORE committing `fs.rename`
            // so post-commit exec-handle publication cannot fail.
            current_old.mount.clear_expire_mark();
            if current_old.mount.is_readonly() || current_new.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let prepared_exec_name = crate::path::ExecEntryName::try_new(&current_new_name)?;
            crate::cache::invalidate_for_rename(
                &current_old.mount.fs,
                current_old.inode.ino(),
                &current_old_name,
                current_new.inode.ino(),
                &current_new_name,
                current_dest
                    .as_ref()
                    .filter(|d| d.ino() != current_source.ino())
                    .map(|d| (d.ino(), d.is_dir())),
            );
            if whiteout {
                if let Some(wh) = current_old.mount.fs.rename_whiteout(
                    &current_old.inode,
                    &current_old_name,
                    &current_new.inode,
                    &current_new_name,
                    noreplace,
                    current_source.ino(),
                    current_dest.as_ref().map(|dest| dest.ino()),
                    &mutation,
                )? {
                    crate::cache::on_inode_created(&current_old.mount.fs, wh.ino(), false);
                }
            } else {
                current_old.mount.fs.rename(
                    &current_old.inode,
                    &current_old_name,
                    &current_new.inode,
                    &current_new_name,
                    noreplace,
                    current_source.ino(),
                    current_dest.as_ref().map(|dest| dest.ino()),
                    &mutation,
                )?;
            }
            // POSIX rename(2): renaming between two distinct hard links to the same
            // inode is a successful no-op that leaves both directory entries intact.
            let same_inode_noop = current_dest.as_ref().is_some_and(|dest_inode| {
                dest_inode.fs_id() == current_source.fs_id()
                    && dest_inode.ino() == current_source.ino()
            });
            let fs_id = current_source.fs_id();
            let old_mount_id = current_old.mount.id;
            let new_mount_id = current_new.mount.id;
            let src_ino = current_source.ino();
            let src_is_dir = current_source.is_dir();
            let old_parent_ino = current_old.inode.ino();
            let new_parent_ino = current_new.inode.ino();
            let obj = crate::traits::make_fanotify_object(&current_new.mount, &current_source);
            if !same_inode_noop {
                self.notify_exec_handles_renamed(
                    &current_old,
                    &current_old_name,
                    &current_new,
                    &prepared_exec_name,
                    &current_source,
                );
            }
            drop(view);
            drop(mutation);
            drop(topology);
            if !same_inode_noop {
                let cookie = (src_ino as u32).wrapping_mul(2654435761) | 1;
                let dir_bit = if src_is_dir {
                    kernel_core::fs_notify::IN_ISDIR
                } else {
                    0
                };
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    old_mount_id,
                    src_ino,
                    Some(old_parent_ino),
                    kernel_core::fs_notify::IN_MOVED_FROM | dir_bit,
                    cookie,
                    Some(&current_old_name),
                    obj.clone(),
                );
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    new_mount_id,
                    src_ino,
                    Some(new_parent_ino),
                    kernel_core::fs_notify::IN_MOVED_TO | dir_bit,
                    cookie,
                    Some(&current_new_name),
                    obj.clone(),
                );
                kernel_core::fs_notify::emit_vfs_event_with_object(
                    fs_id,
                    new_mount_id,
                    src_ino,
                    None,
                    kernel_core::fs_notify::IN_MOVE_SELF,
                    0,
                    None,
                    obj,
                );
            }
            return Ok(());
        }
    }

    pub fn symlink_at(&self, target: &str, newdirfd: i32, linkpath: &str) -> Result<(), FsError> {
        if target.is_empty() {
            return Err(FsError::NotFound);
        }
        if target.len() > 4096 || target.contains('\0') {
            return Err(FsError::NameTooLong);
        }
        let context = OperationContext::current()?;
        let base_handle = Self::dirfd_base_handle(&context, newdirfd, linkpath, false)?;
        let (parent, name, trailing, touched_blocking) = self.observe_locks(&context, |locks| {
            let base = match base_handle.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (parent, name, trailing) =
                path::resolve_parent_at_locks(&context, locks, base.as_ref(), linkpath)?;
            Ok((parent, name, trailing, locks.touched_blocking()))
        })?;
        if trailing {
            return Err(FsError::NotDir);
        }
        let stat = parent.inode.stat()?;
        if !context.permits_on_mount(&parent.mount, &stat, false, true, true) {
            return Err(FsError::PermDenied);
        }
        lsm::hook_file_symlink(
            &context.subject,
            stat.ino,
            hash_path(&name),
            hash_path(target),
        )
        .map_err(|_| FsError::PermDenied)?;
        if parent.mount.fs.is_userspace_blocking() {
            self.observe_locks(&context, |locks| {
                Self::landlock_check_path(
                    &context,
                    locks.view(),
                    &parent,
                    None,
                    kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SYM,
                )
            })?;
            parent.mount.clear_expire_mark();
            if parent.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.try_create_context_on_mount(&context, &parent.mount)?;
            parent
                .mount
                .fs
                .symlink(&parent.inode, &name, target, &mutation)?;
            topology::notify_unlocked_mutation();
            return Ok(());
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let topology = topology::write_targeted();
        let view = table.view.read();
        context.revalidate()?;
        let current = if touched_blocking {
            view.canonical_same_mount(&parent)?
        } else {
            let base = match base_handle.as_ref() {
                Some(h) => Some(h.resolved_path(&view)?),
                None => None,
            };
            let (current, current_name, _) =
                path::resolve_parent_at(&context, &view, base.as_ref(), linkpath)?;
            if !current.same(&parent) || current_name != name {
                return Err(FsError::Again);
            }
            current
        };
        if !context.permits_on_mount(&current.mount, &current.inode.stat()?, false, true, true) {
            return Err(FsError::PermDenied);
        }
        Self::landlock_check_path(
            &context,
            &view,
            &current,
            None,
            kernel_core::syscall::LANDLOCK_ACCESS_FS_MAKE_SYM,
        )?;
        current.mount.clear_expire_mark();
        if current.mount.is_readonly() {
            return Err(FsError::ReadOnly);
        }
        let mutation = topology.try_create_context_on_mount(&context, &current.mount)?;
        crate::cache::invalidate_for_create(&current.mount.fs, current.inode.ino(), &name);
        let sym = current
            .mount
            .fs
            .symlink(&current.inode, &name, target, &mutation)?;
        crate::cache::on_inode_created(&current.mount.fs, sym.ino(), false);
        Ok(())
    }

    pub fn readlink_at(&self, dirfd: i32, name: &str) -> Result<String, FsError> {
        let context = OperationContext::current_for_path(name)?;
        let inode = if name.is_empty() {
            if dirfd < 0 {
                return Err(if dirfd == -100 {
                    FsError::NotFound
                } else {
                    FsError::BadFd
                });
            }
            let fh = Self::fd_file_handle(&context, dirfd)?;
            if !fh.inode.is_symlink() {
                return Err(FsError::Invalid);
            }
            Arc::clone(&fh.inode)
        } else {
            let base_handle = Self::dirfd_base_handle(&context, dirfd, name, false)?;
            let path = self.observe_locks(&context, |locks| {
                let base = match base_handle.as_ref() {
                    Some(h) => Some(h.resolved_path(locks.view())?),
                    None => None,
                };
                path::resolve_at_locks(
                    &context,
                    locks,
                    base.as_ref(),
                    name,
                    ResolveFlags::empty(),
                    FinalLink::Return,
                    false,
                )?
                .found()
            })?;
            path.mount.clear_expire_mark();
            if !path.inode.is_symlink() {
                return Err(FsError::Invalid);
            }
            path.inode
        };
        lsm::hook_file_permission(&context.subject, inode.ino(), 0)
            .map_err(|_| FsError::PermDenied)?;
        let mut bytes = try_zeroed_buf(4097)?;
        let size = inode.read_at(0, &mut bytes)?;
        if size > 4096 {
            return Err(FsError::NameTooLong);
        }
        try_string_from_utf8_slice(&bytes[..size])
    }

    /// Zero-heap fast path for `readlink(2)` / `readlinkat(2)`: reads symlink
    /// targets `< 256` bytes directly on the stack without allocating a 4,097 B
    /// heap buffer or `String`. For targets `>= 256` bytes, reuses the already
    /// resolved and LSM-authorized `path.inode` (single user fetch, single VFS
    /// traversal, single LSM hook) and returns `Ok(Err(target_string))`.
    pub fn readlink_at_into(
        &self,
        dirfd: i32,
        name: &str,
        dst: &mut [u8],
    ) -> Result<Result<usize, String>, FsError> {
        let context = OperationContext::current_for_path(name)?;
        let inode = if name.is_empty() {
            if dirfd < 0 {
                return Err(if dirfd == -100 {
                    FsError::NotFound
                } else {
                    FsError::BadFd
                });
            }
            let fh = Self::fd_file_handle(&context, dirfd)?;
            if !fh.inode.is_symlink() {
                return Err(FsError::Invalid);
            }
            Arc::clone(&fh.inode)
        } else {
            let base_handle = Self::dirfd_base_handle(&context, dirfd, name, false)?;
            let path = self.observe_locks(&context, |locks| {
                let base = match base_handle.as_ref() {
                    Some(h) => Some(h.resolved_path(locks.view())?),
                    None => None,
                };
                path::resolve_at_locks(
                    &context,
                    locks,
                    base.as_ref(),
                    name,
                    ResolveFlags::empty(),
                    FinalLink::Return,
                    false,
                )?
                .found()
            })?;
            path.mount.clear_expire_mark();
            if !path.inode.is_symlink() {
                return Err(FsError::Invalid);
            }
            path.inode
        };
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, inode.ino(), 0)
                .map_err(|_| FsError::PermDenied)?;
        }
        let mut small = [0u8; 256];
        let size = inode.read_at(0, &mut small)?;
        if size < small.len() {
            core::str::from_utf8(&small[..size]).map_err(|_| FsError::Invalid)?;
            let copy_len = size.min(dst.len());
            dst[..copy_len].copy_from_slice(&small[..copy_len]);
            return Ok(Ok(copy_len));
        }
        let mut bytes = try_zeroed_buf(4097)?;
        let full_size = inode.read_at(0, &mut bytes)?;
        if full_size > 4096 {
            return Err(FsError::NameTooLong);
        }
        Ok(Err(try_string_from_utf8_slice(&bytes[..full_size])?))
    }

    pub fn access_at(&self, dirfd: i32, name: &str, mode: i32, flags: i32) -> Result<(), FsError> {
        const AT_SYMLINK_NOFOLLOW: i32 = 0x100;
        const AT_EACCESS: i32 = 0x200;
        if mode & !7 != 0 || flags & !(AT_SYMLINK_NOFOLLOW | AT_EACCESS) != 0 {
            return Err(FsError::Invalid);
        }
        let mut context = OperationContext::current_for_path(name)?;
        if let Some(fd_num) = Self::parse_dev_fd_number(name) {
            if let Some(pinned) = kernel_core::process::lookup_current_appraised_script_fd(fd_num)
                .map_err(|()| FsError::NoMem)?
            {
                let stat = Self::pinned_appraised_script_stat(&pinned, &context)?;
                if (mode & 2) != 0 || (mode & 1) != 0 {
                    return Err(FsError::PermDenied);
                }
                if !lsm::is_permissive_noop() {
                    lsm::hook_file_permission(&context.subject, stat.ino, 0)
                        .map_err(|_| FsError::PermDenied)?;
                }
                return Ok(());
            }
        }
        let base_handle = Self::dirfd_base_handle(&context, dirfd, name, false)?;
        let final_link = if flags & AT_SYMLINK_NOFOLLOW != 0 {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        // N-15: Override traversal and final DAC credentials to real UID/GID
        // when `AT_EACCESS` is not set (matching Linux `do_faccessat`), so
        // `access(path, F_OK)` cannot use effective UID to probe directories
        // that the real UID cannot traverse.
        let use_effective = flags & AT_EACCESS != 0;
        if use_effective {
            context.fsuid = context.uid;
            context.fsgid = context.gid;
        } else {
            context.fsuid = context.real_uid;
            context.fsgid = context.real_gid;
            context.uid = context.real_uid;
            context.gid = context.real_gid;
            if context.real_uid != Some(0) {
                const CAP_DAC_OVERRIDE: u32 = 1;
                const CAP_DAC_READ_SEARCH: u32 = 2;
                context.cap_effective &=
                    !((1u64 << CAP_DAC_OVERRIDE) | (1u64 << CAP_DAC_READ_SEARCH));
            }
        }
        let check_dac = |mount: &Mount, stat: &Stat| -> Result<(), FsError> {
            if (mode & 1 != 0) && stat.mode.is_file() && (stat.mode.perm & 0o111) == 0 {
                return Err(FsError::PermDenied);
            }
            if !context.permits_on_mount(mount, stat, mode & 4 != 0, mode & 2 != 0, mode & 1 != 0) {
                return Err(FsError::PermDenied);
            }
            Ok(())
        };
        let resolve = |locks: &mut path::ViewLock<'_>| {
            let base = match base_handle.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let resolved = path::resolve_at_locks(
                &context,
                locks,
                base.as_ref(),
                name,
                ResolveFlags::empty(),
                final_link,
                false,
            )?
            .found()?;
            resolved.mount.clear_expire_mark();
            let stat = locks.with_released_if(resolved.mount.fs.is_userspace_blocking(), || {
                resolved.inode.stat()
            })?;
            if (mode & 2 != 0)
                && resolved.mount.is_readonly()
                && !matches!(
                    stat.mode.file_type,
                    FileType::CharDevice
                        | FileType::BlockDevice
                        | FileType::Fifo
                        | FileType::Socket
                )
            {
                return Err(FsError::ReadOnly);
            }
            if (mode & 1 != 0)
                && stat.mode.is_file()
                && (resolved.mount.is_noexec() || (stat.mode.perm & 0o111) == 0)
            {
                return Err(FsError::PermDenied);
            }
            check_dac(&resolved.mount, &stat)?;
            Ok(resolved)
        };
        let expected = self.observe_locks(&context, resolve)?;
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, expected.inode.ino(), mode as u32)
                .map_err(|_| FsError::PermDenied)?;
            return self.observe_locks(&context, |locks| {
                let current = resolve(locks)?;
                if current.same(&expected) {
                    Ok(())
                } else {
                    Err(FsError::Again)
                }
            });
        }
        Ok(())
    }

    pub fn fchdir(&self, fd: i32) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        // Linux 3.5+ `fchdir(2)` uses `fdget_raw(fd)`: O_PATH directory fds are
        // explicitly allowed (used by `rsync 3.5+` to prevent symlink races),
        // subject to the directory check + execute permission + LSM checks below.
        let handle = Self::fd_file_handle(&context, fd)?;
        if !lsm::is_permissive_noop() {
            let stat = handle.inode().stat()?;
            if !stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            let allowed = match handle.pinned_mount() {
                Some(m) => context.permits_on_mount(m, &stat, false, false, true),
                None => context.permits(&stat, false, false, true),
            };
            if !allowed {
                return Err(FsError::PermDenied);
            }
            lsm::hook_file_permission(&context.subject, stat.ino, 1)
                .map_err(|_| FsError::PermDenied)?;
        }
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let old = {
            let mut locks = path::ViewLock::new_releasable(&table);
            context.revalidate()?;
            let current = handle.resolved_path(locks.view())?;
            let stat = locks.with_released_if(current.mount.fs.is_userspace_blocking(), || {
                current.inode.stat()
            })?;
            if !stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&current.mount, &stat, false, false, true) {
                return Err(FsError::PermDenied);
            }
            if let Some(ref cur_cwd) = context.fs.cwd {
                if let Ok(cwd_path) = path::handle_path(&Some(cur_cwd.clone()), locks.view()) {
                    if cwd_path.same(&current) {
                        return Ok(());
                    }
                }
            }
            let replacement =
                Self::prepare_directory_change(&context, &current, &mut locks, false)?;
            let published = context
                .with_process(|process| {
                    let proc = process.lock();
                    if !Arc::ptr_eq(&proc.mount_ns, context.mount_namespace())
                        || !Arc::ptr_eq(&proc.user_ns, context.user_namespace())
                        || !context
                            .authorization
                            .as_ref()
                            .map(|auth| proc.credentials_match_authorization(auth))
                            .unwrap_or(false)
                    {
                        Err(replacement)
                    } else {
                        proc.fs.replace_if_matches(&context.fs, replacement)
                    }
                })
                .ok_or(FsError::PermDenied)?;
            match published {
                Ok(displaced) => displaced,
                Err(rejected) => {
                    drop(rejected);
                    return Err(FsError::Again);
                }
            }
        };
        drop(old);
        Ok(())
    }

    /// `fchroot(472)` - change root directory to an open directory FD.
    pub fn fchroot(&self, fd: i32) -> Result<(), FsError> {
        const CAP_SYS_CHROOT: u32 = 18;
        let context = OperationContext::current()?;
        if !context.has_root_cap(CAP_SYS_CHROOT) {
            return Err(FsError::NotPermitted);
        }
        let handle = Self::fd_file_handle(&context, fd)?;
        if handle.flags().is_path() {
            return Err(FsError::BadFd);
        }
        let stat = handle.inode().stat()?;
        if !stat.mode.is_dir() {
            return Err(FsError::NotDir);
        }
        let allowed = match handle.pinned_mount() {
            Some(m) => context.permits_on_mount(m, &stat, false, false, true),
            None => context.permits(&stat, false, false, true),
        };
        if !allowed {
            return Err(FsError::PermDenied);
        }
        lsm::hook_file_permission(&context.subject, stat.ino, 1)
            .map_err(|_| FsError::PermDenied)?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let old = {
            let mut locks = path::ViewLock::new_releasable(&table);
            context.revalidate()?;
            let current = handle.resolved_path(locks.view())?;
            let cur_stat = locks
                .with_released_if(current.mount.fs.is_userspace_blocking(), || {
                    current.inode.stat()
                })?;
            if !context.permits_on_mount(&current.mount, &cur_stat, false, false, true) {
                return Err(FsError::PermDenied);
            }
            let replacement = Self::prepare_directory_change(&context, &current, &mut locks, true)?;
            let published = context
                .with_process(|process| {
                    let proc = process.lock();
                    if !Arc::ptr_eq(&proc.mount_ns, context.mount_namespace())
                        || !Arc::ptr_eq(&proc.user_ns, context.user_namespace())
                        || !context
                            .authorization
                            .as_ref()
                            .map(|auth| proc.credentials_match_authorization(auth))
                            .unwrap_or(false)
                    {
                        Err(replacement)
                    } else {
                        proc.fs.replace_if_matches(&context.fs, replacement)
                    }
                })
                .ok_or(FsError::PermDenied)?;
            match published {
                Ok(displaced) => displaced,
                Err(rejected) => {
                    drop(rejected);
                    return Err(FsError::Again);
                }
            }
        };
        drop(old);
        Ok(())
    }

    /// Resolve `(dirfd, path, follow, empty_path)` into a canonical
    /// absolute path string within the caller's process root (used by `fspick`,
    /// `open_tree(OPEN_TREE_CLONE)`, and `move_mount`).
    pub fn resolve_mount_path_at(
        &self,
        dirfd: i32,
        name: Option<&str>,
        follow: bool,
        empty_path: bool,
    ) -> Result<mm::AdmittedString, FsError> {
        let context = OperationContext::current()?;
        let path_str = name.unwrap_or("");
        let base_handle = Self::target_base_handle(&context, dirfd, path_str, empty_path)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        self.observe_locks(&context, |locks| {
            let resolved = Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                path_str,
                final_link,
                empty_path,
            )?;
            let root = path::handle_path(&context.fs.root, locks.view())?;
            let mut cur = resolved;
            let mut parts: mm::AdmittedVec<mm::AdmittedString> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            for _ in 0..256 {
                if cur.same(&root) {
                    break;
                }
                let Some((up, comp, _)) = path::parent_with_locks(&cur, &root, locks, true, false)?
                else {
                    break;
                };
                if !comp.is_empty() {
                    let s = mm::AdmittedString::try_from_str(mm::HeapClass::Vfs, &comp)
                        .map_err(|_| FsError::NoMem)?;
                    parts.try_push(s).map_err(|_| FsError::NoMem)?;
                }
                if up.same(&cur) {
                    break;
                }
                cur = up;
            }
            if parts.is_empty() {
                return mm::AdmittedString::try_from_str(mm::HeapClass::Vfs, "/")
                    .map_err(|_| FsError::NoMem);
            }
            let mut out = mm::AdmittedString::new(mm::HeapClass::Vfs);
            for part in parts.as_slice().iter().rev() {
                out.try_push_str("/").map_err(|_| FsError::NoMem)?;
                out.try_push_str(part.as_str())
                    .map_err(|_| FsError::NoMem)?;
            }
            Ok(out)
        })
    }

    /// Apply `mount_setattr` attributes (including `MOUNT_ATTR_IDMAP`) to a
    /// detached `MountTreeState` (used by `open_tree_attr(467)` before FD install
    /// and `mount_setattr(442)` on detached `open_tree(CLONE)` / `fsmount` FDs).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_mount_tree_attr_state(
        &self,
        mt_state: &Arc<spin::Mutex<kernel_core::syscall::MountTreeState>>,
        attr_set: u64,
        attr_clr: u64,
        propagation: u64,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        recursive: bool,
    ) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        self.apply_mount_tree_attr_state_with_context(
            &context,
            mt_state,
            attr_set,
            attr_clr,
            propagation,
            idmap,
            recursive,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_mount_tree_attr_state_with_context(
        &self,
        context: &OperationContext,
        mt_state: &Arc<spin::Mutex<kernel_core::syscall::MountTreeState>>,
        attr_set: u64,
        attr_clr: u64,
        propagation: u64,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        recursive: bool,
    ) -> Result<(), FsError> {
        const MOUNT_ATTR_RDONLY: u64 = 0x0000_0001;
        const MOUNT_ATTR_NOSUID: u64 = 0x0000_0002;
        const MOUNT_ATTR_NODEV: u64 = 0x0000_0004;
        const MOUNT_ATTR_NOEXEC: u64 = 0x0000_0008;
        const MOUNT_ATTR__ATIME: u64 = 0x0000_0070;
        const MOUNT_ATTR_NOATIME: u64 = 0x0000_0010;
        const MOUNT_ATTR_STRICTATIME: u64 = 0x0000_0020;
        const MOUNT_ATTR_NODIRATIME: u64 = 0x0000_0080;
        const MOUNT_ATTR_IDMAP: u64 = 0x0010_0000;
        const MOUNT_ATTR_NOSYMFOLLOW: u64 = 0x0020_0000;
        const VALID_ATTR_CLR: u64 = MOUNT_ATTR_RDONLY
            | MOUNT_ATTR_NOSUID
            | MOUNT_ATTR_NODEV
            | MOUNT_ATTR_NOEXEC
            | MOUNT_ATTR__ATIME
            | MOUNT_ATTR_NODIRATIME
            | MOUNT_ATTR_NOSYMFOLLOW;
        const VALID_ATTR_SET: u64 = MOUNT_ATTR_RDONLY
            | MOUNT_ATTR_NOSUID
            | MOUNT_ATTR_NODEV
            | MOUNT_ATTR_NOEXEC
            | MOUNT_ATTR_NOATIME
            | MOUNT_ATTR_STRICTATIME
            | MOUNT_ATTR_NODIRATIME
            | MOUNT_ATTR_IDMAP
            | MOUNT_ATTR_NOSYMFOLLOW;
        const MS_UNBINDABLE: u64 = 1 << 17;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;

        if (attr_set & !VALID_ATTR_SET) != 0 || (attr_clr & !VALID_ATTR_CLR) != 0 {
            return Err(FsError::Invalid);
        }
        let clr_atime = attr_clr & MOUNT_ATTR__ATIME;
        if clr_atime != 0 && clr_atime != MOUNT_ATTR__ATIME {
            return Err(FsError::Invalid);
        }
        let set_atime = attr_set & MOUNT_ATTR__ATIME;
        if set_atime != 0
            && (clr_atime != MOUNT_ATTR__ATIME
                || (set_atime != MOUNT_ATTR_NOATIME && set_atime != MOUNT_ATTR_STRICTATIME))
        {
            return Err(FsError::Invalid);
        }
        if ((attr_set & MOUNT_ATTR_IDMAP) != 0) != idmap.is_some() {
            return Err(FsError::Invalid);
        }
        let new_prop = match propagation {
            0 => None,
            MS_PRIVATE => Some(crate::path::MOUNT_PROP_PRIVATE),
            MS_SLAVE => Some(crate::path::MOUNT_PROP_SLAVE),
            MS_SHARED => Some(crate::path::MOUNT_PROP_SHARED),
            MS_UNBINDABLE => Some(crate::path::MOUNT_PROP_UNBINDABLE),
            _ => return Err(FsError::Invalid),
        };
        Self::authorize_mount_tree_change(context)?;
        let map_attr_to_ms = |bits: u64| -> u64 {
            let mut f = 0u64;
            if (bits & MOUNT_ATTR_RDONLY) != 0 {
                f |= crate::path::MOUNT_FLAG_RDONLY;
            }
            if (bits & MOUNT_ATTR_NOSUID) != 0 {
                f |= crate::path::MOUNT_FLAG_NOSUID;
            }
            if (bits & MOUNT_ATTR_NODEV) != 0 {
                f |= crate::path::MOUNT_FLAG_NODEV;
            }
            if (bits & MOUNT_ATTR_NOEXEC) != 0 {
                f |= crate::path::MOUNT_FLAG_NOEXEC;
            }
            if (bits & MOUNT_ATTR_NOATIME) != 0 {
                f |= crate::path::MOUNT_FLAG_NOATIME;
            }
            if (bits & MOUNT_ATTR_NODIRATIME) != 0 {
                f |= crate::path::MOUNT_FLAG_NODIRATIME;
            }
            if (bits & MOUNT_ATTR_NOSYMFOLLOW) != 0 {
                f |= crate::path::MOUNT_FLAG_NOSYMFOLLOW;
            }
            f
        };
        let ms_set = map_attr_to_ms(attr_set);
        let ms_clr = map_attr_to_ms(attr_clr);

        let mut st = mt_state.lock();
        if st.attached {
            // Once a MountTreeFile has been attached via `move_mount`, it can no
            // longer receive detached idmap/attribute mutations via this descriptor.
            return Err(FsError::Invalid);
        }
        if st.attaching {
            return Err(FsError::Busy);
        }
        if let Some(pinned) = st.pinned_tree.clone() {
            let tree = pinned
                .downcast_ref::<PinnedMountTree>()
                .ok_or(FsError::Invalid)?;
            {
                let mut nodes = tree.nodes.lock();
                if nodes.is_empty() {
                    return Err(FsError::Invalid);
                }
                let target_len = if recursive { nodes.len() } else { 1 };
                // Pre-validate every target node before mutating any node (atomic rollback):
                // enforce MNT_LOCKED flag protection in non-root mount namespaces as well as
                // single-idmap and filesystem supports_idmap() checks.
                for node in &nodes.as_slice()[..target_len] {
                    if node.locked && !context.is_root_mount_ns() && ((node.flags & ms_clr) != 0) {
                        return Err(FsError::Invalid);
                    }
                    if idmap.is_some() && (node.idmap.is_some() || !node.fs.supports_idmap()) {
                        return Err(FsError::Invalid);
                    }
                }
                for node in &mut nodes.as_mut_slice()[..target_len] {
                    node.flags = (node.flags & !ms_clr) | ms_set;
                    if let Some(p) = new_prop {
                        node.propagation = p;
                    }
                    if let Some(ref idm) = idmap {
                        node.idmap = Some(Arc::clone(idm));
                    }
                }
            }
            st.ms_flags = (st.ms_flags & !ms_clr) | ms_set;
            if let Some(p) = new_prop {
                st.propagation = Some(p);
            }
            if let Some(idm) = idmap {
                st.idmap = Some(idm);
            }
            // Pinned nodes already carry the final flags; clear stale attr_override
            // so `attach_mount_tree_at` / `fd_file_handle` do not double-apply or
            // clobber per-node recursive vs non-recursive flags.
            st.attr_override = None;
            return Ok(());
        }

        // Detached `fsmount(432)` descriptor (filesystem not yet instantiated).
        if idmap.is_some() {
            if st.idmap.is_some() || !fs_type_supports_idmap(st.fs_type.as_str()) {
                return Err(FsError::Invalid);
            }
        }
        st.ms_flags = (st.ms_flags & !ms_clr) | ms_set;
        if let Some(p) = new_prop {
            st.propagation = Some(p);
        }
        if let Some(idm) = idmap {
            st.idmap = Some(idm);
        }
        Ok(())
    }

    /// `mount_setattr(442)` - update per-mount flags, propagation, and (for
    /// detached mounts) `MOUNT_ATTR_IDMAP`.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_setattr_at(
        &self,
        dirfd: i32,
        name: Option<&str>,
        at_flags: u32,
        attr_set: u64,
        attr_clr: u64,
        propagation: u64,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        recursive: bool,
    ) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        self.mount_setattr_at_with_context(
            &context,
            dirfd,
            name,
            at_flags,
            attr_set,
            attr_clr,
            propagation,
            idmap,
            recursive,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mount_setattr_at_with_context(
        &self,
        context: &OperationContext,
        dirfd: i32,
        name: Option<&str>,
        at_flags: u32,
        attr_set: u64,
        attr_clr: u64,
        propagation: u64,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        recursive: bool,
    ) -> Result<(), FsError> {
        const AT_SYMLINK_NOFOLLOW_U32: u32 = 0x100;
        const AT_EMPTY_PATH_U32: u32 = 0x1000;
        const MOUNT_ATTR_RDONLY: u64 = 0x0000_0001;
        const MOUNT_ATTR_NOSUID: u64 = 0x0000_0002;
        const MOUNT_ATTR_NODEV: u64 = 0x0000_0004;
        const MOUNT_ATTR_NOEXEC: u64 = 0x0000_0008;
        const MOUNT_ATTR__ATIME: u64 = 0x0000_0070;
        const MOUNT_ATTR_NOATIME: u64 = 0x0000_0010;
        const MOUNT_ATTR_STRICTATIME: u64 = 0x0000_0020;
        const MOUNT_ATTR_NODIRATIME: u64 = 0x0000_0080;
        const MOUNT_ATTR_IDMAP: u64 = 0x0010_0000;
        const MOUNT_ATTR_NOSYMFOLLOW: u64 = 0x0020_0000;
        const VALID_ATTR_CLR: u64 = MOUNT_ATTR_RDONLY
            | MOUNT_ATTR_NOSUID
            | MOUNT_ATTR_NODEV
            | MOUNT_ATTR_NOEXEC
            | MOUNT_ATTR__ATIME
            | MOUNT_ATTR_NODIRATIME
            | MOUNT_ATTR_NOSYMFOLLOW;
        const VALID_ATTR_SET: u64 = MOUNT_ATTR_RDONLY
            | MOUNT_ATTR_NOSUID
            | MOUNT_ATTR_NODEV
            | MOUNT_ATTR_NOEXEC
            | MOUNT_ATTR_NOATIME
            | MOUNT_ATTR_STRICTATIME
            | MOUNT_ATTR_NODIRATIME
            | MOUNT_ATTR_IDMAP
            | MOUNT_ATTR_NOSYMFOLLOW;
        const MS_UNBINDABLE: u64 = 1 << 17;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;

        if (attr_set & !VALID_ATTR_SET) != 0 || (attr_clr & !VALID_ATTR_CLR) != 0 {
            return Err(FsError::Invalid);
        }
        let clr_atime = attr_clr & MOUNT_ATTR__ATIME;
        if clr_atime != 0 && clr_atime != MOUNT_ATTR__ATIME {
            return Err(FsError::Invalid);
        }
        let set_atime = attr_set & MOUNT_ATTR__ATIME;
        if set_atime != 0
            && (clr_atime != MOUNT_ATTR__ATIME
                || (set_atime != MOUNT_ATTR_NOATIME && set_atime != MOUNT_ATTR_STRICTATIME))
        {
            return Err(FsError::Invalid);
        }
        if ((attr_set & MOUNT_ATTR_IDMAP) != 0) != idmap.is_some() {
            return Err(FsError::Invalid);
        }
        let new_prop = match propagation {
            0 => None,
            MS_PRIVATE => Some(crate::path::MOUNT_PROP_PRIVATE),
            MS_SLAVE => Some(crate::path::MOUNT_PROP_SLAVE),
            MS_SHARED => Some(crate::path::MOUNT_PROP_SHARED),
            MS_UNBINDABLE => Some(crate::path::MOUNT_PROP_UNBINDABLE),
            _ => return Err(FsError::Invalid),
        };
        Self::authorize_mount_tree_change(context)?;
        let follow = (at_flags & AT_SYMLINK_NOFOLLOW_U32) == 0;
        let empty_path = (at_flags & AT_EMPTY_PATH_U32) != 0;
        let path_str = name.unwrap_or("");

        // Detached `MountTreeFile` FD (from `open_tree(OPEN_TREE_CLONE)` or `fsmount(432)`):
        // supports `MOUNT_ATTR_IDMAP` before attachment via `move_mount(429)`.
        if empty_path && path_str.is_empty() && dirfd >= 0 {
            let detached_state = context
                .with_process(|process| {
                    let proc = process.lock();
                    proc.get_fd(dirfd).and_then(|desc| {
                        desc.as_any()
                            .downcast_ref::<kernel_core::syscall::MountTreeFile>()
                            .map(|mt| Arc::clone(&mt.state))
                    })
                })
                .flatten();
            if let Some(mt_state) = detached_state {
                return self.apply_mount_tree_attr_state_with_context(
                    context,
                    &mt_state,
                    attr_set,
                    attr_clr,
                    propagation,
                    idmap,
                    recursive,
                );
            }
        }

        // Linux `mount_setattr(2)`: `MOUNT_ATTR_IDMAP` is strictly forbidden on
        // already-attached mounts (`EINVAL`).
        if idmap.is_some() {
            return Err(FsError::Invalid);
        }

        let base_handle = Self::target_base_handle(context, dirfd, path_str, empty_path)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let (pre_resolved, pre_blocking) = self.observe_locks(context, |locks| {
            let r = Self::resolve_target_in_locks(
                context,
                locks,
                dirfd,
                base_handle.as_ref(),
                path_str,
                final_link,
                empty_path,
            )?;
            let blocking = locks.touched_blocking() || r.mount.fs.is_userspace_blocking();
            Ok((r, blocking))
        })?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let _topology = topology::write();
        let view = table.view.read();
        context.revalidate()?;
        let resolved = if pre_blocking {
            view.canonical_same_mount(&pre_resolved)?
        } else {
            Self::resolve_target_in_view(
                context,
                &view,
                dirfd,
                base_handle.as_ref(),
                path_str,
                final_link,
                empty_path,
            )?
        };
        let map_attr_to_ms = |bits: u64| -> u64 {
            let mut f = 0u64;
            if (bits & MOUNT_ATTR_RDONLY) != 0 {
                f |= crate::path::MOUNT_FLAG_RDONLY;
            }
            if (bits & MOUNT_ATTR_NOSUID) != 0 {
                f |= crate::path::MOUNT_FLAG_NOSUID;
            }
            if (bits & MOUNT_ATTR_NODEV) != 0 {
                f |= crate::path::MOUNT_FLAG_NODEV;
            }
            if (bits & MOUNT_ATTR_NOEXEC) != 0 {
                f |= crate::path::MOUNT_FLAG_NOEXEC;
            }
            if (bits & MOUNT_ATTR_NOATIME) != 0 {
                f |= crate::path::MOUNT_FLAG_NOATIME;
            }
            if (bits & MOUNT_ATTR_NODIRATIME) != 0 {
                f |= crate::path::MOUNT_FLAG_NODIRATIME;
            }
            if (bits & MOUNT_ATTR_NOSYMFOLLOW) != 0 {
                f |= crate::path::MOUNT_FLAG_NOSYMFOLLOW;
            }
            f
        };
        let ms_set = map_attr_to_ms(attr_set);
        let ms_clr = map_attr_to_ms(attr_clr);
        let target_ids = if recursive {
            Self::collect_mount_subtree_ids(&view.mounts, resolved.mount.id)
                .map_err(|_| FsError::NoMem)?
        } else {
            let mut single: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
            single
                .try_push(resolved.mount.id)
                .map_err(|_| FsError::NoMem)?;
            single
        };
        // Save previous (mid, flags, propagation) before each mutation so any
        // failure partway through a recursive subtree rolls back atomically.
        let mut applied: mm::AdmittedVec<(u64, u64, u32)> =
            mm::AdmittedVec::new(mm::HeapClass::Vfs);
        applied
            .try_reserve(target_ids.len())
            .map_err(|_| FsError::NoMem)?;
        for &mid in target_ids.as_slice() {
            if let Some(m) = view.mounts.get(&mid) {
                let old_flags = m.flags();
                let old_prop = m.propagation();
                // Linux `MNT_LOCKED`: clearing any currently set locked flag in
                // a non-root mount namespace is forbidden (`EINVAL`).
                if m.is_locked() && !context.is_root_mount_ns() && ((old_flags & ms_clr) != 0) {
                    for &(prev_id, prev_flags, prev_prop) in applied.as_slice().iter().rev() {
                        if let Some(pm) = view.mounts.get(&prev_id) {
                            let _ = pm.try_set_flags(prev_flags, true);
                            pm.set_propagation(prev_prop);
                        }
                    }
                    return Err(FsError::Invalid);
                }
                let updated = (old_flags & !ms_clr) | ms_set;
                if let Err(err) = m.try_set_flags(updated, true) {
                    for &(prev_id, prev_flags, prev_prop) in applied.as_slice().iter().rev() {
                        if let Some(pm) = view.mounts.get(&prev_id) {
                            let _ = pm.try_set_flags(prev_flags, true);
                            pm.set_propagation(prev_prop);
                        }
                    }
                    return Err(err);
                }
                if let Some(p) = new_prop {
                    m.set_propagation(p);
                }
                let _ = applied.try_push((mid, old_flags, old_prop));
            }
        }
        Ok(())
    }

    /// `listmount(458)` - enumerate mount IDs in caller's mount namespace.
    pub fn listmount_ns(
        &self,
        mnt_id: u64,
        last_mnt_id: u64,
        reverse: bool,
        out: &mut [u64],
    ) -> Result<usize, FsError> {
        const LSMT_ROOT: u64 = u64::MAX;

        // Fast path: caller is in the root mount namespace with no pending slow events.
        if let Some(slot) = kernel_core::process::try_current_fast_leaf_slot() {
            if slot.root_abs_fast() {
                let event_seq = slot.event_seq;
                if slot.verify_seqlock() {
                    if let Some(table) = self.root_mount_table.get() {
                        let _topology = topology::read();
                        let view = table.view.read();
                        if kernel_core::process::syscall_slow_event_seq() == event_seq {
                            let target_parent = if mnt_id == LSMT_ROOT {
                                view.root.ok_or(FsError::NotFound)?
                            } else {
                                if !view.mounts.contains_key(&mnt_id) {
                                    return Err(FsError::NotFound);
                                }
                                mnt_id
                            };
                            let mut written = 0usize;
                            if !reverse {
                                for (&id, m) in view.mounts.iter() {
                                    if mnt_id != LSMT_ROOT
                                        && !(m.parent_id == target_parent && id != target_parent)
                                    {
                                        continue;
                                    }
                                    if last_mnt_id != 0 && id <= last_mnt_id {
                                        continue;
                                    }
                                    if written >= out.len() {
                                        break;
                                    }
                                    out[written] = id;
                                    written += 1;
                                }
                            } else {
                                for (&id, m) in view.mounts.iter().rev() {
                                    if mnt_id != LSMT_ROOT
                                        && !(m.parent_id == target_parent && id != target_parent)
                                    {
                                        continue;
                                    }
                                    if last_mnt_id != 0 && id >= last_mnt_id {
                                        continue;
                                    }
                                    if written >= out.len() {
                                        break;
                                    }
                                    out[written] = id;
                                    written += 1;
                                }
                            }
                            return Ok(written);
                        }
                    }
                }
            }
        }

        let context = OperationContext::current()?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let _topology = topology::read();
        let view = table.view.read();
        context.revalidate()?;

        let target_parent = if mnt_id == LSMT_ROOT {
            view.root.ok_or(FsError::NotFound)?
        } else {
            if !view.mounts.contains_key(&mnt_id) {
                return Err(FsError::NotFound);
            }
            mnt_id
        };

        let mut ids: mm::AdmittedVec<u64> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        for (&id, m) in view.mounts.iter() {
            let include = if mnt_id == LSMT_ROOT {
                true
            } else {
                m.parent_id == target_parent && id != target_parent
            };
            if include {
                ids.try_push(id).map_err(|_| FsError::NoMem)?;
            }
        }
        if reverse {
            ids.as_mut_slice().reverse();
        }
        let mut written = 0usize;
        for &id in ids.as_slice() {
            if last_mnt_id != 0 {
                if reverse {
                    if id >= last_mnt_id {
                        continue;
                    }
                } else if id <= last_mnt_id {
                    continue;
                }
            }
            if written >= out.len() {
                break;
            }
            out[written] = id;
            written += 1;
        }
        Ok(written)
    }

    /// `statmount(457)` - populate Linux 512-byte `struct statmount` header
    /// plus trailing NUL-terminated string buffer for `mnt_id` in caller's namespace.
    pub fn statmount_ns(
        &self,
        mnt_id: u64,
        req_mask: u64,
        out: &mut [u8],
    ) -> Result<usize, kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;
        const STATMOUNT_HDR_SIZE: usize = 512;
        const STATMOUNT_SB_BASIC: u64 = 0x0000_0001;
        const STATMOUNT_MNT_BASIC: u64 = 0x0000_0002;
        const STATMOUNT_MNT_ROOT: u64 = 0x0000_0008;
        const STATMOUNT_MNT_POINT: u64 = 0x0000_0010;
        const STATMOUNT_FS_TYPE: u64 = 0x0000_0020;
        const STATMOUNT_MNT_NS_ID: u64 = 0x0000_0040;
        const STATMOUNT_SB_SOURCE: u64 = 0x0000_0200;
        const STATMOUNT_SUPPORTED_MASK: u64 = 0x0000_1000;
        const SUPPORTED: u64 = STATMOUNT_SB_BASIC
            | STATMOUNT_MNT_BASIC
            | STATMOUNT_MNT_ROOT
            | STATMOUNT_MNT_POINT
            | STATMOUNT_FS_TYPE
            | STATMOUNT_MNT_NS_ID
            | STATMOUNT_SB_SOURCE
            | STATMOUNT_SUPPORTED_MASK;

        if out.len() < STATMOUNT_HDR_SIZE {
            return Err(SyscallError::EINVAL);
        }

        // Fast path: caller is in the root mount namespace and does not request
        // mountpoint path reconstruction (zero `OperationContext`, zero heap allocs).
        if (req_mask & STATMOUNT_MNT_POINT) == 0 {
            if let Some(slot) = kernel_core::process::try_current_fast_leaf_slot() {
                if slot.root_abs_fast() {
                    let event_seq = slot.event_seq;
                    if slot.verify_seqlock() {
                        if let Some(table) = self.root_mount_table.get() {
                            let _topology = topology::read();
                            let view = table.view.read();
                            if kernel_core::process::syscall_slow_event_seq() == event_seq {
                                let resolved_id = if mnt_id == u64::MAX {
                                    view.root.ok_or(SyscallError::ENOENT)?
                                } else {
                                    mnt_id
                                };
                                let mount =
                                    view.mounts.get(&resolved_id).ok_or(SyscallError::ENOENT)?;
                                let fs_type = mount.fs.fs_type();
                                let sb_source = mount
                                    .state
                                    .source
                                    .as_ref()
                                    .map(|s| s.as_str())
                                    .unwrap_or(fs_type);
                                out[..STATMOUNT_HDR_SIZE].fill(0);
                                let mut str_cursor = 0usize;
                                let append_str =
                                    |buf: &mut [u8],
                                     cursor: &mut usize,
                                     s: &str|
                                     -> Result<u32, SyscallError> {
                                        let bytes = s.as_bytes();
                                        let need = bytes
                                            .len()
                                            .checked_add(1)
                                            .ok_or(SyscallError::ENOMEM)?;
                                        let start = STATMOUNT_HDR_SIZE + *cursor;
                                        if start.checked_add(need).is_none_or(|e| e > buf.len()) {
                                            return Err(SyscallError::EOVERFLOW);
                                        }
                                        buf[start..start + bytes.len()].copy_from_slice(bytes);
                                        buf[start + bytes.len()] = 0;
                                        let off = *cursor as u32;
                                        *cursor += need;
                                        Ok(off)
                                    };
                                let mut got_mask = 0u64;
                                if (req_mask & STATMOUNT_SB_BASIC) != 0 {
                                    got_mask |= STATMOUNT_SB_BASIC;
                                    let magic: u64 = match fs_type {
                                        "ramfs" => 0x8584_58f6,
                                        "tmpfs" => 0x0102_1994,
                                        "hugetlbfs" => 0x9584_58f6,
                                        "ext2" | "ext4" => 0xef53,
                                        "vfat" | "fat32" | "msdos" => 0x4d44,
                                        "squashfs" => u64::from(crate::squashfs::SQUASHFS_MAGIC),
                                        "iso9660" => u64::from(crate::iso9660::ISO9660_MAGIC),
                                        "fuse" | "fuseblk" | "virtiofs" => 0x6573_5546,
                                        "proc" | "procfs" => 0x9fa0,
                                        "overlay" => 0x794c_7630,
                                        "sysfs" => 0x6265_6572,
                                        "cgroup2" => 0x6367_7270,
                                        "bpf" => crate::bpffs::BPF_FS_MAGIC,
                                        "tracefs" => 0x7472_6163,
                                        _ => 0x0102_1994,
                                    };
                                    let sb_flags: u32 = if mount.is_readonly() { 1 } else { 0 };
                                    out[24..32].copy_from_slice(&magic.to_ne_bytes());
                                    out[32..36].copy_from_slice(&sb_flags.to_ne_bytes());
                                }
                                if (req_mask & STATMOUNT_MNT_BASIC) != 0 {
                                    got_mask |= STATMOUNT_MNT_BASIC;
                                    let parent_id = if mount.parent_id == 0 {
                                        mount.id
                                    } else {
                                        mount.parent_id
                                    };
                                    let mflags = mount.flags();
                                    let mut mnt_attr = 0u64;
                                    if (mflags & crate::path::MOUNT_FLAG_RDONLY) != 0 {
                                        mnt_attr |= 0x1;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NOSUID) != 0 {
                                        mnt_attr |= 0x2;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NODEV) != 0 {
                                        mnt_attr |= 0x4;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NOEXEC) != 0 {
                                        mnt_attr |= 0x8;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NOATIME) != 0 {
                                        mnt_attr |= 0x10;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NODIRATIME) != 0 {
                                        mnt_attr |= 0x80;
                                    }
                                    if (mflags & crate::path::MOUNT_FLAG_NOSYMFOLLOW) != 0 {
                                        mnt_attr |= 0x0020_0000;
                                    }
                                    if mount.is_idmapped() {
                                        mnt_attr |= 0x0010_0000; // MOUNT_ATTR_IDMAP
                                    }
                                    let prop_flag: u64 = match mount
                                        .state
                                        .propagation
                                        .load(core::sync::atomic::Ordering::Acquire)
                                    {
                                        crate::path::MOUNT_PROP_UNBINDABLE => 1u64 << 17,
                                        crate::path::MOUNT_PROP_SLAVE => 1u64 << 19,
                                        crate::path::MOUNT_PROP_SHARED => 1u64 << 20,
                                        _ => 1u64 << 18,
                                    };
                                    out[40..48].copy_from_slice(&mount.id.to_ne_bytes());
                                    out[48..56].copy_from_slice(&parent_id.to_ne_bytes());
                                    out[56..60].copy_from_slice(&(mount.id as u32).to_ne_bytes());
                                    out[60..64].copy_from_slice(&(parent_id as u32).to_ne_bytes());
                                    out[64..72].copy_from_slice(&mnt_attr.to_ne_bytes());
                                    out[72..80].copy_from_slice(&prop_flag.to_ne_bytes());
                                }
                                if (req_mask & STATMOUNT_FS_TYPE) != 0 {
                                    let off = append_str(out, &mut str_cursor, fs_type)?;
                                    out[36..40].copy_from_slice(&off.to_ne_bytes());
                                    got_mask |= STATMOUNT_FS_TYPE;
                                }
                                if (req_mask & STATMOUNT_MNT_ROOT) != 0 {
                                    let off = append_str(out, &mut str_cursor, "/")?;
                                    out[104..108].copy_from_slice(&off.to_ne_bytes());
                                    got_mask |= STATMOUNT_MNT_ROOT;
                                }
                                if (req_mask & STATMOUNT_MNT_NS_ID) != 0 {
                                    let ns_id =
                                        kernel_core::mount_namespace::ROOT_MNT_NAMESPACE.id().raw();
                                    out[112..120].copy_from_slice(&ns_id.to_ne_bytes());
                                    got_mask |= STATMOUNT_MNT_NS_ID;
                                }
                                if (req_mask & STATMOUNT_SB_SOURCE) != 0 {
                                    let off = append_str(out, &mut str_cursor, sb_source)?;
                                    out[124..128].copy_from_slice(&off.to_ne_bytes());
                                    got_mask |= STATMOUNT_SB_SOURCE;
                                }
                                if (req_mask & STATMOUNT_SUPPORTED_MASK) != 0 {
                                    out[144..152].copy_from_slice(&SUPPORTED.to_ne_bytes());
                                    got_mask |= STATMOUNT_SUPPORTED_MASK;
                                }
                                let total_size = STATMOUNT_HDR_SIZE + str_cursor;
                                out[0..4].copy_from_slice(&(total_size as u32).to_ne_bytes());
                                out[8..16].copy_from_slice(&got_mask.to_ne_bytes());
                                return Ok(total_size);
                            }
                        }
                    }
                }
            }
        }

        let context = OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
        let table = self
            .ensure_namespace_table(context.mount_namespace())
            .map_err(crate::manager::fs_error_to_syscall)?;
        let mut locks = path::ViewLock::new_releasable(&table);
        context
            .revalidate()
            .map_err(crate::manager::fs_error_to_syscall)?;

        let (mount, root_path, view_epoch) = {
            let view = locks.view();
            let resolved_id = if mnt_id == u64::MAX {
                view.root.ok_or(SyscallError::ENOENT)?
            } else {
                mnt_id
            };
            let mount = view
                .mounts
                .get(&resolved_id)
                .ok_or(SyscallError::ENOENT)?
                .clone();
            let root_path = path::handle_path(&context.fs.root, view)
                .map_err(crate::manager::fs_error_to_syscall)?;
            (mount, root_path, view.epoch)
        };
        let fs_type = mount.fs.fs_type();
        let sb_source = mount
            .state
            .source
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or(fs_type);
        let mut mnt_point = mm::AdmittedString::new(mm::HeapClass::Vfs);
        {
            let mut cur = mount.root(view_epoch);
            let mut parts: mm::AdmittedVec<mm::AdmittedString> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            for _ in 0..256 {
                if cur.same(&root_path) {
                    break;
                }
                let Ok(Some((up, comp, _))) =
                    path::parent_with_locks(&cur, &root_path, &mut locks, true, false)
                else {
                    break;
                };
                if !comp.is_empty() {
                    let s = mm::AdmittedString::try_from_str(mm::HeapClass::Vfs, &comp)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    parts.try_push(s).map_err(|_| SyscallError::ENOMEM)?;
                }
                if up.same(&cur) {
                    break;
                }
                cur = up;
            }
            if parts.is_empty() {
                mnt_point
                    .try_push_str("/")
                    .map_err(|_| SyscallError::ENOMEM)?;
            } else {
                for p in parts.as_slice().iter().rev() {
                    mnt_point
                        .try_push_str("/")
                        .map_err(|_| SyscallError::ENOMEM)?;
                    mnt_point
                        .try_push_str(p.as_str())
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
        }

        out[..STATMOUNT_HDR_SIZE].fill(0);
        let mut str_cursor = 0usize;
        let append_str =
            |buf: &mut [u8], cursor: &mut usize, s: &str| -> Result<u32, SyscallError> {
                let bytes = s.as_bytes();
                let need = bytes.len().checked_add(1).ok_or(SyscallError::ENOMEM)?;
                let start = STATMOUNT_HDR_SIZE + *cursor;
                if start.checked_add(need).is_none_or(|e| e > buf.len()) {
                    return Err(SyscallError::EOVERFLOW);
                }
                buf[start..start + bytes.len()].copy_from_slice(bytes);
                buf[start + bytes.len()] = 0;
                let off = *cursor as u32;
                *cursor += need;
                Ok(off)
            };

        let mut got_mask = 0u64;
        if (req_mask & STATMOUNT_SB_BASIC) != 0 {
            got_mask |= STATMOUNT_SB_BASIC;
            let magic: u64 = match fs_type {
                "ramfs" => 0x8584_58f6,
                "tmpfs" => 0x0102_1994,
                "hugetlbfs" => 0x9584_58f6,
                "ext2" | "ext4" => 0xef53,
                "vfat" | "fat32" | "msdos" => 0x4d44,
                "squashfs" => u64::from(crate::squashfs::SQUASHFS_MAGIC),
                "iso9660" => u64::from(crate::iso9660::ISO9660_MAGIC),
                "fuse" | "fuseblk" => 0x6573_5546,
                "proc" | "procfs" => 0x9fa0,
                "overlay" => 0x794c_7630,
                "sysfs" => 0x6265_6572,
                "cgroup2" => 0x6367_7270,
                "bpf" => crate::bpffs::BPF_FS_MAGIC,
                "tracefs" => 0x7472_6163,
                _ => 0x0102_1994,
            };
            let sb_flags: u32 = if mount.is_readonly() { 1 } else { 0 };
            out[24..32].copy_from_slice(&magic.to_ne_bytes());
            out[32..36].copy_from_slice(&sb_flags.to_ne_bytes());
        }
        if (req_mask & STATMOUNT_MNT_BASIC) != 0 {
            got_mask |= STATMOUNT_MNT_BASIC;
            let parent_id = if mount.parent_id == 0 {
                mount.id
            } else {
                mount.parent_id
            };
            let mflags = mount.flags();
            let mut mnt_attr = 0u64;
            if (mflags & crate::path::MOUNT_FLAG_RDONLY) != 0 {
                mnt_attr |= 0x1;
            }
            if (mflags & crate::path::MOUNT_FLAG_NOSUID) != 0 {
                mnt_attr |= 0x2;
            }
            if (mflags & crate::path::MOUNT_FLAG_NODEV) != 0 {
                mnt_attr |= 0x4;
            }
            if (mflags & crate::path::MOUNT_FLAG_NOEXEC) != 0 {
                mnt_attr |= 0x8;
            }
            if (mflags & crate::path::MOUNT_FLAG_NOATIME) != 0 {
                mnt_attr |= 0x10;
            }
            if (mflags & crate::path::MOUNT_FLAG_NODIRATIME) != 0 {
                mnt_attr |= 0x80;
            }
            if (mflags & crate::path::MOUNT_FLAG_NOSYMFOLLOW) != 0 {
                mnt_attr |= 0x0020_0000;
            }
            if mount.is_idmapped() {
                mnt_attr |= 0x0010_0000; // MOUNT_ATTR_IDMAP
            }
            let prop_flag: u64 = match mount
                .state
                .propagation
                .load(core::sync::atomic::Ordering::Acquire)
            {
                crate::path::MOUNT_PROP_UNBINDABLE => 1u64 << 17,
                crate::path::MOUNT_PROP_SLAVE => 1u64 << 19,
                crate::path::MOUNT_PROP_SHARED => 1u64 << 20,
                _ => 1u64 << 18, // MS_PRIVATE
            };
            out[40..48].copy_from_slice(&mount.id.to_ne_bytes());
            out[48..56].copy_from_slice(&parent_id.to_ne_bytes());
            out[56..60].copy_from_slice(&(mount.id as u32).to_ne_bytes());
            out[60..64].copy_from_slice(&(parent_id as u32).to_ne_bytes());
            out[64..72].copy_from_slice(&mnt_attr.to_ne_bytes());
            out[72..80].copy_from_slice(&prop_flag.to_ne_bytes());
        }
        if (req_mask & STATMOUNT_FS_TYPE) != 0 {
            let off = append_str(out, &mut str_cursor, fs_type)?;
            out[36..40].copy_from_slice(&off.to_ne_bytes());
            got_mask |= STATMOUNT_FS_TYPE;
        }
        if (req_mask & STATMOUNT_MNT_ROOT) != 0 {
            let off = append_str(out, &mut str_cursor, "/")?;
            out[104..108].copy_from_slice(&off.to_ne_bytes());
            got_mask |= STATMOUNT_MNT_ROOT;
        }
        if (req_mask & STATMOUNT_MNT_POINT) != 0 {
            let off = append_str(out, &mut str_cursor, mnt_point.as_str())?;
            out[108..112].copy_from_slice(&off.to_ne_bytes());
            got_mask |= STATMOUNT_MNT_POINT;
        }
        if (req_mask & STATMOUNT_MNT_NS_ID) != 0 {
            let ns_id = context.mount_namespace().id().raw();
            out[112..120].copy_from_slice(&ns_id.to_ne_bytes());
            got_mask |= STATMOUNT_MNT_NS_ID;
        }
        if (req_mask & STATMOUNT_SB_SOURCE) != 0 {
            let off = append_str(out, &mut str_cursor, sb_source)?;
            out[124..128].copy_from_slice(&off.to_ne_bytes());
            got_mask |= STATMOUNT_SB_SOURCE;
        }
        if (req_mask & STATMOUNT_SUPPORTED_MASK) != 0 {
            out[144..152].copy_from_slice(&SUPPORTED.to_ne_bytes());
            got_mask |= STATMOUNT_SUPPORTED_MASK;
        }

        let total_size = STATMOUNT_HDR_SIZE + str_cursor;
        out[0..4].copy_from_slice(&(total_size as u32).to_ne_bytes());
        out[8..16].copy_from_slice(&got_mask.to_ne_bytes());
        Ok(total_size)
    }

    /// `file_getattr(468)` - get extended fsxattr attributes on an inode.
    pub fn file_getattr_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: u32,
    ) -> Result<kernel_core::syscall::VfsFileAttr, kernel_core::syscall::SyscallError> {
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;
        if let Some((fs_id, ino, _, _, _, _, _, _, _, _)) = self
            .try_resolve_xattr_target_fast(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?
        {
            return Ok(crate::xattr::store_file_getattr(fs_id, ino));
        }
        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 4)
                .map_err(|_| kernel_core::syscall::SyscallError::EACCES)?;
        }
        Ok(crate::xattr::store_file_getattr(
            resolved.inode.fs_id(),
            stat.ino,
        ))
    }

    /// `file_setattr(469)` - set extended fsxattr attributes on an inode.
    pub fn file_setattr_at(
        &self,
        dirfd: i32,
        path: Option<&str>,
        at_flags: u32,
        attr: &kernel_core::syscall::VfsFileAttr,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;
        let follow = (at_flags & 0x100) == 0;
        let empty_path = (at_flags & 0x1000) != 0;
        let (resolved, stat, context) = self
            .resolve_xattr_or_watch_target(dirfd, path, follow, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        if resolved.mount.is_readonly() {
            return Err(SyscallError::EROFS);
        }
        const CAP_FOWNER: u32 = 3;
        let has_fowner = context.has_cap_wrt_inode(&resolved.mount, stat.uid, stat.gid, CAP_FOWNER);
        let vfsuid = resolved.mount.map_uid_from_fs(stat.uid);
        if !has_fowner && (vfsuid.is_none() || context.fsuid != vfsuid) {
            return Err(SyscallError::EPERM);
        }
        if !lsm::is_permissive_noop() {
            lsm::hook_file_permission(&context.subject, stat.ino, 2)
                .map_err(|_| SyscallError::EACCES)?;
        }
        // Fail closed on inode flags or extent-size hints that the underlying
        // filesystem does not enforce (e.g. FS_XFLAG_IMMUTABLE / FS_XFLAG_APPEND)
        // so callers never receive false success for unenforced protections.
        if attr.fa_xflags != 0 || attr.fa_extsize != 0 || attr.fa_cowextsize != 0 {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if !resolved.mount.fs.supports_in_memory_xattr() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        crate::xattr::store_file_setattr(resolved.inode.fs_id(), stat.ino, *attr)
    }

    /// Capture a pinned detached mount tree snapshot at `open_tree(OPEN_TREE_CLONE)` time.
    ///
    /// Pins the resolved mount (and, when `recursive` is true, its descendants
    /// and their exact mountpoint inodes) so subsequent renames at the source
    /// path cannot retarget `move_mount`.
    pub fn clone_mount_tree_at(
        &self,
        dirfd: i32,
        name: Option<&str>,
        follow: bool,
        empty_path: bool,
        recursive: bool,
    ) -> Result<Arc<dyn core::any::Any + Send + Sync>, kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;

        let context = OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
        Self::authorize_mount_tree_change(&context).map_err(crate::manager::fs_error_to_syscall)?;
        let path_str = name.unwrap_or("");
        let base_handle = Self::target_base_handle(&context, dirfd, path_str, empty_path)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        self.observe_locks(&context, |locks| {
            let resolved = Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                path_str,
                final_link,
                empty_path,
            )?;
            let view = locks.view();
            if !view
                .mounts
                .get(&resolved.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &resolved.mount))
            {
                return Err(FsError::Invalid);
            }
            if resolved.inode.ino() != resolved.mount.root_inode().ino() {
                return Err(FsError::NotSupported);
            }
            if resolved.mount.is_unbindable() {
                return Err(FsError::Invalid);
            }

            let mut nodes: mm::AdmittedVec<PinnedMountNode> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            let mut id_to_idx: mm::AdmittedVec<(u64, usize)> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);

            let push_node = |nodes: &mut mm::AdmittedVec<PinnedMountNode>,
                             id_to_idx: &mut mm::AdmittedVec<(u64, usize)>,
                             m: &Arc<Mount>,
                             parent_idx: Option<usize>|
             -> Result<(), FsError> {
                let idx = nodes.len();
                nodes
                    .try_push(PinnedMountNode {
                        parent_idx,
                        covered_inode: if parent_idx.is_some() {
                            m.covered.clone()
                        } else {
                            None
                        },
                        fs: m.fs.clone(),
                        root_inode: m.root_inode(),
                        fs_state: Arc::clone(&m.state.fs_state),
                        source: m.state.source.clone(),
                        flags: m.flags(),
                        propagation: m.propagation(),
                        locked: m.is_locked(),
                        idmap: m.state.idmap.clone(),
                    })
                    .map_err(|_| FsError::NoMem)?;
                id_to_idx
                    .try_push((m.id, idx))
                    .map_err(|_| FsError::NoMem)?;
                Ok(())
            };

            push_node(&mut nodes, &mut id_to_idx, &resolved.mount, None)?;

            if recursive {
                let subtree_ids = Self::collect_mount_subtree_ids(&view.mounts, resolved.mount.id)
                    .map_err(|_| FsError::NoMem)?;
                for &mid in subtree_ids.as_slice().iter().skip(1) {
                    let Some(m) = view.mounts.get(&mid) else {
                        continue;
                    };
                    if m.is_unbindable() {
                        continue;
                    }
                    let Some(&(_, p_idx)) = id_to_idx
                        .as_slice()
                        .iter()
                        .find(|&&(id, _)| id == m.parent_id)
                    else {
                        continue;
                    };
                    if m.covered.is_some() {
                        push_node(&mut nodes, &mut id_to_idx, m, Some(p_idx))?;
                    }
                }
            }

            let tree = Arc::try_new(PinnedMountTree {
                nodes: Mutex::new(nodes),
            })
            .map_err(|_| FsError::NoMem)?;
            Ok(tree as Arc<dyn core::any::Any + Send + Sync>)
        })
        .map_err(crate::manager::fs_error_to_syscall)
    }

    /// Attach a pinned detached mount tree (from `open_tree(OPEN_TREE_CLONE)`)
    /// onto `(to_dfd, to_path)`.
    pub fn attach_mount_tree_at(
        &self,
        pinned: &Arc<dyn core::any::Any + Send + Sync>,
        to_dfd: i32,
        to_path: Option<&str>,
        to_follow: bool,
        to_empty: bool,
        attr_override: Option<(u64, u64)>,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;

        let tree = pinned
            .downcast_ref::<PinnedMountTree>()
            .ok_or(SyscallError::EINVAL)?;
        let (node_count, root_is_dir) = {
            let nodes = tree.nodes.lock();
            let Some(root_node) = nodes.as_slice().first() else {
                return Err(SyscallError::EINVAL);
            };
            (nodes.len(), root_node.root_inode.is_dir())
        };
        let context = OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
        Self::authorize_mount_tree_change(&context).map_err(crate::manager::fs_error_to_syscall)?;
        let path_str = to_path.unwrap_or("");
        let base_handle = Self::target_base_handle(&context, to_dfd, path_str, to_empty)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let final_link = if to_follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let (pre_target, target_blocking) = self
            .observe_locks(&context, |locks| {
                let r = Self::resolve_target_in_locks(
                    &context,
                    locks,
                    to_dfd,
                    base_handle.as_ref(),
                    path_str,
                    final_link,
                    to_empty,
                )?;
                let blocking = locks.touched_blocking() || r.mount.fs.is_userspace_blocking();
                Ok((r, blocking))
            })
            .map_err(crate::manager::fs_error_to_syscall)?;
        let table = self
            .ensure_namespace_table(context.mount_namespace())
            .map_err(crate::manager::fs_error_to_syscall)?;
        let retirement = self
            .retirement()
            .map_err(crate::manager::fs_error_to_syscall)?;
        let topology = topology::write();
        let mutation = topology.context(&context);
        mutation
            .defer(&retirement)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let mut view = table.write_view();
        context
            .revalidate()
            .map_err(crate::manager::fs_error_to_syscall)?;

        let target = if target_blocking {
            view.canonical_same_mount(&pre_target)
                .map_err(crate::manager::fs_error_to_syscall)?
        } else {
            Self::resolve_target_in_view(
                &context,
                &view,
                to_dfd,
                base_handle.as_ref(),
                path_str,
                final_link,
                to_empty,
            )
            .map_err(crate::manager::fs_error_to_syscall)?
        };

        if view.mounts.len().saturating_add(node_count) > crate::mount_namespace::MAX_MOUNTS_PER_NS
        {
            return Err(SyscallError::ENOMEM);
        }
        if !view
            .mounts
            .get(&target.mount.id)
            .is_some_and(|m| Arc::ptr_eq(m, &target.mount))
        {
            return Err(SyscallError::EINVAL);
        }
        if root_is_dir != target.inode.is_dir() {
            return Err(SyscallError::ENOTDIR);
        }
        if Some(target.mount.id) == view.root
            && target.inode.ino() == target.mount.root_inode().ino()
        {
            return Err(SyscallError::EBUSY);
        }
        if view.mounts.values().any(|m| {
            m.parent_id == target.mount.id
                && m.covered_fs_id == target.inode.fs_id()
                && m.covered_ino == target.inode.ino()
                && m.covered.is_some()
        }) {
            return Err(SyscallError::EBUSY);
        }

        let nodes_guard = tree.nodes.lock();
        let mut created: mm::AdmittedVec<Arc<Mount>> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        created
            .try_reserve(nodes_guard.len())
            .map_err(|_| SyscallError::ENOMEM)?;

        for (i, node) in nodes_guard.as_slice().iter().enumerate() {
            let covered_rp = if i == 0 {
                target.clone()
            } else {
                let p_idx = node.parent_idx.ok_or(SyscallError::EINVAL)?;
                let parent_mount = created
                    .as_slice()
                    .get(p_idx)
                    .ok_or(SyscallError::EINVAL)?
                    .clone();
                let cov_ino = node
                    .covered_inode
                    .as_ref()
                    .ok_or(SyscallError::EINVAL)?
                    .clone();
                ResolvedPath {
                    mount: parent_mount,
                    inode: cov_ino,
                    epoch: view.epoch,
                }
            };
            let mut flags = node.flags;
            if let Some((ms_clr, ms_set)) = attr_override {
                flags = (flags & !ms_clr) | ms_set;
            }
            let mount = match Mount::try_new_with_root_fs_state_and_idmap(
                node.fs.clone(),
                Arc::clone(&node.root_inode),
                Some(&covered_rp),
                flags,
                node.propagation,
                Arc::clone(&node.fs_state),
                node.source.clone(),
                node.idmap.clone(),
                &retirement,
            ) {
                Ok(m) => m,
                Err(e) => {
                    for prev in created.as_slice() {
                        let _ = view.mounts.remove(&prev.id);
                    }
                    view.recompute_covered_bloom();
                    return Err(crate::manager::fs_error_to_syscall(e));
                }
            };
            if node.locked {
                mount.mark_locked();
            }
            mount.bind_owner_table(view.ns_id, &table);
            let id = mount.id;
            if view.mounts.try_insert(id, mount.clone()).is_err() {
                for prev in created.as_slice() {
                    let _ = view.mounts.remove(&prev.id);
                }
                view.recompute_covered_bloom();
                return Err(SyscallError::ENOMEM);
            }
            let _ = created.try_push(mount);
        }
        view.recompute_covered_bloom();
        Ok(())
    }

    /// Instantiate and attach a detached `fsmount(432)` descriptor onto
    /// `(to_dfd, to_path)`, honoring propagation and `MOUNT_ATTR_IDMAP`.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_fsmount_at(
        &self,
        source: &str,
        fs_type: &str,
        options: Option<&str>,
        ms_flags: u64,
        propagation: Option<u32>,
        idmap: Option<Arc<kernel_core::user_namespace::MountIdmap>>,
        creator_pid_ns: Option<kernel_core::pid_namespace::PidNamespaceArc>,
        to_dfd: i32,
        to_path: Option<&str>,
        to_follow: bool,
        to_empty: bool,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        let target_path = self
            .resolve_mount_path_at(to_dfd, to_path, to_follow, to_empty)
            .map_err(crate::manager::fs_error_to_syscall)?;
        self.mount_syscall_with_context_and_attrs(
            Some(source),
            target_path.as_str(),
            Some(fs_type),
            ms_flags,
            options,
            true,
            None,
            propagation,
            idmap,
            creator_pid_ns,
        )
    }

    /// Move an existing mount (and its entire subtree) from `(from_dfd, from_path)`
    /// to `(to_dfd, to_path)` atomically under `topology::write()`, preserving mount IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn move_mount_at(
        &self,
        from_dfd: i32,
        from_path: Option<&str>,
        from_follow: bool,
        from_empty: bool,
        to_dfd: i32,
        to_path: Option<&str>,
        to_follow: bool,
        to_empty: bool,
    ) -> Result<(), kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;

        let context = OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
        Self::authorize_mount_tree_change(&context).map_err(crate::manager::fs_error_to_syscall)?;
        let from_str = from_path.unwrap_or("");
        let to_str = to_path.unwrap_or("");
        let from_base = Self::target_base_handle(&context, from_dfd, from_str, from_empty)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let to_base = Self::target_base_handle(&context, to_dfd, to_str, to_empty)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let from_final = if from_follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let to_final = if to_follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let (pre_src, pre_dst, move_blocking) = self
            .observe_locks(&context, |locks| {
                let s = Self::resolve_target_in_locks(
                    &context,
                    locks,
                    from_dfd,
                    from_base.as_ref(),
                    from_str,
                    from_final,
                    from_empty,
                )?;
                let d = Self::resolve_target_in_locks(
                    &context,
                    locks,
                    to_dfd,
                    to_base.as_ref(),
                    to_str,
                    to_final,
                    to_empty,
                )?;
                let blocking = locks.touched_blocking()
                    || s.mount.fs.is_userspace_blocking()
                    || d.mount.fs.is_userspace_blocking();
                Ok((s, d, blocking))
            })
            .map_err(crate::manager::fs_error_to_syscall)?;
        let table = self
            .ensure_namespace_table(context.mount_namespace())
            .map_err(crate::manager::fs_error_to_syscall)?;
        let retirement = self
            .retirement()
            .map_err(crate::manager::fs_error_to_syscall)?;
        let topology = topology::write();
        let mutation = topology.context(&context);
        mutation
            .defer(&retirement)
            .map_err(crate::manager::fs_error_to_syscall)?;
        let mut displaced: mm::AdmittedVec<Arc<Mount>> = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        {
            let mut view = table.write_view();
            context
                .revalidate()
                .map_err(crate::manager::fs_error_to_syscall)?;
            let (current_src, current_dst) = if move_blocking {
                (
                    view.canonical_same_mount(&pre_src)
                        .map_err(crate::manager::fs_error_to_syscall)?,
                    view.canonical_same_mount(&pre_dst)
                        .map_err(crate::manager::fs_error_to_syscall)?,
                )
            } else {
                (
                    Self::resolve_target_in_view(
                        &context,
                        &view,
                        from_dfd,
                        from_base.as_ref(),
                        from_str,
                        from_final,
                        from_empty,
                    )
                    .map_err(crate::manager::fs_error_to_syscall)?,
                    Self::resolve_target_in_view(
                        &context,
                        &view,
                        to_dfd,
                        to_base.as_ref(),
                        to_str,
                        to_final,
                        to_empty,
                    )
                    .map_err(crate::manager::fs_error_to_syscall)?,
                )
            };

            if !view
                .mounts
                .get(&current_src.mount.id)
                .is_some_and(|m| Arc::ptr_eq(m, &current_src.mount))
                || !view
                    .mounts
                    .get(&current_dst.mount.id)
                    .is_some_and(|m| Arc::ptr_eq(m, &current_dst.mount))
            {
                return Err(SyscallError::EINVAL);
            }
            if Some(current_src.mount.id) == view.root
                || current_src.inode.ino() != current_src.mount.root_inode().ino()
            {
                return Err(SyscallError::EINVAL);
            }
            if !current_dst.inode.is_dir() {
                return Err(SyscallError::ENOTDIR);
            }
            // Reject moving a mount onto itself or inside its own subtree.
            let mut cursor = Some(current_dst.mount.clone());
            while let Some(m) = cursor {
                if m.id == current_src.mount.id {
                    return Err(SyscallError::EINVAL);
                }
                cursor = m.parent.as_ref().map(|e| Arc::clone(e));
            }
            if (Some(current_dst.mount.id) == view.root
                && current_dst.inode.ino() == current_dst.mount.root_inode().ino())
                || view.mounts.values().any(|m| {
                    m.parent_id == current_dst.mount.id
                        && m.covered_fs_id == current_dst.inode.fs_id()
                        && m.covered_ino == current_dst.inode.ino()
                        && m.covered.is_some()
                })
            {
                return Err(SyscallError::EBUSY);
            }

            // Collect the moved mount and its entire subtree in parent-first order.
            let subtree_ids = Self::collect_mount_subtree_ids(&view.mounts, current_src.mount.id)?;
            let mut rebuilt: mm::AdmittedVec<(u64, Arc<Mount>)> =
                mm::AdmittedVec::new(mm::HeapClass::Vfs);
            rebuilt
                .try_reserve(subtree_ids.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            displaced
                .try_reserve(subtree_ids.len())
                .map_err(|_| SyscallError::ENOMEM)?;

            for (idx, &mid) in subtree_ids.as_slice().iter().enumerate() {
                let old_m = view.mounts.get(&mid).ok_or(SyscallError::EINVAL)?;
                let covered_rp = if idx == 0 {
                    current_dst.clone()
                } else {
                    let parent_new = rebuilt
                        .as_slice()
                        .iter()
                        .find(|&&(id, _)| id == old_m.parent_id)
                        .map(|(_, m)| m.clone())
                        .ok_or(SyscallError::EINVAL)?;
                    let cov_ino = old_m.covered.as_ref().ok_or(SyscallError::EINVAL)?.clone();
                    ResolvedPath {
                        mount: parent_new,
                        inode: cov_ino,
                        epoch: view.epoch,
                    }
                };
                let replacement = Mount::try_represent_with_root_and_state(
                    old_m.id,
                    old_m.fs.clone(),
                    old_m.root.clone(),
                    Some(&covered_rp),
                    Arc::clone(&old_m.state),
                    &retirement,
                )
                .map_err(crate::manager::fs_error_to_syscall)?;
                replacement.bind_owner_table(view.ns_id, &table);
                let _ = rebuilt.try_push((mid, replacement));
            }

            // Commit all replacements atomically; roll back on any insertion failure.
            let mut committed = 0usize;
            for &(mid, ref replacement) in rebuilt.as_slice() {
                if let Some(prev) = view.mounts.remove(&mid) {
                    if view.mounts.try_insert(mid, replacement.clone()).is_err() {
                        let _ = view.mounts.try_insert(mid, prev);
                        for prev_old in displaced.as_slice().iter().take(committed) {
                            let _ = view.mounts.remove(&prev_old.id);
                            let _ = view.mounts.try_insert(prev_old.id, prev_old.clone());
                        }
                        return Err(SyscallError::ENOMEM);
                    }
                    let _ = displaced.try_push(prev);
                    committed += 1;
                }
            }
            view.recompute_covered_bloom();
        }
        drop(displaced);
        Ok(())
    }

    /// `cachestat(451)` - query page-cache residency statistics for an open regular FD.
    ///
    /// Resolves the descriptor via `OperationContext::current()` without holding
    /// the process lock across `stat()` / LSM hooks, reports exact page residency
    /// for in-memory page-cache filesystems (ramfs/tmpfs), and fails closed with
    /// `EOPNOTSUPP` on filesystems without page-cache residency tracking.
    pub fn cachestat_fd(
        &self,
        fd: i32,
        off: u64,
        len: u64,
    ) -> Result<(u64, u64, u64, u64, u64), kernel_core::syscall::SyscallError> {
        use kernel_core::syscall::SyscallError;

        let compute_pages = |file_size: u64| -> u64 {
            if off >= file_size {
                0
            } else {
                let end = if len == 0 {
                    file_size
                } else {
                    off.saturating_add(len).min(file_size)
                };
                if end <= off {
                    0
                } else {
                    let first_pg = off / 4096;
                    let last_pg = (end - 1) / 4096;
                    last_pg.saturating_sub(first_pg).saturating_add(1)
                }
            }
        };

        if let Some(slot) = kernel_core::process::try_current_fast_leaf_slot() {
            let files_ptr = slot.files_table_ptr();
            if files_ptr != 0 && slot.verify_seqlock() {
                if let Some(res) =
                    unsafe { kernel_core::process::try_cachestat_fd_from_files_ptr(files_ptr, fd) }
                {
                    let (file_size, is_regular, supports_ram_cache) = res?;
                    if !is_regular {
                        return Err(SyscallError::EINVAL);
                    }
                    if !supports_ram_cache {
                        return Err(SyscallError::EOPNOTSUPP);
                    }
                    return Ok((compute_pages(file_size), 0, 0, 0, 0));
                }
            }
        }

        let context = OperationContext::current().map_err(crate::manager::fs_error_to_syscall)?;
        let handle =
            Self::fd_file_handle(&context, fd).map_err(crate::manager::fs_error_to_syscall)?;
        if handle.flags().is_path() {
            return Err(SyscallError::EBADF);
        }
        let stat = handle
            .inode()
            .stat()
            .map_err(crate::manager::fs_error_to_syscall)?;
        if !stat.mode.is_file() {
            return Err(SyscallError::EINVAL);
        }
        let supports_ram_cache = handle
            .pinned_mount()
            .map(|m| m.fs.supports_in_memory_xattr())
            .unwrap_or(false);
        if !supports_ram_cache {
            return Err(SyscallError::EOPNOTSUPP);
        }
        let file_size = stat.size;
        let nr_cache = if off >= file_size {
            0
        } else {
            let end = if len == 0 {
                file_size
            } else {
                off.saturating_add(len).min(file_size)
            };
            if end <= off {
                0
            } else {
                let first_pg = off / 4096;
                let last_pg = (end - 1) / 4096;
                last_pg.saturating_sub(first_pg).saturating_add(1)
            }
        };
        Ok((nr_cache, 0, 0, 0, 0))
    }

    pub fn truncate_path(&self, name: &str, len: u64) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        let resolved = self.observe_locks(&context, |locks| {
            let (res, parent_dir) = path::resolve_at_with_parent_locks(
                &context,
                locks,
                None,
                name,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )?;
            let resolved = res.found()?;
            resolved.mount.clear_expire_mark();
            Self::landlock_check_path(
                &context,
                locks.view(),
                &resolved,
                parent_dir.as_ref(),
                kernel_core::syscall::LANDLOCK_ACCESS_FS_TRUNCATE,
            )?;
            Ok(resolved)
        })?;
        let _writer_guard = crate::path::MountWriterGuard::try_acquire(&resolved.mount)?;
        let stat = resolved.inode.stat()?;
        if stat.mode.is_dir() {
            return Err(FsError::IsDir);
        }
        if !stat.mode.is_file() {
            return Err(FsError::Invalid);
        }
        if kernel_core::swap::is_active_swap_inode(stat.dev, stat.ino) {
            return Err(FsError::Busy);
        }
        if !context.permits_on_mount(&resolved.mount, &stat, false, true, false) {
            return Err(FsError::PermDenied);
        }
        let _inode_write_guard = crate::traits::InodeWriteGuard::try_acquire(&resolved.inode)?;
        lsm::hook_file_truncate(&context.subject, stat.ino, len)
            .map_err(|_| FsError::PermDenied)?;
        let res = resolved.inode.truncate_unlocked(len);
        if res.is_ok() {
            crate::traits::maybe_clear_setid_on_modify_with_cap(
                &resolved.inode,
                context.has_cap_wrt_inode(&resolved.mount, stat.uid, stat.gid, 4),
            );
            invalidate_exec_image_cache_ino(stat.ino);
        }
        res
    }

    fn apply_chmod_on_inode(
        &self,
        context: &OperationContext,
        mount: Option<&Mount>,
        inode: &Arc<dyn Inode>,
        mode: u32,
    ) -> Result<(), FsError> {
        const CAP_FOWNER: u32 = 3;
        const CAP_FSETID: u32 = 4;
        let check_and_mask = |stat: &Stat| -> Result<u16, FsError> {
            let vfsuid = mount.map_or(Some(stat.uid), |m| m.map_uid_from_fs(stat.uid));
            let vfsgid = mount.map_or(Some(stat.gid), |m| m.map_gid_from_fs(stat.gid));
            let has_fowner = mount.map_or_else(
                || context.has_root_cap(CAP_FOWNER),
                |m| context.has_cap_wrt_inode(m, stat.uid, stat.gid, CAP_FOWNER),
            );
            if !has_fowner && (vfsuid.is_none() || context.fsuid != vfsuid) {
                return Err(FsError::NotPermitted);
            }
            let mut new_perm = (mode & 0o7777) as u16;
            let has_fsetid = mount.map_or_else(
                || context.has_root_cap(CAP_FSETID),
                |m| context.has_cap_wrt_inode(m, stat.uid, stat.gid, CAP_FSETID),
            );
            let in_group = vfsgid.is_some_and(|g| {
                context.fsgid == Some(g) || context.groups.as_slice().contains(&g)
            });
            if !has_fsetid && (new_perm & 0o2000 != 0) && !in_group {
                new_perm &= !0o2000;
            }
            Ok(new_perm)
        };
        let is_fuse = crate::fuse::is_fuse_inode(inode.as_ref());
        let is_disk = !is_fuse && inode.is_disk_backed();
        if is_fuse || is_disk {
            let _disk_guard = if is_disk {
                Some(topology::lock_disk_inode_metadata(
                    inode.fs_id(),
                    inode.ino(),
                ))
            } else {
                None
            };
            let stat = inode.stat()?;
            if stat.mode.is_symlink() {
                return Err(FsError::OpNotSupp);
            }
            let new_perm = check_and_mask(&stat)?;
            lsm::hook_file_chmod(&context.subject, stat.ino, u32::from(new_perm))
                .map_err(|_| FsError::PermDenied)?;
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.context(context);
            let attr = crate::types::SetAttr {
                mode: Some(new_perm),
                ..Default::default()
            };
            let res = inode.setattr(&attr, &mutation);
            if is_fuse {
                topology::notify_unlocked_mutation();
            } else {
                topology::notify_unlocked_metadata_mutation(stat.mode.is_dir());
            }
            return res;
        }
        let mut topology = topology::write_inode_metadata();
        let stat = inode.stat()?;
        if stat.mode.is_dir() || inode.as_any().is::<crate::overlayfs::OverlayInode>() {
            topology.mark_structural();
        }
        if stat.mode.is_symlink() {
            return Err(FsError::OpNotSupp);
        }
        let new_perm = check_and_mask(&stat)?;
        lsm::hook_file_chmod(&context.subject, stat.ino, u32::from(new_perm))
            .map_err(|_| FsError::PermDenied)?;
        let mutation = topology.context(context);
        let attr = crate::types::SetAttr {
            mode: Some(new_perm),
            ..Default::default()
        };
        inode.setattr(&attr, &mutation)
    }

    pub fn chmod_at(
        &self,
        dirfd: i32,
        name: &str,
        mode: u32,
        nofollow: bool,
    ) -> Result<(), FsError> {
        let context = OperationContext::current_for_path(name)?;
        let base_handle = Self::dirfd_base_handle(&context, dirfd, name, false)?;
        let final_link = if nofollow {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let resolved = self.observe_locks(&context, |locks| {
            Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                name,
                final_link,
                false,
            )
        })?;
        resolved.mount.clear_expire_mark();
        let _writer_guard = crate::path::MountWriterGuard::try_acquire(&resolved.mount)?;
        self.apply_chmod_on_inode(&context, Some(&resolved.mount), &resolved.inode, mode)
    }

    pub fn fchmod(&self, fd: i32, mode: u32) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        let handle = match Self::fd_file_handle(&context, fd) {
            Ok(h) => h,
            // Valid non-FileHandle kernel descriptors (pipes, sockets, console)
            // are backed by virtual pipefs/sockfs inodes on Linux and accept fchmod
            // after LSM permission checking.
            Err(FsError::NotDir) => {
                lsm::hook_file_chmod(&context.subject, 0, mode & 0o7777)
                    .map_err(|_| FsError::PermDenied)?;
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        if handle.flags().is_path() {
            return Err(FsError::BadFd);
        }
        let _writer_guard = match handle.pinned_mount() {
            Some(m) => Some(crate::path::MountWriterGuard::try_acquire(m)?),
            None => None,
        };
        self.apply_chmod_on_inode(
            &context,
            handle.pinned_mount().map(Arc::as_ref),
            handle.inode(),
            mode,
        )
    }

    fn apply_chown_on_inode(
        &self,
        context: &OperationContext,
        mount: Option<&Mount>,
        inode: &Arc<dyn Inode>,
        uid: u32,
        gid: u32,
    ) -> Result<(), FsError> {
        let req_host_uid = if uid == u32::MAX {
            None
        } else {
            Some(
                context
                    .user_namespace()
                    .map_uid_from_ns(uid)
                    .ok_or(FsError::Invalid)?,
            )
        };
        let req_host_gid = if gid == u32::MAX {
            None
        } else {
            Some(
                context
                    .user_namespace()
                    .map_gid_from_ns(gid)
                    .ok_or(FsError::Invalid)?,
            )
        };
        let req_fs_uid = match req_host_uid {
            None => None,
            Some(hu) => Some(match mount {
                Some(m) => m.map_uid_to_fs(hu).ok_or(FsError::Invalid)?,
                None => hu,
            }),
        };
        let req_fs_gid = match req_host_gid {
            None => None,
            Some(hg) => Some(match mount {
                Some(m) => m.map_gid_to_fs(hg).ok_or(FsError::Invalid)?,
                None => hg,
            }),
        };
        const CAP_CHOWN: u32 = 0;
        let check_chown = |stat: &Stat| -> Result<(u32, u32), FsError> {
            let vfsuid = mount.map_or(Some(stat.uid), |m| m.map_uid_from_fs(stat.uid));
            let vfsgid = mount.map_or(Some(stat.gid), |m| m.map_gid_from_fs(stat.gid));
            let has_chown = mount.map_or_else(
                || context.has_root_cap(CAP_CHOWN),
                |m| context.has_cap_wrt_inode(m, stat.uid, stat.gid, CAP_CHOWN),
            );
            if !has_chown {
                if vfsuid.is_none() || context.fsuid != vfsuid {
                    return Err(FsError::NotPermitted);
                }
                if let Some(new_u) = req_host_uid {
                    if Some(new_u) != vfsuid {
                        return Err(FsError::NotPermitted);
                    }
                }
                if let Some(new_g) = req_host_gid {
                    if Some(new_g) != vfsgid
                        && Some(new_g) != context.fsgid
                        && !context.groups.as_slice().contains(&new_g)
                    {
                        return Err(FsError::NotPermitted);
                    }
                }
            }
            Ok((
                req_host_uid.unwrap_or(vfsuid.unwrap_or(65534)),
                req_host_gid.unwrap_or(vfsgid.unwrap_or(65534)),
            ))
        };
        let is_fuse = crate::fuse::is_fuse_inode(inode.as_ref());
        let is_disk = !is_fuse && inode.is_disk_backed();
        if is_fuse || is_disk {
            let _disk_guard = if is_disk {
                Some(topology::lock_disk_inode_metadata(
                    inode.fs_id(),
                    inode.ino(),
                ))
            } else {
                None
            };
            let stat = inode.stat()?;
            let (target_uid, target_gid) = check_chown(&stat)?;
            lsm::hook_file_chown(&context.subject, stat.ino, target_uid, target_gid)
                .map_err(|_| FsError::PermDenied)?;
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.context(context);
            let attr = crate::types::SetAttr {
                uid: req_fs_uid,
                gid: req_fs_gid,
                clear_setid: req_fs_uid.is_some() || req_fs_gid.is_some(),
                ..Default::default()
            };
            let res = inode.setattr(&attr, &mutation);
            if is_fuse {
                topology::notify_unlocked_mutation();
            } else {
                topology::notify_unlocked_metadata_mutation(stat.mode.is_dir());
            }
            return res;
        }
        let mut topology = topology::write_inode_metadata();
        let stat = inode.stat()?;
        if stat.mode.is_dir() || inode.as_any().is::<crate::overlayfs::OverlayInode>() {
            topology.mark_structural();
        }
        let (target_uid, target_gid) = check_chown(&stat)?;
        lsm::hook_file_chown(&context.subject, stat.ino, target_uid, target_gid)
            .map_err(|_| FsError::PermDenied)?;
        let mutation = topology.context(context);
        let attr = crate::types::SetAttr {
            uid: req_fs_uid,
            gid: req_fs_gid,
            clear_setid: req_fs_uid.is_some() || req_fs_gid.is_some(),
            ..Default::default()
        };
        inode.setattr(&attr, &mutation)
    }

    pub fn chown_at(
        &self,
        dirfd: i32,
        name: &str,
        uid: u32,
        gid: u32,
        nofollow: bool,
        empty_path: bool,
    ) -> Result<(), FsError> {
        const AT_FDCWD: i32 = -100;
        let context = OperationContext::current()?;
        if name.is_empty() && empty_path && dirfd != AT_FDCWD {
            let handle = Self::fd_file_handle(&context, dirfd)?;
            let _writer_guard = match handle.pinned_mount() {
                Some(m) => {
                    m.clear_expire_mark();
                    Some(crate::path::MountWriterGuard::try_acquire(m)?)
                }
                None => None,
            };
            return self.apply_chown_on_inode(
                &context,
                handle.pinned_mount().map(Arc::as_ref),
                handle.inode(),
                uid,
                gid,
            );
        }
        let base_handle = Self::target_base_handle(&context, dirfd, name, empty_path)?;
        let final_link = if nofollow {
            FinalLink::Return
        } else {
            FinalLink::Follow
        };
        let resolved = self.observe_locks(&context, |locks| {
            Self::resolve_target_in_locks(
                &context,
                locks,
                dirfd,
                base_handle.as_ref(),
                name,
                final_link,
                empty_path,
            )
        })?;
        resolved.mount.clear_expire_mark();
        let _writer_guard = crate::path::MountWriterGuard::try_acquire(&resolved.mount)?;
        self.apply_chown_on_inode(&context, Some(&resolved.mount), &resolved.inode, uid, gid)
    }

    pub fn fchown(&self, fd: i32, uid: u32, gid: u32) -> Result<(), FsError> {
        let context = OperationContext::current()?;
        let handle = match Self::fd_file_handle(&context, fd) {
            Ok(h) => h,
            // Valid non-FileHandle kernel descriptors (pipes, sockets, console)
            // are backed by virtual pipefs/sockfs inodes on Linux and accept fchown
            // (used by runc to chown sync pipes/sockets to container root) subject
            // to standard UID/GID mapping, CAP_CHOWN / same-owner, and LSM checks.
            Err(FsError::NotDir) => {
                let req_uid = if uid == u32::MAX {
                    None
                } else {
                    Some(
                        context
                            .user_namespace()
                            .map_uid_from_ns(uid)
                            .ok_or(FsError::Invalid)?,
                    )
                };
                let req_gid = if gid == u32::MAX {
                    None
                } else {
                    Some(
                        context
                            .user_namespace()
                            .map_gid_from_ns(gid)
                            .ok_or(FsError::Invalid)?,
                    )
                };
                const CAP_CHOWN: u32 = 0;
                if !context.has_root_cap(CAP_CHOWN) {
                    if let Some(new_u) = req_uid {
                        if Some(new_u) != context.fsuid {
                            return Err(FsError::NotPermitted);
                        }
                    }
                    if let Some(new_g) = req_gid {
                        if Some(new_g) != context.fsgid
                            && !context.groups.as_slice().contains(&new_g)
                        {
                            return Err(FsError::NotPermitted);
                        }
                    }
                }
                lsm::hook_file_chown(
                    &context.subject,
                    0,
                    req_uid.unwrap_or(context.uid.unwrap_or(65534)),
                    req_gid.unwrap_or(context.gid.unwrap_or(65534)),
                )
                .map_err(|_| FsError::PermDenied)?;
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        if handle.flags().is_path() {
            return Err(FsError::BadFd);
        }
        let _writer_guard = match handle.pinned_mount() {
            Some(m) => Some(crate::path::MountWriterGuard::try_acquire(m)?),
            None => None,
        };
        self.apply_chown_on_inode(
            &context,
            handle.pinned_mount().map(Arc::as_ref),
            handle.inode(),
            uid,
            gid,
        )
    }

    pub fn utimens_at(
        &self,
        dirfd: i32,
        name: Option<&str>,
        atime: kernel_core::syscall::VfsUtimeSpec,
        mtime: kernel_core::syscall::VfsUtimeSpec,
        nofollow: bool,
    ) -> Result<(), FsError> {
        use kernel_core::syscall::VfsUtimeSpec;
        let both_omit = matches!(atime, VfsUtimeSpec::Omit) && matches!(mtime, VfsUtimeSpec::Omit);
        let context = match name {
            Some(path) => OperationContext::current_for_path(path)?,
            None => OperationContext::current()?,
        };
        let (inode, mount, _writer_guard): (
            Arc<dyn Inode>,
            Option<Arc<Mount>>,
            Option<crate::path::MountWriterGuard>,
        ) = match name {
            None => {
                // Linux futimens: utimensat(fd, NULL, times, 0) operates on dirfd.
                let handle = Self::fd_file_handle(&context, dirfd)?;
                if handle.flags().is_path() {
                    return Err(FsError::BadFd);
                }
                let guard = if both_omit {
                    None
                } else {
                    match handle.pinned_mount() {
                        Some(m) => Some(crate::path::MountWriterGuard::try_acquire(m)?),
                        None => None,
                    }
                };
                (
                    handle.inode().clone(),
                    handle.pinned_mount().cloned(),
                    guard,
                )
            }
            Some(path_str) => {
                let base_handle = Self::dirfd_base_handle(&context, dirfd, path_str, false)?;
                let final_link = if nofollow {
                    FinalLink::Return
                } else {
                    FinalLink::Follow
                };
                let resolved = self.observe_locks(&context, |locks| {
                    Self::resolve_target_in_locks(
                        &context,
                        locks,
                        dirfd,
                        base_handle.as_ref(),
                        path_str,
                        final_link,
                        false,
                    )
                })?;
                resolved.mount.clear_expire_mark();
                let guard = if both_omit {
                    None
                } else {
                    Some(crate::path::MountWriterGuard::try_acquire(&resolved.mount)?)
                };
                (resolved.inode, Some(resolved.mount), guard)
            }
        };

        if both_omit {
            let _ = inode.stat()?;
            return Ok(());
        }
        const CAP_FOWNER: u32 = 3;
        let has_explicit_set =
            matches!(atime, VfsUtimeSpec::Set { .. }) || matches!(mtime, VfsUtimeSpec::Set { .. });
        let check_utimens = |stat: &Stat| -> Result<(), FsError> {
            let vfsuid = mount
                .as_deref()
                .map_or(Some(stat.uid), |m| m.map_uid_from_fs(stat.uid));
            let has_fowner = mount.as_deref().map_or_else(
                || context.has_root_cap(CAP_FOWNER),
                |m| context.has_cap_wrt_inode(m, stat.uid, stat.gid, CAP_FOWNER),
            );
            if !has_fowner && (vfsuid.is_none() || context.fsuid != vfsuid) {
                if has_explicit_set {
                    return Err(FsError::NotPermitted);
                }
                let writable = match mount.as_deref() {
                    Some(m) => context.permits_on_mount(m, stat, false, true, false),
                    None => context.permits(stat, false, true, false),
                };
                if !writable {
                    return Err(FsError::PermDenied);
                }
            }
            Ok(())
        };
        let is_fuse = crate::fuse::is_fuse_inode(inode.as_ref());
        let is_disk = !is_fuse && inode.is_disk_backed();
        if is_fuse || is_disk {
            let _disk_guard = if is_disk {
                Some(topology::lock_disk_inode_metadata(
                    inode.fs_id(),
                    inode.ino(),
                ))
            } else {
                None
            };
            let stat = inode.stat()?;
            check_utimens(&stat)?;
            let now = crate::types::TimeSpec::realtime_now();
            let to_ts = |spec: VfsUtimeSpec| -> Option<crate::types::TimeSpec> {
                match spec {
                    VfsUtimeSpec::Omit => None,
                    VfsUtimeSpec::Now => Some(now),
                    VfsUtimeSpec::Set { sec, nsec } => Some(crate::types::TimeSpec { sec, nsec }),
                }
            };
            let unlocked = topology::unlocked_for_userspace_fs();
            let mutation = unlocked.context(&context);
            let attr = crate::types::SetAttr {
                atime: to_ts(atime),
                mtime: to_ts(mtime),
                ..Default::default()
            };
            let res = inode.setattr(&attr, &mutation);
            if is_fuse {
                topology::notify_unlocked_mutation();
            } else {
                topology::notify_unlocked_metadata_mutation(stat.mode.is_dir());
            }
            return res;
        }
        let mut topology = topology::write_inode_metadata();
        let stat = inode.stat()?;
        if stat.mode.is_dir() || inode.as_any().is::<crate::overlayfs::OverlayInode>() {
            topology.mark_structural();
        }
        check_utimens(&stat)?;
        let now = crate::types::TimeSpec::realtime_now();
        let to_ts = |spec: VfsUtimeSpec| -> Option<crate::types::TimeSpec> {
            match spec {
                VfsUtimeSpec::Omit => None,
                VfsUtimeSpec::Now => Some(now),
                VfsUtimeSpec::Set { sec, nsec } => Some(crate::types::TimeSpec { sec, nsec }),
            }
        };
        let mutation = topology.context(&context);
        let attr = crate::types::SetAttr {
            atime: to_ts(atime),
            mtime: to_ts(mtime),
            ..Default::default()
        };
        inode.setattr(&attr, &mutation)
    }

    pub fn link_at(
        &self,
        olddirfd: i32,
        oldpath: &str,
        newdirfd: i32,
        newpath: &str,
        follow: bool,
        empty_path: bool,
    ) -> Result<(), FsError> {
        let context = if oldpath.starts_with('/') && newpath.starts_with('/') {
            OperationContext::current_for_path(oldpath)?
        } else {
            OperationContext::current()?
        };
        let old_base = Self::target_base_handle(&context, olddirfd, oldpath, empty_path)?;
        let new_base = Self::dirfd_base_handle(&context, newdirfd, newpath, false)?;
        let final_link = if follow {
            FinalLink::Follow
        } else {
            FinalLink::Return
        };
        let plan_locks = |locks: &mut path::ViewLock<'_>| {
            let (target, target_parent) = Self::resolve_target_in_locks_with_parent(
                &context,
                locks,
                olddirfd,
                old_base.as_ref(),
                oldpath,
                final_link,
                empty_path,
            )?;
            let nb = match new_base.as_ref() {
                Some(h) => Some(h.resolved_path(locks.view())?),
                None => None,
            };
            let (new_parent, new_name, trailing) =
                path::resolve_parent_at_locks(&context, locks, nb.as_ref(), newpath)?;
            if trailing {
                return Err(FsError::NotDir);
            }
            if target.mount.id != new_parent.mount.id
                || !Arc::ptr_eq(&target.mount.state, &new_parent.mount.state)
            {
                return Err(FsError::CrossDev);
            }
            let blocking = target.mount.fs.is_userspace_blocking();
            let target_stat = locks.with_released_if(blocking, || target.inode.stat())?;
            if target_stat.mode.is_dir() {
                return Err(FsError::NotPermitted);
            }
            // Linux `fs.protected_hardlinks = 1`: prevent non-owners without
            // `CAP_FOWNER` from hard-linking non-regular, SUID/SGID-exec, or
            // non-R+W files owned by other users (such as root).
            const CAP_FOWNER: u32 = 3;
            let target_vfsuid = target.mount.map_uid_from_fs(target_stat.uid);
            if (target_vfsuid.is_none() || context.fsuid != target_vfsuid)
                && !context.has_cap_wrt_inode(
                    &target.mount,
                    target_stat.uid,
                    target_stat.gid,
                    CAP_FOWNER,
                )
                && !Self::safe_hardlink_source_context_on_mount(
                    &target.mount,
                    &target_stat,
                    &context,
                )
            {
                return Err(FsError::NotPermitted);
            }
            let parent_stat = locks.with_released_if(blocking, || new_parent.inode.stat())?;
            if !context.permits_on_mount(&new_parent.mount, &parent_stat, false, true, true) {
                return Err(FsError::PermDenied);
            }
            Self::landlock_check_path(
                &context,
                locks.view(),
                &new_parent,
                None,
                Self::landlock_make_bit(target_stat.mode.file_type),
            )?;
            let reparent_src = target_parent.as_ref().unwrap_or(&target);
            Self::landlock_check_reparent(
                &context,
                locks.view(),
                reparent_src,
                &new_parent,
                target_stat.mode.is_dir(),
            )?;
            Ok((target, new_parent, new_name, locks.touched_blocking()))
        };
        let mut force_preflight = false;
        loop {
            let preflight = if !force_preflight
                && lsm::is_permissive_noop()
                && !crate::fuse::has_active_fuse_mounts()
            {
                None
            } else {
                let (target, new_parent, new_name, touched_blocking) =
                    self.observe_locks(&context, plan_locks)?;
                if !lsm::is_permissive_noop() {
                    lsm::hook_file_link(
                        &context.subject,
                        target.inode.ino(),
                        new_parent.inode.ino(),
                        hash_path(&new_name),
                    )
                    .map_err(|_| FsError::PermDenied)?;
                }
                if new_parent.mount.fs.is_userspace_blocking() {
                    new_parent.mount.clear_expire_mark();
                    if new_parent.mount.is_readonly() {
                        return Err(FsError::ReadOnly);
                    }
                    let unlocked = topology::unlocked_for_userspace_fs();
                    let mutation = unlocked.context(&context);
                    let res = new_parent.mount.fs.link(
                        &new_parent.inode,
                        &new_name,
                        &target.inode,
                        &mutation,
                    );
                    topology::notify_unlocked_mutation();
                    return res;
                }
                Some((target, new_parent, new_name, touched_blocking))
            };
            let table = self.ensure_namespace_table(context.mount_namespace())?;
            let topology = topology::write_targeted();
            let mutation = topology.context(&context);
            let view = table.view.read();
            context.revalidate()?;
            let (cur_target, cur_parent, cur_name) = match preflight {
                Some((target, new_parent, new_name, true)) => (
                    view.canonical_same_mount(&target)?,
                    view.canonical_same_mount(&new_parent)?,
                    new_name,
                ),
                preflight => {
                    let mut borrowed = path::ViewLock::Borrowed(&view);
                    let (cur_target, cur_parent, cur_name, _) = match plan_locks(&mut borrowed) {
                        Ok(v) => v,
                        Err(FsError::Again) if preflight.is_none() && !force_preflight => {
                            drop(borrowed);
                            drop(view);
                            drop(mutation);
                            drop(topology);
                            force_preflight = true;
                            continue;
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some((target, new_parent, new_name, _)) = preflight {
                        if !cur_target.same(&target)
                            || !cur_parent.same(&new_parent)
                            || cur_name != new_name
                        {
                            return Err(FsError::Again);
                        }
                    }
                    (cur_target, cur_parent, cur_name)
                }
            };
            cur_parent.mount.clear_expire_mark();
            if cur_parent.mount.is_readonly() {
                return Err(FsError::ReadOnly);
            }
            crate::cache::invalidate_for_create(
                &cur_parent.mount.fs,
                cur_parent.inode.ino(),
                &cur_name,
            );
            return cur_parent.mount.fs.link(
                &cur_parent.inode,
                &cur_name,
                &cur_target.inode,
                &mutation,
            );
        }
    }

    pub fn statfs_path(&self, name: &str) -> Result<crate::types::FsStat, FsError> {
        let context = OperationContext::current_for_path(name)?;
        let resolved =
            self.lookup_using(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        resolved.mount.clear_expire_mark();
        let mut stat = resolved.mount.fs.statfs()?;
        stat.f_flags |= resolved.mount.statfs_flags();
        Ok(stat)
    }

    pub fn fstatfs(&self, fd: i32) -> Result<crate::types::FsStat, FsError> {
        let context = OperationContext::current()?;
        let handle = Self::fd_file_handle(&context, fd)?;
        let mut stat = handle.filesystem().statfs()?;
        if let Some(mount) = handle.pinned_mount() {
            stat.f_flags |= mount.statfs_flags();
        }
        Ok(stat)
    }

    #[cfg(test)]
    fn pivot_pair(
        context: &OperationContext,
        view: &MountView,
        new_name: &str,
        old_name: &str,
    ) -> Result<(ResolvedPath, ResolvedPath), FsError> {
        let mut locks = path::ViewLock::Borrowed(view);
        Self::pivot_pair_locks(context, &mut locks, new_name, old_name).map(|(n, o, _)| (n, o))
    }

    fn pivot_pair_locks(
        context: &OperationContext,
        locks: &mut path::ViewLock<'_>,
        new_name: &str,
        old_name: &str,
    ) -> Result<(ResolvedPath, ResolvedPath, bool), FsError> {
        if !context.has_root_cap(kernel_core::process::CAP_SYS_ADMIN) {
            return Err(FsError::NotPermitted);
        }
        let root = locks.view().root_path()?;
        if !path::handle_path(&context.fs.root, locks.view())?.same(&root) {
            return Err(FsError::NotPermitted);
        }
        let new_root = path::resolve_locks(
            context,
            locks,
            new_name,
            ResolveFlags::empty(),
            FinalLink::Follow,
            false,
        )?
        .found()?;
        let put_old = path::resolve_locks(
            context,
            locks,
            old_name,
            ResolveFlags::empty(),
            FinalLink::Follow,
            false,
        )?
        .found()?;
        for path in [&new_root, &put_old] {
            let stat = locks
                .with_released_if(path.mount.fs.is_userspace_blocking(), || path.inode.stat())?;
            if !stat.mode.is_dir() {
                return Err(FsError::NotDir);
            }
            if !context.permits_on_mount(&path.mount, &stat, false, false, true) {
                return Err(FsError::PermDenied);
            }
        }
        let beneath = path::is_beneath_locks(&put_old, &new_root, locks, true)?;
        let view = locks.view();
        if new_root.mount.id == root.mount.id
            || !view.mounts.contains_key(&new_root.mount.id)
            || new_root.inode.ino() != new_root.mount.root_inode().ino()
            || new_root.mount.parent.is_none()
            || put_old.mount.id != new_root.mount.id
            || !beneath
        {
            return Err(FsError::Invalid);
        }
        if view.mounts.values().any(|mount| {
            mount.parent.as_ref().map(|parent| parent.id) == Some(put_old.mount.id)
                && mount
                    .covered
                    .as_ref()
                    .map(|inode| (inode.fs_id(), inode.ino()))
                    == Some((put_old.inode.fs_id(), put_old.inode.ino()))
        }) {
            return Err(FsError::Busy);
        }
        let blocking = locks.touched_blocking()
            || new_root.mount.fs.is_userspace_blocking()
            || put_old.mount.fs.is_userspace_blocking();
        Ok((new_root, put_old, blocking))
    }

    /// Rebind any process `fs.root` / `fs.cwd` (and `INITIAL_DIRECTORY` in the
    /// root mount namespace) whose stored `DirectoryHandle` is redirected by
    /// `view.transitions`, matching Linux `chroot_fs_refs`. Preserves open file
    /// descriptors and unredirected directory handles (e.g., subdirectories on
    /// `put_old`) so real pins still return `EBUSY` on `umount2`.
    ///
    /// Lock order: caller holds `topology::write()` + `table.view` guard; acquires
    /// `PROCESS_TABLE.read()` -> `Process.lock()` canonically and drops replaced
    /// handles after releasing each PCB lock.
    fn rebind_redirected_fs_handles_locked(
        mount_ns: &Arc<MountNamespace>,
        view: &MountView,
        new_root_handle: &Arc<dyn kernel_core::fs_context::FsDirectoryHandle>,
    ) -> Option<Arc<dyn kernel_core::fs_context::FsDirectoryHandle>> {
        let old_init = if mount_ns.id() == ROOT_MNT_NAMESPACE.id() {
            kernel_core::fs_context::rebind_initial_directory_if(
                |h| path::handle_is_redirected_to(h, new_root_handle, view),
                Arc::clone(new_root_handle),
            )
        } else {
            None
        };
        let table = kernel_core::process::PROCESS_TABLE.read();
        for slot in table.iter() {
            let Some(proc_arc) = slot else {
                continue;
            };
            let (old_root, old_cwd) = {
                let proc = proc_arc.lock();
                if !Arc::ptr_eq(&proc.mount_ns, mount_ns) {
                    continue;
                }
                proc.fs.rebind_redirected_handles(
                    |h| path::handle_is_redirected_to(h, new_root_handle, view),
                    new_root_handle,
                )
            };
            drop(old_root);
            drop(old_cwd);
        }
        old_init
    }

    fn pivot_authorized<H>(
        &self,
        new_name: &str,
        old_name: &str,
        context: OperationContext,
        authorize: H,
    ) -> Result<(), FsError>
    where
        H: FnOnce(&OperationContext, &ResolvedPath, &ResolvedPath) -> Result<(), FsError>,
    {
        Self::check_landlock_mount(&context)?;
        let (new_root, put_old, pivot_blocking) = self.observe_locks(&context, |locks| {
            Self::pivot_pair_locks(&context, locks, new_name, old_name)
        })?;
        authorize(&context, &new_root, &put_old)?;
        let table = self.ensure_namespace_table(context.mount_namespace())?;
        let retirement = self.retirement()?;
        let (old_view, old_init) = {
            let topology = topology::write();
            topology.context(&context).defer(&retirement)?;
            let mut view = table.write_view();
            context.revalidate()?;
            let (current_new, current_old) = if pivot_blocking {
                let cn = view.canonical_same_mount(&new_root)?;
                let co = view.canonical_same_mount(&put_old)?;
                let root = view.root_path()?;
                if !path::handle_path(&context.fs.root, &view)?.same(&root) {
                    return Err(FsError::NotPermitted);
                }
                if cn.mount.id == root.mount.id
                    || !view.mounts.contains_key(&cn.mount.id)
                    || cn.inode.ino() != cn.mount.root_inode().ino()
                    || cn.mount.parent.is_none()
                    || co.mount.id != cn.mount.id
                {
                    return Err(FsError::Invalid);
                }
                if view.mounts.values().any(|mount| {
                    mount.parent.as_ref().map(|parent| parent.id) == Some(co.mount.id)
                        && mount
                            .covered
                            .as_ref()
                            .map(|inode| (inode.fs_id(), inode.ino()))
                            == Some((co.inode.fs_id(), co.inode.ino()))
                }) {
                    return Err(FsError::Busy);
                }
                (cn, co)
            } else {
                let mut borrowed = path::ViewLock::Borrowed(&view);
                let (cn, co, _) =
                    Self::pivot_pair_locks(&context, &mut borrowed, new_name, old_name)?;
                if !cn.same(&new_root) || !co.same(&put_old) {
                    return Err(FsError::Again);
                }
                (cn, co)
            };
            let prepared = view.prepare_pivot(&current_new, &current_old, &retirement)?;
            let new_root_handle = prepared.root_path()?.directory_handle()?;
            let old_view = core::mem::replace(&mut *view, prepared);
            let old_init = Self::rebind_redirected_fs_handles_locked(
                context.mount_namespace(),
                &view,
                &new_root_handle,
            );
            (old_view, old_init)
        };
        drop(old_init);
        drop(old_view);
        Ok(())
    }

    pub fn pivot_root(&self, new_name: &str, old_name: &str) -> Result<(), FsError> {
        self.pivot_authorized(
            new_name,
            old_name,
            OperationContext::current()?,
            |context, new_root, put_old| {
                for path in [new_root, put_old] {
                    lsm::hook_file_permission(&context.subject, path.inode.ino(), 1)
                        .map_err(|_| FsError::PermDenied)?;
                }
                lsm::hook_file_mount(&context.subject, 0, hash_path(new_name), 0, 0)
                    .map_err(|_| FsError::PermDenied)
            },
        )
    }

    pub fn namespace_bindings_valid(
        &self,
        source_ns: &Arc<MountNamespace>,
        target_ns: &Arc<MountNamespace>,
        state: &kernel_core::fs_context::FsContextState,
    ) -> Result<kernel_core::fs_context::NamespaceBindings, FsError> {
        struct Permit {
            _topology: spin::RwLockReadGuard<'static, ()>,
            _source: Arc<NamespaceMountTable>,
            _target: Arc<NamespaceMountTable>,
            _charge: mm::HeapCharge,
        }
        let topology = topology::read();
        let source = self.ensure_namespace_table(source_ns)?;
        let target = self.ensure_namespace_table(target_ns)?;
        let is_child_clone = target_ns
            .parent()
            .is_some_and(|p| Arc::ptr_eq(&p, source_ns));
        let (root, cwd, root_in_source, cwd_in_source) = {
            let view = source.view.read();
            let root = path::handle_path(&state.root, &view)?;
            let cwd = path::handle_path(&state.cwd, &view)?;
            let root_in_source = view.mounts.contains_key(&root.mount.id);
            let cwd_in_source = view.mounts.contains_key(&cwd.mount.id);
            (root, cwd, root_in_source, cwd_in_source)
        };
        let replacement = {
            let view = target.view.read();
            let transfer = |path: &ResolvedPath,
                            in_source: bool,
                            saved: &Option<Arc<dyn kernel_core::fs_context::FsDirectoryHandle>>|
             -> Result<
                Arc<dyn kernel_core::fs_context::FsDirectoryHandle>,
                FsError,
            > {
                if view.mounts.contains_key(&path.mount.id) {
                    return view.canonical(path)?.directory_handle();
                }
                if is_child_clone && !in_source {
                    if let Some(existing) = saved {
                        return Ok(Arc::clone(existing));
                    }
                }
                Err(FsError::CrossDev)
            };
            kernel_core::fs_context::FsContextState {
                root: Some(transfer(&root, root_in_source, &state.root)?),
                cwd: Some(transfer(&cwd, cwd_in_source, &state.cwd)?),
                generation: state.generation.checked_add(1).ok_or(FsError::Again)?,
                chrooted: state.chrooted,
            }
        };
        let bytes = mm::allocation_charge_bytes(
            core::mem::size_of::<Permit>(),
            core::mem::align_of::<Permit>(),
        )
        .map_err(|_| FsError::NoMem)?;
        let charge = mm::try_reserve_heap(HeapClass::Vfs, bytes)
            .map_err(|_| FsError::NoMem)?
            .commit()
            .map_err(|_| FsError::NoMem)?;
        let permit = alloc::boxed::Box::try_new(Permit {
            _topology: topology,
            _source: source,
            _target: target,
            _charge: charge,
        })
        .map(|permit| permit as alloc::boxed::Box<dyn core::any::Any>)
        .map_err(|_| FsError::NoMem)?;
        Ok(kernel_core::fs_context::NamespaceBindings {
            state: replacement,
            permit,
        })
    }

    pub fn find_mount_in_namespace(
        &self,
        ns: &Arc<MountNamespace>,
        name: &str,
    ) -> Result<(String, Arc<dyn FileSystem>, String), FsError> {
        let context = self.trusted_context(ns)?;
        let path = self.lookup_using(name, ResolveFlags::empty(), FinalLink::Follow, &context)?;
        // This legacy inspection API is used by namespace diagnostics. Runtime
        // resolution never selects a mount by this textual representation.
        Ok((
            crate::types::try_dirent_name("/")?,
            path.mount.fs.clone(),
            crate::types::try_dirent_name(name)?,
        ))
    }

    /// An admitted snapshot of the filesystems visible in `ns`, each once.
    ///
    /// The owners keep every filesystem alive after the view lock is released,
    /// so a concurrent namespace retirement cannot invalidate the flush targets.
    pub(crate) fn visible_filesystems(
        &self,
        ns: &Arc<MountNamespace>,
    ) -> Result<mm::AdmittedVec<Arc<dyn FileSystem>>, FsError> {
        let table = self.ensure_namespace_table(ns)?;
        let mut filesystems = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        let view = table.view.read();
        filesystems
            .try_reserve_exact(view.mounts.len())
            .map_err(|_| FsError::NoMem)?;
        for mount in view.mounts.values() {
            let seen = filesystems
                .iter()
                .any(|fs: &Arc<dyn FileSystem>| fs.fs_id() == mount.fs.fs_id());
            if !seen {
                filesystems
                    .push_reserved(mount.fs.clone())
                    .map_err(|_| FsError::NoMem)?;
            }
        }
        drop(view);
        Ok(filesystems)
    }

    /// Snapshot every distinct filesystem currently mounted in any live mount
    /// namespace. Used during clean init/system shutdown so buffered writeback
    /// caches are flushed to durable media before the guest halts.
    pub(crate) fn all_mounted_filesystems(
        &self,
    ) -> Result<mm::AdmittedVec<Arc<dyn FileSystem>>, FsError> {
        let mut tables = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        {
            let registry = self.mount_tables.read();
            tables
                .try_reserve_exact(registry.len())
                .map_err(|_| FsError::NoMem)?;
            for table in registry.values() {
                tables
                    .push_reserved(table.clone())
                    .map_err(|_| FsError::NoMem)?;
            }
        }
        let mut filesystems = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        for table in tables.iter() {
            let view = table.view.read();
            for mount in view.mounts.values() {
                let seen = filesystems
                    .iter()
                    .any(|fs: &Arc<dyn FileSystem>| fs.fs_id() == mount.fs.fs_id());
                if !seen {
                    filesystems.try_reserve(1).map_err(|_| FsError::NoMem)?;
                    filesystems
                        .push_reserved(mount.fs.clone())
                        .map_err(|_| FsError::NoMem)?;
                }
            }
        }
        Ok(filesystems)
    }

    /// Non-blocking snapshot of mounted filesystems using `try_read()` so
    /// pressure-reclaim writeback can never deadlock on an active mount/umount.
    pub(crate) fn try_all_mounted_filesystems(
        &self,
    ) -> Result<mm::AdmittedVec<Arc<dyn FileSystem>>, FsError> {
        let mut tables = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        {
            let Some(registry) = self.mount_tables.try_read() else {
                return Ok(mm::AdmittedVec::new(mm::HeapClass::Vfs));
            };
            tables
                .try_reserve_exact(registry.len())
                .map_err(|_| FsError::NoMem)?;
            for table in registry.values() {
                tables
                    .push_reserved(table.clone())
                    .map_err(|_| FsError::NoMem)?;
            }
        }
        let mut filesystems = mm::AdmittedVec::new(mm::HeapClass::Vfs);
        for table in tables.iter() {
            let Some(view) = table.view.try_read() else {
                continue;
            };
            for mount in view.mounts.values() {
                let seen = filesystems
                    .iter()
                    .any(|fs: &Arc<dyn FileSystem>| fs.fs_id() == mount.fs.fs_id());
                if !seen {
                    filesystems.try_reserve(1).map_err(|_| FsError::NoMem)?;
                    filesystems
                        .push_reserved(mount.fs.clone())
                        .map_err(|_| FsError::NoMem)?;
                }
            }
        }
        Ok(filesystems)
    }

    #[cfg(test)]
    pub(crate) fn install_test_devfs(&self) -> Arc<DevFs> {
        let devfs = DevFs::new();
        *self.devfs.write() = Some(devfs.clone());
        devfs
    }

    pub(crate) fn prepare_block_device_entries(
        &self,
        devices: &[(String, Arc<dyn BlockDevice>)],
    ) -> Result<Vec<crate::devfs::PreparedBlockDevEntry>, FsError> {
        let devfs = self
            .devfs
            .read()
            .as_ref()
            .cloned()
            .ok_or(FsError::NotFound)?;
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(devices.len())
            .map_err(|_| FsError::NoMem)?;
        for (name, dev) in devices {
            let entry = devfs.prepare_block_device_entry(name.as_str(), Arc::clone(dev))?;
            // lint-fallible: PREALLOCATED(try_reserve_exact(devices.len()) above)
            prepared.push(entry);
        }
        Ok(prepared)
    }

    pub(crate) fn commit_block_device_replacement(
        &self,
        remove_names: &[&str],
        prepared: Vec<crate::devfs::PreparedBlockDevEntry>,
    ) -> Result<(), FsError> {
        let devfs = self
            .devfs
            .read()
            .as_ref()
            .cloned()
            .ok_or(FsError::NotFound)?;
        devfs.commit_block_device_replacement(remove_names, prepared)
    }

    pub fn register_block_device(
        &self,
        name: &str,
        device: Arc<dyn BlockDevice>,
    ) -> Result<(), FsError> {
        let devfs = self
            .devfs
            .read()
            .as_ref()
            .cloned()
            .ok_or(FsError::NotFound)?;
        devfs.register_block_device(name, device)
    }

    pub fn unregister_block_device(&self, name: &str) -> Result<(), FsError> {
        let devfs = self
            .devfs
            .read()
            .as_ref()
            .cloned()
            .ok_or(FsError::NotFound)?;
        devfs.unregister_block_device(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vfs {
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .unwrap();
        vfs
    }

    fn context_at(vfs: &Vfs, root: &str, cwd: &str, uid: u32) -> OperationContext {
        let initial = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        let root = vfs
            .lookup_using(root, ResolveFlags::empty(), FinalLink::Follow, &initial)
            .unwrap();
        let cwd = vfs
            .lookup_using(cwd, ResolveFlags::empty(), FinalLink::Follow, &initial)
            .unwrap();
        let mut context = OperationContext::trusted(
            ROOT_MNT_NAMESPACE.clone(),
            kernel_core::fs_context::FsContextState {
                root: Some(root.directory_handle().unwrap()),
                cwd: Some(cwd.directory_handle().unwrap()),
                generation: 0,
                chrooted: false,
            },
        );
        context.uid = Some(uid);
        context.gid = Some(uid);
        context.fsuid = Some(uid);
        context.fsgid = Some(uid);
        context.real_uid = Some(uid);
        context.real_gid = Some(uid);
        context.has_cap_sys_admin = uid == 0;
        context.cap_effective = if uid == 0 {
            kernel_core::process::CAP_VALID_MASK
        } else {
            0
        };
        context.subject = LsmProcessCtx::new(100, 100, uid, uid, uid, uid);
        context
    }

    fn lookup(vfs: &Vfs, name: &str, context: &OperationContext) -> Result<ResolvedPath, FsError> {
        vfs.lookup_using(name, ResolveFlags::empty(), FinalLink::Follow, context)
    }

    fn pivot_fixture() -> Vfs {
        let vfs = fixture();
        for name in ["/new", "/new/put-back", "/old-work", "/jail"] {
            vfs.create_trusted(name, FileMode::directory(0o755))
                .unwrap();
        }
        vfs.create_trusted("/old-file", FileMode::regular(0o644))
            .unwrap()
            .write_at(0, b"old object")
            .unwrap();
        let mounted = RamFs::try_new().unwrap();
        {
            let topology = topology::write();
            let setup = topology.setup(0, 0);
            for name in ["old", "nested"] {
                mounted
                    .create(
                        &mounted.root_inode(),
                        name,
                        FileMode::directory(0o755),
                        &setup,
                    )
                    .unwrap();
            }
            mounted
                .create(
                    &mounted.root_inode(),
                    "new-file",
                    FileMode::regular(0o644),
                    &setup,
                )
                .unwrap();
        }
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/new", mounted)
            .unwrap();
        vfs.symlink_trusted("/new/absolute", "/new-file").unwrap();
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/new/nested",
            RamFs::try_new().unwrap(),
        )
        .unwrap();
        vfs
    }

    fn pivot(vfs: &Vfs, new_root: &str, put_old: &str) -> Result<(), FsError> {
        vfs.pivot_authorized(
            new_root,
            put_old,
            vfs.trusted_context(&ROOT_MNT_NAMESPACE)?,
            |_, _, _| Ok(()),
        )
    }

    #[test]
    fn pivot_rebinds_saved_and_delayed_fork_state_but_preserves_exact_owners() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let initial = context_at(&vfs, "/", "/", 0);
        let delayed_fork = initial.fs.clone();
        let work = context_at(&vfs, "/", "/old-work", 0);
        let jail = context_at(&vfs, "/jail", "/jail", 0);
        let original = lookup(&vfs, "/", &initial).unwrap();
        let mounted = lookup(&vfs, "/new", &initial).unwrap();
        let nested = lookup(&vfs, "/new/nested", &initial).unwrap();
        let descriptor = vfs
            .open_trusted("/old-file", OpenFlags::new(OpenFlags::O_RDONLY), 0)
            .unwrap();
        let sibling = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&sibling).unwrap();
        pivot(&vfs, "/new", "/new/old").unwrap();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        assert!(lookup(&vfs, "/", &initial).unwrap().same(&mounted));
        assert!(lookup(&vfs, "/old", &initial).unwrap().same(&original));
        assert!(lookup(&vfs, "/nested", &initial).unwrap().same(&nested));
        assert_eq!(path::render_cwd(&initial, &table.view.read()).unwrap(), "/");
        assert_eq!(
            path::render_cwd(&work, &table.view.read()).unwrap(),
            "/old/old-work"
        );
        assert_eq!(path::render_cwd(&jail, &table.view.read()).unwrap(), "/");
        assert!(matches!(
            lookup(&vfs, "/old-file", &jail),
            Err(FsError::NotFound)
        ));
        assert!(lookup(&vfs, "/absolute", &initial)
            .unwrap()
            .same(&lookup(&vfs, "/new-file", &initial).unwrap()));
        let late_child = OperationContext::trusted(ROOT_MNT_NAMESPACE.clone(), delayed_fork);
        assert!(lookup(&vfs, "/", &late_child).unwrap().same(&mounted));
        let intentional = context_at(&vfs, "/", "/old", 0);
        assert!(lookup(&vfs, ".", &intentional).unwrap().same(&original));
        assert_eq!(
            path::render_cwd(&intentional, &table.view.read()).unwrap(),
            "/old"
        );
        let sibling_context = vfs.trusted_context(&sibling).unwrap();
        assert!(lookup(&vfs, "/", &sibling_context).unwrap().same(&original));
        assert!(lookup(&vfs, "/new", &sibling_context)
            .unwrap()
            .same(&mounted));
        let inherited = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&inherited).unwrap();
        let inherited_context = OperationContext::trusted(inherited.clone(), initial.fs.clone());
        assert!(lookup(&vfs, "/", &inherited_context)
            .unwrap()
            .same(&mounted));
        drop(inherited_context);
        vfs.remove_namespace_id(inherited.id());
        vfs.remove_namespace_id(sibling.id());
        drop(table);
        drop(vfs);
        let mut bytes = [0; 10];
        assert_eq!(
            descriptor
                .as_any()
                .downcast_ref::<FileHandle>()
                .unwrap()
                .read(&mut bytes)
                .unwrap(),
            10
        );
        assert_eq!(&bytes, b"old object");
    }

    #[test]
    fn pivot_composes_repeated_transitions_and_enforces_history_bound() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let initial = context_at(&vfs, "/", "/", 0);
        let original = lookup(&vfs, "/", &initial).unwrap();
        let mounted = lookup(&vfs, "/new", &initial).unwrap();
        pivot(&vfs, "/new", "/new/old").unwrap();
        let intentional = context_at(&vfs, "/old", "/old", 0);
        assert!(lookup(&vfs, "/", &intentional).unwrap().same(&original));
        for count in 1..path::MAX_ROOT_TRANSITIONS {
            if count % 2 == 1 {
                pivot(&vfs, "/old", "/old/new/put-back").unwrap();
            } else {
                pivot(&vfs, "/new/put-back", "/new/put-back/old").unwrap();
            }
            let expected = if count % 2 == 1 { &original } else { &mounted };
            assert!(lookup(&vfs, "/", &initial).unwrap().same(expected));
            assert!(lookup(&vfs, "/", &intentional).unwrap().same(expected));
        }
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let epoch = table.view.read().epoch;
        assert!(matches!(
            pivot(&vfs, "/new/put-back", "/new/put-back/old"),
            Err(FsError::NoMem)
        ));
        assert_eq!(table.view.read().epoch, epoch);
        assert_eq!(
            table.view.read().transitions.len(),
            path::MAX_ROOT_TRANSITIONS
        );
        assert!(lookup(&vfs, "/", &initial).unwrap().same(&original));
    }

    #[test]
    fn detached_cwd_crossings_rejoin_current_graph_after_pivot() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        vfs.create_trusted("/detached", FileMode::directory(0o755))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/detached", RamFs::try_new().unwrap())
            .unwrap();
        let saved = context_at(&vfs, "/", "/detached", 0);
        let confined = context_at(&vfs, "/detached", "/detached", 0);
        let detached = lookup(&vfs, ".", &saved).unwrap();
        let initial = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        let old_root = lookup(&vfs, "/", &initial).unwrap();
        let new_root = lookup(&vfs, "/new", &initial).unwrap();
        vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, "/detached")
            .unwrap();
        pivot(&vfs, "/new", "/new/old").unwrap();
        assert!(lookup(&vfs, ".", &saved).unwrap().same(&detached));
        assert!(lookup(&vfs, "..", &saved).unwrap().same(&old_root));
        assert!(lookup(&vfs, "../..", &saved).unwrap().same(&new_root));
        assert!(lookup(&vfs, "/", &saved).unwrap().same(&new_root));
        assert!(lookup(&vfs, "../..", &confined).unwrap().same(&detached));
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        assert!(matches!(
            path::render_cwd(&saved, &table.view.read()),
            Err(FsError::NotFound)
        ));
    }

    #[test]
    fn setns_normalizes_source_history_then_stamps_target_view() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let state = context_at(&vfs, "/", "/", 0).fs;
        let sibling = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&sibling).unwrap();
        let mounted = lookup(
            &vfs,
            "/new",
            &vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap(),
        )
        .unwrap();
        pivot(&vfs, "/new", "/new/old").unwrap();
        let bindings = vfs
            .namespace_bindings_valid(&ROOT_MNT_NAMESPACE, &sibling, &state)
            .unwrap();
        let normalized = bindings.state;
        drop(bindings.permit);
        assert_eq!(normalized.generation, state.generation + 1);
        let context = OperationContext::trusted(sibling.clone(), normalized);
        assert!(lookup(&vfs, "/", &context).unwrap().same(&mounted));
        assert!(lookup(&vfs, "/new-file", &context).is_ok());
        // The target has a different (empty) history; source normalization must
        // not interpret its root as the old source epoch-zero namespace root.
        assert_eq!(
            vfs.ensure_namespace_table(&sibling)
                .unwrap()
                .view
                .read()
                .epoch,
            0
        );
        vfs.umount_in_namespace(&sibling, "/new/nested").unwrap();
        vfs.umount_in_namespace(&sibling, "/new").unwrap();
        assert!(matches!(
            vfs.namespace_bindings_valid(&ROOT_MNT_NAMESPACE, &sibling, &state),
            Err(FsError::CrossDev)
        ));
        assert!(context.fs.root.is_some());
        vfs.remove_namespace_id(sibling.id());
    }

    #[test]
    fn pivot_invalid_relations_and_reentrant_hook_preserve_namespace() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let root = table.root().unwrap();
        for (new_root, put_old) in [
            ("/", "/new/old"),
            ("/old-work", "/old-work"),
            ("/new", "/old-work"),
            ("/new", "/new/nested"),
        ] {
            assert!(matches!(
                pivot(&vfs, new_root, put_old),
                Err(FsError::Invalid)
            ));
            assert!(table.root().unwrap().same(&root));
            assert_eq!(table.view.read().epoch, 0);
        }
        let denied = context_at(&vfs, "/", "/", 1000);
        assert!(matches!(
            vfs.pivot_authorized("/new", "/new/old", denied, |_, _, _| Ok(())),
            Err(FsError::NotPermitted)
        ));
        let jailed = context_at(&vfs, "/jail", "/jail", 0);
        assert!(matches!(
            vfs.pivot_authorized("/", "/", jailed, |_, _, _| Ok(())),
            Err(FsError::NotPermitted)
        ));
        let context = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        assert!(matches!(
            vfs.pivot_authorized("/new", "/new/old", context, |_, _, _| {
                vfs.rename_trusted("/new/old", "/new/changed", false)?;
                vfs.create_trusted("/new/old", FileMode::directory(0o755))?;
                Ok(())
            }),
            Err(FsError::Again)
        ));
        assert!(table.root().unwrap().same(&root));
        assert_eq!(table.view.read().epoch, 0);
    }

    #[test]
    fn pivot_root_same_dir_allows_lazy_detach_and_second_umount_einval() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let epoch_before = table.view.read().epoch;
        let old_root_handle = table.root().unwrap().directory_handle().unwrap();
        let new_root_ctx = context_at(&vfs, "/", "/new", 0);
        // Linux OCI container runtime pattern (`runc`/`crun`): `pivot_root(".", ".")`
        // mounts old_root on top of new_root.
        vfs.pivot_authorized(".", ".", new_root_ctx, |_, _, _| Ok(()))
            .expect("pivot_root(\".\", \".\") must succeed");
        let pivoted_root = table.root().unwrap();
        assert!(table.view.read().epoch > epoch_before);

        // Simulate `fchdir(oldroot)` after `pivot_root(".", ".")`: cwd points to the
        // stacked old_root mount at the new epoch, while fs.root is the new root.
        let mut oldroot_cwd_state = path::initial_state(&pivoted_root).unwrap();
        let old_root_rebased = {
            let view = table.view.read();
            let rp = path::handle_path(&Some(old_root_handle), &view).unwrap();
            let old_rp = view
                .mounts
                .values()
                .find(|m| {
                    m.parent_id == pivoted_root.mount.id
                        && m.covered_ino == pivoted_root.inode.ino()
                })
                .expect("old root stacked on new root")
                .root(view.epoch);
            let _ = rp;
            old_rp
        };
        oldroot_cwd_state.cwd = Some(old_root_rebased.directory_handle().unwrap());
        let detach_ctx1 =
            OperationContext::trusted(ROOT_MNT_NAMESPACE.clone(), oldroot_cwd_state.clone());
        let detach_ctx2 = OperationContext::trusted(ROOT_MNT_NAMESPACE.clone(), oldroot_cwd_state);

        // First `umount2(".", MNT_DETACH)` detaches old_root.
        vfs.umount2_syscall_with_context(".", 2 /* MNT_DETACH */, true, Some(detach_ctx1))
            .expect("first umount2(\".\", MNT_DETACH) must detach oldroot");

        // Second `umount2(".", MNT_DETACH)` from the already-detached cwd must
        // return EINVAL (not EACCES), matching Linux `crun` `do_pivot` loop.
        assert_eq!(
            vfs.umount2_syscall_with_context(".", 2 /* MNT_DETACH */, true, Some(detach_ctx2)),
            Err(kernel_core::SyscallError::EINVAL)
        );
    }

    #[test]
    fn mkdir_dot_dotdot_and_root_return_exists() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        for path in [".", "..", "/"] {
            let ctx = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
            assert!(
                matches!(
                    vfs.create_using(path, FileMode::directory(0o755), ctx),
                    Err(FsError::Exists)
                ),
                "mkdir({path}) must return EEXIST"
            );
        }
    }

    #[test]
    fn non_seekable_o_append_writes_through_without_enosys() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = Vfs::new();
        let devfs = crate::devfs::DevFs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", devfs)
            .unwrap();
        let ctx = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        let fd = vfs
            .open_at_with_resolve_using(
                -100,
                "/null",
                OpenFlags(OpenFlags::O_WRONLY | OpenFlags::O_APPEND),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ctx,
            )
            .expect("open /null O_WRONLY|O_APPEND");
        let fh = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert_eq!(fh.write(b"hello-append"), Ok(12));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn pivot_graph_preparation_reclaims_each_allocator_failure_without_publication() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let context = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        let retirement = vfs.retirement().unwrap();
        let (new_root, put_old) =
            Vfs::pivot_pair(&context, &table.view.read(), "/new", "/new/old").unwrap();
        let baseline = mm::heap_class_snapshot(HeapClass::Vfs);
        crate::allocation_probe::begin_counting();
        let prepared = table
            .view
            .read()
            .prepare_pivot(&new_root, &put_old, &retirement)
            .unwrap();
        let allocations = crate::allocation_probe::end_counting();
        drop(prepared);
        assert!(allocations >= 7);
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
        for fail_at in 0..allocations {
            crate::allocation_probe::fail_allocations_from(fail_at);
            let result = table
                .view
                .read()
                .prepare_pivot(&new_root, &put_old, &retirement);
            let failed = crate::allocation_probe::finish_failure();
            assert!(
                matches!(result, Err(FsError::NoMem)),
                "graph allocation {fail_at} did not return ENOMEM"
            );
            assert!(failed, "allocation {fail_at} was not exercised");
            assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
            assert_eq!(table.view.read().epoch, 0);
            assert_eq!(table.view.read().transitions.len(), 0);
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn actual_pivot_allocation_failures_preserve_graph_and_saved_bindings() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = pivot_fixture();
        let context = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
        crate::allocation_probe::begin_counting();
        vfs.pivot_authorized("/new", "/new/old", context, |_, _, _| Ok(()))
            .unwrap();
        let allocations = crate::allocation_probe::end_counting();
        drop(vfs);
        assert!(allocations >= 7);
        for fail_at in 0..allocations {
            let vfs = pivot_fixture();
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let context = vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap();
            let saved = context.fs.clone();
            let root = table.root().unwrap();
            let baseline = mm::heap_class_snapshot(HeapClass::Vfs);
            crate::allocation_probe::fail_allocations_from(fail_at);
            let result = vfs.pivot_authorized("/new", "/new/old", context, |_, _, _| Ok(()));
            let failed = crate::allocation_probe::finish_failure();
            assert!(failed);
            assert!(
                matches!(result, Err(FsError::NoMem)),
                "pivot allocation {fail_at} did not return ENOMEM"
            );
            assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
            let view = table.view.read();
            assert!(Arc::ptr_eq(&view.root_path().unwrap().mount, &root.mount));
            assert!(path::handle_path(&saved.root, &view).unwrap().same(&root));
            assert!(path::handle_path(&saved.cwd, &view).unwrap().same(&root));
            assert_eq!(view.epoch, 0);
            assert!(view.transitions.is_empty());
        }
    }

    #[test]
    fn pivot_rejects_missing_parent_and_logical_cycle_without_publication() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        for cycle in [false, true] {
            let vfs = pivot_fixture();
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let retirement = vfs.retirement().unwrap();
            let first = Mount::try_new(RamFs::try_new().unwrap(), None, &retirement).unwrap();
            let second =
                Mount::try_new(RamFs::try_new().unwrap(), Some(&first.root(0)), &retirement)
                    .unwrap();
            {
                let mut view = table.write_view();
                view.mounts.try_insert(second.id, second.clone()).unwrap();
                if cycle {
                    // Immutable Arc ownership stays acyclic, while the selected
                    // map's stable-ID graph deliberately contains A -> B -> A.
                    let replacement = Mount::try_represent(
                        first.id,
                        first.fs.clone(),
                        Some(&second.root(0)),
                        &retirement,
                    )
                    .unwrap();
                    view.mounts.try_insert(replacement.id, replacement).unwrap();
                }
            }
            let root = table.root().unwrap();
            let count = table.view.read().mounts.len();
            let baseline = mm::heap_class_snapshot(HeapClass::Vfs);
            assert!(matches!(
                pivot(&vfs, "/new", "/new/old"),
                Err(FsError::Invalid)
            ));
            assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
            let view = table.view.read();
            assert!(Arc::ptr_eq(&view.root_path().unwrap().mount, &root.mount));
            assert_eq!(view.mounts.len(), count);
            assert_eq!(view.epoch, 0);
            assert!(view.transitions.is_empty());
        }
    }

    #[test]
    fn components_apply_search_and_symlinks_before_parent_traversal() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        for (name, mode) in [
            ("/blocked", 0),
            ("/public", 0o755),
            ("/other", 0o755),
            ("/other/sub", 0o755),
        ] {
            vfs.create_trusted(name, FileMode::directory(mode)).unwrap();
        }
        vfs.create_trusted("/regular", FileMode::regular(0o644))
            .unwrap();
        let target = vfs
            .create_trusted("/other/file", FileMode::regular(0o644))
            .unwrap();
        vfs.symlink_trusted("/jump", "/other/sub").unwrap();
        let context = context_at(&vfs, "/", "/", 1000);
        assert!(matches!(
            lookup(&vfs, "/blocked/../public", &context),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(
            lookup(&vfs, "/regular/../public", &context),
            Err(FsError::NotDir)
        ));
        assert_eq!(
            lookup(&vfs, "/jump/../file", &context).unwrap().inode.ino(),
            target.ino()
        );
        assert!(matches!(
            lookup(&vfs, "/regular/", &context),
            Err(FsError::NotDir)
        ));
    }

    #[test]
    fn no_xdev_checks_absolute_link_reset_and_keeps_in_root_anchor() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        for directory in ["/mounted", "/alias"] {
            vfs.create_trusted(directory, FileMode::directory(0o755))
                .unwrap();
        }
        let host = vfs
            .create_trusted("/hostfile", FileMode::regular(0o644))
            .unwrap();
        vfs.symlink_trusted("/hostlink", "/hostfile").unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/mounted", RamFs::try_new().unwrap())
            .unwrap();
        let inner = vfs
            .create_trusted("/mounted/hostfile", FileMode::regular(0o644))
            .unwrap();
        vfs.symlink_trusted("/mounted/jump", "/hostfile").unwrap();
        let mounted = context_at(&vfs, "/", "/mounted", 0);
        assert!(matches!(
            vfs.lookup_using(
                "jump",
                ResolveFlags::from_bits(1),
                FinalLink::Follow,
                &mounted
            ),
            Err(FsError::CrossDev)
        ));
        assert_eq!(
            lookup(&vfs, "jump", &mounted).unwrap().inode.fs_id(),
            host.fs_id()
        );
        let anchored = vfs
            .lookup_using(
                "jump",
                ResolveFlags::from_bits(1 | 16),
                FinalLink::Follow,
                &mounted,
            )
            .unwrap();
        assert_eq!(
            (anchored.inode.fs_id(), anchored.inode.ino()),
            (inner.fs_id(), inner.ino())
        );
        let root = context_at(&vfs, "/", "/", 0);
        assert!(vfs
            .lookup_using(
                "hostlink",
                ResolveFlags::from_bits(1),
                FinalLink::Follow,
                &root
            )
            .is_ok());
        let filesystem = lookup(&vfs, "/", &root).unwrap().mount.fs.clone();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/alias", filesystem)
            .unwrap();
        let alias = context_at(&vfs, "/", "/alias", 0);
        assert!(matches!(
            vfs.lookup_using(
                "hostlink",
                ResolveFlags::from_bits(1),
                FinalLink::Follow,
                &alias
            ),
            Err(FsError::CrossDev)
        ));
        let confined = context_at(&vfs, "/alias", "/alias", 0);
        assert!(vfs
            .lookup_using(
                "hostlink",
                ResolveFlags::from_bits(1),
                FinalLink::Follow,
                &confined
            )
            .is_ok());
    }

    #[test]
    fn every_component_is_bounded_before_lookup_or_missing_create() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        let long = "x".repeat(256);
        let absolute = alloc::format!("/{long}");
        let intermediate = alloc::format!("/{long}/leaf");
        vfs.symlink_trusted("/expanded", &absolute).unwrap();
        let root = vfs
            .ensure_namespace_table(&ROOT_MNT_NAMESPACE)
            .unwrap()
            .root()
            .unwrap();
        let baseline = mm::heap_class_snapshot(HeapClass::Vfs);
        let ramfs_baseline = mm::heap_class_snapshot(HeapClass::RamFs);
        for name in [&absolute, &intermediate, "/expanded"] {
            assert!(matches!(vfs.stat_trusted(name), Err(FsError::NameTooLong)));
            assert!(matches!(
                vfs.open_trusted(
                    name,
                    OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDWR),
                    0o600
                ),
                Err(FsError::NameTooLong)
            ));
            assert!(matches!(
                root.mount.fs.lookup(&root.inode, &long),
                Err(FsError::NotFound)
            ));
            assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), baseline);
            assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), ramfs_baseline);
        }
        let valid = alloc::format!("/{}", "v".repeat(255));
        assert!(vfs.create_trusted(&valid, FileMode::regular(0o600)).is_ok());
        assert!(vfs.stat_trusted(&valid).is_ok());
    }

    #[test]
    fn dangling_create_final_link_policy_and_shared_expansion_budget() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.symlink_trusted("/link", "/target").unwrap();
        let descriptor = vfs
            .open_trusted(
                "/link",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDWR),
                0o600,
            )
            .unwrap();
        descriptor
            .as_any()
            .downcast_ref::<FileHandle>()
            .unwrap()
            .write(b"target bytes")
            .unwrap();
        assert_eq!(vfs.stat_trusted("/target").unwrap().size, 12);
        assert!(matches!(
            vfs.open_trusted("/link", OpenFlags::new(OpenFlags::O_NOFOLLOW), 0),
            Err(FsError::SymlinkLoop)
        ));
        assert!(matches!(
            vfs.open_trusted(
                "/link",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_EXCL),
                0o600
            ),
            Err(FsError::Exists)
        ));
        let context = context_at(&vfs, "/", "/", 0);
        assert!(vfs
            .lookup_using("/link", ResolveFlags::empty(), FinalLink::Return, &context)
            .unwrap()
            .inode
            .is_symlink());
        for index in 0..40 {
            let name = alloc::format!("/s{index}");
            let target = if index == 39 {
                String::from("/target")
            } else {
                alloc::format!("/s{}", index + 1)
            };
            vfs.symlink_trusted(&name, &target).unwrap();
        }
        assert!(lookup(&vfs, "/s0", &context).is_ok());
        vfs.symlink_trusted("/too-many", "/s0").unwrap();
        assert!(matches!(
            lookup(&vfs, "/too-many", &context),
            Err(FsError::SymlinkLoop)
        ));
    }

    #[test]
    fn cwd_identity_survives_rename_and_never_follows_replacement() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/a", FileMode::directory(0o755))
            .unwrap();
        let old = vfs
            .create_trusted("/a/b", FileMode::directory(0o755))
            .unwrap();
        let context = context_at(&vfs, "/", "/a/b", 0);
        vfs.rename_trusted("/a", "/renamed", false).unwrap();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        assert_eq!(
            path::render_cwd(&context, &table.view.read()).unwrap(),
            "/renamed/b"
        );
        vfs.unlink_trusted("/renamed/b", Some(true)).unwrap();
        let replacement = vfs
            .create_trusted("/renamed/b", FileMode::directory(0o755))
            .unwrap();
        assert_ne!(old.ino(), replacement.ino());
        assert_eq!(lookup(&vfs, ".", &context).unwrap().inode.ino(), old.ino());
        assert!(matches!(
            path::render_cwd(&context, &table.view.read()),
            Err(FsError::NotFound)
        ));
        assert_eq!(
            lookup(&vfs, "..", &context).unwrap().inode.ino(),
            vfs.stat_trusted("/renamed").unwrap().ino
        );
        assert!(matches!(
            vfs.create_using("new", FileMode::regular(0o600), context),
            Err(FsError::NotFound)
        ));
        assert!(matches!(
            vfs.stat_trusted("/renamed/b/new"),
            Err(FsError::NotFound)
        ));
    }

    #[test]
    fn outside_root_cwd_and_resolve_confinement_fail_closed() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        lsm::init();
        let vfs = fixture();
        vfs.create_trusted("/jail", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/jail/work", FileMode::directory(0o755))
            .unwrap();
        let context = context_at(&vfs, "/jail", "/jail/work", 0);
        vfs.rename_trusted("/jail/work", "/outside", false).unwrap();
        assert!(matches!(
            lookup(&vfs, ".", &context),
            Err(FsError::PermDenied)
        ));
        assert_eq!(
            lookup(&vfs, "/", &context).unwrap().inode.ino(),
            vfs.stat_trusted("/jail").unwrap().ino
        );
        let context = context_at(&vfs, "/", "/jail", 0);
        assert!(matches!(
            vfs.lookup_using(
                "../outside",
                ResolveFlags::from_bits(8),
                FinalLink::Follow,
                &context
            ),
            Err(FsError::CrossDev)
        ));
        assert!(matches!(
            vfs.lookup_using(
                "/outside",
                ResolveFlags::from_bits(8),
                FinalLink::Follow,
                &context
            ),
            Err(FsError::CrossDev)
        ));
        assert_eq!(
            vfs.lookup_using(
                "/",
                ResolveFlags::from_bits(16),
                FinalLink::Follow,
                &context
            )
            .unwrap()
            .inode
            .ino(),
            vfs.stat_trusted("/jail").unwrap().ino
        );
        assert_eq!(
            vfs.lookup_using(
                ".",
                ResolveFlags::from_bits(32),
                FinalLink::Follow,
                &context
            )
            .unwrap()
            .inode
            .ino(),
            vfs.stat_trusted("/jail").unwrap().ino
        );
        assert!(matches!(
            vfs.lookup_using(
                "uncached_child",
                ResolveFlags::from_bits(32),
                FinalLink::Follow,
                &context
            ),
            Err(FsError::Again)
        ));
    }

    #[test]
    fn mount_identity_current_covered_ancestry_and_live_handle_ownership() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        for name in ["/one", "/two"] {
            vfs.create_trusted(name, FileMode::directory(0o755))
                .unwrap();
        }
        let mounted = RamFs::try_new().unwrap();
        let weak = Arc::downgrade(&mounted);
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/one", mounted.clone())
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/two", mounted.clone())
            .unwrap();
        let descriptor = vfs
            .open_trusted(
                "/one/held",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDWR),
                0o600,
            )
            .unwrap();
        descriptor
            .as_any()
            .downcast_ref::<FileHandle>()
            .unwrap()
            .write(b"held")
            .unwrap();
        let context = context_at(&vfs, "/", "/one", 0);
        assert!(matches!(
            vfs.lookup_using(
                "../two",
                ResolveFlags::from_bits(1),
                FinalLink::Follow,
                &context
            ),
            Err(FsError::CrossDev)
        ));
        vfs.create_trusted("/parent", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/parent/sub", FileMode::directory(0o755))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/parent/sub", mounted.clone())
            .unwrap();
        let sub_ctx = context_at(&vfs, "/", "/parent/sub", 0);
        // Renaming a live mountpoint itself must fail with EBUSY (Linux parity).
        assert!(matches!(
            vfs.rename_trusted("/one", "/moved", false),
            Err(FsError::Busy)
        ));
        // Renaming an ancestor of a mountpoint succeeds and updates rendered CWD.
        vfs.rename_trusted("/parent", "/moved_parent", false)
            .unwrap();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        assert_eq!(
            path::render_cwd(&sub_ctx, &table.view.read()).unwrap(),
            "/moved_parent/sub"
        );
        assert!(matches!(
            vfs.unlink_trusted("/moved_parent/sub", Some(true)),
            Err(FsError::Busy)
        ));
        vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, "/moved_parent/sub")
            .unwrap();
        vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, "/one")
            .unwrap();
        vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, "/two")
            .unwrap();
        vfs.unlink_trusted("/moved_parent/sub", Some(true)).unwrap();
        vfs.create_trusted("/moved_parent/sub", FileMode::directory(0o755))
            .unwrap();
        assert!(matches!(
            path::render_cwd(&sub_ctx, &table.view.read()),
            Err(FsError::NotFound)
        ));
        drop(sub_ctx);
        drop(context);
        drop(mounted);
        assert!(
            weak.upgrade().is_some(),
            "descriptor retains filesystem after both namespace edges disappear"
        );
        assert_eq!(descriptor.stat().unwrap().size, 4);
        drop(descriptor);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn missing_context_never_authorizes_root_and_creators_store_host_ids() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        assert!(matches!(
            OperationContext::current(),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(vfs.stat("/"), Err(FsError::PermDenied)));
        assert!(matches!(
            vfs.create("/unauthorized", FileMode::regular(0o600)),
            Err(FsError::PermDenied)
        ));
        vfs.create_trusted("/public", FileMode::directory(0o777))
            .unwrap();
        let mut context = context_at(&vfs, "/", "/public", 0x123456);
        context.gid = Some(0x234567);
        context.fsgid = Some(0x234567);
        let file = vfs
            .create_using("owned", FileMode::regular(0o600), context)
            .unwrap();
        let stat = file.stat().unwrap();
        assert_eq!((stat.uid, stat.gid), (0x123456, 0x234567));
        let other = context_at(&vfs, "/", "/public", 0x987654);
        assert!(!other.permits(&stat, true, false, false));
    }

    #[test]
    fn access_uses_complete_group_membership_and_mediates_exact_masks() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/access", FileMode::directory(0o777))
            .unwrap();
        let mut owner = context_at(&vfs, "/", "/access", 2000);
        owner.gid = Some(3333);
        owner.fsgid = Some(3333);
        let inode = vfs
            .create_using("group-denies", FileMode::regular(0o004), owner)
            .unwrap();
        let make_context = |member| {
            let mut context = context_at(&vfs, "/", "/access", 1000);
            if member {
                context.groups.try_push(3333).unwrap();
            }
            context
        };
        assert!(matches!(
            vfs.access_authorized("group-denies", 4, make_context(true), |_, _, _| Ok(())),
            Err(FsError::PermDenied)
        ));
        assert!(vfs
            .access_authorized(
                "group-denies",
                4,
                make_context(false),
                |context, path, mask| {
                    assert_eq!(context.uid, Some(1000));
                    assert_eq!(path.inode.ino(), inode.ino());
                    assert_eq!(mask, 4);
                    Ok(())
                }
            )
            .is_ok());
        assert!(matches!(
            vfs.access_authorized("group-denies", 0, make_context(true), |_, _, mask| {
                assert_eq!(mask, 0);
                Err(FsError::PermDenied)
            }),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(
            vfs.access_authorized("group-denies", 8, make_context(false), |_, _, _| panic!(
                "invalid mask reached hook"
            )),
            Err(FsError::Invalid)
        ));
        assert!(matches!(
            vfs.access("/access/group-denies", 0),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(
            vfs.access_authorized("group-denies", 4, make_context(false), |_, _, _| {
                vfs.rename_trusted("/access/group-denies", "/access/moved", false)?;
                vfs.create_trusted("/access/group-denies", FileMode::regular(0o004))?;
                Ok(())
            }),
            Err(FsError::Again)
        ));
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn access_context_fails_new_admission_but_derives_existing_span_behind_writer() {
        use kernel_core::process::{Process, ProcessNameSnapshot};
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/public", FileMode::regular(0o004))
            .unwrap();
        let pid = 0x1014;
        let process = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("vfs-access", ""),
            120,
        )
        .unwrap();
        process
            .lock()
            .fs
            .replace(vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap().fs);
        let credentials = process.lock().shared_credentials();
        let authorization = credentials.begin_authorization();
        credentials.with_hosted_pending_writer(|| {
            assert!(credentials.try_read().is_none());
            assert!(matches!(
                OperationContext::from_process(pid, process.clone(), None),
                Err(FsError::PermDenied)
            ));
            let derived =
                OperationContext::from_process(pid, process.clone(), Some(&authorization)).unwrap();
            assert_eq!(derived.uid, Some(65534));
            vfs.access_authorized("/public", 4, derived, |context, _, mask| {
                assert_eq!((context.subject.euid, mask), (65534, 4));
                assert!(context.authorization.is_some());
                Ok(())
            })
            .unwrap();
        });
        assert!(OperationContext::from_process(pid, process.clone(), None).is_ok());
        process
            .lock()
            .fs
            .replace(kernel_core::fs_context::FsContextState {
                root: None,
                cwd: None,
                generation: 0,
                chrooted: false,
            });
        assert!(matches!(
            OperationContext::from_process(pid, process, Some(&authorization)),
            Err(FsError::PermDenied)
        ));
    }

    #[test]
    fn access_matches_host_inode_owner_after_namespace_id_mapping() {
        use kernel_core::process::{Process, ProcessNameSnapshot};
        use kernel_core::user_namespace::{UidGidMapping, UserNamespace};
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/access", FileMode::directory(0o777))
            .unwrap();
        let mut owner = context_at(&vfs, "/", "/access", 70001);
        owner.gid = Some(70002);
        owner.fsgid = Some(70002);
        let inode = vfs
            .create_using("owned", FileMode::regular(0o600), owner)
            .unwrap();
        let nobody_owner = context_at(&vfs, "/", "/access", 65534);
        vfs.create_using("nobody_owned", FileMode::regular(0o600), nobody_owner)
            .unwrap();
        vfs.create_trusted("/access/world_rw", FileMode::regular(0o666))
            .unwrap();
        let namespace = UserNamespace::new_child(kernel_core::ROOT_USER_NAMESPACE.clone()).unwrap();
        let pid = 0x2014;
        let process = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("mapped-access", ""),
            120,
        )
        .unwrap();
        {
            let mut proc = process.lock();
            proc.fs
                .replace(vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap().fs);
            proc.user_ns = namespace.clone();
        }
        // Issue #387: an unmapped child user namespace must still construct an
        // OperationContext so world-accessible paths (`other` bits) work, while
        // private files (including owner 65534 / nobody) remain denied and inode
        // creation fails closed with EOVERFLOW.
        let unmapped = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(
            (
                unmapped.uid,
                unmapped.gid,
                unmapped.fsuid,
                unmapped.fsgid,
                unmapped.real_uid,
                unmapped.real_gid,
            ),
            (None, None, None, None, None, None)
        );
        assert!(vfs
            .access_authorized("/access/world_rw", 6, unmapped, |_, _, _| Ok(()))
            .is_ok());
        let unmapped_owned = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(
            vfs.access_authorized("/access/owned", 4, unmapped_owned, |_, _, _| Ok(()))
                .err(),
            Some(FsError::PermDenied)
        );
        let unmapped_nobody = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(
            vfs.access_authorized("/access/nobody_owned", 4, unmapped_nobody, |_, _, _| Ok(()))
                .err(),
            Some(FsError::PermDenied)
        );
        let unmapped_create = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(
            vfs.create_using("/access/newfile", FileMode::regular(0o644), unmapped_create)
                .err(),
            Some(FsError::Overflow)
        );

        namespace
            .set_uid_map_from_parent(
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                alloc::vec![UidGidMapping {
                    ns_id: 65534,
                    host_id: 70001,
                    count: 1
                }],
                &kernel_core::ROOT_USER_NAMESPACE,
                0,
                true,
                true,
            )
            .unwrap();
        namespace
            .set_gid_map_from_parent(
                // lint-fallible: INFALLIBLE-OK(hosted unit test)
                alloc::vec![UidGidMapping {
                    ns_id: 65534,
                    host_id: 70002,
                    count: 1
                }],
                &kernel_core::ROOT_USER_NAMESPACE,
                0,
                true,
                true,
            )
            .unwrap();
        let context = OperationContext::from_process(pid, process, None).unwrap();
        assert_eq!((context.uid, context.gid), (Some(70001), Some(70002)));
        assert_eq!(
            namespace.map_uid_to_ns(inode.stat().unwrap().uid),
            Some(65534)
        );
        vfs.access_authorized("/access/owned", 6, context, |context, path, mask| {
            assert_eq!(
                (context.subject.euid, path.inode.stat()?.uid, mask),
                (70001, 70001, 6)
            );
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn stored_cwd_and_root_are_not_retargeted_by_a_later_overmount() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/covered", FileMode::directory(0o755))
            .unwrap();
        let underlying = vfs
            .create_trusted("/covered/child", FileMode::regular(0o644))
            .unwrap();
        let cwd = context_at(&vfs, "/", "/covered", 0);
        let root = context_at(&vfs, "/covered", "/covered", 0);
        let mounted = RamFs::try_new().unwrap();
        let replacement = mounted
            .create(
                &mounted.root_inode(),
                "child",
                FileMode::regular(0o644),
                &topology::write().setup(0, 0),
            )
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/covered", mounted)
            .unwrap();
        assert_eq!(
            lookup(&vfs, "child", &cwd).unwrap().inode.fs_id(),
            underlying.fs_id()
        );
        assert_eq!(
            lookup(&vfs, "/child", &root).unwrap().inode.fs_id(),
            underlying.fs_id()
        );
        let absolute = lookup(&vfs, "/covered/child", &cwd).unwrap();
        assert_eq!(
            (absolute.inode.fs_id(), absolute.inode.ino()),
            (replacement.fs_id(), replacement.ino())
        );
    }

    #[test]
    fn create_mode_applies_to_later_opens_and_preserves_open_authorization() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/work", FileMode::directory(0o777))
            .unwrap();
        let user = || {
            let mut ctx = context_at(&vfs, "/", "/work", 1000);
            ctx.umask = 0;
            ctx
        };
        let create = OpenFlags::O_CREAT | OpenFlags::O_RDWR;
        let open = |name: &str, flags| {
            vfs.open_with_resolve_using(
                name,
                OpenFlags::new(flags),
                0o666,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                user(),
            )
        };
        for (name, mode, extra) in [
            ("readonly", 0o444, 0),
            ("exclusive", 0o444, OpenFlags::O_EXCL),
            ("private", 0, OpenFlags::O_TRUNC),
        ] {
            let mut checked = false;
            let file = vfs
                .open_authorized(
                    name,
                    OpenFlags::new(create | extra),
                    mode,
                    ResolveFlags::empty(),
                    PreparedFileHandle::try_new,
                    user(),
                    |_, _, st| {
                        checked = true;
                        assert_eq!(st.uid, 1000);
                        assert_eq!(st.mode.perm & 0o777, mode);
                        Ok(())
                    },
                )
                .unwrap();
            assert!(checked);
            let inode = lookup(&vfs, name, &user()).unwrap().inode;
            // A write after creation must survive the delayed open finalizer.
            inode.write_at(0, b"seed").unwrap();
            finish_open(file.as_ref()).unwrap();
            assert_eq!(inode.stat().unwrap().size, 4);
            let handle = file.as_any().downcast_ref::<FileHandle>().unwrap();
            assert_eq!(handle.write(b"ok").unwrap(), 2);
            drop(file);
            for flags in [
                create,
                OpenFlags::O_WRONLY,
                OpenFlags::O_WRONLY | OpenFlags::O_TRUNC,
            ] {
                assert_eq!(open(name, flags).err(), Some(FsError::PermDenied));
            }
            assert_eq!(inode.stat().unwrap().size, 4);
            assert_eq!(
                open(name, create | OpenFlags::O_EXCL).err(),
                Some(FsError::Exists)
            );
        }

        // O_CREAT on an existing writable file still honors O_TRUNC.
        let existing = open("existing", create).unwrap();
        finish_open(existing.as_ref()).unwrap();
        let inode = lookup(&vfs, "existing", &user()).unwrap().inode;
        inode.write_at(0, b"old").unwrap();
        let reopen = open("existing", create | OpenFlags::O_TRUNC).unwrap();
        assert_eq!(inode.stat().unwrap().size, 3);
        finish_open(reopen.as_ref()).unwrap();
        assert_eq!(inode.stat().unwrap().size, 0);

        let mut checked = false;
        let denied = vfs.open_authorized(
            "restricted",
            OpenFlags::new(create),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            user(),
            |_, _, _| {
                checked = true;
                Err(FsError::PermDenied)
            },
        );
        assert!(checked && matches!(denied, Err(FsError::PermDenied)));

        // A replacement cannot inherit the original creator's authorization.
        let stale = vfs.open_authorized(
            "racing",
            OpenFlags::new(create),
            0o444,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            user(),
            |_, _, _| {
                vfs.rename_trusted("/work/racing", "/work/old", false)?;
                vfs.create_trusted("/work/racing", FileMode::regular(0o444))?;
                Ok(())
            },
        );
        assert!(matches!(stale, Err(FsError::Again)));

        // A userspace-blocking (FUSE) create race returning Exists on a
        // non-exclusive O_CREAT must retry and apply normal DAC checks to the
        // winning inode instead of leaking spurious EAGAIN.
        struct BlockingRaceFs {
            inner: Arc<crate::ramfs::RamFs>,
            winner_mode: core::sync::atomic::AtomicU16,
        }
        impl FileSystem for BlockingRaceFs {
            fn fs_id(&self) -> u64 {
                self.inner.fs_id()
            }
            fn fs_type(&self) -> &'static str {
                "fuse_race_test"
            }
            fn is_userspace_blocking(&self) -> bool {
                true
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.inner.root_inode()
            }
            fn lookup(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                self.inner.lookup(parent, name)
            }
            fn create(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
                _mode: FileMode,
                _ctx: &crate::topology::MutationContext<'_>,
            ) -> Result<Arc<dyn Inode>, FsError> {
                let winner_perm = self.winner_mode.load(core::sync::atomic::Ordering::Acquire);
                let write_guard = crate::topology::write();
                let winner_ctx = write_guard.setup(0, 0);
                let _ =
                    self.inner
                        .create(parent, name, FileMode::regular(winner_perm), &winner_ctx)?;
                Err(FsError::Exists)
            }
        }
        let race_inner = crate::ramfs::RamFs::try_new_tmpfs_with_root_attrs(0o777, 0, 0).unwrap();
        let race_fs = Arc::try_new(BlockingRaceFs {
            inner: race_inner,
            winner_mode: core::sync::atomic::AtomicU16::new(0o644),
        })
        .unwrap();
        vfs.create_trusted("/fuse_race", FileMode::directory(0o777))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/fuse_race", race_fs.clone())
            .unwrap();

        let race_ok = vfs
            .open_with_resolve_using(
                "/fuse_race/ok",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDONLY),
                0o600,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                user(),
            )
            .unwrap();
        drop(race_ok);

        race_fs
            .winner_mode
            .store(0o000, core::sync::atomic::Ordering::Release);
        assert_eq!(
            vfs.open_with_resolve_using(
                "/fuse_race/denied",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_RDWR),
                0o600,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                user(),
            )
            .err(),
            Some(FsError::PermDenied)
        );

        race_fs
            .winner_mode
            .store(0o644, core::sync::atomic::Ordering::Release);
        assert_eq!(
            vfs.open_with_resolve_using(
                "/fuse_race/excl",
                OpenFlags::new(OpenFlags::O_CREAT | OpenFlags::O_EXCL | OpenFlags::O_RDWR),
                0o600,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                user(),
            )
            .err(),
            Some(FsError::Exists)
        );
    }

    #[test]
    fn unlocked_open_hook_can_reenter_vfs_and_stale_identity_fails_before_open() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        let original = vfs
            .create_trusted("/original", FileMode::regular(0o600))
            .unwrap();
        original.write_at(0, b"must survive").unwrap();
        let context = context_at(&vfs, "/", "/", 0);
        let result = vfs.open_authorized(
            "/original",
            OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
            0,
            ResolveFlags::empty(),
            PreparedFileHandle::try_new,
            context,
            |_, _, _| {
                // A write reentry would deadlock if authorization still held
                // topology or a mount view lock. It also replaces the name that
                // the outer operation must revalidate before any truncation.
                vfs.rename_trusted("/original", "/moved", false)?;
                vfs.create_trusted("/original", FileMode::regular(0o600))?;
                Ok(())
            },
        );
        assert!(matches!(result, Err(FsError::Again)));
        assert_eq!(original.stat().unwrap().size, 12);
        assert_eq!(vfs.stat_trusted("/original").unwrap().size, 0);
    }

    fn global_namespace_fixture() {
        mm::publish_heap_budgets();
        if !VFS
            .mount_tables
            .read()
            .contains_key(&ROOT_MNT_NAMESPACE.id())
        {
            VFS.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
                .unwrap();
        }
        kernel_core::mount_namespace::register_destroy_callback(|id| VFS.remove_namespace_id(id));
    }

    #[test]
    fn ext2_description_outlives_last_namespace_and_releases_exact_owners() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        global_namespace_fixture();
        const COVERED: &str = "/ext2-namespace-covered";
        VFS.create_trusted(COVERED, FileMode::directory(0o755))
            .unwrap();
        let count = VFS.mount_tables.read().len();
        let resources = || {
            [
                HeapClass::Vfs,
                HeapClass::RamFs,
                HeapClass::CoreProcess,
                HeapClass::FilesystemIo,
                HeapClass::BlockingIo,
            ]
            .map(mm::heap_class_snapshot)
        };
        let cycle = || {
            let namespace = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
            let id = namespace.id();
            VFS.materialize_namespace(&namespace).unwrap();
            let (fs, device) = crate::devfs::block_geometry_tests::namespace_fixture();
            let weak = Arc::downgrade(&fs);
            VFS.mount_in_namespace(&namespace, COVERED, fs.clone())
                .unwrap();
            let open = |name: &str| {
                let fd = VFS
                    .open_with_resolve_using(
                        name,
                        OpenFlags::new(OpenFlags::O_RDONLY),
                        0,
                        ResolveFlags::empty(),
                        PreparedFileHandle::try_new,
                        VFS.trusted_context(&namespace).unwrap(),
                    )
                    .unwrap();
                finish_open(fd.as_ref()).unwrap();
                fd
            };
            let descriptor = open("/ext2-namespace-covered/held");
            let directory = open(COVERED);
            let original = descriptor.stat().unwrap();
            drop(fs);
            drop(namespace);
            assert_eq!(VFS.mount_tables.read().len(), count);
            assert!(!VFS.mount_tables.read().contains_key(&id));
            assert!(matches!(
                VFS.stat_trusted("/ext2-namespace-covered/held"),
                Err(FsError::NotFound)
            ));
            assert!(weak.upgrade().is_some());
            // Enumerating this real Ext2 directory performs uncached block I/O
            // through the owner retained solely by the open descriptions.
            let before = device.upgrade().unwrap().read_count();
            let handle = directory.as_any().downcast_ref::<FileHandle>().unwrap();
            let mut offset = 0;
            let mut found = false;
            while let Some((next, entry)) = handle.inode.readdir(offset).unwrap() {
                assert!(next > offset);
                found |= entry.name == "held" && entry.ino == original.ino;
                offset = next;
            }
            assert!(found);
            assert!(device.upgrade().unwrap().read_count() > before);
            drop(directory);
            // This is now the only filesystem owner. Nonempty regular reads
            // require kernel physical page-cache backing, unavailable hosted.
            // EOF still upgrades Weak<Ext2Fs> before returning, catching the
            // original inode-only-description lifetime failure directly.
            assert!(weak.upgrade().is_some());
            let stat = descriptor.stat().unwrap();
            assert_eq!(
                (stat.ino, stat.size, stat.mode),
                (original.ino, 0, original.mode)
            );
            let handle = descriptor.as_any().downcast_ref::<FileHandle>().unwrap();
            let bare_inode = handle.inode.clone();
            let mut output = [0xa5; 8];
            assert_eq!(handle.read(&mut output), Ok(0));
            assert_eq!(output, [0xa5; 8]);
            drop(descriptor);
            assert!(weak.upgrade().is_none());
            assert!(device.upgrade().is_none());
            // Negative control: an inode without its description owner cannot
            // upgrade the retired Ext2Fs, even for an empty read.
            assert_eq!(bare_inode.read_at(0, &mut output), Err(FsError::Invalid));
            drop(bare_inode);
            drop(weak);
            drop(device);
        };
        cycle(); // Warm bounded registry backing before exact steady-state checks.
        let baseline = resources();
        for _ in 0..8 {
            cycle();
            assert_eq!(resources(), baseline);
        }
    }

    #[test]
    fn real_namespace_drop_removes_exact_table_and_preserves_open_owner() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        global_namespace_fixture();
        // Exercise the production callback against its actual global registry.
        // Local Vfs instances deliberately do not pretend that callback owns them.
        // These real boot entrypoints run without a current PCB. Their trusted
        // staging and validation reads must execute every assertion, not skip.
        super::super::run_exec_read_file_self_test();
        super::super::run_rename_self_test();
        VFS.create_trusted("/namespace-covered", FileMode::directory(0o755))
            .unwrap();
        let count = VFS.mount_tables.read().len();
        let cycle = || {
            let namespace = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
            VFS.materialize_namespace(&namespace).unwrap();
            let id = namespace.id();
            let fs = RamFs::try_new().unwrap();
            let weak = Arc::downgrade(&fs);
            fs.create(
                &fs.root_inode(),
                "held",
                FileMode::regular(0o600),
                &topology::write().setup(0, 0),
            )
            .unwrap();
            VFS.mount_in_namespace(&namespace, "/namespace-covered", fs.clone())
                .unwrap();
            let descriptor = VFS
                .open_with_resolve_using(
                    "/namespace-covered/held",
                    OpenFlags::new(OpenFlags::O_RDONLY),
                    0,
                    ResolveFlags::empty(),
                    PreparedFileHandle::try_new,
                    VFS.trusted_context(&namespace).unwrap(),
                )
                .unwrap();
            finish_open(descriptor.as_ref()).unwrap();
            assert!(
                matches!(
                    VFS.unlink_trusted("/namespace-covered", Some(true)),
                    Err(FsError::Busy)
                ),
                "an edge in another live namespace must protect the exact covered object"
            );
            drop(fs);
            drop(namespace);
            assert_eq!(VFS.mount_tables.read().len(), count);
            assert!(!VFS.mount_tables.read().contains_key(&id));
            assert!(weak.upgrade().is_some());
            assert!(descriptor.stat().is_ok());
            VFS.remove_namespace_id(id); // rollback plus destruction is idempotent
            drop(descriptor);
            assert!(weak.upgrade().is_none());
        };
        cycle(); // Admit the bounded registry backing before steady-state measurement.
        let vfs_baseline = mm::heap_class_snapshot(HeapClass::Vfs);
        let ramfs_baseline = mm::heap_class_snapshot(HeapClass::RamFs);
        for _ in 0..32 {
            cycle();
        }
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), vfs_baseline);
        assert_eq!(mm::heap_class_snapshot(HeapClass::RamFs), ramfs_baseline);
    }

    #[test]
    fn exec_canonical_path_follows_symlinks_and_dotdot() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();

        // Build /real/dir/sub, executable /real/dir/target, and symlink /alias/link -> /real/dir/sub.
        for dir in ["/real", "/real/dir", "/real/dir/sub", "/alias"] {
            vfs.create_trusted(dir, FileMode::directory(0o755)).unwrap();
        }
        vfs.create_trusted("/real/dir/target", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF")
            .unwrap();
        vfs.symlink_trusted("/alias/link", "/real/dir/sub").unwrap();

        // Lexical `..` collapse of `/alias/link/../target` would wrongly yield
        // `/alias/target`; VFS resolution must follow `link` first and return
        // `/real/dir/target`.
        let root_ctx = context_at(&vfs, "/", "/", 0);
        let (_resolved, canonical, _loc) = vfs
            .lookup_using_with_canonical_path(
                "/alias/link/../target",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .unwrap();
        assert_eq!(canonical.as_deref(), Some("/real/dir/target"));

        // Relative exec lookup from /alias must also produce the true canonical path.
        let alias_ctx = context_at(&vfs, "/", "/alias", 0);
        let (_resolved_rel, canonical_rel, _loc_rel) = vfs
            .lookup_using_with_canonical_path(
                "link/../target",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &alias_ctx,
            )
            .unwrap();
        assert_eq!(canonical_rel.as_deref(), Some("/real/dir/target"));

        struct RestoreMode(lsm::ImaMode);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                lsm::set_ima_mode(self.0);
            }
        }
        let _restore = RestoreMode(lsm::ima_mode());
        lsm::set_ima_mode(lsm::ImaMode::Enforce);
        let file = vfs
            .open_trusted(
                "/alias/link/../target",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
            )
            .unwrap();
        let handle = file.as_any().downcast_ref::<FileHandle>().unwrap();
        assert_eq!(
            vfs.mmap_ima_identity(handle, &root_ctx),
            Ok(lsm::hash_ima_path("/real/dir/target"))
        );
        let backing = file.mmap_backing(false).unwrap();
        let pin = backing.ima_exec_pin().unwrap();
        assert!(handle.inode.is_write_denied());
        drop(pin);
        assert!(!handle.inode.is_write_denied());
        vfs.unlink_trusted("/real/dir/target", Some(false)).unwrap();
        assert!(vfs.mmap_ima_identity(handle, &root_ctx).is_err());

        // Large directory (> 4096 sibling entries): `mmap_ima_identity` must
        // succeed via the pinned leaf hint AND via fallback scan past entry
        // 4096 after an in-directory rename.
        struct LargeDirFileInode {
            fs_id: u64,
        }
        impl Inode for LargeDirFileInode {
            fn ino(&self) -> u64 {
                5002
            }
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: self.fs_id,
                    ino: 5002,
                    mode: FileMode::regular(0o755),
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: 0,
                    blksize: 4096,
                    blocks: 0,
                    atime: crate::TimeSpec::default(),
                    mtime: crate::TimeSpec::default(),
                    ctime: crate::TimeSpec::default(),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, true))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct LargeDirRootInode {
            fs_id: u64,
            renamed: Arc<core::sync::atomic::AtomicBool>,
        }
        impl Inode for LargeDirRootInode {
            fn ino(&self) -> u64 {
                1
            }
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn is_dir(&self) -> bool {
                true
            }
            fn stat(&self) -> Result<Stat, FsError> {
                Ok(Stat {
                    dev: self.fs_id,
                    ino: 1,
                    mode: FileMode::directory(0o755),
                    nlink: 2,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    size: 0,
                    blksize: 4096,
                    blocks: 0,
                    atime: crate::TimeSpec::default(),
                    mtime: crate::TimeSpec::default(),
                    ctime: crate::TimeSpec::default(),
                })
            }
            fn open(
                self: Arc<Self>,
                flags: OpenFlags,
                prepared: PreparedFileHandle,
            ) -> Result<FileDescriptor, FsError> {
                Ok(prepared.finalize(self, flags, false))
            }
            fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
                if offset == 0 {
                    return Ok(Some((
                        1,
                        DirEntry {
                            // lint-fallible: INFALLIBLE-OK(unit test fixture)
                            name: String::from("."),
                            ino: 1,
                            file_type: FileType::Directory,
                        },
                    )));
                }
                if offset == 1 {
                    return Ok(Some((
                        2,
                        DirEntry {
                            // lint-fallible: INFALLIBLE-OK(unit test fixture)
                            name: String::from(".."),
                            ino: 1,
                            file_type: FileType::Directory,
                        },
                    )));
                }
                if offset < 5002 {
                    return Ok(Some((
                        offset + 1,
                        DirEntry {
                            // lint-fallible: INFALLIBLE-OK(unit test fixture)
                            name: alloc::format!("e{:04}", offset - 2),
                            ino: offset as u64,
                            file_type: FileType::Regular,
                        },
                    )));
                }
                if offset == 5002 {
                    let leaf = if self.renamed.load(core::sync::atomic::Ordering::Acquire) {
                        "z_target_renamed"
                    } else {
                        "z_target_after_4096"
                    };
                    return Ok(Some((
                        5003,
                        DirEntry {
                            // lint-fallible: INFALLIBLE-OK(unit test fixture)
                            name: String::from(leaf),
                            ino: 5002,
                            file_type: FileType::Regular,
                        },
                    )));
                }
                Ok(None)
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }
        }
        struct LargeDirFs {
            fs_id: u64,
            root: Arc<LargeDirRootInode>,
            file: Arc<LargeDirFileInode>,
            renamed: Arc<core::sync::atomic::AtomicBool>,
        }
        impl FileSystem for LargeDirFs {
            fn fs_id(&self) -> u64 {
                self.fs_id
            }
            fn fs_type(&self) -> &'static str {
                "largedir_test"
            }
            fn root_inode(&self) -> Arc<dyn Inode> {
                self.root.clone()
            }
            fn lookup(
                &self,
                parent: &Arc<dyn Inode>,
                name: &str,
            ) -> Result<Arc<dyn Inode>, FsError> {
                if parent.ino() != 1 {
                    return Err(FsError::NotDir);
                }
                let live = if self.renamed.load(core::sync::atomic::Ordering::Acquire) {
                    "z_target_renamed"
                } else {
                    "z_target_after_4096"
                };
                if name == live {
                    Ok(self.file.clone())
                } else {
                    Err(FsError::NotFound)
                }
            }
        }
        // lint-fallible: INFALLIBLE-OK(unit test fixture)
        let renamed = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let large_fs_id = 0x5450_0001u64;
        // lint-fallible: INFALLIBLE-OK(unit test fixture)
        let large_fs: Arc<dyn FileSystem> = Arc::new(LargeDirFs {
            fs_id: large_fs_id,
            // lint-fallible: INFALLIBLE-OK(unit test fixture)
            root: Arc::new(LargeDirRootInode {
                fs_id: large_fs_id,
                renamed: renamed.clone(),
            }),
            // lint-fallible: INFALLIBLE-OK(unit test fixture)
            file: Arc::new(LargeDirFileInode { fs_id: large_fs_id }),
            renamed: renamed.clone(),
        });
        vfs.create_trusted("/bigdir", FileMode::directory(0o755))
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/bigdir", large_fs)
            .unwrap();
        let big_file = vfs
            .open_trusted(
                "/bigdir/z_target_after_4096",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
            )
            .unwrap();
        let big_handle = big_file.as_any().downcast_ref::<FileHandle>().unwrap();
        assert_eq!(big_handle.pinned_leaf(), Some("z_target_after_4096"));
        assert_eq!(
            vfs.mmap_ima_identity(big_handle, &root_ctx),
            Ok(lsm::hash_ima_path("/bigdir/z_target_after_4096"))
        );
        renamed.store(true, core::sync::atomic::Ordering::Release);
        assert_eq!(
            vfs.mmap_ima_identity(big_handle, &root_ctx),
            Ok(lsm::hash_ima_path("/bigdir/z_target_renamed"))
        );
    }

    #[test]
    fn proc_exe_stays_bound_across_replace_rename_and_unlink() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();
        vfs.create_trusted("/proc", FileMode::directory(0o555))
            .unwrap();
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/proc",
            crate::procfs::ProcFs::try_new().expect("procfs"),
        )
        .unwrap();
        vfs.create_trusted("/bin", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/bin/app", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-ORIG")
            .unwrap();

        let root_ctx = context_at(&vfs, "/", "/", 0);
        let mut staged = alloc::vec::Vec::new();
        let (_setid, canon, handle) = vfs
            .read_exec_using_sink("/bin/app", root_ctx, |chunk| {
                staged.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(staged, b"\x7fELF-ORIG");
        assert_eq!(canon.as_deref(), Some("/bin/app"));

        // Bind a test PCB's `exe_path` to the pinned handle and mount it in PROCESS_TABLE.
        let proc_arc = kernel_core::process::Process::try_new_pcb(
            1,
            0,
            kernel_core::process::ProcessNameSnapshot::from_parts("app", ""),
            10,
        )
        .unwrap();
        let prepared = kernel_core::process::PreparedExePath::try_new(
            canon.as_deref().unwrap_or(""),
            Some(handle.clone() as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
        )
        .unwrap();
        let _ = proc_arc.lock().commit_prepared_exe_path(Some(prepared));
        let pid = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let slot = table.len();
            table.try_push(Some(Arc::clone(&proc_arc))).unwrap();
            {
                let mut pcb = proc_arc.lock();
                pcb.pid = slot;
                pcb.tgid = slot;
            }
            slot
        };
        kernel_core::process::set_current_pid(Some(pid));
        struct ProcCleanup(usize);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(None);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
            }
        }
        let _cleanup = ProcCleanup(pid);

        // (1) Rename the running binary `/bin/app` -> `/bin/app2`:
        //     readlink tracks the new name, and following `/proc/<pid>/exe` opens original bytes.
        vfs.rename_trusted("/bin/app", "/bin/app2", false).unwrap();
        let check_ctx = context_at(&vfs, "/", "/", 0);
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, "/bin/app", &check_ctx)
                .unwrap(),
            "/bin/app2"
        );
        // Also rename ancestor directory `/bin` -> `/bin2`.
        vfs.rename_trusted("/bin", "/bin2", false).unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, "/bin/app", &check_ctx)
                .unwrap(),
            "/bin2/app2"
        );

        // (2) Replace `/bin2/app2` with a brand-new binary (package upgrade):
        //     following `/proc/<pid>/exe` MUST still resolve to the ORIGINAL executed inode,
        //     NOT the replacement, and readlink reports ` (deleted)`.
        vfs.create_trusted("/bin2/app2.new", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-REPL")
            .unwrap();
        vfs.rename_trusted("/bin2/app2.new", "/bin2/app2", false)
            .unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, "/bin/app", &check_ctx)
                .unwrap(),
            "/bin2/app2 (deleted)"
        );

        let proc_exe_path = alloc::format!("/proc/{}/exe", pid);
        // (3) Stat `/proc/<pid>/exe` while holding `topology::write()` must not deadlock.
        let exe_link = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Return,
                &check_ctx,
            )
            .unwrap();
        {
            let _topo_writer = topology::write();
            let st = exe_link.inode.stat().unwrap();
            assert!(st.mode.is_symlink());
            assert_eq!(st.size, 0);
        }

        // (4) Following `/proc/<pid>/exe` after replacement still opens the original inode.
        let followed = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &check_ctx,
            )
            .unwrap();
        let mut buf = [0u8; 16];
        let n = followed.inode.read_at(0, &mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            b"\x7fELF-ORIG",
            "following /proc/pid/exe after replacement must still open the original executed inode"
        );

        // (5) Re-exec through `/proc/<pid>/exe` preserves the original binary name & handle.
        vfs.create_trusted("/bin2/reexec_bin", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-REEXEC")
            .unwrap();
        let mut staged2 = alloc::vec::Vec::new();
        let (_s2, canon2, handle2) = vfs
            .read_exec_using_sink("/bin2/reexec_bin", context_at(&vfs, "/", "/", 0), |chunk| {
                staged2.try_reserve(chunk.len()).unwrap();
                staged2.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(canon2.as_deref(), Some("/bin2/reexec_bin"));
        let prep2 = kernel_core::process::PreparedExePath::try_new(
            canon2.as_deref().unwrap_or(""),
            Some(handle2.clone() as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
        )
        .unwrap();
        let _ = proc_arc.lock().commit_prepared_exe_path(Some(prep2));

        let mut reexec_bytes = alloc::vec::Vec::new();
        let (_s3, reexec_canon, reexec_handle) = vfs
            .read_exec_using_sink(&proc_exe_path, context_at(&vfs, "/", "/", 0), |chunk| {
                reexec_bytes.try_reserve(chunk.len()).unwrap();
                reexec_bytes.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(reexec_bytes, b"\x7fELF-REEXEC");
        assert_eq!(
            reexec_canon.as_deref(),
            Some("/bin2/reexec_bin"),
            "re-exec via /proc/pid/exe must preserve the original binary path"
        );
        // Subsequent rename of `/bin2/reexec_bin` still updates the re-exec'd handle.
        vfs.rename_trusted("/bin2/reexec_bin", "/bin2/reexec_moved", false)
            .unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&reexec_handle, "", &check_ctx)
                .unwrap(),
            "/bin2/reexec_moved"
        );
    }

    #[test]
    fn proc_exe_openat2_ptrace_and_hardlink_unlink_contracts() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();
        vfs.create_trusted("/proc", FileMode::directory(0o555))
            .unwrap();
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/proc",
            crate::procfs::ProcFs::try_new().expect("procfs"),
        )
        .unwrap();
        vfs.create_trusted("/bin", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/bin/orig", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-HL")
            .unwrap();
        // Create a second hard link so unlinking `/bin/orig` keeps `nlink == 1 > 0`.
        {
            let ctx = context_at(&vfs, "/", "/", 0);
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let topo = topology::write();
            let view = table.view.read();
            let dir = path::resolve(
                &ctx,
                &view,
                "/bin",
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )
            .unwrap()
            .found()
            .unwrap();
            let orig = dir.mount.fs.lookup(&dir.inode, "orig").unwrap();
            let mutation = topo.context(&ctx);
            dir.mount
                .fs
                .link(&dir.inode, "keep_link", &orig, &mutation)
                .unwrap();
        }

        let (_setid, canon, handle) = vfs
            .read_exec_using_sink("/bin/orig", context_at(&vfs, "/", "/", 0), |_| Ok(()))
            .unwrap();
        assert_eq!(canon.as_deref(), Some("/bin/orig"));

        // Install target process (setuid: uid=1000, euid=0, suid=0) and
        // unprivileged caller process (uid=1000, euid=1000, suid=1000).
        let target_arc = kernel_core::process::Process::try_new_pcb(
            1,
            0,
            kernel_core::process::ProcessNameSnapshot::from_parts("suid-app", ""),
            10,
        )
        .unwrap();
        let caller_arc = kernel_core::process::Process::try_new_pcb(
            1,
            0,
            kernel_core::process::ProcessNameSnapshot::from_parts("probe", ""),
            10,
        )
        .unwrap();
        let prepared = kernel_core::process::PreparedExePath::try_new(
            canon.as_deref().unwrap_or(""),
            Some(handle.clone() as Arc<dyn kernel_core::fs_context::FsExecFileHandle>),
        )
        .unwrap();
        let _ = target_arc.lock().commit_prepared_exe_path(Some(prepared));
        target_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.uid = 1000;
                w.gid = 1000;
                w.euid = 0;
                w.egid = 1000;
                w.suid = 0;
                w.sgid = 1000;
                w.fsuid = 0;
                w.fsgid = 1000;
                w.cap_effective = kernel_core::process::CAP_VALID_MASK;
            });
        caller_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.uid = 1000;
                w.gid = 1000;
                w.euid = 1000;
                w.egid = 1000;
                w.suid = 1000;
                w.sgid = 1000;
                w.fsuid = 1000;
                w.fsgid = 1000;
                w.cap_effective = 0;
            });

        let (target_pid, caller_pid) = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let tpid = table.len();
            table.try_push(Some(Arc::clone(&target_arc))).unwrap();
            {
                let mut pcb = target_arc.lock();
                pcb.pid = tpid;
                pcb.tgid = tpid;
            }
            let cpid = table.len();
            table.try_push(Some(Arc::clone(&caller_arc))).unwrap();
            {
                let mut pcb = caller_arc.lock();
                pcb.pid = cpid;
                pcb.tgid = cpid;
            }
            (tpid, cpid)
        };
        struct TwoProcCleanup(usize, usize);
        impl Drop for TwoProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(None);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
                if let Some(s) = table.get_mut(self.1) {
                    *s = None;
                }
            }
        }
        let _cleanup = TwoProcCleanup(target_pid, caller_pid);

        let proc_exe_path = alloc::format!("/proc/{}/exe", target_pid);
        let root_ctx = context_at(&vfs, "/", "/", 0);

        // (A) Cross-process PTRACE_MODE_READ_FSCREDS: caller with matching real
        //     UID=1000 MUST be denied against setuid target (euid=0, suid=0) on
        //     BOTH dereference and readlink.
        kernel_core::process::set_current_pid(Some(caller_pid));
        assert!(matches!(
            vfs.lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            ),
            Err(FsError::PermDenied)
        ));
        let link_inode = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Return,
                &root_ctx,
            )
            .unwrap()
            .inode;
        let mut rbuf = [0u8; 64];
        assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::PermDenied));

        // (A.1) While `exec_in_progress` is set on target, foreign reads MUST
        //       retry (`Again`) so a newly published set-ID handle cannot be
        //       authorized against pre-exec credentials.
        target_arc.lock().exec_in_progress = true;
        assert!(matches!(
            vfs.lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            ),
            Err(FsError::Again)
        ));
        assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::Again));
        target_arc.lock().exec_in_progress = false;

        // (A.2) Target drops IDs back to uid=euid=suid=1000, gid=egid=sgid=1000,
        //       but retains a permitted capability (CAP_SETUID) caller lacks:
        //       same-ID non-privileged read MUST be denied.
        target_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.euid = 1000;
                w.suid = 1000;
                w.fsuid = 1000;
                w.cap_effective = 0;
                w.cap_permitted = 1u64 << 7;
            });
        assert!(matches!(
            vfs.lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            ),
            Err(FsError::PermDenied)
        ));
        assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::PermDenied));

        // (A.3) Target clears capabilities too, but its address space is marked
        //       nondumpable (as happens after set-ID exec / privilege drop):
        //       unprivileged same-ID caller MUST still be denied; CAP_SYS_PTRACE
        //       in the target's user namespace succeeds.
        target_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.cap_permitted = 0;
            });
        target_arc.lock().mm.lock().dumpable = false;
        assert!(matches!(
            vfs.lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            ),
            Err(FsError::PermDenied)
        ));
        assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::PermDenied));

        caller_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.cap_effective = 1u64 << 19; // CAP_SYS_PTRACE
            });
        let followed_ptrace = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .unwrap();
        assert_eq!(followed_ptrace.inode.ino(), handle.target.inode.ino());

        // (A.4) CLONE_VM | CLONE_NEWUSER: credentials belong to a child
        // namespace while the nondumpable image is still owned by root.
        // Test authority in only the credential namespace, only the mm
        // namespace, and both, through readlink and magiclink dereference.
        let root_user_ns = kernel_core::ROOT_USER_NAMESPACE.clone();
        let child_user_ns = kernel_core::UserNamespace::new_child(root_user_ns.clone()).unwrap();
        let mapping = kernel_core::user_namespace::UidGidMapping {
            ns_id: 1000,
            host_id: 1000,
            count: 1,
        };
        // lint-fallible: BOUNDED(hosted test fixture with exactly one UID mapping)
        child_user_ns
            .set_uid_map_from_parent(alloc::vec![mapping], &root_user_ns, 0, true, true)
            .unwrap();
        // lint-fallible: BOUNDED(hosted test fixture with exactly one GID mapping)
        child_user_ns
            .set_gid_map_from_parent(alloc::vec![mapping], &root_user_ns, 0, true, true)
            .unwrap();
        caller_arc.lock().user_ns = child_user_ns.clone();
        for (task_ns, image_ns) in [
            (&child_user_ns, &root_user_ns),
            (&root_user_ns, &child_user_ns),
        ] {
            {
                let mut target = target_arc.lock();
                target.user_ns = task_ns.clone();
                target.mm.lock().user_ns = image_ns.clone();
            }
            assert!(matches!(
                vfs.lookup_using(
                    &proc_exe_path,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    &root_ctx,
                ),
                Err(FsError::PermDenied)
            ));
            assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::PermDenied));
        }
        target_arc.lock().user_ns = child_user_ns.clone();
        assert_eq!(
            vfs.lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .unwrap()
            .inode
            .ino(),
            handle.target.inode.ino()
        );
        assert_eq!(link_inode.read_at(0, &mut rbuf).unwrap(), "/bin/orig".len());
        // An ancestor reader with CAP_SYS_PTRACE has authority in both.
        caller_arc.lock().user_ns = root_user_ns.clone();
        assert!(vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .is_ok());
        target_arc.lock().user_ns = root_user_ns.clone();
        target_arc.lock().mm.lock().user_ns = root_user_ns;

        // Restore caller cap=0 and target dumpable=true -> ordinary same-ID read succeeds.
        caller_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|w| {
                w.cap_effective = 0;
            });
        target_arc.lock().mm.lock().dumpable = true;
        let followed = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .unwrap();
        assert_eq!(followed.inode.ino(), handle.target.inode.ino());

        // (A.5) A clone starts Ready before scheduler reservation, then
        // Provisioning while credentials and the executable are installed.
        // Neither interval may expose its PID; the first visible read must
        // return the parent's pinned executable.
        let inherited_exe = target_arc.lock().exe_path.take().unwrap();
        caller_arc.lock().exe_path = Some(inherited_exe.clone());
        target_arc.lock().procfs_unpublished = true;
        let pid_path = alloc::format!("/proc/{}", target_pid);
        for state in [
            kernel_core::process::ProcessState::Ready,
            kernel_core::process::ProcessState::Provisioning,
        ] {
            target_arc.lock().state = state;
            assert!(matches!(
                vfs.lookup_using(
                    &pid_path,
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    &root_ctx,
                ),
                Err(FsError::NotFound)
            ));
            assert_eq!(link_inode.read_at(0, &mut rbuf), Err(FsError::PermDenied));
        }
        let parent_exe = caller_arc.lock().exe_path.clone();
        target_arc.lock().exe_path = parent_exe;
        assert!(matches!(
            vfs.lookup_using(
                &pid_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            ),
            Err(FsError::NotFound)
        ));
        target_arc.lock().publish_ready_at(1);
        assert!(Arc::ptr_eq(
            target_arc.lock().exe_path.as_ref().unwrap(),
            &inherited_exe,
        ));
        let first_visible = vfs
            .lookup_using(
                &proc_exe_path,
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .unwrap();
        assert_eq!(first_visible.inode.ino(), handle.target.inode.ino());
        assert_eq!(link_inode.read_at(0, &mut rbuf).unwrap(), "/bin/orig".len());
        assert_eq!(&rbuf[.."/bin/orig".len()], b"/bin/orig");

        // (B) openat2 confinement: RESOLVE_IN_ROOT and RESOLVE_NO_XDEV starting on procfs
        //     must both reject the `/proc/<pid>/exe` magiclink jump with EXDEV (CrossDev).
        kernel_core::process::set_current_pid(Some(target_pid));
        let proc_cwd_ctx = context_at(&vfs, "/", "/proc", 0);
        let rel_exe = alloc::format!("{}/exe", target_pid);
        assert!(matches!(
            vfs.lookup_using(
                &rel_exe,
                ResolveFlags::from_bits(ResolveFlags::RESOLVE_IN_ROOT),
                FinalLink::Follow,
                &proc_cwd_ctx,
            ),
            Err(FsError::CrossDev)
        ));
        assert!(matches!(
            vfs.lookup_using(
                &rel_exe,
                ResolveFlags::from_bits(ResolveFlags::RESOLVE_NO_XDEV),
                FinalLink::Follow,
                &proc_cwd_ctx,
            ),
            Err(FsError::CrossDev)
        ));

        // (C) Unlink `/bin/orig` while hard link `/bin/keep_link` keeps `nlink == 1 > 0`:
        //     renderer MUST still report `/bin/orig (deleted)`, even if a new file
        //     is later created at `/bin/orig`.
        vfs.unlink_trusted("/bin/orig", Some(false)).unwrap();
        assert!(handle.target.inode.stat().unwrap().nlink > 0);
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, "/bin/orig", &root_ctx)
                .unwrap(),
            "/bin/orig (deleted)"
        );
        vfs.create_trusted("/bin/orig", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-NEW")
            .unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle, "/bin/orig", &root_ctx)
                .unwrap(),
            "/bin/orig (deleted)"
        );

        // (D) Same-inode hard-link rename is a POSIX no-op: handles opened
        //     through both hard-link names MUST keep their original paths and
        //     MUST NOT be marked deleted.
        vfs.create_trusted("/bin/hl_a", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-SAME")
            .unwrap();
        {
            let ctx = context_at(&vfs, "/", "/", 0);
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let topo = topology::write();
            let view = table.view.read();
            let dir = path::resolve(
                &ctx,
                &view,
                "/bin",
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )
            .unwrap()
            .found()
            .unwrap();
            let hl_a = dir.mount.fs.lookup(&dir.inode, "hl_a").unwrap();
            let mutation = topo.context(&ctx);
            dir.mount
                .fs
                .link(&dir.inode, "hl_b", &hl_a, &mutation)
                .unwrap();
        }
        let (_, _, handle_a) = vfs
            .read_exec_using_sink("/bin/hl_a", context_at(&vfs, "/", "/", 0), |_| Ok(()))
            .unwrap();
        let (_, _, handle_b) = vfs
            .read_exec_using_sink("/bin/hl_b", context_at(&vfs, "/", "/", 0), |_| Ok(()))
            .unwrap();
        vfs.rename_trusted("/bin/hl_a", "/bin/hl_b", false).unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle_a, "", &root_ctx)
                .unwrap(),
            "/bin/hl_a"
        );
        assert_eq!(
            vfs.render_exec_handle_path_using(&handle_b, "", &root_ctx)
                .unwrap(),
            "/bin/hl_b"
        );

        // (E) Cross-mount rename of the same filesystem: mounting one RamFs at
        //     `/one` and `/two`, executing `/one/tool`, then renaming `/two/tool`
        //     -> `/two/tool2` updates `/one/tool`'s handle while keeping `/one`.
        vfs.create_trusted("/one", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/two", FileMode::directory(0o755))
            .unwrap();
        let shared_fs = RamFs::try_new().unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/one", shared_fs.clone())
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/two", shared_fs)
            .unwrap();
        vfs.create_trusted("/one/tool", FileMode::regular(0o755))
            .unwrap()
            .write_at(0, b"\x7fELF-XMNT")
            .unwrap();
        let (_, _, xmnt_handle) = vfs
            .read_exec_using_sink("/one/tool", context_at(&vfs, "/", "/", 0), |_| Ok(()))
            .unwrap();
        vfs.rename_trusted("/two/tool", "/two/tool2", false)
            .unwrap();
        assert_eq!(
            vfs.render_exec_handle_path_using(&xmnt_handle, "", &root_ctx)
                .unwrap(),
            "/one/tool2"
        );
    }

    #[test]
    fn relative_exec_succeeds_in_deep_directory_beyond_4096_bytes() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();

        // Build 24 nested 200-byte directories (total absolute path > 4800 B > 4096 B)
        // via successive relative lookups from a sliding cwd handle.
        let mut seg = String::new();
        for _ in 0..200 {
            seg.push('d');
        }
        let mut cwd_ctx = context_at(&vfs, "/", "/", 0);
        for _ in 0..24 {
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let dir_path = {
                let topology = topology::write();
                let view = table.view.read();
                let parent = path::handle_path(&cwd_ctx.fs.cwd, &view).unwrap();
                let mutation = topology.context(&cwd_ctx);
                let child_inode = parent
                    .mount
                    .fs
                    .create(&parent.inode, &seg, FileMode::directory(0o755), &mutation)
                    .unwrap();
                ResolvedPath {
                    mount: parent.mount,
                    inode: child_inode,
                    epoch: view.epoch,
                }
            };
            let next_cwd = dir_path.directory_handle().unwrap();
            let next_fs = kernel_core::fs_context::FsContextState {
                root: cwd_ctx.fs.root.clone(),
                cwd: Some(next_cwd),
                generation: cwd_ctx.fs.generation,
                chrooted: cwd_ctx.fs.chrooted,
            };
            cwd_ctx = OperationContext::trusted(ROOT_MNT_NAMESPACE.clone(), next_fs);
        }

        // Create executable `./tool` inside the >4800-byte deep directory.
        {
            let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
            let topology = topology::write();
            let view = table.view.read();
            let parent = path::handle_path(&cwd_ctx.fs.cwd, &view).unwrap();
            let mutation = topology.context(&cwd_ctx);
            let tool = parent
                .mount
                .fs
                .create(&parent.inode, "tool", FileMode::regular(0o755), &mutation)
                .unwrap();
            tool.write_at(0, b"\x7fELF-DEEP").unwrap();
        }

        // Relative exec lookup MUST succeed even though absolute path > 4096 B.
        let mut bytes = alloc::vec::Vec::new();
        let (_setid, canon, handle) = vfs
            .read_exec_using_sink("./tool", cwd_ctx, |chunk| {
                bytes.extend_from_slice(chunk);
                Ok(())
            })
            .expect("relative exec in >4096-byte deep directory must not fail with ENAMETOOLONG");
        assert_eq!(bytes, b"\x7fELF-DEEP");
        assert_eq!(canon, None);
        let mut check = [0u8; 16];
        let n = handle.target.inode.read_at(0, &mut check).unwrap();
        assert_eq!(&check[..n], b"\x7fELF-DEEP");
    }

    #[test]
    fn open_path_cache_invalidates_on_unlink_rename_chmod_and_umount() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();

        vfs.create_trusted("/sub", FileMode::directory(0o755))
            .unwrap();
        let sub_fs = RamFs::try_new().unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/sub", sub_fs)
            .unwrap();
        // A failed bind must not remove a replacement on another filesystem
        // just because the inode number matches.
        let socket = vfs
            .create_trusted("/sub/test.sock", FileMode::socket(0o700))
            .unwrap();
        let key = kernel_core::unix_socket::FsSocketKey {
            dev: socket.fs_id(),
            ino: socket.ino(),
        };
        let rollback = |expected| {
            vfs.unlink_if_ino_at_with_context(
                context_at(&vfs, "/", "/", 0),
                -100,
                "/sub/test.sock",
                expected,
            )
        };
        rollback(kernel_core::unix_socket::FsSocketKey {
            dev: key.dev ^ 1,
            ..key
        })
        .unwrap();
        let ctx = context_at(&vfs, "/", "/", 0);
        assert_eq!(
            lookup(&vfs, "/sub/test.sock", &ctx).unwrap().inode.ino(),
            key.ino
        );
        rollback(key).unwrap();
        assert!(matches!(
            lookup(&vfs, "/sub/test.sock", &ctx),
            Err(FsError::NotFound)
        ));
        drop(socket);

        let file = vfs
            .create_trusted("/sub/probe.txt", FileMode::regular(0o644))
            .unwrap();
        file.write_at(0, b"hello-cache").unwrap();
        drop(file);

        let open_noop = |path: &str, uid: u32| {
            let ctx = context_at(&vfs, "/", "/", uid);
            vfs.open_at_authorized_with_stat(
                None,
                path,
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ctx,
                true,
                |_, _, _| Ok(()),
            )
        };

        // Populate cache (miss) and hit cache on second open.
        let (fd1, st1) = open_noop("/sub/probe.txt", 1000).unwrap();
        let (fd2, st2) = open_noop("/sub/probe.txt", 1000).unwrap();
        assert_eq!(st1, st2);
        assert_ne!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
        drop(fd1);
        drop(fd2);

        // Chmod via topology::write() must immediately invalidate cache & enforce DAC.
        let root_ctx = context_at(&vfs, "/", "/", 0);
        {
            let inode = vfs
                .lookup_using(
                    "/sub/probe.txt",
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    &root_ctx,
                )
                .unwrap()
                .inode;
            let topo = topology::write();
            let mut_ctx = topo.setup(0, 0);
            inode
                .setattr(
                    &crate::types::SetAttr {
                        mode: Some(0o000),
                        ..Default::default()
                    },
                    &mut_ctx,
                )
                .unwrap();
        }
        assert_eq!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
        assert!(matches!(
            open_noop("/sub/probe.txt", 1000),
            Err(FsError::PermDenied)
        ));

        // Restore permissions, re-populate cache, then rename: old path must be NotFound.
        {
            let inode = vfs
                .lookup_using(
                    "/sub/probe.txt",
                    ResolveFlags::empty(),
                    FinalLink::Follow,
                    &root_ctx,
                )
                .unwrap()
                .inode;
            let topo = topology::write();
            let mut_ctx = topo.setup(0, 0);
            inode
                .setattr(
                    &crate::types::SetAttr {
                        mode: Some(0o644),
                        ..Default::default()
                    },
                    &mut_ctx,
                )
                .unwrap();
        }
        let (fd3, _) = open_noop("/sub/probe.txt", 1000).unwrap();
        drop(fd3);
        vfs.rename_trusted("/sub/probe.txt", "/sub/probe2.txt", false)
            .unwrap();
        assert!(matches!(
            open_noop("/sub/probe.txt", 1000),
            Err(FsError::NotFound)
        ));

        // Re-populate on renamed path, then unlink: must immediately fail NotFound.
        let (fd4, _) = open_noop("/sub/probe2.txt", 1000).unwrap();
        drop(fd4);
        vfs.unlink_trusted("/sub/probe2.txt", Some(false)).unwrap();
        assert!(matches!(
            open_noop("/sub/probe2.txt", 1000),
            Err(FsError::NotFound)
        ));

        // Re-create & populate cache inside `/sub`, drop FD, then unmount `/sub`:
        // cache MUST NOT retain a Mount Arc that causes `umount` -> `Busy`.
        vfs.create_trusted("/sub/live.txt", FileMode::regular(0o644))
            .unwrap();
        let (fd5, _) = open_noop("/sub/live.txt", 1000).unwrap();
        drop(fd5);
        assert_ne!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
        vfs.umount_in_namespace(&ROOT_MNT_NAMESPACE, "/sub")
            .expect("cached open entry must never pin mount against umount");
        assert_eq!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fast_at_dirfd_stat_access_readlink_open_utimens_and_cache_invalidation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        lsm::init();
        let vfs = fixture();

        vfs.create_trusted("/dir", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/dir/sub", FileMode::directory(0o755))
            .unwrap();
        let f = vfs
            .create_trusted("/dir/file.txt", FileMode::regular(0o644))
            .unwrap();
        f.write_at(0, b"hello-dirfd").unwrap();
        drop(f);
        let nested = vfs
            .create_trusted("/dir/sub/nested.txt", FileMode::regular(0o644))
            .unwrap();
        nested.write_at(0, b"nested").unwrap();
        drop(nested);
        vfs.symlink_trusted("/dir/link", "file.txt").unwrap();

        let open_ctx = |path: &str, flags: u32| {
            let ctx = context_at(&vfs, "/", "/", 0);
            vfs.open_at_authorized_with_stat(
                None,
                path,
                OpenFlags::from_bits(flags),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ctx,
                true,
                |_, _, _| Ok(()),
            )
            .unwrap()
            .0
        };
        let dir_fd = open_ctx("/dir", OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY);
        let file_fd = open_ctx("/dir/file.txt", OpenFlags::O_RDONLY);
        assert_eq!(dir_fd.is_vfs_dir(), Some(true));
        assert_eq!(file_fd.is_vfs_dir(), Some(false));

        let seq = kernel_core::process::syscall_slow_event_seq();

        // stat relative to dirfd (miss + hit) matches fast_stat_abs.
        let (st_abs, mnt_abs) = vfs
            .fast_stat_abs("/dir/file.txt", true, 0, 0, seq)
            .unwrap()
            .expect("abs fast stat");
        let (st_rel1, mnt_rel1) = vfs
            .fast_stat_at(Some(&dir_fd), "file.txt", true, 0, 0, seq)
            .unwrap()
            .expect("rel fast stat miss");
        let (st_rel2, mnt_rel2) = vfs
            .fast_stat_at(Some(&dir_fd), "file.txt", true, 0, 0, seq)
            .unwrap()
            .expect("rel fast stat cache hit");
        assert_eq!(st_abs.ino, st_rel1.ino);
        assert_eq!(st_abs.size, st_rel1.size);
        assert_eq!(st_rel1.ino, st_rel2.ino);
        assert_eq!(st_rel1.size, st_rel2.size);
        assert_eq!(mnt_abs, mnt_rel1);
        assert_eq!(mnt_rel1, mnt_rel2);
        assert_ne!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);

        // Multi-component relative path and non-following symlink stat.
        let (st_nested, _) = vfs
            .fast_stat_at(Some(&dir_fd), "sub/nested.txt", true, 0, 0, seq)
            .unwrap()
            .expect("nested rel fast stat");
        assert_eq!(st_nested.size, 6);
        let (st_link, _) = vfs
            .fast_stat_at(Some(&dir_fd), "link", false, 0, 0, seq)
            .unwrap()
            .expect("nofollow symlink stat");
        assert!(st_link.mode.is_symlink());
        assert!(vfs
            .fast_stat_at(Some(&dir_fd), "link", true, 0, 0, seq)
            .unwrap()
            .is_none());
        assert!(vfs
            .fast_stat_at(Some(&dir_fd), "../dir/file.txt", true, 0, 0, seq)
            .unwrap()
            .is_none());

        // Non-directory dirfd -> ENOTDIR for relative path, ignored for absolute path.
        assert!(matches!(
            vfs.fast_stat_at(Some(&file_fd), "file.txt", true, 0, 0, seq),
            Err(FsError::NotDir)
        ));
        assert!(vfs
            .fast_stat_at(Some(&file_fd), "/dir/file.txt", true, 0, 0, seq)
            .unwrap()
            .is_some());

        // access relative to dirfd: R_OK allowed for uid 1000, W_OK denied, bad mode -> EINVAL.
        assert_eq!(
            vfs.fast_access_at(
                Some(&dir_fd),
                "file.txt",
                4,
                true,
                1000,
                1000,
                1000,
                1000,
                seq
            )
            .unwrap(),
            Some(())
        );
        assert!(matches!(
            vfs.fast_access_at(
                Some(&dir_fd),
                "file.txt",
                2,
                true,
                1000,
                1000,
                1000,
                1000,
                seq
            ),
            Err(FsError::PermDenied)
        ));
        assert!(matches!(
            vfs.fast_access_at(
                Some(&dir_fd),
                "file.txt",
                8,
                true,
                1000,
                1000,
                1000,
                1000,
                seq
            ),
            Err(FsError::Invalid)
        ));

        // readlinkat relative to dirfd: symlink returns target, regular file returns EINVAL.
        let mut link_buf = [0u8; 32];
        let n = vfs
            .fast_readlink_at_into(Some(&dir_fd), "link", &mut link_buf, 0, 0, seq)
            .unwrap()
            .expect("rel readlink hit");
        assert_eq!(&link_buf[..n], b"file.txt");
        assert!(matches!(
            vfs.fast_readlink_at_into(Some(&dir_fd), "file.txt", &mut link_buf, 0, 0, seq),
            Err(FsError::Invalid)
        ));

        // openat O_RDONLY relative to dirfd reads expected content & returns (dev, ino);
        // O_NOFOLLOW on symlink -> ELOOP.
        let (opened, open_dev, open_ino) = vfs
            .fast_open_rdonly_at(Some(&dir_fd), "file.txt", OpenFlags::O_RDONLY, 0, 0, seq)
            .unwrap()
            .expect("rel fast open");
        assert_eq!(open_dev, st_abs.dev);
        assert_eq!(open_ino, st_abs.ino);
        let mut data = [0u8; 32];
        let nr = opened
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle")
            .inode()
            .read_at(0, &mut data)
            .unwrap();
        assert_eq!(&data[..nr], b"hello-dirfd");
        drop(opened);
        assert!(matches!(
            vfs.fast_open_rdonly_at(
                Some(&dir_fd),
                "link",
                OpenFlags::O_RDONLY | OpenFlags::O_NOFOLLOW,
                0,
                0,
                seq
            ),
            Err(FsError::SymlinkLoop)
        ));

        // Non-root fast_open_create_abs strips set-ID bits (matching creation_mode).
        assert_eq!(
            vfs.fast_chmod_abs("/dir", 0o777, false, 0, 0, seq).unwrap(),
            Some(())
        );
        let created_nonroot = vfs
            .fast_open_create_abs(
                "/dir/nonroot_suid.txt",
                OpenFlags::O_CREAT | OpenFlags::O_WRONLY,
                0o6755,
                0o022,
                1000,
                1000,
                seq,
            )
            .unwrap()
            .expect("non-root fast_open_create_abs");
        drop(created_nonroot);
        let (st_nonroot, _) = vfs
            .fast_stat_at(Some(&dir_fd), "nonroot_suid.txt", true, 0, 0, seq)
            .unwrap()
            .unwrap();
        assert_eq!(st_nonroot.mode.perm, 0o0755);
        vfs.unlink_trusted("/dir/nonroot_suid.txt", Some(false))
            .unwrap();
        assert_eq!(
            vfs.fast_chmod_abs("/dir", 0o755, false, 0, 0, seq).unwrap(),
            Some(())
        );

        // utimensat relative to dirfd updates timestamps on regular file without clearing cache.
        assert_eq!(
            vfs.fast_utimens_at(
                Some(&dir_fd),
                "file.txt",
                kernel_core::syscall::VfsUtimeSpec::Set {
                    sec: 1234,
                    nsec: 567
                },
                kernel_core::syscall::VfsUtimeSpec::Set {
                    sec: 2345,
                    nsec: 678
                },
                false,
                0,
                0,
                seq,
            )
            .unwrap(),
            Some(())
        );
        assert_ne!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
        let (st_after, _) = vfs
            .fast_stat_at(Some(&dir_fd), "file.txt", true, 0, 0, seq)
            .unwrap()
            .unwrap();
        assert_eq!(st_after.atime.sec, 1234);
        assert_eq!(st_after.atime.nsec, 567);
        assert_eq!(st_after.mtime.sec, 2345);
        assert_eq!(st_after.mtime.nsec, 678);

        // Chmod directory 0o600 must invalidate OPEN_PATH_CACHE and deny search for uid 1000.
        assert_eq!(
            vfs.fast_chmod_abs("/dir", 0o600, false, 0, 0, seq).unwrap(),
            Some(())
        );
        assert_eq!(OPEN_PATH_CACHE_DIRTY_MASK.load(Ordering::Acquire), 0);
        assert!(matches!(
            vfs.fast_stat_at(Some(&dir_fd), "file.txt", true, 1000, 1000, seq),
            Err(FsError::PermDenied)
        ));
        assert_eq!(
            vfs.fast_chmod_abs("/dir", 0o755, false, 0, 0, seq).unwrap(),
            Some(())
        );

        // Populate cache again, rename file, and verify stale relative name returns NotFound.
        assert!(vfs
            .fast_stat_at(Some(&dir_fd), "file.txt", true, 0, 0, seq)
            .unwrap()
            .is_some());
        vfs.rename_trusted("/dir/file.txt", "/dir/moved.txt", false)
            .unwrap();
        assert!(matches!(
            vfs.fast_stat_at(Some(&dir_fd), "file.txt", true, 0, 0, seq),
            Err(FsError::NotFound)
        ));
        assert!(vfs
            .fast_stat_at(Some(&dir_fd), "moved.txt", true, 0, 0, seq)
            .unwrap()
            .is_some());
    }

    #[test]
    fn fast_at_dirfd_opath_succeeds_and_detached_mount_falls_back() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        lsm::init();
        let vfs = fixture();

        vfs.create_trusted("/mnt", FileMode::directory(0o755))
            .unwrap();
        let sub_fs = RamFs::try_new().unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/mnt", sub_fs)
            .unwrap();
        let f = vfs
            .create_trusted("/mnt/data.txt", FileMode::regular(0o644))
            .unwrap();
        f.write_at(0, b"submount").unwrap();
        drop(f);

        let ctx = context_at(&vfs, "/", "/", 0);
        let (opath_dir_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/mnt",
                OpenFlags::from_bits(OpenFlags::O_PATH | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ctx,
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(opath_dir_fd.is_vfs_dir(), Some(true));

        let seq = kernel_core::process::syscall_slow_event_seq();
        // O_PATH directory fd works on fast_stat_at and fast_open_rdonly_at.
        let (st, _) = vfs
            .fast_stat_at(Some(&opath_dir_fd), "data.txt", true, 0, 0, seq)
            .unwrap()
            .expect("O_PATH dirfd fast stat");
        assert_eq!(st.size, 8);
        let (opened, open_dev, open_ino) = vfs
            .fast_open_rdonly_at(
                Some(&opath_dir_fd),
                "data.txt",
                OpenFlags::O_RDONLY,
                0,
                0,
                seq,
            )
            .unwrap()
            .expect("O_PATH dirfd fast open");
        assert_eq!(open_dev, st.dev);
        assert_eq!(open_ino, st.ino);
        drop(opened);

        // Detach `/mnt` with MNT_DETACH while opath_dir_fd is still open:
        // fast path must fall back cleanly (`Ok(None)`), never using stale view.
        let umount_ctx = context_at(&vfs, "/", "/", 0);
        vfs.umount2_syscall_with_context("/mnt", 2, true, Some(umount_ctx))
            .unwrap();
        assert!(vfs
            .fast_stat_at(Some(&opath_dir_fd), "data.txt", true, 0, 0, seq)
            .unwrap()
            .is_none());
        assert!(vfs
            .fast_open_rdonly_at(
                Some(&opath_dir_fd),
                "data.txt",
                OpenFlags::O_RDONLY,
                0,
                0,
                seq
            )
            .unwrap()
            .is_none());

        // Pinned bpffs object reports FileType::Regular, but BpfPinnedInode::open
        // must reject direct opens with ENXIO (FsError::NoDevice) on the dirfd fast path.
        vfs.create_trusted("/bpf", FileMode::directory(0o755))
            .unwrap();
        let bpffs = crate::bpffs::BpfFs::try_new().unwrap();
        bpffs
            .root_inode()
            .as_any()
            .downcast_ref::<crate::bpffs::BpfDirInode>()
            .unwrap()
            .pin_object("prog", Arc::new(42u32), 0, 0)
            .unwrap();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/bpf", bpffs)
            .unwrap();
        let bpf_ctx = context_at(&vfs, "/", "/", 0);
        let (bpf_dir_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/bpf",
                OpenFlags::from_bits(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                bpf_ctx,
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert!(matches!(
            vfs.fast_open_rdonly_at(Some(&bpf_dir_fd), "prog", OpenFlags::O_RDONLY, 0, 0, seq),
            Err(FsError::NoDevice)
        ));
    }

    #[test]
    fn mount_umount_flags_options_busy_and_expire() {
        use kernel_core::SyscallError;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = fixture();

        vfs.create_trusted("/m1", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/m2", FileMode::directory(0o755))
            .unwrap();

        let root_ctx = || context_at(&vfs, "/", "/", 0);
        let opt_ctx = || Some(context_at(&vfs, "/", "/", 0));

        const MS_RDONLY: u64 = 1;
        const MS_NOSUID: u64 = 2;
        const MS_NOEXEC: u64 = 8;
        const MS_REMOUNT: u64 = 32;
        const MS_NOSYMFOLLOW: u64 = 256;
        const MS_BIND: u64 = 4096;
        const MS_UNBINDABLE: u64 = 1 << 17;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SHARED: u64 = 1 << 20;
        const MS_MANDLOCK: u64 = 64;
        const MS_STRICTATIME: u64 = 1 << 24;
        const MNT_DETACH: u32 = 2;
        const MNT_EXPIRE: u32 = 4;

        // 1. Unknown options and unsupported flags fail closed.
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                Some("tmpfs"),
                0,
                Some("bogus=1"),
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                Some("tmpfs"),
                MS_MANDLOCK,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                Some("tmpfs"),
                MS_STRICTATIME,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EOPNOTSUPP)
        );

        // 1b. Optionless tmpfs defaults to mode 01777 and mounter's fsuid/fsgid
        // even when effective UID/GID remain 0.
        let mut fsid_ctx = context_at(&vfs, "/", "/", 0);
        fsid_ctx.fsuid = Some(1000);
        fsid_ctx.fsgid = Some(2000);
        vfs.mount_syscall_with_context(None, "/m2", Some("tmpfs"), 0, None, true, Some(fsid_ctx))
            .expect("mount optionless tmpfs");
        let m2_default_stat = vfs
            .lookup_using("/m2", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap()
            .inode
            .stat()
            .unwrap();
        assert_eq!(m2_default_stat.mode.perm, 0o1777);
        assert_eq!(m2_default_stat.uid, 1000);
        assert_eq!(m2_default_stat.gid, 2000);
        vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx())
            .expect("umount optionless tmpfs");

        // 2. tmpfs options (mode=0700, uid=1000, gid=1000) apply before publish.
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            Some("tmpfs"),
            MS_NOSUID | MS_NOEXEC | MS_NOSYMFOLLOW,
            Some("mode=0700,uid=1000,gid=1000"),
            true,
            opt_ctx(),
        )
        .expect("mount tmpfs with mode/uid/gid options");

        let m1_resolved = vfs
            .lookup_using("/m1", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        let m1_stat = m1_resolved.inode.stat().unwrap();
        assert_eq!(m1_stat.mode.perm, 0o700);
        assert_eq!(m1_stat.uid, 1000);
        assert_eq!(m1_stat.gid, 1000);
        assert!(m1_resolved.mount.is_nosuid());
        assert!(m1_resolved.mount.is_noexec());
        assert!(m1_resolved.mount.is_nosymfollow());
        drop(m1_resolved);

        #[cfg(feature = "host_harness")]
        {
            use kernel_core::syscall::{
                LandlockDomain, LandlockLayer, LANDLOCK_ACCESS_FS_READ_FILE,
            };

            let layer = |handled_access_fs| LandlockLayer {
                handled_access_fs,
                handled_access_net: 2,
                path_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                net_rules: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            };
            let fs = LandlockDomain::try_new(None, 1, layer(LANDLOCK_ACCESS_FS_READ_FILE)).unwrap();
            // A network-only layer must not hide an inherited filesystem restriction.
            let stacked = LandlockDomain::try_new(Some(fs), 2, layer(0)).unwrap();
            let confined = || {
                let mut ctx = root_ctx();
                ctx.has_cap_sys_admin = true;
                ctx.landlock_domain = Some(stacked.clone());
                ctx
            };
            assert_eq!(
                vfs.mount_syscall_with_context(
                    Some("/m1"),
                    "/m2",
                    None,
                    MS_BIND,
                    None,
                    true,
                    Some(confined())
                ),
                Err(SyscallError::EPERM)
            );
            assert_eq!(
                vfs.umount2_syscall_with_context("/m1", 0, true, Some(confined())),
                Err(SyscallError::EPERM)
            );
            assert_eq!(
                vfs.mount_setattr_at_with_context(
                    &confined(),
                    -100,
                    Some("/m1"),
                    0,
                    MS_RDONLY,
                    0,
                    0,
                    None,
                    false
                ),
                Err(FsError::NotPermitted)
            );
            let tree = kernel_core::syscall::MountTreeFile::try_new("tmpfs", "tmpfs", "", 0, false)
                .unwrap();
            assert_eq!(
                vfs.apply_mount_tree_attr_state_with_context(
                    &confined(),
                    &tree.state,
                    MS_RDONLY,
                    0,
                    0,
                    None,
                    false
                ),
                Err(FsError::NotPermitted)
            );
            assert_eq!(
                vfs.pivot_authorized("/m1", "/m2", confined(), |_, _, _| panic!(
                    "must deny before pivot authorization"
                )),
                Err(FsError::NotPermitted)
            );
            // The same policy applies to clone, attach and move.
            assert_eq!(
                Vfs::authorize_mount_tree_change(&confined()),
                Err(FsError::NotPermitted)
            );

            let network = LandlockDomain::try_new(None, 1, layer(0)).unwrap();
            let net = |admin| {
                let mut ctx = root_ctx();
                ctx.landlock_domain = Some(network.clone());
                ctx.has_cap_sys_admin = admin;
                ctx
            };
            assert_eq!(
                Vfs::authorize_mount_tree_change(&net(false)),
                Err(FsError::NotPermitted)
            );
            assert_eq!(Vfs::authorize_mount_tree_change(&net(true)), Ok(()));
            vfs.mount_syscall_with_context(
                Some("/m1"),
                "/m2",
                None,
                MS_BIND,
                None,
                true,
                Some(net(true)),
            )
            .expect("network-only domain allows authorized bind");
            vfs.umount2_syscall_with_context("/m2", 0, true, Some(net(true)))
                .expect("network-only domain allows authorized unmount");
        }

        // Create executable + symlink inside /m1.
        let exe = vfs
            .create_trusted("/m1/bin", FileMode::regular(0o4755))
            .unwrap();
        exe.write_at(0, b"\x7fELF-TEST").unwrap();
        drop(exe);
        vfs.symlink_using("/m1/link", "/m1/bin", root_ctx())
            .unwrap();

        // MS_NOEXEC blocks exec and X_OK on regular files, while allowing X_OK on
        // directories; MS_NOSYMFOLLOW blocks symlink traversal with ELOOP.
        assert!(matches!(
            vfs.read_exec_using_sink("/m1/bin", root_ctx(), |_| Ok(())),
            Err(SyscallError::EACCES)
        ));
        assert_eq!(
            vfs.access_authorized("/m1/bin", 1, root_ctx(), |_, _, _| Ok(())),
            Err(FsError::PermDenied)
        );
        assert_eq!(
            vfs.access_authorized("/m1", 1, root_ctx(), |_, _, _| Ok(())),
            Ok(())
        );
        assert!(matches!(
            vfs.lookup_using(
                "/m1/link",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx()
            ),
            Err(FsError::SymlinkLoop)
        ));

        // Mount source and mountpoint with space/backslash render preserved and
        // octal-escaped in /proc/mounts.
        vfs.create_trusted("/m1/build cache\\dir", FileMode::directory(0o755))
            .expect("mkdir mountpoint with space and backslash");
        vfs.mount_syscall_with_context(
            Some("scratch src"),
            "/m1/build cache\\dir",
            Some("tmpfs"),
            0,
            None,
            true,
            opt_ctx(),
        )
        .expect("mount on path with space and backslash");
        let mounts_text = vfs
            .render_mounts_in_namespace(&ROOT_MNT_NAMESPACE)
            .expect("render /proc/mounts");
        assert!(
            mounts_text
                .as_str()
                .contains("scratch\\040src /m1/build\\040cache\\134dir tmpfs rw 0 0\n"),
            "expected preserved escaped source and mountpoint in /proc/mounts, got: {}",
            mounts_text.as_str()
        );
        vfs.umount2_syscall_with_context("/m1/build cache\\dir", 0, true, opt_ctx())
            .expect("umount space/backslash mountpoint");

        // Initial `MS_BIND | MS_RELATIME` inherits source attributes and ignores
        // MS_RELATIME, while `MS_REMOUNT | MS_BIND | MS_RELATIME` still fails with EOPNOTSUPP.
        const MS_RELATIME: u64 = 1 << 21;
        vfs.mount_syscall_with_context(
            Some("/m1"),
            "/m2",
            None,
            MS_BIND | MS_RELATIME,
            None,
            true,
            opt_ctx(),
        )
        .expect("initial MS_BIND | MS_RELATIME succeeds");
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m2",
                None,
                MS_REMOUNT | MS_BIND | MS_RELATIME,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EOPNOTSUPP)
        );
        vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx())
            .expect("umount bind mount");

        // 3. Open writable FD pins mount against RW->RO remount (EBUSY) and ordinary umount (EBUSY).
        let (rw_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1/bin",
                OpenFlags::from_bits(OpenFlags::O_RDWR),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                None,
                MS_REMOUNT | MS_RDONLY,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EBUSY)
        );
        assert_eq!(
            vfs.umount2_syscall_with_context("/m1", 0, true, opt_ctx()),
            Err(SyscallError::EBUSY)
        );
        drop(rw_fd);

        // 4. Remount RO succeeds once writers close and blocks writes/creates with EROFS,
        // while reads still succeed.
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT | MS_RDONLY | MS_NOSUID,
            None,
            true,
            opt_ctx(),
        )
        .expect("remount RO");
        assert!(matches!(
            vfs.create_using("/m1/new", FileMode::regular(0o644), root_ctx()),
            Err(FsError::ReadOnly)
        ));
        assert!(matches!(
            vfs.open_at_authorized_with_stat(
                None,
                "/m1/bin",
                OpenFlags::from_bits(OpenFlags::O_WRONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            ),
            Err(FsError::ReadOnly)
        ));
        // Read-only open on RO mount succeeds, and MS_NOSUID suppresses setuid on exec.
        let (ro_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1/bin",
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        drop(ro_fd);
        let (setid, _, exec_handle) = vfs
            .read_exec_using_sink("/m1/bin", root_ctx(), |_| Ok(()))
            .expect("exec allowed after clearing MS_NOEXEC via remount");
        assert!(setid.setuid.is_none() && setid.setgid.is_none());
        drop(exec_handle);

        // 5. Propagation: MS_SHARED and MS_SLAVE persist peer-group state;
        // MS_UNBINDABLE blocks MS_BIND; MS_PRIVATE restores bindability.
        vfs.mount_syscall_with_context(None, "/m1", None, MS_SHARED, None, true, opt_ctx())
            .expect("set MS_SHARED");
        const MS_SLAVE: u64 = 1 << 19;
        vfs.mount_syscall_with_context(None, "/m1", None, MS_SLAVE, None, true, opt_ctx())
            .expect("set MS_SLAVE");
        vfs.mount_syscall_with_context(None, "/m1", None, MS_UNBINDABLE, None, true, opt_ctx())
            .expect("set MS_UNBINDABLE");
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("/m1"),
                "/m2",
                None,
                MS_BIND,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EINVAL)
        );
        vfs.mount_syscall_with_context(None, "/m1", None, MS_PRIVATE, None, true, opt_ctx())
            .expect("set MS_PRIVATE");
        vfs.mount_syscall_with_context(Some("/m1"), "/m2", None, MS_BIND, None, true, opt_ctx())
            .expect("bind mount after restoring MS_PRIVATE");

        // 6. MNT_DETACH succeeds even while an open FD pins /m2.
        let (m2_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m2/bin",
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(
            vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx()),
            Err(SyscallError::EBUSY)
        );
        vfs.umount2_syscall_with_context("/m2", MNT_DETACH, true, opt_ctx())
            .expect("MNT_DETACH detaches busy mount");
        drop(m2_fd);

        // 7. Two-step MNT_EXPIRE: first idle probe returns EAGAIN; a non-umount
        // access clears the mark (so next probe returns EAGAIN again); second
        // consecutive idle probe unmounts.
        assert_eq!(
            vfs.umount2_syscall_with_context("/m1", MNT_EXPIRE, true, opt_ctx()),
            Err(SyscallError::EAGAIN)
        );
        let (probe_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1/bin",
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        drop(probe_fd);
        assert_eq!(
            vfs.umount2_syscall_with_context("/m1", MNT_EXPIRE, true, opt_ctx()),
            Err(SyscallError::EAGAIN)
        );
        vfs.umount2_syscall_with_context("/m1", MNT_EXPIRE, true, opt_ctx())
            .expect("second consecutive idle MNT_EXPIRE unmounts");

        // 8. Child mount namespace clones isolate per-mount flags, propagation,
        // and busy-umount refcounts from the parent namespace.
        const MS_MOVE: u64 = 8192;
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            Some("tmpfs"),
            MS_NOEXEC,
            None,
            true,
            opt_ctx(),
        )
        .expect("mount /m1 with MS_NOEXEC");
        let bin2 = vfs
            .create_trusted("/m1/app", FileMode::regular(0o755))
            .unwrap();
        bin2.write_at(0, b"\x7fELF-NS").unwrap();
        drop(bin2);

        let child_ns = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&child_ns).unwrap();
        let child_ctx = || vfs.trusted_context(&child_ns).unwrap();

        // Child clears MS_NOEXEC and marks /m1 unbindable.
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT,
            None,
            true,
            Some(child_ctx()),
        )
        .expect("child remount clearing MS_NOEXEC");
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_UNBINDABLE,
            None,
            true,
            Some(child_ctx()),
        )
        .expect("child set MS_UNBINDABLE");

        // Child can exec, but parent MUST still enforce MS_NOEXEC and stay private.
        let (_, _, child_exec) = vfs
            .read_exec_using_sink("/m1/app", child_ctx(), |_| Ok(()))
            .expect("child cleared MS_NOEXEC");
        drop(child_exec);
        assert!(matches!(
            vfs.read_exec_using_sink("/m1/app", root_ctx(), |_| Ok(())),
            Err(SyscallError::EACCES)
        ));
        let parent_m1 = vfs
            .lookup_using("/m1", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        assert!(!parent_m1.mount.is_unbindable());
        drop(parent_m1);

        // Parent's idle /m1 MUST unmount cleanly despite child_ns existing.
        vfs.umount2_syscall_with_context("/m1", 0, true, opt_ctx())
            .expect("parent idle mount must not be pinned by child namespace");
        vfs.remove_namespace_id(child_ns.id());

        // 9. MS_MOVE preserves live MountState (flags, active_writers, busy refcount)
        // across pre-move open descriptors.
        vfs.mount_syscall_with_context(None, "/m1", Some("tmpfs"), 0, None, true, opt_ctx())
            .expect("mount /m1 RW");
        let f_move = vfs
            .create_trusted("/m1/data", FileMode::regular(0o644))
            .unwrap();
        f_move.write_at(0, b"before-move").unwrap();
        drop(f_move);
        let (pre_move_rw, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1/data",
                OpenFlags::from_bits(OpenFlags::O_RDWR),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        vfs.mount_syscall_with_context(Some("/m1"), "/m2", None, MS_MOVE, None, true, opt_ctx())
            .expect("MS_MOVE /m1 -> /m2");
        // Pre-move writer MUST still block RW->RO remount and ordinary umount on /m2.
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m2",
                None,
                MS_REMOUNT | MS_RDONLY,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EBUSY)
        );
        assert_eq!(
            vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx()),
            Err(SyscallError::EBUSY)
        );
        drop(pre_move_rw);

        // Open a pre-remount FD, remount RO, and verify live flag visibility + busy check.
        let (pre_ro_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m2/data",
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        vfs.mount_syscall_with_context(
            None,
            "/m2",
            None,
            MS_REMOUNT | MS_RDONLY,
            None,
            true,
            opt_ctx(),
        )
        .expect("remount /m2 RO after writers closed");
        let handle = pre_ro_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert!(
            handle.pinned_mount().is_some_and(|m| m.is_readonly()),
            "existing descriptor must observe live MS_RDONLY after MS_MOVE + MS_REMOUNT"
        );
        assert_eq!(
            vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx()),
            Err(SyscallError::EBUSY)
        );
        drop(pre_ro_fd);
        vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx())
            .expect("unmount /m2 after closing last descriptor");

        // 10. Regression checks: MS_SYNCHRONOUS returns EOPNOTSUPP, MS_BIND|MS_REC
        // clones the mount subtree cleanly, stat_using clears MNT_EXPIRE, MS_NOEXEC
        // disables mmap_backing allows_exec(), writable MAP_SHARED keeps
        // active_writers > 0 after FD close, and inherited parent DirectoryHandles
        // in a child mount namespace resolve to child's Mount.
        const MS_SYNCHRONOUS: u64 = 16;
        const MS_REC: u64 = 16384;
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                Some("tmpfs"),
                MS_SYNCHRONOUS,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EOPNOTSUPP)
        );
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            Some("tmpfs"),
            MS_NOEXEC,
            None,
            true,
            opt_ctx(),
        )
        .expect("mount /m1 with MS_NOEXEC");
        vfs.mount_syscall_with_context(
            Some("/m1"),
            "/m2",
            None,
            MS_BIND | MS_REC,
            None,
            true,
            opt_ctx(),
        )
        .expect("recursive MS_BIND | MS_REC succeeds");
        vfs.umount2_syscall_with_context("/m2", 0, true, opt_ctx())
            .expect("unmount /m2 after MS_BIND | MS_REC");

        let f_mm = vfs
            .create_trusted("/m1/map.bin", FileMode::regular(0o644))
            .unwrap();
        f_mm.write_at(0, b"mmap-test").unwrap();
        drop(f_mm);
        let (mm_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1/map.bin",
                OpenFlags::from_bits(OpenFlags::O_RDWR),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        let backing = mm_fd.mmap_backing(true).expect("mmap_backing on RW fd");
        assert!(
            !backing.allows_exec(),
            "MS_NOEXEC mount must disallow PROT_EXEC on file-backed mmap"
        );
        backing
            .try_on_shared_mmap_attach(true)
            .expect("attach writable MAP_SHARED");
        drop(mm_fd);
        // Even after FD closes, live writable MAP_SHARED MUST block RO remount.
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/m1",
                None,
                MS_REMOUNT | MS_RDONLY,
                None,
                true,
                opt_ctx(),
            ),
            Err(SyscallError::EBUSY)
        );
        backing.on_shared_mmap_detach_with_mode(true);
        drop(backing);

        // stat_using between two MNT_EXPIRE probes clears the expire mark.
        assert_eq!(
            vfs.umount2_syscall_with_context("/m1", MNT_EXPIRE, true, opt_ctx()),
            Err(SyscallError::EAGAIN)
        );
        vfs.stat_using("/m1/map.bin", true, root_ctx()).unwrap();
        assert_eq!(
            vfs.umount2_syscall_with_context("/m1", MNT_EXPIRE, true, opt_ctx()),
            Err(SyscallError::EAGAIN)
        );

        // Inherited parent FsContextState (root/cwd handles) in a cloned child
        // namespace MUST canonicalize to the child's Mount so remounting `/` in
        // the child never mutates the parent's root flags.
        let parent_fs_state = root_ctx().fs;
        let child_ns2 = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&child_ns2).unwrap();
        let inherited_child_ctx = OperationContext::trusted(child_ns2.clone(), parent_fs_state);
        vfs.mount_syscall_with_context(
            None,
            "/",
            None,
            MS_REMOUNT | MS_NOEXEC,
            None,
            true,
            Some(inherited_child_ctx),
        )
        .expect("child remount / with MS_NOEXEC via inherited handles");
        let parent_root = vfs
            .lookup_using("/", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        assert!(
            !parent_root.mount.is_noexec(),
            "parent root mount MUST NOT be mutated by child remount via inherited handles"
        );
        drop(parent_root);
        vfs.remove_namespace_id(child_ns2.id());

        // Cross-namespace directory FD (`old_dirfd`) opened BEFORE `unshare(CLONE_NEWNS)`
        // MUST preserve its original mount's read-only/writable policy during `*at`
        // resolution (`FileHandle::resolved_path` + `resolve_at`) even though the cloned
        // mount in the child namespace shares the same numeric mount ID.
        vfs.create_using("/m1/ns_probe", FileMode::regular(0o644), root_ctx())
            .expect("create /m1/ns_probe");
        let (orig_dir_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1",
                OpenFlags::from_bits(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .expect("open /m1 directory FD in parent namespace");
        let orig_dir_handle = orig_dir_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        let child_ns3 = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&child_ns3).unwrap();
        let child3_ctx = || vfs.trusted_context(&child_ns3).unwrap();
        // Bind-remount ONLY the child clone of `/m1` read-only; parent `/m1` stays RW.
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT | MS_BIND | MS_RDONLY,
            None,
            true,
            Some(child3_ctx()),
        )
        .expect("child bind-remount /m1 RO");
        // Relative traversal through `orig_dir_handle` from `child_ns3` MUST resolve
        // onto the original writable mount (NOT the RO clone) so `MountWriterGuard` succeeds.
        let via_orig_rw = vfs
            .observe(&child3_ctx(), |view| {
                Vfs::resolve_target_in_view(
                    &child3_ctx(),
                    view,
                    0,
                    Some(orig_dir_handle),
                    "ns_probe",
                    FinalLink::Follow,
                    false,
                )
            })
            .expect("resolve via orig_dirfd in RO child ns");
        assert!(
            !via_orig_rw.mount.is_readonly(),
            "old_dirfd from writable parent ns must stay writable in RO child ns"
        );
        drop(
            crate::path::MountWriterGuard::try_acquire(&via_orig_rw.mount)
                .expect("writer guard succeeds on writable orig_dirfd"),
        );
        drop(via_orig_rw);
        // Reverse arrangement: make child clone RW and parent mount bind-RO; `orig_dir_handle`
        // MUST now reject writes with `EROFS` even from the writable child namespace.
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT | MS_BIND,
            None,
            true,
            Some(child3_ctx()),
        )
        .expect("child bind-remount /m1 RW");
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT | MS_BIND | MS_RDONLY,
            None,
            true,
            opt_ctx(),
        )
        .expect("parent bind-remount /m1 RO");
        let via_orig_ro = vfs
            .observe(&child3_ctx(), |view| {
                Vfs::resolve_target_in_view(
                    &child3_ctx(),
                    view,
                    0,
                    Some(orig_dir_handle),
                    "ns_probe",
                    FinalLink::Follow,
                    false,
                )
            })
            .expect("resolve via RO orig_dirfd in RW child ns");
        assert!(
            via_orig_ro.mount.is_readonly(),
            "old_dirfd from RO parent ns must stay RO in RW child ns"
        );
        assert_eq!(
            crate::path::MountWriterGuard::try_acquire(&via_orig_ro.mount).err(),
            Some(FsError::ReadOnly)
        );
        drop(via_orig_ro);
        drop(orig_dir_fd);
        vfs.mount_syscall_with_context(
            None,
            "/m1",
            None,
            MS_REMOUNT | MS_BIND,
            None,
            true,
            opt_ctx(),
        )
        .expect("restore parent /m1 RW");
        vfs.remove_namespace_id(child_ns3.id());

        // Stacking a new filesystem mount directly over an existing non-root
        // mount point (e.g. mounting a fresh `proc` over inherited `/proc`, or
        // stacking `tmpfs` over `/m1`): lookup reaches the top mount, `..`
        // climbs cleanly to `/`, and `umount2` reveals the underlying mount.
        vfs.create_using("/m1/under_marker", FileMode::regular(0o644), root_ctx())
            .expect("create marker on underlying /m1");
        vfs.mount_syscall_with_context(
            Some("stack-top"),
            "/m1",
            Some("tmpfs"),
            0,
            None,
            true,
            opt_ctx(),
        )
        .expect("stack second tmpfs directly over existing /m1 mount point");
        assert!(
            vfs.lookup_using(
                "/m1/under_marker",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx()
            )
            .is_err(),
            "top stacked mount must shadow underlying mount entries"
        );
        vfs.create_using("/m1/top_marker", FileMode::regular(0o644), root_ctx())
            .expect("create marker on top stacked mount");
        let stacked_parent = vfs
            .lookup_using(
                "/m1/..",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect(".. from stacked mount reaches /");
        let root_resolved = vfs
            .lookup_using("/", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        assert!(
            stacked_parent.same(&root_resolved),
            "/m1/.. from stacked mount must climb through all stacked layers to /"
        );
        drop(stacked_parent);
        drop(root_resolved);
        vfs.umount2_syscall_with_context("/m1", 0, true, opt_ctx())
            .expect("unmount top stacked mount on /m1");
        assert!(
            vfs.lookup_using(
                "/m1/under_marker",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx()
            )
            .is_ok(),
            "unmounting top stacked mount must reveal underlying mount"
        );
        assert!(
            vfs.lookup_using(
                "/m1/top_marker",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx()
            )
            .is_err(),
            "top stacked mount entries must vanish after unmount"
        );

        // Inherited directory FD on `/` from parent namespace MUST follow mount
        // crossings in its original mount tree (so `openat(orig_root_fd, "m1/under_marker")`
        // crosses into parent's `/m1` even after `child_ns4` unmounts `/m1`).
        let (orig_root_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/",
                OpenFlags::from_bits(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .expect("open / directory FD in parent namespace");
        let orig_root_handle = orig_root_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        let child_ns4 = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        vfs.materialize_namespace(&child_ns4).unwrap();
        let child4_ctx = || vfs.trusted_context(&child_ns4).unwrap();
        vfs.umount2_syscall_with_context("/m1", 0, true, Some(child4_ctx()))
            .expect("unmount /m1 in child_ns4 only");
        let crossed = vfs
            .observe(&child4_ctx(), |view| {
                Vfs::resolve_target_in_view(
                    &child4_ctx(),
                    view,
                    0,
                    Some(orig_root_handle),
                    "m1/under_marker",
                    FinalLink::Follow,
                    false,
                )
            })
            .expect("inherited parent root FD must cross into parent namespace's /m1");
        assert!(
            !crossed.mount.is_readonly(),
            "crossed mount belongs to original parent namespace's /m1"
        );
        drop(crossed);
        drop(orig_root_fd);
        vfs.remove_namespace_id(child_ns4.id());

        // Lazy unmount (`MNT_DETACH`) disconnects the mount's parent edge so
        // `openat(detached_fd, "..")` stays at the detached mount root instead
        // of escaping to the parent directory above `/m1`.
        let (m1_root_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/m1",
                OpenFlags::from_bits(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .expect("open /m1 root FD before MNT_DETACH");
        let m1_root_handle = m1_root_fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        let m1_fs_id = m1_root_handle.inode().fs_id();
        let m1_root_ino = m1_root_handle.inode().ino();
        vfs.umount2_syscall_with_context("/m1", 2 /* MNT_DETACH */, true, opt_ctx())
            .expect("lazy detach /m1 while root FD is open");
        let dotdot = vfs
            .observe(&root_ctx(), |view| {
                Vfs::resolve_target_in_view(
                    &root_ctx(),
                    view,
                    0,
                    Some(m1_root_handle),
                    "..",
                    FinalLink::Follow,
                    false,
                )
            })
            .expect(".. from detached root FD stays at detached root");
        assert_eq!(
            dotdot.inode.fs_id(),
            m1_fs_id,
            ".. must not escape detached mount"
        );
        assert_eq!(
            dotdot.inode.ino(),
            m1_root_ino,
            ".. must stay on detached mount root"
        );
        drop(dotdot);
        drop(m1_root_fd);

        // After `pivot_root("/new", "/new/old")`, redirected process root/cwd handles
        // MUST NOT keep `/old` busy on ordinary `umount2("/old", 0)`, while genuine
        // open descriptors on the old root MUST continue to pin it (`EBUSY`).
        let pvfs = pivot_fixture();
        let pv_ns = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
        pvfs.materialize_namespace(&pv_ns).unwrap();
        let pv_ctx = || pvfs.trusted_context(&pv_ns).unwrap();
        pvfs.create_using("/old_pin", FileMode::regular(0o644), pv_ctx())
            .unwrap();
        let (old_fd, _) = pvfs
            .open_at_authorized_with_stat(
                None,
                "/old_pin",
                OpenFlags::from_bits(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                pv_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .unwrap();
        let pv_proc = kernel_core::process::Process::try_new_pcb(
            901,
            0,
            kernel_core::process::ProcessNameSnapshot::from_parts("pivot-umount", ""),
            10,
        )
        .unwrap();
        {
            let mut p = pv_proc.lock();
            p.mount_ns = pv_ns.clone();
            let _ = p.fs.replace(pv_ctx().fs);
        }
        // Also attach a second process whose `cwd` is on a subdirectory of the
        // old root (`old_sub`): `pivot_root` redirects its `root` (`/` -> new
        // root) but MUST NOT redirect its unredirected subdirectory `cwd`, so
        // `old_sub` continues to pin `/old` (`EBUSY`) until it leaves.
        pvfs.create_using("/old_sub", FileMode::directory(0o755), pv_ctx())
            .unwrap();
        let old_sub_handle = pvfs
            .lookup_using(
                "/old_sub",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &pv_ctx(),
            )
            .unwrap()
            .directory_handle()
            .unwrap();
        let pv_sub_proc = kernel_core::process::Process::try_new_pcb(
            902,
            0,
            kernel_core::process::ProcessNameSnapshot::from_parts("pivot-subcwd", ""),
            10,
        )
        .unwrap();
        {
            let mut p = pv_sub_proc.lock();
            p.mount_ns = pv_ns.clone();
            let mut st = pv_ctx().fs;
            st.cwd = Some(old_sub_handle);
            let _ = p.fs.replace(st);
        }
        let (pv_slot, pv_sub_slot) = {
            let mut table = kernel_core::process::PROCESS_TABLE.write();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let slot1 = table.len();
            table.try_push(Some(Arc::clone(&pv_proc))).unwrap();
            let slot2 = table.len();
            table.try_push(Some(Arc::clone(&pv_sub_proc))).unwrap();
            (slot1, slot2)
        };
        struct PvSlotGuard(usize, usize);
        impl Drop for PvSlotGuard {
            fn drop(&mut self) {
                let mut table = kernel_core::process::PROCESS_TABLE.write();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
                if let Some(s) = table.get_mut(self.1) {
                    *s = None;
                }
            }
        }
        let _pv_guard = PvSlotGuard(pv_slot, pv_sub_slot);
        pvfs.pivot_authorized("/new", "/new/old", pv_ctx(), |_, _, _| Ok(()))
            .expect("pivot_root into /new");
        // Genuine open FD and unredirected subdirectory cwd on old filesystem
        // MUST still pin `/old` with EBUSY.
        assert_eq!(
            pvfs.umount2_syscall_with_context("/old", 0, true, Some(pv_ctx())),
            Err(SyscallError::EBUSY)
        );
        drop(old_fd);
        // Unredirected subdirectory `cwd` on `pv_sub_proc` still pins `/old`.
        assert_eq!(
            pvfs.umount2_syscall_with_context("/old", 0, true, Some(pv_ctx())),
            Err(SyscallError::EBUSY)
        );
        // Once `pv_sub_proc` moves its `cwd` to the new root, only redirected
        // root/cwd handles remain (already rebound to new root) so ordinary
        // `umount2("/old", 0)` succeeds cleanly.
        {
            let p = pv_sub_proc.lock();
            let _ = p.fs.replace(pv_ctx().fs);
        }
        pvfs.umount2_syscall_with_context("/old", 0, true, Some(pv_ctx()))
            .expect("ordinary umount2(/old, 0) succeeds after pivot_root rebind");
        drop(_pv_guard);
        drop(pv_sub_proc);
        drop(pv_proc);
        pvfs.remove_namespace_id(pv_ns.id());
    }

    #[test]
    fn overlay_mount_syscall_validates_options_and_mounts_merged_tree() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let root_ram = crate::ramfs::RamFs::try_new().expect("root ramfs");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ram.clone())
            .expect("mount /");

        let _ = vfs
            .create_trusted("/lower", FileMode::directory(0o755))
            .expect("mkdir /lower");
        let _ = vfs
            .create_trusted("/upper", FileMode::directory(0o755))
            .expect("mkdir /upper");
        let _ = vfs
            .create_trusted("/work", FileMode::directory(0o755))
            .expect("mkdir /work");
        let _ = vfs
            .create_trusted("/merged", FileMode::directory(0o755))
            .expect("mkdir /merged");
        let hello = vfs
            .create_trusted("/lower/hello.txt", FileMode::regular(0o644))
            .expect("create /lower/hello.txt");
        hello.write_at(0, b"overlay-hello").expect("write lower");
        drop(hello);

        let root_ctx = || context_at(&vfs, "/", "/", 0);

        // Missing lowerdir or upperdir without workdir must fail with EINVAL.
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("overlay"),
                "/merged",
                Some("overlay"),
                0,
                Some("upperdir=/upper"),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("overlay"),
                "/merged",
                Some("overlay"),
                0,
                Some("lowerdir=/lower,upperdir=/upper"),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL)
        );

        // Duplicate or empty options must fail with EINVAL.
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("overlay"),
                "/merged",
                Some("overlay"),
                0,
                Some("lowerdir=/lower,lowerdir=/lower"),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("overlay"),
                "/merged",
                Some("overlay"),
                0,
                Some("lowerdir="),
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EINVAL)
        );

        // Mount a separate tmpfs backing mount for upper/work to verify mount pinning
        // (EBUSY on umount and RW->RO remount while overlay is mounted).
        let _ = vfs
            .create_trusted("/backing", FileMode::directory(0o755))
            .expect("mkdir /backing");
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/backing",
            Some("tmpfs"),
            0,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("mount /backing");
        let _ = vfs
            .create_trusted("/backing/upper", FileMode::directory(0o755))
            .expect("mkdir /backing/upper");
        let _ = vfs
            .create_trusted("/backing/work", FileMode::directory(0o755))
            .expect("mkdir /backing/work");

        // Valid overlay mount succeeds and exposes lower files under /merged.
        vfs.mount_syscall_with_context(
            Some("overlay"),
            "/merged",
            Some("overlay"),
            0,
            Some("lowerdir=/lower,upperdir=/backing/upper,workdir=/backing/work"),
            true,
            Some(root_ctx()),
        )
        .expect("mount overlay");

        // Backing mount is pinned busy against umount and RW->RO remount while overlay is live.
        const MS_RDONLY: u64 = 1;
        const MS_REMOUNT: u64 = 32;
        assert_eq!(
            vfs.umount2_syscall_with_context("/backing", 0, true, Some(root_ctx())),
            Err(SyscallError::EBUSY)
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/backing",
                None,
                MS_REMOUNT | MS_RDONLY,
                None,
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EBUSY)
        );

        let merged_hello = vfs
            .lookup_using(
                "/merged/hello.txt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /merged/hello.txt");
        let mut buf = [0u8; 64];
        let n = merged_hello.inode.read_at(0, &mut buf).expect("read");
        assert_eq!(&buf[..n], b"overlay-hello");
        assert_eq!(
            merged_hello.mount.fs.statfs().unwrap().f_type,
            crate::overlayfs::OVERLAYFS_SUPER_MAGIC
        );

        // Copy-up write via overlay leaves /lower/hello.txt intact.
        merged_hello.inode.truncate(0).expect("truncate");
        merged_hello
            .inode
            .write_at(0, b"overlay-updated")
            .expect("write");
        let n2 = merged_hello.inode.read_at(0, &mut buf).expect("read2");
        assert_eq!(&buf[..n2], b"overlay-updated");
        drop(merged_hello);

        let lower_hello = vfs
            .lookup_using(
                "/lower/hello.txt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /lower/hello.txt");
        let n3 = lower_hello.inode.read_at(0, &mut buf).expect("read lower");
        assert_eq!(&buf[..n3], b"overlay-hello");
        drop(lower_hello);

        vfs.umount2_syscall_with_context("/merged", 0, true, Some(root_ctx()))
            .expect("umount /merged");

        // Once overlay is unmounted, /backing is unpinned and unmounts cleanly.
        vfs.umount2_syscall_with_context("/backing", 0, true, Some(root_ctx()))
            .expect("umount /backing");

        // Lower-only overlay is inherently read-only: MS_REMOUNT clearing MS_RDONLY fails with EROFS.
        vfs.mount_syscall_with_context(
            Some("overlay"),
            "/merged",
            Some("overlay"),
            0,
            Some("lowerdir=/lower"),
            true,
            Some(root_ctx()),
        )
        .expect("mount lower-only overlay");
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/merged",
                None,
                MS_REMOUNT,
                None,
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::EROFS)
        );
        vfs.umount2_syscall_with_context("/merged", 0, true, Some(root_ctx()))
            .expect("umount lower-only /merged");
    }

    #[test]
    fn test_bind_mount_subdir_file_recursive_and_propagation() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = crate::manager::Vfs::new();
        let root_ram = crate::ramfs::RamFs::try_new().expect("root ramfs");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ram)
            .expect("mount root");

        let root_ctx = || context_at(&vfs, "/", "/", 0);

        const MS_BIND: u64 = 4096;
        const MS_REC: u64 = 16384;
        const MS_PRIVATE: u64 = 1 << 18;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;

        for dir in [
            "/src",
            "/src/sub",
            "/dst_sub",
            "/rec_src",
            "/rec_src/child",
            "/rec_dst",
        ] {
            let _ = vfs
                .create_trusted(dir, FileMode::directory(0o755))
                .expect("mkdir");
        }
        // Populate subdirectory file and standalone single-file bind source/target.
        let sub_f = vfs
            .create_trusted("/src/sub/hello.txt", FileMode::regular(0o644))
            .expect("create sub file");
        sub_f
            .write_at(0, b"SUBDIR-BIND-OK")
            .expect("write sub file");
        drop(sub_f);

        let src_file = vfs
            .create_trusted("/src/resolv.conf", FileMode::regular(0o644))
            .expect("create src file");
        src_file
            .write_at(0, b"nameserver 10.0.2.3\n")
            .expect("write src file");
        drop(src_file);

        let dst_file = vfs
            .create_trusted("/dst_resolv.conf", FileMode::regular(0o644))
            .expect("create dst file");
        dst_file.write_at(0, b"old").expect("write dst file");
        drop(dst_file);

        // 1. Subdirectory bind mount: /src/sub -> /dst_sub
        vfs.mount_syscall_with_context(
            Some("/src/sub"),
            "/dst_sub",
            None,
            MS_BIND,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("subdirectory MS_BIND succeeds");
        let bound_sub = vfs
            .lookup_using(
                "/dst_sub/hello.txt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup through subdir bind mount");
        let mut buf = [0u8; 32];
        let n = bound_sub
            .inode
            .read_at(0, &mut buf)
            .expect("read bound sub file");
        assert_eq!(&buf[..n], b"SUBDIR-BIND-OK");

        // 2. Single-file bind mount: /src/resolv.conf -> /dst_resolv.conf
        vfs.mount_syscall_with_context(
            Some("/src/resolv.conf"),
            "/dst_resolv.conf",
            None,
            MS_BIND,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("single-file MS_BIND succeeds");
        let bound_file = vfs
            .lookup_using(
                "/dst_resolv.conf",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup bound file");
        let n2 = bound_file
            .inode
            .read_at(0, &mut buf)
            .expect("read bound file");
        assert_eq!(&buf[..n2], b"nameserver 10.0.2.3\n");

        // Mismatched dir -> file bind must fail with ENOTDIR.
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("/src/sub"),
                "/dst_resolv.conf",
                None,
                MS_BIND,
                None,
                true,
                Some(root_ctx()),
            ),
            Err(SyscallError::ENOTDIR)
        );

        // 3. Recursive MS_BIND | MS_REC clones nested child mount.
        vfs.mount_syscall_with_context(
            None,
            "/rec_src",
            Some("tmpfs"),
            0,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("mount /rec_src tmpfs");
        let _ = vfs
            .create_trusted("/rec_src/nested", FileMode::directory(0o755))
            .expect("mkdir /rec_src/nested");
        vfs.mount_syscall_with_context(
            None,
            "/rec_src/nested",
            Some("tmpfs"),
            0,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("mount nested tmpfs");
        let nf = vfs
            .create_trusted("/rec_src/nested/token", FileMode::regular(0o644))
            .expect("create nested token");
        nf.write_at(0, b"RBIND-NESTED").expect("write nested token");
        drop(nf);

        vfs.mount_syscall_with_context(
            Some("/rec_src"),
            "/rec_dst",
            None,
            MS_BIND | MS_REC,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("MS_BIND | MS_REC succeeds");
        let cloned_nf = vfs
            .lookup_using(
                "/rec_dst/nested/token",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup nested token through MS_BIND | MS_REC");
        let n3 = cloned_nf
            .inode
            .read_at(0, &mut buf)
            .expect("read nested token");
        assert_eq!(&buf[..n3], b"RBIND-NESTED");

        // 4. MS_SHARED and MS_SLAVE | MS_REC succeed and emit mountinfo tags.
        vfs.mount_syscall_with_context(
            None,
            "/rec_dst",
            None,
            MS_SHARED | MS_REC,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("MS_SHARED | MS_REC");
        let mi_shared = vfs
            .render_mountinfo_for_process(&ROOT_MNT_NAMESPACE, &root_ctx().fs.root)
            .expect("render mountinfo shared");
        assert!(
            mi_shared.as_str().contains(" shared:"),
            "expected shared:<id> in mountinfo: {}",
            mi_shared.as_str()
        );
        vfs.mount_syscall_with_context(
            None,
            "/rec_dst",
            None,
            MS_SLAVE | MS_REC,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("MS_SLAVE | MS_REC");
        let mi_slave = vfs
            .render_mountinfo_for_process(&ROOT_MNT_NAMESPACE, &root_ctx().fs.root)
            .expect("render mountinfo slave");
        assert!(
            mi_slave.as_str().contains(" master:"),
            "expected master:<id> in mountinfo: {}",
            mi_slave.as_str()
        );
        vfs.mount_syscall_with_context(
            None,
            "/rec_dst",
            None,
            MS_PRIVATE | MS_REC,
            None,
            true,
            Some(root_ctx()),
        )
        .expect("MS_PRIVATE | MS_REC");

        // Clean unmounts including single-file bind mount.
        drop(bound_sub);
        drop(bound_file);
        drop(cloned_nf);
        vfs.umount2_syscall_with_context("/dst_resolv.conf", 0, true, Some(root_ctx()))
            .expect("umount single-file bind mount");
        vfs.umount2_syscall_with_context("/dst_sub", 0, true, Some(root_ctx()))
            .expect("umount subdir bind mount");
        vfs.umount2_syscall_with_context("/rec_dst/nested", 0, true, Some(root_ctx()))
            .expect("umount cloned nested mount");
        vfs.umount2_syscall_with_context("/rec_dst", 0, true, Some(root_ctx()))
            .expect("umount /rec_dst");
        vfs.umount2_syscall_with_context("/rec_src/nested", 0, true, Some(root_ctx()))
            .expect("umount /rec_src/nested");
        vfs.umount2_syscall_with_context("/rec_src", 0, true, Some(root_ctx()))
            .expect("umount /rec_src");
    }

    #[test]
    fn test_runc_container_mount_options_and_mqueue() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = crate::manager::Vfs::new();
        let root_ramfs = crate::RamFs::try_new().expect("ramfs");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
            .expect("mount /");

        let root_ctx = || context_at(&vfs, "/", "/", 0);

        const MS_NOSUID: u64 = 2;
        const MS_NODEV: u64 = 4;
        const MS_NOEXEC: u64 = 8;

        for dir in [
            "/dev",
            "/mqueue",
            "/proc_mnt",
            "/cgroup_mnt",
            "/ovl_l",
            "/ovl_u",
            "/ovl_w",
            "/ovl_m",
        ] {
            let _ = vfs
                .create_trusted(dir, FileMode::directory(0o755))
                .expect("mkdir");
        }

        // tmpfs with strictatime + nosymfollow + mode + size (exact runc /dev mount options)
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/dev",
            Some("tmpfs"),
            MS_NOSUID,
            Some("strictatime,nosymfollow,mode=755,size=65536k"),
            true,
            Some(root_ctx()),
        )
        .expect("mount tmpfs strictatime+nosymfollow");
        let dev_resolved = vfs
            .lookup_using(
                "/dev",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /dev");
        assert!(
            (dev_resolved.mount.flags() & 256) != 0,
            "tmpfs -o nosymfollow must set MS_NOSYMFOLLOW"
        );
        drop(dev_resolved);

        // mqueue mount with standard options + statfs MQUEUE_MAGIC
        vfs.mount_syscall_with_context(
            Some("mqueue"),
            "/mqueue",
            Some("mqueue"),
            MS_NOSUID | MS_NODEV | MS_NOEXEC,
            Some("relatime"),
            true,
            Some(root_ctx()),
        )
        .expect("mount mqueue");
        let mq_resolved = vfs
            .lookup_using(
                "/mqueue",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /mqueue");
        assert_eq!(mq_resolved.mount.fs.fs_type(), "mqueue");
        assert_eq!(
            mq_resolved.mount.fs.statfs().expect("mqueue statfs").f_type,
            crate::ramfs::RamFs::MQUEUE_MAGIC
        );

        // proc with hidepid=2 & relatime
        vfs.mount_syscall_with_context(
            Some("proc"),
            "/proc_mnt",
            Some("proc"),
            MS_NOSUID | MS_NODEV | MS_NOEXEC,
            Some("hidepid=2,relatime"),
            true,
            Some(root_ctx()),
        )
        .expect("mount proc with hidepid=2");

        // cgroup2 with nsdelegate,memory_recursiveprot
        vfs.mount_syscall_with_context(
            Some("cgroup2"),
            "/cgroup_mnt",
            Some("cgroup2"),
            MS_NOSUID | MS_NODEV | MS_NOEXEC,
            Some("nsdelegate,memory_recursiveprot"),
            true,
            Some(root_ctx()),
        )
        .expect("mount cgroup2 with nsdelegate");

        // overlay with index=off,metacopy=off,userxattr
        vfs.mount_syscall_with_context(
            Some("overlay"),
            "/ovl_m",
            Some("overlay"),
            0,
            Some("lowerdir=/ovl_l,upperdir=/ovl_u,workdir=/ovl_w,index=off,metacopy=off,userxattr"),
            true,
            Some(root_ctx()),
        )
        .expect("mount overlay with container options");

        // devpts with data-string security flags must apply them to mount_flags (P2 fix).
        let _ = vfs
            .create_trusted("/pts_mnt", FileMode::directory(0o755))
            .expect("mkdir /pts_mnt");
        vfs.mount_syscall_with_context(
            Some("devpts"),
            "/pts_mnt",
            Some("devpts"),
            0,
            Some("ro,nosuid,noexec,nodev,newinstance,ptmxmode=0666"),
            true,
            Some(root_ctx()),
        )
        .expect("mount devpts with data security flags");
        let pts_resolved = vfs
            .lookup_using(
                "/pts_mnt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .expect("lookup /pts_mnt");
        assert!(pts_resolved.mount.is_readonly());
        assert!(pts_resolved.mount.is_nosuid());
        assert!(pts_resolved.mount.is_noexec());
        assert!(pts_resolved.mount.is_nodev());
        drop(pts_resolved);

        drop(mq_resolved);
        for target in [
            "/pts_mnt",
            "/ovl_m",
            "/cgroup_mnt",
            "/proc_mnt",
            "/mqueue",
            "/dev",
        ] {
            vfs.umount2_syscall_with_context(target, 0, true, Some(root_ctx()))
                .expect("umount container mount");
        }
    }

    #[test]
    fn test_cross_ns_mount_propagation_and_unpriv_userns_mounts() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = crate::manager::Vfs::new();
        let root_ramfs = crate::RamFs::try_new().expect("ramfs");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_ramfs)
            .expect("mount /");

        const MS_BIND: u64 = 4096;
        const MS_SLAVE: u64 = 1 << 19;
        const MS_SHARED: u64 = 1 << 20;

        for dir in [
            "/shared_base",
            "/shared_base/slot_a",
            "/shared_base/slot_b",
            "/userns_tmp",
            "/userns_bind_dst",
        ] {
            let _ = vfs
                .create_trusted(dir, FileMode::directory(0o755))
                .expect("mkdir");
        }

        let ctx_in = |ns: &Arc<MountNamespace>,
                      user_ns: Option<Arc<kernel_core::user_namespace::UserNamespace>>,
                      has_admin: bool| {
            let mut ctx = vfs.trusted_context(ns).expect("trusted ctx");
            ctx.set_user_namespace(user_ns);
            ctx.has_cap_sys_admin = has_admin;
            ctx.cap_effective = if has_admin {
                kernel_core::process::CAP_VALID_MASK
            } else {
                0
            };
            ctx.uid = Some(0);
            ctx.gid = Some(0);
            ctx.fsuid = Some(0);
            ctx.fsgid = Some(0);
            ctx.real_uid = Some(0);
            ctx.real_gid = Some(0);
            ctx
        };

        // 1. Mark / as MS_SHARED in root mount namespace before cloning child namespaces.
        vfs.mount_syscall_with_context(
            None,
            "/",
            None,
            MS_SHARED,
            None,
            true,
            Some(ctx_in(&ROOT_MNT_NAMESPACE, None, true)),
        )
        .expect("mark root MS_SHARED");

        // 2. Clone two child mount namespaces:
        //    - peer_ns keeps / as MS_SHARED (same peer group)
        //    - slave_ns switches / to MS_SLAVE (receives from root, never propagates back)
        let peer_ns =
            kernel_core::clone_mount_namespace(ROOT_MNT_NAMESPACE.clone()).expect("clone peer_ns");
        vfs.materialize_namespace(&peer_ns)
            .expect("materialize peer_ns");
        let slave_ns =
            kernel_core::clone_mount_namespace(ROOT_MNT_NAMESPACE.clone()).expect("clone slave_ns");
        vfs.materialize_namespace(&slave_ns)
            .expect("materialize slave_ns");

        vfs.mount_syscall_with_context(
            None,
            "/",
            None,
            MS_SLAVE,
            None,
            true,
            Some(ctx_in(&slave_ns, None, true)),
        )
        .expect("switch slave_ns / to MS_SLAVE");

        // 3. Mount a tmpfs on /shared_base/slot_a in ROOT_MNT_NAMESPACE -> must propagate to BOTH peer_ns and slave_ns!
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/shared_base/slot_a",
            Some("tmpfs"),
            0,
            Some("size=4m"),
            true,
            Some(ctx_in(&ROOT_MNT_NAMESPACE, None, true)),
        )
        .expect("mount tmpfs in root shared");

        let peer_a = vfs
            .lookup_using(
                "/shared_base/slot_a",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&peer_ns, None, true),
            )
            .expect("lookup slot_a in peer_ns");
        assert_eq!(peer_a.mount.fs.fs_type(), "tmpfs");
        let slave_a = vfs
            .lookup_using(
                "/shared_base/slot_a",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&slave_ns, None, true),
            )
            .expect("lookup slot_a in slave_ns");
        assert_eq!(slave_a.mount.fs.fs_type(), "tmpfs");
        drop((peer_a, slave_a));

        // 4. Mount a tmpfs on /shared_base/slot_b inside slave_ns -> must NOT propagate back to root or peer_ns!
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/shared_base/slot_b",
            Some("tmpfs"),
            0,
            Some("size=4m"),
            true,
            Some(ctx_in(&slave_ns, None, true)),
        )
        .expect("mount tmpfs in slave_ns");
        let root_b = vfs
            .lookup_using(
                "/shared_base/slot_b",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&ROOT_MNT_NAMESPACE, None, true),
            )
            .expect("lookup slot_b in root");
        assert_eq!(
            root_b.mount.fs.fs_type(),
            "ramfs",
            "slave mount must NOT propagate back to master"
        );
        drop(root_b);

        // 5. Unmount /shared_base/slot_a from ROOT_MNT_NAMESPACE -> must propagate umount to peer_ns and slave_ns!
        vfs.umount2_syscall_with_context(
            "/shared_base/slot_a",
            0,
            true,
            Some(ctx_in(&ROOT_MNT_NAMESPACE, None, true)),
        )
        .expect("umount slot_a from root");
        let peer_a_after = vfs
            .lookup_using(
                "/shared_base/slot_a",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&peer_ns, None, true),
            )
            .expect("lookup slot_a in peer_ns after umount");
        assert_eq!(peer_a_after.mount.fs.fs_type(), "ramfs");
        let slave_a_after = vfs
            .lookup_using(
                "/shared_base/slot_a",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&slave_ns, None, true),
            )
            .expect("lookup slot_a in slave_ns after umount");
        assert_eq!(slave_a_after.mount.fs.fs_type(), "ramfs");
        drop((peer_a_after, slave_a_after));

        // 6. Unprivileged UserNamespace mount policy:
        //    - Denied on ROOT_MNT_NAMESPACE
        //    - Denied on foreign non-root MountNamespace owned by ROOT_USER_NAMESPACE (P0: unshare(CLONE_NEWUSER) hijack)
        //    - Denied for host-only filesystems ("bpf", "ext2") even in owned child mount ns
        //    - Allowed for safe container mounts ("tmpfs", "MS_BIND") & umount2 in owned child mount ns with CAP_SYS_ADMIN
        //    - Inherited mounts across userns boundary are MNT_LOCKED (P1: cannot umount/MS_MOVE/non-rec MS_BIND to unmask)
        let root_user_ns = kernel_core::user_namespace::root_user_namespace();
        let child_user_ns =
            kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
                .expect("child user_ns");
        child_user_ns
            .set_uid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("set child user_ns uid_map");
        child_user_ns
            .set_gid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 0,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("set child user_ns gid_map");
        let userns_mnt_ns =
            kernel_core::clone_mount_namespace_with_owner(slave_ns.clone(), child_user_ns.clone())
                .expect("clone userns-owned mount ns");
        vfs.materialize_namespace(&userns_mnt_ns)
            .expect("materialize userns_mnt_ns");
        let userns_shared_ns =
            kernel_core::clone_mount_namespace_with_owner(peer_ns.clone(), child_user_ns.clone())
                .expect("clone userns-owned shared mount ns");
        vfs.materialize_namespace(&userns_shared_ns)
            .expect("materialize userns_shared_ns");

        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("tmpfs"),
                "/userns_tmp",
                Some("tmpfs"),
                0,
                None,
                true,
                Some(ctx_in(
                    &ROOT_MNT_NAMESPACE,
                    Some(child_user_ns.clone()),
                    true
                )),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must be denied on root mount namespace"
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("tmpfs"),
                "/userns_tmp",
                Some("tmpfs"),
                0,
                None,
                true,
                Some(ctx_in(&slave_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must be denied on non-root mount namespace owned by ROOT_USER_NAMESPACE"
        );
        assert_eq!(
            vfs.umount2_syscall_with_context(
                "/shared_base/slot_b",
                0,
                true,
                Some(ctx_in(&slave_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must be denied umount2 on foreign non-root mount namespace"
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("bpf"),
                "/userns_tmp",
                Some("bpf"),
                0,
                None,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must be denied host-only bpf mounts"
        );
        // P1 MNT_LOCKED: inherited /shared_base/slot_b cannot be unmounted, moved, or bypassed via non-recursive MS_BIND.
        const MS_MOVE_T: u64 = 8192;
        const MS_REC_T: u64 = 16384;
        const MNT_DETACH_T: u32 = 2;
        assert_eq!(
            vfs.umount2_syscall_with_context(
                "/shared_base/slot_b",
                0,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EINVAL),
            "non-root userns must NOT umount inherited MNT_LOCKED mount"
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("/shared_base/slot_b"),
                "/userns_bind_dst",
                None,
                MS_MOVE_T,
                None,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EINVAL),
            "non-root userns must NOT MS_MOVE inherited MNT_LOCKED mount"
        );
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("/shared_base"),
                "/userns_bind_dst",
                None,
                MS_BIND,
                None,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EINVAL),
            "non-root userns must NOT non-recursively MS_BIND a subdir containing a MNT_LOCKED child"
        );
        // P2 + P1: subdirectory MS_BIND | MS_REC clones /shared_base/slot_b AND keeps the clone MNT_LOCKED.
        vfs.mount_syscall_with_context(
            Some("/shared_base"),
            "/userns_bind_dst",
            None,
            MS_BIND | MS_REC_T,
            None,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("subdir MS_BIND | MS_REC clones nested mount in userns");
        let cloned_locked = vfs
            .lookup_using(
                "/userns_bind_dst/slot_b",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true),
            )
            .expect("lookup cloned subdir nested mount");
        assert_eq!(cloned_locked.mount.fs.fs_type(), "tmpfs");
        drop(cloned_locked);
        assert_eq!(
            vfs.umount2_syscall_with_context(
                "/userns_bind_dst/slot_b",
                0,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EINVAL),
            "cloned MNT_LOCKED descendant must remain locked against umount2"
        );
        vfs.umount2_syscall_with_context(
            "/userns_bind_dst",
            MNT_DETACH_T,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("MNT_DETACH on unlocked parent bind mount succeeds");

        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/userns_tmp",
            Some("tmpfs"),
            0,
            Some("size=2m"),
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("non-root userns with CAP_SYS_ADMIN can mount tmpfs in owned child mount ns");
        // Verify non-root userns mounts force MS_NODEV | MS_NOSUID.
        let userns_tmp_path = vfs
            .lookup_using(
                "/userns_tmp",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true),
            )
            .expect("lookup /userns_tmp");
        assert!(
            userns_tmp_path.mount.is_nodev(),
            "unpriv userns tmpfs must have MS_NODEV"
        );
        assert!(
            userns_tmp_path.mount.is_nosuid(),
            "unpriv userns tmpfs must have MS_NOSUID"
        );
        drop(userns_tmp_path);

        // Non-root userns MS_BIND | MS_REMOUNT may add MS_RDONLY, never strip MS_NODEV/MS_NOSUID/MS_RDONLY.
        const MS_RDONLY_T: u64 = 1;
        const MS_NOSUID_T: u64 = 2;
        const MS_NODEV_T: u64 = 4;
        const MS_REMOUNT_T: u64 = 32;
        vfs.mount_syscall_with_context(
            Some("/userns_tmp"),
            "/userns_bind_dst",
            None,
            MS_BIND,
            None,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("non-root userns with CAP_SYS_ADMIN can bind-mount in owned child mount ns");
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/userns_bind_dst",
                None,
                MS_BIND | MS_REMOUNT_T,
                None,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must NOT strip locked MS_NODEV/MS_NOSUID via MS_BIND|MS_REMOUNT"
        );
        vfs.mount_syscall_with_context(
            None,
            "/userns_bind_dst",
            None,
            MS_BIND | MS_REMOUNT_T | MS_RDONLY_T | MS_NODEV_T | MS_NOSUID_T,
            None,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("non-root userns may tighten MS_BIND|MS_REMOUNT by adding MS_RDONLY");
        assert_eq!(
            vfs.mount_syscall_with_context(
                None,
                "/userns_bind_dst",
                None,
                MS_BIND | MS_REMOUNT_T | MS_NODEV_T | MS_NOSUID_T,
                None,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must NOT strip MS_RDONLY once set"
        );

        // Non-root userns mounting under an inherited MS_SHARED peer must NOT propagate to ROOT_MNT_NAMESPACE.
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/shared_base/slot_a",
            Some("tmpfs"),
            0,
            Some("size=1m"),
            true,
            Some(ctx_in(&userns_shared_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("non-root userns mount under shared dir in owned userns_shared_ns");
        let root_a_iso = vfs
            .lookup_using(
                "/shared_base/slot_a",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &ctx_in(&ROOT_MNT_NAMESPACE, None, true),
            )
            .expect("lookup slot_a in root");
        assert_eq!(
            root_a_iso.mount.fs.fs_type(),
            "ramfs",
            "non-root userns mount must NEVER propagate into ROOT_MNT_NAMESPACE"
        );
        drop(root_a_iso);
        vfs.umount2_syscall_with_context(
            "/shared_base/slot_a",
            0,
            true,
            Some(ctx_in(&userns_shared_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("cleanup slot_a in userns_shared_ns");

        // MNT_FORCE is forbidden for non-root userns.
        assert_eq!(
            vfs.umount2_syscall_with_context(
                "/userns_bind_dst",
                1,
                true,
                Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
            ),
            Err(kernel_core::SyscallError::EPERM),
            "non-root userns must be denied MNT_FORCE"
        );
        vfs.umount2_syscall_with_context(
            "/userns_bind_dst",
            0,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true)),
        )
        .expect("non-root userns can umount bind mount");
        // Non-root userns overlayfs mounts must force `userxattr` + `redirect_dir=nofollow`
        // and reject `metacopy=on` and `redirect_dir=on|follow|off` (prevents `trusted.overlay.*` forgery).
        let make_unpriv_ctx = || ctx_in(&userns_mnt_ns, Some(child_user_ns.clone()), true);
        for d in [
            "/userns_tmp/ovl_l",
            "/userns_tmp/ovl_l/sub",
            "/userns_tmp/ovl_u",
            "/userns_tmp/ovl_w",
            "/userns_tmp/ovl_m",
        ] {
            let _ = vfs
                .create_using(d, FileMode::directory(0o755), make_unpriv_ctx())
                .expect("mkdir userns overlay dir");
        }
        for bad_opts in [
            "lowerdir=/userns_tmp/ovl_l,upperdir=/userns_tmp/ovl_u,workdir=/userns_tmp/ovl_w,metacopy=on",
            "lowerdir=/userns_tmp/ovl_l,upperdir=/userns_tmp/ovl_u,workdir=/userns_tmp/ovl_w,redirect_dir=on",
            "lowerdir=/userns_tmp/ovl_l,redirect_dir=follow",
            "lowerdir=/userns_tmp/ovl_l,redirect_dir=off",
        ] {
            assert_eq!(
                vfs.mount_syscall_with_context(
                    Some("overlay"),
                    "/userns_tmp/ovl_m",
                    Some("overlay"),
                    0,
                    Some(bad_opts),
                    true,
                    Some(make_unpriv_ctx()),
                ),
                Err(kernel_core::SyscallError::EINVAL),
                "non-root userns overlay must reject {bad_opts}"
            );
        }
        vfs.mount_syscall_with_context(
            Some("overlay"),
            "/userns_tmp/ovl_m",
            Some("overlay"),
            0,
            Some("lowerdir=/userns_tmp/ovl_l,upperdir=/userns_tmp/ovl_u,workdir=/userns_tmp/ovl_w"),
            true,
            Some(make_unpriv_ctx()),
        )
        .expect("non-root userns overlay omitting userxattr succeeds with forced userxattr");
        // Verify forced `userxattr`: recreating lower dir `sub` inside the overlay must write
        // `user.overlay.opaque` (NEVER `trusted.overlay.opaque`) on the upper directory.
        vfs.unlink_using("/userns_tmp/ovl_m/sub", Some(true), make_unpriv_ctx())
            .expect("rmdir /userns_tmp/ovl_m/sub");
        let _ = vfs
            .create_using(
                "/userns_tmp/ovl_m/sub",
                FileMode::directory(0o755),
                make_unpriv_ctx(),
            )
            .expect("mkdir opaque /userns_tmp/ovl_m/sub");
        let up_sub_res = vfs
            .lookup_using(
                "/userns_tmp/ovl_u/sub",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &make_unpriv_ctx(),
            )
            .expect("lookup /userns_tmp/ovl_u/sub");
        assert!(
            crate::xattr::store_getxattr(
                up_sub_res.mount.fs.fs_id(),
                up_sub_res.inode.ino(),
                "user.overlay.opaque",
                None
            )
            .is_ok(),
            "userns overlay must stamp user.overlay.opaque"
        );
        assert!(
            crate::xattr::store_getxattr(
                up_sub_res.mount.fs.fs_id(),
                up_sub_res.inode.ino(),
                "trusted.overlay.opaque",
                None
            )
            .is_err(),
            "userns overlay must NEVER stamp trusted.overlay.opaque"
        );
        drop(up_sub_res);
        vfs.umount2_syscall_with_context("/userns_tmp/ovl_m", 0, true, Some(make_unpriv_ctx()))
            .expect("umount userns overlay");

        vfs.umount2_syscall_with_context(
            "/userns_tmp",
            0,
            true,
            Some(ctx_in(&userns_mnt_ns, Some(child_user_ns), true)),
        )
        .expect("non-root userns can umount tmpfs");

        // Clean up remaining test mounts & tables.
        vfs.umount2_syscall_with_context(
            "/shared_base/slot_b",
            0,
            true,
            Some(ctx_in(&slave_ns, None, true)),
        )
        .expect("umount slot_b");
        vfs.remove_namespace_id(userns_mnt_ns.id());
        vfs.remove_namespace_id(userns_shared_ns.id());
        vfs.remove_namespace_id(peer_ns.id());
        vfs.remove_namespace_id(slave_ns.id());
    }

    #[test]
    fn protected_hardlinks_blocks_non_owner_root_file_and_allows_rw_regular() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/pub", FileMode::directory(0o777))
            .expect("mkdir /pub");
        // Root-owned 0644 file (non-writable by uid 1000).
        vfs.create_trusted("/pub/root_ro", FileMode::regular(0o644))
            .expect("create /pub/root_ro");
        // Root-owned 0666 regular non-SUID file (R+W by uid 1000).
        vfs.create_trusted("/pub/root_rw", FileMode::regular(0o666))
            .expect("create /pub/root_rw");
        // Root-owned SUID 04666 file (even though R+W, SUID must block hardlinks).
        vfs.create_trusted("/pub/root_suid", FileMode::regular(0o4666))
            .expect("create /pub/root_suid");

        // Fast-path check for non-root user (uid=1000): non-owner RO/SUID targets
        // defer to `link_at` (`Ok(None)`) so `CAP_FOWNER` can be evaluated uniformly.
        let seq = kernel_core::process::syscall_slow_event_seq();
        assert_eq!(
            vfs.fast_link_abs("/pub/root_ro", "/pub/link_ro", false, 1000, 1000, seq),
            Ok(None),
            "protected_hardlinks fast path must defer non-owner 0644 file to link_at"
        );
        assert_eq!(
            vfs.fast_link_abs("/pub/root_suid", "/pub/link_suid", false, 1000, 1000, seq),
            Ok(None),
            "protected_hardlinks fast path must defer non-owner SUID file to link_at"
        );
        assert_eq!(
            vfs.fast_link_abs("/pub/root_rw", "/pub/link_rw_fast", false, 1000, 1000, seq),
            Ok(Some(())),
            "protected_hardlinks fast path must allow non-SUID regular file with R+W"
        );

        // Slow-path check via `safe_hardlink_source` and `OperationContext`.
        let unpriv = context_at(&vfs, "/", "/", 1000);
        let ro_stat = lookup(&vfs, "/pub/root_ro", &unpriv)
            .expect("lookup root_ro")
            .inode
            .stat()
            .expect("stat root_ro");
        assert!(!Vfs::safe_hardlink_source(
            &ro_stat,
            unpriv.uid.unwrap(),
            unpriv.gid.unwrap(),
            &unpriv.groups
        ));
        let suid_stat = lookup(&vfs, "/pub/root_suid", &unpriv)
            .expect("lookup root_suid")
            .inode
            .stat()
            .expect("stat root_suid");
        assert!(!Vfs::safe_hardlink_source(
            &suid_stat,
            unpriv.uid.unwrap(),
            unpriv.gid.unwrap(),
            &unpriv.groups
        ));
        let rw_stat = lookup(&vfs, "/pub/root_rw", &unpriv)
            .expect("lookup root_rw")
            .inode
            .stat()
            .expect("stat root_rw");
        assert!(Vfs::safe_hardlink_source(
            &rw_stat,
            unpriv.uid.unwrap(),
            unpriv.gid.unwrap(),
            &unpriv.groups
        ));
    }

    #[test]
    fn protected_symlinks_blocks_untrusted_symlink_in_sticky_world_writable_dir() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/sticky_tmp", FileMode::directory(0o1777))
            .expect("mkdir /sticky_tmp");
        vfs.create_trusted("/secret", FileMode::regular(0o644))
            .expect("create /secret");

        // User 1000 creates a symlink inside root-owned sticky world-writable /sticky_tmp.
        let dir = vfs
            .lookup_using(
                "/sticky_tmp",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap(),
            )
            .expect("lookup /sticky_tmp");
        let topology = topology::write();
        let u1000_mut = topology.setup(1000, 1000);
        dir.mount
            .fs
            .symlink(&dir.inode, "trap", "/secret", &u1000_mut)
            .expect("create uid-1000 symlink");
        let root_mut = topology.setup(0, 0);
        dir.mount
            .fs
            .symlink(&dir.inode, "root_link", "/secret", &root_mut)
            .expect("create uid-0 symlink");
        drop(topology);

        let root_ctx = context_at(&vfs, "/", "/", 0);
        let u1000_ctx = context_at(&vfs, "/", "/", 1000);
        let u2000_ctx = context_at(&vfs, "/", "/", 2000);

        // Following uid-1000's symlink in root-owned 01777 dir must fail for root and uid-2000.
        assert_eq!(
            lookup(&vfs, "/sticky_tmp/trap", &root_ctx).err(),
            Some(FsError::PermDenied),
            "protected_symlinks must block root from following uid-1000 symlink in /sticky_tmp"
        );
        assert_eq!(
            lookup(&vfs, "/sticky_tmp/trap", &u2000_ctx).err(),
            Some(FsError::PermDenied),
            "protected_symlinks must block uid-2000 from following uid-1000 symlink in /sticky_tmp"
        );
        // Owner (uid-1000) can follow their own symlink.
        assert!(lookup(&vfs, "/sticky_tmp/trap", &u1000_ctx).is_ok());
        // Symlink owned by directory owner (uid-0) can be followed by anyone.
        assert!(lookup(&vfs, "/sticky_tmp/root_link", &u2000_ctx).is_ok());
    }

    #[test]
    fn chroot_and_pivot_require_explicit_capabilities_not_uid_zero() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        const CAP_SYS_CHROOT: u32 = 18;
        let vfs = pivot_fixture();

        // Root (uid=0) with CAP_SYS_CHROOT dropped lacks CAP_SYS_CHROOT.
        let mut root_no_chroot = context_at(&vfs, "/", "/", 0);
        root_no_chroot.cap_effective &= !(1u64 << CAP_SYS_CHROOT);
        assert!(!root_no_chroot.has_root_cap(CAP_SYS_CHROOT));

        // Non-root (uid=1000) granted CAP_SYS_CHROOT in root user_ns holds CAP_SYS_CHROOT.
        let mut user_with_chroot = context_at(&vfs, "/", "/", 1000);
        user_with_chroot.cap_effective |= 1u64 << CAP_SYS_CHROOT;
        assert!(user_with_chroot.has_root_cap(CAP_SYS_CHROOT));

        // The fd and pathname entry points now use this exact preparation
        // step. Publish to the handle read by the CLONE_NEWUSER gate.
        let mut ctx = context_at(&vfs, "/", "/old-work", 0);
        let jail = lookup(&vfs, "/jail", &ctx).unwrap();
        let root = lookup(&vfs, "/", &ctx).unwrap();
        let fs = kernel_core::fs_context::FsContextHandle::new(ctx.fs.clone(), 0o022);
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        {
            let mut locks = path::ViewLock::new_releasable(&table);
            let confined = Vfs::prepare_directory_change(&ctx, &jail, &mut locks, true).unwrap();
            assert!(path::handle_path(&confined.cwd, locks.view())
                .unwrap()
                .same(&jail));
            assert!(fs.replace_if_matches(&ctx.fs, confined).is_ok());
            assert!(fs.is_chrooted());
            ctx.fs = fs.state();
            let moved = Vfs::prepare_directory_change(&ctx, &jail, &mut locks, false).unwrap();
            assert!(moved.chrooted);
            let restored = Vfs::prepare_directory_change(&ctx, &root, &mut locks, true).unwrap();
            assert!(path::handle_path(&restored.cwd, locks.view())
                .unwrap()
                .same(&jail));
            assert!(fs.replace_if_matches(&ctx.fs, restored).is_ok());
            assert!(!fs.is_chrooted());
        }

        // An inherited directory fd from a parent mount namespace resolves with
        // the parent's pre-pivot epoch inside a pivoted child namespace. Stamping
        // the target handle to the child's current epoch prevents `handle_path`
        // from applying the child's past pivot transitions and diverging from
        // `chrooted`.
        {
            let pivot_vfs = pivot_fixture();
            let parent_fd = pivot_vfs
                .open_trusted("/", OpenFlags::new(OpenFlags::O_RDONLY), 0)
                .unwrap();
            let child_ns = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
            pivot_vfs.materialize_namespace(&child_ns).unwrap();
            pivot_vfs
                .pivot_authorized(
                    "/new",
                    "/new/old",
                    pivot_vfs.trusted_context(&child_ns).unwrap(),
                    |_, _, _| Ok(()),
                )
                .unwrap();
            let child_ctx = pivot_vfs.trusted_context(&child_ns).unwrap();
            let child_table = pivot_vfs.ensure_namespace_table(&child_ns).unwrap();
            let mut locks = path::ViewLock::new_releasable(&child_table);
            let parent_handle = parent_fd
                .as_any()
                .downcast_ref::<FileHandle>()
                .expect("parent root FileHandle");
            let inherited = parent_handle.resolved_path(locks.view()).unwrap();
            assert!(inherited.epoch < locks.view().epoch);
            let child_root = locks.view().root_path().unwrap();
            assert!(!inherited.same(&child_root));

            let prepared_chroot =
                Vfs::prepare_directory_change(&child_ctx, &inherited, &mut locks, true).unwrap();
            assert!(prepared_chroot.chrooted);
            let resolved_root = path::handle_path(&prepared_chroot.root, locks.view()).unwrap();
            assert!(resolved_root.same(&inherited));
            assert!(!resolved_root.same(&child_root));

            let prepared_chdir =
                Vfs::prepare_directory_change(&child_ctx, &inherited, &mut locks, false).unwrap();
            let resolved_cwd = path::handle_path(&prepared_chdir.cwd, locks.view()).unwrap();
            assert!(resolved_cwd.same(&inherited));
            assert!(!resolved_cwd.same(&child_root));
        }

        // Root (uid=0) with CAP_SYS_ADMIN dropped must be rejected by pivot_root / umount.
        let mut root_no_admin = context_at(&vfs, "/", "/", 0);
        root_no_admin.has_cap_sys_admin = false;
        root_no_admin.cap_effective &= !(1u64 << kernel_core::process::CAP_SYS_ADMIN);
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let view = table.view.read();
        assert_eq!(
            Vfs::pivot_pair(&root_no_admin, &view, "/new", "/new/put-back").err(),
            Some(FsError::NotPermitted),
            "pivot_root must reject uid=0 without CAP_SYS_ADMIN"
        );
    }

    #[test]
    fn open_by_handle_dac_strict_blocks_write_without_cap_dac_override() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        const CAP_DAC_OVERRIDE: u32 = 1;
        const CAP_DAC_READ_SEARCH: u32 = 2;
        let vfs = fixture();
        let root_file = vfs
            .create_trusted("/root_secret", FileMode::regular(0o400))
            .expect("create 0400 root file");
        let stat = root_file.stat().expect("stat");

        // Process with euid=0 and ONLY CAP_DAC_READ_SEARCH (CAP_DAC_OVERRIDE dropped):
        // strict DAC write check must deny write access to a 0400 file.
        let mut cap_read_search_only = context_at(&vfs, "/", "/", 0);
        cap_read_search_only.cap_effective = 1u64 << CAP_DAC_READ_SEARCH;
        assert!(cap_read_search_only.has_root_cap(CAP_DAC_READ_SEARCH));
        assert!(!cap_read_search_only.has_root_cap(CAP_DAC_OVERRIDE));
        assert!(
            !cap_read_search_only.permits_strict(&stat, false, true, false),
            "strict DAC check must not allow euid=0 to bypass write bit on 0400 file"
        );

        // Non-root uid=1000 holding CAP_DAC_READ_SEARCH must also fail write check on 0600 root file.
        let root_rw_file = vfs
            .create_trusted("/root_0600", FileMode::regular(0o600))
            .expect("create 0600 root file");
        let stat_0600 = root_rw_file.stat().expect("stat 0600");
        let mut unpriv_read_search = context_at(&vfs, "/", "/", 1000);
        unpriv_read_search.cap_effective = 1u64 << CAP_DAC_READ_SEARCH;
        assert!(!unpriv_read_search.has_root_cap(CAP_DAC_OVERRIDE));
        assert!(!unpriv_read_search.permits_strict(&stat_0600, false, true, false));

        // Verify `permits_strict` evaluates `fsuid`/`fsgid` rather than `euid`/`egid`.
        let mut euid0_fsuid1000 = context_at(&vfs, "/", "/", 0);
        euid0_fsuid1000.fsuid = Some(1000);
        euid0_fsuid1000.fsgid = Some(1000);
        assert!(
            !euid0_fsuid1000.permits_strict(&stat_0600, false, true, false),
            "permits_strict must deny write when fsuid=1000 even if euid=0"
        );
        let mut euid1000_fsuid0 = context_at(&vfs, "/", "/", 1000);
        euid1000_fsuid0.fsuid = Some(0);
        euid1000_fsuid0.fsgid = Some(0);
        assert!(
            euid1000_fsuid0.permits_strict(&stat_0600, false, true, false),
            "permits_strict must allow write when fsuid=0 owns 0600 file"
        );
    }

    #[test]
    fn rcu_walk_cached_lookup_negative_chmod_unlink_and_resolve_cached() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/rcu", FileMode::directory(0o755))
            .expect("mkdir /rcu");
        let sub_dir = vfs
            .create_trusted("/rcu/sub", FileMode::directory(0o755))
            .expect("mkdir /rcu/sub");
        vfs.create_trusted("/rcu/sub/data", FileMode::regular(0o644))
            .expect("create /rcu/sub/data");
        vfs.symlink_trusted("/rcu/sub/sym", "/rcu/sub/data")
            .expect("symlink");

        // Warm dcache/icache via initial REF-walk lookup.
        let st_warm = vfs
            .stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 0))
            .expect("warm stat");
        assert_eq!(st_warm.mode.file_type, FileType::Regular);

        // Second lookup must succeed on the lockless RCU-walk fast path.
        let before = crate::cache::cache_stats();
        let st_rcu = vfs
            .stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 0))
            .expect("rcu stat");
        assert_eq!(st_rcu.ino, st_warm.ino);
        let after = crate::cache::cache_stats();
        assert!(
            after.rcu_walk_hits > before.rcu_walk_hits,
            "expected lockless RCU-walk hit on warm multi-level path"
        );

        // openat2(..., RESOLVE_CACHED) must succeed on cached path (including O_PATH)
        // and return EAGAIN on O_TRUNC, cold paths, or symlinks without modifying data.
        let resolve_cached = ResolveFlags::from_bits(ResolveFlags::RESOLVE_CACHED);
        let rdonly = OpenFlags::new(OpenFlags::O_RDONLY);
        let data_node = vfs
            .lookup_using(
                "/rcu/sub/data",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &context_at(&vfs, "/", "/", 0),
            )
            .expect("lookup data")
            .inode;
        assert_eq!(data_node.write_at(0, b"keep-me").expect("write data"), 7);
        let (fd_cached, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/rcu/sub/data",
                rdonly,
                0,
                resolve_cached,
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .expect("RESOLVE_CACHED succeeds on warm cached file");
        drop(fd_cached);

        // O_PATH | O_DIRECTORY with RESOLVE_CACHED succeeds on a warm cached directory.
        let (fd_opath_dir, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/rcu/sub",
                OpenFlags::new(OpenFlags::O_PATH | OpenFlags::O_DIRECTORY),
                0,
                resolve_cached,
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .expect("O_PATH | O_DIRECTORY with RESOLVE_CACHED succeeds on warm dir");
        drop(fd_opath_dir);

        // O_WRONLY | O_TRUNC with RESOLVE_CACHED must fail with EAGAIN and preserve file data.
        let err_trunc = vfs
            .open_at_authorized_with_stat(
                None,
                "/rcu/sub/data",
                OpenFlags::new(OpenFlags::O_WRONLY | OpenFlags::O_TRUNC),
                0,
                resolve_cached,
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .err()
            .expect("RESOLVE_CACHED + O_TRUNC must return EAGAIN");
        assert_eq!(err_trunc, FsError::Again);
        assert_eq!(
            data_node.stat().expect("stat after rejected O_TRUNC").size,
            7,
            "RESOLVE_CACHED + O_TRUNC must not truncate file contents"
        );

        // Cold uncached path returns EAGAIN under RESOLVE_CACHED.
        let err_cold = vfs
            .open_at_authorized_with_stat(
                None,
                "/rcu/sub/never_looked_up",
                rdonly,
                0,
                resolve_cached,
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .err()
            .expect("cold RESOLVE_CACHED must fail");
        assert_eq!(err_cold, FsError::Again);

        // Following a symlink under RESOLVE_CACHED falls back -> EAGAIN.
        let err_sym = vfs
            .open_at_authorized_with_stat(
                None,
                "/rcu/sub/sym",
                rdonly,
                0,
                resolve_cached,
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .err()
            .expect("symlink RESOLVE_CACHED must fail");
        assert_eq!(err_sym, FsError::Again);

        // Warm negative dcache entry, then verify lockless RCU negative hit.
        assert_eq!(
            vfs.stat_using("/rcu/sub/no_such_file", true, context_at(&vfs, "/", "/", 0))
                .err(),
            Some(FsError::NotFound)
        );
        let neg_before = crate::cache::cache_stats().rcu_walk_neg_hits;
        assert_eq!(
            vfs.stat_using("/rcu/sub/no_such_file", true, context_at(&vfs, "/", "/", 0))
                .err(),
            Some(FsError::NotFound)
        );
        assert!(
            crate::cache::cache_stats().rcu_walk_neg_hits > neg_before,
            "expected lockless RCU negative dcache hit"
        );

        // Non-root uid 1000 can stat through 0o755 /rcu/sub, then chmod 0o600 must
        // immediately deny search even on cached RCU-walk entries!
        assert!(vfs
            .stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 1000))
            .is_ok());
        vfs.apply_chmod_on_inode(&context_at(&vfs, "/", "/", 0), None, &sub_dir, 0o600)
            .expect("chmod /rcu/sub 0o600");
        assert_eq!(
            vfs.stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 1000))
                .err(),
            Some(FsError::PermDenied),
            "chmod 0o600 on directory must immediately revoke RCU-walk search permission"
        );
        // Restore 0o755 and verify unlink immediately invalidates RCU-walk.
        vfs.apply_chmod_on_inode(&context_at(&vfs, "/", "/", 0), None, &sub_dir, 0o755)
            .expect("restore /rcu/sub 0o755");
        assert!(vfs
            .stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 0))
            .is_ok());
        vfs.unlink_using("/rcu/sub/data", Some(false), context_at(&vfs, "/", "/", 0))
            .expect("unlink /rcu/sub/data");
        assert_eq!(
            vfs.stat_using("/rcu/sub/data", true, context_at(&vfs, "/", "/", 0))
                .err(),
            Some(FsError::NotFound)
        );
    }

    #[test]
    fn batch10_unpriv_overlay_rejects_unowned_upper_and_inherits_restrictive_flags() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        const MS_NOSUID_T: u64 = 2;
        const MS_NODEV_T: u64 = 4;
        const MS_NOEXEC_T: u64 = 8;

        for d in [
            "/etc_sim",
            "/low_mnt",
            "/user_area",
            "/user_area/upper",
            "/user_area/work",
            "/user_area/mnt",
        ] {
            vfs.create_trusted(d, FileMode::directory(0o755))
                .expect("mkdir");
        }
        // Chown /user_area/* to uid 1000 so unpriv userns (0->1000) owns them.
        let root_ctx = context_at(&vfs, "/", "/", 0);
        for d in [
            "/user_area",
            "/user_area/upper",
            "/user_area/work",
            "/user_area/mnt",
        ] {
            let p = vfs
                .lookup_using(d, ResolveFlags::empty(), FinalLink::Follow, &root_ctx)
                .expect("lookup");
            vfs.apply_chown_on_inode(&root_ctx, None, &p.inode, 1000, 1000)
                .expect("chown 1000");
        }

        // Mount tmpfs with MS_NOEXEC | MS_NOSUID at /low_mnt and put a setuid file there.
        vfs.mount_syscall_with_context(
            Some("tmpfs"),
            "/low_mnt",
            Some("tmpfs"),
            MS_NOEXEC_T | MS_NOSUID_T,
            None,
            true,
            Some(context_at(&vfs, "/", "/", 0)),
        )
        .expect("mount /low_mnt");
        let lower_file = vfs
            .create_trusted("/low_mnt/suid_bin", FileMode::regular(0o4777))
            .expect("create lower setuid file");
        let _ = lower_file.write_at(0, b"payload").expect("write lower");

        let root_user_ns = kernel_core::user_namespace::root_user_namespace();
        let child_user_ns =
            kernel_core::user_namespace::UserNamespace::new_child(root_user_ns.clone())
                .expect("child user_ns");
        child_user_ns
            .set_uid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("uid_map");
        child_user_ns
            .set_gid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("gid_map");
        let userns_mnt_ns = kernel_core::clone_mount_namespace_with_owner(
            ROOT_MNT_NAMESPACE.clone(),
            child_user_ns.clone(),
        )
        .expect("clone mnt ns");
        vfs.materialize_namespace(&userns_mnt_ns)
            .expect("materialize");

        let make_unpriv_ctx = || {
            let mut ctx = vfs.trusted_context(&userns_mnt_ns).expect("ctx");
            ctx.set_user_namespace(Some(child_user_ns.clone()));
            ctx.has_cap_sys_admin = true;
            ctx.cap_effective = kernel_core::process::CAP_VALID_MASK;
            ctx.uid = Some(1000);
            ctx.gid = Some(1000);
            ctx.fsuid = Some(1000);
            ctx.fsgid = Some(1000);
            ctx.real_uid = Some(1000);
            ctx.real_gid = Some(1000);
            ctx
        };

        // P0-1a: Unprivileged overlay targeting root-owned 0755 /etc_sim MUST fail with EACCES.
        assert_eq!(
            vfs.mount_syscall_with_context(
                Some("overlay"),
                "/user_area/mnt",
                Some("overlay"),
                0,
                Some("lowerdir=/low_mnt,upperdir=/etc_sim,workdir=/user_area/work"),
                true,
                Some(make_unpriv_ctx()),
            ),
            Err(kernel_core::SyscallError::EACCES),
            "unprivileged overlay mount must reject root-owned upperdir"
        );

        // P0-1b: Valid unprivileged overlay inherits MS_NOEXEC | MS_NOSUID | MS_NODEV.
        vfs.mount_syscall_with_context(
            Some("overlay"),
            "/user_area/mnt",
            Some("overlay"),
            0,
            Some("lowerdir=/low_mnt,upperdir=/user_area/upper,workdir=/user_area/work"),
            true,
            Some(make_unpriv_ctx()),
        )
        .expect("valid unpriv overlay mount");

        let ovl_mnt = vfs
            .lookup_using(
                "/user_area/mnt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &make_unpriv_ctx(),
            )
            .expect("lookup overlay");
        assert!(ovl_mnt.mount.is_noexec(), "overlay must inherit MS_NOEXEC");
        assert!(ovl_mnt.mount.is_nosuid(), "overlay must inherit MS_NOSUID");
        assert!(
            ovl_mnt.mount.is_nodev(),
            "unpriv overlay must force MS_NODEV"
        );

        // Trigger copy-up on lower root-owned 0o4777 file via write-open:
        // upper copy must have setid stripped and uid == 1000.
        let (ovl_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/user_area/mnt/suid_bin",
                OpenFlags::new(OpenFlags::O_RDWR),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                make_unpriv_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .expect("open overlay suid_bin rw");
        drop(ovl_fd);
        let upper_copy = vfs
            .lookup_using(
                "/user_area/upper/suid_bin",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &make_unpriv_ctx(),
            )
            .expect("lookup copied-up upper file");
        let up_stat = upper_copy.inode.stat().expect("stat upper copy");
        assert_eq!(
            up_stat.mode.perm & 0o6000,
            0,
            "unpriv overlay copy-up must strip setuid/setgid"
        );
        assert_eq!(
            up_stat.uid, 1000,
            "unpriv overlay copy-up must use caller uid"
        );

        // P2-12: OverlayFS unlink must purge XATTR_STORE entries for the unlinked inode.
        let created = vfs
            .create_using(
                "/user_area/mnt/xattr_victim",
                FileMode::regular(0o644),
                make_unpriv_ctx(),
            )
            .expect("create xattr_victim");
        let ovl_fs_id = created.fs_id();
        let ovl_ino = created.ino();
        crate::xattr::store_setxattr(ovl_fs_id, ovl_ino, "user.leakcheck", b"val", 0)
            .expect("set xattr");
        assert!(crate::xattr::store_getxattr(ovl_fs_id, ovl_ino, "user.leakcheck", None).is_ok());
        drop(created);
        vfs.unlink_using(
            "/user_area/mnt/xattr_victim",
            Some(false),
            make_unpriv_ctx(),
        )
        .expect("unlink xattr_victim");
        assert!(
            crate::xattr::store_getxattr(ovl_fs_id, ovl_ino, "user.leakcheck", None).is_err(),
            "unlink on OverlayFs must purge XATTR_STORE entries"
        );
    }

    #[test]
    fn batch10_dropped_caps_and_setfsuid_cannot_bypass_dac_chmod_chown() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        let root_ctx = context_at(&vfs, "/", "/", 0);

        vfs.create_trusted("/secret_dir", FileMode::directory(0o700))
            .expect("mkdir");
        vfs.create_trusted("/secret_dir/file", FileMode::regular(0o600))
            .expect("create");
        vfs.create_trusted("/world_dir", FileMode::directory(0o777))
            .expect("mkdir world");
        let secret_dir = vfs
            .lookup_using(
                "/secret_dir",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .expect("lookup secret_dir")
            .inode;
        let secret_file = vfs
            .lookup_using(
                "/secret_dir/file",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .expect("lookup secret_file")
            .inode;
        vfs.apply_chown_on_inode(&root_ctx, None, &secret_dir, 1000, 1000)
            .expect("chown dir 1000");
        vfs.apply_chown_on_inode(&root_ctx, None, &secret_file, 1000, 1000)
            .expect("chown file 1000");

        // Warm dcache/icache with uid 1000 first, then test uid 0 with cap_effective = 0.
        assert!(vfs
            .stat_using("/secret_dir/file", true, context_at(&vfs, "/", "/", 1000))
            .is_ok());
        let make_root_nocaps = || {
            let mut ctx = context_at(&vfs, "/", "/", 0);
            ctx.cap_effective = 0;
            ctx
        };
        assert_eq!(
            vfs.stat_using("/secret_dir/file", true, make_root_nocaps())
                .err(),
            Some(FsError::PermDenied),
            "uid 0 with dropped DAC caps must not traverse 0700 dir owned by uid 1000"
        );
        let root_nocaps = make_root_nocaps();
        assert_eq!(
            vfs.apply_chmod_on_inode(&root_nocaps, None, &secret_file, 0o644)
                .err(),
            Some(FsError::NotPermitted),
            "uid 0 with dropped CAP_FOWNER must not chmod uid 1000 file"
        );
        assert_eq!(
            vfs.apply_chown_on_inode(&root_nocaps, None, &secret_file, 0, 0)
                .err(),
            Some(FsError::NotPermitted),
            "uid 0 with dropped CAP_CHOWN must not chown uid 1000 file"
        );

        // euid=0 with setfsuid(1000)/setfsgid(1000) must create files owned by 1000.
        let mut fsuid_ctx = context_at(&vfs, "/", "/world_dir", 0);
        fsuid_ctx.fsuid = Some(1000);
        fsuid_ctx.fsgid = Some(1000);
        let created = vfs
            .create_using("by_fsuid", FileMode::regular(0o644), fsuid_ctx)
            .expect("create with fsuid=1000");
        let st = created.stat().expect("stat");
        assert_eq!((st.uid, st.gid), (1000, 1000));

        // Round-2 P0: OPEN_PATH_CACHE populated by root (uid=0, full caps) must NOT
        // allow euid=0 with dropped DAC caps or setfsuid(1000) to bypass 0700 parent dir!
        vfs.create_trusted("/root_secret", FileMode::directory(0o700))
            .expect("mkdir root_secret");
        vfs.create_trusted("/root_secret/pub_file", FileMode::regular(0o644))
            .expect("create pub_file");
        let (warm_fd, _) = vfs
            .open_at_authorized_with_stat(
                None,
                "/root_secret/pub_file",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
                true,
                |_, _, _| Ok(()),
            )
            .expect("root warm OPEN_PATH_CACHE");
        drop(warm_fd);
        let mut root_setfsuid = context_at(&vfs, "/", "/", 0);
        root_setfsuid.fsuid = Some(1000);
        root_setfsuid.fsgid = Some(1000);
        root_setfsuid.cap_effective = 0;
        assert_eq!(
            vfs.open_at_authorized_with_stat(
                None,
                "/root_secret/pub_file",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_setfsuid,
                true,
                |_, _, _| Ok(()),
            )
            .err(),
            Some(FsError::PermDenied),
            "OPEN_PATH_CACHE must not let setfsuid(1000)/dropped-caps root open /root_secret/pub_file"
        );

        // Round-2 P1: Sticky directory (owned by uid 2000) must deny unlink of
        // uid 1000's file to uid==0 with dropped CAP_FOWNER.
        vfs.create_trusted("/sticky_tmp", FileMode::directory(0o1777))
            .expect("mkdir sticky_tmp");
        let sticky_dir = vfs
            .lookup_using(
                "/sticky_tmp",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx,
            )
            .expect("lookup sticky_tmp")
            .inode;
        vfs.apply_chown_on_inode(&root_ctx, None, &sticky_dir, 2000, 2000)
            .expect("chown sticky_tmp 2000");
        let victim = vfs
            .create_using(
                "/sticky_tmp/owned_by_1000",
                FileMode::regular(0o644),
                context_at(&vfs, "/", "/", 1000),
            )
            .expect("create victim");
        drop(victim);
        assert_eq!(
            vfs.unlink_using("/sticky_tmp/owned_by_1000", Some(false), make_root_nocaps())
                .err(),
            Some(FsError::PermDenied),
            "uid==0 without CAP_FOWNER must not bypass sticky bit on /sticky_tmp"
        );
    }

    #[test]
    fn confined_parent_walk_reuses_only_uninterrupted_ancestry() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        for dir in [
            "/j",
            "/j/a",
            "/j/a/b",
            "/j/a/b/c",
            "/j/a/b/c/d",
            "/j/a/b/c/d/e",
        ] {
            vfs.create_trusted(dir, FileMode::directory(0o755)).unwrap();
        }
        let mut ctx = context_at(&vfs, "/j", "/j/a/b/c/d/e", 0);
        ctx.fs.chrooted = true;
        let root = lookup(&vfs, "/", &ctx).unwrap();
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        for (input, released, visits) in [
            ("../../../../../..", false, 5 + 5 + 4),
            ("../../../../../..", true, 5 + 5 + 4 + 3 + 2 + 1),
            // Descent invalidates the proof and starts a fresh chain.
            ("../../d/e/../../../../..", false, 5 + 2 + 4 + 5 + 4),
        ] {
            let mut locks = path::ViewLock::new_releasable(&table);
            locks.with_released_if(released, || Ok(())).unwrap();
            let selected = path::resolve_locks(
                &ctx,
                &mut locks,
                input,
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )
            .unwrap()
            .found()
            .unwrap();
            assert!(selected.same(&root));
            let path::ViewLock::Releasable { parent_visits, .. } = &locks else {
                unreachable!()
            };
            assert_eq!(*parent_visits, visits);
        }
        assert_eq!(
            vfs.lookup_using(
                "..",
                ResolveFlags(ResolveFlags::RESOLVE_BENEATH),
                FinalLink::Follow,
                &ctx
            )
            .err(),
            Some(FsError::CrossDev),
        );
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn parent_walk_restarts_at_root_and_in_canonical_render_for_waiting_writer() {
        extern crate std;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        for dir in ["/a", "/a/b", "/a/b/c", "/a/b/c/d"] {
            vfs.create_trusted(dir, FileMode::directory(0o755)).unwrap();
        }
        let ctx = context_at(&vfs, "/", "/", 0);
        let table = vfs.ensure_namespace_table(&ROOT_MNT_NAMESPACE).unwrap();
        let mut locks = path::ViewLock::new_releasable(&table);
        let writer = std::thread::spawn(|| drop(crate::topology::write_inode_metadata()));
        let start = std::time::Instant::now();
        while !crate::topology::should_restart_walk() {
            assert!(start.elapsed() < std::time::Duration::from_secs(10));
            std::thread::yield_now();
        }
        let flags = ResolveFlags::empty();
        let link = FinalLink::Follow;
        let at_root = "../".repeat(64);
        let canonical = alloc::format!("{}a/b/c/d", "../".repeat(62));
        let first = path::resolve_locks(&ctx, &mut locks, &at_root, flags, link, false).err();
        let second = path::resolve_at_with_canonical_path_and_parent_locks(
            &ctx, &mut locks, None, &canonical, flags, link,
        )
        .err();
        drop(locks);
        writer.join().unwrap();
        assert_eq!(first, Some(FsError::Again));
        assert_eq!(second, Some(FsError::Again));
        assert!(lookup(&vfs, &canonical, &ctx).is_ok());
    }

    #[test]
    fn batch10_disconnected_bind_mount_cannot_escape_via_dotdot() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        const MS_BIND_T: u64 = 4096;
        let root_ctx = context_at(&vfs, "/", "/", 0);

        for d in ["/host", "/host/jail", "/host/jail/sub", "/mnt", "/mnt/jail"] {
            vfs.create_trusted(d, FileMode::directory(0o755))
                .expect("mkdir");
        }
        vfs.create_trusted("/host/secret", FileMode::regular(0o644))
            .expect("create secret");

        let _ = &root_ctx;
        // Bind-mount /host/jail -> /mnt/jail.
        vfs.mount_syscall_with_context(
            Some("/host/jail"),
            "/mnt/jail",
            None,
            MS_BIND_T,
            None,
            true,
            Some(context_at(&vfs, "/", "/", 0)),
        )
        .expect("bind mount /host/jail -> /mnt/jail");

        // Open a cwd/dirfd context inside /mnt/jail/sub, then move /host/jail/sub
        // outside /host/jail on the underlying filesystem.
        let jail_sub_ctx = context_at(&vfs, "/", "/mnt/jail/sub", 0);
        vfs.rename_trusted("/host/jail/sub", "/host/escaped_sub", false)
            .expect("move /host/jail/sub -> /host/escaped_sub");

        // Stepping via `..` from the disconnected dir inside the bind mount must
        // fail closed instead of escaping to `/host/secret`.
        let escape = vfs.lookup_using(
            "../secret",
            ResolveFlags::empty(),
            FinalLink::Follow,
            &jail_sub_ctx,
        );
        assert!(
            escape.is_err(),
            "disconnected directory inside bind mount must NOT escape via `..`"
        );
    }

    #[test]
    fn batch10_single_file_bind_mount_protected_and_fast_open_sets_writecount() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        const MS_BIND_T: u64 = 4096;
        let root_ctx = context_at(&vfs, "/", "/", 0);

        vfs.create_trusted("/mask_src", FileMode::regular(0o644))
            .expect("create src");
        vfs.create_trusted("/mask_dst", FileMode::regular(0o644))
            .expect("create dst");

        let _ = &root_ctx;
        vfs.mount_syscall_with_context(
            Some("/mask_src"),
            "/mask_dst",
            None,
            MS_BIND_T,
            None,
            true,
            Some(context_at(&vfs, "/", "/", 0)),
        )
        .expect("single-file bind mount");

        // P1-8: Unlinking or renaming a single-file bind mountpoint MUST return EBUSY.
        assert_eq!(
            vfs.unlink_using("/mask_dst", Some(false), context_at(&vfs, "/", "/", 0))
                .err(),
            Some(FsError::Busy),
            "unlink on single-file bind mount must return EBUSY"
        );
        assert_eq!(
            vfs.rename_using(
                "/mask_dst",
                "/mask_moved",
                false,
                context_at(&vfs, "/", "/", 0)
            )
            .err(),
            Some(FsError::Busy),
            "rename of single-file bind mount source must return EBUSY"
        );

        // P1-9: fast_open_create_abs with O_CREAT | O_RDWR must hold InodeWriteGuard
        // so concurrent try_deny_write_access (execve) returns ETXTBSY (FsError::Busy).
        lsm::init();
        let seq = kernel_core::process::syscall_slow_event_seq();
        let fd = vfs
            .fast_open_create_abs(
                "/fast_bin",
                OpenFlags::O_CREAT | OpenFlags::O_RDWR,
                0o755,
                0o022,
                0,
                0,
                seq,
            )
            .expect("fast_open_create_abs ok")
            .expect("fast path taken");
        let fh = fd
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert!(
            fh.inode().try_deny_write_access().is_err(),
            "writable FD from fast_open_create_abs must block try_deny_write_access (ETXTBSY)"
        );
        let inode_ref = Arc::clone(fh.inode());
        drop(fd);
        assert!(
            inode_ref.try_deny_write_access().is_ok(),
            "dropping fast_open_create_abs FD must release i_writecount"
        );
    }

    #[test]
    fn magiclink_fd_mutations_succeed_without_eagain() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        lsm::init();
        let vfs = fixture();
        vfs.create_trusted("/proc", FileMode::directory(0o555))
            .expect("mkdir /proc");
        vfs.create_trusted("/dev", FileMode::directory(0o755))
            .expect("mkdir /dev");
        vfs.create_trusted("/work", FileMode::directory(0o777))
            .expect("mkdir /work");
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/proc",
            crate::procfs::ProcFs::try_new().expect("procfs"),
        )
        .expect("mount /proc");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/dev", crate::devfs::DevFs::new())
            .expect("mount /dev");

        let name = kernel_core::process::ProcessNameSnapshot::from_parts("magiclink-test", "");
        let proc_arc = kernel_core::process::Process::try_new_pcb(0, 1, name, 120).unwrap();
        let root_ctx = context_at(&vfs, "/", "/", 0);
        let work_fd_obj = vfs
            .open_at_with_resolve_using(
                -100,
                "/work",
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx,
            )
            .expect("open /work dirfd");
        let dir_fd = proc_arc
            .lock()
            .allocate_fd_with_cloexec(work_fd_obj, false)
            .expect("allocate dirfd");
        let pid = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let slot = table.len();
            table.try_push(Some(Arc::clone(&proc_arc))).unwrap();
            {
                let mut pcb = proc_arc.lock();
                pcb.pid = slot;
                pcb.tgid = slot;
                pcb.state = kernel_core::process::ProcessState::Running;
                let root_dir = vfs
                    .lookup_using(
                        "/",
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        &context_at(&vfs, "/", "/", 0),
                    )
                    .unwrap()
                    .directory_handle()
                    .unwrap();
                let _ = pcb.fs.replace(kernel_core::fs_context::FsContextState {
                    root: Some(Arc::clone(&root_dir)),
                    cwd: Some(root_dir),
                    chrooted: false,
                    generation: 1,
                });
            }
            slot
        };
        kernel_core::process::set_current_pid(Some(pid));
        struct ProcCleanup(usize);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(None);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
            }
        }
        let _cleanup = ProcCleanup(pid);

        let proc_base = alloc::format!("/proc/self/fd/{}", dir_fd);
        let dev_base = alloc::format!("/dev/fd/{}", dir_fd);

        // create_using (mkdir) & create_at (mkdirat) through magiclinks
        vfs.create(
            &alloc::format!("{}/sub_proc", proc_base),
            FileMode::directory(0o755),
        )
        .expect("mkdir via /proc/self/fd/<N>");
        vfs.create_at(
            -100,
            &alloc::format!("{}/sub_dev", dev_base),
            FileMode::directory(0o755),
        )
        .expect("mkdirat via /dev/fd/<N>");

        // create_using (file) + rename + rename_at + link_at + unlink + unlink_at
        vfs.create(
            &alloc::format!("{}/a.tmp", proc_base),
            FileMode::regular(0o644),
        )
        .expect("create file via /proc/self/fd/<N>");
        vfs.rename(
            &alloc::format!("{}/a.tmp", proc_base),
            &alloc::format!("{}/a.txt", proc_base),
            false,
        )
        .expect("rename via /proc/self/fd/<N>");
        vfs.rename_at(
            -100,
            &alloc::format!("{}/a.txt", dev_base),
            -100,
            &alloc::format!("{}/b.txt", dev_base),
            false,
        )
        .expect("rename_at via /dev/fd/<N>");
        vfs.link_at(
            -100,
            &alloc::format!("{}/b.txt", proc_base),
            -100,
            &alloc::format!("{}/b.hard", proc_base),
            false,
            false,
        )
        .expect("link_at via /proc/self/fd/<N>");
        vfs.unlink(&alloc::format!("{}/b.hard", proc_base), Some(false))
            .expect("unlink via /proc/self/fd/<N>");
        vfs.unlink_at(-100, &alloc::format!("{}/b.txt", dev_base), Some(false))
            .expect("unlink_at via /dev/fd/<N>");

        // Verify final state under /work directly.
        let check_ctx = context_at(&vfs, "/", "/", 0);
        assert!(vfs
            .lookup_using(
                "/work/sub_proc",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &check_ctx
            )
            .is_ok());
        assert!(vfs
            .lookup_using(
                "/work/sub_dev",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &check_ctx
            )
            .is_ok());
        assert_eq!(
            vfs.lookup_using(
                "/work/b.txt",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &check_ctx
            )
            .err(),
            Some(FsError::NotFound)
        );
    }

    #[test]
    fn openat2_resolve_flags_rcu_and_ref_walk_linux_parity() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        lsm::init();

        let vfs = fixture();
        let sub_fs = crate::RamFs::try_new().expect("sub ramfs");
        vfs.create_trusted("/oa2", FileMode::directory(0o755))
            .expect("mkdir /oa2");
        vfs.create_trusted("/oa2/sub", FileMode::directory(0o755))
            .expect("mkdir /oa2/sub");
        vfs.create_trusted("/other", FileMode::directory(0o755))
            .expect("mkdir /other");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/other", sub_fs)
            .expect("mount /other");

        let create_file = |path: &str| {
            vfs.open_at_with_resolve_using(
                -100,
                path,
                OpenFlags(OpenFlags::O_RDWR | OpenFlags::O_CREAT),
                0o644,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
            )
            .expect("create file")
        };
        drop(create_file("/oa2/reg"));
        drop(create_file("/oa2/sub/inner"));
        drop(create_file("/other/xdev_file"));

        let name = kernel_core::process::ProcessNameSnapshot::from_parts("openat2-test", "");
        let proc_arc = kernel_core::process::Process::try_new_pcb(0, 1, name, 120).unwrap();
        let dir_fd_obj = vfs
            .open_at_with_resolve_using(
                -100,
                "/oa2",
                OpenFlags(OpenFlags::O_RDONLY | OpenFlags::O_DIRECTORY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                context_at(&vfs, "/", "/", 0),
            )
            .expect("open /oa2");
        let dir_fd_num = proc_arc
            .lock()
            .allocate_fd_with_cloexec(dir_fd_obj, false)
            .expect("allocate dirfd");
        let pid = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let slot = table.len();
            table.try_push(Some(Arc::clone(&proc_arc))).unwrap();
            {
                let mut pcb = proc_arc.lock();
                pcb.pid = slot;
                pcb.tgid = slot;
                pcb.state = kernel_core::process::ProcessState::Running;
                let root_dir = vfs
                    .lookup_using(
                        "/",
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        &context_at(&vfs, "/", "/", 0),
                    )
                    .unwrap()
                    .directory_handle()
                    .unwrap();
                let oa2_dir = vfs
                    .lookup_using(
                        "/oa2",
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        &context_at(&vfs, "/", "/", 0),
                    )
                    .unwrap()
                    .directory_handle()
                    .unwrap();
                let _ = pcb.fs.replace(kernel_core::fs_context::FsContextState {
                    root: Some(root_dir),
                    cwd: Some(oa2_dir),
                    chrooted: false,
                    generation: 1,
                });
            }
            slot
        };
        kernel_core::process::set_current_pid(Some(pid));
        struct ProcCleanup(usize);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(None);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
            }
        }
        let _cleanup = ProcCleanup(pid);

        vfs.symlink_trusted("/oa2/final_lnk", "/oa2/reg")
            .expect("symlink final_lnk");
        vfs.symlink_trusted("/oa2/dirlnk", "/oa2/sub")
            .expect("symlink dirlnk");
        vfs.symlink_trusted("/oa2/inroot_lnk", "/reg")
            .expect("symlink inroot_lnk");
        vfs.symlink_trusted("/oa2/xdev_lnk", "/other/xdev_file")
            .expect("symlink xdev_lnk");

        let open2 = |dfd: i32, path: &str, flags: u32, resolve: u64| {
            let ctx = OperationContext::current_using(None).expect("current ctx");
            vfs.open_at_with_resolve_using(
                dfd,
                path,
                OpenFlags(flags),
                0,
                ResolveFlags::from_bits(resolve),
                PreparedFileHandle::try_new,
                ctx,
            )
        };

        // 1. RESOLVE_NO_SYMLINKS (0x04): symlinks fail ELOOP, cross-mount without symlink succeeds.
        assert_eq!(
            open2(
                dir_fd_num,
                "final_lnk",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_NO_SYMLINKS
            )
            .err(),
            Some(FsError::SymlinkLoop)
        );
        assert_eq!(
            open2(
                dir_fd_num,
                "dirlnk/inner",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_NO_SYMLINKS
            )
            .err(),
            Some(FsError::SymlinkLoop)
        );
        assert!(open2(
            dir_fd_num,
            "reg",
            OpenFlags::O_RDONLY,
            ResolveFlags::RESOLVE_NO_SYMLINKS
        )
        .is_ok());
        assert!(open2(
            dir_fd_num,
            "/other/xdev_file",
            OpenFlags::O_RDONLY,
            ResolveFlags::RESOLVE_NO_SYMLINKS
        )
        .is_ok());

        // 2. Bug A regression: O_PATH | O_NOFOLLOW + RESOLVE_NO_SYMLINKS must succeed
        //    on BOTH cold (REF-walk) and warm (RCU-walk) trailing symlinks.
        let opath_nofollow = OpenFlags::O_PATH | OpenFlags::O_NOFOLLOW;
        let cold = open2(
            dir_fd_num,
            "final_lnk",
            opath_nofollow,
            ResolveFlags::RESOLVE_NO_SYMLINKS,
        )
        .expect("cold O_PATH|O_NOFOLLOW + RESOLVE_NO_SYMLINKS");
        assert_eq!(cold.stat().expect("stat cold").mode & 0o170000, 0o120000);
        let warm = open2(
            dir_fd_num,
            "final_lnk",
            opath_nofollow,
            ResolveFlags::RESOLVE_NO_SYMLINKS | ResolveFlags::RESOLVE_CACHED,
        )
        .expect("warm cached O_PATH|O_NOFOLLOW + RESOLVE_NO_SYMLINKS");
        assert_eq!(warm.stat().expect("stat warm").mode & 0o170000, 0o120000);

        // 3. Bug B regression: RESOLVE_CACHED | RESOLVE_NO_SYMLINKS on a warm
        //    intermediate or trailing-slash symlink must return ELOOP, not EAGAIN.
        let _warm_dirlnk = open2(dir_fd_num, "dirlnk", opath_nofollow, 0).expect("warm dirlnk");
        assert_eq!(
            open2(
                dir_fd_num,
                "dirlnk/inner",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_CACHED | ResolveFlags::RESOLVE_NO_SYMLINKS,
            )
            .err(),
            Some(FsError::SymlinkLoop)
        );
        assert_eq!(
            open2(
                dir_fd_num,
                "final_lnk/",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_CACHED | ResolveFlags::RESOLVE_NO_SYMLINKS,
            )
            .err(),
            Some(FsError::SymlinkLoop)
        );

        // 4. RESOLVE_NO_XDEV (0x01): crossing mount point fails EXDEV.
        assert_eq!(
            open2(
                dir_fd_num,
                "/other/xdev_file",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_NO_XDEV
            )
            .err(),
            Some(FsError::CrossDev)
        );
        assert_eq!(
            open2(
                dir_fd_num,
                "xdev_lnk",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_NO_XDEV
            )
            .err(),
            Some(FsError::CrossDev)
        );

        // 5. RESOLVE_BENEATH (0x08): escapes and absolute paths fail EXDEV (even with bad dirfd).
        assert_eq!(
            open2(
                dir_fd_num,
                "../oa2/reg",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_BENEATH
            )
            .err(),
            Some(FsError::CrossDev)
        );
        assert_eq!(
            open2(
                dir_fd_num,
                "/oa2/reg",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_BENEATH
            )
            .err(),
            Some(FsError::CrossDev)
        );
        assert_eq!(
            open2(
                999,
                "/oa2/reg",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_BENEATH
            )
            .err(),
            Some(FsError::CrossDev)
        );
        assert_eq!(
            open2(
                dir_fd_num,
                "final_lnk",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_BENEATH
            )
            .err(),
            Some(FsError::CrossDev)
        );

        // 6. RESOLVE_IN_ROOT (0x10): `..` clamps to dirfd root, `/` anchors to dirfd root.
        assert!(open2(
            dir_fd_num,
            "../reg",
            OpenFlags::O_RDONLY,
            ResolveFlags::RESOLVE_IN_ROOT
        )
        .is_ok());
        assert!(open2(
            dir_fd_num,
            "/reg",
            OpenFlags::O_RDONLY,
            ResolveFlags::RESOLVE_IN_ROOT
        )
        .is_ok());
        assert!(open2(
            dir_fd_num,
            "inroot_lnk",
            OpenFlags::O_RDONLY,
            ResolveFlags::RESOLVE_IN_ROOT
        )
        .is_ok());
        assert_eq!(
            open2(
                dir_fd_num,
                "../oa2/reg",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_IN_ROOT
            )
            .err(),
            Some(FsError::NotFound)
        );

        // 7. Conflicting RESOLVE_BENEATH | RESOLVE_IN_ROOT and invalid access mode 3 fail EINVAL
        //    ahead of path/dirfd resolution.
        assert_eq!(
            open2(
                dir_fd_num,
                "reg",
                OpenFlags::O_RDONLY,
                ResolveFlags::RESOLVE_BENEATH | ResolveFlags::RESOLVE_IN_ROOT
            )
            .err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            open2(999, "/oa2/reg", 3, ResolveFlags::RESOLVE_BENEATH).err(),
            Some(FsError::Invalid)
        );
    }

    #[test]
    fn o_tmpfile_validation_creation_linkat_and_excl_semantics() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        lsm::init();

        let vfs = fixture();
        let tmp_fs =
            crate::RamFs::try_new_tmpfs_with_options(0o1777, 0, 0, Some(64 * 1024), Some(8))
                .expect("tmpfs");
        vfs.create_trusted("/tmp", FileMode::directory(0o1777))
            .expect("mkdir /tmp");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/tmp", tmp_fs)
            .expect("mount /tmp");
        vfs.create_trusted("/proc", FileMode::directory(0o555))
            .expect("mkdir /proc");
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/proc",
            crate::procfs::ProcFs::try_new().expect("procfs"),
        )
        .expect("mount /proc");
        vfs.create_trusted("/dev", FileMode::directory(0o755))
            .expect("mkdir /dev");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/dev", crate::devfs::DevFs::new())
            .expect("mount /dev");
        vfs.create_trusted("/tmp/existing_file", FileMode::regular(0o644))
            .expect("create /tmp/existing_file");
        vfs.symlink_trusted("/tmp/dir_sym", "/tmp")
            .expect("symlink /tmp/dir_sym");

        let name = kernel_core::process::ProcessNameSnapshot::from_parts("tmpfile-test", "");
        let proc_arc = kernel_core::process::Process::try_new_pcb(0, 1, name, 120).unwrap();
        let pid = {
            let mut table = kernel_core::process::PROCESS_TABLE.lock();
            if table.is_empty() {
                table.try_push(None).unwrap();
            }
            let slot = table.len();
            table.try_push(Some(Arc::clone(&proc_arc))).unwrap();
            {
                let mut pcb = proc_arc.lock();
                pcb.pid = slot;
                pcb.tgid = slot;
                pcb.state = kernel_core::process::ProcessState::Running;
                let root_dir = vfs
                    .lookup_using(
                        "/",
                        ResolveFlags::empty(),
                        FinalLink::Follow,
                        &context_at(&vfs, "/", "/", 0),
                    )
                    .unwrap()
                    .directory_handle()
                    .unwrap();
                let _ = pcb.fs.replace(kernel_core::fs_context::FsContextState {
                    root: Some(Arc::clone(&root_dir)),
                    cwd: Some(root_dir),
                    chrooted: false,
                    generation: 1,
                });
            }
            slot
        };
        kernel_core::process::set_current_pid(Some(pid));
        struct ProcCleanup(usize);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                kernel_core::process::set_current_pid(None);
                let mut table = kernel_core::process::PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
            }
        }
        let _cleanup = ProcCleanup(pid);

        let open_tmp = |path: &str, flags: u32, mode: u16, resolve: u64| {
            let ctx = OperationContext::current_using(None).expect("current ctx");
            vfs.open_at_with_resolve_using(
                -100,
                path,
                OpenFlags(flags),
                mode,
                ResolveFlags::from_bits(resolve),
                PreparedFileHandle::try_new,
                ctx,
            )
        };

        // 1. Flag validation: O_TMPFILE|O_RDONLY, missing O_DIRECTORY, O_CREAT, mode 3 -> EINVAL.
        assert_eq!(
            open_tmp("/tmp", OpenFlags::O_TMPFILE | OpenFlags::O_RDONLY, 0o644, 0).err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            open_tmp("/tmp", OpenFlags::__O_TMPFILE | OpenFlags::O_RDWR, 0o644, 0).err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            open_tmp(
                "/tmp",
                OpenFlags::O_TMPFILE | OpenFlags::O_RDWR | OpenFlags::O_CREAT,
                0o644,
                0
            )
            .err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            open_tmp("/tmp", OpenFlags::O_TMPFILE | 3, 0o644, 0).err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            open_tmp(
                "/tmp",
                OpenFlags::O_TMPFILE | OpenFlags::O_RDWR,
                0o644,
                ResolveFlags::RESOLVE_CACHED
            )
            .err(),
            Some(FsError::Again)
        );

        // 2. Target & filesystem errors: regular file -> ENOTDIR, symlink+O_NOFOLLOW -> ELOOP,
        //    unsupported fs (/proc, /dev) -> EOPNOTSUPP, unwritable tmpfs dir -> EACCES,
        //    O_PATH | O_TMPFILE via open/openat ignores __O_TMPFILE -> O_PATH | O_DIRECTORY.
        assert_eq!(
            open_tmp(
                "/tmp/existing_file",
                OpenFlags::O_TMPFILE | OpenFlags::O_RDWR,
                0o644,
                0
            )
            .err(),
            Some(FsError::NotDir)
        );
        assert_eq!(
            open_tmp(
                "/tmp/dir_sym",
                OpenFlags::O_TMPFILE | OpenFlags::O_RDWR | OpenFlags::O_NOFOLLOW,
                0o644,
                0
            )
            .err(),
            Some(FsError::SymlinkLoop)
        );
        assert_eq!(
            open_tmp("/proc", OpenFlags::O_TMPFILE | OpenFlags::O_RDWR, 0o644, 0).err(),
            Some(FsError::OpNotSupp)
        );
        assert_eq!(
            open_tmp("/dev", OpenFlags::O_TMPFILE | OpenFlags::O_RDWR, 0o644, 0).err(),
            Some(FsError::OpNotSupp)
        );
        vfs.create_trusted("/tmp/ro_dir", FileMode::directory(0o555))
            .expect("mkdir /tmp/ro_dir");
        let ro_ctx = context_at(&vfs, "/", "/", 1000);
        assert_eq!(
            vfs.open_at_with_resolve_using(
                -100,
                "/tmp/ro_dir",
                OpenFlags(OpenFlags::O_TMPFILE | OpenFlags::O_RDWR),
                0o644,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                ro_ctx,
            )
            .err(),
            Some(FsError::PermDenied)
        );
        let opath_tmp = open_tmp("/tmp", OpenFlags::O_PATH | OpenFlags::O_TMPFILE, 0, 0)
            .expect("O_PATH | O_TMPFILE opens dir");
        let opath_fl = opath_tmp.status_flags().expect("F_GETFL opath");
        assert_eq!(opath_fl & OpenFlags::__O_TMPFILE, 0);
        assert_eq!(
            opath_fl & (OpenFlags::O_PATH | OpenFlags::O_DIRECTORY),
            OpenFlags::O_PATH | OpenFlags::O_DIRECTORY
        );

        // 3. Create unnamed tmpfile (including mode 0000 + O_TRUNC) -> regular file, nlink == 0,
        //    F_GETFL reports O_TMPFILE | O_RDWR without O_TRUNC/O_EXCL, readable/writable.
        let tmp_fd_obj = open_tmp(
            "/tmp",
            OpenFlags::O_TMPFILE | OpenFlags::O_RDWR | OpenFlags::O_TRUNC,
            0o000,
            0,
        )
        .expect("create O_TMPFILE mode 0000");
        let st = tmp_fd_obj.stat().expect("fstat tmpfile");
        assert_eq!(st.mode & 0o170000, 0o100000); // S_IFREG
        assert_eq!(st.nlink, 0);
        let fl = tmp_fd_obj.status_flags().expect("F_GETFL");
        assert_eq!(fl & OpenFlags::O_TMPFILE, OpenFlags::O_TMPFILE);
        assert_eq!(fl & OpenFlags::O_ACCMODE, OpenFlags::O_RDWR);
        assert_eq!(fl & (OpenFlags::O_TRUNC | OpenFlags::O_EXCL), 0);

        let fh = tmp_fd_obj
            .as_any()
            .downcast_ref::<FileHandle>()
            .expect("FileHandle");
        assert_eq!(fh.inode().write_at(0, b"secret-data").expect("write"), 11);

        // 4. Materialize via linkat(fd, "", AT_FDCWD, "/tmp/linked", AT_EMPTY_PATH):
        //    EEXIST must keep tmpfile linkable; successful link bumps nlink 0 -> 1.
        let fd_num = proc_arc
            .lock()
            .allocate_fd_with_cloexec(tmp_fd_obj, false)
            .expect("allocate tmp fd");
        assert_eq!(
            vfs.link_at(fd_num, "", -100, "/tmp/existing_file", false, true)
                .err(),
            Some(FsError::Exists)
        );
        vfs.link_at(fd_num, "", -100, "/tmp/linked", false, true)
            .expect("linkat AT_EMPTY_PATH");
        let linked = vfs
            .lookup_using(
                "/tmp/linked",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &context_at(&vfs, "/", "/", 0),
            )
            .expect("lookup /tmp/linked");
        let linked_st = linked.inode.stat().expect("stat linked");
        assert_eq!(linked_st.nlink, 1);
        let mut buf = [0u8; 11];
        assert_eq!(linked.inode.read_at(0, &mut buf).expect("read"), 11);
        assert_eq!(&buf, b"secret-data");

        // Unlinking back to nlink == 0 must NOT allow resurrection via linkat.
        vfs.unlink_at(-100, "/tmp/linked", Some(false))
            .expect("unlink /tmp/linked");
        assert_eq!(
            vfs.link_at(fd_num, "", -100, "/tmp/resurrected", false, true)
                .err(),
            Some(FsError::NotFound)
        );

        // 5. O_TMPFILE | O_EXCL cannot be linked via either AT_EMPTY_PATH or /proc/self/fd/N.
        let excl_obj = open_tmp(
            "/tmp",
            OpenFlags::O_TMPFILE | OpenFlags::O_RDWR | OpenFlags::O_EXCL,
            0o600,
            0,
        )
        .expect("create O_TMPFILE|O_EXCL");
        let excl_fl = excl_obj.status_flags().expect("F_GETFL excl");
        assert_eq!(excl_fl & OpenFlags::O_EXCL, 0);
        let excl_fd = proc_arc
            .lock()
            .allocate_fd_with_cloexec(excl_obj, false)
            .expect("allocate excl fd");
        assert_eq!(
            vfs.link_at(excl_fd, "", -100, "/tmp/excl_link1", false, true)
                .err(),
            Some(FsError::NotFound)
        );
        let proc_fd_path = alloc::format!("/proc/self/fd/{}", excl_fd);
        assert_eq!(
            vfs.link_at(-100, &proc_fd_path, -100, "/tmp/excl_link2", true, false)
                .err(),
            Some(FsError::NotFound)
        );
    }

    #[test]
    fn unmapped_child_user_namespace_permits_world_paths_and_skips_unmapped_groups() {
        use kernel_core::process::{Process, ProcessNameSnapshot};
        use kernel_core::user_namespace::{UidGidMapping, UserNamespace};
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let vfs = fixture();
        vfs.create_trusted("/dev", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/dev/null", FileMode::regular(0o666))
            .unwrap();
        vfs.create_trusted("/tmp", FileMode::directory(0o1777))
            .unwrap();
        vfs.create_trusted("/bin", FileMode::directory(0o755))
            .unwrap();
        vfs.create_trusted("/bin/true", FileMode::regular(0o755))
            .unwrap();
        vfs.create_trusted("/root_only", FileMode::regular(0o600))
            .unwrap();
        let mut grp_owner = context_at(&vfs, "/", "/tmp", 2000);
        grp_owner.gid = Some(3000);
        grp_owner.fsgid = Some(3000);
        vfs.create_using("grp_read", FileMode::regular(0o640), grp_owner)
            .unwrap();

        let ns = UserNamespace::new_child_with_owner(
            kernel_core::ROOT_USER_NAMESPACE.clone(),
            Some((1000, 1000)),
        )
        .unwrap();
        let pid = 0x2099;
        let process = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("unshare-vfs", ""),
            120,
        )
        .unwrap();
        {
            let mut proc = process.lock();
            proc.fs
                .replace(vfs.trusted_context(&ROOT_MNT_NAMESPACE).unwrap().fs);
            proc.user_ns = ns.clone();
            let creds = proc.shared_credentials();
            creds.hosted_mutate_credentials(|c| {
                c.uid = 1000;
                c.euid = 1000;
                c.suid = 1000;
                c.fsuid = 1000;
                c.gid = 1000;
                c.egid = 1000;
                c.sgid = 1000;
                c.fsgid = 1000;
                c.supplementary_groups.try_push(42).unwrap();
                c.supplementary_groups.try_push(99).unwrap();
            });
        }

        // Before uid_map/gid_map: world-accessible paths succeed, private files denied.
        for path in ["/", "/dev/null", "/tmp", "/bin/true"] {
            let ctx = OperationContext::from_process(pid, process.clone(), None).unwrap();
            assert!(
                vfs.stat_using(path, true, ctx).is_ok(),
                "unmapped child userns must stat {path}"
            );
        }
        let ctx_rw = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert!(vfs
            .access_authorized("/dev/null", 6, ctx_rw, |_, _, _| Ok(()))
            .is_ok());
        let ctx_priv = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(
            vfs.access_authorized("/root_only", 4, ctx_priv, |_, _, _| Ok(()))
                .err(),
            Some(FsError::PermDenied)
        );

        // Partial gid_map: mapped supplementary group 42 -> 3000 works while unmapped
        // supplementary group 99 is silently skipped rather than causing EACCES.
        ns.set_gid_map_from_parent(
            // lint-fallible: INFALLIBLE-OK(hosted unit test)
            alloc::vec![UidGidMapping {
                ns_id: 42,
                host_id: 3000,
                count: 1,
            }],
            &kernel_core::ROOT_USER_NAMESPACE,
            0,
            true,
            true,
        )
        .unwrap();
        let ctx_grp = OperationContext::from_process(pid, process.clone(), None).unwrap();
        assert_eq!(ctx_grp.groups.as_slice(), &[3000]);
        assert!(vfs
            .access_authorized("/tmp/grp_read", 4, ctx_grp, |_, _, _| Ok(()))
            .is_ok());
    }

    #[test]
    fn rename_at_exchange_swaps_files_dirs_and_rejects_cycles() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .expect("mount root");

        let root_ctx = || context_at(&vfs, "/", "/", 0);

        // Create /a ("A"), /b ("B"), /d1/f1 ("D1"), /d2/sub
        let f_a = vfs
            .create_using("/a", FileMode::regular(0o644), root_ctx())
            .expect("create /a");
        f_a.write_at(0, b"A").unwrap();
        let f_b = vfs
            .create_using("/b", FileMode::regular(0o644), root_ctx())
            .expect("create /b");
        f_b.write_at(0, b"B").unwrap();
        vfs.create_using("/d1", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /d1");
        let f_d1 = vfs
            .create_using("/d1/f1", FileMode::regular(0o644), root_ctx())
            .expect("create /d1/f1");
        f_d1.write_at(0, b"D1").unwrap();
        vfs.create_using("/d2", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /d2");
        vfs.create_using("/d2/sub", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /d2/sub");

        // 1) Same-directory file <-> file exchange (verifies live ExecFileHandle
        // tracking on BOTH entries swaps cleanly without marking /b "(deleted)").
        let root_path = vfs
            .lookup_using("/", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        let a_path = vfs
            .lookup_using("/a", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        let b_path = vfs
            .lookup_using("/b", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap();
        let exec_a = crate::path::ExecFileHandle::try_new(
            a_path,
            Some((
                root_path.clone(),
                crate::path::ExecEntryName::try_new("a").unwrap(),
            )),
        )
        .unwrap();
        let exec_b = crate::path::ExecFileHandle::try_new(
            b_path,
            Some((root_path, crate::path::ExecEntryName::try_new("b").unwrap())),
        )
        .unwrap();
        vfs.register_exec_handle(&exec_a).unwrap();
        vfs.register_exec_handle(&exec_b).unwrap();
        vfs.rename_at_exchange_using(-100, "/a", -100, "/b", root_ctx())
            .expect("exchange /a <-> /b");
        assert_eq!(
            vfs.render_exec_handle_path_using(&exec_a, "/a", &root_ctx())
                .unwrap(),
            "/b"
        );
        assert_eq!(
            vfs.render_exec_handle_path_using(&exec_b, "/b", &root_ctx())
                .unwrap(),
            "/a"
        );
        let mut buf = [0u8; 4];
        let a_now = vfs
            .lookup_using("/a", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap()
            .inode;
        let b_now = vfs
            .lookup_using("/b", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap()
            .inode;
        assert_eq!(a_now.read_at(0, &mut buf).unwrap(), 1);
        assert_eq!(&buf[..1], b"B");
        assert_eq!(b_now.read_at(0, &mut buf).unwrap(), 1);
        assert_eq!(&buf[..1], b"A");

        // 2) Cross-directory file <-> directory exchange updates parent nlink and `..`.
        let d1_nlink_before = vfs.stat_using("/d1", true, root_ctx()).unwrap().nlink;
        let d2_nlink_before = vfs.stat_using("/d2", true, root_ctx()).unwrap().nlink;
        vfs.rename_at_exchange_using(-100, "/d1/f1", -100, "/d2/sub", root_ctx())
            .expect("exchange /d1/f1 <-> /d2/sub");
        assert!(vfs
            .stat_using("/d1/f1", true, root_ctx())
            .unwrap()
            .mode
            .is_dir());
        assert!(vfs
            .stat_using("/d2/sub", true, root_ctx())
            .unwrap()
            .mode
            .is_file());
        assert_eq!(
            vfs.stat_using("/d1", true, root_ctx()).unwrap().nlink,
            d1_nlink_before + 1
        );
        assert_eq!(
            vfs.stat_using("/d2", true, root_ctx()).unwrap().nlink,
            d2_nlink_before - 1
        );
        // `..` inside the relocated directory /d1/f1 now resolves to /d1.
        let parent_of_moved = vfs
            .lookup_using(
                "/d1/f1/..",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .unwrap()
            .inode;
        let d1_ino = vfs.stat_using("/d1", true, root_ctx()).unwrap().ino;
        assert_eq!(parent_of_moved.ino(), d1_ino);

        // 3) Reject missing entry (ENOENT) and ancestor <-> descendant cycles (EINVAL).
        assert_eq!(
            vfs.rename_at_exchange_using(-100, "/a", -100, "/missing", root_ctx()),
            Err(FsError::NotFound)
        );
        assert_eq!(
            vfs.rename_at_exchange_using(-100, "/d1", -100, "/d1/f1", root_ctx()),
            Err(FsError::Invalid)
        );
        assert_eq!(
            vfs.rename_at_exchange_using(-100, "/d1/f1", -100, "/d1", root_ctx()),
            Err(FsError::Invalid)
        );
    }

    #[test]
    fn rename_at_whiteout_semantics_capabilities_and_edge_cases() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let vfs = Vfs::new();
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
            .expect("mount root");

        let root_ctx = || context_at(&vfs, "/", "/", 0);
        let make_file = |path: &str, data: &[u8]| {
            let inode = vfs
                .create_using(path, FileMode::regular(0o644), root_ctx())
                .expect("create file");
            assert_eq!(inode.write_at(0, data).expect("write file"), data.len());
            inode
        };

        let a_inode = make_file("/a", b"ALPHA");
        let target_inode = make_file("/target", b"OLD");
        vfs.create_using("/d1", FileMode::directory(0o2755), root_ctx())
            .expect("mkdir /d1");
        vfs.create_using("/d2", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /d2");
        let d1_inode = vfs
            .lookup_using("/d1", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap()
            .inode;
        {
            let ctx = root_ctx();
            let topo = topology::write_targeted();
            let mutation = topo.context(&ctx);
            d1_inode
                .setattr(
                    &crate::types::SetAttr {
                        mode: Some(0o2755),
                        gid: Some(42),
                        ..Default::default()
                    },
                    &mutation,
                )
                .expect("setgid /d1");
        }
        let dir_src = vfs
            .create_using("/d1/sub", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /d1/sub");
        make_file("/d1/sub/inside", b"IN");

        // 1) Same-parent RENAME_WHITEOUT move leaves a 0:0 char device at /a and moves data to /b.
        vfs.rename_at_replace_using(-100, "/a", -100, "/b", false, true, root_ctx())
            .expect("same-parent rename_whiteout /a -> /b");
        let wh_a = vfs
            .stat_using("/a", false, root_ctx())
            .expect("stat whiteout /a");
        assert!(wh_a.mode.is_char_device());
        assert_eq!(wh_a.mode.perm, 0);
        assert_eq!(wh_a.rdev, 0);
        assert_eq!(wh_a.nlink, 1);
        assert_ne!(wh_a.ino, a_inode.ino());
        let b_stat = vfs.stat_using("/b", false, root_ctx()).expect("stat /b");
        assert_eq!(b_stat.ino, a_inode.ino());
        let mut buf = [0u8; 8];
        let b_inode = vfs
            .lookup_using("/b", ResolveFlags::empty(), FinalLink::Follow, &root_ctx())
            .unwrap()
            .inode;
        assert_eq!(b_inode.read_at(0, &mut buf).unwrap(), 5);
        assert_eq!(&buf[..5], b"ALPHA");

        // 2) RENAME_WHITEOUT | RENAME_NOREPLACE fails with EEXIST and creates NO whiteout.
        assert_eq!(
            vfs.rename_at_replace_using(-100, "/b", -100, "/target", true, true, root_ctx()),
            Err(FsError::Exists)
        );
        assert_eq!(
            vfs.stat_using("/b", false, root_ctx()).unwrap().ino,
            a_inode.ino()
        );
        assert_eq!(
            vfs.stat_using("/target", false, root_ctx()).unwrap().ino,
            target_inode.ino()
        );
        assert_eq!(
            vfs.rename_at_replace_using(-100, "/b", -100, "/b", true, true, root_ctx()),
            Err(FsError::Exists)
        );

        // 3) Same-inode no-op without NOREPLACE (both self-rename and hard-link rename)
        //    returns Ok and creates NO whiteout.
        vfs.rename_at_replace_using(-100, "/b", -100, "/b", false, true, root_ctx())
            .expect("same-inode whiteout no-op");
        let b_after_noop = vfs.stat_using("/b", false, root_ctx()).unwrap();
        assert_eq!(b_after_noop.ino, a_inode.ino());
        assert!(b_after_noop.mode.is_file());
        {
            let ctx = root_ctx();
            let root_dir = vfs
                .lookup_using("/", ResolveFlags::empty(), FinalLink::Follow, &ctx)
                .unwrap();
            let topo = topology::write_targeted();
            let mutation = topo.context(&ctx);
            root_dir
                .mount
                .fs
                .link(&root_dir.inode, "b_link", &b_inode, &mutation)
                .expect("hardlink /b_link");
        }
        vfs.rename_at_replace_using(-100, "/b", -100, "/b_link", false, true, root_ctx())
            .expect("hardlink same-inode whiteout no-op");
        assert_eq!(
            vfs.stat_using("/b", false, root_ctx()).unwrap().ino,
            a_inode.ino()
        );
        assert!(vfs
            .stat_using("/b", false, root_ctx())
            .unwrap()
            .mode
            .is_file());
        assert_eq!(
            vfs.stat_using("/b_link", false, root_ctx()).unwrap().ino,
            a_inode.ino()
        );

        // 4) Replace existing destination with RENAME_WHITEOUT evicts victim and creates whiteout.
        vfs.rename_at_replace_using(-100, "/b", -100, "/target", false, true, root_ctx())
            .expect("replace /target with /b via whiteout");
        let wh_b = vfs.stat_using("/b", false, root_ctx()).unwrap();
        assert!(wh_b.mode.is_char_device());
        assert_eq!(wh_b.rdev, 0);
        assert_eq!(wh_b.mode.perm, 0);
        assert_eq!(
            vfs.stat_using("/target", false, root_ctx()).unwrap().ino,
            a_inode.ino()
        );

        // 5) Cross-directory directory move with RENAME_WHITEOUT updates parent nlink, `..`,
        //    and inherits setgid directory GID (42) on the whiteout while keeping perm == 0.
        let d1_nlink_before = vfs.stat_using("/d1", false, root_ctx()).unwrap().nlink;
        let d2_nlink_before = vfs.stat_using("/d2", false, root_ctx()).unwrap().nlink;
        vfs.rename_at_replace_using(
            -100,
            "/d1/sub",
            -100,
            "/d2/sub_moved",
            false,
            true,
            root_ctx(),
        )
        .expect("cross-parent dir whiteout");
        let wh_sub = vfs.stat_using("/d1/sub", false, root_ctx()).unwrap();
        assert!(wh_sub.mode.is_char_device());
        assert_eq!(wh_sub.rdev, 0);
        assert_eq!(wh_sub.mode.perm, 0);
        assert_eq!(wh_sub.gid, 42);
        assert_eq!(
            vfs.stat_using("/d1", false, root_ctx()).unwrap().nlink,
            d1_nlink_before - 1
        );
        assert_eq!(
            vfs.stat_using("/d2", false, root_ctx()).unwrap().nlink,
            d2_nlink_before + 1
        );
        assert_eq!(
            vfs.stat_using("/d2/sub_moved", false, root_ctx())
                .unwrap()
                .ino,
            dir_src.ino()
        );
        let moved_parent = vfs
            .lookup_using(
                "/d2/sub_moved/..",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &root_ctx(),
            )
            .unwrap()
            .inode;
        assert_eq!(
            moved_parent.ino(),
            vfs.stat_using("/d2", false, root_ctx()).unwrap().ino
        );

        // 6) Dropping CAP_MKNOD rejects RENAME_WHITEOUT with EPERM without mutating entries.
        let mut no_mknod_ctx = root_ctx();
        no_mknod_ctx.cap_effective &= !(1u64 << kernel_core::process::CAP_MKNOD);
        assert_eq!(
            vfs.rename_at_replace_using(
                -100,
                "/target",
                -100,
                "/denied",
                false,
                true,
                no_mknod_ctx,
            ),
            Err(FsError::NotPermitted)
        );
        assert_eq!(
            vfs.stat_using("/target", false, root_ctx()).unwrap().ino,
            a_inode.ino()
        );
        assert_eq!(
            vfs.stat_using("/denied", false, root_ctx()).err(),
            Some(FsError::NotFound)
        );

        // 7) Invalid ancestor -> descendant directory cycle fails cleanly without leaving whiteout.
        assert_eq!(
            vfs.rename_at_replace_using(
                -100,
                "/d2/sub_moved",
                -100,
                "/d2/sub_moved/cycle",
                false,
                true,
                root_ctx(),
            ),
            Err(FsError::Invalid)
        );
        assert!(vfs
            .stat_using("/d2/sub_moved", false, root_ctx())
            .unwrap()
            .mode
            .is_dir());

        // 8) ProcFs rejects RENAME_WHITEOUT with EPERM.
        vfs.create_using("/proc", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /proc");
        vfs.mount_in_namespace(
            &ROOT_MNT_NAMESPACE,
            "/proc",
            crate::procfs::ProcFs::try_new().unwrap(),
        )
        .expect("mount /proc");
        assert_eq!(
            vfs.rename_at_replace_using(
                -100,
                "/proc/uptime",
                -100,
                "/proc/uptime2",
                false,
                true,
                root_ctx(),
            ),
            Err(FsError::NotPermitted)
        );
    }

    #[test]
    fn idmapped_mount_stat_dac_create_chmod_chown_and_unmapped_fail_closed() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = fixture();
        let root_user_ns = kernel_core::user_namespace::root_user_namespace();
        let make_ctx = |uid: u32, gid: u32, user_ns: Arc<kernel_core::UserNamespace>, caps: u64| {
            let mut ctx = context_at(&vfs, "/", "/", uid);
            ctx.gid = Some(gid);
            ctx.fsgid = Some(gid);
            ctx.real_gid = Some(gid);
            ctx.set_user_namespace(Some(user_ns));
            ctx.cap_effective = caps;
            ctx.has_cap_sys_admin = (caps & (1u64 << kernel_core::process::CAP_SYS_ADMIN)) != 0;
            ctx
        };
        let root_ctx = || make_ctx(0, 0, root_user_ns.clone(), u64::MAX);

        // User namespace mapping container 0..1000 -> host 100_000..101_000.
        let container_ns =
            kernel_core::UserNamespace::new_child(root_user_ns.clone()).expect("container ns");
        container_ns
            .set_uid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 100_000,
                    count: 1000,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("uid_map");
        container_ns
            .set_gid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 100_000,
                    count: 1000,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("gid_map");
        let idmap = kernel_core::user_namespace::MountIdmap::try_from_user_ns(container_ns.clone())
            .expect("MountIdmap");

        // Backing RamFs mounted normally at /src and idmapped at /mapped.
        let backing_fs = RamFs::try_new().expect("backing ramfs");
        vfs.create_using("/src", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /src");
        vfs.create_using("/mapped", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /mapped");
        vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/src", backing_fs.clone())
            .expect("mount /src");

        // Attach /mapped with the same backing RamFs + idmap.
        {
            let ctx = root_ctx();
            let table = vfs
                .ensure_namespace_table(&ROOT_MNT_NAMESPACE)
                .expect("table");
            let retirement = vfs.retirement().expect("retirement");
            let _topo = topology::write();
            let mut view = table.write_view();
            let covered = path::resolve(
                &ctx,
                &view,
                "/mapped",
                ResolveFlags::empty(),
                FinalLink::Follow,
                false,
            )
            .unwrap()
            .found()
            .unwrap();
            let _ = vfs
                .insert_mount_with_root_fs_state_and_idmap(
                    &table,
                    &mut view,
                    Some(&covered),
                    backing_fs.clone(),
                    None,
                    0,
                    crate::path::MOUNT_PROP_PRIVATE,
                    None,
                    None,
                    Some(idmap.clone()),
                    &retirement,
                )
                .expect("mount idmapped /mapped");
        }

        // 1) File owned by fs_uid=0, fs_gid=0 (mode 0600) on /src appears as 100_000:100_000 on /mapped.
        vfs.create_using("/src/root_file", FileMode::regular(0o600), root_ctx())
            .expect("create /src/root_file");
        let src_st = vfs.stat_using("/src/root_file", true, root_ctx()).unwrap();
        assert_eq!((src_st.uid, src_st.gid), (0, 0));
        let mapped_st = vfs
            .stat_using("/mapped/root_file", true, root_ctx())
            .unwrap();
        assert_eq!((mapped_st.uid, mapped_st.gid), (100_000, 100_000));

        // 2) DAC: host uid 100_000 (container root) can open /mapped/root_file (0600) R/W;
        //    host uid 100_001 without caps cannot.
        assert!(vfs
            .open_at_authorized_with_stat(
                None,
                "/mapped/root_file",
                OpenFlags::new(OpenFlags::O_RDWR),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                make_ctx(100_000, 100_000, container_ns.clone(), 0),
                true,
                |_, _, _| Ok(()),
            )
            .is_ok());
        assert_eq!(
            vfs.open_at_authorized_with_stat(
                None,
                "/mapped/root_file",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                make_ctx(100_001, 100_001, container_ns.clone(), 0),
                true,
                |_, _, _| Ok(()),
            )
            .err(),
            Some(FsError::PermDenied)
        );

        // 3) Create on /mapped by host uid 100_005 writes on-disk fs_uid=5, fs_gid=5!
        let _ = vfs.create_using("/src/pub", FileMode::directory(0o777), root_ctx());
        let c5_ctx = make_ctx(100_005, 100_005, container_ns.clone(), 0);
        vfs.create_using("/mapped/pub/created", FileMode::regular(0o644), c5_ctx)
            .expect("create on idmapped mount");
        let created_src = vfs
            .stat_using("/src/pub/created", true, root_ctx())
            .unwrap();
        assert_eq!((created_src.uid, created_src.gid), (5, 5));
        let created_mapped = vfs
            .stat_using("/mapped/pub/created", true, root_ctx())
            .unwrap();
        assert_eq!((created_mapped.uid, created_mapped.gid), (100_005, 100_005));

        // 4) Unmapped creator (host uid 0, NOT in 100_000..101_000) fails closed with EOVERFLOW!
        assert_eq!(
            vfs.create_using(
                "/mapped/pub/unmapped_create",
                FileMode::regular(0o644),
                root_ctx()
            )
            .err(),
            Some(FsError::Overflow)
        );

        // 5) On-disk file owned by fs_uid=5000 (outside 0..1000) reports u32::MAX sentinel on /mapped,
        //    and NEVER matches caller fsuid=65534 or root CAP_DAC_OVERRIDE!
        let u5000_ctx = make_ctx(5000, 5000, root_user_ns.clone(), 0);
        vfs.create_using(
            "/src/pub/unmapped_owner",
            FileMode::regular(0o600),
            u5000_ctx,
        )
        .expect("create fs_uid=5000");
        let unmapped_st = vfs
            .stat_using("/mapped/pub/unmapped_owner", true, root_ctx())
            .unwrap();
        assert_eq!((unmapped_st.uid, unmapped_st.gid), (u32::MAX, u32::MAX));
        assert_eq!(
            vfs.open_at_authorized_with_stat(
                None,
                "/mapped/pub/unmapped_owner",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                make_ctx(65534, 65534, root_user_ns.clone(), 0),
                true,
                |_, _, _| Ok(()),
            )
            .err(),
            Some(FsError::PermDenied)
        );
        // Even host root with CAP_DAC_OVERRIDE lacks capable_wrt_inode_uidgid on unmapped inode!
        assert_eq!(
            vfs.open_at_authorized_with_stat(
                None,
                "/mapped/pub/unmapped_owner",
                OpenFlags::new(OpenFlags::O_RDONLY),
                0,
                ResolveFlags::empty(),
                PreparedFileHandle::try_new,
                root_ctx(),
                true,
                |_, _, _| Ok(()),
            )
            .err(),
            Some(FsError::PermDenied)
        );

        // 6) Container root with CAP_CHOWN/CAP_FOWNER can chown & chmod mapped files on /mapped,
        //    translating container UID/GID -> host -> on-disk fs_uid/fs_gid!
        let croot_caps = make_ctx(
            100_000,
            100_000,
            container_ns.clone(),
            (1u64 << 0) | (1u64 << 3), // CAP_CHOWN | CAP_FOWNER
        );
        let mapped_file = vfs
            .lookup_using(
                "/mapped/pub/created",
                ResolveFlags::empty(),
                FinalLink::Follow,
                &croot_caps,
            )
            .unwrap();
        vfs.apply_chmod_on_inode(
            &croot_caps,
            Some(&mapped_file.mount),
            &mapped_file.inode,
            0o640,
        )
        .expect("container root chmod on idmapped mount");
        vfs.apply_chown_on_inode(
            &croot_caps,
            Some(&mapped_file.mount),
            &mapped_file.inode,
            42,
            43,
        )
        .expect("container root chown on idmapped mount");
        let after_src = vfs
            .stat_using("/src/pub/created", true, root_ctx())
            .unwrap();
        assert_eq!((after_src.uid, after_src.gid), (42, 43));
        assert_eq!(after_src.mode.perm, 0o640);
        let after_mapped = vfs
            .stat_using("/mapped/pub/created", true, root_ctx())
            .unwrap();
        assert_eq!((after_mapped.uid, after_mapped.gid), (100_042, 100_043));

        // 7) MS_BIND preserves the mount's idmap on the bound target.
        vfs.create_using("/bound", FileMode::directory(0o755), root_ctx())
            .expect("mkdir /bound");
        vfs.mount_syscall_with_context(
            Some("/mapped"),
            "/bound",
            None,
            4096, // MS_BIND
            None,
            true,
            Some(root_ctx()),
        )
        .expect("MS_BIND idmapped mount");
        let bound_st = vfs
            .stat_using("/bound/pub/created", true, root_ctx())
            .unwrap();
        assert_eq!((bound_st.uid, bound_st.gid), (100_042, 100_043));
    }

    #[test]
    fn mount_setattr_idmap_validation_and_security_rejections() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let vfs = fixture();
        let root_user_ns = kernel_core::user_namespace::root_user_namespace();
        let make_ctx = |uid: u32, gid: u32, user_ns: Arc<kernel_core::UserNamespace>, caps: u64| {
            let mut ctx = context_at(&vfs, "/", "/", uid);
            ctx.gid = Some(gid);
            ctx.fsgid = Some(gid);
            ctx.real_gid = Some(gid);
            ctx.set_user_namespace(Some(user_ns));
            ctx.cap_effective = caps;
            ctx.has_cap_sys_admin = (caps & (1u64 << kernel_core::process::CAP_SYS_ADMIN)) != 0;
            ctx
        };
        let root_ctx = || make_ctx(0, 0, root_user_ns.clone(), u64::MAX);

        let child_ns =
            kernel_core::UserNamespace::new_child(root_user_ns.clone()).expect("child ns");
        child_ns
            .set_uid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 200_000,
                    count: 100,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("uid_map");
        child_ns
            .set_gid_map_from_parent(
                alloc::vec![kernel_core::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 200_000,
                    count: 100,
                }],
                &root_user_ns,
                0,
                true,
                true,
            )
            .expect("gid_map");
        let idmap = kernel_core::user_namespace::MountIdmap::try_from_user_ns(child_ns)
            .expect("MountIdmap");

        const MOUNT_ATTR_RDONLY: u64 = 0x0000_0001;
        const MOUNT_ATTR_IDMAP: u64 = 0x0010_0000;
        const MOUNT_ATTR__ATIME: u64 = 0x0000_0070;

        // 1) MOUNT_ATTR_IDMAP on an already-attached mount is rejected with EINVAL.
        assert_eq!(
            vfs.mount_setattr_at_with_context(
                &root_ctx(),
                -100,
                Some("/"),
                0,
                MOUNT_ATTR_IDMAP,
                0,
                0,
                Some(idmap.clone()),
                false,
            ),
            Err(FsError::Invalid)
        );

        // 2) Detached MountTreeState on tmpfs accepts MOUNT_ATTR_IDMAP once,
        //    rejects a second MOUNT_ATTR_IDMAP (already idmapped), rejects clearing
        //    MOUNT_ATTR_IDMAP, and rejects MOUNT_ATTR_IDMAP after attached=true.
        let mt_tmpfs = kernel_core::syscall::MountTreeFile::try_new("tmpfs", "tmpfs", "", 0, false)
            .expect("MountTreeFile tmpfs");
        assert_eq!(
            vfs.apply_mount_tree_attr_state_with_context(
                &root_ctx(),
                &mt_tmpfs.state,
                MOUNT_ATTR_IDMAP | MOUNT_ATTR_RDONLY,
                MOUNT_ATTR__ATIME,
                1u64 << 18, // MS_PRIVATE
                Some(idmap.clone()),
                false,
            ),
            Ok(())
        );
        assert!(mt_tmpfs.state.lock().idmap.is_some());
        // Second idmap attempt -> EINVAL.
        assert_eq!(
            vfs.apply_mount_tree_attr_state_with_context(
                &root_ctx(),
                &mt_tmpfs.state,
                MOUNT_ATTR_IDMAP,
                0,
                0,
                Some(idmap.clone()),
                false,
            ),
            Err(FsError::Invalid)
        );
        // Clearing MOUNT_ATTR_IDMAP -> EINVAL.
        assert_eq!(
            vfs.apply_mount_tree_attr_state_with_context(
                &root_ctx(),
                &mt_tmpfs.state,
                0,
                MOUNT_ATTR_IDMAP,
                0,
                None,
                false,
            ),
            Err(FsError::Invalid)
        );
        // After attached=true -> EINVAL.
        mt_tmpfs.state.lock().attached = true;
        assert_eq!(
            vfs.apply_mount_tree_attr_state_with_context(
                &root_ctx(),
                &mt_tmpfs.state,
                MOUNT_ATTR_RDONLY,
                0,
                0,
                None,
                false,
            ),
            Err(FsError::Invalid)
        );

        // 3) Pseudo-filesystems (proc, sysfs, cgroup2, devfs) reject MOUNT_ATTR_IDMAP.
        for pseudo in ["proc", "sysfs", "cgroup2", "devfs", "bpf", "tracefs"] {
            let mt_pseudo =
                kernel_core::syscall::MountTreeFile::try_new(pseudo, pseudo, "", 0, false)
                    .expect("MountTreeFile pseudo");
            assert_eq!(
                vfs.apply_mount_tree_attr_state_with_context(
                    &root_ctx(),
                    &mt_pseudo.state,
                    MOUNT_ATTR_IDMAP,
                    0,
                    0,
                    Some(idmap.clone()),
                    false,
                ),
                Err(FsError::Invalid),
                "pseudo-fs {pseudo} must reject MOUNT_ATTR_IDMAP"
            );
        }

        // 4) Non-root caller without CAP_SYS_ADMIN is rejected with EPERM.
        let unpriv_ctx = make_ctx(1000, 1000, root_user_ns, 0);
        let mt_unpriv =
            kernel_core::syscall::MountTreeFile::try_new("tmpfs", "tmpfs", "", 0, false)
                .expect("MountTreeFile unpriv");
        assert_eq!(
            vfs.apply_mount_tree_attr_state_with_context(
                &unpriv_ctx,
                &mt_unpriv.state,
                MOUNT_ATTR_IDMAP,
                0,
                0,
                Some(idmap),
                false,
            ),
            Err(FsError::NotPermitted)
        );
    }
}
