//! Read-only ISO 9660 (ECMA-119) filesystem with Rock Ridge (IEEE P1282 / SUSP)
//! and Joliet (UCS-2 / UTF-16BE) extensions.
//!
//! Designed for optical media (`/dev/sr0` ATAPI CD-ROM with 2048-byte logical
//! sectors) as well as 512-byte hybrid USB / loop ISO images:
//! - Primary Volume Descriptor (PVD) at logical block 16 (`CD001`)
//! - Optional Joliet Supplementary Volume Descriptor (SVD) fallback
//! - Rock Ridge SUSP `NM` (long POSIX names), `PX` (mode/uid/gid/nlink),
//!   `SL` (symbolic links), and bounded `CE` continuation areas
//! - Strictly read-only, fail-closed bounds checking, fallible heap allocations,
//!   and exclusive [`BlockMountLease`] integration.

use alloc::sync::{Arc, Weak};
use block::{BlockDevice, BlockError};
use core::any::Any;
use kernel_core::FileDescriptor;
use mm::{AdmittedString, AdmittedVec, HeapAdmissionError, HeapCharge, HeapClass};
use spin::Mutex;

use crate::ext2::BlockMountLease;
use crate::topology::MutationContext;
use crate::traits::{DirectoryParent, FileSystem, Inode};
use crate::types::{
    alloc_arc_vfs, try_dirent_name, DirEntry, FileMode, FileType, FsError, FsStat, OpenFlags, Stat,
    TimeSpec,
};
use crate::PreparedFileHandle;

/// Linux `ISOFS_SUPER_MAGIC`.
pub const ISO9660_MAGIC: u32 = 0x9660;

const ISO_BLOCK_SIZE: usize = 2048;
const PVD_START_SECTOR: u64 = 16;
const MAX_VOLUME_DESCRIPTORS: usize = 64;
const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;
const MAX_SUSP_CONTINUATIONS: usize = 8;
const MAX_SUSP_AREA_BYTES: usize = 4096;
/// Cumulative SUSP `CE` continuation byte budget across a single directory
/// scan (`#466 vfs-otherfs-18`), preventing crafted directories from amplifying
/// one lookup into hundreds of thousands of continuation reads.
const MAX_DIR_SCAN_CE_BYTES: usize = 256 * 1024;
/// Number of cached 2 KiB logical ISO blocks per mount (64 KiB max, allocated
/// lazily and fallibly on demand).
const ISO_SECTOR_CACHE_SLOTS: usize = 32;
const MAX_NAME_LEN: usize = 255;
const MAX_SYMLINK_LEN: usize = 4096;
const ROOT_INO: u64 = 1;

// ISO 9660 Directory Record flags
const ISO_FLAG_DIRECTORY: u8 = 0x02;
const ISO_FLAG_ASSOCIATED: u8 = 0x04;
const ISO_FLAG_MULTI_EXTENT: u8 = 0x80;

// POSIX mode bits from Rock Ridge PX
const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;
const S_IFREG: u32 = 0o100000;
const S_IFLNK: u32 = 0o120000;
const S_IFCHR: u32 = 0o020000;
const S_IFBLK: u32 = 0o060000;
const S_IFIFO: u32 = 0o010000;
const S_IFSOCK: u32 = 0o140000;

#[inline]
fn read_le_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn alloc_zero_vec(len: usize) -> Result<AdmittedVec<u8>, FsError> {
    AdmittedVec::try_zeroed(HeapClass::Vfs, len).map_err(|_| FsError::NoMem)
}

fn admitted_str(value: &str) -> Result<AdmittedString, FsError> {
    AdmittedString::try_from_str(HeapClass::Vfs, value).map_err(|_| FsError::NoMem)
}

fn map_block_err(err: BlockError) -> FsError {
    match err {
        BlockError::NoMem => FsError::NoMem,
        BlockError::Invalid => FsError::Invalid,
        BlockError::Busy | BlockError::Suspended => FsError::Busy,
        BlockError::ReadOnly => FsError::ReadOnly,
        BlockError::NotSupported => FsError::NotSupported,
        _ => FsError::Io,
    }
}

/// Read an arbitrary byte range `[offset, offset + out.len())` from `dev`,
/// supporting any power-of-two logical sector size (512B, 2048B, 4096B) and
/// respecting `dev.max_sectors_per_bio()`.
fn read_device_bytes(dev: &dyn BlockDevice, offset: u64, out: &mut [u8]) -> Result<(), FsError> {
    if out.is_empty() {
        return Ok(());
    }
    let geom = dev.geometry().map_err(map_block_err)?;
    let sector_size = usize::try_from(geom.sector_size()).map_err(|_| FsError::Invalid)?;
    if sector_size < 512 || !sector_size.is_power_of_two() {
        return Err(FsError::Invalid);
    }
    let cap_bytes = geom.capacity_bytes();
    let end = offset
        .checked_add(out.len() as u64)
        .ok_or(FsError::Invalid)?;
    if end > cap_bytes {
        return Err(FsError::Io);
    }

    let max_bio_bytes = (dev.max_sectors_per_bio().max(1) as usize)
        .checked_mul(sector_size)
        .unwrap_or(sector_size);
    let mut scratch = AdmittedVec::new(HeapClass::Vfs);
    let mut done = 0usize;
    let mut cur_off = offset;

    while done < out.len() {
        let sector = cur_off / (sector_size as u64);
        let in_sec = (cur_off % (sector_size as u64)) as usize;
        let rem = out.len() - done;

        if in_sec == 0 && rem >= sector_size {
            let chunk = (rem.min(max_bio_bytes) / sector_size) * sector_size;
            let got = dev
                .read_sync(sector, &mut out[done..done + chunk])
                .map_err(map_block_err)?;
            if got < chunk {
                return Err(FsError::Io);
            }
            done += chunk;
            cur_off += chunk as u64;
        } else {
            if scratch.is_empty() {
                scratch = alloc_zero_vec(sector_size)?;
            }
            let got = dev.read_sync(sector, &mut scratch).map_err(map_block_err)?;
            if got < sector_size {
                return Err(FsError::Io);
            }
            let take = (sector_size - in_sec).min(rem);
            out[done..done + take].copy_from_slice(&scratch[in_sec..in_sec + take]);
            done += take;
            cur_off += take as u64;
        }
    }
    Ok(())
}

/// Convert a 7-byte ISO 9660 recording date/time into a coarse Unix epoch seconds
/// timestamp (years since 1900, month 1..12, day 1..31, hour, min, sec, gmt_off).
fn parse_iso_datetime(raw: &[u8]) -> i64 {
    if raw.len() < 7 {
        return 0;
    }
    let year = 1900i64 + i64::from(raw[0]);
    let month = i64::from(raw[1]);
    let day = i64::from(raw[2]);
    let hour = i64::from(raw[3]);
    let minute = i64::from(raw[4]);
    let second = i64::from(raw[5]);
    let tz_quarters = i64::from(raw[6] as i8);
    if !(1970..=2155).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return 0;
    }
    // Howard Hinnant civil-from-days inverse formula (proleptic Gregorian).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_epoch = era * 146_097 + doe - 719_468;
    let secs = days_since_epoch * 86_400 + hour * 3_600 + minute * 60 + second;
    secs.saturating_sub(tz_quarters * 15 * 60)
}

#[derive(Clone)]
struct RootDirRecord {
    extent_lba: u32,
    data_len: u32,
    mtime: i64,
}

struct ParsedDirEntry {
    name: AdmittedString,
    ino: u64,
    extent_lba: u32,
    data_len: u32,
    mode: FileMode,
    nlink: u32,
    uid: u32,
    gid: u32,
    mtime: i64,
    symlink_target: Option<AdmittedString>,
    is_dot: bool,
    is_dotdot: bool,
}

#[derive(Default)]
struct RockRidgeAttrs {
    name: Option<AdmittedString>,
    mode: Option<FileMode>,
    nlink: Option<u32>,
    uid: Option<u32>,
    gid: Option<u32>,
    symlink: Option<AdmittedString>,
    saw_rr: bool,
}

fn mode_from_posix(raw: u32) -> FileMode {
    let perms = (raw & 0o7777) as u16;
    let file_type = match raw & S_IFMT {
        S_IFDIR => FileType::Directory,
        S_IFLNK => FileType::Symlink,
        S_IFCHR => FileType::CharDevice,
        S_IFBLK => FileType::BlockDevice,
        S_IFIFO => FileType::Fifo,
        S_IFSOCK => FileType::Socket,
        _ => FileType::Regular,
    };
    FileMode::new(file_type, perms)
}

fn validate_component_name(name: &str) -> Result<(), FsError> {
    if name.is_empty()
        || name.len() > MAX_NAME_LEN
        || name == "."
        || name == ".."
        || name.bytes().any(|b| b == 0 || b == b'/')
    {
        return Err(FsError::Invalid);
    }
    Ok(())
}

fn decode_iso9660_name(raw: &[u8], is_dir: bool) -> Result<AdmittedString, FsError> {
    // Strip only a terminal ";1" default file version suffix, preserving
    // distinct non-;1 versions (e.g. "A.TXT;2") as separate addressable names.
    let without_ver = raw.strip_suffix(b";1").unwrap_or(raw);
    // Plain ISO9660 appends a trailing '.' on files with no extension ("KERNEL.").
    let trimmed = if !is_dir && without_ver.ends_with(b".") {
        &without_ver[..without_ver.len() - 1]
    } else {
        without_ver
    };
    let mut out = AdmittedString::new(HeapClass::Vfs);
    out.try_reserve(trimmed.len()).map_err(|_| FsError::NoMem)?;
    for &b in trimmed {
        if b == 0 || b == b'/' {
            return Err(FsError::Invalid);
        }
        let ch = if b.is_ascii_uppercase() {
            b.to_ascii_lowercase() as char
        } else if b.is_ascii() {
            b as char
        } else {
            return Err(FsError::Invalid);
        };
        out.try_push(ch).map_err(|_| FsError::NoMem)?;
    }
    validate_component_name(&out)?;
    Ok(out)
}

fn decode_joliet_name(raw: &[u8], is_dir: bool) -> Result<AdmittedString, FsError> {
    if raw.len() % 2 != 0 {
        return Err(FsError::Invalid);
    }
    let units = raw
        .chunks_exact(2)
        .map(|w| u16::from_be_bytes([w[0], w[1]]));
    let mut out = AdmittedString::new(HeapClass::Vfs);
    out.try_reserve(units.len() * 3)
        .map_err(|_| FsError::NoMem)?;
    for ch in char::decode_utf16(units) {
        let ch = ch.map_err(|_| FsError::Invalid)?;
        if out.len().saturating_add(ch.len_utf8()) > MAX_NAME_LEN + 8 {
            return Err(FsError::Invalid);
        }
        out.try_push(ch).map_err(|_| FsError::NoMem)?;
    }
    if out.ends_with(";1") {
        out.truncate(out.len() - 2);
    }
    if !is_dir && out.ends_with('.') && !out.ends_with("..") {
        out.truncate(out.len() - 1);
    }
    validate_component_name(&out)?;
    Ok(out)
}

/// Detect a valid SUSP `SP` indicator at offset 0 or the 14-byte CD-ROM XA
/// System Use prefix offset on the root `.` record.
///
/// Returns `(root_dot_skip, other_record_skip)` per SUSP §5.3:
/// - `SP` at offset 0: root `.` starts at 0, all other records skip `LEN_SKP`.
/// - `SP` at offset 14 (CD-ROM XA prefix on root `.`): root `.` skips 14, and
///   all other records skip `LEN_SKP` (defaulting to 14 if 0).
fn detect_susp_skip(dot_su: &[u8]) -> (usize, usize) {
    for candidate in [0usize, 14usize] {
        if dot_su.len() >= candidate + 7
            && dot_su[candidate] == b'S'
            && dot_su[candidate + 1] == b'P'
            && dot_su[candidate + 2] >= 7
            && dot_su[candidate + 4] == 0xBE
            && dot_su[candidate + 5] == 0xEF
        {
            let len_skp = dot_su[candidate + 6] as usize;
            let other_skip = if len_skp == 0 && candidate == 14 {
                14
            } else {
                len_skp
            };
            return (candidate, other_skip);
        }
    }
    (0, 0)
}

#[derive(Clone, Copy)]
struct SuspCeBudget {
    remaining_bytes: usize,
    exhausted: bool,
}

impl SuspCeBudget {
    #[inline]
    const fn new() -> Self {
        Self {
            remaining_bytes: MAX_DIR_SCAN_CE_BYTES,
            exhausted: false,
        }
    }

    #[inline]
    fn consume(&mut self, bytes: usize) -> Result<(), FsError> {
        if bytes > self.remaining_bytes {
            self.exhausted = true;
            return Err(FsError::Invalid);
        }
        self.remaining_bytes -= bytes;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SuspParseMode {
    /// Parse all supported Rock Ridge / SUSP fields (`NM`, `PX`, `SL`, `ER`, etc.).
    Full,
    /// Lookup fast path: parse only `NM` entries and stop following `CE`
    /// continuations as soon as the name is complete (`#466 vfs-otherfs-18`).
    NameOnly,
}

struct IsoSectorCacheEntry {
    block_idx: u64,
    last_use: u64,
    data: AdmittedVec<u8>,
}

/// Keep cache ownership independent of the filesystem. A nonblocking reclaim
/// callback must never drop the final block-device mount lease.
struct IsoSectorCache {
    lru: Mutex<SectorLru>,
    _charge: HeapCharge,
}

struct SectorLru {
    clock: u64,
    entries: AdmittedVec<IsoSectorCacheEntry>,
}

impl IsoSectorCache {
    fn try_new() -> Result<Arc<Self>, FsError> {
        // Reserve descriptors once, before taking the spinlock. Each sector
        // payload is allocated on demand and can be evicted independently.
        let mut entries = AdmittedVec::new(HeapClass::Vfs);
        entries
            .try_reserve_exact(ISO_SECTOR_CACHE_SLOTS)
            .map_err(|_| FsError::NoMem)?;
        alloc_arc_vfs(|charge| Self {
            lru: Mutex::new(SectorLru { clock: 0, entries }),
            _charge: charge,
        })
    }
}

impl SectorLru {
    fn copy_hit(&mut self, block_idx: u64, in_block: usize, dst: &mut [u8]) -> bool {
        if let Some(slot) = self.entries.iter_mut().find(|e| e.block_idx == block_idx) {
            self.clock = self.clock.wrapping_add(1);
            slot.last_use = self.clock;
            dst.copy_from_slice(&slot.data[in_block..in_block + dst.len()]);
            true
        } else {
            false
        }
    }

    // Return any displaced buffer for destruction outside the lock.
    fn cache_block(
        &mut self,
        block_idx: u64,
        data: AdmittedVec<u8>,
    ) -> Option<IsoSectorCacheEntry> {
        self.clock = self.clock.wrapping_add(1);
        let entry = IsoSectorCacheEntry {
            block_idx,
            last_use: self.clock,
            data,
        };
        if let Some(slot) = self.entries.iter_mut().find(|e| e.block_idx == block_idx) {
            return Some(core::mem::replace(slot, entry));
        }
        if self.entries.len() < ISO_SECTOR_CACHE_SLOTS {
            return self.entries.push_reserved(entry).err();
        }
        self.entries
            .iter_mut()
            .min_by_key(|e| e.last_use)
            .map(|slot| core::mem::replace(slot, entry))
    }
}

// Same bound as the block mount lease table. Reclaim never needs to allocate.
const MAX_ISO_MOUNTS: usize = 64;
static ISO_CACHES: Mutex<[Option<Weak<IsoSectorCache>>; MAX_ISO_MOUNTS]> =
    Mutex::new([const { None }; MAX_ISO_MOUNTS]);

fn register_sector_cache(cache: &Arc<IsoSectorCache>) -> Result<(), FsError> {
    mm::heap_admission::register_scoped_cache_reclaim_callback(reclaim_iso_caches);
    mm::heap_admission::register_owner_cache_drain_callback(drain_iso_owner);
    let mut registry = ISO_CACHES.lock();
    let slot = registry
        .iter_mut()
        .find(|s| s.is_none())
        .ok_or(FsError::NoMem)?;
    *slot = Some(Arc::downgrade(cache));
    Ok(())
}

impl Drop for Iso9660Fs {
    fn drop(&mut self) {
        let ptr = Arc::as_ptr(&self.sector_cache);
        let mut registry = ISO_CACHES.lock();
        if let Some(slot) = registry
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|w| w.as_ptr() == ptr))
        {
            *slot = None;
        }
    }
}

fn shrink_iso_caches(blocking: bool, matches: impl Fn(&AdmittedVec<u8>) -> bool) -> usize {
    let mounts: [Option<Arc<IsoSectorCache>>; MAX_ISO_MOUNTS] = {
        let registry = if blocking {
            ISO_CACHES.lock()
        } else if let Some(registry) = ISO_CACHES.try_lock() {
            registry
        } else {
            return 0;
        };
        core::array::from_fn(|i| registry[i].as_ref().and_then(Weak::upgrade))
    };
    let mut freed = 0;
    for cache in mounts.into_iter().flatten() {
        // Bound each sweep even when concurrent readers keep refilling it.
        for _ in 0..ISO_SECTOR_CACHE_SLOTS {
            let removed = {
                let mut lru = if blocking {
                    cache.lru.lock()
                } else if let Some(lru) = cache.lru.try_lock() {
                    lru
                } else {
                    break;
                };
                let Some(index) = lru.entries.iter().rposition(|e| matches(&e.data)) else {
                    break;
                };
                lru.entries.remove_retaining_capacity(index)
            };
            drop(removed);
            freed += 1;
        }
    }
    freed
}

fn reclaim_iso_caches(
    err: HeapAdmissionError,
    class: HeapClass,
    owner: usize,
    uid: Option<u32>,
) -> usize {
    use HeapAdmissionError::*;
    match (err, class) {
        (GlobalLimit, _) | (ClassLimit, HeapClass::Vfs) => shrink_iso_caches(false, |_| true),
        (OwnerLimit, _) | (OwnerClassLimit, HeapClass::Vfs) if owner != 0 => {
            shrink_iso_caches(false, |buf| buf.charge_owner_key() == owner)
        }
        (UidLimit, _) | (UidClassLimit, HeapClass::Vfs) if uid.is_some() => {
            shrink_iso_caches(false, |buf| buf.charge_host_uid() == uid)
        }
        _ => 0,
    }
}

fn drain_iso_owner(owner: usize) -> usize {
    if owner == 0 {
        return 0;
    }
    shrink_iso_caches(true, |buf| buf.charge_owner_key() == owner)
}

pub(crate) fn shrink_iso9660_caches() {
    shrink_iso_caches(true, |_| true);
}

fn parse_susp_area(
    dev: &dyn BlockDevice,
    volume_bytes: u64,
    initial_area: &[u8],
    susp_skip: usize,
    ce_budget: &mut SuspCeBudget,
) -> Result<RockRidgeAttrs, FsError> {
    parse_susp_area_with(
        |off, out| read_device_bytes(dev, off, out),
        volume_bytes,
        initial_area,
        susp_skip,
        SuspParseMode::Full,
        Some(ce_budget),
    )
}

fn parse_susp_area_with<R>(
    mut read_bytes: R,
    volume_bytes: u64,
    initial_area: &[u8],
    susp_skip: usize,
    mode: SuspParseMode,
    mut ce_budget: Option<&mut SuspCeBudget>,
) -> Result<RockRidgeAttrs, FsError>
where
    R: FnMut(u64, &mut [u8]) -> Result<(), FsError>,
{
    let mut attrs = RockRidgeAttrs::default();
    let mut name_raw: Option<AdmittedVec<u8>> = None;
    let mut name_done = false;
    let mut name_continuing = false;
    let mut symlink_raw: Option<AdmittedVec<u8>> = None;
    let mut symlink_continuing = false;
    let mut symlink_continue_component = false;
    let mut current_owned: Option<AdmittedVec<u8>>;
    let mut cur_slice: &[u8] = if susp_skip <= initial_area.len() {
        &initial_area[susp_skip..]
    } else {
        &[]
    };
    let mut continuations = 0usize;

    loop {
        let mut pos = 0usize;
        let mut next_ce: Option<(u64, usize)> = None;

        while pos + 4 <= cur_slice.len() {
            let sig = [cur_slice[pos], cur_slice[pos + 1]];
            let len = cur_slice[pos + 2] as usize;
            let _ver = cur_slice[pos + 3];
            if len < 4 || pos + len > cur_slice.len() {
                break;
            }
            let entry = &cur_slice[pos..pos + len];
            pos += len;

            match &sig {
                b"ST" => break,
                b"SP" => {
                    // SUSP presence alone does not imply Rock Ridge (RRIP).
                }
                b"ER" => {
                    if mode == SuspParseMode::NameOnly {
                        continue;
                    }
                    // Only recognize RRIP extension identifiers in SUSP ER records.
                    if len >= 8 {
                        let id_len = entry[4] as usize;
                        if 8 + id_len <= len {
                            let ext_id = &entry[8..8 + id_len];
                            if matches!(ext_id, b"RRIP_1991A" | b"IEEE_P1282" | b"IEEE_1282") {
                                attrs.saw_rr = true;
                            }
                        }
                    }
                }
                b"RR" | b"PN" | b"PL" | b"RE" | b"TF" => {
                    attrs.saw_rr = true;
                }
                b"SF" | b"CL" => {
                    if mode == SuspParseMode::NameOnly {
                        continue;
                    }
                    // Reject Rock Ridge sparse files (RRIP §4.1.8) and relocated
                    // directory placeholders (RRIP §4.1.5.1) fail-closed.
                    return Err(FsError::NotSupported);
                }
                b"CE" => {
                    if len >= 28 {
                        let ce_block = u64::from(read_le_u32(entry, 4));
                        let ce_off = u64::from(read_le_u32(entry, 12));
                        let ce_len = read_le_u32(entry, 20) as usize;
                        if ce_len > 0 && ce_len <= MAX_SUSP_AREA_BYTES {
                            let abs_off = ce_block
                                .checked_mul(ISO_BLOCK_SIZE as u64)
                                .and_then(|b| b.checked_add(ce_off));
                            if let Some(off) = abs_off {
                                if off
                                    .checked_add(ce_len as u64)
                                    .is_some_and(|e| e <= volume_bytes)
                                {
                                    next_ce = Some((off, ce_len));
                                } else {
                                    return Err(FsError::Invalid);
                                }
                            } else {
                                return Err(FsError::Invalid);
                            }
                        } else if ce_len > MAX_SUSP_AREA_BYTES {
                            return Err(FsError::Invalid);
                        }
                    }
                }
                b"PX" => {
                    attrs.saw_rr = true;
                    if mode == SuspParseMode::NameOnly {
                        continue;
                    }
                    if len >= 36 {
                        let raw_mode = read_le_u32(entry, 4);
                        let nlink = read_le_u32(entry, 12).max(1);
                        let uid = read_le_u32(entry, 20);
                        let gid = read_le_u32(entry, 28);
                        attrs.mode = Some(mode_from_posix(raw_mode));
                        attrs.nlink = Some(nlink);
                        attrs.uid = Some(uid);
                        attrs.gid = Some(gid);
                    }
                }
                b"NM" => {
                    attrs.saw_rr = true;
                    if len >= 5 && !name_done {
                        let nm_flags = entry[4];
                        let name_bytes = &entry[5..len];
                        // Ignore CURRENT (0x02) / PARENT (0x04) NM flags; caller tracks ./..
                        if (nm_flags & 0x06) == 0 {
                            let target =
                                name_raw.get_or_insert_with(|| AdmittedVec::new(HeapClass::Vfs));
                            if target.len().saturating_add(name_bytes.len()) > MAX_NAME_LEN {
                                return Err(FsError::Invalid);
                            }
                            target
                                .try_extend_from_slice(name_bytes)
                                .map_err(|_| FsError::NoMem)?;
                        }
                        if (nm_flags & 0x01) == 0 {
                            name_done = true;
                            name_continuing = false;
                            if mode == SuspParseMode::NameOnly {
                                break;
                            }
                        } else {
                            name_continuing = true;
                        }
                    }
                }
                b"SL" => {
                    attrs.saw_rr = true;
                    if mode == SuspParseMode::NameOnly {
                        continue;
                    }
                    if len >= 5 {
                        let sl_flags = entry[4];
                        let mut cpos = 5usize;
                        let target =
                            symlink_raw.get_or_insert_with(|| AdmittedVec::new(HeapClass::Vfs));
                        while cpos + 2 <= len {
                            let cflags = entry[cpos];
                            let clen = entry[cpos + 1] as usize;
                            cpos += 2;
                            if cpos + clen > len {
                                return Err(FsError::Invalid);
                            }
                            let cbytes = &entry[cpos..cpos + clen];
                            cpos += clen;

                            if (cflags & 0x08) != 0 {
                                // ROOT component
                                if target.len() + 1 > MAX_SYMLINK_LEN {
                                    return Err(FsError::Invalid);
                                }
                                target.try_push(b'/').map_err(|_| FsError::NoMem)?;
                                symlink_continue_component = false;
                                continue;
                            }
                            if !symlink_continue_component
                                && !target.is_empty()
                                && !target.ends_with(b"/")
                            {
                                if target.len() + 1 > MAX_SYMLINK_LEN {
                                    return Err(FsError::Invalid);
                                }
                                target.try_push(b'/').map_err(|_| FsError::NoMem)?;
                            }
                            let seg: &[u8] = if (cflags & 0x02) != 0 {
                                b"."
                            } else if (cflags & 0x04) != 0 {
                                b".."
                            } else {
                                cbytes
                            };
                            if seg.contains(&0)
                                || target.len().saturating_add(seg.len()) > MAX_SYMLINK_LEN
                            {
                                return Err(FsError::Invalid);
                            }
                            target
                                .try_extend_from_slice(seg)
                                .map_err(|_| FsError::NoMem)?;
                            symlink_continue_component = (cflags & 0x01) != 0;
                        }
                        symlink_continuing = (sl_flags & 0x01) != 0;
                    }
                }
                _ => {}
            }
        }

        if mode == SuspParseMode::NameOnly && name_done {
            break;
        }
        let Some((ce_off, ce_len)) = next_ce else {
            break;
        };
        if continuations >= MAX_SUSP_CONTINUATIONS {
            return Err(FsError::Invalid);
        }
        if let Some(budget) = ce_budget.as_deref_mut() {
            // Charge whole 2 KiB ISO logical blocks spanned by this CE read so
            // small (e.g. 4-byte) continuations across distinct sectors cannot
            // bypass the I/O budget.
            let first_blk = ce_off / (ISO_BLOCK_SIZE as u64);
            let last_blk = (ce_off + (ce_len as u64).saturating_sub(1)) / (ISO_BLOCK_SIZE as u64);
            let spanned_blocks = usize::try_from(last_blk.saturating_sub(first_blk))
                .unwrap_or(usize::MAX)
                .saturating_add(1);
            budget.consume(spanned_blocks.saturating_mul(ISO_BLOCK_SIZE))?;
        }
        continuations += 1;
        let mut buf = alloc_zero_vec(ce_len)?;
        read_bytes(ce_off, &mut buf)?;
        current_owned = Some(buf);
        cur_slice = current_owned.as_deref().unwrap_or(&[]);
    }

    // Fail closed if any Rock Ridge NM or SL field promised continuation that
    // never arrived (RRIP §§4.1.3-4.1.4).
    if name_continuing
        || (mode == SuspParseMode::Full && (symlink_continuing || symlink_continue_component))
    {
        return Err(FsError::Invalid);
    }

    if let Some(raw) = name_raw {
        let nm = core::str::from_utf8(&raw).map_err(|_| FsError::Invalid)?;
        validate_component_name(nm)?;
        attrs.name = Some(admitted_str(nm)?);
    }
    if mode == SuspParseMode::Full {
        if let Some(raw) = symlink_raw {
            let sl = core::str::from_utf8(&raw).map_err(|_| FsError::Invalid)?;
            attrs.symlink = Some(admitted_str(sl)?);
        }
    }
    Ok(attrs)
}

fn parse_root_dir_record(rec: &[u8], volume_bytes: u64) -> Result<RootDirRecord, FsError> {
    if rec.len() < 34 {
        return Err(FsError::Invalid);
    }
    let rec_len = rec[0] as usize;
    if rec_len < 34 || rec_len > rec.len() {
        return Err(FsError::Invalid);
    }
    // Reject Extended Attribute Records (ECMA-119 §9.1.2) and interleaved
    // files (ECMA-119 §9.1.7-8) fail-closed.
    if rec[1] != 0 || rec[26] != 0 || rec[27] != 0 {
        return Err(FsError::NotSupported);
    }
    let flags = rec[25];
    if (flags & ISO_FLAG_DIRECTORY) == 0 {
        return Err(FsError::Invalid);
    }
    let extent_lba = read_le_u32(rec, 2);
    let data_len = read_le_u32(rec, 10);
    if data_len == 0 || (data_len as usize) > MAX_DIR_BYTES {
        return Err(FsError::Invalid);
    }
    let byte_off = u64::from(extent_lba)
        .checked_mul(ISO_BLOCK_SIZE as u64)
        .ok_or(FsError::Invalid)?;
    let byte_end = byte_off
        .checked_add(u64::from(data_len))
        .ok_or(FsError::Invalid)?;
    if byte_end > volume_bytes {
        return Err(FsError::Invalid);
    }
    let mtime = parse_iso_datetime(&rec[18..25]);
    Ok(RootDirRecord {
        extent_lba,
        data_len,
        mtime,
    })
}

fn is_joliet_escape(esc: &[u8]) -> bool {
    esc.len() >= 3
        && (esc[0..3] == [0x25, 0x2F, 0x40]
            || esc[0..3] == [0x25, 0x2F, 0x43]
            || esc[0..3] == [0x25, 0x2F, 0x45])
}

/// Read-only ISO 9660 filesystem instance.
pub struct Iso9660Fs {
    fs_id: u64,
    dev: Arc<dyn BlockDevice>,
    volume_blocks: u32,
    volume_bytes: u64,
    volume_seq: u16,
    root_dot_susp_skip: usize,
    susp_skip: usize,
    root_extent_lba: u32,
    use_joliet: bool,
    sector_cache: Arc<IsoSectorCache>,
    root_inode: Mutex<Option<Arc<Iso9660Inode>>>,
    _mount_lease: BlockMountLease,
    _charge: HeapCharge,
}

const ISO_MAX_DIR_DEPTH: usize = 4096;

/// A directory retains the path verified on descent, independent of future
/// reads of its on-disk parent pointer. There are no links back to children.
struct DirParent {
    meta: Iso9660InodeMeta,
    _charge: HeapCharge,
}

impl Drop for DirParent {
    fn drop(&mut self) {
        // Never unwind a deep unshared ancestry on the kernel stack.
        let mut link = self.meta.parent.take();
        while let Some(mut node) = link.and_then(Arc::into_inner) {
            link = node.meta.parent.take();
        }
    }
}

struct Iso9660ExportHandle {
    meta: Iso9660InodeMeta,
    _charge: HeapCharge,
}

struct Iso9660InodeMeta {
    fs_id: u64,
    ino: u64,
    parent: Option<Arc<DirParent>>,
    extent_lba: u32,
    data_len: u32,
    mode: FileMode,
    nlink: u32,
    uid: u32,
    gid: u32,
    mtime: i64,
    symlink_target: Option<AdmittedString>,
}

impl Iso9660InodeMeta {
    fn try_clone(&self) -> Result<Self, FsError> {
        let symlink_target = self
            .symlink_target
            .as_deref()
            .map(admitted_str)
            .transpose()?;
        Ok(Self {
            fs_id: self.fs_id,
            ino: self.ino,
            parent: self.parent.clone(),
            extent_lba: self.extent_lba,
            data_len: self.data_len,
            mode: self.mode,
            nlink: self.nlink,
            uid: self.uid,
            gid: self.gid,
            mtime: self.mtime,
            symlink_target,
        })
    }
}

/// Inode backed by an ISO 9660 directory record.
pub struct Iso9660Inode {
    _charge: HeapCharge,
    fs: Weak<Iso9660Fs>,
    meta: Iso9660InodeMeta,
}

impl Iso9660Fs {
    /// Mount a read-only ISO 9660 volume from `dev`.
    pub fn mount(dev: Arc<dyn BlockDevice>) -> Result<Arc<Self>, FsError> {
        let lease_key = Arc::as_ptr(&dev) as *const () as usize;
        let parent_key = dev
            .parent_name()
            .and_then(block::get_device)
            .map(|p| Arc::as_ptr(&p) as *const () as usize)
            .unwrap_or(0);
        Self::mount_with_lease_keys(dev, lease_key, parent_key)
    }

    /// Mount a read-only ISO 9660 volume using explicit underlying device lease keys.
    pub fn mount_with_lease_keys(
        dev: Arc<dyn BlockDevice>,
        lease_key: usize,
        parent_lease_key: usize,
    ) -> Result<Arc<Self>, FsError> {
        let mount_lease = BlockMountLease::acquire_for_device(&dev, lease_key, parent_lease_key)?;
        let geom = dev.geometry().map_err(map_block_err)?;
        let dev_cap_bytes = geom.capacity_bytes();
        if dev_cap_bytes < (PVD_START_SECTOR + 2) * (ISO_BLOCK_SIZE as u64) {
            return Err(FsError::Invalid);
        }

        let mut vd = alloc_zero_vec(ISO_BLOCK_SIZE)?;
        let mut pvd_blocks: Option<u32> = None;
        let mut pvd_vol_seq: u16 = 0;
        let mut pvd_root: Option<RootDirRecord> = None;
        let mut joliet_root: Option<(RootDirRecord, u16)> = None;

        for idx in 0..MAX_VOLUME_DESCRIPTORS {
            let off = (PVD_START_SECTOR + idx as u64) * (ISO_BLOCK_SIZE as u64);
            if off + (ISO_BLOCK_SIZE as u64) > dev_cap_bytes {
                break;
            }
            read_device_bytes(dev.as_ref(), off, &mut vd)?;
            if &vd[1..6] != b"CD001" || vd[6] != 1 {
                if idx == 0 {
                    return Err(FsError::Invalid);
                }
                break;
            }
            match vd[0] {
                1 => {
                    // Reject unsupported multi-volume sets (ECMA-119 §8.4.10).
                    let vol_set_size = read_le_u16(&vd, 120);
                    let vol_seq = read_le_u16(&vd, 124);
                    if vol_set_size > 1 || (vol_set_size == 1 && vol_seq != 1) {
                        return Err(FsError::NotSupported);
                    }
                    let logical_bs = read_le_u16(&vd, 128) as usize;
                    if logical_bs != ISO_BLOCK_SIZE {
                        return Err(FsError::NotSupported);
                    }
                    let blocks = read_le_u32(&vd, 80);
                    let vol_bytes = u64::from(blocks)
                        .checked_mul(ISO_BLOCK_SIZE as u64)
                        .ok_or(FsError::Invalid)?;
                    if blocks < 17 || vol_bytes > dev_cap_bytes {
                        return Err(FsError::Invalid);
                    }
                    let root = parse_root_dir_record(&vd[156..190], vol_bytes)?;
                    pvd_blocks = Some(blocks);
                    pvd_vol_seq = vol_seq;
                    pvd_root = Some(root);
                }
                2 => {
                    if is_joliet_escape(&vd[88..91]) && joliet_root.is_none() {
                        let vol_set_size = read_le_u16(&vd, 120);
                        let vol_seq = read_le_u16(&vd, 124);
                        let logical_bs = read_le_u16(&vd, 128) as usize;
                        let blocks = read_le_u32(&vd, 80);
                        let vol_bytes = u64::from(blocks).saturating_mul(ISO_BLOCK_SIZE as u64);
                        if vol_set_size <= 1
                            && (vol_set_size == 0 || vol_seq == 1)
                            && logical_bs == ISO_BLOCK_SIZE
                            && blocks >= 17
                            && vol_bytes <= dev_cap_bytes
                        {
                            if let Ok(jr) = parse_root_dir_record(&vd[156..190], vol_bytes) {
                                joliet_root = Some((jr, vol_seq));
                            }
                        }
                    }
                }
                255 => break,
                _ => {}
            }
        }

        let volume_blocks = pvd_blocks.ok_or(FsError::Invalid)?;
        let volume_bytes = u64::from(volume_blocks) * (ISO_BLOCK_SIZE as u64);
        let pvd_root = pvd_root.ok_or(FsError::Invalid)?;

        // Prefer Rock Ridge (PVD) when RRIP markers are present on
        // the PVD root directory; otherwise fall back to Joliet SVD if present.
        let (pvd_has_rr, pvd_root_dot_skip, pvd_susp_skip, root_dot_rr) =
            Self::probe_root_rock_ridge(
                dev.as_ref(),
                volume_bytes,
                pvd_root.extent_lba,
                pvd_root.data_len,
            )?;
        let (
            chosen_root,
            chosen_vol_seq,
            chosen_root_dot_skip,
            chosen_susp_skip,
            use_joliet,
            root_rr,
        ) = if !pvd_has_rr {
            if let Some((jr, jseq)) = joliet_root {
                (jr, jseq, 0, 0, true, None)
            } else {
                (
                    pvd_root,
                    pvd_vol_seq,
                    pvd_root_dot_skip,
                    pvd_susp_skip,
                    false,
                    None,
                )
            }
        } else {
            (
                pvd_root,
                pvd_vol_seq,
                pvd_root_dot_skip,
                pvd_susp_skip,
                false,
                root_dot_rr,
            )
        };

        let fs_id = crate::identity::allocate_fs_id()?;
        let sector_cache = IsoSectorCache::try_new()?;
        let fs = alloc_arc_vfs(|charge| Self {
            _charge: charge,
            fs_id,
            dev,
            volume_blocks,
            volume_bytes,
            volume_seq: chosen_vol_seq,
            root_dot_susp_skip: chosen_root_dot_skip,
            susp_skip: chosen_susp_skip,
            root_extent_lba: chosen_root.extent_lba,
            use_joliet,
            sector_cache,
            root_inode: Mutex::new(None),
            _mount_lease: mount_lease,
        })?;

        let root_mode = root_rr
            .as_ref()
            .and_then(|rr| rr.mode)
            .filter(|m| m.file_type == FileType::Directory)
            .unwrap_or_else(|| FileMode::directory(0o555));
        let root_nlink = root_rr.as_ref().and_then(|rr| rr.nlink).unwrap_or(2);
        let root_uid = root_rr.as_ref().and_then(|rr| rr.uid).unwrap_or(0);
        let root_gid = root_rr.as_ref().and_then(|rr| rr.gid).unwrap_or(0);

        let root_inode = alloc_arc_vfs(|charge| Iso9660Inode {
            _charge: charge,
            fs: Arc::downgrade(&fs),
            meta: Iso9660InodeMeta {
                fs_id,
                ino: ROOT_INO,
                parent: None,
                extent_lba: chosen_root.extent_lba,
                data_len: chosen_root.data_len,
                mode: root_mode,
                nlink: root_nlink,
                uid: root_uid,
                gid: root_gid,
                mtime: chosen_root.mtime,
                symlink_target: None,
            },
        })?;
        *fs.root_inode.lock() = Some(root_inode);
        register_sector_cache(&fs.sector_cache)?;
        Ok(fs)
    }

    fn probe_root_rock_ridge(
        dev: &dyn BlockDevice,
        volume_bytes: u64,
        extent_lba: u32,
        data_len: u32,
    ) -> Result<(bool, usize, usize, Option<RockRidgeAttrs>), FsError> {
        let probe_len = (data_len as usize).min(ISO_BLOCK_SIZE);
        let mut buf = alloc_zero_vec(probe_len)?;
        read_device_bytes(
            dev,
            u64::from(extent_lba) * (ISO_BLOCK_SIZE as u64),
            &mut buf,
        )?;
        let mut pos = 0usize;
        let mut saw_rr = false;
        let mut root_dot_skip = 0usize;
        let mut susp_skip = 0usize;
        let mut dot_rr: Option<RockRidgeAttrs> = None;
        let mut probe_ce_budget = SuspCeBudget::new();
        while pos < probe_len {
            let rec_len = buf[pos] as usize;
            if rec_len == 0 {
                break;
            }
            if rec_len < 33 || pos + rec_len > probe_len {
                return Err(FsError::Invalid);
            }
            let id_len = buf[pos + 32] as usize;
            if 33 + id_len > rec_len || id_len == 0 {
                return Err(FsError::Invalid);
            }
            let is_dot = &buf[pos + 33..pos + 33 + id_len] == [0x00];
            let su_off = 33 + id_len + usize::from(id_len % 2 == 0);
            if su_off < rec_len {
                let su_slice = &buf[pos + su_off..pos + rec_len];
                let skip = if is_dot {
                    let (d_skip, o_skip) = detect_susp_skip(su_slice);
                    root_dot_skip = d_skip;
                    susp_skip = o_skip;
                    d_skip
                } else {
                    susp_skip
                };
                let rr = parse_susp_area(dev, volume_bytes, su_slice, skip, &mut probe_ce_budget)?;
                if rr.saw_rr {
                    saw_rr = true;
                }
                if is_dot {
                    dot_rr = Some(rr);
                }
            }
            if saw_rr && (!is_dot || dot_rr.is_some()) {
                break;
            }
            pos += rec_len;
        }
        Ok((saw_rr, root_dot_skip, susp_skip, dot_rr))
    }

    /// Read an arbitrary byte range through the per-mount 2 KiB logical sector
    /// cache so repeated directory/CE reads avoid redundant block I/O.
    fn read_cached_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), FsError> {
        if out.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or(FsError::Invalid)?;
        if end > self.volume_bytes {
            return Err(FsError::Io);
        }
        let mut done = 0usize;
        let mut cur_off = offset;
        while done < out.len() {
            let block_idx = cur_off / (ISO_BLOCK_SIZE as u64);
            let in_block = (cur_off % (ISO_BLOCK_SIZE as u64)) as usize;
            let take = (ISO_BLOCK_SIZE - in_block).min(out.len() - done);

            if self.sector_cache.lru.lock().copy_hit(
                block_idx,
                in_block,
                &mut out[done..done + take],
            ) {
                done += take;
                cur_off += take as u64;
                continue;
            }

            let block_off = block_idx
                .checked_mul(ISO_BLOCK_SIZE as u64)
                .ok_or(FsError::Invalid)?;
            let block_len = self
                .volume_bytes
                .saturating_sub(block_off)
                .min(ISO_BLOCK_SIZE as u64) as usize;
            if in_block + take > block_len {
                return Err(FsError::Io);
            }
            let mut block_buf = alloc_zero_vec(ISO_BLOCK_SIZE)?;
            read_device_bytes(self.dev.as_ref(), block_off, &mut block_buf[..block_len])?;
            out[done..done + take].copy_from_slice(&block_buf[in_block..in_block + take]);
            let old = self
                .sector_cache
                .lru
                .lock()
                .cache_block(block_idx, block_buf);
            drop(old);
            done += take;
            cur_off += take as u64;
        }
        Ok(())
    }

    fn parse_dir_record_name_matches(
        &self,
        dir_extent_lba: u32,
        rec: &[u8],
        target_name: &str,
        ce_budget: &mut SuspCeBudget,
    ) -> Result<bool, FsError> {
        let rec_len = rec.len();
        if rec_len < 33 {
            return Err(FsError::Invalid);
        }
        if rec[1] != 0 || rec[26] != 0 || rec[27] != 0 {
            return Err(FsError::NotSupported);
        }
        let rec_vol_seq = read_le_u16(rec, 28);
        if self.volume_seq != 0 && rec_vol_seq != 0 && rec_vol_seq != self.volume_seq {
            return Err(FsError::NotSupported);
        }
        let flags = rec[25];
        let id_len = rec[32] as usize;
        if 33 + id_len > rec_len || id_len == 0 {
            return Err(FsError::Invalid);
        }
        if (flags & ISO_FLAG_MULTI_EXTENT) != 0 {
            return Err(FsError::NotSupported);
        }
        let id_bytes = &rec[33..33 + id_len];
        if id_bytes == [0x00] || id_bytes == [0x01] {
            return Ok(false);
        }
        let is_dir = (flags & ISO_FLAG_DIRECTORY) != 0;
        let su_off = 33 + id_len + usize::from(id_len % 2 == 0);
        let rr_name = if su_off < rec_len {
            let rr = parse_susp_area_with(
                |off, out| self.read_cached_bytes(off, out),
                self.volume_bytes,
                &rec[su_off..rec_len],
                self.susp_skip,
                SuspParseMode::NameOnly,
                Some(ce_budget),
            )?;
            rr.name
        } else {
            None
        };
        let _ = dir_extent_lba;
        if let Some(nm) = rr_name {
            Ok(nm.as_str() == target_name)
        } else if self.use_joliet {
            Ok(decode_joliet_name(id_bytes, is_dir)?.as_str() == target_name)
        } else {
            Ok(decode_iso9660_name(id_bytes, is_dir)?.as_str() == target_name)
        }
    }

    fn parse_dir_record(
        &self,
        dir_extent_lba: u32,
        rec_offset: usize,
        rec: &[u8],
        ce_budget: Option<&mut SuspCeBudget>,
    ) -> Result<ParsedDirEntry, FsError> {
        let rec_len = rec.len();
        if rec_len < 33 {
            return Err(FsError::Invalid);
        }
        // Reject Extended Attribute Records (ECMA-119 §9.1.2) and interleaved
        // files (ECMA-119 §9.1.7-8) fail-closed.
        if rec[1] != 0 || rec[26] != 0 || rec[27] != 0 {
            return Err(FsError::NotSupported);
        }
        // Reject extents referencing a different volume in a multi-volume set
        // (ECMA-119 §10.1.10).
        let rec_vol_seq = read_le_u16(rec, 28);
        if self.volume_seq != 0 && rec_vol_seq != 0 && rec_vol_seq != self.volume_seq {
            return Err(FsError::NotSupported);
        }

        let extent_lba = read_le_u32(rec, 2);
        let data_len = read_le_u32(rec, 10);
        let mtime = parse_iso_datetime(&rec[18..25]);
        let flags = rec[25];
        let id_len = rec[32] as usize;
        if 33 + id_len > rec_len || id_len == 0 {
            return Err(FsError::Invalid);
        }
        if (flags & ISO_FLAG_MULTI_EXTENT) != 0 {
            return Err(FsError::NotSupported);
        }
        let id_bytes = &rec[33..33 + id_len];
        let is_dir = (flags & ISO_FLAG_DIRECTORY) != 0;
        let is_dot = id_bytes == [0x00];
        let is_dotdot = id_bytes == [0x01];

        let su_off = 33 + id_len + usize::from(id_len % 2 == 0);
        let skip = if is_dot && dir_extent_lba == self.root_extent_lba {
            self.root_dot_susp_skip
        } else {
            self.susp_skip
        };
        let rr = if su_off < rec_len {
            parse_susp_area_with(
                |off, out| self.read_cached_bytes(off, out),
                self.volume_bytes,
                &rec[su_off..rec_len],
                skip,
                SuspParseMode::Full,
                ce_budget,
            )?
        } else {
            RockRidgeAttrs::default()
        };

        let name = if is_dot {
            admitted_str(".")?
        } else if is_dotdot {
            admitted_str("..")?
        } else if let Some(nm) = rr.name {
            nm
        } else if self.use_joliet {
            decode_joliet_name(id_bytes, is_dir)?
        } else {
            decode_iso9660_name(id_bytes, is_dir)?
        };

        let mode = match rr.mode {
            Some(m) => m,
            None if is_dir => FileMode::directory(0o555),
            None => FileMode::regular(0o444),
        };
        let is_symlink = mode.file_type == FileType::Symlink;
        if is_symlink && rr.symlink.is_none() {
            return Err(FsError::Invalid);
        }
        // Validate extent bounds for directories and non-empty regular files.
        if (mode.file_type == FileType::Directory || mode.file_type == FileType::Regular)
            && data_len > 0
        {
            let e_off = u64::from(extent_lba)
                .checked_mul(ISO_BLOCK_SIZE as u64)
                .ok_or(FsError::Invalid)?;
            if e_off
                .checked_add(u64::from(data_len))
                .is_none_or(|e| e > self.volume_bytes)
            {
                return Err(FsError::Invalid);
            }
        }

        let ino = if mode.file_type == FileType::Directory {
            if extent_lba == self.root_extent_lba {
                ROOT_INO
            } else {
                (u64::from(extent_lba) << 12) | 1
            }
        } else {
            (u64::from(dir_extent_lba) << 32) | (rec_offset as u64 + 2)
        };

        Ok(ParsedDirEntry {
            name,
            ino,
            extent_lba,
            data_len,
            mode,
            nlink: rr.nlink.unwrap_or(if is_dir { 2 } else { 1 }),
            uid: rr.uid.unwrap_or(0),
            gid: rr.gid.unwrap_or(0),
            mtime,
            symlink_target: if is_symlink { rr.symlink } else { None },
            is_dot,
            is_dotdot,
        })
    }

    fn validate_dir_extent(
        &self,
        dir_extent_lba: u32,
        dir_data_len: u32,
    ) -> Result<(u64, usize), FsError> {
        let len = dir_data_len as usize;
        if len == 0 || len > MAX_DIR_BYTES {
            return Err(FsError::Invalid);
        }
        let dir_off = u64::from(dir_extent_lba)
            .checked_mul(ISO_BLOCK_SIZE as u64)
            .ok_or(FsError::Invalid)?;
        if dir_off
            .checked_add(len as u64)
            .is_none_or(|e| e > self.volume_bytes)
        {
            return Err(FsError::Invalid);
        }
        Ok((dir_off, len))
    }

    /// Read and parse the single directory entry at byte-offset cookie `offset`,
    /// reading only the 2048-byte logical block(s) needed to locate the next
    /// non-padding record.
    fn read_dir_entry_at_offset(
        &self,
        dir_extent_lba: u32,
        dir_data_len: u32,
        offset: usize,
    ) -> Result<Option<(usize, ParsedDirEntry)>, FsError> {
        let (dir_off, len) = self.validate_dir_extent(dir_extent_lba, dir_data_len)?;
        if offset >= len {
            return Ok(None);
        }
        let mut sec_buf = alloc_zero_vec(ISO_BLOCK_SIZE)?;
        let mut loaded_sec: Option<usize> = None;
        let mut pos = offset;

        while pos < len {
            let sec_base = (pos / ISO_BLOCK_SIZE) * ISO_BLOCK_SIZE;
            let sec_bytes = (len - sec_base).min(ISO_BLOCK_SIZE);
            if loaded_sec != Some(sec_base) {
                self.read_cached_bytes(dir_off + sec_base as u64, &mut sec_buf[..sec_bytes])?;
                loaded_sec = Some(sec_base);
            }
            let in_sec = pos - sec_base;
            let rec_len = sec_buf[in_sec] as usize;
            if rec_len == 0 {
                let next = sec_base + ISO_BLOCK_SIZE;
                if next <= pos || next >= len {
                    return Ok(None);
                }
                pos = next;
                continue;
            }
            if rec_len < 33 || in_sec + rec_len > sec_bytes {
                return Err(FsError::Invalid);
            }
            // Skip ECMA-119 §10.3 associated files (flag bit 0x04) so they do
            // not duplicate or shadow normal files with the same identifier.
            if (sec_buf[in_sec + 25] & ISO_FLAG_ASSOCIATED) != 0 {
                pos += rec_len;
                continue;
            }
            let mut ce_budget = SuspCeBudget::new();
            let entry = self.parse_dir_record(
                dir_extent_lba,
                pos,
                &sec_buf[in_sec..in_sec + rec_len],
                Some(&mut ce_budget),
            )?;
            return Ok(Some((pos + rec_len, entry)));
        }
        Ok(None)
    }

    /// Name-filtered lookup over directory records: inspects only `NM` entries
    /// (with a cumulative continuation budget) until a record matches
    /// `target_name`, then parses full Rock Ridge attributes strictly for that
    /// matching record (`#466 vfs-otherfs-18`).
    fn find_dir_entry_by_name(
        &self,
        dir_extent_lba: u32,
        dir_data_len: u32,
        target_name: &str,
    ) -> Result<Option<ParsedDirEntry>, FsError> {
        let (dir_off, len) = self.validate_dir_extent(dir_extent_lba, dir_data_len)?;
        let mut sec_buf = alloc_zero_vec(ISO_BLOCK_SIZE)?;
        let mut ce_budget = SuspCeBudget::new();
        let mut sec_base = 0usize;

        while sec_base < len {
            let sec_bytes = (len - sec_base).min(ISO_BLOCK_SIZE);
            self.read_cached_bytes(dir_off + sec_base as u64, &mut sec_buf[..sec_bytes])?;
            let mut in_sec = 0usize;
            while in_sec < sec_bytes {
                let rec_len = sec_buf[in_sec] as usize;
                if rec_len == 0 {
                    break;
                }
                if rec_len < 33 || in_sec + rec_len > sec_bytes {
                    return Err(FsError::Invalid);
                }
                if (sec_buf[in_sec + 25] & ISO_FLAG_ASSOCIATED) != 0 {
                    in_sec += rec_len;
                    continue;
                }
                let rec = &sec_buf[in_sec..in_sec + rec_len];
                let budget_before_record = ce_budget;
                if self.parse_dir_record_name_matches(
                    dir_extent_lba,
                    rec,
                    target_name,
                    &mut ce_budget,
                )? {
                    // Restore pre-record budget before full parse so the
                    // matching record's CE chain is charged once rather than twice.
                    ce_budget = budget_before_record;
                    let entry = self.parse_dir_record(
                        dir_extent_lba,
                        sec_base + in_sec,
                        rec,
                        Some(&mut ce_budget),
                    )?;
                    return Ok(Some(entry));
                }
                in_sec += rec_len;
            }
            sec_base += ISO_BLOCK_SIZE;
        }
        Ok(None)
    }

    /// Validate the two mandatory directory records once. Only the already
    /// verified in-memory chain is used to resolve subsequent upward walks.
    fn validate_dir_child(
        &self,
        parent: &Iso9660InodeMeta,
        child: &ParsedDirEntry,
    ) -> Result<(), FsError> {
        let mut ancestor = parent;
        let mut depth = 1;
        loop {
            if depth > ISO_MAX_DIR_DEPTH
                || ancestor.ino == child.ino
                || ancestor.extent_lba == child.extent_lba
            {
                return Err(FsError::Invalid);
            }
            let Some(link) = ancestor.parent.as_deref() else {
                break;
            };
            ancestor = &link.meta;
            depth += 1;
        }
        if ancestor.ino != ROOT_INO || ancestor.extent_lba != self.root_extent_lba {
            return Err(FsError::Invalid);
        }
        let (pos, dot) = self
            .read_dir_entry_at_offset(child.extent_lba, child.data_len, 0)?
            .ok_or(FsError::Invalid)?;
        if !dot.is_dot
            || dot.mode.file_type != FileType::Directory
            || dot.extent_lba != child.extent_lba
            || dot.data_len != child.data_len
        {
            return Err(FsError::Invalid);
        }
        let (_, up) = self
            .read_dir_entry_at_offset(child.extent_lba, child.data_len, pos)?
            .ok_or(FsError::Invalid)?;
        if !up.is_dotdot
            || up.mode.file_type != FileType::Directory
            || up.extent_lba != parent.extent_lba
            || up.data_len != parent.data_len
        {
            return Err(FsError::Invalid);
        }
        Ok(())
    }

    /// Locate a directory child matching `target_extent_lba` without parsing
    /// SUSP/CE fields on non-matching records (`directory_parent` fast path).
    fn find_dir_entry_by_extent_lba(
        &self,
        dir_extent_lba: u32,
        dir_data_len: u32,
        target_extent_lba: u32,
    ) -> Result<Option<ParsedDirEntry>, FsError> {
        let (dir_off, len) = self.validate_dir_extent(dir_extent_lba, dir_data_len)?;
        let mut sec_buf = alloc_zero_vec(ISO_BLOCK_SIZE)?;
        let mut ce_budget = SuspCeBudget::new();
        let mut sec_base = 0usize;

        while sec_base < len {
            let sec_bytes = (len - sec_base).min(ISO_BLOCK_SIZE);
            self.read_cached_bytes(dir_off + sec_base as u64, &mut sec_buf[..sec_bytes])?;
            let mut in_sec = 0usize;
            while in_sec < sec_bytes {
                let rec_len = sec_buf[in_sec] as usize;
                if rec_len == 0 {
                    break;
                }
                if rec_len < 33 || in_sec + rec_len > sec_bytes {
                    return Err(FsError::Invalid);
                }
                if (sec_buf[in_sec + 25] & ISO_FLAG_ASSOCIATED) != 0 {
                    in_sec += rec_len;
                    continue;
                }
                let rec = &sec_buf[in_sec..in_sec + rec_len];
                let id_len = rec[32] as usize;
                if 33 + id_len > rec_len || id_len == 0 {
                    return Err(FsError::Invalid);
                }
                let id_bytes = &rec[33..33 + id_len];
                if id_bytes != [0x00]
                    && id_bytes != [0x01]
                    && read_le_u32(rec, 2) == target_extent_lba
                {
                    let entry = self.parse_dir_record(
                        dir_extent_lba,
                        sec_base + in_sec,
                        rec,
                        Some(&mut ce_budget),
                    )?;
                    if entry.mode.file_type == FileType::Directory {
                        return Ok(Some(entry));
                    }
                }
                in_sec += rec_len;
            }
            sec_base += ISO_BLOCK_SIZE;
        }
        Ok(None)
    }

    fn require_dir<'a>(&self, inode: &'a Arc<dyn Inode>) -> Result<&'a Iso9660Inode, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let iso = inode
            .as_any()
            .downcast_ref::<Iso9660Inode>()
            .ok_or(FsError::Invalid)?;
        if iso.meta.mode.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        Ok(iso)
    }

    fn make_inode(self: &Arc<Self>, meta: Iso9660InodeMeta) -> Result<Arc<dyn Inode>, FsError> {
        let node = alloc_arc_vfs(|charge| Iso9660Inode {
            _charge: charge,
            fs: Arc::downgrade(self),
            meta,
        })?;
        Ok(node)
    }
}

impl FileSystem for Iso9660Fs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "iso9660"
    }

    fn supports_idmap(&self) -> bool {
        true
    }

    fn is_inherently_readonly(&self) -> bool {
        true
    }

    fn is_loop_backed(&self) -> bool {
        self.dev.dev_major() == block::LOOP_DEV_MAJOR
            || (self.dev.dev_major() == block::BLOCK_EXT_MAJOR
                && self
                    .dev
                    .parent_name()
                    .is_some_and(|p| p.starts_with("loop")))
    }

    fn visit_backing_block_devices(&self, visit: &mut dyn FnMut(&Arc<dyn block::BlockDevice>)) {
        visit(&self.dev);
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root_inode
            .lock()
            .as_ref()
            .expect("iso9660: root inode missing")
            .clone()
    }

    fn supports_file_handle_export(&self, _inode: &Arc<dyn Inode>) -> bool {
        true
    }

    fn encode_file_handle(
        &self,
        inode: &Arc<dyn Inode>,
    ) -> Result<Option<crate::traits::ExportHandleToken>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Ok(None);
        }
        let Some(iso) = inode.as_any().downcast_ref::<Iso9660Inode>() else {
            return Ok(None);
        };
        let meta = iso.meta.try_clone()?;
        let payload = alloc_arc_vfs(|charge| Iso9660ExportHandle {
            meta,
            _charge: charge,
        })?;
        Ok(Some(crate::traits::ExportHandleToken {
            inode_gen: 1,
            payload,
        }))
    }

    fn decode_file_handle(
        &self,
        ino: u64,
        token: &(dyn Any + Send + Sync),
    ) -> Result<Option<Arc<dyn Inode>>, FsError> {
        let Some(handle) = token.downcast_ref::<Iso9660ExportHandle>() else {
            return Ok(None);
        };
        let meta = &handle.meta;
        if meta.fs_id != self.fs_id || meta.ino != ino {
            return Ok(None);
        }
        if ino == ROOT_INO {
            return Ok(Some(self.root_inode()));
        }
        let fs = {
            let root = self.root_inode.lock();
            root.as_ref().and_then(|r| r.fs.upgrade())
        }
        .ok_or(FsError::Io)?;
        let cloned = meta.try_clone()?;
        fs.make_inode(cloned).map(Some)
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let dir = self.require_dir(parent)?;
        if name.is_empty() {
            return Err(FsError::NotFound);
        }
        if name == "." {
            return Ok(Arc::clone(parent));
        }
        let fs = dir.fs.upgrade().ok_or(FsError::Io)?;
        if name == ".." {
            if dir.meta.ino == ROOT_INO {
                return Ok(self.root_inode());
            }
            let link = dir.meta.parent.as_deref().ok_or(FsError::Invalid)?;
            if link.meta.ino == ROOT_INO {
                return Ok(self.root_inode());
            }
            return fs.make_inode(link.meta.try_clone()?);
        }

        let found = self
            .find_dir_entry_by_name(dir.meta.extent_lba, dir.meta.data_len, name)?
            .ok_or(FsError::NotFound)?;
        let parent = if found.mode.file_type == FileType::Directory {
            self.validate_dir_child(&dir.meta, &found)?;
            let meta = dir.meta.try_clone()?;
            Some(alloc_arc_vfs(|charge| DirParent {
                meta,
                _charge: charge,
            })?)
        } else {
            None
        };
        fs.make_inode(Iso9660InodeMeta {
            fs_id: self.fs_id,
            ino: found.ino,
            parent,
            extent_lba: found.extent_lba,
            data_len: found.data_len,
            mode: found.mode,
            nlink: found.nlink,
            uid: found.uid,
            gid: found.gid,
            mtime: found.mtime,
            symlink_target: found.symlink_target,
        })
    }

    fn directory_parent(&self, dir: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        let iso = self.require_dir(dir)?;
        if iso.meta.ino == ROOT_INO {
            return Ok(None);
        }
        let parent_inode = self.lookup(dir, "..")?;
        let parent_iso = self.require_dir(&parent_inode)?;
        let entry = self
            .find_dir_entry_by_extent_lba(
                parent_iso.meta.extent_lba,
                parent_iso.meta.data_len,
                iso.meta.extent_lba,
            )?
            .ok_or(FsError::NotFound)?;
        Ok(Some(DirectoryParent {
            inode: parent_inode,
            name: try_dirent_name(entry.name.as_str())?,
            attached: true,
        }))
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    #[allow(clippy::too_many_arguments)]
    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn symlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &str,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn link(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &Arc<dyn Inode>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn statfs(&self) -> Result<FsStat, FsError> {
        let id = self.fs_id;
        Ok(FsStat {
            f_type: i64::from(ISO9660_MAGIC),
            f_bsize: ISO_BLOCK_SIZE as i64,
            f_blocks: u64::from(self.volume_blocks),
            f_bfree: 0,
            f_bavail: 0,
            f_files: 0,
            f_ffree: 0,
            f_fsid: [id as i32, (id >> 32) as i32],
            f_namelen: MAX_NAME_LEN as i64,
            f_frsize: ISO_BLOCK_SIZE as i64,
            f_flags: 1, // ST_RDONLY
        })
    }

    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn shutdown_sync(&self) -> Result<(), FsError> {
        Ok(())
    }
}

impl Inode for Iso9660Inode {
    fn ino(&self) -> u64 {
        self.meta.ino
    }

    fn fs_id(&self) -> u64 {
        self.meta.fs_id
    }

    fn is_io_throttled(&self, _op: kernel_core::cgroup::IoDirection) -> bool {
        true
    }

    fn io_device_key(
        &self,
        _op: kernel_core::cgroup::IoDirection,
    ) -> kernel_core::cgroup::IoDeviceKey {
        self.fs
            .upgrade()
            .map(|fs| crate::traits::block_device_io_key(fs.dev.as_ref()))
            .unwrap_or(kernel_core::cgroup::IoDeviceKey::WILDCARD)
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let size = if let Some(ref target) = self.meta.symlink_target {
            target.len() as u64
        } else {
            u64::from(self.meta.data_len)
        };
        let ts = TimeSpec::new(self.meta.mtime, 0);
        Ok(Stat {
            dev: self.meta.fs_id,
            ino: self.meta.ino,
            mode: self.meta.mode,
            nlink: self.meta.nlink,
            uid: self.meta.uid,
            gid: self.meta.gid,
            rdev: 0,
            size,
            blksize: ISO_BLOCK_SIZE as u32,
            blocks: size.div_ceil(512),
            atime: ts,
            mtime: ts,
            ctime: ts,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() || flags.is_truncate() {
            return Err(FsError::ReadOnly);
        }
        let seekable = self.meta.mode.file_type == FileType::Regular;
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn is_dir(&self) -> bool {
        self.meta.mode.file_type == FileType::Directory
    }

    fn is_symlink(&self) -> bool {
        self.meta.mode.file_type == FileType::Symlink
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if self.meta.mode.file_type == FileType::Directory {
            return Err(FsError::IsDir);
        }
        if self.meta.mode.file_type == FileType::Symlink {
            let target = self
                .meta
                .symlink_target
                .as_deref()
                .ok_or(FsError::Invalid)?
                .as_bytes();
            let off = usize::try_from(offset).unwrap_or(usize::MAX);
            if off >= target.len() || buf.is_empty() {
                return Ok(0);
            }
            let take = (target.len() - off).min(buf.len());
            buf[..take].copy_from_slice(&target[off..off + take]);
            return Ok(take);
        }
        if self.meta.mode.file_type != FileType::Regular {
            return Err(FsError::Invalid);
        }
        let size = u64::from(self.meta.data_len);
        if offset >= size || buf.is_empty() {
            return Ok(0);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let to_read = (buf.len() as u64).min(size - offset) as usize;
        let abs_off = u64::from(self.meta.extent_lba)
            .checked_mul(ISO_BLOCK_SIZE as u64)
            .and_then(|base| base.checked_add(offset))
            .ok_or(FsError::Invalid)?;
        read_device_bytes(fs.dev.as_ref(), abs_off, &mut buf[..to_read])?;
        Ok(to_read)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::ReadOnly)
    }

    fn truncate(&self, _size: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if self.meta.mode.file_type != FileType::Directory {
            return Err(FsError::NotDir);
        }
        let fs = self.fs.upgrade().ok_or(FsError::Io)?;
        let Some((next_off, entry)) =
            fs.read_dir_entry_at_offset(self.meta.extent_lba, self.meta.data_len, offset)?
        else {
            return Ok(None);
        };
        Ok(Some((
            next_off,
            DirEntry {
                name: try_dirent_name(entry.name.as_str())?,
                ino: entry.ino,
                file_type: entry.mode.file_type,
            },
        )))
    }

    fn supports_dirent64_batch(&self) -> bool {
        self.meta.mode.file_type == FileType::Directory
    }

    fn supports_dirent64_leaf_fast(&self) -> bool {
        // ISO 9660 may perform synchronous block-device I/O on sector cache
        // misses and must never execute while holding the `FilesTable` leaf lock.
        false
    }

    fn readdir_dirent64_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        self.readdir_wire_batch(start_offset, dst, false)
    }

    fn readdir_dirent_legacy_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
    ) -> Option<Result<(usize, usize), FsError>> {
        self.readdir_wire_batch(start_offset, dst, true)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Iso9660Inode {
    fn readdir_wire_batch(
        &self,
        start_offset: usize,
        dst: &mut [core::mem::MaybeUninit<u8>],
        legacy: bool,
    ) -> Option<Result<(usize, usize), FsError>> {
        const HEADER_64: usize = kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET;
        const HEADER_LEGACY: usize = 18;
        const MIN_RECORD_LEN: usize = 24;

        if self.meta.mode.file_type != FileType::Directory {
            return Some(Err(FsError::NotDir));
        }
        let fs = match self.fs.upgrade() {
            Some(fs) => fs,
            None => return Some(Err(FsError::Io)),
        };
        let (dir_off, len) = match fs.validate_dir_extent(self.meta.extent_lba, self.meta.data_len)
        {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        if start_offset >= len {
            return Some(Ok((0, start_offset)));
        }
        let mut sec_buf = match alloc_zero_vec(ISO_BLOCK_SIZE) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        let mut loaded_sec: Option<usize> = None;
        let mut ce_budget = SuspCeBudget::new();
        let mut pos = start_offset;
        let mut committed_pos = start_offset;
        let mut written = 0usize;

        while pos < len {
            // Stop before parsing another entry (or burning CE budget) once
            // the remaining output buffer cannot fit even the smallest record.
            if written > 0 && dst.len().saturating_sub(written) < MIN_RECORD_LEN {
                break;
            }
            let sec_base = (pos / ISO_BLOCK_SIZE) * ISO_BLOCK_SIZE;
            let sec_bytes = (len - sec_base).min(ISO_BLOCK_SIZE);
            if loaded_sec != Some(sec_base) {
                match fs.read_cached_bytes(dir_off + sec_base as u64, &mut sec_buf[..sec_bytes]) {
                    Ok(()) => {}
                    Err(_) if written > 0 => break,
                    Err(e) => return Some(Err(e)),
                }
                loaded_sec = Some(sec_base);
            }
            let in_sec = pos - sec_base;
            let rec_len = sec_buf[in_sec] as usize;
            if rec_len == 0 {
                let next = sec_base + ISO_BLOCK_SIZE;
                if next <= pos || next >= len {
                    break;
                }
                pos = next;
                continue;
            }
            if rec_len < 33 || in_sec + rec_len > sec_bytes {
                if written > 0 {
                    break;
                }
                return Some(Err(FsError::Invalid));
            }
            if (sec_buf[in_sec + 25] & ISO_FLAG_ASSOCIATED) != 0 {
                pos += rec_len;
                continue;
            }
            let entry = match fs.parse_dir_record(
                self.meta.extent_lba,
                pos,
                &sec_buf[in_sec..in_sec + rec_len],
                Some(&mut ce_budget),
            ) {
                Ok(entry) => entry,
                Err(_) if written > 0 => break,
                Err(e) => return Some(Err(e)),
            };
            let next_pos = pos + rec_len;
            let Ok(next_cookie) = i64::try_from(next_pos) else {
                if written > 0 {
                    break;
                }
                return None;
            };
            let name_bytes = entry.name.as_bytes();
            let reclen = if legacy {
                let Some(raw) = HEADER_LEGACY
                    .checked_add(name_bytes.len())
                    .and_then(|v| v.checked_add(2))
                else {
                    if written > 0 {
                        break;
                    }
                    return Some(Err(FsError::Invalid));
                };
                (raw + 7) & !7
            } else {
                (HEADER_64 + name_bytes.len() + 1 + 7) & !7
            };
            if reclen > u16::MAX as usize {
                if written > 0 {
                    break;
                }
                return Some(Err(FsError::Invalid));
            }
            if written == 0 && reclen > dst.len() {
                return Some(Err(FsError::Invalid));
            }
            if written + reclen > dst.len() {
                break;
            }
            let d_type: u8 = match entry.mode.file_type {
                FileType::Regular => 8,
                FileType::Directory => 4,
                FileType::CharDevice => 2,
                FileType::BlockDevice => 6,
                FileType::Symlink => 10,
                FileType::Fifo => 1,
                FileType::Socket => 12,
            };
            // SAFETY: `written + reclen <= dst.len()` and every byte in
            // `[0..reclen)` is initialized before returning `written`.
            unsafe {
                let p = dst.as_mut_ptr().add(written).cast::<u8>();
                core::ptr::write_unaligned(p.add(reclen - 8).cast::<u64>(), 0u64);
                core::ptr::write_unaligned(p.cast::<u64>(), entry.ino);
                core::ptr::write_unaligned(p.add(8).cast::<i64>(), next_cookie);
                core::ptr::write_unaligned(p.add(16).cast::<u16>(), reclen as u16);
                if legacy {
                    let dp = p.add(HEADER_LEGACY);
                    // lint-repr-c-copy: allow (raw filename bytes)
                    core::ptr::copy_nonoverlapping(name_bytes.as_ptr(), dp, name_bytes.len());
                    dp.add(name_bytes.len()).write(0);
                    p.add(reclen - 1).write(d_type);
                } else {
                    p.add(18).write(d_type);
                    // lint-repr-c-copy: allow (raw filename bytes)
                    core::ptr::copy_nonoverlapping(
                        name_bytes.as_ptr(),
                        p.add(HEADER_64),
                        name_bytes.len(),
                    );
                }
            }
            written += reclen;
            pos = next_pos;
            committed_pos = next_pos;
        }
        Some(Ok((written, committed_pos)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use block::{Bio, BlockGeometry, DurabilityGuarantee};

    struct MemOpticalDisk {
        name: &'static str,
        sector_size: u32,
        data: Vec<u8>,
    }

    impl BlockDevice for MemOpticalDisk {
        fn name(&self) -> &str {
            self.name
        }
        fn sector_size(&self) -> u32 {
            self.sector_size
        }
        fn capacity_sectors(&self) -> u64 {
            (self.data.len() / self.sector_size as usize) as u64
        }
        fn geometry(&self) -> Result<BlockGeometry, BlockError> {
            BlockGeometry::from_logical(self.sector_size, self.capacity_sectors())
        }
        fn is_read_only(&self) -> bool {
            true
        }
        fn durability(&self) -> DurabilityGuarantee {
            DurabilityGuarantee::WriteThrough
        }
        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Err(BlockError::NotSupported));
            Err(BlockError::NotSupported)
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let ss = self.sector_size as usize;
            let off = (sector as usize)
                .checked_mul(ss)
                .ok_or(BlockError::Invalid)?;
            if off
                .checked_add(buf.len())
                .is_none_or(|e| e > self.data.len())
            {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&self.data[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, BlockError> {
            Err(BlockError::ReadOnly)
        }
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test ISO9660 image builder)
    fn make_dir_record(
        extent_lba: u32,
        data_len: u32,
        flags: u8,
        file_id: &[u8],
        su: &[u8],
    ) -> Vec<u8> {
        let pad = usize::from(file_id.len() % 2 == 0);
        let mut rec_len = 33 + file_id.len() + pad + su.len();
        if rec_len % 2 != 0 {
            rec_len += 1;
        }
        let mut out = alloc::vec![0u8; rec_len];
        out[0] = rec_len as u8;
        out[2..6].copy_from_slice(&extent_lba.to_le_bytes());
        out[6..10].copy_from_slice(&extent_lba.to_be_bytes());
        out[10..14].copy_from_slice(&data_len.to_le_bytes());
        out[14..18].copy_from_slice(&data_len.to_be_bytes());
        out[18..25].copy_from_slice(&[126, 12, 13, 10, 20, 30, 0]); // 2026-12-13 10:20:30 UTC
        out[25] = flags;
        out[28..30].copy_from_slice(&1u16.to_le_bytes());
        out[30..32].copy_from_slice(&1u16.to_be_bytes());
        out[32] = file_id.len() as u8;
        out[33..33 + file_id.len()].copy_from_slice(file_id);
        let su_off = 33 + file_id.len() + pad;
        out[su_off..su_off + su.len()].copy_from_slice(su);
        out
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn rr_nm(name: &str) -> Vec<u8> {
        let mut v = alloc::vec![b'N', b'M', (5 + name.len()) as u8, 1, 0];
        v.extend_from_slice(name.as_bytes());
        v
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn rr_px(mode: u32, nlink: u32, uid: u32, gid: u32) -> Vec<u8> {
        let mut v = alloc::vec![0u8; 36];
        v[0] = b'P';
        v[1] = b'X';
        v[2] = 36;
        v[3] = 1;
        v[4..8].copy_from_slice(&mode.to_le_bytes());
        v[12..16].copy_from_slice(&nlink.to_le_bytes());
        v[20..24].copy_from_slice(&uid.to_le_bytes());
        v[28..32].copy_from_slice(&gid.to_le_bytes());
        v
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn rr_sl(components: &[(u8, &[u8])]) -> Vec<u8> {
        let mut v = alloc::vec![b'S', b'L', 0, 1, 0];
        for &(flags, seg) in components {
            v.push(flags);
            v.push(seg.len() as u8);
            v.extend_from_slice(seg);
        }
        v[2] = v.len() as u8;
        v
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn build_pvd(total_blocks: u32, root_lba: u32, root_len: u32) -> [u8; 2048] {
        let mut vd = [0u8; 2048];
        vd[0] = 1;
        vd[1..6].copy_from_slice(b"CD001");
        vd[6] = 1;
        vd[80..84].copy_from_slice(&total_blocks.to_le_bytes());
        vd[84..88].copy_from_slice(&total_blocks.to_be_bytes());
        vd[128..130].copy_from_slice(&(ISO_BLOCK_SIZE as u16).to_le_bytes());
        vd[130..132].copy_from_slice(&(ISO_BLOCK_SIZE as u16).to_be_bytes());
        let root_rec = make_dir_record(root_lba, root_len, ISO_FLAG_DIRECTORY, &[0x00], &[]);
        vd[156..156 + root_rec.len()].copy_from_slice(&root_rec);
        vd
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test fixture)
    fn build_term() -> [u8; 2048] {
        let mut vd = [0u8; 2048];
        vd[0] = 255;
        vd[1..6].copy_from_slice(b"CD001");
        vd[6] = 1;
        vd
    }

    // lint-fallible-fn: INFALLIBLE-OK(hosted ISO fixture)
    fn directory_chain(depth: usize, first_parent: u32) -> Arc<dyn BlockDevice> {
        let blocks = 19 + depth;
        let mut data = alloc::vec![0; blocks * ISO_BLOCK_SIZE];
        data[16 * 2048..17 * 2048].copy_from_slice(&build_pvd(blocks as u32, 18, 2048));
        data[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        for level in 0..=depth {
            let lba = (18 + level) as u32;
            let parent = match level {
                0 => 18,
                1 => first_parent,
                _ => lba - 1,
            };
            let sp = [b'S', b'P', 7, 1, 0xBE, 0xEF, 0];
            let mut dir = make_dir_record(
                lba,
                2048,
                ISO_FLAG_DIRECTORY,
                &[0],
                if level == 0 { &sp } else { &[] },
            );
            dir.extend(make_dir_record(parent, 2048, ISO_FLAG_DIRECTORY, &[1], &[]));
            if level == 0 {
                // The Rock Ridge type overrides the ISO directory bit.
                dir.extend(make_dir_record(
                    19,
                    2048,
                    ISO_FLAG_DIRECTORY,
                    b"ALIAS",
                    &rr_px(S_IFREG | 0o444, 1, 1, 2),
                ));
                dir.extend(make_dir_record(20, 2048, 0, b"ONLY", &[]));
                let mut su = rr_px(S_IFLNK | 0o777, 1, 1, 2);
                su.extend(rr_nm("link"));
                su.extend(rr_sl(&[(0, b"target")]));
                dir.extend(make_dir_record(0, 0, 0, b"LINK", &su));
            }
            if level < depth {
                dir.extend(make_dir_record(
                    lba + 1,
                    2048,
                    ISO_FLAG_DIRECTORY,
                    b"NEXT",
                    &[],
                ));
            }
            if level > 0 {
                dir.extend(make_dir_record(lba, 2048, ISO_FLAG_DIRECTORY, b"SELF", &[]));
                dir.extend(make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, b"BACK", &[]));
            }
            let offset = (18 + level) * ISO_BLOCK_SIZE;
            data[offset..offset + dir.len()].copy_from_slice(&dir);
        }
        Arc::new(MemOpticalDisk {
            name: "isotree",
            sector_size: 2048,
            data,
        })
    }

    #[test]
    fn iso9660_rejects_cycles_and_skips_non_directory_extent_aliases() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // A self-parent and a two-directory cycle both invalidate descent.
        for bad_parent in [19, 20] {
            let fs = Iso9660Fs::mount(directory_chain(2, bad_parent)).unwrap();
            assert!(matches!(
                fs.lookup(&fs.root_inode(), "next"),
                Err(FsError::Invalid)
            ));
        }
        let fs = Iso9660Fs::mount(directory_chain(2, 18)).unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, "next").unwrap();
        let leaf = fs.lookup(&dir, "next").unwrap();
        assert!(!fs.lookup(&root, "alias").unwrap().is_dir());
        assert!(fs
            .find_dir_entry_by_extent_lba(18, 2048, 20)
            .unwrap()
            .is_none());
        assert_eq!(fs.directory_parent(&dir).unwrap().unwrap().name, "next");
        assert_eq!(
            fs.directory_parent(&leaf).unwrap().unwrap().inode.ino(),
            dir.ino()
        );
        for name in ["self", "back"] {
            assert!(matches!(fs.lookup(&leaf, name), Err(FsError::Invalid)));
        }
        let up = fs.lookup(&leaf, "..").unwrap();
        assert_eq!(up.ino(), dir.ino());
        assert_eq!(fs.lookup(&up, "..").unwrap().ino(), ROOT_INO);
        assert_eq!(fs.lookup(&root, "..").unwrap().ino(), ROOT_INO);
        assert!(fs.directory_parent(&root).unwrap().is_none());
    }

    #[test]
    fn iso9660_export_tokens_bind_mount_and_preserve_ancestry() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = Iso9660Fs::mount(directory_chain(2, 18)).unwrap();
        let other = Iso9660Fs::mount(directory_chain(2, 18)).unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, "next").unwrap();
        let leaf = fs.lookup(&dir, "next").unwrap();
        let parent_ino = dir.ino();
        drop(dir);
        for inode in [fs.lookup(&root, "link").unwrap(), leaf, root] {
            let ino = inode.ino();
            let token = fs.encode_file_handle(&inode).unwrap().unwrap();
            assert!(other.encode_file_handle(&inode).unwrap().is_none());
            drop(inode);
            let payload = token.payload.as_ref();
            assert!(other.decode_file_handle(ino, payload).unwrap().is_none());
            assert!(fs.decode_file_handle(ino + 1, payload).unwrap().is_none());
            let decoded = fs.decode_file_handle(ino, payload).unwrap().unwrap();
            drop(token);
            assert_eq!((decoded.fs_id(), decoded.ino()), (fs.fs_id(), ino));
            if decoded.is_symlink() {
                let mut buf = [0; 6];
                assert_eq!(decoded.read_at(0, &mut buf), Ok(6));
                assert_eq!(&buf, b"target");
            } else if ino != ROOT_INO {
                let up = fs.lookup(&decoded, "..").unwrap();
                assert_eq!(up.ino(), parent_ino);
                assert_eq!(fs.lookup(&up, "..").unwrap().ino(), ROOT_INO);
            }
        }
    }

    #[test]
    fn iso9660_vfs_admission_reclaims_sectors_and_charges_handles() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        crate::cache::drop_caches();
        let heap = || mm::heap_class_snapshot(HeapClass::Vfs);
        let before = heap();
        {
            let fs = Iso9660Fs::mount(directory_chain(2, 18)).unwrap();
            let root = fs.root_inode();
            let mounted = heap();
            assert!(mounted.committed_bytes > before.committed_bytes);
            let link = fs.lookup(&root, "link").unwrap();
            let cached = heap();
            assert!(cached.committed_bytes >= mounted.committed_bytes + ISO_BLOCK_SIZE);
            let token = fs.encode_file_handle(&link).unwrap().unwrap();
            assert!(heap().committed_bytes > cached.committed_bytes);
            drop(token);
            assert_eq!(heap(), cached);

            // Scoped refusal and busy caches must leave these charges alone.
            let limit = HeapAdmissionError::ClassLimit;
            assert_eq!(reclaim_iso_caches(limit, HeapClass::Pipe, 0, None), 0);
            assert_eq!(
                reclaim_iso_caches(
                    HeapAdmissionError::OwnerLimit,
                    HeapClass::Vfs,
                    usize::MAX,
                    None
                ),
                0
            );
            {
                let _busy = fs.sector_cache.lru.lock();
                assert_eq!(reclaim_iso_caches(limit, HeapClass::Vfs, 0, None), 0);
            }
            assert_eq!(heap(), cached);
            assert_eq!(reclaim_iso_caches(limit, HeapClass::Vfs, 0, None), 1);
            assert!(heap().committed_bytes > mounted.committed_bytes);
            drop(link);
            assert_eq!(heap(), mounted);

            // Refill the sector cache and check the explicit VFS flush path.
            drop(fs.lookup(&root, "link").unwrap());
            assert!(heap().committed_bytes >= mounted.committed_bytes + ISO_BLOCK_SIZE);
            crate::cache::drop_caches();
            assert!(fs.sector_cache.lru.lock().entries.is_empty());
            assert_eq!(heap(), mounted);
        }
        assert_eq!(heap(), before);
    }

    #[test]
    fn iso9660_heap_pressure_retries_then_fails_without_leaking() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = Iso9660Fs::mount(directory_chain(2, 18)).unwrap();
        let root = fs.root_inode();
        let dir = fs.lookup(&root, "next").unwrap();
        let heap = || mm::heap_class_snapshot(HeapClass::Vfs);
        let cached = heap();
        // This request can only succeed after the registered shrinker runs.
        let pin = mm::try_reserve_heap(
            HeapClass::Vfs,
            cached.capacity_bytes - cached.committed_bytes - cached.reserved_bytes + 1,
        )
        .unwrap();
        assert!(fs.sector_cache.lru.lock().entries.is_empty());
        let rest = heap();
        let full = mm::try_reserve_heap(
            HeapClass::Vfs,
            rest.capacity_bytes - rest.committed_bytes - rest.reserved_bytes,
        )
        .unwrap();
        let pinned = heap();
        assert!(matches!(fs.encode_file_handle(&dir), Err(FsError::NoMem)));
        assert!(matches!(fs.lookup(&root, "link"), Err(FsError::NoMem)));
        assert!(matches!(
            Iso9660Fs::mount(directory_chain(2, 18)),
            Err(FsError::NoMem)
        ));
        assert_eq!(heap(), pinned);
        drop(full);
        drop(pin);
        assert!(fs.lookup(&root, "link").unwrap().is_symlink());
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn iso9660_bounds_directory_depth_and_drops_parents_iteratively() {
        extern crate std;
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                mm::heap_admission::set_scale_for_host_test(self.0);
            }
        }
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _restore = Restore(mm::admission_scale());
        mm::heap_admission::set_scale_for_host_test(8);
        let before = mm::heap_class_snapshot(HeapClass::Vfs);
        let fs = Iso9660Fs::mount(directory_chain(ISO_MAX_DIR_DEPTH + 1, 18)).unwrap();
        let mut dir = fs.root_inode();
        for _ in 0..ISO_MAX_DIR_DEPTH {
            dir = fs.lookup(&dir, "next").unwrap();
        }
        assert!(matches!(fs.lookup(&dir, "next"), Err(FsError::Invalid)));
        drop(fs);
        std::thread::Builder::new()
            .stack_size(32 * 1024)
            .spawn(move || drop(dir))
            .unwrap()
            // lint-fallible: INFALLIBLE-OK(hosted JoinHandle wait)
            .join()
            .unwrap();
        assert_eq!(mm::heap_class_snapshot(HeapClass::Vfs), before);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn iso9660_rock_ridge_dirs_files_symlinks_and_2048b_sectors() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let total_blocks = 24u32;
        let mut img = alloc::vec![0u8; (total_blocks as usize) * ISO_BLOCK_SIZE];
        // Sector 16: PVD, Sector 17: Terminator, Sector 18: Root dir, Sector 19: Subdir `live`,
        // Sector 20: File payload (`hello-rock-ridge.txt`)
        let pvd = build_pvd(total_blocks, 18, ISO_BLOCK_SIZE as u32);
        img[16 * 2048..17 * 2048].copy_from_slice(&pvd);
        img[17 * 2048..18 * 2048].copy_from_slice(&build_term());

        let payload = b"Nilix Phase 3 ISO9660 Rock Ridge payload on 2048-byte optical sectors!\n";
        img[20 * 2048..20 * 2048 + payload.len()].copy_from_slice(payload);

        // Root dir (sector 18) with SP + PX (0750, 42:43) + `live` subdirectory
        let mut root_dot_su = alloc::vec![b'S', b'P', 7, 1, 0xBE, 0xEF, 0];
        root_dot_su.extend_from_slice(&rr_px(S_IFDIR | 0o750, 3, 42, 43));
        let mut root_dir = Vec::new();
        root_dir.extend_from_slice(&make_dir_record(
            18,
            2048,
            ISO_FLAG_DIRECTORY,
            &[0x00],
            &root_dot_su,
        ));
        root_dir.extend_from_slice(&make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        let mut live_su = rr_nm("live");
        live_su.extend_from_slice(&rr_px(S_IFDIR | 0o755, 2, 0, 0));
        root_dir.extend_from_slice(&make_dir_record(
            19,
            2048,
            ISO_FLAG_DIRECTORY,
            b"LIVE",
            &live_su,
        ));
        img[18 * 2048..18 * 2048 + root_dir.len()].copy_from_slice(&root_dir);

        // Subdir `live` (sector 19) with long Rock Ridge file + symlink + split UTF-8 NM file
        let mut sub_dir = Vec::new();
        sub_dir.extend_from_slice(&make_dir_record(19, 2048, ISO_FLAG_DIRECTORY, &[0x00], &[]));
        sub_dir.extend_from_slice(&make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        let mut file_su = rr_nm("nilix-rock-ridge-long-filename.txt");
        file_su.extend_from_slice(&rr_px(S_IFREG | 0o644, 1, 1000, 1000));
        sub_dir.extend_from_slice(&make_dir_record(
            20,
            payload.len() as u32,
            0,
            b"NILIX_RO.TXT;1",
            &file_su,
        ));
        let mut sym_su = rr_nm("latest.txt");
        sym_su.extend_from_slice(&rr_px(S_IFLNK | 0o777, 1, 0, 0));
        sym_su.extend_from_slice(&rr_sl(&[(0, b"nilix-rock-ridge-long-filename.txt")]));
        sub_dir.extend_from_slice(&make_dir_record(0, 0, 0, b"LATEST.TXT;1", &sym_su));
        // Split 2-byte UTF-8 'é' (0xC3, 0xA9) across two continued NM entries ("caf\xc3" + "\xa9.txt")
        let mut utf8_su = Vec::new();
        let part1 = b"caf\xC3";
        let part2 = b"\xA9.txt";
        utf8_su.extend_from_slice(&[b'N', b'M', (5 + part1.len()) as u8, 1, 0x01]);
        utf8_su.extend_from_slice(part1);
        utf8_su.extend_from_slice(&[b'N', b'M', (5 + part2.len()) as u8, 1, 0x00]);
        utf8_su.extend_from_slice(part2);
        utf8_su.extend_from_slice(&rr_px(S_IFREG | 0o644, 1, 0, 0));
        sub_dir.extend_from_slice(&make_dir_record(
            20,
            payload.len() as u32,
            0,
            b"CAFE.TXT;1",
            &utf8_su,
        ));
        img[19 * 2048..19 * 2048 + sub_dir.len()].copy_from_slice(&sub_dir);

        let dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_test0",
            sector_size: 2048,
            data: img,
        });
        let fs = Iso9660Fs::mount(dev).expect("mount iso9660");
        assert_eq!(fs.fs_type(), "iso9660");
        assert!(fs.is_inherently_readonly());
        let stfs = fs.statfs().expect("statfs");
        assert_eq!(stfs.f_type, i64::from(ISO9660_MAGIC));
        assert_eq!(stfs.f_bsize, 2048);

        let root = fs.root_inode();
        let root_st = root.stat().expect("root stat");
        assert_eq!(
            (root_st.mode.perm, root_st.nlink, root_st.uid, root_st.gid),
            (0o750, 3, 42, 43)
        );
        let live = fs.lookup(&root, "live").expect("lookup live");
        assert!(live.is_dir());
        let walked_root = fs.lookup(&live, "..").expect("lookup ..");
        let walked_st = walked_root.stat().expect("walked root stat");
        assert_eq!(
            (
                walked_st.mode.perm,
                walked_st.nlink,
                walked_st.uid,
                walked_st.gid
            ),
            (0o750, 3, 42, 43)
        );
        let parent_info = fs
            .directory_parent(&live)
            .expect("dir parent")
            .expect("some");
        assert_eq!(parent_info.name, "live");
        assert_eq!(parent_info.inode.ino(), root.ino());

        // Byte-offset cookie readdir over `live`
        let mut names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = live.readdir(off).expect("readdir") {
            assert!(next > off);
            names.push(ent.name);
            off = next;
        }
        assert_eq!(
            names,
            alloc::vec![
                ".",
                "..",
                "nilix-rock-ridge-long-filename.txt",
                "latest.txt",
                "café.txt"
            ]
        );

        let utf8_file = fs.lookup(&live, "café.txt").expect("split UTF-8 NM lookup");
        assert_eq!(utf8_file.stat().expect("stat").size, payload.len() as u64);

        let file = fs
            .lookup(&live, "nilix-rock-ridge-long-filename.txt")
            .expect("lookup rock ridge file");
        let st = file.stat().expect("stat");
        assert_eq!(st.size, payload.len() as u64);
        assert_eq!((st.uid, st.gid), (1000, 1000));
        let mut buf = alloc::vec![0u8; payload.len()];
        assert_eq!(file.read_at(0, &mut buf).expect("read"), payload.len());
        assert_eq!(&buf[..], payload);
        assert_eq!(file.write_at(0, b"x"), Err(FsError::ReadOnly));

        let sym = fs.lookup(&live, "latest.txt").expect("lookup symlink");
        assert!(sym.is_symlink());
        let mut link_buf = [0u8; 64];
        let link_len = sym.read_at(0, &mut link_buf).expect("readlink");
        assert_eq!(&link_buf[..link_len], b"nilix-rock-ridge-long-filename.txt");
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn iso9660_joliet_utf16be_fallback_on_512b_sectors() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let total_blocks = 24u32;
        let mut img = alloc::vec![0u8; (total_blocks as usize) * ISO_BLOCK_SIZE];
        // Sector 16: PVD (no Rock Ridge), Sector 17: Joliet SVD, Sector 18: Terminator
        img[16 * 2048..17 * 2048].copy_from_slice(&build_pvd(total_blocks, 19, 2048));
        let mut svd = build_pvd(total_blocks, 20, 2048);
        svd[0] = 2; // SVD
        svd[88..91].copy_from_slice(&[0x25, 0x2F, 0x45]); // Joliet UCS-2 Level 3
        img[17 * 2048..18 * 2048].copy_from_slice(&svd);
        img[18 * 2048..19 * 2048].copy_from_slice(&build_term());

        // PVD root (sector 19) with SUSP `SP` + non-RRIP `ER` must still fall back to Joliet.
        let mut non_rr_su = alloc::vec![b'S', b'P', 7, 1, 0xBE, 0xEF, 0];
        non_rr_su.extend_from_slice(&[b'E', b'R', 13, 1, 5, 0, 0, 1, b'O', b'T', b'H', b'E', b'R']);
        let mut pvd_root = Vec::new();
        pvd_root.extend_from_slice(&make_dir_record(
            19,
            2048,
            ISO_FLAG_DIRECTORY,
            &[0x00],
            &non_rr_su,
        ));
        pvd_root.extend_from_slice(&make_dir_record(19, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        img[19 * 2048..19 * 2048 + pvd_root.len()].copy_from_slice(&pvd_root);

        // Joliet root (sector 20) with associated record (skipped) + real `Joliet-File.txt;1`
        let assoc_payload = b"assoc-bad";
        let payload = b"joliet ok";
        img[22 * 2048..22 * 2048 + assoc_payload.len()].copy_from_slice(assoc_payload);
        img[21 * 2048..21 * 2048 + payload.len()].copy_from_slice(payload);
        let jname_utf16: Vec<u8> = "Joliet-File.txt;1"
            .encode_utf16()
            .flat_map(|u| u.to_be_bytes())
            .collect();
        let mut j_root = Vec::new();
        j_root.extend_from_slice(&make_dir_record(20, 2048, ISO_FLAG_DIRECTORY, &[0x00], &[]));
        j_root.extend_from_slice(&make_dir_record(20, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        j_root.extend_from_slice(&make_dir_record(
            22,
            assoc_payload.len() as u32,
            ISO_FLAG_ASSOCIATED,
            &jname_utf16,
            &[],
        ));
        j_root.extend_from_slice(&make_dir_record(
            21,
            payload.len() as u32,
            0,
            &jname_utf16,
            &[],
        ));
        img[20 * 2048..20 * 2048 + j_root.len()].copy_from_slice(&j_root);

        let dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "vd_iso_512",
            sector_size: 512,
            data: img,
        });
        let fs = Iso9660Fs::mount(dev).expect("mount joliet iso9660");
        let root = fs.root_inode();
        let mut j_names = Vec::new();
        let mut off = 0usize;
        while let Some((next, ent)) = root.readdir(off).expect("readdir") {
            j_names.push(ent.name);
            off = next;
        }
        assert_eq!(j_names, alloc::vec![".", "..", "Joliet-File.txt"]);
        let f = fs.lookup(&root, "Joliet-File.txt").expect("joliet file");
        let mut out = [0u8; 9];
        assert_eq!(f.read_at(0, &mut out).expect("read"), 9);
        assert_eq!(&out, payload);
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test)
    fn iso9660_rejects_corrupt_pvd_and_oob_extents() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // Missing CD001 signature
        let bad_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad0",
            sector_size: 2048,
            data: alloc::vec![0u8; 20 * 2048],
        });
        assert_eq!(Iso9660Fs::mount(bad_dev).err(), Some(FsError::Invalid));

        // Valid PVD header but root directory extent points out of bounds
        let mut img = alloc::vec![0u8; 20 * 2048];
        img[16 * 2048..17 * 2048].copy_from_slice(&build_pvd(20, 99, 2048));
        img[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        let oob_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad1",
            sector_size: 2048,
            data: img,
        });
        assert_eq!(Iso9660Fs::mount(oob_dev).err(), Some(FsError::Invalid));

        // Non-zero extended attribute length (`rec[1] == 1`) on root record rejected.
        let mut ear_img = alloc::vec![0u8; 20 * 2048];
        let mut pvd_ear = build_pvd(20, 18, 2048);
        pvd_ear[156 + 1] = 1;
        ear_img[16 * 2048..17 * 2048].copy_from_slice(&pvd_ear);
        ear_img[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        let ear_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad2",
            sector_size: 2048,
            data: ear_img,
        });
        assert_eq!(Iso9660Fs::mount(ear_dev).err(), Some(FsError::NotSupported));

        // Interleaved file (`rec[26] != 0`) rejected on lookup.
        let mut il_img = alloc::vec![0u8; 20 * 2048];
        il_img[16 * 2048..17 * 2048].copy_from_slice(&build_pvd(20, 18, 2048));
        il_img[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        let mut il_root = Vec::new();
        il_root.extend_from_slice(&make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, &[0x00], &[]));
        il_root.extend_from_slice(&make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        let mut bad_file = make_dir_record(19, 16, 0, b"IL.TXT;1", &[]);
        bad_file[26] = 1; // non-zero file unit size (interleaved)
        il_root.extend_from_slice(&bad_file);
        il_img[18 * 2048..18 * 2048 + il_root.len()].copy_from_slice(&il_root);
        let il_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad3",
            sector_size: 2048,
            data: il_img,
        });
        let il_fs = Iso9660Fs::mount(il_dev).expect("mount");
        let il_root_ino = il_fs.root_inode();
        assert_eq!(
            il_fs.lookup(&il_root_ino, "il.txt").err(),
            Some(FsError::NotSupported)
        );

        // Multi-volume set (`vol_set_size = 2`) rejected at mount.
        let mut mv_img = alloc::vec![0u8; 20 * 2048];
        let mut mv_pvd = build_pvd(20, 18, 2048);
        mv_pvd[120..122].copy_from_slice(&2u16.to_le_bytes());
        mv_pvd[124..126].copy_from_slice(&2u16.to_le_bytes());
        mv_img[16 * 2048..17 * 2048].copy_from_slice(&mv_pvd);
        mv_img[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        let mv_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad4",
            sector_size: 2048,
            data: mv_img,
        });
        assert_eq!(Iso9660Fs::mount(mv_dev).err(), Some(FsError::NotSupported));

        // Unterminated Rock Ridge `NM` continuation (`nm_flags = 0x01`) rejected.
        let mut trunc_img = alloc::vec![0u8; 20 * 2048];
        trunc_img[16 * 2048..17 * 2048].copy_from_slice(&build_pvd(20, 18, 2048));
        trunc_img[17 * 2048..18 * 2048].copy_from_slice(&build_term());
        let mut trunc_root = Vec::new();
        trunc_root.extend_from_slice(&make_dir_record(
            18,
            2048,
            ISO_FLAG_DIRECTORY,
            &[0x00],
            &rr_px(S_IFDIR | 0o755, 2, 0, 0),
        ));
        trunc_root.extend_from_slice(&make_dir_record(18, 2048, ISO_FLAG_DIRECTORY, &[0x01], &[]));
        let trunc_nm = [b'N', b'M', 9, 1, 0x01, b'p', b'a', b'r', b't'];
        trunc_root.extend_from_slice(&make_dir_record(19, 0, 0, b"PART.TXT;1", &trunc_nm));
        trunc_img[18 * 2048..18 * 2048 + trunc_root.len()].copy_from_slice(&trunc_root);
        let trunc_dev: Arc<dyn BlockDevice> = Arc::new(MemOpticalDisk {
            name: "sr_bad5",
            sector_size: 2048,
            data: trunc_img,
        });
        let trunc_fs = Iso9660Fs::mount(trunc_dev).expect("mount");
        let trunc_root_ino = trunc_fs.root_inode();
        assert_eq!(
            trunc_fs.lookup(&trunc_root_ino, "part").err(),
            Some(FsError::Invalid)
        );
    }

    #[test]
    // lint-fallible-fn: INFALLIBLE-OK(hosted unit test for #466 vfs-otherfs-18)
    fn crafted_iso_ce_storm_is_bounded_by_ce_budget_name_filter_and_sector_cache() {
        let _lock = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct CountingOpticalDisk {
            name: &'static str,
            data: Vec<u8>,
            reads: Arc<AtomicUsize>,
        }

        impl BlockDevice for CountingOpticalDisk {
            fn name(&self) -> &str {
                self.name
            }
            fn sector_size(&self) -> u32 {
                ISO_BLOCK_SIZE as u32
            }
            fn capacity_sectors(&self) -> u64 {
                (self.data.len() / ISO_BLOCK_SIZE) as u64
            }
            fn geometry(&self) -> Result<BlockGeometry, BlockError> {
                BlockGeometry::from_logical(ISO_BLOCK_SIZE as u32, self.capacity_sectors())
            }
            fn is_read_only(&self) -> bool {
                true
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::WriteThrough
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Err(BlockError::NotSupported));
                Err(BlockError::NotSupported)
            }
            fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                self.reads.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (test read counter)
                let off = (sector as usize)
                    .checked_mul(ISO_BLOCK_SIZE)
                    .ok_or(BlockError::Invalid)?;
                if off
                    .checked_add(buf.len())
                    .is_none_or(|e| e > self.data.len())
                {
                    return Err(BlockError::Invalid);
                }
                buf.copy_from_slice(&self.data[off..off + buf.len()]);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, _buf: &[u8]) -> Result<usize, BlockError> {
                Err(BlockError::ReadOnly)
            }
        }

        // lint-fallible-fn: INFALLIBLE-OK(hosted unit test Rock Ridge CE builder)
        fn rr_ce(block: u32, offset: u32, len: u32) -> Vec<u8> {
            let mut out = alloc::vec![0u8; 28];
            out[0] = b'C';
            out[1] = b'E';
            out[2] = 28;
            out[3] = 1;
            out[4..8].copy_from_slice(&block.to_le_bytes());
            out[8..12].copy_from_slice(&block.to_be_bytes());
            out[12..16].copy_from_slice(&offset.to_le_bytes());
            out[16..20].copy_from_slice(&offset.to_be_bytes());
            out[20..24].copy_from_slice(&len.to_le_bytes());
            out[24..28].copy_from_slice(&len.to_be_bytes());
            out
        }

        // Case 1: 32-sector directory where each sector holds 20 records
        // (640 records total), each carrying an inline `NM` PLUS a `CE` entry
        // pointing to a shared 8-sector chain (would be 5,120 CE reads without
        // NameOnly fast path). Plus 1 matching record whose `PX` lives in CE.
        const DIR_SECTORS: usize = 32;
        const DIR_START_LBA: u32 = 18;
        const CE_CHAIN_START_LBA: u32 = DIR_START_LBA + DIR_SECTORS as u32;
        const TOTAL_SECTORS: usize = (CE_CHAIN_START_LBA as usize) + 10;

        let mut img = alloc::vec![0u8; TOTAL_SECTORS * ISO_BLOCK_SIZE];
        img[16 * ISO_BLOCK_SIZE..17 * ISO_BLOCK_SIZE].copy_from_slice(&build_pvd(
            TOTAL_SECTORS as u32,
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
        ));
        img[17 * ISO_BLOCK_SIZE..18 * ISO_BLOCK_SIZE].copy_from_slice(&build_term());

        // Populate 8-link CE chain at CE_CHAIN_START_LBA..+8, ending with PX.
        for link in 0..8u32 {
            let lba = CE_CHAIN_START_LBA + link;
            let off = (lba as usize) * ISO_BLOCK_SIZE;
            if link < 7 {
                let next = rr_ce(CE_CHAIN_START_LBA + link + 1, 0, ISO_BLOCK_SIZE as u32);
                img[off..off + next.len()].copy_from_slice(&next);
            } else {
                let px = rr_px(S_IFREG | 0o440, 1, 42, 43);
                img[off..off + px.len()].copy_from_slice(&px);
            }
        }

        let mut sec0 = Vec::new();
        sec0.extend_from_slice(&make_dir_record(
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
            ISO_FLAG_DIRECTORY,
            &[0x00],
            &rr_px(S_IFDIR | 0o755, 2, 0, 0),
        ));
        sec0.extend_from_slice(&make_dir_record(
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
            ISO_FLAG_DIRECTORY,
            &[0x01],
            &[],
        ));
        // One valid record with inline NM + PX inside the 8-link CE chain.
        let mut target_su = rr_nm("target_via_ce");
        target_su.extend_from_slice(&rr_ce(CE_CHAIN_START_LBA, 0, ISO_BLOCK_SIZE as u32));
        sec0.extend_from_slice(&make_dir_record(
            CE_CHAIN_START_LBA + 8,
            0,
            0,
            b"TARGET.TXT;1",
            &target_su,
        ));
        img[(DIR_START_LBA as usize) * ISO_BLOCK_SIZE
            ..(DIR_START_LBA as usize) * ISO_BLOCK_SIZE + sec0.len()]
            .copy_from_slice(&sec0);

        for s in 1..DIR_SECTORS {
            let mut sec_data = Vec::new();
            for r in 0..20usize {
                let mut su = rr_nm("file_entry");
                su.extend_from_slice(&rr_ce(CE_CHAIN_START_LBA, 0, ISO_BLOCK_SIZE as u32));
                let rec = make_dir_record(CE_CHAIN_START_LBA + 8, 0, 0, b"F.TXT;1", &su);
                assert!(sec_data.len() + rec.len() <= ISO_BLOCK_SIZE, "r={}", r);
                sec_data.extend_from_slice(&rec);
            }
            let off = ((DIR_START_LBA as usize) + s) * ISO_BLOCK_SIZE;
            img[off..off + sec_data.len()].copy_from_slice(&sec_data);
        }

        let reads = Arc::new(AtomicUsize::new(0));
        let dev: Arc<dyn BlockDevice> = Arc::new(CountingOpticalDisk {
            name: "sr_ce_storm1",
            data: img,
            reads: Arc::clone(&reads),
        });
        let fs = Iso9660Fs::mount(dev).expect("mount");
        let root = fs.root_inode();

        // Failed lookup must skip CE chains on inline-NM records: <= 32 reads!
        reads.store(0, Ordering::SeqCst);
        assert_eq!(
            fs.lookup(&root, "missing_name").err(),
            Some(FsError::NotFound)
        );
        let first_miss_reads = reads.load(Ordering::SeqCst);
        assert!(
            first_miss_reads <= DIR_SECTORS,
            "failed lookup with inline NM must not follow CE chains (reads={})",
            first_miss_reads
        );

        // Repeating the failed lookup hits the 32-slot sector cache: 0 device reads!
        reads.store(0, Ordering::SeqCst);
        assert_eq!(
            fs.lookup(&root, "missing_name_2").err(),
            Some(FsError::NotFound)
        );
        assert_eq!(
            reads.load(Ordering::SeqCst),
            0,
            "second lookup of 32-sector directory must be served entirely from sector cache"
        );

        // Matching lookup still follows CE to parse full Rock Ridge PX metadata!
        let matched = fs
            .lookup(&root, "target_via_ce")
            .expect("matching entry with PX in CE chain must resolve");
        let st = matched.stat().expect("stat");
        assert_eq!(st.uid, 42);
        assert_eq!(st.gid, 43);
        assert_eq!(st.mode.perm, 0o440);

        // Case 2: Records with NO inline NM, each pointing to a 4-sector CE
        // chain (8 KiB per record). Without MAX_DIR_SCAN_CE_BYTES (256 KiB),
        // 200 records would consume 1.6 MiB of CE data; with the budget, lookup
        // fails closed with FsError::Invalid once cumulative CE bytes exceed
        // 256 KiB and shared CE sectors are cached on first read.
        let mut storm_img = alloc::vec![0u8; TOTAL_SECTORS * ISO_BLOCK_SIZE];
        storm_img[16 * ISO_BLOCK_SIZE..17 * ISO_BLOCK_SIZE].copy_from_slice(&build_pvd(
            TOTAL_SECTORS as u32,
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
        ));
        storm_img[17 * ISO_BLOCK_SIZE..18 * ISO_BLOCK_SIZE].copy_from_slice(&build_term());

        // 4-link CE chain without NM (forces NameOnly to follow CE until budget trips).
        for link in 0..4u32 {
            let lba = CE_CHAIN_START_LBA + link;
            let off = (lba as usize) * ISO_BLOCK_SIZE;
            if link < 3 {
                let next = rr_ce(CE_CHAIN_START_LBA + link + 1, 0, ISO_BLOCK_SIZE as u32);
                storm_img[off..off + next.len()].copy_from_slice(&next);
            } else {
                let px = rr_px(S_IFREG | 0o444, 1, 0, 0);
                storm_img[off..off + px.len()].copy_from_slice(&px);
            }
        }

        let mut storm_sec0 = Vec::new();
        storm_sec0.extend_from_slice(&make_dir_record(
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
            ISO_FLAG_DIRECTORY,
            &[0x00],
            &rr_px(S_IFDIR | 0o755, 2, 0, 0),
        ));
        storm_sec0.extend_from_slice(&make_dir_record(
            DIR_START_LBA,
            (DIR_SECTORS * ISO_BLOCK_SIZE) as u32,
            ISO_FLAG_DIRECTORY,
            &[0x01],
            &[],
        ));
        storm_img[(DIR_START_LBA as usize) * ISO_BLOCK_SIZE
            ..(DIR_START_LBA as usize) * ISO_BLOCK_SIZE + storm_sec0.len()]
            .copy_from_slice(&storm_sec0);

        for s in 1..DIR_SECTORS {
            let mut sec_data = Vec::new();
            for _ in 0..20usize {
                let su = rr_ce(CE_CHAIN_START_LBA, 0, ISO_BLOCK_SIZE as u32);
                let rec = make_dir_record(CE_CHAIN_START_LBA + 8, 0, 0, b"F.TXT;1", &su);
                sec_data.extend_from_slice(&rec);
            }
            let off = ((DIR_START_LBA as usize) + s) * ISO_BLOCK_SIZE;
            storm_img[off..off + sec_data.len()].copy_from_slice(&sec_data);
        }

        let storm_reads = Arc::new(AtomicUsize::new(0));
        let storm_dev: Arc<dyn BlockDevice> = Arc::new(CountingOpticalDisk {
            name: "sr_ce_storm2",
            data: storm_img,
            reads: Arc::clone(&storm_reads),
        });
        let storm_fs = Iso9660Fs::mount(storm_dev).expect("mount storm");
        let storm_root = storm_fs.root_inode();

        storm_reads.store(0, Ordering::SeqCst);
        assert_eq!(
            storm_fs.lookup(&storm_root, "missing_storm").err(),
            Some(FsError::Invalid),
            "directory exceeding MAX_DIR_SCAN_CE_BYTES must fail closed with Invalid"
        );
        // 32 records * 8 KiB = 256 KiB hits budget on sector 2 (~3 dir sectors + 4 cached CE sectors = 7 reads)!
        let total_storm_reads = storm_reads.load(Ordering::SeqCst);
        assert!(
            total_storm_reads <= 16,
            "CE budget + sector cache must bound device reads tightly (got {})",
            total_storm_reads
        );
    }
}
