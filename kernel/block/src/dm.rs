//! Device-Mapper Virtual Block Devices (`dm-linear`, `dm-crypt`, `dm-zero`, `dm-error`)
//!
//! Provides Linux-compatible virtual block targets implementing [`BlockDevice`]:
//! - **`DmTargetKind::Linear`**: Maps a contiguous logical sector range onto a
//!   backing [`BlockDevice`] starting at `physical_start_sector` (supports
//!   concatenating multiple backing devices / partitions into one logical volume).
//! - **`DmTargetKind::Crypt`**: Sector-tweaked stream encryption (`dm-crypt`
//!   ESSIV-style per-sector keystream derived from a 256-bit key + 64-bit sector
//!   IV) layered transparently over a backing [`BlockDevice`].
//! - **`DmTargetKind::Zero`**: Reads return all zeroes; writes are discarded.
//! - **`DmTargetKind::Error`**: All reads and writes fail closed with `BlockError::Io`.
//!
//! All target tables are validated at construction time (contiguous logical
//! sector mapping, sector-size compatibility, no target overflow) and cross-target
//! I/O requests are split cleanly at segment boundaries.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use mm::{AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

use crate::{Bio, BioOp, BlockDevice, BlockError, DurabilityGuarantee, DEFAULT_SECTOR_SIZE};

/// Linux device-mapper major number (`253` / dynamic DM major).
pub const DM_DEV_MAJOR: u32 = 253;

/// Maximum targets in a single device-mapper table.
pub const DM_MAX_TARGETS: usize = 64;

/// A single device-mapper target behavior.
pub enum DmTargetKind {
    /// Linear mapping to `target` starting at `start_sector`.
    Linear {
        target: Arc<dyn BlockDevice>,
        start_sector: u64,
    },
    /// Sector-tweaked encrypted mapping to `target` starting at `start_sector`.
    Crypt {
        target: Arc<dyn BlockDevice>,
        start_sector: u64,
        key: [u8; 32],
        iv_offset: u64,
    },
    /// Reads return zeroes; writes succeed as no-ops.
    Zero,
    /// All I/O returns `BlockError::Io`.
    Error,
}

impl Drop for DmTargetKind {
    fn drop(&mut self) {
        if let DmTargetKind::Crypt { key, .. } = self {
            // Volatile-zeroize dm-crypt key material before deallocation.
            for byte in key.iter_mut() {
                unsafe { core::ptr::write_volatile(byte, 0) };
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// One contiguous segment in a device-mapper mapping table.
pub struct DmTableEntry {
    pub logical_start: u64,
    pub sector_count: u64,
    pub kind: DmTargetKind,
}

/// Validated device-mapper mapping table snapshot.
struct DmTable {
    sector_size: u32,
    total_sectors: u64,
    read_only: bool,
    entries: Vec<DmTableEntry>,
    /// Pre-expanded AES-128-XTS key schedules aligned 1:1 with `entries`
    /// (`Some` for `Crypt` targets, `None` for others), wiped on `Drop`.
    schedules: Vec<Option<Aes128XtsSchedule>>,
    /// Active I/O requests executing against this table generation. Incremented
    /// under `DmDevice::state.read()` before releasing the lock and decremented
    /// by `DmInflightGuard::drop`, allowing suspend/reload to drain without
    /// starving on the `RwLock`.
    inflight: AtomicUsize,
}

impl Drop for DmTable {
    fn drop(&mut self) {
        for entry in &self.entries {
            if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                &entry.kind
            {
                if let Some(part) = target.as_partition_device() {
                    part.dec_open_holders();
                }
            }
        }
    }
}

impl DmTable {
    fn try_new(
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<Arc<Self>, BlockError> {
        if entries.is_empty()
            || entries.len() > DM_MAX_TARGETS
            || sector_size < DEFAULT_SECTOR_SIZE
            || !sector_size.is_power_of_two()
        {
            return Err(BlockError::Invalid);
        }

        let mut schedules = Vec::new();
        schedules
            .try_reserve_exact(entries.len())
            .map_err(|_| BlockError::NoMem)?;

        let mut expected_logical = 0u64;
        let mut any_ro = read_only;
        let mut acquired_parts = 0usize;
        for (idx, entry) in entries.iter().enumerate() {
            if entry.sector_count == 0 || entry.logical_start != expected_logical {
                for prev in &entries[..acquired_parts] {
                    if let DmTargetKind::Linear { target, .. }
                    | DmTargetKind::Crypt { target, .. } = &prev.kind
                    {
                        if let Some(part) = target.as_partition_device() {
                            part.dec_open_holders();
                        }
                    }
                }
                return Err(BlockError::Invalid);
            }
            let Some(next_logical) = expected_logical.checked_add(entry.sector_count) else {
                for prev in &entries[..acquired_parts] {
                    if let DmTargetKind::Linear { target, .. }
                    | DmTargetKind::Crypt { target, .. } = &prev.kind
                    {
                        if let Some(part) = target.as_partition_device() {
                            part.dec_open_holders();
                        }
                    }
                }
                return Err(BlockError::Invalid);
            };
            expected_logical = next_logical;
            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                }
                | DmTargetKind::Crypt {
                    target,
                    start_sector,
                    ..
                } => {
                    let phys_end = start_sector.checked_add(entry.sector_count);
                    if target.sector_size() != sector_size
                        || phys_end.is_none_or(|e| e > target.capacity_sectors())
                    {
                        for prev in &entries[..acquired_parts] {
                            if let DmTargetKind::Linear { target, .. }
                            | DmTargetKind::Crypt { target, .. } = &prev.kind
                            {
                                if let Some(part) = target.as_partition_device() {
                                    part.dec_open_holders();
                                }
                            }
                        }
                        return Err(BlockError::Invalid);
                    }
                    if let Some(part) = target.as_partition_device() {
                        if let Err(err) = part.inc_open_holders() {
                            for prev in &entries[..acquired_parts] {
                                if let DmTargetKind::Linear { target, .. }
                                | DmTargetKind::Crypt { target, .. } = &prev.kind
                                {
                                    if let Some(p) = target.as_partition_device() {
                                        p.dec_open_holders();
                                    }
                                }
                            }
                            return Err(err);
                        }
                    }
                    if target.is_read_only() {
                        any_ro = true;
                    }
                }
                DmTargetKind::Zero | DmTargetKind::Error => {}
            }
            let sched = match &entry.kind {
                DmTargetKind::Crypt { key, .. } => Some(Aes128XtsSchedule::new(key)),
                _ => None,
            };
            schedules.push(sched);
            acquired_parts = idx + 1;
        }

        let table = Self {
            sector_size,
            total_sectors: expected_logical,
            read_only: any_ro,
            entries,
            schedules,
            inflight: AtomicUsize::new(0),
        };
        Arc::try_new(table).map_err(|_| BlockError::NoMem)
    }

    fn find_entry_idx(&self, logical_sector: u64) -> Option<usize> {
        self.entries.iter().position(|e| {
            logical_sector >= e.logical_start
                && logical_sector < e.logical_start.saturating_add(e.sector_count)
        })
    }

    fn validate_io(&self, sector: u64, byte_len: usize) -> Result<u64, BlockError> {
        let ssz = self.sector_size as usize;
        if byte_len == 0 || (byte_len % ssz) != 0 {
            return Err(BlockError::Invalid);
        }
        let sectors = (byte_len / ssz) as u64;
        let end = sector.checked_add(sectors).ok_or(BlockError::Invalid)?;
        if end > self.total_sectors {
            return Err(BlockError::Invalid);
        }
        Ok(sectors)
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let total_req_sectors = self.validate_io(sector, buf.len())?;
        let ssz = self.sector_size as usize;
        let mut cur_sector = sector;
        let mut done_sectors = 0u64;

        while done_sectors < total_req_sectors {
            let entry_idx = self.find_entry_idx(cur_sector).ok_or(BlockError::Invalid)?;
            let entry = &self.entries[entry_idx];
            let offset_in_entry = cur_sector - entry.logical_start;
            let avail = entry.sector_count - offset_in_entry;
            let chunk_sectors = (total_req_sectors - done_sectors).min(avail);
            let byte_start = (done_sectors as usize) * ssz;
            let byte_end = byte_start + (chunk_sectors as usize) * ssz;
            let slice = &mut buf[byte_start..byte_end];

            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    target.read_sync(start_sector + offset_in_entry, slice)?;
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    iv_offset,
                    ..
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    let sched = self.schedules[entry_idx]
                        .as_ref()
                        .ok_or(BlockError::Invalid)?;
                    target.read_sync(start_sector + offset_in_entry, slice)?;
                    for s in 0..chunk_sectors {
                        let s_off = (s as usize) * ssz;
                        let iv = iv_offset.wrapping_add(cur_sector.wrapping_add(s));
                        sched.decrypt_sector(iv, &mut slice[s_off..s_off + ssz]);
                    }
                }
                DmTargetKind::Zero => {
                    slice.fill(0);
                }
                DmTargetKind::Error => {
                    return Err(BlockError::Io);
                }
            }

            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(buf.len())
    }

    /// Pre-encrypt any `Crypt` segments covering `sector..sector + buf.len()/ssz`
    /// into an admitted scratch buffer without holding `DmDevice::rmw_lock`.
    /// Returns `Ok(None)` when the write spans only non-`Crypt` targets.
    fn pre_encrypt_write(
        &self,
        sector: u64,
        buf: &[u8],
    ) -> Result<Option<AdmittedVec<u8>>, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = self.validate_io(sector, buf.len())?;
        let ssz = self.sector_size as usize;

        let mut has_crypt = false;
        let mut scan_sector = sector;
        let mut scan_done = 0u64;
        while scan_done < total_req_sectors {
            let entry_idx = self
                .find_entry_idx(scan_sector)
                .ok_or(BlockError::Invalid)?;
            let entry = &self.entries[entry_idx];
            if matches!(entry.kind, DmTargetKind::Crypt { .. }) {
                has_crypt = true;
                break;
            }
            let offset_in_entry = scan_sector - entry.logical_start;
            let chunk_sectors =
                (total_req_sectors - scan_done).min(entry.sector_count - offset_in_entry);
            scan_sector += chunk_sectors;
            scan_done += chunk_sectors;
        }
        if !has_crypt {
            return Ok(None);
        }

        let mut enc = AdmittedVec::try_copy_from_slice(HeapClass::BlockingIo, buf)
            .map_err(|_| BlockError::NoMem)?;
        let mut cur_sector = sector;
        let mut done_sectors = 0u64;
        while done_sectors < total_req_sectors {
            let entry_idx = self.find_entry_idx(cur_sector).ok_or(BlockError::Invalid)?;
            let entry = &self.entries[entry_idx];
            let offset_in_entry = cur_sector - entry.logical_start;
            let avail = entry.sector_count - offset_in_entry;
            let chunk_sectors = (total_req_sectors - done_sectors).min(avail);
            let byte_start = (done_sectors as usize) * ssz;
            let byte_end = byte_start + (chunk_sectors as usize) * ssz;
            if let DmTargetKind::Crypt { iv_offset, .. } = &entry.kind {
                let sched = self.schedules[entry_idx]
                    .as_ref()
                    .ok_or(BlockError::Invalid)?;
                let slice = &mut enc.as_mut_slice()[byte_start..byte_end];
                for s in 0..chunk_sectors {
                    let s_off = (s as usize) * ssz;
                    let iv = iv_offset.wrapping_add(cur_sector.wrapping_add(s));
                    sched.encrypt_sector(iv, &mut slice[s_off..s_off + ssz]);
                }
            }
            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(Some(enc))
    }

    /// Submit a write whose `Crypt` segments have already been encrypted into
    /// `payload` (matching `buf` for non-`Crypt` segments).
    fn write_sync_preencrypted(&self, sector: u64, payload: &[u8]) -> Result<usize, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = self.validate_io(sector, payload.len())?;
        let ssz = self.sector_size as usize;
        let mut cur_sector = sector;
        let mut done_sectors = 0u64;

        while done_sectors < total_req_sectors {
            let entry_idx = self.find_entry_idx(cur_sector).ok_or(BlockError::Invalid)?;
            let entry = &self.entries[entry_idx];
            let offset_in_entry = cur_sector - entry.logical_start;
            let avail = entry.sector_count - offset_in_entry;
            let chunk_sectors = (total_req_sectors - done_sectors).min(avail);
            let byte_start = (done_sectors as usize) * ssz;
            let byte_end = byte_start + (chunk_sectors as usize) * ssz;
            let slice = &payload[byte_start..byte_end];

            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                }
                | DmTargetKind::Crypt {
                    target,
                    start_sector,
                    ..
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    target.write_sync(start_sector + offset_in_entry, slice)?;
                }
                DmTargetKind::Zero => {}
                DmTargetKind::Error => {
                    return Err(BlockError::Io);
                }
            }

            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(payload.len())
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let mut pre_enc = self.pre_encrypt_write(sector, buf)?;
        let res = self
            .write_sync_preencrypted(sector, pre_enc.as_ref().map_or(buf, |enc| enc.as_slice()));
        if let Some(ref mut enc) = pre_enc {
            zeroize_stack(enc.as_mut_slice());
        }
        res
    }

    fn flush(&self) -> Result<(), BlockError> {
        for entry in &self.entries {
            match &entry.kind {
                DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => {
                    target.flush()?;
                }
                DmTargetKind::Zero => {}
                DmTargetKind::Error => return Err(BlockError::Io),
            }
        }
        Ok(())
    }

    /// Snapshot target specs in Linux 512-byte sector units for `DM_TABLE_STATUS`.
    /// When `want_table` is true (`DM_STATUS_TABLE_FLAG`), emits table configuration
    /// parameters; when false, emits runtime status (`STATUSTYPE_INFO`, empty for
    /// linear/crypt/zero/error per Linux device-mapper).
    fn specs_512(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        let factor = (self.sector_size / DEFAULT_SECTOR_SIZE) as u64;
        let mut out = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let (target_type, params) = match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => (
                    "linear",
                    if want_table {
                        format!(
                            "/dev/{} {}",
                            target.name(),
                            start_sector.saturating_mul(factor)
                        )
                    } else {
                        String::new()
                    },
                ),
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    iv_offset,
                    ..
                } => (
                    "crypt",
                    if want_table {
                        format!(
                            "nilix-chacha20-plain 0000000000000000000000000000000000000000000000000000000000000000 {} /dev/{} {}",
                            iv_offset,
                            target.name(),
                            start_sector.saturating_mul(factor)
                        )
                    } else {
                        String::new()
                    },
                ),
                DmTargetKind::Zero => ("zero", String::new()),
                DmTargetKind::Error => ("error", String::new()),
            };
            out.push(DmTargetSpecInfo {
                sector_start_512: entry.logical_start.saturating_mul(factor),
                length_512: entry.sector_count.saturating_mul(factor),
                target_type,
                params,
            });
        }
        out
    }
}

/// Active target record in Linux 512-byte sector units for `DM_TABLE_STATUS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmTargetSpecInfo {
    pub sector_start_512: u64,
    pub length_512: u64,
    pub target_type: &'static str,
    pub params: String,
}

struct DmTableState {
    active: Option<Arc<DmTable>>,
    inactive: Option<Arc<DmTable>>,
    suspended: bool,
    /// True while a live table reload drains old-generation in-flight I/O
    /// before publishing `inactive` as `active`. Incoming I/O spins briefly
    /// outside `state.read()` without failing with `Suspended`/`Busy`.
    draining: bool,
}

/// RAII guard pinning one in-flight I/O against a specific `DmTable` generation.
struct DmInflightGuard {
    table: Arc<DmTable>,
}

impl Drop for DmInflightGuard {
    fn drop(&mut self) {
        self.table.inflight.fetch_sub(1, Ordering::Release);
    }
}

struct DmHolderGate {
    open_holders: u32,
    mount_holders: u32,
    removing: bool,
}

/// Device-mapper virtual block device with atomic live table reload (`active`/`inactive`).
pub struct DmDevice {
    name: String,
    minor: Option<u32>,
    state: RwLock<DmTableState>,
    /// Serializes suspend/resume/live-reload/removal transitions on this device
    /// outside `GLOBAL_DM_REGISTRY` and outside `state.write()` while draining.
    transition_lock: Mutex<()>,
    /// Serializes partial-sector byte RMW writes and final write submission
    /// without blocking concurrent `Crypt` full-sector encryption.
    rmw_lock: Mutex<()>,
    /// Atomic holder admission and removal gate preventing concurrent open/mount
    /// claims once device removal begins and blocking sector-size changes while mounted.
    holder_gate: Mutex<DmHolderGate>,
}

// ============================================================================
// IEEE 1619 AES-128-XTS Sector Encryption (constant-time bitsliced, zero heap)
// ============================================================================

#[cfg(test)]
#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
];

#[cfg(test)]
#[rustfmt::skip]
const AES_INV_SBOX: [u8; 256] = [
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
];

const AES_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// Branchless multiplication by `x` in GF(2^8) modulo `x^8 + x^4 + x^3 + x + 1`.
#[inline(always)]
fn gf_xtime(a: u8) -> u8 {
    let mask = ((a as i8) >> 7) as u8;
    (a << 1) ^ (0x1b & mask)
}

/// Bit-parallel squaring in GF(2^8) across 64 bytes simultaneously (8 bit-planes).
#[inline(always)]
fn bs_gf256_sq(a: [u64; 8]) -> [u64; 8] {
    [
        a[0] ^ a[4] ^ a[6],
        a[4] ^ a[6] ^ a[7],
        a[1] ^ a[5],
        a[4] ^ a[5] ^ a[6] ^ a[7],
        a[2] ^ a[4] ^ a[7],
        a[5] ^ a[6],
        a[3] ^ a[5],
        a[6] ^ a[7],
    ]
}

/// Bit-parallel multiplication in GF(2^8) across 64 bytes simultaneously.
#[inline(always)]
fn bs_gf256_mul(a: [u64; 8], b: [u64; 8]) -> [u64; 8] {
    let mut p = [0u64; 15];
    let mut i = 0;
    while i < 8 {
        let ai = a[i];
        let mut j = 0;
        while j < 8 {
            p[i + j] ^= ai & b[j];
            j += 1;
        }
        i += 1;
    }
    [
        p[0] ^ p[8] ^ p[12] ^ p[13],
        p[1] ^ p[8] ^ p[9] ^ p[12] ^ p[14],
        p[2] ^ p[9] ^ p[10] ^ p[13],
        p[3] ^ p[8] ^ p[10] ^ p[11] ^ p[12] ^ p[13] ^ p[14],
        p[4] ^ p[8] ^ p[9] ^ p[11] ^ p[14],
        p[5] ^ p[9] ^ p[10] ^ p[12],
        p[6] ^ p[10] ^ p[11] ^ p[13],
        p[7] ^ p[11] ^ p[12] ^ p[14],
    ]
}

/// Constant-time GF(2^8) multiplicative inverse (`x^254`, with `0 -> 0`) across 64 bytes.
#[inline(always)]
fn bs_gf256_inv(x: [u64; 8]) -> [u64; 8] {
    let x2 = bs_gf256_sq(x);
    let x3 = bs_gf256_mul(x2, x);
    let x6 = bs_gf256_sq(x3);
    let x12 = bs_gf256_sq(x6);
    let x15 = bs_gf256_mul(x12, x3);
    let x30 = bs_gf256_sq(x15);
    let x60 = bs_gf256_sq(x30);
    let x120 = bs_gf256_sq(x60);
    let x240 = bs_gf256_sq(x120);
    let x252 = bs_gf256_mul(x240, x12);
    bs_gf256_mul(x252, x2)
}

/// Constant-time bitsliced AES SubBytes across 64 bytes (zero table lookups).
#[inline(always)]
fn bs_sub_bytes(x: [u64; 8]) -> [u64; 8] {
    let y = bs_gf256_inv(x);
    [
        !(y[0] ^ y[4] ^ y[5] ^ y[6] ^ y[7]),
        !(y[1] ^ y[5] ^ y[6] ^ y[7] ^ y[0]),
        y[2] ^ y[6] ^ y[7] ^ y[0] ^ y[1],
        y[3] ^ y[7] ^ y[0] ^ y[1] ^ y[2],
        y[4] ^ y[0] ^ y[1] ^ y[2] ^ y[3],
        !(y[5] ^ y[1] ^ y[2] ^ y[3] ^ y[4]),
        !(y[6] ^ y[2] ^ y[3] ^ y[4] ^ y[5]),
        y[7] ^ y[3] ^ y[4] ^ y[5] ^ y[6],
    ]
}

/// Constant-time bitsliced AES InvSubBytes across 64 bytes (zero table lookups).
#[inline(always)]
fn bs_inv_sub_bytes(s: [u64; 8]) -> [u64; 8] {
    let y = [
        !(s[2] ^ s[5] ^ s[7]),
        s[3] ^ s[6] ^ s[0],
        !(s[4] ^ s[7] ^ s[1]),
        s[5] ^ s[0] ^ s[2],
        s[6] ^ s[1] ^ s[3],
        s[7] ^ s[2] ^ s[4],
        s[0] ^ s[3] ^ s[5],
        s[1] ^ s[4] ^ s[6],
    ];
    bs_gf256_inv(y)
}

/// Pack 64 bytes (4 AES blocks) into 8 bit-planes (`planes[bit]` bit `lane`).
#[inline(always)]
fn bs_pack_64(bytes: &[u8; 64]) -> [u64; 8] {
    let mut planes = [0u64; 8];
    let mut lane = 0usize;
    while lane < 64 {
        let b = bytes[lane] as u64;
        planes[0] |= (b & 1) << lane;
        planes[1] |= ((b >> 1) & 1) << lane;
        planes[2] |= ((b >> 2) & 1) << lane;
        planes[3] |= ((b >> 3) & 1) << lane;
        planes[4] |= ((b >> 4) & 1) << lane;
        planes[5] |= ((b >> 5) & 1) << lane;
        planes[6] |= ((b >> 6) & 1) << lane;
        planes[7] |= ((b >> 7) & 1) << lane;
        lane += 1;
    }
    planes
}

/// Unpack 8 bit-planes back into 64 bytes (4 AES blocks).
#[inline(always)]
fn bs_unpack_64(planes: [u64; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut lane = 0usize;
    while lane < 64 {
        let b = ((planes[0] >> lane) & 1)
            | (((planes[1] >> lane) & 1) << 1)
            | (((planes[2] >> lane) & 1) << 2)
            | (((planes[3] >> lane) & 1) << 3)
            | (((planes[4] >> lane) & 1) << 4)
            | (((planes[5] >> lane) & 1) << 5)
            | (((planes[6] >> lane) & 1) << 6)
            | (((planes[7] >> lane) & 1) << 7);
        out[lane] = b as u8;
        lane += 1;
    }
    out
}

/// Constant-time AES S-box applied to 4 bytes (used during key expansion).
#[inline]
fn ct_sub_word(w: [u8; 4]) -> [u8; 4] {
    let mut tmp = [0u8; 64];
    tmp[0..4].copy_from_slice(&w);
    let out = bs_unpack_64(bs_sub_bytes(bs_pack_64(&tmp)));
    [out[0], out[1], out[2], out[3]]
}

#[inline(always)]
fn mix_columns_block(s: &mut [u8; 16]) {
    for c in 0..4 {
        let i = c * 4;
        let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
        let t = a0 ^ a1 ^ a2 ^ a3;
        s[i] ^= t ^ gf_xtime(a0 ^ a1);
        s[i + 1] ^= t ^ gf_xtime(a1 ^ a2);
        s[i + 2] ^= t ^ gf_xtime(a2 ^ a3);
        s[i + 3] ^= t ^ gf_xtime(a3 ^ a0);
    }
}

/// Fast constant-time InvMixColumns using Rijndael xtime pre-processing
/// (`[5, 0, 4, 0]` followed by regular `MixColumns` = `[14, 11, 13, 9]`).
#[inline(always)]
fn inv_mix_columns_block(s: &mut [u8; 16]) {
    for c in 0..4 {
        let i = c * 4;
        let (mut a0, mut a1, mut a2, mut a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
        let u = gf_xtime(gf_xtime(a0 ^ a2));
        let v = gf_xtime(gf_xtime(a1 ^ a3));
        a0 ^= u;
        a1 ^= v;
        a2 ^= u;
        a3 ^= v;
        let t = a0 ^ a1 ^ a2 ^ a3;
        s[i] = a0 ^ t ^ gf_xtime(a0 ^ a1);
        s[i + 1] = a1 ^ t ^ gf_xtime(a1 ^ a2);
        s[i + 2] = a2 ^ t ^ gf_xtime(a2 ^ a3);
        s[i + 3] = a3 ^ t ^ gf_xtime(a3 ^ a0);
    }
}

fn aes128_expand_key(key: &[u8; 16]) -> [[u8; 16]; 11] {
    let mut rk = [[0u8; 16]; 11];
    rk[0] = *key;
    for r in 1..=10 {
        let prev = rk[r - 1];
        let mut t = ct_sub_word([prev[13], prev[14], prev[15], prev[12]]);
        t[0] ^= AES_RCON[r - 1];
        for i in 0..4 {
            t[i] ^= prev[i];
            rk[r][i] = t[i];
        }
        for col in 1..4 {
            let off = col * 4;
            for i in 0..4 {
                rk[r][off + i] = rk[r][off - 4 + i] ^ prev[off + i];
            }
        }
    }
    rk
}

/// Constant-time single-block AES-128 encryption (used for XTS initial tweak
/// and tail blocks when sector size is not a multiple of 64 bytes).
fn aes128_encrypt_block(rk: &[[u8; 16]; 11], s: [u8; 16]) -> [u8; 16] {
    let mut blocks = [[0u8; 16]; 4];
    blocks[0] = s;
    aes128_encrypt_4blocks(rk, &mut blocks);
    blocks[0]
}

/// Constant-time single-block AES-128 decryption.
fn aes128_decrypt_block(rk: &[[u8; 16]; 11], s: [u8; 16]) -> [u8; 16] {
    let mut blocks = [[0u8; 16]; 4];
    blocks[0] = s;
    aes128_decrypt_4blocks(rk, &mut blocks);
    blocks[0]
}

/// Constant-time 4-block parallel bitsliced AES-128 encryption (64 bytes/call).
fn aes128_encrypt_4blocks(rk: &[[u8; 16]; 11], blocks: &mut [[u8; 16]; 4]) {
    for blk in blocks.iter_mut() {
        for i in 0..16 {
            blk[i] ^= rk[0][i];
        }
    }
    for round in 1..=10 {
        let mut flat = [0u8; 64];
        for b in 0..4 {
            flat[b * 16..(b + 1) * 16].copy_from_slice(&blocks[b]);
        }
        let sub = bs_unpack_64(bs_sub_bytes(bs_pack_64(&flat)));
        for b in 0..4 {
            let s = &sub[b * 16..(b + 1) * 16];
            // ShiftRows
            let mut st = [
                s[0], s[5], s[10], s[15], s[4], s[9], s[14], s[3], s[8], s[13], s[2], s[7], s[12],
                s[1], s[6], s[11],
            ];
            if round < 10 {
                mix_columns_block(&mut st);
            }
            for i in 0..16 {
                st[i] ^= rk[round][i];
            }
            blocks[b] = st;
        }
    }
}

/// Constant-time 4-block parallel bitsliced AES-128 decryption (64 bytes/call).
fn aes128_decrypt_4blocks(rk: &[[u8; 16]; 11], blocks: &mut [[u8; 16]; 4]) {
    for blk in blocks.iter_mut() {
        for i in 0..16 {
            blk[i] ^= rk[10][i];
        }
    }
    for round in (0..10).rev() {
        let mut flat = [0u8; 64];
        for b in 0..4 {
            let s = &blocks[b];
            // InvShiftRows
            let dst = &mut flat[b * 16..(b + 1) * 16];
            dst.copy_from_slice(&[
                s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12],
                s[9], s[6], s[3],
            ]);
        }
        let sub = bs_unpack_64(bs_inv_sub_bytes(bs_pack_64(&flat)));
        for b in 0..4 {
            let mut st = [0u8; 16];
            st.copy_from_slice(&sub[b * 16..(b + 1) * 16]);
            for i in 0..16 {
                st[i] ^= rk[round][i];
            }
            if round > 0 {
                inv_mix_columns_block(&mut st);
            }
            blocks[b] = st;
        }
    }
}

/// Pre-expanded AES-128-XTS key schedules cached inside [`DmTable`] and
/// volatile-zeroized on [`Drop`].
struct Aes128XtsSchedule {
    rk1: [[u8; 16]; 11],
    rk2: [[u8; 16]; 11],
}

impl Aes128XtsSchedule {
    fn new(key: &[u8; 32]) -> Self {
        let mut k1 = [0u8; 16];
        let mut k2 = [0u8; 16];
        k1.copy_from_slice(&key[0..16]);
        k2.copy_from_slice(&key[16..32]);
        let rk1 = aes128_expand_key(&k1);
        let rk2 = aes128_expand_key(&k2);
        zeroize_stack(&mut k1);
        zeroize_stack(&mut k2);
        Self { rk1, rk2 }
    }

    fn crypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8], encrypt: bool) {
        let mut tweak_in = [0u8; 16];
        tweak_in[0..8].copy_from_slice(&sector_iv.to_le_bytes());
        let mut tweak = aes128_encrypt_block(&self.rk2, tweak_in);

        let mut chunks = sector_buf.chunks_exact_mut(64);
        for chunk64 in &mut chunks {
            let mut tweaks = [[0u8; 16]; 4];
            let mut blocks = [[0u8; 16]; 4];
            for b in 0..4 {
                tweaks[b] = tweak;
                let off = b * 16;
                for i in 0..16 {
                    blocks[b][i] = chunk64[off + i] ^ tweaks[b][i];
                }
                xts_mul_alpha(&mut tweak);
            }
            if encrypt {
                aes128_encrypt_4blocks(&self.rk1, &mut blocks);
            } else {
                aes128_decrypt_4blocks(&self.rk1, &mut blocks);
            }
            for b in 0..4 {
                let off = b * 16;
                for i in 0..16 {
                    chunk64[off + i] = blocks[b][i] ^ tweaks[b][i];
                }
            }
        }

        for chunk16 in chunks.into_remainder().chunks_exact_mut(16) {
            let mut blk = [0u8; 16];
            for i in 0..16 {
                blk[i] = chunk16[i] ^ tweak[i];
            }
            blk = if encrypt {
                aes128_encrypt_block(&self.rk1, blk)
            } else {
                aes128_decrypt_block(&self.rk1, blk)
            };
            for i in 0..16 {
                chunk16[i] = blk[i] ^ tweak[i];
            }
            xts_mul_alpha(&mut tweak);
        }

        zeroize_stack(&mut tweak);
    }

    #[inline]
    fn encrypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8]) {
        self.crypt_sector(sector_iv, sector_buf, true);
    }

    #[inline]
    fn decrypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8]) {
        self.crypt_sector(sector_iv, sector_buf, false);
    }
}

impl Drop for Aes128XtsSchedule {
    fn drop(&mut self) {
        for round in self.rk1.iter_mut() {
            zeroize_stack(round);
        }
        for round in self.rk2.iter_mut() {
            zeroize_stack(round);
        }
    }
}

#[inline]
fn xts_mul_alpha(t: &mut [u8; 16]) {
    let carry = ((t[15] as i8) >> 7) as u8;
    for i in (1..16).rev() {
        t[i] = (t[i] << 1) | (t[i - 1] >> 7);
    }
    t[0] <<= 1;
    t[0] ^= 0x87 & carry;
}

#[inline]
fn zeroize_stack(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

fn xts_crypt_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8], encrypt: bool) {
    let sched = Aes128XtsSchedule::new(key);
    sched.crypt_sector(sector_iv, sector_buf, encrypt);
}

/// Encrypt one disk sector in-place using IEEE 1619 AES-128-XTS (`key[0..16]` =
/// data key, `key[16..32]` = tweak key, `sector_iv` = 64-bit tweak unit number).
pub fn crypt_encrypt_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8]) {
    xts_crypt_sector(key, sector_iv, sector_buf, true);
}

/// Decrypt one disk sector in-place using IEEE 1619 AES-128-XTS.
pub fn crypt_decrypt_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8]) {
    xts_crypt_sector(key, sector_iv, sector_buf, false);
}

/// Global graph serialization lock preventing concurrent `stage_inactive_table`
/// calls on distinct `DmDevice` instances from forming an AB-BA cycle.
static DM_GRAPH_LOCK: Mutex<()> = Mutex::new(());

impl DmDevice {
    /// Construct an empty device-mapper block device (used by `DM_DEV_CREATE` so
    /// one persistent `Arc<DmDevice>` survives all subsequent `DM_TABLE_LOAD` +
    /// `DM_DEV_SUSPEND` resume swaps) with an explicit Linux DM minor number.
    pub fn try_new_empty_with_minor(name: &str, minor: u32) -> Result<Arc<Self>, BlockError> {
        if name.is_empty() {
            return Err(BlockError::Invalid);
        }
        let mut owned_name = String::new();
        owned_name
            .try_reserve(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);

        Arc::try_new(Self {
            name: owned_name,
            minor: Some(minor),
            state: RwLock::new(DmTableState {
                active: None,
                inactive: None,
                suspended: false,
                draining: false,
            }),
            transition_lock: Mutex::new(()),
            rmw_lock: Mutex::new(()),
            holder_gate: Mutex::new(DmHolderGate {
                open_holders: 0,
                mount_holders: 0,
                removing: false,
            }),
        })
        .map_err(|_| BlockError::NoMem)
    }

    /// Construct an empty device-mapper block device without a fixed minor override.
    pub fn try_new_empty(name: &str) -> Result<Arc<Self>, BlockError> {
        if name.is_empty() {
            return Err(BlockError::Invalid);
        }
        let mut owned_name = String::new();
        owned_name
            .try_reserve(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);

        Arc::try_new(Self {
            name: owned_name,
            minor: None,
            state: RwLock::new(DmTableState {
                active: None,
                inactive: None,
                suspended: false,
                draining: false,
            }),
            transition_lock: Mutex::new(()),
            rmw_lock: Mutex::new(()),
            holder_gate: Mutex::new(DmHolderGate {
                open_holders: 0,
                mount_holders: 0,
                removing: false,
            }),
        })
        .map_err(|_| BlockError::NoMem)
    }

    /// Construct a validated device-mapper virtual device with an immediately active table.
    pub fn try_new(
        name: &str,
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<Arc<Self>, BlockError> {
        if name.is_empty() {
            return Err(BlockError::Invalid);
        }
        if Self::entries_depend_on(name, &entries, 0) {
            return Err(BlockError::Invalid);
        }
        let table = DmTable::try_new(sector_size, read_only, entries)?;
        let mut owned_name = String::new();
        owned_name
            .try_reserve(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);

        Arc::try_new(Self {
            name: owned_name,
            minor: None,
            state: RwLock::new(DmTableState {
                active: Some(table),
                inactive: None,
                suspended: false,
                draining: false,
            }),
            transition_lock: Mutex::new(()),
            rmw_lock: Mutex::new(()),
            holder_gate: Mutex::new(DmHolderGate {
                open_holders: 0,
                mount_holders: 0,
                removing: false,
            }),
        })
        .map_err(|_| BlockError::NoMem)
    }

    /// Atomically claim an open file descriptor holder, failing closed once
    /// device removal has started.
    pub fn inc_open_holders(&self) -> Result<(), BlockError> {
        let mut g = self.holder_gate.lock();
        if g.removing {
            return Err(BlockError::Offline);
        }
        g.open_holders = g.open_holders.checked_add(1).ok_or(BlockError::Busy)?;
        Ok(())
    }

    /// Release an open file descriptor holder when an open block handle drops.
    pub fn dec_open_holders(&self) {
        let mut g = self.holder_gate.lock();
        g.open_holders = g.open_holders.saturating_sub(1);
    }

    /// Atomically claim a filesystem mount holder (ext2/FAT32), failing closed
    /// once device removal has started and pinning the active logical sector size.
    pub fn try_acquire_mount_holder(&self) -> Result<(), BlockError> {
        let mut g = self.holder_gate.lock();
        if g.removing {
            return Err(BlockError::Busy);
        }
        g.mount_holders = g.mount_holders.checked_add(1).ok_or(BlockError::Busy)?;
        Ok(())
    }

    /// Release a filesystem mount holder on unmount / mount failure.
    pub fn release_mount_holder(&self) {
        let mut g = self.holder_gate.lock();
        g.mount_holders = g.mount_holders.saturating_sub(1);
    }

    /// Return `true` iff at least one mounted filesystem currently leases this DM device.
    pub fn has_mount_holders(&self) -> bool {
        self.holder_gate.lock().mount_holders > 0
    }

    /// Return `true` iff device removal has already started for this DM device.
    pub fn is_removing(&self) -> bool {
        self.holder_gate.lock().removing
    }

    /// Atomically close holder admission and mark this device as removing when
    /// zero open and mount holders exist.
    pub fn try_begin_removal(&self) -> Result<(), BlockError> {
        let _trans = self.transition_lock.lock();
        let mut g = self.holder_gate.lock();
        if g.removing || g.open_holders > 0 || g.mount_holders > 0 {
            return Err(BlockError::Busy);
        }
        g.removing = true;
        drop(g);
        // Drop active and staged tables immediately so backing partition holders
        // are released even if a file-handle cache still pins the `Arc<DmDevice>`,
        // draining any in-flight I/O outside `state.write()`.
        let old_active = {
            let mut st = self.state.write();
            st.inactive = None;
            st.active.take()
        };
        if let Some(old) = old_active {
            Self::drain_table_inflight(&old);
        }
        Ok(())
    }

    /// Total active holder count (open file descriptors + mounted filesystems).
    pub fn open_holders(&self) -> u32 {
        let g = self.holder_gate.lock();
        g.open_holders.saturating_add(g.mount_holders)
    }

    /// Return `true` if `entries` reference `forbidden_name` directly or transitively
    /// through any stacked `DmDevice` (failing closed if graph depth exceeds `DM_MAX_TARGETS`).
    fn entries_depend_on(forbidden_name: &str, entries: &[DmTableEntry], depth: usize) -> bool {
        if depth >= DM_MAX_TARGETS {
            return true;
        }
        for entry in entries {
            let target = match &entry.kind {
                DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => target,
                DmTargetKind::Zero | DmTargetKind::Error => continue,
            };
            if target.name() == forbidden_name {
                return true;
            }
            if let Some(child_dm) = target.as_dm_device() {
                if child_dm.depends_on(forbidden_name, depth + 1) {
                    return true;
                }
            }
        }
        false
    }

    /// Check whether this `DmDevice`'s active or staged inactive table references
    /// `target_name` directly or transitively.
    pub fn depends_on(&self, target_name: &str, depth: usize) -> bool {
        if self.name == target_name || depth >= DM_MAX_TARGETS {
            return true;
        }
        let st = self.state.read();
        if let Some(ref active) = st.active {
            if Self::entries_depend_on(target_name, &active.entries, depth + 1) {
                return true;
            }
        }
        if let Some(ref inactive) = st.inactive {
            if Self::entries_depend_on(target_name, &inactive.entries, depth + 1) {
                return true;
            }
        }
        false
    }

    /// Stage a new validated, cycle-free table into the `inactive` slot (`DM_TABLE_LOAD`).
    /// Does not disturb live I/O on the `active` table until resume swaps it in.
    pub fn stage_inactive_table(
        &self,
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<(), BlockError> {
        // Serialize graph cycle checks + inactive publication globally so two
        // concurrent `stage_inactive_table` calls cannot form an AB-BA cycle.
        let _graph_guard = DM_GRAPH_LOCK.lock();
        // Check for direct or indirect dependency cycles BEFORE acquiring our own write lock
        // (avoids self-deadlock if a target points directly back to `self`).
        if Self::entries_depend_on(&self.name, &entries, 0) {
            return Err(BlockError::Invalid);
        }
        let table = DmTable::try_new(sector_size, read_only, entries)?;
        let mut st = self.state.write();
        let cur_ssz = st
            .active
            .as_ref()
            .map(|t| t.sector_size)
            .unwrap_or(DEFAULT_SECTOR_SIZE);
        if sector_size != cur_ssz && self.holder_gate.lock().mount_holders > 0 {
            return Err(BlockError::Busy);
        }
        st.inactive = Some(table);
        Ok(())
    }

    /// Snapshot active target specifications in 512-byte sector units for `DM_TABLE_STATUS`.
    pub fn active_table_specs(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        let st = self.state.read();
        st.active
            .as_ref()
            .map(|t| t.specs_512(want_table))
            .unwrap_or_default()
    }

    /// Snapshot staged inactive target specifications in 512-byte sector units for
    /// `DM_TABLE_STATUS` with `DM_QUERY_INACTIVE_TABLE_FLAG`.
    pub fn inactive_table_specs(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        let st = self.state.read();
        st.inactive
            .as_ref()
            .map(|t| t.specs_512(want_table))
            .unwrap_or_default()
    }

    /// Return the logical sector size of any staged `inactive` table.
    pub fn inactive_sector_size(&self) -> Option<u32> {
        self.state.read().inactive.as_ref().map(|t| t.sector_size)
    }

    #[inline]
    fn drain_table_inflight(table: &DmTable) {
        while table.inflight.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
    }

    /// Snapshot the current active table without incrementing `inflight`
    /// (used for lock-free pre-encryption prior to write submission).
    fn snapshot_active_table(&self) -> Result<Arc<DmTable>, BlockError> {
        loop {
            let st = self.state.read();
            if st.suspended {
                return Err(BlockError::Suspended);
            }
            if st.draining {
                drop(st);
                core::hint::spin_loop();
                continue;
            }
            let table = Arc::clone(st.active.as_ref().ok_or(BlockError::Offline)?);
            return Ok(table);
        }
    }

    /// Pin the active table generation and increment its in-flight counter
    /// under a short `state.read()`, releasing the lock before backing I/O.
    fn begin_io(&self) -> Result<DmInflightGuard, BlockError> {
        loop {
            let st = self.state.read();
            if st.suspended {
                return Err(BlockError::Suspended);
            }
            if st.draining {
                drop(st);
                core::hint::spin_loop();
                continue;
            }
            let table = Arc::clone(st.active.as_ref().ok_or(BlockError::Offline)?);
            table.inflight.fetch_add(1, Ordering::AcqRel);
            return Ok(DmInflightGuard { table });
        }
    }

    /// Suspend (`suspend = true`) or resume / atomically reload (`suspend = false`).
    ///
    /// - `suspend = true` is rejected with `BlockError::Busy` while any mounted
    ///   filesystem holds the device (`mount_holders > 0`), preventing a
    ///   suspended window from failing ext2 metadata/journal I/O.
    /// - In-flight I/O on the previous table generation drains via per-table
    ///   `inflight` counters OUTSIDE `state.write()` so continuous readers
    ///   cannot starve suspend or reload.
    /// - `suspend = false` with a staged `inactive` table atomically drains
    ///   old-generation in-flight I/O (briefly holding new I/O in `draining`
    ///   without returning `Suspended`/`Busy`) and swaps `inactive` -> `active`.
    pub fn set_suspended(&self, suspend: bool) -> Result<(), BlockError> {
        let _trans = self.transition_lock.lock();
        if suspend {
            let old_active = {
                let mut st = self.state.write();
                let gate = self.holder_gate.lock();
                if gate.removing {
                    return Err(BlockError::NotFound);
                }
                if gate.mount_holders > 0 {
                    return Err(BlockError::Busy);
                }
                drop(gate);
                st.suspended = true;
                st.active.clone()
            };
            if let Some(old) = old_active {
                Self::drain_table_inflight(&old);
            }
            return Ok(());
        }

        // Resume or live atomic reload.
        let drain_target = {
            let mut st = self.state.write();
            let gate = self.holder_gate.lock();
            if gate.removing {
                return Err(BlockError::NotFound);
            }
            let mount_holders = gate.mount_holders;
            drop(gate);

            if let Some(ref next_table) = st.inactive {
                let cur_ssz = st
                    .active
                    .as_ref()
                    .map(|t| t.sector_size)
                    .unwrap_or(DEFAULT_SECTOR_SIZE);
                if next_table.sector_size != cur_ssz && mount_holders > 0 {
                    return Err(BlockError::Busy);
                }
                if st.suspended {
                    let old = st.active.clone();
                    if let Some(next_table) = st.inactive.take() {
                        st.active = Some(next_table);
                    }
                    st.suspended = false;
                    // Already drained during suspend; wait defensively outside lock if needed.
                    drop(st);
                    if let Some(old_table) = old {
                        Self::drain_table_inflight(&old_table);
                    }
                    return Ok(());
                }
                // Live atomic reload without a suspended window visible to I/O.
                st.draining = true;
                st.active.clone()
            } else {
                st.suspended = false;
                return Ok(());
            }
        };

        if let Some(old_table) = drain_target {
            Self::drain_table_inflight(&old_table);
        }

        let mut st = self.state.write();
        if let Some(next_table) = st.inactive.take() {
            st.active = Some(next_table);
        }
        st.draining = false;
        st.suspended = false;
        Ok(())
    }

    /// Atomically drain in-flight I/O and promote any staged `inactive` table
    /// to `active` without exposing a suspended window to concurrent I/O.
    pub fn reload_inactive_table(&self) -> Result<(), BlockError> {
        self.set_suspended(false)
    }

    /// Clear any staged `inactive` table (used on registry re-validation rollback).
    fn clear_inactive_table(&self) {
        self.state.write().inactive = None;
    }

    fn snapshot_counts(&self) -> (u32, u32, bool, bool) {
        let st = self.state.read();
        let active_targets = st
            .active
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let inactive_targets = st
            .inactive
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let read_only = st.active.as_ref().is_some_and(|t| t.read_only);
        (active_targets, inactive_targets, st.suspended, read_only)
    }
}

impl BlockDevice for DmDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.state
            .read()
            .active
            .as_ref()
            .map(|t| t.sector_size)
            .unwrap_or(DEFAULT_SECTOR_SIZE)
    }

    fn capacity_sectors(&self) -> u64 {
        self.state
            .read()
            .active
            .as_ref()
            .map(|t| t.total_sectors)
            .unwrap_or(0)
    }

    fn is_read_only(&self) -> bool {
        self.state
            .read()
            .active
            .as_ref()
            .is_some_and(|t| t.read_only)
    }

    fn dev_major(&self) -> u32 {
        DM_DEV_MAJOR
    }

    fn dev_minor_override(&self) -> Option<u32> {
        self.minor
    }

    fn as_dm_device(&self) -> Option<&crate::dm::DmDevice> {
        Some(self)
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let guard = self.begin_io()?;
        guard.table.read_sync(sector, buf)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        loop {
            // Snapshot active table under a short read lock and pre-encrypt
            // any `Crypt` segments completely outside `rmw_lock` and `state.read()`.
            let table = self.snapshot_active_table()?;
            let mut pre_enc = table.pre_encrypt_write(sector, buf)?;

            let _rmw = self.rmw_lock.lock();
            let guard = match self.begin_io() {
                Ok(g) => g,
                Err(e) => {
                    if let Some(ref mut enc) = pre_enc {
                        zeroize_stack(enc.as_mut_slice());
                    }
                    return Err(e);
                }
            };
            if !Arc::ptr_eq(&guard.table, &table) {
                drop(guard);
                drop(_rmw);
                if let Some(ref mut enc) = pre_enc {
                    zeroize_stack(enc.as_mut_slice());
                }
                continue;
            }
            let res = guard.table.write_sync_preencrypted(
                sector,
                pre_enc.as_ref().map_or(buf, |enc| enc.as_slice()),
            );
            if let Some(ref mut enc) = pre_enc {
                zeroize_stack(enc.as_mut_slice());
            }
            return res;
        }
    }

    fn read_bytes_at(&self, offset: u64, buf: &mut [u8]) -> Option<Result<usize, BlockError>> {
        let res = (|| -> Result<usize, BlockError> {
            let guard = self.begin_io()?;
            let table = &guard.table;
            let sector_size = u64::from(table.sector_size);
            let capacity_bytes = table
                .total_sectors
                .checked_mul(sector_size)
                .ok_or(BlockError::Invalid)?;
            if offset >= capacity_bytes || buf.is_empty() {
                return Ok(0);
            }
            let mut sector_buf = Vec::new();
            sector_buf
                .try_reserve_exact(sector_size as usize)
                .map_err(|_| BlockError::NoMem)?;
            sector_buf.resize(sector_size as usize, 0);

            let limit = usize::try_from(capacity_bytes - offset).unwrap_or(usize::MAX);
            let to_read = buf.len().min(limit);
            let mut file_offset = offset;
            let mut buf_pos = 0usize;

            while buf_pos < to_read && file_offset < capacity_bytes {
                let sector_idx = file_offset / sector_size;
                let sector_off = (file_offset % sector_size) as usize;
                let bytes_until_eof =
                    usize::try_from(capacity_bytes - file_offset).unwrap_or(usize::MAX);
                let available = (sector_size as usize - sector_off)
                    .min(to_read - buf_pos)
                    .min(bytes_until_eof);

                if sector_off == 0
                    && available == sector_size as usize
                    && (to_read - buf_pos) >= sector_size as usize
                {
                    let max_full = (to_read - buf_pos).min(bytes_until_eof);
                    let full_len = max_full - (max_full % sector_size as usize);
                    if full_len > 0 {
                        table.read_sync(sector_idx, &mut buf[buf_pos..buf_pos + full_len])?;
                        buf_pos += full_len;
                        file_offset += full_len as u64;
                        continue;
                    }
                }

                table.read_sync(sector_idx, &mut sector_buf)?;
                buf[buf_pos..buf_pos + available]
                    .copy_from_slice(&sector_buf[sector_off..sector_off + available]);
                buf_pos += available;
                file_offset += available as u64;
            }
            Ok(buf_pos)
        })();
        Some(res)
    }

    fn write_bytes_at(&self, offset: u64, data: &[u8]) -> Option<Result<usize, BlockError>> {
        let res = (|| -> Result<usize, BlockError> {
            let _rmw = self.rmw_lock.lock();
            let guard = self.begin_io()?;
            let table = &guard.table;
            if table.read_only {
                return Err(BlockError::ReadOnly);
            }
            let sector_size = u64::from(table.sector_size);
            let capacity_bytes = table
                .total_sectors
                .checked_mul(sector_size)
                .ok_or(BlockError::Invalid)?;
            if offset >= capacity_bytes {
                return Err(BlockError::TooLarge);
            }
            let limit = usize::try_from(capacity_bytes - offset).unwrap_or(usize::MAX);
            let to_write = data.len().min(limit);
            if to_write == 0 {
                return Ok(0);
            }
            let mut sector_buf = Vec::new();
            sector_buf
                .try_reserve_exact(sector_size as usize)
                .map_err(|_| BlockError::NoMem)?;
            sector_buf.resize(sector_size as usize, 0);

            let mut file_offset = offset;
            let mut data_pos = 0usize;
            while data_pos < to_write && file_offset < capacity_bytes {
                let sector_idx = file_offset / sector_size;
                let sector_off = (file_offset % sector_size) as usize;
                let bytes_until_eof =
                    usize::try_from(capacity_bytes - file_offset).unwrap_or(usize::MAX);
                let available = (sector_size as usize - sector_off)
                    .min(to_write - data_pos)
                    .min(bytes_until_eof);

                if sector_off == 0
                    && available == sector_size as usize
                    && (to_write - data_pos) >= sector_size as usize
                {
                    let max_full = (to_write - data_pos).min(bytes_until_eof);
                    let full_len = max_full - (max_full % sector_size as usize);
                    if full_len > 0 {
                        table.write_sync(sector_idx, &data[data_pos..data_pos + full_len])?;
                        data_pos += full_len;
                        file_offset += full_len as u64;
                        continue;
                    }
                }

                table.read_sync(sector_idx, &mut sector_buf)?;
                sector_buf[sector_off..sector_off + available]
                    .copy_from_slice(&data[data_pos..data_pos + available]);
                table.write_sync(sector_idx, &sector_buf)?;
                data_pos += available;
                file_offset += available as u64;
            }
            Ok(data_pos)
        })();
        Some(res)
    }

    fn flush(&self) -> Result<(), BlockError> {
        let guard = self.begin_io()?;
        guard.table.flush()
    }

    fn durability(&self) -> DurabilityGuarantee {
        let st = self.state.read();
        let Some(table) = st.active.as_ref() else {
            return DurabilityGuarantee::Unsupported;
        };
        let mut strongest = DurabilityGuarantee::WriteThrough;
        for entry in &table.entries {
            if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                &entry.kind
            {
                match target.durability() {
                    DurabilityGuarantee::Unsupported => return DurabilityGuarantee::Unsupported,
                    DurabilityGuarantee::FlushBarrier => {
                        strongest = DurabilityGuarantee::FlushBarrier;
                    }
                    DurabilityGuarantee::WriteThrough => {}
                }
            }
        }
        strongest
    }

    fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
        // Enforce LSM file-permission hook identically to VirtioBlkDevice / Nvme / Ahci / UsbMsc.
        if let Some(tag) = bio.sec_tag {
            let task = lsm::ProcessCtx::new(
                tag.pid as usize,
                tag.pid as usize,
                tag.uid,
                tag.uid,
                tag.uid,
                tag.uid,
            );
            let access_mask = match bio.op {
                BioOp::Read => 0x04,                                  // MAY_READ
                BioOp::Write | BioOp::Discard | BioOp::Flush => 0x02, // MAY_WRITE
            };
            let file_ctx = lsm::FileCtx::new(tag.ino, tag.mode, tag.path_hash);
            if lsm::hook_file_permission(&task, file_ctx.inode, access_mask).is_err() {
                bio.complete(Err(BlockError::PermissionDenied));
                return Err(BlockError::PermissionDenied);
            }
        }

        // Execute BIO outside `state.read()` via `DmInflightGuard` so suspend /
        // live reload drains cleanly without `RwLock` starvation; for `Write`
        // BIOs, pre-encrypt `Crypt` segments outside `rmw_lock` and re-verify
        // the active table pointer before submitting under `rmw_lock`.
        let result = match bio.op {
            BioOp::Flush => match self.begin_io() {
                Ok(guard) => guard.table.flush().map(|()| 0),
                Err(e) => Err(e),
            },
            BioOp::Discard => match self.begin_io() {
                Ok(_) => Err(BlockError::NotSupported),
                Err(e) => Err(e),
            },
            BioOp::Read => match self.begin_io() {
                Err(e) => Err(e),
                Ok(guard) => {
                    let table = &guard.table;
                    let ssz = table.sector_size as usize;
                    let precheck = (|| -> Result<(), BlockError> {
                        if bio.vecs.is_empty() {
                            return Err(BlockError::Invalid);
                        }
                        let mut check_sector = bio.sector;
                        let mut total_bytes = 0usize;
                        for v in bio.vecs.as_slice().iter() {
                            let len = v.len();
                            if len == 0 || (len % ssz) != 0 {
                                return Err(BlockError::Invalid);
                            }
                            total_bytes =
                                total_bytes.checked_add(len).ok_or(BlockError::TooLarge)?;
                            let sectors = (len / ssz) as u64;
                            let end_sector = check_sector
                                .checked_add(sectors)
                                .ok_or(BlockError::Invalid)?;
                            if end_sector > table.total_sectors {
                                return Err(BlockError::Invalid);
                            }
                            check_sector = end_sector;
                        }
                        let _ = total_bytes;
                        Ok(())
                    })();
                    if let Err(e) = precheck {
                        Err(e)
                    } else {
                        let mut cur_sector = bio.sector;
                        let mut total = 0usize;
                        let mut err = None;
                        for vec in bio.vecs.as_mut_slice().iter_mut() {
                            let len = vec.len();
                            match table.read_sync(cur_sector, vec.as_mut_slice()) {
                                Ok(n) => {
                                    total = match total.checked_add(n) {
                                        Some(v) => v,
                                        None => {
                                            err = Some(BlockError::TooLarge);
                                            break;
                                        }
                                    };
                                    cur_sector = match cur_sector.checked_add((len / ssz) as u64) {
                                        Some(s) => s,
                                        None => {
                                            err = Some(BlockError::Invalid);
                                            break;
                                        }
                                    };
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
            },
            BioOp::Write => loop {
                let table = match self.snapshot_active_table() {
                    Ok(t) => t,
                    Err(e) => break Err(e),
                };
                let ssz = table.sector_size as usize;
                let precheck = (|| -> Result<(), BlockError> {
                    if bio.vecs.is_empty() {
                        return Err(BlockError::Invalid);
                    }
                    if table.read_only {
                        return Err(BlockError::ReadOnly);
                    }
                    let mut check_sector = bio.sector;
                    let mut total_bytes = 0usize;
                    for v in bio.vecs.as_slice().iter() {
                        let len = v.len();
                        if len == 0 || (len % ssz) != 0 {
                            return Err(BlockError::Invalid);
                        }
                        total_bytes = total_bytes.checked_add(len).ok_or(BlockError::TooLarge)?;
                        let sectors = (len / ssz) as u64;
                        let end_sector = check_sector
                            .checked_add(sectors)
                            .ok_or(BlockError::Invalid)?;
                        if end_sector > table.total_sectors {
                            return Err(BlockError::Invalid);
                        }
                        check_sector = end_sector;
                    }
                    let _ = total_bytes;
                    Ok(())
                })();
                if let Err(e) = precheck {
                    break Err(e);
                }

                // Pre-encrypt every BIO vector outside `rmw_lock`.
                let mut encrypted_vecs: Vec<Option<AdmittedVec<u8>>> = Vec::new();
                if encrypted_vecs.try_reserve_exact(bio.vecs.len()).is_err() {
                    break Err(BlockError::NoMem);
                }
                let mut enc_err = None;
                let mut enc_sector = bio.sector;
                for vec in bio.vecs.as_slice().iter() {
                    let len = vec.len();
                    match table.pre_encrypt_write(enc_sector, vec.as_slice()) {
                        Ok(opt) => encrypted_vecs.push(opt),
                        Err(e) => {
                            enc_err = Some(e);
                            break;
                        }
                    }
                    enc_sector += (len / ssz) as u64;
                }
                if let Some(e) = enc_err {
                    for opt in encrypted_vecs.iter_mut() {
                        if let Some(ref mut enc) = opt {
                            zeroize_stack(enc.as_mut_slice());
                        }
                    }
                    break Err(e);
                }

                let _rmw = self.rmw_lock.lock();
                let guard = match self.begin_io() {
                    Ok(g) => g,
                    Err(e) => {
                        for opt in encrypted_vecs.iter_mut() {
                            if let Some(ref mut enc) = opt {
                                zeroize_stack(enc.as_mut_slice());
                            }
                        }
                        break Err(e);
                    }
                };
                if !Arc::ptr_eq(&guard.table, &table) {
                    drop(guard);
                    drop(_rmw);
                    for opt in encrypted_vecs.iter_mut() {
                        if let Some(ref mut enc) = opt {
                            zeroize_stack(enc.as_mut_slice());
                        }
                    }
                    continue;
                }

                let mut cur_sector = bio.sector;
                let mut total = 0usize;
                let mut err = None;
                for (vec, enc_opt) in bio.vecs.as_slice().iter().zip(encrypted_vecs.iter()) {
                    let len = vec.len();
                    let payload = enc_opt.as_ref().map_or(vec.as_slice(), |e| e.as_slice());
                    match guard.table.write_sync_preencrypted(cur_sector, payload) {
                        Ok(n) => {
                            total = match total.checked_add(n) {
                                Some(v) => v,
                                None => {
                                    err = Some(BlockError::TooLarge);
                                    break;
                                }
                            };
                            cur_sector = match cur_sector.checked_add((len / ssz) as u64) {
                                Some(s) => s,
                                None => {
                                    err = Some(BlockError::Invalid);
                                    break;
                                }
                            };
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                for opt in encrypted_vecs.iter_mut() {
                    if let Some(ref mut enc) = opt {
                        zeroize_stack(enc.as_mut_slice());
                    }
                }
                break match err {
                    Some(e) => Err(e),
                    None => Ok(total),
                };
            },
        };
        bio.complete(result);
        Ok(())
    }
}

/// Metadata snapshot for one device-mapper slot in [`GLOBAL_DM_REGISTRY`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmSlotInfo {
    pub name: String,
    pub dev_name: String,
    pub minor: u32,
    pub active_targets: u32,
    pub inactive_targets: u32,
    pub open_count: u32,
    pub suspended: bool,
    pub read_only: bool,
}

struct DmSlot {
    name: String,
    dev_name: String,
    minor: u32,
    device: Arc<DmDevice>,
}

impl DmSlot {
    fn info(&self) -> DmSlotInfo {
        let (active_targets, inactive_targets, suspended, read_only) =
            self.device.snapshot_counts();
        DmSlotInfo {
            name: self.name.clone(),
            dev_name: self.dev_name.clone(),
            minor: self.minor,
            active_targets,
            inactive_targets,
            open_count: self.device.open_holders(),
            suspended,
            read_only,
        }
    }
}

/// Global `/dev/mapper/control` registry managing up to 32 virtual DM devices.
pub struct DmControlRegistry {
    next_minor: u32,
    slots: Vec<DmSlot>,
}

impl DmControlRegistry {
    pub const MAX_DEVICES: usize = 32;

    pub const fn new() -> Self {
        Self {
            next_minor: 0,
            slots: Vec::new(),
        }
    }

    /// Create a device-mapper slot and its single persistent `Arc<DmDevice>`.
    pub fn create(&mut self, name: &str) -> Result<(DmSlotInfo, Arc<DmDevice>), BlockError> {
        if name.is_empty() || name.len() > 127 || self.slots.len() >= Self::MAX_DEVICES {
            return Err(BlockError::Invalid);
        }
        if self.slots.iter().any(|s| s.name == name) {
            return Err(BlockError::Busy);
        }
        let minor = self.next_minor;
        let dev_name = format!("dm-{}", minor);
        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);
        let device = DmDevice::try_new_empty_with_minor(&dev_name, minor)?;
        self.next_minor = self.next_minor.saturating_add(1);
        let slot = DmSlot {
            name: owned_name,
            dev_name,
            minor,
            device: Arc::clone(&device),
        };
        let info = slot.info();
        self.slots.push(slot);
        Ok((info, device))
    }

    /// Return `true` iff any other DM slot's active or staged table depends on `dev_name`.
    fn has_dependent(&self, dev_name: &str) -> bool {
        self.slots
            .iter()
            .any(|s| s.dev_name != dev_name && s.device.depends_on(dev_name, 0))
    }

    /// Return `true` iff any device-mapper active or staged table depends directly
    /// or transitively on `dev_name` (whole disk or partition).
    pub fn is_device_referenced(&self, dev_name: &str) -> bool {
        self.slots.iter().any(|s| s.device.depends_on(dev_name, 0))
    }

    /// Stage an inactive table onto the existing persistent `Arc<DmDevice>` (`DM_TABLE_LOAD`).
    /// The staged table takes effect atomically when `DM_DEV_SUSPEND` resumes the device.
    /// Rejects incompatible sector-size changes while another mapped device is stacked on top.
    pub fn load_table(
        &mut self,
        name: &str,
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<DmSlotInfo, BlockError> {
        // Revalidate every DM backing device under the registry lock so a concurrent
        // `DM_DEV_REMOVE` between path resolution and `load_table` cannot leave an
        // upper table routing I/O through a retired lower DM device.
        for entry in &entries {
            if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                &entry.kind
            {
                if let Some(backing_dm) = target.as_dm_device() {
                    let registered = self.slots.iter().any(|s| {
                        core::ptr::eq(Arc::as_ptr(&s.device), backing_dm as *const DmDevice)
                    });
                    if !registered || backing_dm.is_removing() {
                        return Err(BlockError::NotFound);
                    }
                }
            }
        }
        let (dev_name, cur_ssz) = {
            let slot = self
                .slots
                .iter()
                .find(|s| s.name == name)
                .ok_or(BlockError::NotFound)?;
            (slot.dev_name.clone(), slot.device.sector_size())
        };
        if sector_size != cur_ssz
            && (self.has_dependent(&dev_name)
                || self
                    .slots
                    .iter()
                    .find(|s| s.name == name)
                    .is_some_and(|s| s.device.has_mount_holders()))
        {
            return Err(BlockError::Busy);
        }
        let slot = self
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        slot.device
            .stage_inactive_table(sector_size, read_only, entries)?;
        Ok(slot.info())
    }

    /// Suspend (`suspended = true`) or resume (`suspended = false`, atomically promoting
    /// any staged inactive table to active on the SAME `Arc<DmDevice>`).
    pub fn set_suspended(&mut self, name: &str, suspended: bool) -> Result<DmSlotInfo, BlockError> {
        let (dev_name, cur_ssz, next_ssz) = {
            let slot = self
                .slots
                .iter()
                .find(|s| s.name == name)
                .ok_or(BlockError::NotFound)?;
            (
                slot.dev_name.clone(),
                slot.device.sector_size(),
                slot.device.inactive_sector_size(),
            )
        };
        if !suspended {
            if let Some(new_ssz) = next_ssz {
                if new_ssz != cur_ssz && self.has_dependent(&dev_name) {
                    return Err(BlockError::Busy);
                }
            }
        }
        let slot = self
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        slot.device.set_suspended(suspended)?;
        Ok(slot.info())
    }

    /// Resolve a device-mapper logical name (e.g. from `/dev/mapper/<name>`) to its `dm-N` dev name.
    pub fn dev_name_for(&self, name: &str) -> Option<String> {
        self.slots
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.dev_name.clone())
    }

    pub fn status(&self, name: &str) -> Result<DmSlotInfo, BlockError> {
        let slot = self
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        Ok(slot.info())
    }

    pub fn table_status(
        &self,
        name: &str,
        query_inactive: bool,
        want_table: bool,
    ) -> Result<(DmSlotInfo, Vec<DmTargetSpecInfo>), BlockError> {
        let slot = self
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        let specs = if query_inactive {
            slot.device.inactive_table_specs(want_table)
        } else {
            slot.device.active_table_specs(want_table)
        };
        Ok((slot.info(), specs))
    }

    pub fn remove(&mut self, name: &str) -> Result<String, BlockError> {
        let pos = self
            .slots
            .iter()
            .position(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        if self.has_dependent(&self.slots[pos].dev_name) {
            return Err(BlockError::Busy);
        }
        // Atomically close new open/mount holder admission and confirm zero live holders.
        self.slots[pos].device.try_begin_removal()?;
        let slot = self.slots.remove(pos);
        Ok(slot.dev_name)
    }

    /// Force-remove a freshly created slot during creation rollback only.
    pub fn rollback_created(&mut self, name: &str) -> Option<String> {
        let pos = self.slots.iter().position(|s| s.name == name)?;
        Some(self.slots.remove(pos).dev_name)
    }

    pub fn remove_all(&mut self) -> Vec<String> {
        let mut removed = Vec::new();
        loop {
            let mut next_pos = None;
            for (idx, s) in self.slots.iter().enumerate() {
                if !self.has_dependent(&s.dev_name) && s.device.try_begin_removal().is_ok() {
                    next_pos = Some(idx);
                    break;
                }
            }
            let Some(pos) = next_pos else {
                break;
            };
            let slot = self.slots.remove(pos);
            removed.push(slot.dev_name);
        }
        removed
    }

    pub fn list(&self) -> Vec<DmSlotInfo> {
        self.slots.iter().map(DmSlot::info).collect()
    }
}

impl Default for DmControlRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global device-mapper control registry backing `/dev/mapper/control`.
pub static GLOBAL_DM_REGISTRY: Mutex<DmControlRegistry> = Mutex::new(DmControlRegistry::new());

/// Stage an inactive table on `name` while releasing [`GLOBAL_DM_REGISTRY`]
/// across table validation, AES key expansion, and device state publication so
/// concurrent DM queries/mounts on other devices never block.
pub fn registry_load_table(
    name: &str,
    sector_size: u32,
    read_only: bool,
    entries: Vec<DmTableEntry>,
) -> Result<DmSlotInfo, BlockError> {
    let (device, dev_name) = {
        let reg = GLOBAL_DM_REGISTRY.lock();
        for entry in &entries {
            if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                &entry.kind
            {
                if let Some(backing_dm) = target.as_dm_device() {
                    let registered = reg.slots.iter().any(|s| {
                        core::ptr::eq(Arc::as_ptr(&s.device), backing_dm as *const DmDevice)
                    });
                    if !registered || backing_dm.is_removing() {
                        return Err(BlockError::NotFound);
                    }
                }
            }
        }
        let slot = reg
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        let cur_ssz = slot.device.sector_size();
        if sector_size != cur_ssz
            && (reg.has_dependent(&slot.dev_name) || slot.device.has_mount_holders())
        {
            return Err(BlockError::Busy);
        }
        (Arc::clone(&slot.device), slot.dev_name.clone())
    };

    device.stage_inactive_table(sector_size, read_only, entries)?;

    // Re-check registration, removing flag, dependent sector-size compatibility,
    // and mount holders under the registry lock after staging.
    let reg = GLOBAL_DM_REGISTRY.lock();
    let Some(slot) = reg
        .slots
        .iter()
        .find(|s| s.name == name && Arc::ptr_eq(&s.device, &device))
    else {
        device.clear_inactive_table();
        return Err(BlockError::NotFound);
    };
    if device.is_removing() {
        device.clear_inactive_table();
        return Err(BlockError::NotFound);
    }
    if sector_size != device.sector_size()
        && (reg.has_dependent(&dev_name) || device.has_mount_holders())
    {
        device.clear_inactive_table();
        return Err(BlockError::Busy);
    }
    Ok(slot.info())
}

/// Suspend or resume/atomically-reload `name` while releasing
/// [`GLOBAL_DM_REGISTRY`] before draining in-flight I/O so other DM devices
/// and mount/open paths stay responsive during the drain.
pub fn registry_set_suspended(name: &str, suspended: bool) -> Result<DmSlotInfo, BlockError> {
    let device = {
        let reg = GLOBAL_DM_REGISTRY.lock();
        let slot = reg
            .slots
            .iter()
            .find(|s| s.name == name)
            .ok_or(BlockError::NotFound)?;
        if !suspended {
            if let Some(new_ssz) = slot.device.inactive_sector_size() {
                if new_ssz != slot.device.sector_size() && reg.has_dependent(&slot.dev_name) {
                    return Err(BlockError::Busy);
                }
            }
        }
        Arc::clone(&slot.device)
    };

    device.set_suspended(suspended)?;

    let reg = GLOBAL_DM_REGISTRY.lock();
    let slot = reg
        .slots
        .iter()
        .find(|s| s.name == name && Arc::ptr_eq(&s.device, &device))
        .ok_or(BlockError::NotFound)?;
    if device.is_removing() {
        return Err(BlockError::NotFound);
    }
    Ok(slot.info())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin::Mutex;

    struct MemBlockDev {
        name: String,
        sectors: u64,
        data: Mutex<Vec<u8>>,
    }

    impl MemBlockDev {
        fn new(name: &str, sectors: u64) -> Arc<Self> {
            Arc::new(Self {
                name: String::from(name),
                sectors,
                data: Mutex::new(alloc::vec![0u8; (sectors as usize) * 512]),
            })
        }
    }

    impl BlockDevice for MemBlockDev {
        fn name(&self) -> &str {
            &self.name
        }
        fn capacity_sectors(&self) -> u64 {
            self.sectors
        }
        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Ok(0));
            Ok(())
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let off = (sector as usize) * 512;
            let g = self.data.lock();
            if off + buf.len() > g.len() {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&g[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            let off = (sector as usize) * 512;
            let mut g = self.data.lock();
            if off + buf.len() > g.len() {
                return Err(BlockError::Invalid);
            }
            g[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&self) -> Result<(), BlockError> {
            Ok(())
        }
    }

    #[test]
    fn dm_linear_spans_multiple_backing_devices_and_splits_boundary_io() {
        let dev_a = MemBlockDev::new("vda", 8);
        let dev_b = MemBlockDev::new("vdb", 8);

        let mut table = Vec::new();
        table.push(DmTableEntry {
            logical_start: 0,
            sector_count: 4,
            kind: DmTargetKind::Linear {
                target: dev_a.clone(),
                start_sector: 2,
            },
        });
        table.push(DmTableEntry {
            logical_start: 4,
            sector_count: 4,
            kind: DmTargetKind::Linear {
                target: dev_b.clone(),
                start_sector: 1,
            },
        });
        let dm = DmDevice::try_new("dm-0", 512, false, table).expect("create dm-linear");
        assert_eq!(dm.capacity_sectors(), 8);
        assert_eq!(dm.dev_major(), DM_DEV_MAJOR);

        // Write 2 sectors spanning the boundary between segment 0 (sector 3 -> dev_a sector 5)
        // and segment 1 (sector 4 -> dev_b sector 1).
        let mut payload = [0u8; 1024];
        payload[..512].fill(0xAA);
        payload[512..].fill(0x55);
        dm.write_sync(3, &payload).expect("cross-boundary write");

        let mut verify_a = [0u8; 512];
        let mut verify_b = [0u8; 512];
        dev_a.read_sync(5, &mut verify_a).expect("read dev_a");
        dev_b.read_sync(1, &mut verify_b).expect("read dev_b");
        assert!(verify_a.iter().all(|&b| b == 0xAA));
        assert!(verify_b.iter().all(|&b| b == 0x55));

        let mut back = [0u8; 1024];
        dm.read_sync(3, &mut back).expect("cross-boundary read");
        assert_eq!(back, payload);
    }

    #[test]
    fn dm_crypt_zero_and_error_targets() {
        let backing = MemBlockDev::new("vdc", 8);
        let key = [0x42u8; 32];
        let mut table = Vec::new();
        table.push(DmTableEntry {
            logical_start: 0,
            sector_count: 4,
            kind: DmTargetKind::Crypt {
                target: backing.clone(),
                start_sector: 0,
                key,
                iv_offset: 100,
            },
        });
        table.push(DmTableEntry {
            logical_start: 4,
            sector_count: 2,
            kind: DmTargetKind::Zero,
        });
        table.push(DmTableEntry {
            logical_start: 6,
            sector_count: 2,
            kind: DmTargetKind::Error,
        });
        let dm = DmDevice::try_new("dm-crypt0", 512, false, table).expect("create dm-crypt");

        let plain = [0x7Eu8; 512];
        dm.write_sync(1, &plain).expect("crypt write");
        // Backing ciphertext must differ from plaintext!
        let mut raw_cipher = [0u8; 512];
        backing.read_sync(1, &mut raw_cipher).expect("raw read");
        assert_ne!(raw_cipher, plain);
        // Decrypting read returns exact plaintext!
        let mut dec = [0u8; 512];
        dm.read_sync(1, &mut dec).expect("crypt read");
        assert_eq!(dec, plain);

        // Zero target always reads zeroes.
        let mut z = [0xffu8; 512];
        dm.read_sync(4, &mut z).expect("zero read");
        assert!(z.iter().all(|&b| b == 0));

        // Error target fails closed with Io.
        assert_eq!(dm.read_sync(6, &mut z), Err(BlockError::Io));
        assert_eq!(dm.write_sync(6, &plain), Err(BlockError::Io));

        // Atomic live table reload on the SAME Arc<DmDevice>: stage inactive -> suspend -> resume.
        let mut reload_tbl = Vec::new();
        reload_tbl.push(DmTableEntry {
            logical_start: 0,
            sector_count: 8,
            kind: DmTargetKind::Zero,
        });
        dm.stage_inactive_table(512, false, reload_tbl)
            .expect("stage inactive table");
        // Active table still serves crypt data before resume.
        let mut still_active = [0u8; 512];
        dm.read_sync(1, &mut still_active)
            .expect("active before resume");
        assert_eq!(still_active, plain);
        dm.set_suspended(true).expect("suspend unmounted dm");
        assert_eq!(
            dm.read_sync(1, &mut still_active),
            Err(BlockError::Suspended)
        );
        dm.set_suspended(false).expect("resume dm");
        // Same Arc<DmDevice> now serves the atomically swapped Zero table.
        dm.read_sync(1, &mut still_active)
            .expect("new table after resume");
        assert!(still_active.iter().all(|&b| b == 0));
    }

    #[test]
    fn dm_crypt_aes_xts_blocks_many_time_pad_and_tweaks_by_sector() {
        let key = [0x42u8; 32];
        let p1 = [0x11u8; 512];
        let mut p2 = [0x11u8; 512];
        p2[0] ^= 0x01; // Flip a single bit in block 0.

        let mut c1 = p1;
        let mut c2 = p2;
        crypt_encrypt_sector(&key, 7, &mut c1);
        crypt_encrypt_sector(&key, 7, &mut c2);

        // Under AES-XTS, flipping 1 plaintext bit avalanches across the 16-byte
        // cipher block, so `C1 ^ C2 != P1 ^ P2` (no stream-cipher keystream reuse).
        let diff_bytes = (0..16)
            .filter(|&i| (c1[i] ^ c2[i]) != (p1[i] ^ p2[i]))
            .count();
        assert!(
            diff_bytes >= 8,
            "expected AES block avalanche, got {diff_bytes}"
        );

        // Same plaintext on a different sector produces a different ciphertext.
        let mut c_other_sector = p1;
        crypt_encrypt_sector(&key, 8, &mut c_other_sector);
        assert_ne!(c1, c_other_sector);

        // Exact decryption roundtrip.
        crypt_decrypt_sector(&key, 7, &mut c1);
        crypt_decrypt_sector(&key, 7, &mut c2);
        crypt_decrypt_sector(&key, 8, &mut c_other_sector);
        assert_eq!(c1, p1);
        assert_eq!(c2, p2);
        assert_eq!(c_other_sector, p1);
    }

    #[test]
    fn block4_suspend_drains_without_rwlock_starvation_or_blocking_other_dm_status() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        use std::sync::Barrier;
        use std::thread;

        struct GatedBlockDev {
            name: String,
            entered_read: AtomicBool,
            release_read: AtomicBool,
        }

        impl BlockDevice for GatedBlockDev {
            fn name(&self) -> &str {
                &self.name
            }
            fn capacity_sectors(&self) -> u64 {
                8
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                self.entered_read.store(true, Ordering::Release);
                while !self.release_read.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
                buf.fill(0x3C);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }

        let gated = Arc::new(GatedBlockDev {
            name: String::from("gated0"),
            entered_read: AtomicBool::new(false),
            release_read: AtomicBool::new(false),
        });
        let other_backing = MemBlockDev::new("other0", 8);

        let name_a = "block4-test-a";
        let name_b = "block4-test-b";
        let dm_a = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
            let _ = reg.remove(name_a);
            let _ = reg.remove(name_b);
            let (_, dev_a) = reg.create(name_a).expect("create dm a");
            let (_, _dev_b) = reg.create(name_b).expect("create dm b");
            dev_a
        };

        registry_load_table(
            name_a,
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: gated.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("load dm a");
        registry_set_suspended(name_a, false).expect("activate dm a");

        registry_load_table(
            name_b,
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: other_backing,
                    start_sector: 0,
                },
            }],
        )
        .expect("load dm b");
        registry_set_suspended(name_b, false).expect("activate dm b");

        let stop_readers = Arc::new(AtomicBool::new(false));
        let suspend_started = Arc::new(Barrier::new(2));
        let dm_a_r1 = Arc::clone(&dm_a);
        let dm_a_r2 = Arc::clone(&dm_a);
        let stop1 = Arc::clone(&stop_readers);
        let stop2 = Arc::clone(&stop_readers);

        thread::scope(|scope| {
            // Two continuous readers on dm-a.
            scope.spawn(move || {
                let mut buf = [0u8; 512];
                while !stop1.load(Ordering::Acquire) {
                    let _ = dm_a_r1.read_sync(0, &mut buf);
                }
            });
            scope.spawn(move || {
                let mut buf = [0u8; 512];
                while !stop2.load(Ordering::Acquire) {
                    let _ = dm_a_r2.read_sync(0, &mut buf);
                }
            });

            // Wait until at least one reader is blocked inside the backing device.
            while !gated.entered_read.load(Ordering::Acquire) {
                core::hint::spin_loop();
            }

            // Start suspending dm-a while readers are active and blocked.
            let bar = Arc::clone(&suspend_started);
            let susp_handle = scope.spawn(move || {
                bar.wait();
                registry_set_suspended(name_a, true).expect("suspend dm a")
            });
            suspend_started.wait();

            // Wait until dm-a's suspended bit is published (meaning suspend
            // passed `state.write()` and is draining outside `GLOBAL_DM_REGISTRY`).
            while !dm_a.state.read().suspended {
                core::hint::spin_loop();
            }

            // Querying another DM device must succeed immediately while dm-a is draining.
            let info_b = GLOBAL_DM_REGISTRY
                .lock()
                .status(name_b)
                .expect("status dm b while dm a draining");
            assert_eq!(info_b.name, name_b);
            assert!(!info_b.suspended);

            // Release the blocked backing read: suspend must complete promptly
            // despite continuous readers, without starving on `state` RwLock.
            gated.release_read.store(true, Ordering::Release);
            let info_a = susp_handle.join().expect("suspend thread join");
            assert!(info_a.suspended);

            stop_readers.store(true, Ordering::Release);
        });

        let mut buf = [0u8; 512];
        assert_eq!(dm_a.read_sync(0, &mut buf), Err(BlockError::Suspended));

        let mut reg = GLOBAL_DM_REGISTRY.lock();
        let _ = reg.remove(name_a);
        let _ = reg.remove(name_b);
    }

    #[test]
    fn block5_mounted_dm_rejects_suspend_and_allows_live_reload_without_io_errors() {
        let backing_old = MemBlockDev::new("old0", 8);
        let backing_new = MemBlockDev::new("new0", 8);
        backing_old.write_sync(0, &[0x11u8; 512]).unwrap();
        backing_new.write_sync(0, &[0x22u8; 512]).unwrap();

        let dm = DmDevice::try_new(
            "dm-mounted",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing_old,
                    start_sector: 0,
                },
            }],
        )
        .expect("create mounted dm");

        dm.try_acquire_mount_holder().expect("acquire mount holder");
        // Mounted DM refuses separate suspend so ext2 cannot be poisoned.
        assert_eq!(dm.set_suspended(true), Err(BlockError::Busy));

        // Live atomic reload succeeds while mounted without exposing a suspended window.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing_new,
                    start_sector: 0,
                },
            }],
        )
        .expect("stage replacement table");

        dm.reload_inactive_table().expect("live reload");

        let mut buf = [0u8; 512];
        dm.read_sync(0, &mut buf).expect("read after live reload");
        assert!(buf.iter().all(|&b| b == 0x22));

        dm.release_mount_holder();
    }

    #[test]
    fn block7_bitsliced_sbox_and_ieee1619_aes128_xts_vectors() {
        // 1) Exhaustive 0..=255 oracle: bitsliced SubBytes & InvSubBytes match
        //    the FIPS 197 reference S-box / InvS-box tables on every input.
        for chunk_start in (0..256).step_by(64) {
            let mut input = [0u8; 64];
            for i in 0..64 {
                input[i] = (chunk_start + i) as u8;
            }
            let forward = bs_unpack_64(bs_sub_bytes(bs_pack_64(&input)));
            for i in 0..64 {
                assert_eq!(
                    forward[i],
                    AES_SBOX[chunk_start + i],
                    "SubBytes mismatch at {}",
                    chunk_start + i
                );
            }
            let inverse = bs_unpack_64(bs_inv_sub_bytes(bs_pack_64(&forward)));
            assert_eq!(inverse, input, "InvSubBytes roundtrip mismatch");
            let direct_inv = bs_unpack_64(bs_inv_sub_bytes(bs_pack_64(&input)));
            for i in 0..64 {
                assert_eq!(
                    direct_inv[i],
                    AES_INV_SBOX[chunk_start + i],
                    "InvSubBytes mismatch at {}",
                    chunk_start + i
                );
            }
        }

        // 2) IEEE 1619-2007 Annex B Test Vector 1 (AES-128-XTS):
        //    Key1 = 00..00, Key2 = 00..00, i = 0, P = 32 zero bytes.
        let key_v1 = [0u8; 32];
        let mut buf_v1 = [0u8; 32];
        let expected_v1: [u8; 32] = [
            0x91, 0x7c, 0xf6, 0x9e, 0xbd, 0x68, 0xb2, 0xec, 0x9b, 0x9f, 0xe9, 0xa3, 0xea, 0xdd,
            0xa6, 0x92, 0xcd, 0x43, 0xd2, 0xf5, 0x95, 0x98, 0xed, 0x85, 0x8c, 0x02, 0xc2, 0x65,
            0x2f, 0xbf, 0x92, 0x2e,
        ];
        crypt_encrypt_sector(&key_v1, 0, &mut buf_v1);
        assert_eq!(buf_v1, expected_v1, "IEEE 1619 Vector 1 encrypt mismatch");
        crypt_decrypt_sector(&key_v1, 0, &mut buf_v1);
        assert_eq!(buf_v1, [0u8; 32], "IEEE 1619 Vector 1 decrypt mismatch");

        // 3) IEEE 1619-2007 Annex B Test Vector 4 (AES-128-XTS, non-zero key & tweak):
        let key_v4: [u8; 32] = [
            0x27, 0x18, 0x28, 0x18, 0x28, 0x45, 0x90, 0x45, 0x23, 0x53, 0x60, 0x28, 0x74, 0x71,
            0x35, 0x26, 0x31, 0x41, 0x59, 0x26, 0x53, 0x58, 0x97, 0x93, 0x23, 0x84, 0x62, 0x64,
            0x33, 0x83, 0x27, 0x95,
        ];
        let mut buf_v4: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let orig_v4 = buf_v4;
        let expected_v4: [u8; 32] = [
            0x55, 0x5f, 0x52, 0xdf, 0x35, 0x54, 0x78, 0x53, 0xce, 0x1f, 0x81, 0xfc, 0x44, 0x43,
            0xed, 0x13, 0x7d, 0xce, 0x0a, 0xf6, 0x78, 0x16, 0x81, 0x1d, 0xdd, 0xe3, 0x02, 0x13,
            0x09, 0xed, 0xaf, 0x66,
        ];
        crypt_encrypt_sector(&key_v4, 0xff, &mut buf_v4);
        assert_eq!(buf_v4, expected_v4, "IEEE 1619 Vector 4 encrypt mismatch");
        crypt_decrypt_sector(&key_v4, 0xff, &mut buf_v4);
        assert_eq!(buf_v4, orig_v4, "IEEE 1619 Vector 4 decrypt mismatch");

        // 4) 512-byte sector roundtrip exercising the 4-block parallel loop,
        //    verified bit-for-bit against OpenSSL `aes-128-xts`.
        let mut sector = [0u8; 512];
        for (i, b) in sector.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        let orig_sector = sector;
        let expected_first32: [u8; 32] = [
            0xea, 0x33, 0x60, 0x5a, 0xc2, 0xc2, 0x25, 0xa2, 0x73, 0x96, 0xa8, 0x80, 0x38, 0xc9,
            0x2a, 0x28, 0x8a, 0x40, 0xa8, 0xf8, 0xdb, 0x4d, 0x2a, 0x43, 0x36, 0x8d, 0xdd, 0x4e,
            0xe7, 0xfc, 0x09, 0x69,
        ];
        let expected_last32: [u8; 32] = [
            0x43, 0xc6, 0x95, 0xa7, 0x2f, 0x46, 0xd1, 0xd3, 0xaa, 0xaf, 0x29, 0xf7, 0x86, 0x6b,
            0x1d, 0x4c, 0xa7, 0x05, 0x56, 0x98, 0xf9, 0xdc, 0x94, 0x67, 0x9d, 0xba, 0x54, 0x7f,
            0xc8, 0x43, 0xcc, 0x78,
        ];
        let sched = Aes128XtsSchedule::new(&key_v4);
        sched.encrypt_sector(0x1234_5678, &mut sector);
        assert_eq!(&sector[..32], &expected_first32);
        assert_eq!(&sector[480..512], &expected_last32);
        sched.decrypt_sector(0x1234_5678, &mut sector);
        assert_eq!(sector, orig_sector);
    }
}
