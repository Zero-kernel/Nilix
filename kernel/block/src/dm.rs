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
    ) -> Result<Self, BlockError> {
        if entries.is_empty()
            || entries.len() > DM_MAX_TARGETS
            || sector_size < DEFAULT_SECTOR_SIZE
            || !sector_size.is_power_of_two()
        {
            return Err(BlockError::Invalid);
        }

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
            acquired_parts = idx + 1;
        }

        Ok(Self {
            sector_size,
            total_sectors: expected_logical,
            read_only: any_ro,
            entries,
        })
    }

    fn find_entry(&self, logical_sector: u64) -> Option<&DmTableEntry> {
        self.entries.iter().find(|e| {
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
            let entry = self.find_entry(cur_sector).ok_or(BlockError::Invalid)?;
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
                    key,
                    iv_offset,
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    target.read_sync(start_sector + offset_in_entry, slice)?;
                    for s in 0..chunk_sectors {
                        let s_off = (s as usize) * ssz;
                        let iv = iv_offset.wrapping_add(cur_sector.wrapping_add(s));
                        crypt_transform_sector(key, iv, &mut slice[s_off..s_off + ssz]);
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

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = self.validate_io(sector, buf.len())?;
        let ssz = self.sector_size as usize;
        let mut cur_sector = sector;
        let mut done_sectors = 0u64;

        while done_sectors < total_req_sectors {
            let entry = self.find_entry(cur_sector).ok_or(BlockError::Invalid)?;
            let offset_in_entry = cur_sector - entry.logical_start;
            let avail = entry.sector_count - offset_in_entry;
            let chunk_sectors = (total_req_sectors - done_sectors).min(avail);
            let byte_start = (done_sectors as usize) * ssz;
            let byte_end = byte_start + (chunk_sectors as usize) * ssz;
            let slice = &buf[byte_start..byte_end];

            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    target.write_sync(start_sector + offset_in_entry, slice)?;
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    key,
                    iv_offset,
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    let mut enc = AdmittedVec::try_copy_from_slice(HeapClass::BlockingIo, slice)
                        .map_err(|_| BlockError::NoMem)?;
                    for s in 0..chunk_sectors {
                        let s_off = (s as usize) * ssz;
                        let iv = iv_offset.wrapping_add(cur_sector.wrapping_add(s));
                        crypt_transform_sector(
                            key,
                            iv,
                            &mut enc.as_mut_slice()[s_off..s_off + ssz],
                        );
                    }
                    target.write_sync(start_sector + offset_in_entry, enc.as_slice())?;
                }
                DmTargetKind::Zero => {}
                DmTargetKind::Error => {
                    return Err(BlockError::Io);
                }
            }

            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(buf.len())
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
    active: Option<DmTable>,
    inactive: Option<DmTable>,
    suspended: bool,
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
    /// Serializes partial-sector byte RMW writes while pinning one table generation.
    rmw_lock: Mutex<()>,
    /// Atomic holder admission and removal gate preventing concurrent open/mount
    /// claims once device removal begins and blocking sector-size changes while mounted.
    holder_gate: Mutex<DmHolderGate>,
}

/// Derive a deterministic 512-byte (or `sector_size`-byte) ChaCha-like sector
/// keystream from `(key, sector_iv)` and XOR it in-place over `sector_buf`.
/// Uses 8 quarter-rounds per 64-byte block (pure `no_std`, zero heap allocation).
pub fn crypt_transform_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8]) {
    #[inline]
    fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(7);
    }

    let mut base = [0u32; 16];
    base[0] = 0x6170_7865; // "expa"
    base[1] = 0x3320_646e; // "nd 3"
    base[2] = 0x7962_2d32; // "2-by"
    base[3] = 0x6b20_6574; // "te k"
    for i in 0..8 {
        let off = i * 4;
        base[4 + i] = u32::from_le_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
    }
    base[13] = (sector_iv & 0xffff_ffff) as u32;
    base[14] = (sector_iv >> 32) as u32;
    base[15] = 0x444d_4352; // "DMCR"

    for (blk_idx, chunk) in sector_buf.chunks_mut(64).enumerate() {
        let mut init = base;
        init[12] = blk_idx as u32;
        let mut work = init;
        for _ in 0..10 {
            qr(&mut work, 0, 4, 8, 12);
            qr(&mut work, 1, 5, 9, 13);
            qr(&mut work, 2, 6, 10, 14);
            qr(&mut work, 3, 7, 11, 15);
            qr(&mut work, 0, 5, 10, 15);
            qr(&mut work, 1, 6, 11, 12);
            qr(&mut work, 2, 7, 8, 13);
            qr(&mut work, 3, 4, 9, 14);
        }
        let mut ks = [0u8; 64];
        for i in 0..16 {
            let w = work[i].wrapping_add(init[i]).to_le_bytes();
            ks[i * 4..i * 4 + 4].copy_from_slice(&w);
        }
        for (b, k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= *k;
        }
    }
}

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
            }),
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
            }),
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
            }),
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
        let mut g = self.holder_gate.lock();
        if g.removing || g.open_holders > 0 || g.mount_holders > 0 {
            return Err(BlockError::Busy);
        }
        g.removing = true;
        drop(g);
        // Drop active and staged tables immediately so backing partition holders
        // are released even if a file-handle cache still pins the `Arc<DmDevice>`.
        let mut st = self.state.write();
        st.active = None;
        st.inactive = None;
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

    /// Suspend (`suspend = true`) or resume (`suspend = false`, atomically activating
    /// any staged `inactive` table after draining in-flight I/O via the write lock).
    /// Rejects incompatible sector-size promotion while a mounted filesystem holds the device.
    pub fn set_suspended(&self, suspend: bool) -> Result<(), BlockError> {
        let mut st = self.state.write();
        if suspend {
            st.suspended = true;
            return Ok(());
        }
        if let Some(ref next_table) = st.inactive {
            let cur_ssz = st
                .active
                .as_ref()
                .map(|t| t.sector_size)
                .unwrap_or(DEFAULT_SECTOR_SIZE);
            if next_table.sector_size != cur_ssz && self.holder_gate.lock().mount_holders > 0 {
                return Err(BlockError::Busy);
            }
        }
        if let Some(next_table) = st.inactive.take() {
            st.active = Some(next_table);
        }
        st.suspended = false;
        Ok(())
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
        let st = self.state.read();
        if st.suspended {
            return Err(BlockError::Busy);
        }
        let table = st.active.as_ref().ok_or(BlockError::Offline)?;
        table.read_sync(sector, buf)
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let _rmw = self.rmw_lock.lock();
        let st = self.state.read();
        if st.suspended {
            return Err(BlockError::Busy);
        }
        let table = st.active.as_ref().ok_or(BlockError::Offline)?;
        table.write_sync(sector, buf)
    }

    fn read_bytes_at(&self, offset: u64, buf: &mut [u8]) -> Option<Result<usize, BlockError>> {
        let res = (|| -> Result<usize, BlockError> {
            let st = self.state.read();
            if st.suspended {
                return Err(BlockError::Busy);
            }
            let table = st.active.as_ref().ok_or(BlockError::Offline)?;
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
            let st = self.state.read();
            if st.suspended {
                return Err(BlockError::Busy);
            }
            let table = st.active.as_ref().ok_or(BlockError::Offline)?;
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
        let st = self.state.read();
        if st.suspended {
            return Err(BlockError::Busy);
        }
        let table = st.active.as_ref().ok_or(BlockError::Offline)?;
        table.flush()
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
        // Hold `rmw_lock` on Write BIOs (same lock order as `write_bytes_at`:
        // `rmw_lock` -> `state.read()`) so full-sector BIO writes serialize with
        // partial-sector read-modify-write updates; hold ONE table read lock
        // across the entire multi-vector bio so suspend/resume drains atomically.
        // Both guards live strictly inside `result` so all driver locks are
        // released BEFORE invoking `bio.complete(result)`.
        let result = {
            let _rmw = matches!(bio.op, BioOp::Write).then(|| self.rmw_lock.lock());
            let st = self.state.read();
            if st.suspended {
                Err(BlockError::Busy)
            } else if let Some(table) = st.active.as_ref() {
                let ssz = table.sector_size as usize;
                match bio.op {
                    BioOp::Flush => table.flush().map(|()| 0),
                    BioOp::Read => {
                        let mut cur_sector = bio.sector;
                        let mut total = 0usize;
                        let mut err = None;
                        for vec in bio.vecs.as_mut_slice().iter_mut() {
                            let len = vec.len();
                            if len == 0 || (len % ssz) != 0 {
                                err = Some(BlockError::Invalid);
                                break;
                            }
                            match table.read_sync(cur_sector, vec.as_mut_slice()) {
                                Ok(n) => {
                                    total += n;
                                    cur_sector += (len / ssz) as u64;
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
                    BioOp::Write => {
                        let mut cur_sector = bio.sector;
                        let mut total = 0usize;
                        let mut err = None;
                        for vec in bio.vecs.as_slice().iter() {
                            let len = vec.len();
                            if len == 0 || (len % ssz) != 0 {
                                err = Some(BlockError::Invalid);
                                break;
                            }
                            match table.write_sync(cur_sector, vec.as_slice()) {
                                Ok(n) => {
                                    total += n;
                                    cur_sector += (len / ssz) as u64;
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
                    BioOp::Discard => Err(BlockError::NotSupported),
                }
            } else {
                Err(BlockError::Offline)
            }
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
        dm.set_suspended(true);
        assert_eq!(dm.read_sync(1, &mut still_active), Err(BlockError::Busy));
        dm.set_suspended(false);
        // Same Arc<DmDevice> now serves the atomically swapped Zero table.
        dm.read_sync(1, &mut still_active)
            .expect("new table after resume");
        assert!(still_active.iter().all(|&b| b == 0));
    }
}
