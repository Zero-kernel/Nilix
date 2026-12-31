//! Device-Mapper Virtual Block Devices (`dm-linear`, `dm-crypt`, `dm-zero`, `dm-error`)
//!
//! Provides Linux-compatible virtual block targets implementing [`BlockDevice`]:
//! - **`DmTargetKind::Linear`**: Maps a contiguous logical sector range onto a
//!   backing [`BlockDevice`] starting at `physical_start_sector` (supports
//!   concatenating multiple backing devices / partitions into one logical volume).
//! - **`DmTargetKind::Crypt`**: IEEE 1619 AES-128-XTS / AES-256-XTS sector
//!   encryption (constant-time bitsliced, zero lookup tables) layered
//!   transparently over a backing [`BlockDevice`].
//! - **`DmTargetKind::Zero`**: Reads return all zeroes; writes are discarded.
//! - **`DmTargetKind::Error`**: All reads and writes fail closed with `BlockError::Io`.
//!
//! All target tables are validated at construction time (contiguous logical
//! sector mapping, checked [`BlockGeometry`], sector-size compatibility, no
//! target overflow) and cross-target I/O requests are split cleanly at segment
//! boundaries.
//!
//! # Lock Ordering
//! Global and per-device DM locks follow a strict acyclic hierarchy:
//! `DM_LIFECYCLE_LOCK` / `BLOCK_RESCAN_LOCK` -> `DM_GRAPH_LOCK` -> `GLOBAL_DM_REGISTRY` -> `DmDevice::state`.
//! - `DmDevice::state` is a FIFO-fair [`TicketMutex`] held only for brief non-blocking
//!   metadata/state transitions (never nested across two `DmDevice` instances and never
//!   held across backing I/O or `inflight` drains).
//! - Control transitions (`Suspending`, `Reloading`, `Removing`) reserve their phase
//!   inside `DmDevice::state`, drop all DM locks before draining `inflight` I/O, and
//!   reacquire locks in strict order to commit or roll back.
//! - Retired [`DmTable`]s are always dropped strictly outside all DM locks.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering};
use mm::{AdmittedVec, HeapCharge, HeapClass};
use spin::mutex::TicketMutex;
use spin::Mutex;

use crate::{
    Bio, BioOp, BlockDevice, BlockError, BlockGeometry, DurabilityGuarantee, DEFAULT_SECTOR_SIZE,
};

/// Linux device-mapper major number (`253` / dynamic DM major).
pub const DM_DEV_MAJOR: u32 = 253;

/// Maximum targets in a single device-mapper table (must fit in `u64` `crypt_mask`).
pub const DM_MAX_TARGETS: usize = 64;
const _: () = assert!(DM_MAX_TARGETS <= 64);

/// Maximum acyclic stacking depth for nested DM devices (strictly bounds
/// allocation-free iterative mount-protection DFS stack frames).
const DM_MAX_STACK_DEPTH: usize = 32;

/// Target upper bound for reusable per-layer `dm-crypt` write scratch (bytes),
/// expanded to one full logical sector when `sector_size > 16 KiB` (up to 64 KiB).
const DM_CRYPT_SCRATCH_TARGET_BYTES: usize = 16 * 1024;

/// Bounded inline visited set for O(V + E) DM DAG traversals without heap
/// allocation for graphs up to 64 unique devices (spilling fallibly if larger).
struct PtrVisitedSet {
    inline: [usize; 64],
    inline_len: usize,
    overflow: Vec<usize>,
}

impl PtrVisitedSet {
    const fn new() -> Self {
        Self {
            inline: [0; 64],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn contains(&self, ptr: usize) -> bool {
        self.inline[..self.inline_len].contains(&ptr) || self.overflow.contains(&ptr)
    }

    /// Insert `ptr`; returns `Ok(true)` if newly inserted, `Ok(false)` if already present.
    fn try_insert(&mut self, ptr: usize) -> Result<bool, BlockError> {
        if self.contains(ptr) {
            return Ok(false);
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = ptr;
            self.inline_len += 1;
            return Ok(true);
        }
        self.overflow
            .try_reserve(1)
            .map_err(|_| BlockError::NoMem)?;
        self.overflow.push(ptr);
        Ok(true)
    }
}

/// Cipher and IV-tweak specification for a `dm-crypt` target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmCryptCipher {
    /// Standard Linux `dm-crypt` `aes-xts-plain64`:
    /// - 32-byte key (64 hex chars) -> IEEE 1619 AES-128-XTS
    /// - 64-byte key (128 hex chars) -> IEEE 1619 AES-256-XTS
    /// - 512-byte encryption units with target-relative `plain64` tweak:
    ///   `iv_offset.wrapping_add(logical_byte_offset_from_target_start / 512)`.
    AesXtsPlain64,
    /// Legacy Nilix AES-128-XTS format (32-byte key, device-logical-sector
    /// tweak `iv_offset.wrapping_add(logical_sector)` over one logical sector).
    /// Accepted on input as `"nilix-aes128-xts"` or deprecated alias
    /// `"nilix-chacha20-plain"`, and reported in `DM_TABLE_STATUS` as
    /// `"nilix-aes128-xts"`.
    NilixAes128Xts,
}

impl DmCryptCipher {
    /// Parse a `dm-crypt` cipher specification string from `DM_TABLE_LOAD`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "aes-xts-plain64" => Some(Self::AesXtsPlain64),
            "nilix-aes128-xts" | "nilix-chacha20-plain" => Some(Self::NilixAes128Xts),
            _ => None,
        }
    }

    /// Canonical algorithm identifier emitted in `DM_TABLE_STATUS`.
    #[inline]
    pub const fn status_name(self) -> &'static str {
        match self {
            Self::AesXtsPlain64 => "aes-xts-plain64",
            Self::NilixAes128Xts => "nilix-aes128-xts",
        }
    }

    /// True iff `key_bytes` is a supported raw XTS key length for this cipher.
    #[inline]
    pub const fn accepts_key_len(self, key_bytes: usize) -> bool {
        match self {
            Self::AesXtsPlain64 => key_bytes == 32 || key_bytes == 64,
            Self::NilixAes128Xts => key_bytes == 32,
        }
    }
}

/// Key material for a `dm-crypt` target, volatile-zeroized on [`Drop`].
pub enum DmCryptKey {
    /// 32-byte key (two 128-bit AES keys for IEEE 1619 AES-128-XTS).
    Aes128Xts([u8; 32]),
    /// 64-byte key (two 256-bit AES keys for IEEE 1619 AES-256-XTS).
    Aes256Xts([u8; 64]),
}

impl DmCryptKey {
    /// Raw key length in bytes (`32` for AES-128-XTS, `64` for AES-256-XTS).
    #[inline]
    pub const fn key_len(&self) -> usize {
        match self {
            Self::Aes128Xts(_) => 32,
            Self::Aes256Xts(_) => 64,
        }
    }

    #[inline]
    const fn redacted_hex(&self) -> &'static str {
        match self {
            Self::Aes128Xts(_) => {
                "0000000000000000000000000000000000000000000000000000000000000000"
            }
            Self::Aes256Xts(_) => {
                "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
            }
        }
    }

    fn ct_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Aes128Xts(a), Self::Aes128Xts(b)) => {
                let mut diff = 0u8;
                for i in 0..32 {
                    diff |= a[i] ^ b[i];
                }
                diff == 0
            }
            (Self::Aes256Xts(a), Self::Aes256Xts(b)) => {
                let mut diff = 0u8;
                for i in 0..64 {
                    diff |= a[i] ^ b[i];
                }
                diff == 0
            }
            _ => false,
        }
    }
}

impl Drop for DmCryptKey {
    fn drop(&mut self) {
        match self {
            Self::Aes128Xts(key) => zeroize_stack(key),
            Self::Aes256Xts(key) => zeroize_stack(key),
        }
    }
}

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
        cipher: DmCryptCipher,
        key: DmCryptKey,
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

/// RAII lease releasing one acquired partition open-holder reference on drop.
struct PartitionLease {
    device: Arc<dyn BlockDevice>,
}

impl Drop for PartitionLease {
    fn drop(&mut self) {
        if let Some(part) = self.device.as_partition_device() {
            part.dec_open_holders();
        }
    }
}

/// RAII lease releasing one acquired non-partition backing device binding lease
/// (e.g. `LoopBlockDevice::dm_backing_leases`) on table drop.
struct BackingLease {
    device: Arc<dyn BlockDevice>,
}

impl Drop for BackingLease {
    fn drop(&mut self) {
        self.device.release_dm_backing_lease();
    }
}

/// RAII wrapper around an admitted byte buffer that volatile-zeroizes its full
/// initialized slice on drop (ensuring plaintext/ciphertext scratch is wiped on
/// every normal, error, and early-return path).
///
/// Charged to [`HeapClass::Device`] (matching block-driver staging buffers) so
/// DM internal sector/crypt scratch does not compete with the caller's live
/// [`HeapClass::BlockingIo`] syscall or BIO payload buffer under the per-owner
/// 128 KiB `BlockingIo` cap, allowing aligned and unaligned 64 KiB reads/writes
/// across stacked DM layers to complete within a single DM generation.
struct ZeroizingAdmittedBuf {
    buf: AdmittedVec<u8>,
}

impl ZeroizingAdmittedBuf {
    fn try_zeroed(len: usize) -> Result<Self, BlockError> {
        let buf = AdmittedVec::try_zeroed(HeapClass::Device, len).map_err(|_| BlockError::NoMem)?;
        Ok(Self { buf })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    #[inline]
    fn len(&self) -> usize {
        self.buf.len()
    }
}

impl Drop for ZeroizingAdmittedBuf {
    fn drop(&mut self) {
        zeroize_stack(self.buf.as_mut_slice());
    }
}

const LEASE_NONE: u8 = 0;
const LEASE_STAGED: u8 = 1;
const LEASE_ACTIVE: u8 = 2;

/// Validated device-mapper mapping table snapshot.
struct DmTable {
    sector_size: u32,
    total_sectors: u64,
    read_only: bool,
    entries: Vec<DmTableEntry>,
    /// Bitmask of `Crypt` target indices (`0..entries.len()`).
    crypt_mask: u64,
    /// Compactly packed AES-XTS key schedules for `Crypt` targets ONLY
    /// (zero heap allocation for linear/zero/error tables), wiped on `Drop`.
    crypt_schedules: Vec<AesXtsSchedule>,
    /// Deduplicated backing `DmDevice` references held by this table (preserving
    /// exact backing device identity for dependency leases and mount protection).
    unique_backing_dms: Vec<Arc<dyn BlockDevice>>,
    /// RAII backing binding leases (e.g. loop whole-disk and partition-parent
    /// devices) released BEFORE `_partition_leases` on table drop so loop
    /// `dm_backing_leases` hits zero before `PartitionLease::drop` triggers
    /// `on_loop_partition_holder_released` -> `try_autoclear`.
    _backing_leases: Vec<BackingLease>,
    /// RAII partition holder leases released automatically on table drop.
    _partition_leases: Vec<PartitionLease>,
    /// Tracks whether this table currently holds `staged` or `active` dependent
    /// leases on `unique_backing_dms` (`LEASE_NONE` for unpublished candidates).
    lease_role: AtomicU8,
    /// Active I/O requests executing against this table generation. Incremented
    /// under `DmDevice::state.lock()` before releasing the lock and decremented
    /// by `DmInflightGuard::drop`.
    inflight: AtomicUsize,
    /// Admitted `HeapClass::Device` charge covering retained table storage
    /// (`Arc<DmTable>`, `entries`, `crypt_schedules`, `unique_backing_dms`,
    /// `_partition_leases`, and `_backing_leases`). Declared last so Rust drops
    /// all retained table fields first in declaration order before releasing
    /// admission.
    _table_charge: HeapCharge,
}

impl Drop for DmTable {
    fn drop(&mut self) {
        let role = self.lease_role.swap(LEASE_NONE, Ordering::AcqRel);
        if role != LEASE_NONE {
            for backing in &self.unique_backing_dms {
                if let Some(dm) = backing.as_dm_device() {
                    dm.release_dependent_lease(role);
                }
            }
        }
        // After `Drop::drop` finishes, Rust drops struct fields in declaration
        // order: `entries`, `crypt_schedules` (zeroizing keys),
        // `unique_backing_dms`, `_backing_leases` (releasing loop binding
        // leases FIRST), `_partition_leases` (releasing partition holders and
        // triggering loop autoclear), and finally `_table_charge` (refunding
        // `HeapClass::Device`).
    }
}

/// Privately validated and key-expanded DM table candidate ready for short
/// transactional commit under `DM_GRAPH_LOCK` / `GLOBAL_DM_REGISTRY`.
pub struct DmPreparedTable {
    table: Arc<DmTable>,
}

impl DmPreparedTable {
    /// Validate target layout, checked geometry, and expand any AES-128-XTS key
    /// schedules privately outside `BLOCK_RESCAN_LOCK`, `DM_GRAPH_LOCK`, and
    /// `GLOBAL_DM_REGISTRY`.
    pub fn try_prepare(
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<Self, BlockError> {
        let table = DmTable::try_new_unpublished(sector_size, read_only, entries)?;
        Ok(Self { table })
    }

    /// Iterator over backing block devices referenced by this candidate table
    /// (used by VFS `DM_TABLE_LOAD` to check mount/exclusive-open conflicts under
    /// `BLOCK_RESCAN_LOCK` before committing).
    pub fn backing_devices(&self) -> impl Iterator<Item = &Arc<dyn BlockDevice>> {
        self.table.entries.iter().filter_map(|e| match &e.kind {
            DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => {
                Some(target)
            }
            DmTargetKind::Zero | DmTargetKind::Error => None,
        })
    }
}

/// Opaque container of retired tables returned from short lock-held transitions
/// so callers drop them strictly outside all VFS and DM locks.
pub struct DmRetiredTables {
    _active: Option<Arc<DmTable>>,
    _inactive: Option<Arc<DmTable>>,
}

impl DmRetiredTables {
    const fn empty() -> Self {
        Self {
            _active: None,
            _inactive: None,
        }
    }

    /// Return `true` iff at least one table generation was actually retired.
    pub fn has_tables(&self) -> bool {
        self._active.is_some() || self._inactive.is_some()
    }
}

/// Reservation handle for two-phase DM device removal.
///
/// While alive, the slot remains visible in `GLOBAL_DM_REGISTRY` (preserving
/// `is_device_referenced` and same-name creation exclusion) while rejecting all
/// new I/O, opens, mounts, and dependent leases.
///
/// If dropped without calling [`Self::drain`], `Drop` automatically restores
/// the device's prior stable phase (`Open` or `Suspended`) so a registry slot
/// can never be stranded in `DmPhase::Removing`.
#[must_use]
pub struct DmRemovalReservation {
    name: String,
    dev_name: String,
    device: Arc<DmDevice>,
    drain_table: Option<Arc<DmTable>>,
    prev_phase: DmPhase,
    completed: bool,
}

/// Proof token returned by [`DmRemovalReservation::drain`] guaranteeing that
/// old-generation in-flight I/O has drained before finalization.
///
/// If dropped without calling [`registry_finalize_removal`], `Drop` restores
/// the device's prior stable phase so the slot is never permanently stranded.
#[must_use]
pub struct DrainedRemovalReservation {
    name: String,
    dev_name: String,
    device: Arc<DmDevice>,
    prev_phase: DmPhase,
    completed: bool,
}

impl DmRemovalReservation {
    /// Wait for any old-generation in-flight I/O to complete and consume this
    /// reservation into a [`DrainedRemovalReservation`]. Must be called
    /// strictly outside `DM_LIFECYCLE_LOCK`, `DM_GRAPH_LOCK`, `GLOBAL_DM_REGISTRY`,
    /// and `DmDevice::state`.
    pub fn drain(mut self) -> DrainedRemovalReservation {
        if let Some(ref old) = self.drain_table {
            DmDevice::drain_table_inflight(old);
        }
        self.completed = true;
        let name = core::mem::take(&mut self.name);
        let dev_name = core::mem::take(&mut self.dev_name);
        let device = Arc::clone(&self.device);
        let prev_phase = self.prev_phase;
        DrainedRemovalReservation {
            name,
            dev_name,
            device,
            prev_phase,
            completed: false,
        }
    }

    /// Backing kernel device name (`dm-N`).
    pub fn dev_name(&self) -> &str {
        &self.dev_name
    }
}

impl Drop for DmRemovalReservation {
    fn drop(&mut self) {
        if !self.completed {
            self.device.rollback_removal_phase(self.prev_phase);
        }
    }
}

impl DrainedRemovalReservation {
    /// Backing kernel device name (`dm-N`).
    pub fn dev_name(&self) -> &str {
        &self.dev_name
    }
}

impl Drop for DrainedRemovalReservation {
    fn drop(&mut self) {
        if !self.completed {
            self.device.rollback_removal_phase(self.prev_phase);
        }
    }
}

fn push_unique_dm(list: &mut Vec<Arc<dyn BlockDevice>>, target: &Arc<dyn BlockDevice>) -> bool {
    let ptr = Arc::as_ptr(target) as *const () as usize;
    if list
        .iter()
        .any(|existing| (Arc::as_ptr(existing) as *const () as usize) == ptr)
    {
        return true;
    }
    if list.try_reserve(1).is_err() {
        return false;
    }
    list.push(Arc::clone(target));
    true
}

impl DmTable {
    /// Construct a validated, key-expanded table WITHOUT acquiring backing DM
    /// dependent leases yet (`lease_role == LEASE_NONE`). Partition holder leases
    /// are acquired via RAII [`PartitionLease`]s so any later failure rolls back
    /// automatically.
    fn try_new_unpublished(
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

        let mut crypt_count = 0usize;
        let mut part_count = 0usize;
        let mut dm_ref_count = 0usize;
        let mut backing_lease_count = 0usize;
        let mut expected_logical = 0u64;
        let mut any_ro = read_only;
        for entry in &entries {
            if entry.sector_count == 0 || entry.logical_start != expected_logical {
                return Err(BlockError::Invalid);
            }
            expected_logical = expected_logical
                .checked_add(entry.sector_count)
                .ok_or(BlockError::Invalid)?;
            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => {
                    let phys_end = start_sector.checked_add(entry.sector_count);
                    if target.sector_size() != sector_size
                        || phys_end.is_none_or(|e| e > target.capacity_sectors())
                    {
                        return Err(BlockError::Invalid);
                    }
                    if let Some(part) = target.as_partition_device() {
                        if !part.fits_parent_geometry() {
                            return Err(BlockError::Invalid);
                        }
                        part_count += 1;
                        backing_lease_count += 1;
                    } else if target.as_dm_device().is_some() {
                        dm_ref_count += 1;
                    } else {
                        backing_lease_count += 1;
                    }
                    if target.is_read_only() {
                        any_ro = true;
                    }
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    cipher,
                    key,
                    ..
                } => {
                    if !cipher.accepts_key_len(key.key_len()) {
                        return Err(BlockError::Invalid);
                    }
                    let phys_end = start_sector.checked_add(entry.sector_count);
                    if target.sector_size() != sector_size
                        || phys_end.is_none_or(|e| e > target.capacity_sectors())
                    {
                        return Err(BlockError::Invalid);
                    }
                    crypt_count += 1;
                    if let Some(part) = target.as_partition_device() {
                        if !part.fits_parent_geometry() {
                            return Err(BlockError::Invalid);
                        }
                        part_count += 1;
                        backing_lease_count += 1;
                    } else if target.as_dm_device().is_some() {
                        dm_ref_count += 1;
                    } else {
                        backing_lease_count += 1;
                    }
                    if target.is_read_only() {
                        any_ro = true;
                    }
                }
                DmTargetKind::Zero | DmTargetKind::Error => {}
            }
        }

        // Validate complete logical byte geometry (catches sector_size > 64 KiB
        // and total_sectors * sector_size overflow on large Zero targets).
        let _ = BlockGeometry::from_logical(sector_size, expected_logical)?;

        // Reserve conservative `HeapClass::Device` admission using shared layout
        // helpers (`arc_charge_bytes` / `vec_charge_bytes`) BEFORE allocating
        // schedules or leases so budget exhaustion fails closed and rejected or
        // retired generations refund automatically on drop.
        let arc_bytes =
            mm::heap_admission::arc_charge_bytes::<DmTable>().map_err(|_| BlockError::NoMem)?;
        let entries_bytes =
            mm::heap_admission::vec_charge_bytes::<DmTableEntry>(entries.capacity())
                .map_err(|_| BlockError::NoMem)?;
        let schedule_bytes = mm::heap_admission::vec_charge_bytes::<AesXtsSchedule>(crypt_count)
            .map_err(|_| BlockError::NoMem)?;
        let leases_bytes = mm::heap_admission::vec_charge_bytes::<PartitionLease>(part_count)
            .map_err(|_| BlockError::NoMem)?;
        let backing_leases_bytes =
            mm::heap_admission::vec_charge_bytes::<BackingLease>(backing_lease_count)
                .map_err(|_| BlockError::NoMem)?;
        let dm_refs_bytes =
            mm::heap_admission::vec_charge_bytes::<Arc<dyn BlockDevice>>(dm_ref_count)
                .map_err(|_| BlockError::NoMem)?;
        let table_charge_bytes = arc_bytes
            .checked_add(entries_bytes)
            .and_then(|v| v.checked_add(schedule_bytes))
            .and_then(|v| v.checked_add(leases_bytes))
            .and_then(|v| v.checked_add(backing_leases_bytes))
            .and_then(|v| v.checked_add(dm_refs_bytes))
            .ok_or(BlockError::NoMem)?;
        let mut table_reservation =
            mm::heap_admission::try_reserve(HeapClass::Device, table_charge_bytes)
                .map_err(|_| BlockError::NoMem)?;

        let mut crypt_schedules = Vec::new();
        if crypt_count > 0 {
            crypt_schedules
                .try_reserve_exact(crypt_count)
                .map_err(|_| BlockError::NoMem)?;
        }

        let mut partition_leases = Vec::new();
        if part_count > 0 {
            partition_leases
                .try_reserve_exact(part_count)
                .map_err(|_| BlockError::NoMem)?;
        }

        let mut backing_leases = Vec::new();
        if backing_lease_count > 0 {
            backing_leases
                .try_reserve_exact(backing_lease_count)
                .map_err(|_| BlockError::NoMem)?;
        }

        let mut unique_backing_dms: Vec<Arc<dyn BlockDevice>> = Vec::new();
        let mut crypt_mask = 0u64;

        for (idx, entry) in entries.iter().enumerate() {
            match &entry.kind {
                DmTargetKind::Linear { target, .. } => {
                    if let Some(part) = target.as_partition_device() {
                        part.inc_open_holders()?;
                        partition_leases.push(PartitionLease {
                            device: Arc::clone(target),
                        });
                        part.parent().try_acquire_dm_backing_lease()?;
                        backing_leases.push(BackingLease {
                            device: Arc::clone(part.parent()),
                        });
                    } else if target.as_dm_device().is_some() {
                        if !push_unique_dm(&mut unique_backing_dms, target) {
                            return Err(BlockError::NoMem);
                        }
                    } else {
                        target.try_acquire_dm_backing_lease()?;
                        backing_leases.push(BackingLease {
                            device: Arc::clone(target),
                        });
                    }
                }
                DmTargetKind::Crypt { target, key, .. } => {
                    if let Some(part) = target.as_partition_device() {
                        part.inc_open_holders()?;
                        partition_leases.push(PartitionLease {
                            device: Arc::clone(target),
                        });
                        part.parent().try_acquire_dm_backing_lease()?;
                        backing_leases.push(BackingLease {
                            device: Arc::clone(part.parent()),
                        });
                    } else if target.as_dm_device().is_some() {
                        if !push_unique_dm(&mut unique_backing_dms, target) {
                            return Err(BlockError::NoMem);
                        }
                    } else {
                        target.try_acquire_dm_backing_lease()?;
                        backing_leases.push(BackingLease {
                            device: Arc::clone(target),
                        });
                    }
                    crypt_mask |= 1u64 << idx;
                    crypt_schedules.push(AesXtsSchedule::from_key(key));
                }
                DmTargetKind::Zero | DmTargetKind::Error => {}
            }
        }

        let actual_schedule_bytes =
            mm::heap_admission::vec_charge_bytes::<AesXtsSchedule>(crypt_schedules.capacity())
                .map_err(|_| BlockError::NoMem)?;
        let actual_leases_bytes =
            mm::heap_admission::vec_charge_bytes::<PartitionLease>(partition_leases.capacity())
                .map_err(|_| BlockError::NoMem)?;
        let actual_backing_leases_bytes =
            mm::heap_admission::vec_charge_bytes::<BackingLease>(backing_leases.capacity())
                .map_err(|_| BlockError::NoMem)?;
        let actual_dm_refs_bytes = mm::heap_admission::vec_charge_bytes::<Arc<dyn BlockDevice>>(
            unique_backing_dms.capacity(),
        )
        .map_err(|_| BlockError::NoMem)?;
        let actual_charge_bytes = arc_bytes
            .checked_add(entries_bytes)
            .and_then(|v| v.checked_add(actual_schedule_bytes))
            .and_then(|v| v.checked_add(actual_leases_bytes))
            .and_then(|v| v.checked_add(actual_backing_leases_bytes))
            .and_then(|v| v.checked_add(actual_dm_refs_bytes))
            .ok_or(BlockError::NoMem)?;
        if actual_charge_bytes != table_charge_bytes {
            table_reservation
                .resize(actual_charge_bytes)
                .map_err(|_| BlockError::NoMem)?;
        }
        let table_charge = table_reservation.commit().map_err(|_| BlockError::NoMem)?;

        let table = Self {
            sector_size,
            total_sectors: expected_logical,
            read_only: any_ro,
            entries,
            crypt_mask,
            crypt_schedules,
            unique_backing_dms,
            _partition_leases: partition_leases,
            _backing_leases: backing_leases,
            lease_role: AtomicU8::new(LEASE_NONE),
            inflight: AtomicUsize::new(0),
            _table_charge: table_charge,
        };
        Arc::try_new(table).map_err(|_| BlockError::NoMem)
    }

    #[inline]
    fn crypt_schedule(&self, entry_idx: usize) -> Option<&AesXtsSchedule> {
        let bit = 1u64 << entry_idx;
        if (self.crypt_mask & bit) == 0 {
            return None;
        }
        let packed_idx = (self.crypt_mask & (bit - 1)).count_ones() as usize;
        self.crypt_schedules.get(packed_idx)
    }

    /// Encrypt or decrypt `chunk_sectors` logical sectors starting at `cur_sector`
    /// within a single `Crypt` table entry according to its [`DmCryptCipher`].
    #[allow(clippy::too_many_arguments)]
    fn crypt_entry_range(
        &self,
        entry: &DmTableEntry,
        sched: &AesXtsSchedule,
        cipher: DmCryptCipher,
        iv_offset: u64,
        cur_sector: u64,
        chunk_sectors: u64,
        buf: &mut [u8],
        encrypt: bool,
    ) {
        match cipher {
            DmCryptCipher::AesXtsPlain64 => {
                // Standard Linux dm-crypt `aes-xts-plain64`: 512-byte encryption
                // units with target-relative plain64 tweak:
                //   iv = iv_offset + (logical_byte_offset_from_target_start / 512).
                let unit_bytes = DEFAULT_SECTOR_SIZE as usize;
                let units_per_sector = (self.sector_size / DEFAULT_SECTOR_SIZE) as u64;
                let offset_in_entry = cur_sector - entry.logical_start;
                let base_unit_512 = offset_in_entry.wrapping_mul(units_per_sector);
                let total_units_512 = chunk_sectors.wrapping_mul(units_per_sector);
                for u in 0..total_units_512 {
                    let u_off = (u as usize) * unit_bytes;
                    let iv = iv_offset.wrapping_add(base_unit_512.wrapping_add(u));
                    sched.crypt_sector(iv, &mut buf[u_off..u_off + unit_bytes], encrypt);
                }
            }
            DmCryptCipher::NilixAes128Xts => {
                // Legacy Nilix numbering: device-logical-sector tweak over one
                // logical sector unit (`iv = iv_offset + cur_sector + s`).
                let ssz = self.sector_size as usize;
                for s in 0..chunk_sectors {
                    let s_off = (s as usize) * ssz;
                    let iv = iv_offset.wrapping_add(cur_sector.wrapping_add(s));
                    sched.crypt_sector(iv, &mut buf[s_off..s_off + ssz], encrypt);
                }
            }
        }
    }

    fn durability(&self) -> DurabilityGuarantee {
        let mut visited = PtrVisitedSet::new();
        self.durability_visited(&mut visited)
    }

    fn durability_visited(&self, visited: &mut PtrVisitedSet) -> DurabilityGuarantee {
        let mut strongest = DurabilityGuarantee::WriteThrough;
        for entry in &self.entries {
            if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                &entry.kind
            {
                let ptr = Arc::as_ptr(target) as *const () as usize;
                match visited.try_insert(ptr) {
                    Ok(false) => continue,
                    Ok(true) => {}
                    Err(_) => return DurabilityGuarantee::Unsupported,
                }
                let d = if let Some(child_dm) = target.as_dm_device() {
                    child_dm.durability_visited(visited)
                } else {
                    target.durability()
                };
                match d {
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

    /// Return `true` iff any target covering `[sector, sector + sectors)` is `Crypt`.
    fn range_has_crypt(&self, sector: u64, total_req_sectors: u64) -> Result<bool, BlockError> {
        if self.crypt_mask == 0 {
            return Ok(false);
        }
        let mut scan_sector = sector;
        let mut scan_done = 0u64;
        while scan_done < total_req_sectors {
            let entry_idx = self
                .find_entry_idx(scan_sector)
                .ok_or(BlockError::Invalid)?;
            if (self.crypt_mask & (1u64 << entry_idx)) != 0 {
                return Ok(true);
            }
            let entry = &self.entries[entry_idx];
            let offset_in_entry = scan_sector - entry.logical_start;
            let chunk_sectors =
                (total_req_sectors - scan_done).min(entry.sector_count - offset_in_entry);
            scan_sector += chunk_sectors;
            scan_done += chunk_sectors;
        }
        Ok(false)
    }

    /// Compute the bounded reusable scratch buffer length in bytes for `Crypt`
    /// writes on this table: up to 16 KiB target, at least one logical sector
    /// (supporting valid logical sectors up to 64 KiB), and capped by `max_req_bytes`.
    fn crypt_scratch_bytes(&self, max_req_bytes: usize) -> Result<usize, BlockError> {
        let ssz = self.sector_size as usize;
        let target_sectors = (DM_CRYPT_SCRATCH_TARGET_BYTES / ssz).max(1);
        let max_sectors = (max_req_bytes / ssz).max(1);
        let chunk_sectors = target_sectors.min(max_sectors);
        chunk_sectors.checked_mul(ssz).ok_or(BlockError::TooLarge)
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
                    let n = target.read_sync(start_sector + offset_in_entry, slice)?;
                    if n != slice.len() {
                        return Err(BlockError::Io);
                    }
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    cipher,
                    iv_offset,
                    ..
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    let sched = self.crypt_schedule(entry_idx).ok_or(BlockError::Invalid)?;
                    let n = target.read_sync(start_sector + offset_in_entry, slice)?;
                    if n != slice.len() {
                        return Err(BlockError::Io);
                    }
                    self.crypt_entry_range(
                        entry,
                        sched,
                        *cipher,
                        *iv_offset,
                        cur_sector,
                        chunk_sectors,
                        slice,
                        false,
                    );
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

    /// Submit a bounded request whose `Crypt` segments have already been
    /// encrypted into `pre_enc` (aligned 1:1 with `buf`), verifying exact
    /// backing byte counts and normalizing late `NoMem`/`Suspended`/`Offline`
    /// errors to `BlockError::Io` once any backing write has been submitted.
    fn submit_write_preencrypted(
        &self,
        sector: u64,
        buf: &[u8],
        pre_enc: Option<&[u8]>,
        submitted_any: &mut bool,
    ) -> Result<usize, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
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

            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    let slice = &buf[byte_start..byte_end];
                    let n = match target.write_sync(start_sector + offset_in_entry, slice) {
                        Ok(n) => n,
                        Err(
                            BlockError::NoMem
                            | BlockError::Suspended
                            | BlockError::Offline
                            | BlockError::Busy,
                        ) if *submitted_any => {
                            return Err(BlockError::Io);
                        }
                        Err(e) => return Err(e),
                    };
                    *submitted_any = true;
                    if n != slice.len() {
                        return Err(BlockError::Io);
                    }
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    ..
                } => {
                    if target.sector_size() != self.sector_size {
                        return Err(BlockError::Invalid);
                    }
                    let enc_buf = pre_enc.ok_or(BlockError::Invalid)?;
                    let slice = &enc_buf[byte_start..byte_end];
                    let n = match target.write_sync(start_sector + offset_in_entry, slice) {
                        Ok(n) => n,
                        Err(
                            BlockError::NoMem
                            | BlockError::Suspended
                            | BlockError::Offline
                            | BlockError::Busy,
                        ) if *submitted_any => {
                            return Err(BlockError::Io);
                        }
                        Err(e) => return Err(e),
                    };
                    *submitted_any = true;
                    if n != slice.len() {
                        return Err(BlockError::Io);
                    }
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

    /// Submit a mutable buffer whose `Crypt` segments have already been
    /// encrypted in place, forwarding `&mut [u8]` directly to any stacked child
    /// `DmDevice::write_sync_in_place` so multi-layer `dm-crypt` stacks reuse a
    /// single caller/outer scratch buffer with zero additional allocations.
    fn submit_write_in_place(
        &self,
        sector: u64,
        buf: &mut [u8],
        submitted_any: &mut bool,
    ) -> Result<usize, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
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
                    let slice = &mut buf[byte_start..byte_end];
                    let phys = start_sector + offset_in_entry;
                    let write_res = if let Some(child_dm) = target.as_dm_device() {
                        child_dm.write_sync_in_place(phys, slice)
                    } else {
                        target.write_sync(phys, slice)
                    };
                    let n = match write_res {
                        Ok(n) => n,
                        Err(
                            BlockError::NoMem
                            | BlockError::Suspended
                            | BlockError::Offline
                            | BlockError::Busy,
                        ) if *submitted_any => {
                            return Err(BlockError::Io);
                        }
                        Err(e) => return Err(e),
                    };
                    *submitted_any = true;
                    if n != slice.len() {
                        return Err(BlockError::Io);
                    }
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

    /// Encrypt all `Crypt` segments in `buf` **in place** outside `rmw_lock`.
    /// Non-`Crypt` (`Linear`/`Zero`/`Error`) segments are left untouched.
    fn encrypt_slice_in_place(&self, sector: u64, buf: &mut [u8]) -> Result<(), BlockError> {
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
            if let DmTargetKind::Crypt {
                cipher, iv_offset, ..
            } = &entry.kind
            {
                let sched = self.crypt_schedule(entry_idx).ok_or(BlockError::Invalid)?;
                let dst = &mut buf[byte_start..byte_end];
                self.crypt_entry_range(
                    entry,
                    sched,
                    *cipher,
                    *iv_offset,
                    cur_sector,
                    chunk_sectors,
                    dst,
                    true,
                );
            }
            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(())
    }

    /// Submit a sector-aligned write of arbitrary length while keeping ALL
    /// AES-128-XTS encryption strictly OUTSIDE `rmw_lock`: each bounded chunk
    /// (`<= scratch.len()`) is copied & encrypted in place unlocked, then
    /// `rmw_lock` is held only for submitting that chunk (forwarding `&mut`
    /// scratch in place through any stacked child `DmDevice`).
    fn write_aligned_unlocked(
        &self,
        rmw_lock: &PreemptMutex,
        sector: u64,
        buf: &[u8],
        mut scratch: Option<&mut ZeroizingAdmittedBuf>,
        submitted_any: &mut bool,
    ) -> Result<usize, BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = self.validate_io(sector, buf.len())?;
        let ssz = self.sector_size as usize;
        if scratch.is_none() {
            let _rmw = rmw_lock.lock();
            return self.submit_write_preencrypted(sector, buf, None, submitted_any);
        }

        let mut cur_sector = sector;
        let mut done_sectors = 0u64;
        while done_sectors < total_req_sectors {
            let sc = scratch.as_deref_mut().ok_or(BlockError::Invalid)?;
            let cap_sectors = (sc.len() / ssz) as u64;
            if cap_sectors == 0 {
                return Err(BlockError::Invalid);
            }
            let chunk_sectors = (total_req_sectors - done_sectors).min(cap_sectors);
            let byte_start = (done_sectors as usize) * ssz;
            let byte_len = (chunk_sectors as usize) * ssz;
            let chunk = &buf[byte_start..byte_start + byte_len];

            let work = &mut sc.as_mut_slice()[..byte_len];
            work.copy_from_slice(chunk);
            self.encrypt_slice_in_place(cur_sector, work)?;
            {
                let _rmw = rmw_lock.lock();
                let n = self.submit_write_in_place(cur_sector, work, submitted_any)?;
                if n != byte_len {
                    return Err(BlockError::Io);
                }
            }
            cur_sector += chunk_sectors;
            done_sectors += chunk_sectors;
        }
        Ok(buf.len())
    }

    fn flush(&self) -> Result<(), BlockError> {
        let mut visited = PtrVisitedSet::new();
        self.flush_visited(&mut visited)
    }

    fn flush_visited(&self, visited: &mut PtrVisitedSet) -> Result<(), BlockError> {
        for entry in &self.entries {
            match &entry.kind {
                DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => {
                    let ptr = Arc::as_ptr(target) as *const () as usize;
                    if !visited.try_insert(ptr)? {
                        continue;
                    }
                    if let Some(child_dm) = target.as_dm_device() {
                        child_dm.flush_visited(visited)?;
                    } else {
                        target.flush()?;
                    }
                }
                DmTargetKind::Zero => {}
                DmTargetKind::Error => return Err(BlockError::Io),
            }
        }
        Ok(())
    }

    /// Establish a durability barrier on all reachable real backing block
    /// devices before switching away from a writable old table during reload.
    ///
    /// - Deduplicates shared devices across the entire reachable DM DAG.
    /// - Virtual targets (`Zero`, `Error`) have no backing write cache and do
    ///   not block reloading off an error table.
    /// - Real backing targets must satisfy [`DurabilityGuarantee`]:
    ///   - `WriteThrough`: already durable on completion.
    ///   - `FlushBarrier`: `target.flush()` must succeed (`Ok(())`).
    ///   - `Unsupported`: fail closed with `BlockError::NotSupported`.
    fn flush_backing_targets(&self) -> Result<(), BlockError> {
        let mut visited = PtrVisitedSet::new();
        self.flush_backing_targets_visited(&mut visited)
    }

    fn flush_backing_targets_visited(&self, visited: &mut PtrVisitedSet) -> Result<(), BlockError> {
        for entry in &self.entries {
            match &entry.kind {
                DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => {
                    let ptr = Arc::as_ptr(target) as *const () as usize;
                    if !visited.try_insert(ptr)? {
                        continue;
                    }
                    if let Some(child_dm) = target.as_dm_device() {
                        child_dm.flush_backing_targets_visited(visited)?;
                    } else {
                        match target.durability() {
                            DurabilityGuarantee::WriteThrough => {}
                            DurabilityGuarantee::FlushBarrier => target.flush()?,
                            DurabilityGuarantee::Unsupported => {
                                return Err(BlockError::NotSupported);
                            }
                        }
                    }
                }
                DmTargetKind::Zero | DmTargetKind::Error => {}
            }
        }
        Ok(())
    }

    /// Snapshot target specs in Linux 512-byte sector units for `DM_TABLE_STATUS`
    /// using fallible string preallocation (zero infallible `format!`).
    /// Must be called outside `DmDevice::state` / `GLOBAL_DM_REGISTRY` on a cloned
    /// `Arc<DmTable>`.
    fn try_specs_512(&self, want_table: bool) -> Result<Vec<DmTargetSpecInfo>, BlockError> {
        use core::fmt::Write as _;
        let factor = (self.sector_size / DEFAULT_SECTOR_SIZE) as u64;
        let mut out = Vec::new();
        out.try_reserve_exact(self.entries.len())
            .map_err(|_| BlockError::NoMem)?;
        for entry in &self.entries {
            let (target_type, params) = match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                } => {
                    let mut s = String::new();
                    if want_table {
                        let name = target.name();
                        // "/dev/" (5) + name + " " (1) + u64 max (20)
                        s.try_reserve_exact(name.len().saturating_add(26))
                            .map_err(|_| BlockError::NoMem)?;
                        let _ = write!(s, "/dev/{} {}", name, start_sector.saturating_mul(factor));
                    }
                    ("linear", s)
                }
                DmTargetKind::Crypt {
                    target,
                    start_sector,
                    cipher,
                    key,
                    iv_offset,
                } => {
                    let mut s = String::new();
                    if want_table {
                        let name = target.name();
                        let cipher_name = cipher.status_name();
                        let redacted_key = key.redacted_hex();
                        // cipher + " "(1) + redacted_key + " "(1) + u64(20) + " /dev/"(6) + name + " "(1) + u64(20)
                        let reserve_len = cipher_name
                            .len()
                            .saturating_add(redacted_key.len())
                            .saturating_add(name.len())
                            .saturating_add(50);
                        s.try_reserve_exact(reserve_len)
                            .map_err(|_| BlockError::NoMem)?;
                        let _ = write!(
                            s,
                            "{} {} {} /dev/{} {}",
                            cipher_name,
                            redacted_key,
                            iv_offset,
                            name,
                            start_sector.saturating_mul(factor)
                        );
                    }
                    ("crypt", s)
                }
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
        Ok(out)
    }

    fn specs_512(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        self.try_specs_512(want_table).unwrap_or_default()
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DmPhase {
    Open,
    Suspending,
    Suspended,
    Reloading {
        generation: u64,
        was_suspended: bool,
        /// `true` for prefix-preserving non-RO-downgrading live reloads
        /// (including ALL mounted reloads): `begin_io()` keeps admitting on
        /// `active` with zero spin and zero yield while pre-flushing, then
        /// Phase 3 transitions to `DrainingRetired` until `old_active.inflight`
        /// reaches zero outside all locks.
        /// `false` for suspended resume, writable->read-only transitions, or
        /// unmounted non-prefix replacement: `begin_io()` returns
        /// `Err(BlockError::Suspended)` immediately with zero spin and zero yield.
        live_open: bool,
    },
    /// Replacement table has been published as `active` after a `live_open`
    /// reload and `begin_io()` admits immediately against the new table, while
    /// competing control transitions (`suspend`, `reload`, `remove`,
    /// `stage`/`clear`, `mount`, `dependent lease`) remain excluded until the
    /// retired previous generation drains to zero in-flight requests.
    DrainingRetired,
    Removing,
}

const HINT_OPEN: u32 = 0;
const HINT_SUSPENDED: u32 = 2;
const HINT_REMOVING: u32 = 3;

impl DmPhase {
    #[inline]
    const fn hint(self) -> u32 {
        match self {
            DmPhase::Open
            | DmPhase::DrainingRetired
            | DmPhase::Reloading {
                live_open: true, ..
            } => HINT_OPEN,
            DmPhase::Suspending
            | DmPhase::Suspended
            | DmPhase::Reloading {
                live_open: false, ..
            } => HINT_SUSPENDED,
            DmPhase::Removing => HINT_REMOVING,
        }
    }

    #[inline]
    const fn is_suspended_view(self) -> bool {
        matches!(
            self,
            DmPhase::Suspending
                | DmPhase::Suspended
                | DmPhase::Reloading {
                    was_suspended: true,
                    ..
                }
        )
    }
}

struct DmTableState {
    active: Option<Arc<DmTable>>,
    inactive: Option<(u64, Arc<DmTable>)>,
    next_gen: u64,
    phase: DmPhase,
    open_holders: u32,
    mount_holders: u32,
    /// Distinct directly protected upper DM devices whose active table currently
    /// references this device (updated only on `0 <-> 1` protection transitions).
    mounted_parent_count: u32,
    /// Active upper DM tables currently referencing this device.
    dm_active_dependents: u32,
    /// Staged (inactive) upper DM tables currently referencing this device.
    dm_staged_dependents: u32,
}

impl DmTableState {
    #[inline]
    const fn is_protected(&self) -> bool {
        self.mount_holders > 0 || self.mounted_parent_count > 0
    }

    #[inline]
    const fn total_dm_dependents(&self) -> u32 {
        self.dm_active_dependents
            .saturating_add(self.dm_staged_dependents)
    }

    #[inline]
    const fn open_count(&self) -> u32 {
        self.open_holders.saturating_add(self.mount_holders)
    }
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

/// Non-preemptible spinlock disabling voluntary `cond_resched()` before
/// acquiring the inner lock and re-enabling preemption strictly after unlock,
/// preventing same-CPU spinlock deadlock if stacked backing I/O enters tmpfs
/// swap-in retry paths.
struct PreemptMutex(Mutex<()>);

struct PreemptMutexGuard<'a> {
    // Field order is load-bearing: `_lock` drops first (unlocking the spinlock),
    // then `_preempt` drops (re-enabling preemption).
    _lock: spin::MutexGuard<'a, ()>,
    _preempt: mm::PreemptDisableGuard,
}

impl PreemptMutex {
    const fn new() -> Self {
        Self(Mutex::new(()))
    }

    fn lock(&self) -> PreemptMutexGuard<'_> {
        let _preempt = mm::PreemptDisableGuard::new();
        let _lock = self.0.lock();
        PreemptMutexGuard { _lock, _preempt }
    }
}

/// Device-mapper virtual block device with atomic live table reload (`active`/`inactive`).
pub struct DmDevice {
    name: String,
    minor: Option<u32>,
    /// FIFO-fair ticket mutex protecting unified device state and phase transitions
    /// (never held across backing I/O or `inflight` drains, never nested across devices).
    state: TicketMutex<DmTableState>,
    /// Atomic phase hint published strictly inside `state.lock()` so incoming I/O
    /// avoids contending on `state` while draining or suspended.
    phase_hint: AtomicU32,
    /// Serializes partial-sector byte RMW writes and final write submission
    /// with voluntary preemption disabled across the critical section.
    /// Always acquired strictly AFTER `begin_io()` on all write paths.
    rmw_lock: PreemptMutex,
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
    let mut out = bs_unpack_64(bs_sub_bytes(bs_pack_64(&tmp)));
    let res = [out[0], out[1], out[2], out[3]];
    zeroize_stack(&mut tmp);
    zeroize_stack(&mut out);
    res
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

fn aes128_expand_key_into(key: &[u8; 16], rk: &mut [[u8; 16]; 11]) {
    rk[0] = *key;
    for r in 1..=10 {
        let prev = rk[r - 1];
        let mut t = ct_sub_word([prev[13], prev[14], prev[15], prev[12]]);
        t[0] ^= AES_RCON[r - 1];
        for i in 0..4 {
            t[i] ^= prev[i];
        }
        rk[r][..4].copy_from_slice(&t);
        zeroize_stack(&mut t);
        for col in 1..4 {
            let off = col * 4;
            for i in 0..4 {
                rk[r][off + i] = rk[r][off - 4 + i] ^ prev[off + i];
            }
        }
    }
}

fn aes256_expand_key_into(key: &[u8; 32], rk: &mut [[u8; 16]; 15]) {
    #[inline(always)]
    fn get_word(rk: &[[u8; 16]; 15], w: usize) -> [u8; 4] {
        let r = w / 4;
        let o = (w % 4) * 4;
        [rk[r][o], rk[r][o + 1], rk[r][o + 2], rk[r][o + 3]]
    }
    #[inline(always)]
    fn put_word(rk: &mut [[u8; 16]; 15], w: usize, val: [u8; 4]) {
        let r = w / 4;
        let o = (w % 4) * 4;
        rk[r][o..o + 4].copy_from_slice(&val);
    }

    rk[0].copy_from_slice(&key[0..16]);
    rk[1].copy_from_slice(&key[16..32]);
    for i in 8..60 {
        let mut temp = get_word(rk, i - 1);
        if i % 8 == 0 {
            temp = ct_sub_word([temp[1], temp[2], temp[3], temp[0]]);
            temp[0] ^= AES_RCON[(i / 8) - 1];
        } else if i % 8 == 4 {
            temp = ct_sub_word(temp);
        }
        let base = get_word(rk, i - 8);
        let mut out = [0u8; 4];
        for b in 0..4 {
            out[b] = base[b] ^ temp[b];
        }
        put_word(rk, i, out);
        zeroize_stack(&mut temp);
        zeroize_stack(&mut out);
    }
}

/// Constant-time single-block AES (128 or 256) encryption.
fn aes_encrypt_block(rk: &[[u8; 16]], s: [u8; 16]) -> [u8; 16] {
    let mut blocks = [[0u8; 16]; 4];
    blocks[0] = s;
    aes_encrypt_4blocks(rk, &mut blocks);
    let out = blocks[0];
    for blk in blocks.iter_mut() {
        zeroize_stack(blk);
    }
    out
}

/// Constant-time single-block AES (128 or 256) decryption.
fn aes_decrypt_block(rk: &[[u8; 16]], s: [u8; 16]) -> [u8; 16] {
    let mut blocks = [[0u8; 16]; 4];
    blocks[0] = s;
    aes_decrypt_4blocks(rk, &mut blocks);
    let out = blocks[0];
    for blk in blocks.iter_mut() {
        zeroize_stack(blk);
    }
    out
}

/// Constant-time 4-block parallel bitsliced AES encryption (AES-128: 11 round
/// keys / 10 rounds; AES-256: 15 round keys / 14 rounds; 64 bytes/call).
fn aes_encrypt_4blocks(rk: &[[u8; 16]], blocks: &mut [[u8; 16]; 4]) {
    let nr = rk.len() - 1;
    for blk in blocks.iter_mut() {
        for i in 0..16 {
            blk[i] ^= rk[0][i];
        }
    }
    let mut flat = [0u8; 64];
    let mut sub = [0u8; 64];
    let mut st = [0u8; 16];
    for (round, round_key) in rk.iter().enumerate().skip(1) {
        for b in 0..4 {
            flat[b * 16..(b + 1) * 16].copy_from_slice(&blocks[b]);
        }
        sub = bs_unpack_64(bs_sub_bytes(bs_pack_64(&flat)));
        for b in 0..4 {
            let s = &sub[b * 16..(b + 1) * 16];
            // ShiftRows
            st = [
                s[0], s[5], s[10], s[15], s[4], s[9], s[14], s[3], s[8], s[13], s[2], s[7], s[12],
                s[1], s[6], s[11],
            ];
            if round < nr {
                mix_columns_block(&mut st);
            }
            for i in 0..16 {
                st[i] ^= round_key[i];
            }
            blocks[b] = st;
        }
    }
    zeroize_stack(&mut flat);
    zeroize_stack(&mut sub);
    zeroize_stack(&mut st);
}

/// Constant-time 4-block parallel bitsliced AES decryption (AES-128 or AES-256).
fn aes_decrypt_4blocks(rk: &[[u8; 16]], blocks: &mut [[u8; 16]; 4]) {
    let nr = rk.len() - 1;
    for blk in blocks.iter_mut() {
        for i in 0..16 {
            blk[i] ^= rk[nr][i];
        }
    }
    let mut flat = [0u8; 64];
    let mut sub = [0u8; 64];
    let mut st = [0u8; 16];
    for round in (0..nr).rev() {
        for b in 0..4 {
            let s = &blocks[b];
            // InvShiftRows
            let dst = &mut flat[b * 16..(b + 1) * 16];
            dst.copy_from_slice(&[
                s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12],
                s[9], s[6], s[3],
            ]);
        }
        sub = bs_unpack_64(bs_inv_sub_bytes(bs_pack_64(&flat)));
        for b in 0..4 {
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
    zeroize_stack(&mut flat);
    zeroize_stack(&mut sub);
    zeroize_stack(&mut st);
}

/// Pre-expanded AES-128-XTS or AES-256-XTS key schedules cached inside
/// [`DmTable`] and volatile-zeroized on [`Drop`].
enum AesXtsSchedule {
    Aes128 {
        rk1: [[u8; 16]; 11],
        rk2: [[u8; 16]; 11],
    },
    Aes256 {
        rk1: [[u8; 16]; 15],
        rk2: [[u8; 16]; 15],
    },
}

impl AesXtsSchedule {
    fn from_key(key: &DmCryptKey) -> Self {
        match key {
            DmCryptKey::Aes128Xts(k) => Self::new_aes128(k),
            DmCryptKey::Aes256Xts(k) => Self::new_aes256(k),
        }
    }

    fn new_aes128(key: &[u8; 32]) -> Self {
        let mut k1 = [0u8; 16];
        let mut k2 = [0u8; 16];
        k1.copy_from_slice(&key[0..16]);
        k2.copy_from_slice(&key[16..32]);
        let mut rk1 = [[0u8; 16]; 11];
        let mut rk2 = [[0u8; 16]; 11];
        aes128_expand_key_into(&k1, &mut rk1);
        aes128_expand_key_into(&k2, &mut rk2);
        zeroize_stack(&mut k1);
        zeroize_stack(&mut k2);
        Self::Aes128 { rk1, rk2 }
    }

    fn new_aes256(key: &[u8; 64]) -> Self {
        let mut k1 = [0u8; 32];
        let mut k2 = [0u8; 32];
        k1.copy_from_slice(&key[0..32]);
        k2.copy_from_slice(&key[32..64]);
        let mut rk1 = [[0u8; 16]; 15];
        let mut rk2 = [[0u8; 16]; 15];
        aes256_expand_key_into(&k1, &mut rk1);
        aes256_expand_key_into(&k2, &mut rk2);
        zeroize_stack(&mut k1);
        zeroize_stack(&mut k2);
        Self::Aes256 { rk1, rk2 }
    }

    #[inline]
    fn round_keys(&self) -> (&[[u8; 16]], &[[u8; 16]]) {
        match self {
            Self::Aes128 { rk1, rk2 } => (rk1.as_slice(), rk2.as_slice()),
            Self::Aes256 { rk1, rk2 } => (rk1.as_slice(), rk2.as_slice()),
        }
    }

    fn crypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8], encrypt: bool) {
        let (rk1, rk2) = self.round_keys();
        let mut tweak_in = [0u8; 16];
        tweak_in[0..8].copy_from_slice(&sector_iv.to_le_bytes());
        let mut tweak = aes_encrypt_block(rk2, tweak_in);
        zeroize_stack(&mut tweak_in);

        let mut tweaks = [[0u8; 16]; 4];
        let mut blocks = [[0u8; 16]; 4];
        let mut chunks = sector_buf.chunks_exact_mut(64);
        for chunk64 in &mut chunks {
            for b in 0..4 {
                tweaks[b] = tweak;
                let off = b * 16;
                for i in 0..16 {
                    blocks[b][i] = chunk64[off + i] ^ tweaks[b][i];
                }
                xts_mul_alpha(&mut tweak);
            }
            if encrypt {
                aes_encrypt_4blocks(rk1, &mut blocks);
            } else {
                aes_decrypt_4blocks(rk1, &mut blocks);
            }
            for b in 0..4 {
                let off = b * 16;
                for i in 0..16 {
                    chunk64[off + i] = blocks[b][i] ^ tweaks[b][i];
                }
            }
        }
        for t in tweaks.iter_mut() {
            zeroize_stack(t);
        }
        for b in blocks.iter_mut() {
            zeroize_stack(b);
        }

        let mut blk = [0u8; 16];
        for chunk16 in chunks.into_remainder().chunks_exact_mut(16) {
            for i in 0..16 {
                blk[i] = chunk16[i] ^ tweak[i];
            }
            blk = if encrypt {
                aes_encrypt_block(rk1, blk)
            } else {
                aes_decrypt_block(rk1, blk)
            };
            for i in 0..16 {
                chunk16[i] = blk[i] ^ tweak[i];
            }
            xts_mul_alpha(&mut tweak);
        }
        zeroize_stack(&mut blk);
        zeroize_stack(&mut tweak);
    }

    #[cfg(test)]
    #[inline]
    fn encrypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8]) {
        self.crypt_sector(sector_iv, sector_buf, true);
    }

    #[cfg(test)]
    #[inline]
    fn decrypt_sector(&self, sector_iv: u64, sector_buf: &mut [u8]) {
        self.crypt_sector(sector_iv, sector_buf, false);
    }
}

impl Drop for AesXtsSchedule {
    fn drop(&mut self) {
        match self {
            Self::Aes128 { rk1, rk2 } => {
                for round in rk1.iter_mut() {
                    zeroize_stack(round);
                }
                for round in rk2.iter_mut() {
                    zeroize_stack(round);
                }
            }
            Self::Aes256 { rk1, rk2 } => {
                for round in rk1.iter_mut() {
                    zeroize_stack(round);
                }
                for round in rk2.iter_mut() {
                    zeroize_stack(round);
                }
            }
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
    let sched = AesXtsSchedule::new_aes128(key);
    sched.crypt_sector(sector_iv, sector_buf, encrypt);
}

/// Fallible IEEE 1619 AES-256-XTS sector encryption rejecting empty or
/// non-16-byte-aligned buffers.
pub fn try_crypt_encrypt_sector_256(
    key: &[u8; 64],
    sector_iv: u64,
    sector_buf: &mut [u8],
) -> Result<(), BlockError> {
    if sector_buf.is_empty() || (sector_buf.len() % 16) != 0 {
        return Err(BlockError::Invalid);
    }
    let sched = AesXtsSchedule::new_aes256(key);
    sched.crypt_sector(sector_iv, sector_buf, true);
    Ok(())
}

/// Fallible IEEE 1619 AES-256-XTS sector decryption rejecting empty or
/// non-16-byte-aligned buffers.
pub fn try_crypt_decrypt_sector_256(
    key: &[u8; 64],
    sector_iv: u64,
    sector_buf: &mut [u8],
) -> Result<(), BlockError> {
    if sector_buf.is_empty() || (sector_buf.len() % 16) != 0 {
        return Err(BlockError::Invalid);
    }
    let sched = AesXtsSchedule::new_aes256(key);
    sched.crypt_sector(sector_iv, sector_buf, false);
    Ok(())
}

/// Fallible IEEE 1619 AES-128-XTS sector encryption rejecting empty or
/// non-16-byte-aligned buffers.
pub fn try_crypt_encrypt_sector(
    key: &[u8; 32],
    sector_iv: u64,
    sector_buf: &mut [u8],
) -> Result<(), BlockError> {
    if sector_buf.is_empty() || (sector_buf.len() % 16) != 0 {
        return Err(BlockError::Invalid);
    }
    xts_crypt_sector(key, sector_iv, sector_buf, true);
    Ok(())
}

/// Fallible IEEE 1619 AES-128-XTS sector decryption rejecting empty or
/// non-16-byte-aligned buffers.
pub fn try_crypt_decrypt_sector(
    key: &[u8; 32],
    sector_iv: u64,
    sector_buf: &mut [u8],
) -> Result<(), BlockError> {
    if sector_buf.is_empty() || (sector_buf.len() % 16) != 0 {
        return Err(BlockError::Invalid);
    }
    xts_crypt_sector(key, sector_iv, sector_buf, false);
    Ok(())
}

/// Encrypt one 16-byte-aligned disk sector in-place using IEEE 1619 AES-128-XTS
/// (`key[0..16]` = data key, `key[16..32]` = tweak key, `sector_iv` = 64-bit
/// tweak unit number).
pub fn crypt_encrypt_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8]) {
    debug_assert!(!sector_buf.is_empty() && sector_buf.len() % 16 == 0);
    xts_crypt_sector(key, sector_iv, sector_buf, true);
}

/// Decrypt one 16-byte-aligned disk sector in-place using IEEE 1619 AES-128-XTS.
pub fn crypt_decrypt_sector(key: &[u8; 32], sector_iv: u64, sector_buf: &mut [u8]) {
    debug_assert!(!sector_buf.is_empty() && sector_buf.len() % 16 == 0);
    xts_crypt_sector(key, sector_iv, sector_buf, false);
}

/// Global graph serialization lock protecting cross-device DM DAG mutations
/// (cycle validation, backing-DM dependent lease publication, direct-parent
/// mount protection propagation, and removal reservation/finalization).
///
/// Lock order: `DM_GRAPH_LOCK` -> `GLOBAL_DM_REGISTRY` -> `DmDevice::state`.
/// Never held across `drain_table_inflight` or table destructors.
static DM_GRAPH_LOCK: Mutex<()> = Mutex::new(());

/// Propagate a `+1` (`add == true`) or `-1` (`add == false`) direct-parent
/// protection reference across `direct_children` under `DM_GRAPH_LOCK`.
///
/// Each protected parent contributes exactly ONE reference to each unique direct
/// active DM child. Propagation recurses down a child's `active` table ONLY when
/// that child transitions `unprotected (0) <-> protected (1)`, keeping accounting
/// O(V + E) and overflow-free across arbitrary diamond DAGs.
///
/// - **Release (`add == false`)** is 100% allocation-free and infallible using a
///   fixed-size iterative DFS frame stack `[Option<(Arc<DmTable>, usize)>; DM_MAX_STACK_DEPTH + 2]`
///   (one frame per nesting depth; arbitrary width up to `DM_MAX_TARGETS` per level).
/// - **Acquire (`add == true`)** runs a read-only dry-run validation pass first
///   (verifying every reachable DM is `Open`, has an `active` table, is not
///   directly mounted, and cannot overflow `mounted_parent_count`), and then
///   executes the exact same allocation-free infallible commit DFS so partial
///   state never requires rollback.
///
/// Caller MUST hold `DM_GRAPH_LOCK` and MUST NOT hold any `DmDevice::state`.
fn propagate_protection_delta_locked(
    direct_children: &[Arc<dyn BlockDevice>],
    add: bool,
) -> Result<(), BlockError> {
    if direct_children.is_empty() {
        return Ok(());
    }

    if add {
        // Phase 1: read-only dry-run DFS validating every reachable child DM
        // before mutating any state. Uses inline visited set (0 heap allocs
        // up to 64 unique DM devices; fallible overflow above 64).
        let mut visited = PtrVisitedSet::new();
        let mut frames: [Option<(Arc<DmTable>, usize)>; DM_MAX_STACK_DEPTH + 2] =
            [const { None }; DM_MAX_STACK_DEPTH + 2];

        for root in direct_children {
            let Some(dm) = root.as_dm_device() else {
                continue;
            };
            let root_ptr = dm as *const DmDevice as usize;
            if !visited.try_insert(root_ptr)? {
                continue;
            }
            let descend = {
                let st = dm.state.lock();
                if st.phase != DmPhase::Open
                    || st.active.is_none()
                    || st.mount_holders > 0
                    || st.mounted_parent_count >= (u32::MAX / 2)
                {
                    return Err(BlockError::Busy);
                }
                if !st.is_protected() {
                    st.active.clone()
                } else {
                    None
                }
            };
            let Some(first_table) = descend else {
                continue;
            };
            frames[0] = Some((first_table, 0));
            let mut depth = 1usize;
            while depth > 0 {
                let next_child = {
                    let slot = frames[depth - 1].as_mut().unwrap();
                    if slot.1 < slot.0.unique_backing_dms.len() {
                        let idx = slot.1;
                        slot.1 += 1;
                        Some(Arc::clone(&slot.0.unique_backing_dms[idx]))
                    } else {
                        None
                    }
                };
                let Some(child_dev) = next_child else {
                    frames[depth - 1] = None;
                    depth -= 1;
                    continue;
                };
                let Some(child_dm) = child_dev.as_dm_device() else {
                    continue;
                };
                let ptr = child_dm as *const DmDevice as usize;
                if !visited.try_insert(ptr)? {
                    continue;
                }
                let child_descend = {
                    let st = child_dm.state.lock();
                    if st.phase != DmPhase::Open
                        || st.active.is_none()
                        || st.mount_holders > 0
                        || st.mounted_parent_count >= (u32::MAX / 2)
                    {
                        return Err(BlockError::Busy);
                    }
                    if !st.is_protected() {
                        st.active.clone()
                    } else {
                        None
                    }
                };
                if let Some(tbl) = child_descend {
                    if depth >= frames.len() {
                        return Err(BlockError::Invalid);
                    }
                    frames[depth] = Some((tbl, 0));
                    depth += 1;
                }
            }
        }
    }

    // Infallible zero-allocation commit DFS (for both validated acquire and release).
    let mut frames: [Option<(Arc<DmTable>, usize)>; DM_MAX_STACK_DEPTH + 2] =
        [const { None }; DM_MAX_STACK_DEPTH + 2];

    for root in direct_children {
        let Some(dm) = root.as_dm_device() else {
            continue;
        };
        let descend = {
            let mut st = dm.state.lock();
            let was_protected = st.is_protected();
            if add {
                st.mounted_parent_count = st.mounted_parent_count.saturating_add(1);
                if !was_protected {
                    st.active.clone()
                } else {
                    None
                }
            } else {
                st.mounted_parent_count = st.mounted_parent_count.saturating_sub(1);
                if was_protected && !st.is_protected() {
                    st.active.clone()
                } else {
                    None
                }
            }
        };
        let Some(first_table) = descend else {
            continue;
        };
        frames[0] = Some((first_table, 0));
        let mut depth = 1usize;
        while depth > 0 {
            let next_child = {
                let slot = frames[depth - 1].as_mut().unwrap();
                if slot.1 < slot.0.unique_backing_dms.len() {
                    let idx = slot.1;
                    slot.1 += 1;
                    Some(Arc::clone(&slot.0.unique_backing_dms[idx]))
                } else {
                    None
                }
            };
            let Some(child_dev) = next_child else {
                frames[depth - 1] = None;
                depth -= 1;
                continue;
            };
            let Some(child_dm) = child_dev.as_dm_device() else {
                continue;
            };
            let child_descend = {
                let mut st = child_dm.state.lock();
                let was_protected = st.is_protected();
                if add {
                    st.mounted_parent_count = st.mounted_parent_count.saturating_add(1);
                    if !was_protected {
                        st.active.clone()
                    } else {
                        None
                    }
                } else {
                    st.mounted_parent_count = st.mounted_parent_count.saturating_sub(1);
                    if was_protected && !st.is_protected() {
                        st.active.clone()
                    } else {
                        None
                    }
                }
            };
            if let Some(tbl) = child_descend {
                if depth < frames.len() {
                    frames[depth] = Some((tbl, 0));
                    depth += 1;
                }
            }
        }
    }
    Ok(())
}

/// Compute `lhs - rhs` by `Arc::as_ptr` device identity.
fn diff_unique_dms(
    lhs: &[Arc<dyn BlockDevice>],
    rhs: &[Arc<dyn BlockDevice>],
) -> Result<Vec<Arc<dyn BlockDevice>>, BlockError> {
    let mut out = Vec::new();
    for dev in lhs {
        let ptr = Arc::as_ptr(dev) as *const () as usize;
        let present = rhs
            .iter()
            .any(|other| (Arc::as_ptr(other) as *const () as usize) == ptr);
        if !present {
            out.try_reserve(1).map_err(|_| BlockError::NoMem)?;
            out.push(Arc::clone(dev));
        }
    }
    Ok(out)
}

/// Compute the maximum DM stacking depth below `table` (including both active
/// and staged inactive tables of child DMs) using O(V + E) memoization,
/// returning `Err(BlockError::Invalid)` if depth reaches `DM_MAX_STACK_DEPTH`.
fn verify_table_stack_depth(table: &DmTable) -> Result<(), BlockError> {
    // Memoized depth per unique DmDevice pointer (`(ptr, depth)`).
    let mut memo: Vec<(usize, usize)> = Vec::new();

    fn dm_depth(
        dm: &DmDevice,
        cur_depth: usize,
        memo: &mut Vec<(usize, usize)>,
    ) -> Result<usize, BlockError> {
        if cur_depth >= DM_MAX_STACK_DEPTH {
            return Err(BlockError::Invalid);
        }
        let ptr = dm as *const DmDevice as usize;
        if let Some(&(_, d)) = memo.iter().find(|&&(p, _)| p == ptr) {
            if cur_depth + d >= DM_MAX_STACK_DEPTH {
                return Err(BlockError::Invalid);
            }
            return Ok(d);
        }
        let (active, inactive) = {
            let st = dm.state.lock();
            (
                st.active.clone(),
                st.inactive.as_ref().map(|(_, t)| Arc::clone(t)),
            )
        };
        let mut max_sub = 0usize;
        for tbl in active.iter().chain(inactive.iter()) {
            for child in &tbl.unique_backing_dms {
                if let Some(child_dm) = child.as_dm_device() {
                    let sub = dm_depth(child_dm, cur_depth + 1, memo)?;
                    max_sub = max_sub.max(sub + 1);
                }
            }
        }
        if cur_depth + max_sub >= DM_MAX_STACK_DEPTH {
            return Err(BlockError::Invalid);
        }
        memo.try_reserve(1).map_err(|_| BlockError::NoMem)?;
        memo.push((ptr, max_sub));
        Ok(max_sub)
    }

    for child in &table.unique_backing_dms {
        if let Some(child_dm) = child.as_dm_device() {
            let _ = dm_depth(child_dm, 1, &mut memo)?;
        }
    }
    Ok(())
}

/// Revalidate that if `table` is advertised as writable (`!table.read_only`),
/// no backing target (DM or non-DM) has since transitioned to read-only.
/// Caller holds `DM_GRAPH_LOCK` and MUST NOT hold any `DmDevice::state`.
fn revalidate_backing_writability_locked(table: &DmTable) -> Result<(), BlockError> {
    if table.read_only {
        return Ok(());
    }
    for entry in &table.entries {
        let target = match &entry.kind {
            DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => target,
            DmTargetKind::Zero | DmTargetKind::Error => continue,
        };
        if let Some(backing_dm) = target.as_dm_device() {
            let st = backing_dm.state.lock();
            let Some(ref active) = st.active else {
                return Err(BlockError::Invalid);
            };
            if active.read_only {
                return Err(BlockError::ReadOnly);
            }
        } else if target.is_read_only() {
            return Err(BlockError::ReadOnly);
        }
    }
    Ok(())
}

/// Acquire `LEASE_STAGED` or `LEASE_ACTIVE` dependent leases on every backing DM
/// device referenced by `table` under `DM_GRAPH_LOCK`, verifying each backing DM's
/// phase, non-direct-mounted status, sector size, capacity, and read-only
/// compatibility atomically inside its `state` lock.
///
/// Rolls back cleanly on any validation or overflow failure.
fn acquire_backing_dm_leases_locked(
    table: &DmTable,
    role: u8,
    reg: Option<&DmControlRegistry>,
) -> Result<(), BlockError> {
    // Revalidate EVERY non-DM backing target's current sector size, capacity,
    // and read-only status under `DM_GRAPH_LOCK` (serialized with loop/rescan
    // under `BLOCK_RESCAN_LOCK`) so stale prepared tables over unbound, shrunk,
    // or newly read-only loop/backing devices fail closed before commit.
    for entry in &table.entries {
        if let DmTargetKind::Linear {
            target,
            start_sector,
        }
        | DmTargetKind::Crypt {
            target,
            start_sector,
            ..
        } = &entry.kind
        {
            if target.as_dm_device().is_none() {
                if target.sector_size() != table.sector_size {
                    return Err(BlockError::Invalid);
                }
                if let Some(part) = target.as_partition_device() {
                    if !part.fits_parent_geometry() {
                        return Err(BlockError::Invalid);
                    }
                }
                let end = start_sector
                    .checked_add(entry.sector_count)
                    .ok_or(BlockError::Invalid)?;
                if end > target.capacity_sectors() {
                    return Err(BlockError::Invalid);
                }
                if !table.read_only && target.is_read_only() {
                    return Err(BlockError::ReadOnly);
                }
            }
        }
    }

    let mut acquired = 0usize;
    for backing in &table.unique_backing_dms {
        let Some(backing_dm) = backing.as_dm_device() else {
            continue;
        };
        if let Some(registry) = reg {
            let registered = registry.slots.iter().any(|s| {
                !s.creating && core::ptr::eq(Arc::as_ptr(&s.device), backing_dm as *const DmDevice)
            });
            if !registered {
                for prev in &table.unique_backing_dms[..acquired] {
                    if let Some(dm) = prev.as_dm_device() {
                        dm.release_dependent_lease(role);
                    }
                }
                return Err(BlockError::NotFound);
            }
        }
        // Find the maximum required physical end sector for this backing DM across entries.
        let mut req_max_end = 0u64;
        for entry in &table.entries {
            match &entry.kind {
                DmTargetKind::Linear {
                    target,
                    start_sector,
                }
                | DmTargetKind::Crypt {
                    target,
                    start_sector,
                    ..
                } if core::ptr::eq(
                    Arc::as_ptr(target) as *const (),
                    Arc::as_ptr(backing) as *const (),
                ) =>
                {
                    let end = start_sector
                        .checked_add(entry.sector_count)
                        .ok_or(BlockError::Invalid)?;
                    req_max_end = req_max_end.max(end);
                }
                _ => {}
            }
        }
        if let Err(err) = backing_dm.try_acquire_dependent_lease(
            role,
            table.sector_size,
            req_max_end,
            !table.read_only,
        ) {
            for prev in &table.unique_backing_dms[..acquired] {
                if let Some(dm) = prev.as_dm_device() {
                    dm.release_dependent_lease(role);
                }
            }
            return Err(err);
        }
        acquired += 1;
    }
    table.lease_role.store(role, Ordering::Release);
    Ok(())
}

impl DmDevice {
    fn new_state_unlocked(active: Option<Arc<DmTable>>) -> DmTableState {
        DmTableState {
            active,
            inactive: None,
            next_gen: 1,
            phase: DmPhase::Open,
            open_holders: 0,
            mount_holders: 0,
            mounted_parent_count: 0,
            dm_active_dependents: 0,
            dm_staged_dependents: 0,
        }
    }

    #[inline]
    fn set_phase_locked(&self, st: &mut DmTableState, phase: DmPhase) {
        st.phase = phase;
        self.phase_hint.store(phase.hint(), Ordering::Release);
    }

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
            state: TicketMutex::new(Self::new_state_unlocked(None)),
            phase_hint: AtomicU32::new(HINT_OPEN),
            rmw_lock: PreemptMutex::new(),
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
            state: TicketMutex::new(Self::new_state_unlocked(None)),
            phase_hint: AtomicU32::new(HINT_OPEN),
            rmw_lock: PreemptMutex::new(),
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
        let table = DmTable::try_new_unpublished(sector_size, read_only, entries)?;
        let mut owned_name = String::new();
        owned_name
            .try_reserve(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);

        {
            let _graph = DM_GRAPH_LOCK.lock();
            match Self::entries_depend_on_strict(name, &table.entries, 0) {
                Ok(true) => {
                    drop(_graph);
                    drop(table);
                    return Err(BlockError::Invalid);
                }
                Ok(false) => {}
                Err(err) => {
                    drop(_graph);
                    drop(table);
                    return Err(err);
                }
            }
            if let Err(err) = verify_table_stack_depth(&table) {
                drop(_graph);
                drop(table);
                return Err(err);
            }
            if let Err(err) = acquire_backing_dm_leases_locked(&table, LEASE_ACTIVE, None) {
                drop(_graph);
                drop(table);
                return Err(err);
            }
        }

        Arc::try_new(Self {
            name: owned_name,
            minor: None,
            state: TicketMutex::new(Self::new_state_unlocked(Some(table))),
            phase_hint: AtomicU32::new(HINT_OPEN),
            rmw_lock: PreemptMutex::new(),
        })
        .map_err(|_| BlockError::NoMem)
    }

    fn try_acquire_dependent_lease(
        &self,
        role: u8,
        expected_sector_size: u32,
        required_sectors: u64,
        require_writable: bool,
    ) -> Result<(), BlockError> {
        let mut st = self.state.lock();
        if st.phase == DmPhase::Removing {
            return Err(BlockError::NotFound);
        }
        if matches!(
            st.phase,
            DmPhase::Reloading { .. } | DmPhase::DrainingRetired
        ) || st.mount_holders > 0
        {
            return Err(BlockError::Busy);
        }
        let Some(ref active) = st.active else {
            return Err(BlockError::Invalid);
        };
        if active.sector_size != expected_sector_size || required_sectors > active.total_sectors {
            return Err(BlockError::Invalid);
        }
        if require_writable && active.read_only {
            return Err(BlockError::ReadOnly);
        }
        match role {
            LEASE_STAGED => {
                st.dm_staged_dependents = st
                    .dm_staged_dependents
                    .checked_add(1)
                    .ok_or(BlockError::Busy)?;
            }
            LEASE_ACTIVE => {
                st.dm_active_dependents = st
                    .dm_active_dependents
                    .checked_add(1)
                    .ok_or(BlockError::Busy)?;
            }
            _ => return Err(BlockError::Invalid),
        }
        Ok(())
    }

    fn release_dependent_lease(&self, role: u8) {
        let mut st = self.state.lock();
        match role {
            LEASE_STAGED => {
                st.dm_staged_dependents = st.dm_staged_dependents.saturating_sub(1);
            }
            LEASE_ACTIVE => {
                st.dm_active_dependents = st.dm_active_dependents.saturating_sub(1);
            }
            _ => {}
        }
    }

    fn promote_dependent_lease(&self) {
        let mut st = self.state.lock();
        st.dm_staged_dependents = st.dm_staged_dependents.saturating_sub(1);
        st.dm_active_dependents = st.dm_active_dependents.saturating_add(1);
    }

    /// Atomically claim an open file descriptor holder, failing closed once
    /// device removal has started.
    pub fn inc_open_holders(&self) -> Result<(), BlockError> {
        let mut st = self.state.lock();
        if st.phase == DmPhase::Removing {
            return Err(BlockError::Offline);
        }
        st.open_holders = st.open_holders.checked_add(1).ok_or(BlockError::Busy)?;
        Ok(())
    }

    /// Release an open file descriptor holder when an open block handle drops.
    pub fn dec_open_holders(&self) {
        let mut st = self.state.lock();
        st.open_holders = st.open_holders.saturating_sub(1);
    }

    /// Atomically claim a filesystem mount holder (ext2/FAT32/SquashFS/ISO9660),
    /// rejecting admission while suspended, reloading, removing, or lacking an
    /// active table, and propagating mounted protection to all unique backing
    /// DM devices so lower devices cannot be suspended beneath a mounted FS.
    pub fn try_acquire_mount_holder(&self) -> Result<(), BlockError> {
        // Declared before `_graph` so `Arc<DmTable>` drops strictly AFTER
        // `DM_GRAPH_LOCK` is released on every normal and error path.
        let mut active_pin: Option<Arc<DmTable>> = None;
        let _graph = DM_GRAPH_LOCK.lock();
        let was_protected = {
            let mut st = self.state.lock();
            if st.phase != DmPhase::Open || st.total_dm_dependents() > 0 {
                return Err(BlockError::Busy);
            }
            let active = Arc::clone(st.active.as_ref().ok_or(BlockError::Busy)?);
            let was_protected = st.is_protected();
            st.mount_holders = st.mount_holders.checked_add(1).ok_or(BlockError::Busy)?;
            active_pin = Some(active);
            was_protected
        };

        if !was_protected {
            if let Some(ref active) = active_pin {
                if let Err(err) =
                    propagate_protection_delta_locked(&active.unique_backing_dms, true)
                {
                    let mut st = self.state.lock();
                    st.mount_holders = st.mount_holders.saturating_sub(1);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Release a filesystem mount holder on unmount / mount failure, releasing
    /// propagated direct-parent protection when this device becomes unprotected.
    pub fn release_mount_holder(&self) {
        // Declared before `_graph` so `Arc<DmTable>` drops strictly AFTER
        // `DM_GRAPH_LOCK` is released.
        let drop_children;
        let _graph = DM_GRAPH_LOCK.lock();
        drop_children = {
            let mut st = self.state.lock();
            let was_protected = st.is_protected();
            st.mount_holders = st.mount_holders.saturating_sub(1);
            if was_protected && !st.is_protected() {
                st.active.clone()
            } else {
                None
            }
        };
        if let Some(ref active) = drop_children {
            let _ = propagate_protection_delta_locked(&active.unique_backing_dms, false);
        }
    }

    /// Return `true` iff at least one mounted filesystem (directly or via a
    /// mounted stacked upper DM device) currently protects this DM device.
    pub fn has_mount_holders(&self) -> bool {
        self.state.lock().is_protected()
    }

    /// Return `true` iff device removal has already started for this DM device.
    pub fn is_removing(&self) -> bool {
        self.state.lock().phase == DmPhase::Removing
    }

    /// Reserve removal on this device (must be called under `DM_GRAPH_LOCK`,
    /// never holding another device's `state`). Returns the prior stable phase
    /// and the active table to drain outside all locks while keeping
    /// `active`/`inactive` attached until finalize.
    fn try_reserve_removal_locked(&self) -> Result<(DmPhase, Option<Arc<DmTable>>), BlockError> {
        let mut st = self.state.lock();
        if st.phase == DmPhase::Removing {
            return Err(BlockError::NotFound);
        }
        if matches!(
            st.phase,
            DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired
        ) || st.open_holders > 0
            || st.is_protected()
            || st.total_dm_dependents() > 0
        {
            return Err(BlockError::Busy);
        }
        let prev_phase = st.phase;
        self.set_phase_locked(&mut st, DmPhase::Removing);
        Ok((prev_phase, st.active.clone()))
    }

    /// Roll back an abandoned removal reservation if dropped before finalization.
    fn rollback_removal_phase(&self, prev_phase: DmPhase) {
        let _graph = DM_GRAPH_LOCK.lock();
        let mut st = self.state.lock();
        if st.phase == DmPhase::Removing {
            self.set_phase_locked(&mut st, prev_phase);
        }
    }

    /// Detach tables after `drain_table_inflight` completes, returning them to be
    /// dropped strictly outside all locks.
    fn detach_tables_after_drain(&self) -> DmRetiredTables {
        let mut st = self.state.lock();
        let active = st.active.take();
        let inactive = st.inactive.take().map(|(_, t)| t);
        DmRetiredTables {
            _active: active,
            _inactive: inactive,
        }
    }

    /// Atomically close holder admission, drain active I/O, and detach tables
    /// when zero holders or dependents exist.
    pub fn try_begin_removal(&self) -> Result<(), BlockError> {
        let (_, drain_table) = {
            let _graph = DM_GRAPH_LOCK.lock();
            self.try_reserve_removal_locked()?
        };
        if let Some(old) = drain_table {
            Self::drain_table_inflight(&old);
        }
        let retired = {
            let _graph = DM_GRAPH_LOCK.lock();
            self.detach_tables_after_drain()
        };
        drop(retired);
        Ok(())
    }

    /// Total active holder count (open file descriptors + direct mounted filesystems).
    pub fn open_holders(&self) -> u32 {
        self.state.lock().open_count()
    }

    /// Return `Ok(true)` if `entries` reference `forbidden_name` directly or
    /// transitively through any stacked `DmDevice` in O(V + E) time using a
    /// traversal-wide visited set (never nests two `DmDevice::state` locks),
    /// preserving `Err(BlockError::NoMem)` on traversal allocation failure.
    fn entries_depend_on_strict(
        forbidden_name: &str,
        entries: &[DmTableEntry],
        depth: usize,
    ) -> Result<bool, BlockError> {
        let mut visited = PtrVisitedSet::new();
        Self::entries_depend_on_visited(forbidden_name, entries, depth, &mut visited)
    }

    fn entries_depend_on_visited(
        forbidden_name: &str,
        entries: &[DmTableEntry],
        depth: usize,
        visited: &mut PtrVisitedSet,
    ) -> Result<bool, BlockError> {
        if depth >= DM_MAX_STACK_DEPTH {
            return Ok(true);
        }
        for entry in entries {
            let target = match &entry.kind {
                DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } => target,
                DmTargetKind::Zero | DmTargetKind::Error => continue,
            };
            if target.name() == forbidden_name {
                return Ok(true);
            }
            if let Some(child_dm) = target.as_dm_device() {
                if child_dm.depends_on_visited(forbidden_name, depth + 1, visited)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Check whether this `DmDevice`'s active or staged inactive table references
    /// `target_name` directly or transitively (never nests device `state` locks).
    /// Fails closed (`true`) if traversal cannot allocate.
    pub fn depends_on(&self, target_name: &str, depth: usize) -> bool {
        let mut visited = PtrVisitedSet::new();
        self.depends_on_visited(target_name, depth, &mut visited)
            .unwrap_or(true)
    }

    fn depends_on_visited(
        &self,
        target_name: &str,
        depth: usize,
        visited: &mut PtrVisitedSet,
    ) -> Result<bool, BlockError> {
        if self.name == target_name || depth >= DM_MAX_STACK_DEPTH {
            return Ok(true);
        }
        let ptr = self as *const DmDevice as usize;
        if !visited.try_insert(ptr)? {
            return Ok(false);
        }
        // Scan active/inactive entries inline under `self.state` without cloning
        // or dropping `Arc<DmTable>` while `GLOBAL_DM_REGISTRY` or
        // `DM_GRAPH_LOCK` may be held by the caller.
        let mut child_dms: Vec<Arc<dyn BlockDevice>> = Vec::new();
        {
            let st = self.state.lock();
            for tbl in st.active.iter().chain(st.inactive.iter().map(|(_, t)| t)) {
                for entry in &tbl.entries {
                    if let DmTargetKind::Linear { target, .. }
                    | DmTargetKind::Crypt { target, .. } = &entry.kind
                    {
                        if target.name() == target_name {
                            return Ok(true);
                        }
                    }
                }
                for child in &tbl.unique_backing_dms {
                    if !push_unique_dm(&mut child_dms, child) {
                        return Err(BlockError::NoMem);
                    }
                }
            }
        }
        for child in &child_dms {
            if let Some(child_dm) = child.as_dm_device() {
                if child_dm.depends_on_visited(target_name, depth + 1, visited)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Snapshot all unique direct backing block devices from this DM device's
    /// active and staged inactive tables (used by VFS loop-cycle detection).
    /// Fails closed with `BlockError::NoMem` if allocation cannot complete so
    /// cycle checks never observe a truncated dependency list.
    pub fn snapshot_all_backing_devices(&self) -> Result<Vec<Arc<dyn BlockDevice>>, BlockError> {
        let (active, inactive) = {
            let st = self.state.lock();
            (
                st.active.clone(),
                st.inactive.as_ref().map(|(_, t)| Arc::clone(t)),
            )
        };
        let mut out = Vec::new();
        for tbl in active.iter().chain(inactive.iter()) {
            for entry in &tbl.entries {
                if let DmTargetKind::Linear { target, .. } | DmTargetKind::Crypt { target, .. } =
                    &entry.kind
                {
                    if !push_unique_dm(&mut out, target) {
                        return Err(BlockError::NoMem);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Commit a privately prepared table into the `inactive` slot under
    /// `DM_GRAPH_LOCK` (optionally verifying registry membership under `reg`),
    /// returning any displaced inactive table to be dropped outside all locks.
    /// On error, returns `(err, prepared)` so rejected tables are ALSO dropped
    /// strictly outside all locks.
    fn commit_prepared_inactive_locked(
        &self,
        prepared: DmPreparedTable,
        reg: Option<&DmControlRegistry>,
    ) -> Result<(u64, DmRetiredTables), (BlockError, DmPreparedTable)> {
        match Self::entries_depend_on_strict(&self.name, &prepared.table.entries, 0) {
            Ok(true) => return Err((BlockError::Invalid, prepared)),
            Ok(false) => {}
            Err(err) => return Err((err, prepared)),
        }
        if let Err(err) = verify_table_stack_depth(&prepared.table) {
            return Err((err, prepared));
        }
        // Check destination phase & geometry compatibility BEFORE acquiring
        // backing DM leases so rejected loads never temporarily bump child counts.
        {
            let st = self.state.lock();
            if st.phase == DmPhase::Removing {
                return Err((BlockError::NotFound, prepared));
            }
            if matches!(
                st.phase,
                DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired
            ) {
                return Err((BlockError::Busy, prepared));
            }
            if let Some(ref cur) = st.active {
                if prepared.table.sector_size != cur.sector_size
                    && (st.is_protected() || st.total_dm_dependents() > 0)
                {
                    return Err((BlockError::Busy, prepared));
                }
            }
            // Reject staging an unpromotable candidate while already Suspended with
            // active dependents so resume cannot be trapped.
            if st.phase == DmPhase::Suspended && st.dm_active_dependents > 0 {
                if let Err(err) = Self::validate_reload_compatibility(
                    st.active.as_deref(),
                    &prepared.table,
                    st.is_protected(),
                    st.dm_active_dependents,
                    st.dm_staged_dependents,
                ) {
                    return Err((err, prepared));
                }
            }
        }

        // Acquire backing DM `LEASE_STAGED` leases atomically under `DM_GRAPH_LOCK`.
        if let Err(err) = acquire_backing_dm_leases_locked(&prepared.table, LEASE_STAGED, reg) {
            return Err((err, prepared));
        }

        let (gen, displaced) = {
            let mut st = self.state.lock();
            if st.phase == DmPhase::Removing {
                return Err((BlockError::NotFound, prepared));
            }
            if matches!(
                st.phase,
                DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired
            ) {
                return Err((BlockError::Busy, prepared));
            }
            let Some(next_gen) = st.next_gen.checked_add(1) else {
                return Err((BlockError::Busy, prepared));
            };
            let gen = st.next_gen;
            st.next_gen = next_gen;
            let old = st.inactive.replace((gen, prepared.table)).map(|(_, t)| t);
            (gen, old)
        };

        Ok((
            gen,
            DmRetiredTables {
                _active: None,
                _inactive: displaced,
            },
        ))
    }

    /// Stage a new validated, cycle-free table into the `inactive` slot (`DM_TABLE_LOAD`).
    /// Does not disturb live I/O on the `active` table until resume swaps it in.
    pub fn stage_inactive_table(
        &self,
        sector_size: u32,
        read_only: bool,
        entries: Vec<DmTableEntry>,
    ) -> Result<(), BlockError> {
        let prepared = DmPreparedTable::try_prepare(sector_size, read_only, entries)?;
        let res = {
            let _graph = DM_GRAPH_LOCK.lock();
            self.commit_prepared_inactive_locked(prepared, None)
        };
        match res {
            Ok((_, retired)) => {
                drop(retired);
                Ok(())
            }
            Err((err, rejected)) => {
                drop(rejected);
                Err(err)
            }
        }
    }

    fn counts_from_state(st: &DmTableState) -> DmStatusCounts {
        let active_targets = st
            .active
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let inactive_targets = st
            .inactive
            .as_ref()
            .map(|(_, t)| t.entries.len() as u32)
            .unwrap_or(0);
        let read_only = st.active.as_ref().is_some_and(|t| t.read_only);
        let suspended = st.phase.is_suspended_view();
        (
            active_targets,
            inactive_targets,
            st.open_count(),
            suspended,
            read_only,
        )
    }

    /// Discard any staged `inactive` table (`DM_TABLE_CLEAR`), returning exact
    /// committed status counts captured inside the commit critical section and
    /// whether a staged table was actually retired.
    fn clear_inactive_table_with_counts(&self) -> Result<(DmStatusCounts, bool), BlockError> {
        let (counts, retired) = {
            let _graph = DM_GRAPH_LOCK.lock();
            let mut st = self.state.lock();
            match st.phase {
                DmPhase::Removing => return Err(BlockError::NotFound),
                DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired => {
                    return Err(BlockError::Busy)
                }
                DmPhase::Open | DmPhase::Suspended => {
                    let old = st.inactive.take().map(|(_, t)| t);
                    let counts = Self::counts_from_state(&st);
                    (
                        counts,
                        DmRetiredTables {
                            _active: None,
                            _inactive: old,
                        },
                    )
                }
            }
        };
        let retired_any = retired.has_tables();
        drop(retired);
        Ok((counts, retired_any))
    }

    /// Discard any staged `inactive` table (`DM_TABLE_CLEAR`) while preserving
    /// the current `active` table and stable phase (`Open` or `Suspended`).
    /// Rejects transitional phases (`Suspending`, `Reloading`, `Removing`) and
    /// drops the retired candidate strictly outside all locks.
    pub fn clear_inactive_table(&self) -> Result<(), BlockError> {
        let _ = self.clear_inactive_table_with_counts()?;
        Ok(())
    }

    /// Atomically snapshot header counts and flags under a single `state.lock()`
    /// without cloning or dropping any `Arc<DmTable>`, rejecting
    /// `DmPhase::Removing` with `BlockError::NotFound`.
    fn snapshot_status_counts(&self, query_inactive: bool) -> Result<DmStatusCounts, BlockError> {
        let st = self.state.lock();
        if st.phase == DmPhase::Removing {
            return Err(BlockError::NotFound);
        }
        let active_targets = st
            .active
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let inactive_targets = st
            .inactive
            .as_ref()
            .map(|(_, t)| t.entries.len() as u32)
            .unwrap_or(0);
        let read_only = if query_inactive {
            st.inactive.as_ref().is_some_and(|(_, t)| t.read_only)
        } else {
            st.active.as_ref().is_some_and(|t| t.read_only)
        };
        let suspended = st.phase.is_suspended_view();
        let open_count = st.open_count();
        Ok((
            active_targets,
            inactive_targets,
            open_count,
            suspended,
            read_only,
        ))
    }

    /// Atomically snapshot header counts, flags, and the selected `Arc<DmTable>`
    /// under a single `state.lock()`, rejecting `DmPhase::Removing` with
    /// `BlockError::NotFound`. Callers format target specs strictly outside locks.
    fn snapshot_status_table(
        &self,
        query_inactive: bool,
    ) -> Result<(DmStatusCounts, Option<Arc<DmTable>>), BlockError> {
        let st = self.state.lock();
        if st.phase == DmPhase::Removing {
            return Err(BlockError::NotFound);
        }
        let active_targets = st
            .active
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let inactive_targets = st
            .inactive
            .as_ref()
            .map(|(_, t)| t.entries.len() as u32)
            .unwrap_or(0);
        let selected = if query_inactive {
            st.inactive.as_ref().map(|(_, t)| Arc::clone(t))
        } else {
            st.active.clone()
        };
        let read_only = selected.as_ref().is_some_and(|t| t.read_only);
        let suspended = st.phase.is_suspended_view();
        let open_count = st.open_count();
        Ok((
            (
                active_targets,
                inactive_targets,
                open_count,
                suspended,
                read_only,
            ),
            selected,
        ))
    }

    /// Snapshot active target specifications in 512-byte sector units for `DM_TABLE_STATUS`.
    pub fn active_table_specs(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        let table = self.state.lock().active.clone();
        table.map(|t| t.specs_512(want_table)).unwrap_or_default()
    }

    /// Snapshot staged inactive target specifications in 512-byte sector units for
    /// `DM_TABLE_STATUS` with `DM_QUERY_INACTIVE_TABLE_FLAG`.
    pub fn inactive_table_specs(&self, want_table: bool) -> Vec<DmTargetSpecInfo> {
        let table = self
            .state
            .lock()
            .inactive
            .as_ref()
            .map(|(_, t)| Arc::clone(t));
        table.map(|t| t.specs_512(want_table)).unwrap_or_default()
    }

    /// Return the logical sector size of any staged `inactive` table.
    pub fn inactive_sector_size(&self) -> Option<u32> {
        self.state
            .lock()
            .inactive
            .as_ref()
            .map(|(_, t)| t.sector_size)
    }

    #[inline]
    fn drain_table_inflight(table: &DmTable) {
        while table.inflight.load(Ordering::Acquire) != 0 {
            crate::dm_wait_yield();
        }
    }

    /// Pin the active table generation and increment its in-flight counter
    /// under the FIFO-fair `state` ticket mutex, releasing the lock before
    /// backing I/O. Never spins or yields (safe to call while higher-level
    /// filesystems hold non-sleepable spinlocks).
    fn begin_io(&self) -> Result<DmInflightGuard, BlockError> {
        match self.phase_hint.load(Ordering::Acquire) {
            HINT_SUSPENDED => return Err(BlockError::Suspended),
            HINT_REMOVING => return Err(BlockError::Offline),
            _ => {}
        }
        let st = self.state.lock();
        match st.phase {
            DmPhase::Open
            | DmPhase::DrainingRetired
            | DmPhase::Reloading {
                live_open: true, ..
            } => {
                let table = Arc::clone(st.active.as_ref().ok_or(BlockError::Offline)?);
                table.inflight.fetch_add(1, Ordering::AcqRel);
                Ok(DmInflightGuard { table })
            }
            DmPhase::Suspending
            | DmPhase::Suspended
            | DmPhase::Reloading {
                live_open: false, ..
            } => Err(BlockError::Suspended),
            DmPhase::Removing => Err(BlockError::Offline),
        }
    }

    /// Return `true` iff `next` preserves the exact target mapping semantics of
    /// `cur` for every logical sector in `[0, cur.total_sectors)`.
    ///
    /// Permits coalescing/splitting identical contiguous entries and appending
    /// new extents `[cur.total_sectors, next.total_sectors)` for online volume
    /// growth, while rejecting backing replacement, physical-offset shifts, or
    /// key changes on mounted extents so live filesystem caches cannot observe
    /// unrelated disk contents.
    fn preserves_prefix_mapping(cur: &DmTable, next: &DmTable) -> bool {
        if next.total_sectors < cur.total_sectors || next.sector_size != cur.sector_size {
            return false;
        }
        let factor = (cur.sector_size / DEFAULT_SECTOR_SIZE) as u64;
        let mut pos = 0u64;
        let mut ci = 0usize;
        let mut ni = 0usize;
        while pos < cur.total_sectors {
            let (Some(ce), Some(ne)) = (cur.entries.get(ci), next.entries.get(ni)) else {
                return false;
            };
            let cur_end = ce.logical_start.saturating_add(ce.sector_count);
            let next_end = ne.logical_start.saturating_add(ne.sector_count);
            if pos < ce.logical_start || pos >= cur_end || pos < ne.logical_start || pos >= next_end
            {
                return false;
            }
            let cur_off = pos - ce.logical_start;
            let next_off = pos - ne.logical_start;
            let same_segment = match (&ce.kind, &ne.kind) {
                (
                    DmTargetKind::Linear {
                        target: t1,
                        start_sector: s1,
                    },
                    DmTargetKind::Linear {
                        target: t2,
                        start_sector: s2,
                    },
                ) => {
                    core::ptr::eq(Arc::as_ptr(t1) as *const (), Arc::as_ptr(t2) as *const ())
                        && s1.checked_add(cur_off) == s2.checked_add(next_off)
                }
                (
                    DmTargetKind::Crypt {
                        target: t1,
                        start_sector: s1,
                        cipher: c1,
                        key: k1,
                        iv_offset: iv1,
                    },
                    DmTargetKind::Crypt {
                        target: t2,
                        start_sector: s2,
                        cipher: c2,
                        key: k2,
                        iv_offset: iv2,
                    },
                ) => {
                    let iv_matches = match (*c1, *c2) {
                        (DmCryptCipher::AesXtsPlain64, DmCryptCipher::AesXtsPlain64) => {
                            iv1.wrapping_add(cur_off.wrapping_mul(factor))
                                == iv2.wrapping_add(next_off.wrapping_mul(factor))
                        }
                        (DmCryptCipher::NilixAes128Xts, DmCryptCipher::NilixAes128Xts) => {
                            iv1 == iv2
                        }
                        _ => false,
                    };
                    core::ptr::eq(Arc::as_ptr(t1) as *const (), Arc::as_ptr(t2) as *const ())
                        && s1.checked_add(cur_off) == s2.checked_add(next_off)
                        && iv_matches
                        && k1.ct_eq(k2)
                }
                (DmTargetKind::Zero, DmTargetKind::Zero)
                | (DmTargetKind::Error, DmTargetKind::Error) => true,
                _ => false,
            };
            if !same_segment {
                return false;
            }
            let step_end = cur_end.min(next_end).min(cur.total_sectors);
            pos = step_end;
            if pos == cur_end {
                ci += 1;
            }
            if pos == next_end {
                ni += 1;
            }
        }
        true
    }

    /// Validate compatibility of promoting `next` over `cur` while protected or
    /// referenced by stacked dependents.
    fn validate_reload_compatibility(
        cur: Option<&DmTable>,
        next: &DmTable,
        protected: bool,
        active_deps: u32,
        staged_deps: u32,
    ) -> Result<(), BlockError> {
        // Active lower-DM table replacement while upper DM mappings are active is
        // rejected conservatively so upper partial-sector RMW / chunked writes
        // can never split across lower table generations.
        if active_deps > 0 {
            return Err(BlockError::Busy);
        }
        if let Some(cur_t) = cur {
            if staged_deps > 0
                && (next.sector_size != cur_t.sector_size
                    || next.total_sectors < cur_t.total_sectors
                    || (!cur_t.read_only && next.read_only))
            {
                return Err(BlockError::Busy);
            }
            if protected {
                if next.sector_size != cur_t.sector_size
                    || next.total_sectors < cur_t.total_sectors
                    || (!cur_t.read_only && next.read_only)
                    || !Self::preserves_prefix_mapping(cur_t, next)
                {
                    return Err(BlockError::Busy);
                }
                let old_dur = cur_t.durability();
                let new_dur = next.durability();
                if old_dur != DurabilityGuarantee::Unsupported
                    && new_dur == DurabilityGuarantee::Unsupported
                {
                    return Err(BlockError::Busy);
                }
            }
        }
        Ok(())
    }

    fn flush_visited(&self, visited: &mut PtrVisitedSet) -> Result<(), BlockError> {
        let guard = self.begin_io()?;
        guard.table.flush_visited(visited)
    }

    fn flush_backing_targets_visited(&self, visited: &mut PtrVisitedSet) -> Result<(), BlockError> {
        let guard = self.begin_io()?;
        guard.table.flush_backing_targets_visited(visited)
    }

    fn durability_visited(&self, visited: &mut PtrVisitedSet) -> DurabilityGuarantee {
        let table = self.state.lock().active.clone();
        match table {
            Some(t) => t.durability_visited(visited),
            None => DurabilityGuarantee::Unsupported,
        }
    }

    /// Suspend (`suspend = true`) or resume / atomically reload (`suspend = false`).
    ///
    /// - `suspend = true` is rejected with `BlockError::Busy` while protected by
    ///   any direct or stacked mounted filesystem (`is_protected()`) or when a
    ///   staged candidate would make subsequent resume impossible.
    /// - In-flight I/O on the previous table generation drains via per-table
    ///   `inflight` counters OUTSIDE all DM locks.
    /// - `suspend = false` with a staged `inactive` table reserves that exact
    ///   candidate generation, drains + flushes old-generation writes outside
    ///   locks, transfers mounted protection atomically across the child-set
    ///   difference, revalidates backing writability, and promotes `inactive` ->
    ///   `active`. On any failure, the original stable phase, active table, and
    ///   staged candidate are restored.
    ///
    /// Returns `(counts, retired_any)` captured at the commit point, where
    /// `retired_any` is `true` iff a previous active table was retired.
    fn set_suspended_with_counts(
        &self,
        suspend: bool,
    ) -> Result<(DmStatusCounts, bool), BlockError> {
        if suspend {
            // Phase 1: reserve `Suspending` atomically under `DM_GRAPH_LOCK` + `state`.
            let drain_target = {
                let _graph = DM_GRAPH_LOCK.lock();
                let mut st = self.state.lock();
                match st.phase {
                    DmPhase::Removing => return Err(BlockError::NotFound),
                    DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired => {
                        return Err(BlockError::Busy);
                    }
                    DmPhase::Suspended => return Ok((Self::counts_from_state(&st), false)),
                    DmPhase::Open => {
                        if st.is_protected() {
                            return Err(BlockError::Busy);
                        }
                        if st.dm_active_dependents > 0 && st.inactive.is_some() {
                            return Err(BlockError::Busy);
                        }
                        self.set_phase_locked(&mut st, DmPhase::Suspending);
                        st.active.clone()
                    }
                }
            };

            // Phase 2: drain in-flight I/O strictly outside all locks.
            if let Some(old) = drain_target {
                Self::drain_table_inflight(&old);
            }

            // Phase 3: transition `Suspending -> Suspended` and snapshot counts.
            let mut st = self.state.lock();
            if st.phase == DmPhase::Suspending {
                self.set_phase_locked(&mut st, DmPhase::Suspended);
            }
            return Ok((Self::counts_from_state(&st), false));
        }

        // Resume or live atomic reload.
        // Phase 1: validate and reserve `Reloading { generation, was_suspended, live_open }`.
        // Keep table pins outside `_graph` so even early `?` returns drop
        // `Arc<DmTable>` strictly AFTER `DM_GRAPH_LOCK` is released.
        let mut phase1_cur: Option<Arc<DmTable>> = None;
        let mut phase1_next: Option<Arc<DmTable>> = None;
        let (cand_gen, was_suspended, live_open) = {
            let _graph = DM_GRAPH_LOCK.lock();
            let (cur_opt, next_opt, protected, active_deps, staged_deps, was_susp) = {
                let mut st = self.state.lock();
                match st.phase {
                    DmPhase::Removing => return Err(BlockError::NotFound),
                    DmPhase::Suspending | DmPhase::Reloading { .. } | DmPhase::DrainingRetired => {
                        return Err(BlockError::Busy);
                    }
                    DmPhase::Open | DmPhase::Suspended => {
                        let was_susp = st.phase == DmPhase::Suspended;
                        let Some((gen, ref next_tbl)) = st.inactive else {
                            self.set_phase_locked(&mut st, DmPhase::Open);
                            return Ok((Self::counts_from_state(&st), false));
                        };
                        (
                            st.active.clone(),
                            Some((gen, Arc::clone(next_tbl))),
                            st.is_protected(),
                            st.dm_active_dependents,
                            st.dm_staged_dependents,
                            was_susp,
                        )
                    }
                }
            };
            let (gen, next_tbl) = next_opt.ok_or(BlockError::Invalid)?;
            phase1_cur = cur_opt;
            phase1_next = Some(next_tbl);
            let next_ref = phase1_next.as_deref().ok_or(BlockError::Invalid)?;
            Self::validate_reload_compatibility(
                phase1_cur.as_deref(),
                next_ref,
                protected,
                active_deps,
                staged_deps,
            )?;
            verify_table_stack_depth(next_ref)?;
            revalidate_backing_writability_locked(next_ref)?;
            // Exclude writable->read-only transitions from `live_open` so all
            // in-flight writes on the writable generation drain BEFORE the
            // durability barrier flushes backing devices.
            let ro_downgrade =
                phase1_cur.as_deref().is_some_and(|c| !c.read_only) && next_ref.read_only;
            let live_open = !was_susp
                && !ro_downgrade
                && phase1_cur
                    .as_deref()
                    .is_some_and(|c| Self::preserves_prefix_mapping(c, next_ref));
            let mut st = self.state.lock();
            self.set_phase_locked(
                &mut st,
                DmPhase::Reloading {
                    generation: gen,
                    was_suspended: was_susp,
                    live_open,
                },
            );
            (gen, was_susp, live_open)
        };
        let drain_target = phase1_cur;
        let cand_table = phase1_next.ok_or(BlockError::Invalid)?;

        let restore_phase = |this: &DmDevice, was_susp: bool, live: bool, expected_gen: u64| {
            let mut st = this.state.lock();
            if st.phase
                == (DmPhase::Reloading {
                    generation: expected_gen,
                    was_suspended: was_susp,
                    live_open: live,
                })
            {
                let stable = if was_susp {
                    DmPhase::Suspended
                } else {
                    DmPhase::Open
                };
                this.set_phase_locked(&mut st, stable);
            }
        };

        // Phase 2: establish a durability barrier on writable old backing
        // targets strictly outside all locks.
        // - For `live_open` (all mounted reloads + unmounted prefix-preserving
        //   growth), `begin_io()` keeps running without stalling during flush;
        //   remaining `old_table.inflight` requests drain in Phase 4 after the
        //   atomic swap before `old_table` is dropped.
        // - For `!live_open` (suspended resume or unmounted backing replacement),
        //   `begin_io()` rejects new I/O immediately with `Suspended`, so we
        //   drain old in-flight I/O before flushing and swapping.
        if let Some(ref old_table) = drain_target {
            if !live_open {
                Self::drain_table_inflight(old_table);
            }
            if !old_table.read_only {
                if let Err(err) = old_table.flush_backing_targets() {
                    restore_phase(self, was_suspended, live_open, cand_gen);
                    return Err(err);
                }
            }
        }

        // Phase 3: commit exact reserved generation under `DM_GRAPH_LOCK`,
        // transferring mounted protection across the child-set difference and
        // promoting backing DM dependent leases `LEASE_STAGED -> LEASE_ACTIVE`.
        let mut _phase3_cur: Option<Arc<DmTable>> = None;
        let (committed_counts, retired) = {
            let _graph = DM_GRAPH_LOCK.lock();
            let (cur_opt, protected, active_deps, staged_deps, gen_matches) = {
                let st = self.state.lock();
                let matches_phase = st.phase
                    == (DmPhase::Reloading {
                        generation: cand_gen,
                        was_suspended,
                        live_open,
                    });
                let matches_inactive = st
                    .inactive
                    .as_ref()
                    .is_some_and(|(g, t)| *g == cand_gen && Arc::ptr_eq(t, &cand_table));
                (
                    st.active.clone(),
                    st.is_protected(),
                    st.dm_active_dependents,
                    st.dm_staged_dependents,
                    matches_phase && matches_inactive,
                )
            };
            _phase3_cur = cur_opt;
            if !gen_matches {
                restore_phase(self, was_suspended, live_open, cand_gen);
                return Err(BlockError::Busy);
            }
            if let Err(err) = Self::validate_reload_compatibility(
                _phase3_cur.as_deref(),
                &cand_table,
                protected,
                active_deps,
                staged_deps,
            ) {
                restore_phase(self, was_suspended, live_open, cand_gen);
                return Err(err);
            }
            if let Err(err) = verify_table_stack_depth(&cand_table) {
                restore_phase(self, was_suspended, live_open, cand_gen);
                return Err(err);
            }
            if let Err(err) = revalidate_backing_writability_locked(&cand_table) {
                restore_phase(self, was_suspended, live_open, cand_gen);
                return Err(err);
            }

            let (added_children, removed_children) = if protected {
                let old_children: &[Arc<dyn BlockDevice>] = _phase3_cur
                    .as_deref()
                    .map_or(&[], |t| t.unique_backing_dms.as_slice());
                let added = match diff_unique_dms(&cand_table.unique_backing_dms, old_children) {
                    Ok(v) => v,
                    Err(err) => {
                        restore_phase(self, was_suspended, live_open, cand_gen);
                        return Err(err);
                    }
                };
                let removed = match diff_unique_dms(old_children, &cand_table.unique_backing_dms) {
                    Ok(v) => v,
                    Err(err) => {
                        restore_phase(self, was_suspended, live_open, cand_gen);
                        return Err(err);
                    }
                };
                if let Err(err) = propagate_protection_delta_locked(&added, true) {
                    restore_phase(self, was_suspended, live_open, cand_gen);
                    return Err(err);
                }
                (added, removed)
            } else {
                (Vec::new(), Vec::new())
            };

            // Promote candidate's backing DM dependent leases from STAGED -> ACTIVE.
            for backing in &cand_table.unique_backing_dms {
                if let Some(dm) = backing.as_dm_device() {
                    dm.promote_dependent_lease();
                }
            }
            cand_table.lease_role.store(LEASE_ACTIVE, Ordering::Release);

            // Publish replacement table and capture committed counts. For
            // `live_open` reloads with a prior active table, transition to
            // `DmPhase::DrainingRetired` so new I/O immediately uses the new
            // table while competing suspend/reload/remove transitions remain
            // excluded until Phase 4 drains `old_active.inflight == 0`.
            let (old_active, counts) = {
                let mut st = self.state.lock();
                let taken = st.inactive.take().map(|(_, t)| t);
                let prev = st.active.take();
                st.active = taken;
                let post_swap_phase = if live_open && prev.is_some() {
                    DmPhase::DrainingRetired
                } else {
                    DmPhase::Open
                };
                self.set_phase_locked(&mut st, post_swap_phase);
                (prev, Self::counts_from_state(&st))
            };

            // Release obsolete direct-parent protection references (infallible,
            // zero heap allocation).
            let _ = added_children;
            let _ = propagate_protection_delta_locked(&removed_children, false);

            (
                counts,
                DmRetiredTables {
                    _active: old_active,
                    _inactive: None,
                },
            )
        };

        // Phase 4: for `live_open` reloads, wait for any requests that entered
        // `old_active` before the atomic swap to finish (strictly outside all
        // locks, safely yielding via `dm_wait_yield()`), THEN transition
        // `DrainingRetired -> Open` before dropping `retired` and releasing its
        // backing/partition/DM leases.
        if live_open {
            if let Some(ref old_active) = retired._active {
                Self::drain_table_inflight(old_active);
                let mut st = self.state.lock();
                if st.phase == DmPhase::DrainingRetired {
                    self.set_phase_locked(&mut st, DmPhase::Open);
                }
            }
        }
        let retired_any = retired.has_tables();
        drop(retired);
        Ok((committed_counts, retired_any))
    }

    pub fn set_suspended(&self, suspend: bool) -> Result<(), BlockError> {
        let _ = self.set_suspended_with_counts(suspend)?;
        Ok(())
    }

    /// Execute an in-place encrypted sector write for stacked upper DM callers
    /// that already own a mutable admitted scratch buffer, eliminating nested
    /// per-layer `BlockingIo` allocations across multi-layer `dm-crypt` stacks.
    fn write_sync_in_place(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let guard = self.begin_io()?;
        let table = &guard.table;
        if table.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = table.validate_io(sector, buf.len())?;
        if table.range_has_crypt(sector, total_req_sectors)? {
            table.encrypt_slice_in_place(sector, buf)?;
        }
        let _rmw = self.rmw_lock.lock();
        let mut submitted_any = false;
        table.submit_write_in_place(sector, buf, &mut submitted_any)
    }

    /// Atomically drain in-flight I/O and promote any staged `inactive` table
    /// to `active` without exposing a suspended window to concurrent I/O.
    pub fn reload_inactive_table(&self) -> Result<(), BlockError> {
        self.set_suspended(false)
    }

    fn snapshot_counts(&self) -> (u32, u32, u32, bool, bool) {
        let st = self.state.lock();
        let active_targets = st
            .active
            .as_ref()
            .map(|t| t.entries.len() as u32)
            .unwrap_or(0);
        let inactive_targets = st
            .inactive
            .as_ref()
            .map(|(_, t)| t.entries.len() as u32)
            .unwrap_or(0);
        let read_only = st.active.as_ref().is_some_and(|t| t.read_only);
        (
            active_targets,
            inactive_targets,
            st.open_count(),
            st.phase.is_suspended_view(),
            read_only,
        )
    }
}

impl BlockDevice for DmDevice {
    fn name(&self) -> &str {
        &self.name
    }

    fn sector_size(&self) -> u32 {
        self.state
            .lock()
            .active
            .as_ref()
            .map(|t| t.sector_size)
            .unwrap_or(DEFAULT_SECTOR_SIZE)
    }

    fn capacity_sectors(&self) -> u64 {
        self.state
            .lock()
            .active
            .as_ref()
            .map(|t| t.total_sectors)
            .unwrap_or(0)
    }

    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        let (ssz, sectors) = {
            let st = self.state.lock();
            match st.active.as_ref() {
                Some(t) => (t.sector_size, t.total_sectors),
                None => (DEFAULT_SECTOR_SIZE, 0),
            }
        };
        BlockGeometry::from_logical(ssz, sectors)
    }

    fn is_read_only(&self) -> bool {
        self.state
            .lock()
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
        // Counted admission FIRST (before `rmw_lock` and before pre-encryption)
        // so sector interpretation can never cross a geometry-changing reload.
        let guard = self.begin_io()?;
        let table = &guard.table;
        if table.read_only {
            return Err(BlockError::ReadOnly);
        }
        let total_req_sectors = table.validate_io(sector, buf.len())?;
        let has_crypt = table.range_has_crypt(sector, total_req_sectors)?;

        let mut scratch = if has_crypt {
            let scratch_len = table.crypt_scratch_bytes(buf.len())?;
            Some(ZeroizingAdmittedBuf::try_zeroed(scratch_len)?)
        } else {
            None
        };
        let mut submitted_any = false;
        table.write_aligned_unlocked(
            &self.rmw_lock,
            sector,
            buf,
            scratch.as_mut(),
            &mut submitted_any,
        )
    }

    fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
        if writes.is_empty() {
            return Ok(());
        }
        // Pin one generation across the entire batch so ext2 metadata batches
        // never span two DM tables, while encrypting every chunk outside `rmw_lock`.
        let guard = self.begin_io()?;
        let table = &guard.table;
        if table.read_only {
            return Err(BlockError::ReadOnly);
        }
        let mut any_crypt = false;
        let mut max_len = 0usize;
        for &(sector, buf) in writes {
            let sectors = table.validate_io(sector, buf.len())?;
            if !any_crypt && table.range_has_crypt(sector, sectors)? {
                any_crypt = true;
            }
            max_len = max_len.max(buf.len());
        }
        let mut scratch = if any_crypt {
            let scratch_len = table.crypt_scratch_bytes(max_len)?;
            Some(ZeroizingAdmittedBuf::try_zeroed(scratch_len)?)
        } else {
            None
        };

        let mut submitted_any = false;
        for &(sector, buf) in writes {
            let written = table.write_aligned_unlocked(
                &self.rmw_lock,
                sector,
                buf,
                scratch.as_mut(),
                &mut submitted_any,
            )?;
            if written != buf.len() {
                return Err(BlockError::Io);
            }
        }
        Ok(())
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

            let limit = usize::try_from(capacity_bytes - offset).unwrap_or(usize::MAX);
            let to_read = buf.len().min(limit);
            let needs_rmw = (offset % sector_size) != 0 || ((to_read as u64) % sector_size) != 0;
            let mut sector_buf = if needs_rmw {
                Some(ZeroizingAdmittedBuf::try_zeroed(sector_size as usize)?)
            } else {
                None
            };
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
                        let n =
                            table.read_sync(sector_idx, &mut buf[buf_pos..buf_pos + full_len])?;
                        if n != full_len {
                            return Err(BlockError::Io);
                        }
                        buf_pos += full_len;
                        file_offset += full_len as u64;
                        continue;
                    }
                }

                let sb = sector_buf.as_mut().ok_or(BlockError::Invalid)?;
                let n = table.read_sync(sector_idx, sb.as_mut_slice())?;
                if n != sector_size as usize {
                    return Err(BlockError::Io);
                }
                buf[buf_pos..buf_pos + available]
                    .copy_from_slice(&sb.as_slice()[sector_off..sector_off + available]);
                buf_pos += available;
                file_offset += available as u64;
            }
            Ok(buf_pos)
        })();
        Some(res)
    }

    fn write_bytes_at(&self, offset: u64, data: &[u8]) -> Option<Result<usize, BlockError>> {
        let res = (|| -> Result<usize, BlockError> {
            // Consistent lock order: `begin_io()` BEFORE `rmw_lock`.
            let guard = self.begin_io()?;
            let table = &guard.table;
            if table.read_only {
                return Err(BlockError::ReadOnly);
            }
            let sector_size = u64::from(table.sector_size);
            let ssz = table.sector_size as usize;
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

            let first_sector = offset / sector_size;
            let last_sector = (offset + to_write as u64 - 1) / sector_size;
            let span_sectors = last_sector - first_sector + 1;
            let has_crypt = table.range_has_crypt(first_sector, span_sectors)?;

            // Fully sector-aligned writes skip RMW buffer allocation completely
            // and run unlocked chunked encryption with at most one scratch buffer
            // (<= 65,552 B charged for 64 KiB logical sectors).
            if (offset % sector_size) == 0 && (to_write % ssz) == 0 {
                let mut scratch = if has_crypt {
                    let scratch_len = table.crypt_scratch_bytes(to_write)?;
                    Some(ZeroizingAdmittedBuf::try_zeroed(scratch_len)?)
                } else {
                    None
                };
                let mut submitted_any = false;
                return table.write_aligned_unlocked(
                    &self.rmw_lock,
                    first_sector,
                    &data[..to_write],
                    scratch.as_mut(),
                    &mut submitted_any,
                );
            }

            // Unaligned / partial-sector writes allocate AT MOST ONE admitted
            // buffer sized `max(sector_size, crypt_scratch_bytes)` and reuse it
            // for BOTH unlocked full-sector middle chunks AND in-place RMW
            // encryption (so 64 KiB logical sectors stay at 65,552 B <= 128 KiB).
            let buf_len = if has_crypt {
                table.crypt_scratch_bytes(to_write.max(ssz))?.max(ssz)
            } else {
                ssz
            };
            let mut work_buf = ZeroizingAdmittedBuf::try_zeroed(buf_len)?;

            let mut submitted_any = false;
            let mut file_offset = offset;
            let mut data_pos = 0usize;
            while data_pos < to_write && file_offset < capacity_bytes {
                let sector_idx = file_offset / sector_size;
                let sector_off = (file_offset % sector_size) as usize;
                let bytes_until_eof =
                    usize::try_from(capacity_bytes - file_offset).unwrap_or(usize::MAX);
                let available = (ssz - sector_off)
                    .min(to_write - data_pos)
                    .min(bytes_until_eof);

                if sector_off == 0 && available == ssz && (to_write - data_pos) >= ssz {
                    let max_full = (to_write - data_pos).min(bytes_until_eof);
                    let full_len = max_full - (max_full % ssz);
                    if full_len > 0 {
                        // Reuse the already-allocated `work_buf` unconditionally
                        // (even on a Linear upper mapping) so stacked linear-over-crypt
                        // writes forward `&mut work_buf` in place without allocating
                        // a second 64 KiB buffer in the lower crypt layer.
                        let n = table.write_aligned_unlocked(
                            &self.rmw_lock,
                            sector_idx,
                            &data[data_pos..data_pos + full_len],
                            Some(&mut work_buf),
                            &mut submitted_any,
                        )?;
                        if n != full_len {
                            return Err(BlockError::Io);
                        }
                        data_pos += full_len;
                        file_offset += full_len as u64;
                        continue;
                    }
                }

                // Partial-sector RMW: hold `rmw_lock`, read sector into `work_buf[..ssz]`,
                // patch bytes, encrypt IN PLACE if `Crypt`, and submit directly
                // (reusing `work_buf` through any stacked child `DmDevice`).
                let _rmw = self.rmw_lock.lock();
                let sector_slice = &mut work_buf.as_mut_slice()[..ssz];
                let rn = match table.read_sync(sector_idx, sector_slice) {
                    Ok(n) => n,
                    Err(
                        BlockError::NoMem
                        | BlockError::Suspended
                        | BlockError::Offline
                        | BlockError::Busy,
                    ) if submitted_any => {
                        return Err(BlockError::Io);
                    }
                    Err(e) => return Err(e),
                };
                if rn != ssz {
                    return Err(BlockError::Io);
                }
                sector_slice[sector_off..sector_off + available]
                    .copy_from_slice(&data[data_pos..data_pos + available]);
                if has_crypt {
                    table.encrypt_slice_in_place(sector_idx, sector_slice)?;
                }
                let wn =
                    table.submit_write_in_place(sector_idx, sector_slice, &mut submitted_any)?;
                if wn != ssz {
                    return Err(BlockError::Io);
                }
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
        // Snapshot active table first so backing `durability()` calls never run
        // while holding `self.state`.
        let table = self.state.lock().active.clone();
        match table {
            Some(t) => t.durability(),
            None => DurabilityGuarantee::Unsupported,
        }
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
                if bio.op == BioOp::Write {
                    for vec in bio.vecs.as_mut_slice().iter_mut() {
                        zeroize_stack(vec.as_mut_slice());
                    }
                }
                bio.complete(Err(BlockError::PermissionDenied));
                return Err(BlockError::PermissionDenied);
            }
        }

        // Execute BIO outside `state.lock()` via `DmInflightGuard`, releasing
        // all guards and locks strictly before `bio.complete(result)`.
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
                                Ok(n) if n == len => {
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
                                Ok(_) => {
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
            },
            BioOp::Write => match self.begin_io() {
                Err(e) => Err(e),
                Ok(guard) => {
                    let table = &guard.table;
                    let ssz = table.sector_size as usize;
                    let preflight = (|| -> Result<bool, BlockError> {
                        if bio.vecs.is_empty() {
                            return Err(BlockError::Invalid);
                        }
                        if table.read_only {
                            return Err(BlockError::ReadOnly);
                        }
                        let mut check_sector = bio.sector;
                        let mut total_bytes = 0usize;
                        let mut any_crypt = false;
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
                            if !any_crypt && table.range_has_crypt(check_sector, sectors)? {
                                any_crypt = true;
                            }
                            check_sector = end_sector;
                        }
                        let _ = total_bytes;
                        Ok(any_crypt)
                    })();
                    match preflight {
                        Err(e) => Err(e),
                        Ok(any_crypt) => {
                            // Owned `BioVec` payloads are encrypted IN PLACE completely
                            // outside `rmw_lock` with ZERO extra `BlockingIo` scratch
                            // allocation (so 64 KiB BIOs stay strictly within the 128 KiB
                            // owner budget). Every vector is zeroized before completion.
                            let mut enc_err = None;
                            if any_crypt {
                                let mut cur_sector = bio.sector;
                                for vec in bio.vecs.as_mut_slice().iter_mut() {
                                    let len = vec.len();
                                    if let Err(e) =
                                        table.encrypt_slice_in_place(cur_sector, vec.as_mut_slice())
                                    {
                                        enc_err = Some(e);
                                        break;
                                    }
                                    cur_sector += (len / ssz) as u64;
                                }
                            }
                            let res = if let Some(e) = enc_err {
                                Err(e)
                            } else {
                                let _rmw = self.rmw_lock.lock();
                                let mut cur_sector = bio.sector;
                                let mut total = 0usize;
                                let mut submitted_any = false;
                                let mut err = None;
                                for vec in bio.vecs.as_mut_slice().iter_mut() {
                                    let slice = vec.as_mut_slice();
                                    let len = slice.len();
                                    match table.submit_write_in_place(
                                        cur_sector,
                                        slice,
                                        &mut submitted_any,
                                    ) {
                                        Ok(n) if n == len => {
                                            total = match total.checked_add(n) {
                                                Some(v) => v,
                                                None => {
                                                    err = Some(BlockError::TooLarge);
                                                    break;
                                                }
                                            };
                                            cur_sector += (len / ssz) as u64;
                                        }
                                        Ok(_) => {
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
                            };
                            res
                        }
                    }
                }
            },
        };
        // Zeroize every owned write BIO payload before completion on all paths
        // (including early admission/permission/preflight rejections).
        if bio.op == BioOp::Write {
            for vec in bio.vecs.as_mut_slice().iter_mut() {
                zeroize_stack(vec.as_mut_slice());
            }
        }
        bio.complete(result);
        Ok(())
    }
}

type DmStatusCounts = (u32, u32, u32, bool, bool);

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
    /// `true` while `DM_DEV_CREATE` is registering the device in `block` and
    /// `devfs`; hidden from all lookup, status, load, remove, and stacking paths
    /// until [`DmControlRegistry::publish_created`] clears it.
    creating: bool,
}

impl DmSlot {
    fn try_info_from_counts(
        &self,
        counts: (u32, u32, u32, bool, bool),
    ) -> Result<DmSlotInfo, BlockError> {
        let (active_targets, inactive_targets, open_count, suspended, read_only) = counts;
        let mut name = String::new();
        name.try_reserve_exact(self.name.len())
            .map_err(|_| BlockError::NoMem)?;
        name.push_str(&self.name);
        let mut dev_name = String::new();
        dev_name
            .try_reserve_exact(self.dev_name.len())
            .map_err(|_| BlockError::NoMem)?;
        dev_name.push_str(&self.dev_name);
        Ok(DmSlotInfo {
            name,
            dev_name,
            minor: self.minor,
            active_targets,
            inactive_targets,
            open_count,
            suspended,
            read_only,
        })
    }
}

/// Format `"dm-{minor}"` using a stack buffer and fallible `String` allocation
/// (zero infallible `format!`).
fn try_format_dm_name(minor: u32) -> Result<String, BlockError> {
    let mut digits = [0u8; 10];
    let mut dlen = 0usize;
    let mut n = minor;
    if n == 0 {
        digits[0] = b'0';
        dlen = 1;
    } else {
        while n > 0 {
            digits[dlen] = b'0' + (n % 10) as u8;
            dlen += 1;
            n /= 10;
        }
        digits[..dlen].reverse();
    }
    let mut s = String::new();
    s.try_reserve_exact(3 + dlen)
        .map_err(|_| BlockError::NoMem)?;
    s.push_str("dm-");
    if let Ok(num_str) = core::str::from_utf8(&digits[..dlen]) {
        s.push_str(num_str);
    }
    Ok(s)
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

    fn create_inner(
        &mut self,
        name: &str,
        creating: bool,
    ) -> Result<(DmSlotInfo, Arc<DmDevice>), BlockError> {
        if name.is_empty() || name.len() > 127 || self.slots.len() >= Self::MAX_DEVICES {
            return Err(BlockError::Invalid);
        }
        if self.slots.iter().any(|s| s.name == name) {
            return Err(BlockError::Busy);
        }
        self.slots.try_reserve(1).map_err(|_| BlockError::NoMem)?;
        let minor = self.next_minor;
        let dev_name = try_format_dm_name(minor)?;
        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(name);
        let device = DmDevice::try_new_empty_with_minor(&dev_name, minor)?;
        let slot = DmSlot {
            name: owned_name,
            dev_name,
            minor,
            device: Arc::clone(&device),
            creating,
        };
        let info = slot.try_info_from_counts(device.snapshot_counts())?;
        self.next_minor = self.next_minor.saturating_add(1);
        self.slots.push(slot);
        Ok((info, device))
    }

    /// Create a published device-mapper slot and its single persistent `Arc<DmDevice>`.
    pub fn create(&mut self, name: &str) -> Result<(DmSlotInfo, Arc<DmDevice>), BlockError> {
        self.create_inner(name, false)
    }

    /// Reserve a device-mapper slot in unpublished `creating` state so concurrent
    /// table/status/remove/stacking callers cannot observe a half-registered device
    /// until [`Self::publish_created`] completes.
    pub fn create_pending(
        &mut self,
        name: &str,
    ) -> Result<(DmSlotInfo, Arc<DmDevice>), BlockError> {
        self.create_inner(name, true)
    }

    /// Mark an identity-matched `creating` slot published after external
    /// `block` and `devfs` registration both succeeded.
    pub fn publish_created(&mut self, name: &str, device: &Arc<DmDevice>) -> bool {
        if let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.name == name && Arc::ptr_eq(&s.device, device) && s.creating)
        {
            slot.creating = false;
            true
        } else {
            false
        }
    }

    /// Return `true` iff any other DM slot's active or staged table depends on `dev_name`.
    fn has_dependent(&self, dev_name: &str) -> bool {
        self.slots
            .iter()
            .any(|s| !s.creating && s.dev_name != dev_name && s.device.depends_on(dev_name, 0))
    }

    /// Return `true` iff any device-mapper active or staged table depends directly
    /// or transitively on `dev_name` (whole disk or partition). Fails closed
    /// (`true`) on traversal allocation failure.
    pub fn is_device_referenced(&self, dev_name: &str) -> bool {
        self.try_is_device_referenced(dev_name).unwrap_or(true)
    }

    /// Fallible variant of [`Self::is_device_referenced`] that distinguishes
    /// `Err(BlockError::NoMem)` during stacked-DM dependency traversal from a
    /// genuine reference so autoclear can schedule an independent OOM retry.
    pub fn try_is_device_referenced(&self, dev_name: &str) -> Result<bool, BlockError> {
        let mut visited = PtrVisitedSet::new();
        for slot in &self.slots {
            if !slot.creating && slot.device.depends_on_visited(dev_name, 0, &mut visited)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Resolve a device-mapper logical name (e.g. from `/dev/mapper/<name>`)
    /// to its `dm-N` dev name using fallible string allocation.
    pub fn try_dev_name_for(&self, name: &str) -> Result<Option<String>, BlockError> {
        let Some(slot) = self
            .slots
            .iter()
            .find(|s| !s.creating && s.name == name && !s.device.is_removing())
        else {
            return Ok(None);
        };
        let mut out = String::new();
        out.try_reserve_exact(slot.dev_name.len())
            .map_err(|_| BlockError::NoMem)?;
        out.push_str(&slot.dev_name);
        Ok(Some(out))
    }

    /// Snapshot status header counts for `name`, deriving `read_only` from the
    /// queried table generation (`inactive` when `query_inactive` is set, else
    /// `active`).
    pub fn status_for(&self, name: &str, query_inactive: bool) -> Result<DmSlotInfo, BlockError> {
        let slot = self
            .slots
            .iter()
            .find(|s| !s.creating && s.name == name && !s.device.is_removing())
            .ok_or(BlockError::NotFound)?;
        let counts = slot.device.snapshot_status_counts(query_inactive)?;
        slot.try_info_from_counts(counts)
    }

    pub fn status(&self, name: &str) -> Result<DmSlotInfo, BlockError> {
        self.status_for(name, false)
    }

    /// Force-remove an identity-matched unpublished `creating` slot during
    /// creation rollback only, returning `(dev_name, device)` so the caller drops
    /// the device strictly outside `GLOBAL_DM_REGISTRY`.
    pub fn rollback_created(
        &mut self,
        name: &str,
        device: &Arc<DmDevice>,
    ) -> Option<(String, Arc<DmDevice>)> {
        let pos = self
            .slots
            .iter()
            .position(|s| s.creating && s.name == name && Arc::ptr_eq(&s.device, device))?;
        let removed = self.slots.remove(pos);
        Some((removed.dev_name, removed.device))
    }

    /// List all published, non-removing DM devices using fallible allocations.
    /// Reserves `self.slots.len()` (bounded by `MAX_DEVICES == 32`) upfront so
    /// concurrent removal-rollback on a slot cannot exceed reserved capacity.
    pub fn try_list(&self) -> Result<Vec<DmSlotInfo>, BlockError> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.slots.len())
            .map_err(|_| BlockError::NoMem)?;
        for slot in &self.slots {
            if !slot.creating && !slot.device.is_removing() {
                out.push(slot.try_info_from_counts(slot.device.snapshot_counts())?);
            }
        }
        Ok(out)
    }
}

impl Default for DmControlRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global device-mapper control registry backing `/dev/mapper/control`.
pub static GLOBAL_DM_REGISTRY: Mutex<DmControlRegistry> = Mutex::new(DmControlRegistry::new());

/// Resolve and retain the live registered `Arc<DmDevice>` for `name` BEFORE
/// private table preparation so [`registry_commit_prepared_table`] can verify
/// that `name` was neither removed nor recreated as a different device instance.
pub fn registry_lookup_device(name: &str) -> Result<Arc<DmDevice>, BlockError> {
    let reg = GLOBAL_DM_REGISTRY.lock();
    let slot = reg
        .slots
        .iter()
        .find(|s| !s.creating && s.name == name && !s.device.is_removing())
        .ok_or(BlockError::NotFound)?;
    Ok(Arc::clone(&slot.device))
}

/// Commit a privately prepared [`DmPreparedTable`] into `expected_dest`'s
/// `inactive` slot under `DM_GRAPH_LOCK` -> `GLOBAL_DM_REGISTRY` -> `DmDevice::state`,
/// revalidating exact destination identity (`name` + `Arc::ptr_eq`), every
/// backing DM's registration/geometry/read-only/removal state, dependency
/// acyclicity, and stack depth in one atomic transaction.
///
/// Returns displaced tables (on `Ok`) or the rejected `DmPreparedTable` (on
/// `Err`) so callers drop ALL tables strictly outside every VFS and DM lock.
pub fn registry_commit_prepared_table(
    name: &str,
    expected_dest: &Arc<DmDevice>,
    prepared: DmPreparedTable,
) -> Result<(DmSlotInfo, DmRetiredTables), (BlockError, DmPreparedTable)> {
    let _graph = DM_GRAPH_LOCK.lock();
    let reg = GLOBAL_DM_REGISTRY.lock();
    let Some(slot) = reg
        .slots
        .iter()
        .find(|s| !s.creating && s.name == name && Arc::ptr_eq(&s.device, expected_dest))
    else {
        return Err((BlockError::NotFound, prepared));
    };
    // Pre-allocate response strings before commit so building `DmSlotInfo`
    // after table publication is infallible.
    let mut info_name = String::new();
    if info_name.try_reserve_exact(slot.name.len()).is_err() {
        return Err((BlockError::NoMem, prepared));
    }
    info_name.push_str(&slot.name);
    let mut info_dev_name = String::new();
    if info_dev_name
        .try_reserve_exact(slot.dev_name.len())
        .is_err()
    {
        return Err((BlockError::NoMem, prepared));
    }
    info_dev_name.push_str(&slot.dev_name);
    let minor = slot.minor;

    let device = Arc::clone(&slot.device);
    match device.commit_prepared_inactive_locked(prepared, Some(&reg)) {
        Ok((_, retired)) => {
            let (active_targets, inactive_targets, open_count, suspended, read_only) =
                device.snapshot_counts();
            Ok((
                DmSlotInfo {
                    name: info_name,
                    dev_name: info_dev_name,
                    minor,
                    active_targets,
                    inactive_targets,
                    open_count,
                    suspended,
                    read_only,
                },
                retired,
            ))
        }
        Err((err, rejected)) => Err((err, rejected)),
    }
}

/// Prepare and atomically stage an inactive table on `name` while preserving
/// destination device identity across private preparation and dropping all
/// retired/rejected tables strictly outside DM locks.
pub fn registry_load_table(
    name: &str,
    sector_size: u32,
    read_only: bool,
    entries: Vec<DmTableEntry>,
) -> Result<DmSlotInfo, BlockError> {
    let dest = registry_lookup_device(name)?;
    let prepared = DmPreparedTable::try_prepare(sector_size, read_only, entries)?;
    match registry_commit_prepared_table(name, &dest, prepared) {
        Ok((info, retired)) => {
            drop(retired);
            Ok(info)
        }
        Err((err, rejected)) => {
            drop(rejected);
            Err(err)
        }
    }
}

/// Preallocate response metadata (`name`, `dev_name`, `minor`) and pin the
/// live registered `Arc<DmDevice>` BEFORE mutating state so post-commit
/// response construction can never fail with `BlockError::NoMem`.
fn registry_pin_with_prealloc_meta(
    name: &str,
) -> Result<(String, String, u32, Arc<DmDevice>), BlockError> {
    let reg = GLOBAL_DM_REGISTRY.lock();
    let slot = reg
        .slots
        .iter()
        .find(|s| !s.creating && s.name == name && !s.device.is_removing())
        .ok_or(BlockError::NotFound)?;
    let mut info_name = String::new();
    info_name
        .try_reserve_exact(slot.name.len())
        .map_err(|_| BlockError::NoMem)?;
    info_name.push_str(&slot.name);
    let mut info_dev_name = String::new();
    info_dev_name
        .try_reserve_exact(slot.dev_name.len())
        .map_err(|_| BlockError::NoMem)?;
    info_dev_name.push_str(&slot.dev_name);
    Ok((
        info_name,
        info_dev_name,
        slot.minor,
        Arc::clone(&slot.device),
    ))
}

/// Discard any staged `inactive` table on `name` (`DM_TABLE_CLEAR`), dropping
/// the detached table strictly outside all DM locks and returning
/// `(info, retired_any)` so callers notify deferred loop autoclear only when a
/// staged table was actually retired.
pub fn registry_clear_table_with_retired(name: &str) -> Result<(DmSlotInfo, bool), BlockError> {
    let (info_name, info_dev_name, minor, device) = registry_pin_with_prealloc_meta(name)?;
    let ((active_targets, inactive_targets, open_count, suspended, read_only), retired_any) =
        device.clear_inactive_table_with_counts()?;
    Ok((
        DmSlotInfo {
            name: info_name,
            dev_name: info_dev_name,
            minor,
            active_targets,
            inactive_targets,
            open_count,
            suspended,
            read_only,
        },
        retired_any,
    ))
}

/// Discard any staged `inactive` table on `name` (`DM_TABLE_CLEAR`), dropping
/// the detached table strictly outside all DM locks and constructing the
/// response infallibly from preallocated metadata + committed counts.
pub fn registry_clear_table(name: &str) -> Result<DmSlotInfo, BlockError> {
    registry_clear_table_with_retired(name).map(|(info, _)| info)
}

/// Suspend or resume/atomically-reload `name` while releasing `DM_GRAPH_LOCK`
/// and `GLOBAL_DM_REGISTRY` before draining in-flight I/O, returning
/// `(info, retired_any)` where `retired_any` is `true` iff an old active table
/// generation was actually retired.
pub fn registry_set_suspended_with_retired(
    name: &str,
    suspended: bool,
) -> Result<(DmSlotInfo, bool), BlockError> {
    let (info_name, info_dev_name, minor, device) = registry_pin_with_prealloc_meta(name)?;
    let ((active_targets, inactive_targets, open_count, is_suspended, read_only), retired_any) =
        device.set_suspended_with_counts(suspended)?;
    Ok((
        DmSlotInfo {
            name: info_name,
            dev_name: info_dev_name,
            minor,
            active_targets,
            inactive_targets,
            open_count,
            suspended: is_suspended,
            read_only,
        },
        retired_any,
    ))
}

/// Suspend or resume/atomically-reload `name` while releasing `DM_GRAPH_LOCK`
/// and `GLOBAL_DM_REGISTRY` before draining in-flight I/O. Response metadata is
/// preallocated before state mutation so a committed suspend/reload can never
/// subsequently fail with `BlockError::NoMem`.
pub fn registry_set_suspended(name: &str, suspended: bool) -> Result<DmSlotInfo, BlockError> {
    registry_set_suspended_with_retired(name, suspended).map(|(info, _)| info)
}

/// Atomically snapshot header metadata and target `Arc<DmTable>` under a single
/// `GLOBAL_DM_REGISTRY` -> `DmDevice::state` acquisition (rejecting concurrent
/// removal), then format spec strings strictly outside all locks.
pub fn registry_table_status(
    name: &str,
    query_inactive: bool,
    want_table: bool,
) -> Result<(DmSlotInfo, Vec<DmTargetSpecInfo>), BlockError> {
    // Return `table_opt` alongside the fallible `info_res` so any cloned
    // `Arc<DmTable>` is dropped strictly AFTER `GLOBAL_DM_REGISTRY` releases,
    // even if `try_info_from_counts` fails with `NoMem`.
    let (info_res, table_opt) = {
        let reg = GLOBAL_DM_REGISTRY.lock();
        let slot = reg
            .slots
            .iter()
            .find(|s| !s.creating && s.name == name)
            .ok_or(BlockError::NotFound)?;
        let (counts, table_opt) = slot.device.snapshot_status_table(query_inactive)?;
        (slot.try_info_from_counts(counts), table_opt)
    };
    let info = info_res?;
    let specs = match table_opt {
        Some(t) => t.try_specs_512(want_table)?,
        None => Vec::new(),
    };
    Ok((info, specs))
}

/// Phase 1 of two-phase DM removal: verify eligibility under `DM_GRAPH_LOCK` ->
/// `GLOBAL_DM_REGISTRY` -> `state` and publish `DmPhase::Removing` while keeping
/// the slot visible to `is_device_referenced` and same-name `create`.
pub fn registry_reserve_removal(name: &str) -> Result<DmRemovalReservation, BlockError> {
    let _graph = DM_GRAPH_LOCK.lock();
    let reg = GLOBAL_DM_REGISTRY.lock();
    let pos = reg
        .slots
        .iter()
        .position(|s| !s.creating && s.name == name)
        .ok_or(BlockError::NotFound)?;
    let slot = &reg.slots[pos];
    if reg.has_dependent(&slot.dev_name) {
        return Err(BlockError::Busy);
    }
    let mut owned_name = String::new();
    owned_name
        .try_reserve_exact(slot.name.len())
        .map_err(|_| BlockError::NoMem)?;
    owned_name.push_str(&slot.name);
    let mut owned_dev = String::new();
    owned_dev
        .try_reserve_exact(slot.dev_name.len())
        .map_err(|_| BlockError::NoMem)?;
    owned_dev.push_str(&slot.dev_name);
    let (prev_phase, drain_table) = slot.device.try_reserve_removal_locked()?;
    Ok(DmRemovalReservation {
        name: owned_name,
        dev_name: owned_dev,
        device: Arc::clone(&slot.device),
        drain_table,
        prev_phase,
        completed: false,
    })
}

/// Reserve the next eligible leaf device for iterative two-phase `DM_REMOVE_ALL`.
/// Returns `Err(BlockError::NoMem)` on allocation failure instead of silently
/// terminating the loop with eligible devices remaining.
pub fn registry_reserve_next_removable() -> Result<Option<DmRemovalReservation>, BlockError> {
    let _graph = DM_GRAPH_LOCK.lock();
    let reg = GLOBAL_DM_REGISTRY.lock();
    for slot in &reg.slots {
        if slot.creating || reg.has_dependent(&slot.dev_name) {
            continue;
        }
        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(slot.name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_name.push_str(&slot.name);
        let mut owned_dev = String::new();
        owned_dev
            .try_reserve_exact(slot.dev_name.len())
            .map_err(|_| BlockError::NoMem)?;
        owned_dev.push_str(&slot.dev_name);
        if let Ok((prev_phase, drain_table)) = slot.device.try_reserve_removal_locked() {
            return Ok(Some(DmRemovalReservation {
                name: owned_name,
                dev_name: owned_dev,
                device: Arc::clone(&slot.device),
                drain_table,
                prev_phase,
                completed: false,
            }));
        }
    }
    Ok(None)
}

/// Phase 3 of two-phase DM removal (after `reservation.drain()`): detach tables
/// and unlink the identity-matched slot under `DM_GRAPH_LOCK` ->
/// `GLOBAL_DM_REGISTRY`. Returns `(Some(dev_name), retired)` ONLY when the
/// matching slot was actually removed (preventing double/foreign unregistration).
pub fn registry_finalize_removal(
    mut drained: DrainedRemovalReservation,
) -> (Option<String>, DmRetiredTables) {
    drained.completed = true;
    let (removed, retired) = {
        let _graph = DM_GRAPH_LOCK.lock();
        let mut reg = GLOBAL_DM_REGISTRY.lock();
        let retired = drained.device.detach_tables_after_drain();
        let removed = if let Some(pos) = reg
            .slots
            .iter()
            .position(|s| s.name == drained.name && Arc::ptr_eq(&s.device, &drained.device))
        {
            let _removed = reg.slots.remove(pos);
            true
        } else {
            false
        };
        (removed, retired)
    };
    let dev_name = core::mem::take(&mut drained.dev_name);
    (removed.then_some(dev_name), retired)
}

/// Convenience wrapper executing all phases of two-phase removal outside global locks.
pub fn registry_remove(name: &str) -> Result<String, BlockError> {
    let reservation = registry_reserve_removal(name)?;
    let drained = reservation.drain();
    let (dev_name, retired) = registry_finalize_removal(drained);
    drop(retired);
    dev_name.ok_or(BlockError::NotFound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use core::sync::atomic::AtomicBool;
    use spin::Mutex;

    struct MemBlockDev {
        name: String,
        sector_size: u32,
        sectors: u64,
        data: Mutex<Vec<u8>>,
        fail_flush: AtomicBool,
    }

    impl MemBlockDev {
        fn new(name: &str, sectors: u64) -> Arc<Self> {
            Self::new_with_sector_size(name, DEFAULT_SECTOR_SIZE, sectors)
        }

        fn new_with_sector_size(name: &str, sector_size: u32, sectors: u64) -> Arc<Self> {
            Arc::new(Self {
                name: String::from(name),
                sector_size,
                sectors,
                data: Mutex::new(alloc::vec![0u8; (sectors as usize) * (sector_size as usize)]),
                fail_flush: AtomicBool::new(false),
            })
        }
    }

    impl BlockDevice for MemBlockDev {
        fn name(&self) -> &str {
            &self.name
        }
        fn sector_size(&self) -> u32 {
            self.sector_size
        }
        fn capacity_sectors(&self) -> u64 {
            self.sectors
        }
        fn durability(&self) -> DurabilityGuarantee {
            DurabilityGuarantee::FlushBarrier
        }
        fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
            bio.complete(Ok(0));
            Ok(())
        }
        fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
            let off = (sector as usize) * (self.sector_size as usize);
            let g = self.data.lock();
            if off + buf.len() > g.len() {
                return Err(BlockError::Invalid);
            }
            buf.copy_from_slice(&g[off..off + buf.len()]);
            Ok(buf.len())
        }
        fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
            let off = (sector as usize) * (self.sector_size as usize);
            let mut g = self.data.lock();
            if off + buf.len() > g.len() {
                return Err(BlockError::Invalid);
            }
            g[off..off + buf.len()].copy_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&self) -> Result<(), BlockError> {
            if self.fail_flush.load(Ordering::Acquire) {
                Err(BlockError::Io)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn dm_linear_spans_multiple_backing_devices_and_splits_boundary_io() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let dev_a = MemBlockDev::new("vda", 8);
        let dev_b = MemBlockDev::new("vdb", 8);

        let table = alloc::vec![
            DmTableEntry {
                logical_start: 0,
                sector_count: 4,
                kind: DmTargetKind::Linear {
                    target: dev_a.clone(),
                    start_sector: 2,
                },
            },
            DmTableEntry {
                logical_start: 4,
                sector_count: 4,
                kind: DmTargetKind::Linear {
                    target: dev_b.clone(),
                    start_sector: 1,
                },
            },
        ];
        let dm = DmDevice::try_new("dm-0", 512, false, table).expect("create dm-linear");
        assert_eq!(dm.capacity_sectors(), 8);
        assert_eq!(dm.dev_major(), DM_DEV_MAJOR);
        let geom = dm.geometry().expect("geometry");
        assert_eq!(geom.sector_size(), 512);
        assert_eq!(geom.capacity_sectors(), 8);

        // Linear-only table must allocate zero AES schedule storage.
        assert_eq!(
            dm.state
                .lock()
                .active
                .as_ref()
                .unwrap()
                .crypt_schedules
                .capacity(),
            0
        );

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
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let backing = MemBlockDev::new("vdc", 8);
        let key = [0x42u8; 32];
        let table = alloc::vec![
            DmTableEntry {
                logical_start: 0,
                sector_count: 4,
                kind: DmTargetKind::Crypt {
                    target: backing.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 100,
                },
            },
            DmTableEntry {
                logical_start: 4,
                sector_count: 2,
                kind: DmTargetKind::Zero,
            },
            DmTableEntry {
                logical_start: 6,
                sector_count: 2,
                kind: DmTargetKind::Error,
            },
        ];
        let dm = DmDevice::try_new("dm-crypt0", 512, false, table).expect("create dm-crypt");
        assert_eq!(
            dm.state
                .lock()
                .active
                .as_ref()
                .unwrap()
                .crypt_schedules
                .len(),
            1
        );

        let plain = [0x7Eu8; 512];
        dm.write_sync(1, &plain).expect("crypt write");
        let mut raw_cipher = [0u8; 512];
        backing.read_sync(1, &mut raw_cipher).expect("raw read");
        assert_ne!(raw_cipher, plain);
        let mut dec = [0u8; 512];
        dm.read_sync(1, &mut dec).expect("crypt read");
        assert_eq!(dec, plain);

        let mut z = [0xffu8; 512];
        dm.read_sync(4, &mut z).expect("zero read");
        assert!(z.iter().all(|&b| b == 0));

        assert_eq!(dm.read_sync(6, &mut z), Err(BlockError::Io));
        assert_eq!(dm.write_sync(6, &plain), Err(BlockError::Io));

        let reload_tbl = alloc::vec![DmTableEntry {
            logical_start: 0,
            sector_count: 8,
            kind: DmTargetKind::Zero,
        }];
        dm.stage_inactive_table(512, false, reload_tbl)
            .expect("stage inactive table");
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
        dm.read_sync(1, &mut still_active)
            .expect("new table after resume");
        assert!(still_active.iter().all(|&b| b == 0));
    }

    #[test]
    fn dm_crypt_aes_xts_blocks_many_time_pad_and_tweaks_by_sector() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let key = [0x42u8; 32];
        let p1 = [0x11u8; 512];
        let mut p2 = [0x11u8; 512];
        p2[0] ^= 0x01;

        let mut c1 = p1;
        let mut c2 = p2;
        crypt_encrypt_sector(&key, 7, &mut c1);
        crypt_encrypt_sector(&key, 7, &mut c2);

        let diff_bytes = (0..16)
            .filter(|&i| (c1[i] ^ c2[i]) != (p1[i] ^ p2[i]))
            .count();
        assert!(
            diff_bytes >= 8,
            "expected AES block avalanche, got {diff_bytes}"
        );

        let mut c_other_sector = p1;
        crypt_encrypt_sector(&key, 8, &mut c_other_sector);
        assert_ne!(c1, c_other_sector);

        crypt_decrypt_sector(&key, 7, &mut c1);
        crypt_decrypt_sector(&key, 7, &mut c2);
        crypt_decrypt_sector(&key, 8, &mut c_other_sector);
        assert_eq!(c1, p1);
        assert_eq!(c2, p2);
        assert_eq!(c_other_sector, p1);

        // Fallible helpers reject empty and non-16-byte-aligned buffers.
        let mut empty = [];
        let mut odd = [0u8; 17];
        assert_eq!(
            try_crypt_encrypt_sector(&key, 0, &mut empty),
            Err(BlockError::Invalid)
        );
        assert_eq!(
            try_crypt_encrypt_sector(&key, 0, &mut odd),
            Err(BlockError::Invalid)
        );
        assert_eq!(
            try_crypt_decrypt_sector(&key, 0, &mut odd),
            Err(BlockError::Invalid)
        );
    }

    #[test]
    fn block4_suspend_drains_without_starvation_or_blocking_other_dm_status_or_remove() {
        extern crate std;
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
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
        let _ = registry_remove(name_a);
        let _ = registry_remove(name_b);
        let dm_a = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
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

        struct StopGuard {
            gated: Arc<GatedBlockDev>,
            stop_readers: Arc<AtomicBool>,
        }
        impl Drop for StopGuard {
            fn drop(&mut self) {
                self.gated.release_read.store(true, Ordering::Release);
                self.stop_readers.store(true, Ordering::Release);
            }
        }
        let _cleanup = StopGuard {
            gated: Arc::clone(&gated),
            stop_readers: Arc::clone(&stop_readers),
        };

        // Spawn all workers outside `thread::scope` with bounded `recv_timeout`
        // watchdogs so any lock/drain regression fails crisply in <= 5s instead
        // of hanging scope unwind.
        let (r1_tx, r1_rx) = std::sync::mpsc::channel();
        let _r1 = thread::spawn(move || {
            let mut buf = [0u8; 512];
            while !stop1.load(Ordering::Acquire) {
                let _ = dm_a_r1.read_sync(0, &mut buf);
            }
            let _ = r1_tx.send(());
        });
        let (r2_tx, r2_rx) = std::sync::mpsc::channel();
        let _r2 = thread::spawn(move || {
            let mut buf = [0u8; 512];
            while !stop2.load(Ordering::Acquire) {
                let _ = dm_a_r2.read_sync(0, &mut buf);
            }
            let _ = r2_tx.send(());
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !gated.entered_read.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for reader to enter backing"
            );
            core::hint::spin_loop();
        }

        let bar = Arc::clone(&suspend_started);
        let (susp_tx, susp_rx) = std::sync::mpsc::channel();
        let _susp = thread::spawn(move || {
            bar.wait();
            let res = registry_set_suspended(name_a, true);
            let _ = susp_tx.send(res);
        });
        suspend_started.wait();

        while dm_a.phase_hint.load(Ordering::Acquire) != HINT_SUSPENDED {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for HINT_SUSPENDED"
            );
            core::hint::spin_loop();
        }

        // Concurrent removal on draining device returns Busy immediately
        // without stalling GLOBAL_DM_REGISTRY, and unrelated status succeeds.
        let (chk_tx, chk_rx) = std::sync::mpsc::channel();
        let _chk_handle = thread::spawn(move || {
            let rem_err = registry_reserve_removal(name_a).err();
            let info_b = GLOBAL_DM_REGISTRY.lock().status(name_b);
            let _ = chk_tx.send((rem_err, info_b));
        });
        let (rem_err, info_b) = chk_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for non-stalling status/remove during drain");
        assert_eq!(rem_err, Some(BlockError::Busy));
        let info_b = info_b.expect("status dm b while dm a draining");
        assert_eq!(info_b.name, name_b);
        assert!(!info_b.suspended);

        gated.release_read.store(true, Ordering::Release);
        let info_a = susp_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for suspend thread completion")
            .expect("suspend dm a");
        assert!(info_a.suspended);

        stop_readers.store(true, Ordering::Release);
        r1_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for reader 1 exit");
        r2_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for reader 2 exit");

        let mut buf = [0u8; 512];
        assert_eq!(dm_a.read_sync(0, &mut buf), Err(BlockError::Suspended));

        let _ = registry_remove(name_a);
        let _ = registry_remove(name_b);
    }

    #[test]
    fn block5_mounted_dm_rejects_suspend_and_allows_live_reload_without_io_errors() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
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
                    target: backing_old.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create mounted dm");

        dm.try_acquire_mount_holder().expect("acquire mount holder");
        assert_eq!(dm.set_suspended(true), Err(BlockError::Busy));

        // Reject shrinking capacity or writable->read-only reload while mounted.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 4,
                kind: DmTargetKind::Linear {
                    target: backing_new.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage smaller table");
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Busy));

        dm.stage_inactive_table(
            512,
            true,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing_new.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage ro table");
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Busy));

        // Reject unrelated backing replacement on existing [0..8) while mounted.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing_new.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage unrelated replacement table");
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Busy));

        // Online volume growth preserving [0..8) -> backing_old and appending
        // [8..16) -> backing_new: flush failure on old generation aborts reload
        // cleanly and preserves old table.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: backing_old.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: backing_new.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("stage prefix-preserving growth table");
        backing_old.fail_flush.store(true, Ordering::Release);
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Io));
        let mut buf = [0u8; 512];
        dm.read_sync(0, &mut buf)
            .expect("old table still active after flush failure");
        assert!(buf.iter().all(|&b| b == 0x11));
        assert_eq!(dm.capacity_sectors(), 8);

        // Succeed once flush succeeds: existing [0..8) stays intact, new [8..16) is live.
        backing_old.fail_flush.store(false, Ordering::Release);
        dm.reload_inactive_table().expect("live mounted growth");
        assert_eq!(dm.capacity_sectors(), 16);

        dm.read_sync(0, &mut buf)
            .expect("read preserved prefix after live reload");
        assert!(buf.iter().all(|&b| b == 0x11));
        dm.read_sync(8, &mut buf)
            .expect("read extended tail after live reload");
        assert!(buf.iter().all(|&b| b == 0x22));

        dm.release_mount_holder();

        // Once unmounted, full backing replacement succeeds.
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing_new.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage unmounted replacement");
        dm.reload_inactive_table()
            .expect("unmounted reload replaces backing");
        dm.read_sync(0, &mut buf)
            .expect("read after unmounted reload");
        assert!(buf.iter().all(|&b| b == 0x22));
    }

    #[test]
    fn dm_stacked_diamond_mount_protection_and_reload_transfer() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        // Diamond DAG: U -> (A, B) -> L -> disk, plus duplicate backing targets in U.
        let disk = MemBlockDev::new("diamond-disk", 16);
        let dm_l = DmDevice::try_new(
            "dm-diamond-l",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: DmTargetKind::Linear {
                    target: disk.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("dm-l");
        let dm_a = DmDevice::try_new(
            "dm-diamond-a",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("dm-a");
        let dm_b = DmDevice::try_new(
            "dm-diamond-b",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 8,
                },
            }],
        )
        .expect("dm-b");
        let dm_u = DmDevice::try_new(
            "dm-diamond-u",
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Linear {
                        target: dm_a.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 4,
                    sector_count: 4,
                    kind: DmTargetKind::Linear {
                        target: dm_a.clone(), // duplicate child!
                        start_sector: 4,
                    },
                },
                DmTableEntry {
                    logical_start: 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_b.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("dm-u");

        // Mounting U protects A, B, and L with exact direct-parent counts (L has 2: A and B).
        dm_u.try_acquire_mount_holder().expect("mount u");
        assert_eq!(dm_a.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_b.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_l.state.lock().mounted_parent_count, 2);

        // Lower devices cannot be suspended OR actively reloaded while U is mounted/active.
        assert_eq!(dm_a.set_suspended(true), Err(BlockError::Busy));
        assert_eq!(dm_b.set_suspended(true), Err(BlockError::Busy));
        assert_eq!(dm_l.set_suspended(true), Err(BlockError::Busy));

        // Dropping A on existing sectors [0..8) while mounted MUST fail closed
        // with Busy (preserving filesystem data continuity).
        dm_u.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Zero,
                },
                DmTableEntry {
                    logical_start: 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_b.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("stage u dropping a");
        assert_eq!(dm_u.reload_inactive_table(), Err(BlockError::Busy));
        assert_eq!(dm_a.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_b.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_l.state.lock().mounted_parent_count, 2);

        // Coalescing A's two 4-sector entries + extending mounted U onto a new
        // child DM C -> L transfers protection to C and increments L to 3!
        let dm_c = DmDevice::try_new(
            "dm-diamond-c",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("dm-c");
        dm_u.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_a.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_b.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 16,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_c.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("stage u extended onto c");
        dm_u.reload_inactive_table()
            .expect("reload u extended onto c");
        assert_eq!(dm_a.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_b.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_c.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_l.state.lock().mounted_parent_count, 3);
        assert_eq!(dm_c.set_suspended(true), Err(BlockError::Busy));

        // Extending mounted U onto a suspended child D must fail closed and keep counts balanced.
        let dm_d = DmDevice::try_new(
            "dm-diamond-d",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("dm-d");
        dm_d.set_suspended(true).expect("suspend d");
        dm_u.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_a.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_b.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 16,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_c.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 24,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_d.clone(),
                        start_sector: 0,
                    },
                },
            ],
        )
        .expect("stage u onto suspended d");
        assert_eq!(dm_u.reload_inactive_table(), Err(BlockError::Busy));
        assert_eq!(dm_a.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_b.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_c.state.lock().mounted_parent_count, 1);
        assert_eq!(dm_d.state.lock().mounted_parent_count, 0);
        assert_eq!(dm_l.state.lock().mounted_parent_count, 3);

        // Unmounting U releases protection down through A, B, C, and L.
        dm_u.release_mount_holder();
        assert_eq!(dm_a.state.lock().mounted_parent_count, 0);
        assert_eq!(dm_b.state.lock().mounted_parent_count, 0);
        assert_eq!(dm_c.state.lock().mounted_parent_count, 0);
        assert_eq!(dm_l.state.lock().mounted_parent_count, 0);
        assert!(dm_l.set_suspended(true).is_ok());
    }

    #[test]
    fn dm_removal_keeps_backing_referenced_during_drain_and_blocks_retired_upper_load() {
        extern crate std;
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        use std::sync::Barrier;
        use std::thread;

        struct GatedDev {
            name: String,
            entered: AtomicBool,
            release: AtomicBool,
        }
        impl BlockDevice for GatedDev {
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
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    core::hint::spin_loop();
                }
                buf.fill(0x5A);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }

        let backing = Arc::new(GatedDev {
            name: String::from("rem-disk0"),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        let name_l = "dm-rem-lower";
        let name_u = "dm-rem-upper";
        let _ = registry_remove(name_u);
        let _ = registry_remove(name_l);
        let (dev_l, _dev_u) = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
            let (_, dl) = reg.create(name_l).expect("create l");
            let (_, du) = reg.create(name_u).expect("create u");
            (dl, du)
        };
        registry_load_table(
            name_l,
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("load l");
        registry_set_suspended(name_l, false).expect("activate l");

        let bar = Arc::new(Barrier::new(2));
        let dev_l_io = Arc::clone(&dev_l);
        let bar_io = Arc::clone(&bar);

        struct ReleaseGateGuard(Arc<GatedDev>);
        impl Drop for ReleaseGateGuard {
            fn drop(&mut self) {
                self.0.release.store(true, Ordering::Release);
            }
        }
        let _release_guard = ReleaseGateGuard(Arc::clone(&backing));

        // Spawn I/O and drain workers outside `thread::scope` with bounded
        // `recv_timeout` watchdogs so any drain deadlock fails immediately
        // instead of hanging scope unwind.
        let (io_tx, io_rx) = std::sync::mpsc::channel();
        let _io_thread = thread::spawn(move || {
            bar_io.wait();
            let mut buf = [0u8; 512];
            let res = dev_l_io.read_sync(0, &mut buf);
            let _ = io_tx.send(res);
        });
        bar.wait();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !backing.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for gated backing read"
            );
            core::hint::spin_loop();
        }

        // Run gated reservation + registry checks inside a timeout-bounded
        // worker so a regression that waits for in-flight I/O while holding
        // registry locks fails crisply in <= 5s instead of hanging before the
        // gate is released.
        let dev_l_chk = Arc::clone(&dev_l);
        let (res_tx, res_rx) = std::sync::mpsc::channel();
        let _res_thread = thread::spawn(move || {
            let res = registry_reserve_removal(name_l).expect("reserve removal");
            // Backing disk MUST remain visible to `is_device_referenced` while draining!
            assert!(GLOBAL_DM_REGISTRY.lock().is_device_referenced("rem-disk0"));
            // Status queries against a removing device must reject immediately with NotFound.
            assert_eq!(
                registry_table_status(name_l, false, true),
                Err(BlockError::NotFound)
            );
            // Attempting to stack upper U onto removing L must fail with NotFound!
            assert_eq!(
                registry_load_table(
                    name_u,
                    512,
                    false,
                    alloc::vec![DmTableEntry {
                        logical_start: 0,
                        sector_count: 8,
                        kind: DmTargetKind::Linear {
                            target: dev_l_chk.clone(),
                            start_sector: 0,
                        },
                    }],
                ),
                Err(BlockError::NotFound)
            );
            // Attempting to mount removing L must fail closed.
            assert_eq!(dev_l_chk.try_acquire_mount_holder(), Err(BlockError::Busy));
            let _ = res_tx.send(res);
        });
        let res = res_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for non-stalling removal reservation and registry checks");

        backing.release.store(true, Ordering::Release);
        let (drain_tx, drain_rx) = std::sync::mpsc::channel();
        let _drain_thread = thread::spawn(move || {
            let drained = res.drain();
            let _ = drain_tx.send(drained);
        });
        let drained = drain_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for removal drain");
        let io_len = io_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("timed out waiting for in-flight read exit")
            .expect("in-flight read");
        assert_eq!(io_len, 512);
        let (_dev_name, retired) = registry_finalize_removal(drained);
        drop(retired);

        assert!(!GLOBAL_DM_REGISTRY.lock().is_device_referenced("rem-disk0"));
        let _ = registry_remove(name_u);
    }

    #[test]
    fn dm_crypt_bounded_scratch_handles_large_sectors_bio_and_short_backing_io() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        // 1) 64 KiB logical sectors must make positive chunk progress without zero-div/hang.
        let backing_64k = MemBlockDev::new_with_sector_size("disk64k", 65_536, 2);
        let key = [0x33u8; 32];
        let dm64k = DmDevice::try_new(
            "dm-64k",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Crypt {
                    target: backing_64k,
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 7,
                },
            }],
        )
        .expect("create 64k dm-crypt");
        let payload = alloc::vec![0xCDu8; 65_536];
        assert_eq!(dm64k.write_sync(1, &payload), Ok(65_536));
        let mut back = alloc::vec![0u8; 65_536];
        assert_eq!(dm64k.read_sync(1, &mut back), Ok(65_536));
        assert_eq!(back, payload);

        // 2) Multi-vector 72 KiB BIO (3 x 24 KiB) succeeds within 128 KiB BlockingIo
        //    owner budget using a single bounded <= 16 KiB reusable scratch buffer.
        let backing_bio = MemBlockDev::new("disk-bio72k", 256);
        let dm_bio = DmDevice::try_new(
            "dm-bio72k",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 256,
                kind: DmTargetKind::Crypt {
                    target: backing_bio,
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 0,
                },
            }],
        )
        .expect("create bio dm-crypt");
        let mut bio = Bio::new(BioOp::Write, 0).expect("alloc 72k crypt bio");
        for tag in [0x11u8, 0x22, 0x33] {
            bio.push_vec(crate::BioVec::from_slice(&alloc::vec![tag; 24 * 1024]).unwrap())
                .unwrap();
        }
        dm_bio.submit_bio(bio).expect("submit 72k crypt bio");
        let mut verify = alloc::vec![0u8; 72 * 1024];
        assert_eq!(dm_bio.read_sync(0, &mut verify), Ok(72 * 1024));
        assert!(verify[..24 * 1024].iter().all(|&b| b == 0x11));
        assert!(verify[24 * 1024..48 * 1024].iter().all(|&b| b == 0x22));
        assert!(verify[48 * 1024..].iter().all(|&b| b == 0x33));

        // 3) Single-generation `write_batch_sync` roundtrips cleanly.
        let b1 = [0xA1u8; 512];
        let b2 = [0xB2u8; 512];
        dm_bio
            .write_batch_sync(&[(200, &b1), (201, &b2)])
            .expect("write_batch_sync");
        let mut rb = [0u8; 1024];
        assert_eq!(dm_bio.read_sync(200, &mut rb), Ok(1024));
        assert_eq!(&rb[..512], &b1);
        assert_eq!(&rb[512..], &b2);

        // 4) Short backing reads/writes fail closed with BlockError::Io.
        struct ShortDev;
        impl BlockDevice for ShortDev {
            fn name(&self) -> &str {
                "short0"
            }
            fn capacity_sectors(&self) -> u64 {
                8
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                Ok(buf.len() / 2)
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len() / 2)
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }
        let dm_short = DmDevice::try_new(
            "dm-short",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Crypt {
                    target: Arc::new(ShortDev),
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 0,
                },
            }],
        )
        .expect("create short dm");
        let mut sbuf = [0u8; 512];
        assert_eq!(dm_short.read_sync(0, &mut sbuf), Err(BlockError::Io));
        assert_eq!(dm_short.write_sync(0, &sbuf), Err(BlockError::Io));
    }

    #[test]
    fn dm_owner_budget_64k_crypt_bio_aligned_and_rmw_writes() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        struct OwnerResetGuard;
        impl Drop for OwnerResetGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        let owner = mm::heap_admission::HeapOwner::try_new().expect("create isolated heap owner");
        mm::heap_admission::set_current_owner(Some(owner));
        let _reset = OwnerResetGuard;

        let backing_64k = MemBlockDev::new_with_sector_size("disk64k-owner", 65_536, 4);
        let key = [0x55u8; 32];
        let dm64k = DmDevice::try_new(
            "dm-64k-owner",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 4,
                kind: DmTargetKind::Crypt {
                    target: backing_64k,
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 3,
                },
            }],
        )
        .expect("create 64k dm-crypt");

        // 1) 64 KiB owned BIO write succeeds strictly within 128 KiB BlockingIo owner budget
        //    because BIO payload is encrypted in place with zero extra scratch allocation.
        let mut bio = Bio::new(BioOp::Write, 0).expect("alloc 64k bio");
        bio.push_vec(crate::BioVec::from_slice(&alloc::vec![0x3Au8; 65_536]).unwrap())
            .unwrap();
        dm64k
            .submit_bio(bio)
            .expect("submit 64k crypt bio under owner budget");
        let mut rb = alloc::vec![0u8; 65_536];
        assert_eq!(dm64k.read_sync(0, &mut rb), Ok(65_536));
        assert!(rb.iter().all(|&b| b == 0x3A));

        // 2) Aligned 64 KiB `write_bytes_at` skips RMW buffer and stays <= 65,552 B.
        let aligned_data = alloc::vec![0x7Cu8; 65_536];
        assert_eq!(
            dm64k.write_bytes_at(65_536, &aligned_data),
            Some(Ok(65_536))
        );
        assert_eq!(dm64k.read_bytes_at(65_536, &mut rb), Some(Ok(65_536)));
        assert!(rb.iter().all(|&b| b == 0x7C));

        // 3) 1-byte unaligned RMW `write_bytes_at` reuses single 64 KiB buffer in-place.
        assert_eq!(dm64k.write_bytes_at(65_536 + 17, &[0xE9]), Some(Ok(1)));
        assert_eq!(dm64k.read_bytes_at(65_536, &mut rb), Some(Ok(65_536)));
        assert_eq!(rb[17], 0xE9);
        assert_eq!(rb[16], 0x7C);
        assert_eq!(rb[18], 0x7C);

        // 4) 128 KiB multi-chunk `write_sync` succeeds under 128 KiB owner budget.
        let big = alloc::vec![0x91u8; 128 * 1024];
        assert_eq!(dm64k.write_sync(2, &big), Ok(128 * 1024));
        let mut big_rb = alloc::vec![0u8; 128 * 1024];
        assert_eq!(dm64k.read_sync(2, &mut big_rb), Ok(128 * 1024));
        assert_eq!(big_rb, big);
    }

    #[test]
    fn dm_suspended_lower_with_staged_table_clear_and_recovery() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let disk_a = MemBlockDev::new("rec-disk-a", 8);
        let disk_b = MemBlockDev::new("rec-disk-b", 8);
        let dm_l = DmDevice::try_new(
            "dm-rec-lower",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk_a,
                    start_sector: 0,
                },
            }],
        )
        .expect("create lower");
        let _dm_u = DmDevice::try_new(
            "dm-rec-upper",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create upper");

        // Stage a replacement on L while active upper U exists.
        dm_l.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk_b.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage replacement on L");

        // Suspending L while an unpromotable staged table is present is rejected
        // so L can never become trapped in Suspended.
        assert_eq!(dm_l.set_suspended(true), Err(BlockError::Busy));

        // Clearing the staged inactive table allows clean suspend & resume.
        dm_l.clear_inactive_table().expect("clear staged table");
        assert!(dm_l.inactive_sector_size().is_none());
        dm_l.set_suspended(true).expect("suspend after clear");
        // Staging an unpromotable candidate while Suspended with active dependents fails closed.
        assert_eq!(
            dm_l.stage_inactive_table(
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: disk_b,
                        start_sector: 0,
                    },
                }],
            ),
            Err(BlockError::Busy)
        );
        dm_l.set_suspended(false).expect("resume L cleanly");
    }

    #[test]
    fn dm_stale_backing_readonly_rejected_at_commit_and_promotion() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let disk = MemBlockDev::new("ro-race-disk", 8);
        let dm_l = DmDevice::try_new(
            "dm-ro-lower",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create writable lower");
        let dm_u = DmDevice::try_new_empty("dm-ro-upper").expect("create upper");

        // 1) Prepare writable candidate over writable L, then reload L to read-only
        //    BEFORE committing U -> commit must fail closed with ReadOnly.
        let prepared = DmPreparedTable::try_prepare(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("prepare writable upper");
        dm_l.stage_inactive_table(
            512,
            true,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage ro lower");
        dm_l.reload_inactive_table().expect("reload lower to ro");
        {
            let _graph = DM_GRAPH_LOCK.lock();
            match dm_u.commit_prepared_inactive_locked(prepared, None) {
                Err((BlockError::ReadOnly, rejected)) => {
                    drop(_graph);
                    drop(rejected);
                }
                other => panic!("expected ReadOnly rejection, got {:?}", other.is_ok()),
            }
        }

        // 2) Reload L back to writable, stage writable U over L, then attempt to
        //    reload L to read-only while staged dependent U exists -> rejected with Busy!
        dm_l.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage rw lower");
        dm_l.reload_inactive_table().expect("reload lower to rw");
        dm_u.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage writable U over L");
        dm_l.stage_inactive_table(
            512,
            true,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk,
                    start_sector: 0,
                },
            }],
        )
        .expect("stage ro on L");
        assert_eq!(dm_l.reload_inactive_table(), Err(BlockError::Busy));
    }

    #[test]
    fn dm_direct_mount_and_backing_lease_mutual_exclusion() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let disk = MemBlockDev::new("excl-disk", 8);
        let dm_l = DmDevice::try_new(
            "dm-excl-lower",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: disk,
                    start_sector: 0,
                },
            }],
        )
        .expect("create lower");
        let dm_u = DmDevice::try_new_empty("dm-excl-upper").expect("create upper");

        // Order 1: stage upper over L first -> direct mount on L MUST fail with Busy.
        dm_u.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dm_l.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage U over L");
        assert_eq!(dm_l.try_acquire_mount_holder(), Err(BlockError::Busy));
        dm_u.clear_inactive_table().expect("clear staged U");

        // Order 2: mount L directly first -> stacking upper U over L MUST fail with Busy.
        dm_l.try_acquire_mount_holder().expect("direct mount L");
        assert_eq!(
            dm_u.stage_inactive_table(
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: dm_l.clone(),
                        start_sector: 0,
                    },
                }],
            ),
            Err(BlockError::Busy)
        );
        dm_l.release_mount_holder();
    }

    #[test]
    fn dm_reload_fails_closed_on_unsupported_durability_barrier() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        struct UnsupportedDurDev {
            name: &'static str,
            dur: DurabilityGuarantee,
            flush_res: Result<(), BlockError>,
        }
        impl BlockDevice for UnsupportedDurDev {
            fn name(&self) -> &str {
                self.name
            }
            fn capacity_sectors(&self) -> u64 {
                8
            }
            fn durability(&self) -> DurabilityGuarantee {
                self.dur
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0x41);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                self.flush_res
            }
        }

        // Case 1: Backing advertises `DurabilityGuarantee::Unsupported` (even if flush() returns Ok).
        let dev_unsup = Arc::new(UnsupportedDurDev {
            name: "unsup0",
            dur: DurabilityGuarantee::Unsupported,
            flush_res: Ok(()),
        });
        let replacement = MemBlockDev::new("repl0", 8);
        let dm1 = DmDevice::try_new(
            "dm-dur-unsup",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dev_unsup,
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm1");
        dm1.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: replacement.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage replacement");
        assert_eq!(dm1.reload_inactive_table(), Err(BlockError::NotSupported));
        // Old active table AND staged candidate must both remain intact.
        let mut buf = [0u8; 512];
        assert_eq!(dm1.read_sync(0, &mut buf), Ok(512));
        assert!(buf.iter().all(|&b| b == 0x41));
        assert_eq!(dm1.inactive_sector_size(), Some(512));

        // Case 2: Backing advertises `FlushBarrier` but `flush()` returns `NotSupported`.
        let dev_fl_ns = Arc::new(UnsupportedDurDev {
            name: "flns0",
            dur: DurabilityGuarantee::FlushBarrier,
            flush_res: Err(BlockError::NotSupported),
        });
        let dm2 = DmDevice::try_new(
            "dm-dur-flns",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dev_fl_ns,
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm2");
        dm2.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: replacement,
                    start_sector: 0,
                },
            }],
        )
        .expect("stage replacement 2");
        assert_eq!(dm2.reload_inactive_table(), Err(BlockError::NotSupported));
        assert_eq!(dm2.inactive_sector_size(), Some(512));
    }

    #[test]
    fn dm_dag_deduplicated_traversal_flush_and_destination_recreate_identity() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        struct CountingLeaf {
            flushes: AtomicUsize,
            dur_calls: AtomicUsize,
        }
        impl BlockDevice for CountingLeaf {
            fn name(&self) -> &str {
                "cnt-leaf0"
            }
            fn capacity_sectors(&self) -> u64 {
                64
            }
            fn durability(&self) -> DurabilityGuarantee {
                self.dur_calls.fetch_add(1, Ordering::AcqRel);
                DurabilityGuarantee::FlushBarrier
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                self.flushes.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }

        // Build a 4-level repeated-child DAG (8 repeated targets per level = 8^4 = 4096 paths)
        // sharing a single leaf. Visited-set traversal must visit/flush the leaf EXACTLY ONCE.
        let leaf = Arc::new(CountingLeaf {
            flushes: AtomicUsize::new(0),
            dur_calls: AtomicUsize::new(0),
        });
        let mut cur: Arc<dyn BlockDevice> = leaf.clone();
        for level in 0..4u32 {
            let mut entries = Vec::new();
            for i in 0..8u64 {
                entries.push(DmTableEntry {
                    logical_start: i * 8,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: cur.clone(),
                        start_sector: i * 8,
                    },
                });
            }
            let dm = DmDevice::try_new(&format!("dm-dag-lvl{}", level), 512, false, entries)
                .expect("create dag level");
            cur = dm;
        }
        let top = cur.as_dm_device().expect("top is dm");
        assert!(!top.depends_on("nonexistent-target", 0));
        assert_eq!(top.durability(), DurabilityGuarantee::FlushBarrier);
        assert_eq!(leaf.dur_calls.load(Ordering::Acquire), 1);

        top.flush().expect("deduplicated dag flush");
        assert_eq!(leaf.flushes.load(Ordering::Acquire), 1);

        // Destination identity check: prepare against old `vol`, remove+recreate `vol`,
        // commit with old `dest` Arc MUST fail with NotFound instead of staging onto new `vol`.
        let vol_name = "dm-recreate-race";
        let _ = registry_remove(vol_name);
        let old_dest = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
            reg.create(vol_name).expect("create old vol").1
        };
        let prepared = DmPreparedTable::try_prepare(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Zero,
            }],
        )
        .expect("prepare zero table");

        registry_remove(vol_name).expect("remove old vol");
        let _new_dest = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
            reg.create(vol_name).expect("recreate same-name vol").1
        };

        match registry_commit_prepared_table(vol_name, &old_dest, prepared) {
            Err((BlockError::NotFound, rejected)) => drop(rejected),
            Ok(_) => panic!("stale destination Arc must not commit onto recreated device"),
            Err((other, rejected)) => {
                drop(rejected);
                panic!("expected NotFound, got {:?}", other);
            }
        }
        let _ = registry_remove(vol_name);
    }

    #[test]
    fn dm_stacked_two_layer_64k_crypt_and_admitted_64k_input_within_owner_budget() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        struct OwnerResetGuard;
        impl Drop for OwnerResetGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        let owner = mm::heap_admission::HeapOwner::try_new().expect("create isolated heap owner");
        mm::heap_admission::set_current_owner(Some(owner));
        let _reset = OwnerResetGuard;

        // 2-layer stacked 64 KiB dm-crypt over MemBlockDev.
        let backing = MemBlockDev::new_with_sector_size("disk-stack64k", 65_536, 2);
        let dm_inner = DmDevice::try_new(
            "dm-stack64k-inner",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Crypt {
                    target: backing,
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts([0x11u8; 32]),
                    iv_offset: 1,
                },
            }],
        )
        .expect("create inner 64k crypt");
        let dm_outer = DmDevice::try_new(
            "dm-stack64k-outer",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Crypt {
                    target: dm_inner,
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts([0x22u8; 32]),
                    iv_offset: 2,
                },
            }],
        )
        .expect("create outer 64k crypt");

        // Retain a full 64 KiB admitted BlockingIo buffer (matching the 64 KiB
        // syscall I/O chunk size) throughout aligned AND unaligned 64 KiB writes
        // and reads across the 2-layer 64 KiB crypt stack without hitting the
        // 128 KiB per-owner BlockingIo cap.
        let mut live_syscall_buf =
            AdmittedVec::try_copy_from_slice(HeapClass::BlockingIo, &alloc::vec![0x6Bu8; 65_536])
                .expect("admit 64k syscall buffer");
        assert_eq!(
            dm_outer.write_bytes_at(0, live_syscall_buf.as_slice()),
            Some(Ok(65_536))
        );
        live_syscall_buf.as_mut_slice().fill(0x9Cu8);
        assert_eq!(
            dm_outer.write_bytes_at(17, live_syscall_buf.as_slice()),
            Some(Ok(65_536))
        );
        live_syscall_buf.as_mut_slice().fill(0);
        assert_eq!(
            dm_outer.read_bytes_at(17, live_syscall_buf.as_mut_slice()),
            Some(Ok(65_536))
        );
        assert!(live_syscall_buf.as_slice().iter().all(|&b| b == 0x9C));
        drop(live_syscall_buf);

        let mut verify = alloc::vec![0u8; 65_536];
        assert_eq!(dm_outer.read_sync(0, &mut verify), Ok(65_536));
        assert!(verify[..17].iter().all(|&b| b == 0x6B));
        assert!(verify[17..].iter().all(|&b| b == 0x9C));

        // 64 KiB owned BIO across 2-layer stacked 64 KiB crypt succeeds with ZERO
        // extra scratch allocations under the 128 KiB owner limit.
        let mut bio = Bio::new(BioOp::Write, 1).expect("alloc stacked 64k bio");
        bio.push_vec(crate::BioVec::from_slice(&alloc::vec![0x8Du8; 65_536]).unwrap())
            .unwrap();
        dm_outer
            .submit_bio(bio)
            .expect("submit 64k bio through 2-layer crypt stack");
        assert_eq!(dm_outer.read_sync(1, &mut verify), Ok(65_536));
        assert!(verify.iter().all(|&b| b == 0x8D));
    }

    #[test]
    fn dm_stack_depth_17_32_33_and_unrelated_dependency_query() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let leaf = MemBlockDev::new("depth-leaf0", 8);
        let mut cur: Arc<dyn BlockDevice> = leaf;
        let mut layer17: Option<Arc<DmDevice>> = None;
        let mut layer32: Option<Arc<DmDevice>> = None;

        // Build up to DM_MAX_STACK_DEPTH (32) stacked DM devices cleanly.
        for level in 1..=DM_MAX_STACK_DEPTH {
            let dm = DmDevice::try_new(
                &format!("dm-depth-{}", level),
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: cur.clone(),
                        start_sector: 0,
                    },
                }],
            )
            .expect("valid depth within DM_MAX_STACK_DEPTH");
            if level == 17 {
                layer17 = Some(Arc::clone(&dm));
            }
            if level == DM_MAX_STACK_DEPTH {
                layer32 = Some(Arc::clone(&dm));
            }
            cur = dm;
        }

        // Neither layer 17 nor layer 32 may report false dependency on an unrelated disk.
        let l17 = layer17.expect("layer 17");
        let l32 = layer32.expect("layer 32");
        assert!(l17.depends_on("depth-leaf0", 0));
        assert!(!l17.depends_on("unrelated-disk", 0));
        assert!(l32.depends_on("depth-leaf0", 0));
        assert!(!l32.depends_on("unrelated-disk", 0));

        // Layer 33 exceeds DM_MAX_STACK_DEPTH and must fail closed with Invalid.
        assert_eq!(
            DmDevice::try_new(
                "dm-depth-33",
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 8,
                    kind: DmTargetKind::Linear {
                        target: cur,
                        start_sector: 0,
                    },
                }],
            )
            .err(),
            Some(BlockError::Invalid)
        );
    }

    #[test]
    fn dm_split_write_normalizes_mid_write_suspension_to_io() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        struct SuspendAfterFirstWrite {
            writes: AtomicUsize,
            suspend_on_first: AtomicBool,
        }
        impl BlockDevice for SuspendAfterFirstWrite {
            fn name(&self) -> &str {
                "susp-mid0"
            }
            fn capacity_sectors(&self) -> u64 {
                128
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                let idx = self.writes.fetch_add(1, Ordering::AcqRel);
                if self.suspend_on_first.load(Ordering::Acquire) {
                    return Err(BlockError::Suspended);
                }
                if idx >= 1 {
                    return Err(BlockError::Suspended);
                }
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }

        let dev = Arc::new(SuspendAfterFirstWrite {
            writes: AtomicUsize::new(0),
            suspend_on_first: AtomicBool::new(true),
        });
        let dm = DmDevice::try_new(
            "dm-mid-susp",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 128,
                kind: DmTargetKind::Crypt {
                    target: dev.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts([0x99u8; 32]),
                    iv_offset: 0,
                },
            }],
        )
        .expect("create dm-mid-susp");

        let payload = alloc::vec![0x42u8; 32 * 1024];
        // Chunk 0 fails Suspended before any media modification -> preserves Suspended.
        assert_eq!(dm.write_sync(0, &payload), Err(BlockError::Suspended));

        // Chunk 0 writes 16 KiB, then chunk 1 hits Suspended -> MUST normalize to Io!
        dev.writes.store(0, Ordering::Release);
        dev.suspend_on_first.store(false, Ordering::Release);
        assert_eq!(dm.write_sync(0, &payload), Err(BlockError::Io));
        assert!(dev.writes.load(Ordering::Acquire) >= 2);
    }

    #[test]
    fn dm_linear_over_crypt_64k_partial_plus_full_rmw_and_stale_non_dm_geom() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        struct OwnerResetGuard;
        impl Drop for OwnerResetGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        let owner = mm::heap_admission::HeapOwner::try_new().expect("create isolated heap owner");
        mm::heap_admission::set_current_owner(Some(owner));
        let _reset = OwnerResetGuard;

        // 1) Mixed linear-over-crypt 64 KiB stack: partial first sector + full second
        //    sector (`offset = 1, len = 131_071`) reuses the single 64 KiB `work_buf`
        //    in-place without allocating a second 64 KiB buffer in the lower crypt DM.
        let backing = MemBlockDev::new_with_sector_size("disk-lin-crypt-64k", 65_536, 2);
        let dm_crypt = DmDevice::try_new(
            "dm-lower-crypt64k",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Crypt {
                    target: backing,
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts([0x7Au8; 32]),
                    iv_offset: 5,
                },
            }],
        )
        .expect("create lower 64k crypt");
        let dm_lin = DmDevice::try_new(
            "dm-upper-lin64k",
            65_536,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Linear {
                    target: dm_crypt,
                    start_sector: 0,
                },
            }],
        )
        .expect("create upper linear over 64k crypt");

        // Seed sector 0 through dm_lin so byte 0 has known plaintext `0x11`.
        assert_eq!(
            dm_lin.write_sync(0, &alloc::vec![0x11u8; 65_536]),
            Ok(65_536)
        );
        let payload = alloc::vec![0x5Cu8; 131_071];
        assert_eq!(dm_lin.write_bytes_at(1, &payload), Some(Ok(131_071)));
        let mut readback = alloc::vec![0u8; 131_072];
        assert_eq!(dm_lin.read_bytes_at(0, &mut readback), Some(Ok(131_072)));
        assert_eq!(readback[0], 0x11);
        assert!(readback[1..].iter().all(|&b| b == 0x5C));

        // 2) Stale non-DM backing shrink between `try_prepare` and commit fails closed.
        struct ResizableDev {
            sectors: core::sync::atomic::AtomicU64,
        }
        impl BlockDevice for ResizableDev {
            fn name(&self) -> &str {
                "shrink-backing0"
            }
            fn capacity_sectors(&self) -> u64 {
                self.sectors.load(Ordering::Acquire)
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Ok(0));
                Ok(())
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                Ok(buf.len())
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }
        let resizable = Arc::new(ResizableDev {
            sectors: core::sync::atomic::AtomicU64::new(16),
        });
        let prepared = DmPreparedTable::try_prepare(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: DmTargetKind::Linear {
                    target: resizable.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("prepare before shrink");
        // Shrink / unbind backing device to 0 sectors before commit.
        resizable.sectors.store(0, Ordering::Release);
        let target_dm = DmDevice::try_new_empty("dm-stale-non-dm").expect("empty dm");
        {
            let _graph = DM_GRAPH_LOCK.lock();
            match target_dm.commit_prepared_inactive_locked(prepared, None) {
                Err((BlockError::Invalid, rejected)) => {
                    drop(_graph);
                    drop(rejected);
                }
                other => panic!(
                    "expected Invalid on shrunk/unbound backing, got ok={}",
                    other.is_ok()
                ),
            }
        }

        // 3) `create_pending` keeps half-created slot invisible to lookup/status/remove
        //    until `publish_created`, and `rollback_created` requires exact identity.
        let pend_name = "dm-create-pending-test";
        let _ = registry_remove(pend_name);
        let (_info, pend_dev) = {
            let mut reg = GLOBAL_DM_REGISTRY.lock();
            reg.create_pending(pend_name).expect("create_pending")
        };
        assert_eq!(
            registry_lookup_device(pend_name).err(),
            Some(BlockError::NotFound)
        );
        assert_eq!(
            GLOBAL_DM_REGISTRY.lock().status(pend_name),
            Err(BlockError::NotFound)
        );
        assert_eq!(
            registry_reserve_removal(pend_name).err(),
            Some(BlockError::NotFound)
        );
        // Duplicate create still fails with Busy while pending.
        assert_eq!(
            GLOBAL_DM_REGISTRY.lock().create_pending(pend_name).err(),
            Some(BlockError::Busy)
        );
        // Publish makes it visible, then clean up.
        assert!(GLOBAL_DM_REGISTRY
            .lock()
            .publish_created(pend_name, &pend_dev));
        assert!(registry_lookup_device(pend_name).is_ok());
        assert!(registry_remove(pend_name).is_ok());
    }

    #[test]
    fn block7_bitsliced_sbox_and_ieee1619_aes128_xts_vectors() {
        // 1) Exhaustive 0..=255 oracle: bitsliced SubBytes & InvSubBytes match
        //    the FIPS 197 reference S-box / InvS-box tables on every input.
        for chunk_start in (0..256).step_by(64) {
            let mut input = [0u8; 64];
            for (i, byte) in input.iter_mut().enumerate() {
                *byte = (chunk_start + i) as u8;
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

        // 3) Custom 32-byte non-zero key & tweak (i = 0xff) regression vector:
        let key_v4: [u8; 32] = [
            0x27, 0x18, 0x28, 0x18, 0x28, 0x45, 0x90, 0x45, 0x23, 0x53, 0x60, 0x28, 0x74, 0x71,
            0x35, 0x26, 0x31, 0x41, 0x59, 0x26, 0x53, 0x58, 0x97, 0x93, 0x23, 0x84, 0x62, 0x64,
            0x33, 0x83, 0x27, 0x95,
        ];
        let mut buf_custom: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let orig_custom = buf_custom;
        let expected_custom: [u8; 32] = [
            0x55, 0x5f, 0x52, 0xdf, 0x35, 0x54, 0x78, 0x53, 0xce, 0x1f, 0x81, 0xfc, 0x44, 0x43,
            0xed, 0x13, 0x7d, 0xce, 0x0a, 0xf6, 0x78, 0x16, 0x81, 0x1d, 0xdd, 0xe3, 0x02, 0x13,
            0x09, 0xed, 0xaf, 0x66,
        ];
        crypt_encrypt_sector(&key_v4, 0xff, &mut buf_custom);
        assert_eq!(
            buf_custom, expected_custom,
            "custom 32B vector encrypt mismatch"
        );
        crypt_decrypt_sector(&key_v4, 0xff, &mut buf_custom);
        assert_eq!(
            buf_custom, orig_custom,
            "custom 32B vector decrypt mismatch"
        );

        // 4) Full published IEEE 1619-2007 Annex B Test Vector 4 (512 bytes, i = 0),
        //    verifying ALL 512 ciphertext and decrypted plaintext bytes bit-for-bit.
        let mut vec4_buf = [0u8; 512];
        for (i, b) in vec4_buf.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        let orig_vec4 = vec4_buf;
        #[rustfmt::skip]
        let expected_ieee_v4: [u8; 512] = [
            0x27, 0xa7, 0x47, 0x9b, 0xef, 0xa1, 0xd4, 0x76, 0x48, 0x9f, 0x30, 0x8c, 0xd4, 0xcf, 0xa6, 0xe2,
            0xa9, 0x6e, 0x4b, 0xbe, 0x32, 0x08, 0xff, 0x25, 0x28, 0x7d, 0xd3, 0x81, 0x96, 0x16, 0xe8, 0x9c,
            0xc7, 0x8c, 0xf7, 0xf5, 0xe5, 0x43, 0x44, 0x5f, 0x83, 0x33, 0xd8, 0xfa, 0x7f, 0x56, 0x00, 0x00,
            0x05, 0x27, 0x9f, 0xa5, 0xd8, 0xb5, 0xe4, 0xad, 0x40, 0xe7, 0x36, 0xdd, 0xb4, 0xd3, 0x54, 0x12,
            0x32, 0x80, 0x63, 0xfd, 0x2a, 0xab, 0x53, 0xe5, 0xea, 0x1e, 0x0a, 0x9f, 0x33, 0x25, 0x00, 0xa5,
            0xdf, 0x94, 0x87, 0xd0, 0x7a, 0x5c, 0x92, 0xcc, 0x51, 0x2c, 0x88, 0x66, 0xc7, 0xe8, 0x60, 0xce,
            0x93, 0xfd, 0xf1, 0x66, 0xa2, 0x49, 0x12, 0xb4, 0x22, 0x97, 0x61, 0x46, 0xae, 0x20, 0xce, 0x84,
            0x6b, 0xb7, 0xdc, 0x9b, 0xa9, 0x4a, 0x76, 0x7a, 0xae, 0xf2, 0x0c, 0x0d, 0x61, 0xad, 0x02, 0x65,
            0x5e, 0xa9, 0x2d, 0xc4, 0xc4, 0xe4, 0x1a, 0x89, 0x52, 0xc6, 0x51, 0xd3, 0x31, 0x74, 0xbe, 0x51,
            0xa1, 0x0c, 0x42, 0x11, 0x10, 0xe6, 0xd8, 0x15, 0x88, 0xed, 0xe8, 0x21, 0x03, 0xa2, 0x52, 0xd8,
            0xa7, 0x50, 0xe8, 0x76, 0x8d, 0xef, 0xff, 0xed, 0x91, 0x22, 0x81, 0x0a, 0xae, 0xb9, 0x9f, 0x91,
            0x72, 0xaf, 0x82, 0xb6, 0x04, 0xdc, 0x4b, 0x8e, 0x51, 0xbc, 0xb0, 0x82, 0x35, 0xa6, 0xf4, 0x34,
            0x13, 0x32, 0xe4, 0xca, 0x60, 0x48, 0x2a, 0x4b, 0xa1, 0xa0, 0x3b, 0x3e, 0x65, 0x00, 0x8f, 0xc5,
            0xda, 0x76, 0xb7, 0x0b, 0xf1, 0x69, 0x0d, 0xb4, 0xea, 0xe2, 0x9c, 0x5f, 0x1b, 0xad, 0xd0, 0x3c,
            0x5c, 0xcf, 0x2a, 0x55, 0xd7, 0x05, 0xdd, 0xcd, 0x86, 0xd4, 0x49, 0x51, 0x1c, 0xeb, 0x7e, 0xc3,
            0x0b, 0xf1, 0x2b, 0x1f, 0xa3, 0x5b, 0x91, 0x3f, 0x9f, 0x74, 0x7a, 0x8a, 0xfd, 0x1b, 0x13, 0x0e,
            0x94, 0xbf, 0xf9, 0x4e, 0xff, 0xd0, 0x1a, 0x91, 0x73, 0x5c, 0xa1, 0x72, 0x6a, 0xcd, 0x0b, 0x19,
            0x7c, 0x4e, 0x5b, 0x03, 0x39, 0x36, 0x97, 0xe1, 0x26, 0x82, 0x6f, 0xb6, 0xbb, 0xde, 0x8e, 0xcc,
            0x1e, 0x08, 0x29, 0x85, 0x16, 0xe2, 0xc9, 0xed, 0x03, 0xff, 0x3c, 0x1b, 0x78, 0x60, 0xf6, 0xde,
            0x76, 0xd4, 0xce, 0xcd, 0x94, 0xc8, 0x11, 0x98, 0x55, 0xef, 0x52, 0x97, 0xca, 0x67, 0xe9, 0xf3,
            0xe7, 0xff, 0x72, 0xb1, 0xe9, 0x97, 0x85, 0xca, 0x0a, 0x7e, 0x77, 0x20, 0xc5, 0xb3, 0x6d, 0xc6,
            0xd7, 0x2c, 0xac, 0x95, 0x74, 0xc8, 0xcb, 0xbc, 0x2f, 0x80, 0x1e, 0x23, 0xe5, 0x6f, 0xd3, 0x44,
            0xb0, 0x7f, 0x22, 0x15, 0x4b, 0xeb, 0xa0, 0xf0, 0x8c, 0xe8, 0x89, 0x1e, 0x64, 0x3e, 0xd9, 0x95,
            0xc9, 0x4d, 0x9a, 0x69, 0xc9, 0xf1, 0xb5, 0xf4, 0x99, 0x02, 0x7a, 0x78, 0x57, 0x2a, 0xee, 0xbd,
            0x74, 0xd2, 0x0c, 0xc3, 0x98, 0x81, 0xc2, 0x13, 0xee, 0x77, 0x0b, 0x10, 0x10, 0xe4, 0xbe, 0xa7,
            0x18, 0x84, 0x69, 0x77, 0xae, 0x11, 0x9f, 0x7a, 0x02, 0x3a, 0xb5, 0x8c, 0xca, 0x0a, 0xd7, 0x52,
            0xaf, 0xe6, 0x56, 0xbb, 0x3c, 0x17, 0x25, 0x6a, 0x9f, 0x6e, 0x9b, 0xf1, 0x9f, 0xdd, 0x5a, 0x38,
            0xfc, 0x82, 0xbb, 0xe8, 0x72, 0xc5, 0x53, 0x9e, 0xdb, 0x60, 0x9e, 0xf4, 0xf7, 0x9c, 0x20, 0x3e,
            0xbb, 0x14, 0x0f, 0x2e, 0x58, 0x3c, 0xb2, 0xad, 0x15, 0xb4, 0xaa, 0x5b, 0x65, 0x50, 0x16, 0xa8,
            0x44, 0x92, 0x77, 0xdb, 0xd4, 0x77, 0xef, 0x2c, 0x8d, 0x6c, 0x01, 0x7d, 0xb7, 0x38, 0xb1, 0x8d,
            0xeb, 0x4a, 0x42, 0x7d, 0x19, 0x23, 0xce, 0x3f, 0xf2, 0x62, 0x73, 0x57, 0x79, 0xa4, 0x18, 0xf2,
            0x0a, 0x28, 0x2d, 0xf9, 0x20, 0x14, 0x7b, 0xea, 0xbe, 0x42, 0x1e, 0xe5, 0x31, 0x9d, 0x05, 0x68,
        ];
        let sched = AesXtsSchedule::new_aes128(&key_v4);
        sched.encrypt_sector(0, &mut vec4_buf);
        assert_eq!(
            vec4_buf, expected_ieee_v4,
            "IEEE 1619 Vector 4 full 512B encrypt mismatch"
        );
        sched.decrypt_sector(0, &mut vec4_buf);
        assert_eq!(
            vec4_buf, orig_vec4,
            "IEEE 1619 Vector 4 full 512B decrypt mismatch"
        );
    }

    #[test]
    fn dm_drain_and_reload_admission_invoke_registered_yield_hook() {
        extern crate std;
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        static YIELD_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn probe_yield() {
            YIELD_CALLS.fetch_add(1, Ordering::AcqRel);
            std::thread::yield_now();
        }
        struct RestoreYield(usize);
        impl Drop for RestoreYield {
            fn drop(&mut self) {
                let _ = crate::swap_dm_wait_yield_for_test(self.0);
            }
        }
        let prev = crate::swap_dm_wait_yield_for_test(probe_yield as *const () as usize);
        let _restore = RestoreYield(prev);

        let backing = MemBlockDev::new("yield-disk0", 8);
        let dm = DmDevice::try_new(
            "dm-yield-test",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm");

        // 1) `drain_table_inflight` invokes the registered yield hook while inflight > 0.
        let before = YIELD_CALLS.load(Ordering::Acquire);
        let held = dm.begin_io().expect("pin active table");
        let dm_susp = Arc::clone(&dm);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let susp_thr = std::thread::spawn(move || {
            let res = dm_susp.set_suspended(true);
            let _ = done_tx.send(res);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while YIELD_CALLS.load(Ordering::Acquire) == before {
            assert!(
                std::time::Instant::now() < deadline,
                "drain_table_inflight did not invoke dm_wait_yield"
            );
            std::thread::yield_now();
        }
        drop(held);
        assert_eq!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("suspend timeout"),
            Ok(())
        );
        susp_thr.join().expect("join suspend thread");
        dm.set_suspended(false).expect("resume");

        // 2) `begin_io` MUST NEVER spin or yield: during `Reloading { live_open: true }`
        //    it admits I/O immediately without calling `dm_wait_yield()`, and during
        //    `Reloading { live_open: false }` it returns `Suspended` immediately.
        let before_live = YIELD_CALLS.load(Ordering::Acquire);
        {
            let mut st = dm.state.lock();
            dm.set_phase_locked(
                &mut st,
                DmPhase::Reloading {
                    generation: 99,
                    was_suspended: false,
                    live_open: true,
                },
            );
        }
        let mut buf = [0u8; 512];
        assert_eq!(dm.read_sync(0, &mut buf), Ok(512));
        assert_eq!(
            YIELD_CALLS.load(Ordering::Acquire),
            before_live,
            "begin_io must never yield during live_open reload"
        );
        {
            let mut st = dm.state.lock();
            dm.set_phase_locked(
                &mut st,
                DmPhase::Reloading {
                    generation: 99,
                    was_suspended: false,
                    live_open: false,
                },
            );
        }
        assert_eq!(dm.read_sync(0, &mut buf), Err(BlockError::Suspended));
        assert_eq!(
            YIELD_CALLS.load(Ordering::Acquire),
            before_live,
            "begin_io must never yield during non-live reload"
        );
        {
            let mut st = dm.state.lock();
            dm.set_phase_locked(&mut st, DmPhase::Open);
        }
    }

    #[test]
    fn dm_abandoned_removal_reservation_rolls_back_phase_and_keeps_slot_usable() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let backing = MemBlockDev::new("abandon-disk0", 8);
        let name = "dm-abandon-rollback";
        let _ = registry_remove(name);
        let (_, dm) = GLOBAL_DM_REGISTRY.lock().create(name).expect("create dm");
        registry_load_table(
            name,
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: backing.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage");
        registry_set_suspended(name, false).expect("activate");

        // Drop `DmRemovalReservation` before drain: phase must roll back to Open.
        let res1 = registry_reserve_removal(name).expect("reserve 1");
        assert!(dm.is_removing());
        drop(res1);
        assert!(!dm.is_removing());
        let mut buf = [0u8; 512];
        assert_eq!(dm.read_sync(0, &mut buf), Ok(512));

        // Suspend device, reserve removal, drain, then drop `DrainedRemovalReservation`:
        // phase must roll back to Suspended!
        registry_set_suspended(name, true).expect("suspend");
        let res2 = registry_reserve_removal(name).expect("reserve 2");
        let drained = res2.drain();
        assert!(dm.is_removing());
        drop(drained);
        assert!(!dm.is_removing());
        assert_eq!(dm.read_sync(0, &mut buf), Err(BlockError::Suspended));

        assert!(registry_remove(name).is_ok());
    }

    #[test]
    fn dm_crypt_table_charges_device_heap_and_refunds_on_drop() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let backing = MemBlockDev::new("charge-disk0", 16);
        let before = mm::heap_admission::class_snapshot(HeapClass::Device).committed_bytes;

        let entries: Vec<DmTableEntry> = (0..8u64)
            .map(|i| DmTableEntry {
                logical_start: i * 2,
                sector_count: 2,
                kind: DmTargetKind::Crypt {
                    target: backing.clone(),
                    start_sector: i * 2,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts([0xA5u8; 32]),
                    iv_offset: i * 2,
                },
            })
            .collect();
        let dm = DmDevice::try_new("dm-charge-crypt", 512, false, entries)
            .expect("create charged crypt dm");
        let during = mm::heap_admission::class_snapshot(HeapClass::Device).committed_bytes;
        let min_expected = 8 * core::mem::size_of::<AesXtsSchedule>();
        assert!(
            during.saturating_sub(before) >= min_expected,
            "retained crypt schedules must be charged to HeapClass::Device (delta={}, min={})",
            during.saturating_sub(before),
            min_expected
        );

        drop(dm);
        let after = mm::heap_admission::class_snapshot(HeapClass::Device).committed_bytes;
        assert_eq!(
            after, before,
            "dropping DmDevice must refund retained DmTable HeapClass::Device charge"
        );
    }

    #[test]
    fn dm_inactive_status_reports_inactive_ro_flag_and_busy_partial_write_normalizes_to_io() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        struct BusyOnSecondWriteDev {
            name: String,
            writes: AtomicUsize,
        }
        impl BlockDevice for BusyOnSecondWriteDev {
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
                buf.fill(0);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                if self.writes.fetch_add(1, Ordering::AcqRel) == 0 {
                    Ok(buf.len())
                } else {
                    Err(BlockError::Busy)
                }
            }
            fn flush(&self) -> Result<(), BlockError> {
                Ok(())
            }
        }

        let dev = Arc::new(BusyOnSecondWriteDev {
            name: String::from("busy-split-disk0"),
            writes: AtomicUsize::new(0),
        });
        let name = "dm-inactive-ro-and-busy";
        let _ = registry_remove(name);
        let (_, dm) = GLOBAL_DM_REGISTRY.lock().create(name).expect("create");
        registry_load_table(
            name,
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 1,
                    kind: DmTargetKind::Linear {
                        target: dev.clone(),
                        start_sector: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 1,
                    sector_count: 1,
                    kind: DmTargetKind::Linear {
                        target: dev.clone(),
                        start_sector: 1,
                    },
                },
            ],
        )
        .expect("stage rw");
        registry_set_suspended(name, false).expect("activate rw");

        // Stage a read-only inactive table while active table is writable.
        registry_load_table(
            name,
            512,
            true,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 2,
                kind: DmTargetKind::Linear {
                    target: dev.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage ro inactive");

        let active_status = GLOBAL_DM_REGISTRY
            .lock()
            .status_for(name, false)
            .expect("active status");
        let inactive_status = GLOBAL_DM_REGISTRY
            .lock()
            .status_for(name, true)
            .expect("inactive status");
        assert!(!active_status.read_only);
        assert!(
            inactive_status.read_only,
            "querying inactive table status must report inactive table's read_only flag"
        );
        let (tbl_inactive_info, _) =
            registry_table_status(name, true, false).expect("table status inactive");
        assert!(tbl_inactive_info.read_only);

        // Two-sector split write where chunk 1 succeeds and chunk 2 returns Busy
        // MUST normalize to BlockError::Io (never Busy after partial commit).
        let payload = [0xCDu8; 1024];
        assert_eq!(dm.write_sync(0, &payload), Err(BlockError::Io));

        assert!(registry_remove(name).is_ok());
    }

    #[test]
    fn dm_mounted_crypt_split_and_coalesce_preserves_plaintext_and_rejects_shifted_iv() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();
        let backing = MemBlockDev::new("crypt-split-disk0", 16);
        let key = [0x5Au8; 32];

        let dm = DmDevice::try_new(
            "dm-mounted-crypt-split",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Crypt {
                    target: backing.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 0,
                },
            }],
        )
        .expect("create crypt dm");

        // Write distinct plaintext into all 8 sectors before mounting.
        let mut expected = [0u8; 8 * 512];
        for s in 0..8usize {
            expected[s * 512..(s + 1) * 512].fill(0x10 + s as u8);
        }
        assert_eq!(dm.write_sync(0, &expected), Ok(expected.len()));
        dm.try_acquire_mount_holder().expect("mount crypt dm");

        // 1) Splitting [0..8) into [0..4) (iv_offset=0) + [4..8) (iv_offset=4)
        //    under legacy device-sector numbering would shift effective IV on
        //    sector 4 from 4 to 8 -> MUST be rejected!
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing.clone(),
                        start_sector: 0,
                        cipher: DmCryptCipher::NilixAes128Xts,
                        key: DmCryptKey::Aes128Xts(key),
                        iv_offset: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 4,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing.clone(),
                        start_sector: 4,
                        cipher: DmCryptCipher::NilixAes128Xts,
                        key: DmCryptKey::Aes128Xts(key),
                        iv_offset: 4,
                    },
                },
            ],
        )
        .expect("stage shifted-iv split");
        assert_eq!(dm.reload_inactive_table(), Err(BlockError::Busy));

        // 2) Splitting [0..8) with matching absolute-sector iv_offset=0 on both
        //    segments preserves exact plaintext continuity -> MUST succeed!
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing.clone(),
                        start_sector: 0,
                        cipher: DmCryptCipher::NilixAes128Xts,
                        key: DmCryptKey::Aes128Xts(key),
                        iv_offset: 0,
                    },
                },
                DmTableEntry {
                    logical_start: 4,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing.clone(),
                        start_sector: 4,
                        cipher: DmCryptCipher::NilixAes128Xts,
                        key: DmCryptKey::Aes128Xts(key),
                        iv_offset: 0,
                    },
                },
            ],
        )
        .expect("stage continuous split");
        dm.reload_inactive_table()
            .expect("mounted crypt split with matching iv_offset succeeds");

        let mut actual = [0u8; 8 * 512];
        assert_eq!(dm.read_sync(0, &mut actual), Ok(actual.len()));
        assert_eq!(
            actual, expected,
            "plaintext must remain identical after split"
        );

        // 3) Coalescing [0..4) + [4..8) back into [0..8) and extending [8..12)
        //    MUST succeed and keep sectors [0..8) bit-for-bit identical!
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 12,
                kind: DmTargetKind::Crypt {
                    target: backing.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::NilixAes128Xts,
                    key: DmCryptKey::Aes128Xts(key),
                    iv_offset: 0,
                },
            }],
        )
        .expect("stage coalesce + grow");
        dm.reload_inactive_table()
            .expect("mounted crypt coalesce + grow succeeds");
        assert_eq!(dm.capacity_sectors(), 12);

        actual.fill(0);
        assert_eq!(dm.read_sync(0, &mut actual), Ok(actual.len()));
        assert_eq!(
            actual, expected,
            "plaintext must remain identical after coalesce + growth"
        );

        dm.release_mount_holder();
    }

    #[test]
    fn dm_live_reload_draining_retired_blocks_premature_suspend_while_admitting_new_io() {
        extern crate std;
        let _bio_guard = crate::tests::BIO_TEST_LOCK.lock();

        struct StallOnceWriteDev {
            name: &'static str,
            sectors: u64,
            stall_write: AtomicBool,
            entered: AtomicBool,
            release: AtomicBool,
            completed_writes: AtomicUsize,
            flushed_writes: AtomicUsize,
        }
        impl BlockDevice for StallOnceWriteDev {
            fn name(&self) -> &str {
                self.name
            }
            fn sector_size(&self) -> u32 {
                512
            }
            fn capacity_sectors(&self) -> u64 {
                self.sectors
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
            fn flush(&self) -> Result<(), BlockError> {
                let done = self.completed_writes.load(Ordering::Acquire);
                self.flushed_writes.store(done, Ordering::Release);
                Ok(())
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Err(BlockError::NotSupported));
                Err(BlockError::NotSupported)
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0x5A);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                if self.stall_write.swap(false, Ordering::AcqRel) {
                    self.entered.store(true, Ordering::Release);
                    while !self.release.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                }
                self.completed_writes.fetch_add(1, Ordering::AcqRel);
                Ok(buf.len())
            }
        }

        let dev = Arc::new(StallOnceWriteDev {
            name: "dm-draining-retired-dev",
            sectors: 16,
            stall_write: AtomicBool::new(true),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
            completed_writes: AtomicUsize::new(0),
            flushed_writes: AtomicUsize::new(0),
        });
        let dm = DmDevice::try_new(
            "dm-draining-retired",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dev.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create dm");

        // Stage a prefix-preserving online growth [0..8) -> [0..16) (`live_open = true`).
        dm.stage_inactive_table(
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 16,
                kind: DmTargetKind::Linear {
                    target: dev.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage growth");

        struct ReleaseFlagGuard<'a>(&'a AtomicBool);
        impl Drop for ReleaseFlagGuard<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        // Thread 1: stall a write on generation A.
        let _release_guard = ReleaseFlagGuard(&dev.release);
        let dm_w = Arc::clone(&dm);
        let (tx_w, rx_w) = std::sync::mpsc::channel();
        let t_w = std::thread::spawn(move || {
            let res = dm_w.write_sync(0, &[0xCCu8; 512]);
            let _ = tx_w.send(res);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !dev.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "write failed to enter"
            );
            std::thread::yield_now();
        }

        // Thread 2: run live_open reload; it will swap to B (16 sectors) and
        // enter `DmPhase::DrainingRetired` waiting for generation A's write.
        let dm_r = Arc::clone(&dm);
        let (tx_r, rx_r) = std::sync::mpsc::channel();
        let t_r = std::thread::spawn(move || {
            let res = dm_r.reload_inactive_table();
            let _ = tx_r.send(res);
        });

        let dm_wait = Arc::clone(&dm);
        let (tx_swap, rx_swap) = std::sync::mpsc::channel();
        let t_swap = std::thread::spawn(move || {
            let swap_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while dm_wait.capacity_sectors() != 16 {
                if std::time::Instant::now() >= swap_deadline {
                    let _ = tx_swap.send(false);
                    return;
                }
                std::thread::yield_now();
            }
            let _ = tx_swap.send(true);
        });
        assert!(
            rx_swap
                .recv_timeout(std::time::Duration::from_secs(6))
                .expect("watchdog: capacity_sectors probe timed out"),
            "live reload failed to publish generation B"
        );
        t_swap.join().expect("join swap waiter");

        // While generation A's write is STILL stalled:
        // 1) Ordinary I/O on generation B (including the grown sector 12) MUST
        //    admit immediately without blocking (bounded via watchdog thread).
        let dm_probe = Arc::clone(&dm);
        let (tx_p, rx_p) = std::sync::mpsc::channel();
        let t_p = std::thread::spawn(move || {
            let mut rbuf = [0u8; 512];
            let r_res = dm_probe.read_sync(12, &mut rbuf);
            let s_res = dm_probe.set_suspended(true);
            let _ = tx_p.send((r_res, rbuf[0], s_res));
        });
        let (r_res, first_byte, s_res) = rx_p
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("watchdog: DrainingRetired probe timed out");
        t_p.join().expect("join probe");
        assert_eq!(r_res, Ok(512));
        assert_eq!(first_byte, 0x5A);
        // 2) Concurrent `set_suspended(true)` MUST fail closed with `Busy`
        //    instead of draining only B and acknowledging suspend early!
        assert_eq!(s_res, Err(BlockError::Busy));
        // 3) Reload must NOT have completed yet.
        assert!(rx_r.try_recv().is_err());

        // Release generation A's write -> both write and reload complete cleanly,
        // and subsequent suspend succeeds.
        drop(_release_guard);
        assert_eq!(
            rx_w.recv_timeout(std::time::Duration::from_secs(5))
                .expect("write timeout"),
            Ok(512)
        );
        assert_eq!(
            rx_r.recv_timeout(std::time::Duration::from_secs(5))
                .expect("reload timeout"),
            Ok(())
        );
        t_w.join().expect("join writer");
        t_r.join().expect("join reloader");
        assert_eq!(dm.set_suspended(true), Ok(()));
    }

    #[test]
    fn dm_writable_to_readonly_reload_drains_writes_before_durability_flush() {
        extern crate std;
        let _bio_guard = crate::tests::BIO_TEST_LOCK.lock();

        struct FlushOrderDev {
            name: &'static str,
            stall_write: AtomicBool,
            entered: AtomicBool,
            release: AtomicBool,
            completed_writes: AtomicUsize,
            flushed_writes: AtomicUsize,
        }
        impl BlockDevice for FlushOrderDev {
            fn name(&self) -> &str {
                self.name
            }
            fn sector_size(&self) -> u32 {
                512
            }
            fn capacity_sectors(&self) -> u64 {
                8
            }
            fn durability(&self) -> DurabilityGuarantee {
                DurabilityGuarantee::FlushBarrier
            }
            fn flush(&self) -> Result<(), BlockError> {
                let done = self.completed_writes.load(Ordering::Acquire);
                self.flushed_writes.store(done, Ordering::Release);
                Ok(())
            }
            fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
                bio.complete(Err(BlockError::NotSupported));
                Err(BlockError::NotSupported)
            }
            fn read_sync(&self, _sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
                buf.fill(0);
                Ok(buf.len())
            }
            fn write_sync(&self, _sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
                if self.stall_write.swap(false, Ordering::AcqRel) {
                    self.entered.store(true, Ordering::Release);
                    while !self.release.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                }
                self.completed_writes.fetch_add(1, Ordering::AcqRel);
                Ok(buf.len())
            }
        }

        let dev = Arc::new(FlushOrderDev {
            name: "dm-ro-downgrade-dev",
            stall_write: AtomicBool::new(true),
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
            completed_writes: AtomicUsize::new(0),
            flushed_writes: AtomicUsize::new(0),
        });
        let dm = DmDevice::try_new(
            "dm-ro-downgrade",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dev.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("create writable dm");

        // Stage identical mapping as READ-ONLY (`writable -> read_only`).
        dm.stage_inactive_table(
            512,
            true,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Linear {
                    target: dev.clone(),
                    start_sector: 0,
                },
            }],
        )
        .expect("stage ro table");

        struct ReleaseFlagGuard<'a>(&'a AtomicBool);
        impl Drop for ReleaseFlagGuard<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        // Start a write on writable generation A and stall it mid-flight.
        let _release_guard = ReleaseFlagGuard(&dev.release);
        let dm_w = Arc::clone(&dm);
        let (tx_w, rx_w) = std::sync::mpsc::channel();
        let t_w = std::thread::spawn(move || {
            let res = dm_w.write_sync(0, &[0xEEu8; 512]);
            let _ = tx_w.send(res);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !dev.entered.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "write failed to enter"
            );
            std::thread::yield_now();
        }

        // Start `writable -> read_only` reload on another thread; because
        // `ro_downgrade` excludes `live_open`, new I/O MUST be rejected with
        // `Suspended` and the durability flush MUST NOT run until the stalled
        // write finishes!
        let dm_r = Arc::clone(&dm);
        let (tx_r, rx_r) = std::sync::mpsc::channel();
        let t_r = std::thread::spawn(move || {
            let res = dm_r.reload_inactive_table();
            let _ = tx_r.send(res);
        });
        let dm_susp = Arc::clone(&dm);
        let (tx_s, rx_s) = std::sync::mpsc::channel();
        let t_s = std::thread::spawn(move || {
            let susp_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut probe_buf = [0u8; 512];
            while dm_susp.read_sync(1, &mut probe_buf) != Err(BlockError::Suspended) {
                if std::time::Instant::now() >= susp_deadline {
                    let _ = tx_s.send(false);
                    return;
                }
                std::thread::yield_now();
            }
            let _ = tx_s.send(true);
        });
        assert!(
            rx_s.recv_timeout(std::time::Duration::from_secs(6))
                .expect("watchdog: read_sync quiesce probe timed out"),
            "ro downgrade reload failed to quiesce admission"
        );
        t_s.join().expect("join susp waiter");
        let dm_wprobe = Arc::clone(&dm);
        let (tx_wp, rx_wp) = std::sync::mpsc::channel();
        let t_wp = std::thread::spawn(move || {
            let _ = tx_wp.send(dm_wprobe.write_sync(1, &[0u8; 512]));
        });
        assert_eq!(
            rx_wp
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("watchdog: write probe timed out"),
            Err(BlockError::Suspended),
            "writes must also fail immediately with Suspended while quiescing"
        );
        t_wp.join().expect("join write probe");
        assert_eq!(
            dev.flushed_writes.load(Ordering::Acquire),
            0,
            "durability flush must not bypass stalled writable-generation I/O"
        );

        // Release the stalled write -> write completes FIRST, THEN flush covers
        // it, THEN read-only table becomes active!
        drop(_release_guard);
        assert_eq!(
            rx_w.recv_timeout(std::time::Duration::from_secs(5))
                .expect("write timeout"),
            Ok(512)
        );
        assert_eq!(
            rx_r.recv_timeout(std::time::Duration::from_secs(5))
                .expect("reload timeout"),
            Ok(())
        );
        t_w.join().expect("join writer");
        t_r.join().expect("join reloader");

        assert!(dm.is_read_only());
        assert_eq!(dev.completed_writes.load(Ordering::Acquire), 1);
        assert_eq!(
            dev.flushed_writes.load(Ordering::Acquire),
            1,
            "writable->read-only reload flush must cover all completed writes"
        );
    }

    #[test]
    fn block8_dm_crypt_aes_xts_plain64_status_vectors_and_legacy_alias() {
        let _serial = crate::tests::BIO_TEST_LOCK.lock();

        // 1) Cipher string parsing and canonical DM_TABLE_STATUS reporting.
        assert_eq!(
            DmCryptCipher::parse("aes-xts-plain64"),
            Some(DmCryptCipher::AesXtsPlain64)
        );
        assert_eq!(
            DmCryptCipher::parse("nilix-aes128-xts"),
            Some(DmCryptCipher::NilixAes128Xts)
        );
        assert_eq!(
            DmCryptCipher::parse("nilix-chacha20-plain"),
            Some(DmCryptCipher::NilixAes128Xts)
        );
        assert_eq!(DmCryptCipher::parse("chacha20-plain"), None);
        assert_eq!(
            DmCryptCipher::AesXtsPlain64.status_name(),
            "aes-xts-plain64"
        );
        assert_eq!(
            DmCryptCipher::NilixAes128Xts.status_name(),
            "nilix-aes128-xts"
        );

        // 2) Standard `aes-xts-plain64` (AES-128-XTS) at a NON-ZERO target start:
        //    tweak counts 512-byte sectors from target start (`iv_offset + (logical - target_start)`).
        let key_v4: [u8; 32] = [
            0x27, 0x18, 0x28, 0x18, 0x28, 0x45, 0x90, 0x45, 0x23, 0x53, 0x60, 0x28, 0x74, 0x71,
            0x35, 0x26, 0x31, 0x41, 0x59, 0x26, 0x53, 0x58, 0x97, 0x93, 0x23, 0x84, 0x62, 0x64,
            0x33, 0x83, 0x27, 0x95,
        ];
        let backing_512 = MemBlockDev::new("b8-disk512", 16);
        let dm_std = DmDevice::try_new(
            "dm-b8-std128",
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Zero,
                },
                DmTableEntry {
                    logical_start: 4,
                    sector_count: 8,
                    kind: DmTargetKind::Crypt {
                        target: backing_512.clone(),
                        start_sector: 2,
                        cipher: DmCryptCipher::AesXtsPlain64,
                        key: DmCryptKey::Aes128Xts(key_v4),
                        iv_offset: 0,
                    },
                },
            ],
        )
        .expect("create standard aes-xts-plain64 dm");

        // DM_TABLE_STATUS must report real cipher name `aes-xts-plain64` + 64 zero hex digits.
        let specs = dm_std.active_table_specs(true);
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[1].target_type, "crypt");
        assert_eq!(
            specs[1].params,
            "aes-xts-plain64 0000000000000000000000000000000000000000000000000000000000000000 0 /dev/b8-disk512 2"
        );

        // Logical sector 4 is target-relative sector 0 -> tweak = 0 + 0 = 0 (IEEE 1619 Vector 4!).
        let mut vec4_plain = [0u8; 512];
        for (i, b) in vec4_plain.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        assert_eq!(dm_std.write_sync(4, &vec4_plain), Ok(512));
        let mut raw_ct = [0u8; 512];
        assert_eq!(backing_512.read_sync(2, &mut raw_ct), Ok(512));
        let mut expected_v4 = vec4_plain;
        crypt_encrypt_sector(&key_v4, 0, &mut expected_v4);
        assert_eq!(
            raw_ct, expected_v4,
            "aes-xts-plain64 at non-zero target_start must use target-relative tweak 0"
        );
        // Verify first 16 bytes against published IEEE 1619-2007 Vector 4 directly.
        assert_eq!(
            &raw_ct[..16],
            &[
                0x27, 0xa7, 0x47, 0x9b, 0xef, 0xa1, 0xd4, 0x76, 0x48, 0x9f, 0x30, 0x8c, 0xd4, 0xcf,
                0xa6, 0xe2
            ]
        );
        let mut readback = [0u8; 512];
        assert_eq!(dm_std.read_sync(4, &mut readback), Ok(512));
        assert_eq!(readback, vec4_plain);

        // 3) Multi-sector 4 KiB I/O on a 4096-byte logical sector device under `aes-xts-plain64`:
        //    each 512-byte encryption unit MUST get its own sequential plain64 tweak
        //    `iv_offset + (offset_in_target_bytes / 512)`.
        let backing_4k = MemBlockDev::new_with_sector_size("b8-disk4k", 4096, 8);
        let dm_4k = DmDevice::try_new(
            "dm-b8-4k",
            4096,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 1,
                    kind: DmTargetKind::Zero,
                },
                DmTableEntry {
                    logical_start: 1,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing_4k.clone(),
                        start_sector: 2,
                        cipher: DmCryptCipher::AesXtsPlain64,
                        key: DmCryptKey::Aes128Xts(key_v4),
                        iv_offset: 100,
                    },
                },
            ],
        )
        .expect("create 4k aes-xts-plain64 dm");

        // Write 8 KiB (2 x 4 KiB logical sectors = 16 x 512B encryption units) starting at
        // logical sector 2 (target-relative logical sector 1 => 8 units of 512B -> tweaks 108..124).
        let mut payload_8k = alloc::vec![0u8; 8192];
        for (i, b) in payload_8k.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37)) ^ 0xA5) as u8;
        }
        assert_eq!(dm_4k.write_sync(2, &payload_8k), Ok(8192));
        let mut raw_8k = alloc::vec![0u8; 8192];
        assert_eq!(backing_4k.read_sync(3, &mut raw_8k), Ok(8192));
        for u in 0..16usize {
            let mut expected_unit = [0u8; 512];
            expected_unit.copy_from_slice(&payload_8k[u * 512..(u + 1) * 512]);
            crypt_encrypt_sector(&key_v4, 100 + 8 + u as u64, &mut expected_unit);
            assert_eq!(
                &raw_8k[u * 512..(u + 1) * 512],
                &expected_unit[..],
                "512B unit {u} in 4KiB aes-xts-plain64 I/O must use sequential tweak {}",
                108 + u
            );
        }
        let mut dec_8k = alloc::vec![0u8; 8192];
        assert_eq!(dm_4k.read_sync(2, &mut dec_8k), Ok(8192));
        assert_eq!(dec_8k, payload_8k);

        // 4) AES-256-XTS (64-byte key) IEEE 1619-2007 Vector 10 + DM_TABLE_STATUS 128-zero key.
        let key_v10: [u8; 64] = [
            0x27, 0x18, 0x28, 0x18, 0x28, 0x45, 0x90, 0x45, 0x23, 0x53, 0x60, 0x28, 0x74, 0x71,
            0x35, 0x26, 0x62, 0x49, 0x77, 0x57, 0x24, 0x70, 0x93, 0x69, 0x99, 0x59, 0x57, 0x49,
            0x66, 0x96, 0x76, 0x27, 0x31, 0x41, 0x59, 0x26, 0x53, 0x58, 0x97, 0x93, 0x23, 0x84,
            0x62, 0x64, 0x33, 0x83, 0x27, 0x95, 0x02, 0x88, 0x41, 0x97, 0x16, 0x93, 0x99, 0x37,
            0x51, 0x05, 0x82, 0x09, 0x74, 0x94, 0x45, 0x92,
        ];
        let backing_256 = MemBlockDev::new("b8-disk256", 8);
        let dm_256 = DmDevice::try_new(
            "dm-b8-std256",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 4,
                kind: DmTargetKind::Crypt {
                    target: backing_256.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes256Xts(key_v10),
                    iv_offset: 0x12_3456_789a,
                },
            }],
        )
        .expect("create AES-256-XTS dm");
        let specs_256 = dm_256.active_table_specs(true);
        assert_eq!(
            specs_256[0].params,
            "aes-xts-plain64 00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 78187493530 /dev/b8-disk256 0"
        );
        assert_eq!(dm_256.write_sync(0, &vec4_plain), Ok(512));
        let mut raw_256 = [0u8; 512];
        assert_eq!(backing_256.read_sync(0, &mut raw_256), Ok(512));
        // Verified against IEEE 1619-2007 Vector 10 / OpenSSL EVP_aes_256_xts:
        assert_eq!(
            &raw_256[..32],
            &[
                0x50, 0xea, 0x7b, 0x0e, 0x72, 0xda, 0x79, 0x12, 0x89, 0x2b, 0xcd, 0x0c, 0x74, 0x96,
                0xba, 0xa4, 0xb3, 0x46, 0x52, 0x31, 0x20, 0xaf, 0x29, 0x9d, 0xac, 0x5b, 0x99, 0x60,
                0xae, 0xd5, 0x21, 0xfb
            ]
        );
        assert_eq!(
            &raw_256[480..512],
            &[
                0x81, 0x88, 0xc6, 0x45, 0x24, 0x4e, 0x66, 0x95, 0x4f, 0x46, 0x75, 0x24, 0x20, 0x8c,
                0xd4, 0x5a, 0xa9, 0x55, 0x1a, 0x82, 0x31, 0x84, 0x63, 0xbf, 0x68, 0xba, 0x78, 0x65,
                0xc0, 0xed, 0x31, 0xec
            ]
        );
        let mut dec_256 = [0u8; 512];
        assert_eq!(dm_256.read_sync(0, &mut dec_256), Ok(512));
        assert_eq!(dec_256, vec4_plain);

        // Legacy `NilixAes128Xts` MUST reject 64-byte AES-256 keys.
        assert_eq!(
            DmDevice::try_new(
                "dm-b8-legacy-badkey",
                512,
                false,
                alloc::vec![DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Crypt {
                        target: backing_256.clone(),
                        start_sector: 0,
                        cipher: DmCryptCipher::NilixAes128Xts,
                        key: DmCryptKey::Aes256Xts(key_v10),
                        iv_offset: 0,
                    },
                }],
            )
            .err(),
            Some(BlockError::Invalid)
        );

        // 5) Deprecated `"nilix-chacha20-plain"` alias preserves legacy device-sector
        //    tweak numbering so existing volumes remain readable, while reporting
        //    `"nilix-aes128-xts"` in DM_TABLE_STATUS.
        let legacy_cipher =
            DmCryptCipher::parse("nilix-chacha20-plain").expect("legacy alias accepted");
        let backing_legacy = MemBlockDev::new("b8-legacy", 16);
        // Simulate pre-existing volume encrypted with legacy tweak = iv_offset(10) + logical(4) = 14.
        let mut legacy_ct = vec4_plain;
        crypt_encrypt_sector(&key_v4, 14, &mut legacy_ct);
        assert_eq!(backing_legacy.write_sync(2, &legacy_ct), Ok(512));
        let dm_legacy = DmDevice::try_new(
            "dm-b8-legacy",
            512,
            false,
            alloc::vec![
                DmTableEntry {
                    logical_start: 0,
                    sector_count: 4,
                    kind: DmTargetKind::Zero,
                },
                DmTableEntry {
                    logical_start: 4,
                    sector_count: 8,
                    kind: DmTargetKind::Crypt {
                        target: backing_legacy,
                        start_sector: 2,
                        cipher: legacy_cipher,
                        key: DmCryptKey::Aes128Xts(key_v4),
                        iv_offset: 10,
                    },
                },
            ],
        )
        .expect("create legacy alias dm");
        let legacy_specs = dm_legacy.active_table_specs(true);
        assert!(legacy_specs[1].params.starts_with("nilix-aes128-xts "));
        assert!(!legacy_specs[1].params.contains("chacha20"));
        let mut legacy_dec = [0u8; 512];
        assert_eq!(dm_legacy.read_sync(4, &mut legacy_dec), Ok(512));
        assert_eq!(
            legacy_dec, vec4_plain,
            "deprecated nilix-chacha20-plain alias must remain readable with legacy tweak"
        );

        // 6) Mounted live split for `aes-xts-plain64`: target-relative tweak requires
        //    second half `[4..8)` to use `iv_offset = 4` (and rejects `iv_offset = 0`).
        let backing_split = MemBlockDev::new("b8-split", 16);
        let dm_split = DmDevice::try_new(
            "dm-b8-split",
            512,
            false,
            alloc::vec![DmTableEntry {
                logical_start: 0,
                sector_count: 8,
                kind: DmTargetKind::Crypt {
                    target: backing_split.clone(),
                    start_sector: 0,
                    cipher: DmCryptCipher::AesXtsPlain64,
                    key: DmCryptKey::Aes128Xts(key_v4),
                    iv_offset: 0,
                },
            }],
        )
        .expect("create split dm");
        let split_plain = alloc::vec![0x6Du8; 8 * 512];
        assert_eq!(dm_split.write_sync(0, &split_plain), Ok(split_plain.len()));
        dm_split.try_acquire_mount_holder().expect("mount");

        // Unshifted iv_offset=0 on [4..8) changes target-relative tweak -> rejected.
        dm_split
            .stage_inactive_table(
                512,
                false,
                alloc::vec![
                    DmTableEntry {
                        logical_start: 0,
                        sector_count: 4,
                        kind: DmTargetKind::Crypt {
                            target: backing_split.clone(),
                            start_sector: 0,
                            cipher: DmCryptCipher::AesXtsPlain64,
                            key: DmCryptKey::Aes128Xts(key_v4),
                            iv_offset: 0,
                        },
                    },
                    DmTableEntry {
                        logical_start: 4,
                        sector_count: 4,
                        kind: DmTargetKind::Crypt {
                            target: backing_split.clone(),
                            start_sector: 4,
                            cipher: DmCryptCipher::AesXtsPlain64,
                            key: DmCryptKey::Aes128Xts(key_v4),
                            iv_offset: 0,
                        },
                    },
                ],
            )
            .expect("stage invalid split");
        assert_eq!(dm_split.reload_inactive_table(), Err(BlockError::Busy));

        // Target-relative iv_offset=4 on [4..8) preserves exact plaintext -> succeeds!
        dm_split
            .stage_inactive_table(
                512,
                false,
                alloc::vec![
                    DmTableEntry {
                        logical_start: 0,
                        sector_count: 4,
                        kind: DmTargetKind::Crypt {
                            target: backing_split.clone(),
                            start_sector: 0,
                            cipher: DmCryptCipher::AesXtsPlain64,
                            key: DmCryptKey::Aes128Xts(key_v4),
                            iv_offset: 0,
                        },
                    },
                    DmTableEntry {
                        logical_start: 4,
                        sector_count: 4,
                        kind: DmTargetKind::Crypt {
                            target: backing_split,
                            start_sector: 4,
                            cipher: DmCryptCipher::AesXtsPlain64,
                            key: DmCryptKey::Aes128Xts(key_v4),
                            iv_offset: 4,
                        },
                    },
                ],
            )
            .expect("stage valid split");
        dm_split
            .reload_inactive_table()
            .expect("aes-xts-plain64 target-relative split succeeds");
        let mut split_actual = alloc::vec![0u8; 8 * 512];
        assert_eq!(
            dm_split.read_sync(0, &mut split_actual),
            Ok(split_actual.len())
        );
        assert_eq!(split_actual, split_plain);
        dm_split.release_mount_holder();
    }
}
