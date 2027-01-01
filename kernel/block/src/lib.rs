//! Block Layer for Zero-OS
//!
//! This module provides the core abstractions for block device I/O operations.
//! It follows a layered design similar to Linux's block layer:
//!
//! ```text
//! +----------------+     +----------------+
//! | File System    |     | Page Cache     |
//! +--------+-------+     +-------+--------+
//!          |                     |
//!          v                     v
//!      +---+---------------------+---+
//!      |       Block Layer           |
//!      | (Bio, RequestQueue, etc.)   |
//!      +-------------+---------------+
//!                    |
//!          +---------+---------+
//!          |                   |
//!          v                   v
//!    +-----------+       +-----------+
//!    | virtio-blk|       | AHCI      |
//!    +-----------+       +-----------+
//! ```
//!
//! # Key Components
//!
//! - [`BlockDevice`]: Trait for block device drivers
//! - [`Bio`]: Block I/O request structure
//! - [`BioVec`]: Owned CPU buffers transferred with each BIO
//! - [`RequestQueue`]: Per-device request queue with FIFO scheduling
//! - [`BlockDeviceRegistry`]: Global registry for block devices
//!
//! # Security Integration
//!
//! Each BIO can carry a [`SecurityTag`] containing inode/path information
//! for LSM policy enforcement at the block layer.

#![no_std]
#![allow(unused_variables)]
#![allow(unused_assignments)]
#![allow(dead_code)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::new_without_default)]
#![feature(allocator_api)]

extern crate alloc;

extern crate drivers;
#[macro_use]
extern crate klog;
extern crate mm;

pub mod geometry;
pub use geometry::BlockGeometry;

/// Standard block device major number shared between `/dev` (`devfs`) and `/sys/block` (`sysfs`).
pub const BLOCK_DEV_MAJOR: u32 = 8;

/// Linux loop block device major number (`/dev/loopN`).
pub const LOOP_DEV_MAJOR: u32 = 7;

/// Linux SCSI/ATAPI CD-ROM block device major number (`/dev/srN`).
pub const SR_DEV_MAJOR: u32 = 11;

/// SCSI Sense Key: UNIT ATTENTION (e.g. power-on reset or medium changed).
const SCSI_SENSE_UNIT_ATTENTION: u8 = 0x06;
/// SCSI ASC: POWER ON, RESET, OR BUS DEVICE RESET OCCURRED (safe to retry once).
const SCSI_ASC_POWER_ON_OR_RESET: u8 = 0x29;
/// SCSI ASC: NOT READY TO READY CHANGE, MEDIUM MAY HAVE CHANGED (never silently retry).
const SCSI_ASC_MEDIUM_MAY_HAVE_CHANGED: u8 = 0x28;

/// Decoded SCSI sense key and optional Additional Sense Code (ASC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScsiSenseInfo {
    key: u8,
    asc: Option<u8>,
}

/// Extract the 4-bit SCSI Sense Key and optional ASC from a `REQUEST SENSE`
/// response buffer (supports both fixed format `0x70`/`0x71` honoring byte 7
/// `Additional Sense Length`, and descriptor format `0x72`/`0x73`).
fn parse_scsi_sense(sense: &[u8]) -> Option<ScsiSenseInfo> {
    let response_code = *sense.first()? & 0x7F;
    match response_code {
        0x70 | 0x71 => {
            let key = *sense.get(2)? & 0x0F;
            let additional_len = sense.get(7).copied().unwrap_or(0) as usize;
            let valid_end = 8usize.saturating_add(additional_len).min(sense.len());
            let asc = (valid_end > 12).then(|| sense[12]);
            Some(ScsiSenseInfo { key, asc })
        }
        0x72 | 0x73 => {
            let key = *sense.get(1)? & 0x0F;
            let asc = sense.get(2).copied();
            Some(ScsiSenseInfo { key, asc })
        }
        _ => None,
    }
}

/// Linux extended block device major number (used for loop partitions `/dev/loopNpM`).
pub const BLOCK_EXT_MAJOR: u32 = 259;

pub mod ahci;
pub mod dm;
pub mod mq_deadline;
pub mod nvme;
pub mod partition;
pub mod pci;
pub mod pcie;
mod request_wait;
pub mod usb_msc;
pub mod virtio;
pub use request_wait::{
    register_block_io_wait_hooks, register_block_irq_softirq_raiser, register_cpu_topology_hooks,
    register_monotonic_ns_clock, BlockIoWaitHooks, BlockWaitStep, IoWaitMode, MonotonicNsClock,
};

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use mm::{AdmittedDeque, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

// ============================================================================
// Constants
// ============================================================================

/// Default logical sector size in bytes.
pub const DEFAULT_SECTOR_SIZE: u32 = 512;

/// Maximum sectors per BIO (512 KB with 512-byte sectors).
pub const MAX_BIO_SECTORS: u32 = 1024;

/// Maximum BIO payload size in bytes.
pub const MAX_BIO_BYTES: usize = (MAX_BIO_SECTORS as usize) * (DEFAULT_SECTOR_SIZE as usize);

/// Maximum number of scatter-gather vectors per BIO.
pub const MAX_BIO_VECS: usize = 256;

/// Maximum number of registered block devices.
pub const MAX_BLOCK_DEVICES: usize = 256;

// ============================================================================
// Error Types
// ============================================================================

/// Block layer error type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockError {
    /// Generic I/O failure.
    Io,
    /// Invalid arguments (alignment, overflow, etc.).
    Invalid,
    /// Request size exceeds device or global limits.
    TooLarge,
    /// Device is busy or queue is full.
    Busy,
    /// Memory allocation failed.
    NoMem,
    /// Operation not supported by device.
    NotSupported,
    /// Device not found.
    NotFound,
    /// Device offline or removed.
    Offline,
    /// Read-only device.
    ReadOnly,
    /// Media error (bad sector, etc.).
    MediaError,
    /// Permission denied (LSM policy).
    PermissionDenied,
    /// Device is temporarily suspended (request not submitted to backing media).
    Suspended,
}

impl BlockError {
    #[inline]
    pub(crate) const fn to_code(self) -> u8 {
        match self {
            BlockError::Io => 1,
            BlockError::Invalid => 2,
            BlockError::TooLarge => 3,
            BlockError::Busy => 4,
            BlockError::NoMem => 5,
            BlockError::NotSupported => 6,
            BlockError::NotFound => 7,
            BlockError::Offline => 8,
            BlockError::ReadOnly => 9,
            BlockError::MediaError => 10,
            BlockError::PermissionDenied => 11,
            BlockError::Suspended => 12,
        }
    }

    #[inline]
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(BlockError::Io),
            2 => Some(BlockError::Invalid),
            3 => Some(BlockError::TooLarge),
            4 => Some(BlockError::Busy),
            5 => Some(BlockError::NoMem),
            6 => Some(BlockError::NotSupported),
            7 => Some(BlockError::NotFound),
            8 => Some(BlockError::Offline),
            9 => Some(BlockError::ReadOnly),
            10 => Some(BlockError::MediaError),
            11 => Some(BlockError::PermissionDenied),
            12 => Some(BlockError::Suspended),
            _ => None,
        }
    }
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlockError::Io => write!(f, "I/O error"),
            BlockError::Invalid => write!(f, "invalid argument"),
            BlockError::TooLarge => write!(f, "request too large"),
            BlockError::Busy => write!(f, "device busy"),
            BlockError::NoMem => write!(f, "out of memory"),
            BlockError::NotSupported => write!(f, "operation not supported"),
            BlockError::NotFound => write!(f, "device not found"),
            BlockError::Offline => write!(f, "device offline"),
            BlockError::ReadOnly => write!(f, "read-only device"),
            BlockError::MediaError => write!(f, "media error"),
            BlockError::PermissionDenied => write!(f, "permission denied"),
            BlockError::Suspended => write!(f, "device suspended"),
        }
    }
}

// ============================================================================
// BIO Types
// ============================================================================

/// Block I/O operation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BioOp {
    /// Read data from device.
    Read,
    /// Write data to device.
    Write,
    /// Flush device write cache.
    Flush,
    /// Discard (TRIM) sectors.
    Discard,
}

impl fmt::Display for BioOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BioOp::Read => write!(f, "READ"),
            BioOp::Write => write!(f, "WRITE"),
            BioOp::Flush => write!(f, "FLUSH"),
            BioOp::Discard => write!(f, "DISCARD"),
        }
    }
}

/// Exclusively owned CPU buffer for a BIO transfer.
///
/// Slice construction copies bytes into admitted storage. The source may be
/// changed or dropped immediately; read completion returns this owner to its
/// callback. DMA drivers own a separate pinned buffer while the device runs.
#[derive(Debug)]
pub struct BioVec {
    data: AdmittedVec<u8>,
}

impl BioVec {
    pub fn zeroed(len: usize) -> Result<Self, BlockError> {
        if len > MAX_BIO_BYTES {
            return Err(BlockError::TooLarge);
        }
        let data =
            AdmittedVec::try_zeroed(HeapClass::BlockingIo, len).map_err(|_| BlockError::NoMem)?;
        Ok(Self { data })
    }

    /// Copy input into writable owned storage; never retain a source pointer.
    pub fn from_slice(slice: &[u8]) -> Result<Self, BlockError> {
        if slice.len() > MAX_BIO_BYTES {
            return Err(BlockError::TooLarge);
        }
        let data = AdmittedVec::try_copy_from_slice(HeapClass::BlockingIo, slice)
            .map_err(|_| BlockError::NoMem)?;
        Ok(Self { data })
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// CPU address alignment is irrelevant to the driver's DMA bounce buffer.
    pub fn is_aligned(&self, sector_size: u32) -> bool {
        sector_size != 0 && self.len() % sector_size as usize == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        self.data.as_slice()
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.data.as_mut_slice()
    }
}

/// Security context tag for LSM integration.
///
/// This tag carries file/inode context through the block layer,
/// allowing LSM policies to be enforced at the device level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SecurityTag {
    /// Inode number (0 if not applicable).
    pub ino: u64,
    /// File mode bits (type + permissions).
    pub mode: u32,
    /// Path hash for policy lookup (FNV-1a hash).
    pub path_hash: u64,
    /// Process ID that initiated the I/O.
    pub pid: u32,
    /// User ID that initiated the I/O.
    pub uid: u32,
}

impl SecurityTag {
    /// Create a new security tag with the given parameters.
    pub const fn new(ino: u64, mode: u32, path_hash: u64, pid: u32, uid: u32) -> Self {
        Self {
            ino,
            mode,
            path_hash,
            pid,
            uid,
        }
    }
}

/// BIO completion result.
pub type BioResult = Result<usize, BlockError>;

/// Completion transfers `(result, owned_request)` after driver locks are released.
pub type BioComplete = Box<dyn FnOnce(BioResult, Bio) + Send + 'static>;

/// Block I/O request.
///
/// A Bio represents a single block I/O operation. It contains:
/// - The operation type (read/write/flush/discard)
/// - The starting sector (LBA)
/// - Scatter-gather list of buffers
/// - Optional completion callback for async operations
/// - Optional security tag for LSM integration
pub struct Bio {
    /// Unique BIO ID for tracking.
    pub id: u64,
    /// Operation type.
    pub op: BioOp,
    /// Starting sector (logical block address).
    pub sector: u64,
    /// Number of sectors (used for Discard operations).
    /// For Read/Write, this is derived from vecs.
    pub num_sectors: u64,
    /// Scatter-gather buffer list.
    vecs: AdmittedVec<BioVec>,
    /// Completion callback (called when I/O finishes).
    completion: Option<BioComplete>,
    /// Optional in-flight partition admission guard pinned until `Bio::complete()`
    /// runs (or the BIO drops), ensuring asynchronous drivers cannot allow
    /// partition retirement before I/O completes (zero heap allocation).
    pub(crate) part_io_guard: Option<crate::partition::PartitionIoGuard>,
    /// Security context for LSM.
    pub sec_tag: Option<SecurityTag>,
    /// Device-private data (e.g., virtio descriptor index).
    pub private: u64,
    /// Timestamp when BIO was created (for latency tracking).
    pub timestamp: u64,
}

// Global BIO ID counter
static BIO_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

impl Bio {
    /// Create a new BIO for the given operation and starting sector.
    ///
    /// Use fetch_update + checked_add to prevent ID wrapping on u64
    /// overflow, following the R105-5 pattern.
    pub fn new(op: BioOp, sector: u64) -> Result<Self, BlockError> {
        let id = BIO_ID_COUNTER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| BlockError::NoMem)?;

        Ok(Self {
            id,
            op,
            sector,
            num_sectors: 0,
            vecs: AdmittedVec::new(HeapClass::Device),
            completion: None,
            part_io_guard: None,
            sec_tag: None,
            private: 0,
            timestamp: 0, // Will be set by request queue
        })
    }

    /// Create a new Discard BIO with explicit sector count.
    pub fn new_discard(sector: u64, num_sectors: u64) -> Result<Self, BlockError> {
        let id = BIO_ID_COUNTER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| BlockError::NoMem)?;

        Ok(Self {
            id,
            op: BioOp::Discard,
            sector,
            num_sectors,
            vecs: AdmittedVec::new(HeapClass::Device),
            completion: None,
            part_io_guard: None,
            sec_tag: None,
            private: 0,
            timestamp: 0,
        })
    }

    /// Set the completion callback.
    pub fn with_completion(mut self, cb: BioComplete) -> Self {
        self.completion = Some(cb);
        self
    }

    /// Set the security tag.
    pub fn with_security_tag(mut self, tag: SecurityTag) -> Self {
        self.sec_tag = Some(tag);
        self
    }

    /// Add owned storage without allowing payload/count bounds to be bypassed.
    pub fn push_vec(&mut self, bv: BioVec) -> Result<(), BlockError> {
        if self.vecs.len() >= MAX_BIO_VECS
            || self
                .total_len()
                .checked_add(bv.len())
                .filter(|len| *len <= MAX_BIO_BYTES)
                .is_none()
        {
            return Err(BlockError::TooLarge);
        }
        self.vecs.try_push(bv).map_err(|_| BlockError::NoMem)
    }

    pub fn vectors(&self) -> &[BioVec] {
        self.vecs.as_slice()
    }

    pub fn vector_mut(&mut self, index: usize) -> Option<&mut [u8]> {
        self.vecs.get_mut(index).map(BioVec::as_mut_slice)
    }

    /// Private bounded vectors make the total infallible and nonoverflowing.
    pub fn total_len(&self) -> usize {
        self.vecs.iter().map(BioVec::len).sum()
    }

    pub fn total_sectors(&self, sector_size: u32) -> Result<u64, BlockError> {
        if sector_size == 0 || self.total_len() % sector_size as usize != 0 {
            return Err(BlockError::Invalid);
        }
        Ok((self.total_len() / sector_size as usize) as u64)
    }

    /// Validate the BIO against device constraints.
    ///
    /// # Arguments
    /// * `sector_size` - Device sector size in bytes
    /// * `max_sectors` - Maximum sectors per BIO
    /// * `device_capacity` - Total device capacity in sectors (for bounds check)
    pub fn validate(
        &self,
        sector_size: u32,
        max_sectors: u32,
        device_capacity: u64,
    ) -> Result<(), BlockError> {
        let geometry = BlockGeometry::from_logical(sector_size, device_capacity)?;
        if self.op == BioOp::Flush {
            return if self.vecs.is_empty() && self.num_sectors == 0 {
                Ok(())
            } else {
                Err(BlockError::Invalid)
            };
        }
        if self.op == BioOp::Discard {
            if !self.vecs.is_empty() || self.num_sectors == 0 {
                return Err(BlockError::Invalid);
            }
            if self.num_sectors > u64::from(max_sectors) {
                return Err(BlockError::TooLarge);
            }
            let end = self
                .sector
                .checked_add(self.num_sectors)
                .ok_or(BlockError::Invalid)?;
            return if end <= geometry.capacity_sectors() {
                Ok(())
            } else {
                Err(BlockError::Invalid)
            };
        }
        if self.num_sectors != 0
            || self.vecs.is_empty()
            || self
                .vecs
                .iter()
                .any(|v| v.is_empty() || !v.is_aligned(sector_size))
        {
            return Err(BlockError::Invalid);
        }
        if self.total_sectors(sector_size)? > u64::from(max_sectors) {
            return Err(BlockError::TooLarge);
        }
        geometry
            .request_start(self.sector, self.total_len())
            .map(|_| ())
    }

    /// Transfer this completed request to its callback after driver locks drop.
    /// Unsubmitted BIO drop does not invoke completion.
    pub fn complete(mut self, result: BioResult) {
        drop(self.part_io_guard.take());
        if let Some(cb) = self.completion.take() {
            cb(result, self);
        }
    }

    /// Check if this is a read operation.
    #[inline]
    pub fn is_read(&self) -> bool {
        self.op == BioOp::Read
    }

    /// Check if this is a write operation.
    #[inline]
    pub fn is_write(&self) -> bool {
        self.op == BioOp::Write
    }
}

// ============================================================================
// Deferred Async BIO Completion Queue & Multi-BIO Completion Chain
// ============================================================================

/// Fixed-capacity IRQ-safe ring for deferred BIO completions drained by
/// `SoftirqVec::Block`. Zero heap allocation in completion/IRQ context.
const ASYNC_BIO_COMPLETION_RING_CAP: usize = 256;
const ASYNC_BIO_DRAIN_BATCH_CAP: usize = 32;

struct AsyncBioCompletionRing {
    slots: [Option<(Bio, BioResult)>; ASYNC_BIO_COMPLETION_RING_CAP],
    head: usize,
    tail: usize,
    len: usize,
}

impl AsyncBioCompletionRing {
    const fn new() -> Self {
        Self {
            slots: [const { None }; ASYNC_BIO_COMPLETION_RING_CAP],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    fn push(&mut self, item: (Bio, BioResult)) -> Result<(), (Bio, BioResult)> {
        if self.len >= ASYNC_BIO_COMPLETION_RING_CAP {
            return Err(item);
        }
        self.slots[self.tail] = Some(item);
        self.tail = (self.tail + 1) % ASYNC_BIO_COMPLETION_RING_CAP;
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<(Bio, BioResult)> {
        if self.len == 0 {
            return None;
        }
        let item = self.slots[self.head].take();
        self.head = (self.head + 1) % ASYNC_BIO_COMPLETION_RING_CAP;
        self.len -= 1;
        item
    }
}

static ASYNC_BIO_COMPLETIONS: Mutex<AsyncBioCompletionRing> =
    Mutex::new(AsyncBioCompletionRing::new());

/// Guard every access to `ASYNC_BIO_COMPLETIONS` with local IRQ masking so a
/// hard IRQ calling `complete_bio_async` cannot deadlock on a same-CPU
/// process-context waiter inside `drain_async_bio_completions`.
#[inline]
fn with_completion_ring_irq_saved<R>(f: impl FnOnce(&mut AsyncBioCompletionRing) -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let mut ring = ASYNC_BIO_COMPLETIONS.lock();
            f(&mut ring)
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        let mut ring = ASYNC_BIO_COMPLETIONS.lock();
        f(&mut ring)
    }
}
static ASYNC_BIO_PENDING: AtomicUsize = AtomicUsize::new(0);
static BLOCK_SOFTIRQ_RAISER: AtomicUsize = AtomicUsize::new(0);
static DM_WAIT_YIELD: AtomicUsize = AtomicUsize::new(0);
static ASYNC_BIO_SUBMITTED_TOTAL: AtomicU64 = AtomicU64::new(0);
static ASYNC_BIO_COMPLETED_TOTAL: AtomicU64 = AtomicU64::new(0);
static ASYNC_BIO_DEFERRED_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static ASYNC_BIO_DEFERRED_DRAINED: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for asynchronous BIO chains and softirq completions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockAsyncStats {
    pub chain_bios_submitted: u64,
    pub chain_bios_completed: u64,
    pub deferred_enqueued: u64,
    pub deferred_drained: u64,
    pub deferred_pending: usize,
}

/// Snapshot async BIO completion telemetry.
#[inline]
pub fn async_bio_stats() -> BlockAsyncStats {
    BlockAsyncStats {
        chain_bios_submitted: ASYNC_BIO_SUBMITTED_TOTAL.load(Ordering::Relaxed),
        chain_bios_completed: ASYNC_BIO_COMPLETED_TOTAL.load(Ordering::Relaxed),
        deferred_enqueued: ASYNC_BIO_DEFERRED_ENQUEUED.load(Ordering::Relaxed),
        deferred_drained: ASYNC_BIO_DEFERRED_DRAINED.load(Ordering::Relaxed),
        deferred_pending: ASYNC_BIO_PENDING.load(Ordering::Acquire),
    }
}

/// Register the `SoftirqVec::Block` raiser callback invoked whenever a BIO
/// completion is deferred via [`complete_bio_async`].
pub fn register_block_softirq_raiser(raiser: fn()) {
    BLOCK_SOFTIRQ_RAISER.store(raiser as usize, Ordering::Release);
}

/// Register the scheduler-aware yield callback invoked by Device Mapper drain
/// and live-reload admission loops so non-preemptible kernel CPUs never
/// livelock when a yielding backing filesystem shares the same CPU.
pub fn register_dm_wait_yield(yield_fn: fn()) {
    DM_WAIT_YIELD.store(yield_fn as usize, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn swap_dm_wait_yield_for_test(raw_fn: usize) -> usize {
    DM_WAIT_YIELD.swap(raw_fn, Ordering::AcqRel)
}

#[inline]
pub(crate) fn dm_wait_yield() {
    let raw = DM_WAIT_YIELD.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Registered exclusively via `register_dm_wait_yield(fn())` (or restored by tests).
        let yield_fn: fn() = unsafe { core::mem::transmute(raw) };
        yield_fn();
    } else {
        #[cfg(test)]
        {
            extern crate std;
            std::thread::yield_now();
        }
        #[cfg(not(test))]
        {
            core::hint::spin_loop();
        }
    }
}

#[inline]
fn raise_block_softirq() {
    let raw = BLOCK_SOFTIRQ_RAISER.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Registered exclusively via `register_block_softirq_raiser(fn())`.
        let raiser: fn() = unsafe { core::mem::transmute(raw) };
        raiser();
    }
}

/// Number of completed BIOs currently queued for `SoftirqVec::Block` drain.
#[inline]
pub fn pending_async_bio_completions() -> usize {
    ASYNC_BIO_PENDING.load(Ordering::Acquire)
}

/// Static overflow reserve used exclusively when `complete_bio_async` is
/// called from hard-IRQ context (`IF == 0`) and the primary ring is full,
/// ensuring zero heap deallocation inside hard-IRQ context.
static ASYNC_BIO_IRQ_OVERFLOW: Mutex<AsyncBioCompletionRing> =
    Mutex::new(AsyncBioCompletionRing::new());

/// Enqueue a completed BIO for lock-free deferred completion in `SoftirqVec::Block`.
///
/// Safe to call from hard-IRQ context (zero heap allocation or deallocation).
/// In process/softirq context (`IF == 1`), falls back to inline completion if
/// the ring is full; in hard-IRQ context (`IF == 0`), spills into the static
/// overflow reserve so `Bio::drop` never invokes the global heap allocator from
/// an interrupt handler.
pub fn complete_bio_async(bio: Bio, result: BioResult) {
    let overflow = with_completion_ring_irq_saved(|ring| match ring.push((bio, result)) {
        Ok(()) => {
            ASYNC_BIO_PENDING.fetch_add(1, Ordering::AcqRel);
            ASYNC_BIO_DEFERRED_ENQUEUED.fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(item) => Some(item),
    });
    if let Some((bio, result)) = overflow {
        #[cfg(target_os = "none")]
        let in_hard_irq = !x86_64::instructions::interrupts::are_enabled();
        #[cfg(not(target_os = "none"))]
        let in_hard_irq = false;

        if in_hard_irq {
            let spilled = {
                let mut reserve = ASYNC_BIO_IRQ_OVERFLOW.lock();
                match reserve.push((bio, result)) {
                    Ok(()) => {
                        ASYNC_BIO_PENDING.fetch_add(1, Ordering::AcqRel);
                        ASYNC_BIO_DEFERRED_ENQUEUED.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                    Err(item) => Some(item),
                }
            };
            if let Some(mut item) = spilled {
                // Release any partition in-flight admission via the IRQ-safe,
                // allocation-free helper BEFORE forgetting the BIO so total
                // hard-IRQ ring saturation can never permanently pin partition
                // retirement or strand deferred loop autoclear.
                if let Some(guard) = item.0.part_io_guard.as_mut() {
                    guard.release_without_drop();
                }
                // Both 256-slot rings are completely saturated in hard-IRQ context;
                // never invoke the global heap allocator (`Drop for Bio`) with IF=0.
                core::mem::forget(item);
            }
            raise_block_softirq();
        } else {
            bio.complete(result);
        }
    } else {
        raise_block_softirq();
    }
}

/// Drain up to `budget` deferred BIO completions outside the completion ring lock.
///
/// Called from `SoftirqVec::Block` and from synchronous chain waiters.
pub fn drain_async_bio_completions(budget: usize) -> usize {
    request_wait::drain_pending_irq_io_wakes();
    if budget == 0 || ASYNC_BIO_PENDING.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut total_drained = 0usize;
    while total_drained < budget {
        let cap = (budget - total_drained).min(ASYNC_BIO_DRAIN_BATCH_CAP);
        let mut batch: [Option<(Bio, BioResult)>; ASYNC_BIO_DRAIN_BATCH_CAP] =
            [const { None }; ASYNC_BIO_DRAIN_BATCH_CAP];
        let mut count = 0usize;
        with_completion_ring_irq_saved(|ring| {
            let mut reserve = ASYNC_BIO_IRQ_OVERFLOW.lock();
            while count < cap {
                let item = ring.pop().or_else(|| reserve.pop());
                let Some(item) = item else {
                    break;
                };
                batch[count] = Some(item);
                count += 1;
            }
            ASYNC_BIO_PENDING.store(ring.len + reserve.len, Ordering::Release);
        });
        if count == 0 {
            break;
        }
        for slot in batch.iter_mut().take(count) {
            if let Some((bio, result)) = slot.take() {
                bio.complete(result);
            }
        }
        total_drained += count;
    }
    if total_drained > 0 {
        ASYNC_BIO_DEFERRED_DRAINED.fetch_add(total_drained as u64, Ordering::Relaxed);
    }
    total_drained
}

/// Terminal callback invoked once every BIO in a [`BioChain`] finishes.
pub type BioChainComplete = Box<dyn FnOnce(BioResult) + Send + 'static>;

struct BioChainState {
    /// Starts at `1` (caller submission sentinel) + 1 per in-flight sub-BIO.
    remaining: AtomicUsize,
    bytes: AtomicUsize,
    first_error: AtomicU8,
    dropped_without_complete: AtomicBool,
    completed: AtomicBool,
    on_complete: Mutex<Option<BioChainComplete>>,
    _charge: mm::HeapCharge,
}

impl BioChainState {
    #[inline]
    fn record_error(&self, err: BlockError) {
        let _ = self.first_error.compare_exchange(
            0,
            err.to_code(),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    #[inline]
    fn result_snapshot(&self) -> BioResult {
        let err_code = self.first_error.load(Ordering::Acquire);
        if let Some(err) = BlockError::from_code(err_code) {
            Err(err)
        } else if self.dropped_without_complete.load(Ordering::Acquire) {
            Err(BlockError::Io)
        } else {
            Ok(self.bytes.load(Ordering::Acquire))
        }
    }

    #[inline]
    fn with_on_complete_irq_saved<R>(
        &self,
        f: impl FnOnce(&mut Option<BioChainComplete>) -> R,
    ) -> R {
        #[cfg(target_os = "none")]
        {
            x86_64::instructions::interrupts::without_interrupts(|| {
                let mut guard = self.on_complete.lock();
                f(&mut guard)
            })
        }
        #[cfg(not(target_os = "none"))]
        {
            let mut guard = self.on_complete.lock();
            f(&mut guard)
        }
    }

    fn release_ref(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let cb = self.with_on_complete_irq_saved(|slot| {
                self.completed.store(true, Ordering::Release);
                slot.take()
            });
            if let Some(cb) = cb {
                cb(self.result_snapshot());
            }
        }
    }
}

struct ChainSubBioToken {
    state: Arc<BioChainState>,
    finished: bool,
}

impl ChainSubBioToken {
    fn finish(mut self, result: BioResult) {
        self.finished = true;
        ASYNC_BIO_COMPLETED_TOTAL.fetch_add(1, Ordering::Relaxed);
        match result {
            Ok(n) => {
                self.state.bytes.fetch_add(n, Ordering::AcqRel);
            }
            Err(err) => {
                self.state.record_error(err);
            }
        }
        self.state.release_ref();
    }
}

impl Drop for ChainSubBioToken {
    fn drop(&mut self) {
        if !self.finished {
            ASYNC_BIO_COMPLETED_TOTAL.fetch_add(1, Ordering::Relaxed);
            self.state
                .dropped_without_complete
                .store(true, Ordering::Release);
            self.state.release_ref();
        }
    }
}

/// Asynchronous multi-BIO completion aggregator (Linux `bio_chain` model).
///
/// Fans out multiple [`Bio`] requests across a [`BlockDevice`], runs each
/// sub-BIO's completion callback before decrementing the chain counter, latches
/// the first [`BlockError`], and signals completion (via callback or waiter)
/// once both all sub-BIOs and the caller's submission pass finish.
pub struct BioChain {
    state: Arc<BioChainState>,
    sentinel_released: AtomicBool,
}

impl BioChain {
    /// Construct a fallibly heap-admitted BIO completion chain.
    pub fn try_new() -> Result<Self, BlockError> {
        let bytes = mm::arc_charge_bytes::<BioChainState>().map_err(|_| BlockError::NoMem)?;
        let reservation =
            mm::try_reserve_heap(HeapClass::BlockingIo, bytes).map_err(|_| BlockError::NoMem)?;
        let charge = reservation.commit().map_err(|_| BlockError::NoMem)?;
        let state = Arc::try_new(BioChainState {
            remaining: AtomicUsize::new(1),
            bytes: AtomicUsize::new(0),
            first_error: AtomicU8::new(0),
            dropped_without_complete: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            on_complete: Mutex::new(None),
            _charge: charge,
        })
        .map_err(|_| BlockError::NoMem)?;
        Ok(Self {
            state,
            sentinel_released: AtomicBool::new(false),
        })
    }

    /// Install an optional terminal callback invoked once all chained BIOs
    /// finish and [`Self::finish`] has been called. If the chain has already
    /// completed, invokes `cb` immediately outside the lock.
    pub fn set_completion(&self, cb: BioChainComplete) {
        let immediate = self.state.with_on_complete_irq_saved(|slot| {
            if self.state.completed.load(Ordering::Acquire) {
                Some(cb)
            } else {
                *slot = Some(cb);
                None
            }
        });
        if let Some(cb) = immediate {
            cb(self.state.result_snapshot());
        }
    }

    /// Attach `bio` to this chain and submit it asynchronously to `dev`.
    ///
    /// Any existing completion callback on `bio` runs BEFORE the chain counter
    /// decrements, guaranteeing per-segment buffer copies are visible before
    /// [`Self::finish_and_wait`] or the chain callback observes completion.
    pub fn submit_bio(&self, dev: &dyn BlockDevice, mut bio: Bio) -> Result<(), BlockError> {
        let inner_cb = bio.completion.take();
        self.state.remaining.fetch_add(1, Ordering::AcqRel);
        let token = ChainSubBioToken {
            state: Arc::clone(&self.state),
            finished: false,
        };
        let wrapper = Box::try_new(move |res: BioResult, bio: Bio| {
            if let Some(cb) = inner_cb {
                cb(res, bio);
            }
            token.finish(res);
        });
        let wrapper = match wrapper {
            Ok(cb) => cb,
            Err(_) => {
                self.state.record_error(BlockError::NoMem);
                return Err(BlockError::NoMem);
            }
        };
        bio.completion = Some(wrapper);
        ASYNC_BIO_SUBMITTED_TOTAL.fetch_add(1, Ordering::Relaxed);
        let res = dev.submit_bio(bio);
        if let Err(err) = res {
            self.state.record_error(err);
        }
        res
    }

    /// Release the caller's submission sentinel so the chain can complete once
    /// all submitted sub-BIOs finish. Idempotent.
    pub fn finish(&self) {
        if !self.sentinel_released.swap(true, Ordering::AcqRel) {
            self.state.release_ref();
        }
    }

    /// Return `true` if every submitted sub-BIO and [`Self::finish`] have completed.
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.state.completed.load(Ordering::Acquire)
    }

    /// Finish submission and wait until all chained BIOs complete, draining
    /// any deferred `SoftirqVec::Block` completions along the way.
    pub fn finish_and_wait(&self) -> BioResult {
        self.finish();
        while !self.state.completed.load(Ordering::Acquire) {
            if drain_async_bio_completions(16) == 0 {
                core::hint::spin_loop();
            }
        }
        self.state.result_snapshot()
    }
}

impl Drop for BioChain {
    fn drop(&mut self) {
        self.finish();
    }
}

impl fmt::Debug for Bio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bio")
            .field("id", &self.id)
            .field("op", &self.op)
            .field("sector", &self.sector)
            .field("vecs", &self.vecs.len())
            .field("total_len", &self.total_len())
            .field("has_completion", &self.completion.is_some())
            .field("sec_tag", &self.sec_tag)
            .finish()
    }
}

// ============================================================================
// Block Device Trait
// ============================================================================

/// What a successful [`BlockDevice::flush`] proves about completed writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurabilityGuarantee {
    /// `flush` issues a real device cache barrier.
    FlushBarrier,
    /// The device guarantees completed writes are persistent.
    WriteThrough,
    /// `flush` cannot establish persistence; never report it as durable.
    Unsupported,
}

/// Block device abstraction trait.
///
/// All block device drivers must implement this trait. It provides the
/// interface for submitting I/O requests and querying device properties.
pub trait BlockDevice: Send + Sync {
    /// Get the device name (e.g., "vda", "sda").
    fn name(&self) -> &str;

    /// Get the logical sector size in bytes.
    fn sector_size(&self) -> u32 {
        DEFAULT_SECTOR_SIZE
    }

    /// Physical block size in bytes. Devices without separate topology
    /// information report their logical sector size.
    fn physical_block_size(&self) -> u32 {
        self.sector_size()
    }

    /// Get the maximum sectors per BIO for this device.
    fn max_sectors_per_bio(&self) -> u32 {
        MAX_BIO_SECTORS
    }

    /// Total capacity in logical sectors of `sector_size()` bytes.
    fn capacity_sectors(&self) -> u64;

    /// Checked immutable geometry used by byte-oriented consumers.
    fn geometry(&self) -> Result<BlockGeometry, BlockError> {
        BlockGeometry::from_logical(self.sector_size(), self.capacity_sectors())
    }

    /// Check if the device is read-only.
    fn is_read_only(&self) -> bool {
        false
    }

    /// Linux block device major number reported in `stat(2)` and `/sys/block/<dev>/dev`.
    fn dev_major(&self) -> u32 {
        BLOCK_DEV_MAJOR
    }

    /// Optional explicit minor number (e.g. `N` for `/dev/loopN` or `/dev/dm-N`). When `None`,
    /// consumers use the registry-assigned minor.
    fn dev_minor_override(&self) -> Option<u32> {
        None
    }

    /// Downcast helper for device-mapper cycle detection across stacked `DmDevice` targets.
    fn as_dm_device(&self) -> Option<&crate::dm::DmDevice> {
        None
    }

    /// Downcast helper for partition holder tracking and retirement during live `BLKRRPART`.
    fn as_partition_device(&self) -> Option<&crate::partition::PartitionBlockDevice> {
        None
    }

    /// Acquire a binding-lifetime lease while a Device Mapper table references
    /// this backing device. Default no-op; implemented by loop devices so direct
    /// Rust DM publication cannot race whole-loop detachment or rebinding.
    fn try_acquire_dm_backing_lease(&self) -> Result<(), BlockError> {
        Ok(())
    }

    /// Release a binding-lifetime lease acquired via [`Self::try_acquire_dm_backing_lease`].
    fn release_dm_backing_lease(&self) {}

    /// Parent whole-disk name if this device is a partition (e.g. `"vda"` for `"vda1"`).
    fn parent_name(&self) -> Option<&str> {
        None
    }

    /// 1-based partition number if this device is a partition.
    fn partition_number(&self) -> Option<u32> {
        None
    }

    /// Starting logical sector (LBA) on the parent device if this device is a partition.
    fn partition_start_lba(&self) -> Option<u64> {
        None
    }

    /// Raw 16-byte GPT unique partition GUID if this device is a GPT partition.
    fn partition_uuid(&self) -> Option<[u8; 16]> {
        None
    }

    /// Submit a BIO for asynchronous processing.
    ///
    /// Implementations may complete synchronously. Every terminal path calls
    /// `bio.complete(result)` exactly once after releasing driver locks. A driver
    /// must retire DMA or keep it pinned without caller access before completion.
    fn submit_bio(&self, bio: Bio) -> Result<(), BlockError>;

    /// Synchronously read sectors from the device.
    ///
    /// This is a convenience method that creates a BIO and waits for completion.
    /// Not all devices support synchronous I/O.
    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let _ = (sector, buf);
        Err(BlockError::NotSupported)
    }

    /// Synchronously write sectors to the device.
    ///
    /// This is a convenience method that creates a BIO and waits for completion.
    /// Not all devices support synchronous I/O.
    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let _ = (sector, buf);
        Err(BlockError::NotSupported)
    }

    /// Optional atomic byte-addressed read for devices whose geometry or table
    /// mapping can change dynamically (e.g., device-mapper).
    fn read_bytes_at(&self, _offset: u64, _buf: &mut [u8]) -> Option<Result<usize, BlockError>> {
        None
    }

    /// Optional atomic byte-addressed write (including partial-sector RMW) for
    /// devices whose geometry or table mapping can change dynamically.
    fn write_bytes_at(&self, _offset: u64, _data: &[u8]) -> Option<Result<usize, BlockError>> {
        None
    }

    /// Synchronously submit multiple independent write requests that may
    /// complete in any order before a subsequent flush barrier.
    ///
    /// Returning `Err(BlockError::NoMem)` or `Err(BlockError::Busy)` guarantees
    /// that ZERO requests in the batch were submitted to the device; if a later
    /// request hits `NoMem` or `Busy` after an earlier request already ran, it
    /// is converted to `BlockError::Io`.
    ///
    /// Defaults to sequential `write_sync` calls so devices without batch
    /// pipelining preserve exact semantics.
    fn write_batch_sync(&self, writes: &[(u64, &[u8])]) -> Result<(), BlockError> {
        for (idx, &(sector, buf)) in writes.iter().enumerate() {
            let written = match self.write_sync(sector, buf) {
                Ok(written) => written,
                Err(BlockError::NoMem | BlockError::Busy) if idx > 0 => return Err(BlockError::Io),
                Err(e) => return Err(e),
            };
            if written != buf.len() {
                return Err(BlockError::Io);
            }
        }
        Ok(())
    }

    /// Synchronously read sectors from the device, allowing the underlying
    /// driver to park on its interrupt-driven wait channel when the caller
    /// holds NO spinlocks and kernel preemption/interrupts are enabled.
    ///
    /// Callers holding any spinlock MUST call [`Self::read_sync`] instead.
    fn read_sync_sleepable(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        self.read_sync(sector, buf)
    }

    /// Synchronously write sectors to the device, allowing the underlying
    /// driver to park on its interrupt-driven wait channel when the caller
    /// holds NO spinlocks and kernel preemption/interrupts are enabled.
    ///
    /// Callers holding any spinlock MUST call [`Self::write_sync`] instead.
    fn write_sync_sleepable(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        self.write_sync(sector, buf)
    }

    /// Flush the device write cache.
    fn flush(&self) -> Result<(), BlockError> {
        Err(BlockError::NotSupported)
    }

    /// Flush the device write cache, allowing the underlying driver to park
    /// on its interrupt-driven wait channel when the caller holds NO spinlocks
    /// and kernel preemption/interrupts are enabled.
    ///
    /// Callers holding any spinlock MUST call [`Self::flush`] instead.
    fn flush_sleepable(&self) -> Result<(), BlockError> {
        self.flush()
    }

    /// The persistence guarantee behind `flush`. Unknown devices fail closed.
    fn durability(&self) -> DurabilityGuarantee {
        DurabilityGuarantee::Unsupported
    }

    /// Whether this device benefits from coalescing contiguous multi-block
    /// writes into one `write_sync` call and exposes a single-owner stable
    /// block store suitable for write-through metadata read caching.
    ///
    /// Defaults to `false` so fault-injection and synthetic test doubles retain
    /// exact per-block read/write boundaries.
    fn supports_coalesced_write(&self) -> bool {
        false
    }

    /// Quiesce a newly probed device whose publication transaction failed.
    ///
    /// The caller must invoke this only before the device becomes reachable by
    /// I/O clients. DMA-capable implementations must prove that the device can
    /// no longer access owned buffers before returning `Ok(())`. Returning an
    /// error requests quarantine: the caller must retain the final `Arc` and
    /// all DMA ownership rather than releasing potentially live memory.
    fn rollback_unpublished(&self) -> Result<(), BlockError> {
        Ok(())
    }

    /// Finalize auxiliary driver-owned MMIO mappings (e.g., dedicated MSI-X
    /// tables) once kernel publication commits.
    fn commit_published(&self) {}
}

// ============================================================================
// Request Queue
// ============================================================================

/// Per-device request queue with FIFO scheduling.
///
/// The request queue provides:
/// - Thread-safe BIO enqueueing
/// - FIFO scheduling (simple but fair)
/// - Optional request merging (future enhancement)
/// - Back-pressure through queue depth limits
///
/// # Completion Semantics
///
/// On enqueue failure, the BIO's completion callback is automatically invoked
/// with the error. Pop transfers completion responsibility to the consumer;
/// dropping the queue completes remaining requests with `Offline`.
pub struct RequestQueue {
    /// Queued BIOs waiting for processing (VecDeque for O(1) pop).
    queue: Mutex<AdmittedDeque<Bio>>,
    /// Maximum queue depth.
    max_depth: usize,
    /// Sector size for validation.
    sector_size: u32,
    /// Maximum sectors per BIO.
    max_sectors: u32,
    /// Device capacity in sectors (for bounds checking).
    device_capacity: u64,
    /// Statistics: total BIOs submitted.
    stats_submitted: AtomicU64,
    /// Statistics: total BIOs completed.
    stats_completed: AtomicU64,
    /// Statistics: total bytes transferred.
    stats_bytes: AtomicU64,
    /// Statistics: total BIOs rejected.
    stats_rejected: AtomicU64,
}

impl RequestQueue {
    /// Create a new request queue with the given parameters.
    pub fn new(
        sector_size: u32,
        max_sectors: u32,
        max_depth: usize,
        device_capacity: u64,
    ) -> Result<Self, BlockError> {
        BlockGeometry::from_logical(sector_size, device_capacity)?;
        let mut queue = AdmittedDeque::new(HeapClass::Device);
        queue
            .try_reserve_exact(max_depth)
            .map_err(|_| BlockError::NoMem)?;
        Ok(Self {
            queue: Mutex::new(queue),
            max_depth,
            sector_size,
            max_sectors,
            device_capacity,
            stats_submitted: AtomicU64::new(0),
            stats_completed: AtomicU64::new(0),
            stats_bytes: AtomicU64::new(0),
            stats_rejected: AtomicU64::new(0),
        })
    }

    /// Enqueue a BIO for processing.
    ///
    /// On failure, the BIO's completion callback is invoked with the error.
    /// Returns `Err(BlockError::Busy)` if the queue is full.
    pub fn enqueue(&self, bio: Bio) -> Result<(), BlockError> {
        // Validate the BIO first
        if let Err(e) = bio.validate(self.sector_size, self.max_sectors, self.device_capacity) {
            self.stats_rejected.fetch_add(1, Ordering::Relaxed);
            // Invoke completion with error so caller doesn't hang
            bio.complete(Err(e));
            return Err(e);
        }

        let mut q = self.queue.lock();
        if q.len() >= self.max_depth {
            self.stats_rejected.fetch_add(1, Ordering::Relaxed);
            // Invoke completion with error so caller doesn't hang
            drop(q);
            bio.complete(Err(BlockError::Busy));
            return Err(BlockError::Busy);
        }

        if let Err(bio) = q.push_back_reserved(bio) {
            drop(q);
            self.stats_rejected.fetch_add(1, Ordering::Relaxed);
            bio.complete(Err(BlockError::NoMem));
            return Err(BlockError::NoMem);
        }
        self.stats_submitted.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Pop the next BIO from the queue (FIFO order, O(1)).
    pub fn pop(&self) -> Option<Bio> {
        self.queue.lock().pop_front_retaining_capacity()
    }

    /// Get the current queue depth.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.lock().len()
    }

    /// Check if the queue is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Check if the queue is full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() >= self.max_depth
    }

    /// Record a completed BIO (for statistics).
    pub fn record_completion(&self, bytes: usize) {
        self.stats_completed.fetch_add(1, Ordering::Relaxed);
        self.stats_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Get queue statistics.
    pub fn stats(&self) -> RequestQueueStats {
        RequestQueueStats {
            submitted: self.stats_submitted.load(Ordering::Relaxed),
            completed: self.stats_completed.load(Ordering::Relaxed),
            rejected: self.stats_rejected.load(Ordering::Relaxed),
            bytes_transferred: self.stats_bytes.load(Ordering::Relaxed),
            current_depth: self.len(),
            max_depth: self.max_depth,
        }
    }
}

impl Drop for RequestQueue {
    fn drop(&mut self) {
        // Exclusive ownership: no mutex guard or queue lock crosses callbacks.
        while let Some(bio) = self.queue.get_mut().pop_front_retaining_capacity() {
            bio.complete(Err(BlockError::Offline));
        }
    }
}

/// Request queue statistics.
#[derive(Debug, Clone, Copy)]
pub struct RequestQueueStats {
    /// Total BIOs submitted successfully.
    pub submitted: u64,
    /// Total BIOs completed.
    pub completed: u64,
    /// Total BIOs rejected (validation failed or queue full).
    pub rejected: u64,
    /// Total bytes transferred.
    pub bytes_transferred: u64,
    /// Current queue depth.
    pub current_depth: usize,
    /// Maximum queue depth.
    pub max_depth: usize,
}

// ============================================================================
// Block Device Registry
// ============================================================================

/// Registered block device entry.
struct RegisteredDevice {
    /// Device instance.
    device: Arc<dyn BlockDevice>,
    /// Minor device number.
    minor: u32,
}

/// Saved registry entries returned by [`replace_devices`] for lossless rollback.
pub struct ReplacedBlockDevices {
    entries: Vec<(usize, RegisteredDevice)>,
}

/// Global block device registry.
///
/// Provides device registration, lookup by name/minor number,
/// and integration with devfs.
pub struct BlockDeviceRegistry {
    /// Registered devices. Fixed storage makes publication allocation-free;
    /// device names remain owned by the device itself.
    devices: RwLock<[Option<RegisteredDevice>; MAX_BLOCK_DEVICES]>,
    /// Next minor number to assign.
    next_minor: AtomicU64,
}

impl BlockDeviceRegistry {
    /// Create a new registry.
    pub const fn new() -> Self {
        Self {
            devices: RwLock::new([const { None }; MAX_BLOCK_DEVICES]),
            next_minor: AtomicU64::new(0),
        }
    }

    /// Register a new block device.
    ///
    /// Returns the assigned minor number on success.
    pub fn register(&self, device: Arc<dyn BlockDevice>) -> Result<u32, BlockError> {
        // Fixed slots and device-owned names make the complete
        // registry mutation allocation-free after DRIVER_OK.
        let mut devices = self.devices.write();

        // Check for duplicate name
        if devices
            .iter()
            .flatten()
            .any(|registered| registered.device.name() == device.name())
        {
            return Err(BlockError::Invalid);
        }

        let slot = devices
            .iter()
            .position(Option::is_none)
            .ok_or(BlockError::NoMem)?;

        let minor = self.allocate_unique_minor(
            &devices[..],
            &[],
            &[],
            device.dev_major(),
            device.dev_minor_override(),
        )?;

        devices[slot] = Some(RegisteredDevice { device, minor });

        Ok(minor)
    }

    /// Allocate a monotonically increasing minor number for `(major, explicit_minor)`,
    /// rejecting collisions on explicit overrides and skipping over minors already
    /// reserved by explicit overrides when auto-assigning.
    fn allocate_unique_minor(
        &self,
        devices: &[Option<RegisteredDevice>],
        remove_names: &[&str],
        planned: &[(u32, u32)],
        major: u32,
        explicit_minor: Option<u32>,
    ) -> Result<u32, BlockError> {
        let collides = |candidate_minor: u32| -> bool {
            planned.contains(&(major, candidate_minor))
                || devices.iter().flatten().any(|reg| {
                    !remove_names.contains(&reg.device.name())
                        && reg.device.dev_major() == major
                        && reg.device.dev_minor_override().unwrap_or(reg.minor) == candidate_minor
                })
        };

        if let Some(explicit) = explicit_minor {
            if collides(explicit) {
                return Err(BlockError::Invalid);
            }
            let minor = self
                .next_minor
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| {
                    (id <= u32::MAX as u64).then(|| id + 1)
                })
                .map_err(|_| BlockError::NoMem)?;
            return u32::try_from(minor).map_err(|_| BlockError::NoMem);
        }

        // Auto-assigned minor: skip past any minor already claimed by an explicit
        // override on the same major (bounded by MAX_BLOCK_DEVICES + 1).
        for _ in 0..=MAX_BLOCK_DEVICES {
            let minor = self
                .next_minor
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| {
                    (id <= u32::MAX as u64).then(|| id + 1)
                })
                .map_err(|_| BlockError::NoMem)?;
            let minor = u32::try_from(minor).map_err(|_| BlockError::NoMem)?;
            if !collides(minor) {
                return Ok(minor);
            }
        }
        Err(BlockError::NoMem)
    }

    /// Atomically replace `remove_names` with `add_devices` under a single
    /// registry write lock so concurrent device creation cannot steal freed
    /// slots or collide during live `BLKRRPART` updates.
    ///
    /// Returns the removed entries with their original slots and minors so
    /// [`Self::restore_devices`] can roll back losslessly if `devfs` fails.
    pub fn replace_devices(
        &self,
        remove_names: &[&str],
        add_devices: &[Arc<dyn BlockDevice>],
    ) -> Result<ReplacedBlockDevices, BlockError> {
        let mut backup: Vec<(usize, RegisteredDevice)> = Vec::new();
        backup
            .try_reserve_exact(remove_names.len())
            .map_err(|_| BlockError::NoMem)?;
        let mut minors: Vec<u32> = Vec::new();
        minors
            .try_reserve_exact(add_devices.len())
            .map_err(|_| BlockError::NoMem)?;
        let mut planned_rdevs: Vec<(u32, u32)> = Vec::new();
        planned_rdevs
            .try_reserve_exact(add_devices.len())
            .map_err(|_| BlockError::NoMem)?;

        let mut devices = self.devices.write();

        // Check duplicate names among `add_devices` and collisions with surviving entries.
        for (i, dev) in add_devices.iter().enumerate() {
            let name = dev.name();
            if add_devices[..i].iter().any(|prev| prev.name() == name) {
                return Err(BlockError::Invalid);
            }
            if devices
                .iter()
                .flatten()
                .any(|reg| reg.device.name() == name && !remove_names.contains(&reg.device.name()))
            {
                return Err(BlockError::Invalid);
            }
        }

        let mut free_slots = 0usize;
        let mut removing_slots = 0usize;
        for slot in devices.iter() {
            match slot {
                None => free_slots += 1,
                Some(reg) if remove_names.contains(&reg.device.name()) => removing_slots += 1,
                Some(_) => {}
            }
        }
        if free_slots + removing_slots < add_devices.len() {
            return Err(BlockError::NoMem);
        }

        // Pre-allocate collision-free minor numbers atomically before mutating any slot.
        for dev in add_devices {
            let major = dev.dev_major();
            let explicit = dev.dev_minor_override();
            let minor = self.allocate_unique_minor(
                &devices[..],
                remove_names,
                &planned_rdevs,
                major,
                explicit,
            )?;
            let effective_minor = explicit.unwrap_or(minor);
            // lint-fallible: PREALLOCATED(try_reserve_exact(add_devices.len()) above)
            planned_rdevs.push((major, effective_minor));
            // lint-fallible: PREALLOCATED(try_reserve_exact(add_devices.len()) above)
            minors.push(minor);
        }

        // Remove old entries, capturing original slot index and minor.
        for (idx, slot) in devices.iter_mut().enumerate() {
            if let Some(reg) = slot.as_ref() {
                if remove_names.contains(&reg.device.name()) {
                    if let Some(taken) = slot.take() {
                        // lint-fallible: PREALLOCATED(try_reserve_exact(remove_names.len()) above)
                        backup.push((idx, taken));
                    }
                }
            }
        }

        // Insert replacement entries into available slots.
        let mut minor_iter = minors.into_iter();
        for dev in add_devices {
            let minor = minor_iter.next().ok_or(BlockError::NoMem)?;
            let empty_slot = devices
                .iter_mut()
                .find(|s| s.is_none())
                .ok_or(BlockError::NoMem)?;
            *empty_slot = Some(RegisteredDevice {
                device: Arc::clone(dev),
                minor,
            });
        }

        Ok(ReplacedBlockDevices { entries: backup })
    }

    /// Losslessly roll back a [`Self::replace_devices`] call under a single
    /// registry write lock, removing `added_names` and restoring every original
    /// entry to its saved slot and minor number.
    pub fn restore_devices(&self, added_names: &[&str], backup: ReplacedBlockDevices) {
        let mut devices = self.devices.write();
        for slot in devices.iter_mut() {
            if let Some(reg) = slot.as_ref() {
                if added_names.contains(&reg.device.name()) {
                    *slot = None;
                }
            }
        }
        for (orig_idx, reg) in backup.entries {
            if orig_idx < devices.len() && devices[orig_idx].is_none() {
                devices[orig_idx] = Some(reg);
            } else if let Some(empty) = devices.iter_mut().find(|s| s.is_none()) {
                *empty = Some(reg);
            } else {
                klog!(
                    Error,
                    "[block] restore_devices: registry full; could not restore /dev/{}",
                    reg.device.name()
                );
            }
        }
    }

    /// Unregister a block device by name.
    pub fn unregister(&self, name: &str) -> Result<(), BlockError> {
        let mut devices = self.devices.write();
        let pos = devices
            .iter()
            .position(|entry| {
                entry
                    .as_ref()
                    .is_some_and(|registered| registered.device.name() == name)
            })
            .ok_or(BlockError::NotFound)?;
        devices[pos] = None;
        drop(devices);
        BLOCK_QUEUE_POLICIES.lock().retain(|p| p.name != name);
        Ok(())
    }

    /// Look up a device by name.
    pub fn get_by_name(&self, name: &str) -> Option<Arc<dyn BlockDevice>> {
        let devices = self.devices.read();
        devices
            .iter()
            .flatten()
            .find(|registered| registered.device.name() == name)
            .map(|registered| Arc::clone(&registered.device))
    }

    /// Look up a device by minor number.
    pub fn get_by_minor(&self, minor: u32) -> Option<Arc<dyn BlockDevice>> {
        let devices = self.devices.read();
        devices
            .iter()
            .flatten()
            .find(|registered| registered.minor == minor)
            .map(|registered| Arc::clone(&registered.device))
    }

    /// Look up a device by `(major, minor)` pair, honoring `dev_minor_override()`.
    pub fn get_by_major_minor(&self, major: u32, minor: u32) -> Option<Arc<dyn BlockDevice>> {
        let devices = self.devices.read();
        devices
            .iter()
            .flatten()
            .find(|registered| {
                registered.device.dev_major() == major
                    && registered
                        .device
                        .dev_minor_override()
                        .unwrap_or(registered.minor)
                        == minor
            })
            .map(|registered| Arc::clone(&registered.device))
    }

    /// Pin the first occupied slot at or after `start`, returning the next
    /// slot as a resume cookie. A scan sees live registrations. Removing an
    /// earlier device cannot shift any of the remaining slots.
    ///
    /// Only clone the reference under the registry lock. Callers can inspect
    /// device metadata and allocate after the guard has been released.
    pub fn next_device_from(&self, start: usize) -> Option<(usize, Arc<dyn BlockDevice>)> {
        let devices = self.devices.read();
        devices
            .get(start..)?
            .iter()
            .enumerate()
            .find_map(|(i, slot)| {
                let registered = slot.as_ref()?;
                Some((start + i + 1, Arc::clone(&registered.device)))
            })
    }

    /// Get list of all registered device names.
    pub fn list_devices(&self) -> Result<Vec<String>, BlockError> {
        let devices = self.devices.read();
        let mut names = Vec::new();
        let count = devices.iter().flatten().count();
        names
            .try_reserve_exact(count)
            .map_err(|_| BlockError::NoMem)?;
        for registered in devices.iter().flatten() {
            let source_name = registered.device.name();
            let mut name = String::new();
            name.try_reserve_exact(source_name.len())
                .map_err(|_| BlockError::NoMem)?;
            name.push_str(source_name);
            names.push(name);
        }
        Ok(names)
    }

    /// Look up the registered minor number for a device by name.
    pub fn get_minor_by_name(&self, name: &str) -> Option<u32> {
        let devices = self.devices.read();
        devices
            .iter()
            .flatten()
            .find(|registered| registered.device.name() == name)
            .map(|registered| registered.minor)
    }

    /// Get the number of registered devices.
    pub fn count(&self) -> usize {
        self.devices.read().iter().flatten().count()
    }
}

// Global registry instance
lazy_static::lazy_static! {
    /// Global block device registry.
    pub static ref BLOCK_REGISTRY: BlockDeviceRegistry = BlockDeviceRegistry::new();
}

// ============================================================================
// Public API
// ============================================================================

/// Register a block device.
pub fn register_device(device: Arc<dyn BlockDevice>) -> Result<u32, BlockError> {
    let geometry = device.geometry()?;
    let minor = BLOCK_REGISTRY.register(device.clone())?;
    klog!(
        Info,
        "  Block device registered: {} (minor={}, capacity={}MB)",
        device.name(),
        minor,
        geometry.capacity_bytes() / (1024 * 1024)
    );
    Ok(minor)
}

/// Atomically replace `remove_names` with `add_devices` in [`BLOCK_REGISTRY`].
pub fn replace_devices(
    remove_names: &[&str],
    add_devices: &[Arc<dyn BlockDevice>],
) -> Result<ReplacedBlockDevices, BlockError> {
    BLOCK_REGISTRY.replace_devices(remove_names, add_devices)
}

/// Losslessly roll back a [`replace_devices`] swap in [`BLOCK_REGISTRY`].
pub fn restore_devices(added_names: &[&str], backup: ReplacedBlockDevices) {
    BLOCK_REGISTRY.restore_devices(added_names, backup);
}

/// Unregister a block device.
pub fn unregister_device(name: &str) -> Result<(), BlockError> {
    BLOCK_REGISTRY.unregister(name)
}

/// Get a block device by name.
pub fn get_device(name: &str) -> Option<Arc<dyn BlockDevice>> {
    BLOCK_REGISTRY.get_by_name(name)
}

// ============================================================================
// Per-Device Block I/O Scheduler Selection (`mq-deadline` / `none`)
// ============================================================================

/// Active block I/O scheduler algorithm for a registered block device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockSchedulerKind {
    MqDeadline,
    None,
}

impl BlockSchedulerKind {
    pub const fn as_sysfs_str(self) -> &'static str {
        match self {
            Self::None => "[none]\n",
            Self::MqDeadline => "[mq-deadline] none\n",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "none" => Some(Self::None),
            "mq-deadline" => Some(Self::MqDeadline),
            _ => None,
        }
    }
}

struct DeviceQueuePolicy {
    name: String,
    scheduler: BlockSchedulerKind,
    config: mq_deadline::MqDeadlineConfig,
    nr_requests: u32,
}

static BLOCK_QUEUE_POLICIES: Mutex<Vec<DeviceQueuePolicy>> = Mutex::new(Vec::new());

/// Query the active `/sys/block/<dev>/queue/scheduler` string for `name`.
/// Block drivers currently execute direct synchronous submission (`none`).
pub fn get_device_scheduler_sysfs(name: &str) -> &'static str {
    let policies = BLOCK_QUEUE_POLICIES.lock();
    policies
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.scheduler.as_sysfs_str())
        .unwrap_or(BlockSchedulerKind::None.as_sysfs_str())
}

/// Validate `/sys/block/<dev>/queue/scheduler` selection for `name`.
/// Only `"none"` is supported on direct-submission queues; requesting an unwired
/// elevator fails honestly with `BlockError::NotSupported`.
pub fn set_device_scheduler(name: &str, sched_str: &str) -> Result<BlockSchedulerKind, BlockError> {
    if get_device(name).is_none() {
        return Err(BlockError::NotFound);
    }
    let kind = BlockSchedulerKind::parse(sched_str).ok_or(BlockError::Invalid)?;
    if kind != BlockSchedulerKind::None {
        return Err(BlockError::NotSupported);
    }
    // An absent policy already means `none`. Preserve any independent queue tunables.
    let mut policies = BLOCK_QUEUE_POLICIES.lock();
    if let Some(p) = policies.iter_mut().find(|p| p.name == name) {
        p.scheduler = kind;
    }
    Ok(kind)
}

/// Query `/sys/block/<dev>/queue/nr_requests` for `name`.
pub fn get_device_nr_requests(name: &str) -> u32 {
    let policies = BLOCK_QUEUE_POLICIES.lock();
    policies
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.nr_requests)
        .unwrap_or(128)
}

/// Query active `mq-deadline` configuration for `name`.
pub fn get_device_mq_deadline_config(name: &str) -> mq_deadline::MqDeadlineConfig {
    let policies = BLOCK_QUEUE_POLICIES.lock();
    policies
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.config)
        .unwrap_or_default()
}

/// Get a block device by minor number.
pub fn get_device_by_minor(minor: u32) -> Option<Arc<dyn BlockDevice>> {
    BLOCK_REGISTRY.get_by_minor(minor)
}

/// Get a block device by `(major, minor)` device numbers (matching devfs `rdev`).
pub fn get_device_by_major_minor(major: u32, minor: u32) -> Option<Arc<dyn BlockDevice>> {
    BLOCK_REGISTRY.get_by_major_minor(major, minor)
}

/// Get the minor number for a registered block device by name.
pub fn get_device_minor(name: &str) -> Option<u32> {
    BLOCK_REGISTRY.get_minor_by_name(name)
}

/// List all registered block devices.
pub fn list_devices() -> Result<Vec<String>, BlockError> {
    BLOCK_REGISTRY.list_devices()
}

/// A ready VirtIO block device that has not completed kernel publication.
///
/// Dropping this guard rolls back `DRIVER_OK`. If hardware quiescence cannot be
/// proven, the final Arc is deliberately quarantined so DMA-owned memory is
/// never returned to the allocator. `commit` is the only way to disarm it.
pub struct ProbedBlockDevice {
    pending: Option<(Arc<dyn BlockDevice>, &'static str)>,
    mmio_mapping: Option<BlockPciMmioMapping>,
    single_mmio: Option<MappedMmioWindow>,
}

impl ProbedBlockDevice {
    pub(crate) fn new(device: Arc<dyn BlockDevice>, name: &'static str) -> Self {
        Self {
            pending: Some((device, name)),
            mmio_mapping: None,
            single_mmio: None,
        }
    }

    fn new_pci(
        device: Arc<dyn BlockDevice>,
        name: &'static str,
        mmio_mapping: BlockPciMmioMapping,
    ) -> Self {
        Self {
            pending: Some((device, name)),
            mmio_mapping: Some(mmio_mapping),
            single_mmio: None,
        }
    }

    pub(crate) fn new_single_mmio(
        device: Arc<dyn BlockDevice>,
        name: &'static str,
        single_mmio: MappedMmioWindow,
    ) -> Self {
        Self {
            pending: Some((device, name)),
            mmio_mapping: None,
            single_mmio: Some(single_mmio),
        }
    }

    pub fn name(&self) -> &'static str {
        self.pending
            .as_ref()
            .map(|(_, name)| *name)
            .expect("probed block device already committed")
    }

    pub fn device(&self) -> Arc<dyn BlockDevice> {
        Arc::clone(
            &self
                .pending
                .as_ref()
                .expect("probed block device already committed")
                .0,
        )
    }

    /// Finish publication after every registry has committed successfully.
    pub fn commit(mut self) -> (Arc<dyn BlockDevice>, &'static str) {
        if let Some(mapping) = self.mmio_mapping.take() {
            mapping.commit();
        }
        if let Some(mut single) = self.single_mmio.take() {
            single.commit();
        }
        let (device, name) = self
            .pending
            .take()
            .expect("probed block device committed twice");
        device.commit_published();
        (device, name)
    }
}

impl Drop for ProbedBlockDevice {
    fn drop(&mut self) {
        let Some((device, name)) = self.pending.take() else {
            return;
        };

        if let Err(error) = device.rollback_unpublished() {
            #[cfg(not(test))]
            klog_force!(
                "R180-27: /dev/{} publication rollback could not prove DMA quiescence: {:?}; quarantining device ownership",
                name,
                error
            );
            #[cfg(test)]
            let _ = (name, error);
            core::mem::forget(device);
            if let Some(mapping) = self.mmio_mapping.take() {
                // Quarantine the VA reservation/mapping with the device whose
                // quiescence could not be proven. Reusing it would let a later
                // device inherit an alias still associated with failed hardware.
                mapping.quarantine();
            }
            if let Some(mut single) = self.single_mmio.take() {
                single.commit();
            }
        }
    }
}

// ============================================================================
// Initialization
// ============================================================================

/// Initialize the block layer subsystem.
pub fn init() {
    klog_always!("  Block layer initialized");
    klog_always!("    Max BIO size: {} KB", MAX_BIO_BYTES / 1024);
    klog_always!("    Default sector size: {} bytes", DEFAULT_SECTOR_SIZE);
}

// ============================================================================
// High Address MMIO Mapping
// ============================================================================

/// Base virtual address for mapping MMIO regions above 4GB.
/// This is in the kernel's higher-half address space, separate from the kernel image.
const HIGH_MMIO_VIRT_BASE: u64 = 0xffff_ffff_4000_0000;
// LEAD-KSTACK-WINDOW-1: fixed windows stay above the kernel-stack region.
const _: () = assert!(HIGH_MMIO_VIRT_BASE >= mm::KSTACK_REGION_END);

/// Maximum size of the high MMIO virtual address region (256 MB).
const HIGH_MMIO_VIRT_SIZE: u64 = 256 * 1024 * 1024;

/// Serialized VA allocator. Its guard remains held until the probed block
/// device either commits publication or rolls back, making the bump rewindable.
static HIGH_MMIO_OFFSET: Mutex<u64> = Mutex::new(0);

/// Standalone RAII MMIO mapping inside `HIGH_MMIO_VIRT_BASE` used by PCIe ECAM,
/// MSI-X tables, NVMe BAR0 and AHCI BAR5. Unmaps and rewinds the VA bump
/// allocator (when at the top) on drop unless committed.
pub(crate) struct MappedMmioWindow {
    reservation_start: u64,
    reservation_end: u64,
    virt_base: u64,
    len: usize,
    committed: bool,
}

impl MappedMmioWindow {
    #[inline]
    pub(crate) fn virt_base(&self) -> u64 {
        self.virt_base
    }

    pub(crate) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for MappedMmioWindow {
    fn drop(&mut self) {
        if self.committed || self.len == 0 {
            return;
        }
        let mut frame_allocator = mm::FrameAllocator::new();
        let unmap_res = unsafe {
            mm::unmap_mmio(
                x86_64::VirtAddr::new(self.virt_base),
                self.len,
                &mut frame_allocator,
            )
        };
        if let Err(err) = unmap_res {
            klog!(
                Error,
                "block: MMIO window rollback unmap failed at {:#x} (len={}): {:?}",
                self.virt_base,
                self.len,
                err
            );
            // Do not recycle VA space when unmap failed.
            return;
        }
        let mut offset = HIGH_MMIO_OFFSET.lock();
        if *offset == self.reservation_end {
            *offset = self.reservation_start;
        }
    }
}

/// Validate a whole, naturally aligned aperture. Require every byte so the
/// MMIO validator can neither truncate the range nor round past its end.
fn checked_mmio_aperture(phys: u64, size: u64) -> Option<mm::memory::DeviceMmioWindow> {
    mm::memory::checked_device_mmio_window(phys, size, 0, size, size, size)
}

/// Map a naturally aligned NVMe BAR0 or AHCI BAR5 prefix. Check the entire
/// page cover again here before reserving VA, independently of BAR probing.
pub(crate) fn map_single_mmio_window(
    phys: u64,
    len: usize,
) -> Result<MappedMmioWindow, BlockError> {
    let aligned_len = len
        .checked_next_multiple_of(4096)
        .ok_or(BlockError::Invalid)?;
    let window = checked_mmio_aperture(phys, aligned_len as u64).ok_or(BlockError::Invalid)?;
    map_checked_mmio_window(window)
}

/// Map the page cover returned by `checked_device_mmio_window`. A separate
/// MSI-X table may occupy a non-power-of-two subrange of its validated BAR.
fn map_checked_mmio_window(
    window: mm::memory::DeviceMmioWindow,
) -> Result<MappedMmioWindow, BlockError> {
    let aligned_len = window.map_len;
    let (reservation_start, reservation_end, virt_base) = {
        let mut offset = HIGH_MMIO_OFFSET.lock();
        let start = *offset;
        let end = start
            .checked_add(aligned_len as u64)
            .filter(|e| *e <= HIGH_MMIO_VIRT_SIZE)
            .ok_or(BlockError::NoMem)?;
        let virt = HIGH_MMIO_VIRT_BASE
            .checked_add(start)
            .ok_or(BlockError::NoMem)?;
        HIGH_MMIO_VIRT_BASE
            .checked_add(end)
            .ok_or(BlockError::NoMem)?;
        *offset = end;
        (start, end, virt)
    };

    let mut frame_allocator = mm::FrameAllocator::new();
    // SAFETY: The reservation above exclusively owns the virtual range.
    // The device window covers only pages disjoint from usable RAM.
    let map_res = unsafe {
        mm::map_mmio(
            x86_64::VirtAddr::new(virt_base),
            window.page,
            aligned_len,
            &mut frame_allocator,
        )
    };
    if map_res.is_err() {
        let mut offset = HIGH_MMIO_OFFSET.lock();
        if *offset == reservation_end {
            *offset = reservation_start;
        }
        return Err(BlockError::NoMem);
    }

    Ok(MappedMmioWindow {
        reservation_start,
        reservation_end,
        virt_base,
        len: aligned_len,
        committed: false,
    })
}

/// Probe PCIe / PCI buses for NVMe block devices (`01:08:02`).
#[inline(never)]
pub fn probe_nvme_devices(iommu_required: bool) -> Option<ProbedBlockDevice> {
    nvme::probe_nvme_device(iommu_required)
}

/// Probe PCIe / PCI buses for AHCI/SATA disk (`/dev/sd*`) and ATAPI optical (`/dev/sr*`) devices (`01:06:01`).
#[inline(never)]
pub fn probe_ahci_devices(iommu_required: bool) -> Vec<ProbedBlockDevice> {
    ahci::probe_ahci_devices(iommu_required)
}

#[derive(Clone, Copy, Debug, Default)]
struct BlockMmioWindow {
    phys: u64,
    len: usize,
}

struct BlockPciMmioMapping {
    reservation_start: u64,
    reservation_end: u64,
    phys_anchor: u64,
    virt_anchor: u64,
    windows: [BlockMmioWindow; 4],
    window_count: usize,
    virt_offset: u64,
    committed: bool,
}

impl BlockPciMmioMapping {
    fn commit(mut self) {
        self.committed = true;
    }

    /// Preserve the VA reservation and live mappings for hardware whose DMA
    /// quiescence is ambiguous.
    fn quarantine(mut self) {
        self.committed = true;
    }
}

impl Drop for BlockPciMmioMapping {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut frame_allocator = mm::FrameAllocator::new();
        for window in self.windows[..self.window_count].iter().rev() {
            let virt = self
                .virt_anchor
                .checked_add(window.phys - self.phys_anchor)
                .expect("validated virtio-blk MMIO reservation overflowed");
            unsafe {
                mm::unmap_mmio(
                    x86_64::VirtAddr::new(virt),
                    window.len,
                    &mut frame_allocator,
                )
                .unwrap_or_else(|_| panic!("RF186-4: virtio-blk MMIO rollback failed"));
            }
        }
        // Reclaim the bump-allocator VA span only if no subsequent reservation
        // advanced `HIGH_MMIO_OFFSET`. Releasing `HIGH_MMIO_OFFSET` immediately
        // after `map_block_pci_mmio` prevents ABBA inversion against `PCI_CONFIG_LOCK`.
        let mut offset = HIGH_MMIO_OFFSET.lock();
        if *offset == self.reservation_end {
            *offset = self.reservation_start;
        }
    }
}

fn block_mmio_windows(
    addrs: &virtio::VirtioPciAddrs,
) -> Result<([BlockMmioWindow; 4], usize), BlockError> {
    let declared = [addrs.common_cfg, addrs.notify, addrs.isr, addrs.device_cfg];
    let mut pages = [BlockMmioWindow::default(); 4];
    let mut count = 0usize;
    for authority in declared {
        if !authority.is_present() {
            continue;
        }
        let (page_start, page_len) = authority.page_cover().ok_or(BlockError::Invalid)?;
        mm::checked_physical_range(page_start, page_len).ok_or(BlockError::Invalid)?;
        let page_len = usize::try_from(page_len)
            .ok()
            .filter(|value| *value != 0)
            .ok_or(BlockError::Invalid)?;
        pages[count] = BlockMmioWindow {
            phys: page_start,
            len: page_len,
        };
        count += 1;
    }
    if count == 0 {
        return Err(BlockError::Invalid);
    }
    for left in 0..count {
        for right in (left + 1)..count {
            if pages[right].phys < pages[left].phys {
                pages.swap(left, right);
            }
        }
    }
    let mut merged = [BlockMmioWindow::default(); 4];
    let mut merged_count = 0usize;
    for window in pages[..count].iter().copied() {
        if merged_count != 0 {
            let previous = &mut merged[merged_count - 1];
            let previous_end = previous
                .phys
                .checked_add(previous.len as u64)
                .ok_or(BlockError::Invalid)?;
            if window.phys <= previous_end {
                let window_end = window
                    .phys
                    .checked_add(window.len as u64)
                    .ok_or(BlockError::Invalid)?;
                previous.len = usize::try_from(previous_end.max(window_end) - previous.phys)
                    .map_err(|_| BlockError::Invalid)?;
                continue;
            }
        }
        merged[merged_count] = window;
        merged_count += 1;
    }
    Ok((merged, merged_count))
}

/// Map only validated capability pages while reserving a uniform virtual span.
/// Physical holes between windows remain unmapped, and Drop unwinds both page
/// tables and the serialized VA reservation until publication commits.
unsafe fn map_block_pci_mmio(
    addrs: &virtio::VirtioPciAddrs,
) -> Result<BlockPciMmioMapping, BlockError> {
    let (windows, window_count) = block_mmio_windows(addrs)?;
    let phys_anchor = windows[0].phys;
    let last = windows[window_count - 1];
    let span_end = last
        .phys
        .checked_add(last.len as u64)
        .ok_or(BlockError::Invalid)?;
    let span = span_end
        .checked_sub(phys_anchor)
        .ok_or(BlockError::Invalid)?;
    let mut allocator = HIGH_MMIO_OFFSET.lock();
    let reservation_start = *allocator;
    let reservation_end = reservation_start
        .checked_add(span)
        .filter(|end| *end <= HIGH_MMIO_VIRT_SIZE)
        .ok_or(BlockError::NoMem)?;
    let virt_anchor = HIGH_MMIO_VIRT_BASE
        .checked_add(reservation_start)
        .ok_or(BlockError::NoMem)?;
    HIGH_MMIO_VIRT_BASE
        .checked_add(reservation_end)
        .ok_or(BlockError::NoMem)?;
    let virt_offset = virt_anchor
        .checked_sub(phys_anchor)
        .ok_or(BlockError::Invalid)?;
    // Advance the bump cursor before releasing `HIGH_MMIO_OFFSET` so Drop can
    // unwind cleanly without holding `HIGH_MMIO_OFFSET` across probe/PCI calls.
    *allocator = reservation_end;
    drop(allocator);
    let mut transaction = BlockPciMmioMapping {
        reservation_start,
        reservation_end,
        phys_anchor,
        virt_anchor,
        windows,
        window_count: 0,
        virt_offset,
        committed: false,
    };
    let mut frame_allocator = mm::FrameAllocator::new();
    for window in windows[..window_count].iter().copied() {
        let virt = virt_anchor
            .checked_add(window.phys - phys_anchor)
            .ok_or(BlockError::NoMem)?;
        let phys = x86_64::PhysAddr::try_new(window.phys).map_err(|_| BlockError::Invalid)?;
        let last_phys = window
            .phys
            .checked_add(window.len.saturating_sub(1) as u64)
            .ok_or(BlockError::Invalid)?;
        x86_64::PhysAddr::try_new(last_phys).map_err(|_| BlockError::Invalid)?;
        mm::map_mmio(
            x86_64::VirtAddr::new(virt),
            phys,
            window.len,
            &mut frame_allocator,
        )
        .map_err(|_| BlockError::NoMem)?;
        transaction.windows[transaction.window_count] = window;
        transaction.window_count += 1;
    }
    Ok(transaction)
}

/// Probe for block devices and register them with VFS.
///
/// This function:
/// 1. Tries known virtio-mmio addresses (for embedded/VM configurations)
/// 2. Scans PCI bus 0 for virtio-blk devices (modern transport)
/// 3. Initializes found devices
/// 4. Returns an RAII publication guard for the caller to register atomically
///
/// # Returns
/// A pending device guard if found. Dropping it resets/quarantines the device.
#[inline(never)]
pub fn probe_devices(iommu_required: bool) -> Option<ProbedBlockDevice> {
    // Known virtio-mmio addresses to try (used by some VMs)
    const VIRTIO_MMIO_BASES: [u64; 2] = [
        0x10001000, // Common virtio-mmio base
        0x10002000, // Secondary virtio-mmio base
    ];
    // Approach A: reach them through the high-half direct
    // map (physical 0-1 GiB), never the identity map: a device found here is
    // driven at run time under process roots, which carry no identity map.
    const _: () = assert!(VIRTIO_MMIO_BASES[1] + 0x1000 <= 0x4000_0000);
    let mmio_virt_offset = mm::page_table::PHYSICAL_MEMORY_OFFSET;

    // The virtio-MMIO block transport allocates DMA buffers
    // (probe_mmio) with NO IOMMU attach/isolation path, so in the Secure profile
    // it must be refused (fail closed) — there is no per-device bus-master gate to
    // fall back on for MMIO. Balanced/Performance keep the legacy MMIO probe.
    if iommu_required {
        klog_force!("    ! [SECURE] Refusing virtio-mmio block transport — no IOMMU isolation");
    } else {
        // First, try MMIO transport at known addresses
        for (idx, &base) in VIRTIO_MMIO_BASES.iter().enumerate() {
            let name = match idx {
                0 => "vda",
                1 => "vdb",
                _ => "vdx",
            };
            klog_always!("[BLOCK-PROBE] mmio candidate {} begin", idx);
            match unsafe { virtio::VirtioBlkDevice::probe_mmio(base, mmio_virt_offset, name) } {
                Ok(device) => {
                    let capacity = device.capacity_sectors();
                    let sector_size = device.sector_size();
                    let size_mb = device
                        .geometry()
                        .expect("probed virtio geometry validated")
                        .capacity_bytes()
                        / (1024 * 1024);
                    klog!(
                        Info,
                        "    virtio-blk (mmio) /dev/{}: {} MB ({} sectors x {} bytes)",
                        name,
                        size_mb,
                        capacity,
                        sector_size
                    );
                    return Some(ProbedBlockDevice::new(device, name));
                }
                Err(BlockError::NotFound) => {
                    klog_always!("[BLOCK-PROBE] mmio candidate {} absent", idx);
                }
                Err(e) => {
                    klog!(Warn, "    MMIO virtio-blk at {:#x} failed: {:?}", base, e);
                }
            }
        }
    }

    // Then, try PCI transport (virtio-pci modern)
    klog_always!("[BLOCK-PROBE] pci scan begin");
    if let Some((pci_id, pci_addrs, name, iommu_attached, dma_domain, preprobed_msix)) =
        pci::probe_virtio_blk_with_msix(iommu_required)
    {
        klog_always!("[BLOCK-PROBE] pci capabilities ready; map begin");
        let mapping = match unsafe { map_block_pci_mmio(&pci_addrs) } {
            Ok(mapping) => mapping,
            Err(e) => {
                let outcome = pci::disable_memory_and_bus_master(pci_id);
                let iommu_detached = iommu_attached && pci::detach_or_verify_iommu_isolated(pci_id);
                klog!(
                    Error,
                    "    Failed to map validated virtio-blk MMIO windows: {:?} (MSE/BME teardown={:?}, iommu_detached={})",
                    e,
                    outcome,
                    iommu_detached
                );
                pci::panic_if_uncontained_bme(
                    pci_id,
                    outcome,
                    iommu_detached,
                    "virtio-blk MMIO map failure",
                );
                return None;
            }
        };
        let virt_offset = mapping.virt_offset;
        klog_always!("[BLOCK-PROBE] pci windows mapped; device init begin");

        match unsafe {
            virtio::VirtioBlkDevice::probe_pci_with_msix(
                pci_id,
                iommu_attached,
                dma_domain,
                pci_addrs,
                virt_offset,
                name,
                preprobed_msix,
            )
        } {
            Ok(device) => {
                let capacity = device.capacity_sectors();
                let sector_size = device.sector_size();
                let size_mb = device
                    .geometry()
                    .expect("probed virtio geometry validated")
                    .capacity_bytes()
                    / (1024 * 1024);
                klog!(Info,
                    "    virtio-blk (pci) /dev/{} @ {:02x}:{:02x}.{}: {} MB ({} sectors x {} bytes)",
                    name,
                    pci_id.bus,
                    pci_id.device,
                    pci_id.function,
                    size_mb,
                    capacity,
                    sector_size
                );
                return Some(ProbedBlockDevice::new_pci(device, name, mapping));
            }
            Err(e) => {
                let outcome = pci::disable_memory_and_bus_master(pci_id);
                let iommu_detached = iommu_attached && pci::detach_or_verify_iommu_isolated(pci_id);
                klog!(Warn,
                    "    Failed to probe virtio-blk /dev/{} @ {:02x}:{:02x}.{} (pci caps @ {:#x}): {:?} (MSE/BME teardown={:?}, iommu_detached={})",
                    name,
                    pci_id.bus,
                    pci_id.device,
                    pci_id.function,
                    pci_addrs.common_cfg.phys(),
                    e,
                    outcome,
                    iommu_detached
                );
                pci::panic_if_uncontained_bme(
                    pci_id,
                    outcome,
                    iommu_detached,
                    "virtio-blk probe failure",
                );
            }
        }
    } else {
        klog_always!("    No virtio-blk devices found on PCI buses");
    }

    None
}

#[cfg(feature = "probe")]
mod probe_test;
#[cfg(feature = "probe")]
pub use probe_test::run_mmio_access_self_test;

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    pub(crate) static BIO_TEST_LOCK: Mutex<()> = Mutex::new(());

    // Serialize with other RAM fixtures and exhaust the VA pool so even a
    // regression cannot reach privileged page-table operations on the host.
    pub(super) fn with_mmio_test_ram(spans: &[(u64, u64)], test: impl FnOnce()) {
        mm::memory::with_usable_ram_spans_for_test(spans, || {
            struct RestoreOffset(u64);
            impl Drop for RestoreOffset {
                fn drop(&mut self) {
                    *HIGH_MMIO_OFFSET.lock() = self.0;
                }
            }
            let _restore = RestoreOffset(core::mem::replace(
                &mut *HIGH_MMIO_OFFSET.lock(),
                HIGH_MMIO_VIRT_SIZE,
            ));
            test();
        });
    }

    #[test]
    fn map_single_mmio_window_rejects_ram_before_va_reservation() {
        with_mmio_test_ram(&[(0xFE00_3000, 0xFE00_5000)], || {
            for (phys, len) in [
                (0xFE00_3000, 0x1000), // entirely RAM
                (0xFE00_0000, 0x4000), // last page overlaps
                (0xFE00_4000, 0x2000), // first page overlaps
                (0xFE00_0000, 0x8000), // contains the entire RAM span
            ] {
                assert!(matches!(
                    map_single_mmio_window(phys, len),
                    Err(BlockError::Invalid)
                ));
            }
            // Adjacent MMIO passes validation and reaches the exhausted VA pool.
            assert!(matches!(
                map_single_mmio_window(0xFE00_5000, 0x1000),
                Err(BlockError::NoMem)
            ));
        });
        with_mmio_test_ram(&[], || {
            assert!(matches!(
                map_single_mmio_window(0xFE00_0000, 0x1000),
                Err(BlockError::Invalid)
            ));
        });
    }

    #[test]
    fn map_single_mmio_window_checks_the_rounded_page_cover_and_bounds() {
        // The requested bytes end before RAM, but the last mapped page does not.
        with_mmio_test_ram(&[(0xFE00_1800, 0xFE00_2800)], || {
            for (phys, len) in [
                (0xFE00_0000, 0x1800),
                (0xFE00_0000, 0),
                (0xFE00_0000, usize::MAX),
                (0xFE00_0001, 1),
                (0, 4096),
                (1u64 << 52, 4096),
            ] {
                assert!(matches!(
                    map_single_mmio_window(phys, len),
                    Err(BlockError::Invalid)
                ));
            }
            assert!(matches!(
                map_single_mmio_window(0xFE00_0000, 1),
                Err(BlockError::NoMem)
            ));
        });
    }

    #[test]
    fn block_mmio_preflight_rejects_page_above_architectural_width() {
        let above_width = 1u64 << 52;
        let window = virtio::VirtioPciBarWindow::try_new(
            above_width,
            0x1000,
            0,
            8,
            virtio::VirtioPciWindowAccess::Device,
        )
        .expect("synthetic window is internally BAR-contained");
        let addrs = virtio::VirtioPciAddrs {
            device_cfg: window,
            ..virtio::VirtioPciAddrs::default()
        };
        assert!(matches!(
            block_mmio_windows(&addrs),
            Err(BlockError::Invalid)
        ));
    }

    #[test]
    fn an_unknown_device_makes_no_durability_promise() {
        let device = RollbackTestDevice {
            rollbacks: Arc::new(AtomicUsize::new(0)),
            drops: Arc::new(AtomicUsize::new(0)),
            fail_rollback: false,
        };
        assert_eq!(device.durability(), DurabilityGuarantee::Unsupported);
        assert!(matches!(device.flush(), Err(BlockError::NotSupported)));
    }

    struct RollbackTestDevice {
        rollbacks: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
        fail_rollback: bool,
    }

    impl Drop for RollbackTestDevice {
        fn drop(&mut self) {
            self.drops.fetch_add(1, AtomicOrdering::SeqCst);
        }
    }

    impl BlockDevice for RollbackTestDevice {
        fn name(&self) -> &str {
            "rollback-test"
        }

        fn capacity_sectors(&self) -> u64 {
            1
        }

        fn submit_bio(&self, _bio: Bio) -> Result<(), BlockError> {
            Err(BlockError::NotSupported)
        }

        fn rollback_unpublished(&self) -> Result<(), BlockError> {
            self.rollbacks.fetch_add(1, AtomicOrdering::SeqCst);
            if self.fail_rollback {
                Err(BlockError::Offline)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn scheduler_none_preserves_sparse_queue_policies() {
        let device: Arc<dyn BlockDevice> = Arc::new(RollbackTestDevice {
            rollbacks: Arc::new(AtomicUsize::new(0)),
            drops: Arc::new(AtomicUsize::new(0)),
            fail_rollback: false,
        });
        let name = device.name();
        let assert_defaults = || {
            assert!(!BLOCK_QUEUE_POLICIES.lock().iter().any(|p| p.name == name));
            assert_eq!(get_device_scheduler_sysfs(name), "[none]\n");
            assert_eq!(get_device_nr_requests(name), 128);
            assert_eq!(get_device_mq_deadline_config(name), Default::default());
        };

        assert_eq!(set_device_scheduler(name, "bad"), Err(BlockError::NotFound));
        BLOCK_REGISTRY.register(Arc::clone(&device)).unwrap();
        assert_eq!(set_device_scheduler(name, "bad"), Err(BlockError::Invalid));
        assert_eq!(
            set_device_scheduler(name, "mq-deadline"),
            Err(BlockError::NotSupported)
        );
        assert_defaults();
        for input in ["none", " none\n"] {
            assert_eq!(
                set_device_scheduler(name, input),
                Ok(BlockSchedulerKind::None)
            );
            assert_defaults();
        }

        // A policy with independent tunables must survive a scheduler reset.
        let config = mq_deadline::MqDeadlineConfig {
            fifo_batch: 8,
            ..Default::default()
        };
        BLOCK_QUEUE_POLICIES.lock().push(DeviceQueuePolicy {
            name: String::from(name),
            scheduler: BlockSchedulerKind::MqDeadline,
            config,
            nr_requests: 64,
        });
        assert_eq!(
            set_device_scheduler(name, "none"),
            Ok(BlockSchedulerKind::None)
        );
        assert_eq!(get_device_scheduler_sysfs(name), "[none]\n");
        assert_eq!(get_device_nr_requests(name), 64);
        assert_eq!(get_device_mq_deadline_config(name), config);

        unregister_device(name).unwrap();
        assert_eq!(
            set_device_scheduler(name, "none"),
            Err(BlockError::NotFound)
        );
        assert_defaults();
    }

    #[test]
    fn probed_device_rolls_back_uncommitted_publication() {
        let rollbacks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let device: Arc<dyn BlockDevice> = Arc::new(RollbackTestDevice {
            rollbacks: Arc::clone(&rollbacks),
            drops: Arc::clone(&drops),
            fail_rollback: false,
        });
        drop(ProbedBlockDevice::new(device, "vdt"));
        assert_eq!(rollbacks.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(drops.load(AtomicOrdering::SeqCst), 1);
    }

    #[test]
    fn probed_device_commit_disarms_rollback() {
        let rollbacks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let device: Arc<dyn BlockDevice> = Arc::new(RollbackTestDevice {
            rollbacks: Arc::clone(&rollbacks),
            drops: Arc::clone(&drops),
            fail_rollback: false,
        });
        let (published, name) = ProbedBlockDevice::new(device, "vdt").commit();
        assert_eq!(name, "vdt");
        drop(published);
        assert_eq!(rollbacks.load(AtomicOrdering::SeqCst), 0);
        assert_eq!(drops.load(AtomicOrdering::SeqCst), 1);
    }

    #[test]
    fn failed_publication_rollback_quarantines_owner() {
        let rollbacks = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let device: Arc<dyn BlockDevice> = Arc::new(RollbackTestDevice {
            rollbacks: Arc::clone(&rollbacks),
            drops: Arc::clone(&drops),
            fail_rollback: true,
        });

        drop(ProbedBlockDevice::new(device, "vdt"));

        assert_eq!(rollbacks.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(
            drops.load(AtomicOrdering::SeqCst),
            0,
            "unproven DMA quiescence must retain the final Arc"
        );
    }

    #[test]
    fn test_bio_vec_alignment() {
        let _serial = BIO_TEST_LOCK.lock();
        let bv = BioVec::zeroed(512).unwrap();
        assert!(bv.is_aligned(512));
        assert!(!bv.is_aligned(1024));
    }

    #[test]
    fn test_bio_creation() {
        let _serial = BIO_TEST_LOCK.lock();
        let bio = Bio::new(BioOp::Read, 0).unwrap();
        assert!(bio.is_read());
        assert!(!bio.is_write());
        assert_eq!(bio.total_len(), 0);
    }

    #[test]
    fn test_bio_validation() {
        let _serial = BIO_TEST_LOCK.lock();
        let mut bio = Bio::new(BioOp::Read, 0).unwrap();
        bio.push_vec(BioVec::zeroed(512).unwrap()).unwrap();

        // Should pass with matching sector size and sufficient capacity
        assert!(bio.validate(512, 1024, 1000).is_ok());

        // Should fail with larger sector size (not aligned)
        assert!(bio.validate(1024, 1024, 1000).is_err());

        // Should fail if exceeds device capacity
        let mut bio2 = Bio::new(BioOp::Read, 999).unwrap();
        bio2.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        assert!(bio2.validate(512, 1024, 1000).is_ok()); // sector 999 + 1 = 1000, OK

        let mut bio3 = Bio::new(BioOp::Read, 1000).unwrap();
        bio3.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        assert!(bio3.validate(512, 1024, 1000).is_err()); // sector 1000 + 1 = 1001, exceeds
    }

    #[test]
    fn test_discard_bio() {
        let _serial = BIO_TEST_LOCK.lock();
        let bio = Bio::new_discard(0, 100).unwrap();
        assert_eq!(bio.op, BioOp::Discard);
        assert_eq!(bio.num_sectors, 100);

        // Should pass validation
        assert!(bio.validate(512, 1024, 1000).is_ok());

        // Should fail if exceeds capacity
        let bio2 = Bio::new_discard(950, 100).unwrap();
        assert!(bio2.validate(512, 1024, 1000).is_err()); // 950 + 100 = 1050 > 1000
    }

    #[test]
    fn test_request_queue() {
        let _serial = BIO_TEST_LOCK.lock();
        let queue = RequestQueue::new(512, 1024, 16, 10000).unwrap();
        assert!(queue.is_empty());

        let mut bio = Bio::new(BioOp::Read, 0).unwrap();
        bio.push_vec(BioVec::zeroed(512).unwrap()).unwrap();

        queue.enqueue(bio).unwrap();
        assert_eq!(queue.len(), 1);

        let popped = queue.pop();
        assert!(popped.is_some());
        assert!(queue.is_empty());
    }

    #[test]
    fn owned_bio_buffer_outlives_and_does_not_alias_its_source() {
        let _serial = BIO_TEST_LOCK.lock();
        let mut owned = {
            let mut source = alloc::vec![3u8; 512];
            let owned = BioVec::from_slice(&source).unwrap();
            source.fill(8);
            owned
        };
        assert_eq!(owned.as_slice(), &[3u8; 512]);
        owned.as_mut_slice().fill(9);
        assert_eq!(owned.as_slice(), &[9u8; 512]);
    }

    #[test]
    fn completion_transfers_read_buffer_once() {
        let _serial = BIO_TEST_LOCK.lock();
        let completed = Arc::new(Mutex::new(None));
        let destination = completed.clone();
        let callbacks = Arc::new(AtomicUsize::new(0));
        let observed = callbacks.clone();
        let mut bio =
            Bio::new(BioOp::Read, 0)
                .unwrap()
                .with_completion(Box::new(move |result, bio| {
                    assert_eq!(result, Ok(512));
                    observed.fetch_add(1, AtomicOrdering::SeqCst);
                    *destination.lock() = Some(bio);
                }));
        bio.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        bio.vector_mut(0).unwrap().fill(0x5a);
        bio.complete(Ok(512));
        let returned = completed.lock().take().unwrap();
        assert_eq!(returned.vectors()[0].as_slice(), &[0x5a; 512]);
        returned.complete(Ok(512)); // callback was taken before ownership handoff
        assert_eq!(callbacks.load(AtomicOrdering::SeqCst), 1);
    }

    #[test]
    fn full_queue_callback_can_reenter_queue() {
        let _serial = BIO_TEST_LOCK.lock();
        let queue = Arc::new(RequestQueue::new(512, 1024, 0, 10000).unwrap());
        let reentered = queue.clone();
        let callbacks = Arc::new(AtomicUsize::new(0));
        let observed = callbacks.clone();
        let bio =
            Bio::new(BioOp::Flush, 0)
                .unwrap()
                .with_completion(Box::new(move |result, _bio| {
                    assert_eq!(result, Err(BlockError::Busy));
                    assert_eq!(reentered.len(), 0);
                    assert_eq!(
                        reentered.enqueue(Bio::new(BioOp::Flush, 0).unwrap()),
                        Err(BlockError::Busy)
                    );
                    observed.fetch_add(1, AtomicOrdering::SeqCst);
                }));
        assert_eq!(queue.enqueue(bio), Err(BlockError::Busy));
        assert_eq!(callbacks.load(AtomicOrdering::SeqCst), 1);
    }

    #[test]
    fn invalid_later_vector_rejects_whole_bio_before_publication() {
        let _serial = BIO_TEST_LOCK.lock();
        let queue = Arc::new(RequestQueue::new(512, 1024, 1, 10000).unwrap());
        let reentered = queue.clone();
        let mut bio =
            Bio::new(BioOp::Write, 0)
                .unwrap()
                .with_completion(Box::new(move |result, bio| {
                    assert_eq!(result, Err(BlockError::Invalid));
                    assert_eq!(bio.vectors().len(), 2);
                    assert!(reentered.pop().is_none());
                    reentered
                        .enqueue(Bio::new(BioOp::Flush, 0).unwrap())
                        .unwrap();
                }));
        bio.push_vec(BioVec::from_slice(&[7; 512]).unwrap())
            .unwrap();
        bio.push_vec(BioVec::from_slice(&[8; 1]).unwrap()).unwrap();
        assert_eq!(queue.enqueue(bio), Err(BlockError::Invalid));
        assert_eq!(queue.pop().unwrap().op, BioOp::Flush);
        assert!(queue.pop().is_none());
        assert_eq!(queue.stats().rejected, 1);
    }

    #[test]
    fn queue_drop_cancels_every_pending_bio_once() {
        let _serial = BIO_TEST_LOCK.lock();
        let callbacks = Arc::new(AtomicUsize::new(0));
        {
            let queue = RequestQueue::new(512, 1024, 3, 10000).unwrap();
            for _ in 0..3 {
                let observed = callbacks.clone();
                queue
                    .enqueue(Bio::new(BioOp::Flush, 0).unwrap().with_completion(Box::new(
                        move |result, _bio| {
                            assert_eq!(result, Err(BlockError::Offline));
                            observed.fetch_add(1, AtomicOrdering::SeqCst);
                        },
                    )))
                    .unwrap();
            }
        }
        assert_eq!(callbacks.load(AtomicOrdering::SeqCst), 3);
    }

    #[test]
    fn owned_payload_and_vector_limits_are_enforced() {
        let _serial = BIO_TEST_LOCK.lock();
        assert!(matches!(
            BioVec::zeroed(MAX_BIO_BYTES + 1),
            Err(BlockError::TooLarge)
        ));
        let payload_before = mm::heap_class_snapshot(HeapClass::BlockingIo);
        let control_before = mm::heap_class_snapshot(HeapClass::Device);
        {
            let mut bio = Bio::new(BioOp::Write, 0).unwrap();
            bio.push_vec(BioVec::zeroed(MAX_BIO_BYTES).unwrap())
                .unwrap();
            assert_eq!(
                bio.push_vec(BioVec::zeroed(512).unwrap()),
                Err(BlockError::TooLarge)
            );
            assert_eq!(bio.total_len(), MAX_BIO_BYTES);
            let queue = RequestQueue::new(4096, 128, 1, 128).unwrap();
            queue.enqueue(bio).unwrap();
            assert!(
                mm::heap_class_snapshot(HeapClass::BlockingIo).committed_bytes
                    >= payload_before.committed_bytes + MAX_BIO_BYTES
            );
            assert!(
                mm::heap_class_snapshot(HeapClass::Device).committed_bytes
                    > control_before.committed_bytes
            );
            // Queue cancellation must release the maximum payload and both
            // vector/queue control allocations under real hosted admission.
        }
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::BlockingIo),
            payload_before
        );
        assert_eq!(mm::heap_class_snapshot(HeapClass::Device), control_before);
        let mut vectors = Bio::new(BioOp::Read, 0).unwrap();
        for _ in 0..MAX_BIO_VECS {
            vectors.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        }
        assert_eq!(
            vectors.push_vec(BioVec::zeroed(512).unwrap()),
            Err(BlockError::TooLarge)
        );
        assert_eq!(vectors.total_sectors(0), Err(BlockError::Invalid));
        drop(vectors);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::BlockingIo),
            payload_before
        );
        assert_eq!(mm::heap_class_snapshot(HeapClass::Device), control_before);
    }

    #[test]
    fn queue_construction_rejects_invalid_geometry_and_capacity_overflow() {
        let _serial = BIO_TEST_LOCK.lock();
        assert!(matches!(
            RequestQueue::new(0, 1024, 1, 1),
            Err(BlockError::Invalid)
        ));
        assert!(matches!(
            RequestQueue::new(4096, 1024, 1, u64::MAX),
            Err(BlockError::Invalid)
        ));
        assert!(matches!(
            RequestQueue::new(512, 1024, usize::MAX, 1),
            Err(BlockError::NoMem)
        ));
    }

    struct AsyncMockBlockDevice {
        storage: Mutex<Vec<u8>>,
        defer_completions: bool,
        fail_sector: Option<u64>,
    }

    impl BlockDevice for AsyncMockBlockDevice {
        fn name(&self) -> &str {
            "mock0"
        }

        fn capacity_sectors(&self) -> u64 {
            (self.storage.lock().len() / 512) as u64
        }

        fn submit_bio(&self, mut bio: Bio) -> Result<(), BlockError> {
            if self.fail_sector == Some(bio.sector) {
                // Deliberately drop `bio` without calling `bio.complete` to
                // prove `ChainSubBioToken` never leaks `remaining`.
                return Err(BlockError::MediaError);
            }
            let start = (bio.sector as usize) * 512;
            let len = bio.total_len();
            let mut store = self.storage.lock();
            if start + len > store.len() {
                drop(store);
                bio.complete(Err(BlockError::Invalid));
                return Err(BlockError::Invalid);
            }
            match bio.op {
                BioOp::Read => {
                    let mut off = start;
                    for idx in 0..bio.vectors().len() {
                        let dst = bio.vector_mut(idx).unwrap();
                        dst.copy_from_slice(&store[off..off + dst.len()]);
                        off += dst.len();
                    }
                }
                BioOp::Write => {
                    let mut off = start;
                    for vec in bio.vectors() {
                        let src = vec.as_slice();
                        store[off..off + src.len()].copy_from_slice(src);
                        off += src.len();
                    }
                }
                _ => {}
            }
            drop(store);
            if self.defer_completions {
                complete_bio_async(bio, Ok(len));
            } else {
                bio.complete(Ok(len));
            }
            Ok(())
        }
    }

    #[test]
    fn bio_chain_aggregates_deferred_async_reads_and_runs_callbacks_in_order() {
        let _serial = BIO_TEST_LOCK.lock();
        static SOFTIRQ_RAISES: AtomicUsize = AtomicUsize::new(0);
        fn mock_raise() {
            SOFTIRQ_RAISES.fetch_add(1, AtomicOrdering::SeqCst);
        }
        register_block_softirq_raiser(mock_raise);
        let raises_before = SOFTIRQ_RAISES.load(AtomicOrdering::SeqCst);

        let mut backing = alloc::vec![0u8; 8 * 512];
        backing[0..512].fill(0xA5);
        backing[2 * 512..4 * 512].fill(0x5A);
        let dev = AsyncMockBlockDevice {
            storage: Mutex::new(backing),
            defer_completions: true,
            fail_sector: None,
        };

        let chain = BioChain::try_new().expect("create BioChain");
        let observed_seg0 = Arc::new(Mutex::new(Vec::<u8>::new()));
        let observed_seg1 = Arc::new(Mutex::new(Vec::<u8>::new()));
        let terminal_result = Arc::new(Mutex::new(None::<BioResult>));
        {
            let term = Arc::clone(&terminal_result);
            chain.set_completion(Box::new(move |res| {
                *term.lock() = Some(res);
            }));
        }

        let mut b0 = Bio::new(BioOp::Read, 0).unwrap();
        b0.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        {
            let seg = Arc::clone(&observed_seg0);
            b0 = b0.with_completion(Box::new(move |res, bio| {
                assert_eq!(res, Ok(512));
                seg.lock().extend_from_slice(bio.vectors()[0].as_slice());
            }));
        }
        chain.submit_bio(&dev, b0).unwrap();

        let mut b1 = Bio::new(BioOp::Read, 2).unwrap();
        b1.push_vec(BioVec::zeroed(1024).unwrap()).unwrap();
        {
            let seg = Arc::clone(&observed_seg1);
            b1 = b1.with_completion(Box::new(move |res, bio| {
                assert_eq!(res, Ok(1024));
                seg.lock().extend_from_slice(bio.vectors()[0].as_slice());
            }));
        }
        chain.submit_bio(&dev, b1).unwrap();

        assert!(pending_async_bio_completions() >= 2);
        assert!(SOFTIRQ_RAISES.load(AtomicOrdering::SeqCst) >= raises_before + 2);
        assert!(!chain.is_completed());

        let total = chain.finish_and_wait();
        assert_eq!(total, Ok(1536));
        assert!(chain.is_completed());
        assert_eq!(*terminal_result.lock(), Some(Ok(1536)));
        assert_eq!(observed_seg0.lock().as_slice(), &[0xA5; 512]);
        assert_eq!(observed_seg1.lock().as_slice(), &[0x5A; 1024]);
    }

    #[test]
    fn bio_chain_propagates_error_even_when_driver_drops_bio_without_completing() {
        let _serial = BIO_TEST_LOCK.lock();
        let dev = AsyncMockBlockDevice {
            storage: Mutex::new(alloc::vec![0u8; 4 * 512]),
            defer_completions: false,
            fail_sector: Some(1),
        };
        let chain = BioChain::try_new().expect("create BioChain");
        let mut ok_bio = Bio::new(BioOp::Read, 0).unwrap();
        ok_bio.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        chain.submit_bio(&dev, ok_bio).unwrap();

        let mut fail_bio = Bio::new(BioOp::Read, 1).unwrap();
        fail_bio.push_vec(BioVec::zeroed(512).unwrap()).unwrap();
        assert_eq!(
            chain.submit_bio(&dev, fail_bio),
            Err(BlockError::MediaError)
        );

        // Even though the driver dropped `fail_bio` without invoking `complete()`,
        // `finish_and_wait` must terminate immediately with `MediaError`.
        assert_eq!(chain.finish_and_wait(), Err(BlockError::MediaError));
    }
}
