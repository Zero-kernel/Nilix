//! Linux-compatible Swap Subsystem (`swapon(167)`, `swapoff(168)`, `MADV_PAGEOUT`,
//! `#PF` synchronous swap-in, `/proc/swaps`, and `/proc/meminfo` Swap accounting).
//!
//! # Lock Ordering
//!
//! `SWAP_AREAS` is a **strict leaf spinlock**:
//! - It is NEVER held across VFS I/O, heap allocation, frame allocation, or
//!   acquiring `PROCESS_TABLE`, `Process`, `MmState`, or `AS_PT_LOCK`.
//! - Any path needing VFS I/O clones `Arc<SwapArea>` under `SWAP_AREAS`, drops
//!   the lock, and executes `read_at`/`write_at` completely outside all locks.
//! - `#PF` demand-fault detection only inspects raw PTE bits (`is_swap_pte`) and
//!   returns `NeedsSwapIn(raw)` after releasing all spinlocks; `page_fault_handler`
//!   then re-enables interrupts (`sti`) and calls [`handle_swap_in_fault`].

use alloc::sync::Arc;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicUsize, Ordering};
use spin::Mutex;
use x86_64::structures::paging::{
    FrameAllocator as _, FrameDeallocator as _, Page, PageTableFlags, PhysFrame, Size4KiB,
};
use x86_64::{PhysAddr, VirtAddr};

use crate::fork::PAGE_REF_COUNT;
use crate::process::{
    current_pid, get_process, FileDescriptor, ProcessArc, ProcessId, ProcessState, PROCESS_TABLE,
};
use crate::syscall::SyscallError;
use mm::memory::FrameAllocator;
use mm::page_table::{
    decode_swap_pte, encode_swap_pte, is_swap_pte, register_swap_pte_drop_hook,
    with_user_root_manager_sync,
};

/// Maximum simultaneously active swap areas (aligned with Linux `MAX_SWAPFILES = 32`,
/// backed by the 5-bit `swap_type` field in `mm::page_table::encode_swap_pte`).
pub const MAX_SWAP_AREAS: usize = 32;

/// Maximum usable swap pages per swap area (1,048,576 pages = 4 GiB).
const MAX_SWAP_PAGES_PER_AREA: u32 = 1_048_576;

/// Maximum bad page entries in a Linux v1 `SWAPSPACE2` header (`1024 + 12 + 637*4 <= 4086`).
const MAX_SWAP_BADPAGES: u32 = 637;

/// Linux `SWAP_FLAG_*` bits for `swapon(2)`.
pub const SWAP_FLAG_PREFER: i32 = 0x8000;
pub const SWAP_FLAG_PRIO_MASK: i32 = 0x7fff;
pub const SWAP_FLAG_DISCARD: i32 = 0x10000;
pub const SWAP_FLAG_DISCARD_ONCE: i32 = 0x20000;
pub const SWAP_FLAG_DISCARD_PAGES: i32 = 0x40000;
pub const SWAP_VALID_FLAGS: i32 = SWAP_FLAG_PREFER
    | SWAP_FLAG_PRIO_MASK
    | SWAP_FLAG_DISCARD
    | SWAP_FLAG_DISCARD_ONCE
    | SWAP_FLAG_DISCARD_PAGES;

/// Reserved slot refcount sentinel (header page 0 or listed badpage).
const SLOT_RESERVED: u16 = u16::MAX;
/// Exclusive writer reservation. No published PTE or kernel key owns it.
const SLOT_WRITING: u16 = u16::MAX - 1;
/// Maximum active reference count on a single swap slot before refusing `dup`.
const SLOT_MAX_REFCOUNT: u16 = u16::MAX - 2;

/// VFS callbacks registered by the `vfs` crate for opening and performing
/// positional 4 KiB I/O on swap backing files without touching process FD tables.
#[derive(Clone, Copy)]
pub struct VfsSwapCallbacks {
    /// Open `path` read-write as a regular file or block device, returning
    /// `(FileDescriptor, dev, ino, byte_size)`.
    pub open: fn(&str) -> Result<(FileDescriptor, u64, u64, u64), SyscallError>,
    /// Positional read directly against the backing inode.
    pub read_at: fn(&FileDescriptor, u64, &mut [u8]) -> Result<usize, SyscallError>,
    /// Positional write directly against the backing inode.
    pub write_at: fn(&FileDescriptor, u64, &[u8]) -> Result<usize, SyscallError>,
}

static VFS_SWAP_CALLBACKS: spin::Once<VfsSwapCallbacks> = spin::Once::new();

/// VFS callbacks for swapping cold `tmpfs`/shmem pages out under memory
/// pressure and recalling them on `swapoff(168)`.
#[derive(Clone, Copy)]
pub struct ShmemSwapCallbacks {
    /// Reclaim up to `target_pages` cold tmpfs/shmem pages.
    ///
    /// Arguments: `(cgroup_filter, target_pages, ignore_low_protection)`.
    /// Returns `(swapped_out_pages, low_protected_skipped)`.
    pub reclaim_pages: fn(Option<&[u64]>, usize, bool) -> (usize, usize),
    /// Recall every swapped-out tmpfs/shmem page stored on `swap_type` back into
    /// RAM so `swapoff(168)` can safely release the swap area.
    pub swapoff_recall: fn(u8) -> Result<usize, SyscallError>,
}

static SHMEM_SWAP_CALLBACKS: spin::Once<ShmemSwapCallbacks> = spin::Once::new();

/// Register VFS swap file I/O callbacks and wire the `mm` Swap PTE drop hook.
pub fn register_vfs_swap_callbacks(callbacks: VfsSwapCallbacks) {
    register_swap_pte_drop_hook(free_swap_slot);
    VFS_SWAP_CALLBACKS.call_once(|| callbacks);
    mm::reclaim::register_direct_swap_reclaim_hook(direct_swap_reclaim);
}

/// Register VFS `tmpfs`/shmem swap-out and `swapoff` recall callbacks.
pub fn register_shmem_swap_callbacks(callbacks: ShmemSwapCallbacks) {
    SHMEM_SWAP_CALLBACKS.call_once(|| callbacks);
}

// Reclaim can also recurse through allocations made by MADV_PAGEOUT,
// swap-in or background writeback. Count those paths independently of
// the direct-reclaim guard. I/O can sleep and resume on another CPU.
static SWAP_ACTIVITY: AtomicUsize = AtomicUsize::new(0);
static FAULT_RECLAIMERS: AtomicUsize = AtomicUsize::new(0);

/// A page fault has a bounded wait for a user frame. Let it take the
/// next swap batch before kswapd starts another sweep of referenced
/// pages. The count follows nested or concurrent faults across CPUs.
pub(crate) fn prioritize_fault_reclaim() -> impl Drop {
    struct FaultReclaim;
    impl Drop for FaultReclaim {
        fn drop(&mut self) {
            FAULT_RECLAIMERS.fetch_sub(1, Ordering::Release);
        }
    }
    // lint-fetch-add: allow (bounded by live page-fault reclaim calls)
    FAULT_RECLAIMERS.fetch_add(1, Ordering::AcqRel);
    FaultReclaim
}

struct SwapActivity(usize);

impl SwapActivity {
    // Direct reclaim must not race a new kswapd batch between the check
    // for nested swap and its second look at the same cold PTEs. Reserve
    // the high bit for that interval. Ordinary faults and file I/O use
    // the count in the low bits and never wait on a reclaim operation.
    const DIRECT: usize = 1 << (usize::BITS - 1);

    fn try_direct() -> Option<Self> {
        SWAP_ACTIVITY
            .compare_exchange(0, Self::DIRECT, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
            .map(|_| Self(Self::DIRECT))
    }

    fn background_should_yield() -> bool {
        FAULT_RECLAIMERS.load(Ordering::Acquire) != 0
            && SWAP_ACTIVITY.load(Ordering::Acquire) & Self::DIRECT == 0
    }

    fn try_background() -> Option<Self> {
        if FAULT_RECLAIMERS.load(Ordering::Acquire) != 0 {
            return None;
        }
        SWAP_ACTIVITY
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n & Self::DIRECT == 0).then_some(n + 1)
            })
            .ok()
            .map(|_| Self(1))
    }

    fn enter() -> Self {
        // lint-fetch-add: allow (bounded by the number of live swap call frames)
        SWAP_ACTIVITY.fetch_add(1, Ordering::AcqRel);
        Self(1)
    }
}

impl Drop for SwapActivity {
    fn drop(&mut self) {
        SWAP_ACTIVITY.fetch_sub(self.0, Ordering::Release);
    }
}

/// PCB and MM locks can be held with interrupts enabled. In particular
/// the clear_child_tid check can visit any PCB, including the caller's.
fn direct_swap_context_available() -> bool {
    if PROCESS_TABLE.held_by_current_cpu() {
        return false;
    }
    let Some(table) = PROCESS_TABLE.try_read() else {
        return false;
    };
    for task in table.iter().flatten() {
        if task.held_by_current_cpu() || task.try_lock().is_none_or(|p| p.mm.held_by_current_cpu())
        {
            return false;
        }
    }
    true
}

fn direct_swap_reclaim_with(
    target: usize,
    ignore_low: bool,
    retained: &mut mm::reclaim::DirectLowBatch,
    mut scan_candidates: impl FnMut(usize, &mut [u64]) -> mm::reclaim::InactiveAnonScan,
    mut reclaim_anon: impl FnMut(&[u64], usize, bool) -> (usize, usize, usize),
    mut reclaim_shmem: impl FnMut(usize, bool) -> (usize, usize),
) -> mm::reclaim::DirectSwapOutcome {
    let target = target.min(retained.frames.len());
    if ignore_low && retained.len > 0 {
        let saved_len = retained.len.min(retained.frames.len());
        let saved_batch = retained.frames;
        retained.len = 0;
        let saved_scan = mm::reclaim::InactiveAnonScan {
            candidates: saved_len,
            scanned: saved_len,
            promoted: 0,
            exhausted: false,
            contended: false,
        };
        let first = reclaim_direct_batch(
            target,
            saved_scan,
            &saved_batch[..saved_len],
            |batch, remaining| reclaim_anon(batch, remaining, true),
            |remaining| reclaim_shmem(remaining, true),
        );
        if first.reclaimed_pages >= target {
            return first;
        }
        let rem_target = target - first.reclaimed_pages;
        let mut candidates = [0u64; 16];
        let scan = scan_candidates(rem_target * 4, &mut candidates);
        let second = reclaim_direct_batch(
            rem_target,
            scan,
            &candidates[..scan.candidates],
            |batch, remaining| reclaim_anon(batch, remaining, true),
            |remaining| reclaim_shmem(remaining, true),
        );
        return mm::reclaim::DirectSwapOutcome {
            reclaimed_pages: first.reclaimed_pages.saturating_add(second.reclaimed_pages),
            scanned_pages: first.scanned_pages.saturating_add(second.scanned_pages),
            low_protected_skipped: first
                .low_protected_skipped
                .saturating_add(second.low_protected_skipped),
            contended: first.contended || second.contended,
        };
    }

    let mut candidates = [0u64; 16];
    let scan = scan_candidates(target * 4, &mut candidates);
    let mut anon_low_skipped = 0usize;
    let outcome = reclaim_direct_batch(
        target,
        scan,
        &candidates[..scan.candidates],
        |batch, remaining| {
            let (attempted, anon, anon_low) = reclaim_anon(batch, remaining, ignore_low);
            anon_low_skipped = anon_low_skipped.saturating_add(anon_low);
            (attempted, anon, anon_low)
        },
        |remaining| reclaim_shmem(remaining, ignore_low),
    );
    if !ignore_low {
        if anon_low_skipped > 0 && scan.candidates > 0 {
            let n = scan.candidates.min(retained.frames.len());
            retained.frames[..n].copy_from_slice(&candidates[..n]);
            retained.len = n;
        } else {
            retained.len = 0;
        }
    }
    outcome
}

fn direct_swap_reclaim(
    target: usize,
    ignore_low: bool,
    retained: &mut mm::reclaim::DirectLowBatch,
) -> mm::reclaim::DirectSwapOutcome {
    use mm::reclaim::DirectSwapOutcome;
    if target == 0 || !has_active_swap() {
        return DirectSwapOutcome::default();
    }
    let busy = DirectSwapOutcome {
        contended: true,
        ..Default::default()
    };
    let Some(_guard) = SwapActivity::try_direct() else {
        return busy;
    };
    if !direct_swap_context_available() {
        return busy;
    }
    {
        let Some(areas) = SWAP_AREAS.try_lock() else {
            return busy;
        };
        if !areas.iter().filter_map(SwapSlot::as_active).any(|area| {
            !area.swapoff_in_progress.load(Ordering::Acquire)
                && area.used_slots.load(Ordering::Acquire) < area.total_slots
        }) {
            return DirectSwapOutcome::default();
        }
    }
    direct_swap_reclaim_with(
        target,
        ignore_low,
        retained,
        |budget, candidates| scan_swap_candidates(budget, candidates, None),
        |batch, remaining, ignore| {
            swap_out_inactive_anon_candidates_with_low(batch, remaining, ignore)
        },
        |remaining, ignore| reclaim_shmem_pages(None, remaining, ignore),
    )
}

fn reclaim_direct_batch(
    target: usize,
    scan: mm::reclaim::InactiveAnonScan,
    batch: &[u64],
    mut reclaim_anon: impl FnMut(&[u64], usize) -> (usize, usize, usize),
    reclaim_shmem: impl FnOnce(usize) -> (usize, usize),
) -> mm::reclaim::DirectSwapOutcome {
    let (attempted, mut anon, anon_low) = reclaim_anon(batch, target);
    let (shmem, shmem_low) = reclaim_shmem(target.saturating_sub(anon));
    let mut scanned_pages = scan.scanned.saturating_add(shmem);
    // The LRU scan rotates candidates to the head. On a large working set
    // every fault retry could clear ACCESSED on a different batch and reach
    // OOM before coming back to a single cold page. After the shootdowns
    // and shmem pass, revisit this same small batch once if still stalled.
    // Revalidate rmap, owner, protection and hardware ACCESSED from scratch.
    if attempted > 0 && anon == 0 && shmem == 0 {
        crate::scheduler_hook::cond_resched();
        let (_, reclaimed, _) = reclaim_anon(batch, target);
        anon = reclaimed;
        scanned_pages = scanned_pages.saturating_add(batch.len());
    }
    mm::reclaim::DirectSwapOutcome {
        reclaimed_pages: anon + shmem,
        scanned_pages,
        low_protected_skipped: anon_low.saturating_add(shmem_low),
        contended: scan.contended,
    }
}

/// Background shmem must yield to a waiting fault just like anon.
pub(crate) fn reclaim_kswapd_shmem(target_pages: usize, ignore_low: bool) -> (usize, usize) {
    let Some(_activity) = SwapActivity::try_background() else {
        return (0, 0);
    };
    reclaim_shmem_pages(None, target_pages, ignore_low)
}

/// Ask VFS `tmpfs`/shmem to swap out up to `target_pages` cold resident pages.
/// Returns `(swapped_out, low_protected_skipped)`.
pub fn reclaim_shmem_pages(
    cgroup_filter: Option<&[u64]>,
    target_pages: usize,
    ignore_low_protection: bool,
) -> (usize, usize) {
    if target_pages == 0 || !has_active_swap() {
        return (0, 0);
    }
    let Some(cb) = SHMEM_SWAP_CALLBACKS.get() else {
        return (0, 0);
    };
    let _activity = SwapActivity::enter();
    (cb.reclaim_pages)(cgroup_filter, target_pages, ignore_low_protection)
}

const KERNEL_SWAP_KEY_TAG: u64 = 1u64 << 63;

/// Encode `(swap_type, swap_slot)` into a non-zero kernel-owned swap slot key
/// (used by `tmpfs`/shmem pages swapped out under memory pressure).
#[inline]
pub const fn encode_kernel_swap_key(swap_type: u8, swap_slot: u32) -> u64 {
    KERNEL_SWAP_KEY_TAG | ((swap_type as u64) << 32) | (swap_slot as u64)
}

/// Decode a kernel swap slot key back into `(swap_type, swap_slot)`.
#[inline]
pub const fn decode_kernel_swap_key(key: u64) -> Option<(u8, u32)> {
    if (key & KERNEL_SWAP_KEY_TAG) == 0 {
        return None;
    }
    let swap_type = ((key >> 32) & 0xff) as u8;
    let swap_slot = (key & 0xffff_ffff) as u32;
    if swap_slot == 0 {
        return None;
    }
    Some((swap_type, swap_slot))
}

#[inline]
pub(crate) fn has_callbacks() -> bool {
    VFS_SWAP_CALLBACKS.get().is_some()
}

#[inline]
fn swap_callbacks() -> Result<&'static VfsSwapCallbacks, SyscallError> {
    VFS_SWAP_CALLBACKS.get().ok_or(SyscallError::EOPNOTSUPP)
}

/// Validated metadata parsed from page 0 of a Linux `SWAPSPACE2` v1 swap header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapHeaderInfo {
    pub version: u32,
    pub last_page: u32,
    pub nr_badpages: u32,
}

/// Validate a 4 KiB Linux `SWAPSPACE2` v1 header against `file_size`.
pub fn validate_swap_header(
    page0: &[u8; 4096],
    file_size: u64,
) -> Result<SwapHeaderInfo, SyscallError> {
    if &page0[4086..4096] != b"SWAPSPACE2" {
        return Err(SyscallError::EINVAL);
    }
    let version = u32::from_le_bytes([page0[1024], page0[1025], page0[1026], page0[1027]]);
    let last_page = u32::from_le_bytes([page0[1028], page0[1029], page0[1030], page0[1031]]);
    let nr_badpages = u32::from_le_bytes([page0[1032], page0[1033], page0[1034], page0[1035]]);

    if version != 1 || last_page == 0 || nr_badpages > MAX_SWAP_BADPAGES {
        return Err(SyscallError::EINVAL);
    }
    let required_bytes = (last_page as u64)
        .checked_add(1)
        .and_then(|p| p.checked_mul(4096))
        .ok_or(SyscallError::EINVAL)?;
    if file_size < required_bytes {
        return Err(SyscallError::EINVAL);
    }
    if last_page > MAX_SWAP_PAGES_PER_AREA {
        return Err(SyscallError::EINVAL);
    }
    Ok(SwapHeaderInfo {
        version,
        last_page,
        nr_badpages,
    })
}

struct SwapArea {
    swap_type: u8,
    path: mm::AdmittedString,
    dev: u64,
    ino: u64,
    priority: i16,
    last_page: u32,
    total_slots: u32,
    file: FileDescriptor,
    /// Per-slot reference counts (`len == last_page + 1`).
    /// Index 0 is the swap header (`SLOT_RESERVED`).
    slots: mm::AdmittedVec<AtomicU16>,
    used_slots: AtomicU32,
    next_hint: AtomicU32,
    swapoff_in_progress: AtomicBool,
}

enum SwapSlot {
    Empty,
    Activating { dev: u64, ino: u64 },
    Active(Arc<SwapArea>),
}

impl SwapSlot {
    #[inline]
    fn as_active(&self) -> Option<&Arc<SwapArea>> {
        match self {
            SwapSlot::Active(area) => Some(area),
            _ => None,
        }
    }

    #[inline]
    fn matches_inode(&self, dev: u64, ino: u64) -> bool {
        match self {
            SwapSlot::Empty => false,
            SwapSlot::Activating { dev: d, ino: i } => *d == dev && *i == ino,
            SwapSlot::Active(area) => area.dev == dev && area.ino == ino,
        }
    }
}

static SWAP_AREAS: Mutex<[SwapSlot; MAX_SWAP_AREAS]> =
    Mutex::new([const { SwapSlot::Empty }; MAX_SWAP_AREAS]);
static ACTIVE_SWAP_COUNT: AtomicUsize = AtomicUsize::new(0);
static NEXT_AUTO_PRIO: AtomicU32 = AtomicU32::new(2);

/// Fast lock-free check used on the `#PF`, usercopy, and VFS hot paths to skip
/// swap inspection when no swap areas are active.
#[inline]
pub fn has_active_swap() -> bool {
    ACTIVE_SWAP_COUNT.load(Ordering::Acquire) != 0
}

/// Return `true` if `(dev, ino)` is currently backing an active or activating
/// swap area (Linux `IS_SWAPFILE` write/truncate protection).
pub fn is_active_swap_inode(dev: u64, ino: u64) -> bool {
    if !has_active_swap() {
        return false;
    }
    let guard = SWAP_AREAS.lock();
    guard.iter().any(|slot| slot.matches_inode(dev, ino))
}

/// Return aggregate `(total_kb, used_kb)` across all active swap areas.
pub fn swap_stats_kb() -> (usize, usize) {
    if !has_active_swap() {
        return (0, 0);
    }
    let guard = SWAP_AREAS.lock();
    let mut total_pages: usize = 0;
    let mut used_pages: usize = 0;
    for area in guard.iter().filter_map(SwapSlot::as_active) {
        total_pages = total_pages.saturating_add(area.total_slots as usize);
        used_pages = used_pages.saturating_add(area.used_slots.load(Ordering::Relaxed) as usize);
    }
    (total_pages.saturating_mul(4), used_pages.saturating_mul(4))
}

/// Format `/proc/swaps` output using fallible `HeapClass::Procfs` allocation.
pub fn format_proc_swaps() -> Result<mm::AdmittedString, SyscallError> {
    let mut out = mm::AdmittedString::new(mm::HeapClass::Procfs);
    out.try_push_str("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n")
        .map_err(|_| SyscallError::ENOMEM)?;

    // Snapshot active areas outside formatting so we never allocate while holding SWAP_AREAS.
    let mut snapshot: [Option<Arc<SwapArea>>; MAX_SWAP_AREAS] = [const { None }; MAX_SWAP_AREAS];
    {
        let guard = SWAP_AREAS.lock();
        for (dst, src) in snapshot.iter_mut().zip(guard.iter()) {
            *dst = src.as_active().map(Arc::clone);
        }
    }

    for area in snapshot.iter().flatten() {
        let size_kb = (area.total_slots as u64).saturating_mul(4);
        let used_kb = (area.used_slots.load(Ordering::Relaxed) as u64).saturating_mul(4);
        out.try_push_str(area.path.as_str())
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut line_buf = [0u8; 96];
        let mut w = FixedBufWriter::new(&mut line_buf);
        let _ = write!(
            w,
            "\t\t\t\tfile\t\t{}\t\t{}\t\t{}\n",
            size_kb, used_kb, area.priority
        );
        out.try_push_str(w.as_str())
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(out)
}

struct FixedBufWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> FixedBufWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for FixedBufWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        let n = bytes.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

fn alloc_zeroed_page_buf() -> Result<mm::AdmittedVec<u8>, SyscallError> {
    let mut buf = mm::AdmittedVec::<u8>::new(mm::HeapClass::CoreProcess);
    buf.try_reserve_exact(4096)
        .map_err(|_| SyscallError::ENOMEM)?;
    let zeros = [0u8; 256];
    for _ in 0..16 {
        buf.try_extend_from_slice(&zeros)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(buf)
}

/// Enable swapping on `path` (`swapon(167)`).
pub fn swapon_path(path: &str, swapflags: i32) -> Result<(), SyscallError> {
    if (swapflags & !SWAP_VALID_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    register_swap_pte_drop_hook(free_swap_slot);
    let cb = swap_callbacks()?;

    let (file, dev, ino, file_size) = (cb.open)(path)?;
    if file_size < 8192 {
        return Err(SyscallError::EINVAL);
    }

    // Heap-allocate the 4 KiB header scratch buffer to keep kernel stack usage small.
    let mut header_buf = alloc_zeroed_page_buf()?;
    let n = (cb.read_at)(&file, 0, header_buf.as_mut_slice())?;
    if n < 4096 {
        return Err(SyscallError::EINVAL);
    }
    let page0: &[u8; 4096] = header_buf
        .as_slice()
        .try_into()
        .map_err(|_| SyscallError::EINVAL)?;
    let info = validate_swap_header(page0, file_size)?;

    let slot_count = (info.last_page as usize)
        .checked_add(1)
        .ok_or(SyscallError::EINVAL)?;
    let mut slots = mm::AdmittedVec::<AtomicU16>::new(mm::HeapClass::CoreProcess);
    slots
        .try_reserve_exact(slot_count)
        .map_err(|_| SyscallError::ENOMEM)?;
    for idx in 0..slot_count {
        let init = if idx == 0 { SLOT_RESERVED } else { 0 };
        slots
            .try_push(AtomicU16::new(init))
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    // Mark any bad pages listed at offset 1536 (Linux `union swap_header.info.badpages`).
    let mut bad_marked = 0u32;
    for i in 0..info.nr_badpages as usize {
        let off = 1536 + i * 4;
        if off + 4 > 4086 {
            return Err(SyscallError::EINVAL);
        }
        let bad_pg =
            u32::from_le_bytes([page0[off], page0[off + 1], page0[off + 2], page0[off + 3]]);
        if bad_pg == 0 || bad_pg > info.last_page {
            return Err(SyscallError::EINVAL);
        }
        if slots[bad_pg as usize].swap(SLOT_RESERVED, Ordering::Relaxed) == 0 {
            bad_marked = bad_marked.saturating_add(1);
        }
    }
    let total_slots = info.last_page.saturating_sub(bad_marked);
    if total_slots == 0 {
        return Err(SyscallError::EINVAL);
    }

    let priority: i16 = if (swapflags & SWAP_FLAG_PREFER) != 0 {
        (swapflags & SWAP_FLAG_PRIO_MASK) as i16
    } else {
        // lint-fetch-add: allow
        let seq = NEXT_AUTO_PRIO.fetch_add(1, Ordering::Relaxed);
        -((seq.min(32767)) as i16)
    };

    let path_str = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, path)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Reserve a free swap slot under the leaf lock, rejecting duplicate `(dev, ino)`,
    // then release `SWAP_AREAS` BEFORE allocating `Arc<SwapArea>` or dropping any
    // owned descriptor/vector on error.
    let free_idx = {
        let mut guard = SWAP_AREAS.lock();
        if guard.iter().any(|s| s.matches_inode(dev, ino)) {
            drop(guard);
            return Err(SyscallError::EBUSY);
        }
        let Some(idx) = guard.iter().position(|s| matches!(s, SwapSlot::Empty)) else {
            drop(guard);
            return Err(SyscallError::EPERM);
        };
        guard[idx] = SwapSlot::Activating { dev, ino };
        idx
    };

    struct ActivatingRollback {
        idx: usize,
        committed: bool,
    }
    impl Drop for ActivatingRollback {
        fn drop(&mut self) {
            if !self.committed {
                let mut guard = SWAP_AREAS.lock();
                guard[self.idx] = SwapSlot::Empty;
            }
        }
    }
    let mut rollback = ActivatingRollback {
        idx: free_idx,
        committed: false,
    };

    let area = Arc::try_new(SwapArea {
        swap_type: free_idx as u8,
        path: path_str,
        dev,
        ino,
        priority,
        last_page: info.last_page,
        total_slots,
        file,
        slots,
        used_slots: AtomicU32::new(0),
        next_hint: AtomicU32::new(1),
        swapoff_in_progress: AtomicBool::new(false),
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    {
        let mut guard = SWAP_AREAS.lock();
        guard[free_idx] = SwapSlot::Active(area);
        // Bounded by MAX_SWAP_AREAS (8).
        // lint-fetch-add: allow
        ACTIVE_SWAP_COUNT.fetch_add(1, Ordering::Release);
        rollback.committed = true;
    }
    Ok(())
}

impl SwapArea {
    fn claim_write(&self, slot: u32) -> bool {
        // Pre-check with a shared Relaxed load before issuing an exclusive
        // LOCK CMPXCHG so scanning occupied slots does not bounce cache lines (#445).
        if self.slots[slot as usize].load(Ordering::Relaxed) != 0 {
            return false;
        }
        if self.slots[slot as usize]
            .compare_exchange(0, SLOT_WRITING, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        // Bounded by MAX_SWAP_PAGES_PER_AREA. Count writes during swapoff.
        // lint-fetch-add: allow
        self.used_slots.fetch_add(1, Ordering::AcqRel);
        true
    }

    // Only the claiming writer may cancel. A stale PTE release must never
    // decrement this sentinel or release the writer's occupancy charge.
    fn abort_write(&self, slot: u32) {
        debug_assert_eq!(
            self.slots[slot as usize].load(Ordering::Relaxed),
            SLOT_WRITING
        );
        self.slots[slot as usize].store(0, Ordering::Release);
        self.used_slots.fetch_sub(1, Ordering::AcqRel);
    }

    fn write_claimed_page(
        &self,
        slot: u32,
        data: &[u8; 4096],
        write_at: impl FnOnce(&FileDescriptor, u64, &[u8]) -> Result<usize, SyscallError>,
    ) -> Result<(), SyscallError> {
        let result = write_at(&self.file, u64::from(slot) * 4096, data);
        let error = match result {
            Ok(4096) if !self.swapoff_in_progress.load(Ordering::Acquire) => {
                // A stale snapshot may name this slot again. Publish the
                // writer's initial reference only once all bytes are valid.
                self.slots[slot as usize].store(1, Ordering::Release);
                return Ok(());
            }
            Ok(4096) => SyscallError::ENOSPC,
            Ok(_) => SyscallError::EIO,
            Err(error) => error,
        };
        self.abort_write(slot);
        Err(error)
    }
}

/// Reserve an unreadable swap slot from the highest-priority active
/// swap area that is not undergoing `swapoff`.
fn alloc_swap_slot() -> Option<(Arc<SwapArea>, u8, u32)> {
    // Snapshot candidate Arcs under `SWAP_AREAS` and immediately drop the lock
    // so scanning `area.slots` (up to 262,144 entries) runs completely lock-free.
    let mut cands: [Option<Arc<SwapArea>>; MAX_SWAP_AREAS] = [const { None }; MAX_SWAP_AREAS];
    let mut count = 0usize;
    {
        let guard = SWAP_AREAS.lock();
        for area in guard.iter().filter_map(SwapSlot::as_active) {
            if !area.swapoff_in_progress.load(Ordering::Acquire)
                && area.used_slots.load(Ordering::Relaxed) < area.total_slots
            {
                cands[count] = Some(Arc::clone(area));
                count += 1;
            }
        }
    }

    // Simple insertion sort descending by priority (N <= 8).
    for i in 1..count {
        let mut j = i;
        while j > 0 {
            let cur_prio = cands[j].as_ref().unwrap().priority;
            let prev_prio = cands[j - 1].as_ref().unwrap().priority;
            if prev_prio >= cur_prio {
                break;
            }
            cands.swap(j, j - 1);
            j -= 1;
        }
    }

    for area in cands[..count].iter().flatten() {
        if area.swapoff_in_progress.load(Ordering::Acquire) {
            continue;
        }
        let last = area.last_page;
        let start = area.next_hint.load(Ordering::Relaxed).clamp(1, last);
        for offset in 0..last {
            if offset > 0 && (offset & 0x3ff) == 0 {
                if area.swapoff_in_progress.load(Ordering::Acquire) {
                    break;
                }
                crate::cond_resched();
            }
            let candidate = if start + offset <= last {
                start + offset
            } else {
                start + offset - last
            };
            if area.claim_write(candidate) {
                if area.swapoff_in_progress.load(Ordering::Acquire) {
                    area.abort_write(candidate);
                    break;
                }
                let next = if candidate < last { candidate + 1 } else { 1 };
                area.next_hint.store(next, Ordering::Relaxed);
                return Some((Arc::clone(area), area.swap_type, candidate));
            }
        }
    }
    None
}

/// Increment the reference count of a Swap PTE (used during `fork` and `mremap`).
///
/// Strict leaf operation: acquires only `SWAP_AREAS` briefly, never allocates.
pub fn dup_swap_slot(raw_pte: u64) -> bool {
    matches!(pin_swap_slot_for_read(raw_pte), SwapPin::Pinned(_, _))
}

enum SwapPin {
    Pinned(Arc<SwapArea>, u32),
    AlreadyFreed,
    Saturated,
}

/// Pin a swap slot (+1 refcount) and return `(Arc<SwapArea>, swap_slot)` so
/// concurrent swap-in readers cannot race with slot reallocation.
fn pin_swap_slot_for_read(raw_pte: u64) -> SwapPin {
    let Some((swap_type, swap_slot, _, _, _)) = decode_swap_pte(raw_pte) else {
        return SwapPin::AlreadyFreed;
    };
    pin_swap_slot_raw(swap_type, swap_slot)
}

/// Decrement the reference count of a Swap PTE and return the slot to the free
/// pool when the count reaches 0.
///
/// Strict leaf operation: safe to call from `free_leaf_pt`, `unmap_*`, and
/// `handle_swap_in_fault` without violating lock order.
pub fn free_swap_slot(raw_pte: u64) {
    let Some((swap_type, swap_slot, _, _, _)) = decode_swap_pte(raw_pte) else {
        return;
    };
    free_swap_slot_raw(swap_type, swap_slot);
}

fn pin_swap_slot_raw(swap_type: u8, swap_slot: u32) -> SwapPin {
    let guard = SWAP_AREAS.lock();
    let Some(area) = guard.get(swap_type as usize).and_then(SwapSlot::as_active) else {
        return SwapPin::AlreadyFreed;
    };
    area.pin_slot(swap_slot)
}

fn free_swap_slot_raw(swap_type: u8, swap_slot: u32) {
    let guard = SWAP_AREAS.lock();
    let Some(area) = guard.get(swap_type as usize).and_then(SwapSlot::as_active) else {
        return;
    };
    area.put_slot(swap_slot);
}

impl SwapArea {
    fn pin_slot(self: &Arc<Self>, swap_slot: u32) -> SwapPin {
        let Some(rc) = self.slots.get(swap_slot as usize) else {
            return SwapPin::AlreadyFreed;
        };
        let mut cur = rc.load(Ordering::Acquire);
        loop {
            if cur == 0 || cur >= SLOT_WRITING {
                return SwapPin::AlreadyFreed;
            }
            if cur >= SLOT_MAX_REFCOUNT {
                return SwapPin::Saturated;
            }
            match rc.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return SwapPin::Pinned(Arc::clone(self), swap_slot),
                Err(actual) => cur = actual,
            }
        }
    }

    fn put_slot(&self, swap_slot: u32) {
        let Some(rc) = self.slots.get(swap_slot as usize) else {
            return;
        };
        let mut cur = rc.load(Ordering::Acquire);
        loop {
            if cur == 0 || cur >= SLOT_WRITING {
                return;
            }
            match rc.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    if cur == 1 {
                        self.used_slots.fetch_sub(1, Ordering::AcqRel);
                    }
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Write one 4 KiB kernel/tmpfs data page into an active swap area and return
/// its opaque non-zero swap key.
///
/// MUST be called in safe process/kthread context with no inode or MM locks held.
pub fn swap_out_kernel_page(data: &[u8; 4096]) -> Result<u64, SyscallError> {
    let _activity = SwapActivity::enter();
    if !has_active_swap() {
        return Err(SyscallError::ENOSPC);
    }
    let cb = swap_callbacks()?;
    let Some((area, swap_type, swap_slot)) = alloc_swap_slot() else {
        return Err(SyscallError::ENOSPC);
    };
    area.write_claimed_page(swap_slot, data, cb.write_at)?;
    mm::reclaim::record_swap_out(1);
    mm::reclaim::record_shmem_swap_out(1);
    Ok(encode_kernel_swap_key(swap_type, swap_slot))
}

/// Read one 4 KiB kernel/tmpfs data page back from swap storage without freeing
/// its slot (caller calls [`free_kernel_swap_slot`] once the restored page is
/// committed into the owning inode).
///
/// MUST be called in safe process/kthread context with no inode or MM locks held.
pub fn swap_in_kernel_page(key: u64, dst: &mut [u8; 4096]) -> Result<(), SyscallError> {
    let _activity = SwapActivity::enter();
    let (swap_type, swap_slot) = decode_kernel_swap_key(key).ok_or(SyscallError::EINVAL)?;
    let cb = swap_callbacks()?;
    let (area, slot) = match pin_swap_slot_raw(swap_type, swap_slot) {
        SwapPin::Pinned(a, s) => (a, s),
        SwapPin::AlreadyFreed => return Err(SyscallError::ENOENT),
        SwapPin::Saturated => return Err(SyscallError::EAGAIN),
    };
    let byte_offset = (slot as u64).checked_mul(4096).ok_or_else(|| {
        free_swap_slot_raw(swap_type, slot);
        SyscallError::EINVAL
    })?;
    let read_res = (cb.read_at)(&area.file, byte_offset, dst);
    free_swap_slot_raw(swap_type, slot);
    match read_res {
        Ok(n) if n == 4096 => {
            mm::reclaim::record_swap_in(1);
            mm::reclaim::record_shmem_swap_in(1);
            Ok(())
        }
        Ok(_) => Err(SyscallError::EIO),
        Err(err) => Err(err),
    }
}

/// Increment the reference count of a kernel-owned swap slot (`tmpfs`/shmem)
/// while the caller holds its inode lock so a concurrent swap-in cannot free
/// the slot before we finish reading it.
///
/// Strict leaf operation: acquires only `SWAP_AREAS` briefly, never allocates.
pub fn dup_kernel_swap_slot(key: u64) -> bool {
    let Some((swap_type, swap_slot)) = decode_kernel_swap_key(key) else {
        return false;
    };
    matches!(
        pin_swap_slot_raw(swap_type, swap_slot),
        SwapPin::Pinned(_, _)
    )
}

/// Release a kernel-owned swap slot previously allocated by [`swap_out_kernel_page`].
pub fn free_kernel_swap_slot(key: u64) {
    if let Some((swap_type, swap_slot)) = decode_kernel_swap_key(key) {
        free_swap_slot_raw(swap_type, swap_slot);
    }
}

/// Error returned by [`handle_swap_in_fault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapInError {
    /// Transient contention or already resolved by a sibling thread; retry instruction.
    Retry,
    /// Permanent I/O or OOM error; deliver fatal signal.
    Fatal,
}

/// Detailed swap-in error for syscall callers that must distinguish allocation
/// exhaustion (`ENOMEM`) from permanent invalid-mapping / I/O faults (`EFAULT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapInSyscallError {
    /// Transient contention or reclaim succeeded; retry resolution.
    Retry,
    /// Physical frame or buffer allocation failed after bounded reclaim.
    OutOfMemory,
    /// Permanent swap I/O, `PROT_NONE` swap PTE, or metadata failure.
    Fatal,
}

/// Internal swap-in error distinguishing transient memory exhaustion
/// (`NeedsReclaim`) from permanent I/O / PTE faults (`Fatal`) (#445).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwapInInnerError {
    Retry,
    /// Hard memcg denial must not trigger global OOM reclaim.
    ChargeDenied,
    NeedsReclaim,
    Fatal,
}

#[inline]
fn resolve_swap_in_inner_error(
    pid: ProcessId,
    fault_addr: usize,
    err: SwapInInnerError,
    reclaim_fn: impl FnOnce(ProcessId, usize) -> bool,
) -> SwapInError {
    match err {
        SwapInInnerError::Retry => SwapInError::Retry,
        SwapInInnerError::Fatal | SwapInInnerError::ChargeDenied => SwapInError::Fatal,
        SwapInInnerError::NeedsReclaim => {
            if reclaim_fn(pid, fault_addr) {
                SwapInError::Retry
            } else {
                SwapInError::Fatal
            }
        }
    }
}

fn swap_pte_still_matches(process: &ProcessArc, page_base: usize, expected_swap_pte: u64) -> bool {
    let proc = process.lock();
    if proc.state == ProcessState::Terminated || proc.memory_space == 0 {
        return false;
    }
    let root_phys = proc.memory_space as u64;
    let user_root_phys = proc.user_memory_space as u64;
    let _mm_guard = proc.mm.lock();
    let virt = VirtAddr::new((page_base & !0xfff) as u64);
    let matches = unsafe {
        with_user_root_manager_sync(root_phys, user_root_phys, |mgr| -> (bool, bool) {
            (
                mgr.read_raw_user_pte(virt) == Some(expected_swap_pte),
                false,
            )
        })
    };
    // Fail closed (`true`) if the page-table lock/lookup could not confirm the
    // live PTE changed; only return `false` when the PTE is proven resolved or
    // the process exited.
    matches.unwrap_or(true)
}

#[inline]
fn resolve_swap_in_fault_outcome<T>(
    pid: ProcessId,
    fault_addr: usize,
    outcome: Result<T, SwapInInnerError>,
    reclaim_fn: impl FnOnce(ProcessId, usize) -> bool,
    pte_still_matches: impl FnOnce() -> bool,
    clear_streak_fn: impl FnOnce(ProcessId, usize),
) -> Result<(), SwapInError> {
    match outcome {
        Ok(_) => {
            clear_streak_fn(pid, fault_addr);
            Ok(())
        }
        Err(SwapInInnerError::NeedsReclaim) => {
            if reclaim_fn(pid, fault_addr) {
                Err(SwapInError::Retry)
            } else if !pte_still_matches() {
                clear_streak_fn(pid, fault_addr);
                Ok(())
            } else {
                Err(SwapInError::Fatal)
            }
        }
        Err(err) => Err(resolve_swap_in_inner_error(
            pid, fault_addr, err, reclaim_fn,
        )),
    }
}

/// Synchronously swap in a page for `pid` at `fault_addr` matching `expected_swap_pte`.
///
/// # Safety / Caller Contract
///
/// MUST be called with **no kernel spinlocks held** and interrupts enabled (`IF=1`),
/// because this function allocates physical frames and performs blocking VFS `read_at`.
pub fn handle_swap_in_fault(
    pid: ProcessId,
    fault_addr: usize,
    expected_swap_pte: u64,
) -> Result<(), SwapInError> {
    let process = get_process(pid).ok_or(SwapInError::Fatal)?;
    let page_base = fault_addr & !0xfff;
    let outcome =
        swap_in_page_for_process_inner(&process, page_base, expected_swap_pte, false, false);
    resolve_swap_in_fault_outcome(
        pid,
        fault_addr,
        outcome,
        crate::fork::reclaim_for_page_fault_bounded,
        || swap_pte_still_matches(&process, page_base, expected_swap_pte),
        crate::fork::clear_pf_reclaim_streak,
    )
}

/// Syscall-oriented variant of [`handle_swap_in_fault`] that preserves
/// allocation exhaustion as [`SwapInSyscallError::OutOfMemory`] instead of
/// collapsing it into [`SwapInSyscallError::Fatal`].
///
/// # Safety / Caller Contract
///
/// MUST be called with **no kernel spinlocks held** and interrupts enabled (`IF=1`).
pub fn handle_swap_in_fault_for_syscall(
    pid: ProcessId,
    fault_addr: usize,
    expected_swap_pte: u64,
) -> Result<(), SwapInSyscallError> {
    let process = get_process(pid).ok_or(SwapInSyscallError::Fatal)?;
    let page_base = fault_addr & !0xfff;
    let outcome =
        swap_in_page_for_process_inner(&process, page_base, expected_swap_pte, false, false);
    match outcome {
        Ok(_) => {
            crate::fork::clear_pf_reclaim_streak(pid, fault_addr);
            Ok(())
        }
        Err(SwapInInnerError::Retry) => Err(SwapInSyscallError::Retry),
        Err(SwapInInnerError::NeedsReclaim) => {
            if crate::fork::reclaim_for_page_fault_bounded(pid, fault_addr) {
                Err(SwapInSyscallError::Retry)
            } else if !swap_pte_still_matches(&process, page_base, expected_swap_pte) {
                crate::fork::clear_pf_reclaim_streak(pid, fault_addr);
                Ok(())
            } else {
                Err(SwapInSyscallError::OutOfMemory)
            }
        }
        Err(SwapInInnerError::ChargeDenied) => Err(SwapInSyscallError::OutOfMemory),
        Err(SwapInInnerError::Fatal) => Err(SwapInSyscallError::Fatal),
    }
}

#[inline]
fn is_current_address_space(memory_space: usize, user_memory_space: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let active = x86_64::registers::control::Cr3::read()
            .0
            .start_address()
            .as_u64() as usize;
        active == memory_space || (user_memory_space != 0 && active == user_memory_space)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (memory_space, user_memory_space);
        false
    }
}

/// Core swap-in implementation shared by `#PF` (`handle_swap_in_fault`), `mlock`,
/// `usercopy`, and `swapoff`.
///
/// Swap in a page for a remote reader/writer (`ptrace`, `process_vm_readv/writev`,
/// `/proc/[pid]/mem`) outside all process/mm/page-table locks.
pub(crate) fn swap_in_remote_page(
    process: &ProcessArc,
    page_base: usize,
    expected_swap_pte: u64,
) -> Result<bool, SwapInError> {
    let mut reclaim_retries = 0usize;
    loop {
        match swap_in_page_for_process_inner(process, page_base, expected_swap_pte, false, false) {
            Ok(resolved) => return Ok(resolved),
            Err(SwapInInnerError::Retry) => return Err(SwapInError::Retry),
            Err(SwapInInnerError::NeedsReclaim) if reclaim_retries < 4 => {
                reclaim_retries += 1;
                if !crate::fork::reclaim_for_page_fault() {
                    if !swap_pte_still_matches(process, page_base, expected_swap_pte) {
                        return Ok(false);
                    }
                    return Err(SwapInError::Fatal);
                }
            }
            Err(SwapInInnerError::NeedsReclaim) => {
                if !swap_pte_still_matches(process, page_base, expected_swap_pte) {
                    return Ok(false);
                }
                return Err(SwapInError::Fatal);
            }
            Err(SwapInInnerError::Fatal | SwapInInnerError::ChargeDenied) => {
                return Err(SwapInError::Fatal);
            }
        }
    }
}

/// Keep the PT lock strictly inside `install`. Both the fault and swapoff
/// paths reserve memory.current before publishing a frame. A lost PTE race
/// rolls back the reservation and leaves the swap charge with the winner.
fn commit_swap_in(
    mm: &mut crate::process::MmState,
    owner: u64,
    lazy: bool,
    install: impl FnOnce() -> bool,
) -> Result<bool, SwapInInnerError> {
    const PAGE: u64 = 4096;
    crate::cgroup::try_charge_memory_precharge(owner, PAGE)
        .map_err(|_| SwapInInnerError::ChargeDenied)?;
    if !install() {
        crate::cgroup::uncharge_memory(owner, PAGE);
        return Ok(false);
    }
    mm.remove_swap_charges(owner, 1);
    if lazy {
        mm.lazy_anon_resident_bytes = mm.lazy_anon_resident_bytes.saturating_add(PAGE);
    }
    crate::cgroup::commit_memory_peak(owner);
    Ok(true)
}

/// Returns `Ok(true)` if the Swap PTE was replaced or cleared, `Ok(false)` if the
/// slot/PTE was already resolved or the process exited, or `Err(SwapInInnerError)`.
fn swap_in_page_for_process_inner(
    process: &ProcessArc,
    page_base: usize,
    expected_swap_pte: u64,
    for_swapoff: bool,
    allow_transient: bool,
) -> Result<bool, SwapInInnerError> {
    let _activity = SwapActivity::enter();
    let (_, _, prot_r, prot_w, prot_x) =
        decode_swap_pte(expected_swap_pte).ok_or(SwapInInnerError::Fatal)?;
    let cb = swap_callbacks().map_err(|_| SwapInInnerError::Fatal)?;

    // Pin the swap slot (+1 refcount) before VFS read so a racing sibling
    // swapping in the same page cannot free and reallocate the slot under us.
    let (area, swap_slot) = match pin_swap_slot_for_read(expected_swap_pte) {
        SwapPin::Pinned(area, slot) => (area, slot),
        SwapPin::AlreadyFreed => return Ok(false),
        SwapPin::Saturated => return Err(SwapInInnerError::Retry),
    };

    // Guard to guarantee our in-flight reader pin is always released on any exit path.
    struct SwapPinGuard(u64);
    impl Drop for SwapPinGuard {
        fn drop(&mut self) {
            free_swap_slot(self.0);
        }
    }
    let _pin_guard = SwapPinGuard(expected_swap_pte);

    // Allocate staging buffer on heap (keeps 16 KiB kernel stack tiny during #PF).
    // Transient heap/slab pressure is recoverable via direct reclaim (#445).
    let mut page_buf = alloc_zeroed_page_buf().map_err(|_| SwapInInnerError::NeedsReclaim)?;

    let offset = (swap_slot as u64)
        .checked_mul(4096)
        .ok_or(SwapInInnerError::Fatal)?;
    let read_bytes = (cb.read_at)(&area.file, offset, page_buf.as_mut_slice())
        .map_err(|_| SwapInInnerError::Fatal)?;
    if read_bytes < 4096 {
        return Err(SwapInInnerError::Fatal);
    }

    // Allocate the destination 4 KiB physical frame and copy the swapped-in data.
    // Transient physical exhaustion or allocator Busy is recoverable via reclaim (#445).
    let mut frame_alloc = FrameAllocator::new();
    let new_frame = frame_alloc
        .allocate_frame()
        .ok_or(SwapInInnerError::NeedsReclaim)?;
    let new_phys = new_frame.start_address().as_u64() as usize;
    let Some(dst_virt) = mm::try_phys_to_virt(new_frame.start_address(), 4096) else {
        frame_alloc.deallocate_frame(new_frame);
        return Err(SwapInInnerError::Fatal);
    };
    unsafe {
        core::ptr::copy_nonoverlapping(page_buf.as_ptr(), dst_virt.as_mut_ptr::<u8>(), 4096);
    }
    core::sync::atomic::compiler_fence(Ordering::Release);

    // Acquire Process -> MmState -> AS_PT_LOCK and install the present PTE ONLY
    // if the leaf PTE still equals `expected_swap_pte`.
    // Freshly allocated private frames start untracked (refcount slot == 0).
    let mut pre_flushed_for_swap_out = false;
    let is_current_as;
    let result = loop {
        let proc = process.lock();
        // Allow `ProcessState::Zombie` while `memory_space != 0` so `swapoff`
        // can drain Swap PTEs owned by unreaped zombies.
        if proc.state == ProcessState::Terminated || proc.memory_space == 0 {
            drop(proc);
            if PAGE_REF_COUNT.release(new_phys).should_free_unmapped() {
                frame_alloc.deallocate_frame(new_frame);
            }
            return Ok(false);
        }
        let root_phys = proc.memory_space as u64;
        let user_root_phys = proc.user_memory_space as u64;
        let cur_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
        let mut mm_guard = proc.mm.lock();
        if mm_guard.fork_in_progress {
            drop(mm_guard);
            drop(proc);
            if PAGE_REF_COUNT.release(new_phys).should_free_unmapped() {
                frame_alloc.deallocate_frame(new_frame);
            }
            return Err(SwapInInnerError::Retry);
        }
        // If a concurrent `swap_out_user_range_inner` holds `swap_out_in_progress`,
        // its `DeferredSwapFreeBatch` may not have flushed the old read-only TLB
        // entry for `page_base` yet. Because `_pin_guard` pins `expected_swap_pte`
        // (PRESENT == 0), shooting down all CPUs BEFORE publishing the replacement
        // PTE guarantees zero CPUs retain a stale translation to the old frame once
        // the new writable mapping becomes visible.
        if mm_guard.swap_out_in_progress && !pre_flushed_for_swap_out {
            drop(mm_guard);
            drop(proc);
            let virt = VirtAddr::new(page_base as u64);
            if cur_as {
                mm::tlb_shootdown::flush_current_as_page(virt);
            } else {
                mm::tlb_shootdown::flush_address_space_page(PhysAddr::new(root_phys), virt);
            }
            pre_flushed_for_swap_out = true;
            continue;
        }
        is_current_as = cur_as;

        // Look up live VMA metadata so transient operations (`mprotect`/`mremap`)
        // force a clean retry and saved swap prot bits never exceed live VMA perms.
        let vma_entry = mm_guard
            .mmap_regions
            .range(..=page_base)
            .next_back()
            .and_then(|(&base, &entry)| {
                (page_base < base.saturating_add(entry.len())).then_some(entry)
            });
        if !allow_transient && vma_entry.is_some_and(|e| e.has_transient()) {
            drop(mm_guard);
            drop(proc);
            if PAGE_REF_COUNT.release(new_phys).should_free_unmapped() {
                frame_alloc.deallocate_frame(new_frame);
            }
            return Err(SwapInInnerError::Retry);
        }

        let (eff_r, eff_w, eff_x) = match vma_entry {
            Some(entry) => (
                prot_r && entry.prot_read(),
                prot_w && entry.prot_write(),
                prot_x && entry.prot_exec(),
            ),
            None => (prot_r, prot_w, prot_x),
        };
        let can_install = eff_r || eff_w || eff_x;
        let virt = VirtAddr::new(page_base as u64);

        let flags = if can_install {
            let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if eff_w {
                flags |= PageTableFlags::WRITABLE;
            }
            if !eff_x {
                flags |= PageTableFlags::NO_EXECUTE;
            }
            flags
        } else if for_swapoff {
            // Preserve the data of an inaccessible leaf without granting access.
            PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE
        } else {
            break Err(SwapInInnerError::Fatal);
        };
        let raw = (new_phys as u64) | flags.bits();
        let lazy = vma_entry.is_some_and(|entry| entry.is_lazy_anon());
        let result = commit_swap_in(&mut mm_guard, proc.cgroup_id, lazy, || unsafe {
            with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                let installed = mgr.read_raw_user_pte(virt) == Some(expected_swap_pte)
                    && mgr.write_raw_user_pte_no_flush(virt, raw).is_ok();
                (installed, false)
            }) == Some(true)
        });
        // A concurrent resolver may have consumed the last byte of room in
        // memory.max before we obtained the MM lock. Its success wins.
        if result == Err(SwapInInnerError::ChargeDenied)
            && unsafe {
                mm::page_table::with_user_root_manager(root_phys, |mgr| {
                    mgr.read_raw_user_pte(virt) != Some(expected_swap_pte)
                })
            } == Some(true)
        {
            break Ok(false);
        }
        break result;
    };

    if result == Ok(true) {
        if is_current_as && !pre_flushed_for_swap_out {
            mm::tlb_shootdown::flush_page_local(VirtAddr::new(page_base as u64));
        }
        mm::reclaim::record_swap_in(1);
        // Release the PTE's own reference to the swap slot (`_pin_guard` releases our reader pin).
        free_swap_slot(expected_swap_pte);
    } else if PAGE_REF_COUNT.release(new_phys).should_free_unmapped() {
        frame_alloc.deallocate_frame(new_frame);
    }
    result
}

/// Swap in all Swap PTEs within `[start, start + len)` for `process` (used by `mlock`).
pub fn swap_in_user_range(
    process: &ProcessArc,
    start: usize,
    len: usize,
) -> Result<usize, SyscallError> {
    if !has_active_swap() || len == 0 {
        return Ok(0);
    }
    let Some(end) = start.checked_add(len) else {
        return Err(SyscallError::EINVAL);
    };
    if end > crate::usercopy::USER_SPACE_TOP {
        return Err(SyscallError::EINVAL);
    }

    let mut swapped_in = 0usize;
    let mut cur = start & !0xfff;
    while cur < end {
        let mut batch = [(0usize, 0u64); 32];
        let mut batch_len = 0usize;
        let scan_end = end.min(cur.saturating_add(32 * 4096));
        {
            let proc = process.lock();
            if proc.state == ProcessState::Terminated || proc.memory_space == 0 {
                return Ok(swapped_in);
            }
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let _mm_guard = proc.mm.lock();
            unsafe {
                with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                    let mut va = cur;
                    while va < scan_end && batch_len < batch.len() {
                        if let Some(raw) = mgr.read_raw_user_pte(VirtAddr::new(va as u64)) {
                            if is_swap_pte(raw) {
                                batch[batch_len] = (va, raw);
                                batch_len += 1;
                            }
                        }
                        va += 4096;
                    }
                    ((), false)
                });
            }
        }

        for &(va, raw) in &batch[..batch_len] {
            let mut retries = 0usize;
            let mut reclaim_retries = 0usize;
            loop {
                match swap_in_page_for_process_inner(process, va, raw, false, true) {
                    Ok(true) => {
                        swapped_in += 1;
                        break;
                    }
                    Ok(false) => break,
                    Err(SwapInInnerError::NeedsReclaim) if reclaim_retries < 4 => {
                        reclaim_retries += 1;
                        if !crate::fork::reclaim_for_page_fault() {
                            if !swap_pte_still_matches(process, va, raw) {
                                break;
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                    }
                    Err(SwapInInnerError::NeedsReclaim) => {
                        if !swap_pte_still_matches(process, va, raw) {
                            break;
                        }
                        return Err(SyscallError::ENOMEM);
                    }
                    Err(SwapInInnerError::Retry) if retries < 8 => {
                        retries += 1;
                        crate::scheduler_hook::force_reschedule();
                    }
                    Err(SwapInInnerError::Retry) => return Err(SyscallError::EAGAIN),
                    Err(SwapInInnerError::Fatal | SwapInInnerError::ChargeDenied) => {
                        return Err(SyscallError::ENOMEM)
                    }
                }
            }
        }
        cur = scan_end;
    }
    Ok(swapped_in)
}

/// Best-effort swap-in for a Ring-0 usercopy range `[base, base + len)` on `pid`.
///
/// Called strictly outside `UserAccessGuard` / `UserCopyScope` with interrupts
/// enabled (`IF=1`) after a usercopy helper faults with `Err(())`. Returns the
/// number of Swap PTEs successfully brought back into RAM (up to 64 per call).
pub fn try_swap_in_user_range_for_pid(pid: ProcessId, base: usize, len: usize) -> usize {
    try_swap_in_user_range_for_pid_access(pid, base, len, false)
}

/// Access-aware variant of [`try_swap_in_user_range_for_pid`] used by the
/// guarded usercopy slow path after unwinding from a `#PF` in schedulable
/// (`IF=1`) context. Also waits cooperatively if any page in the range is
/// transiently write-protected by `PTE_SWAP_WP`.
pub fn try_swap_in_user_range_for_pid_access(
    pid: ProcessId,
    base: usize,
    len: usize,
    is_write: bool,
) -> usize {
    if (!has_active_swap() && !mm::thp::has_thp_collapse_wp_started()) || pid == 0 || len == 0 {
        return 0;
    }
    let Some(end) = base.checked_add(len) else {
        return 0;
    };
    if end > crate::usercopy::USER_SPACE_TOP {
        return 0;
    }
    let Some(process) = get_process(pid) else {
        return 0;
    };

    let page_start = base & !0xfff;
    let page_end = (end + 0xfff) & !0xfff;
    let mut resolved = 0usize;
    let mut waited_wp = false;

    loop {
        let mut batch = [(0usize, 0u64); 64];
        let mut batch_len = 0usize;
        let mut saw_swap_wp = false;
        let mut pages_checked = 0usize;
        let mut all_accessible = true;
        {
            let proc = process.lock();
            if proc.state == ProcessState::Terminated || proc.memory_space == 0 {
                return resolved;
            }
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            let _mm_guard = proc.mm.lock();
            unsafe {
                with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                    let mut va = page_start;
                    while va < page_end && batch_len < batch.len() {
                        pages_checked += 1;
                        let mut page_accessible = false;
                        let virt = VirtAddr::new(va as u64);
                        if let Some(raw) = mgr.read_raw_user_pte(virt) {
                            if is_swap_pte(raw) {
                                batch[batch_len] = (va, raw);
                                batch_len += 1;
                            } else if (raw & PageTableFlags::PRESENT.bits()) != 0 {
                                if (raw & mm::page_table::PTE_SWAP_WP.bits()) != 0 {
                                    saw_swap_wp = true;
                                } else if (raw & PageTableFlags::USER_ACCESSIBLE.bits()) != 0
                                    && (raw & mm::page_table::PTE_UFFD_WP.bits()) == 0
                                    && (!is_write
                                        || (raw
                                            & (PageTableFlags::WRITABLE.bits()
                                                | crate::fork::cow_flag().bits()))
                                            != 0)
                                {
                                    page_accessible = true;
                                }
                            }
                        } else if let Some(mm::page_table::UserLeafEntry::Huge2M {
                            flags, ..
                        }) = mgr.inspect_user_leaf(virt)
                        {
                            if flags
                                .contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
                                && !flags.contains(mm::page_table::PTE_UFFD_WP)
                                && (!is_write
                                    || flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(crate::fork::cow_flag()))
                            {
                                page_accessible = true;
                            }
                        }
                        if !page_accessible {
                            all_accessible = false;
                        }
                        va += 4096;
                    }
                    ((), false)
                });
            }
        }

        for &(va, raw) in &batch[..batch_len] {
            let mut reclaim_retries = 0usize;
            loop {
                match swap_in_page_for_process_inner(&process, va, raw, false, false) {
                    Ok(true) => {
                        resolved += 1;
                        break;
                    }
                    Err(SwapInInnerError::NeedsReclaim) if reclaim_retries < 4 => {
                        reclaim_retries += 1;
                        if !crate::fork::reclaim_for_page_fault() {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }

        if !saw_swap_wp {
            if resolved == 0 && pages_checked > 0 && (waited_wp || all_accessible) {
                // Either transient `PTE_SWAP_WP` cleared while we waited, or
                // every page in the faulted range is already present and
                // accessible (e.g. `PTE_SWAP_WP` rolled back before we looked):
                // tell usercopy to retry without masking any missing ELF pages.
                resolved = 1;
            }
            break;
        }
        waited_wp = true;
        if crate::signal::pending_fatal_signal(pid).is_some() {
            break;
        }
        let caller_is_zombie = current_pid().is_some_and(|cur_pid| {
            get_process(cur_pid).is_some_and(|p| {
                matches!(
                    p.lock().state,
                    ProcessState::Zombie | ProcessState::Terminated
                )
            })
        });
        if caller_is_zombie {
            // A Zombie task is not requeued by `Scheduler::prepare_switch`;
            // avoid yielding away from an active exit teardown continuation.
            core::hint::spin_loop();
        } else {
            crate::scheduler_hook::force_reschedule();
        }
    }
    resolved
}

/// Pre-fault/swap-in a self-exiting task's robust-futex list head, nodes,
/// `list_op_pending`, and referenced futex words while the task is still in
/// `ProcessState::Running` (`IF=1`) and `mm.swap_out_inhibit > 0` prevents
/// re-eviction. Bounded to 256 nodes; stops fail-closed on malformed pointers.
pub(crate) fn pre_swap_in_robust_list_for_current(pid: ProcessId, head_addr: usize) {
    use crate::usercopy::{read_user_u64_atomic, UserAddr, MMAP_MIN_ADDR, USER_SPACE_TOP};

    if !has_active_swap()
        || head_addr < MMAP_MIN_ADDR
        || head_addr
            .checked_add(24)
            .is_none_or(|e| e >= USER_SPACE_TOP)
        || (head_addr & 7) != 0
    {
        return;
    }
    let _ = try_swap_in_user_range_for_pid_access(pid, head_addr, 24, false);
    let Ok(raw_list) = read_user_u64_atomic(UserAddr::new(head_addr)) else {
        return;
    };
    let Ok(raw_offset) = read_user_u64_atomic(UserAddr::new(head_addr + 8)) else {
        return;
    };
    let Ok(raw_pending) = read_user_u64_atomic(UserAddr::new(head_addr + 16)) else {
        return;
    };
    let futex_offset = raw_offset as i64;
    let compute_futex = |entry: usize| -> Option<usize> {
        let addr = if futex_offset >= 0 {
            entry.checked_add(futex_offset as usize)?
        } else {
            entry.checked_sub(futex_offset.checked_neg()? as usize)?
        };
        if addr >= MMAP_MIN_ADDR
            && (addr & 3) == 0
            && addr.checked_add(4).is_some_and(|e| e < USER_SPACE_TOP)
        {
            Some(addr)
        } else {
            None
        }
    };

    let mut cur = (raw_list as usize) & !1;
    let mut visited = [0usize; 256];
    let mut visited_len = 0usize;
    while cur != 0 && cur != head_addr && visited_len < visited.len() {
        if cur < MMAP_MIN_ADDR
            || (cur & 7) != 0
            || cur.checked_add(8).is_none_or(|e| e >= USER_SPACE_TOP)
            || visited[..visited_len].contains(&cur)
        {
            break;
        }
        visited[visited_len] = cur;
        visited_len += 1;
        let _ = try_swap_in_user_range_for_pid_access(pid, cur, 8, false);
        if let Some(faddr) = compute_futex(cur) {
            let _ = try_swap_in_user_range_for_pid_access(pid, faddr, 4, true);
        }
        let Ok(next_raw) = read_user_u64_atomic(UserAddr::new(cur)) else {
            break;
        };
        cur = (next_raw as usize) & !1;
    }

    let pending = (raw_pending as usize) & !1;
    if pending != 0
        && pending != head_addr
        && pending >= MMAP_MIN_ADDR
        && (pending & 7) == 0
        && pending.checked_add(8).is_some_and(|e| e < USER_SPACE_TOP)
    {
        let _ = try_swap_in_user_range_for_pid_access(pid, pending, 8, false);
        if let Some(faddr) = compute_futex(pending) {
            let _ = try_swap_in_user_range_for_pid_access(pid, faddr, 4, true);
        }
    }
}

/// Swap out eligible private anonymous pages in `[addr, addr + len)` for `process`
/// (implements `madvise(MADV_PAGEOUT)` and `process_madvise(MADV_PAGEOUT)`).
///
/// Uses the x86_64 hardware `DIRTY` bit protocol so concurrent sibling writes
/// during VFS I/O are never lost and never incur spurious `SIGSEGV`:
/// 1. Under `Process -> MmState -> AS_PT_LOCK`: verify sole-owner private anon
///    page (`PAGE_REF_COUNT == 1`), clear hardware `DIRTY` bit, release locks,
///    shoot down TLB, and copy 4 KiB into a heap staging buffer.
/// 2. Allocate swap slot and perform blocking VFS `write_at` outside ALL locks.
/// 3. Under `Process -> MmState -> AS_PT_LOCK`: re-verify live VMA & PTE still
///    map the exact same `phys` with `PAGE_REF_COUNT == 1` and `DIRTY == 0`,
///    build the Swap PTE from live permissions, install it, release locks, flush
///    TLB, and free the physical frame.
pub fn swap_out_user_range(
    process: &ProcessArc,
    start: usize,
    len: usize,
) -> Result<usize, SyscallError> {
    swap_out_user_range_inner(process, start, len, None, None, None)
}

/// Swap out a user address range ONLY if `process.mm` still matches the exact
/// `expected_mm` authorized by the caller (e.g., `process_madvise(MADV_PAGEOUT)`),
/// preventing a concurrent `execve` from paging out the replacement address space.
pub fn swap_out_user_range_for_mm(
    process: &ProcessArc,
    expected_mm: &Arc<crate::process::MmLock>,
    start: usize,
    len: usize,
) -> Result<usize, SyscallError> {
    swap_out_user_range_inner(process, start, len, None, Some(expected_mm), None)
}

/// Shared by swap-out and migration after verifying the live marker and
/// frame. Preserve any dirty bit set since write protection as well.
pub(crate) fn rollback_wp_flags(
    flags: PageTableFlags,
    was_writable: bool,
    was_dirty: bool,
    vma_writable: bool,
) -> PageTableFlags {
    let mut restored = flags & !mm::page_table::PTE_SWAP_WP;
    if was_dirty {
        restored |= PageTableFlags::DIRTY;
    }
    if was_writable
        && vma_writable
        && !restored.intersects(crate::fork::cow_flag() | mm::page_table::PTE_UFFD_WP)
    {
        restored |= PageTableFlags::WRITABLE;
    }
    restored
}

/// Restore a transiently write-protected (`PTE_SWAP_WP`) PTE if swap-out aborts
/// or rolls back before installing a Swap PTE. Restores `WRITABLE` only when
/// the live PTE still maps `expected_phys` with `PTE_SWAP_WP`, `was_writable`
/// was true, the live VMA still permits writes, and neither CoW nor UFFD-WP is
/// active.
///
/// Always targets the original `(orig_root_phys, pinned_mm)` address space,
/// resolving a surviving `CLONE_VM` sibling or `vfork` parent if `process`
/// exited or switched address spaces via `execve` while swap I/O was in flight.
fn rollback_swap_wp_pte(
    process: &ProcessArc,
    pinned_mm: &Arc<crate::process::MmLock>,
    orig_root_phys: u64,
    page_va: usize,
    expected_phys: usize,
    was_writable: bool,
    was_dirty: bool,
) {
    let virt = VirtAddr::new(page_va as u64);
    let page = Page::<Size4KiB>::containing_address(virt);

    let try_rollback_with_owner = |owner: &ProcessArc| -> Option<Option<bool>> {
        let proc = owner.lock();
        if proc.state == ProcessState::Terminated
            || proc.memory_space as u64 != orig_root_phys
            || !Arc::ptr_eq(&proc.mm, pinned_mm)
        {
            return None;
        }
        let user_root_phys = proc.user_memory_space as u64;
        let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
        let mm_guard = proc.mm.lock();
        let vma_writable = mm_guard
            .mmap_regions
            .range(..=page_va)
            .next_back()
            .is_some_and(|(&base, &entry)| {
                page_va < base.saturating_add(entry.len()) && entry.prot_write()
            });
        let updated = unsafe {
            with_user_root_manager_sync(orig_root_phys, user_root_phys, |mgr| -> (bool, bool) {
                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                    mgr.inspect_user_leaf(virt)
                else {
                    return (false, false);
                };
                if frame.start_address().as_u64() as usize != expected_phys
                    || !flags.contains(mm::page_table::PTE_SWAP_WP)
                {
                    return (false, false);
                }
                let restored = rollback_wp_flags(flags, was_writable, was_dirty, vma_writable);
                (mgr.update_flags(page, restored).is_ok(), false)
            })
        }
        .unwrap_or(false);
        Some(if updated { Some(is_current_as) } else { None })
    };

    let mut flushed_current_as: Option<bool> = None;
    if let Some(res) = try_rollback_with_owner(process) {
        flushed_current_as = res;
    } else {
        for _ in 0..4 {
            let Some(surviving) = crate::process::find_live_process_by_memory_space_and_mm(
                orig_root_phys as usize,
                pinned_mm,
            ) else {
                break;
            };
            if let Some(res) = try_rollback_with_owner(&surviving) {
                flushed_current_as = res;
                break;
            }
        }
    }

    // Clearing software-only `PTE_SWAP_WP` and optionally restoring `WRITABLE`
    // only widens permissions on the same physical frame, so remote CPUs never
    // need a cross-CPU TLB shootdown (a stale RO TLB entry faults harmlessly and
    // reloads the live PTE). Flush locally only when running in this AS (#445).
    if flushed_current_as == Some(true) {
        mm::tlb_shootdown::flush_page_local(virt);
    }
}

const SWAP_OUT_DEFER_FREE_BATCH: usize = 16;

/// Coalesces post-commit TLB shootdowns and physical frame frees across up to
/// 16 contiguous swapped-out pages so multi-page reclaim/MADV_PAGEOUT avoids
/// one cross-CPU TLB broadcast per 4 KiB page while strictly guaranteeing every
/// frame is freed AFTER its TLB shootdown completes (#445).
struct DeferredSwapFreeBatch {
    orig_root_phys: u64,
    is_current_as: bool,
    range_start: u64,
    range_end: u64,
    len: usize,
    entries: [Option<(PhysFrame<Size4KiB>, usize)>; SWAP_OUT_DEFER_FREE_BATCH],
}

impl DeferredSwapFreeBatch {
    fn new(orig_root_phys: u64) -> Self {
        Self {
            orig_root_phys,
            is_current_as: false,
            range_start: 0,
            range_end: 0,
            len: 0,
            entries: [None; SWAP_OUT_DEFER_FREE_BATCH],
        }
    }

    fn flush_with(
        &mut self,
        mut flush_range: impl FnMut(u64, bool, VirtAddr, usize),
        mut free_frame: impl FnMut(PhysFrame<Size4KiB>, usize),
    ) {
        if self.len == 0 {
            return;
        }
        let span = self.range_end.saturating_sub(self.range_start) as usize;
        // Mandatory ordering: complete TLB shootdown BEFORE releasing frames.
        flush_range(
            self.orig_root_phys,
            self.is_current_as,
            VirtAddr::new(self.range_start),
            span,
        );
        let count = self.len;
        self.len = 0;
        self.range_start = 0;
        self.range_end = 0;
        for slot in self.entries.iter_mut().take(count) {
            if let Some((frame, phys)) = slot.take() {
                free_frame(frame, phys);
            }
        }
    }

    fn flush(&mut self) {
        self.flush_with(
            |root_phys, is_current_as, start, len| {
                if is_current_as {
                    mm::tlb_shootdown::flush_current_as_range(start, len);
                } else {
                    mm::tlb_shootdown::flush_address_space_range(
                        PhysAddr::new(root_phys),
                        start,
                        len,
                    );
                }
            },
            |frame, phys| {
                if PAGE_REF_COUNT.release(phys).should_free_unmapped() {
                    FrameAllocator::new().deallocate_frame(frame);
                }
            },
        );
    }

    fn push_with(
        &mut self,
        virt: VirtAddr,
        frame: PhysFrame<Size4KiB>,
        phys: usize,
        is_current_as: bool,
        mut flush_range: impl FnMut(u64, bool, VirtAddr, usize),
        mut free_frame: impl FnMut(PhysFrame<Size4KiB>, usize),
    ) {
        let va = virt.as_u64();
        let va_end = va.saturating_add(4096);
        if self.len > 0 {
            let new_start = self.range_start.min(va);
            let new_end = self.range_end.max(va_end);
            let contiguous_span_ok =
                new_end.saturating_sub(new_start) <= (SWAP_OUT_DEFER_FREE_BATCH as u64) * 4096;
            if self.len >= SWAP_OUT_DEFER_FREE_BATCH
                || self.is_current_as != is_current_as
                || !contiguous_span_ok
            {
                self.flush_with(&mut flush_range, &mut free_frame);
            }
        }
        if self.len == 0 {
            self.is_current_as = is_current_as;
            self.range_start = va;
            self.range_end = va_end;
        } else {
            self.range_start = self.range_start.min(va);
            self.range_end = self.range_end.max(va_end);
        }
        self.entries[self.len] = Some((frame, phys));
        self.len += 1;
        if self.len >= SWAP_OUT_DEFER_FREE_BATCH {
            self.flush_with(&mut flush_range, &mut free_frame);
        }
    }

    fn push(
        &mut self,
        virt: VirtAddr,
        frame: PhysFrame<Size4KiB>,
        phys: usize,
        is_current_as: bool,
    ) {
        self.push_with(
            virt,
            frame,
            phys,
            is_current_as,
            |root_phys, cur_as, start, len| {
                if cur_as {
                    mm::tlb_shootdown::flush_current_as_range(start, len);
                } else {
                    mm::tlb_shootdown::flush_address_space_range(
                        PhysAddr::new(root_phys),
                        start,
                        len,
                    );
                }
            },
            |f, p| {
                if PAGE_REF_COUNT.release(p).should_free_unmapped() {
                    FrameAllocator::new().deallocate_frame(f);
                }
            },
        );
    }
}

impl Drop for DeferredSwapFreeBatch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Coalesces TLB invalidations after clearing hardware `ACCESSED` bits during
/// LRU second-chance promotion so cached TLB entries cannot keep `ACCESSED`
/// cleared across subsequent reclaim sweeps while avoiding one IPI per page (#445).
struct DeferredAccessedFlushBatch {
    orig_root_phys: u64,
    is_current_as: bool,
    range_start: u64,
    range_end: u64,
    len: usize,
}

impl DeferredAccessedFlushBatch {
    fn new(orig_root_phys: u64) -> Self {
        Self {
            orig_root_phys,
            is_current_as: false,
            range_start: 0,
            range_end: 0,
            len: 0,
        }
    }

    fn flush_with(&mut self, mut flush_range: impl FnMut(u64, bool, VirtAddr, usize)) {
        if self.len == 0 {
            return;
        }
        let span = self.range_end.saturating_sub(self.range_start) as usize;
        let root_phys = self.orig_root_phys;
        let is_current_as = self.is_current_as;
        let start = VirtAddr::new(self.range_start);
        self.len = 0;
        self.range_start = 0;
        self.range_end = 0;
        flush_range(root_phys, is_current_as, start, span);
    }

    fn flush(&mut self) {
        self.flush_with(|root_phys, is_current_as, start, len| {
            if is_current_as {
                mm::tlb_shootdown::flush_current_as_range(start, len);
            } else {
                mm::tlb_shootdown::flush_address_space_range(PhysAddr::new(root_phys), start, len);
            }
        });
    }

    fn push_with(
        &mut self,
        virt: VirtAddr,
        is_current_as: bool,
        mut flush_range: impl FnMut(u64, bool, VirtAddr, usize),
    ) {
        let va = virt.as_u64();
        let va_end = va.saturating_add(4096);
        if self.len > 0 {
            let new_start = self.range_start.min(va);
            let new_end = self.range_end.max(va_end);
            let contiguous_span_ok =
                new_end.saturating_sub(new_start) <= (SWAP_OUT_DEFER_FREE_BATCH as u64) * 4096;
            if self.len >= SWAP_OUT_DEFER_FREE_BATCH
                || self.is_current_as != is_current_as
                || !contiguous_span_ok
            {
                self.flush_with(&mut flush_range);
            }
        }
        if self.len == 0 {
            self.is_current_as = is_current_as;
            self.range_start = va;
            self.range_end = va_end;
        } else {
            self.range_start = self.range_start.min(va);
            self.range_end = self.range_end.max(va_end);
        }
        self.len += 1;
        if self.len >= SWAP_OUT_DEFER_FREE_BATCH {
            self.flush_with(&mut flush_range);
        }
    }

    fn push(&mut self, virt: VirtAddr, is_current_as: bool) {
        self.push_with(virt, is_current_as, |root_phys, cur_as, start, len| {
            if cur_as {
                mm::tlb_shootdown::flush_current_as_range(start, len);
            } else {
                mm::tlb_shootdown::flush_address_space_range(PhysAddr::new(root_phys), start, len);
            }
        });
    }
}

impl Drop for DeferredAccessedFlushBatch {
    fn drop(&mut self) {
        self.flush();
    }
}

#[derive(Clone, Copy)]
struct ReclaimCandidate {
    phys: usize,
    root: u64,
    cgroup: u64,
    ignore_low: bool,
}

impl ReclaimCandidate {
    fn still_eligible(self, owner: u64) -> bool {
        use crate::cgroup::MemoryProtection;
        owner == self.cgroup
            && match crate::cgroup::memory_protection_state(owner) {
                MemoryProtection::MinProtected => false,
                MemoryProtection::LowProtected => self.ignore_low,
                MemoryProtection::None => true,
            }
    }
}

fn swap_out_user_range_inner(
    process: &ProcessArc,
    start: usize,
    len: usize,
    candidate: Option<ReclaimCandidate>,
    expected_mm: Option<&Arc<crate::process::MmLock>>,
    shared_stage_buf: Option<&mut mm::AdmittedVec<u8>>,
) -> Result<usize, SyscallError> {
    if !has_active_swap() || len == 0 {
        return Ok(0);
    }
    let Ok(cb) = swap_callbacks() else {
        return Ok(0);
    };
    let Some(end) = start.checked_add(len) else {
        return Err(SyscallError::EINVAL);
    };
    if end > crate::usercopy::USER_SPACE_TOP {
        return Err(SyscallError::EINVAL);
    }

    let _activity = SwapActivity::enter();
    // Serialize concurrent `swap_out_user_range` calls on the same `MmState` so
    // two workers cannot clear hardware `DIRTY` / `PTE_SWAP_WP` bits beneath each other.
    // Capture the exact `Arc<OwnerCpuMutex<MmState>>` so `SwapOutGuard` always
    // releases the same `MmState` even if a `vfork` child detaches via `execve`.
    let (pinned_mm, orig_root_phys) = {
        let proc = process.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            || proc.memory_space == 0
        {
            return Ok(0);
        }
        let root_phys = proc.memory_space as u64;
        if let Some(expected) = candidate {
            if root_phys != expected.root || proc.cgroup_id != expected.cgroup {
                return Ok(0);
            }
        }
        if let Some(exp_mm) = expected_mm {
            if !Arc::ptr_eq(&proc.mm, exp_mm) {
                return Ok(0);
            }
        }
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm_guard = mm_arc.lock();
        if mm_guard.swap_out_in_progress
            || mm_guard.fork_in_progress
            || mm_guard.swap_out_inhibit > 0
        {
            return Ok(0);
        }
        mm_guard.swap_out_in_progress = true;
        drop(mm_guard);
        (mm_arc, root_phys)
    };
    struct SwapOutGuard(Arc<crate::process::MmLock>);
    impl Drop for SwapOutGuard {
        fn drop(&mut self) {
            self.0.lock().swap_out_in_progress = false;
        }
    }
    let _swap_out_guard = SwapOutGuard(Arc::clone(&pinned_mm));
    // Capture the address space's resident high-water mark once for the range
    // instead of scanning `mmap_regions` on every swapped-out page.
    let _ = pinned_mm.lock().sample_hiwater_rss();

    let mut owned_stage_buf;
    let stage_buf: &mut mm::AdmittedVec<u8> = match shared_stage_buf {
        Some(buf) => buf,
        None => {
            owned_stage_buf = alloc_zeroed_page_buf()?;
            &mut owned_stage_buf
        }
    };

    let stage_page: &mut [u8; 4096] = stage_buf
        .as_mut_slice()
        .try_into()
        .map_err(|_| SyscallError::EINVAL)?;
    let mut swapped_out = 0usize;
    let mut pages_visited = 0usize;
    let mut deferred_frees = DeferredSwapFreeBatch::new(orig_root_phys);
    let mut deferred_accessed_flushes = DeferredAccessedFlushBatch::new(orig_root_phys);
    let mut cur = start & !0xfff;
    while cur < end {
        if pages_visited > 0 && (pages_visited & 15) == 0 {
            // Flush any deferred swap-out TLB shootdowns & frames before
            // rescheduling so frames are promptly returned to the buddy pool.
            deferred_frees.flush();
            deferred_accessed_flushes.flush();
            if let Some(pid) = current_pid() {
                if crate::signal::pending_fatal_signal(pid).is_some() {
                    break;
                }
            }
            crate::scheduler_hook::force_reschedule();
        }
        pages_visited += 1;

        let virt = VirtAddr::new(cur as u64);

        // Step 1a: Validate VMA + PTE (and candidate phys/as_id if provided),
        // then quiesce concurrent writers via transient write-protection
        // (`PTE_SWAP_WP`, clearing `WRITABLE` and `DIRTY`) so no CPU can store
        // to the frame between snapshot copy and Swap PTE commit.
        enum Step1Outcome {
            Candidate {
                phys: usize,
                is_current_as: bool,
                was_writable: bool,
                was_dirty: bool,
                wp_installed: bool,
            },
            AccessedCleared {
                phys: usize,
                is_current_as: bool,
            },
            Skip,
        }
        let step1: Step1Outcome = {
            let proc = process.lock();
            if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc.memory_space as u64 != orig_root_phys
                || !Arc::ptr_eq(&proc.mm, &pinned_mm)
            {
                return Ok(swapped_out);
            }
            let root_phys = orig_root_phys;
            let user_root_phys = proc.user_memory_space as u64;
            let is_current_as = is_current_address_space(proc.memory_space, proc.user_memory_space);
            let ctid = proc.clear_child_tid as usize;
            let self_clear_tid_on_page =
                ctid != 0 && ctid < cur.saturating_add(4096) && ctid.saturating_add(4) > cur;
            let mm_guard = proc.mm.lock();
            if mm_guard.fork_in_progress {
                return Ok(swapped_out);
            }
            if self_clear_tid_on_page
                || (mm_guard.vvar_va != 0 && cur == mm_guard.vvar_va)
                || (mm_guard.vdso_va != 0 && cur == mm_guard.vdso_va)
                || mm_guard.is_secret_page(cur)
                || mm_guard.is_range_sealed(cur, cur + 4096)
            {
                Step1Outcome::Skip
            } else {
                let vma_ok = mm_guard.mmap_regions.range(..=cur).next_back().is_some_and(
                    |(&base, &entry)| {
                        cur < base.saturating_add(entry.len()) && swap_vma_eligible(entry)
                    },
                );
                if vma_ok {
                    let page = Page::<Size4KiB>::containing_address(virt);
                    let pt_res = unsafe {
                        with_user_root_manager_sync(
                            root_phys,
                            user_root_phys,
                            |mgr| -> (Step1Outcome, bool) {
                                // Skip 2 MiB huge pages; only swap 4 KiB private anonymous leaves.
                                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                    mgr.inspect_user_leaf(virt)
                                else {
                                    return (Step1Outcome::Skip, false);
                                };
                                if !flags.contains(
                                    PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                                ) || flags.contains(mm::page_table::PTE_UFFD_WP)
                                    || flags.contains(mm::page_table::PTE_SWAP_WP)
                                    || crate::vdso::is_shared_frame(frame)
                                {
                                    return (Step1Outcome::Skip, false);
                                }
                                let phys = frame.start_address().as_u64() as usize;
                                if let Some(expected) = candidate {
                                    if phys != expected.phys {
                                        return (Step1Outcome::Skip, false);
                                    }
                                }
                                if !PAGE_REF_COUNT.is_sole_owner(phys) {
                                    return (Step1Outcome::Skip, false);
                                }
                                // Clear the hardware bit here and record one real
                                // reference after leaving the page-table lock.
                                if candidate.is_some() && flags.contains(PageTableFlags::ACCESSED) {
                                    let cleared = flags & !PageTableFlags::ACCESSED;
                                    if mgr.update_flags(page, cleared).is_err() {
                                        return (Step1Outcome::Skip, false);
                                    }
                                    return (
                                        Step1Outcome::AccessedCleared {
                                            phys,
                                            is_current_as,
                                        },
                                        false,
                                    );
                                }
                                // Quiesce concurrent writers and detect any intervening
                                // `mprotect` permission transitions on both writable and
                                // initially read-only candidates: clear WRITABLE and DIRTY
                                // and mark `PTE_SWAP_WP` unconditionally so any `mprotect`
                                // overwrites the marker and invalidates the snapshot, and
                                // concurrent writes return `CowFaultResult::SwapOutInProgress`
                                // until Swap PTE commit or rollback completes.
                                let was_writable = flags.contains(PageTableFlags::WRITABLE);
                                let was_dirty = flags.contains(PageTableFlags::DIRTY);
                                let needs_wp = true;
                                let mut quiesced_flags = flags & !PageTableFlags::DIRTY;
                                quiesced_flags.remove(PageTableFlags::WRITABLE);
                                quiesced_flags.insert(mm::page_table::PTE_SWAP_WP);
                                if quiesced_flags != flags
                                    && mgr.update_flags(page, quiesced_flags).is_err()
                                {
                                    return (Step1Outcome::Skip, false);
                                }
                                (
                                    Step1Outcome::Candidate {
                                        phys,
                                        is_current_as,
                                        was_writable,
                                        was_dirty,
                                        wp_installed: needs_wp,
                                    },
                                    false,
                                )
                            },
                        )
                    };
                    pt_res.unwrap_or(Step1Outcome::Skip)
                } else {
                    Step1Outcome::Skip
                }
            }
        };

        let (cand_phys, cand_is_current_as, cand_was_writable, cand_was_dirty, cand_wp_installed) =
            match step1 {
                Step1Outcome::Candidate {
                    phys,
                    is_current_as,
                    was_writable,
                    was_dirty,
                    wp_installed,
                } => (phys, is_current_as, was_writable, was_dirty, wp_installed),
                Step1Outcome::AccessedCleared {
                    phys,
                    is_current_as,
                } => {
                    // Coalesce TLB invalidations across up to 16 contiguous
                    // ACCESSED-cleared pages so cached TLB hits cannot leave
                    // ACCESSED cleared on actively used pages while avoiding
                    // one cross-CPU TLB broadcast per 4 KiB page (#445).
                    deferred_accessed_flushes.push(virt, is_current_as);
                    let _ = mm::reclaim::lru_mark_accessed(phys as u64);
                    cur += 4096;
                    continue;
                }
                Step1Outcome::Skip => {
                    cur += 4096;
                    continue;
                }
            };

        // RAII guard guaranteeing `PTE_SWAP_WP` is always rolled back (restoring
        // `WRITABLE` if still appropriate) on any non-commit exit path.
        // Declared inside the loop so it always drops BEFORE `_swap_out_guard`
        // clears `swap_out_in_progress`.
        struct SwapWpRollbackGuard<'a> {
            process: &'a ProcessArc,
            pinned_mm: &'a Arc<crate::process::MmLock>,
            orig_root_phys: u64,
            page_va: usize,
            expected_phys: usize,
            was_writable: bool,
            was_dirty: bool,
            active: bool,
        }
        impl Drop for SwapWpRollbackGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    rollback_swap_wp_pte(
                        self.process,
                        self.pinned_mm,
                        self.orig_root_phys,
                        self.page_va,
                        self.expected_phys,
                        self.was_writable,
                        self.was_dirty,
                    );
                }
            }
        }
        let mut wp_guard = SwapWpRollbackGuard {
            process,
            pinned_mm: &pinned_mm,
            orig_root_phys,
            page_va: cur,
            expected_phys: cand_phys,
            was_writable: cand_was_writable,
            was_dirty: cand_was_dirty,
            active: cand_wp_installed,
        };

        // Check sibling threads' `clear_child_tid` registrations ONLY once we
        // have confirmed a real resident candidate (never on untouched lazy
        // anonymous pages) so `MADV_PAGEOUT` over large sparse mappings stays
        // free of per-page `PROCESS_TABLE` scans.
        if crate::process::mm_has_clear_child_tid_on_page(&pinned_mm, cur) {
            cur += 4096;
            continue;
        }

        // Complete TLB shootdown across CPUs running this AS BEFORE snapshotting
        // whenever WRITABLE or DIRTY was cleared so NO CPU retains a writable
        // TLB entry for `virt`. Already read-only & clean leaves cannot be
        // written through any cached TLB entry (#445).
        if cand_was_writable || cand_was_dirty {
            if cand_is_current_as {
                mm::tlb_shootdown::flush_current_as_page(virt);
            } else {
                mm::tlb_shootdown::flush_address_space_page(PhysAddr::new(orig_root_phys), virt);
            }
        }

        // Step 1b: Re-check PTE still maps `cand.phys` with refcount 1 and copy
        // its 4 KiB contents into our heap staging buffer while `mm_guard` +
        // `AS_PT_LOCK` keep `cand.phys` alive.
        let copied = {
            let proc = process.lock();
            if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc.memory_space as u64 != orig_root_phys
                || !Arc::ptr_eq(&proc.mm, &pinned_mm)
            {
                false
            } else {
                let root_phys = orig_root_phys;
                let user_root_phys = proc.user_memory_space as u64;
                let mm_guard = proc.mm.lock();
                if mm_guard.fork_in_progress {
                    false
                } else {
                    unsafe {
                        with_user_root_manager_sync(
                            root_phys,
                            user_root_phys,
                            |mgr| -> (bool, bool) {
                                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                    mgr.inspect_user_leaf(virt)
                                else {
                                    return (false, false);
                                };
                                if frame.start_address().as_u64() as usize != cand_phys
                                    || flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(PageTableFlags::DIRTY)
                                    || (cand_wp_installed
                                        && !flags.contains(mm::page_table::PTE_SWAP_WP))
                                    || !PAGE_REF_COUNT.is_sole_owner(cand_phys)
                                {
                                    return (false, false);
                                }
                                let Some(src_virt) =
                                    mm::try_phys_to_virt(frame.start_address(), 4096)
                                else {
                                    return (false, false);
                                };
                                core::ptr::copy_nonoverlapping(
                                    src_virt.as_ptr::<u8>(),
                                    stage_page.as_mut_ptr(),
                                    4096,
                                );
                                (true, false)
                            },
                        )
                    }
                    .unwrap_or(false)
                }
            }
        };
        if !copied {
            cur += 4096;
            continue;
        }

        // Step 2: Allocate swap slot and write the 4 KiB page to swap outside ALL locks.
        let Some((area, swap_type, swap_slot)) = alloc_swap_slot() else {
            // All swap areas full.
            break;
        };
        if area
            .write_claimed_page(swap_slot, stage_page, cb.write_at)
            .is_err()
        {
            cur += 4096;
            continue;
        }
        // Publication transferred the writer's reference to this attempt.
        // All later cancellations use the ordinary reference release.
        let slot_token = encode_swap_pte(swap_type, swap_slot, true, false, false);
        if crate::process::mm_has_clear_child_tid_on_page(&pinned_mm, cur) {
            free_swap_slot(slot_token);
            cur += 4096;
            continue;
        }

        // Step 3: Re-validate live VMA and PTE under Process -> MmState -> AS_PT_LOCK,
        // compute Swap PTE protection bits from the LIVE state, and atomically install.
        let frame_to_free: Option<(PhysFrame<Size4KiB>, bool)> = {
            let proc = process.lock();
            if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
                || proc.memory_space as u64 != orig_root_phys
                || !Arc::ptr_eq(&proc.mm, &pinned_mm)
                || area.swapoff_in_progress.load(Ordering::Acquire)
                || candidate.is_some_and(|expected| !expected.still_eligible(proc.cgroup_id))
            {
                None
            } else {
                let root_phys = orig_root_phys;
                let user_root_phys = proc.user_memory_space as u64;
                let is_current_as =
                    is_current_address_space(proc.memory_space, proc.user_memory_space);
                let mut mm_guard = proc.mm.lock();
                let live_vma = if mm_guard.fork_in_progress
                    || (mm_guard.vvar_va != 0 && cur == mm_guard.vvar_va)
                    || (mm_guard.vdso_va != 0 && cur == mm_guard.vdso_va)
                    || mm_guard.is_secret_page(cur)
                    || mm_guard.is_range_sealed(cur, cur + 4096)
                    || crate::probes::has_uprobe_on_page(proc.tgid, root_phys, cur as u64)
                {
                    None
                } else {
                    mm_guard
                        .mmap_regions
                        .range(..=cur)
                        .next_back()
                        .and_then(|(&base, &entry)| {
                            if cur >= base.saturating_add(entry.len()) || !swap_vma_eligible(entry)
                            {
                                None
                            } else {
                                Some(entry)
                            }
                        })
                };
                if let Some(entry) = live_vma {
                    let committed = unsafe {
                        with_user_root_manager_sync(
                            root_phys,
                            user_root_phys,
                            |mgr| -> (Option<PhysFrame<Size4KiB>>, bool) {
                                let Some(mm::page_table::UserLeafEntry::Leaf4K { frame, flags }) =
                                    mgr.inspect_user_leaf(virt)
                                else {
                                    return (None, false);
                                };
                                if frame.start_address().as_u64() as usize != cand_phys
                                    || !flags.contains(
                                        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE,
                                    )
                                    || flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(PageTableFlags::DIRTY)
                                    || (cand_wp_installed
                                        && !flags.contains(mm::page_table::PTE_SWAP_WP))
                                    || flags.contains(mm::page_table::PTE_UFFD_WP)
                                    || !PAGE_REF_COUNT.is_sole_owner(cand_phys)
                                {
                                    return (None, false);
                                }
                                let live_prot_r = entry.prot_read();
                                let live_prot_w = (cand_was_writable
                                    || flags.contains(PageTableFlags::WRITABLE)
                                    || flags.contains(crate::fork::cow_flag()))
                                    && entry.prot_write();
                                let live_prot_x = !flags.contains(PageTableFlags::NO_EXECUTE)
                                    && entry.prot_exec();
                                if !live_prot_r && !live_prot_w && !live_prot_x {
                                    return (None, false);
                                }
                                let live_swap_pte = encode_swap_pte(
                                    swap_type,
                                    swap_slot,
                                    live_prot_r,
                                    live_prot_w,
                                    live_prot_x,
                                );
                                if mgr
                                    .write_raw_user_pte_no_flush(virt, live_swap_pte)
                                    .is_err()
                                {
                                    return (None, false);
                                }
                                (Some(frame), false)
                            },
                        )
                    }
                    .flatten();
                    if let Some(frame) = committed {
                        mm_guard.account_swap_out(proc.cgroup_id, entry.is_lazy_anon());
                        Some((frame, is_current_as))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        if let Some((frame, is_current_as)) = frame_to_free {
            // Swap PTE replaced the `PTE_SWAP_WP` leaf cleanly; disarm rollback.
            wp_guard.active = false;
            // Batch post-commit TLB shootdowns across up to 16 contiguous pages
            // while strictly ordering range flush BEFORE frame deallocation (#445).
            deferred_frees.push(virt, frame, cand_phys, is_current_as);
            mm::reclaim::record_swap_out(1);
            swapped_out += 1;
        } else {
            free_swap_slot(slot_token);
            drop(wp_guard);
        }

        cur += 4096;
    }

    deferred_frees.flush();
    deferred_accessed_flushes.flush();
    Ok(swapped_out)
}

/// Resume sparse walks across passes, including when the first process
/// has a large resident VMA. A stale cursor is only a hint. Every leaf
/// will be checked again by rmap and the ordinary swap-out transaction.
#[derive(Clone, Copy, Default)]
struct SpillCursor {
    pid: usize,
    va: usize,
}

static SPILL_CURSOR: Mutex<SpillCursor> = Mutex::new(SpillCursor { pid: 0, va: 0 });
const SPILL_WINDOW: usize = 16;

/// Count only non-present Swap PTEs in a frozen range. Skip absent page
/// tables in one step and release AS_PT_LOCK at every 2 MiB table boundary.
/// Callers freeze the VMA against faults and swap-out before counting.
pub(crate) fn count_swap_ptes(
    proc: &crate::process::Process,
    mut start: usize,
    end: usize,
) -> Option<u32> {
    let root = proc.memory_space;
    let mut count = 0u32;
    while start < end {
        // SAFETY: the locked process pins the root, and the walk is read-only.
        let (next, found) = unsafe {
            mm::page_table::with_user_root_manager(root as u64, |mgr| {
                let (span, next) = mgr.user_pt_span(start, end);
                let mut found = 0;
                if span == mm::page_table::UserPtSpan::Table {
                    for va in (start..next).step_by(4096) {
                        if mgr
                            .read_raw_user_pte(VirtAddr::new(va as u64))
                            .is_some_and(is_swap_pte)
                        {
                            found += 1;
                        }
                    }
                }
                (next, found)
            })
        }?;
        if next <= start {
            return None;
        }
        count = count.checked_add(found)?;
        start = next;
    }
    Some(count)
}

fn swap_vma_eligible(entry: crate::syscall::MmapEntry) -> bool {
    !entry.is_shared()
        && !entry.is_file()
        && !entry.is_prot_none()
        && !entry.is_mlocked()
        && !entry.has_transient()
}

/// Return the next eligible span or skip just one ineligible VMA. Do not
/// walk an arbitrary number of VMAs under the process/MM locks.
fn spill_span(mm: &crate::process::MmState, va: usize) -> Option<(usize, usize)> {
    let (&base, &entry) = mm
        .mmap_regions
        .range(..=va)
        .next_back()
        .filter(|(start, entry)| va < start.saturating_add(entry.len()))
        .or_else(|| mm.mmap_regions.range(va..).next())?;
    let end = base.checked_add(entry.len())?;
    let start = if swap_vma_eligible(entry) && !entry.is_unfaulted() {
        base.max(va)
    } else {
        end
    };
    Some((start, end))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpillStep {
    /// Reached the end of `PROCESS_TABLE` and wrapped cursor to PID 0.
    Wrapped,
    /// Could not acquire `PROCESS_TABLE` without blocking; caller should yield.
    TableContended,
    /// Could not acquire a task/MM lock or task is temporarily inhibited from swap-out.
    TaskContended,
    /// Empty slot, non-user/exited/filtered task, invalid root, or empty VMA span.
    Skipped,
    /// Traversed `steps` page-table units, inspected `leaf_probes` real present
    /// 4 KiB user leaf PTEs, and collected `candidates` raw frames in `out`.
    Probed {
        candidates: usize,
        leaf_probes: usize,
        steps: usize,
    },
}

/// Probe one PID slot and at most one small PT window. No LRU operations,
/// allocation, or I/O under the process, MM or page-table locks.
fn read_spill_window(
    cursor: &mut SpillCursor,
    owners: Option<&[u64]>,
    out: &mut [u64],
) -> SpillStep {
    let task = {
        let Some(table) = PROCESS_TABLE.try_read() else {
            return SpillStep::TableContended;
        };
        if cursor.pid >= table.len() {
            *cursor = SpillCursor::default();
            return SpillStep::Wrapped;
        }
        table[cursor.pid].clone()
    };
    let va = cursor.va;
    let pid = cursor.pid;
    cursor.pid += 1;
    cursor.va = 0;
    let Some(task) = task else {
        return SpillStep::Skipped;
    };
    let Some(proc) = task.try_lock() else {
        return SpillStep::TaskContended;
    };
    if proc.memory_space == 0
        || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        || owners.is_some_and(|ids| !ids.contains(&proc.cgroup_id))
    {
        return SpillStep::Skipped;
    }
    let Some(mm) = proc.mm.try_lock() else {
        return SpillStep::TaskContended;
    };
    if mm.swap_out_in_progress || mm.swap_out_inhibit != 0 || mm.fork_in_progress {
        return SpillStep::TaskContended;
    }
    let Some((start, end)) = spill_span(&mm, va) else {
        return SpillStep::Skipped;
    };
    *cursor = SpillCursor { pid, va: end };
    if start >= end {
        return SpillStep::Skipped;
    }

    // SAFETY: Process and MmState pin the root. Only inspect user leaves.
    match unsafe {
        mm::page_table::with_user_root_manager(proc.memory_space as u64, |mgr| {
            let probe = mgr.probe_swap_candidates(start, end, out);
            cursor.va = probe.next;
            SpillStep::Probed {
                candidates: probe.candidates,
                leaf_probes: probe.leaf_probes,
                steps: probe.steps,
            }
        })
    } {
        Some(step) => step,
        None => {
            *cursor = SpillCursor {
                pid: pid + 1,
                va: 0,
            };
            SpillStep::Skipped
        }
    }
}

fn fill_spilled_candidates(
    out: &mut [u64],
    scan: &mut mm::reclaim::InactiveAnonScan,
    budget: usize,
    mut read: impl FnMut(&mut [u64]) -> SpillStep,
    is_spilled: impl Fn(u64) -> Option<bool>,
) {
    let mut window = [0; SPILL_WINDOW];
    let mut remaining = budget.min(128);
    let mut saw_contention = false;
    let mut probed_any = false;
    while remaining > 0 && scan.candidates < out.len() {
        let limit = SPILL_WINDOW.min(remaining).min(out.len() - scan.candidates);
        match read(&mut window[..limit]) {
            SpillStep::Wrapped => {
                if saw_contention {
                    scan.exhausted = false;
                }
                return;
            }
            SpillStep::TableContended => {
                scan.contended = true;
                scan.exhausted = false;
                return;
            }
            SpillStep::TaskContended => {
                saw_contention = true;
                scan.contended = true;
                remaining = remaining.saturating_sub(1);
            }
            SpillStep::Skipped => {
                remaining = remaining.saturating_sub(1);
            }
            SpillStep::Probed {
                candidates,
                leaf_probes,
                steps,
            } => {
                probed_any |= leaf_probes > 0;
                remaining = remaining.saturating_sub(steps.max(leaf_probes).max(1));
                scan.scanned = scan.scanned.saturating_add(leaf_probes);
                for &phys in &window[..candidates] {
                    match is_spilled(phys) {
                        Some(true) => {
                            if scan.candidates < out.len()
                                && !out[..scan.candidates].contains(&phys)
                            {
                                out[scan.candidates] = phys;
                                scan.candidates += 1;
                            }
                        }
                        Some(false) => {}
                        None => {
                            saw_contention = true;
                            scan.contended = true;
                        }
                    }
                }
            }
        }
    }
    // A full output window or budget does not imply end of address space.
    // Allow another bounded round even if the tracked LRU was empty.
    // If empty/skipped PID slots or sparse page-table subtrees exhausted the
    // spill budget before wrapping without inspecting any real present leaf
    // PTE, mark contended so direct reclaim advances the cursor instead of
    // prematurely invoking OOM.
    if remaining == 0 && !probed_any {
        scan.contended = true;
    }
    scan.exhausted = false;
}

fn scan_swap_candidates_with(
    budget: usize,
    out: &mut [u64],
    initial_spill: mm::reclaim::SpilledAnonCheck,
    mut lru_scan: impl FnMut(usize, &mut [u64]) -> mm::reclaim::InactiveAnonScan,
    check_spilled: impl Fn() -> mm::reclaim::SpilledAnonCheck,
    read_spill: impl FnMut(&mut [u64]) -> SpillStep,
    is_spilled: impl Fn(u64) -> Option<bool>,
) -> mm::reclaim::InactiveAnonScan {
    let reserve_spill = initial_spill.has_spilled || initial_spill.contended;
    let reserve_budget = if reserve_spill && budget > 1 {
        (budget / 4).clamp(1, SPILL_WINDOW)
    } else {
        0
    };
    let reserve_out = if reserve_spill && budget > 1 && out.len() > 1 {
        (out.len() / 4).clamp(1, SPILL_WINDOW).min(out.len() - 1)
    } else {
        0
    };
    let lru_out_len = out.len() - reserve_out;
    let mut scan = lru_scan(budget - reserve_budget, &mut out[..lru_out_len]);
    let post_spill = if initial_spill.has_spilled {
        initial_spill
    } else {
        check_spilled()
    };
    if initial_spill.contended || post_spill.contended {
        scan.contended = true;
        scan.exhausted = false;
    }
    let remaining = budget.saturating_sub(scan.scanned);
    // Draining pending pagevecs in the LRU scan may itself have spilled.
    if remaining > 0
        && scan.candidates < out.len()
        && (initial_spill.has_spilled
            || initial_spill.contended
            || post_spill.has_spilled
            || post_spill.contended)
    {
        fill_spilled_candidates(out, &mut scan, remaining, read_spill, is_spilled);
    }
    scan
}

/// Share the bounded scan budget between the LRU and an overflow probe.
/// Leave tracked active, pending and recently accessed pages to normal aging.
pub(crate) fn scan_swap_candidates(
    budget: usize,
    out: &mut [u64],
    owners: Option<&[u64]>,
) -> mm::reclaim::InactiveAnonScan {
    let initial_spill = mm::reclaim::check_spilled_anon();
    let mut cursor_guard = None;
    let scan = scan_swap_candidates_with(
        budget,
        out,
        initial_spill,
        mm::reclaim::lru_scan_inactive_anon_candidates,
        mm::reclaim::check_spilled_anon,
        |window| {
            let cursor = cursor_guard.get_or_insert_with(|| *SPILL_CURSOR.lock());
            read_spill_window(cursor, owners, window)
        },
        mm::reclaim::try_is_spilled_anon,
    );
    if let Some(cursor) = cursor_guard {
        *SPILL_CURSOR.lock() = cursor;
    }
    scan
}

/// Background `kswapd0` anonymous page swap-out pass over cold `InactiveAnon`
/// physical frame candidates returned by `mm::reclaim::lru_scan_inactive_anon_candidates`.
///
/// For each candidate frame:
/// 1. Queries `mm::rmap_collect_for_frame_checked` for a sole-owner private
///    4 KiB anonymous mapping (`RMAP_FLAG_ANON`, not `SHARED` or `HUGE_2M`).
/// 2. Resolves the owning live process by `as_id` without nesting locks.
/// 3. Invokes `swap_out_user_range_inner` with a reclaim candidate (giving
///    recently touched pages a hardware second chance instead of
///    swapping them out) and a single pre-allocated 4 KiB staging buffer.
///
/// Returns `(attempted, swapped_out)`.
pub fn swap_out_inactive_anon_candidates(
    candidates: &[u64],
    target_pages: usize,
) -> (usize, usize) {
    let (attempted, swapped, _) =
        swap_out_inactive_anon_candidates_with_low(candidates, target_pages, false);
    (attempted, swapped)
}

/// Yield the current kswapd batch to a fault that already reserved
/// direct reclaim. Never wait on swap I/O or block an ordinary fault.
pub(crate) fn swap_out_kswapd_anon(
    candidates: &[u64],
    target_pages: usize,
    ignore_low_protection: bool,
) -> (usize, usize, usize) {
    let Some(_activity) = SwapActivity::try_background() else {
        return (0, 0, 0);
    };
    swap_out_inactive_anon_candidates_with_low(candidates, target_pages, ignore_low_protection)
}

/// Memcg-protection-aware variant of [`swap_out_inactive_anon_candidates`]:
/// strictly spares `memory.min`-protected cgroups, skips `memory.low`-protected
/// cgroups when `!ignore_low_protection`, and records a hierarchical `memory.low`
/// breach event when reclaiming a `memory.low`-protected page on pass 2.
///
/// Returns `(attempted, swapped_out, low_protected_skipped)`.
pub fn swap_out_inactive_anon_candidates_with_low(
    candidates: &[u64],
    target_pages: usize,
    ignore_low_protection: bool,
) -> (usize, usize, usize) {
    if !has_active_swap() || candidates.is_empty() || target_pages == 0 {
        return (0, 0, 0);
    }
    if swap_callbacks().is_err() {
        return (0, 0, 0);
    }
    let _activity = SwapActivity::enter();
    let Ok(mut stage_buf) = alloc_zeroed_page_buf() else {
        return (0, 0, 0);
    };

    swap_candidate_batch(
        candidates,
        target_pages,
        ignore_low_protection,
        None,
        &mut stage_buf,
        &mut None,
    )
}

/// A hint for one bounded scan only. A charging task may own its PCB
/// during a later round. Reuse a successful lookup instead of racing
/// another try-lock on every leaf. swap_out_user_range_inner checks
/// root and cgroup under the PCB lock before staging and at commit.
struct SwapOwner {
    root: u64,
    process: ProcessArc,
    cgroup: u64,
}

impl SwapOwner {
    fn resolve(
        cached: &mut Option<Self>,
        root: u64,
        lookup: impl FnOnce(usize) -> Option<(ProcessArc, u64)>,
    ) -> Option<&Self> {
        if cached.as_ref().is_none_or(|owner| owner.root != root) {
            let (process, cgroup) = lookup(root as usize)?;
            *cached = Some(Self {
                root,
                process,
                cgroup,
            });
        }
        cached.as_ref()
    }
}

fn swap_candidate_batch(
    candidates: &[u64],
    target_pages: usize,
    ignore_low_protection: bool,
    owners: Option<&[u64]>,
    stage_buf: &mut mm::AdmittedVec<u8>,
    cached_proc: &mut Option<SwapOwner>,
) -> (usize, usize, usize) {
    let mut attempted = 0usize;
    let mut swapped = 0usize;
    let mut low_skipped = 0usize;

    for &phys in candidates {
        // Finish any page already in flight. Stop a background batch
        // between leaves if a fault arrived after try_background().
        if swapped >= target_pages
            || !has_active_swap()
            || (owners.is_none() && SwapActivity::background_should_yield())
        {
            break;
        }
        let mut rmap_entries = [mm::RmapEntry {
            phys_addr: 0,
            as_id: 0,
            va: 0,
            flags: 0,
        }; 2];
        let rmap = mm::rmap_collect_for_frame_checked(phys, &mut rmap_entries);
        if rmap.incomplete || rmap.total_matching != 1 || rmap.entries != 1 {
            // Skip stale/unmapped frames and multi-mapped CoW/shared frames.
            continue;
        }
        let mapping = rmap_entries[0];
        if (mapping.flags & mm::RMAP_FLAG_ANON) == 0
            || (mapping.flags & (mm::RMAP_FLAG_SHARED | mm::RMAP_FLAG_HUGE_2M)) != 0
        {
            continue;
        }
        let Some(owner) = SwapOwner::resolve(
            cached_proc,
            mapping.as_id,
            crate::process::find_live_memory_owner,
        ) else {
            continue;
        };
        let proc_cgroup_id = owner.cgroup;
        if owners.is_some_and(|ids| !ids.contains(&proc_cgroup_id))
            || owner.process.held_by_current_cpu()
        {
            continue;
        }
        let prot = crate::cgroup::memory_protection_state(proc_cgroup_id);
        match prot {
            crate::cgroup::MemoryProtection::MinProtected => continue,
            crate::cgroup::MemoryProtection::LowProtected if !ignore_low_protection => {
                low_skipped = low_skipped.saturating_add(1);
                continue;
            }
            _ => {}
        }
        attempted += 1;
        if let Ok(n) = swap_out_user_range_inner(
            &owner.process,
            mapping.va,
            4096,
            Some(ReclaimCandidate {
                phys: phys as usize,
                root: mapping.as_id,
                cgroup: proc_cgroup_id,
                ignore_low: ignore_low_protection,
            }),
            None,
            Some(stage_buf),
        ) {
            if n > 0 && prot == crate::cgroup::MemoryProtection::LowProtected {
                crate::cgroup::record_memory_low_event(proc_cgroup_id);
            }
            swapped = swapped.saturating_add(n);
        }
    }

    (attempted, swapped, low_skipped)
}

/// memory.high and memory.reclaim can run without global pressure.
/// Give referenced pages a second chance, then age them back into
/// circulation even when kswapd has no global aging work to do.
/// Include aging in the existing budget of 64 probes per round.
fn scan_cgroup_swap_candidates(ids: &[u64], out: &mut [u64]) -> mm::reclaim::InactiveAnonScan {
    let (aged, _) = mm::reclaim::lru_age_active_counted(16);
    let mut scan = scan_swap_candidates(64 - aged, out, Some(ids));
    scan.exhausted &= aged == 0 && scan.promoted == 0;
    scan.scanned += aged;
    scan
}

/// Swap out up to `target_pages` cold inactive anonymous 4 KiB pages owned by
/// processes belonging to `cgroup_ids` (used by hierarchical `memory.reclaim`
/// and over-`memory.high` per-memcg reclaim), honoring child `memory.min`
/// (unconditional) and `memory.low` (unless `ignore_low_protection` is set).
///
/// Returns `(swapped_pages, low_protected_skipped)`.
pub fn swap_out_cgroup_subtree_anon(
    cgroup_ids: &[u64],
    target_pages: usize,
    ignore_low_protection: bool,
) -> (usize, usize) {
    if !has_active_swap() || cgroup_ids.is_empty() || target_pages == 0 {
        return (0, 0);
    }
    if swap_callbacks().is_err() {
        return (0, 0);
    }
    let _activity = SwapActivity::enter();
    let Ok(mut stage_buf) = alloc_zeroed_page_buf() else {
        return (0, 0);
    };

    let mut swapped = 0usize;
    let mut low_skipped = 0usize;
    let mut cands = [0u64; 64];
    let mut cached_proc = None;
    for _ in 0..4 {
        if swapped >= target_pages || !has_active_swap() {
            break;
        }
        let scan = scan_cgroup_swap_candidates(cgroup_ids, &mut cands);
        let (_, pages, skipped) = swap_candidate_batch(
            &cands[..scan.candidates],
            target_pages - swapped,
            ignore_low_protection,
            Some(cgroup_ids),
            &mut stage_buf,
            &mut cached_proc,
        );
        swapped += pages;
        low_skipped += skipped;
        // A busy owner can make every try-lock fail despite a full
        // candidate list. Keep the remaining rounds in the fixed budget.
        if scan.exhausted && scan.candidates == 0 {
            break;
        }
    }

    (swapped, low_skipped)
}

/// Snapshot all currently live PIDs into an admitted vector outside `Process` locks.
fn snapshot_live_pids() -> Result<mm::AdmittedVec<ProcessId>, SyscallError> {
    let mut pids = mm::AdmittedVec::<ProcessId>::new(mm::HeapClass::CoreProcess);
    let table = PROCESS_TABLE.read();
    for (pid, slot) in table.iter().enumerate() {
        if slot.is_some() {
            pids.try_push(pid).map_err(|_| SyscallError::ENOMEM)?;
        }
    }
    Ok(pids)
}

/// Disable swapping on `path` (`swapoff(168)`), synchronously swapping back in
/// every page backed by that area before releasing it.
pub fn swapoff_path(path: &str) -> Result<(), SyscallError> {
    let cb = swap_callbacks()?;
    let (probe_fd, dev, ino, _) = (cb.open)(path)?;
    drop(probe_fd);

    // Find matching swap area and mark `swapoff_in_progress = true` atomically.
    let (swap_type, area) = {
        let guard = SWAP_AREAS.lock();
        let mut found = None;
        for (idx, slot) in guard.iter().enumerate() {
            if let Some(a) = slot.as_active() {
                if a.dev == dev && a.ino == ino {
                    if a.swapoff_in_progress.swap(true, Ordering::AcqRel) {
                        return Err(SyscallError::EBUSY);
                    }
                    found = Some((idx as u8, Arc::clone(a)));
                    break;
                }
            }
        }
        found.ok_or(SyscallError::EINVAL)?
    };

    // Guard to clear `swapoff_in_progress` if we abort with an error before removing the area.
    struct SwapoffRollback<'a> {
        area: &'a SwapArea,
        committed: bool,
    }
    impl Drop for SwapoffRollback<'_> {
        fn drop(&mut self) {
            if !self.committed {
                self.area
                    .swapoff_in_progress
                    .store(false, Ordering::Release);
            }
        }
    }
    let mut rollback = SwapoffRollback {
        area: &area,
        committed: false,
    };

    // Repeatedly scan all live (including unreaped zombie) processes and any
    // swapped-out tmpfs/shmem files, swapping back in every entry referencing `swap_type`.
    for round in 0..64 {
        if area.used_slots.load(Ordering::Acquire) == 0 {
            break;
        }
        if let Some(shmem_cb) = SHMEM_SWAP_CALLBACKS.get() {
            let _ = (shmem_cb.swapoff_recall)(swap_type)?;
        }
        if area.used_slots.load(Ordering::Acquire) == 0 {
            break;
        }
        if round > 0 {
            if let Some(pid) = current_pid() {
                if crate::signal::pending_fatal_signal(pid).is_some() {
                    return Err(SyscallError::EINTR);
                }
            }
            crate::scheduler_hook::force_reschedule();
        }
        let pids = snapshot_live_pids()?;
        for &pid in pids.as_slice() {
            let Some(proc_arc) = get_process(pid) else {
                continue;
            };
            // Collect up to 32 Swap PTEs onto the stack under Process -> MmState -> AS_PT_LOCK
            // (zero heap allocation while holding locks), then release locks to perform VFS I/O.
            loop {
                let mut batch = [(0usize, 0u64); 32];
                let mut batch_len = 0usize;
                {
                    let proc = proc_arc.lock();
                    if proc.state == ProcessState::Terminated || proc.memory_space == 0 {
                        break;
                    }
                    let root_phys = proc.memory_space as u64;
                    let user_root_phys = proc.user_memory_space as u64;
                    let _mm_guard = proc.mm.lock();
                    unsafe {
                        with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                            mgr.scan_user_swap_ptes(swap_type, |va, raw| {
                                if batch_len >= batch.len() {
                                    return false;
                                }
                                batch[batch_len] = (va, raw);
                                batch_len += 1;
                                true
                            });
                            ((), false)
                        });
                    }
                }
                if batch_len == 0 {
                    break;
                }
                let mut made_progress = false;
                for &(va, raw) in &batch[..batch_len] {
                    let mut reclaim_retries = 0usize;
                    loop {
                        match swap_in_page_for_process_inner(&proc_arc, va, raw, true, false) {
                            Ok(true) => {
                                made_progress = true;
                                break;
                            }
                            Ok(false) | Err(SwapInInnerError::Retry) => break,
                            Err(SwapInInnerError::NeedsReclaim) if reclaim_retries < 4 => {
                                reclaim_retries += 1;
                                if !crate::fork::reclaim_for_page_fault() {
                                    if !swap_pte_still_matches(&proc_arc, va, raw) {
                                        break;
                                    }
                                    return Err(SyscallError::ENOMEM);
                                }
                            }
                            Err(SwapInInnerError::NeedsReclaim) => {
                                if !swap_pte_still_matches(&proc_arc, va, raw) {
                                    break;
                                }
                                return Err(SyscallError::ENOMEM);
                            }
                            Err(SwapInInnerError::Fatal | SwapInInnerError::ChargeDenied) => {
                                return Err(SyscallError::ENOMEM);
                            }
                        }
                    }
                }
                if !made_progress {
                    break;
                }
            }
        }
    }

    // Remove the swap area only once every slot reference has drained to 0.
    let mut guard = SWAP_AREAS.lock();
    if area.used_slots.load(Ordering::Acquire) != 0 {
        return Err(SyscallError::EBUSY);
    }
    if let Some(slot) = guard.get_mut(swap_type as usize) {
        if slot.as_active().is_some_and(|a| Arc::ptr_eq(a, &area)) {
            let removed = core::mem::replace(slot, SwapSlot::Empty);
            ACTIVE_SWAP_COUNT.fetch_sub(1, Ordering::Release);
            rollback.committed = true;
            drop(guard);
            drop(removed);
            return Ok(());
        }
    }
    Err(SyscallError::EINVAL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mm::page_table::{decode_swap_pte, encode_swap_pte, is_swap_pte, update_swap_pte_prot};

    #[test]
    fn anon_swap_in_recharges_before_install_and_rolls_back_denial_and_lost_races() {
        use crate::cgroup::{self, CgroupControllers, CgroupLimits};
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _cg_reg = cgroup::THROTTLE_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        const PAGE: u64 = 4096;
        let cg = cgroup::create_cgroup(0, CgroupControllers::MEMORY).unwrap();
        let id = cg.id();
        let counts = || {
            let stats = cg.get_stats();
            (stats.memory_current, stats.memory_swap_current)
        };
        let mut state = crate::process::MmState::new(0);
        cgroup::try_charge_memory(id, 2 * PAGE).unwrap();
        state.lazy_anon_resident_bytes = 2 * PAGE;
        state.account_swap_out(id, true);
        assert_eq!(counts(), (PAGE, PAGE));
        assert_eq!(state.lazy_anon_resident_bytes, PAGE);
        assert_eq!(
            commit_swap_in(&mut state, id, true, || {
                assert_eq!(counts(), (2 * PAGE, PAGE));
                false
            }),
            Ok(false)
        );
        assert_eq!(counts(), (PAGE, PAGE));
        cg.set_limit(CgroupLimits {
            memory_max: Some(PAGE),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            commit_swap_in(&mut state, id, true, || panic!("over limit")),
            Err(SwapInInnerError::ChargeDenied)
        );
        assert_eq!(counts(), (PAGE, PAGE));
        assert_eq!(state.swapped_anon_pages, 1);
        cg.set_limit(CgroupLimits {
            memory_max: Some(2 * PAGE),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            commit_swap_in(&mut state, id, true, || {
                assert_eq!(counts(), (2 * PAGE, PAGE));
                true
            }),
            Ok(true)
        );
        assert_eq!(state.lazy_anon_resident_bytes, 2 * PAGE);
        assert_eq!(state.swapped_anon_pages, 0);
        assert_eq!(counts(), (2 * PAGE, 0));
        cgroup::uncharge_memory(id, 2 * PAGE);
        cgroup::delete_cgroup(id).unwrap();
    }

    #[test]
    fn swap_and_migration_wp_rollback_preserve_dirty_without_granting_writes() {
        use PageTableFlags as F;
        let wp = mm::page_table::PTE_SWAP_WP;
        let base = F::PRESENT | F::USER_ACCESSIBLE | F::ACCESSED;
        for original_dirty in [false, true] {
            for live_dirty in [false, true] {
                for extra in [
                    F::empty(),
                    crate::fork::cow_flag(),
                    mm::page_table::PTE_UFFD_WP,
                ] {
                    let mut live = base | wp | extra;
                    live.set(F::DIRTY, live_dirty);
                    for (old_w, vma_w) in [(true, true), (false, true), (true, false)] {
                        let restored = rollback_wp_flags(live, old_w, original_dirty, vma_w);
                        assert!(!restored.contains(wp));
                        assert!(restored.contains(base | extra));
                        assert_eq!(restored.contains(F::DIRTY), original_dirty || live_dirty);
                        assert_eq!(
                            restored.contains(F::WRITABLE),
                            old_w && vma_w && extra.is_empty()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn swap_pte_roundtrip_and_disjoint_from_present_and_prot_none() {
        let raw = encode_swap_pte(5, 0x1234_5678, true, true, false);
        assert!(is_swap_pte(raw));
        assert_eq!(raw & 1, 0, "PRESENT bit must be 0");
        assert_eq!(raw & (1 << 2), 0, "USER bit must be 0");
        assert_eq!(
            decode_swap_pte(raw),
            Some((5, 0x1234_5678, true, true, false))
        );

        let updated = update_swap_pte_prot(raw, true, false, true);
        assert!(is_swap_pte(updated));
        assert_eq!(
            decode_swap_pte(updated),
            Some((5, 0x1234_5678, true, false, true))
        );

        // Verify full 5-bit `swap_type` (`0..32`, matching Linux `MAX_SWAPFILES`) roundtrip.
        for ty in 0u8..MAX_SWAP_AREAS as u8 {
            let enc = encode_swap_pte(ty, 0x00ab_cdef, true, false, true);
            assert!(is_swap_pte(enc));
            assert_eq!(
                decode_swap_pte(enc),
                Some((ty, 0x00ab_cdef, true, false, true))
            );
            let upd = update_swap_pte_prot(enc, false, true, false);
            assert_eq!(
                decode_swap_pte(upd),
                Some((ty, 0x00ab_cdef, false, true, false)),
                "update_swap_pte_prot must preserve 5-bit swap_type {}",
                ty
            );
        }

        // Present PTE and PROT_NONE (USER=1, PRESENT=0) PTE must NOT look like Swap PTEs.
        assert!(!is_swap_pte(0));
        assert!(!is_swap_pte(0x1000 | 1 | (1 << 2)));
        assert!(!is_swap_pte(0x1000 | (1 << 2)));
        assert!(!is_swap_pte(0x1000 | (1 << 2) | (1 << 11)));
        assert_eq!(
            decode_swap_pte(encode_swap_pte(0, 0, true, false, false)),
            None
        );
    }

    #[test]
    fn swap_header_validation_accepts_valid_and_rejects_corrupt() {
        let mut page0 = [0u8; 4096];
        page0[1024..1028].copy_from_slice(&1u32.to_le_bytes());
        page0[1028..1032].copy_from_slice(&255u32.to_le_bytes());
        page0[1032..1036].copy_from_slice(&0u32.to_le_bytes());
        page0[4086..4096].copy_from_slice(b"SWAPSPACE2");

        let info = validate_swap_header(&page0, 256 * 4096).expect("valid swap header");
        assert_eq!(info.version, 1);
        assert_eq!(info.last_page, 255);
        assert_eq!(info.nr_badpages, 0);

        // File too short for last_page.
        assert_eq!(
            validate_swap_header(&page0, 255 * 4096),
            Err(SyscallError::EINVAL)
        );
        // Bad magic.
        let mut bad_magic = page0;
        bad_magic[4095] = b'1';
        assert_eq!(
            validate_swap_header(&bad_magic, 256 * 4096),
            Err(SyscallError::EINVAL)
        );
        // Unsupported version.
        let mut bad_ver = page0;
        bad_ver[1024..1028].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            validate_swap_header(&bad_ver, 256 * 4096),
            Err(SyscallError::EINVAL)
        );
    }

    #[test]
    fn spilled_anon_scan_resumes_at_vma_boundaries_and_filters_tracked_pages() {
        use crate::syscall::MmapEntry;
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut state = crate::process::MmState::new(0);
        state
            .mmap_regions
            .try_insert(0x1000, MmapEntry::prot_none(0x2000))
            .unwrap();
        state
            .mmap_regions
            .try_insert(
                0x5000,
                MmapEntry::from_len_flags(0x6000, crate::syscall::MMAP_REGION_FLAG_PROT_READ),
            )
            .unwrap();
        assert_eq!(spill_span(&state, 0), Some((0x3000, 0x3000)));
        assert_eq!(spill_span(&state, 0x3000), Some((0x5000, 0xb000)));
        assert_eq!(spill_span(&state, 0x8000), Some((0x8000, 0xb000)));
        assert_eq!(spill_span(&state, 0xb000), None);

        let mut scan = mm::reclaim::InactiveAnonScan {
            candidates: 1,
            scanned: 1,
            ..Default::default()
        };
        let mut out = [0x7000, 0, 0, 0];
        let mut next = 0x6000;
        fill_spilled_candidates(
            &mut out,
            &mut scan,
            4,
            |window| {
                for phys in window.iter_mut() {
                    *phys = next;
                    next += 0x1000;
                }
                SpillStep::Probed {
                    candidates: window.len(),
                    leaf_probes: window.len(),
                    steps: window.len(),
                }
            },
            |phys| Some(phys != 0x6000),
        );
        assert_eq!(out, [0x7000, 0x8000, 0x9000, 0]);
        assert_eq!((scan.candidates, scan.scanned), (3, 5));
        fill_spilled_candidates(
            &mut out,
            &mut scan,
            0,
            |_| panic!("budget exhausted"),
            |_| Some(true),
        );
    }

    #[test]
    fn scan_swap_candidates_reserves_output_slots_for_spilled_pages() {
        let mut out = [0u64; 8];
        let mut lru_out_cap = 0usize;
        let scan = scan_swap_candidates_with(
            32,
            &mut out,
            mm::reclaim::SpilledAnonCheck {
                has_spilled: true,
                contended: false,
            },
            |lru_budget, lru_out| {
                lru_out_cap = lru_out.len();
                for (idx, slot) in lru_out.iter_mut().enumerate() {
                    *slot = 0x1000 + (idx as u64) * 0x1000;
                }
                mm::reclaim::InactiveAnonScan {
                    candidates: lru_out.len(),
                    scanned: lru_out.len().min(lru_budget),
                    promoted: 0,
                    exhausted: false,
                    contended: false,
                }
            },
            || mm::reclaim::SpilledAnonCheck {
                has_spilled: true,
                contended: false,
            },
            |window| {
                assert!(!window.is_empty());
                window[0] = 0x9000_0000;
                SpillStep::Probed {
                    candidates: 1,
                    leaf_probes: 1,
                    steps: 1,
                }
            },
            |phys| Some(phys == 0x9000_0000),
        );
        // Normal LRU must leave reserved output slots so a full protected LRU
        // batch cannot starve spilled anonymous pages.
        assert_eq!(lru_out_cap, 6);
        assert_eq!(scan.candidates, 7);
        assert!(out[..scan.candidates].contains(&0x9000_0000));

        // Contended spill discovery must reserve spill slots AND propagate
        // `contended == true, exhausted == false` even if tracked shards fill.
        let mut out2 = [0u64; 8];
        let mut lru_out_cap2 = 0usize;
        let scan2 = scan_swap_candidates_with(
            32,
            &mut out2,
            mm::reclaim::SpilledAnonCheck {
                has_spilled: false,
                contended: true,
            },
            |lru_budget, lru_out| {
                lru_out_cap2 = lru_out.len();
                for (idx, slot) in lru_out.iter_mut().enumerate() {
                    *slot = 0x2000 + (idx as u64) * 0x1000;
                }
                mm::reclaim::InactiveAnonScan {
                    candidates: lru_out.len(),
                    scanned: lru_out.len().min(lru_budget),
                    promoted: 0,
                    exhausted: true,
                    contended: false,
                }
            },
            || mm::reclaim::SpilledAnonCheck {
                has_spilled: false,
                contended: true,
            },
            |_| SpillStep::Wrapped,
            |_| Some(false),
        );
        assert_eq!(lru_out_cap2, 6);
        assert!(scan2.contended);
        assert!(!scan2.exhausted);
    }

    #[test]
    fn direct_swap_low_fallback_revalidates_retained_batch_across_rotated_lru() {
        let mut batch_a = mm::reclaim::DirectLowBatch::default();
        let mut batch_b = mm::reclaim::DirectLowBatch::default();
        let mut scan_round = 0usize;
        let low_frames: [u64; 16] = core::array::from_fn(|i| 0x1000_0000 + (i as u64) * 0x1000);
        let min_frames: [u64; 16] = core::array::from_fn(|i| 0x2000_0000 + (i as u64) * 0x1000);

        // Caller A pass 1 (`ignore_low = false`): LRU yields 16 low-protected
        // pages and rotates them behind 16 min-protected pages.
        let pass1_a = direct_swap_reclaim_with(
            16,
            false,
            &mut batch_a,
            |_budget, out| {
                scan_round += 1;
                let src = if scan_round % 2 == 1 {
                    &low_frames
                } else {
                    &min_frames
                };
                out[..16].copy_from_slice(src);
                mm::reclaim::InactiveAnonScan {
                    candidates: 16,
                    scanned: 16,
                    promoted: 0,
                    exhausted: false,
                    contended: false,
                }
            },
            |batch, _rem, ignore_low| {
                let mut low_skipped = 0;
                let mut swapped = 0;
                for &p in batch {
                    if p >= 0x2000_0000 {
                        // memory.min protected
                    } else if !ignore_low {
                        low_skipped += 1;
                    } else {
                        swapped += 1;
                    }
                }
                (swapped, swapped, low_skipped)
            },
            |_, _| (0, 0),
        );
        assert_eq!(pass1_a.reclaimed_pages, 0);
        assert_eq!(pass1_a.low_protected_skipped, 16);
        assert_eq!(batch_a.len, 16);

        // Interleaved Caller B pass 1 (`ignore_low = false`) sees only
        // min-protected pages and leaves `batch_b` empty; Caller A's local
        // `batch_a` must remain completely intact.
        let pass1_b = direct_swap_reclaim_with(
            16,
            false,
            &mut batch_b,
            |_budget, out| {
                scan_round += 1;
                out[..16].copy_from_slice(&min_frames);
                mm::reclaim::InactiveAnonScan {
                    candidates: 16,
                    scanned: 16,
                    promoted: 0,
                    exhausted: false,
                    contended: false,
                }
            },
            |_batch, _rem, _ignore_low| (0, 0, 0),
            |_, _| (0, 0),
        );
        assert_eq!(pass1_b.reclaimed_pages, 0);
        assert_eq!(batch_b.len, 0);
        assert_eq!(batch_a.len, 16);

        // Caller A pass 2 (`ignore_low = true`): must reclaim its own retained
        // 16 low-protected pages without rescanning into the min-protected batch.
        let pass2_a = direct_swap_reclaim_with(
            16,
            true,
            &mut batch_a,
            |_budget, _out| panic!("should satisfy target from caller-local retained low batch"),
            |batch, _rem, ignore_low| {
                assert!(ignore_low);
                let mut swapped = 0;
                for &p in batch {
                    if p < 0x2000_0000 {
                        swapped += 1;
                    }
                }
                (swapped, swapped, 0)
            },
            |_, _| (0, 0),
        );
        assert_eq!(pass2_a.reclaimed_pages, 16);
        assert_eq!(batch_a.len, 0);
    }

    #[test]
    fn spill_skipped_and_contended_slots_do_not_inflate_scanned_or_trigger_premature_oom() {
        // Case 1: Empty/skipped PID slots exhaust budget before wrapping ->
        // `scanned` stays 0, `contended` becomes true, and `exhausted` becomes false
        // so `reclaim_direct_batch` reports `contended == true` and advances cursor.
        let mut out = [0u64; 4];
        let mut scan = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: true,
            contended: false,
        };
        let mut steps = 0usize;
        fill_spilled_candidates(
            &mut out,
            &mut scan,
            4,
            |_| {
                steps += 1;
                SpillStep::Skipped
            },
            |_| Some(true),
        );
        assert_eq!(steps, 4);
        assert_eq!(scan.scanned, 0);
        assert!(scan.contended);
        assert!(!scan.exhausted);
        let outcome = reclaim_direct_batch(
            4,
            scan,
            &out[..scan.candidates],
            |_, _| (0, 0, 0),
            |_| (0, 0),
        );
        assert!(outcome.contended);
        assert_eq!(outcome.scanned_pages, 0);

        // Case 2: Task contention followed by wrap still reports `contended == true`.
        let mut scan_contended = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: true,
            contended: false,
        };
        let mut seq = [
            SpillStep::Skipped,
            SpillStep::TaskContended,
            SpillStep::Wrapped,
        ]
        .into_iter();
        fill_spilled_candidates(
            &mut out,
            &mut scan_contended,
            8,
            |_| seq.next().unwrap_or(SpillStep::Wrapped),
            |_| Some(true),
        );
        assert_eq!(scan_contended.scanned, 0);
        assert!(scan_contended.contended);
        assert!(!scan_contended.exhausted);
        let outcome_contended =
            reclaim_direct_batch(4, scan_contended, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_contended.contended);

        // Case 3: Clean wrap with only skipped slots and no contention ->
        // `exhausted` remains true and `contended` is false so OOM does not livelock.
        let mut scan_clean = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: true,
            contended: false,
        };
        let mut seq_clean =
            [SpillStep::Skipped, SpillStep::Skipped, SpillStep::Wrapped].into_iter();
        fill_spilled_candidates(
            &mut out,
            &mut scan_clean,
            8,
            |_| seq_clean.next().unwrap_or(SpillStep::Wrapped),
            |_| Some(true),
        );
        assert_eq!(scan_clean.scanned, 0);
        assert!(scan_clean.exhausted);
        assert!(!scan_clean.contended);
        let outcome_clean = reclaim_direct_batch(4, scan_clean, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(!outcome_clean.contended);

        // Case 4: Mixed scan — earlier LRU or spill probes succeeded (`scanned > 0`)
        // before encountering lock contention (`TaskContended` / `TableContended` /
        // shard lock contention during `try_is_spilled_anon` filtering / contended
        // LRU shard). Prior scanned count must NOT hide contention from OOM.
        let mut scan_mixed_task = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 2,
            promoted: 2,
            exhausted: true,
            contended: false,
        };
        let mut seq_mixed = [
            SpillStep::Probed {
                candidates: 0,
                leaf_probes: 1,
                steps: 1,
            },
            SpillStep::TaskContended,
            SpillStep::Wrapped,
        ]
        .into_iter();
        fill_spilled_candidates(
            &mut out,
            &mut scan_mixed_task,
            8,
            |_| seq_mixed.next().unwrap_or(SpillStep::Wrapped),
            |_| Some(true),
        );
        assert_eq!(scan_mixed_task.scanned, 3);
        assert!(scan_mixed_task.contended);
        assert!(!scan_mixed_task.exhausted);
        let outcome_mixed_task =
            reclaim_direct_batch(4, scan_mixed_task, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_mixed_task.contended);

        let mut scan_mixed_table = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 1,
            promoted: 1,
            exhausted: true,
            contended: false,
        };
        fill_spilled_candidates(
            &mut out,
            &mut scan_mixed_table,
            8,
            |_| SpillStep::TableContended,
            |_| Some(true),
        );
        assert!(scan_mixed_table.contended);
        let outcome_mixed_table =
            reclaim_direct_batch(4, scan_mixed_table, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_mixed_table.contended);

        let mut scan_filter_contended = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 1,
            promoted: 0,
            exhausted: true,
            contended: false,
        };
        let mut filter_calls = 0usize;
        fill_spilled_candidates(
            &mut out,
            &mut scan_filter_contended,
            8,
            |window| {
                filter_calls += 1;
                if filter_calls == 1 {
                    window[0] = 0xa000_0000;
                    SpillStep::Probed {
                        candidates: 1,
                        leaf_probes: 1,
                        steps: 1,
                    }
                } else {
                    SpillStep::Wrapped
                }
            },
            |_| None,
        );
        assert_eq!(scan_filter_contended.candidates, 0);
        assert!(scan_filter_contended.contended);
        assert!(!scan_filter_contended.exhausted);
        let outcome_filter_contended =
            reclaim_direct_batch(4, scan_filter_contended, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_filter_contended.contended);

        let scan_lru_contended = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 3,
            promoted: 3,
            exhausted: false,
            contended: true,
        };
        let outcome_lru_contended =
            reclaim_direct_batch(4, scan_lru_contended, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_lru_contended.contended);

        // Case 5: Persistent physical OOM (`LruAllocError::Unavailable` ->
        // `exhausted == false`, `scanned == 0`, `contended == false`) must NOT
        // report `contended == true` so OOM killer can breach `memory.low` and
        // select a victim without livelocking.
        let scan_growth_oom = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: false,
            contended: false,
        };
        let outcome_growth_oom =
            reclaim_direct_batch(4, scan_growth_oom, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(!outcome_growth_oom.contended);

        // Case 6: Sparse page-table subtrees (`leaf_probes == 0, steps == 1`)
        // charge traversal budget without setting `probed_any` or inflating
        // `scan.scanned`, so exhausting budget mid-sparse-VMA reports
        // `contended == true` to advance the cursor rather than triggering OOM.
        let mut scan_sparse = mm::reclaim::InactiveAnonScan {
            candidates: 0,
            scanned: 0,
            promoted: 0,
            exhausted: true,
            contended: false,
        };
        let mut sparse_steps = 0usize;
        fill_spilled_candidates(
            &mut out,
            &mut scan_sparse,
            4,
            |_| {
                sparse_steps += 1;
                SpillStep::Probed {
                    candidates: 0,
                    leaf_probes: 0,
                    steps: 1,
                }
            },
            |_| Some(true),
        );
        assert_eq!(sparse_steps, 4);
        assert_eq!(scan_sparse.scanned, 0);
        assert!(scan_sparse.contended);
        assert!(!scan_sparse.exhausted);
        let outcome_sparse =
            reclaim_direct_batch(4, scan_sparse, &[], |_, _| (0, 0, 0), |_| (0, 0));
        assert!(outcome_sparse.contended);
    }

    #[test]
    fn memcg_swap_reuses_owner_only_for_the_same_root_and_rejects_migration() {
        use crate::process::{Process, ProcessNameSnapshot};
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let process =
            Process::try_new_pcb(9235, 1, ProcessNameSnapshot::from_parts("owner", ""), 10)
                .unwrap();
        let mut cached = None;
        let root = 0x1000;
        let cgroup = 41;
        SwapOwner::resolve(&mut cached, root, |_| Some((Arc::clone(&process), cgroup))).unwrap();
        let owner = SwapOwner::resolve(&mut cached, root, |_| panic!("second lookup")).unwrap();
        assert!(Arc::ptr_eq(&owner.process, &process));
        let candidate = ReclaimCandidate {
            root,
            cgroup: owner.cgroup,
            phys: 0x4000,
            ignore_low: true,
        };
        assert!(!candidate.still_eligible(cgroup + 1));
        assert!(SwapOwner::resolve(&mut cached, 0x2000, |_| None).is_none());
    }

    #[test]
    fn swap_background_yields_at_page_boundaries_until_last_fault_finishes() {
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let batch = SwapActivity::try_background().unwrap();
        assert!(!SwapActivity::background_should_yield());
        let first = prioritize_fault_reclaim();
        assert!(SwapActivity::background_should_yield());
        assert!(SwapActivity::try_direct().is_none());
        drop(batch);
        let second = prioritize_fault_reclaim();
        let direct = SwapActivity::try_direct().unwrap();
        assert!(!SwapActivity::background_should_yield());
        assert!(SwapActivity::try_background().is_none());
        drop(direct);
        drop(first);
        assert!(SwapActivity::try_background().is_none());
        drop(second);
        assert!(SwapActivity::try_background().is_some());
    }

    #[test]
    fn direct_swap_excludes_racing_kswapd_batches_and_nested_swap_io() {
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        {
            let _background = SwapActivity::try_background().unwrap();
            assert!(SwapActivity::try_direct().is_none());
        }
        let direct = SwapActivity::try_direct().unwrap();
        assert!(SwapActivity::try_background().is_none());
        assert!(SwapActivity::try_direct().is_none());
        let reader = SwapActivity::enter();
        drop(direct);
        assert!(SwapActivity::try_direct().is_none());
        drop(reader);
        assert!(SwapActivity::try_direct().is_some());
    }

    #[test]
    fn direct_swap_rechecks_the_same_batch_once_when_accessed_bits_block_progress() {
        let frames = [0x1000, 0x2000];
        for (first, shmem, retry) in [(0, 0, 2), (0, 0, 0), (1, 0, 0), (0, 1, 0)] {
            let mut calls = 0;
            let out = reclaim_direct_batch(
                2,
                mm::reclaim::InactiveAnonScan {
                    scanned: 4,
                    candidates: 2,
                    ..Default::default()
                },
                &frames,
                |batch, target| {
                    assert_eq!(batch, &frames);
                    assert_eq!(target, 2);
                    calls += 1;
                    (2, if calls == 1 { first } else { retry }, 0)
                },
                |remaining| {
                    assert_eq!(remaining, 2 - first);
                    (shmem, 0)
                },
            );
            let rechecked = first + shmem == 0;
            assert_eq!(calls, if rechecked { 2 } else { 1 });
            assert_eq!(out.reclaimed_pages, first + shmem + retry);
            assert_eq!(out.scanned_pages, 4 + shmem + if rechecked { 2 } else { 0 });
        }
    }

    #[test]
    fn memcg_swap_revisits_a_referenced_page_without_global_pressure() {
        use mm::reclaim::{lru_mark_accessed, lru_track_page, lru_untrack_page, LruPageKind};
        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let phys = 0x3500_0000;
        lru_track_page(phys, LruPageKind::Anon);
        let mut out = [0; 64];
        let first = scan_cgroup_swap_candidates(&[0], &mut out);
        assert!(out[..first.candidates].contains(&phys));
        // The first attempt cleared ACCESSED and recorded one reference.
        assert!(lru_mark_accessed(phys));
        let second = scan_cgroup_swap_candidates(&[0], &mut out);
        assert!(!out[..second.candidates].contains(&phys));
        assert!(!second.exhausted);
        let third = scan_cgroup_swap_candidates(&[0], &mut out);
        assert!(out[..third.candidates].contains(&phys));
        assert!(third.scanned <= 64);
        lru_untrack_page(phys);
    }

    #[test]
    fn kswapd_inactive_anon_swap_candidates_noop_without_active_swap() {
        // Without an active swap area, candidate scanning must short-circuit
        // cleanly without touching rmap or allocating buffers.
        assert_eq!(
            swap_out_inactive_anon_candidates(&[0x10_0000, 0x10_1000], 4),
            (0, 0)
        );
        assert_eq!(swap_out_inactive_anon_candidates(&[], 4), (0, 0));
        assert_eq!(swap_out_inactive_anon_candidates(&[0x10_0000], 0), (0, 0));
        assert_eq!(swap_out_cgroup_subtree_anon(&[1, 2], 4, false), (0, 0));
        assert_eq!(swap_out_cgroup_subtree_anon(&[1, 2], 4, true), (0, 0));
        assert_eq!(reclaim_shmem_pages(None, 4, false), (0, 0));
    }

    // Keep a private area. Other hosted tests rely on no system swap
    // being active, including while this write callback is blocked.
    fn check_slot_publication() {
        extern crate std;
        use crate::process::ConsoleFile;
        use mm::HeapClass::CoreProcess;

        let _context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut slots = mm::AdmittedVec::new(CoreProcess);
        slots.try_push(AtomicU16::new(SLOT_RESERVED)).unwrap();
        slots.try_push(AtomicU16::new(1)).unwrap();
        let area = Arc::new(SwapArea {
            swap_type: 3,
            path: mm::AdmittedString::try_from_str(CoreProcess, "/test-swap").unwrap(),
            dev: 1,
            ino: 1,
            priority: 0,
            last_page: 1,
            total_slots: 1,
            file: FileDescriptor::try_new(ConsoleFile { readable: false }, CoreProcess).unwrap(),
            slots,
            used_slots: AtomicU32::new(1),
            next_hint: AtomicU32::new(1),
            swapoff_in_progress: AtomicBool::new(false),
        });
        let stale = encode_swap_pte(area.swap_type, 1, true, false, false);
        let (_, slot, ..) = decode_swap_pte(stale).unwrap();
        area.put_slot(slot);
        assert!(area.claim_write(slot));
        let barrier = std::sync::Barrier::new(2);
        let page = [0x5au8; 4096];
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                area.write_claimed_page(slot, &page, |_, offset, bytes| {
                    barrier.wait();
                    barrier.wait();
                    assert_eq!(offset, 4096);
                    assert_eq!(bytes, &page);
                    Ok(4096)
                })
            });
            barrier.wait();
            let pin = area.pin_slot(slot);
            area.put_slot(slot);
            let during = area.slots[1].load(Ordering::Acquire);
            let used = area.used_slots.load(Ordering::Acquire);
            let reused = area.claim_write(slot);
            barrier.wait();
            assert!(matches!(pin, SwapPin::AlreadyFreed));
            assert_eq!((during, used, reused), (SLOT_WRITING, 1, false));
            assert_eq!(writer.join().unwrap(), Ok(()));
        });
        assert!(matches!(area.pin_slot(slot), SwapPin::Pinned(_, 1)));
        area.put_slot(slot);
        assert!(!area.claim_write(slot));
        area.put_slot(slot);
        assert_eq!(area.used_slots.load(Ordering::Acquire), 0);
        for (io, error) in [
            (Ok(4095), SyscallError::EIO),
            (Err(SyscallError::ENOMEM), SyscallError::ENOMEM),
        ] {
            assert!(area.claim_write(slot));
            assert_eq!(
                area.write_claimed_page(slot, &page, |_, _, _| io),
                Err(error)
            );
            assert_eq!(area.used_slots.load(Ordering::Acquire), 0);
            assert!(matches!(area.pin_slot(slot), SwapPin::AlreadyFreed));
        }
        assert!(area.claim_write(slot));
        area.swapoff_in_progress.store(true, Ordering::Release);
        assert_eq!(
            area.write_claimed_page(slot, &page, |_, _, _| Ok(4096)),
            Err(SyscallError::ENOSPC)
        );
        assert_eq!(area.used_slots.load(Ordering::Acquire), 0);
        assert_eq!(area.slots[1].load(Ordering::Acquire), 0);
        assert!(matches!(area.pin_slot(0), SwapPin::AlreadyFreed));
        area.put_slot(0);
        assert_eq!(area.slots[0].load(Ordering::Acquire), SLOT_RESERVED);
        area.slots[1].store(SLOT_MAX_REFCOUNT, Ordering::Release);
        assert!(matches!(area.pin_slot(slot), SwapPin::Saturated));
    }

    #[test]
    fn kernel_swap_key_roundtrip_and_invalid_rejection() {
        check_slot_publication();
        let key = encode_kernel_swap_key(3, 42);
        assert_ne!(key, 0);
        assert_eq!(decode_kernel_swap_key(key), Some((3, 42)));
        assert_eq!(decode_kernel_swap_key(0), None);
        assert_eq!(decode_kernel_swap_key(encode_kernel_swap_key(0, 0)), None);
        assert_eq!(decode_kernel_swap_key(42), None);
    }

    /// Regression test for #445 (`kc-infra-3`): transient staging/frame
    /// allocation shortage during swap-in triggers bounded reclaim and returns
    /// `SwapInError::Retry` rather than killing the process with `Fatal`, while
    /// unrecoverable OOM or genuine I/O faults remain `Fatal`.
    #[test]
    fn swap_in_needs_reclaim_retries_on_progress_and_fails_closed_when_exhausted() {
        let mut reclaim_calls = 0usize;
        let res = resolve_swap_in_inner_error(
            7,
            0x4000_0000,
            SwapInInnerError::NeedsReclaim,
            |pid, va| {
                assert_eq!(pid, 7);
                assert_eq!(va, 0x4000_0000);
                reclaim_calls += 1;
                true
            },
        );
        assert_eq!(res, SwapInError::Retry);
        assert_eq!(reclaim_calls, 1);

        let exhausted =
            resolve_swap_in_inner_error(7, 0x4000_0000, SwapInInnerError::NeedsReclaim, |_, _| {
                reclaim_calls += 1;
                false
            });
        assert_eq!(exhausted, SwapInError::Fatal);
        assert_eq!(reclaim_calls, 2);

        // Permanent I/O or bad-PTE errors must never invoke reclaim.
        let fatal = resolve_swap_in_inner_error(7, 0x4000_0000, SwapInInnerError::Fatal, |_, _| {
            panic!("reclaim must not run on permanent Fatal error");
        });
        assert_eq!(fatal, SwapInError::Fatal);

        let retry = resolve_swap_in_inner_error(7, 0x4000_0000, SwapInInnerError::Retry, |_, _| {
            panic!("reclaim must not run on Retry");
        });
        assert_eq!(retry, SwapInError::Retry);
    }

    /// Regression test for #445 (`kc-infra-4`): `DeferredSwapFreeBatch` coalesces
    /// contiguous swapped-out pages into a single range TLB shootdown and
    /// strictly executes the shootdown BEFORE deallocating any physical frame.
    #[test]
    fn deferred_swap_free_batch_coalesces_flushes_strictly_before_frame_free() {
        let mut batch = DeferredSwapFreeBatch::new(0x1000_0000);
        let events = core::cell::RefCell::new(alloc::vec::Vec::<(u8, u64, usize)>::new());
        let base_va = 0x2000_0000u64;

        // Push 16 contiguous pages: must emit exactly 1 range flush (64 KiB)
        // followed by 16 frame frees.
        for i in 0..SWAP_OUT_DEFER_FREE_BATCH {
            let va = VirtAddr::new(base_va + (i as u64) * 4096);
            let phys = 0x5000_0000usize + i * 4096;
            let frame = PhysFrame::containing_address(PhysAddr::new(phys as u64));
            batch.push_with(
                va,
                frame,
                phys,
                false,
                |_root, _cur_as, start, len| events.borrow_mut().push((1, start.as_u64(), len)),
                |_f, p| events.borrow_mut().push((2, p as u64, 4096)),
            );
        }
        {
            let log = events.borrow();
            assert_eq!(log.len(), 1 + SWAP_OUT_DEFER_FREE_BATCH);
            assert_eq!(log[0], (1, base_va, SWAP_OUT_DEFER_FREE_BATCH * 4096));
            for (idx, ev) in log[1..].iter().enumerate() {
                assert_eq!(*ev, (2, (0x5000_0000usize + idx * 4096) as u64, 4096));
            }
        }

        // Non-contiguous jump (> 64 KiB span) flushes previous batch before starting new one.
        events.borrow_mut().clear();
        let f1 = PhysFrame::containing_address(PhysAddr::new(0x6000_0000));
        let f2 = PhysFrame::containing_address(PhysAddr::new(0x6000_1000));
        batch.push_with(
            VirtAddr::new(0x3000_0000),
            f1,
            0x6000_0000,
            true,
            |_r, _c, s, l| events.borrow_mut().push((1, s.as_u64(), l)),
            |_f, p| events.borrow_mut().push((2, p as u64, 4096)),
        );
        assert!(events.borrow().is_empty());
        batch.push_with(
            VirtAddr::new(0x3010_0000),
            f2,
            0x6000_1000,
            true,
            |_r, _c, s, l| events.borrow_mut().push((1, s.as_u64(), l)),
            |_f, p| events.borrow_mut().push((2, p as u64, 4096)),
        );
        assert_eq!(
            *events.borrow(),
            alloc::vec![(1, 0x3000_0000, 4096), (2, 0x6000_0000, 4096)]
        );
        batch.flush_with(
            |_r, _c, s, l| events.borrow_mut().push((1, s.as_u64(), l)),
            |_f, p| events.borrow_mut().push((2, p as u64, 4096)),
        );
        assert_eq!(
            *events.borrow(),
            alloc::vec![
                (1, 0x3000_0000, 4096),
                (2, 0x6000_0000, 4096),
                (1, 0x3010_0000, 4096),
                (2, 0x6000_1000, 4096),
            ]
        );
    }
}

#[cfg(test)]
#[path = "regression_tests/swap_reclaim_tlb.rs"]
mod swap_reclaim_tlb_regression_tests;
