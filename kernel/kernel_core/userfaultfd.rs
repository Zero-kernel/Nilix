//! Linux `userfaultfd(323)` — full user-space `#PF` page-fault handling.
//!
//! Supports `UFFDIO_API`, `UFFDIO_REGISTER` (`MISSING` and `WP`), `UFFDIO_UNREGISTER`,
//! `UFFDIO_COPY`, `UFFDIO_ZEROPAGE`, `UFFDIO_WRITEPROTECT`, `UFFDIO_WAKE`, blocking and
//! non-blocking `read(2)` of 32-byte `uffd_msg` records, and event-driven `poll`/`epoll`
//! readiness via `WaitKey::Userfaultfd`.
//!
//! # Lock Ordering & Concurrency
//!
//! - `UserfaultfdState::inner` is a **strict leaf spinlock**: it is NEVER held across
//!   `Process`, `MmState`, `AS_PT_LOCK`, `copy_from_user`, frame allocation, or sleeping.
//! - `MmState` holds `Arc<UserfaultfdState>` only while ranges are registered;
//!   `UserfaultfdState` holds a `Weak<MmLock>` to prevent reference cycles.
//! - Faulting threads drop all kernel spinlocks before returning `NeedsUserfault` from
//!   `handle_demand_page_fault` / `handle_uffd_wp_probe`; `page_fault_handler` re-enables
//!   interrupts (`sti`) and calls [`handle_userfault_block`], then restores `IF=0` (`cli`)
//!   before `iretq`.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;
use x86_64::structures::paging::{
    FrameAllocator as _, FrameDeallocator as _, Page, PageTableFlags, PhysFrame, Size4KiB,
};
use x86_64::{PhysAddr, VirtAddr};

use crate::owner_lock::OwnerCpuMutex;
use crate::process::{
    current_pid, get_process, FileDescriptor, MmLock, MmState, ProcessArc, ProcessId, ProcessState,
};
use crate::syscall::{SyscallError, SyscallResult};
use crate::wait_key::{notify_wait_key, PollWaitGuard, WaitKey};
use mm::memory::FrameAllocator;
use mm::page_table::{with_user_root_manager_sync, UserPtSpan, PTE_UFFD_WP};

const O_NONBLOCK_U32: u32 = 0o4000;
const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;

fn copy_from_user(dest: &mut [u8], user_src: *const u8) -> Result<(), SyscallError> {
    if dest.is_empty() {
        return Ok(());
    }
    let addr = user_src as usize;
    if addr == 0
        || addr
            .checked_add(dest.len())
            .is_none_or(|e| e > USER_SPACE_TOP)
    {
        return Err(SyscallError::EFAULT);
    }
    crate::usercopy::copy_from_user_safe(dest, user_src).map_err(|_| SyscallError::EFAULT)
}

fn copy_struct_in<T: Copy + Default>(user_src: *const u8) -> Result<T, SyscallError> {
    let mut val = T::default();
    let dst = unsafe {
        core::slice::from_raw_parts_mut(
            (&mut val as *mut T).cast::<u8>(),
            core::mem::size_of::<T>(),
        )
    };
    copy_from_user(dst, user_src)?;
    Ok(val)
}

fn copy_struct_out<T: Copy>(user_dst: *mut u8, val: &T) -> Result<(), SyscallError> {
    let len = core::mem::size_of::<T>();
    let addr = user_dst as usize;
    if addr == 0 || addr.checked_add(len).is_none_or(|e| e > USER_SPACE_TOP) {
        return Err(SyscallError::EFAULT);
    }
    let src = unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), len) };
    crate::usercopy::copy_to_user_safe(user_dst, src).map_err(|_| SyscallError::EFAULT)
}

/// Linux `userfaultfd(2)` flag restricting faults to Ring-3 user mode.
pub const UFFD_USER_MODE_ONLY: u32 = 1;
/// Linux `UFFD_API` protocol version.
pub const UFFD_API_VERSION: u64 = 0xAA;

/// Feature flags advertised by `UFFDIO_API`.
pub const UFFD_FEATURE_PAGEFAULT_FLAG_WP: u64 = 1 << 0;
pub const UFFD_FEATURE_THREAD_ID: u64 = 1 << 5;
pub const UFFD_SUPPORTED_FEATURES: u64 = UFFD_FEATURE_PAGEFAULT_FLAG_WP | UFFD_FEATURE_THREAD_ID;

/// Linux `UFFDIO_*` ioctl numbers (`uapi/linux/userfaultfd.h`).
pub const UFFDIO_API: u64 = 0xc018_aa3f;
pub const UFFDIO_REGISTER: u64 = 0xc020_aa00;
pub const UFFDIO_UNREGISTER: u64 = 0x8010_aa01;
pub const UFFDIO_WAKE: u64 = 0x8010_aa02;
pub const UFFDIO_COPY: u64 = 0xc028_aa03;
pub const UFFDIO_ZEROPAGE: u64 = 0xc020_aa04;
pub const UFFDIO_WRITEPROTECT: u64 = 0xc018_aa06;

/// `UFFDIO_REGISTER` mode bits.
pub const UFFDIO_REGISTER_MODE_MISSING: u64 = 1 << 0;
pub const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;

/// `UFFDIO_COPY` / `UFFDIO_ZEROPAGE` / `UFFDIO_WRITEPROTECT` mode bits.
pub const UFFDIO_COPY_MODE_DONTWAKE: u64 = 1 << 0;
pub const UFFDIO_COPY_MODE_WP: u64 = 1 << 1;
pub const UFFDIO_ZEROPAGE_MODE_DONTWAKE: u64 = 1 << 0;
pub const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1 << 0;
pub const UFFDIO_WRITEPROTECT_MODE_DONTWAKE: u64 = 1 << 1;

/// Bitmasks returned in `uffdio_api.ioctls` and `uffdio_register.ioctls`.
const UFFD_API_IOCTLS: u64 = (1u64 << 0x3f) | (1u64 << 0x00) | (1u64 << 0x01);
const UFFD_API_RANGE_IOCTLS: u64 =
    (1u64 << 0x02) | (1u64 << 0x03) | (1u64 << 0x04) | (1u64 << 0x06);

/// `uffd_msg.event` value for page faults.
pub const UFFD_EVENT_PAGEFAULT: u8 = 0x12;
/// `uffd_msg.arg.pagefault.flags` bits.
pub const UFFD_PAGEFAULT_FLAG_WRITE: u64 = 1 << 0;
pub const UFFD_PAGEFAULT_FLAG_WP: u64 = 1 << 1;

/// Cap on pending unread fault messages per descriptor.
const MAX_PENDING_UFFD_MSGS: usize = 512;
/// Cap on bytes copied/zeroed in a single `UFFDIO_COPY` / `UFFDIO_ZEROPAGE` ioctl (4 MiB).
const MAX_UFFD_IOCTL_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum registered ranges per `userfaultfd` / `MmState`.
const MAX_UFFD_RANGES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioApi {
    pub api: u64,
    pub features: u64,
    pub ioctls: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioApi>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioRange {
    pub start: u64,
    pub len: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioRange>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioRegister {
    pub range: UffdioRange,
    pub mode: u64,
    pub ioctls: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioRegister>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioCopy {
    pub dst: u64,
    pub src: u64,
    pub len: u64,
    pub mode: u64,
    pub copy: i64,
}
const _: () = assert!(core::mem::size_of::<UffdioCopy>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioZeropage {
    pub range: UffdioRange,
    pub mode: u64,
    pub zeropage: i64,
}
const _: () = assert!(core::mem::size_of::<UffdioZeropage>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UffdioWriteprotect {
    pub range: UffdioRange,
    pub mode: u64,
}
const _: () = assert!(core::mem::size_of::<UffdioWriteprotect>() == 24);

/// Exact 32-byte Linux `struct uffd_msg` layout (`uapi/linux/userfaultfd.h`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct UffdMsg {
    pub event: u8,
    pub reserved1: u8,
    pub reserved2: u16,
    pub reserved3: u32,
    pub flags: u64,
    pub address: u64,
    pub ptid: u32,
    pub _pad: u32,
}
const _: () = assert!(core::mem::size_of::<UffdMsg>() == 32);

impl UffdMsg {
    pub fn pagefault(page_va: usize, flags: u64, ptid: u32) -> Self {
        Self {
            event: UFFD_EVENT_PAGEFAULT,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            flags,
            address: page_va as u64,
            ptid,
            _pad: 0,
        }
    }

    pub fn to_bytes(self) -> [u8; 32] {
        // SAFETY: `UffdMsg` is `#[repr(C)]`, 32 bytes, with no uninitialized padding.
        unsafe { core::mem::transmute(self) }
    }
}

/// Entry stored inside `MmState::uffd_ranges` mapping a registered virtual
/// address range `[start, end)` to its owning `UserfaultfdState`.
#[derive(Clone)]
pub struct MmUffdRange {
    pub start: usize,
    pub end: usize,
    pub mode: u64,
    pub reg_seq: u64,
    pub uffd: Arc<UserfaultfdState>,
}

impl core::fmt::Debug for MmUffdRange {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MmUffdRange")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("mode", &self.mode)
            .field("reg_seq", &self.reg_seq)
            .field("uffd_id", &self.uffd.id)
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
struct UffdFaultWaiter {
    id: u64,
    page_va: usize,
    is_wp: bool,
    resolved: bool,
    aborted: bool,
}

#[derive(Debug, Clone, Copy)]
struct QueuedUffdMsg {
    /// Monotonic enqueue sequence so overlapping concurrent read rollbacks
    /// restore exact global FIFO order in-place without allocation.
    seq: u64,
    /// Owning waiter ID for fault messages so cancelled interruptible waits
    /// can withdraw their unread event; `0` for synthetic/untagged entries.
    waiter_id: u64,
    msg: UffdMsg,
}

const MAX_READ_BATCH: usize = 16;

struct UffdInner {
    queue: mm::AdmittedVec<QueuedUffdMsg>,
    /// Number of popped events currently in flight inside `commit()` callbacks.
    /// Invariant: `queue.len() + in_flight_events <= queue.capacity()` whenever
    /// `in_flight_events > 0`, guaranteeing allocation-free FIFO rollback.
    in_flight_events: usize,
    waiters: mm::AdmittedVec<UffdFaultWaiter>,
    next_waiter_id: u64,
    next_msg_seq: u64,
}

/// RAII transaction guard for popped `QueuedUffdMsg` events across `read(2)`
/// user-buffer copyout. Preserves waiter identity on rollback, filters out
/// waiters cancelled concurrently during copyout, and rolls back in-place with
/// zero heap allocation.
struct PoppedUffdBatch<'a> {
    uffd: &'a UserfaultfdState,
    entries: [Option<QueuedUffdMsg>; MAX_READ_BATCH],
    count: usize,
    committed: bool,
}

impl PoppedUffdBatch<'_> {
    fn commit(mut self) {
        self.committed = true;
        let retired_queue = {
            let mut inner = self.uffd.inner.lock();
            inner.in_flight_events = inner.in_flight_events.saturating_sub(self.count);
            if inner.in_flight_events == 0 {
                inner.queue.take_empty_capacity()
            } else {
                None
            }
        };
        drop(retired_queue);
    }
}

impl Drop for PoppedUffdBatch<'_> {
    fn drop(&mut self) {
        if self.committed || self.count == 0 {
            return;
        }
        let (restored, retired_queue) = {
            let mut inner = self.uffd.inner.lock();
            inner.in_flight_events = inner.in_flight_events.saturating_sub(self.count);
            let mut restore_count = 0usize;
            if !self.uffd.is_closed() {
                for slot in &mut self.entries[..self.count] {
                    let Some(entry) = slot.take() else {
                        continue;
                    };
                    let still_active = entry.waiter_id == 0
                        || inner
                            .waiters
                            .as_slice()
                            .iter()
                            .any(|w| w.id == entry.waiter_id && !w.resolved && !w.aborted);
                    if still_active {
                        // Invariant guarantees `queue.len() + restore_count <= queue.capacity()`
                        // because `in_flight_events` reserved capacity across the read.
                        let pushed = inner.queue.push_reserved(entry);
                        debug_assert!(
                            pushed.is_ok(),
                            "in-flight UFFD rollback must fit within reserved queue capacity"
                        );
                        if pushed.is_ok() {
                            restore_count += 1;
                        }
                    }
                }
                if restore_count > 0 {
                    // Restore exact global FIFO order across overlapping
                    // concurrent read rollbacks and newly arrived events,
                    // strictly in-place with zero heap allocation.
                    inner.queue.as_mut_slice().sort_unstable_by_key(|e| e.seq);
                }
            }
            let retired = if inner.in_flight_events == 0 {
                inner.queue.take_empty_capacity()
            } else {
                None
            };
            (restore_count, retired)
        };
        drop(retired_queue);
        if restored > 0 {
            notify_wait_key(WaitKey::Userfaultfd(self.uffd.id));
        }
    }
}

/// Shared state for a `userfaultfd(323)` file descriptor.
pub struct UserfaultfdState {
    pub id: u64,
    pub owner_tgid: ProcessId,
    pub owner_mm: Weak<MmLock>,
    pub owner_mm_gen: u64,
    pub nonblock: AtomicBool,
    pub api_initialized: AtomicBool,
    pub features: AtomicU64,
    pub closed: AtomicBool,
    pub open_fds: AtomicUsize,
    // No same-owner registration or WP installation behind a clearing cursor.
    unregistering: AtomicBool,
    // Serializes `UFFDIO_REGISTER` publication through `copy_struct_out`
    // rollback against concurrent same-descriptor register/unregister calls.
    registering: AtomicBool,
    // Monotonic per-descriptor registration generation so failed copyout
    // rollback can only undo the exact entry installed by its own transaction.
    next_reg_seq: AtomicU64,
    inner: Mutex<UffdInner>,
}

impl UserfaultfdState {
    pub fn try_new(
        id: u64,
        owner_tgid: ProcessId,
        owner_mm: Weak<MmLock>,
        owner_mm_gen: u64,
        nonblock: bool,
    ) -> Result<Arc<Self>, SyscallError> {
        Arc::try_new(Self {
            id,
            owner_tgid,
            owner_mm,
            owner_mm_gen,
            nonblock: AtomicBool::new(nonblock),
            api_initialized: AtomicBool::new(false),
            features: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            open_fds: AtomicUsize::new(1),
            unregistering: AtomicBool::new(false),
            registering: AtomicBool::new(false),
            next_reg_seq: AtomicU64::new(1),
            inner: Mutex::new(UffdInner {
                queue: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                in_flight_events: 0,
                waiters: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                next_waiter_id: 1,
                next_msg_seq: 1,
            }),
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    /// Returns `true` when at least one `UffdMsg` is queued for `read(2)`.
    pub fn has_pending_events(&self) -> bool {
        !self.inner.lock().queue.is_empty()
    }

    #[cfg(all(test, feature = "host_harness"))]
    pub(crate) fn push_test_event_and_notify(&self, page_va: usize) {
        {
            let mut inner = self.inner.lock();
            inner.next_msg_seq = inner.next_msg_seq.saturating_add(1);
            let seq = inner.next_msg_seq;
            inner.queue.try_reserve(1).expect("uffd test queue reserve");
            inner
                .queue
                .push_reserved(QueuedUffdMsg {
                    seq,
                    waiter_id: 0,
                    msg: UffdMsg::pagefault(page_va, 0, 0),
                })
                .ok()
                .expect("uffd test push");
        }
        notify_wait_key(WaitKey::Userfaultfd(self.id));
    }

    /// Returns `true` when the last userfaultfd descriptor has been closed.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Wake all faulting threads blocked on pages inside `[start, start + len)`.
    pub fn wake_range(&self, start: usize, len: usize) {
        let Some(end) = start.checked_add(len) else {
            return;
        };
        let mut woke = false;
        {
            let mut inner = self.inner.lock();
            for waiter in inner.waiters.as_mut_slice() {
                if waiter.page_va >= start && waiter.page_va < end {
                    waiter.resolved = true;
                    woke = true;
                }
            }
        }
        if woke {
            notify_wait_key(WaitKey::UserfaultPage(self.id));
        }
    }

    /// Invoked when a `UserfaultfdFile` instance drops; performs final cleanup
    /// once `open_fds` drops from `1 -> 0`.
    pub fn on_fd_drop(&self) {
        if self.open_fds.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        // Use the live MM registrations. A per-fd snapshot can outlive
        // munmap and name an unrelated owner's replacement mapping.
        if unregister_owned_ranges(self, 0, USER_SPACE_TOP, true).is_err() {
            // Only discard stale bookkeeping if the old address space has
            // no remaining page-table owner. Never detach a live WP range
            // merely because the creator went away.
            if let Some(mm) = self.owner_mm.upgrade() {
                if find_uffd_owner(self, &mm, true).is_err() {
                    let retired_cap = mm.lock().remove_uffd_by_id(self.id);
                    drop(retired_cap);
                }
            }
        }
        self.closed.store(true, Ordering::Release);
        let retired_queue = {
            let mut inner = self.inner.lock();
            inner.queue.clear_retaining_capacity();
            for waiter in inner.waiters.as_mut_slice() {
                if waiter.is_wp {
                    // WP protection has been removed and flushed; let the faulting
                    // store retry and succeed instead of crashing with SIGSEGV.
                    waiter.resolved = true;
                } else {
                    waiter.aborted = true;
                }
            }
            if inner.in_flight_events == 0 {
                inner.queue.take_empty_capacity()
            } else {
                None
            }
        };
        drop(retired_queue);
        notify_wait_key(WaitKey::UserfaultPage(self.id));
        notify_wait_key(WaitKey::Userfaultfd(self.id));
        crate::epoll::detach_watches_for_wait_key(WaitKey::Userfaultfd(self.id));
    }

    /// Pop up to `min(out.len() / 32, MAX_READ_BATCH)` tagged events into `out`,
    /// returning a rollback-capable [`PoppedUffdBatch`] that reserves queue
    /// capacity until [`PoppedUffdBatch::commit`] or drop.
    fn pop_msgs_batch(&self, out: &mut [u8]) -> (usize, Option<PoppedUffdBatch<'_>>) {
        let max_msgs = (out.len() / 32).min(MAX_READ_BATCH);
        if max_msgs == 0 {
            return (0, None);
        }
        let mut entries: [Option<QueuedUffdMsg>; MAX_READ_BATCH] = [None; MAX_READ_BATCH];
        let mut count = 0usize;
        let mut written = 0usize;
        {
            let mut inner = self.inner.lock();
            for slot in entries.iter_mut().take(max_msgs) {
                let Some(entry) = inner.queue.remove_retaining_capacity(0) else {
                    break;
                };
                let bytes = entry.msg.to_bytes();
                out[written..written + 32].copy_from_slice(&bytes);
                written += 32;
                *slot = Some(entry);
                count += 1;
            }
            inner.in_flight_events = inner.in_flight_events.saturating_add(count);
        }
        if count == 0 {
            (0, None)
        } else {
            (
                written,
                Some(PoppedUffdBatch {
                    uffd: self,
                    entries,
                    count,
                    committed: false,
                }),
            )
        }
    }

    /// Pop and immediately commit queued `UffdMsg` records into `out` (used by unit tests).
    #[cfg(test)]
    fn pop_msgs(&self, out: &mut [u8]) -> usize {
        let (written, batch) = self.pop_msgs_batch(out);
        if let Some(batch) = batch {
            batch.commit();
        }
        written
    }

    /// Blocking or non-blocking `read(2)` implementation for `UserfaultfdFile`.
    pub fn read_events(
        &self,
        buf: &mut [u8],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        self.read_events_mode(buf, false, commit)
    }

    pub(crate) fn read_events_mode(
        &self,
        buf: &mut [u8],
        nowait: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        self.read_events_mode_with_wait(buf, nowait, commit, |g| {
            g.wait_with_timeout(Some(50_000_000))
        })
    }

    fn read_events_mode_with_wait<W>(
        &self,
        buf: &mut [u8],
        nowait: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        mut wait_fn: W,
    ) -> Result<usize, SyscallError>
    where
        W: FnMut(&PollWaitGuard) -> net::WaitOutcome,
    {
        if buf.len() < 32 || !self.api_initialized.load(Ordering::Acquire) {
            return Err(SyscallError::EINVAL);
        }
        let nonblock = nowait || self.nonblock.load(Ordering::Acquire);
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let wait_keys = [WaitKey::Userfaultfd(self.id)];

        loop {
            let (n, batch) = self.pop_msgs_batch(buf);
            if let Some(batch) = batch {
                if let Err(e) = commit(&buf[..n]) {
                    drop(batch);
                    return Err(e);
                }
                batch.commit();
                return Ok(n);
            }
            if self.is_closed() {
                return Ok(0);
            }
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if crate::process::wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid)
            {
                return Err(SyscallError::EINTR);
            }
            let guard = PollWaitGuard::try_acquire(&wait_keys);
            if let Some(ref g) = guard {
                g.prepare_scan();
                // Re-check after arming wait epoch to prevent lost wakeups.
                let (n2, batch2) = self.pop_msgs_batch(buf);
                if let Some(batch2) = batch2 {
                    drop(guard);
                    if let Err(e) = commit(&buf[..n2]) {
                        drop(batch2);
                        return Err(e);
                    }
                    batch2.commit();
                    return Ok(n2);
                }
                if self.is_closed() {
                    return Ok(0);
                }
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    return Err(SyscallError::EINTR);
                }
                match wait_fn(g) {
                    net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                    net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                    net::WaitOutcome::Closed | net::WaitOutcome::NoProcess => {
                        crate::scheduler_hook::force_reschedule();
                    }
                }
            } else {
                crate::scheduler_hook::force_reschedule();
            }
        }
    }

    /// Non-blocking fast-path read probe.
    pub fn try_read_nonblock(
        &self,
        buf: &mut [core::mem::MaybeUninit<u8>],
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Option<Result<usize, SyscallError>> {
        if buf.len() < 32 || !self.api_initialized.load(Ordering::Acquire) {
            return Some(Err(SyscallError::EINVAL));
        }
        let mut tmp = [0u8; 32];
        let (n, batch) = self.pop_msgs_batch(&mut tmp);
        if let Some(batch) = batch {
            if let Err(e) = commit(&tmp[..n]) {
                drop(batch);
                return Some(Err(e));
            }
            batch.commit();
            return Some(Ok(n));
        }
        if self.is_closed() {
            return Some(Ok(0));
        }
        if self.nonblock.load(Ordering::Acquire) {
            return Some(Err(SyscallError::EAGAIN));
        }
        None
    }
}

/// File descriptor wrapper implementing `FileOps` for `userfaultfd(323)`.
pub struct UserfaultfdFile {
    pub state: Arc<UserfaultfdState>,
}

impl Drop for UserfaultfdFile {
    fn drop(&mut self) {
        self.state.on_fd_drop();
    }
}

impl UserfaultfdFile {
    // The ioctl dispatcher holds only an Arc to the state. Count that
    // reference like a dup so final close cannot interleave with a pass.
    fn try_pin(state: &Arc<UserfaultfdState>) -> Result<Self, ()> {
        state
            .open_fds
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                if c == 0 {
                    None
                } else {
                    c.checked_add(1)
                }
            })
            .map_err(|_| ())?;
        Ok(Self {
            state: Arc::clone(state),
        })
    }
}

impl crate::process::FileOps for UserfaultfdFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self::try_pin(&self.state)?))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "userfaultfd"
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.state.nonblock.load(Ordering::Acquire) {
            O_NONBLOCK_U32
        } else {
            0
        })
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        self.state
            .nonblock
            .store((flags & O_NONBLOCK_U32) != 0, Ordering::Release);
        Ok(())
    }

    fn stat(&self) -> Result<crate::syscall::VfsStat, SyscallError> {
        Ok(crate::syscall::VfsStat {
            dev: 0,
            ino: self.state.id,
            nlink: 1,
            mode: 0o100600,
            uid: 0,
            gid: 0,
            pad0: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime_sec: 0,
            atime_nsec: 0,
            mtime_sec: 0,
            mtime_nsec: 0,
            ctime_sec: 0,
            ctime_nsec: 0,
            unused0: 0,
            unused1: 0,
            unused2: 0,
        })
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let weak = Weak::from_raw(ptr as *const UserfaultfdState);
            let status = if let Some(state) = weak.upgrade() {
                crate::poll::PollStatus {
                    readable: state.has_pending_events(),
                    writable: false,
                    hup: state.is_closed(),
                    err: false,
                    rdhup: false,
                }
            } else {
                crate::poll::PollStatus {
                    readable: false,
                    writable: false,
                    hup: true,
                    err: false,
                    rdhup: false,
                }
            };
            let _ = Weak::into_raw(weak);
            status
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let weak = Weak::from_raw(ptr as *const UserfaultfdState);
            let cloned = weak.clone();
            let _ = Weak::into_raw(weak);
            Weak::into_raw(cloned) as *const ()
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(Weak::from_raw(ptr as *const UserfaultfdState));
        }
        let raw = Weak::into_raw(Arc::downgrade(&self.state)) as *const ();
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                raw,
                poll_read,
                poll_write,
                clone_owner,
                drop_owner,
            )
        };
        crate::poll::PollArm::Dyn {
            probe,
            write_end: false,
            wait_key: Some(WaitKey::Userfaultfd(self.state.id)),
        }
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            let st = &*(ptr as *const UserfaultfdState);
            st.read_events(buf, commit)
        }
        unsafe fn write_fn(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn try_read_nb(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [core::mem::MaybeUninit<u8>],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Option<Result<usize, SyscallError>> {
            let st = &*(ptr as *const UserfaultfdState);
            st.try_read_nonblock(buf, commit)
        }
        unsafe fn try_write_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn drop_owner(ptr: *const (), _is_write: bool) {
            drop(Arc::from_raw(ptr as *const UserfaultfdState));
        }
        let raw = Arc::into_raw(Arc::clone(&self.state)) as *const ();
        Some(unsafe {
            crate::poll::OwnedDirectRw::from_raw_owned(
                raw,
                false,
                read_commit,
                write_fn,
                try_read_nb,
                try_write_nb,
                drop_owner,
            )
        })
    }
}

/// Outcome of probing a Ring-3 write-protection `#PF` for `PTE_UFFD_WP`.
pub enum UffdWpProbe {
    /// Confirmed `PTE_UFFD_WP` fault owned by the returned `userfaultfd`.
    Matched(Arc<UserfaultfdState>),
    /// Transient lock contention; caller must drain TLB shootdowns and retry via `IRETQ`.
    Busy,
    /// Same-CPU PT lock reentry; fatal bug.
    Reentry,
    /// Not a `UFFD_WP` fault; fall through to COW handling.
    NotWp,
}

/// Probe whether a Ring-3 write protection fault at `fault_addr` is a
/// `userfaultfd` write-protect (`UFFD_WP`) fault.
///
/// Called from `page_fault_handler` on `CAUSED_BY_WRITE && PROTECTION_VIOLATION`
/// before `handle_cow_page_fault`. O(1) skip when `mm_state.uffd_ranges.is_empty()`.
pub unsafe fn probe_uffd_wp_fault(pid: ProcessId, fault_addr: usize) -> UffdWpProbe {
    let page_base = fault_addr & !0xfff;
    let virt = VirtAddr::new(page_base as u64);
    let uffd = match crate::process::try_with_process_ref_irq(pid, |process| {
        let Some(proc) = process.try_lock() else {
            return Err(UffdWpProbe::Busy);
        };
        if proc.pid != pid || proc.memory_space == 0 {
            return Err(UffdWpProbe::NotWp);
        }
        let Some(mm_state) = proc.mm.try_lock() else {
            return Err(UffdWpProbe::Busy);
        };
        if mm_state.uffd_ranges.is_empty() {
            return Err(UffdWpProbe::NotWp);
        }
        mm_state
            .lookup_uffd_for_fault(page_base, UFFDIO_REGISTER_MODE_WP)
            .ok_or(UffdWpProbe::NotWp)
    }) {
        Some(Some(Ok(uffd))) => uffd,
        Some(Some(Err(probe))) => return probe,
        Some(None) => return UffdWpProbe::NotWp,
        None => return UffdWpProbe::Busy,
    };
    let cpu = cpu_local::current_cpu_id();
    if mm::pt_lock_owner_cpu() == Some(cpu) {
        return UffdWpProbe::Reentry;
    }
    let Some(leaf_opt) = mm::page_table::try_with_current_manager(VirtAddr::new(0), |mgr| {
        mgr.translate_with_flags(virt)
    }) else {
        return UffdWpProbe::Busy;
    };
    let Some((_, flags)) = leaf_opt else {
        return UffdWpProbe::NotWp;
    };
    if flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PTE_UFFD_WP)
        && !flags.contains(PageTableFlags::WRITABLE)
    {
        UffdWpProbe::Matched(uffd)
    } else {
        UffdWpProbe::NotWp
    }
}

#[inline]
fn interruptible_uffd_should_abort(pid: ProcessId) -> bool {
    crate::process::wait_should_abort(pid)
        || crate::process::has_pending_process_exit(pid)
        || crate::signal::pending_fatal_signal(pid).is_some()
}

/// Syscall-safe, interruptible variant of [`handle_userfault_block`] for
/// Ring-0 syscall paths holding staged resources (e.g. `clone`/`fork` TID
/// output preparation) that must unwind cleanly on fatal signals, `cgroup.kill`,
/// or sibling `exec_handoff` instead of calling the non-returning
/// `terminate_group_self_and_halt`.
///
/// Registers the waiter and arms `PollWaitGuard` *before* invoking
/// `still_faulting` (with `uffd.inner` dropped so the caller can safely acquire
/// `MmState -> PT_LOCK`), eliminating lost wakeups when a handler unprotects or
/// resolves the page concurrently. All admitted-vector capacity allocation and
/// empty-backing reclamation execute strictly outside `uffd.inner`, and any
/// unread fault message is withdrawn on cancellation.
///
/// # Safety / Caller Contract
///
/// MUST be invoked with **zero kernel spinlocks held** and `IF=1`.
pub fn handle_userfault_block_interruptible<F>(
    pid: ProcessId,
    uffd: Arc<UserfaultfdState>,
    page_va: usize,
    is_write: bool,
    is_wp: bool,
    mut still_faulting: F,
) -> Result<(), SyscallError>
where
    F: FnMut() -> bool,
{
    if uffd.is_closed() {
        return Err(SyscallError::EFAULT);
    }
    if interruptible_uffd_should_abort(pid) {
        return Err(SyscallError::EINTR);
    }
    let page_base = page_va & !0xfff;
    let mut flags = 0u64;
    if is_write {
        flags |= UFFD_PAGEFAULT_FLAG_WRITE;
    }
    if is_wp {
        flags |= UFFD_PAGEFAULT_FLAG_WP;
    }
    let ptid = if (uffd.features.load(Ordering::Acquire) & UFFD_FEATURE_THREAD_ID) != 0 {
        pid as u32
    } else {
        0
    };
    let msg = UffdMsg::pagefault(page_base, flags, ptid);

    // Arm the page wait key and register our waiter BEFORE re-validating the
    // live PTE/registration so any concurrent `UFFDIO_WRITEPROTECT`/`COPY`/
    // `WAKE`/`UNREGISTER` either clears the fault before `still_faulting()`
    // observes it or marks our waiter resolved after.
    let wait_keys = [WaitKey::UserfaultPage(uffd.id)];
    let guard = PollWaitGuard::try_acquire(&wait_keys);

    // Prepare waiter-vector backing strictly outside `uffd.inner` so neither
    // allocation nor retired-backing deallocation ever runs under the spinlock.
    let mut prepared_waiters: Option<(usize, mm::PreparedAdmittedVecCapacity<UffdFaultWaiter>)> =
        None;
    let waiter_id = loop {
        let mut retired_waiters = None;
        let step = {
            let mut inner = uffd.inner.lock();
            if uffd.is_closed()
                || inner.queue.len().saturating_add(inner.in_flight_events) >= MAX_PENDING_UFFD_MSGS
            {
                Err(None)
            } else {
                if let Some((cap, prep)) = prepared_waiters.take() {
                    if cap > inner.waiters.capacity() {
                        if let Ok(retired) = inner.waiters.install_prepared_deferred(prep) {
                            retired_waiters = Some(retired);
                        }
                    } else {
                        prepared_waiters = Some((cap, prep));
                    }
                }
                if inner.waiters.len() < inner.waiters.capacity() {
                    let wid = inner.next_waiter_id;
                    inner.next_waiter_id = inner.next_waiter_id.wrapping_add(1).max(1);
                    let pushed = inner.waiters.push_reserved(UffdFaultWaiter {
                        id: wid,
                        page_va: page_base,
                        is_wp,
                        resolved: false,
                        aborted: false,
                    });
                    debug_assert!(pushed.is_ok(), "push_reserved with verified spare capacity");
                    Ok(wid)
                } else {
                    let target = inner.waiters.len().saturating_add(1).max(4);
                    Err(Some(target))
                }
            }
        };
        drop(retired_waiters);
        drop(prepared_waiters.take());
        match step {
            Ok(wid) => break wid,
            Err(None) => return Err(SyscallError::EFAULT),
            Err(Some(target)) => {
                let prep =
                    mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                        .map_err(|_| SyscallError::ENOMEM)?;
                prepared_waiters = Some((target, prep));
            }
        }
    };

    struct WaiterCleanup<'a> {
        uffd: &'a UserfaultfdState,
        waiter_id: u64,
        withdraw_unread_msg: bool,
    }
    impl Drop for WaiterCleanup<'_> {
        fn drop(&mut self) {
            let (retired_waiters, retired_queue) = {
                let mut inner = self.uffd.inner.lock();
                inner.waiters.retain_capacity(|w| w.id != self.waiter_id);
                if self.withdraw_unread_msg {
                    inner
                        .queue
                        .retain_capacity(|entry| entry.waiter_id != self.waiter_id);
                }
                (
                    inner.waiters.take_empty_capacity(),
                    if inner.in_flight_events == 0 {
                        inner.queue.take_empty_capacity()
                    } else {
                        None
                    },
                )
            };
            drop(retired_waiters);
            drop(retired_queue);
        }
    }
    let mut cleanup = WaiterCleanup {
        uffd: &uffd,
        waiter_id,
        withdraw_unread_msg: true,
    };

    // Re-check live registration + PTE strictly outside `uffd.inner` so lock
    // ordering (`MmState -> PT_LOCK`) is preserved without inversion.
    let faulting = still_faulting();

    if interruptible_uffd_should_abort(pid) {
        return Err(SyscallError::EINTR);
    }

    // Prepare event-queue backing strictly outside `uffd.inner` and publish
    // the fault message tagged with `waiter_id` so cancellation withdraws it.
    let mut prepared_queue: Option<(usize, mm::PreparedAdmittedVecCapacity<QueuedUffdMsg>)> = None;
    loop {
        enum EnqueueStep {
            Enqueued,
            Resolved,
            NeedCap(usize),
            Err(SyscallError),
        }
        let mut retired_queue = None;
        let step = {
            let mut inner = uffd.inner.lock();
            let state = inner
                .waiters
                .as_slice()
                .iter()
                .find(|w| w.id == waiter_id)
                .map(|w| (w.resolved, w.aborted));
            match state {
                Some((true, _)) | None => EnqueueStep::Resolved,
                Some((_, true)) => EnqueueStep::Err(SyscallError::EFAULT),
                Some((false, false)) if uffd.is_closed() => EnqueueStep::Err(SyscallError::EFAULT),
                Some((false, false)) if !faulting => EnqueueStep::Resolved,
                Some((false, false))
                    if inner.queue.len().saturating_add(inner.in_flight_events)
                        >= MAX_PENDING_UFFD_MSGS =>
                {
                    EnqueueStep::Err(SyscallError::EFAULT)
                }
                Some((false, false)) => {
                    if let Some((cap, prep)) = prepared_queue.take() {
                        if cap > inner.queue.capacity() {
                            if let Ok(retired) = inner.queue.install_prepared_deferred(prep) {
                                retired_queue = Some(retired);
                            }
                        } else {
                            prepared_queue = Some((cap, prep));
                        }
                    }
                    let total_needed = inner.queue.len().saturating_add(inner.in_flight_events);
                    if total_needed < inner.queue.capacity() {
                        let seq = inner.next_msg_seq;
                        inner.next_msg_seq = inner.next_msg_seq.wrapping_add(1).max(1);
                        let pushed = inner.queue.push_reserved(QueuedUffdMsg {
                            seq,
                            waiter_id,
                            msg,
                        });
                        debug_assert!(pushed.is_ok(), "push_reserved with verified spare capacity");
                        EnqueueStep::Enqueued
                    } else {
                        let target = total_needed
                            .saturating_add(1)
                            .clamp(4, MAX_PENDING_UFFD_MSGS);
                        EnqueueStep::NeedCap(target)
                    }
                }
            }
        };
        drop(retired_queue);
        drop(prepared_queue.take());
        match step {
            EnqueueStep::Enqueued => break,
            EnqueueStep::Resolved => {
                cleanup.withdraw_unread_msg = false;
                return Ok(());
            }
            EnqueueStep::Err(err) => return Err(err),
            EnqueueStep::NeedCap(target) => {
                if interruptible_uffd_should_abort(pid) {
                    return Err(SyscallError::EINTR);
                }
                let prep =
                    mm::PreparedAdmittedVecCapacity::try_new(mm::HeapClass::CoreProcess, target)
                        .map_err(|_| SyscallError::ENOMEM)?;
                prepared_queue = Some((target, prep));
            }
        }
    }

    // Wake any handler thread sleeping in `read(uffd)`, `poll(uffd)`, or `epoll_wait`.
    notify_wait_key(WaitKey::Userfaultfd(uffd.id));

    loop {
        if let Some(ref g) = guard {
            g.prepare_scan();
        }
        {
            let inner = uffd.inner.lock();
            if let Some(w) = inner.waiters.as_slice().iter().find(|w| w.id == waiter_id) {
                if w.resolved {
                    cleanup.withdraw_unread_msg = false;
                    return Ok(());
                }
                if w.aborted || uffd.is_closed() {
                    return Err(SyscallError::EFAULT);
                }
            } else {
                cleanup.withdraw_unread_msg = false;
                return Ok(());
            }
        }
        if interruptible_uffd_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        if let Some(ref g) = guard {
            match g.wait_with_timeout(Some(50_000_000)) {
                net::WaitOutcome::Interrupted => {
                    if interruptible_uffd_should_abort(pid) {
                        return Err(SyscallError::EINTR);
                    }
                    // Catchable signal interrupted `wait_with_timeout` early:
                    // yield explicitly instead of busy-spinning while waiting
                    // for the UFFD handler to resolve the page.
                    #[cfg(target_os = "none")]
                    crate::scheduler_hook::drain_and_force_reschedule();
                    #[cfg(not(target_os = "none"))]
                    crate::scheduler_hook::force_reschedule();
                }
                net::WaitOutcome::Woken | net::WaitOutcome::TimedOut => {}
                net::WaitOutcome::Closed | net::WaitOutcome::NoProcess => {
                    crate::scheduler_hook::force_reschedule();
                }
            }
        } else {
            crate::scheduler_hook::force_reschedule();
        }
    }
}

/// Revalidate live `userfaultfd` registration and leaf PTE state for `pid`
/// at `page_base` strictly outside `uffd.inner` (preserving canonical lock
/// order `Process -> MmState -> PT_LOCK`).
fn still_faulting_for_pid(
    pid: ProcessId,
    uffd: &Arc<UserfaultfdState>,
    page_base: usize,
    is_wp: bool,
) -> bool {
    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let mode = if is_wp {
        UFFDIO_REGISTER_MODE_WP
    } else {
        UFFDIO_REGISTER_MODE_MISSING
    };
    let proc = proc_arc.lock();
    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        return false;
    }
    #[cfg(target_os = "none")]
    let root_phys = proc.memory_space;
    #[cfg(target_os = "none")]
    if root_phys == 0 {
        return false;
    }
    let mm_guard = proc.mm.lock();
    let registered = mm_guard
        .lookup_uffd_for_fault(page_base, mode)
        .is_some_and(|live| Arc::ptr_eq(&live, uffd));
    if !registered {
        return false;
    }
    #[cfg(target_os = "none")]
    {
        let leaf = unsafe {
            mm::page_table::with_user_root_manager(root_phys as u64, |mgr| {
                mgr.inspect_user_leaf(VirtAddr::new(page_base as u64))
            })
        }
        .flatten();
        if is_wp {
            matches!(
                leaf,
                Some(
                    mm::page_table::UserLeafEntry::Leaf4K { flags, .. }
                        | mm::page_table::UserLeafEntry::Huge2M { flags, .. }
                ) if flags.contains(
                    PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PTE_UFFD_WP
                ) && !flags.contains(PageTableFlags::WRITABLE)
            )
        } else {
            leaf.is_none()
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        true
    }
}

/// Syscall-safe `userfaultfd` wait helper with live registration and PTE
/// revalidation, returning `Err(SyscallError::EINTR)` on fatal signals,
/// `cgroup.kill`, or sibling `exec_handoff`.
///
/// # Safety / Caller Contract
///
/// MUST be invoked with **zero kernel spinlocks held** and `IF=1`.
pub fn handle_userfault_block_for_syscall(
    pid: ProcessId,
    uffd: Arc<UserfaultfdState>,
    page_va: usize,
    is_write: bool,
    is_wp: bool,
) -> Result<(), SyscallError> {
    let page_base = page_va & !0xfff;
    let uffd_check = Arc::clone(&uffd);
    handle_userfault_block_interruptible(pid, uffd, page_base, is_write, is_wp, || {
        still_faulting_for_pid(pid, &uffd_check, page_base, is_wp)
    })
}

/// Block the faulting thread in `#PF` until user space resolves `page_va` via
/// `UFFDIO_COPY`, `UFFDIO_ZEROPAGE`, `UFFDIO_WRITEPROTECT` (unprotect),
/// `UFFDIO_WAKE`, `UFFDIO_UNREGISTER`, or closes the `userfaultfd`.
///
/// Revalidates live registration and PTE state after publishing the waiter,
/// withdraws any unread event on cancellation, terminates the group on
/// unblocked fatal signals (taking precedence over exec handoff), and returns
/// `Ok(())` on sibling `exec_handoff` so `#PF` exit redirects the leader to the
/// exec trampoline without stalling the exec drain.
///
/// # Safety / Caller Contract
///
/// MUST be invoked with **zero kernel spinlocks held** and `IF=1` (from Ring-3 `#PF`).
pub fn handle_userfault_block(
    pid: ProcessId,
    uffd: Arc<UserfaultfdState>,
    page_va: usize,
    is_write: bool,
    is_wp: bool,
) -> Result<(), ()> {
    match handle_userfault_block_for_syscall(pid, Arc::clone(&uffd), page_va, is_write, is_wp) {
        Ok(()) => Ok(()),
        Err(SyscallError::EINTR) => {
            // Handle pending ordinary `exit_group(code)` requests BEFORE checking
            // `pending_fatal_signal()` (which synthesizes `SIGKILL` whenever
            // `pending_kill` is set) so an ordinary group exit never turns into a
            // false SIGKILL accounting/wait outcome.
            if let Some(code) = crate::process::take_pending_process_exit(pid) {
                drop(uffd);
                crate::process::terminate_pending_exit_and_halt(pid, code);
            }
            // Fatal signals / `cgroup.kill` take precedence over `exec_handoff`.
            // Waiter, PollWaitGuard, and any unread event were already cleaned
            // up before `handle_userfault_block_interruptible` returned.
            if let Some(sig) = crate::signal::pending_fatal_signal(pid) {
                drop(uffd);
                if let Some(code) = crate::process::take_pending_process_exit(pid) {
                    crate::process::terminate_pending_exit_and_halt(pid, code);
                }
                crate::process::terminate_group_with_signal_and_halt(pid, sig as u8);
            }
            // Sibling `exec_handoff` aborted the wait; return `Ok(())` so `#PF`
            // redirects Ring-3 `RIP` to the exec trampoline.
            Ok(())
        }
        Err(_) => Err(()),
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

fn target_process_for_uffd(st: &UserfaultfdState) -> Result<ProcessArc, SyscallError> {
    let mm = st.owner_mm.upgrade().ok_or(SyscallError::ESRCH)?;
    find_uffd_owner(st, &mm, false)
}

fn attached_to_uffd_mm(
    proc: &crate::process::Process,
    expected_mm: &Arc<MmLock>,
    closing: bool,
) -> bool {
    proc.memory_space != 0
        && proc.state != ProcessState::Terminated
        && (closing || proc.state != ProcessState::Zombie)
        && Arc::ptr_eq(&proc.mm, expected_mm)
}

/// The TGID is only a lookup hint. A thread or even a different CLONE_VM
/// group can outlive the creator or keep the old MM across its exec.
/// Call without locks. Callers recheck the generation under Process -> MM
/// at the point of mutation.
fn find_uffd_owner(
    st: &UserfaultfdState,
    expected_mm: &Arc<MmLock>,
    closing: bool,
) -> Result<ProcessArc, SyscallError> {
    if expected_mm.exec_gen() != st.owner_mm_gen {
        return Err(SyscallError::ESRCH);
    }
    let table = crate::process::PROCESS_TABLE.read();
    // Prefer a live task even on close. A zombie retaining its page tables
    // is a last resort for teardown, never an ioctl target.
    let mut zombie = None;
    let leader = table.get(st.owner_tgid).and_then(Option::as_ref);
    for task in leader.into_iter().chain(table.iter().flatten()) {
        let proc = task.lock();
        if attached_to_uffd_mm(&proc, expected_mm, closing) {
            if proc.state != ProcessState::Zombie {
                return Ok(Arc::clone(task));
            }
            zombie = Some(task);
        }
    }
    zombie.cloned().ok_or(SyscallError::ESRCH)
}

/// Always advance in address order through the unordered registration list.
fn next_owned_range(
    mm: &MmState,
    st: &UserfaultfdState,
    cursor: usize,
    end: usize,
) -> Option<(usize, usize)> {
    if cursor >= end {
        return None;
    }
    mm.uffd_ranges
        .iter()
        .filter(|r| core::ptr::eq(r.uffd.as_ref(), st) && r.start < end && r.end > cursor)
        .map(|r| (r.start.max(cursor), r.end.min(end)))
        .min_by_key(|&(start, _)| start)
}

/// A cut can split at most one disjoint registration. Prepare that extra
/// slot before changing the original. Full close never needs allocation.
fn prepare_uffd_cut(
    mm: &mut MmState,
    st: &UserfaultfdState,
    start: usize,
    end: usize,
) -> Result<(), SyscallError> {
    let ranges = &mut mm.uffd_ranges;
    if let Some(index) = ranges
        .iter()
        .position(|r| core::ptr::eq(r.uffd.as_ref(), st) && r.start < start && r.end > end)
    {
        if ranges.len() >= MAX_UFFD_RANGES {
            return Err(SyscallError::ENOMEM);
        }
        let right = MmUffdRange {
            start: end,
            ..ranges[index].clone()
        };
        ranges.try_push(right).map_err(|_| SyscallError::ENOMEM)?;
        ranges[index].end = end;
    }
    Ok(())
}

fn detach_owned_ranges(
    mm: &mut MmState,
    st: &UserfaultfdState,
    start: usize,
    end: usize,
) -> Option<mm::RetiredAdmittedVecCapacity<MmUffdRange>> {
    let ranges = &mut mm.uffd_ranges;
    for r in ranges.iter_mut() {
        if !core::ptr::eq(r.uffd.as_ref(), st) || r.start >= end || r.end <= start {
            continue;
        }
        if r.start < start {
            r.end = start;
        } else {
            r.start = end.min(r.end);
        }
    }
    ranges.retain_capacity(|r| r.start < r.end);
    if !mm.has_uffd_inhibit() {
        mm.uffd_ranges.take_empty_capacity()
    } else {
        None
    }
}

/// RAII transaction guard serializing `UFFDIO_REGISTER` publication through
/// `copy_struct_out` rollback against concurrent same-descriptor register and
/// unregister operations.
struct UffdRegisterTxGuard<'a>(&'a UserfaultfdState);

impl<'a> UffdRegisterTxGuard<'a> {
    fn try_acquire(st: &'a UserfaultfdState) -> Result<Self, SyscallError> {
        if st.unregistering.load(Ordering::Acquire) {
            return Err(SyscallError::EAGAIN);
        }
        if st
            .registering
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(SyscallError::EAGAIN);
        }
        if st.unregistering.load(Ordering::Acquire) {
            st.registering.store(false, Ordering::Release);
            return Err(SyscallError::EAGAIN);
        }
        Ok(Self(st))
    }
}

impl Drop for UffdRegisterTxGuard<'_> {
    fn drop(&mut self) {
        self.0.registering.store(false, Ordering::Release);
    }
}

/// Snapshot of a published `UFFDIO_REGISTER` transaction so failed
/// `copy_struct_out` can restore overwritten prior same-descriptor ranges and
/// modes without ever disturbing a newer registration or performing fallible
/// allocations during normal rollback.
struct PublishedUffdRegisterTx {
    reg_seq: u64,
    saved_prior_clipped: mm::AdmittedVec<MmUffdRange>,
}

fn publish_uffd_register_locked(
    mm: &mut MmState,
    mm_arc: &Arc<MmLock>,
    st: &Arc<UserfaultfdState>,
    start: usize,
    end: usize,
    mode: u64,
) -> Result<
    (
        PublishedUffdRegisterTx,
        crate::process::UffdRegisterMmGuard,
        crate::process::UffdRemovalResult,
    ),
    SyscallError,
> {
    if mm.has_uffd_inhibit() {
        return Err(SyscallError::EAGAIN);
    }
    let mut split_count = 0usize;
    let mut covered_count = 0usize;
    let mut overlap_count = 0usize;
    for r in mm.uffd_ranges.as_slice() {
        if r.uffd.id != st.id || r.end <= start || r.start >= end {
            continue;
        }
        overlap_count += 1;
        if r.start < start && r.end > end {
            split_count += 1;
        } else if r.start >= start && r.end <= end {
            covered_count += 1;
        }
    }
    let projected_len = mm
        .uffd_ranges
        .len()
        .saturating_add(split_count)
        .saturating_sub(covered_count);
    if projected_len >= MAX_UFFD_RANGES {
        return Err(SyscallError::ENOMEM);
    }

    // Snapshot every clipped prior overlapping interval (and its original mode
    // and reg_seq) BEFORE mutating `mm.uffd_ranges`, and pre-reserve capacity
    // for BOTH publication and worst-case rollback restoration.
    let mut saved_prior_clipped = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    if overlap_count > 0 {
        saved_prior_clipped
            .try_reserve_exact(overlap_count)
            .map_err(|_| SyscallError::ENOMEM)?;
        for r in mm.uffd_ranges.as_slice() {
            if r.uffd.id != st.id || r.end <= start || r.start >= end {
                continue;
            }
            let clip_s = r.start.max(start);
            let clip_e = r.end.min(end);
            if clip_s < clip_e {
                saved_prior_clipped
                    .push_reserved(MmUffdRange {
                        start: clip_s,
                        end: clip_e,
                        mode: r.mode,
                        reg_seq: r.reg_seq,
                        uffd: Arc::clone(&r.uffd),
                    })
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
    }
    mm.uffd_ranges
        .try_reserve(
            split_count
                .saturating_add(1)
                .saturating_add(saved_prior_clipped.len()),
        )
        .map_err(|_| SyscallError::ENOMEM)?;

    let reg_seq = st
        .next_reg_seq
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::ENOMEM)?;
    let dedup_removed =
        mm.try_remove_uffd_range_collect_retaining_capacity(start, end, Some(st.id))?;
    mm.uffd_ranges
        .push_reserved(MmUffdRange {
            start,
            end,
            mode,
            reg_seq,
            uffd: Arc::clone(st),
        })
        .map_err(|_| SyscallError::ENOMEM)?;
    // Arm MM-scoped `UFFD_REG_IN_PROGRESS` as the final infallible step before
    // releasing `MmLock` so no other descriptor or eviction can consume
    // rollback capacity or split `reg_seq` across `copy_struct_out`.
    let mm_guard = mm.arm_uffd_register_mm_guard(mm_arc);

    Ok((
        PublishedUffdRegisterTx {
            reg_seq,
            saved_prior_clipped,
        },
        mm_guard,
        dedup_removed,
    ))
}

/// Roll back the single entry carrying `tx.reg_seq` owned by `st`, restoring
/// the exact clipped prior ranges and modes (coalescing adjacent same-mode
/// spans in place) with ZERO heap allocation.
///
/// Because `UffdRegisterMmGuard` holds `UFFD_REG_IN_PROGRESS` continuously
/// across `copy_struct_out`, no other descriptor can register or consume spare
/// capacity in `mm.uffd_ranges`, no overlapping eviction can split `tx.reg_seq`
/// into multiple fragments, and closing another descriptor retains backing
/// capacity. If zero entries match `tx.reg_seq` (e.g. a simulated stale
/// rollback against a newer transaction), this helper leaves `mm.uffd_ranges`
/// untouched and returns `None`.
fn rollback_uffd_register_locked(
    mm: &mut MmState,
    st: &Arc<UserfaultfdState>,
    tx: &PublishedUffdRegisterTx,
) -> Option<(usize, usize)> {
    let idx = mm
        .uffd_ranges
        .as_slice()
        .iter()
        .position(|r| core::ptr::eq(r.uffd.as_ref(), st.as_ref()) && r.reg_seq == tx.reg_seq)?;
    let removed = mm.uffd_ranges.remove_retaining_capacity(idx)?;
    debug_assert!(
        !mm.uffd_ranges
            .as_slice()
            .iter()
            .any(|r| core::ptr::eq(r.uffd.as_ref(), st.as_ref()) && r.reg_seq == tx.reg_seq),
        "UFFD_REG_IN_PROGRESS guarantees a published transaction cannot be split before rollback"
    );
    let (ss, se) = (removed.start, removed.end);
    drop(removed);

    for prior in tx.saved_prior_clipped.as_slice() {
        let is = prior.start.max(ss);
        let ie = prior.end.min(se);
        if is >= ie {
            continue;
        }
        // Prefer in-place coalescing with adjacent same-owner, same-mode
        // remainders so partial-replacement rollback restores the exact
        // original interval without extra slots or allocation.
        let mut left_idx = None;
        let mut right_idx = None;
        for (i, existing) in mm.uffd_ranges.as_slice().iter().enumerate() {
            if !core::ptr::eq(existing.uffd.as_ref(), st.as_ref()) || existing.mode != prior.mode {
                continue;
            }
            if existing.end == is {
                left_idx = Some(i);
            } else if existing.start == ie {
                right_idx = Some(i);
            }
        }
        match (left_idx, right_idx) {
            (Some(li), Some(ri)) if li != ri => {
                let merged_end = mm.uffd_ranges[ri].end;
                mm.uffd_ranges[li].end = merged_end;
                let _ = mm.uffd_ranges.remove_retaining_capacity(ri);
            }
            (Some(li), _) => {
                mm.uffd_ranges[li].end = ie;
            }
            (_, Some(ri)) => {
                mm.uffd_ranges[ri].start = is;
            }
            (None, None) => {
                let restored = MmUffdRange {
                    start: is,
                    end: ie,
                    mode: prior.mode,
                    reg_seq: prior.reg_seq,
                    uffd: Arc::clone(st),
                };
                if mm.uffd_ranges.push_reserved(restored).is_err() {
                    debug_assert!(
                        false,
                        "rollback_uffd_register_locked: pre-reserved restoration capacity exhausted"
                    );
                }
            }
        }
    }

    (ss < se).then_some((ss, se))
}

/// Verify that every page in `[start, end)` is covered by registered ranges of
/// `st` in `mm.uffd_ranges` carrying at least one mode bit in `required_mode`.
fn is_range_registered_for_uffd(
    mm: &MmState,
    st: &Arc<UserfaultfdState>,
    start: usize,
    end: usize,
    required_mode: u64,
) -> bool {
    let mut cur = start;
    while cur < end {
        let mut advanced_to = cur;
        for r in mm.uffd_ranges.as_slice() {
            if Arc::ptr_eq(&r.uffd, st)
                && (r.mode & required_mode) != 0
                && r.start <= cur
                && r.end > cur
            {
                if r.end > advanced_to {
                    advanced_to = r.end;
                }
            }
        }
        if advanced_to <= cur {
            return false;
        }
        cur = advanced_to.min(end);
    }
    true
}

/// Frame allocator wrapper that records up to 3 intermediate page-table frames
/// allocated by `map_page` so `UFFDIO_COPY`/`UFFDIO_ZEROPAGE` accurately charge
/// them to the target process's cgroup and per-AS PT ledger.
struct UffdPtRecorder {
    inner: FrameAllocator,
    used: [Option<PhysFrame<Size4KiB>>; 3],
    count: usize,
}

impl UffdPtRecorder {
    fn new() -> Self {
        Self {
            inner: FrameAllocator::new(),
            used: [None; 3],
            count: 0,
        }
    }
}

unsafe impl x86_64::structures::paging::FrameAllocator<Size4KiB> for UffdPtRecorder {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        let frame = self.inner.allocate_frame()?;
        if self.count < self.used.len() {
            self.used[self.count] = Some(frame);
            self.count += 1;
        }
        Some(frame)
    }
}

fn validate_range(start: u64, len: u64) -> Result<(usize, usize), SyscallError> {
    if len == 0 || (start & 0xfff) != 0 || (len & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let s = usize::try_from(start).map_err(|_| SyscallError::EINVAL)?;
    let l = usize::try_from(len).map_err(|_| SyscallError::EINVAL)?;
    let end = s
        .checked_add(l)
        .filter(|&e| e <= USER_SPACE_TOP)
        .ok_or(SyscallError::EINVAL)?;
    Ok((s, end))
}

/// Dispatch `ioctl(2)` commands on a `userfaultfd(323)` file descriptor.
pub fn handle_uffd_ioctl(st: &Arc<UserfaultfdState>, cmd: u64, arg: u64) -> SyscallResult {
    // Linux `ksys_ioctl` takes `unsigned int cmd`; mask to 32 bits so musl's
    // sign-extended `int req` (`0xffff_ffff_c018_aa3f`) matches `UFFDIO_*`.
    let cmd = cmd & 0xffff_ffff;
    let _pin = UserfaultfdFile::try_pin(st).map_err(|_| SyscallError::EBADF)?;
    match cmd {
        UFFDIO_API => {
            let mut api: UffdioApi = copy_struct_in(arg as *const u8)?;
            if api.api != UFFD_API_VERSION {
                return Err(SyscallError::EINVAL);
            }
            if (api.features & !UFFD_SUPPORTED_FEATURES) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let req_features = api.features;
            {
                let _guard = st.inner.lock();
                if st.api_initialized.load(Ordering::Acquire) {
                    return Err(SyscallError::EINVAL);
                }
                st.features.store(req_features, Ordering::Release);
                st.api_initialized.store(true, Ordering::Release);
            }
            api.features = UFFD_SUPPORTED_FEATURES;
            api.ioctls = UFFD_API_IOCTLS;
            if let Err(e) = copy_struct_out(arg as *mut u8, &api) {
                let _guard = st.inner.lock();
                st.api_initialized.store(false, Ordering::Release);
                st.features.store(0, Ordering::Release);
                return Err(e);
            }
            Ok(0)
        }
        UFFDIO_REGISTER => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let mut reg: UffdioRegister = copy_struct_in(arg as *const u8)?;
            let (start, end) = validate_range(reg.range.start, reg.range.len)?;
            if reg.mode == 0
                || (reg.mode & !(UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP)) != 0
            {
                return Err(SyscallError::EINVAL);
            }
            let _reg_tx_guard = UffdRegisterTxGuard::try_acquire(st)?;
            let proc_arc = target_process_for_uffd(st)?;
            let expected_mm = st.owner_mm.upgrade().ok_or(SyscallError::ESRCH)?;
            // Hold a THP promotion inhibitor across huge-page splitting AND
            // registration publication so a split `ENOMEM` never mutates or
            // corrupts existing `mm.uffd_ranges` registrations.
            struct UffdRegInhibitGuard(Option<Arc<crate::process::MmLock>>);
            impl Drop for UffdRegInhibitGuard {
                fn drop(&mut self) {
                    if let Some(mm) = self.0.take() {
                        let mut guard = mm.lock();
                        guard.swap_out_inhibit = guard.swap_out_inhibit.saturating_sub(1);
                    }
                }
            }
            let validate_register_mm = |proc: &crate::process::Process,
                                        mm: &crate::process::MmState|
             -> Result<(), SyscallError> {
                if !attached_to_uffd_mm(proc, &expected_mm, false)
                    || mm.mm_exec_gen != st.owner_mm_gen
                {
                    return Err(SyscallError::ESRCH);
                }
                if mm.fork_in_progress
                    || mm.has_uffd_inhibit()
                    || st.unregistering.load(Ordering::Acquire)
                {
                    return Err(SyscallError::EAGAIN);
                }
                // Verify the entire range is covered by private anonymous VMAs (not secret/file/shared/transient).
                let mut cur = start;
                while cur < end {
                    let Some((&vma_start, &entry)) = mm.mmap_regions.range(..=cur).next_back()
                    else {
                        return Err(SyscallError::EINVAL);
                    };
                    let vma_end = vma_start.saturating_add(entry.len());
                    if vma_end <= cur {
                        return Err(SyscallError::EINVAL);
                    }
                    if entry.has_transient() {
                        return Err(SyscallError::EAGAIN);
                    }
                    if entry.is_shared()
                        || entry.is_file()
                        || entry.is_prot_none()
                        || mm.is_secret_page(cur)
                    {
                        return Err(SyscallError::EINVAL);
                    }
                    cur = vma_end.min(end);
                }
                // Reject overlapping registration by a different uffd.
                for existing in mm.uffd_ranges.as_slice() {
                    if existing.start < end
                        && existing.end > start
                        && !Arc::ptr_eq(&existing.uffd, st)
                    {
                        return Err(SyscallError::EBUSY);
                    }
                }
                Ok(())
            };

            let mut _inhibit_guard = UffdRegInhibitGuard(None);
            let pre_split = {
                let proc = proc_arc.lock();
                let mut mm = proc.mm.lock();
                validate_register_mm(&proc, &mm)?;
                if mm.may_have_huge_pages(start, end) {
                    mm.swap_out_inhibit = mm.swap_out_inhibit.saturating_add(1);
                    let in_flight = mm.swap_out_in_progress;
                    Some((Arc::clone(&proc.mm), in_flight))
                } else {
                    None
                }
            };
            if let Some((mm_arc, mut in_flight)) = pre_split {
                _inhibit_guard.0 = Some(Arc::clone(&mm_arc));
                while in_flight {
                    if let Some(pid) = current_pid() {
                        if crate::signal::pending_fatal_signal(pid).is_some() {
                            return Err(SyscallError::EINTR);
                        }
                    }
                    crate::scheduler_hook::force_reschedule();
                    let mm_snap = mm_arc.lock();
                    if mm_snap.mm_exec_gen != st.owner_mm_gen {
                        return Err(SyscallError::ESRCH);
                    }
                    in_flight = mm_snap.swap_out_in_progress;
                }
                loop {
                    if mm_arc.lock().mm_exec_gen != st.owner_mm_gen {
                        return Err(SyscallError::ESRCH);
                    }
                    match crate::syscall::split_huge_pages_in_range_gen(
                        &proc_arc,
                        &mm_arc,
                        start,
                        end - start,
                        Some(st.owner_mm_gen),
                    ) {
                        Ok(()) => break,
                        Err(SyscallError::EAGAIN) => {
                            if let Some(pid) = current_pid() {
                                if crate::signal::pending_fatal_signal(pid).is_some() {
                                    return Err(SyscallError::EINTR);
                                }
                            }
                            crate::scheduler_hook::force_reschedule();
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            let (reg_tx, reg_mm_guard, dedup_removed) = {
                let proc = proc_arc.lock();
                let mut mm = proc.mm.lock();
                validate_register_mm(&proc, &mm)?;
                publish_uffd_register_locked(&mut mm, &proc.mm, st, start, end, reg.mode)?
            };
            drop(dedup_removed);
            reg.ioctls = UFFD_API_RANGE_IOCTLS;
            if let Err(e) = copy_struct_out(arg as *mut u8, &reg) {
                let rolled_back_span = if let Ok(proc_arc) = target_process_for_uffd(st) {
                    let proc = proc_arc.lock();
                    let mut mm = proc.mm.lock();
                    if !attached_to_uffd_mm(&proc, &expected_mm, false)
                        || mm.mm_exec_gen != st.owner_mm_gen
                    {
                        None
                    } else {
                        rollback_uffd_register_locked(&mut mm, st, &reg_tx)
                    }
                } else {
                    None
                };
                // Drop `reg_mm_guard` outside `Process`/`MmState` locks: clears
                // `UFFD_REG_IN_PROGRESS` and reclaims empty backing if idle.
                drop(reg_mm_guard);
                drop(reg_tx);
                if let Some((ss, se)) = rolled_back_span {
                    st.wake_range(ss, se.saturating_sub(ss));
                }
                return Err(e);
            }
            drop(reg_mm_guard);
            drop(reg_tx);
            Ok(0)
        }
        UFFDIO_UNREGISTER => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let range: UffdioRange = copy_struct_in(arg as *const u8)?;
            let (start, end) = validate_range(range.start, range.len)?;
            // Serialize with any in-flight `UFFDIO_REGISTER` transaction and
            // concurrent `UFFDIO_UNREGISTER`.
            if st.registering.load(Ordering::Acquire) {
                return Err(SyscallError::EAGAIN);
            }
            // Installers check this gate under MmState on every pass.
            if st.unregistering.swap(true, Ordering::AcqRel) {
                return Err(SyscallError::EAGAIN);
            }
            if st.registering.load(Ordering::Acquire) {
                st.unregistering.store(false, Ordering::Release);
                return Err(SyscallError::EAGAIN);
            }
            let result = unregister_owned_ranges(st, start, end, false);
            st.unregistering.store(false, Ordering::Release);
            result?;
            Ok(0)
        }
        UFFDIO_WAKE => {
            if !st.api_initialized.load(Ordering::Acquire) {
                return Err(SyscallError::EINVAL);
            }
            let range: UffdioRange = copy_struct_in(arg as *const u8)?;
            let (start, end) = validate_range(range.start, range.len)?;
            st.wake_range(start, end - start);
            Ok(0)
        }
        UFFDIO_COPY => handle_uffd_copy_or_zero(st, arg, false),
        UFFDIO_ZEROPAGE => handle_uffd_copy_or_zero(st, arg, true),
        UFFDIO_WRITEPROTECT => handle_uffd_writeprotect(st, arg),
        _ => Err(SyscallError::ENOTTY),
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

fn handle_uffd_copy_or_zero(st: &Arc<UserfaultfdState>, arg: u64, is_zero: bool) -> SyscallResult {
    if !st.api_initialized.load(Ordering::Acquire) {
        return Err(SyscallError::EINVAL);
    }
    let (dst_u64, src_u64, len_u64, mode) = if is_zero {
        let zp: UffdioZeropage = copy_struct_in(arg as *const u8)?;
        if (zp.mode & !UFFDIO_ZEROPAGE_MODE_DONTWAKE) != 0 {
            return Err(SyscallError::EINVAL);
        }
        (zp.range.start, 0u64, zp.range.len, zp.mode)
    } else {
        let cp: UffdioCopy = copy_struct_in(arg as *const u8)?;
        if (cp.mode & !(UFFDIO_COPY_MODE_DONTWAKE | UFFDIO_COPY_MODE_WP)) != 0 {
            return Err(SyscallError::EINVAL);
        }
        (cp.dst, cp.src, cp.len, cp.mode)
    };
    if len_u64 > MAX_UFFD_IOCTL_BYTES {
        return Err(SyscallError::EINVAL);
    }
    let (dst_start, dst_end) = validate_range(dst_u64, len_u64)?;
    let proc_arc = target_process_for_uffd(st)?;

    let mut stage_buf = if is_zero {
        None
    } else {
        Some(alloc_zeroed_page_buf()?)
    };

    let mut done = 0usize;
    let mut partial_err: Option<SyscallError> = None;
    let total = dst_end - dst_start;

    while done < total {
        let page_va = dst_start + done;
        if let Some(ref mut buf) = stage_buf {
            let src_ptr = (src_u64 as usize)
                .checked_add(done)
                .ok_or(SyscallError::EFAULT)? as *const u8;
            if let Err(e) = copy_from_user(buf.as_mut_slice(), src_ptr) {
                partial_err = Some(e);
                break;
            }
        }

        // Allocate fresh physical frame and populate it outside Process/MmState/PT locks.
        let mut frame_alloc = FrameAllocator::new();
        let Some(frame) = frame_alloc.allocate_frame() else {
            partial_err = Some(SyscallError::ENOMEM);
            break;
        };
        let Some(frame_virt) = mm::try_phys_to_virt(frame.start_address(), 4096) else {
            frame_alloc.deallocate_frame(frame);
            partial_err = Some(SyscallError::ENOMEM);
            break;
        };
        unsafe {
            if let Some(ref buf) = stage_buf {
                core::ptr::copy_nonoverlapping(buf.as_ptr(), frame_virt.as_mut_ptr::<u8>(), 4096);
            } else {
                core::ptr::write_bytes(frame_virt.as_mut_ptr::<u8>(), 0, 4096);
            }
        }
        core::sync::atomic::compiler_fence(Ordering::Release);

        // Install the page into the target process's page table.
        let install_res: Result<bool, SyscallError> = 'install: {
            let Some(expected_mm) = st.owner_mm.upgrade() else {
                break 'install Err(SyscallError::ESRCH);
            };
            let proc = proc_arc.lock();
            if !attached_to_uffd_mm(&proc, &expected_mm, false) {
                Err(SyscallError::ESRCH)
            } else {
                let root_phys = proc.memory_space as u64;
                let user_root_phys = proc.user_memory_space as u64;
                let is_current_as =
                    is_current_address_space(proc.memory_space, proc.user_memory_space);
                let mut mm = proc.mm.lock();
                if mm.mm_exec_gen != st.owner_mm_gen {
                    Err(SyscallError::ESRCH)
                } else if mm.fork_in_progress {
                    Err(SyscallError::EAGAIN)
                } else {
                    let set_wp = !is_zero && (mode & UFFDIO_COPY_MODE_WP) != 0;
                    let req_mode = if set_wp {
                        UFFDIO_REGISTER_MODE_WP
                    } else {
                        UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP
                    };
                    if set_wp && st.unregistering.load(Ordering::Acquire) {
                        Err(SyscallError::EAGAIN)
                    } else if !is_range_registered_for_uffd(
                        &mm,
                        st,
                        page_va,
                        page_va + 4096,
                        req_mode,
                    ) {
                        Err(SyscallError::EINVAL)
                    } else {
                        let vma = mm
                            .mmap_regions
                            .range(..=page_va)
                            .next_back()
                            .map(|(&b, &e)| (b, e));
                        match vma {
                            None => Err(SyscallError::ENOENT),
                            Some((vma_base, entry))
                                if page_va >= vma_base.saturating_add(entry.len()) =>
                            {
                                Err(SyscallError::ENOENT)
                            }
                            Some((_, entry)) if entry.has_transient() => Err(SyscallError::EAGAIN),
                            Some((_, entry))
                                if entry.is_shared()
                                    || entry.is_file()
                                    || entry.is_prot_none()
                                    || mm.is_secret_page(page_va) =>
                            {
                                Err(SyscallError::EINVAL)
                            }
                            Some((vma_base, entry)) => {
                                let mut flags =
                                    PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
                                if set_wp {
                                    flags |= PTE_UFFD_WP;
                                } else if entry.prot_write() {
                                    flags |= PageTableFlags::WRITABLE;
                                }
                                if !entry.prot_exec() {
                                    flags |= PageTableFlags::NO_EXECUTE;
                                }
                                let virt = VirtAddr::new(page_va as u64);
                                let page = Page::<Size4KiB>::containing_address(virt);
                                let mut pt_rec = UffdPtRecorder::new();
                                let map_res = unsafe {
                                    with_user_root_manager_sync(
                                        root_phys,
                                        user_root_phys,
                                        |mgr| -> (Result<(), SyscallError>, bool) {
                                            if mgr.translate_with_flags(virt).is_some() {
                                                return (Err(SyscallError::EEXIST), false);
                                            }
                                            if let Some(raw) = mgr.read_raw_user_pte(virt) {
                                                if mm::page_table::is_swap_pte(raw) {
                                                    return (Err(SyscallError::EEXIST), false);
                                                }
                                            }
                                            match mgr.map_page(page, frame, flags, &mut pt_rec) {
                                                Ok(()) => (Ok(()), true),
                                                Err(_) => (Err(SyscallError::ENOMEM), false),
                                            }
                                        },
                                    )
                                };
                                if pt_rec.count > 0 {
                                    let pt_bytes = (pt_rec.count as u64).saturating_mul(4096);
                                    crate::cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
                                    mm.record_shared_fault_pt_charge(&pt_rec.used, pt_bytes);
                                }
                                match map_res {
                                    Some(Ok(())) => {
                                        if entry.is_unfaulted() {
                                            if let Some(slot) = mm.mmap_regions.get_mut(&vma_base) {
                                                slot.clear_unfaulted();
                                            }
                                        }
                                        if entry.is_lazy_anon() {
                                            mm.lazy_anon_resident_bytes =
                                                mm.lazy_anon_resident_bytes.saturating_add(0x1000);
                                        }
                                        Ok(is_current_as)
                                    }
                                    Some(Err(e)) => Err(e),
                                    None => Err(SyscallError::EAGAIN),
                                }
                            }
                        }
                    }
                }
            }
        };

        match install_res {
            Ok(is_current_as) => {
                if is_current_as {
                    mm::tlb_shootdown::flush_page_local(VirtAddr::new(page_va as u64));
                }
                done += 4096;
            }
            Err(e) => {
                frame_alloc.deallocate_frame(frame);
                partial_err = Some(e);
                break;
            }
        }
    }

    let dontwake = if is_zero {
        (mode & UFFDIO_ZEROPAGE_MODE_DONTWAKE) != 0
    } else {
        (mode & UFFDIO_COPY_MODE_DONTWAKE) != 0
    };
    if done > 0 && !dontwake {
        st.wake_range(dst_start, done);
    }

    // Write back progress count (exact Linux semantics: copy/zeropage carries
    // bytes resolved, or negative errno when zero bytes succeeded; `SyscallError`
    // discriminants are already negative).
    let report = if done > 0 {
        done as i64
    } else if let Some(e) = partial_err {
        e as i64
    } else {
        0
    };
    if is_zero {
        let mut zp: UffdioZeropage = copy_struct_in(arg as *const u8)?;
        zp.zeropage = report;
        copy_struct_out(arg as *mut u8, &zp)?;
    } else {
        let mut cp: UffdioCopy = copy_struct_in(arg as *const u8)?;
        cp.copy = report;
        copy_struct_out(arg as *mut u8, &cp)?;
    }

    if let Some(e) = partial_err {
        return Err(e);
    }
    Ok(0)
}

/// A removed UFFD marker must not override another write inhibitor or
/// resurrect an earlier VMA's permissions after dropping the MM lock.
fn without_uffd_wp(mm: &MmState, va: usize, flags: PageTableFlags) -> PageTableFlags {
    let mut updated = flags & !(PTE_UFFD_WP | PageTableFlags::WRITABLE);
    let inhibited =
        crate::fork::cow_flag() | crate::fork::cow_readonly_flag() | mm::page_table::PTE_SWAP_WP;
    if !flags.intersects(inhibited)
        && mm.vma_containing(va).is_some_and(|(_, entry)| {
            entry.prot_write() && !entry.is_prot_none() && !entry.is_file() && !entry.is_shared()
        })
    {
        updated |= PageTableFlags::WRITABLE;
    }
    updated
}

fn handle_uffd_writeprotect(st: &Arc<UserfaultfdState>, arg: u64) -> SyscallResult {
    if !st.api_initialized.load(Ordering::Acquire) {
        return Err(SyscallError::EINVAL);
    }
    let wp: UffdioWriteprotect = copy_struct_in(arg as *const u8)?;
    if (wp.mode & !(UFFDIO_WRITEPROTECT_MODE_WP | UFFDIO_WRITEPROTECT_MODE_DONTWAKE)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let (start, end) = validate_range(wp.range.start, wp.range.len)?;
    let enable_wp = (wp.mode & UFFDIO_WRITEPROTECT_MODE_WP) != 0;
    let dontwake = (wp.mode & UFFDIO_WRITEPROTECT_MODE_DONTWAKE) != 0;
    if enable_wp && dontwake {
        return Err(SyscallError::EINVAL);
    }

    let proc_arc = target_process_for_uffd(st)?;
    let mut cur = start;
    let mut full_vma_validated = false;
    let mut loop_err: Option<SyscallError> = None;

    enum WpPassOutcome {
        Done,
        Continue,
        NeedsSwapIn(usize, u64),
        NeedsHugeSplit(usize, alloc::sync::Arc<crate::process::MmLock>),
        WaitSwapOut,
        Err(SyscallError),
    }

    while cur < end {
        let pass_start = cur;
        let mut changed = false;
        let mut last_is_current_as = false;
        let mut last_root_phys: u64 = 0;
        let pass = 'pass: {
            let Some(expected_mm) = st.owner_mm.upgrade() else {
                break 'pass WpPassOutcome::Err(SyscallError::ESRCH);
            };
            let proc = proc_arc.lock();
            if !attached_to_uffd_mm(&proc, &expected_mm, false) {
                WpPassOutcome::Err(SyscallError::ESRCH)
            } else {
                let root_phys = proc.memory_space as u64;
                let user_root_phys = proc.user_memory_space as u64;
                let is_current_as =
                    is_current_address_space(proc.memory_space, proc.user_memory_space);
                last_is_current_as = is_current_as;
                last_root_phys = root_phys;
                let mm = proc.mm.lock();
                if mm.mm_exec_gen != st.owner_mm_gen {
                    WpPassOutcome::Err(SyscallError::ESRCH)
                } else if mm.fork_in_progress || st.unregistering.load(Ordering::Acquire) {
                    WpPassOutcome::Err(SyscallError::EAGAIN)
                } else if mm.swap_out_in_progress {
                    WpPassOutcome::WaitSwapOut
                } else {
                    // Validate the full `[start, end)` registration and VMA span
                    // once up front; after resuming from a per-page swap-in,
                    // revalidate only the registration entry and VMA covering
                    // `cur` so total work stays O(N) instead of O(N^2).
                    let reg_end = if !full_vma_validated {
                        if is_range_registered_for_uffd(
                            &mm,
                            st,
                            start,
                            end,
                            UFFDIO_REGISTER_MODE_WP,
                        ) {
                            Some(end)
                        } else {
                            None
                        }
                    } else {
                        mm.uffd_ranges
                            .as_slice()
                            .iter()
                            .filter(|r| {
                                Arc::ptr_eq(&r.uffd, st)
                                    && (r.mode & UFFDIO_REGISTER_MODE_WP) != 0
                                    && r.start <= cur
                                    && r.end > cur
                            })
                            .map(|r| r.end.min(end))
                            .max()
                    };
                    let Some(reg_end) = reg_end else {
                        break 'pass WpPassOutcome::Err(SyscallError::EINVAL);
                    };
                    let mut vma_err: Option<SyscallError> = None;
                    let mut vma_cur = cur;
                    let vma_limit = if full_vma_validated {
                        cur.saturating_add(4096).min(reg_end)
                    } else {
                        end
                    };
                    while vma_cur < vma_limit {
                        let Some((&vma_start, &entry)) =
                            mm.mmap_regions.range(..=vma_cur).next_back()
                        else {
                            vma_err = Some(SyscallError::EINVAL);
                            break;
                        };
                        let vma_end = vma_start.saturating_add(entry.len());
                        if vma_end <= vma_cur {
                            vma_err = Some(SyscallError::EINVAL);
                            break;
                        }
                        if entry.has_transient() {
                            vma_err = Some(SyscallError::EAGAIN);
                            break;
                        }
                        if entry.is_shared()
                            || entry.is_file()
                            || entry.is_prot_none()
                            || mm.is_secret_page(vma_cur)
                        {
                            vma_err = Some(SyscallError::EINVAL);
                            break;
                        }
                        vma_cur = vma_end.min(vma_limit);
                    }
                    if let Some(err) = vma_err {
                        WpPassOutcome::Err(err)
                    } else {
                        full_vma_validated = true;
                        let walk_end = if cur == start && vma_limit == end {
                            end
                        } else {
                            // Bound the walk to the validated VMA and UFFD
                            // registration span after swap-in resume.
                            mm.mmap_regions
                                .range(..=cur)
                                .next_back()
                                .map_or(cur, |(&b, &e)| b.saturating_add(e.len()).min(reg_end))
                        };
                        let mut swap_needed: Option<(usize, u64)> = None;
                        let mut huge_split_needed: Option<usize> = None;
                        let mut update_err: Option<SyscallError> = None;
                        unsafe {
                            let pass =
                                with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
                                    let (span, walk_end) = mgr.user_pt_span(cur, walk_end);
                                    if span == UserPtSpan::Skip {
                                        cur = walk_end;
                                    }
                                    while cur < walk_end {
                                        let virt = VirtAddr::new(cur as u64);
                                        let page = Page::<Size4KiB>::containing_address(virt);
                                        match mgr.inspect_user_leaf(virt) {
                                            Some(mm::page_table::UserLeafEntry::Huge2M {
                                                ..
                                            }) => {
                                                huge_split_needed = Some(cur);
                                                break;
                                            }
                                            Some(mm::page_table::UserLeafEntry::Leaf4K {
                                                flags,
                                                ..
                                            }) => {
                                                if flags.contains(
                                                    PageTableFlags::PRESENT
                                                        | PageTableFlags::USER_ACCESSIBLE,
                                                ) {
                                                    if enable_wp {
                                                        let new_flags = (flags
                                                            & !PageTableFlags::WRITABLE)
                                                            | PTE_UFFD_WP;
                                                        if new_flags != flags {
                                                            match mgr.update_flags(page, new_flags)
                                                            {
                                                                Ok(()) => changed = true,
                                                                Err(_) => {
                                                                    update_err =
                                                                        Some(SyscallError::EIO);
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                    } else if flags.contains(PTE_UFFD_WP) {
                                                        let new_flags =
                                                            without_uffd_wp(&mm, cur, flags);
                                                        match mgr.update_flags(page, new_flags) {
                                                            Ok(()) => changed = true,
                                                            Err(_) => {
                                                                update_err =
                                                                    Some(SyscallError::EIO);
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            None => {
                                                if enable_wp {
                                                    if let Some(raw) = mgr.read_raw_user_pte(virt) {
                                                        if mm::page_table::is_swap_pte(raw) {
                                                            swap_needed = Some((cur, raw));
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        cur += 4096;
                                    }
                                    ((), false)
                                });
                            if pass.is_none() {
                                update_err = Some(SyscallError::ESRCH);
                            }
                        }
                        if let Some(err) = update_err {
                            WpPassOutcome::Err(err)
                        } else if let Some(split_va) = huge_split_needed {
                            WpPassOutcome::NeedsHugeSplit(split_va, Arc::clone(&proc.mm))
                        } else if let Some((swap_va, raw)) = swap_needed {
                            WpPassOutcome::NeedsSwapIn(swap_va, raw)
                        } else if cur < end {
                            WpPassOutcome::Continue
                        } else {
                            WpPassOutcome::Done
                        }
                    }
                }
            }
        };

        // Complete this batch before a voluntary switch or partial failure.
        if changed {
            if last_is_current_as {
                mm::tlb_shootdown::flush_current_as_range(
                    VirtAddr::new(pass_start as u64),
                    cur - pass_start,
                );
            } else {
                mm::tlb_shootdown::flush_address_space_range(
                    PhysAddr::new(last_root_phys),
                    VirtAddr::new(pass_start as u64),
                    cur - pass_start,
                );
            }
        }
        if cur > pass_start && cur < end {
            crate::scheduler_hook::cond_resched();
        }
        match pass {
            WpPassOutcome::Done => break,
            WpPassOutcome::Continue => {}
            WpPassOutcome::NeedsSwapIn(swap_va, raw) => {
                match crate::swap::swap_in_remote_page(&proc_arc, swap_va, raw) {
                    Ok(_) => {
                        cur = swap_va;
                    }
                    Err(crate::swap::SwapInError::Retry) => {
                        if let Some(pid) = current_pid() {
                            if crate::signal::pending_fatal_signal(pid).is_some() {
                                loop_err = Some(SyscallError::EINTR);
                                break;
                            }
                        }
                        crate::scheduler_hook::force_reschedule();
                        cur = swap_va;
                    }
                    Err(crate::swap::SwapInError::Fatal) => {
                        loop_err = Some(SyscallError::ENOMEM);
                        break;
                    }
                }
            }
            WpPassOutcome::NeedsHugeSplit(split_va, mm_arc) => {
                match crate::syscall::split_huge_pages_in_range_gen(
                    &proc_arc,
                    &mm_arc,
                    split_va,
                    4096,
                    Some(st.owner_mm_gen),
                ) {
                    Ok(()) => {
                        cur = split_va;
                    }
                    Err(SyscallError::EAGAIN) => {
                        if let Some(pid) = current_pid() {
                            if crate::signal::pending_fatal_signal(pid).is_some() {
                                loop_err = Some(SyscallError::EINTR);
                                break;
                            }
                        }
                        crate::scheduler_hook::force_reschedule();
                        cur = split_va;
                    }
                    Err(err) => {
                        loop_err = Some(err);
                        break;
                    }
                }
            }
            WpPassOutcome::WaitSwapOut => {
                if let Some(pid) = current_pid() {
                    if crate::signal::pending_fatal_signal(pid).is_some() {
                        loop_err = Some(SyscallError::EINTR);
                        break;
                    }
                }
                crate::scheduler_hook::force_reschedule();
            }
            WpPassOutcome::Err(err) => {
                loop_err = Some(err);
                break;
            }
        }
    }

    if let Some(err) = loop_err {
        return Err(err);
    }

    if !enable_wp && !dontwake {
        st.wake_range(start, end - start);
    }
    Ok(0)
}

/// Keep each registration in place until all its WP markers have been
/// removed and flushed. The unregister gate prevents re-protection during
/// this interval. On final close the ioctl pins have already drained.
fn unregister_owned_ranges(
    st: &UserfaultfdState,
    start: usize,
    end: usize,
    closing: bool,
) -> Result<(), SyscallError> {
    let expected_mm = st.owner_mm.upgrade().ok_or(SyscallError::ESRCH)?;
    let mut process = find_uffd_owner(st, &expected_mm, closing)?;
    let mut cursor = start;
    loop {
        let (base, next, changed, current, root_phys) = {
            let proc = process.lock();
            if !attached_to_uffd_mm(&proc, &expected_mm, closing) {
                // A reschedule between PT spans may have retired this task.
                // Continue from the flushed cursor using a surviving sharer.
                drop(proc);
                process = find_uffd_owner(st, &expected_mm, closing)?;
                continue;
            }
            let mut mm = proc.mm.lock();
            if mm.mm_exec_gen != st.owner_mm_gen {
                return Err(SyscallError::ESRCH);
            }
            if cursor == start && !closing {
                if mm.has_uffd_inhibit() {
                    return Err(SyscallError::EAGAIN);
                }
                if !mm
                    .has_vma_overlap_checked(start, end)
                    .map_err(|_| SyscallError::EINVAL)?
                {
                    return Err(SyscallError::EINVAL);
                }
                prepare_uffd_cut(&mut mm, st, start, end)?;
            }
            let Some((base, limit)) = next_owned_range(&mm, st, cursor, end) else {
                let retired_cap = detach_owned_ranges(&mut mm, st, start, end);
                drop(mm);
                drop(proc);
                drop(retired_cap);
                break;
            };
            let (next, changed) = clear_uffd_wp_span_locked(&proc, &mm, base, limit)?;
            (
                base,
                next,
                changed,
                is_current_address_space(proc.memory_space, proc.user_memory_space),
                proc.memory_space as u64,
            )
        };
        if changed {
            flush_uffd_wp_span(st, current, root_phys, base, next);
        }
        cursor = next;
        if cursor < end {
            crate::scheduler_hook::cond_resched();
        }
    }
    if !closing {
        st.wake_range(start, end - start);
    }
    Ok(())
}

fn flush_uffd_wp_span(
    st: &UserfaultfdState,
    current: bool,
    root_phys: u64,
    base: usize,
    next: usize,
) {
    #[cfg(all(test, feature = "host_harness"))]
    if tests::hosted_wp::observe_flush(st, root_phys, base, next) {
        return;
    }
    if current {
        mm::tlb_shootdown::flush_current_as_range(VirtAddr::new(base as u64), next - base);
    } else {
        mm::tlb_shootdown::flush_address_space_range(
            PhysAddr::new(root_phys),
            VirtAddr::new(base as u64),
            next - base,
        );
    }
}

fn clear_uffd_wp_span_locked(
    proc: &crate::process::Process,
    mm: &MmState,
    start: usize,
    end: usize,
) -> Result<(usize, bool), SyscallError> {
    let root_phys = proc.memory_space as u64;
    let user_root_phys = proc.user_memory_space as u64;
    #[cfg(all(test, feature = "host_harness"))]
    if let Some(result) = tests::hosted_wp::clear(mm, root_phys, start, end) {
        return Ok(result);
    }
    // SAFETY: the owner, MM identity and exec generation were revalidated
    // under Process -> MmState. No pointer escapes the PT lock.
    unsafe {
        with_user_root_manager_sync(root_phys, user_root_phys, |mgr| {
            let (span, next) = mgr.user_pt_span(start, end);
            let mut changed = false;
            if span == UserPtSpan::Table {
                for cur in (start..next).step_by(4096) {
                    let page = Page::<Size4KiB>::containing_address(VirtAddr::new(cur as u64));
                    let updated = mgr.update_user_page_flags_no_flush(page, |flags| {
                        if !flags.contains(PageTableFlags::USER_ACCESSIBLE | PTE_UFFD_WP) {
                            return None;
                        }
                        Some(without_uffd_wp(mm, cur, flags))
                    });
                    // Absent and supervisor leaves cannot carry a user WP marker.
                    changed |= matches!(updated, Ok(true));
                }
            }
            ((next, changed), false)
        })
    }
    .ok_or(SyscallError::ESRCH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "host_harness")]
    pub(super) mod hosted_wp {
        extern crate std;
        use super::*;
        use crate::process::{self, HostedTasks};
        use core::cell::Cell;

        // Only substitute the privileged PT walk and TLB instruction. Use
        // the real ioctl, VMA reconciliation, close, and waiter paths.
        const ROOT: u64 = 0x2000_0000;
        const PAGE: usize = 0x4000_0000;
        std::thread_local! {
            static LEAF: Cell<Option<PageTableFlags>> = const { Cell::new(None) };
            static FLUSHED: Cell<bool> = const { Cell::new(false) };
        }

        pub(crate) fn clear(
            mm: &MmState,
            root: u64,
            start: usize,
            end: usize,
        ) -> Option<(usize, bool)> {
            let flags = LEAF.get()?;
            assert_eq!((root, start, end), (ROOT, PAGE, PAGE + 4096));
            assert!(flags.contains(PTE_UFFD_WP));
            LEAF.set(Some(without_uffd_wp(mm, start, flags)));
            Some((end, true))
        }

        pub(crate) fn observe_flush(
            st: &UserfaultfdState,
            root: u64,
            start: usize,
            end: usize,
        ) -> bool {
            let Some(flags) = LEAF.get() else {
                return false;
            };
            assert_eq!((root, start, end), (ROOT, PAGE, PAGE + 4096));
            assert!(!flags.contains(PTE_UFFD_WP));
            assert!(flags.contains(PageTableFlags::WRITABLE));
            assert!(!st.is_closed());
            assert!(!st.inner.lock().waiters.as_slice()[0].resolved);
            assert_eq!(st.owner_mm.upgrade().unwrap().lock().uffd_ranges.len(), 1);
            FLUSHED.set(true);
            true
        }

        #[test]
        fn uffd_ioctl_and_wp_close_survive_zombie_leader_and_shared_vm_peers() {
            let _wait = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
            let mut fixture = HostedTasks::<3>::new();
            fixture.enable_usercopy();
            fixture.join_thread(0, 1);
            let [leader, sibling, peer] = &fixture.tasks;
            let [tgid, tid, _] = fixture.pids;
            process::set_current_pid(Some(tid));
            let mm = Arc::clone(&leader.lock().mm);
            leader.lock().state = ProcessState::Zombie;
            for task in [leader, sibling, peer] {
                let mut p = task.lock();
                p.attach_shared_mm_for_test(Arc::clone(&mm));
                p.memory_space = ROOT as usize;
            }
            mm.lock()
                .mmap_regions
                .try_insert(
                    PAGE,
                    crate::syscall::MmapEntry::from_len_flags(
                        4096,
                        crate::syscall::MMAP_REGION_FLAG_PROT_WRITE,
                    ),
                )
                .unwrap();
            let stale =
                UserfaultfdState::try_new(900, tgid, Arc::downgrade(&mm), mm.exec_gen() + 1, true)
                    .unwrap();
            assert!(matches!(
                target_process_for_uffd(&stale),
                Err(SyscallError::ESRCH)
            ));

            for case in 0..3 {
                let st = UserfaultfdState::try_new(
                    901 + case,
                    tgid,
                    Arc::downgrade(&mm),
                    mm.exec_gen(),
                    true,
                )
                .unwrap();
                st.api_initialized.store(true, Ordering::Release);
                assert!(Arc::ptr_eq(
                    &target_process_for_uffd(&st).unwrap(),
                    if case == 0 { sibling } else { peer }
                ));
                let mut reg = UffdioRegister {
                    range: UffdioRange {
                        start: PAGE as u64,
                        len: 4096,
                    },
                    mode: UFFDIO_REGISTER_MODE_WP,
                    ioctls: 0,
                };
                assert_eq!(
                    handle_uffd_ioctl(&st, UFFDIO_REGISTER, core::ptr::addr_of_mut!(reg) as u64),
                    Ok(0)
                );
                assert_eq!(reg.ioctls, UFFD_API_RANGE_IOCTLS);
                st.inner
                    .lock()
                    .waiters
                    .try_push(UffdFaultWaiter {
                        id: 1,
                        page_va: PAGE,
                        is_wp: true,
                        resolved: false,
                        aborted: false,
                    })
                    .unwrap();
                if case == 2 {
                    peer.lock().state = ProcessState::Terminated;
                    assert!(matches!(
                        target_process_for_uffd(&st),
                        Err(SyscallError::ESRCH)
                    ));
                    assert!(Arc::ptr_eq(
                        &find_uffd_owner(&st, &mm, true).unwrap(),
                        leader
                    ));
                }
                LEAF.set(Some(
                    PageTableFlags::USER_ACCESSIBLE | PageTableFlags::PRESENT | PTE_UFFD_WP,
                ));
                FLUSHED.set(false);
                st.on_fd_drop();
                assert!(FLUSHED.get());
                assert!(st.is_closed() && mm.lock().uffd_ranges.is_empty());
                assert!(st.inner.lock().waiters.as_slice()[0].resolved);
                LEAF.set(None);
                sibling.lock().memory_space = 0;
            }
        }
    }

    #[test]
    fn uffd_msg_layout_and_bytes_match_linux_uapi() {
        let msg = UffdMsg::pagefault(
            0x7000_2000,
            UFFD_PAGEFAULT_FLAG_WRITE | UFFD_PAGEFAULT_FLAG_WP,
            42,
        );
        let bytes = msg.to_bytes();
        assert_eq!(bytes[0], UFFD_EVENT_PAGEFAULT);
        assert_eq!(
            u64::from_ne_bytes(bytes[8..16].try_into().unwrap()),
            UFFD_PAGEFAULT_FLAG_WRITE | UFFD_PAGEFAULT_FLAG_WP
        );
        assert_eq!(
            u64::from_ne_bytes(bytes[16..24].try_into().unwrap()),
            0x7000_2000
        );
        assert_eq!(u32::from_ne_bytes(bytes[24..28].try_into().unwrap()), 42);
    }

    #[test]
    fn unregister_clips_owned_ranges_and_preserves_other_registrations() {
        let mut mm = MmState::new(0);
        let a = UserfaultfdState::try_new(7, 1, Weak::new(), 0, true).unwrap();
        let b = UserfaultfdState::try_new(8, 1, Weak::new(), 0, true).unwrap();
        assert_eq!(next_owned_range(&mm, &a, 0, USER_SPACE_TOP), None);
        let wp = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PTE_UFFD_WP;
        assert!(!without_uffd_wp(&mm, 0x2000, wp).contains(PageTableFlags::WRITABLE));
        mm.mmap_regions
            .try_insert(
                0x1000,
                crate::syscall::MmapEntry::from_len_flags(
                    0x4000,
                    crate::syscall::MMAP_REGION_FLAG_PROT_WRITE,
                ),
            )
            .unwrap();
        assert!(without_uffd_wp(&mm, 0x2000, wp).contains(PageTableFlags::WRITABLE));
        for inhibit in [
            crate::fork::cow_flag(),
            crate::fork::cow_readonly_flag(),
            mm::page_table::PTE_SWAP_WP,
        ] {
            let cleared = without_uffd_wp(&mm, 0x2000, wp | inhibit);
            assert!(!cleared.intersects(PageTableFlags::WRITABLE | PTE_UFFD_WP));
            assert!(cleared.contains(inhibit));
        }
        for (owner, start, end) in [
            (&a, 0xa000, 0xe000),
            (&b, 0x7000, 0x9000),
            (&a, 0x1000, 0x5000),
        ] {
            mm.uffd_ranges
                .try_push(MmUffdRange {
                    start,
                    end,
                    mode: UFFDIO_REGISTER_MODE_WP,
                    reg_seq: 1,
                    uffd: Arc::clone(owner),
                })
                .unwrap();
        }
        assert_eq!(
            next_owned_range(&mm, &a, 0x2000, 0xc000),
            Some((0x2000, 0x5000))
        );
        assert_eq!(
            next_owned_range(&mm, &a, 0x5000, 0xc000),
            Some((0xa000, 0xc000))
        );
        assert_eq!(next_owned_range(&mm, &a, 0xc000, 0xc000), None);
        prepare_uffd_cut(&mut mm, &a, 0x2000, 0x4000).unwrap();
        let _ = detach_owned_ranges(&mut mm, &a, 0x2000, 0x4000);
        assert_eq!(
            next_owned_range(&mm, &a, 0, USER_SPACE_TOP),
            Some((0x1000, 0x2000))
        );
        assert_eq!(
            next_owned_range(&mm, &a, 0x2000, USER_SPACE_TOP),
            Some((0x4000, 0x5000))
        );
        let _ = detach_owned_ranges(&mut mm, &a, 0, USER_SPACE_TOP);
        assert_eq!(next_owned_range(&mm, &a, 0, USER_SPACE_TOP), None);
        assert_eq!(
            next_owned_range(&mm, &b, 0, USER_SPACE_TOP),
            Some((0x7000, 0x9000))
        );
        // While live UFFD eviction inhibit is active, closing/detaching the last
        // owner retains preallocated `uffd_ranges` backing capacity instead of
        // shrinking or deallocating under the MM lock.
        let cap_before = mm.uffd_ranges.capacity();
        mm.uffd_inhibit = 1;
        let inhibited_cap = detach_owned_ranges(&mut mm, &b, 0, USER_SPACE_TOP);
        assert!(inhibited_cap.is_none());
        assert!(mm.uffd_ranges.is_empty());
        assert_eq!(mm.uffd_ranges.capacity(), cap_before);
        mm.uffd_inhibit = 0;
        let released_cap = mm.uffd_ranges.take_empty_capacity();
        assert!(released_cap.is_some());
        assert_eq!(mm.uffd_ranges.capacity(), 0);
        drop(released_cap);
    }

    #[test]
    fn uffd_register_tx_rollback_preserves_prior_modes_and_newer_registrations() {
        mm::publish_heap_budgets();
        let st = UserfaultfdState::try_new(31, 1, Weak::new(), 0, true).expect("alloc uffd");
        let st2 = UserfaultfdState::try_new(32, 1, Weak::new(), 0, true).expect("alloc uffd 2");
        let mm_arc = Arc::new(MmLock::new(MmState::new(0x1000_0000)));

        // 1. Exact replacement copyout failure restores prior registration and
        // mode while `UffdRegisterMmGuard` blocks concurrent independent
        // descriptors and overlapping evictions from stealing rollback capacity.
        let (tx0, guard0, d0) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x2000,
                0x4000,
                UFFDIO_REGISTER_MODE_MISSING,
            )
            .expect("initial publish")
        };
        drop(guard0);
        drop(d0);
        drop(tx0);

        let (tx_exact, guard_exact, d_exact) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x2000,
                0x4000,
                UFFDIO_REGISTER_MODE_WP,
            )
            .expect("exact replacement publish")
        };
        drop(d_exact);
        {
            let mut mm = mm_arc.lock();
            assert!(mm.has_uffd_inhibit());
            assert_eq!(mm.uffd_ranges.len(), 1);
            assert_eq!(mm.uffd_ranges[0].mode, UFFDIO_REGISTER_MODE_WP);
            // Independent descriptor `st2` cannot publish or steal capacity
            // while `guard_exact` holds `UFFD_REG_IN_PROGRESS`.
            assert_eq!(
                publish_uffd_register_locked(
                    &mut mm,
                    &mm_arc,
                    &st2,
                    0x8000,
                    0x9000,
                    UFFDIO_REGISTER_MODE_MISSING,
                )
                .err(),
                Some(SyscallError::EAGAIN)
            );
            // Overlapping eviction cannot split `tx_exact` during copyout.
            assert_eq!(
                mm.try_prepare_remove_uffd_ranges(&[], &[(0x2000, 0x3000)])
                    .err(),
                Some(SyscallError::EAGAIN)
            );
            let span = rollback_uffd_register_locked(&mut mm, &st, &tx_exact);
            assert_eq!(span, Some((0x2000, 0x4000)));
            assert_eq!(mm.uffd_ranges.len(), 1);
            assert_eq!(
                (
                    mm.uffd_ranges[0].start,
                    mm.uffd_ranges[0].end,
                    mm.uffd_ranges[0].mode,
                ),
                (0x2000, 0x4000, UFFDIO_REGISTER_MODE_MISSING)
            );
        }
        drop(guard_exact);
        drop(tx_exact);
        assert!(!mm_arc.lock().has_uffd_inhibit());

        // 2. Partial replacement + mode change copyout failure coalesces back
        // to the original full span and mode without losing coverage.
        mm_arc.lock().uffd_ranges.clear();
        let (tx_base, guard_base, d_base) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x1000,
                0x5000,
                UFFDIO_REGISTER_MODE_MISSING,
            )
            .expect("publish base span")
        };
        drop(guard_base);
        drop(d_base);
        drop(tx_base);

        let (tx_partial, guard_partial, d_partial) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x2000,
                0x4000,
                UFFDIO_REGISTER_MODE_MISSING | UFFDIO_REGISTER_MODE_WP,
            )
            .expect("publish partial mode-change span")
        };
        drop(d_partial);
        {
            let mut mm = mm_arc.lock();
            assert_eq!(mm.uffd_ranges.len(), 3);
            let span = rollback_uffd_register_locked(&mut mm, &st, &tx_partial);
            assert_eq!(span, Some((0x2000, 0x4000)));
            assert_eq!(mm.uffd_ranges.len(), 1);
            assert_eq!(
                (
                    mm.uffd_ranges[0].start,
                    mm.uffd_ranges[0].end,
                    mm.uffd_ranges[0].mode,
                ),
                (0x1000, 0x5000, UFFDIO_REGISTER_MODE_MISSING)
            );
        }
        drop(guard_partial);
        drop(tx_partial);

        // 3. Simulated stale rollback against a newer transaction (`reg_seq`
        // mismatch): Tx A publishes `[0x2000, 0x4000)`, Tx B replaces it with
        // `[0x1000, 0x5000)` (newer `reg_seq`, WP mode) and a waiter blocks on
        // `0x4000`. Tx A's rollback MUST NOT truncate Tx B or wake its waiter.
        mm_arc.lock().uffd_ranges.clear();
        let (tx_a, guard_a, d_a) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x2000,
                0x4000,
                UFFDIO_REGISTER_MODE_MISSING,
            )
            .expect("publish tx_a")
        };
        drop(guard_a);
        drop(d_a);
        let (tx_b, guard_b, d_b) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x1000,
                0x5000,
                UFFDIO_REGISTER_MODE_WP,
            )
            .expect("publish tx_b")
        };
        drop(d_b);
        assert_ne!(tx_a.reg_seq, tx_b.reg_seq);
        {
            let mut inner = st.inner.lock();
            inner
                .waiters
                .try_push(UffdFaultWaiter {
                    id: 77,
                    page_va: 0x4000,
                    is_wp: true,
                    resolved: false,
                    aborted: false,
                })
                .expect("queue waiter on right fragment");
        }
        {
            let mut mm = mm_arc.lock();
            let span = rollback_uffd_register_locked(&mut mm, &st, &tx_a);
            assert_eq!(
                span, None,
                "stale rollback must not match newer registration"
            );
            assert_eq!(mm.uffd_ranges.len(), 1);
            assert_eq!(
                (
                    mm.uffd_ranges[0].start,
                    mm.uffd_ranges[0].end,
                    mm.uffd_ranges[0].mode,
                    mm.uffd_ranges[0].reg_seq,
                ),
                (0x1000, 0x5000, UFFDIO_REGISTER_MODE_WP, tx_b.reg_seq)
            );
        }
        assert!(
            !st.inner.lock().waiters[0].resolved,
            "stale rollback must not spuriously wake newer registration's waiter"
        );
        drop(guard_b);
        drop(tx_a);
        drop(tx_b);

        // 4. Rolling back the sole registration automatically reclaims empty
        // backing capacity when `UffdRegisterMmGuard` drops outside `MmLock`.
        mm_arc.lock().uffd_ranges.clear();
        let (tx_sole, guard_sole, d_sole) = {
            let mut mm = mm_arc.lock();
            publish_uffd_register_locked(
                &mut mm,
                &mm_arc,
                &st,
                0x6000,
                0x7000,
                UFFDIO_REGISTER_MODE_MISSING,
            )
            .expect("publish sole registration")
        };
        drop(d_sole);
        {
            let mut mm = mm_arc.lock();
            assert_eq!(
                rollback_uffd_register_locked(&mut mm, &st, &tx_sole),
                Some((0x6000, 0x7000))
            );
            assert!(mm.uffd_ranges.is_empty());
        }
        drop(guard_sole);
        drop(tx_sole);
        assert_eq!(mm_arc.lock().uffd_ranges.capacity(), 0);
        assert!(!mm_arc.lock().has_uffd_inhibit());

        // 5. `UffdRegisterTxGuard` serializes concurrent register/unregister.
        let guard = UffdRegisterTxGuard::try_acquire(&st).expect("acquire reg tx guard");
        assert_eq!(
            UffdRegisterTxGuard::try_acquire(&st).err(),
            Some(SyscallError::EAGAIN)
        );
        assert!(st.registering.load(Ordering::Acquire));
        drop(guard);
        assert!(!st.registering.load(Ordering::Acquire));
        let guard2 = UffdRegisterTxGuard::try_acquire(&st).expect("re-acquire reg tx guard");
        drop(guard2);
    }

    #[test]
    fn uffd_state_queue_and_wake_lifecycle() {
        let st = UserfaultfdState::try_new(7, 1, Weak::new(), 0, true).expect("alloc uffd");
        assert!(!st.has_pending_events());
        st.api_initialized.store(true, Ordering::Release);
        {
            let mut inner = st.inner.lock();
            inner
                .queue
                .try_push(QueuedUffdMsg {
                    seq: 1,
                    waiter_id: 1,
                    msg: UffdMsg::pagefault(0x4000_0000, UFFD_PAGEFAULT_FLAG_WRITE, 0),
                })
                .unwrap();
            inner
                .waiters
                .try_push(UffdFaultWaiter {
                    id: 1,
                    page_va: 0x4000_0000,
                    is_wp: false,
                    resolved: false,
                    aborted: false,
                })
                .unwrap();
        }
        assert!(st.has_pending_events());
        let mut out = [0u8; 32];
        assert_eq!(st.pop_msgs(&mut out), 32);
        assert_eq!(out[0], UFFD_EVENT_PAGEFAULT);
        assert!(!st.has_pending_events());

        st.wake_range(0x4000_0000, 0x1000);
        assert!(st.inner.lock().waiters.as_slice()[0].resolved);

        let ioctl = UserfaultfdFile::try_pin(&st).unwrap();
        st.on_fd_drop();
        assert!(!st.is_closed());
        drop(ioctl);
        assert!(st.is_closed());
        assert!(UserfaultfdFile::try_pin(&st).is_err());
    }

    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    #[test]
    fn uffd_interruptible_block_returns_eintr_on_fatal_signal_and_skips_stale_fault() {
        extern crate std;
        mm::publish_heap_budgets();
        let _wk_guard = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _ctx_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let fixture = crate::process::child_creation_test_support::Fixture::new();
        let (pid, _) = fixture.pids();

        let st = UserfaultfdState::try_new(88, pid, Weak::new(), 0, true).expect("alloc uffd");
        st.api_initialized.store(true, Ordering::Release);

        // 1. Stale UFFD-WP snapshot (`still_faulting` returns `false`):
        //    must return Ok(()) immediately without enqueuing a UffdMsg or
        //    leaving a dangling waiter behind.
        assert_eq!(
            handle_userfault_block_interruptible(
                pid,
                Arc::clone(&st),
                0x5000_0000,
                true,
                true,
                || false,
            ),
            Ok(())
        );
        assert!(!st.has_pending_events());
        assert!(st.inner.lock().waiters.is_empty());

        // 2. Concurrent `wake_range` firing during `still_faulting()` must also
        //    resolve cleanly without enqueuing a duplicate UffdMsg.
        let st_for_cb = Arc::clone(&st);
        assert_eq!(
            handle_userfault_block_interruptible(
                pid,
                Arc::clone(&st),
                0x5000_1000,
                true,
                true,
                || {
                    st_for_cb.wake_range(0x5000_1000, 0x1000);
                    true
                },
            ),
            Ok(())
        );
        assert!(!st.has_pending_events());
        assert!(st.inner.lock().waiters.is_empty());

        // Panic-safe, bounded worker harness: cancels & joins unconditionally
        // on drop, disarms emergency kill once `finish()` succeeds, and fails
        // the test if the worker times out or exits before running its callback.
        struct BoundedWorker {
            cancel: Arc<AtomicBool>,
            uffd: Arc<UserfaultfdState>,
            parent: ProcessArc,
            handle: Option<std::thread::JoinHandle<bool>>,
            finished: bool,
        }
        impl BoundedWorker {
            fn spawn<F>(uffd: Arc<UserfaultfdState>, parent: ProcessArc, on_enqueued: F) -> Self
            where
                F: FnOnce(&Arc<UserfaultfdState>, &ProcessArc) + Send + 'static,
            {
                let cancel = Arc::new(AtomicBool::new(false));
                let cancel_w = Arc::clone(&cancel);
                let uffd_w = Arc::clone(&uffd);
                let parent_w = Arc::clone(&parent);
                let handle = std::thread::spawn(move || -> bool {
                    struct UnblockOnDrop {
                        uffd: Arc<UserfaultfdState>,
                        parent: ProcessArc,
                        disarmed: bool,
                    }
                    impl Drop for UnblockOnDrop {
                        fn drop(&mut self) {
                            if !self.disarmed {
                                self.parent
                                    .lock()
                                    .pending_kill
                                    .store(true, Ordering::Release);
                                notify_wait_key(WaitKey::UserfaultPage(self.uffd.id));
                            }
                        }
                    }
                    let mut guard = UnblockOnDrop {
                        uffd: Arc::clone(&uffd_w),
                        parent: Arc::clone(&parent_w),
                        disarmed: false,
                    };
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                    while !uffd_w.has_pending_events() {
                        if cancel_w.load(Ordering::Acquire) || std::time::Instant::now() >= deadline
                        {
                            return false;
                        }
                        std::thread::yield_now();
                    }
                    on_enqueued(&uffd_w, &parent_w);
                    guard.disarmed = true;
                    true
                });
                Self {
                    cancel,
                    uffd,
                    parent,
                    handle: Some(handle),
                    finished: false,
                }
            }

            fn finish(mut self) {
                self.finished = true;
                self.cancel.store(true, Ordering::Release);
                let ran = self
                    .handle
                    .take()
                    .expect("worker handle present")
                    .join()
                    .expect("bounded UFFD worker thread join");
                assert!(
                    ran,
                    "bounded UFFD worker timed out or was cancelled before running its callback"
                );
            }
        }
        impl Drop for BoundedWorker {
            fn drop(&mut self) {
                if self.finished {
                    return;
                }
                self.cancel.store(true, Ordering::Release);
                self.parent
                    .lock()
                    .pending_kill
                    .store(true, Ordering::Release);
                notify_wait_key(WaitKey::UserfaultPage(self.uffd.id));
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }

        // 3. Post-enqueue `pending_kill` (as set by `cgroup.kill` while blocked
        //    in the wait loop): must return `Err(SyscallError::EINTR)`, remove
        //    the waiter, AND withdraw the unread UffdMsg from `queue`.
        {
            assert!(!fixture.parent.lock().pending_kill.load(Ordering::Acquire));
            assert!(fixture.parent.lock().exec_handoff.is_none());
            let worker = BoundedWorker::spawn(
                Arc::clone(&st),
                Arc::clone(&fixture.parent),
                |uffd_w, parent_w| {
                    parent_w.lock().pending_kill.store(true, Ordering::Release);
                    notify_wait_key(WaitKey::UserfaultPage(uffd_w.id));
                },
            );
            assert_eq!(
                handle_userfault_block_interruptible(
                    pid,
                    Arc::clone(&st),
                    0x5000_2000,
                    true,
                    true,
                    || true,
                ),
                Err(SyscallError::EINTR)
            );
            worker.finish();
            assert!(
                !st.has_pending_events(),
                "cancelled UFFD wait must withdraw its unread UffdMsg"
            );
            assert!(st.inner.lock().waiters.is_empty());
            assert_eq!(st.inner.lock().waiters.capacity(), 0);
            assert_eq!(st.inner.lock().queue.capacity(), 0);
            fixture
                .parent
                .lock()
                .pending_kill
                .store(false, Ordering::Release);
        }

        // 4. Post-enqueue sibling `exec_handoff` (while blocked in the wait
        //    loop): must abort via `wait_should_abort(pid)` with `EINTR`,
        //    remove the waiter, and withdraw its unread UffdMsg so the leader
        //    never deadlocks an exec drain.
        {
            assert!(!fixture.parent.lock().pending_kill.load(Ordering::Acquire));
            assert!(fixture.parent.lock().exec_handoff.is_none());
            let (_, sibling_pid) = fixture.pids();
            let worker = BoundedWorker::spawn(
                Arc::clone(&st),
                Arc::clone(&fixture.parent),
                move |uffd_w, parent_w| {
                    parent_w.lock().exec_handoff = Some(
                        crate::process::ExecHandoff::test_dummy_for_wait_abort(sibling_pid),
                    );
                    notify_wait_key(WaitKey::UserfaultPage(uffd_w.id));
                },
            );
            assert_eq!(
                handle_userfault_block_interruptible(
                    pid,
                    Arc::clone(&st),
                    0x5000_3000,
                    true,
                    true,
                    || true,
                ),
                Err(SyscallError::EINTR)
            );
            worker.finish();
            assert!(
                !st.has_pending_events(),
                "exec_handoff-aborted UFFD wait must withdraw its unread UffdMsg"
            );
            assert!(st.inner.lock().waiters.is_empty());
            fixture.parent.lock().exec_handoff = None;
        }

        // 5. Failed read copyout (`EFAULT`) preserves original `waiter_id`
        //    in-place with zero allocation so subsequent cancellation still
        //    withdraws the restored event.
        {
            assert!(!fixture.parent.lock().pending_kill.load(Ordering::Acquire));
            assert!(fixture.parent.lock().exec_handoff.is_none());
            let rollback_exercised = Arc::new(AtomicBool::new(false));
            let rollback_flag = Arc::clone(&rollback_exercised);
            let worker = BoundedWorker::spawn(
                Arc::clone(&st),
                Arc::clone(&fixture.parent),
                move |uffd_w, parent_w| {
                    let mut buf = [0u8; 32];
                    let (n, batch) = uffd_w.pop_msgs_batch(&mut buf);
                    assert_eq!(n, 32);
                    let batch = batch.expect("popped fault event");
                    // Simulate failed user-buffer copyout (`EFAULT`): drop
                    // batch without commit so it rolls back in-place.
                    drop(batch);
                    assert!(
                        uffd_w.has_pending_events(),
                        "failed read copyout must restore event for active waiter"
                    );
                    rollback_flag.store(true, Ordering::Release);
                    // Now cancel the originating waiter; it must still withdraw
                    // the restored event because its `waiter_id` was preserved.
                    parent_w.lock().pending_kill.store(true, Ordering::Release);
                    notify_wait_key(WaitKey::UserfaultPage(uffd_w.id));
                },
            );
            assert_eq!(
                handle_userfault_block_interruptible(
                    pid,
                    Arc::clone(&st),
                    0x5000_4000,
                    true,
                    true,
                    || true,
                ),
                Err(SyscallError::EINTR)
            );
            worker.finish();
            assert!(
                rollback_exercised.load(Ordering::Acquire),
                "scenario 5 must actually execute failed-read rollback before cancellation"
            );
            assert!(
                !st.has_pending_events(),
                "post-failed-read cancellation must withdraw restored event"
            );
            assert!(st.inner.lock().waiters.is_empty());
            assert_eq!(st.inner.lock().in_flight_events, 0);
            assert_eq!(st.inner.lock().queue.capacity(), 0);
            fixture
                .parent
                .lock()
                .pending_kill
                .store(false, Ordering::Release);
        }

        // 6. Concurrent cancellation DURING an in-flight failing read must NOT
        //    resurrect the cancelled waiter's event, while preserving any still-
        //    active waiter's event in original FIFO order with zero allocation.
        {
            let st_ro = UserfaultfdState::try_new(89, pid, Weak::new(), 0, true).expect("uffd");
            st_ro.api_initialized.store(true, Ordering::Release);
            {
                let mut inner = st_ro.inner.lock();
                inner.waiters.try_reserve(2).expect("waiters reserve");
                inner.queue.try_reserve(3).expect("queue reserve");
                let _ = inner.waiters.push_reserved(UffdFaultWaiter {
                    id: 10,
                    page_va: 0x6000_0000,
                    is_wp: true,
                    resolved: false,
                    aborted: false,
                });
                let _ = inner.waiters.push_reserved(UffdFaultWaiter {
                    id: 20,
                    page_va: 0x6000_1000,
                    is_wp: true,
                    resolved: false,
                    aborted: false,
                });
                let _ = inner.queue.push_reserved(QueuedUffdMsg {
                    seq: 1,
                    waiter_id: 10,
                    msg: UffdMsg::pagefault(0x6000_0000, UFFD_PAGEFAULT_FLAG_WRITE, 0),
                });
                let _ = inner.queue.push_reserved(QueuedUffdMsg {
                    seq: 2,
                    waiter_id: 20,
                    msg: UffdMsg::pagefault(0x6000_1000, UFFD_PAGEFAULT_FLAG_WRITE, 0),
                });
            }
            let cap_before = st_ro.inner.lock().queue.capacity();
            let mut buf = [0u8; 64];
            let (n, batch) = st_ro.pop_msgs_batch(&mut buf);
            assert_eq!(n, 64);
            let batch = batch.expect("popped 2 events");
            assert_eq!(st_ro.inner.lock().in_flight_events, 2);
            // While copyout is in flight: waiter 10 is cancelled AND a newer
            // waiter 30 enqueues an event after the popped pair.
            {
                let mut inner = st_ro.inner.lock();
                inner.waiters.retain_capacity(|w| w.id != 10);
                let _ = inner.waiters.try_push(UffdFaultWaiter {
                    id: 30,
                    page_va: 0x6000_2000,
                    is_wp: true,
                    resolved: false,
                    aborted: false,
                });
                let _ = inner.queue.push_reserved(QueuedUffdMsg {
                    seq: 3,
                    waiter_id: 30,
                    msg: UffdMsg::pagefault(0x6000_2000, UFFD_PAGEFAULT_FLAG_WRITE, 0),
                });
            }
            // Copyout fails -> drop batch without commit.
            drop(batch);
            {
                let inner = st_ro.inner.lock();
                assert_eq!(inner.in_flight_events, 0);
                assert_eq!(
                    inner.queue.capacity(),
                    cap_before,
                    "rollback must be allocation-free"
                );
                let ids: alloc::vec::Vec<u64> =
                    inner.queue.as_slice().iter().map(|e| e.waiter_id).collect();
                assert_eq!(
                    ids,
                    alloc::vec![20, 30],
                    "cancelled waiter 10 must not be resurrected; active waiter 20 must precede newer waiter 30"
                );
            }
        }

        // 7. Two overlapping concurrent readers rolling back in BOTH orders
        //    (A before B, and B before A) from [A, B, C] must preserve exact
        //    global FIFO order [A, B, C] with zero heap allocation.
        for drop_a_first in [true, false] {
            let st_two = UserfaultfdState::try_new(90, pid, Weak::new(), 0, true).expect("uffd");
            st_two.api_initialized.store(true, Ordering::Release);
            {
                let mut inner = st_two.inner.lock();
                inner.waiters.try_reserve(3).expect("waiters reserve");
                inner.queue.try_reserve(3).expect("queue reserve");
                for (idx, wid) in [101u64, 102, 103].into_iter().enumerate() {
                    let va = 0x6100_0000 + idx * 0x1000;
                    let _ = inner.waiters.push_reserved(UffdFaultWaiter {
                        id: wid,
                        page_va: va,
                        is_wp: true,
                        resolved: false,
                        aborted: false,
                    });
                    let _ = inner.queue.push_reserved(QueuedUffdMsg {
                        seq: (idx + 1) as u64,
                        waiter_id: wid,
                        msg: UffdMsg::pagefault(va, UFFD_PAGEFAULT_FLAG_WRITE, 0),
                    });
                }
            }
            let cap_before = st_two.inner.lock().queue.capacity();
            let mut buf_a = [0u8; 32];
            let mut buf_b = [0u8; 32];
            let (na, batch_a) = st_two.pop_msgs_batch(&mut buf_a);
            let (nb, batch_b) = st_two.pop_msgs_batch(&mut buf_b);
            assert_eq!(na, 32);
            assert_eq!(nb, 32);
            let batch_a = batch_a.expect("batch A");
            let batch_b = batch_b.expect("batch B");
            assert_eq!(st_two.inner.lock().in_flight_events, 2);
            if drop_a_first {
                drop(batch_a);
                drop(batch_b);
            } else {
                drop(batch_b);
                drop(batch_a);
            }
            let inner = st_two.inner.lock();
            assert_eq!(inner.in_flight_events, 0);
            assert_eq!(
                inner.queue.capacity(),
                cap_before,
                "overlapping rollback must be allocation-free"
            );
            let ids: alloc::vec::Vec<u64> =
                inner.queue.as_slice().iter().map(|e| e.waiter_id).collect();
            assert_eq!(
                ids,
                alloc::vec![101, 102, 103],
                "overlapping read rollbacks (drop_a_first={drop_a_first}) must preserve exact FIFO order"
            );
        }

        // 8. Blocking empty-queue `read_events_mode_with_wait` must abort with
        //    `EINTR` deterministically once parked in wait for:
        //    (a) `pending_kill` (`cgroup.kill`),
        //    (b) sibling `exec_handoff`, and
        //    (c) `WaitOutcome::Interrupted` directly.
        {
            struct CurrentPidRestore(Option<ProcessId>);
            impl Drop for CurrentPidRestore {
                fn drop(&mut self) {
                    crate::process::set_current_pid(self.0);
                }
            }
            let prev_pid = current_pid();
            let _pid_restore = CurrentPidRestore(prev_pid);
            crate::process::set_current_pid(Some(pid));

            let st_blk = UserfaultfdState::try_new(91, pid, Weak::new(), 0, false).expect("uffd");
            st_blk.api_initialized.store(true, Ordering::Release);
            let (_, sibling_pid) = fixture.pids();

            #[derive(Clone, Copy, Debug)]
            enum ReaderAbortKind {
                PendingKill,
                ExecHandoff,
                DirectInterrupted,
            }

            for kind in [
                ReaderAbortKind::PendingKill,
                ReaderAbortKind::ExecHandoff,
                ReaderAbortKind::DirectInterrupted,
            ] {
                assert!(!fixture.parent.lock().pending_kill.load(Ordering::Acquire));
                assert!(fixture.parent.lock().exec_handoff.is_none());
                let mut buf = [0u8; 32];
                let mut wait_calls = 0usize;
                let res =
                    st_blk.read_events_mode_with_wait(&mut buf, false, &mut |_| Ok(()), |_g| {
                        wait_calls += 1;
                        assert_eq!(
                            wait_calls, 1,
                            "blocking UFFD reader looped past abort ({kind:?})"
                        );
                        match kind {
                            ReaderAbortKind::PendingKill => {
                                fixture
                                    .parent
                                    .lock()
                                    .pending_kill
                                    .store(true, Ordering::Release);
                                net::WaitOutcome::Woken
                            }
                            ReaderAbortKind::ExecHandoff => {
                                fixture.parent.lock().exec_handoff =
                                    Some(crate::process::ExecHandoff::test_dummy_for_wait_abort(
                                        sibling_pid,
                                    ));
                                net::WaitOutcome::Woken
                            }
                            ReaderAbortKind::DirectInterrupted => net::WaitOutcome::Interrupted,
                        }
                    });
                assert_eq!(
                    wait_calls, 1,
                    "reader must have actually reached wait ({kind:?})"
                );
                assert_eq!(
                    res,
                    Err(SyscallError::EINTR),
                    "blocking empty-queue UFFD reader ({kind:?}) must abort with EINTR"
                );
                fixture
                    .parent
                    .lock()
                    .pending_kill
                    .store(false, Ordering::Release);
                fixture.parent.lock().exec_handoff = None;
            }
        }
    }
}
