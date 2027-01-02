//! poll(7) / select(23) / pselect6(270) / ppoll(271) — pure ABI + readiness core.
//!
//! Post-M0 (Priority 1: event infrastructure). This module holds ONLY the
//! pure, lock-free, allocation-free pieces of the poll/select family: the POLL*
//! constants, the `PollFd` wire struct, the `fd_set` bitmap codec, the
//! timeout-conversion math, and the revents masking / select-bit mapping. The
//! stateful machinery (fd classification, readiness probes, the wait loop, the
//! four syscall handlers) lives in `kernel_core::syscall` where it can hold the
//! Process lock and reach the per-kind probes.
//!
//! # Design invariants (see docs/next-phase-plan.md M0-6 poll/select section)
//! - **I7 pointer-free:** this module NEVER touches a raw user pointer. It
//!   operates on owned values, `&[u64]`, and `&mut [u64]` only. Every raw
//!   user-memory copy / `read_unaligned` site lives in `syscall.rs`, which IS in
//!   the `lint-repr-c-copy` FILES scan (this file is not). Keeping the codec here
//!   value-only is what makes that lint hole harmless.
//! - The functions here are the single normative source for the revents truth
//!   table's *masking* and the timeout math; the per-kind readiness *values* are
//!   produced by the probes in `syscall.rs` and fed through `mask_revents`.

// ────────────────────────────────────────────────────────────────────────────
// POLL* event bits (Linux x86-64 asm-generic values).
// ────────────────────────────────────────────────────────────────────────────
pub const POLLIN: i16 = 0x001;
pub const POLLPRI: i16 = 0x002;
pub const POLLOUT: i16 = 0x004;
pub const POLLERR: i16 = 0x008;
pub const POLLHUP: i16 = 0x010;
pub const POLLNVAL: i16 = 0x020;
pub const POLLRDNORM: i16 = 0x040;
pub const POLLWRNORM: i16 = 0x100;
pub const POLLRDHUP: i16 = 0x2000;

/// Bits that are ALWAYS reported in `revents` regardless of the requested
/// `events` mask (POSIX: POLLERR/POLLHUP/POLLNVAL are output-only and can never
/// be suppressed by the caller's interest set).
pub const POLL_ALWAYS: i16 = POLLERR | POLLHUP | POLLNVAL;

/// Upper bound on `nfds` for poll/ppoll (aligned with `MAX_FD = 65,536` so
/// processes with raised `RLIMIT_NOFILE` can poll all open descriptors).
pub const POLL_MAX_NFDS: usize = crate::process::MAX_FD as usize;
/// select(2) fd_set logical width. Mirrors Linux FD_SETSIZE; the actual scanned
/// range is `min(nfds, MAX_FD)` because this kernel's fd_table caps at MAX_FD.
pub const FD_SETSIZE: usize = 1024;

// ────────────────────────────────────────────────────────────────────────────
// pollfd wire struct (Linux ABI: { i32 fd; i16 events; i16 revents } = 8 bytes,
// no padding, every byte pattern valid → safe to build from raw user bytes in
// syscall.rs via the TimeSpec-style annotated copy).
// ────────────────────────────────────────────────────────────────────────────
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

/// Non-consuming readiness snapshot produced by a per-kind probe. Booleans, not
/// raw POLL* bits, so a probe cannot accidentally emit a requested-only bit; the
/// caller maps this to bits via `status_to_bits` then masks with `mask_revents`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PollStatus {
    pub readable: bool,
    pub writable: bool,
    pub hup: bool,
    pub err: bool,
    pub rdhup: bool,
}

/// Non-consuming readiness probe for an fd kind that lives in another crate
/// (pipe today; the trait is defined here in kernel_core so ipc/vfs can
/// implement it without a dependency cycle — the same pattern as `FileOps`).
///
/// An implementor MUST NOT block, allocate, mutate observable state, or fire any
/// wakeups, and MUST hold at most one leaf lock for the duration of the call.
pub trait PollProbeOps: Send + Sync {
    /// Readiness of the READ end (POLLIN / POLLHUP relevant).
    fn poll_status_read(&self) -> PollStatus;
    /// Readiness of the WRITE end (POLLOUT / POLLERR relevant).
    fn poll_status_write(&self) -> PollStatus;
}

/// Allocation-free, allocator-erased owner for a dynamic poll probe.
///
/// A normal `Arc<dyn PollProbeOps>` fixes the allocator parameter to `Global`,
/// which prevents a pipe from retaining its exact-lifetime charged Arc
/// allocator. A probe owns one raw reference with type-specific callbacks.
/// Pipes retain a strong count. Probes for objects such as io_uring and
/// vsock retain a weak count so a watch cannot delay final close.
pub struct OwnedPollProbe {
    ptr: *const (),
    read: unsafe fn(*const ()) -> PollStatus,
    write: unsafe fn(*const ()) -> PollStatus,
    clone_owner: unsafe fn(*const ()) -> *const (),
    drop_owner: unsafe fn(*const ()),
    readiness_epoch: Option<unsafe fn(*const ()) -> u64>,
    readiness_snapshot: Option<unsafe fn(*const ()) -> (PollStatus, u64)>,
    readiness_snapshot_with_notif: Option<unsafe fn(*const ()) -> (PollStatus, u64, u64)>,
    latest_notif_id: Option<unsafe fn(*const ()) -> u64>,
    terminal_retire_gen: Option<unsafe fn(*const ()) -> Option<u64>>,
    terminal_retire_snapshot: Option<unsafe fn(*const ()) -> Option<(u64, u64)>>,
    arm_retire_poll_overflow_pass: Option<unsafe fn(*const (), u64) -> bool>,
    retire_poll_overflow_matches_pass: Option<unsafe fn(*const (), u64) -> Option<u64>>,
    clear_retire_poll_overflow_pass: Option<unsafe fn(*const (), u64)>,
    retire_uring_overflow_cutoff: Option<unsafe fn(*const ()) -> u64>,
    clear_retire_uring_overflow: Option<unsafe fn(*const (), u64)>,
    lockfree: bool,
}

// Safety: the constructor requires a thread-safe allocation with atomic
// refcounting and matching clone/drop callbacks.
unsafe impl Send for OwnedPollProbe {}
unsafe impl Sync for OwnedPollProbe {}

impl OwnedPollProbe {
    /// Build a type-erased owner from one raw strong or weak reference.
    ///
    /// # Safety
    ///
    /// The allocation must be thread-safe (`Send + Sync`) and remain allocated
    /// until `drop_owner(ptr)` consumes the reference. Each `clone_owner` must
    /// acquire one matching count. All callbacks must use the same reference
    /// kind and allocator. Weak probes must upgrade before accessing the value
    /// and handle a failed upgrade without dereferencing the pointer.
    pub unsafe fn from_raw_owned(
        ptr: *const (),
        read: unsafe fn(*const ()) -> PollStatus,
        write: unsafe fn(*const ()) -> PollStatus,
        clone_owner: unsafe fn(*const ()) -> *const (),
        drop_owner: unsafe fn(*const ()),
    ) -> Self {
        debug_assert!(!ptr.is_null());
        Self {
            ptr,
            read,
            write,
            clone_owner,
            drop_owner,
            readiness_epoch: None,
            readiness_snapshot: None,
            readiness_snapshot_with_notif: None,
            latest_notif_id: None,
            terminal_retire_gen: None,
            terminal_retire_snapshot: None,
            arm_retire_poll_overflow_pass: None,
            retire_poll_overflow_matches_pass: None,
            clear_retire_poll_overflow_pass: None,
            retire_uring_overflow_cutoff: None,
            clear_retire_uring_overflow: None,
            lockfree: false,
        }
    }

    /// Variant of [`Self::from_raw_owned`] for probes whose `read` and `write`
    /// callbacks perform only lock-free atomic loads (zero spinlocks, zero
    /// allocations, zero wakeups). Allows `epoll` single-watch level-triggered
    /// fast paths to probe readiness in place without cloning/dropping the
    /// underlying `Arc`.
    ///
    /// # Safety
    ///
    /// Same safety invariants as [`Self::from_raw_owned`], PLUS `read` and
    /// `write` MUST NEVER acquire any lock or block.
    pub unsafe fn from_raw_owned_lockfree(
        ptr: *const (),
        read: unsafe fn(*const ()) -> PollStatus,
        write: unsafe fn(*const ()) -> PollStatus,
        clone_owner: unsafe fn(*const ()) -> *const (),
        drop_owner: unsafe fn(*const ()),
    ) -> Self {
        debug_assert!(!ptr.is_null());
        Self {
            ptr,
            read,
            write,
            clone_owner,
            drop_owner,
            readiness_epoch: None,
            readiness_snapshot: None,
            readiness_snapshot_with_notif: None,
            latest_notif_id: None,
            terminal_retire_gen: None,
            terminal_retire_snapshot: None,
            arm_retire_poll_overflow_pass: None,
            retire_poll_overflow_matches_pass: None,
            clear_retire_poll_overflow_pass: None,
            retire_uring_overflow_cutoff: None,
            clear_retire_uring_overflow: None,
            lockfree: true,
        }
    }

    /// Attach an exact, collision-free per-instance readiness generation callback
    /// used by `EPOLLET` edge detection instead of the shared 256-slot hashed
    /// `WAIT_KEY_EPOCHS` array.
    ///
    /// # Safety
    ///
    /// `readiness_epoch` must operate solely on the same live allocation as `ptr`
    /// and perform only lock-free atomic loads.
    #[inline]
    pub unsafe fn with_readiness_epoch(
        mut self,
        readiness_epoch: unsafe fn(*const ()) -> u64,
    ) -> Self {
        self.readiness_epoch = Some(readiness_epoch);
        self
    }

    /// Attach a coherent single-load `(PollStatus, exact_monotonic_epoch)`
    /// snapshot callback so `EPOLLET` edge detection and readiness bits always
    /// come from one atomic state observation (eliminating publication skew
    /// between ring head / terminal HUP and generation counters).
    ///
    /// # Safety
    ///
    /// `readiness_snapshot` must operate solely on the same live allocation as
    /// `ptr` and perform only lock-free atomic loads.
    #[inline]
    pub unsafe fn with_readiness_snapshot(
        mut self,
        readiness_snapshot: unsafe fn(*const ()) -> (PollStatus, u64),
    ) -> Self {
        self.readiness_snapshot = Some(readiness_snapshot);
        self
    }

    /// Attach a seqlock-coherent `(PollStatus, exact_monotonic_epoch, notif_id)`
    /// snapshot callback so eager nested `EPOLLET` parent scans ALWAYS pair
    /// readiness status, generation, and notification token from ONE publication.
    ///
    /// # Safety
    ///
    /// `readiness_snapshot_with_notif` must operate solely on the same live
    /// allocation as `ptr` and perform only lock-free atomic loads.
    #[inline]
    pub unsafe fn with_readiness_snapshot_with_notif(
        mut self,
        readiness_snapshot_with_notif: unsafe fn(*const ()) -> (PollStatus, u64, u64),
    ) -> Self {
        self.readiness_snapshot_with_notif = Some(readiness_snapshot_with_notif);
        self
    }

    /// Attach a lock-free monotonic notification-token callback returning the
    /// latest published deferred notification token (`0` if none), used by
    /// terminal retirement overflow recovery so each retired event recovers
    /// using its own immutable notification token.
    ///
    /// # Safety
    ///
    /// `latest_notif_id` must operate solely on the same live allocation as `ptr`
    /// and perform only lock-free atomic loads.
    #[inline]
    pub unsafe fn with_latest_notif_id(
        mut self,
        latest_notif_id: unsafe fn(*const ()) -> u64,
    ) -> Self {
        self.latest_notif_id = Some(latest_notif_id);
        self
    }

    /// Attach callbacks for pass-versioned retirement poll overflow recovery
    /// (`terminal_retire_gen`, `arm_retire_poll_overflow_pass`,
    /// `retire_poll_overflow_matches_pass`, `clear_retire_poll_overflow_pass`)
    /// and `io_uring` retirement overflow hooks so concurrent overflows
    /// published between recovery phases are never cleared before delivery and
    /// watches admitted after retirement never replay stale overflow markers.
    ///
    /// # Safety
    ///
    /// Callbacks must operate solely on the same live allocation as `ptr` and
    /// perform only lock-free atomic operations.
    #[inline]
    pub unsafe fn with_retire_overflow_hooks(
        mut self,
        terminal_retire_gen: unsafe fn(*const ()) -> Option<u64>,
        terminal_retire_snapshot: unsafe fn(*const ()) -> Option<(u64, u64)>,
        arm_retire_poll_overflow_pass: unsafe fn(*const (), u64) -> bool,
        retire_poll_overflow_matches_pass: unsafe fn(*const (), u64) -> Option<u64>,
        clear_retire_poll_overflow_pass: unsafe fn(*const (), u64),
        retire_uring_overflow_cutoff: unsafe fn(*const ()) -> u64,
        clear_retire_uring_overflow: unsafe fn(*const (), u64),
    ) -> Self {
        self.terminal_retire_gen = Some(terminal_retire_gen);
        self.terminal_retire_snapshot = Some(terminal_retire_snapshot);
        self.arm_retire_poll_overflow_pass = Some(arm_retire_poll_overflow_pass);
        self.retire_poll_overflow_matches_pass = Some(retire_poll_overflow_matches_pass);
        self.clear_retire_poll_overflow_pass = Some(clear_retire_poll_overflow_pass);
        self.retire_uring_overflow_cutoff = Some(retire_uring_overflow_cutoff);
        self.clear_retire_uring_overflow = Some(clear_retire_uring_overflow);
        self
    }

    #[inline]
    pub fn readiness_epoch(&self) -> Option<u64> {
        self.readiness_epoch.map(|f| unsafe { f(self.ptr) })
    }

    #[inline]
    pub fn has_exact_monotonic_epoch(&self) -> bool {
        self.readiness_snapshot_with_notif.is_some()
            || self.readiness_snapshot.is_some()
            || self.readiness_epoch.is_some()
    }

    #[inline]
    pub fn poll_status_read_with_epoch(&self) -> Option<(PollStatus, u64)> {
        if let Some(f) = self.readiness_snapshot_with_notif {
            let (st, ep, _) = unsafe { f(self.ptr) };
            return Some((st, ep));
        }
        self.readiness_snapshot.map(|f| unsafe { f(self.ptr) })
    }

    #[inline]
    pub fn poll_status_read_with_epoch_and_notif(&self) -> Option<(PollStatus, u64, u64)> {
        if let Some(f) = self.readiness_snapshot_with_notif {
            return Some(unsafe { f(self.ptr) });
        }
        self.readiness_snapshot.map(|f| {
            let (st, ep) = unsafe { f(self.ptr) };
            (st, ep, 0)
        })
    }

    #[inline]
    pub fn latest_notif_id(&self) -> u64 {
        self.latest_notif_id.map_or(0, |f| unsafe { f(self.ptr) })
    }

    #[inline]
    pub fn terminal_retire_gen(&self) -> Option<u64> {
        self.terminal_retire_gen
            .and_then(|f| unsafe { f(self.ptr) })
    }

    /// Seqlock-consistent `(terminal_retire_gen, latest_notif_id)` snapshot
    /// returning `Some((gen, notif_id))` iff the target has reached terminal
    /// retirement, guaranteeing `gen` and `notif_id` come from ONE coherent
    /// publication without inspecting ring buffers.
    #[inline]
    pub fn terminal_retire_snapshot(&self) -> Option<(u64, u64)> {
        self.terminal_retire_snapshot
            .and_then(|f| unsafe { f(self.ptr) })
    }

    #[inline]
    pub fn arm_retire_poll_overflow_pass(&self, pass_id: u64) -> bool {
        self.arm_retire_poll_overflow_pass
            .is_some_and(|f| unsafe { f(self.ptr, pass_id) })
    }

    #[inline]
    pub fn retire_poll_overflow_matches_pass(&self, pass_id: u64) -> Option<u64> {
        self.retire_poll_overflow_matches_pass
            .and_then(|f| unsafe { f(self.ptr, pass_id) })
    }

    #[inline]
    pub fn clear_retire_poll_overflow_pass(&self, pass_id: u64) {
        if let Some(f) = self.clear_retire_poll_overflow_pass {
            unsafe { f(self.ptr, pass_id) };
        }
    }

    #[inline]
    pub fn retire_uring_overflow_cutoff(&self) -> u64 {
        self.retire_uring_overflow_cutoff
            .map_or(0, |f| unsafe { f(self.ptr) })
    }

    #[inline]
    pub fn clear_retire_uring_overflow(&self, expected_cutoff: u64) {
        if let Some(f) = self.clear_retire_uring_overflow {
            unsafe { f(self.ptr, expected_cutoff) };
        }
    }

    #[inline]
    pub fn is_lockfree(&self) -> bool {
        self.lockfree
    }

    #[inline]
    pub fn poll_status_read(&self) -> PollStatus {
        unsafe { (self.read)(self.ptr) }
    }

    #[inline]
    pub fn poll_status_write(&self) -> PollStatus {
        unsafe { (self.write)(self.ptr) }
    }
}

impl Clone for OwnedPollProbe {
    #[inline]
    fn clone(&self) -> Self {
        let cloned = unsafe { (self.clone_owner)(self.ptr) };
        Self {
            ptr: cloned,
            read: self.read,
            write: self.write,
            clone_owner: self.clone_owner,
            drop_owner: self.drop_owner,
            readiness_epoch: self.readiness_epoch,
            readiness_snapshot: self.readiness_snapshot,
            readiness_snapshot_with_notif: self.readiness_snapshot_with_notif,
            latest_notif_id: self.latest_notif_id,
            terminal_retire_gen: self.terminal_retire_gen,
            terminal_retire_snapshot: self.terminal_retire_snapshot,
            arm_retire_poll_overflow_pass: self.arm_retire_poll_overflow_pass,
            retire_poll_overflow_matches_pass: self.retire_poll_overflow_matches_pass,
            clear_retire_poll_overflow_pass: self.clear_retire_poll_overflow_pass,
            retire_uring_overflow_cutoff: self.retire_uring_overflow_cutoff,
            clear_retire_uring_overflow: self.clear_retire_uring_overflow,
            lockfree: self.lockfree,
        }
    }
}

impl Drop for OwnedPollProbe {
    fn drop(&mut self) {
        unsafe { (self.drop_owner)(self.ptr) };
    }
}

/// Allocation-free, allocator-erased strong owner for single-lock direct
/// `read`/`write` dispatch on out-of-crate descriptors (e.g., `ipc::PipeHandle`,
/// `vfs::FileHandle`).
///
/// Mirrors [`OwnedPollProbe`]: constructed under ONE `Process` lock inside
/// `classify_rw_fd_unified`, then invoked and dropped strictly OUTSIDE the
/// `Process` lock in `sys_read`/`sys_write`, eliminating a redundant second
/// `Process.lock()` + `PROCESS_TABLE.read()` acquisition on every pipe or VFS I/O.
const INLINE_DIRECT_RW_WORDS: usize = 10; // 80 bytes, align 8

struct DirectRwInlineVtable {
    read_commit: unsafe fn(
        *const u8,
        &mut [u8],
        &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    read_partial_commit: unsafe fn(
        *const u8,
        &mut [u8],
        &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    read_uninit_commit: unsafe fn(
        *const u8,
        &mut [core::mem::MaybeUninit<u8>],
        &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    read_chunked_commit: unsafe fn(
        *const u8,
        &mut [u8],
        usize,
        &mut dyn FnMut(usize, &[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    write: unsafe fn(*const u8, &[u8], u32) -> Result<usize, crate::syscall::SyscallError>,
    write_with_rlimit: unsafe fn(
        *const u8,
        &[u8],
        u32,
        u64,
        Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    pread: unsafe fn(*const u8, u64, &mut [u8]) -> Result<usize, crate::syscall::SyscallError>,
    pwrite: unsafe fn(*const u8, u64, &[u8], u32) -> Result<usize, crate::syscall::SyscallError>,
    pwrite_with_rlimit: unsafe fn(
        *const u8,
        u64,
        &[u8],
        u32,
        u64,
        Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError>,
    sync_barrier: unsafe fn(*const u8, u32) -> Result<(), crate::syscall::SyscallError>,
    direct_io_align: unsafe fn(*const u8) -> Option<usize>,
    is_append_mode: unsafe fn(*const u8) -> bool,
    current_write_offset: unsafe fn(*const u8, u32) -> Option<u64>,
    preflight_write:
        unsafe fn(*const u8, Option<u64>, usize, u32) -> Result<(), crate::syscall::SyscallError>,
    drop_in_place: unsafe fn(*mut u8),
}

trait HasDirectRwInlineVtable: DirectRwInline + Sized {
    const VTABLE: DirectRwInlineVtable;
}

impl<T: DirectRwInline> HasDirectRwInlineVtable for T {
    const VTABLE: DirectRwInlineVtable = {
        unsafe fn read_trampoline<T: DirectRwInline>(
            raw: *const u8,
            buf: &mut [u8],
            copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.read_with_commit(buf, copyout)
        }
        unsafe fn read_partial_trampoline<T: DirectRwInline>(
            raw: *const u8,
            buf: &mut [u8],
            copyout: &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.read_with_partial_commit(buf, copyout)
        }
        unsafe fn read_uninit_trampoline<T: DirectRwInline>(
            raw: *const u8,
            buf: &mut [core::mem::MaybeUninit<u8>],
            copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.read_uninit_with_commit(buf, copyout)
        }
        unsafe fn read_chunked_trampoline<T: DirectRwInline>(
            raw: *const u8,
            scratch: &mut [u8],
            total_count: usize,
            copyout: &mut dyn FnMut(usize, &[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.read_chunked_with_commit(scratch, total_count, copyout)
        }
        unsafe fn write_trampoline<T: DirectRwInline>(
            raw: *const u8,
            buf: &[u8],
            rwf_flags: u32,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.write_flags(buf, rwf_flags)
        }
        unsafe fn write_with_rlimit_trampoline<T: DirectRwInline>(
            raw: *const u8,
            buf: &[u8],
            rwf_flags: u32,
            rlimit_fsize: u64,
            sigxfsz_pid: Option<crate::process::ProcessId>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.write_flags_with_rlimit(buf, rwf_flags, rlimit_fsize, sigxfsz_pid)
        }
        unsafe fn pread_trampoline<T: DirectRwInline>(
            raw: *const u8,
            offset: u64,
            buf: &mut [u8],
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.pread(offset, buf)
        }
        unsafe fn pwrite_trampoline<T: DirectRwInline>(
            raw: *const u8,
            offset: u64,
            data: &[u8],
            rwf_flags: u32,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.pwrite_flags(offset, data, rwf_flags)
        }
        unsafe fn pwrite_with_rlimit_trampoline<T: DirectRwInline>(
            raw: *const u8,
            offset: u64,
            data: &[u8],
            rwf_flags: u32,
            rlimit_fsize: u64,
            sigxfsz_pid: Option<crate::process::ProcessId>,
        ) -> Result<usize, crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.pwrite_flags_with_rlimit(offset, data, rwf_flags, rlimit_fsize, sigxfsz_pid)
        }
        unsafe fn sync_barrier_trampoline<T: DirectRwInline>(
            raw: *const u8,
            rwf_flags: u32,
        ) -> Result<(), crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.sync_barrier(rwf_flags)
        }
        unsafe fn direct_io_align_trampoline<T: DirectRwInline>(raw: *const u8) -> Option<usize> {
            let this = &*(raw as *const T);
            this.direct_io_align()
        }
        unsafe fn is_append_mode_trampoline<T: DirectRwInline>(raw: *const u8) -> bool {
            let this = &*(raw as *const T);
            this.is_append_mode()
        }
        unsafe fn current_write_offset_trampoline<T: DirectRwInline>(
            raw: *const u8,
            rwf_flags: u32,
        ) -> Option<u64> {
            let this = &*(raw as *const T);
            this.current_write_offset(rwf_flags)
        }
        unsafe fn preflight_write_trampoline<T: DirectRwInline>(
            raw: *const u8,
            offset: Option<u64>,
            len: usize,
            rwf_flags: u32,
        ) -> Result<(), crate::syscall::SyscallError> {
            let this = &*(raw as *const T);
            this.preflight_write(offset, len, rwf_flags)
        }
        unsafe fn drop_trampoline<T>(raw: *mut u8) {
            core::ptr::drop_in_place(raw as *mut T);
        }
        DirectRwInlineVtable {
            read_commit: read_trampoline::<T>,
            read_partial_commit: read_partial_trampoline::<T>,
            read_uninit_commit: read_uninit_trampoline::<T>,
            read_chunked_commit: read_chunked_trampoline::<T>,
            write: write_trampoline::<T>,
            write_with_rlimit: write_with_rlimit_trampoline::<T>,
            pread: pread_trampoline::<T>,
            pwrite: pwrite_trampoline::<T>,
            pwrite_with_rlimit: pwrite_with_rlimit_trampoline::<T>,
            sync_barrier: sync_barrier_trampoline::<T>,
            direct_io_align: direct_io_align_trampoline::<T>,
            is_append_mode: is_append_mode_trampoline::<T>,
            current_write_offset: current_write_offset_trampoline::<T>,
            preflight_write: preflight_write_trampoline::<T>,
            drop_in_place: drop_trampoline::<T>,
        }
    };
}

enum OwnedDirectRwInner {
    Raw {
        ptr: *const (),
        is_write_end: bool,
        read_commit: unsafe fn(
            *const (),
            bool,
            &mut [u8],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError>,
        read_partial_commit: Option<
            unsafe fn(
                *const (),
                bool,
                &mut [u8],
                &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
            ) -> Result<usize, crate::syscall::SyscallError>,
        >,
        write: unsafe fn(*const (), bool, &[u8]) -> Result<usize, crate::syscall::SyscallError>,
        try_read_nonblock_commit: unsafe fn(
            *const (),
            bool,
            &mut [core::mem::MaybeUninit<u8>],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        try_write_nonblock: unsafe fn(
            *const (),
            bool,
            &[u8],
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        drop_owner: unsafe fn(*const (), bool),
    },
    Inline {
        buf: [core::mem::MaybeUninit<u64>; INLINE_DIRECT_RW_WORDS],
        vtable: &'static DirectRwInlineVtable,
        is_console: bool,
        is_regular_file: bool,
        enforces_rlimit_fsize: bool,
    },
}

pub struct OwnedDirectRw {
    inner: OwnedDirectRwInner,
}

// Safety: both variants store thread-safe (`Send + Sync`) owned kernel handles
// with explicit type-erased drop functions.
unsafe impl Send for OwnedDirectRw {}
unsafe impl Sync for OwnedDirectRw {}

impl OwnedDirectRw {
    /// Build a type-erased direct I/O handle from one raw strong reference.
    ///
    /// # Safety
    ///
    /// `ptr` must remain valid until `drop_owner(ptr, is_write_end)` consumes
    /// that strong reference. `read_commit` and `write` must only operate on
    /// the live object, and `drop_owner` must be callable once per handle.
    pub unsafe fn from_raw_owned(
        ptr: *const (),
        is_write_end: bool,
        read_commit: unsafe fn(
            *const (),
            bool,
            &mut [u8],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError>,
        write: unsafe fn(*const (), bool, &[u8]) -> Result<usize, crate::syscall::SyscallError>,
        try_read_nonblock_commit: unsafe fn(
            *const (),
            bool,
            &mut [core::mem::MaybeUninit<u8>],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        try_write_nonblock: unsafe fn(
            *const (),
            bool,
            &[u8],
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        drop_owner: unsafe fn(*const (), bool),
    ) -> Self {
        unsafe {
            Self::from_raw_owned_with_partial_commit(
                ptr,
                is_write_end,
                read_commit,
                None,
                write,
                try_read_nonblock_commit,
                try_write_nonblock,
                drop_owner,
            )
        }
    }

    /// Build a type-erased direct I/O handle from one raw strong reference with
    /// an optional genuine partial-commit read trampoline (e.g. pipes).
    ///
    /// # Safety
    /// Same safety invariants as [`Self::from_raw_owned`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw_owned_with_partial_commit(
        ptr: *const (),
        is_write_end: bool,
        read_commit: unsafe fn(
            *const (),
            bool,
            &mut [u8],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        ) -> Result<usize, crate::syscall::SyscallError>,
        read_partial_commit: Option<
            unsafe fn(
                *const (),
                bool,
                &mut [u8],
                &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
            ) -> Result<usize, crate::syscall::SyscallError>,
        >,
        write: unsafe fn(*const (), bool, &[u8]) -> Result<usize, crate::syscall::SyscallError>,
        try_read_nonblock_commit: unsafe fn(
            *const (),
            bool,
            &mut [core::mem::MaybeUninit<u8>],
            &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        try_write_nonblock: unsafe fn(
            *const (),
            bool,
            &[u8],
        )
            -> Option<Result<usize, crate::syscall::SyscallError>>,
        drop_owner: unsafe fn(*const (), bool),
    ) -> Self {
        debug_assert!(!ptr.is_null());
        Self {
            inner: OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                read_commit,
                read_partial_commit,
                write,
                try_read_nonblock_commit,
                try_write_nonblock,
                drop_owner,
            },
        }
    }

    /// Build a zero-heap-allocation stack-inline direct I/O handle with static
    /// monomorphized callbacks (`size_of::<T>() <= 80`, `align_of::<T>() <= 8`).
    #[inline]
    pub fn from_inline_ops<T: DirectRwInline + Send + Sync + 'static>(value: T) -> Self {
        const {
            assert!(
                core::mem::size_of::<T>() <= INLINE_DIRECT_RW_WORDS * core::mem::size_of::<u64>()
            );
            assert!(core::mem::align_of::<T>() <= core::mem::align_of::<u64>());
        }
        let is_console = value.is_console_device();
        let is_regular_file = value.is_regular_file();
        let enforces_rlimit_fsize = value.enforces_rlimit_fsize();
        let mut buf = [core::mem::MaybeUninit::<u64>::uninit(); INLINE_DIRECT_RW_WORDS];
        unsafe {
            buf.as_mut_ptr().cast::<T>().write(value);
        }
        Self {
            inner: OwnedDirectRwInner::Inline {
                buf,
                vtable: &<T as HasDirectRwInlineVtable>::VTABLE,
                is_console,
                is_regular_file,
                enforces_rlimit_fsize,
            },
        }
    }

    /// Return `true` when this direct handle wraps an inline buffered VFS file
    /// descriptor rather than a pipe or pseudo-descriptor (`OwnedDirectRwInner::Raw`).
    #[inline]
    pub fn is_buffered_file(&self) -> bool {
        matches!(self.inner, OwnedDirectRwInner::Inline { .. })
    }

    /// Return `true` when this direct handle targets a seekable regular file
    /// (excluding pipes, sockets, terminals, char/block devices, FIFOs, and directories).
    #[inline]
    pub fn is_regular_file(&self) -> bool {
        matches!(
            self.inner,
            OwnedDirectRwInner::Inline {
                is_regular_file: true,
                ..
            }
        )
    }

    /// Return `true` when writes to this direct handle are governed by
    /// `RLIMIT_FSIZE` (false for pipes, devices, and kernel pseudo-filesystems
    /// such as procfs, sysfs, cgroupfs, and tracefs).
    #[inline]
    pub fn enforces_rlimit_fsize(&self) -> bool {
        matches!(
            self.inner,
            OwnedDirectRwInner::Inline {
                enforces_rlimit_fsize: true,
                ..
            }
        )
    }

    /// Return `true` when this direct handle targets a VFS console character
    /// device (`/dev/console`, console-backed `/dev/tty`, or ramfs `(5,0)/(5,1)`).
    #[inline]
    pub fn is_console_device(&self) -> bool {
        matches!(
            self.inner,
            OwnedDirectRwInner::Inline {
                is_console: true,
                ..
            }
        )
    }

    #[inline]
    pub fn direct_io_align(&self) -> Option<usize> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => None,
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.direct_io_align)(storage.as_ptr().cast::<u8>()) },
        }
    }

    #[inline]
    pub fn is_append_mode(&self) -> bool {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => false,
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.is_append_mode)(storage.as_ptr().cast::<u8>()) },
        }
    }

    /// Return the effective starting file offset for a write on this regular-file
    /// handle (accounting for `O_APPEND` / `RWF_APPEND` / `RWF_NOAPPEND`), or
    /// `None` for non-regular / stateless handles.
    #[inline]
    pub fn current_write_offset(&self, rwf_flags: u32) -> Option<u64> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => None,
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.current_write_offset)(storage.as_ptr().cast::<u8>(), rwf_flags) },
        }
    }

    #[inline]
    pub fn read_with_partial_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                read_commit,
                read_partial_commit,
                ..
            } => {
                if let Some(partial_fn) = read_partial_commit {
                    return unsafe { partial_fn(*ptr, *is_write_end, buf, copyout) };
                }
                let mut copied = 0usize;
                let n = unsafe {
                    read_commit(*ptr, *is_write_end, buf, &mut |chunk| {
                        let c = copyout(chunk)?;
                        if c < chunk.len() {
                            // Backend is all-or-nothing: abort so unread bytes are
                            // never consumed/discarded on a partial scatter fault.
                            return Err(crate::syscall::SyscallError::EFAULT);
                        }
                        copied = c;
                        Ok(())
                    })
                }?;
                Ok(copied.min(n))
            }
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.read_partial_commit)(storage.as_ptr().cast::<u8>(), buf, copyout)
            },
        }
    }

    #[inline]
    pub fn read_with_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                read_commit,
                ..
            } => unsafe { read_commit(*ptr, *is_write_end, buf, copyout) },
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.read_commit)(storage.as_ptr().cast::<u8>(), buf, copyout) },
        }
    }

    #[inline]
    pub fn read_uninit_with_commit(
        &self,
        buf: &mut [core::mem::MaybeUninit<u8>],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                read_commit,
                ..
            } => unsafe {
                // SAFETY: zero-initialize before exposing `&mut [u8]` to pipe/raw readers.
                core::ptr::write_bytes(buf.as_mut_ptr().cast::<u8>(), 0, buf.len());
                let slice =
                    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len());
                read_commit(*ptr, *is_write_end, slice, copyout)
            },
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.read_uninit_commit)(storage.as_ptr().cast::<u8>(), buf, copyout)
            },
        }
    }

    #[inline]
    pub fn read_chunked_with_commit(
        &self,
        scratch: &mut [u8],
        total_count: usize,
        copyout: &mut dyn FnMut(usize, &[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => {
                let n = scratch.len().min(total_count);
                self.read_with_commit(&mut scratch[..n], &mut |bytes| copyout(0, bytes))
            }
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.read_chunked_commit)(
                    storage.as_ptr().cast::<u8>(),
                    scratch,
                    total_count,
                    copyout,
                )
            },
        }
    }

    #[inline]
    pub fn write(&self, buf: &[u8]) -> Result<usize, crate::syscall::SyscallError> {
        let written = self.write_flags(buf, 0)?;
        if written > 0 {
            self.sync_barrier(0)?;
        }
        Ok(written)
    }

    #[inline]
    pub fn write_flags(
        &self,
        buf: &[u8],
        rwf_flags: u32,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                write,
                ..
            } => unsafe { write(*ptr, *is_write_end, buf) },
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.write)(storage.as_ptr().cast::<u8>(), buf, rwf_flags) },
        }
    }

    #[inline]
    pub fn write_flags_with_rlimit(
        &self,
        buf: &[u8],
        rwf_flags: u32,
        rlimit_fsize: u64,
        sigxfsz_pid: Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                write,
                ..
            } => unsafe { write(*ptr, *is_write_end, buf) },
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.write_with_rlimit)(
                    storage.as_ptr().cast::<u8>(),
                    buf,
                    rwf_flags,
                    rlimit_fsize,
                    sigxfsz_pid,
                )
            },
        }
    }

    #[inline]
    pub fn try_read_nonblock_commit(
        &self,
        buf: &mut [core::mem::MaybeUninit<u8>],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Option<Result<usize, crate::syscall::SyscallError>> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                try_read_nonblock_commit,
                ..
            } => unsafe { try_read_nonblock_commit(*ptr, *is_write_end, buf, copyout) },
            OwnedDirectRwInner::Inline { .. } => None,
        }
    }

    #[inline]
    pub fn try_write_nonblock(
        &self,
        buf: &[u8],
    ) -> Option<Result<usize, crate::syscall::SyscallError>> {
        match &self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                try_write_nonblock,
                ..
            } => unsafe { try_write_nonblock(*ptr, *is_write_end, buf) },
            OwnedDirectRwInner::Inline { .. } => None,
        }
    }

    #[inline]
    pub fn pread(
        &self,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => Err(crate::syscall::SyscallError::ESPIPE),
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.pread)(storage.as_ptr().cast::<u8>(), offset, buf) },
        }
    }

    #[inline]
    pub fn pwrite(&self, offset: u64, data: &[u8]) -> Result<usize, crate::syscall::SyscallError> {
        let written = self.pwrite_flags(offset, data, 0)?;
        if written > 0 {
            self.sync_barrier(0)?;
        }
        Ok(written)
    }

    #[inline]
    pub fn pwrite_flags(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => Err(crate::syscall::SyscallError::ESPIPE),
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.pwrite)(storage.as_ptr().cast::<u8>(), offset, data, rwf_flags) },
        }
    }

    #[inline]
    pub fn pwrite_flags_with_rlimit(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
        rlimit_fsize: u64,
        sigxfsz_pid: Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => Err(crate::syscall::SyscallError::ESPIPE),
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.pwrite_with_rlimit)(
                    storage.as_ptr().cast::<u8>(),
                    offset,
                    data,
                    rwf_flags,
                    rlimit_fsize,
                    sigxfsz_pid,
                )
            },
        }
    }

    /// Execute any post-write `RWF_DSYNC` / `RWF_SYNC` durability barrier on
    /// this pinned open file description. Kept separate from chunked
    /// `write_flags` / `pwrite_flags` so multi-iovec writes issue the barrier
    /// once after collecting accepted bytes and propagate barrier errors
    /// independently of short-write handling.
    #[inline]
    pub fn sync_barrier(&self, rwf_flags: u32) -> Result<(), crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => Ok(()),
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe { (vtable.sync_barrier)(storage.as_ptr().cast::<u8>(), rwf_flags) },
        }
    }

    /// Validate write mode, read-only mount, write-blocked inode, seekability,
    /// and `O_DIRECT` offset/EOF alignment BEFORE enforcing `RLIMIT_FSIZE`.
    #[inline]
    pub fn preflight_write(
        &self,
        offset: Option<u64>,
        len: usize,
        rwf_flags: u32,
    ) -> Result<(), crate::syscall::SyscallError> {
        match &self.inner {
            OwnedDirectRwInner::Raw { .. } => Ok(()),
            OwnedDirectRwInner::Inline {
                buf: storage,
                vtable,
                ..
            } => unsafe {
                (vtable.preflight_write)(storage.as_ptr().cast::<u8>(), offset, len, rwf_flags)
            },
        }
    }
}

/// Trait implemented by small inline direct-I/O handles carried by [`OwnedDirectRw`].
pub trait DirectRwInline {
    fn read_with_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError>;

    /// Like [`Self::read_with_commit`], but allows `copyout` to report a partial
    /// prefix (`Ok(copied)` where `copied <= chunk.len()`) so multi-iovec
    /// shared-offset `READV` commits only the successfully scattered prefix and
    /// advances the OFD offset by `copied` when a later iovec faults.
    fn read_with_partial_commit(
        &self,
        buf: &mut [u8],
        copyout: &mut dyn FnMut(&[u8]) -> Result<usize, crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        let mut committed = 0usize;
        let n = self.read_with_commit(buf, &mut |chunk| {
            let c = copyout(chunk)?;
            if c < chunk.len() {
                // Default all-or-nothing backend: abort transaction rather than
                // consuming unread bytes on a partial scatter copyout fault.
                return Err(crate::syscall::SyscallError::EFAULT);
            }
            committed = c;
            Ok(())
        })?;
        Ok(committed.min(n))
    }

    fn read_uninit_with_commit(
        &self,
        buf: &mut [core::mem::MaybeUninit<u8>],
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        unsafe {
            core::ptr::write_bytes(buf.as_mut_ptr().cast::<u8>(), 0, buf.len());
            let slice = core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len());
            self.read_with_commit(slice, copyout)
        }
    }

    fn write(&self, buf: &[u8]) -> Result<usize, crate::syscall::SyscallError>;

    fn write_flags(
        &self,
        buf: &[u8],
        rwf_flags: u32,
    ) -> Result<usize, crate::syscall::SyscallError> {
        if rwf_flags == 0 {
            self.write(buf)
        } else {
            Err(crate::syscall::SyscallError::EOPNOTSUPP)
        }
    }

    fn pread(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, crate::syscall::SyscallError> {
        Err(crate::syscall::SyscallError::ESPIPE)
    }

    fn pwrite(&self, _offset: u64, _data: &[u8]) -> Result<usize, crate::syscall::SyscallError> {
        Err(crate::syscall::SyscallError::ESPIPE)
    }

    fn direct_io_align(&self) -> Option<usize> {
        None
    }

    fn is_append_mode(&self) -> bool {
        false
    }

    fn is_console_device(&self) -> bool {
        false
    }

    /// True iff this inline handle backs a seekable regular file (eligible for
    /// multi-chunk regular-file reads). Fail-closed (`false`) by default so
    /// streams/devices cannot be misclassified as regular files.
    fn is_regular_file(&self) -> bool {
        false
    }

    /// True iff writes to this inline handle enforce `RLIMIT_FSIZE` (false for
    /// streams, devices, and kernel pseudo-filesystems like procfs/sysfs/cgroupfs).
    fn enforces_rlimit_fsize(&self) -> bool {
        self.is_regular_file()
    }

    /// Read up to `total_count` bytes in `scratch.len()` chunks from the current
    /// file offset, keeping the shared OFD position serialized when backed by a
    /// regular VFS file.
    fn read_chunked_with_commit(
        &self,
        scratch: &mut [u8],
        total_count: usize,
        copyout: &mut dyn FnMut(usize, &[u8]) -> Result<(), crate::syscall::SyscallError>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        let mut total_read = 0usize;
        while total_read < total_count {
            let chunk = (total_count - total_read).min(scratch.len());
            match self.read_with_commit(&mut scratch[..chunk], &mut |bytes| {
                copyout(total_read, bytes)
            }) {
                Ok(0) => break,
                Ok(n) => {
                    let n = n.min(chunk);
                    total_read += n;
                    if n < chunk {
                        break;
                    }
                    if total_read < total_count {
                        crate::scheduler_hook::cond_resched();
                        if crate::process::current_pid()
                            .and_then(crate::signal::pending_fatal_signal)
                            .is_some()
                        {
                            break;
                        }
                    }
                }
                Err(e) => {
                    if total_read > 0 {
                        return Ok(total_read);
                    }
                    return Err(e);
                }
            }
        }
        Ok(total_read)
    }

    /// Effective starting write offset for a regular-file write under `rwf_flags`
    /// (`O_APPEND` / `RWF_APPEND` returns EOF unless overridden by `RWF_NOAPPEND`).
    fn current_write_offset(&self, _rwf_flags: u32) -> Option<u64> {
        None
    }

    fn write_flags_with_rlimit(
        &self,
        buf: &[u8],
        rwf_flags: u32,
        _rlimit_fsize: u64,
        _sigxfsz_pid: Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        self.write_flags(buf, rwf_flags)
    }

    fn pwrite_flags(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
    ) -> Result<usize, crate::syscall::SyscallError> {
        if rwf_flags == 0 {
            self.pwrite(offset, data)
        } else {
            Err(crate::syscall::SyscallError::EOPNOTSUPP)
        }
    }

    fn pwrite_flags_with_rlimit(
        &self,
        offset: u64,
        data: &[u8],
        rwf_flags: u32,
        _rlimit_fsize: u64,
        _sigxfsz_pid: Option<crate::process::ProcessId>,
    ) -> Result<usize, crate::syscall::SyscallError> {
        self.pwrite_flags(offset, data, rwf_flags)
    }

    fn sync_barrier(&self, _rwf_flags: u32) -> Result<(), crate::syscall::SyscallError> {
        Ok(())
    }

    /// Validate descriptor writability, mount read-only status, swap/write
    /// blocks, seekability, and `O_DIRECT` offset/EOF alignment BEFORE
    /// checking `RLIMIT_FSIZE` so higher-precedence errors never deliver
    /// `SIGXFSZ`.
    fn preflight_write(
        &self,
        _offset: Option<u64>,
        _len: usize,
        _rwf_flags: u32,
    ) -> Result<(), crate::syscall::SyscallError> {
        Ok(())
    }
}

impl Drop for OwnedDirectRw {
    fn drop(&mut self) {
        match &mut self.inner {
            OwnedDirectRwInner::Raw {
                ptr,
                is_write_end,
                drop_owner,
                ..
            } => unsafe { drop_owner(*ptr, *is_write_end) },
            OwnedDirectRwInner::Inline { buf, vtable, .. } => unsafe {
                (vtable.drop_in_place)(buf.as_mut_ptr().cast::<u8>())
            },
        }
    }
}

/// Classification of an fd for polling, produced under the Process lock and
/// consumed by the lock-free probe pass. The socket arm carries ONLY Copy ids
/// (never an `Arc<SocketState>`): a Drop-bearing socket handle parked here would
/// let `SocketState::drop` run its per-namespace uncharge under the Process lock
/// and would defeat the re-resolution-per-tick lifetime rule (see the
/// TEARDOWN/LIFETIME lens + lock_ordering.rs strong-owner enumeration).
pub enum PollArm {
    /// Physical console; ownership is checked outside the process lock.
    Console { readable: bool, writable: bool },
    /// Always ready per Linux DEFAULT_POLLMASK (regular files, ns fds, unknown).
    AlwaysReady,
    /// A cross-crate probe (pipe). `write_end` selects which end's status to read.
    Dyn {
        probe: OwnedPollProbe,
        write_end: bool,
        wait_key: Option<crate::wait_key::WaitKey>,
    },
    /// A socket fd; resolved to `Arc<SocketState>` fresh in the probe pass.
    Socket { cap_id: cap::CapId, socket_id: u64 },
    /// An AF_UNIX socket fd; resolved to `Arc<UnixSocketState>` fresh in
    /// the probe pass (Copy-only, never holds Drop-bearing state under Process lock).
    UnixSocket { cap_id: cap::CapId, unix_id: u64 },
    /// An AF_NETLINK socket fd; resolved to `Arc<NetlinkSocketState>` in the probe pass.
    NetlinkSocket { cap_id: cap::CapId, netlink_id: u64 },
    /// An AF_PACKET or AF_INET SOCK_RAW socket fd.
    PacketSocket { cap_id: cap::CapId, packet_id: u64 },
    /// A `/dev/net/tun` descriptor (Copy-only attached identifiers).
    TunTap {
        dev_id: u64,
        ns_id: u64,
        ifindex: u32,
    },
    /// An epoll fd; resolved to `Arc<EpollInstance>` fresh in the probe pass.
    Epoll { cap_id: cap::CapId, epoll_id: u64 },
    /// An eventfd; resolved to `Arc<EventFdInstance>` fresh in the probe pass.
    EventFd { cap_id: cap::CapId, eventfd_id: u64 },
    /// A timerfd; resolved to `Arc<TimerFdInstance>` fresh in the probe pass.
    TimerFd { cap_id: cap::CapId, timerfd_id: u64 },
    /// A signalfd; resolved to `Arc<SignalFdInstance>` fresh in the probe pass.
    SignalFd {
        cap_id: cap::CapId,
        signalfd_id: u64,
    },
    /// A pidfd; resolved to `Arc<PidFdInstance>` fresh in the probe pass.
    PidFd {
        cap_id: cap::CapId,
        pidfd_id: u64,
        target_tgid: crate::process::ProcessId,
    },
    /// A PTY master or slave fd; resolved to `Arc<PtyPair>` in the probe pass.
    Pty(crate::pty::PtyEndpointRef),
    /// A POSIX message queue open file description (`mq_open(2)`), carrying a
    /// per-open-description `open_id` shared across `dup`/`fork`/`clone_box`.
    PosixMq {
        probe: OwnedPollProbe,
        mq_id: u64,
        open_id: u64,
    },
    /// A `/dev/fuse` descriptor (Copy-only connection ID).
    FuseDev { conn_id: u64 },
    /// A `/dev/input/event0` descriptor (Copy-only client ID).
    Evdev { client_id: u64 },
    /// A cgroup v2 PSI control file (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    CgroupPsi {
        cgroup_id: u64,
        resource: crate::cgroup::PsiResource,
        trigger_id: u64,
    },
}

impl PollArm {
    /// Return the unified N4.2 `WaitKey` corresponding to this `PollArm`, if
    /// it represents a waitable event source.
    #[inline]
    pub fn wait_key(&self) -> Option<crate::wait_key::WaitKey> {
        use crate::wait_key::WaitKey;
        match self {
            Self::Console { readable, .. } => Some(if *readable {
                WaitKey::ConsoleStdin
            } else {
                WaitKey::ConsoleOut
            }),
            Self::AlwaysReady => None,
            Self::Dyn { wait_key, .. } => *wait_key,
            Self::Socket { socket_id, .. } => Some(WaitKey::InetSocket(*socket_id)),
            Self::UnixSocket { unix_id, .. } => Some(WaitKey::UnixSocket(*unix_id)),
            Self::NetlinkSocket { netlink_id, .. } => Some(WaitKey::NetlinkSocket(*netlink_id)),
            Self::PacketSocket { packet_id, .. } => Some(WaitKey::PacketSocket(*packet_id)),
            Self::TunTap { dev_id, .. } => (*dev_id != 0).then_some(WaitKey::TunTap(*dev_id)),
            Self::Epoll { epoll_id, .. } => Some(WaitKey::Epoll(*epoll_id)),
            Self::EventFd { eventfd_id, .. } => Some(WaitKey::EventFd(*eventfd_id)),
            Self::TimerFd { timerfd_id, .. } => Some(WaitKey::TimerFd(*timerfd_id)),
            Self::SignalFd { signalfd_id, .. } => Some(WaitKey::SignalFd(*signalfd_id)),
            Self::PidFd { target_tgid, .. } => Some(WaitKey::PidFd(*target_tgid as u64)),
            Self::Pty(ep) => Some(ep.wait_key()),
            Self::PosixMq { mq_id, .. } => Some(WaitKey::PosixMq(*mq_id)),
            Self::FuseDev { conn_id } => Some(WaitKey::FuseDev(*conn_id)),
            Self::Evdev { .. } => Some(WaitKey::Evdev(0)),
            Self::CgroupPsi { trigger_id, .. } => {
                (*trigger_id != 0).then_some(WaitKey::CgroupPsi(*trigger_id))
            }
        }
    }

    /// True if this `PollArm` represents the write-end of a split-end pipe/FIFO
    /// (`PollArm::Dyn { write_end: true, .. }`) or an `O_RDWR` console descriptor,
    /// distinguishing descriptors that share one primary `WaitKey`.
    #[inline]
    pub const fn is_write_end(&self) -> bool {
        matches!(
            self,
            Self::Dyn {
                write_end: true,
                ..
            } | Self::Console {
                readable: true,
                writable: true,
            }
        )
    }
}

// ────────────────────────────────────────────────────────────────────────────
// fd_set bitmap codec (select). fd_set is an array of 64-bit words, LSB-first:
// fd N lives in word N/64, bit N%64.
// ────────────────────────────────────────────────────────────────────────────

/// Number of u64 words needed to hold `nfds` bits.
#[inline]
pub fn fd_set_words(nfds: usize) -> usize {
    nfds.div_ceil(64)
}

/// Test bit `fd` in a copied fd_set. Returns false if `fd` is outside `bits`.
#[inline]
pub fn fd_set_test(bits: &[u64], fd: usize) -> bool {
    let w = fd / 64;
    w < bits.len() && (bits[w] & (1u64 << (fd % 64))) != 0
}

/// Set bit `fd` in an output fd_set. No-op if `fd` is outside `bits`.
#[inline]
pub fn fd_set_mark(bits: &mut [u64], fd: usize) {
    let w = fd / 64;
    if w < bits.len() {
        bits[w] |= 1u64 << (fd % 64);
    }
}

/// Zero every bit `>= nfds` in the copied words (Linux do_select stops the
/// per-word scan at `nfds`). A userspace fd_set can carry stale bits beyond the
/// requested `nfds`; without trimming, those would be treated as selected and
/// produce spurious EBADF / spurious readiness. MUST be applied after every set
/// copy-in, before building entries.
pub fn fd_set_trim(bits: &mut [u64], nfds: usize) {
    for (w, word) in bits.iter_mut().enumerate() {
        let base = w * 64;
        if base >= nfds {
            *word = 0;
        } else if base + 64 > nfds {
            // Partial word straddling the nfds boundary: keep bits [0, nfds-base).
            let keep = nfds - base;
            *word &= (1u64 << keep) - 1;
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Timeout conversion. This kernel's tick is milliseconds, so poll timeouts are
// converted to a whole-ms bound (ceil, min 1 for any nonzero request — the
// nanosleep rounding rule: never under-sleep a sub-ms request into a
// busy no-op). Returns Ok(None) for "infinite", Ok(Some(ms)) for a bound.
// ────────────────────────────────────────────────────────────────────────────

const NS_PER_MS: u64 = 1_000_000;
const NS_PER_SEC: u64 = 1_000_000_000;
const US_PER_SEC: i64 = 1_000_000;

#[inline]
fn ns_to_ms_ceil(total_ns: u64) -> u64 {
    if total_ns == 0 {
        0
    } else {
        (total_ns / NS_PER_MS)
            .saturating_add(if total_ns % NS_PER_MS != 0 { 1 } else { 0 })
            .max(1)
    }
}

/// Convert a `struct timespec` to a millisecond bound. STRICT (ppoll/pselect6
/// semantics): `tv_nsec` must be in `[0, 1e9)` and `tv_sec >= 0`, else EINVAL
/// (returned as `Err(())`). `{0,0}` → `Some(0)` (poll returns immediately).
pub fn timespec_to_ms(tv_sec: i64, tv_nsec: i64) -> Result<Option<u64>, ()> {
    if tv_sec < 0 || tv_nsec < 0 || tv_nsec >= NS_PER_SEC as i64 {
        return Err(());
    }
    let total_ns = (tv_sec as u64)
        .saturating_mul(NS_PER_SEC)
        .saturating_add(tv_nsec as u64);
    Ok(Some(ns_to_ms_ceil(total_ns)))
}

/// Convert a `struct timeval` to a millisecond bound. LENIENT (select
/// semantics): Linux `kern_select` NORMALIZES an unnormalized timeval
/// (`tv_usec >= 1e6` folds into `tv_sec`) and only rejects negatives. Real
/// programs pass computed values like `{0, 2_500_000}`.
pub fn timeval_to_ms(tv_sec: i64, tv_usec: i64) -> Result<Option<u64>, ()> {
    if tv_sec < 0 || tv_usec < 0 {
        return Err(());
    }
    // Normalize (saturating): fold whole seconds out of usec.
    let sec = (tv_sec as u64).saturating_add((tv_usec / US_PER_SEC) as u64);
    let usec = (tv_usec % US_PER_SEC) as u64;
    let total_ns = sec
        .saturating_mul(NS_PER_SEC)
        .saturating_add(usec.saturating_mul(1_000));
    Ok(Some(ns_to_ms_ceil(total_ns)))
}

/// Split a millisecond count into `(tv_sec, tv_nsec)` for remaining-time
/// write-back (ppoll/pselect6).
#[inline]
pub fn ms_to_timespec(ms: u64) -> (i64, i64) {
    (
        (ms / 1000) as i64,
        ((ms % 1000).saturating_mul(NS_PER_MS)) as i64,
    )
}

/// Split a millisecond count into `(tv_sec, tv_usec)` for remaining-time
/// write-back (select).
#[inline]
pub fn ms_to_timeval(ms: u64) -> (i64, i64) {
    (
        (ms / 1000) as i64,
        ((ms % 1000).saturating_mul(1_000)) as i64,
    )
}

// ────────────────────────────────────────────────────────────────────────────
// revents masking + select-bit mapping.
// ────────────────────────────────────────────────────────────────────────────

/// Map a probe's `PollStatus` to the pre-mask computed revents bits.
#[inline]
pub fn status_to_bits(st: &PollStatus) -> i16 {
    let mut r = 0i16;
    if st.readable {
        r |= POLLIN | POLLRDNORM;
    }
    if st.writable {
        r |= POLLOUT | POLLWRNORM;
    }
    if st.hup {
        r |= POLLHUP;
    }
    if st.err {
        r |= POLLERR;
    }
    if st.rdhup {
        r |= POLLRDHUP;
    }
    r
}

/// Mask computed revents against the caller's requested `events`. POLLERR /
/// POLLHUP / POLLNVAL always pass (output-only); every other bit (incl.
/// POLLRDHUP) is reported only if the caller requested it.
#[inline]
pub fn mask_revents(events: i16, computed: i16) -> i16 {
    computed & (events | POLL_ALWAYS)
}

/// Map a poll `revents` value to `(readable, writable, except)` for select's
/// three fd_sets. readfds ← IN|HUP|ERR|RDNORM; writefds ← OUT|ERR|WRNORM;
/// exceptfds ← PRI (never fires here — no out-of-band data support).
#[inline]
pub fn select_bits(revents: i16) -> (bool, bool, bool) {
    let rd = revents & (POLLIN | POLLHUP | POLLERR | POLLRDNORM) != 0;
    let wr = revents & (POLLOUT | POLLERR | POLLWRNORM) != 0;
    let ex = revents & POLLPRI != 0;
    (rd, wr, ex)
}

// ────────────────────────────────────────────────────────────────────────────
// Pure self-test (registered from kernel/src/integration_test.rs). Covers the
// codec / trim / timeout math / masking — the parity a green boot cannot catch.
// ────────────────────────────────────────────────────────────────────────────

/// Pure poll-core self-test. Panics on failure (caught by the boot test harness).
pub fn run_poll_pure_self_test() {
    // PollFd wire layout is load-bearing (raw user copy in syscall.rs).
    assert_eq!(core::mem::size_of::<PollFd>(), 8, "pollfd must be 8 bytes");
    assert_eq!(core::mem::align_of::<PollFd>(), 4, "pollfd align 4");

    // fd_set words / test / mark across word boundaries.
    assert_eq!(fd_set_words(0), 0);
    assert_eq!(fd_set_words(1), 1);
    assert_eq!(fd_set_words(64), 1);
    assert_eq!(fd_set_words(65), 2);
    let mut bits = [0u64; 4];
    fd_set_mark(&mut bits, 0);
    fd_set_mark(&mut bits, 63);
    fd_set_mark(&mut bits, 64);
    fd_set_mark(&mut bits, 255);
    assert!(fd_set_test(&bits, 0) && fd_set_test(&bits, 63));
    assert!(fd_set_test(&bits, 64) && fd_set_test(&bits, 255));
    assert!(!fd_set_test(&bits, 1) && !fd_set_test(&bits, 62));
    assert!(!fd_set_test(&bits, 256), "out-of-range fd must read false");

    // fd_set_trim clears bits >= nfds, preserves bits below.
    let mut t = [u64::MAX; 2];
    fd_set_trim(&mut t, 5);
    assert_eq!(t[0], (1u64 << 5) - 1, "trim@5 keeps bits 0..5");
    assert_eq!(t[1], 0, "trim@5 clears the high word");
    let mut t = [u64::MAX; 2];
    fd_set_trim(&mut t, 64);
    assert_eq!(t[0], u64::MAX, "trim@64 keeps the whole low word");
    assert_eq!(t[1], 0);
    let mut t = [u64::MAX; 2];
    fd_set_trim(&mut t, 65);
    assert_eq!(t[1], 1, "trim@65 keeps exactly bit 64");

    // timespec_to_ms: strict edges.
    assert_eq!(timespec_to_ms(0, 0), Ok(Some(0)));
    assert_eq!(timespec_to_ms(0, 1), Ok(Some(1)), "sub-ms rounds up to 1");
    assert_eq!(timespec_to_ms(0, NS_PER_MS as i64), Ok(Some(1)));
    assert_eq!(timespec_to_ms(1, 500_000_000), Ok(Some(1500)));
    assert_eq!(
        timespec_to_ms(0, NS_PER_SEC as i64),
        Err(()),
        "nsec==1e9 EINVAL"
    );
    assert_eq!(timespec_to_ms(-1, 0), Err(()));
    assert_eq!(timespec_to_ms(0, -1), Err(()));

    // timeval_to_ms: lenient normalization + negative rejection.
    assert_eq!(timeval_to_ms(0, 0), Ok(Some(0)));
    assert_eq!(
        timeval_to_ms(0, 2_500_000),
        Ok(Some(2500)),
        "unnormalized ok"
    );
    assert_eq!(timeval_to_ms(0, 1), Ok(Some(1)), "1us rounds to 1ms");
    assert_eq!(timeval_to_ms(-1, 0), Err(()));
    assert_eq!(timeval_to_ms(0, -1), Err(()));

    // ms→timespec / ms→timeval round components.
    assert_eq!(ms_to_timespec(1500), (1, 500_000_000));
    assert_eq!(ms_to_timeval(1500), (1, 500_000));

    // mask_revents: ERR/HUP/NVAL always pass; IN only if requested; RDHUP requested.
    assert_eq!(mask_revents(0, POLLERR), POLLERR, "ERR passes unrequested");
    assert_eq!(mask_revents(0, POLLHUP), POLLHUP, "HUP passes unrequested");
    assert_eq!(
        mask_revents(0, POLLNVAL),
        POLLNVAL,
        "NVAL passes unrequested"
    );
    assert_eq!(mask_revents(0, POLLIN), 0, "IN suppressed when unrequested");
    // Requesting only POLLIN strips the co-emitted POLLRDNORM (Linux masks
    // revents by events|ERR|HUP|NVAL; RDNORM is a distinct bit that must be
    // requested to be reported).
    assert_eq!(
        mask_revents(POLLIN, POLLIN | POLLRDNORM),
        POLLIN,
        "RDNORM stripped when only IN requested"
    );
    assert_eq!(
        mask_revents(POLLIN | POLLRDNORM, POLLIN | POLLRDNORM),
        POLLIN | POLLRDNORM,
        "RDNORM reported when requested"
    );
    assert_eq!(mask_revents(0, POLLRDHUP), 0, "RDHUP needs request");
    assert_eq!(mask_revents(POLLRDHUP, POLLRDHUP), POLLRDHUP);

    // status_to_bits + select_bits mapping.
    let st = PollStatus {
        readable: true,
        writable: false,
        hup: true,
        err: false,
        rdhup: true,
    };
    let bits = status_to_bits(&st);
    assert!(bits & POLLIN != 0 && bits & POLLHUP != 0 && bits & POLLRDHUP != 0);
    assert!(bits & POLLOUT == 0);
    assert_eq!(select_bits(POLLHUP), (true, false, false), "HUP→read-ready");
    assert_eq!(select_bits(POLLERR), (true, true, false), "ERR→read+write");
    assert_eq!(select_bits(POLLPRI), (false, false, true), "PRI→except");
    assert_eq!(select_bits(POLLOUT | POLLWRNORM), (false, true, false));
}
