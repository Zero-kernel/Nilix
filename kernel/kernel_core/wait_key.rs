//! Unified readiness wait-key contract and event-notification hub.
//!
//! Connects every waitable kernel readiness source (`Pipe`, `AF_INET` socket,
//! `AF_UNIX` socket, nested `Epoll`, `ConsoleStdin`, and future N4.3
//! `eventfd`/`timerfd`/`signalfd`) to both event-driven `poll`/`select` and
//! `epoll_wait` without 1ms tick polling.
//!
//! # Architecture & Safety Invariants
//!
//! - **Zero boot-time heap**:
//!   - `WAIT_KEY_EPOCHS` is a fixed `.bss` array of 256 `AtomicU64` slots.
//!   - `POLL_WAIT_SLOTS` is a fixed `.bss` pool of 64 `PollWaitSlot`s, each
//!     owning its own `const`-initialized `net::WaitQueue` (reusing Nilix's
//!     proven `KernelSocketWaitHooks` blocking, timeout, `EINTR`, and SMP wake
//!     kick machinery with zero dangling stack pointers).
//!   - `EPOLL_SUBSCRIBERS` is a `const`-initialized `AdmittedMap` (zero heap
//!     until the first `epoll_ctl(ADD)`).
//! - **Zero hot-path overhead when unused**: `notify_wait_key` performs one
//!   lock-free `fetch_add` on the hashed epoch slot plus two `Acquire` loads
//!   (`ACTIVE_POLL_WAITERS`, `ACTIVE_EPOLL_SUBS`). When no task is currently
//!   blocked in `poll`/`select` or watching via `epoll`, no spinlock is taken.
//! - **Strict lock discipline**:
//!   - `POLL_SLOTS_META` and `EPOLL_SUBSCRIBERS` are NEVER held while invoking
//!     `net::WaitQueue::wake_*` or locking any `EpollInstance` / `Process`.
//!   - All wake targets are collected into bounded stack arrays under the hub
//!     lock, the hub lock is dropped, and wakes execute strictly outside locks.
//! - **IRQ safety**: interrupt handlers (e.g., keyboard/serial `wake_stdin_waiters`)
//!   call [`bump_wait_key_epoch_irq`] (100% lock-free) and defer subscriber
//!   wakes to process context (`drain_deferred_stdin_wakes`).

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use mm::{AdmittedMap, AdmittedVec, HeapClass};
use spin::{Mutex, RwLock};

use crate::syscall::SyscallError;

// Standalone event sources can use the same scheduler-backed epoch waits as
// poll slots without consuming a global poll slot for every blocked operation.
pub use net::{WaitOutcome, WaitQueue};

// ============================================================================
// WaitKey Identity & Lock-Free Epoch Table
// ============================================================================

/// Unified readiness source identifier shared by `poll`/`select`, `epoll`,
/// pipes, `AF_INET` sockets, `AF_UNIX` sockets, console stdin, and N4.3
/// event/timer/signal FDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaitKey {
    /// Anonymous pipe (keyed by `PipeId`).
    Pipe(u64),
    /// Named FIFO in VFS/RamFs (keyed by monotonic FIFO channel ID).
    Fifo(u64),
    /// `AF_INET` TCP/UDP socket (keyed by `SocketState::id`).
    InetSocket(u64),
    /// `AF_UNIX` local socket (keyed by `UnixSocketState::id`).
    UnixSocket(u64),
    /// `AF_NETLINK` control socket (keyed by `NetlinkSocketState::id`).
    NetlinkSocket(u64),
    /// `AF_PACKET` or `AF_INET` `SOCK_RAW` socket (keyed by `PacketSocketState::id`).
    PacketSocket(u64),
    /// `/dev/net/tun` virtual network interface readiness (keyed by `TunTapDevice::dev_id`).
    TunTap(u64),
    /// Nested `epoll` instance (keyed by `EpollInstance::id`).
    Epoll(u64),
    /// `eventfd(2)` instance (keyed by `EventFdInstance::id`).
    EventFd(u64),
    /// `timerfd(2)` instance (keyed by `TimerFdInstance::id`).
    TimerFd(u64),
    /// `signalfd(2)` instance (keyed by `SignalFdInstance::id`).
    SignalFd(u64),
    /// `pidfd_open(2)` process exit readiness (keyed by target global `tgid`).
    PidFd(u64),
    /// BSD `flock(2)` inode contention wait key (keyed by hashed `(fs_id, ino)`).
    Flock(u64),
    /// POSIX / OFD `fcntl(2)` byte-range lock contention wait key (keyed by hashed `(fs_id, ino)`).
    PosixLock(u64),
    /// `inotify(7)` instance readiness (keyed by `InotifyInstance::id`).
    Inotify(u64),
    /// `io_uring(7)` completion queue readiness (keyed by `IoUringState::id`).
    IoUring(u64),
    /// `fanotify(7)` instance readiness (keyed by `FanotifyInstance::id`).
    Fanotify(u64),
    /// POSIX message queue readiness (keyed by `PosixMq::id`).
    PosixMq(u64),
    /// PTY master endpoint readiness (keyed by unique `PtyPair::generation`).
    PtyMaster(u64),
    /// PTY slave endpoint readiness (keyed by unique `PtyPair::generation`).
    PtySlave(u64),
    /// `/dev/fuse` character device readiness (keyed by `FuseChannel::conn_id`).
    FuseDev(u64),
    /// Synchronous FUSE VFS request reply waiter (keyed by request `unique` ID).
    FuseReply(u64),
    /// Linux `evdev` input device readiness (`/dev/input/eventN`).
    Evdev(u64),
    /// Linux `userfaultfd(323)` event queue readiness (`read`/`poll`/`epoll`).
    Userfaultfd(u64),
    /// Linux `userfaultfd(323)` blocked `#PF` faulting-thread wait key.
    UserfaultPage(u64),
    /// Linux `AF_VSOCK (40)` socket endpoint readiness (`poll`/`select`/`epoll`).
    Vsock(u64),
    /// Linux `seccomp(SECCOMP_FILTER_FLAG_NEW_LISTENER)` supervisor readiness (`RECV`/`poll`/`epoll`).
    SeccompNotif(u64),
    /// Blocked tracee waiting for `SECCOMP_IOCTL_NOTIF_SEND` / `ADDFD` / listener close.
    SeccompNotifReply(u64),
    /// Blocked supervisor waiting for tracee to install a `SECCOMP_IOCTL_NOTIF_ADDFD` descriptor.
    SeccompNotifAddfd(u64),
    /// Kernel thread lifecycle / park / stop event (keyed by kthread ID).
    Kthread(u64),
    /// Kernel workqueue pending-work / flush / cancel event (keyed by workqueue ID).
    Workqueue(u64),
    /// DRM client `/dev/dri/card0` page-flip / vblank event queue readiness (keyed by `owner_id`).
    DrmClient(u64),
    /// Per-open-file-description sleepable `f_pos` lock contention wait key.
    FilePos(u64),
    /// Striped sleepable disk-inode metadata lock contention wait key.
    DiskMeta(u64),
    /// Filesystem lifecycle finalization completion wait key.
    FsShutdown(u64),
    /// Physical console / stdin input readiness.
    ConsoleStdin,
    /// Physical console / stdout-stderr output identity (always writable).
    ConsoleOut,
}

impl WaitKey {
    /// Fast deterministic hash into the 256-slot epoch table.
    #[inline]
    fn epoch_slot(self) -> usize {
        let (tag, id): (u64, u64) = match self {
            Self::Pipe(id) => (1, id),
            Self::Fifo(id) => (7, id),
            Self::InetSocket(id) => (2, id),
            Self::UnixSocket(id) => (3, id),
            Self::NetlinkSocket(id) => (16, id),
            Self::PacketSocket(id) => (19, id),
            Self::TunTap(id) => (20, id),
            Self::Epoll(id) => (4, id),
            Self::EventFd(id) => (8, id),
            Self::TimerFd(id) => (9, id),
            Self::SignalFd(id) => (10, id),
            Self::PidFd(id) => (12, id),
            Self::Flock(id) => (11, id),
            Self::PosixLock(id) => (21, id),
            Self::Inotify(id) => (13, id),
            Self::IoUring(id) => (22, id),
            Self::Fanotify(id) => (14, id),
            Self::PosixMq(id) => (15, id),
            Self::PtyMaster(id) => (17, id),
            Self::PtySlave(id) => (18, id),
            Self::FuseDev(id) => (23, id),
            Self::FuseReply(id) => (24, id),
            Self::Evdev(id) => (25, id),
            Self::Userfaultfd(id) => (26, id),
            Self::UserfaultPage(id) => (27, id),
            Self::Vsock(id) => (28, id),
            Self::SeccompNotif(id) => (29, id),
            Self::SeccompNotifReply(id) => (30, id),
            Self::SeccompNotifAddfd(id) => (31, id),
            Self::Kthread(id) => (32, id),
            Self::Workqueue(id) => (33, id),
            Self::DrmClient(id) => (34, id),
            Self::FilePos(id) => (35, id),
            Self::DiskMeta(id) => (36, id),
            Self::FsShutdown(id) => (37, id),
            Self::ConsoleStdin => (5, 0),
            Self::ConsoleOut => (6, 0),
        };
        let mixed = (id.wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ (tag.wrapping_mul(0x517c_c1b7));
        ((mixed ^ (mixed >> 32)) as usize) & (EPOCH_SLOTS - 1)
    }
}

const EPOCH_SLOTS: usize = 256;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO_EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
fn with_irq_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

/// Global monotonic readiness-transition epoch table (fixed `.bss`, lock-free).
///
/// Every readiness transition on a `WaitKey` increments its hashed slot with
/// `Release` ordering. Edge-triggered `epoll` (`EPOLLET`) compares the current
/// epoch against its last-delivered epoch to detect new events reliably.
static WAIT_KEY_EPOCHS: [AtomicU64; EPOCH_SLOTS] = [ZERO_EPOCH; EPOCH_SLOTS];

/// Read the current monotonic transition epoch for `key` (lock-free `Acquire`).
#[inline]
pub fn current_epoch(key: WaitKey) -> u64 {
    WAIT_KEY_EPOCHS[key.epoch_slot()].load(Ordering::Acquire)
}

/// Count of threads currently armed/blocked inside `epoll_wait` / `epoll_pwait`.
///
/// Dekker protocol with `notify_wait_key`:
/// - Waiter (`epoll_wait_core`): after an initial immediate scan finds 0 events,
///   increments `ACTIVE_EPOLL_WAITERS` (`SeqCst`), snapshots `scan_seq = ep.begin_scan()`,
///   re-scans targets, and sleeps via `ep.wait_for_events(scan_seq, wait_ns)`.
/// - Notifier (`notify_wait_key`): after mutating target readiness, bumps the
///   hashed `WAIT_KEY_EPOCHS` slot (`SeqCst`) and checks `ACTIVE_EPOLL_WAITERS`
///   (`SeqCst`). If 0 (and `!poll_active && NESTED_EPOLL_SUBS == 0`), skips
///   `with_irq_disabled` + `EPOLL_SUBSCRIBERS.read()` + `Weak::upgrade()`.
static ACTIVE_EPOLL_WAITERS: AtomicUsize = AtomicUsize::new(0);
/// Fail-closed latch set if any direct caller invokes `EpollInstance::begin_scan()`
/// outside an `EpollWaiterGuard` scope (e.g., unit tests). Never set by
/// `epoll_wait_core`, which always uses `enter_epoll_wait()` + `begin_scan_armed()`.
static UNSCOPED_EPOLL_SCAN: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Mark that a direct caller invoked `begin_scan()` without an `EpollWaiterGuard`.
#[inline]
pub fn note_unscoped_epoll_scan() {
    UNSCOPED_EPOLL_SCAN.store(true, Ordering::SeqCst);
}

/// RAII guard registering an active `epoll_wait` / `epoll_pwait` sleeper.
pub struct EpollWaiterGuard {
    _private: (),
}

impl Drop for EpollWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = ACTIVE_EPOLL_WAITERS.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "ACTIVE_EPOLL_WAITERS underflow");
    }
}

/// Register the caller as an active `epoll_wait` waiter (`SeqCst` barrier for
/// Dekker pairing with `notify_wait_key`).
#[inline]
pub fn enter_epoll_wait() -> EpollWaiterGuard {
    // Bounded by live tasks; paired 1:1 with Drop. lint-fetch-add: allow
    ACTIVE_EPOLL_WAITERS.fetch_add(1, Ordering::SeqCst);
    EpollWaiterGuard { _private: () }
}

/// IRQ-safe epoch bump (100% lock-free, safe from keyboard/serial/timer ISRs).
#[inline]
pub fn bump_wait_key_epoch_irq(key: WaitKey) -> u64 {
    WAIT_KEY_EPOCHS[key.epoch_slot()]
        // Monotonic readiness-transition epoch, never an identity. lint-fetch-add: allow
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

// ============================================================================
// Fixed .bss Poll/Select Waiter Pool (Event-Driven poll/select)
// ============================================================================

/// Maximum concurrent event-driven `poll`/`select` tasks registered in the
/// `.bss` pool. Beyond this bound, `poll_wait_loop` safely degrades to bounded
/// 1ms tick polling without losing wakeups or allocating unbounded memory.
pub const POLL_WAIT_POOL_SIZE: usize = 256;
/// Inline `WaitKey` watch capacity per `poll`/`select` waiter slot.
/// Callers watching more than `POLL_SLOT_MAX_KEYS` distinct wait-keys set
/// `watch_all = true` so any wait-key event wakes them immediately without
/// heap allocation.
pub const POLL_SLOT_MAX_KEYS: usize = 16;

#[derive(Clone, Copy)]
struct PollSlotMeta {
    occupied: bool,
    watch_all: bool,
    key_count: u8,
    keys: [WaitKey; POLL_SLOT_MAX_KEYS],
}

impl PollSlotMeta {
    const fn empty() -> Self {
        Self {
            occupied: false,
            watch_all: false,
            key_count: 0,
            keys: [WaitKey::ConsoleOut; POLL_SLOT_MAX_KEYS],
        }
    }

    #[inline]
    fn matches(&self, key: WaitKey) -> bool {
        if !self.occupied {
            return false;
        }
        if self.watch_all {
            return true;
        }
        let n = self.key_count as usize;
        for &k in &self.keys[..n] {
            if k == key {
                return true;
            }
        }
        false
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_WAIT_QUEUE: net::WaitQueue = net::WaitQueue::new_const();

/// Static `'static` pool of `net::WaitQueue`s — one per `PollWaitSlot`.
/// Because these queues live in `.bss`, waking slot `idx` outside
/// `POLL_SLOTS_META` lock can never dangle.
static POLL_WAIT_QUEUES: [net::WaitQueue; POLL_WAIT_POOL_SIZE] =
    [EMPTY_WAIT_QUEUE; POLL_WAIT_POOL_SIZE];

static POLL_SLOTS_META: Mutex<[PollSlotMeta; POLL_WAIT_POOL_SIZE]> =
    Mutex::new([PollSlotMeta::empty(); POLL_WAIT_POOL_SIZE]);

static ACTIVE_POLL_WAITERS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_IO_URING_POLLS: AtomicUsize = AtomicUsize::new(0);
static IO_URING_WAIT_KEY_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the global `io_uring` async-poll notification callback invoked by
/// [`notify_wait_key`] whenever at least one async `IORING_OP_POLL_ADD` is armed.
#[inline]
pub fn register_io_uring_wait_key_hook(hook: fn(WaitKey)) {
    IO_URING_WAIT_KEY_HOOK.store(hook as usize, Ordering::Release);
}

#[inline]
pub fn inc_active_io_uring_polls() {
    // Bounded by live armed io_uring poll requests. lint-fetch-add: allow
    ACTIVE_IO_URING_POLLS.fetch_add(1, Ordering::SeqCst);
}

#[inline]
pub fn dec_active_io_uring_polls() {
    let prev = ACTIVE_IO_URING_POLLS.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(prev > 0, "ACTIVE_IO_URING_POLLS underflow");
}

/// RAII registration of one event-driven `poll`/`select` waiter.
///
/// Acquires a fixed `.bss` slot (zero heap) and releases it on `Drop`.
pub struct PollWaitGuard {
    slot: usize,
}

impl PollWaitGuard {
    /// Try to acquire a `PollWaitSlot` watching `keys`. Returns `None` only if
    /// all 64 slots are simultaneously occupied (caller falls back to tick wait).
    pub fn try_acquire(keys: &[WaitKey]) -> Option<Self> {
        let mut dedup = [WaitKey::ConsoleOut; POLL_SLOT_MAX_KEYS];
        let mut count = 0usize;
        let mut watch_all = false;

        for &k in keys {
            if dedup[..count].contains(&k) {
                continue;
            }
            if count >= POLL_SLOT_MAX_KEYS {
                watch_all = true;
                break;
            }
            dedup[count] = k;
            count += 1;
        }

        let slot = with_irq_disabled(|| {
            let mut meta = POLL_SLOTS_META.lock();
            for (idx, entry) in meta.iter_mut().enumerate() {
                if !entry.occupied {
                    entry.occupied = true;
                    entry.watch_all = watch_all;
                    entry.key_count = count as u8;
                    entry.keys[..count].copy_from_slice(&dedup[..count]);
                    let _ =
                        ACTIVE_POLL_WAITERS
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
                    return Some(idx);
                }
            }
            None
        })?;

        Some(Self { slot })
    }

    /// Update the set of watched `WaitKey`s in-place (for re-scans when a
    /// sibling thread replaces an FD during a long `poll`/`select`).
    pub fn update_keys(&self, keys: &[WaitKey]) {
        let mut dedup = [WaitKey::ConsoleOut; POLL_SLOT_MAX_KEYS];
        let mut count = 0usize;
        let mut watch_all = false;
        for &k in keys {
            if dedup[..count].contains(&k) {
                continue;
            }
            if count >= POLL_SLOT_MAX_KEYS {
                watch_all = true;
                break;
            }
            dedup[count] = k;
            count += 1;
        }
        with_irq_disabled(|| {
            let mut meta = POLL_SLOTS_META.lock();
            let entry = &mut meta[self.slot];
            if entry.occupied {
                entry.watch_all = watch_all;
                entry.key_count = count as u8;
                entry.keys[..count].copy_from_slice(&dedup[..count]);
            }
        });
    }

    /// Clear any stale wakeup tokens BEFORE starting a fresh `poll_scan`.
    /// Any `notify_wait_key` that fires during or after `poll_scan` increments
    /// `wakeup_count` and causes the subsequent [`wait_with_timeout`] to return
    /// immediately (lost-wakeup-free).
    #[inline]
    pub fn prepare_scan(&self) {
        POLL_WAIT_QUEUES[self.slot].drain_wakeups();
    }

    /// Block until a watched `WaitKey` notifies, `timeout_ns` expires, or a
    /// deliverable signal / kill interrupts the task.
    #[inline]
    pub fn wait_with_timeout(&self, timeout_ns: Option<u64>) -> net::WaitOutcome {
        POLL_WAIT_QUEUES[self.slot].wait_with_timeout(timeout_ns)
    }

    /// Park until notified by a watched `WaitKey`, explicitly yielding the CPU
    /// whenever `wait_with_timeout(None)` returns early (e.g., pending signal
    /// `Interrupted`) so non-preemptive uninterruptible lock loops never spin
    /// indefinitely without letting the lock holder run.
    #[inline]
    pub fn wait_or_yield(&self) {
        let outcome = self.wait_with_timeout(None);
        if !matches!(outcome, net::WaitOutcome::Woken) {
            #[cfg(target_os = "none")]
            crate::scheduler_hook::drain_and_force_reschedule();
            #[cfg(not(target_os = "none"))]
            core::hint::spin_loop();
        }
    }
}

#[cfg(test)]
static TEST_DROP_PRE_DRAIN_ARMED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TEST_DROP_PRE_DRAIN_SLOT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(usize::MAX);
#[cfg(test)]
static TEST_DROP_PRE_DRAIN_RELEASE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

impl Drop for PollWaitGuard {
    fn drop(&mut self) {
        with_irq_disabled(|| {
            let mut meta = POLL_SLOTS_META.lock();
            if meta[self.slot].occupied {
                meta[self.slot] = PollSlotMeta::empty();
                let prev = ACTIVE_POLL_WAITERS.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev > 0, "ACTIVE_POLL_WAITERS underflow");
                #[cfg(test)]
                if TEST_DROP_PRE_DRAIN_ARMED.swap(false, Ordering::AcqRel) {
                    TEST_DROP_PRE_DRAIN_SLOT.store(self.slot, Ordering::Release);
                    while !TEST_DROP_PRE_DRAIN_RELEASE.load(Ordering::Acquire) {
                        core::hint::spin_loop();
                    }
                }
                // Drain stale wakeups BEFORE releasing `POLL_SLOTS_META` so a
                // subsequent waiter reusing `self.slot` can never have its
                // fresh wakeup wiped by this guard's trailing drain.
                POLL_WAIT_QUEUES[self.slot].drain_wakeups();
            }
        });
    }
}

// ============================================================================
// Epoll Subscriber Registry (WaitKey -> EpollInstance)
// ============================================================================

/// One epoll subscription attached to a `WaitKey`.
#[derive(Clone)]
pub struct EpollSub {
    pub epoll_id: u64,
    /// True if registered with `EPOLLEXCLUSIVE`.
    pub exclusive: bool,
    /// Number of watched FDs in `epoll_id` that map to this same `WaitKey`
    /// (e.g., both read and write ends of the same pipe, or dup'd FDs).
    pub ref_count: u32,
    /// Weak direct handle to the subscribed `EpollInstance` (skips global
    /// `EPOLL_TABLE.read()` on every `notify_wait_key`).
    ep: alloc::sync::Weak<crate::epoll::EpollInstance>,
    /// True iff `ep` was populated at subscribe time (distinguishes a dead
    /// instance from unit tests that register by ID only).
    has_weak: bool,
}

const EPOLL_FAST_SUB_SLOTS: usize = 32;

struct EpollSubTable {
    /// Fixed `.bss` inline slots for single-subscriber wait keys (zero heap
    /// allocation/free on `epoll_ctl(ADD)`/`epoll_ctl(DEL)`).
    fast: [Option<(WaitKey, EpollSub)>; EPOLL_FAST_SUB_SLOTS],
    /// Overflow map for keys with >1 distinct subscriber or when all 32 fast
    /// slots are occupied. Invariant: any `WaitKey` lives in at most one of
    /// `fast` or `overflow`.
    overflow: AdmittedMap<WaitKey, AdmittedVec<EpollSub>>,
}

impl EpollSubTable {
    const fn new() -> Self {
        Self {
            fast: [const { None }; EPOLL_FAST_SUB_SLOTS],
            overflow: AdmittedMap::new(HeapClass::SocketObject),
        }
    }

    #[inline]
    fn get_slice(&self, key: &WaitKey) -> Option<&[EpollSub]> {
        for slot in &self.fast {
            if let Some((k, sub)) = slot.as_ref() {
                if k == key {
                    return Some(core::slice::from_ref(sub));
                }
            }
        }
        if !self.overflow.is_empty() {
            return self.overflow.get(key).map(|v| v.as_slice());
        }
        None
    }

    #[cfg(test)]
    fn contains_key(&self, key: &WaitKey) -> bool {
        self.get_slice(key).is_some()
    }
}

static EPOLL_SUBSCRIBERS: RwLock<EpollSubTable> = RwLock::new(EpollSubTable::new());

static ACTIVE_EPOLL_SUBS: AtomicUsize = AtomicUsize::new(0);
/// Number of active nested-epoll subscriptions (`WaitKey::Epoll(_)`).
/// When 0 and no poll/select waiters are active, `notify_wait_key` skips
/// depth-1 propagation and avoids multi-KiB stack frontier arrays completely.
static NESTED_EPOLL_SUBS: AtomicUsize = AtomicUsize::new(0);

/// Maximum nested epoll wake propagation depth (matches Linux `EP_MAX_NESTS`).
pub const EPOLL_MAX_WAKE_DEPTH: usize = 5;

/// Subscribe `epoll_id` to notifications on `key` (ID-only compatibility entry).
pub fn subscribe_epoll(key: WaitKey, epoll_id: u64, exclusive: bool) -> Result<(), SyscallError> {
    subscribe_epoll_with_weak(key, epoll_id, exclusive, alloc::sync::Weak::new(), false)
}

/// Subscribe `epoll_id` to notifications on `key` with a cached `Weak` handle.
pub fn subscribe_epoll_with_weak(
    key: WaitKey,
    epoll_id: u64,
    exclusive: bool,
    ep: alloc::sync::Weak<crate::epoll::EpollInstance>,
    has_weak: bool,
) -> Result<(), SyscallError> {
    enum FastPathOutcome {
        Done,
        NeedOverflow { sub: EpollSub, min_vec_cap: usize },
    }

    // Phase 1: allocation-free fast path under `with_irq_disabled` (existing
    // match, free inline fast slot, or overflow vec with spare capacity).
    // Never invokes the global heap allocator with IF=0.
    let fast_res = with_irq_disabled(|| -> Result<FastPathOutcome, SyscallError> {
        let mut table = EPOLL_SUBSCRIBERS.write();

        let mut free_idx: Option<usize> = None;
        let mut fast_match_idx: Option<usize> = None;
        for (i, slot) in table.fast.iter_mut().enumerate() {
            match slot {
                Some((k, sub)) if *k == key => {
                    if sub.epoll_id == epoll_id && sub.exclusive == exclusive {
                        sub.ref_count = sub.ref_count.checked_add(1).ok_or(SyscallError::ENOMEM)?;
                        return Ok(FastPathOutcome::Done);
                    }
                    fast_match_idx = Some(i);
                    break;
                }
                None if free_idx.is_none() => {
                    free_idx = Some(i);
                }
                _ => {}
            }
        }

        let new_sub = EpollSub {
            epoll_id,
            exclusive,
            ref_count: 1,
            ep,
            has_weak,
        };

        if fast_match_idx.is_some() {
            return Ok(FastPathOutcome::NeedOverflow {
                sub: new_sub,
                min_vec_cap: 2,
            });
        }

        if let Some(vec) = table.overflow.get_mut(&key) {
            for sub in vec.as_mut_slice() {
                if sub.epoll_id == epoll_id && sub.exclusive == exclusive {
                    sub.ref_count = sub.ref_count.checked_add(1).ok_or(SyscallError::ENOMEM)?;
                    return Ok(FastPathOutcome::Done);
                }
            }
            if vec.len() < vec.capacity() {
                vec.try_push(new_sub).map_err(|_| SyscallError::ENOMEM)?;
            } else {
                let min_vec_cap = vec.len().saturating_add(1);
                return Ok(FastPathOutcome::NeedOverflow {
                    sub: new_sub,
                    min_vec_cap,
                });
            }
        } else if let Some(idx) = free_idx {
            // Common 1-subscriber case: zero heap allocation.
            table.fast[idx] = Some((key, new_sub));
        } else {
            return Ok(FastPathOutcome::NeedOverflow {
                sub: new_sub,
                min_vec_cap: 2,
            });
        }

        let _ = ACTIVE_EPOLL_SUBS
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
        if matches!(key, WaitKey::Epoll(_)) {
            let _ = NESTED_EPOLL_SUBS
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
        }
        Ok(FastPathOutcome::Done)
    })?;

    let FastPathOutcome::NeedOverflow {
        sub: new_sub,
        min_vec_cap,
    } = fast_res
    else {
        return Ok(());
    };

    // Phase 2: slow overflow path runs with IF=1 (never allocates under IF=0).
    // Pre-allocate the `AdmittedVec` outside `EPOLL_SUBSCRIBERS.write()` so the
    // write lock only guards the brief table update. `try_notify_wait_key` uses
    // non-blocking `try_read()`, so taking `EPOLL_SUBSCRIBERS.write()` with IF=1
    // cannot deadlock against IRQ/deferred readers.
    let mut prepared_vec = AdmittedVec::new(HeapClass::SocketObject);
    prepared_vec
        .try_reserve_exact(min_vec_cap.max(2))
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut unused_vec: Option<AdmittedVec<EpollSub>> = Some(prepared_vec);
    let mut deferred_drop_sub: Option<EpollSub> = None;
    let result: Result<(), SyscallError> = {
        let mut table = EPOLL_SUBSCRIBERS.write();

        let mut free_idx: Option<usize> = None;
        let mut fast_match_idx: Option<usize> = None;
        let mut already_done = false;
        let mut op_err: Option<SyscallError> = None;

        for (i, slot) in table.fast.iter_mut().enumerate() {
            match slot {
                Some((k, sub)) if *k == key => {
                    if sub.epoll_id == epoll_id && sub.exclusive == exclusive {
                        match sub.ref_count.checked_add(1) {
                            Some(next) => {
                                sub.ref_count = next;
                                already_done = true;
                            }
                            None => op_err = Some(SyscallError::ENOMEM),
                        }
                        break;
                    }
                    fast_match_idx = Some(i);
                    break;
                }
                None if free_idx.is_none() => {
                    free_idx = Some(i);
                }
                _ => {}
            }
        }

        if let Some(err) = op_err {
            deferred_drop_sub = Some(new_sub);
            Err(err)
        } else if already_done {
            deferred_drop_sub = Some(new_sub);
            Ok(())
        } else if let Some(idx) = fast_match_idx {
            if table.overflow.try_reserve(1).is_err() {
                deferred_drop_sub = Some(new_sub);
                Err(SyscallError::ENOMEM)
            } else {
                let mut vec = unused_vec.take().unwrap();
                let existing = table.fast[idx].as_ref().unwrap().1.clone();
                if vec.try_push(existing).is_err() {
                    unused_vec = Some(vec);
                    deferred_drop_sub = Some(new_sub);
                    Err(SyscallError::ENOMEM)
                } else if vec.try_push(new_sub).is_err() {
                    unused_vec = Some(vec);
                    Err(SyscallError::ENOMEM)
                } else {
                    match table.overflow.insert_unique_reserved(key, vec) {
                        Ok(()) => {
                            table.fast[idx] = None;
                            let _ = ACTIVE_EPOLL_SUBS.fetch_update(
                                Ordering::SeqCst,
                                Ordering::SeqCst,
                                |c| c.checked_add(1),
                            );
                            if matches!(key, WaitKey::Epoll(_)) {
                                let _ = NESTED_EPOLL_SUBS.fetch_update(
                                    Ordering::SeqCst,
                                    Ordering::SeqCst,
                                    |c| c.checked_add(1),
                                );
                            }
                            Ok(())
                        }
                        Err((_k, rejected_vec)) => {
                            unused_vec = Some(rejected_vec);
                            Err(SyscallError::ENOMEM)
                        }
                    }
                }
            }
        } else if let Some(vec) = table.overflow.get_mut(&key) {
            let mut matched = false;
            for sub in vec.as_mut_slice() {
                if sub.epoll_id == epoll_id && sub.exclusive == exclusive {
                    match sub.ref_count.checked_add(1) {
                        Some(next) => {
                            sub.ref_count = next;
                            matched = true;
                        }
                        None => op_err = Some(SyscallError::ENOMEM),
                    }
                    break;
                }
            }
            if let Some(err) = op_err {
                deferred_drop_sub = Some(new_sub);
                Err(err)
            } else if matched {
                deferred_drop_sub = Some(new_sub);
                Ok(())
            } else {
                let pushed = if vec.len() < vec.capacity() {
                    vec.try_push(new_sub).is_ok()
                } else if unused_vec
                    .as_ref()
                    .is_some_and(|pv| pv.capacity() > vec.len())
                {
                    // Swap in the pre-allocated backing and retire the old
                    // backing into `unused_vec` so deallocation runs AFTER
                    // `EPOLL_SUBSCRIBERS.write()` drops.
                    let mut replacement = unused_vec.take().unwrap();
                    let mut copy_ok = true;
                    for sub in vec.as_slice() {
                        if replacement.try_push(sub.clone()).is_err() {
                            copy_ok = false;
                            break;
                        }
                    }
                    if copy_ok && replacement.try_push(new_sub).is_ok() {
                        core::mem::swap(vec, &mut replacement);
                        unused_vec = Some(replacement);
                        true
                    } else {
                        unused_vec = Some(replacement);
                        false
                    }
                } else {
                    vec.try_push(new_sub).is_ok()
                };
                if pushed {
                    let _ =
                        ACTIVE_EPOLL_SUBS
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
                    if matches!(key, WaitKey::Epoll(_)) {
                        let _ = NESTED_EPOLL_SUBS.fetch_update(
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                            |c| c.checked_add(1),
                        );
                    }
                    Ok(())
                } else {
                    Err(SyscallError::ENOMEM)
                }
            }
        } else if let Some(idx) = free_idx {
            table.fast[idx] = Some((key, new_sub));
            let _ = ACTIVE_EPOLL_SUBS
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
            if matches!(key, WaitKey::Epoll(_)) {
                let _ = NESTED_EPOLL_SUBS
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
            }
            Ok(())
        } else if table.overflow.try_reserve(1).is_err() {
            deferred_drop_sub = Some(new_sub);
            Err(SyscallError::ENOMEM)
        } else {
            let mut vec = unused_vec.take().unwrap();
            if vec.try_push(new_sub).is_err() {
                unused_vec = Some(vec);
                Err(SyscallError::ENOMEM)
            } else {
                match table.overflow.insert_unique_reserved(key, vec) {
                    Ok(()) => {
                        let _ = ACTIVE_EPOLL_SUBS.fetch_update(
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                            |c| c.checked_add(1),
                        );
                        if matches!(key, WaitKey::Epoll(_)) {
                            let _ = NESTED_EPOLL_SUBS.fetch_update(
                                Ordering::SeqCst,
                                Ordering::SeqCst,
                                |c| c.checked_add(1),
                            );
                        }
                        Ok(())
                    }
                    Err((_k, rejected_vec)) => {
                        unused_vec = Some(rejected_vec);
                        Err(SyscallError::ENOMEM)
                    }
                }
            }
        }
    };
    drop(deferred_drop_sub);
    drop(unused_vec);
    result
}

/// Unsubscribe one watch reference of `(epoll_id, exclusive)` from `key`.
pub fn unsubscribe_epoll(key: WaitKey, epoll_id: u64, exclusive: bool) {
    let (removed_sub, removed_vec) = with_irq_disabled(|| {
        let mut table = EPOLL_SUBSCRIBERS.write();
        let mut removed_sub = None;
        let mut found_in_fast = false;

        for slot in &mut table.fast {
            let matches_key = slot.as_ref().is_some_and(|(k, _)| *k == key);
            if matches_key {
                found_in_fast = true;
                let matches_sub = slot
                    .as_ref()
                    .is_some_and(|(_, s)| s.epoll_id == epoll_id && s.exclusive == exclusive);
                if matches_sub {
                    if let Some((_, sub)) = slot.as_mut() {
                        if sub.ref_count > 1 {
                            sub.ref_count -= 1;
                            break;
                        }
                    }
                    removed_sub = slot.take().map(|(_, s)| s);
                }
                break;
            }
        }

        let mut remove_key = false;
        if !found_in_fast && !table.overflow.is_empty() {
            if let Some(vec) = table.overflow.get_mut(&key) {
                if let Some(pos) = vec
                    .as_slice()
                    .iter()
                    .position(|s| s.epoll_id == epoll_id && s.exclusive == exclusive)
                {
                    let sub = &mut vec.as_mut_slice()[pos];
                    if sub.ref_count > 1 {
                        sub.ref_count -= 1;
                    } else {
                        removed_sub = vec.remove(pos);
                    }
                }
                if vec.is_empty() {
                    remove_key = true;
                }
            }
        }
        if removed_sub.is_some() {
            let prev = ACTIVE_EPOLL_SUBS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0, "ACTIVE_EPOLL_SUBS underflow");
            if matches!(key, WaitKey::Epoll(_)) {
                let prev_nested = NESTED_EPOLL_SUBS.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev_nested > 0, "NESTED_EPOLL_SUBS underflow");
            }
        }
        let removed_vec = if remove_key {
            table.overflow.remove(&key)
        } else {
            None
        };
        (removed_sub, removed_vec)
    });
    drop(removed_sub);
    drop(removed_vec);
}

/// Visit every distinct `epoll_id` currently subscribed to `key`, invoking
/// `f(epoll_id, upgraded_instance)` strictly OUTSIDE `EPOLL_SUBSCRIBERS` lock
/// and with interrupts enabled (#442 `kc-events-tty-4`).
///
/// Uses fixed 64-entry stack chunks and an ascending `epoll_id` cursor:
/// - O(1) zero-lock return when `key` has no subscribers (the common `close()` path).
/// - Zero heap allocation even when >64 epoll instances watch the same `WaitKey`.
/// - Skips already-dropped weak instances without touching `EPOLL_TABLE`.
pub fn for_each_subscribed_epoll(
    key: WaitKey,
    mut f: impl FnMut(u64, Option<alloc::sync::Arc<crate::epoll::EpollInstance>>),
) {
    if ACTIVE_EPOLL_SUBS.load(Ordering::Acquire) == 0 {
        return;
    }

    const CHUNK: usize = 64;
    let mut cursor: Option<u64> = None;

    loop {
        let mut batch: [(
            u64,
            Option<alloc::sync::Arc<crate::epoll::EpollInstance>>,
            bool,
        ); CHUNK] = [const { (0, None, false) }; CHUNK];
        let mut n = 0usize;
        let mut more = false;

        with_irq_disabled(|| {
            let table = EPOLL_SUBSCRIBERS.read();
            let Some(slice) = table.get_slice(&key) else {
                return;
            };
            // Step 1: Select the <= CHUNK smallest distinct epoll_ids strictly
            // greater than `cursor` using plain integers so no `Arc` is ever
            // dropped under `EPOLL_SUBSCRIBERS.read()` or with IRQs disabled.
            let mut selected: [(u64, usize); CHUNK] = [(0, 0); CHUNK];
            for (slice_idx, s) in slice.iter().enumerate() {
                if let Some(prev) = cursor {
                    if s.epoll_id <= prev {
                        continue;
                    }
                }
                match selected[..n].binary_search_by_key(&s.epoll_id, |e| e.0) {
                    Ok(_) => continue,
                    Err(ins) => {
                        if n < CHUNK {
                            for j in (ins..n).rev() {
                                selected[j + 1] = selected[j];
                            }
                            selected[ins] = (s.epoll_id, slice_idx);
                            n += 1;
                        } else {
                            more = true;
                            if ins < CHUNK {
                                for j in (ins..CHUNK - 1).rev() {
                                    selected[j + 1] = selected[j];
                                }
                                selected[ins] = (s.epoll_id, slice_idx);
                            }
                        }
                    }
                }
            }
            // Step 2: Upgrade weak handles only for the final selected winners.
            for i in 0..n {
                let (ep_id, slice_idx) = selected[i];
                let s = &slice[slice_idx];
                let ep = if s.has_weak { s.ep.upgrade() } else { None };
                batch[i] = (ep_id, ep, s.has_weak);
            }
        });

        if n == 0 {
            break;
        }
        let last_id = batch[n - 1].0;
        for slot in &mut batch[..n] {
            let ep_id = slot.0;
            let ep = slot.1.take();
            let has_weak = slot.2;
            if has_weak && ep.is_none() {
                // Instance already dropped; cannot hold live watches.
                continue;
            }
            f(ep_id, ep);
        }
        if !more {
            break;
        }
        cursor = Some(last_id);
    }
}

// ============================================================================
// Unified Event Notification Entry Point
// ============================================================================

/// Lock-free hint indicating whether any `poll`/`select` waiter, `epoll`
/// subscriber, or armed `io_uring` async poll is currently active across the kernel.
///
/// Uses a `SeqCst` fence so a producer's prior `Release` state publication cannot
/// reorder past the `ACTIVE_*` loads on x86-64 TSO (Dekker pair with
/// `PollWaitGuard::try_acquire` / `subscribe_epoll` / `inc_active_io_uring_polls`).
#[inline]
pub fn has_active_watchers() -> bool {
    core::sync::atomic::fence(Ordering::SeqCst);
    ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) != 0
        || ACTIVE_EPOLL_SUBS.load(Ordering::SeqCst) != 0
        || ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0
}

/// Returns true when at least one `poll`/`select` or `io_uring` async-poll
/// waiter is active (used by `epoll_ctl(ADD/MOD)` to wake `poll(epfd)` callers
/// even when no epoll-in-epoll nesting is present).
#[inline]
pub fn has_active_poll_or_uring_waiters() -> bool {
    core::sync::atomic::fence(Ordering::SeqCst);
    ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) != 0
        || ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0
}

/// Notify all event-driven `poll`/`select` waiters, `epoll` instances, and armed
/// `io_uring` async poll requests watching `key` that a readiness state
/// transition occurred.
///
/// MUST be called in process/softirq context (NOT from hard IRQ handlers;
/// hard ISRs use [`bump_wait_key_epoch_irq`] + deferred drain).
///
/// Acquires zero locks and performs zero shared writes when no `poll`/`select`,
/// `epoll`, or `io_uring` poll waiters are active.
#[inline]
pub fn has_active_waiters() -> bool {
    has_active_watchers()
}

pub fn notify_wait_key(key: WaitKey) {
    notify_wait_key_inner(key, true);
}

/// Variant of [`notify_wait_key`] that skips invoking `IO_URING_WAIT_KEY_HOOK`
/// (used by internal `io_uring` fallback wake paths to prevent hook recursion).
pub fn notify_wait_key_direct(key: WaitKey) {
    notify_wait_key_inner(key, false);
}

fn notify_wait_key_inner(key: WaitKey, invoke_uring_hook: bool) {
    // Advance the lock-free epoch FIRST with a SeqCst RMW so:
    // 1. EPOLLET / poll scans always observe a monotonic edge transition, and
    // 2. The SeqCst RMW establishes a full Dekker barrier between the producer's
    //    prior state publication and the `ACTIVE_*` waiter-count loads below.
    let _ = bump_wait_key_epoch_irq(key);

    let poll_active = ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) != 0;
    let epoll_active = ACTIVE_EPOLL_SUBS.load(Ordering::SeqCst) != 0;
    let uring_active = invoke_uring_hook && ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0;
    if !poll_active && !epoll_active && !uring_active {
        return;
    }

    // 1. Wake any matching event-driven poll/select slots (outside lock!).
    if poll_active {
        wake_poll_slots_for(key);
    }

    // 1b. Dispatch async io_uring POLL_ADD readiness recheck (strictly outside
    //     any WaitKey or file lock; hook enqueues a deduplicated work item).
    if uring_active {
        let raw = IO_URING_WAIT_KEY_HOOK.load(Ordering::Acquire);
        if raw != 0 {
            // SAFETY: `raw` was published by `register_io_uring_wait_key_hook` from a `fn(WaitKey)`.
            let hook: fn(WaitKey) = unsafe { core::mem::transmute(raw) };
            hook(key);
        }
    }

    // 2. Wake matching epoll instances (plus nested parent epolls up to depth 5).
    if !epoll_active {
        return;
    }

    // Fast path (99%+ of events): no nested epoll subscriptions exist AND no
    // poll/select waiter is active.
    if NESTED_EPOLL_SUBS.load(Ordering::SeqCst) == 0 && !poll_active {
        // Dekker SeqCst check: `bump_wait_key_epoch_irq` above already ran with
        // `SeqCst` after the target state mutation. If zero tasks are armed in
        // `epoll_wait`, no `notify_seq` wake is needed (EPOLLET edge transitions
        // are already visible via `WAIT_KEY_EPOCHS`).
        if ACTIVE_EPOLL_WAITERS.load(Ordering::SeqCst) == 0
            && !UNSCOPED_EPOLL_SCAN.load(Ordering::Acquire)
        {
            return;
        }
        const FAST_SUB_CAP: usize = 8;
        struct FastSub {
            epoll_id: u64,
            exclusive: bool,
            ep: Option<alloc::sync::Arc<crate::epoll::EpollInstance>>,
            has_weak: bool,
        }
        let mut fast_subs: [Option<FastSub>; FAST_SUB_CAP] = [const { None }; FAST_SUB_CAP];
        let mut fast_len = 0usize;
        let mut overflow = false;

        with_irq_disabled(|| {
            let table = EPOLL_SUBSCRIBERS.read();
            if let Some(slice) = table.get_slice(&key) {
                if slice.len() > FAST_SUB_CAP {
                    overflow = true;
                } else {
                    for s in slice {
                        fast_subs[fast_len] = Some(FastSub {
                            epoll_id: s.epoll_id,
                            exclusive: s.exclusive,
                            ep: if s.has_weak { s.ep.upgrade() } else { None },
                            has_weak: s.has_weak,
                        });
                        fast_len += 1;
                    }
                }
            }
        });

        if !overflow {
            let mut exclusive_woken = false;
            for slot in &mut fast_subs[..fast_len] {
                if let Some(sub) = slot.take() {
                    if sub.exclusive && exclusive_woken {
                        continue;
                    }
                    let woke_waiter = if let Some(ref ep) = sub.ep {
                        crate::epoll::notify_epoll_instance_ref(ep, sub.exclusive)
                    } else if !sub.has_weak {
                        crate::epoll::notify_epoll_instance(sub.epoll_id, sub.exclusive)
                    } else {
                        false
                    };
                    if sub.exclusive && woke_waiter {
                        exclusive_woken = true;
                    }
                    let _ = bump_wait_key_epoch_irq(WaitKey::Epoll(sub.epoll_id));
                }
            }
            return;
        }
    }

    notify_wait_key_nested_slow(key);
}

/// Compact stack-backed ID set that spills to `AdmittedVec` only when nested
/// epoll fan-out exceeds 16 instances, keeping `notify_wait_key_nested_slow`'s
/// stack frame under ~600 bytes (down from 3.3 KiB).
enum SmallEpollIdSet {
    Stack { ids: [u64; 16], len: usize },
    Heap(AdmittedVec<u64>),
}

impl SmallEpollIdSet {
    #[inline]
    fn new() -> Self {
        Self::Stack {
            ids: [0u64; 16],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Stack { ids, len } => &ids[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn push_unique(&mut self, id: u64) {
        if self.as_slice().contains(&id) {
            return;
        }
        match self {
            Self::Stack { ids, len } => {
                if *len < ids.len() {
                    ids[*len] = id;
                    *len += 1;
                    return;
                }
                let mut heap = AdmittedVec::new(HeapClass::BlockingIo);
                if heap.try_reserve(ids.len() * 2).is_err() {
                    return;
                }
                for &existing in ids.iter() {
                    if heap.try_push(existing).is_err() {
                        return;
                    }
                }
                if heap.try_push(id).is_err() {
                    return;
                }
                *self = Self::Heap(heap);
            }
            Self::Heap(v) => {
                let _ = v.try_push(id);
            }
        }
    }
}

#[inline(never)]
fn notify_wait_key_nested_slow(key: WaitKey) {
    const SUB_CHUNK: usize = 16;
    let mut frontier = SmallEpollIdSet::new();

    for depth in 0..=EPOLL_MAX_WAKE_DEPTH {
        let count = if depth == 0 { 1 } else { frontier.len() };
        if count == 0 {
            break;
        }
        let mut next = SmallEpollIdSet::new();

        for idx in 0..count {
            let cur_key = if depth == 0 {
                key
            } else {
                WaitKey::Epoll(frontier.as_slice()[idx])
            };
            let mut exclusive_woken = false;
            let mut offset = 0usize;
            loop {
                let mut sub_ids = [0u64; SUB_CHUNK];
                let mut sub_excl = [false; SUB_CHUNK];
                let mut sub_len = 0usize;
                let mut more = false;

                with_irq_disabled(|| {
                    let table = EPOLL_SUBSCRIBERS.read();
                    if let Some(slice) = table.get_slice(&cur_key) {
                        if offset < slice.len() {
                            for s in &slice[offset..] {
                                if sub_len < SUB_CHUNK {
                                    sub_ids[sub_len] = s.epoll_id;
                                    sub_excl[sub_len] = s.exclusive;
                                    sub_len += 1;
                                } else {
                                    more = true;
                                    break;
                                }
                            }
                        }
                    }
                });

                for i in 0..sub_len {
                    let epoll_id = sub_ids[i];
                    let exclusive = sub_excl[i];
                    if exclusive && exclusive_woken {
                        // EPOLLEXCLUSIVE: once one exclusive epoll with a blocked
                        // waiter has been woken, do not wake additional exclusive
                        // epolls for the same event (still mark non-exclusive ones).
                        continue;
                    }
                    let woke_waiter = crate::epoll::notify_epoll_instance(epoll_id, exclusive);
                    if exclusive && woke_waiter {
                        exclusive_woken = true;
                    }
                    // Propagate readiness up to poll/select or outer epoll watching
                    // this inner epoll fd!
                    let ep_key = WaitKey::Epoll(epoll_id);
                    let _ = bump_wait_key_epoch_irq(ep_key);
                    wake_poll_slots_for(ep_key);
                    next.push_unique(epoll_id);
                }

                if !more {
                    break;
                }
                offset += sub_len;
            }
        }

        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
}

const POLL_WAIT_POOL_WORDS: usize = POLL_WAIT_POOL_SIZE / 64;
const _: () = assert!(POLL_WAIT_POOL_SIZE % 64 == 0 && POLL_WAIT_POOL_WORDS > 0);

#[inline]
fn wake_poll_slots_for(key: WaitKey) {
    if ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) == 0 {
        return;
    }
    let mut masks = [0u64; POLL_WAIT_POOL_WORDS];
    with_irq_disabled(|| {
        let meta = POLL_SLOTS_META.lock();
        for (idx, entry) in meta.iter().enumerate() {
            if entry.matches(key) {
                masks[idx / 64] |= 1u64 << (idx % 64);
            }
        }
    });
    for (word_idx, mut mask) in masks.into_iter().enumerate() {
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            POLL_WAIT_QUEUES[word_idx * 64 + bit].wake_all();
        }
    }
}

#[inline]
fn try_wake_poll_slots_for(key: WaitKey) -> bool {
    if ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) == 0 {
        return true;
    }
    let mut masks = [0u64; POLL_WAIT_POOL_WORDS];
    let ok = with_irq_disabled(|| {
        let Some(meta) = POLL_SLOTS_META.try_lock() else {
            return false;
        };
        for (idx, entry) in meta.iter().enumerate() {
            if entry.matches(key) {
                masks[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        true
    });
    if !ok {
        return false;
    }
    for (word_idx, mut mask) in masks.into_iter().enumerate() {
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            POLL_WAIT_QUEUES[word_idx * 64 + bit].wake_all();
        }
    }
    true
}

/// Non-blocking, IRQ-safe best-effort variant of [`notify_wait_key`] for
/// deferred wake drains (e.g., `drain_deferred_stdin_wakes` called from
/// `reschedule_if_needed`). Propagates wakes up to `EPOLL_MAX_WAKE_DEPTH`
/// nested epoll layers and `poll(ep)` slots without spinning; returns `false`
/// if any hub lock was contended so the caller can re-arm its deferred flag.
pub fn try_notify_wait_key(key: WaitKey) -> bool {
    let _ = bump_wait_key_epoch_irq(key);

    if !try_wake_poll_slots_for(key) {
        return false;
    }

    if ACTIVE_EPOLL_SUBS.load(Ordering::SeqCst) == 0 {
        return true;
    }

    if NESTED_EPOLL_SUBS.load(Ordering::SeqCst) == 0
        && ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) == 0
    {
        const FAST_SUB_CAP: usize = 8;
        let mut fast_ids = [0u64; FAST_SUB_CAP];
        let mut fast_excl = [false; FAST_SUB_CAP];
        let mut fast_len = 0usize;
        let mut overflow = false;
        let ok = with_irq_disabled(|| {
            let Some(table) = EPOLL_SUBSCRIBERS.try_read() else {
                return false;
            };
            if let Some(slice) = table.get_slice(&key) {
                if slice.len() > FAST_SUB_CAP {
                    overflow = true;
                } else {
                    for s in slice {
                        fast_ids[fast_len] = s.epoll_id;
                        fast_excl[fast_len] = s.exclusive;
                        fast_len += 1;
                    }
                }
            }
            true
        });
        if !ok {
            return false;
        }
        if !overflow {
            let mut exclusive_woken = false;
            for i in 0..fast_len {
                let epoll_id = fast_ids[i];
                let exclusive = fast_excl[i];
                if exclusive && exclusive_woken {
                    continue;
                }
                let Some(woke) = crate::epoll::try_notify_epoll_instance(epoll_id, exclusive)
                else {
                    return false;
                };
                if exclusive && woke {
                    exclusive_woken = true;
                }
                let _ = bump_wait_key_epoch_irq(WaitKey::Epoll(epoll_id));
            }
            return true;
        }
    }

    try_notify_wait_key_nested_slow(key)
}

#[inline(never)]
fn try_notify_wait_key_nested_slow(key: WaitKey) -> bool {
    const SUB_CHUNK: usize = 16;
    const TRY_FRONTIER_CAP: usize = 32;
    let mut frontier_ids = [0u64; TRY_FRONTIER_CAP];
    let mut frontier_len = 0usize;

    for depth in 0..=EPOLL_MAX_WAKE_DEPTH {
        let count = if depth == 0 { 1 } else { frontier_len };
        if count == 0 {
            break;
        }
        let mut next_ids = [0u64; TRY_FRONTIER_CAP];
        let mut next_len = 0usize;
        let track_nested =
            depth < EPOLL_MAX_WAKE_DEPTH && NESTED_EPOLL_SUBS.load(Ordering::SeqCst) > 0;

        for idx in 0..count {
            let cur_key = if depth == 0 {
                key
            } else {
                WaitKey::Epoll(frontier_ids[idx])
            };
            let mut exclusive_woken = false;
            let mut offset = 0usize;
            loop {
                let mut sub_ids = [0u64; SUB_CHUNK];
                let mut sub_excl = [false; SUB_CHUNK];
                let mut sub_has_parent = [false; SUB_CHUNK];
                let mut sub_len = 0usize;
                let mut more = false;

                let ok = with_irq_disabled(|| {
                    let Some(table) = EPOLL_SUBSCRIBERS.try_read() else {
                        return false;
                    };
                    if let Some(slice) = table.get_slice(&cur_key) {
                        if offset < slice.len() {
                            for s in &slice[offset..] {
                                if sub_len < SUB_CHUNK {
                                    sub_ids[sub_len] = s.epoll_id;
                                    sub_excl[sub_len] = s.exclusive;
                                    sub_has_parent[sub_len] = track_nested
                                        && table.get_slice(&WaitKey::Epoll(s.epoll_id)).is_some();
                                    sub_len += 1;
                                } else {
                                    more = true;
                                    break;
                                }
                            }
                        }
                    }
                    true
                });
                if !ok {
                    return false;
                }

                for i in 0..sub_len {
                    let epoll_id = sub_ids[i];
                    let exclusive = sub_excl[i];
                    if exclusive && exclusive_woken {
                        continue;
                    }
                    let Some(woke) = crate::epoll::try_notify_epoll_instance(epoll_id, exclusive)
                    else {
                        return false;
                    };
                    if exclusive && woke {
                        exclusive_woken = true;
                    }
                    let ep_key = WaitKey::Epoll(epoll_id);
                    let _ = bump_wait_key_epoch_irq(ep_key);
                    if !try_wake_poll_slots_for(ep_key) {
                        return false;
                    }
                    if sub_has_parent[i]
                        && next_len < TRY_FRONTIER_CAP
                        && !next_ids[..next_len].contains(&epoll_id)
                    {
                        next_ids[next_len] = epoll_id;
                        next_len += 1;
                    }
                }

                if !more {
                    break;
                }
                offset += sub_len;
            }
        }

        frontier_ids[..next_len].copy_from_slice(&next_ids[..next_len]);
        frontier_len = next_len;
    }
    true
}

// ============================================================================
// Hosted Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_key_epoch_and_poll_slot_wake_lifecycle() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::Pipe(0x4242_0001);
        let e0 = current_epoch(key);

        let guard = PollWaitGuard::try_acquire(&[key]).expect("acquire poll slot");
        guard.prepare_scan();

        // Notify fires -> bumps epoch and increments slot wakeup_count.
        notify_wait_key(key);
        assert!(current_epoch(key) > e0);
        // Without scheduler hooks in hosted tests, wait_with_timeout(Some(1))
        // immediately consumes the pending wakeup token and returns Woken!
        assert_eq!(
            guard.wait_with_timeout(Some(1_000_000)),
            net::WaitOutcome::Woken
        );
        drop(guard);
    }

    #[test]
    fn wait_key_epoll_subscribe_unsubscribe_refcount() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::UnixSocket(0x4242_0002);
        subscribe_epoll(key, 777, false).expect("sub 1");
        subscribe_epoll(key, 777, false).expect("sub 2 (refcount=2)");
        unsubscribe_epoll(key, 777, false);
        // Still subscribed (refcount=1)
        assert!(EPOLL_SUBSCRIBERS.read().contains_key(&key));
        unsubscribe_epoll(key, 777, false);
        // Fully cleaned up
        assert!(!EPOLL_SUBSCRIBERS.read().contains_key(&key));
    }

    #[test]
    fn wait_key_epoll_subscribe_overflow_and_multi_subscriber_lifecycle() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // Exceed the 32 inline fast slots to exercise Phase 2 pre-allocated
        // overflow path with IF=1, plus multi-subscriber promotion on key 0.
        let count = EPOLL_FAST_SUB_SLOTS + 8;
        let base_id = 0x9900_0000u64;
        for i in 0..count {
            let key = WaitKey::Pipe(base_id + i as u64);
            subscribe_epoll(key, 1000 + i as u64, false).expect("overflow sub");
        }
        let shared_key = WaitKey::Pipe(base_id);
        subscribe_epoll(shared_key, 2000, false).expect("promote fast->overflow");
        subscribe_epoll(shared_key, 2001, true).expect("3rd subscriber in overflow");
        assert!(EPOLL_SUBSCRIBERS.read().contains_key(&shared_key));
        assert!(EPOLL_SUBSCRIBERS
            .read()
            .contains_key(&WaitKey::Pipe(base_id + (count - 1) as u64)));

        unsubscribe_epoll(shared_key, 2001, true);
        unsubscribe_epoll(shared_key, 2000, false);
        for i in 0..count {
            let key = WaitKey::Pipe(base_id + i as u64);
            unsubscribe_epoll(key, 1000 + i as u64, false);
            assert!(!EPOLL_SUBSCRIBERS.read().contains_key(&key));
        }
    }

    #[test]
    fn poll_wait_pool_scales_beyond_64_concurrent_slots_and_releases_cleanly() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        assert!(POLL_WAIT_POOL_SIZE >= 256);
        let mut guards = alloc::vec::Vec::new();
        for i in 0..128u64 {
            let key = WaitKey::Pipe(0x8800_0000 + i);
            let guard = PollWaitGuard::try_acquire(&[key])
                .expect("acquire >64 concurrent event-driven poll slots");
            guard.prepare_scan();
            guards.push((key, guard));
        }
        // Verify the 128th slot receives immediate event-driven notification.
        let (last_key, ref last_guard) = guards[127];
        notify_wait_key(last_key);
        assert_eq!(
            last_guard.wait_with_timeout(Some(1_000_000)),
            net::WaitOutcome::Woken
        );
        drop(guards);
    }

    #[test]
    fn try_notify_wait_key_handles_more_than_32_flat_epoll_subscribers_without_livelock() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::Pipe(0x8810_0001);
        let mut instances = alloc::vec::Vec::new();
        for _ in 0..40 {
            let ep = crate::epoll::create_epoll_instance().expect("create epoll");
            subscribe_epoll(key, ep.id, false).expect("subscribe epoll");
            let seq = ep.begin_scan();
            instances.push((ep, seq));
        }
        // Nest subscriber #40 inside an outer epoll so `NESTED_EPOLL_SUBS > 0`:
        // flat subscribers #1..#39 must NOT crowd subscriber #40 out of the
        // nested wakeup frontier.
        let outer_ep = crate::epoll::create_epoll_instance().expect("create outer epoll");
        let last_inner_id = instances[39].0.id;
        subscribe_epoll(WaitKey::Epoll(last_inner_id), outer_ep.id, false)
            .expect("subscribe outer epoll");
        let outer_seq = outer_ep.begin_scan();

        // Must return `true` (never treat >32 flat subscribers as lock contention)
        // and advance notify_seq on every subscriber including #33..#40 and `outer_ep`.
        assert!(try_notify_wait_key(key));
        for (ep, before_seq) in &instances {
            assert!(
                ep.begin_scan() > *before_seq,
                "epoll {} missed try_notify_wait_key",
                ep.id
            );
        }
        assert!(
            outer_ep.begin_scan() > outer_seq,
            "outer nested epoll missed try_notify_wait_key after 39 flat subscribers"
        );

        unsubscribe_epoll(WaitKey::Epoll(last_inner_id), outer_ep.id, false);
        crate::epoll::close_epoll_instance(outer_ep.id);
        for (ep, _) in instances {
            unsubscribe_epoll(key, ep.id, false);
            crate::epoll::close_epoll_instance(ep.id);
        }
    }

    #[test]
    fn poll_wait_guard_slot_reuse_preserves_fs_shutdown_wakeup_after_drop() {
        extern crate std;
        use core::sync::atomic::AtomicBool;
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let old_key = WaitKey::FsShutdown(0xF500_0001);
        let new_key = WaitKey::FsShutdown(0xF500_0002);

        // Prime a stale wakeup on a slot, then pause `Drop` right between
        // clearing `meta[slot]` and calling `drain_wakeups()`. Because
        // `POLL_SLOTS_META` remains held across `drain_wakeups()`, a competing
        // thread attempting `PollWaitGuard::try_acquire` MUST block until the
        // old guard finishes draining, so it can never reuse the slot early
        // and lose its fresh `FsShutdown` notification.
        let old_guard = PollWaitGuard::try_acquire(&[old_key]).expect("acquire old slot");
        let reused_slot = old_guard.slot;
        old_guard.prepare_scan();
        notify_wait_key_direct(old_key);

        TEST_DROP_PRE_DRAIN_SLOT.store(usize::MAX, Ordering::Release);
        TEST_DROP_PRE_DRAIN_RELEASE.store(false, Ordering::Release);
        TEST_DROP_PRE_DRAIN_ARMED.store(true, Ordering::Release);
        struct ResetHook;
        impl Drop for ResetHook {
            fn drop(&mut self) {
                TEST_DROP_PRE_DRAIN_ARMED.store(false, Ordering::Release);
                TEST_DROP_PRE_DRAIN_RELEASE.store(true, Ordering::Release);
            }
        }
        let _reset = ResetHook;

        let t_drop = std::thread::spawn(move || {
            drop(old_guard);
        });
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut paused_slot = usize::MAX;
        while std::time::Instant::now() < dl {
            let s = TEST_DROP_PRE_DRAIN_SLOT.load(Ordering::Acquire);
            if s != usize::MAX {
                paused_slot = s;
                break;
            }
            std::thread::yield_now();
        }

        let acquired_before_drain = alloc::sync::Arc::new(AtomicBool::new(false));
        let acq_t = alloc::sync::Arc::clone(&acquired_before_drain);
        let t_acq = std::thread::spawn(move || {
            let g = PollWaitGuard::try_acquire(&[new_key]).expect("acquire reused slot");
            acq_t.store(true, Ordering::Release);
            g
        });

        // Give the competing waiter a brief window while `t_drop` is paused
        // strictly before `drain_wakeups()`. It must remain blocked on
        // `POLL_SLOTS_META` rather than reusing `reused_slot` early.
        let mut saw_early_acquire = false;
        for _ in 0..64 {
            if acquired_before_drain.load(Ordering::Acquire) {
                saw_early_acquire = true;
                break;
            }
            std::thread::yield_now();
        }
        let meta_still_locked = POLL_SLOTS_META.try_lock().is_none();

        // Always release `t_drop` and join both threads before asserting.
        TEST_DROP_PRE_DRAIN_RELEASE.store(true, Ordering::Release);
        let drop_res = t_drop.join();
        let acq_res = t_acq.join();
        drop_res.unwrap();
        let new_guard = acq_res.unwrap();

        assert_eq!(paused_slot, reused_slot, "drop must pause on reused slot");
        assert!(
            meta_still_locked,
            "POLL_SLOTS_META must stay locked across drain_wakeups()"
        );
        assert!(
            !saw_early_acquire,
            "competing waiter must not acquire slot before old guard drains wakeups"
        );
        assert_eq!(
            new_guard.slot, reused_slot,
            "must deterministically reuse slot once drop completes"
        );
        assert!(
            !POLL_WAIT_QUEUES[reused_slot].try_consume_wakeup(),
            "old guard drop must drain stale wakeups before releasing slot"
        );

        // Simulate finalization completing between `prepare_scan()` and wait.
        new_guard.prepare_scan();
        notify_wait_key_direct(new_key);
        assert_eq!(
            new_guard.wait_with_timeout(Some(1_000_000)),
            net::WaitOutcome::Woken,
            "FsShutdown notification after prepare_scan must never be lost on reused slot"
        );
    }
}
