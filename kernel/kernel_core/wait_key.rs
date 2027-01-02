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
//!   - `POLL_WAIT_QUEUES` is a fixed `.bss` pool of 256 `PollWaitSlot`s, each
//!     owning its own `const`-initialized `net::WaitQueue` (reusing Nilix's
//!     proven `KernelSocketWaitHooks` blocking, timeout, `EINTR`, and SMP wake
//!     kick machinery with zero dangling stack pointers).
//!   - `EPOLL_SUBSCRIBERS` is a `const`-initialized `AdmittedMap` (zero heap
//!     until the first `epoll_ctl(ADD)`).
//! - **Empty poll buckets**: a lock-free waiter count lets notifications
//!   skip all poll locks when no slot watches the key's bucket.
//! - **Strict lock discipline**: collect bounded snapshots with IRQs disabled.
//!   Release all poll and subscriber locks before waking queues or locking
//!   any `EpollInstance` / `Process`.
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
    /// Cgroup v2 PSI trigger readiness (`cpu.pressure`, `memory.pressure`, `io.pressure`).
    CgroupPsi(u64),
    /// Per-entry sleepable userspace-blocking VFS mutation serialization wait key.
    VfsUnlockedEntry(u64),
    /// Linux `perf_event_open(2)` FD readiness (sample available or retirement `POLLHUP`).
    PerfEvent(u64),
    /// BPF_MAP_TYPE_RINGBUF readiness, shared by every FD for the same map.
    BpfRingBuf(u64),
    /// Physical console / stdin input readiness.
    ConsoleStdin,
    /// Physical console / stdout-stderr output identity (always writable).
    ConsoleOut,
}

impl WaitKey {
    /// Lossless bijective encoding into `(non_zero_tag, id)` for lock-free
    /// purely-atomic subscription tracking (zero `UnsafeCell`, zero Rust data races).
    #[inline]
    pub const fn encode_tag_id(self) -> (u8, u64) {
        match self {
            Self::Pipe(id) => (1, id),
            Self::InetSocket(id) => (2, id),
            Self::UnixSocket(id) => (3, id),
            Self::Epoll(id) => (4, id),
            Self::ConsoleStdin => (5, 0),
            Self::ConsoleOut => (6, 0),
            Self::Fifo(id) => (7, id),
            Self::EventFd(id) => (8, id),
            Self::TimerFd(id) => (9, id),
            Self::SignalFd(id) => (10, id),
            Self::Flock(id) => (11, id),
            Self::PidFd(id) => (12, id),
            Self::Inotify(id) => (13, id),
            Self::Fanotify(id) => (14, id),
            Self::PosixMq(id) => (15, id),
            Self::NetlinkSocket(id) => (16, id),
            Self::PtyMaster(id) => (17, id),
            Self::PtySlave(id) => (18, id),
            Self::PacketSocket(id) => (19, id),
            Self::TunTap(id) => (20, id),
            Self::PosixLock(id) => (21, id),
            Self::IoUring(id) => (22, id),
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
            Self::VfsUnlockedEntry(id) => (37, id),
            Self::PerfEvent(id) => (38, id),
            Self::FsShutdown(id) => (39, id),
            Self::CgroupPsi(id) => (40, id),
            Self::BpfRingBuf(id) => (41, id),
        }
    }

    /// Reconstruct a [`WaitKey`] from `(tag, id)` produced by [`Self::encode_tag_id`].
    #[inline]
    pub const fn decode_tag_id(tag: u8, id: u64) -> Option<Self> {
        match tag {
            1 => Some(Self::Pipe(id)),
            2 => Some(Self::InetSocket(id)),
            3 => Some(Self::UnixSocket(id)),
            4 => Some(Self::Epoll(id)),
            5 => Some(Self::ConsoleStdin),
            6 => Some(Self::ConsoleOut),
            7 => Some(Self::Fifo(id)),
            8 => Some(Self::EventFd(id)),
            9 => Some(Self::TimerFd(id)),
            10 => Some(Self::SignalFd(id)),
            11 => Some(Self::Flock(id)),
            12 => Some(Self::PidFd(id)),
            13 => Some(Self::Inotify(id)),
            14 => Some(Self::Fanotify(id)),
            15 => Some(Self::PosixMq(id)),
            16 => Some(Self::NetlinkSocket(id)),
            17 => Some(Self::PtyMaster(id)),
            18 => Some(Self::PtySlave(id)),
            19 => Some(Self::PacketSocket(id)),
            20 => Some(Self::TunTap(id)),
            21 => Some(Self::PosixLock(id)),
            22 => Some(Self::IoUring(id)),
            23 => Some(Self::FuseDev(id)),
            24 => Some(Self::FuseReply(id)),
            25 => Some(Self::Evdev(id)),
            26 => Some(Self::Userfaultfd(id)),
            27 => Some(Self::UserfaultPage(id)),
            28 => Some(Self::Vsock(id)),
            29 => Some(Self::SeccompNotif(id)),
            30 => Some(Self::SeccompNotifReply(id)),
            31 => Some(Self::SeccompNotifAddfd(id)),
            32 => Some(Self::Kthread(id)),
            33 => Some(Self::Workqueue(id)),
            34 => Some(Self::DrmClient(id)),
            35 => Some(Self::FilePos(id)),
            36 => Some(Self::DiskMeta(id)),
            37 => Some(Self::VfsUnlockedEntry(id)),
            38 => Some(Self::PerfEvent(id)),
            39 => Some(Self::FsShutdown(id)),
            40 => Some(Self::CgroupPsi(id)),
            41 => Some(Self::BpfRingBuf(id)),
            _ => None,
        }
    }

    /// Fast deterministic hash into the 256-slot epoch table.
    #[inline]
    fn epoch_slot(self) -> usize {
        let (tag_u8, id) = self.encode_tag_id();
        let tag = tag_u8 as u64;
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

/// Read the current monotonic transition epoch for `key`.
/// `WaitKey::Epoll(id)` reads its exact, collision-free per-instance
/// `EpollInstance::watch_epoch` so nested `EPOLLET` watches never observe
/// spurious hash collisions from unrelated wait keys.
#[inline]
pub fn current_epoch(key: WaitKey) -> u64 {
    if let WaitKey::Epoll(ep_id) = key {
        return crate::epoll::epoll_instance_watch_epoch(ep_id);
    }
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

#[cfg(test)]
#[inline]
pub(crate) fn active_epoll_waiters_for_test() -> usize {
    ACTIVE_EPOLL_WAITERS.load(Ordering::SeqCst)
}

#[cfg(test)]
static CONSOLE_STDIN_NOTIFY_COUNT: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn console_stdin_notify_count_for_test() -> usize {
    CONSOLE_STDIN_NOTIFY_COUNT.load(Ordering::Acquire)
}

/// IRQ-safe epoch bump: pure lock-free atomic increment for all non-epoll keys,
/// and non-blocking `EPOLL_TABLE.try_read()` + atomic per-instance `watch_epoch`
/// increment for `WaitKey::Epoll(_)`.
#[inline]
pub fn bump_wait_key_epoch_irq(key: WaitKey) -> u64 {
    if let WaitKey::Epoll(ep_id) = key {
        if let Some(v) = crate::epoll::try_bump_epoll_watch_epoch(ep_id) {
            return v;
        }
        return 0;
    }
    #[cfg(test)]
    if matches!(key, WaitKey::ConsoleStdin) {
        // Test-only exact per-source counter (collision-free vs hashed WAIT_KEY_EPOCHS). lint-fetch-add: allow
        CONSOLE_STDIN_NOTIFY_COUNT.fetch_add(1, Ordering::AcqRel);
    }
    WAIT_KEY_EPOCHS[key.epoch_slot()]
        // Monotonic readiness-transition epoch, never an identity. lint-fetch-add: allow
        .fetch_add(1, Ordering::SeqCst)
        .wrapping_add(1)
}

#[inline]
fn bump_wait_key_epoch_blocking(key: WaitKey) -> u64 {
    if let WaitKey::Epoll(ep_id) = key {
        return crate::epoll::bump_epoll_watch_epoch(ep_id);
    }
    bump_wait_key_epoch_irq(key)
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

const POLL_WAIT_POOL_WORDS: usize = POLL_WAIT_POOL_SIZE / 64;
const _: () = assert!(POLL_WAIT_POOL_SIZE % 64 == 0 && POLL_WAIT_POOL_WORDS > 0);
type PollMask = [u64; POLL_WAIT_POOL_WORDS];

// One bit per bucket in each slot. Even a watch-all registration has a
// fixed cost and every notification needs to consult just one bucket.
const POLL_BUCKETS: usize = u64::BITS as usize;

fn poll_bucket(key: WaitKey) -> usize {
    key.epoch_slot() % POLL_BUCKETS
}

struct PollBucket {
    waiters: AtomicUsize,
    slots: Mutex<PollMask>,
}

static POLL_INDEX: [PollBucket; POLL_BUCKETS] = [const {
    PollBucket {
        waiters: AtomicUsize::new(0),
        slots: Mutex::new([0; POLL_WAIT_POOL_WORDS]),
    }
}; POLL_BUCKETS];

struct PollSlotMeta {
    buckets: u64,
    watch_all: bool,
    key_count: usize,
    keys: [WaitKey; POLL_SLOT_MAX_KEYS],
}

impl PollSlotMeta {
    const fn empty() -> Self {
        Self {
            buckets: 0,
            watch_all: false,
            key_count: 0,
            keys: [WaitKey::ConsoleOut; POLL_SLOT_MAX_KEYS],
        }
    }

    fn from_keys(keys: &[WaitKey]) -> Self {
        let mut entry = Self::empty();
        for &key in keys {
            if entry.keys[..entry.key_count].contains(&key) {
                continue;
            }
            if entry.key_count == POLL_SLOT_MAX_KEYS {
                entry.watch_all = true;
                entry.buckets = u64::MAX;
                break;
            }
            entry.keys[entry.key_count] = key;
            entry.key_count += 1;
            entry.buckets |= 1 << poll_bucket(key);
        }
        entry
    }

    fn matches(&self, key: WaitKey) -> bool {
        self.watch_all || self.keys[..self.key_count].contains(&key)
    }

    // Writers hold the slot lock and at most one bucket lock. Readers
    // snapshot the bucket and release it BEFORE locking any candidate slot.
    // A shared bucket stays published across updates, even on collisions.
    fn install(self, slot: usize) {
        with_irq_disabled(|| {
            let mut entry = POLL_SLOTS_META[slot].lock();
            let mut changed = entry.buckets ^ self.buckets;
            let bit = 1u64 << (slot % 64);
            while changed != 0 {
                let idx = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                let bucket = &POLL_INDEX[idx];
                let mut slots = bucket.slots.lock();
                if self.buckets & (1 << idx) != 0 {
                    slots[slot / 64] |= bit;
                    // At most one membership per pool slot. lint-fetch-add: allow
                    bucket.waiters.fetch_add(1, Ordering::SeqCst);
                } else {
                    slots[slot / 64] &= !bit;
                    let prev = bucket.waiters.fetch_sub(1, Ordering::SeqCst);
                    debug_assert!(prev > 0);
                }
            }
            *entry = self;
        });
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_WAIT_QUEUE: net::WaitQueue = net::WaitQueue::new_const();

// Queue addresses remain valid after dropping the locks, even on slot reuse.
static POLL_WAIT_QUEUES: [net::WaitQueue; POLL_WAIT_POOL_SIZE] =
    [EMPTY_WAIT_QUEUE; POLL_WAIT_POOL_SIZE];
static POLL_SLOTS_META: [Mutex<PollSlotMeta>; POLL_WAIT_POOL_SIZE] =
    [const { Mutex::new(PollSlotMeta::empty()) }; POLL_WAIT_POOL_SIZE];
static FREE_POLL_SLOTS: Mutex<PollMask> = Mutex::new([u64::MAX; POLL_WAIT_POOL_WORDS]);

static ACTIVE_POLL_WAITERS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_IO_URING_POLLS: AtomicUsize = AtomicUsize::new(0);
static IO_URING_WAIT_KEY_HOOK: AtomicUsize = AtomicUsize::new(0);
static IO_URING_DEFERRED_WAIT_KEY_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the global `io_uring` async-poll notification callback invoked by
/// [`notify_wait_key`] whenever at least one async `IORING_OP_POLL_ADD` is armed.
/// The second `u64` argument carries the originating publication-time cutoff
/// (`0` when ordinary/untagged so unfiltered behavior is preserved).
#[inline]
pub fn register_io_uring_wait_key_hook(hook: fn(WaitKey, u64)) {
    IO_URING_WAIT_KEY_HOOK.store(hook as usize, Ordering::Release);
}

/// Register the lock-free, softirq-safe `io_uring` deferred notification
/// callback invoked whenever a direct or derived `WaitKey` wake must defer
/// `Arc<IoUringState>` lookup/drop to process context. The second `bool`
/// argument is `epoll_latched`: `true` when `EpollInstance::uring_deferred_cutoff`
/// was already latched (or the key is non-epoll), and `false` if a direct softirq
/// `WaitKey::Epoll` hit `EPOLL_TABLE` contention so the consumer must still
/// dispatch the queued ID rather than discarding it. The third `u64` argument
/// carries the originating source publication cutoff (`0` when synchronous/untagged).
#[inline]
pub fn register_io_uring_deferred_wait_key_hook(hook: fn(WaitKey, bool, u64)) {
    IO_URING_DEFERRED_WAIT_KEY_HOOK.store(hook as usize, Ordering::Release);
}

/// True iff the current CPU is in sleepable process context where synchronous
/// `io_uring` wait-key delivery (`Weak<IoUringState>::upgrade()` and potential
/// final `Arc<IoUringState>` drop -> `kthread_stop()`) is legal.
///
/// Any hard-IRQ, softirq, `local_bh_disable()`, or IRQ-off context MUST route
/// both direct and derived `io_uring` notifications to the lock-free deferred
/// hook so final `IoUringState` destruction never runs inside softirq/IRQ.
#[inline]
pub(crate) fn can_run_sync_io_uring_hook() -> bool {
    if crate::softirq::in_softirq() || cpu_local::current_cpu().in_irq() {
        return false;
    }
    #[cfg(all(target_os = "none", target_arch = "x86_64"))]
    {
        x86_64::instructions::interrupts::are_enabled()
    }
    #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
    {
        true
    }
}

#[inline]
fn dispatch_io_uring_wait_key_hook<const TRY: bool>(key: WaitKey, origin_cutoff: u64) {
    dispatch_io_uring_wait_key_hook_with_ep::<TRY>(key, None, origin_cutoff);
}

#[inline]
fn dispatch_io_uring_wait_key_hook_with_ep<const TRY: bool>(
    key: WaitKey,
    pinned_ep: Option<&crate::epoll::EpollInstance>,
    origin_cutoff: u64,
) {
    if ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) == 0 {
        return;
    }
    let use_deferred = TRY || !can_run_sync_io_uring_hook();
    if use_deferred {
        let pub_cutoff = if origin_cutoff != 0 {
            origin_cutoff
        } else {
            crate::syscall::uring_security::next_uring_poll_sub_gen()
        };
        let epoll_latched = if let WaitKey::Epoll(ep_id) = key {
            if let Some(ep) = pinned_ep {
                ep.mark_uring_deferred_pending(pub_cutoff);
                true
            } else {
                crate::epoll::try_mark_epoll_uring_deferred_pending(ep_id, pub_cutoff)
            }
        } else {
            true
        };
        let fn_ptr = IO_URING_DEFERRED_WAIT_KEY_HOOK.load(Ordering::Acquire);
        if fn_ptr != 0 {
            let hook: fn(WaitKey, bool, u64) = unsafe { core::mem::transmute(fn_ptr) };
            hook(key, epoll_latched, pub_cutoff);
        }
    } else {
        let fn_ptr = IO_URING_WAIT_KEY_HOOK.load(Ordering::Acquire);
        if fn_ptr != 0 {
            let hook: fn(WaitKey, u64) = unsafe { core::mem::transmute(fn_ptr) };
            hook(key, origin_cutoff);
        }
    }
}

#[inline]
pub fn has_active_io_uring_polls() -> bool {
    ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0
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
    /// all slots are simultaneously occupied (caller falls back to tick wait).
    pub fn try_acquire(keys: &[WaitKey]) -> Option<Self> {
        let slot = with_irq_disabled(|| {
            let mut free = FREE_POLL_SLOTS.lock();
            let word = free.iter().position(|&bits| bits != 0)?;
            let bit = free[word].trailing_zeros() as usize;
            free[word] &= free[word] - 1;
            Some(word * 64 + bit)
        })?;

        PollSlotMeta::from_keys(keys).install(slot);
        // Publish after indexing, paired with has_active_watchers. lint-fetch-add: allow
        ACTIVE_POLL_WAITERS.fetch_add(1, Ordering::SeqCst);
        Some(Self { slot })
    }

    /// Update the set of watched `WaitKey`s in-place (for re-scans when a
    /// sibling thread replaces an FD during a long `poll`/`select`).
    pub fn update_keys(&self, keys: &[WaitKey]) {
        PollSlotMeta::from_keys(keys).install(self.slot);
    }

    /// Clear any stale wakeup tokens BEFORE starting a fresh `poll_scan`.
    /// Any `notify_wait_key` that fires during or after `poll_scan` increments
    /// `wakeup_count` and causes the subsequent [`wait_with_timeout`] to return
    /// immediately (lost-wakeup-free).
    #[inline]
    pub fn prepare_scan(&self) {
        POLL_WAIT_QUEUES[self.slot].drain_wakeups();
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn wake_epoch(&self) -> u64 {
        POLL_WAIT_QUEUES[self.slot].wake_epoch()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn try_consume_wakeup_for_test(&self) -> bool {
        POLL_WAIT_QUEUES[self.slot].try_consume_wakeup()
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
static TEST_DROP_PRE_DRAIN_TARGET_SLOT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(usize::MAX);
#[cfg(test)]
static TEST_DROP_PRE_DRAIN_SLOT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(usize::MAX);
#[cfg(test)]
static TEST_DROP_PRE_DRAIN_RELEASE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

impl Drop for PollWaitGuard {
    fn drop(&mut self) {
        PollSlotMeta::empty().install(self.slot);
        let prev = ACTIVE_POLL_WAITERS.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "ACTIVE_POLL_WAITERS underflow");
        #[cfg(test)]
        if TEST_DROP_PRE_DRAIN_TARGET_SLOT.load(Ordering::Acquire) == self.slot
            && TEST_DROP_PRE_DRAIN_ARMED
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            TEST_DROP_PRE_DRAIN_SLOT.store(self.slot, Ordering::Release);
            while !TEST_DROP_PRE_DRAIN_RELEASE.load(Ordering::Acquire) {
                core::hint::spin_loop();
            }
        }
        // Drain before releasing ownership so we cannot consume a new owner's wake.
        POLL_WAIT_QUEUES[self.slot].drain_wakeups();
        with_irq_disabled(|| {
            FREE_POLL_SLOTS.lock()[self.slot / 64] |= 1 << (self.slot % 64);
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

/// Serializes rare nested-epoll frontier overflow fallback traversals so each
/// overflow pass owns a unique per-depth generation stride without heap allocation.
static NESTED_OVERFLOW_LOCK: Mutex<()> = Mutex::new(());
static NESTED_OVERFLOW_GEN: AtomicU64 = AtomicU64::new(0);

/// Maximum nested epoll wake propagation depth (matches Linux `EP_MAX_NESTS`).
pub const EPOLL_MAX_WAKE_DEPTH: usize = 5;

const OVERFLOW_GEN_STRIDE: u64 = 8;
const _: () = assert!(OVERFLOW_GEN_STRIDE as usize > EPOLL_MAX_WAKE_DEPTH + 1);

#[inline]
fn alloc_overflow_gen_base() -> u64 {
    loop {
        let prev = NESTED_OVERFLOW_GEN.fetch_add(OVERFLOW_GEN_STRIDE, Ordering::Relaxed);
        let base = prev.wrapping_add(1);
        if base != 0 && base <= u64::MAX - OVERFLOW_GEN_STRIDE {
            return base;
        }
    }
}

/// Maintain ascending `(epoll_id, exclusive)` order on `overflow` subscriber
/// vectors in-place (zero allocation) so chunked notification can advance by
/// stable identity cursor rather than a mutable slice index.
#[inline]
fn sort_last_sub(slice: &mut [EpollSub]) {
    let mut i = slice.len().saturating_sub(1);
    while i > 0
        && (slice[i].epoll_id, slice[i].exclusive) < (slice[i - 1].epoll_id, slice[i - 1].exclusive)
    {
        slice.swap(i, i - 1);
        i -= 1;
    }
}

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
                sort_last_sub(vec.as_mut_slice());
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
                    sort_last_sub(vec.as_mut_slice());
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
                    if vec.try_push(new_sub).is_ok() {
                        sort_last_sub(vec.as_mut_slice());
                        true
                    } else {
                        false
                    }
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
                        sort_last_sub(replacement.as_mut_slice());
                        core::mem::swap(vec, &mut replacement);
                        unused_vec = Some(replacement);
                        true
                    } else {
                        unused_vec = Some(replacement);
                        false
                    }
                } else if vec.try_push(new_sub).is_ok() {
                    sort_last_sub(vec.as_mut_slice());
                    true
                } else {
                    false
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
    notify_wait_key_inner(key, true, true, 0);
}

/// Blocking notification variant carrying a monotonic `notif_id` so eager
/// nested `EPOLLET` parent scans that already observed `notif_id` via
/// `OwnedPollProbe::latest_notif_id()` never receive a duplicate `watch_epoch`
/// advance when process-context retirement notification completes.
pub(crate) fn notify_wait_key_dedup(key: WaitKey, notif_id: u64) {
    notify_wait_key_inner(key, true, true, notif_id);
}

/// Blocking notification variant for callers (such as `epoll_ctl(ADD/MOD)`)
/// that ALREADY published `key`'s readiness epoch via `notify_epoll_instance_ref`
/// so nested `EPOLLET` observers never see a synthetic second epoch increment,
/// while preserving full poll, nested epoll, and `io_uring` propagation.
pub(crate) fn notify_wait_key_no_epoch(key: WaitKey) {
    notify_wait_key_inner(key, true, false, 0);
}

/// Variant of [`notify_wait_key`] that skips invoking `IO_URING_WAIT_KEY_HOOK`
/// (used by internal `io_uring` fallback wake paths to prevent hook recursion).
pub fn notify_wait_key_direct(key: WaitKey) {
    notify_wait_key_inner(key, false, true, 0);
}

fn notify_wait_key_inner(key: WaitKey, invoke_uring_hook: bool, bump_epoch: bool, notif_id: u64) {
    // Advance the lock-free epoch FIRST with a SeqCst RMW (or establish an
    // equivalent SeqCst fence when the caller already advanced the exact epoch)
    // so:
    // 1. EPOLLET / poll scans always observe a monotonic edge transition, and
    // 2. The SeqCst barrier pairs with the `ACTIVE_*` waiter-count loads below.
    if bump_epoch {
        let _ = bump_wait_key_epoch_blocking(key);
    } else {
        core::sync::atomic::fence(Ordering::SeqCst);
    }

    let poll_active = ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) != 0;
    let epoll_active = ACTIVE_EPOLL_SUBS.load(Ordering::SeqCst) != 0;
    let uring_active = invoke_uring_hook && ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0;
    if !poll_active && !epoll_active && !uring_active {
        return;
    }

    // 1. Wake any matching event-driven poll/select slots (outside lock!).
    if poll_active {
        wake_poll_slots_for::<false>(key);
    }

    // 1b. Dispatch async io_uring POLL_ADD readiness recheck (strictly outside
    //     any WaitKey or file lock; routes to the lock-free deferred hook when
    //     called from softirq/BH/hard-IRQ context so final `IoUringState` drop
    //     never executes inside softirq/IRQ).
    if uring_active {
        dispatch_io_uring_wait_key_hook::<false>(key, notif_id);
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
        // `epoll_wait` AND no `io_uring` polls are active (or hook suppressed),
        // no `notify_seq` / derived-`io_uring` wake is needed.
        if ACTIVE_EPOLL_WAITERS.load(Ordering::SeqCst) == 0
            && !UNSCOPED_EPOLL_SCAN.load(Ordering::Acquire)
            && !uring_active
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
                    let source_key = if notif_id != 0 {
                        key.encode_tag_id()
                    } else {
                        (0, 0)
                    };
                    let (woke_waiter, pinned_ep) = if let Some(ep) = sub.ep {
                        let (w, _) = crate::epoll::notify_epoll_instance_ref_dedup(
                            &ep,
                            sub.exclusive,
                            source_key,
                            notif_id,
                        );
                        (w, Some(ep))
                    } else if !sub.has_weak {
                        let (ep_opt, w, _) = crate::epoll::notify_epoll_instance_dedup_with_ref(
                            sub.epoll_id,
                            sub.exclusive,
                            source_key,
                            notif_id,
                        );
                        (w, ep_opt)
                    } else {
                        (false, None)
                    };
                    if sub.exclusive && woke_waiter {
                        exclusive_woken = true;
                    }
                    let ep_key = WaitKey::Epoll(sub.epoll_id);
                    // `notify_epoll_instance_ref_dedup` / `notify_epoll_instance_dedup_with_ref`
                    // already advanced `ep.watch_epoch` once on first delivery.
                    if invoke_uring_hook {
                        let should_dispatch = pinned_ep.as_deref().map_or(true, |ep| {
                            ep.claim_uring_dedup_inner::<false>(source_key, notif_id)
                                .unwrap_or(true)
                        });
                        if should_dispatch {
                            dispatch_io_uring_wait_key_hook_with_ep::<false>(
                                ep_key,
                                pinned_ep.as_deref(),
                                notif_id,
                            );
                        }
                    }
                }
            }
            return;
        }
    }

    let source_key = if notif_id != 0 {
        key.encode_tag_id()
    } else {
        (0, 0)
    };
    if invoke_uring_hook {
        notify_wait_key_nested_slow::<false, true, 16>(key, source_key, notif_id);
    } else {
        notify_wait_key_nested_slow::<false, false, 16>(key, source_key, notif_id);
    }
}

const TRY_FRONTIER_CAP: usize = 32;
const SUB_CHUNK: usize = 16;

/// Blocking notifications may spill to admitted storage. Deferred wakes
/// never allocate, even on overflow.
enum SmallEpollIdSet<const N: usize> {
    Stack { ids: [u64; N], len: usize },
    Heap(AdmittedVec<u64>),
}

impl<const N: usize> SmallEpollIdSet<N> {
    fn new() -> Self {
        Self::Stack {
            ids: [0; N],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Stack { ids, len } => &ids[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn push_unique<const TRY: bool>(&mut self, id: u64) -> Result<(), ()> {
        if self.as_slice().contains(&id) {
            return Ok(());
        }
        match self {
            Self::Stack { ids, len } if *len < N => {
                ids[*len] = id;
                *len += 1;
                Ok(())
            }
            Self::Stack { .. } if TRY => Err(()),
            Self::Stack { ids, .. } => {
                let mut heap = AdmittedVec::new(HeapClass::BlockingIo);
                let capacity = N * 2;
                #[cfg(test)]
                let capacity = if FAIL_FRONTIER_RESERVE.replace(false) {
                    // Force admission to reject the byte size before allocation.
                    usize::MAX
                } else {
                    capacity
                };
                heap.try_reserve(capacity).map_err(|_| ())?;
                heap.try_extend_from_slice(ids).map_err(|_| ())?;
                heap.try_push(id).map_err(|_| ())?;
                *self = Self::Heap(heap);
                Ok(())
            }
            Self::Heap(v) => v.try_push(id).map_err(|_| ()),
        }
    }
}

#[inline]
fn read_subscribers<const TRY: bool, R>(f: impl FnOnce(&EpollSubTable) -> R) -> Option<R> {
    with_irq_disabled(|| {
        let table = if TRY {
            EPOLL_SUBSCRIBERS.try_read()?
        } else {
            EPOLL_SUBSCRIBERS.read()
        };
        Some(f(&table))
    })
}

#[inline(never)]
fn notify_subscribers<const TRY: bool, const CALL_IO_URING: bool>(
    key: WaitKey,
    track_nested: bool,
    source_key: (u8, u64),
    notif_id: u64,
    mut enqueue: impl FnMut(u64) -> bool,
) -> bool {
    let mut exclusive_woken = false;
    let mut after: Option<(u64, bool)> = None;
    loop {
        let mut batch = [(0u64, false, false); SUB_CHUNK];
        let Some((len, more)) = read_subscribers::<TRY, _>(|table| {
            let subs = table.get_slice(&key).unwrap_or_default();
            let start = match after {
                None => 0,
                Some(cursor) => subs.partition_point(|s| (s.epoll_id, s.exclusive) <= cursor),
            };
            let remaining = &subs[start..];
            for (dest, sub) in batch.iter_mut().zip(remaining) {
                let has_parent =
                    track_nested && table.get_slice(&WaitKey::Epoll(sub.epoll_id)).is_some();
                *dest = (sub.epoll_id, sub.exclusive, has_parent);
            }
            (remaining.len().min(SUB_CHUNK), remaining.len() > SUB_CHUNK)
        }) else {
            return false;
        };

        for &(id, exclusive, has_parent) in &batch[..len] {
            if exclusive && exclusive_woken {
                continue;
            }
            let (ep_opt, woke, first_epoch_delivery) = if TRY {
                let Some(res) = crate::epoll::try_notify_epoll_instance_dedup(
                    id, exclusive, source_key, notif_id,
                ) else {
                    return false;
                };
                res
            } else {
                crate::epoll::notify_epoll_instance_dedup_with_ref(
                    id, exclusive, source_key, notif_id,
                )
            };
            exclusive_woken |= exclusive && woke;
            let ep_key = WaitKey::Epoll(id);
            if first_epoch_delivery {
                // `try_notify_epoll_instance_dedup` / `notify_epoll_instance_dedup_with_ref`
                // already advanced `ep.watch_epoch` once on first delivery.
                #[cfg(test)]
                TEST_NOTIFY_ORDER.with(|log| {
                    if let Some(ref mut v) = *log.borrow_mut() {
                        v.push(id);
                    }
                });
            }
            // Dispatch derived `io_uring` notification BEFORE fallible
            // `wake_poll_slots_for::<TRY>(ep_key)` using the already-pinned
            // `Arc<EpollInstance>`, applying per-source `(source_key, notif_id)`
            // deduplication in BOTH `TRY` and process-context fanout so diamond
            // epoll graphs never trigger duplicate multishot CQEs.
            if CALL_IO_URING {
                if let Some(ref ep) = ep_opt {
                    let Some(should_dispatch) =
                        ep.claim_uring_dedup_inner::<TRY>(source_key, notif_id)
                    else {
                        return false;
                    };
                    if should_dispatch {
                        dispatch_io_uring_wait_key_hook_with_ep::<TRY>(ep_key, Some(ep), notif_id);
                    }
                }
            }
            drop(ep_opt);
            if !wake_poll_slots_for::<TRY>(ep_key) {
                return false;
            }
            if has_parent && !enqueue(id) {
                return false;
            }
        }
        if !more || len == 0 {
            return true;
        }
        let last = batch[len - 1];
        after = Some((last.0, last.1));
    }
}

/// Propagate overflowed nested epoll wakes strictly level-by-level (matching
/// normal BFS frontier order), visiting ONLY reachable descendants marked with
/// `gen_base + depth` on their `EpollInstance::nested_wake_gen[depth & 1]`.
///
/// This guarantees:
/// 1. For every edge `(child -> parent)`, `child`'s epoch advances at depth `d`
///    strictly before `parent` is woken for that edge at depth `d + 1`, even
///    when parent IDs are numerically smaller than child IDs (and in unequal-
///    path-length diamonds, `parent` is woken again after deeper children
///    advance so no `EPOLLET` edge can be missed).
/// 2. Disconnected epoll graphs are never notified and never receive artificial
///    epoch bumps.
/// 3. Zero heap allocation and O(1) visits per epoll per level.
#[inline(never)]
fn notify_marked_nested_levels<const TRY: bool, const CALL_IO_URING: bool>(
    start_depth: usize,
    gen_base: u64,
    source_key: (u8, u64),
    notif_id: u64,
) -> bool {
    for depth in start_depth..=EPOLL_MAX_WAKE_DEPTH {
        let cur_parity = depth & 1;
        let cur_gen = gen_base + depth as u64;
        let next_depth = depth + 1;
        let next_parity = next_depth & 1;
        let next_gen = gen_base + next_depth as u64;
        let track_nested =
            depth < EPOLL_MAX_WAKE_DEPTH && NESTED_EPOLL_SUBS.load(Ordering::SeqCst) > 0;
        let mut any_next = false;
        let mut start = 0u64;
        loop {
            let Some(next_key) = read_subscribers::<TRY, _>(|table| {
                let lower = WaitKey::Epoll(start);
                let upper = WaitKey::Epoll(u64::MAX);
                let inline = table
                    .fast
                    .iter()
                    .flatten()
                    .map(|(key, _)| *key)
                    .filter(|key| (lower..=upper).contains(key));
                let overflow = table
                    .overflow
                    .range(lower..=upper)
                    .next()
                    .map(|(key, _)| *key);
                inline.chain(overflow).min()
            }) else {
                return false;
            };
            let Some(WaitKey::Epoll(id)) = next_key else {
                break;
            };
            let Some(marked) =
                crate::epoll::epoll_has_nested_wake_gen::<TRY>(id, cur_parity, cur_gen)
            else {
                return false;
            };
            if marked {
                if !notify_subscribers::<TRY, CALL_IO_URING>(
                    WaitKey::Epoll(id),
                    track_nested,
                    source_key,
                    notif_id,
                    |parent_id| {
                        let Some(ok) = crate::epoll::mark_epoll_nested_wake_gen::<TRY>(
                            parent_id,
                            next_parity,
                            next_gen,
                        ) else {
                            return false;
                        };
                        if ok {
                            any_next = true;
                        }
                        true
                    },
                ) {
                    return false;
                }
            }
            let Some(next_start) = id.checked_add(1) else {
                break;
            };
            start = next_start;
        }
        if !any_next {
            break;
        }
    }
    true
}

#[inline(never)]
fn notify_wait_key_nested_slow<const TRY: bool, const CALL_IO_URING: bool, const N: usize>(
    key: WaitKey,
    source_key: (u8, u64),
    notif_id: u64,
) -> bool {
    let mut frontier = SmallEpollIdSet::<N>::new();
    for depth in 0..=EPOLL_MAX_WAKE_DEPTH {
        let mut next = SmallEpollIdSet::<N>::new();
        let mut overflow_guard: Option<(spin::MutexGuard<'_, ()>, u64)> = None;
        let track_nested =
            depth < EPOLL_MAX_WAKE_DEPTH && NESTED_EPOLL_SUBS.load(Ordering::SeqCst) > 0;
        let next_depth = depth + 1;
        let next_parity = next_depth & 1;
        let keys = (depth == 0)
            .then_some(key)
            .into_iter()
            .chain(frontier.as_slice().iter().copied().map(WaitKey::Epoll));
        for current in keys {
            if !notify_subscribers::<TRY, CALL_IO_URING>(
                current,
                track_nested,
                source_key,
                notif_id,
                |id| {
                    if let Some((_, gen_base)) = overflow_guard.as_ref() {
                        return crate::epoll::mark_epoll_nested_wake_gen::<TRY>(
                            id,
                            next_parity,
                            *gen_base + next_depth as u64,
                        )
                        .is_some();
                    }
                    if next.push_unique::<TRY>(id).is_ok() {
                        return true;
                    }
                    // Frontier overflow or OOM: acquire the overflow lock outside
                    // subscriber/epoll locks, reserve a unique per-depth generation
                    // stride, mark every already-queued ID plus `id`, and finish
                    // the current level before walking marked levels in strict order.
                    let guard = if TRY {
                        let Some(g) = NESTED_OVERFLOW_LOCK.try_lock() else {
                            return false;
                        };
                        g
                    } else {
                        NESTED_OVERFLOW_LOCK.lock()
                    };
                    let gen_base = alloc_overflow_gen_base();
                    let next_gen = gen_base + next_depth as u64;
                    for &prev_id in next.as_slice() {
                        if crate::epoll::mark_epoll_nested_wake_gen::<TRY>(
                            prev_id,
                            next_parity,
                            next_gen,
                        )
                        .is_none()
                        {
                            return false;
                        }
                    }
                    if crate::epoll::mark_epoll_nested_wake_gen::<TRY>(id, next_parity, next_gen)
                        .is_none()
                    {
                        return false;
                    }
                    overflow_guard = Some((guard, gen_base));
                    true
                },
            ) {
                return false;
            }
        }
        // Finish the entire current level before advancing to `next_depth`.
        // Only lock contention may ask a deferred caller to re-arm.
        if let Some((_guard, gen_base)) = overflow_guard {
            return notify_marked_nested_levels::<TRY, CALL_IO_URING>(
                next_depth, gen_base, source_key, notif_id,
            );
        }
        if next.as_slice().is_empty() {
            break;
        }
        frontier = next;
    }
    true
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
std::thread_local! {
    static POLL_LOCK_ATTEMPTS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static FAIL_FRONTIER_RESERVE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    static TEST_NOTIFY_ORDER: core::cell::RefCell<Option<alloc::vec::Vec<u64>>> =
        const { core::cell::RefCell::new(None) };
}

#[cfg(test)]
#[inline]
pub(crate) fn reset_poll_lock_attempts_for_test() {
    POLL_LOCK_ATTEMPTS.set(0);
}

#[cfg(test)]
#[inline]
pub(crate) fn poll_lock_attempts_for_test() -> usize {
    POLL_LOCK_ATTEMPTS.get()
}

#[inline]
fn poll_notify_lock<T, const TRY: bool>(lock: &Mutex<T>) -> Option<spin::MutexGuard<'_, T>> {
    #[cfg(test)]
    POLL_LOCK_ATTEMPTS.set(POLL_LOCK_ATTEMPTS.get() + 1);
    if TRY {
        lock.try_lock()
    } else {
        Some(lock.lock())
    }
}

#[inline]
fn wake_poll_slots_for<const TRY: bool>(key: WaitKey) -> bool {
    let bucket = &POLL_INDEX[poll_bucket(key)];
    if bucket.waiters.load(Ordering::SeqCst) == 0 {
        return true;
    }

    let matches = with_irq_disabled(|| {
        let mut masks = *poll_notify_lock::<_, TRY>(&bucket.slots)?;
        // The bucket guard is gone. Filter hash collisions under individual
        // slot locks, without touching any slot outside the snapshot.
        for (word, mask) in masks.iter_mut().enumerate() {
            let mut candidates = *mask;
            while candidates != 0 {
                let bit = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                let entry = poll_notify_lock::<_, TRY>(&POLL_SLOTS_META[word * 64 + bit])?;
                if !entry.matches(key) {
                    *mask &= !(1 << bit);
                }
            }
        }
        Some(masks)
    });
    let Some(masks) = matches else {
        return false;
    };
    let mut all_ok = true;
    for (word, mut mask) in masks.into_iter().enumerate() {
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if TRY {
                if !crate::syscall::try_wake_all_socket_waiters(&POLL_WAIT_QUEUES[word * 64 + bit])
                {
                    all_ok = false;
                }
            } else {
                POLL_WAIT_QUEUES[word * 64 + bit].wake_all();
            }
        }
    }
    all_ok
}

/// Non-blocking, IRQ-safe best-effort variant of [`notify_wait_key`] for
/// deferred wake drains. Propagates wakes up to `EPOLL_MAX_WAKE_DEPTH` nested
/// epoll layers and `poll(ep)` slots without spinning; returns `false` if any
/// hub lock was contended so the caller can re-arm its deferred flag. Direct
/// root `io_uring` dispatch runs strictly AFTER fallible poll/epoll delivery
/// succeeds so a contended retry never duplicates a root `io_uring` wake.
pub fn try_notify_wait_key(key: WaitKey) -> bool {
    try_notify_wait_key_inner::<true, true>(key, 0)
}

/// Lock-free, non-blocking direct root `io_uring` notification for deferred
/// softirq callers tracking root `io_uring` completion independently of
/// fallible epoll and legacy wait-queue locks.
#[inline]
pub(crate) fn dispatch_io_uring_root_irq(key: WaitKey, origin_cutoff: u64) {
    if ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0 {
        dispatch_io_uring_wait_key_hook::<true>(key, origin_cutoff);
    }
}

#[cfg(test)]
pub(crate) fn active_epoll_subs_for_test() -> usize {
    ACTIVE_EPOLL_SUBS.load(Ordering::Acquire)
}

#[cfg(test)]
pub(crate) fn with_epoll_subscribers_write_locked_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _g = EPOLL_SUBSCRIBERS.write();
    f()
}

/// Non-blocking, IRQ-safe wake delivery for producers that already published
/// readiness state (or for terminal-HUP overflow recovery), carrying a
/// monotonic notification token (`notif_id != 0`) so partial contention
/// retries never re-bump derived `WaitKey::Epoll` epochs or re-trigger derived
/// `io_uring` notifications on already-delivered epoll subscribers.
pub fn try_notify_wait_key_no_epoch_dedup(key: WaitKey, notif_id: u64) -> bool {
    try_notify_wait_key_inner::<false, false>(key, notif_id)
}

fn try_notify_wait_key_inner<const BUMP_EPOCH: bool, const DISPATCH_ROOT_URING: bool>(
    key: WaitKey,
    notif_id: u64,
) -> bool {
    if BUMP_EPOCH {
        let _ = bump_wait_key_epoch_irq(key);
    }

    // Never short-circuit io_uring or epoll wakeups when an unrelated poll
    // wait-queue hash bucket transiently contends; accumulate delivery status.
    let mut all_ok = wake_poll_slots_for::<true>(key);

    if ACTIVE_EPOLL_SUBS.load(Ordering::SeqCst) == 0 {
        if DISPATCH_ROOT_URING && ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0 {
            dispatch_io_uring_wait_key_hook::<true>(key, notif_id);
        }
        return all_ok;
    }

    let source_key = if notif_id != 0 {
        key.encode_tag_id()
    } else {
        (0, 0)
    };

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
                let Some((ep_opt, woke, first_epoch_delivery)) =
                    crate::epoll::try_notify_epoll_instance_dedup(
                        epoll_id, exclusive, source_key, notif_id,
                    )
                else {
                    all_ok = false;
                    continue;
                };
                if exclusive && woke {
                    exclusive_woken = true;
                }
                let ep_key = WaitKey::Epoll(epoll_id);
                // `try_notify_epoll_instance_dedup` already advanced `ep.watch_epoch`
                // iff `first_epoch_delivery` is true.
                let _ = first_epoch_delivery;
                if let Some(ref ep) = ep_opt {
                    let Some(should_dispatch) =
                        ep.claim_uring_dedup_inner::<true>(source_key, notif_id)
                    else {
                        return false;
                    };
                    if should_dispatch {
                        dispatch_io_uring_wait_key_hook_with_ep::<true>(ep_key, Some(ep), notif_id);
                    }
                }
            }
            if DISPATCH_ROOT_URING && ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0 {
                dispatch_io_uring_wait_key_hook::<true>(key, notif_id);
            }
            return all_ok;
        }
    }

    let nested_ok =
        notify_wait_key_nested_slow::<true, true, TRY_FRONTIER_CAP>(key, source_key, notif_id);
    if DISPATCH_ROOT_URING && ACTIVE_IO_URING_POLLS.load(Ordering::SeqCst) != 0 {
        dispatch_io_uring_wait_key_hook::<true>(key, notif_id);
    }
    all_ok && nested_ok
}

/// Non-blocking level-triggered `poll`/`select` recovery for
/// `PERF_RETIRE_POLL_WAKE_OVERFLOW`: wakes every active `poll`/`select` waiter
/// watching any `WaitKey::PerfEvent(_)` without bumping shared epoch slots
/// (so unrelated `EPOLLET` watches never observe a spurious edge transition).
/// Returns `false` if any `POLL_SLOTS_META` slot lock was contended so the
/// caller retries.
pub fn try_wake_all_perf_poll_slots() -> bool {
    if ACTIVE_POLL_WAITERS.load(Ordering::SeqCst) == 0 {
        return true;
    }
    let mut masks = [0u64; POLL_WAIT_POOL_WORDS];
    let ok = with_irq_disabled(|| {
        for (idx, slot_lock) in POLL_SLOTS_META.iter().enumerate() {
            let Some(entry) = slot_lock.try_lock() else {
                return false;
            };
            let matched = entry.watch_all
                || entry.keys[..entry.key_count]
                    .iter()
                    .any(|k| matches!(k, WaitKey::PerfEvent(_)));
            if matched {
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

// ============================================================================
// Hosted Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_bucket_contention_does_not_short_circuit_nested_epoll_try_notify() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Register a nested epoll chain: key -> ep_child -> ep_parent
        // and arm a poll slot on `key` so `try_notify_wait_key(key)` enters the
        // slow nested epoll path. Holding `POLL_INDEX[poll_bucket(key)].slots`
        // causes `wake_poll_slots_for::<true>(key)` to return `false`;
        // `notify_wait_key_nested_slow` MUST STILL run and bump `ep_parent`'s epoch!
        let ep_child = crate::epoll::create_epoll_instance().expect("ep_child");
        let ep_parent = crate::epoll::create_epoll_instance().expect("ep_parent");
        let ep_child_id = ep_child.id;
        let ep_parent_id = ep_parent.id;
        let child_bucket = poll_bucket(WaitKey::Epoll(ep_child_id));
        let parent_bucket = poll_bucket(WaitKey::Epoll(ep_parent_id));
        let mut key_id = 999_881u64;
        while poll_bucket(WaitKey::CgroupPsi(key_id)) == child_bucket
            || poll_bucket(WaitKey::CgroupPsi(key_id)) == parent_bucket
        {
            key_id += 1;
        }
        let key = WaitKey::CgroupPsi(key_id);
        subscribe_epoll(key, ep_child_id, false).expect("sub child");
        subscribe_epoll(WaitKey::Epoll(ep_child_id), ep_parent_id, false).expect("sub parent");
        let slot_guard = PollWaitGuard::try_acquire(&[key]).expect("poll slot");

        let parent_epoch_before = current_epoch(WaitKey::Epoll(ep_parent_id));
        let mut saw_nested_delivery = false;
        for _ in 0..64 {
            let delivered = {
                // Contend the independent poll-index bucket lock for `key` so
                // `wake_poll_slots_for::<true>(key)` fails without blocking.
                let _contend = POLL_INDEX[poll_bucket(key)].slots.lock();
                try_notify_wait_key(key)
            };
            assert!(
                !delivered,
                "contended poll bucket must still report overall retry needed (false)"
            );
            if current_epoch(WaitKey::Epoll(ep_parent_id)) > parent_epoch_before {
                saw_nested_delivery = true;
                break;
            }
            core::hint::spin_loop();
        }
        assert!(
            saw_nested_delivery,
            "poll-bucket contention must NOT short-circuit nested epoll delivery"
        );

        drop(slot_guard);
        unsubscribe_epoll(WaitKey::Epoll(ep_child_id), ep_parent_id, false);
        unsubscribe_epoll(key, ep_child_id, false);
        let _ = crate::epoll::close_epoll_instance(ep_parent_id);
        let _ = crate::epoll::close_epoll_instance(ep_child_id);
    }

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
    fn empty_poll_bucket_takes_no_poll_locks() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::Pipe(0x8830_0000);
        let guard = PollWaitGuard::try_acquire(&[key]).unwrap();
        let other = (1..1024)
            .map(WaitKey::Pipe)
            .find(|&k| POLL_INDEX[poll_bucket(k)].waiters.load(Ordering::SeqCst) == 0)
            .unwrap();
        guard.prepare_scan();
        POLL_LOCK_ATTEMPTS.set(0);
        notify_wait_key(other);
        assert!(try_notify_wait_key(other));
        assert_eq!(POLL_LOCK_ATTEMPTS.get(), 0);
        assert!(!POLL_WAIT_QUEUES[guard.slot].try_consume_wakeup());

        // Positive control for the counter and real contention.
        let held = POLL_INDEX[poll_bucket(key)].slots.lock();
        assert!(!try_notify_wait_key(key));
        drop(held);
        notify_wait_key(key);
        assert!(POLL_LOCK_ATTEMPTS.get() > 0);
        assert!(POLL_WAIT_QUEUES[guard.slot].try_consume_wakeup());
    }

    #[test]
    fn poll_bucket_collisions_and_watch_all_updates() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::Pipe(0x8840_0000);
        let collision = (1..1024)
            .map(WaitKey::Pipe)
            .find(|&k| poll_bucket(k) == poll_bucket(key))
            .unwrap();
        let guard = PollWaitGuard::try_acquire(&[key, key]).unwrap();
        let queue = &POLL_WAIT_QUEUES[guard.slot];
        guard.prepare_scan();
        notify_wait_key(collision);
        assert!(!queue.try_consume_wakeup());
        guard.update_keys(&[key, collision]);
        assert!(try_notify_wait_key(collision));
        assert!(queue.try_consume_wakeup());
        guard.update_keys(&[collision]);
        guard.prepare_scan();
        notify_wait_key(key);
        assert!(!queue.try_consume_wakeup());
        notify_wait_key(collision);
        assert!(queue.try_consume_wakeup());
        let many: [WaitKey; POLL_SLOT_MAX_KEYS + 1] =
            core::array::from_fn(|i| WaitKey::Fifo(i as u64));
        guard.update_keys(&many);
        notify_wait_key(WaitKey::ConsoleOut);
        assert!(queue.try_consume_wakeup());
        guard.update_keys(&[collision]);
        // Drain any unrelated concurrent wakeups that landed while `watch_all`
        // was temporarily enabled before testing the narrowed key filter.
        guard.prepare_scan();
        notify_wait_key(key);
        assert!(!queue.try_consume_wakeup());
        notify_wait_key(collision);
        assert!(queue.try_consume_wakeup());
        // Keep ownership while checking removal so another test cannot reuse the slot.
        guard.update_keys(&[]);
        let slot = guard.slot;
        for bucket in &POLL_INDEX {
            assert_eq!(bucket.slots.lock()[slot / 64] & (1 << (slot % 64)), 0);
        }
    }

    fn check_nested_frontier_overflow(deferred: bool) {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let key = WaitKey::Pipe(0x8850_0000);
        let mut pairs = alloc::vec::Vec::new();
        for _ in 0..40 {
            let inner = crate::epoll::create_epoll_instance().unwrap();
            let outer = crate::epoll::create_epoll_instance().unwrap();
            subscribe_epoll(key, inner.id, false).unwrap();
            subscribe_epoll(WaitKey::Epoll(inner.id), outer.id, false).unwrap();
            let before = (inner.begin_scan(), outer.begin_scan());
            pairs.push((inner, outer, before));
        }

        let last = WaitKey::Epoll(pairs.last().unwrap().1.id);
        let guard = PollWaitGuard::try_acquire(&[last]).unwrap();
        guard.prepare_scan();
        if deferred {
            assert!(try_notify_wait_key(key));
        } else {
            FAIL_FRONTIER_RESERVE.set(true);
            notify_wait_key(key);
            assert!(
                !FAIL_FRONTIER_RESERVE.get(),
                "did not exercise failed reserve"
            );
        }
        assert!(POLL_WAIT_QUEUES[guard.slot].try_consume_wakeup());
        drop(guard);
        for (inner, outer, (inner_seq, outer_seq)) in &pairs {
            assert!(inner.begin_scan() > *inner_seq, "missed inner {}", inner.id);
            assert!(outer.begin_scan() > *outer_seq, "missed outer {}", outer.id);
        }
        for (inner, outer, _) in pairs {
            unsubscribe_epoll(WaitKey::Epoll(inner.id), outer.id, false);
            unsubscribe_epoll(key, inner.id, false);
            crate::epoll::close_epoll_instance(outer.id);
            crate::epoll::close_epoll_instance(inner.id);
        }
    }

    #[test]
    fn try_notify_wakes_all_40_nested_epolls_without_retry() {
        check_nested_frontier_overflow(true);
    }

    #[test]
    fn notify_wakes_all_40_nested_epolls_on_frontier_reserve_failure() {
        check_nested_frontier_overflow(false);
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
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let old_key = WaitKey::FsShutdown(0xF500_0001);
        let new_key = WaitKey::FsShutdown(0xF500_0002);

        // Prime a stale wakeup on a slot, then pause `Drop` right between
        // uninstalling `PollSlotMeta` and calling `drain_wakeups()`. Because
        // `FREE_POLL_SLOTS` is not updated until AFTER `drain_wakeups()`, a
        // competing waiter attempting `PollWaitGuard::try_acquire` MUST NOT
        // reuse `reused_slot` early (preventing the old guard's trailing drain
        // from wiping a new waiter's fresh `FsShutdown` notification).
        let old_guard = PollWaitGuard::try_acquire(&[old_key]).expect("acquire old slot");
        let reused_slot = old_guard.slot;
        old_guard.prepare_scan();
        notify_wait_key_direct(old_key);

        TEST_DROP_PRE_DRAIN_SLOT.store(usize::MAX, Ordering::Release);
        TEST_DROP_PRE_DRAIN_TARGET_SLOT.store(reused_slot, Ordering::Release);
        TEST_DROP_PRE_DRAIN_RELEASE.store(false, Ordering::Release);
        TEST_DROP_PRE_DRAIN_ARMED.store(true, Ordering::Release);
        struct ResetHook;
        impl Drop for ResetHook {
            fn drop(&mut self) {
                TEST_DROP_PRE_DRAIN_ARMED.store(false, Ordering::Release);
                TEST_DROP_PRE_DRAIN_TARGET_SLOT.store(usize::MAX, Ordering::Release);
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

        // Only probe competing acquisition if `t_drop` actually paused on
        // `reused_slot`. Never panic before disarming, releasing, and joining
        // `t_drop` (so `t_drop` can never be orphaned on any failure).
        let (slot_still_reserved, competing_slot) = if paused_slot == reused_slot {
            let reserved =
                (FREE_POLL_SLOTS.lock()[reused_slot / 64] & (1u64 << (reused_slot % 64))) == 0;
            let competing = PollWaitGuard::try_acquire(&[new_key]);
            let cslot = competing.as_ref().map(|g| g.slot);
            drop(competing);
            (reserved, cslot)
        } else {
            TEST_DROP_PRE_DRAIN_ARMED.store(false, Ordering::Release);
            (false, None)
        };

        // Always disarm, release `t_drop`, and join before asserting.
        TEST_DROP_PRE_DRAIN_ARMED.store(false, Ordering::Release);
        TEST_DROP_PRE_DRAIN_TARGET_SLOT.store(usize::MAX, Ordering::Release);
        TEST_DROP_PRE_DRAIN_RELEASE.store(true, Ordering::Release);
        let drop_res = t_drop.join();
        drop_res.unwrap();

        assert_eq!(paused_slot, reused_slot, "drop must pause on reused slot");
        assert!(
            slot_still_reserved,
            "FREE_POLL_SLOTS must keep slot reserved across drain_wakeups()"
        );
        let competing_slot = competing_slot.expect("acquire competing slot");
        assert_ne!(
            competing_slot, reused_slot,
            "competing waiter must not reuse slot before old guard drains wakeups"
        );

        let new_guard = PollWaitGuard::try_acquire(&[new_key]).expect("acquire reused slot");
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

#[cfg(test)]
#[path = "regression_tests/wait_key_nested_epoll.rs"]
mod nested_epoll_regression_tests;
