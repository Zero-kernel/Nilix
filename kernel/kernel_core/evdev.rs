//! Linux `evdev` input event subsystem (`/dev/input/event0`).
//!
//! Provides a lock-free, IRQ-safe broadcast ring of Linux ABI 24-byte
//! `struct input_event` records fed by the PS/2 keyboard IRQ handler (Set 1
//! scancodes including `0xE0` extended sequences) as well as writable event
//! injection via `write("/dev/input/event0")`.
//!
//! Each open file description receives an independent `EvdevEndpoint` cursor
//! initialized to the current ring head, with full non-blocking/blocking `read`,
//! `poll`/`select`/`epoll` integration (`WaitKey::Evdev(0)`), and standard
//! Linux `EVIOC*` ioctls (`EVIOCGVERSION`, `EVIOCGID`, `EVIOCGNAME`,
//! `EVIOCGPHYS`, `EVIOCGBIT`, `EVIOCGKEY`, `EVIOCGRAB`).

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use spin::{Mutex, RwLock};

use crate::poll::PollStatus;
use crate::syscall::SyscallError;
use crate::wait_key::{self, WaitKey, WaitQueue};

/// Linux char device major for input devices (`/dev/input/eventN`).
pub const INPUT_DEV_MAJOR: u32 = 13;
/// Linux char device minor base for `evdev` (`event0` = 64).
pub const EVDEV_DEV_MINOR_BASE: u32 = 64;

/// `evdev` protocol version reported by `EVIOCGVERSION` (`0x010001`).
pub const EVDEV_PROTOCOL_VERSION: u32 = 0x0001_0001;

/// Linux input bus ID for PS/2 i8042 keyboard (`BUS_I8042`).
pub const BUS_I8042: u16 = 0x11;

/// Linux input event types (`EV_*`).
pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const EV_ABS: u16 = 0x03;
pub const EV_MAX: u16 = 0x1F;

/// Linux relative axis codes (`REL_*`), absolute axis codes (`ABS_*`), and mouse button codes (`BTN_*`).
pub const REL_X: u16 = 0x00;
pub const REL_Y: u16 = 0x01;
pub const REL_WHEEL: u16 = 0x08;
pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;
pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;
pub const BTN_MIDDLE: u16 = 0x112;

/// Maximum coordinate reported by QEMU USB HID absolute tablet (`0..=32767`).
pub const ABS_TABLET_MAX: i32 = 32_767;

/// Linux char device minor for `/dev/input/event1` (mouse) and `/dev/input/mice`.
pub const EVDEV_MOUSE_MINOR: u32 = 65;
pub const INPUT_MICE_MINOR: u32 = 63;

/// Linux sync event codes (`SYN_*`).
pub const SYN_REPORT: u16 = 0x00;

/// Maximum Linux keycode tracked in `KEY_STATE_BITS` (`0..256`).
pub const EVDEV_MAX_KEYCODE: u16 = 255;

/// Size in bytes of Linux x86_64 `struct input_event`.
pub const INPUT_EVENT_SIZE: usize = 24;

/// Capacity of the lock-free global broadcast ring (must be power of two).
const EVDEV_RING_CAPACITY: usize = 256;
const EVDEV_RING_MASK: usize = EVDEV_RING_CAPACITY - 1;

/// Maximum concurrent open `/dev/input/event0` clients.
const MAX_EVDEV_CLIENTS: usize = 64;

/// Maximum events accepted in a single `write("/dev/input/event0")` call.
const MAX_WRITE_EVENTS: usize = EVDEV_RING_CAPACITY;

/// Linux x86_64 `struct input_event` (24 bytes, zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InputEvent {
    pub tv_sec: i64,
    pub tv_usec: i64,
    pub type_: u16,
    pub code: u16,
    pub value: i32,
}

const _: () = assert!(core::mem::size_of::<InputEvent>() == INPUT_EVENT_SIZE);

impl InputEvent {
    /// Encode to Linux x86_64 little-endian 24-byte wire representation.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; INPUT_EVENT_SIZE] {
        let mut out = [0u8; INPUT_EVENT_SIZE];
        out[0..8].copy_from_slice(&self.tv_sec.to_le_bytes());
        out[8..16].copy_from_slice(&self.tv_usec.to_le_bytes());
        out[16..18].copy_from_slice(&self.type_.to_le_bytes());
        out[18..20].copy_from_slice(&self.code.to_le_bytes());
        out[20..24].copy_from_slice(&self.value.to_le_bytes());
        out
    }

    /// Decode from Linux x86_64 little-endian 24-byte wire representation.
    #[inline]
    pub fn from_le_bytes(src: &[u8; INPUT_EVENT_SIZE]) -> Self {
        Self {
            tv_sec: i64::from_le_bytes([
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ]),
            tv_usec: i64::from_le_bytes([
                src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
            ]),
            type_: u16::from_le_bytes([src[16], src[17]]),
            code: u16::from_le_bytes([src[18], src[19]]),
            value: i32::from_le_bytes([src[20], src[21], src[22], src[23]]),
        }
    }
}

/// Lock-free atomic seqlock slot storing one `InputEvent` without `UnsafeCell` UB.
struct EvdevRingSlot {
    /// Even (`== ticket * 2 + 2`) when stable, odd while writer updates words.
    seq: AtomicU64,
    tv_sec: AtomicU64,
    tv_usec: AtomicU64,
    /// Monotonic timestamp (ns) captured at event publication for `CLOCK_MONOTONIC` / `CLOCK_BOOTTIME` clients.
    mono_ns: AtomicU64,
    /// Packed `(type_ as u64) | ((code as u64) << 16) | (((value as u32) as u64) << 32)`.
    meta: AtomicU64,
}

enum SlotReadResult {
    Ready(InputEvent),
    NotYetPublished,
    Overwritten,
}

const EVDEV_CLOCK_REALTIME: i32 = 0;
const EVDEV_CLOCK_MONOTONIC: i32 = 1;
const EVDEV_CLOCK_BOOTTIME: i32 = 7;

impl EvdevRingSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            tv_sec: AtomicU64::new(0),
            tv_usec: AtomicU64::new(0),
            mono_ns: AtomicU64::new(0),
            meta: AtomicU64::new(0),
        }
    }

    fn write(&self, ticket: u64, ev: InputEvent) {
        let odd_seq = ticket.wrapping_mul(2).wrapping_add(1);
        let even_seq = ticket.wrapping_mul(2).wrapping_add(2);
        let mono_ns = crate::time::monotonic_ns();
        let packed =
            (ev.type_ as u64) | ((ev.code as u64) << 16) | (((ev.value as u32) as u64) << 32);

        // Publish odd sequence number strictly BEFORE payload stores so any
        // concurrent reader observes the write-in-progress via Acquire fence.
        self.seq.store(odd_seq, Ordering::Relaxed);
        fence(Ordering::Release);
        self.tv_sec.store(ev.tv_sec as u64, Ordering::Relaxed);
        self.tv_usec.store(ev.tv_usec as u64, Ordering::Relaxed);
        self.mono_ns.store(mono_ns, Ordering::Relaxed);
        self.meta.store(packed, Ordering::Relaxed);
        self.seq.store(even_seq, Ordering::Release);
    }

    fn read_with_clock(&self, ticket: u64, clock_id: i32) -> SlotReadResult {
        let expected_seq = ticket.wrapping_mul(2).wrapping_add(2);
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 < expected_seq {
            return SlotReadResult::NotYetPublished;
        }
        if s1 > expected_seq {
            return SlotReadResult::Overwritten;
        }
        let mut tv_sec = self.tv_sec.load(Ordering::Relaxed) as i64;
        let mut tv_usec = self.tv_usec.load(Ordering::Relaxed) as i64;
        let mono_ns = self.mono_ns.load(Ordering::Relaxed);
        let packed = self.meta.load(Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Acquire);
        if s2 != expected_seq {
            return SlotReadResult::Overwritten;
        }
        if clock_id == EVDEV_CLOCK_MONOTONIC || clock_id == EVDEV_CLOCK_BOOTTIME {
            tv_sec = (mono_ns / 1_000_000_000) as i64;
            tv_usec = ((mono_ns % 1_000_000_000) / 1_000) as i64;
        }
        SlotReadResult::Ready(InputEvent {
            tv_sec,
            tv_usec,
            type_: (packed & 0xFFFF) as u16,
            code: ((packed >> 16) & 0xFFFF) as u16,
            value: ((packed >> 32) as u32) as i32,
        })
    }

    fn read(&self, ticket: u64) -> SlotReadResult {
        self.read_with_clock(ticket, EVDEV_CLOCK_REALTIME)
    }
}

/// Leaf IRQ-safe writer lock serializing ring slot publication across CPUs
/// and IRQ/process contexts. NEVER nests any other lock and NEVER allocates.
static EVDEV_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Global lock-free-reader ring of input events for `/dev/input/event0`.
static EVDEV_RING: [EvdevRingSlot; EVDEV_RING_CAPACITY] =
    [const { EvdevRingSlot::new() }; EVDEV_RING_CAPACITY];

/// Monotonic published event count (only advanced AFTER slot payload + even seq are written).
static EVDEV_HEAD: AtomicU64 = AtomicU64::new(0);

/// Client ID holding exclusive `EVIOCGRAB` on `/dev/input/event0`, or `0` when ungrabbed.
static EVDEV_GRABBED_BY: AtomicU64 = AtomicU64::new(0);

/// Client ID holding exclusive `EVIOCGRAB` on `/dev/input/event1` (mouse), or `0` when ungrabbed.
static MOUSE_EVDEV_GRABBED_BY: AtomicU64 = AtomicU64::new(0);

/// Process-context lock serializing `EVIOCGRAB`, `EVIOCREVOKE`, and client
/// drop grab release so a revoked client can never acquire or retain a grab.
static EVDEV_GRAB_LOCK: Mutex<()> = Mutex::new(());

/// Blocking reads do not depend on availability in the shared poll slot pool.
static EVDEV_READERS: WaitQueue = WaitQueue::new_const();

/// Deferred wakeup flag set in IRQ context and drained in process context.
static EVDEV_WAKE_PENDING: AtomicBool = AtomicBool::new(false);

/// PS/2 Set 1 extended scancode prefix state (`0xE0` = 1, `0xE1` skip count = 2..3).
static PS2_EXTENDED_STATE: AtomicU32 = AtomicU32::new(0);

/// Current pressed-key state bitmap (`EV_KEY` codes `0..256`, 4 * 64 bits).
static KEY_STATE_BITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Next monotonic `evdev` client ID.
static NEXT_EVDEV_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

/// Fixed-capacity table of active per-open `evdev` client cursors (zero heap
/// allocations under lock; weak refs so `EvdevClientInner::drop` cleans up).
static EVDEV_CLIENTS: RwLock<[Option<(u64, Weak<EvdevClientInner>)>; MAX_EVDEV_CLIENTS]> =
    RwLock::new([const { None }; MAX_EVDEV_CLIENTS]);

/// Shared state for one open `/dev/input/event0` or `/dev/input/event1` file description.
struct EvdevClientInner {
    client_id: u64,
    is_mouse: bool,
    cursor: AtomicU64,
    /// Per-open clock domain selected via `EVIOCSCLOCKID` (default `CLOCK_REALTIME`).
    clock_id: AtomicI32,
    /// Set by `EVIOCREVOKE`; subsequent reads/writes/ioctls return `ENODEV` and polls report `HUP|ERR`.
    revoked: AtomicBool,
    /// Serializes concurrent `read()` calls sharing the same open file
    /// description (`dup`/`fork`) without holding a spinlock across usercopy.
    read_in_flight: AtomicBool,
    read_waiters: WaitQueue,
}

struct ReadInFlightGuard<'a>(&'a EvdevClientInner);

impl Drop for ReadInFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.read_in_flight.store(false, Ordering::Release);
        self.0.read_waiters.wake_all();
    }
}

impl EvdevClientInner {
    fn device(&self) -> (&'static AtomicU64, &'static AtomicU64) {
        if self.is_mouse {
            (&MOUSE_EVDEV_GRABBED_BY, &MOUSE_EVDEV_HEAD)
        } else {
            (&EVDEV_GRABBED_BY, &EVDEV_HEAD)
        }
    }

    fn readable_head(&self) -> Option<u64> {
        // A grab must not start between the ownership check and head snapshot.
        let _guard = EVDEV_GRAB_LOCK.lock();
        let (grab, head) = self.device();
        let owner = grab.load(Ordering::Acquire);
        (owner == 0 || owner == self.client_id).then(|| head.load(Ordering::Acquire))
    }

    fn release_grab(&self, revoke: bool) -> bool {
        // Keep upgraded peers alive until BOTH locks are gone. Their final
        // Drop takes the grab lock and writes the client table.
        let mut peers = [const { None }; MAX_EVDEV_CLIENTS];
        let _guard = EVDEV_GRAB_LOCK.lock();
        if revoke {
            self.revoked.store(true, Ordering::Release);
        }
        let (grab, head) = self.device();
        if grab.load(Ordering::Acquire) != self.client_id {
            return false;
        }
        let table = EVDEV_CLIENTS.read();
        let end = head.load(Ordering::Acquire);
        for (peer, (id, weak)) in peers.iter_mut().zip(table.iter().flatten()) {
            if *id != self.client_id {
                *peer = weak.upgrade();
                if let Some(client) = peer {
                    if client.is_mouse == self.is_mouse {
                        client.cursor.fetch_max(end, Ordering::AcqRel);
                    }
                }
            }
        }
        grab.store(0, Ordering::Release);
        true
    }
}

impl Drop for EvdevClientInner {
    fn drop(&mut self) {
        let released_grab = self.release_grab(false);
        {
            let mut table = EVDEV_CLIENTS.write();
            for slot in table.iter_mut() {
                if matches!(slot, Some((id, _)) if *id == self.client_id) {
                    *slot = None;
                    break;
                }
            }
        }
        // Strictly outside `EVDEV_CLIENTS` lock: atomically decrement open
        // `/dev/input/event1` client count and refresh latched mode only when
        // the count reaches 0 (single-word CAS prevents stale close overwrites).
        if self.is_mouse {
            release_mouse_mode_client();
        }
        // Strictly outside `EVDEV_CLIENTS` lock: detach any epoll watches bound
        // to this open file description and wake clients blocked on grab release.
        crate::epoll::detach_watches_for_evdev_client(self.client_id);
        if released_grab {
            notify_evdev_waiters_process_context();
        }
    }
}

/// Handle stored inside a VFS `FileHandle`'s `SharedFileOffsetInner` for `/dev/input/event0`.
///
/// Cloning shares the exact same per-open cursor (`dup`/`fork` semantics).
/// Dropping the final `EvdevEndpoint` removes the client from `EVDEV_CLIENTS`.
#[derive(Clone)]
pub struct EvdevEndpoint {
    inner: Arc<EvdevClientInner>,
}

impl EvdevEndpoint {
    /// Open a new independent `/dev/input/event0` (keyboard) client positioned at the current ring head.
    pub fn open_new() -> Result<Self, SyscallError> {
        Self::open_with_kind(false)
    }

    /// Open a new independent `/dev/input/event1` (mouse) client positioned at the current ring head.
    pub fn open_new_mouse() -> Result<Self, SyscallError> {
        Self::open_with_kind(true)
    }

    fn open_with_kind(is_mouse: bool) -> Result<Self, SyscallError> {
        let client_id = NEXT_EVDEV_CLIENT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        if is_mouse {
            acquire_mouse_mode_client()?;
        }
        // `Arc::try_new` takes `EvdevClientInner` by value and runs its `Drop`
        // (rolling back the open mouse client counter) on allocation failure.
        let inner = Arc::try_new(EvdevClientInner {
            client_id,
            is_mouse,
            cursor: AtomicU64::new(0),
            clock_id: AtomicI32::new(EVDEV_CLOCK_REALTIME),
            revoked: AtomicBool::new(false),
            read_in_flight: AtomicBool::new(false),
            read_waiters: WaitQueue::new_const(),
        })
        .map_err(|_| SyscallError::ENOMEM)?;

        let mut table = EVDEV_CLIENTS.write();
        let mut free_slot: Option<usize> = None;
        for (idx, entry) in table.iter_mut().enumerate() {
            if let Some((_, weak)) = entry {
                if weak.strong_count() == 0 {
                    *entry = None;
                }
            }
            if entry.is_none() && free_slot.is_none() {
                free_slot = Some(idx);
            }
        }
        let Some(idx) = free_slot else {
            return Err(SyscallError::EMFILE);
        };
        // Sample under the table lock so a concurrent ungrab either sees
        // this client or finishes before we initialize its cursor.
        let (_, head) = inner.device();
        inner
            .cursor
            .store(head.load(Ordering::Acquire), Ordering::Release);
        table[idx] = Some((client_id, Arc::downgrade(&inner)));
        Ok(Self { inner })
    }

    #[inline]
    pub fn client_id(&self) -> u64 {
        self.inner.client_id
    }

    /// Read one or more 24-byte `struct input_event` records from this client's cursor.
    ///
    /// Matches Linux `evdev_read`:
    /// - Returns `EINVAL` if `buf.len() < 24`.
    /// - Returns `EAGAIN` if non-blocking and no unread events exist.
    /// - Blocks on `EVDEV_READERS` until events arrive or a pending signal interrupts (`EINTR`).
    pub fn read(&self, buf: &mut [u8], nonblock: bool) -> Result<usize, SyscallError> {
        let mut nop = |_: &[u8]| Ok(());
        self.read_with_commit(buf, nonblock, &mut nop)
    }

    /// Transactional read from `/dev/input/event0`: invokes `commit(&buf[..bytes])`
    /// BEFORE advancing this client's cursor so a copyout `EFAULT` never loses events.
    pub fn read_with_commit(
        &self,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        self.read_with_wait(buf, nonblock, commit, |queue, epoch| {
            queue.wait_since(epoch, None)
        })
    }

    fn read_with_wait(
        &self,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        wait: impl Fn(&WaitQueue, u64) -> net::WaitOutcome,
    ) -> Result<usize, SyscallError> {
        if self.inner.revoked.load(Ordering::Acquire) {
            return Err(SyscallError::ENODEV);
        }
        if buf.len() < INPUT_EVENT_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let has_sig =
            || crate::process::current_pid().is_some_and(crate::signal::has_deliverable_signal);

        let park = |queue: &WaitQueue, epoch| {
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if has_sig() {
                return Err(SyscallError::EINTR);
            }
            match wait(queue, epoch) {
                net::WaitOutcome::Woken if !has_sig() => Ok(()),
                net::WaitOutcome::Woken | net::WaitOutcome::Interrupted => Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => Err(SyscallError::ENODEV),
                // An indefinite wait cannot time out with a working scheduler.
                net::WaitOutcome::NoProcess | net::WaitOutcome::TimedOut => {
                    Err(SyscallError::EAGAIN)
                }
            }
        };
        let max_events = buf.len() / INPUT_EVENT_SIZE;
        let ring = if self.inner.is_mouse {
            &MOUSE_EVDEV_RING
        } else {
            &EVDEV_RING
        };

        loop {
            // Snapshot before each predicate so a racing wake cannot be lost.
            let lock_epoch = self.inner.read_waiters.wake_epoch();
            if self.inner.revoked.load(Ordering::Acquire) {
                return Err(SyscallError::ENODEV);
            }
            if self
                .inner
                .read_in_flight
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                park(&self.inner.read_waiters, lock_epoch)?;
                continue;
            }
            let guard = ReadInFlightGuard(&self.inner);
            let data_epoch = EVDEV_READERS.wake_epoch();
            if self.inner.revoked.load(Ordering::Acquire) {
                return Err(SyscallError::ENODEV);
            }
            let clock_id = self.inner.clock_id.load(Ordering::Acquire);
            let head = self.inner.readable_head().unwrap_or(0);
            let start_cur = self.inner.cursor.load(Ordering::Acquire);
            let oldest = head.saturating_sub(EVDEV_RING_CAPACITY as u64);
            let mut cur = start_cur.max(oldest);
            let mut written = 0usize;

            while written < max_events && cur < head {
                let slot = &ring[(cur as usize) & EVDEV_RING_MASK];
                match slot.read_with_clock(cur, clock_id) {
                    SlotReadResult::Ready(ev) => {
                        let off = written * INPUT_EVENT_SIZE;
                        buf[off..off + INPUT_EVENT_SIZE].copy_from_slice(&ev.to_le_bytes());
                        written += 1;
                        cur = cur.saturating_add(1);
                    }
                    SlotReadResult::NotYetPublished => {
                        // Defensive: head is published strictly after slot completion.
                        break;
                    }
                    SlotReadResult::Overwritten => {
                        // Ring wrapped past `cur`; skip overwritten slot.
                        cur = cur.saturating_add(1);
                    }
                }
            }

            if written > 0 {
                let total_bytes = written * INPUT_EVENT_SIZE;
                commit(&buf[..total_bytes])?;
                let _ = self.inner.cursor.fetch_max(cur, Ordering::AcqRel);
                return Ok(total_bytes);
            }
            if cur > start_cur {
                let _ = self.inner.cursor.fetch_max(cur, Ordering::AcqRel);
            }
            drop(guard);
            park(&EVDEV_READERS, data_epoch)?;
        }
    }

    /// Inject one or more 24-byte `struct input_event` records (matches Linux `evdev_write`).
    pub fn write(&self, data: &[u8]) -> Result<usize, SyscallError> {
        if self.inner.revoked.load(Ordering::Acquire) {
            return Err(SyscallError::ENODEV);
        }
        if self.inner.is_mouse {
            return write_mouse_evdev(data);
        }
        if data.len() < INPUT_EVENT_SIZE || (data.len() % INPUT_EVENT_SIZE) != 0 {
            return Err(SyscallError::EINVAL);
        }
        // Bound per-call event injection so userspace cannot spin with IRQs
        // masked over arbitrarily large write buffers.
        let count = (data.len() / INPUT_EVENT_SIZE).min(MAX_WRITE_EVENTS);
        let now_ns = crate::time::realtime_ns();
        let default_sec = (now_ns / 1_000_000_000) as i64;
        let default_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;

        for i in 0..count {
            let off = i * INPUT_EVENT_SIZE;
            let chunk: &[u8; INPUT_EVENT_SIZE] = data[off..off + INPUT_EVENT_SIZE]
                .try_into()
                .map_err(|_| SyscallError::EINVAL)?;
            let mut ev = InputEvent::from_le_bytes(chunk);
            if ev.tv_sec == 0 && ev.tv_usec == 0 {
                ev.tv_sec = default_sec;
                ev.tv_usec = default_usec;
            }
            push_event_raw(ev);
        }
        // In process context, wake all evdev readers/pollers immediately.
        notify_evdev_waiters_process_context();
        Ok(count * INPUT_EVENT_SIZE)
    }
}

/// Query poll readiness for an open `evdev` client ID.
pub fn poll_evdev_client(client_id: u64) -> PollStatus {
    let client = {
        let table = EVDEV_CLIENTS.read();
        table
            .iter()
            .flatten()
            .find(|(id, _)| *id == client_id)
            .and_then(|(_, w)| w.upgrade())
    };
    let Some(client) = client else {
        return PollStatus {
            readable: false,
            writable: false,
            hup: true,
            err: true,
            rdhup: false,
        };
    };
    if client.revoked.load(Ordering::Acquire) {
        drop(client);
        return PollStatus {
            readable: false,
            writable: false,
            hup: true,
            err: true,
            rdhup: false,
        };
    }
    let readable = client
        .readable_head()
        .is_some_and(|head| client.cursor.load(Ordering::Acquire) < head);
    drop(client);
    PollStatus {
        readable,
        writable: true,
        hup: false,
        err: false,
        rdhup: false,
    }
}

/// Update `KEY_STATE_BITS` bitmap for an `EV_KEY` event.
#[inline]
fn update_key_state_bitmap(code: u16, value: i32) {
    if code > EVDEV_MAX_KEYCODE {
        return;
    }
    let word = (code as usize) >> 6;
    let bit = 1u64 << ((code as usize) & 63);
    if value != 0 {
        KEY_STATE_BITS[word].fetch_or(bit, Ordering::Release);
    } else {
        KEY_STATE_BITS[word].fetch_and(!bit, Ordering::Release);
    }
}

#[inline]
fn with_evdev_write_lock<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let _guard = EVDEV_WRITE_LOCK.lock();
            f()
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _guard = EVDEV_WRITE_LOCK.lock();
        f()
    }
}

/// Push a single `InputEvent` into the broadcast ring (safe in IRQ and process context).
///
/// Writes the seqlock slot strictly BEFORE advancing `EVDEV_HEAD` so readers
/// never observe an unpublished ticket.
fn push_event_raw(ev: InputEvent) {
    if ev.type_ == EV_KEY {
        update_key_state_bitmap(ev.code, ev.value);
    }
    with_evdev_write_lock(|| {
        let ticket = EVDEV_HEAD.load(Ordering::Relaxed);
        let slot = &EVDEV_RING[(ticket as usize) & EVDEV_RING_MASK];
        slot.write(ticket, ev);
        EVDEV_HEAD.store(ticket.wrapping_add(1), Ordering::Release);
    });
}

/// Atomically publish a `(EV_KEY, EV_SYN)` event pair under one IRQ-safe lock
/// acquisition so concurrent producers cannot interleave between key and sync.
fn push_event_pair_raw(first: InputEvent, second: InputEvent) {
    if first.type_ == EV_KEY {
        update_key_state_bitmap(first.code, first.value);
    }
    if second.type_ == EV_KEY {
        update_key_state_bitmap(second.code, second.value);
    }
    with_evdev_write_lock(|| {
        let ticket = EVDEV_HEAD.load(Ordering::Relaxed);
        let slot0 = &EVDEV_RING[(ticket as usize) & EVDEV_RING_MASK];
        slot0.write(ticket, first);
        let next = ticket.wrapping_add(1);
        let slot1 = &EVDEV_RING[(next as usize) & EVDEV_RING_MASK];
        slot1.write(next, second);
        EVDEV_HEAD.store(ticket.wrapping_add(2), Ordering::Release);
    });
}

/// Schedule an immediate process-context `evdev` wake from IRQ context.
#[inline]
fn schedule_evdev_wake_irq() {
    wait_key::bump_wait_key_epoch_irq(WaitKey::Evdev(0));
    EVDEV_WAKE_PENDING.store(true, Ordering::Release);
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES);
    crate::request_resched_from_irq();
}

/// Notify all `evdev` waiters directly in safe process context.
fn notify_evdev_waiters_process_context() {
    EVDEV_READERS.wake_all();
    wait_key::notify_wait_key(WaitKey::Evdev(0));
}

/// Translate one PS/2 Set 1 scancode byte (maintaining `0xE0`/`0xE1` prefix state)
/// into a Linux `(KEY_* code, value)` pair (`value = 1` press, `0` release).
pub fn translate_ps2_scancode_stateful(state: &AtomicU32, scancode: u8) -> Option<(u16, i32)> {
    let cur = state.load(Ordering::Acquire);
    if cur >= 2 {
        // Skip remaining bytes of 0xE1 Pause sequence.
        let next = if cur == 2 { 3 } else { 0 };
        state.store(next, Ordering::Release);
        return None;
    }
    if scancode == 0xE0 {
        state.store(1, Ordering::Release);
        return None;
    }
    if scancode == 0xE1 {
        state.store(2, Ordering::Release);
        return None;
    }

    let extended = cur == 1;
    if extended {
        state.store(0, Ordering::Release);
    }

    let released = (scancode & 0x80) != 0;
    let make = scancode & 0x7F;
    let value = if released { 0 } else { 1 };

    let keycode = if extended {
        match make {
            0x1C => 96,  // KEY_KPENTER
            0x1D => 97,  // KEY_RIGHTCTRL
            0x35 => 98,  // KEY_KPSLASH
            0x37 => 99,  // KEY_SYSRQ
            0x38 => 100, // KEY_RIGHTALT
            0x47 => 102, // KEY_HOME
            0x48 => 103, // KEY_UP
            0x49 => 104, // KEY_PAGEUP
            0x4B => 105, // KEY_LEFT
            0x4D => 106, // KEY_RIGHT
            0x4F => 107, // KEY_END
            0x50 => 108, // KEY_DOWN
            0x51 => 109, // KEY_PAGEDOWN
            0x52 => 110, // KEY_INSERT
            0x53 => 111, // KEY_DELETE
            0x5B => 125, // KEY_LEFTMETA
            0x5C => 126, // KEY_RIGHTMETA
            0x5D => 127, // KEY_COMPOSE
            _ => return None,
        }
    } else if (0x01..=0x58).contains(&make) {
        // Linux input-event-codes.h matches PS/2 Set 1 make codes 0x01..=0x58 1:1.
        make as u16
    } else {
        return None;
    };

    Some((keycode, value))
}

/// IRQ-safe entry point invoked from `arch::interrupts::keyboard_interrupt_handler`.
///
/// Translates the PS/2 scancode, pushes `(EV_KEY, keycode, value)` + `(EV_SYN, SYN_REPORT, 0)`
/// into the lock-free ring, bumps `WaitKey::Evdev(0)` epoch, and schedules a deferred
/// process-context wake (zero mutexes, zero allocations).
pub fn push_ps2_scancode_irq(scancode: u8) {
    let Some((keycode, value)) = translate_ps2_scancode_stateful(&PS2_EXTENDED_STATE, scancode)
    else {
        return;
    };
    let now_ns = crate::time::realtime_ns();
    let tv_sec = (now_ns / 1_000_000_000) as i64;
    let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;

    push_event_pair_raw(
        InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_KEY,
            code: keycode,
            value,
        },
        InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        },
    );

    schedule_evdev_wake_irq();
}

/// Drain deferred `evdev` IRQ wakes in safe process context (called from `scheduler_hook`).
pub fn drain_deferred_evdev_wakes() {
    if !EVDEV_WAKE_PENDING.load(Ordering::Acquire)
        || !EVDEV_WAKE_PENDING.swap(false, Ordering::AcqRel)
    {
        return;
    }
    EVDEV_READERS.wake_all();
    if !wait_key::try_notify_wait_key(WaitKey::Evdev(0)) {
        EVDEV_WAKE_PENDING.store(true, Ordering::Release);
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
        );
    }
}

/// Populate the supported `KEY_*` bitmask into `out` (zero-initialized by caller).
fn fill_supported_key_bits(out: &mut [u8]) {
    let set_bit = |buf: &mut [u8], code: usize| {
        let byte = code / 8;
        if byte < buf.len() {
            buf[byte] |= 1u8 << (code % 8);
        }
    };
    for code in 1..=0x58usize {
        set_bit(out, code);
    }
    for &code in &[
        96usize, 97, 98, 99, 100, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 125, 126, 127,
    ] {
        set_bit(out, code);
    }
}

/// Handle Linux `EVIOC*` ioctls on `/dev/input/event0` or `/dev/input/event1`.
pub fn handle_evdev_ioctl(client_id: u64, cmd: u64, arg: u64) -> Result<usize, SyscallError> {
    use crate::syscall::copy_to_user;

    let client = {
        let table = EVDEV_CLIENTS.read();
        table
            .iter()
            .flatten()
            .find(|(id, _)| *id == client_id)
            .and_then(|(_, w)| w.upgrade())
    }
    .ok_or(SyscallError::ENODEV)?;

    if client.revoked.load(Ordering::Acquire) {
        return Err(SyscallError::ENODEV);
    }

    let is_mouse = client.is_mouse;
    let cmd32 = cmd as u32;
    let dir = (cmd32 >> 30) & 0x3;
    let size = ((cmd32 >> 16) & 0x3FFF) as usize;
    let ioc_type = ((cmd32 >> 8) & 0xFF) as u8;
    let nr = (cmd32 & 0xFF) as u8;

    if ioc_type != b'E' {
        return Err(SyscallError::ENOTTY);
    }

    const IOC_WRITE: u32 = 1;
    const IOC_READ: u32 = 2;

    // EVIOCREVOKE: _IOW('E', 0x91, int) — Linux requires `arg == 0` (NULL).
    // Revokes this shared open file description, releases any grab it holds,
    // and wakes all blocked readers / pollers / epoll watches immediately.
    if dir == IOC_WRITE && nr == 0x91 {
        if arg != 0 {
            return Err(SyscallError::EINVAL);
        }
        client.release_grab(true);
        client.read_waiters.wake_all();
        notify_evdev_waiters_process_context();
        return Ok(0);
    }

    // EVIOCSCLOCKID: _IOW('E', 0xA0, int) — per-client timestamp clock selection.
    if dir == IOC_WRITE && nr == 0xA0 && size == 4 {
        if arg == 0 {
            return Err(SyscallError::EFAULT);
        }
        let mut raw = [0u8; 4];
        crate::usercopy::copy_from_user_safe(&mut raw, arg as *const u8)
            .map_err(|_| SyscallError::EFAULT)?;
        let requested_clock = i32::from_le_bytes(raw);
        match requested_clock {
            EVDEV_CLOCK_REALTIME | EVDEV_CLOCK_MONOTONIC | EVDEV_CLOCK_BOOTTIME => {
                client.clock_id.store(requested_clock, Ordering::Release);
                return Ok(0);
            }
            _ => return Err(SyscallError::EINVAL),
        }
    }

    // EVIOCGRAB passes the flag directly in arg on both devices.
    if dir == IOC_WRITE && nr == 0x90 && size == 4 {
        if arg != 0 {
            let _guard = EVDEV_GRAB_LOCK.lock();
            if client.revoked.load(Ordering::Acquire) {
                return Err(SyscallError::ENODEV);
            }
            let (grab, _) = client.device();
            grab.compare_exchange(0, client_id, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| SyscallError::EBUSY)?;
        } else if client.release_grab(false) {
            notify_evdev_waiters_process_context();
        } else {
            return Err(SyscallError::EINVAL);
        }
        return Ok(0);
    }

    if is_mouse {
        return handle_mouse_evdev_ioctl(cmd, arg);
    }

    match (dir, nr) {
        // EVIOCGVERSION: _IOR('E', 0x01, int) — exact 4-byte size.
        (IOC_READ, 0x01) if size == 4 => {
            copy_to_user(arg as *mut u8, &EVDEV_PROTOCOL_VERSION.to_le_bytes())?;
            Ok(0)
        }
        // EVIOCGID: _IOR('E', 0x02, struct input_id) — exact 8-byte size.
        (IOC_READ, 0x02) if size == 8 => {
            let mut raw = [0u8; 8];
            raw[0..2].copy_from_slice(&BUS_I8042.to_le_bytes()); // bustype
            raw[2..4].copy_from_slice(&0x0001u16.to_le_bytes()); // vendor
            raw[4..6].copy_from_slice(&0x0001u16.to_le_bytes()); // product
            raw[6..8].copy_from_slice(&0x0100u16.to_le_bytes()); // version
            copy_to_user(arg as *mut u8, &raw)?;
            Ok(0)
        }
        // EVIOCGREP: _IOR('E', 0x03, unsigned int[2]) — repeat [delay_ms, period_ms]
        (IOC_READ, 0x03) if size == 8 => {
            let mut rep = [0u8; 8];
            rep[0..4].copy_from_slice(&400u32.to_le_bytes());
            rep[4..8].copy_from_slice(&40u32.to_le_bytes());
            copy_to_user(arg as *mut u8, &rep)?;
            Ok(0)
        }
        // EVIOCGNAME(len): _IOC(_IOC_READ, 'E', 0x06, len)
        (IOC_READ, 0x06) => {
            let name = b"AT Translated Set 2 keyboard\0";
            let copy_len = size.min(name.len());
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &name[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGPHYS(len): _IOC(_IOC_READ, 'E', 0x07, len)
        (IOC_READ, 0x07) => {
            let phys = b"isa0060/serio0/input0\0";
            let copy_len = size.min(phys.len());
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &phys[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGUNIQ(len): _IOC(_IOC_READ, 'E', 0x08, len)
        (IOC_READ, 0x08) => {
            let uniq = b"\0";
            let copy_len = size.min(uniq.len());
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &uniq[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGPROP(len): _IOC(_IOC_READ, 'E', 0x09, len)
        (IOC_READ, 0x09) => {
            let copy_len = size.min(32);
            let zeros = [0u8; 32];
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &zeros[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGKEY(len): _IOC(_IOC_READ, 'E', 0x18, len)
        (IOC_READ, 0x18) => {
            let copy_len = size.min(96);
            let mut bits = [0u8; 96];
            for (i, word) in KEY_STATE_BITS.iter().enumerate() {
                bits[i * 8..i * 8 + 8].copy_from_slice(&word.load(Ordering::Acquire).to_le_bytes());
            }
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &bits[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGLED(len) / EVIOCGSND(len) / EVIOCGSW(len)
        (IOC_READ, 0x19..=0x1B) => {
            let copy_len = size.min(32);
            let zeros = [0u8; 32];
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &zeros[..copy_len])?;
            }
            Ok(copy_len)
        }
        // EVIOCGBIT(ev, len): _IOC(_IOC_READ, 'E', 0x20 + ev, len)
        (IOC_READ, 0x20..=0x3F) => {
            let ev = (nr - 0x20) as u16;
            let copy_len = size.min(96);
            let mut bits = [0u8; 96];
            match ev {
                0 => {
                    bits[0] = (1u8 << EV_SYN) | (1u8 << EV_KEY);
                }
                EV_KEY => {
                    fill_supported_key_bits(&mut bits);
                }
                _ => {}
            }
            if copy_len > 0 {
                copy_to_user(arg as *mut u8, &bits[..copy_len])?;
            }
            Ok(copy_len)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

/// Dispatch `EVIOC*` ioctls when `fd` refers to an open `/dev/input/event0` descriptor.
pub fn try_evdev_ioctl(fd: i32, cmd: u64, arg: u64) -> Option<Result<usize, SyscallError>> {
    if fd < 0 {
        return None;
    }
    let pid = crate::process::current_pid()?;
    let client_id = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd)?;
        fd_obj.evdev_client_id()
    })
    .flatten()?;
    Some(handle_evdev_ioctl(client_id, cmd, arg))
}

// ============================================================================
// Mouse evdev (`/dev/input/event1`) & Legacy `/dev/input/mice` Stream
// ============================================================================

static MOUSE_EVDEV_LOCK: Mutex<()> = Mutex::new(());
static MOUSE_EVDEV_RING: [EvdevRingSlot; EVDEV_RING_CAPACITY] =
    [const { EvdevRingSlot::new() }; EVDEV_RING_CAPACITY];
static MOUSE_EVDEV_HEAD: AtomicU64 = AtomicU64::new(0);
static MOUSE_EVDEV_TAIL: AtomicU64 = AtomicU64::new(0);
static MOUSE_PREV_BUTTONS: AtomicU32 = AtomicU32::new(0);

const MAX_MOUSE_SOURCES: usize = 32;
/// Fixed zero-allocation per-pointer held button masks (`source_key = 0` for PS/2,
/// `(slot_id << 8) | dci` for USB HID mice) guarded by `MOUSE_EVDEV_LOCK`.
static MOUSE_SOURCE_BUTTONS: Mutex<[Option<(u16, u8)>; MAX_MOUSE_SOURCES]> =
    Mutex::new([None; MAX_MOUSE_SOURCES]);
/// Lock-free 256-bit pending disconnect mask for xHCI `slot_id`s whose unplug
/// encountered a contended `MOUSE_EVDEV_LOCK` and must be retried in process context.
static PENDING_MOUSE_DISCONNECT_SLOTS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
/// Set whenever a mouse disconnect release could not acquire the legacy
/// `/dev/input/mice` ring lock in IRQ context so process context retries
/// publishing the current aggregate button mask.
static PENDING_LEGACY_MICE_SYNC: AtomicBool = AtomicBool::new(false);

// A valid bit distinguishes a pending PS/2 release (key 0, mask 0) from
// an empty slot. Coalesce only packets from the same pointer.
const MOUSE_BUTTONS_VALID: u32 = 1 << 31;
static PENDING_MOUSE_BUTTONS: [AtomicU32; MAX_MOUSE_SOURCES] =
    [const { AtomicU32::new(0) }; MAX_MOUSE_SOURCES];
static PENDING_MOUSE_EVENTS: AtomicBool = AtomicBool::new(false);

fn stash_mouse_buttons_irq(source_key: u16, buttons: u8) {
    let packed = MOUSE_BUTTONS_VALID | u32::from(source_key) | (u32::from(buttons & 7) << 16);
    // Update an existing entry before claiming a hole left by a drain.
    for slot in &PENDING_MOUSE_BUTTONS {
        let old = slot.load(Ordering::Acquire);
        if old != 0
            && old as u16 == source_key
            && slot
                .compare_exchange(old, packed, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            PENDING_MOUSE_EVENTS.store(true, Ordering::Release);
            crate::scheduler_hook::request_soft_progress_from_irq();
            return;
        }
    }
    for slot in &PENDING_MOUSE_BUTTONS {
        if slot
            .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            PENDING_MOUSE_EVENTS.store(true, Ordering::Release);
            crate::scheduler_hook::request_soft_progress_from_irq();
            return;
        }
    }
}

fn drain_pending_mouse_buttons_locked(
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    blocking_legacy: bool,
) {
    if !PENDING_MOUSE_EVENTS.swap(false, Ordering::AcqRel) {
        return;
    }
    for slot in &PENDING_MOUSE_BUTTONS {
        let packed = slot.swap(0, Ordering::AcqRel);
        let key = packed as u16;
        if packed != 0 && !is_mouse_slot_disconnect_pending((key >> 8) as u8) {
            apply_mouse_packet_locked(
                table,
                key,
                drivers::keyboard::MousePacket {
                    buttons: (packed >> 16) as u8,
                    dx: 0,
                    dy: 0,
                    wheel: 0,
                },
                blocking_legacy,
            );
        }
    }
}

fn enqueue_pending_mouse_disconnect(slot_id: u8) {
    clear_pending_pointer_slot(slot_id);
    let word = (slot_id as usize) >> 6;
    let bit = 1u64 << (slot_id & 63);
    PENDING_MOUSE_DISCONNECT_SLOTS[word].fetch_or(bit, Ordering::Release);
    crate::scheduler_hook::request_soft_progress_from_irq();
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES);
}

#[inline]
fn is_mouse_slot_disconnect_pending(slot_id: u8) -> bool {
    if slot_id == 0 {
        return false;
    }
    let word = (slot_id as usize) >> 6;
    let bit = 1u64 << (slot_id & 63);
    (PENDING_MOUSE_DISCONNECT_SLOTS[word].load(Ordering::Acquire) & bit) != 0
}

fn has_pending_mouse_disconnects() -> bool {
    PENDING_MOUSE_DISCONNECT_SLOTS
        .iter()
        .any(|w| w.load(Ordering::Acquire) != 0)
}

fn push_legacy_mice_packet(pkt: drivers::keyboard::MousePacket, blocking: bool) -> bool {
    if blocking {
        drivers::keyboard::push_mouse_packet_blocking(pkt);
        true
    } else {
        drivers::keyboard::push_mouse_packet(pkt)
    }
}

fn remove_mouse_slot_and_publish_locked(
    slot_id: u8,
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    blocking_legacy: bool,
) -> bool {
    clear_pending_pointer_slot(slot_id);
    let mut removed = false;
    for slot in table.iter_mut() {
        if let Some((key, _)) = *slot {
            if key != 0 && ((key >> 8) as u8) == slot_id {
                *slot = None;
                removed = true;
            }
        }
    }
    if !removed {
        return false;
    }
    let agg_buttons = aggregate_mouse_buttons(table);
    let prev = MOUSE_PREV_BUTTONS.swap(agg_buttons as u32, Ordering::AcqRel) as u8;
    if prev != agg_buttons {
        let now_ns = crate::time::realtime_ns();
        let tv_sec = (now_ns / 1_000_000_000) as i64;
        let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;
        if emit_mouse_button_diff_locked(tv_sec, tv_usec, prev, agg_buttons) {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_SYN,
                code: SYN_REPORT,
                value: 0,
            });
            schedule_evdev_wake_irq();
        }
        if push_legacy_mice_packet(
            drivers::keyboard::MousePacket {
                buttons: agg_buttons,
                dx: 0,
                dy: 0,
                wheel: 0,
            },
            blocking_legacy,
        ) {
            PENDING_LEGACY_MICE_SYNC.store(false, Ordering::Release);
        } else {
            PENDING_LEGACY_MICE_SYNC.store(true, Ordering::Release);
            crate::scheduler_hook::request_soft_progress_from_irq();
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
            );
        }
    }
    true
}

fn drain_pending_mouse_disconnects_locked(
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    blocking_legacy: bool,
) {
    for (word_idx, word) in PENDING_MOUSE_DISCONNECT_SLOTS.iter().enumerate() {
        let mut bits = word.swap(0, Ordering::AcqRel);
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot_id = ((word_idx << 6) | tz) as u8;
            if slot_id != 0 {
                let _ = remove_mouse_slot_and_publish_locked(slot_id, table, blocking_legacy);
            }
        }
    }
}

#[inline]
fn with_mouse_evdev_lock<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let _guard = MOUSE_EVDEV_LOCK.lock();
            f()
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _guard = MOUSE_EVDEV_LOCK.lock();
        f()
    }
}

/// Process-context drain retrying any xHCI mouse disconnect or contended pointer
/// packet whose IRQ-time update hit a contended `MOUSE_EVDEV_LOCK`,
/// `MOUSE_SOURCE_BUTTONS`, or legacy `MOUSE_RING` lock, ensuring button states
/// and coordinates never stick on `/dev/input/event1` or `/dev/input/mice`.
pub fn drain_pending_mouse_disconnects() {
    if !has_pending_mouse_disconnects()
        && !PENDING_LEGACY_MICE_SYNC.load(Ordering::Acquire)
        && !PENDING_MOUSE_EVENTS.load(Ordering::Acquire)
        && !PENDING_TABLET_EVENTS.load(Ordering::Acquire)
    {
        return;
    }
    with_mouse_evdev_lock(|| {
        let mut table = MOUSE_SOURCE_BUTTONS.lock();
        drain_pending_mouse_disconnects_locked(&mut table, true);
        drain_pending_mouse_buttons_locked(&mut table, true);
        drain_pending_tablet_packets_locked(&mut table, true);
        if PENDING_LEGACY_MICE_SYNC.swap(false, Ordering::AcqRel) {
            let agg_buttons = aggregate_mouse_buttons(&table);
            drivers::keyboard::push_mouse_packet_blocking(drivers::keyboard::MousePacket {
                buttons: agg_buttons,
                dx: 0,
                dy: 0,
                wheel: 0,
            });
        }
    });
}

fn publish_mouse_event_locked(ev: InputEvent) {
    let ticket = MOUSE_EVDEV_HEAD.load(Ordering::Relaxed);
    MOUSE_EVDEV_RING[(ticket as usize) & EVDEV_RING_MASK].write(ticket, ev);
    MOUSE_EVDEV_HEAD.store(ticket.wrapping_add(1), Ordering::Release);
}

fn aggregate_mouse_buttons(table: &[Option<(u16, u8)>; MAX_MOUSE_SOURCES]) -> u8 {
    let mut agg = 0u8;
    for &(_, mask) in table.iter().flatten() {
        agg |= mask;
    }
    agg
}

fn emit_mouse_button_diff_locked(tv_sec: i64, tv_usec: i64, prev: u8, agg: u8) -> bool {
    let mut emitted = false;
    for (bit, code) in [
        (0x01u8, BTN_LEFT),
        (0x02u8, BTN_RIGHT),
        (0x04u8, BTN_MIDDLE),
    ] {
        let was = (prev & bit) != 0;
        let now = (agg & bit) != 0;
        if was != now {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_KEY,
                code,
                value: if now { 1 } else { 0 },
            });
            emitted = true;
        }
    }
    emitted
}

/// IRQ-safe entry point called by PS/2 IRQ12 (`source_key = 0`) or a specific
/// USB HID mouse endpoint (`source_key = (slot_id << 8) | dci`). Tracks held
/// button masks per source so movement from an idle mouse never cancels a drag
/// held on another pointer device, and publishes the unified aggregate button
/// mask to both `/dev/input/event1` and `/dev/input/mice`.
pub fn push_mouse_packet_for_source_irq(source_key: u16, buttons: u8, dx: i16, dy: i16, wheel: i8) {
    let Some(_guard) = MOUSE_EVDEV_LOCK.try_lock() else {
        stash_mouse_buttons_irq(source_key, buttons);
        return;
    };
    let Some(mut table) = MOUSE_SOURCE_BUTTONS.try_lock() else {
        stash_mouse_buttons_irq(source_key, buttons);
        return;
    };
    if has_pending_mouse_disconnects() {
        drain_pending_mouse_disconnects_locked(&mut table, false);
    }
    drain_pending_mouse_buttons_locked(&mut table, false);
    if PENDING_TABLET_EVENTS.load(Ordering::Acquire) {
        drain_pending_tablet_packets_locked(&mut table, false);
    }
    apply_mouse_packet_locked(
        &mut table,
        source_key,
        drivers::keyboard::MousePacket {
            buttons,
            dx,
            dy,
            wheel,
        },
        false,
    );
}

fn apply_mouse_packet_locked(
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    source_key: u16,
    packet: drivers::keyboard::MousePacket,
    blocking_legacy: bool,
) {
    let drivers::keyboard::MousePacket {
        buttons,
        dx,
        dy,
        wheel,
    } = packet;
    let now_ns = crate::time::realtime_ns();
    let tv_sec = (now_ns / 1_000_000_000) as i64;
    let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;
    let clean_buttons = buttons & 0x07;
    if let Some(entry) = table.iter_mut().flatten().find(|(k, _)| *k == source_key) {
        entry.1 = clean_buttons;
    } else if let Some(slot) = table.iter_mut().find(|s| s.is_none()) {
        *slot = Some((source_key, clean_buttons));
    }
    let agg_buttons = aggregate_mouse_buttons(table);
    if push_legacy_mice_packet(
        drivers::keyboard::MousePacket {
            buttons: agg_buttons,
            dx,
            dy,
            wheel,
        },
        blocking_legacy,
    ) {
        PENDING_LEGACY_MICE_SYNC.store(false, Ordering::Release);
    } else {
        PENDING_LEGACY_MICE_SYNC.store(true, Ordering::Release);
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
    let prev = MOUSE_PREV_BUTTONS.swap(agg_buttons as u32, Ordering::AcqRel) as u8;
    let mut emitted = emit_mouse_button_diff_locked(tv_sec, tv_usec, prev, agg_buttons);
    if is_mouse_abs_mode_latched() {
        // When `/dev/input/event1` is in absolute mode (either a USB tablet is
        // attached or an open client latched absolute capabilities), advertise
        // `ABS_X`/`ABS_Y` (and `REL_WHEEL`) rather than `REL_X`/`REL_Y`. Translate
        // relative PS/2 or USB mouse deltas into clamped absolute coordinates so
        // coexisting relative mice stay consistent with advertised capabilities.
        const REL_TO_ABS_STEP: i32 = 32;
        if dx != 0 {
            let prev_x = MOUSE_LAST_ABS_X.load(Ordering::Acquire);
            let next_x = prev_x
                .saturating_add((dx as i32).saturating_mul(REL_TO_ABS_STEP))
                .clamp(0, ABS_TABLET_MAX);
            if next_x != prev_x {
                MOUSE_LAST_ABS_X.store(next_x, Ordering::Release);
                publish_mouse_event_locked(InputEvent {
                    tv_sec,
                    tv_usec,
                    type_: EV_ABS,
                    code: ABS_X,
                    value: next_x,
                });
                emitted = true;
            }
        }
        if dy != 0 {
            let prev_y = MOUSE_LAST_ABS_Y.load(Ordering::Acquire);
            let next_y = prev_y
                .saturating_add((dy as i32).saturating_mul(REL_TO_ABS_STEP))
                .clamp(0, ABS_TABLET_MAX);
            if next_y != prev_y {
                MOUSE_LAST_ABS_Y.store(next_y, Ordering::Release);
                publish_mouse_event_locked(InputEvent {
                    tv_sec,
                    tv_usec,
                    type_: EV_ABS,
                    code: ABS_Y,
                    value: next_y,
                });
                emitted = true;
            }
        }
    } else {
        if dx != 0 {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_REL,
                code: REL_X,
                value: dx as i32,
            });
            emitted = true;
        }
        if dy != 0 {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_REL,
                code: REL_Y,
                value: dy as i32,
            });
            emitted = true;
        }
    }
    if wheel != 0 {
        publish_mouse_event_locked(InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_REL,
            code: REL_WHEEL,
            value: wheel as i32,
        });
        emitted = true;
    }
    if emitted {
        publish_mouse_event_locked(InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        schedule_evdev_wake_irq();
    }
}

/// IRQ-safe PS/2 mouse entry point (uses dedicated source key `0`).
pub fn push_mouse_packet_irq(buttons: u8, dx: i16, dy: i16, wheel: i8) {
    push_mouse_packet_for_source_irq(0, buttons, dx, dy, wheel);
}

/// Single-word atomic state packing `/dev/input/event1` hardware attachment,
/// latched client capability mode, and open mouse client count so open, close,
/// hot-plug, and unplug transitions are strictly linearizable with zero stale
/// overwrites:
///   bit  0     : `tablet_attached` (physical USB tablet presence)
///   bit  1     : `latched_abs` (active capability mode for `/dev/input/event1`)
///   bits 2..32 : `open_clients` (number of open `/dev/input/event1` clients)
const MOUSE_MODE_ATTACHED_BIT: u64 = 1 << 0;
const MOUSE_MODE_LATCHED_ABS_BIT: u64 = 1 << 1;
const MOUSE_MODE_OPEN_SHIFT: u32 = 2;
const MOUSE_MODE_OPEN_MAX: u64 = 0x3FFF_FFFF;
static MOUSE_MODE_STATE: AtomicU64 = AtomicU64::new(0);
static MOUSE_LAST_ABS_X: AtomicI32 = AtomicI32::new(ABS_TABLET_MAX / 2);
static MOUSE_LAST_ABS_Y: AtomicI32 = AtomicI32::new(ABS_TABLET_MAX / 2);

#[inline]
fn is_mouse_abs_mode_latched() -> bool {
    (MOUSE_MODE_STATE.load(Ordering::Acquire) & MOUSE_MODE_LATCHED_ABS_BIT) != 0
}

fn acquire_mouse_mode_client() -> Result<(), SyscallError> {
    MOUSE_MODE_STATE
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
            let open = cur >> MOUSE_MODE_OPEN_SHIFT;
            if open >= MOUSE_MODE_OPEN_MAX {
                return None;
            }
            let next_open = open.checked_add(1)?;
            let attached = (cur & MOUSE_MODE_ATTACHED_BIT) != 0;
            let latched = if open > 0 {
                (cur & MOUSE_MODE_LATCHED_ABS_BIT) != 0
            } else {
                attached
            };
            Some(
                (next_open << MOUSE_MODE_OPEN_SHIFT)
                    | if latched {
                        MOUSE_MODE_LATCHED_ABS_BIT
                    } else {
                        0
                    }
                    | if attached { MOUSE_MODE_ATTACHED_BIT } else { 0 },
            )
        })
        .map(|_| ())
        .map_err(|_| SyscallError::ENOMEM)
}

fn release_mouse_mode_client() {
    let _ = MOUSE_MODE_STATE.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
        let open = cur >> MOUSE_MODE_OPEN_SHIFT;
        let next_open = open.saturating_sub(1);
        let attached = (cur & MOUSE_MODE_ATTACHED_BIT) != 0;
        let latched = if next_open > 0 {
            (cur & MOUSE_MODE_LATCHED_ABS_BIT) != 0
        } else {
            attached
        };
        Some(
            (next_open << MOUSE_MODE_OPEN_SHIFT)
                | if latched {
                    MOUSE_MODE_LATCHED_ABS_BIT
                } else {
                    0
                }
                | if attached { MOUSE_MODE_ATTACHED_BIT } else { 0 },
        )
    });
}

/// Record whether an absolute USB HID tablet is currently attached to `/dev/input/event1`.
/// While any open `/dev/input/event1` client is active (`open_clients > 0`), the
/// latched capability mode stays pinned until the last open client closes.
pub fn set_abs_tablet_attached(attached: bool) {
    let _ = MOUSE_MODE_STATE.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
        let open = cur >> MOUSE_MODE_OPEN_SHIFT;
        let latched = if open > 0 {
            (cur & MOUSE_MODE_LATCHED_ABS_BIT) != 0
        } else {
            attached
        };
        Some(
            (open << MOUSE_MODE_OPEN_SHIFT)
                | if latched {
                    MOUSE_MODE_LATCHED_ABS_BIT
                } else {
                    0
                }
                | if attached { MOUSE_MODE_ATTACHED_BIT } else { 0 },
        )
    });
}

/// Lock-free per-source stash for tablet packets that arrive while
/// `MOUSE_EVDEV_LOCK` or `MOUSE_SOURCE_BUTTONS` is contended in IRQ context.
/// Packing layout (bit 63 = valid):
///   bits  0..16: source_key (u16)
///   bits 16..19: buttons (u8 & 0x7)
///   bits 19..34: x (u16 clamped 0..=32767)
///   bits 34..49: y (u16 clamped 0..=32767)
///   bits 49..57: wheel (i8 as u8)
///   bit  63    : valid (1)
const MAX_PENDING_TABLET_SOURCES: usize = 8;
const PENDING_TABLET_VALID: u64 = 1u64 << 63;
static PENDING_TABLET_PACKETS: [AtomicU64; MAX_PENDING_TABLET_SOURCES] =
    [const { AtomicU64::new(0) }; MAX_PENDING_TABLET_SOURCES];
static PENDING_TABLET_EVENTS: AtomicBool = AtomicBool::new(false);

#[inline]
fn pack_tablet_packet(source_key: u16, buttons: u8, x: u16, y: u16, wheel: i8) -> u64 {
    let cx = (x as i32).clamp(0, ABS_TABLET_MAX) as u64;
    let cy = (y as i32).clamp(0, ABS_TABLET_MAX) as u64;
    PENDING_TABLET_VALID
        | (source_key as u64)
        | (((buttons & 0x07) as u64) << 16)
        | (cx << 19)
        | (cy << 34)
        | (((wheel as u8) as u64) << 49)
}

#[inline]
fn unpack_tablet_packet(packed: u64) -> (u16, u8, u16, u16, i8) {
    let source_key = (packed & 0xFFFF) as u16;
    let buttons = ((packed >> 16) & 0x07) as u8;
    let x = ((packed >> 19) & 0x7FFF) as u16;
    let y = ((packed >> 34) & 0x7FFF) as u16;
    let wheel = ((packed >> 49) & 0xFF) as u8 as i8;
    (source_key, buttons, x, y, wheel)
}

fn stash_pending_tablet_packet_irq(source_key: u16, buttons: u8, x: u16, y: u16, wheel: i8) {
    let mut free_idx: Option<usize> = None;
    for (idx, slot) in PENDING_TABLET_PACKETS.iter().enumerate() {
        let mut cur = slot.load(Ordering::Acquire);
        if (cur & PENDING_TABLET_VALID) != 0 && (cur & 0xFFFF) as u16 == source_key {
            loop {
                let merged_wheel =
                    if (cur & PENDING_TABLET_VALID) != 0 && (cur & 0xFFFF) as u16 == source_key {
                        let (_, _, _, _, old_wheel) = unpack_tablet_packet(cur);
                        old_wheel.saturating_add(wheel)
                    } else {
                        wheel
                    };
                let packed = pack_tablet_packet(source_key, buttons, x, y, merged_wheel);
                match slot.compare_exchange_weak(cur, packed, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break,
                    Err(actual) => {
                        cur = actual;
                        if (cur & PENDING_TABLET_VALID) != 0 && (cur & 0xFFFF) as u16 != source_key
                        {
                            break;
                        }
                    }
                }
            }
            PENDING_TABLET_EVENTS.store(true, Ordering::Release);
            crate::scheduler_hook::request_soft_progress_from_irq();
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
            );
            return;
        }
        if (cur & PENDING_TABLET_VALID) == 0 && free_idx.is_none() {
            free_idx = Some(idx);
        }
    }
    let idx = free_idx.unwrap_or((source_key as usize) % MAX_PENDING_TABLET_SOURCES);
    let slot = &PENDING_TABLET_PACKETS[idx];
    let mut cur = slot.load(Ordering::Acquire);
    loop {
        let merged_wheel =
            if (cur & PENDING_TABLET_VALID) != 0 && (cur & 0xFFFF) as u16 == source_key {
                let (_, _, _, _, old_wheel) = unpack_tablet_packet(cur);
                old_wheel.saturating_add(wheel)
            } else {
                wheel
            };
        let packed = pack_tablet_packet(source_key, buttons, x, y, merged_wheel);
        match slot.compare_exchange_weak(cur, packed, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    PENDING_TABLET_EVENTS.store(true, Ordering::Release);
    crate::scheduler_hook::request_soft_progress_from_irq();
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES);
}

/// Atomically drain any stashed pending tablet packet for `source_key` and return
/// its accumulated relative wheel delta so coalesced motion never drops scroll ticks.
fn take_pending_tablet_wheel(source_key: u16) -> i8 {
    if !PENDING_TABLET_EVENTS.load(Ordering::Acquire) {
        return 0;
    }
    let mut wheel_acc = 0i8;
    for slot in &PENDING_TABLET_PACKETS {
        let mut cur = slot.load(Ordering::Acquire);
        while (cur & PENDING_TABLET_VALID) != 0 && (cur & 0xFFFF) as u16 == source_key {
            match slot.compare_exchange_weak(cur, 0, Ordering::AcqRel, Ordering::Acquire) {
                Ok(prev) => {
                    let (_, _, _, _, w) = unpack_tablet_packet(prev);
                    wheel_acc = wheel_acc.saturating_add(w);
                    break;
                }
                Err(actual) => cur = actual,
            }
        }
    }
    wheel_acc
}

/// Purge every stashed pointer packet belonging to disconnected xHCI `slot_id`
/// so a queued press cannot resurrect a removed source after disconnect drain.
fn clear_pending_pointer_slot(slot_id: u8) {
    if slot_id == 0 {
        return;
    }
    for slot in &PENDING_MOUSE_BUTTONS {
        let cur = slot.load(Ordering::Acquire);
        if (cur >> 8) as u8 == slot_id {
            let _ = slot.compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
    for slot in &PENDING_TABLET_PACKETS {
        let cur = slot.load(Ordering::Acquire);
        if (cur & PENDING_TABLET_VALID) != 0 {
            let key = (cur & 0xFFFF) as u16;
            if key != 0 && ((key >> 8) as u8) == slot_id {
                let _ = slot.compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Relaxed);
            }
        }
    }
}

fn apply_tablet_packet_locked(
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    source_key: u16,
    buttons: u8,
    x: u16,
    y: u16,
    wheel: i8,
    blocking_legacy: bool,
) {
    let now_ns = crate::time::realtime_ns();
    let tv_sec = (now_ns / 1_000_000_000) as i64;
    let tv_usec = ((now_ns % 1_000_000_000) / 1_000) as i64;
    let clean_buttons = buttons & 0x07;
    if let Some(entry) = table.iter_mut().flatten().find(|(k, _)| *k == source_key) {
        entry.1 = clean_buttons;
    } else if let Some(slot) = table.iter_mut().find(|s| s.is_none()) {
        *slot = Some((source_key, clean_buttons));
    }
    let agg_buttons = aggregate_mouse_buttons(table);
    let prev = MOUSE_PREV_BUTTONS.swap(agg_buttons as u32, Ordering::AcqRel) as u8;
    if agg_buttons != prev {
        if push_legacy_mice_packet(
            drivers::keyboard::MousePacket {
                buttons: agg_buttons,
                dx: 0,
                dy: 0,
                wheel: 0,
            },
            blocking_legacy,
        ) {
            PENDING_LEGACY_MICE_SYNC.store(false, Ordering::Release);
        } else {
            PENDING_LEGACY_MICE_SYNC.store(true, Ordering::Release);
            crate::scheduler_hook::request_soft_progress_from_irq();
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_STDIN_WAKES,
            );
        }
    }
    let mut emitted = emit_mouse_button_diff_locked(tv_sec, tv_usec, prev, agg_buttons);
    let ax = (x as i32).clamp(0, ABS_TABLET_MAX);
    let ay = (y as i32).clamp(0, ABS_TABLET_MAX);
    let prev_x = MOUSE_LAST_ABS_X.swap(ax, Ordering::AcqRel);
    let prev_y = MOUSE_LAST_ABS_Y.swap(ay, Ordering::AcqRel);
    if is_mouse_abs_mode_latched() {
        if ax != prev_x {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_ABS,
                code: ABS_X,
                value: ax,
            });
            emitted = true;
        }
        if ay != prev_y {
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_ABS,
                code: ABS_Y,
                value: ay,
            });
            emitted = true;
        }
    } else {
        // Existing open `/dev/input/event1` clients latched relative mode before
        // this tablet hot-plugged: translate tablet position deltas into REL_X/REL_Y
        // so advertised capabilities stay consistent until those clients close.
        const REL_TO_ABS_STEP: i32 = 32;
        if ax != prev_x {
            let raw_dx = ax.saturating_sub(prev_x);
            let mut dx = raw_dx / REL_TO_ABS_STEP;
            if dx == 0 {
                dx = raw_dx.signum();
            }
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_REL,
                code: REL_X,
                value: dx,
            });
            emitted = true;
        }
        if ay != prev_y {
            let raw_dy = ay.saturating_sub(prev_y);
            let mut dy = raw_dy / REL_TO_ABS_STEP;
            if dy == 0 {
                dy = raw_dy.signum();
            }
            publish_mouse_event_locked(InputEvent {
                tv_sec,
                tv_usec,
                type_: EV_REL,
                code: REL_Y,
                value: dy,
            });
            emitted = true;
        }
    }
    if wheel != 0 {
        publish_mouse_event_locked(InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_REL,
            code: REL_WHEEL,
            value: wheel as i32,
        });
        emitted = true;
    }
    if emitted {
        publish_mouse_event_locked(InputEvent {
            tv_sec,
            tv_usec,
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        schedule_evdev_wake_irq();
    }
}

fn drain_pending_tablet_packets_locked(
    table: &mut [Option<(u16, u8)>; MAX_MOUSE_SOURCES],
    blocking_legacy: bool,
) {
    if !PENDING_TABLET_EVENTS.swap(false, Ordering::AcqRel) {
        return;
    }
    for slot in &PENDING_TABLET_PACKETS {
        let packed = slot.swap(0, Ordering::AcqRel);
        if (packed & PENDING_TABLET_VALID) != 0 {
            let (source_key, buttons, x, y, wheel) = unpack_tablet_packet(packed);
            let slot_id = (source_key >> 8) as u8;
            if source_key != 0 && is_mouse_slot_disconnect_pending(slot_id) {
                continue;
            }
            apply_tablet_packet_locked(table, source_key, buttons, x, y, wheel, blocking_legacy);
        }
    }
}

/// IRQ-safe USB HID absolute tablet entry point (`ABS_X`/`ABS_Y` in `0..=32767`).
/// If either mouse lock is contended, retains the latest per-source tablet state
/// atomically and schedules a deferred drain so button releases are never lost.
pub fn push_tablet_packet_for_source_irq(source_key: u16, buttons: u8, x: u16, y: u16, wheel: i8) {
    set_abs_tablet_attached(true);
    let Some(_guard) = MOUSE_EVDEV_LOCK.try_lock() else {
        stash_pending_tablet_packet_irq(source_key, buttons, x, y, wheel);
        return;
    };
    let Some(mut table) = MOUSE_SOURCE_BUTTONS.try_lock() else {
        stash_pending_tablet_packet_irq(source_key, buttons, x, y, wheel);
        return;
    };
    if has_pending_mouse_disconnects() {
        drain_pending_mouse_disconnects_locked(&mut table, false);
    }
    drain_pending_mouse_buttons_locked(&mut table, false);
    let stashed_wheel = take_pending_tablet_wheel(source_key);
    if PENDING_TABLET_EVENTS.load(Ordering::Acquire) {
        drain_pending_tablet_packets_locked(&mut table, false);
    }
    apply_tablet_packet_locked(
        &mut table,
        source_key,
        buttons,
        x,
        y,
        wheel.saturating_add(stashed_wheel),
        false,
    );
}

/// Remove every tracked USB HID mouse source belonging to disconnected xHCI
/// `slot_id` and emit button-up transitions for any buttons no longer held by
/// another attached pointer device (on both `/dev/input/event1` and `/dev/input/mice`).
/// If the event lock is currently contended, queues `slot_id` for process-context
/// retry via `drain_pending_mouse_disconnects()`.
pub fn disconnect_mouse_slot_irq(slot_id: u8) {
    if slot_id == 0 {
        return;
    }
    clear_pending_pointer_slot(slot_id);
    let Some(_guard) = MOUSE_EVDEV_LOCK.try_lock() else {
        enqueue_pending_mouse_disconnect(slot_id);
        return;
    };
    let Some(mut table) = MOUSE_SOURCE_BUTTONS.try_lock() else {
        enqueue_pending_mouse_disconnect(slot_id);
        return;
    };
    if has_pending_mouse_disconnects() {
        drain_pending_mouse_disconnects_locked(&mut table, false);
    }
    let _ = remove_mouse_slot_and_publish_locked(slot_id, &mut table, false);
}

/// Current write head of `/dev/input/event1` used to initialize each new open FD's read cursor.
pub fn mouse_evdev_current_head() -> u64 {
    MOUSE_EVDEV_HEAD.load(Ordering::Acquire)
}

/// Non-blocking read of 24-byte `struct input_event` records from `/dev/input/event1`
/// using a caller-owned per-open-FD cursor so concurrent readers never steal each other's events.
pub fn read_mouse_evdev_with_cursor(
    cursor_ref: &mut u64,
    buf: &mut [u8],
) -> Result<usize, SyscallError> {
    drain_pending_mouse_disconnects();
    if buf.len() < INPUT_EVENT_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let max_events = buf.len() / INPUT_EVENT_SIZE;
    let mut written = 0usize;
    let mut cursor = *cursor_ref;
    let head = MOUSE_EVDEV_HEAD.load(Ordering::Acquire);
    let oldest = head.saturating_sub(EVDEV_RING_CAPACITY as u64);
    if cursor < oldest {
        cursor = oldest;
    }
    while written < max_events && cursor < head {
        match MOUSE_EVDEV_RING[(cursor as usize) & EVDEV_RING_MASK].read(cursor) {
            SlotReadResult::Ready(ev) => {
                let off = written * INPUT_EVENT_SIZE;
                buf[off..off + INPUT_EVENT_SIZE].copy_from_slice(&ev.to_le_bytes());
                written += 1;
                cursor = cursor.wrapping_add(1);
            }
            SlotReadResult::Overwritten => {
                cursor = MOUSE_EVDEV_HEAD
                    .load(Ordering::Acquire)
                    .saturating_sub(EVDEV_RING_CAPACITY as u64);
            }
            SlotReadResult::NotYetPublished => break,
        }
    }
    *cursor_ref = cursor;
    if written == 0 {
        Err(SyscallError::EAGAIN)
    } else {
        Ok(written * INPUT_EVENT_SIZE)
    }
}

/// Non-blocking read of 24-byte `struct input_event` records using the legacy shared tail cursor.
pub fn read_mouse_evdev(buf: &mut [u8]) -> Result<usize, SyscallError> {
    let mut cursor = MOUSE_EVDEV_TAIL.load(Ordering::Acquire);
    let res = read_mouse_evdev_with_cursor(&mut cursor, buf);
    MOUSE_EVDEV_TAIL.store(cursor, Ordering::Release);
    res
}

/// Inject 24-byte `struct input_event` records into `/dev/input/event1`.
pub fn write_mouse_evdev(data: &[u8]) -> Result<usize, SyscallError> {
    if data.is_empty() || (data.len() % INPUT_EVENT_SIZE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let count = (data.len() / INPUT_EVENT_SIZE).min(MAX_WRITE_EVENTS);
    with_mouse_evdev_lock(|| {
        for i in 0..count {
            let mut raw = [0u8; INPUT_EVENT_SIZE];
            raw.copy_from_slice(&data[i * INPUT_EVENT_SIZE..(i + 1) * INPUT_EVENT_SIZE]);
            publish_mouse_event_locked(InputEvent::from_le_bytes(&raw));
        }
    });
    notify_evdev_waiters_process_context();
    Ok(count * INPUT_EVENT_SIZE)
}

/// Non-blocking read of 3-byte standard PS/2 mouse packets from `/dev/input/mice`.
pub fn read_input_mice(buf: &mut [u8]) -> Result<usize, SyscallError> {
    drain_pending_mouse_disconnects();
    if buf.len() < 3 {
        return Err(SyscallError::EINVAL);
    }
    let mut written = 0usize;
    while written + 3 <= buf.len() {
        let Some(pkt) = drivers::keyboard::pop_mouse_packet() else {
            break;
        };
        let mut flags: u8 = 0x08 | (pkt.buttons & 0x07);
        if pkt.dx < 0 {
            flags |= 0x10;
        }
        // PS/2 wire protocol uses positive-up Y sign bit.
        let ps2_dy = pkt.dy.saturating_neg();
        if ps2_dy < 0 {
            flags |= 0x20;
        }
        buf[written] = flags;
        buf[written + 1] = pkt.dx as u8;
        buf[written + 2] = ps2_dy as u8;
        written += 3;
    }
    if written == 0 {
        Err(SyscallError::EAGAIN)
    } else {
        Ok(written)
    }
}

/// Handle Linux `EVIOC*` ioctls for `/dev/input/event1` (mouse/pointer device).
pub fn handle_mouse_evdev_ioctl(cmd: u64, arg: u64) -> Result<usize, SyscallError> {
    let dir = ((cmd >> 30) & 0x3) as u32;
    let size = ((cmd >> 16) & 0x3FFF) as usize;
    let ty = ((cmd >> 8) & 0xFF) as u8;
    let nr = (cmd & 0xFF) as u8;
    if ty != b'E' {
        return Err(SyscallError::ENOTTY);
    }
    if arg == 0 {
        return Err(SyscallError::EFAULT);
    }
    match (dir, nr) {
        (2, 0x01) if size == 4 => {
            crate::usercopy::copy_to_user_safe(
                arg as *mut u8,
                &EVDEV_PROTOCOL_VERSION.to_le_bytes(),
            )
            .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        (2, 0x02) if size == 8 => {
            let mut id = [0u8; 8];
            id[0..2].copy_from_slice(&BUS_I8042.to_le_bytes());
            id[2..4].copy_from_slice(&0x0002u16.to_le_bytes());
            id[4..6].copy_from_slice(&0x0001u16.to_le_bytes());
            id[6..8].copy_from_slice(&0x0100u16.to_le_bytes());
            crate::usercopy::copy_to_user_safe(arg as *mut u8, &id)
                .map_err(|_| SyscallError::EFAULT)?;
            Ok(0)
        }
        (2, 0x06) => {
            let name = b"Nilix PS/2 & USB HID Mouse\0";
            let n = name.len().min(size);
            if n > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &name[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        (2, 0x07) => {
            let phys = b"isa0060/serio1/input0\0";
            let n = phys.len().min(size);
            if n > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &phys[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        (2, 0x08) => {
            let uniq = b"\0";
            let n = uniq.len().min(size);
            if n > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &uniq[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        // EVIOCGKEY(len): live button bitmap from aggregate pointer button state.
        (2, 0x18) => {
            let mut bits = [0u8; 96];
            let buttons = MOUSE_PREV_BUTTONS.load(Ordering::Acquire);
            for (mask, code) in [
                (1u32 << 0, BTN_LEFT),
                (1u32 << 1, BTN_RIGHT),
                (1u32 << 2, BTN_MIDDLE),
            ] {
                if (buttons & mask) != 0 {
                    let byte_idx = (code / 8) as usize;
                    if byte_idx < bits.len() {
                        bits[byte_idx] |= 1u8 << (code % 8);
                    }
                }
            }
            let n = size.min(bits.len());
            if n > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &bits[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        (2, 0x09) | (2, 0x19..=0x1B) => {
            let zeros = [0u8; 96];
            let n = size.min(zeros.len());
            if n > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &zeros[..n])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(n)
        }
        (2, 0x20..=0x3F) => {
            let ev_type = (nr - 0x20) as u16;
            let abs_attached = is_mouse_abs_mode_latched();
            let mut bits = [0u8; 96];
            match ev_type {
                0 => {
                    bits[0] = (1 << EV_SYN) | (1 << EV_KEY) | (1 << EV_REL);
                    if abs_attached {
                        bits[0] |= 1 << EV_ABS;
                    }
                }
                EV_REL => {
                    if !abs_attached {
                        bits[0] = (1 << REL_X) | (1 << REL_Y);
                    }
                    bits[1] = 1 << (REL_WHEEL - 8);
                }
                EV_ABS if abs_attached => {
                    bits[0] = (1 << ABS_X) | (1 << ABS_Y);
                }
                EV_KEY => {
                    for code in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE] {
                        let byte_idx = (code / 8) as usize;
                        if byte_idx < bits.len() {
                            bits[byte_idx] |= 1u8 << (code % 8);
                        }
                    }
                }
                _ => {}
            }
            let copy_len = size.min(bits.len());
            if copy_len > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &bits[..copy_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(copy_len)
        }
        // EVIOCGABS(axis): _IOR('E', 0x40 + axis, struct input_absinfo) (24 bytes)
        (2, 0x40..=0x7F) => {
            if !is_mouse_abs_mode_latched() {
                return Err(SyscallError::EINVAL);
            }
            let axis = (nr - 0x40) as u16;
            let mut raw = [0u8; 24];
            if axis == ABS_X || axis == ABS_Y {
                let val = if axis == ABS_X {
                    MOUSE_LAST_ABS_X.load(Ordering::Acquire)
                } else {
                    MOUSE_LAST_ABS_Y.load(Ordering::Acquire)
                };
                raw[0..4].copy_from_slice(&val.to_le_bytes());
                raw[4..8].copy_from_slice(&0i32.to_le_bytes()); // minimum
                raw[8..12].copy_from_slice(&ABS_TABLET_MAX.to_le_bytes()); // maximum
            }
            let copy_len = size.min(raw.len());
            if copy_len > 0 {
                crate::usercopy::copy_to_user_safe(arg as *mut u8, &raw[..copy_len])
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(0)
        }
        _ => Err(SyscallError::ENOTTY),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    static EVDEV_TEST_LOCK: Mutex<()> = Mutex::new(());
    const EVIOCGRAB: u64 = (1u64 << 30) | (4u64 << 16) | ((b'E' as u64) << 8) | 0x90;
    const EVIOCREVOKE: u64 = EVIOCGRAB + 1;

    #[test]
    fn ps2_scancode_set1_and_extended_translation() {
        let state = AtomicU32::new(0);
        // 'A' (0x1E) press & release
        assert_eq!(translate_ps2_scancode_stateful(&state, 0x1E), Some((30, 1)));
        assert_eq!(translate_ps2_scancode_stateful(&state, 0x9E), Some((30, 0)));
        // Extended Arrow Up (0xE0, 0x48) press & release (0xE0, 0xC8)
        assert_eq!(translate_ps2_scancode_stateful(&state, 0xE0), None);
        assert_eq!(
            translate_ps2_scancode_stateful(&state, 0x48),
            Some((103, 1))
        );
        assert_eq!(translate_ps2_scancode_stateful(&state, 0xE0), None);
        assert_eq!(
            translate_ps2_scancode_stateful(&state, 0xC8),
            Some((103, 0))
        );
        // InputEvent wire roundtrip
        let ev = InputEvent {
            tv_sec: 1234,
            tv_usec: 567890,
            type_: EV_KEY,
            code: 30,
            value: 1,
        };
        assert_eq!(InputEvent::from_le_bytes(&ev.to_le_bytes()), ev);
    }

    #[test]
    fn evdev_endpoint_write_and_read_isolation() {
        let _lock = EVDEV_TEST_LOCK.lock();
        let client_a = EvdevEndpoint::open_new().expect("open client A");
        let client_b = EvdevEndpoint::open_new().expect("open client B");
        let ev = InputEvent {
            tv_sec: 10,
            tv_usec: 20,
            type_: EV_KEY,
            code: 28,
            value: 1,
        };
        assert_eq!(client_a.write(&ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));

        let mut buf_a = [0u8; INPUT_EVENT_SIZE];
        let mut buf_b = [0u8; INPUT_EVENT_SIZE];
        assert_eq!(client_a.read(&mut buf_a, true), Ok(INPUT_EVENT_SIZE));
        assert_eq!(client_b.read(&mut buf_b, true), Ok(INPUT_EVENT_SIZE));
        assert_eq!(InputEvent::from_le_bytes(&buf_a), ev);
        assert_eq!(InputEvent::from_le_bytes(&buf_b), ev);
        assert_eq!(client_a.read(&mut buf_a, true), Err(SyscallError::EAGAIN));

        // Exclusive EVIOCGRAB: client A grabs, client B gets EBUSY and sees no events,
        // dropping client A automatically releases the grab for client B.
        assert_eq!(
            handle_evdev_ioctl(client_a.client_id(), EVIOCGRAB, 1),
            Ok(0)
        );
        assert_eq!(
            handle_evdev_ioctl(client_b.client_id(), EVIOCGRAB, 1),
            Err(SyscallError::EBUSY)
        );
        assert_eq!(client_a.write(&ev.to_le_bytes()), Ok(INPUT_EVENT_SIZE));
        assert!(!poll_evdev_client(client_b.client_id()).readable);
        assert_eq!(client_b.read(&mut buf_b, true), Err(SyscallError::EAGAIN));
        assert!(poll_evdev_client(client_a.client_id()).readable);
        assert_eq!(client_a.read(&mut buf_a, true), Ok(INPUT_EVENT_SIZE));
        drop(client_a);
        assert!(!poll_evdev_client(client_b.client_id()).readable);
        assert_eq!(client_b.read(&mut buf_b, true), Err(SyscallError::EAGAIN));
    }

    #[test]
    fn grab_release_skips_private_events_only_on_the_grabbed_device() {
        let _lock = EVDEV_TEST_LOCK.lock();
        let mut events = [0u8; 10 * INPUT_EVENT_SIZE];
        let mut buf = [0u8; 10 * INPUT_EVENT_SIZE];
        for mouse in [false, true] {
            for (i, record) in events.chunks_exact_mut(INPUT_EVENT_SIZE).enumerate() {
                let event = InputEvent {
                    tv_sec: 1,
                    tv_usec: i as i64,
                    type_: EV_KEY,
                    code: if mouse { BTN_LEFT } else { 30 },
                    value: 1 - (i % 2) as i32,
                };
                record.copy_from_slice(&event.to_le_bytes());
            }
            for release in [Some(EVIOCGRAB), None, Some(EVIOCREVOKE)] {
                let owner = EvdevEndpoint::open_with_kind(mouse).unwrap();
                let peer = EvdevEndpoint::open_with_kind(mouse).unwrap();
                let other = EvdevEndpoint::open_with_kind(!mouse).unwrap();
                assert_eq!(handle_evdev_ioctl(owner.client_id(), EVIOCGRAB, 1), Ok(0));
                assert_eq!(owner.write(&events), Ok(events.len()));
                assert_eq!(other.write(&events), Ok(events.len()));
                assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
                if let Some(cmd) = release {
                    assert_eq!(handle_evdev_ioctl(owner.client_id(), cmd, 0), Ok(0));
                    if cmd == EVIOCGRAB {
                        assert_eq!(owner.read(&mut buf, true), Ok(events.len()));
                        assert_eq!(buf, events);
                    }
                } else {
                    drop(owner);
                }
                assert!(!poll_evdev_client(peer.client_id()).readable);
                assert_eq!(peer.read(&mut buf, true), Err(SyscallError::EAGAIN));
                assert_eq!(other.read(&mut buf, true), Ok(events.len()));
                assert_eq!(
                    peer.write(&events[..INPUT_EVENT_SIZE]),
                    Ok(INPUT_EVENT_SIZE)
                );
                assert_eq!(peer.read(&mut buf, true), Ok(INPUT_EVENT_SIZE));
            }
        }
    }

    #[test]
    fn shared_blocking_reader_parks_until_copyout_then_waits_for_input() {
        use std::sync::mpsc;
        use std::time::Duration;

        let _lock = EVDEV_TEST_LOCK.lock();
        let first = EvdevEndpoint::open_new().unwrap();
        let second = first.clone();
        let event = [0u8; INPUT_EVENT_SIZE];
        first.write(&event).unwrap();
        let (start, started) = mpsc::channel();
        let (park, parked) = mpsc::channel();
        let (resume, resumed) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        let reader = std::thread::spawn(move || {
            started.recv_timeout(timeout).unwrap();
            let mut buf = [0; INPUT_EVENT_SIZE];
            assert_eq!(second.read(&mut buf, true), Err(SyscallError::EAGAIN));
            // Hosted tests lack scheduler hooks. Park the thread on a channel
            // and let the real queue epoch determine whether a wake occurred.
            second.read_with_wait(&mut buf, false, &mut |_| Ok(()), |queue, epoch| {
                assert_eq!(queue.wake_epoch(), epoch);
                park.send(core::ptr::eq(queue, &second.inner.read_waiters))
                    .unwrap();
                resumed.recv_timeout(timeout).unwrap();
                queue.wait_since(epoch, None)
            })
        });
        let mut buf = [0; INPUT_EVENT_SIZE];
        let result = first.read_with_commit(&mut buf, false, &mut |_| {
            start.send(()).unwrap();
            assert!(parked.recv_timeout(timeout).unwrap());
            Ok(())
        });
        assert_eq!(result, Ok(INPUT_EVENT_SIZE));
        resume.send(()).unwrap();
        assert!(!parked.recv_timeout(timeout).unwrap());
        assert!(!first.inner.read_in_flight.load(Ordering::Acquire));
        first.write(&event).unwrap();
        resume.send(()).unwrap();
        assert_eq!(reader.join().unwrap(), Ok(INPUT_EVENT_SIZE));
    }

    #[test]
    fn contended_mouse_release_reaches_next_packet_or_deferred_drain() {
        let _lock = EVDEV_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let mouse = EvdevEndpoint::open_new_mouse().unwrap();
        let mut buf = [0; INPUT_EVENT_SIZE * 2];
        for deferred in [false, true] {
            push_mouse_packet_irq(1, 0, 0, 0);
            assert_eq!(mouse.read(&mut buf, true), Ok(buf.len()));
            if deferred {
                let _guard = MOUSE_SOURCE_BUTTONS.lock();
                push_mouse_packet_irq(0, 0, 0, 0);
            } else {
                let _guard = MOUSE_EVDEV_LOCK.lock();
                push_mouse_packet_irq(0, 0, 0, 0);
            }
            assert_eq!(mouse.read(&mut buf, true), Err(SyscallError::EAGAIN));
            if deferred {
                drain_pending_mouse_disconnects();
            } else {
                // Another pointer's packet cannot itself release a PS/2 button.
                push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
            }
            assert_eq!(mouse.read(&mut buf, true), Ok(buf.len()));
            let release = InputEvent::from_le_bytes(buf[..INPUT_EVENT_SIZE].try_into().unwrap());
            assert_eq!(
                (release.type_, release.code, release.value),
                (EV_KEY, BTN_LEFT, 0)
            );
            let sync = InputEvent::from_le_bytes(buf[INPUT_EVENT_SIZE..].try_into().unwrap());
            assert_eq!((sync.type_, sync.code), (EV_SYN, SYN_REPORT));
        }
        {
            let _guard = MOUSE_EVDEV_LOCK.lock();
            push_mouse_packet_for_source_irq(0x103, 1, 0, 0, 0);
            push_mouse_packet_for_source_irq(0x103, 0, 0, 0, 0);
        }
        drain_pending_mouse_disconnects();
        assert_eq!(mouse.read(&mut buf, true), Err(SyscallError::EAGAIN));
        disconnect_mouse_slot_irq(1);
    }
}
