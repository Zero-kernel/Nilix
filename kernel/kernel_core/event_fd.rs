//! Linux-compatible `eventfd(2)`, `timerfd(2)`, and `signalfd(2)` core engines.
//!
//! All three descriptors integrate directly with Nilix's unified [`WaitKey`]
//! notification hub so `poll(2)`, `select(2)`, `epoll_wait(2)`, and blocking
//! `read(2)`/`write(2)` all wake with sub-millisecond event-driven latency.
//!
//! # Architecture & Safety Invariants
//!
//! - **Zero boot-time heap**: `EVENTFD_TABLE`, `TIMERFD_TABLE`, and
//!   `SIGNALFD_TABLE` are `const`-initialized `AdmittedMap`s.
//! - **Zero idle overhead**:
//!   - `on_timer_tick()` performs a single lock-free `Acquire` load of
//!     `NEXT_TIMERFD_EXPIRY_NS` (`u64::MAX` when no timerfd is armed).
//!   - `signal::send_signal_inner()` performs a single lock-free `Acquire` load
//!     of `ACTIVE_SIGNALFDS` (`0` when no signalfd exists).
//! - **Usercopy outside locks with `EFAULT` rollback**: every `read_with_commit`
//!   claims data under its leaf lock, releases all locks, runs `copyout`, and
//!   rolls back on `EFAULT` so counters, expirations, and signals are never lost.
//! - **Strict lock hierarchy**:
//!   Never hold `EVENTFD_TABLE`/`TIMERFD_TABLE`/`SIGNALFD_TABLE` or any instance
//!   `inner` lock while calling `wait_q.wake_*`, `wait_key::notify_wait_key`,
//!   `epoll::detach_watches_for_wait_key`, or locking any `Process`.

use crate::resource_owner::{current_effective_host_principal, resolve_process_host_euid};
use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal, UNMAPPED_HOST_UID,
};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedMap, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

use crate::poll::PollStatus;
use crate::process::{current_pid, get_process};
use crate::signal::{SigInfo, Signal};
use crate::syscall::SyscallError;
use crate::wait_key::{self, WaitKey};

// ============================================================================
// Linux x86-64 ABI Constants
// ============================================================================

/// `eventfd2(2)` flags (Linux x86-64 ABI).
pub const EFD_SEMAPHORE: u32 = 1;
pub const EFD_NONBLOCK: u32 = 0o4000;
pub const EFD_CLOEXEC: u32 = 0o200_0000;
pub const EFD_VALID_FLAGS: u32 = EFD_SEMAPHORE | EFD_NONBLOCK | EFD_CLOEXEC;

/// `timerfd_create(2)` flags (Linux x86-64 ABI).
pub const TFD_NONBLOCK: u32 = 0o4000;
pub const TFD_CLOEXEC: u32 = 0o200_0000;
pub const TFD_VALID_CREATE_FLAGS: u32 = TFD_NONBLOCK | TFD_CLOEXEC;

/// `timerfd_settime(2)` flags (Linux x86-64 ABI).
pub const TFD_TIMER_ABSTIME: u32 = 1;
pub const TFD_TIMER_CANCEL_ON_SET: u32 = 2;
pub const TFD_VALID_SETTIME_FLAGS: u32 = TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET;

/// `signalfd4(2)` flags (Linux x86-64 ABI).
pub const SFD_NONBLOCK: u32 = 0o4000;
pub const SFD_CLOEXEC: u32 = 0o200_0000;
pub const SFD_VALID_FLAGS: u32 = SFD_NONBLOCK | SFD_CLOEXEC;

/// Supported Linux clock IDs for `timerfd_create(2)`.
pub const CLOCK_REALTIME: i32 = 0;
pub const CLOCK_MONOTONIC: i32 = 1;
pub const CLOCK_BOOTTIME: i32 = 7;

/// Global per-family instance caps (Linux 7.x-aligned, DoS-bounded).
pub const EVENTFD_MAX_INSTANCES: usize = 4096;
pub const TIMERFD_MAX_INSTANCES: usize = 4096;
pub const SIGNALFD_MAX_INSTANCES: usize = 4096;
/// Minimum non-zero periodic `timerfd` interval (10 us) to prevent 1 ns storm DoS (#442).
pub const MIN_TIMERFD_INTERVAL_NS: u64 = 10_000;
/// Root reserve per descriptor family so colluding unprivileged UIDs cannot starve root.
pub const EVENT_FD_ROOT_RESERVE: usize = 256;

const NS_PER_SEC: u64 = 1_000_000_000;
const O_NONBLOCK_FLAG: u32 = 0o4000;

/// Shared S7 ledgers for `eventfd`, `timerfd`, `signalfd`, and `pidfd`
/// instance quotas (effective host UID, 1/4 per-UID share, `EVENT_FD_ROOT_RESERVE`
/// reserved exclusively for initial-`user_ns` host root).
static EVENTFD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::EventFdInstance, HeapClass::SocketObject);
static TIMERFD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::TimerFdInstance, HeapClass::SocketObject);
static SIGNALFD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::SignalFdInstance, HeapClass::SocketObject);
static PIDFD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::PidFdInstance, HeapClass::SocketObject);

#[inline]
fn map_eventfd_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENFILE,
    }
}

struct RegisteredEventInstance<T> {
    inst: Arc<T>,
    _quota: LedgerGuard<'static>,
}

/// Generic registry table enforcing a global cap, a per-unprivileged-host-UID
/// 1/4 share, and an initial-`user_ns` root reserve via S7 [`ResourceLedger`] (#442, #685).
struct QuotaInstanceTable<T, const MAX: usize> {
    instances: AdmittedMap<u64, RegisteredEventInstance<T>>,
    ledger: &'static ResourceLedger,
}

impl<T, const MAX: usize> QuotaInstanceTable<T, MAX> {
    const PER_UID_CAP: usize = MAX / 4;
    const ROOT_RESERVE: usize = EVENT_FD_ROOT_RESERVE;
    const POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
        MAX as u64,
        Self::ROOT_RESERVE as u64,
        Self::PER_UID_CAP as u64,
    );

    const fn new(ledger: &'static ResourceLedger) -> Self {
        Self {
            instances: AdmittedMap::new(HeapClass::SocketObject),
            ledger,
        }
    }

    #[cfg(test)]
    fn check_quota(total_live: usize, uid_live: usize, host_uid: u32) -> Result<(), SyscallError> {
        let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
        ResourceLedger::check_policy_only(
            total_live as u64,
            uid_live as u64,
            principal,
            1,
            Self::POLICY,
        )
        .map_err(map_eventfd_ledger_err)
    }

    #[cfg(test)]
    fn uid_count(&self, host_uid: u32) -> usize {
        self.ledger.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
    }

    fn try_register(
        &mut self,
        id: u64,
        inst: Arc<T>,
        principal: ResourcePrincipal,
    ) -> Result<
        Option<mm::admitted::RetiredAdmittedMapCapacity<u64, RegisteredEventInstance<T>>>,
        SyscallError,
    > {
        let prepared = self
            .instances
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let quota = self
            .ledger
            .try_reserve(principal, 1, Self::POLICY)
            .map_err(map_eventfd_ledger_err)?;
        let retired = if let Some(p) = prepared {
            Some(
                self.instances
                    .install_prepared_deferred(p)
                    .map_err(|_| SyscallError::ENOMEM)?,
            )
        } else {
            None
        };
        self.instances
            .insert_unique_reserved(
                id,
                RegisteredEventInstance {
                    inst,
                    _quota: quota,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(retired)
    }

    fn unregister(&mut self, id: u64) -> Option<Arc<T>> {
        self.instances
            .remove_retaining_capacity(&id)
            .map(|entry| entry.inst)
    }
}

/// Exact Linux x86-64 wire size of `struct signalfd_siginfo`.
pub const SIGNALFD_SIGINFO_SIZE: usize = 128;

// ============================================================================
// 1. EventFd Engine
// ============================================================================

struct EventFdInner {
    count: u64,
    closed: bool,
    rx_waiters: u32,
    tx_waiters: u32,
}

/// Core kernel object for one `eventfd(2)` instance.
pub struct EventFdInstance {
    pub id: u64,
    semaphore: bool,
    quota_host_uid: u32,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    rx_seq: AtomicU64,
    tx_seq: AtomicU64,
    rx_wait: net::WaitQueue,
    tx_wait: net::WaitQueue,
    inner: Mutex<EventFdInner>,
    _arc_charge: HeapCharge,
}

struct BlockingWaiterGuard<'a>(&'a AtomicUsize);

impl<'a> BlockingWaiterGuard<'a> {
    #[inline]
    fn enter(counter: &'a AtomicUsize) -> Self {
        // lint-fetch-add: allow (bounded active blocking waiter count <= max live tasks)
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for BlockingWaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct EventFdInnerWaiterGuard<'a> {
    inner: &'a Mutex<EventFdInner>,
    is_rx: bool,
}

impl<'a> EventFdInnerWaiterGuard<'a> {
    #[inline]
    fn enter(inner: &'a Mutex<EventFdInner>, is_rx: bool) -> Self {
        let mut g = inner.lock();
        if is_rx {
            g.rx_waiters = g.rx_waiters.saturating_add(1);
        } else {
            g.tx_waiters = g.tx_waiters.saturating_add(1);
        }
        drop(g);
        Self { inner, is_rx }
    }
}

impl Drop for EventFdInnerWaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let mut g = self.inner.lock();
        if self.is_rx {
            g.rx_waiters = g.rx_waiters.saturating_sub(1);
        } else {
            g.tx_waiters = g.tx_waiters.saturating_sub(1);
        }
    }
}

impl EventFdInstance {
    fn try_new_arc(
        id: u64,
        initval: u32,
        semaphore: bool,
        nonblock: bool,
        quota_host_uid: u32,
    ) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            id,
            semaphore,
            quota_host_uid,
            nonblock: AtomicBool::new(nonblock),
            refcount: AtomicUsize::new(1),
            rx_seq: AtomicU64::new(0),
            tx_seq: AtomicU64::new(0),
            rx_wait: net::WaitQueue::new(HeapClass::SocketObject),
            tx_wait: net::WaitQueue::new(HeapClass::SocketObject),
            inner: Mutex::new(EventFdInner {
                count: initval as u64,
                closed: false,
                rx_waiters: 0,
                tx_waiters: 0,
            }),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "EventFdInstance refcount underflow");
        prev.saturating_sub(1)
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    fn bump_rx_seq(&self) {
        let _ = self
            .rx_seq
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            });
    }

    #[inline]
    fn bump_tx_seq(&self) {
        let _ = self
            .tx_seq
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            });
    }

    /// Compute readiness for `poll`/`select`/`epoll`.
    pub fn poll_readiness(&self) -> PollStatus {
        let g = self.inner.lock();
        if g.closed {
            return PollStatus {
                readable: true,
                writable: false,
                hup: true,
                err: false,
                rdhup: false,
            };
        }
        PollStatus {
            readable: g.count > 0,
            writable: g.count < u64::MAX - 1,
            hup: false,
            err: g.count == u64::MAX,
            rdhup: false,
        }
    }

    /// Single-lock fast `write(2)` state update for callers holding `FilesTable`
    /// lock (leaf `self.inner.lock()` only; never wakes or notifies inside lock).
    /// Returns `Some(Ok(has_rx_waiters))` on immediate commit, `Some(Err(e))` on
    /// immediate error, or `None` when blocking is needed.
    #[inline]
    pub fn try_write_u64_in_lock(&self, add: u64) -> Option<Result<bool, SyscallError>> {
        if add == u64::MAX {
            return Some(Err(SyscallError::EINVAL));
        }
        let mut g = self.inner.lock();
        if g.closed {
            return Some(Err(SyscallError::EBADF));
        }
        let max_room = (u64::MAX - 1).saturating_sub(g.count);
        if add <= max_room {
            g.count += add;
            return Some(Ok(add > 0 && g.rx_waiters != 0));
        }
        drop(g);
        if self.is_nonblock() {
            return Some(Err(SyscallError::EAGAIN));
        }
        None
    }

    /// Post-lock wake helper paired with [`Self::try_write_u64_in_lock`].
    #[inline]
    pub fn finish_write_rx_wake(&self) {
        self.bump_rx_seq();
        self.rx_wait.wake_all();
    }

    /// Single-lock fast `read(2)` claim for callers holding `FilesTable` lock
    /// (leaf `self.inner.lock()` only; never copies to user or wakes inside lock).
    /// Returns `Some(Ok((val, need_rx_wake, need_tx_wake)))`, `Some(Err(e))`,
    /// or `None` when blocking is needed.
    #[inline]
    pub fn try_claim_u64_in_lock(&self) -> Option<Result<(u64, bool, bool), SyscallError>> {
        let mut g = self.inner.lock();
        if g.closed {
            return Some(Err(SyscallError::EBADF));
        }
        if g.count > 0 {
            let (val, remaining) = if self.semaphore {
                g.count -= 1;
                (1u64, g.count)
            } else {
                let v = g.count;
                g.count = 0;
                (v, 0u64)
            };
            return Some(Ok((
                val,
                remaining > 0 && g.rx_waiters != 0,
                g.tx_waiters != 0,
            )));
        }
        drop(g);
        if self.is_nonblock() {
            return Some(Err(SyscallError::EAGAIN));
        }
        None
    }

    /// Post-lock wake helper paired with [`Self::try_claim_u64_in_lock`].
    #[inline]
    pub fn finish_read_wakes(&self, need_rx_wake: bool, need_tx_wake: bool) {
        if need_rx_wake {
            self.bump_rx_seq();
            self.rx_wait.wake_one();
        }
        if need_tx_wake {
            self.bump_tx_seq();
            self.tx_wait.wake_all();
        }
    }

    /// Roll back a claimed counter value on `copy_to_user` `EFAULT`.
    pub fn rollback_read_u64(&self, val: u64) {
        {
            let mut g = self.inner.lock();
            if !g.closed {
                g.count = g.count.saturating_add(val).min(u64::MAX - 1);
            }
        }
        self.bump_rx_seq();
        self.rx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::EventFd(self.id));
    }

    /// Non-blocking fast-leaf `read(2)` on an `eventfd`. Returns `None` only
    /// when `count == 0` and `!self.is_nonblock()` (must sleep via full path).
    #[inline]
    pub fn try_read_nonblock_with_commit(
        &self,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Option<Result<usize, SyscallError>> {
        if buf_len < 8 {
            return Some(Err(SyscallError::EINVAL));
        }
        let claimed = {
            let mut g = self.inner.lock();
            if g.closed {
                return Some(Err(SyscallError::EBADF));
            }
            if g.count > 0 {
                let (val, remaining) = if self.semaphore {
                    g.count -= 1;
                    (1u64, g.count)
                } else {
                    let v = g.count;
                    g.count = 0;
                    (v, 0u64)
                };
                Some((val, remaining, g.rx_waiters != 0, g.tx_waiters != 0))
            } else {
                None
            }
        };
        let Some((val, remaining, has_rx_waiters, has_tx_waiters)) = claimed else {
            if self.is_nonblock() {
                return Some(Err(SyscallError::EAGAIN));
            }
            return None;
        };
        let bytes = val.to_ne_bytes();
        if let Err(err) = copyout(&bytes) {
            {
                let mut g = self.inner.lock();
                if !g.closed {
                    g.count = g.count.saturating_add(val).min(u64::MAX - 1);
                }
            }
            self.bump_rx_seq();
            self.rx_wait.wake_all();
            wait_key::notify_wait_key(WaitKey::EventFd(self.id));
            return Some(Err(err));
        }
        if remaining > 0 && has_rx_waiters {
            self.bump_rx_seq();
            self.rx_wait.wake_one();
        }
        if has_tx_waiters {
            self.bump_tx_seq();
            self.tx_wait.wake_all();
        }
        if wait_key::has_active_waiters() {
            wait_key::notify_wait_key(WaitKey::EventFd(self.id));
        }
        Some(Ok(8))
    }

    /// Non-blocking fast-leaf `write(2)` on an `eventfd`. Returns `None` only
    /// when the counter would overflow and `!self.is_nonblock()`.
    #[inline]
    pub fn try_write_nonblock(&self, buf: &[u8]) -> Option<Result<usize, SyscallError>> {
        if buf.len() < 8 {
            return Some(Err(SyscallError::EINVAL));
        }
        let add = u64::from_ne_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        if add == u64::MAX {
            return Some(Err(SyscallError::EINVAL));
        }
        let added = {
            let mut g = self.inner.lock();
            if g.closed {
                return Some(Err(SyscallError::EBADF));
            }
            let max_room = (u64::MAX - 1).saturating_sub(g.count);
            if add <= max_room {
                g.count += add;
                Some(g.rx_waiters != 0)
            } else {
                None
            }
        };
        if let Some(has_rx_waiters) = added {
            if add > 0 {
                if has_rx_waiters {
                    self.bump_rx_seq();
                    self.rx_wait.wake_all();
                }
                if wait_key::has_active_waiters() {
                    wait_key::notify_wait_key(WaitKey::EventFd(self.id));
                }
            }
            return Some(Ok(8));
        }
        if self.is_nonblock() {
            return Some(Err(SyscallError::EAGAIN));
        }
        None
    }

    /// Linux `read(2)` on an `eventfd`: reads an 8-byte `u64` counter value,
    /// rolling back on `copyout` error (`EFAULT`) so events are never lost.
    pub fn read_with_commit(
        &self,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if buf_len < 8 {
            return Err(SyscallError::EINVAL);
        }

        let _rx_guard = EventFdInnerWaiterGuard::enter(&self.inner, true);
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let seq = self.rx_seq.load(Ordering::SeqCst);
            let claimed = {
                let mut g = self.inner.lock();
                if g.closed {
                    return Err(SyscallError::EBADF);
                }
                if g.count > 0 {
                    let (val, remaining) = if self.semaphore {
                        g.count -= 1;
                        (1u64, g.count)
                    } else {
                        let v = g.count;
                        g.count = 0;
                        (v, 0u64)
                    };
                    Some((val, remaining))
                } else {
                    None
                }
            };

            if let Some((val, remaining)) = claimed {
                let bytes = val.to_ne_bytes();
                if let Err(err) = copyout(&bytes) {
                    // Roll back claimed count so EFAULT never loses events.
                    {
                        let mut g = self.inner.lock();
                        if !g.closed {
                            g.count = g.count.saturating_add(val).min(u64::MAX - 1);
                        }
                    }
                    self.bump_rx_seq();
                    self.rx_wait.wake_all();
                    wait_key::notify_wait_key(WaitKey::EventFd(self.id));
                    return Err(err);
                }
                if remaining > 0 {
                    // Semaphore relay wake so additional blocked readers never starve.
                    self.bump_rx_seq();
                    self.rx_wait.wake_one();
                }
                self.bump_tx_seq();
                self.tx_wait.wake_all();
                wait_key::notify_wait_key(WaitKey::EventFd(self.id));
                return Ok(8);
            }

            if self.is_nonblock() {
                return Err(SyscallError::EAGAIN);
            }

            if let Some(pid) = current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }

            if self.rx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.rx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            #[cfg(test)]
            tests::run_before_wait_hook(self);
            match self.rx_wait.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }

    /// Linux `write(2)` on an `eventfd`: adds an 8-byte `u64` value (`!= u64::MAX`)
    /// to the counter, blocking (or returning `EAGAIN` if `EFD_NONBLOCK`) if it
    /// would overflow `u64::MAX - 1`.
    pub fn write(&self, buf: &[u8]) -> Result<usize, SyscallError> {
        if buf.len() < 8 {
            return Err(SyscallError::EINVAL);
        }
        let add = u64::from_ne_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        if add == u64::MAX {
            return Err(SyscallError::EINVAL);
        }

        let _tx_guard = EventFdInnerWaiterGuard::enter(&self.inner, false);
        loop {
            let wait_epoch = self.tx_wait.wake_epoch();
            let seq = self.tx_seq.load(Ordering::SeqCst);
            let added = {
                let mut g = self.inner.lock();
                if g.closed {
                    return Err(SyscallError::EBADF);
                }
                let max_room = (u64::MAX - 1).saturating_sub(g.count);
                if add <= max_room {
                    g.count += add;
                    true
                } else {
                    false
                }
            };

            if added {
                if add > 0 {
                    self.bump_rx_seq();
                    self.rx_wait.wake_all();
                    wait_key::notify_wait_key(WaitKey::EventFd(self.id));
                }
                return Ok(8);
            }

            if self.is_nonblock() {
                return Err(SyscallError::EAGAIN);
            }

            if let Some(pid) = current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }

            if self.tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            #[cfg(test)]
            tests::run_before_wait_hook(self);
            match self.tx_wait.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }
}

static EVENTFD_TABLE: RwLock<QuotaInstanceTable<EventFdInstance, EVENTFD_MAX_INSTANCES>> =
    RwLock::new(QuotaInstanceTable::new(&EVENTFD_LEDGER));
static NEXT_EVENTFD_ID: AtomicU64 = AtomicU64::new(1);

pub fn get_eventfd(id: u64) -> Option<Arc<EventFdInstance>> {
    EVENTFD_TABLE
        .read()
        .instances
        .get(&id)
        .map(|e| Arc::clone(&e.inst))
}

const EVENTFD_RECYCLE_CAP: usize = 4;
static EVENTFD_RECYCLE_POOL: Mutex<[Option<(usize, Arc<EventFdInstance>)>; EVENTFD_RECYCLE_CAP]> =
    Mutex::new([const { None }; EVENTFD_RECYCLE_CAP]);
static TIMERFD_RECYCLE_POOL: Mutex<[Option<(usize, Arc<TimerFdInstance>)>; EVENTFD_RECYCLE_CAP]> =
    Mutex::new([const { None }; EVENTFD_RECYCLE_CAP]);
static SIGNALFD_RECYCLE_POOL: Mutex<[Option<(usize, Arc<SignalFdInstance>)>; EVENTFD_RECYCLE_CAP]> =
    Mutex::new([const { None }; EVENTFD_RECYCLE_CAP]);
static EVENTFD_RECYCLE_RECLAIM_REG: spin::Once<()> = spin::Once::new();

fn drain_eventfd_pool_all<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; EVENTFD_RECYCLE_CAP]>,
) -> usize {
    let mut dropped = [const { None }; EVENTFD_RECYCLE_CAP];
    let mut n = 0usize;
    if let Some(mut g) = pool.try_lock() {
        for slot in g.iter_mut() {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(dropped);
    n
}

fn drain_eventfd_pool_for_owner<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; EVENTFD_RECYCLE_CAP]>,
    owner_key: usize,
) -> usize {
    let mut dropped = [const { None }; EVENTFD_RECYCLE_CAP];
    let mut n = 0usize;
    let mut g = pool.lock();
    for slot in g.iter_mut() {
        if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(g);
    drop(dropped);
    n
}

fn drain_all_eventfd_recycle_pools() -> usize {
    drain_eventfd_pool_all(&EVENTFD_RECYCLE_POOL)
        + drain_eventfd_pool_all(&TIMERFD_RECYCLE_POOL)
        + drain_eventfd_pool_all(&SIGNALFD_RECYCLE_POOL)
}

fn drain_eventfd_recycle_pools_for_owner(owner_key: usize) -> usize {
    drain_eventfd_pool_for_owner(&EVENTFD_RECYCLE_POOL, owner_key)
        + drain_eventfd_pool_for_owner(&TIMERFD_RECYCLE_POOL, owner_key)
        + drain_eventfd_pool_for_owner(&SIGNALFD_RECYCLE_POOL, owner_key)
}

#[inline]
fn try_pop_recycled_arc<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; EVENTFD_RECYCLE_CAP]>,
) -> Option<Arc<T>> {
    let owner_key = mm::heap_admission::current_owner_key();
    if owner_key == 0 {
        return None;
    }
    let mut g = pool.try_lock()?;
    for slot in g.iter_mut() {
        if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
            return slot.take().map(|(_, a)| a);
        }
    }
    None
}

#[inline]
fn recycle_or_drop_arc<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; EVENTFD_RECYCLE_CAP]>,
    owner_key: usize,
    inst: Arc<T>,
) {
    if owner_key == 0 || Arc::strong_count(&inst) != 1 {
        drop(inst);
        return;
    }
    EVENTFD_RECYCLE_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_cache_reclaim_callback(drain_all_eventfd_recycle_pools);
        mm::heap_admission::register_owner_cache_drain_callback(
            drain_eventfd_recycle_pools_for_owner,
        );
    });
    let mut leftover = Some(inst);
    if let Some(mut g) = pool.try_lock() {
        for slot in g.iter_mut() {
            if slot.is_none() {
                *slot = leftover.take().map(|a| (owner_key, a));
                break;
            }
        }
    }
    drop(leftover);
}

pub fn create_eventfd(
    initval: u32,
    semaphore: bool,
    nonblock: bool,
) -> Result<Arc<EventFdInstance>, SyscallError> {
    create_eventfd_for_principal(
        initval,
        semaphore,
        nonblock,
        current_effective_host_principal(),
    )
}

#[cfg(test)]
fn create_eventfd_for_host_uid(
    initval: u32,
    semaphore: bool,
    nonblock: bool,
    host_uid: u32,
) -> Result<Arc<EventFdInstance>, SyscallError> {
    create_eventfd_for_principal(
        initval,
        semaphore,
        nonblock,
        ResourcePrincipal::effective_host_uid(host_uid, true),
    )
}

fn create_eventfd_for_principal(
    initval: u32,
    semaphore: bool,
    nonblock: bool,
    principal: ResourcePrincipal,
) -> Result<Arc<EventFdInstance>, SyscallError> {
    let host_uid = principal.host_uid().unwrap_or(UNMAPPED_HOST_UID);
    EVENTFD_LEDGER
        .check_reserve(
            principal,
            1,
            QuotaInstanceTable::<EventFdInstance, EVENTFD_MAX_INSTANCES>::POLICY,
        )
        .map_err(map_eventfd_ledger_err)?;
    let id = NEXT_EVENTFD_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::ENFILE)?;
    let efd = if let Some(mut reused) = try_pop_recycled_arc(&EVENTFD_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id = id;
            inst.semaphore = semaphore;
            inst.quota_host_uid = host_uid;
            *inst.nonblock.get_mut() = nonblock;
            *inst.refcount.get_mut() = 1;
            *inst.rx_seq.get_mut() = 0;
            *inst.tx_seq.get_mut() = 0;
            let inner = inst.inner.get_mut();
            inner.count = initval as u64;
            inner.closed = false;
            inner.rx_waiters = 0;
            inner.tx_waiters = 0;
            reused
        } else {
            drop(reused);
            EventFdInstance::try_new_arc(id, initval, semaphore, nonblock, host_uid)?
        }
    } else {
        EventFdInstance::try_new_arc(id, initval, semaphore, nonblock, host_uid)?
    };
    let retired = {
        let mut table = EVENTFD_TABLE.write();
        match table.try_register(id, efd.clone(), principal) {
            Ok(retired) => retired,
            Err(err) => {
                drop(table);
                drop(efd);
                return Err(err);
            }
        }
    };
    drop(retired);
    Ok(efd)
}

pub fn close_eventfd(id: u64) {
    let Some(efd) = EVENTFD_TABLE.write().unregister(id) else {
        return;
    };
    let fast_uncontended = Arc::strong_count(&efd) == 1
        && !wait_key::has_active_waiters()
        && !crate::epoll::has_active_watches();
    if fast_uncontended {
        let owner_key = efd._arc_charge.owner_key();
        recycle_or_drop_arc(&EVENTFD_RECYCLE_POOL, owner_key, efd);
        return;
    }
    {
        let mut g = efd.inner.lock();
        g.closed = true;
    }
    efd.bump_rx_seq();
    efd.bump_tx_seq();
    efd.rx_wait.close();
    efd.rx_wait.wake_all();
    efd.tx_wait.close();
    efd.tx_wait.wake_all();
    wait_key::notify_wait_key(WaitKey::EventFd(id));
    crate::epoll::detach_watches_for_wait_key(WaitKey::EventFd(id));
    drop(efd);
}

// ============================================================================
// 2. TimerFd Engine
// ============================================================================

#[derive(Clone, Default, PartialEq, Eq)]
enum ClockWake {
    #[default]
    None,
    RefreshTimeout,
    Readable,
}

#[derive(Clone, Default)]
struct TimerFdInner {
    /// The original clock domain is retained for absolute CLOCK_REALTIME arms.
    /// Every other arm uses host monotonic time, including relative realtime.
    expiry_ns: Option<u64>,
    realtime: Option<crate::time::WallClockSnapshot>,
    /// Unlike the live projection, this revision is fixed until rearm.
    armed_revision: u64,
    cancel_on_set: bool,
    canceled: bool,
    /// A racing lazy observation may rebase before the clock setter visits us.
    /// Leave its wake for the setter, especially when observed inside poll.
    clock_wake: ClockWake,
    /// Invalidate an in-flight read's EFAULT rollback on replacement/cancel.
    arm_seq: u64,
    /// Periodic reload interval in nanoseconds (`0` = one-shot).
    interval_ns: u64,
    /// Accumulated unread expiration count.
    expirations: u64,
    closed: bool,
}

impl TimerFdInner {
    fn expiry_mono_ns(&self) -> Option<u64> {
        let offset = self.realtime.map_or(0, |wall| wall.offset_ns);
        self.expiry_ns.map(|exp| exp.saturating_sub(offset))
    }

    /// Deadlines advance only forward in wall time. Replaying an older
    /// boundary is therefore idempotent, even for out-of-order walks. Skip
    /// events from before this arm, including a delayed walk after rearm.
    fn account_step(&mut self, step: crate::time::WallClockSnapshot) -> bool {
        if (step.revision.wrapping_sub(self.armed_revision) as i64) <= 0 {
            return false;
        }
        let unread = self.expirations;
        let crossed = self.expire_at(step.reached_ns);
        if self.cancel_on_set {
            // Advance the phase but never resurrect ticks superseded by an
            // ECANCELED that a racing reader may have consumed already.
            self.expirations = unread;
            return false;
        }
        crossed
    }

    fn observe_wall_clock(&mut self, wall: crate::time::WallClockSnapshot) -> bool {
        if (self.expiry_ns.is_none() && !self.cancel_on_set)
            || self.realtime.is_none_or(|prev| prev == wall)
        {
            return false;
        }
        self.realtime = Some(wall);
        if self.cancel_on_set {
            self.canceled = true;
            self.arm_seq = self.arm_seq.wrapping_add(1);
            self.clock_wake = ClockWake::Readable;
        } else if self.clock_wake == ClockWake::None {
            self.clock_wake = ClockWake::RefreshTimeout;
        }
        self.account_step(wall) || self.canceled
    }

    /// Run in the deadline's own domain so a forward step past multiple periods
    /// counts every tick, including deadlines earlier than monotonic boot time.
    fn expire_at(&mut self, now: u64) -> bool {
        let Some(exp) = self.expiry_ns else {
            return false;
        };
        if now < exp {
            return false;
        }
        self.expire_overdue(now - exp, now);
        true
    }

    /// Measure lateness in the original clock, then reload in the clock
    /// that will own the next deadline. A namespace deadline can overflow
    /// even when the corresponding host deadline is representable.
    fn expire_overdue(&mut self, overdue: u64, reload_base: u64) {
        if self.interval_ns == 0 {
            self.expirations = self.expirations.saturating_add(1);
            self.expiry_ns = None;
        } else {
            let ticks = (overdue / self.interval_ns).saturating_add(1);
            self.expirations = self.expirations.saturating_add(ticks);
            let remaining = self.interval_ns - (overdue % self.interval_ns);
            self.expiry_ns = if self.realtime.is_some() {
                // There is no further wall-clock tick beyond u64::MAX.
                reload_base.checked_add(remaining)
            } else {
                Some(reload_base.saturating_add(remaining))
            };
        }
    }

    fn is_deadline_due(&self, now_mono: u64) -> bool {
        if self.realtime.is_none() {
            return self.expiry_ns.is_some_and(|expiry| now_mono >= expiry);
        }
        // Include clock steps and cancellation without committing them from
        // poll or duplicating the realtime arm's transition rules.
        self.clone().advance(now_mono)
    }

    fn advance(&mut self, now_mono: u64) -> bool {
        let crossed = self.realtime.is_some()
            && (self.expiry_ns.is_some() || self.cancel_on_set)
            && self.observe_wall_clock(crate::time::wall_clock_snapshot());
        let offset = self.realtime.map_or(0, |wall| wall.offset_ns);
        let fired = self.expire_at(now_mono.saturating_add(offset)) || crossed;
        if fired && self.clock_wake == ClockWake::RefreshTimeout {
            self.clock_wake = ClockWake::Readable;
        }
        fired
    }

    /// Lazy readers may win the race with the clock-change walk. Publish a
    /// moved deadline even if the timer did not fire (notably a backward step).
    fn refresh_deadline(
        &mut self,
        id: u64,
        now_mono: u64,
        step: Option<crate::time::WallClockSnapshot>,
    ) -> bool {
        let old = self.expiry_mono_ns();
        let mut fired = self.advance(now_mono);
        if let Some(step) = step {
            if self.realtime != Some(step) {
                // A newer step supplies the projection, but its two endpoints
                // need not cover the earlier wall time reached by this walk.
                fired |= self.account_step(step);
            }
        }
        let new = self.expiry_mono_ns();
        if old != new {
            sync_timerfd_deadline(id, new);
        }
        fired
    }

    fn readable(&self) -> bool {
        self.canceled || self.expirations != 0
    }
}

/// Core kernel object for one `timerfd(2)` instance.
pub struct TimerFdInstance {
    pub id: u64,
    pub clockid: i32,
    quota_host_uid: u32,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    notify_seq: AtomicU64,
    wait_q: net::WaitQueue,
    inner: Mutex<TimerFdInner>,
    _arc_charge: HeapCharge,
}

impl TimerFdInstance {
    fn try_new_arc(
        id: u64,
        clockid: i32,
        nonblock: bool,
        quota_host_uid: u32,
    ) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            id,
            clockid,
            quota_host_uid,
            nonblock: AtomicBool::new(nonblock),
            refcount: AtomicUsize::new(1),
            notify_seq: AtomicU64::new(0),
            wait_q: net::WaitQueue::new(HeapClass::SocketObject),
            inner: Mutex::new(TimerFdInner::default()),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "TimerFdInstance refcount underflow");
        prev.saturating_sub(1)
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    fn bump_notify_seq(&self) {
        let _ = self
            .notify_seq
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            });
    }

    /// Convert a `(tv_sec, tv_nsec)` pair to nanoseconds, validating Linux bounds.
    pub fn timespec_to_ns(sec: i64, nsec: i64) -> Result<u64, SyscallError> {
        if sec < 0 || !(0..NS_PER_SEC as i64).contains(&nsec) {
            return Err(SyscallError::EINVAL);
        }
        Ok((sec as u64)
            .saturating_mul(NS_PER_SEC)
            .saturating_add(nsec as u64))
    }

    /// Convert nanoseconds to `(tv_sec, tv_nsec)`.
    #[inline]
    pub const fn ns_to_timespec(ns: u64) -> (i64, i64) {
        ((ns / NS_PER_SEC) as i64, (ns % NS_PER_SEC) as i64)
    }

    /// Arm or disarm this timerfd (`timerfd_settime(2)`).
    /// Returns the previous `(interval_ns, remaining_ns)`. When a cancelable
    /// arm replaces an unread cancellation, ECANCELED reports the old event
    /// after the new timer has been installed.
    pub fn settime(
        &self,
        flags: u32,
        new_interval_ns: u64,
        new_value_ns: u64,
    ) -> Result<(u64, u64), SyscallError> {
        if (flags & !TFD_VALID_SETTIME_FLAGS) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let abstime = (flags & TFD_TIMER_ABSTIME) != 0;
        // Snapshot the caller's time namespace BEFORE acquiring `self.inner.lock()`
        // so neither PCB nor namespace locks nest under the timerfd spinlock.
        let namespace = if abstime
            && self.clockid != CLOCK_REALTIME
            && crate::time_namespace::any_nonzero_timens_offsets()
        {
            crate::process::current_time_ns().map(|ns| (ns, crate::time::monotonic_ns()))
        } else {
            None
        };
        self.settime_in_namespace(flags, new_interval_ns, new_value_ns, namespace)
    }

    fn settime_in_namespace(
        &self,
        flags: u32,
        new_interval_ns: u64,
        new_value_ns: u64,
        namespace: Option<(Arc<crate::time_namespace::TimeNamespace>, u64)>,
    ) -> Result<(u64, u64), SyscallError> {
        let abstime = (flags & TFD_TIMER_ABSTIME) != 0;
        let namespace_sample = namespace.map(|(ns, mono)| {
            let clock = if self.clockid == CLOCK_BOOTTIME {
                ns.apply_boottime_ns(mono)
            } else {
                ns.apply_monotonic_ns(mono)
            };
            (mono, clock)
        });
        let (old_interval, old_remaining, expired_now, report_cancel) = {
            let mut g = self.inner.lock();
            if g.closed {
                return Err(SyscallError::EBADF);
            }
            // One locked observation covers both the previous and new arms.
            // A setter publishing after this snapshot will visit the new arm.
            let (wall, now_mono, now_namespace) =
                if self.clockid == CLOCK_REALTIME && (abstime || g.realtime.is_some()) {
                    let (mono, wall) = crate::time::sample_wall_clock();
                    g.observe_wall_clock(wall);
                    (Some(wall), mono, mono)
                } else {
                    let (mono, clock) = namespace_sample.unwrap_or_else(|| {
                        let mono = crate::time::monotonic_ns();
                        (mono, mono)
                    });
                    (None, mono, clock)
                };
            let old_offset = g.realtime.map_or(0, |w| w.offset_ns);
            g.expire_at(now_mono.saturating_add(old_offset));
            let old_int = g.interval_ns;
            let old_rem = g
                .expiry_mono_ns()
                .map_or(0, |exp| exp.saturating_sub(now_mono));
            let realtime = wall.filter(|_| abstime && new_value_ns != 0);
            let cancel_on_set = realtime.is_some() && flags & TFD_TIMER_CANCEL_ON_SET != 0;
            // Linux reports an unread cancellation when rearming a cancelable
            // timer, but installs the new arm even when returning ECANCELED.
            let report_cancel = g.canceled && cancel_on_set;
            *g = TimerFdInner {
                realtime,
                armed_revision: realtime.map_or(0, |wall| wall.revision),
                cancel_on_set,
                arm_seq: g.arm_seq.wrapping_add(1),
                ..TimerFdInner::default()
            };
            let fired = if new_value_ns == 0 {
                false
            } else {
                if new_interval_ns != 0 {
                    g.interval_ns = new_interval_ns.max(MIN_TIMERFD_INTERVAL_NS);
                }
                if let Some(wall) = realtime {
                    g.expiry_ns = Some(new_value_ns);
                    g.expire_at(now_mono.saturating_add(wall.offset_ns))
                } else if abstime {
                    if new_value_ns <= now_namespace {
                        g.expire_overdue(now_namespace - new_value_ns, now_mono);
                        true
                    } else {
                        g.expiry_ns = Some(now_mono.saturating_add(new_value_ns - now_namespace));
                        false
                    }
                } else {
                    g.expiry_ns = Some(now_mono.saturating_add(new_value_ns));
                    g.expire_at(now_mono)
                }
            };
            sync_timerfd_deadline(self.id, g.expiry_mono_ns());
            (old_int, old_rem, fired, report_cancel)
        };

        if expired_now {
            self.notify_readable();
        }
        if report_cancel {
            return Err(SyscallError::ECANCELED);
        }
        Ok((old_interval, old_remaining))
    }

    fn notify_readable(&self) {
        self.bump_notify_seq();
        self.wait_q.wake_all();
        wait_key::notify_wait_key(WaitKey::TimerFd(self.id));
    }

    /// Query current `(interval_ns, remaining_ns)` (`timerfd_gettime(2)`).
    pub fn gettime(&self) -> Result<(u64, u64), SyscallError> {
        let (interval, remaining, fired) = {
            let mut g = self.inner.lock();
            if g.closed {
                return Err(SyscallError::EBADF);
            }
            let now_mono = crate::time::monotonic_ns();
            let fired = g.refresh_deadline(self.id, now_mono, None);
            if fired {
                g.clock_wake = ClockWake::None;
            }
            let rem = g
                .expiry_mono_ns()
                .map_or(0, |exp| exp.saturating_sub(now_mono));
            (g.interval_ns, rem, fired)
        };
        if fired {
            self.notify_readable();
        }
        Ok((interval, remaining))
    }

    /// Compute readiness for `poll`/`select`/`epoll`.
    pub fn poll_readiness(&self) -> PollStatus {
        // Probe a snapshot, including realtime steps and cancellation. The
        // real arm stays indexed so the deferred drain (or clock-change walk)
        // owns the transition and publishes the WaitKey outside poll locks.
        let (closed, readable, due) = {
            let g = self.inner.lock();
            let due = !g.closed && g.is_deadline_due(crate::time::monotonic_ns());
            (g.closed, g.readable(), due)
        };
        if due {
            request_timerfd_drain();
        }
        PollStatus {
            readable: closed || readable || due,
            hup: closed,
            ..Default::default()
        }
    }

    /// Read an 8-byte expiration count or consume a pending ECANCELED.
    /// On EFAULT restore the count only to the arm that supplied it.
    pub fn read_with_commit(
        &self,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if buf_len < 8 {
            return Err(SyscallError::EINVAL);
        }

        loop {
            let seq = self.notify_seq.load(Ordering::SeqCst);
            let wait_epoch = self.wait_q.wake_epoch();
            let (claimed, remaining_ns) = {
                let mut g = self.inner.lock();
                if g.closed {
                    return Err(SyscallError::EBADF);
                }
                let now_mono = crate::time::monotonic_ns();
                g.refresh_deadline(self.id, now_mono, None);
                if core::mem::take(&mut g.canceled) {
                    // Cancellation takes precedence over accumulated ticks,
                    // and is consumed exactly once, without calling copyout.
                    g.expirations = 0;
                    return Err(SyscallError::ECANCELED);
                }
                if g.expirations > 0 {
                    let count = core::mem::take(&mut g.expirations);
                    (Some((count, g.arm_seq)), None)
                } else {
                    let rem = g
                        .expiry_mono_ns()
                        .map(|exp| exp.saturating_sub(now_mono).max(1_000_000));
                    (None, rem)
                }
            };

            if let Some((count, arm_seq)) = claimed {
                let bytes = count.to_ne_bytes();
                if let Err(err) = copyout(&bytes) {
                    {
                        let mut g = self.inner.lock();
                        if g.closed || g.arm_seq != arm_seq {
                            return Err(err);
                        }
                        g.expirations = g.expirations.saturating_add(count);
                    }
                    self.notify_readable();
                    return Err(err);
                }
                return Ok(8);
            }

            if self.is_nonblock() {
                return Err(SyscallError::EAGAIN);
            }

            if let Some(pid) = current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }

            if self.notify_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.notify_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            match self.wait_q.wait_since(wait_epoch, remaining_ns) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => {
                    // Check if timer actually expired or if no hooks are installed.
                    if current_pid().is_none() {
                        return Err(SyscallError::EAGAIN);
                    }
                    continue;
                }
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }
}

static TIMERFD_TABLE: RwLock<QuotaInstanceTable<TimerFdInstance, TIMERFD_MAX_INSTANCES>> =
    RwLock::new(QuotaInstanceTable::new(&TIMERFD_LEDGER));
static NEXT_TIMERFD_ID: AtomicU64 = AtomicU64::new(1);

/// Earliest armed `timerfd` monotonic expiry in nanoseconds (`u64::MAX` when idle).
static NEXT_TIMERFD_EXPIRY_NS: AtomicU64 = AtomicU64::new(u64::MAX);
static TIMERFD_DEFERRED: AtomicBool = AtomicBool::new(false);

pub fn get_timerfd(id: u64) -> Option<Arc<TimerFdInstance>> {
    TIMERFD_TABLE
        .read()
        .instances
        .get(&id)
        .map(|e| Arc::clone(&e.inst))
}

/// Called only after a discontinuous wall-clock update in process context.
/// Pin bounded batches without allocating or nesting the table and inner
/// locks. Each timer samples the latest revision under its own lock, so a
/// stale walk cannot rewind a newer arm or a concurrent clock change.
pub(crate) fn timerfd_clock_was_set(step: crate::time::WallClockSnapshot) {
    const CHUNK: usize = 32;
    let Some(last) = TIMERFD_TABLE.read().instances.keys().next_back().copied() else {
        return;
    };
    let mut cursor = 0;
    while cursor <= last {
        let mut batch = [const { None }; CHUNK];
        {
            let table = TIMERFD_TABLE.read();
            let mut entries = table.instances.range(cursor..=last).take(CHUNK).peekable();
            if entries.peek().is_none() {
                break;
            }
            for (slot, (&id, entry)) in batch.iter_mut().zip(entries) {
                // IDs are allocated by checked increment, so MAX is never issued.
                cursor = id.saturating_add(1);
                if entry.inst.clockid == CLOCK_REALTIME {
                    *slot = Some(Arc::clone(&entry.inst));
                }
            }
        }
        for tfd in batch.into_iter().flatten() {
            let (ready, moved) = {
                let mut g = tfd.inner.lock();
                if g.closed || g.realtime.is_none() {
                    continue;
                }
                let fired = g.refresh_deadline(tfd.id, crate::time::monotonic_ns(), Some(step));
                let wake = core::mem::take(&mut g.clock_wake);
                // Moving a future deadline must not manufacture a new
                // EPOLLET edge for an older, unread periodic expiration.
                let ready = fired || (wake == ClockWake::Readable && g.readable());
                (ready, wake != ClockWake::None)
            };
            if ready {
                tfd.notify_readable();
            } else if moved {
                // A blocking reader may be asleep using the old relative timeout.
                tfd.bump_notify_seq();
                tfd.wait_q.wake_all();
            }
        }
    }
}

pub fn create_timerfd(clockid: i32, nonblock: bool) -> Result<Arc<TimerFdInstance>, SyscallError> {
    create_timerfd_for_principal(clockid, nonblock, current_effective_host_principal())
}

#[cfg(test)]
fn create_timerfd_for_host_uid(
    clockid: i32,
    nonblock: bool,
    host_uid: u32,
) -> Result<Arc<TimerFdInstance>, SyscallError> {
    create_timerfd_for_principal(
        clockid,
        nonblock,
        ResourcePrincipal::effective_host_uid(host_uid, true),
    )
}

fn create_timerfd_for_principal(
    clockid: i32,
    nonblock: bool,
    principal: ResourcePrincipal,
) -> Result<Arc<TimerFdInstance>, SyscallError> {
    if !matches!(clockid, CLOCK_REALTIME | CLOCK_MONOTONIC | CLOCK_BOOTTIME) {
        return Err(SyscallError::EINVAL);
    }
    let host_uid = principal.host_uid().unwrap_or(UNMAPPED_HOST_UID);
    TIMERFD_LEDGER
        .check_reserve(
            principal,
            1,
            QuotaInstanceTable::<TimerFdInstance, TIMERFD_MAX_INSTANCES>::POLICY,
        )
        .map_err(map_eventfd_ledger_err)?;
    let id = NEXT_TIMERFD_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::ENFILE)?;
    let tfd = if let Some(mut reused) = try_pop_recycled_arc(&TIMERFD_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id = id;
            inst.clockid = clockid;
            inst.quota_host_uid = host_uid;
            *inst.nonblock.get_mut() = nonblock;
            *inst.refcount.get_mut() = 1;
            *inst.notify_seq.get_mut() = 0;
            *inst.inner.get_mut() = TimerFdInner::default();
            reused
        } else {
            drop(reused);
            TimerFdInstance::try_new_arc(id, clockid, nonblock, host_uid)?
        }
    } else {
        TimerFdInstance::try_new_arc(id, clockid, nonblock, host_uid)?
    };
    let retired = {
        let mut table = TIMERFD_TABLE.write();
        match table.try_register(id, tfd.clone(), principal) {
            Ok(retired) => retired,
            Err(err) => {
                drop(table);
                drop(tfd);
                return Err(err);
            }
        }
    };
    drop(retired);
    Ok(tfd)
}

pub fn close_timerfd(id: u64) {
    let Some(tfd) = TIMERFD_TABLE.write().unregister(id) else {
        return;
    };
    {
        let mut g = tfd.inner.lock();
        let armed = g.expiry_ns.is_some();
        *g = TimerFdInner {
            closed: true,
            ..TimerFdInner::default()
        };
        if armed {
            sync_timerfd_deadline(id, None);
        }
    }
    if Arc::strong_count(&tfd) == 1
        && !wait_key::has_active_waiters()
        && !crate::epoll::has_active_watches()
    {
        let owner_key = tfd._arc_charge.owner_key();
        recycle_or_drop_arc(&TIMERFD_RECYCLE_POOL, owner_key, tfd);
        return;
    }
    tfd.bump_notify_seq();
    tfd.wait_q.close();
    tfd.wait_q.wake_all();
    wait_key::notify_wait_key(WaitKey::TimerFd(id));
    crate::epoll::detach_watches_for_wait_key(WaitKey::TimerFd(id));
    drop(tfd);
}

/// Ascending (expiry, id) keys. A drain consumes a prefix just by moving
/// `first`. Compact only when at least half the keys have been consumed or
/// when an insertion needs their space. No stale key participates in search.
struct TimerFdDeadlines {
    keys: mm::AdmittedVec<(u64, u64)>,
    first: usize,
}

impl TimerFdDeadlines {
    fn live(&self) -> &[(u64, u64)] {
        &self.keys[self.first..]
    }

    fn compact(&mut self) {
        let mut position = 0;
        self.keys.retain(|_| {
            position += 1;
            position > self.first
        });
        self.first = 0;
    }

    fn try_insert(&mut self, key: (u64, u64)) -> Result<(), mm::AdmittedAllocError> {
        if self.first != 0 && self.keys.len() == self.keys.capacity() {
            self.compact();
        }
        let offset = self.live().partition_point(|k| *k < key);
        let end = self.keys.len();
        self.keys.try_push(key).map_err(|(err, _)| err)?;
        if self.first + offset < end {
            self.keys[self.first + offset..].rotate_right(1);
        }
        Ok(())
    }

    fn remove(&mut self, key: &(u64, u64)) {
        if let Ok(offset) = self.live().binary_search(key) {
            self.keys.remove(self.first + offset);
        }
    }

    #[cfg(test)]
    fn get(&self, key: &(u64, u64)) -> Option<&(u64, u64)> {
        self.live().binary_search(key).ok().map(|i| &self.live()[i])
    }
}

/// IDs can be scattered in any order, but the same inclusive (expiry, id)
/// cutoff identifies every consumed key here. Filter it on lookup, and
/// discard retired slots before inserting a key at or below the cutoff.
struct TimerFdExpiries {
    slots: AdmittedMap<u64, u64>,
    retired_through: Option<(u64, u64)>,
}

impl TimerFdExpiries {
    fn get(&self, id: &u64) -> Option<&u64> {
        self.slots
            .get(id)
            .filter(|&&exp| self.retired_through.is_none_or(|last| (exp, *id) > last))
    }

    fn compact(&mut self) {
        if let Some(last) = self.retired_through.take() {
            self.slots.retain(|&id, &exp| (exp, id) > last);
        }
    }

    fn try_insert(&mut self, id: u64, exp: u64) -> Result<(), mm::AdmittedAllocError> {
        if let Some(last) = self.retired_through {
            // A clock change or a reentrant arm can precede the retired keys.
            // Also reclaim retired slots before requesting more heap capacity.
            if (exp, id) <= last
                || (self.slots.len() == self.slots.capacity() && !self.slots.contains_key(&id))
            {
                self.compact();
            }
        }
        self.slots.try_insert(id, exp).map(|_| ())
    }
}

/// Ordered deadline index for armed `timerfd`s (#442 `kc-events-tty-6`).
///
/// Pure leaf lock (lock order: `TimerFdInstance::inner` -> `TIMERFD_DEADLINES`;
/// never acquires `TIMERFD_TABLE` or any `TimerFdInstance::inner`). Earliest
/// publication is O(1). Arbitrary sorted insertions/removals can shift O(N)
/// entries. Extracting k one-shots from the two indexes takes O(k) amortized.
/// One compaction can still visit O(N) keys. The caller looks up each
/// returned ID in the timer table after releasing this lock.
struct TimerFdDeadlineIndex {
    by_deadline: TimerFdDeadlines,
    by_id: TimerFdExpiries,
    /// Set when an index allocation failed under OOM so `drain_deferred_timerfds`
    /// runs a zero-allocation stack-chunked recovery scan over `TIMERFD_TABLE`
    /// until all armed timerfds are re-indexed.
    unindexed_fallback: bool,
    /// Earliest deadline among timers that failed index insertion.
    unindexed_earliest_ns: u64,
    /// Incremented on every external `update()` OOM so a concurrent fallback
    /// scan cannot clear `unindexed_fallback` if a newer OOM raced with it.
    unindexed_gen: u64,
}

impl TimerFdDeadlineIndex {
    const fn new() -> Self {
        Self {
            by_deadline: TimerFdDeadlines {
                keys: mm::AdmittedVec::new(HeapClass::SocketObject),
                first: 0,
            },
            by_id: TimerFdExpiries {
                slots: AdmittedMap::new(HeapClass::SocketObject),
                retired_through: None,
            },
            unindexed_fallback: false,
            unindexed_earliest_ns: u64::MAX,
            unindexed_gen: 0,
        }
    }

    #[inline]
    fn earliest(&self) -> u64 {
        let indexed = self
            .by_deadline
            .live()
            .first()
            .map(|&(exp, _)| exp)
            .unwrap_or(u64::MAX);
        if self.unindexed_fallback {
            indexed.min(self.unindexed_earliest_ns)
        } else {
            indexed
        }
    }

    // Each compaction visits at most twice as many slots as it retires.
    // With no intervening arms, each index moves at most one survivor per
    // expired timer in aggregate, independently of batch size and ID order.
    fn compact_if_sparse(&mut self) {
        let live = self.by_deadline.live().len();
        if self.by_deadline.first != 0 && self.by_deadline.first >= live {
            self.by_deadline.compact();
        }
        if self.by_id.slots.len() >= 2 * live {
            self.by_id.compact();
        }
    }

    // On failure neither index contains a live key for this ID. Return the
    // missed expiry so the caller can publish it for the fallback scan.
    fn replace(&mut self, id: u64, new_expiry: Option<u64>) -> Result<(), u64> {
        if let Some(old_exp) = self.by_id.get(&id).copied() {
            self.by_deadline.remove(&(old_exp, id));
            self.by_id.slots.remove(&id);
            self.compact_if_sparse();
        }
        if let Some(exp) = new_expiry {
            self.by_deadline.try_insert((exp, id)).map_err(|_| exp)?;
            if self.by_id.try_insert(id, exp).is_err() {
                self.by_deadline.remove(&(exp, id));
                return Err(exp);
            }
        }
        Ok(())
    }

    fn update_inner(
        &mut self,
        id: u64,
        new_expiry: Option<u64>,
        record_external_oom: bool,
    ) -> bool {
        if let Err(exp) = self.replace(id, new_expiry) {
            self.record_unindexed_oom(exp, record_external_oom);
            return false;
        }
        NEXT_TIMERFD_EXPIRY_NS.store(self.earliest(), Ordering::Release);
        true
    }

    #[inline]
    fn record_unindexed_oom(&mut self, exp: u64, record_external_oom: bool) {
        self.unindexed_fallback = true;
        self.unindexed_earliest_ns = self.unindexed_earliest_ns.min(exp);
        if record_external_oom {
            self.unindexed_gen = self.unindexed_gen.wrapping_add(1);
        }
        NEXT_TIMERFD_EXPIRY_NS.store(self.earliest(), Ordering::Release);
    }

    fn update(&mut self, id: u64, new_expiry: Option<u64>) {
        let _ = self.update_inner(id, new_expiry, true);
    }

    fn try_ensure_indexed_during_recovery(&mut self, id: u64, exp: u64) -> bool {
        if self.by_id.get(&id).copied() == Some(exp) {
            return true;
        }
        self.update_inner(id, Some(exp), false)
    }

    fn take_due(&mut self, now_mono: u64, out: &mut [u64]) -> (usize, bool) {
        let mut n = 0;
        for (&(exp, id), slot) in self.by_deadline.live().iter().zip(out) {
            if exp > now_mono {
                break;
            }
            *slot = id;
            n += 1;
        }
        if n != 0 {
            // Commit exactly the returned prefix under the leaf lock. Timers
            // with equal expiry in the next batch remain visible by ID.
            self.by_id.retired_through = Some(self.by_deadline.live()[n - 1]);
            self.by_deadline.first += n;
            self.compact_if_sparse();
        }
        let indexed_more_due = self
            .by_deadline
            .live()
            .first()
            .is_some_and(|&(exp, _)| exp <= now_mono);
        (n, indexed_more_due)
    }

    fn pop_due_batch(&mut self, now_mono: u64, out: &mut [u64]) -> (usize, bool) {
        let batch = self.take_due(now_mono, out);
        NEXT_TIMERFD_EXPIRY_NS.store(self.earliest(), Ordering::Release);
        batch
    }
}

/// Serializes `drain_unindexed_timerfds_fallback` so two concurrent fallback
/// scans cannot race on `unindexed_gen` / `unindexed_fallback` teardown.
/// Lock order: `TIMERFD_FALLBACK_DRAIN_LOCK` -> `TIMERFD_TABLE` /
/// `TimerFdInstance::inner` -> `TIMERFD_DEADLINES`.
static TIMERFD_FALLBACK_DRAIN_LOCK: Mutex<()> = Mutex::new(());

/// Zero-allocation fallback drain invoked ONLY when `TIMERFD_DEADLINES`
/// previously experienced an allocation failure while indexing an armed timerfd.
/// Scans a bounded snapshot of `TIMERFD_TABLE` in 64-ID stack chunks, fires any
/// due timers, attempts to re-index armed timers, and clears `unindexed_fallback`
/// once all armed timerfds are back in the deadline index.
fn drain_unindexed_timerfds_fallback(now_mono: u64) {
    let _fallback_guard = TIMERFD_FALLBACK_DRAIN_LOCK.lock();

    let start_gen = {
        let idx = TIMERFD_DEADLINES.lock();
        if !idx.unindexed_fallback {
            return;
        }
        idx.unindexed_gen
    };

    const CHUNK: usize = 64;
    const MAX_BATCHES: usize = (TIMERFD_MAX_INSTANCES / CHUNK) + 2;
    let max_id = TIMERFD_TABLE.read().instances.keys().next_back().copied();
    let mut cursor = 0u64;
    let mut batches = 0usize;
    let mut any_still_unindexed = false;
    let mut fallback_min = u64::MAX;

    if let Some(max_id) = max_id {
        loop {
            let mut ids = [0u64; CHUNK];
            let mut count = 0usize;
            {
                let table = TIMERFD_TABLE.read();
                for (&id, _) in table.instances.range(cursor..=max_id) {
                    ids[count] = id;
                    count += 1;
                    if count == CHUNK {
                        break;
                    }
                }
            }
            if count == 0 {
                break;
            }
            let last_id = ids[count - 1];
            for &id in &ids[..count] {
                let Some(tfd) = get_timerfd(id) else {
                    continue;
                };
                let fired = {
                    let mut g = tfd.inner.lock();
                    if g.closed {
                        false
                    } else {
                        let was_armed = g.expiry_ns.is_some();
                        let fired = g.advance(now_mono);
                        if fired {
                            g.clock_wake = ClockWake::None;
                        }
                        if let Some(exp) = g.expiry_mono_ns() {
                            if !TIMERFD_DEADLINES
                                .lock()
                                .try_ensure_indexed_during_recovery(id, exp)
                            {
                                any_still_unindexed = true;
                                fallback_min = fallback_min.min(exp);
                            }
                        } else if was_armed {
                            // A clock step can disarm a canceled one-shot
                            // without delivering an ordinary expiration.
                            sync_timerfd_deadline(id, None);
                        }
                        fired
                    }
                };
                if fired {
                    tfd.notify_readable();
                }
            }
            batches += 1;
            if count < CHUNK || last_id >= max_id {
                break;
            }
            if batches >= MAX_BATCHES {
                any_still_unindexed = true;
                fallback_min = fallback_min.min(now_mono);
                break;
            }
            let Some(next_cursor) = last_id.checked_add(1) else {
                break;
            };
            cursor = next_cursor;
        }
    }

    let mut idx = TIMERFD_DEADLINES.lock();
    if idx.unindexed_gen == start_gen {
        if any_still_unindexed {
            idx.unindexed_fallback = true;
            idx.unindexed_earliest_ns = fallback_min;
        } else {
            idx.unindexed_fallback = false;
            idx.unindexed_earliest_ns = u64::MAX;
        }
    } else {
        idx.unindexed_fallback = true;
        idx.unindexed_earliest_ns = idx.unindexed_earliest_ns.min(fallback_min);
    }
    NEXT_TIMERFD_EXPIRY_NS.store(idx.earliest(), Ordering::Release);
}

static TIMERFD_DEADLINES: Mutex<TimerFdDeadlineIndex> = Mutex::new(TimerFdDeadlineIndex::new());

/// Synchronize `id`'s armed deadline in `TIMERFD_DEADLINES` and publish
/// `NEXT_TIMERFD_EXPIRY_NS` without locking any other `timerfd`.
/// Caller MUST hold `tfd.inner.lock()` to serialize concurrent updates to `id`.
#[inline]
fn sync_timerfd_deadline(id: u64, new_expiry: Option<u64>) {
    TIMERFD_DEADLINES.lock().update(id, new_expiry);
}

/// Lock-free query returning the earliest armed `timerfd` deadline in
/// monotonic nanoseconds (`u64::MAX` when no `timerfd` is armed).
#[inline]
pub fn next_timerfd_expiry_ns() -> u64 {
    NEXT_TIMERFD_EXPIRY_NS.load(Ordering::Acquire)
}

/// The deadline index already contains the IDs. Publish the subsystem flag
/// before the scheduler bit so a concurrent drain cannot lose the request.
#[inline]
fn request_timerfd_drain() {
    TIMERFD_DEFERRED.store(true, Ordering::Release);
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_TIMERFDS);
}

/// Lock-free IRQ check called from `time::on_timer_tick()`.
/// Costs ONE `Acquire` load when no timerfd is armed.
#[inline]
pub fn check_timerfd_tick_irq(now_mono: Option<u64>) {
    let next_exp = NEXT_TIMERFD_EXPIRY_NS.load(Ordering::Acquire);
    if next_exp != u64::MAX {
        let now = now_mono.unwrap_or_else(crate::time::monotonic_ns);
        if now >= next_exp {
            request_timerfd_drain();
            crate::request_resched_from_irq();
        }
    }
}

/// Process-context deferred drain called from `scheduler_hook::process_deferred_work()`.
/// Pops ONLY expired timerfds from `TIMERFD_DEADLINES` in bounded 64-entry batches,
/// advances them, re-indexes periodic next deadlines, and wakes blocked waiters
/// strictly outside locks (#442 `kc-events-tty-6`).
pub fn drain_deferred_timerfds() {
    // Read-before-swap avoids an unconditional global `lock xchg` on every syscall return.
    if !TIMERFD_DEFERRED.load(Ordering::Acquire) || !TIMERFD_DEFERRED.swap(false, Ordering::AcqRel)
    {
        return;
    }
    let now_mono = crate::time::monotonic_ns();
    const DRAIN_CHUNK: usize = 64;
    // Bounded batches prevent an attacker with thousands of periodic timers from
    // monopolizing a single deferred-work drain pass; remaining due timers
    // re-arm `TIMERFD_DEFERRED` via `NEXT_TIMERFD_EXPIRY_NS <= now_mono`.
    const MAX_BATCHES: usize = (TIMERFD_MAX_INSTANCES / DRAIN_CHUNK) + 1;

    for _ in 0..MAX_BATCHES {
        let mut due_ids = [0u64; DRAIN_CHUNK];
        let (due_len, more_due) = TIMERFD_DEADLINES
            .lock()
            .pop_due_batch(now_mono, &mut due_ids);
        if due_len == 0 {
            break;
        }
        for &id in &due_ids[..due_len] {
            let Some(tfd) = get_timerfd(id) else {
                continue;
            };
            let fired = {
                let mut g = tfd.inner.lock();
                if g.closed {
                    false
                } else {
                    let fired = g.advance(now_mono);
                    if fired {
                        g.clock_wake = ClockWake::None;
                    }
                    sync_timerfd_deadline(id, g.expiry_mono_ns());
                    fired
                }
            };
            if fired {
                tfd.notify_readable();
            }
        }
        if !more_due {
            break;
        }
    }

    if TIMERFD_DEADLINES.lock().unindexed_fallback {
        drain_unindexed_timerfds_fallback(now_mono);
    }
}

// ============================================================================
// 3. SignalFd Engine
// ============================================================================

/// Encode a kernel [`SigInfo`] into the exact 128-byte Linux x86-64
/// `struct signalfd_siginfo` wire layout.
pub fn encode_signalfd_siginfo(sig: Signal, info: SigInfo, dst: &mut [u8; SIGNALFD_SIGINFO_SIZE]) {
    dst.fill(0);
    let signo = if info.signo != 0 {
        info.signo as u32
    } else {
        sig.as_u8() as u32
    };
    dst[0..4].copy_from_slice(&signo.to_ne_bytes()); // ssi_signo @ 0
    dst[4..8].copy_from_slice(&info.errno.to_ne_bytes()); // ssi_errno @ 4
    dst[8..12].copy_from_slice(&info.code.to_ne_bytes()); // ssi_code @ 8
    if info.is_sigsys_layout() {
        dst[84..88].copy_from_slice(&(info.value as u32).to_ne_bytes()); // ssi_syscall @ 84
        dst[88..96].copy_from_slice(&info.addr.to_ne_bytes()); // ssi_call_addr @ 88
        dst[96..100].copy_from_slice(&((info.value >> 32) as u32).to_ne_bytes());
    // ssi_arch @ 96
    } else if info.is_sigfault_layout() {
        dst[72..80].copy_from_slice(&info.addr.to_ne_bytes()); // ssi_addr @ 72
    } else if info.is_sigchld_layout() {
        dst[12..16].copy_from_slice(&(info.pid as u32).to_ne_bytes()); // ssi_pid @ 12
        dst[16..20].copy_from_slice(&info.uid.to_ne_bytes()); // ssi_uid @ 16
        dst[40..44].copy_from_slice(&(info.value as i32).to_ne_bytes()); // ssi_status @ 40
    } else if info.code == crate::signal::SI_TIMER {
        dst[24..28].copy_from_slice(&(info.pid as u32).to_ne_bytes()); // ssi_tid @ 24
        dst[32..36].copy_from_slice(&info.uid.to_ne_bytes()); // ssi_overrun @ 32
        dst[44..48].copy_from_slice(&(info.value as i32).to_ne_bytes()); // ssi_int @ 44
        dst[48..56].copy_from_slice(&info.value.to_ne_bytes()); // ssi_ptr @ 48
    } else {
        dst[12..16].copy_from_slice(&(info.pid as u32).to_ne_bytes()); // ssi_pid @ 12
        dst[16..20].copy_from_slice(&info.uid.to_ne_bytes()); // ssi_uid @ 16
        dst[44..48].copy_from_slice(&(info.value as i32).to_ne_bytes()); // ssi_int @ 44
        dst[48..56].copy_from_slice(&info.value.to_ne_bytes()); // ssi_ptr @ 48
    }
}

/// Core kernel object for one `signalfd(2)` instance.
pub struct SignalFdInstance {
    pub id: u64,
    quota_host_uid: u32,
    mask: AtomicU64,
    nonblock: AtomicBool,
    closed: AtomicBool,
    refcount: AtomicUsize,
    notify_seq: AtomicU64,
    wait_q: net::WaitQueue,
    _arc_charge: HeapCharge,
}

impl SignalFdInstance {
    fn try_new_arc(
        id: u64,
        raw_mask: u64,
        nonblock: bool,
        quota_host_uid: u32,
    ) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        let clean_mask = raw_mask & !crate::signal::uncatchable_mask();
        Arc::try_new(Self {
            id,
            quota_host_uid,
            mask: AtomicU64::new(clean_mask),
            nonblock: AtomicBool::new(nonblock),
            closed: AtomicBool::new(false),
            refcount: AtomicUsize::new(1),
            notify_seq: AtomicU64::new(0),
            wait_q: net::WaitQueue::new(HeapClass::SocketObject),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "SignalFdInstance refcount underflow");
        prev.saturating_sub(1)
    }

    #[inline]
    pub fn mask(&self) -> u64 {
        self.mask.load(Ordering::Acquire)
    }

    pub fn update_mask(&self, raw_mask: u64) {
        let clean_mask = raw_mask & !crate::signal::uncatchable_mask();
        self.mask.store(clean_mask, Ordering::Release);
        self.bump_notify_seq();
        self.wait_q.wake_all();
        wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    fn bump_notify_seq(&self) {
        let _ = self
            .notify_seq
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            });
    }

    /// Compute readiness for `poll`/`select`/`epoll` by inspecting the calling
    /// thread's pending signals against this signalfd's mask (Linux `signalfd_poll`).
    pub fn poll_readiness(&self) -> PollStatus {
        if self.closed.load(Ordering::Acquire) {
            return PollStatus {
                readable: true,
                writable: false,
                hup: true,
                err: false,
                rdhup: false,
            };
        }
        let mask = self.mask();
        let readable = if mask == 0 {
            false
        } else if let Some(pid) = current_pid() {
            if let Some(proc_arc) = get_process(pid) {
                let proc = proc_arc.lock();
                (proc.pending_bits_with_ptrace() & mask) != 0
            } else {
                false
            }
        } else {
            false
        };
        PollStatus {
            readable,
            writable: false,
            hup: false,
            err: false,
            rdhup: false,
        }
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn finish_read_more_wake(&self) {
        self.bump_notify_seq();
        self.wait_q.wake_one();
        wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
    }

    #[inline]
    pub fn finish_read_fault_wake(&self) {
        self.bump_notify_seq();
        self.wait_q.wake_all();
        wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
    }

    /// Zero-PCB-lock fast non-blocking single-record `read(2)` on a `signalfd`
    /// when the caller holds a validated `FastLeafSlot` (guaranteeing empty
    /// per-thread `pending_signals` and `ptrace_pending_bits`). Pops directly
    /// from the task's `ThreadGroup` shared queue.
    #[inline]
    pub fn try_read_one_shared_direct_with_commit(
        &self,
        tg: &crate::process::ThreadGroup,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Option<Result<usize, SyscallError>> {
        if buf_len < SIGNALFD_SIGINFO_SIZE {
            return Some(Err(SyscallError::EINVAL));
        }
        if buf_len >= SIGNALFD_SIGINFO_SIZE * 2 {
            return None;
        }
        if self.closed.load(Ordering::Acquire) {
            return Some(Err(SyscallError::EBADF));
        }
        let mask = self.mask();
        let Some((sig, entry, more_matching)) = tg.claim_lowest_shared_entry(mask) else {
            if self.is_nonblock() {
                return Some(Err(SyscallError::EAGAIN));
            }
            return None;
        };
        let mut wire = [0u8; SIGNALFD_SIGINFO_SIZE];
        encode_signalfd_siginfo(sig, entry.info(), &mut wire);
        if let Err(err) = copyout(&wire) {
            tg.requeue_shared_front(sig, entry, false);
            self.bump_notify_seq();
            self.wait_q.wake_all();
            wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
            return Some(Err(err));
        }
        drop(entry);
        if more_matching {
            self.bump_notify_seq();
            self.wait_q.wake_one();
            wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
        }
        Some(Ok(SIGNALFD_SIGINFO_SIZE))
    }

    /// Fast non-blocking single-record `read(2)` on a `signalfd` (`buf_len` in
    /// `128..256`, the canonical `read(sfd, &ssi, sizeof(ssi))` case). Avoids
    /// initializing an 8-element `SigInfo` batch and avoids `PROCESS_TABLE.read()`
    /// via `with_current_process_locked_on_cpu`. Returns `None` when blocking is needed.
    #[inline]
    pub fn try_read_one_nonblock_with_commit(
        &self,
        cpu: usize,
        pid: crate::process::ProcessId,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Option<Result<usize, SyscallError>> {
        if buf_len < SIGNALFD_SIGINFO_SIZE {
            return Some(Err(SyscallError::EINVAL));
        }
        if buf_len >= SIGNALFD_SIGINFO_SIZE * 2 {
            return None;
        }
        if self.closed.load(Ordering::Acquire) {
            return Some(Err(SyscallError::EBADF));
        }
        let mask = self.mask();
        let popped = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
            if let Some((sig, entry, from_shared)) = proc.take_pending_entry_for_sigwait(mask) {
                let more = (proc.pending_bits_with_ptrace() & mask) != 0;
                Some((sig, entry, from_shared, more))
            } else {
                None
            }
        })?;
        let Some((sig, entry, from_shared, more_matching)) = popped else {
            if self.is_nonblock() {
                return Some(Err(SyscallError::EAGAIN));
            }
            return None;
        };
        let mut wire = [0u8; SIGNALFD_SIGINFO_SIZE];
        encode_signalfd_siginfo(sig, entry.info(), &mut wire);
        if let Err(err) = copyout(&wire) {
            let mut rollback = Some(entry);
            let _ = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
                if let Some(e) = rollback.take() {
                    proc.requeue_signalfd_rollback_entry(sig, e, from_shared);
                }
            });
            if let Some(e) = rollback {
                if let Some(proc_arc) = get_process(pid) {
                    proc_arc
                        .lock()
                        .requeue_signalfd_rollback_entry(sig, e, from_shared);
                }
            }
            self.bump_notify_seq();
            self.wait_q.wake_all();
            wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
            return Some(Err(err));
        }
        drop(entry);
        if more_matching {
            self.bump_notify_seq();
            self.wait_q.wake_one();
            wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
        }
        Some(Ok(SIGNALFD_SIGINFO_SIZE))
    }

    /// Linux `read(2)` on a `signalfd`: dequeues 1..N matching pending signals
    /// from the calling thread/group into 128-byte `signalfd_siginfo` structs,
    /// rolling back on `EFAULT` so signals are never lost.
    pub fn read_with_commit(
        &self,
        buf_len: usize,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        self.read_with_commit_proc(buf_len, None, copyout)
    }

    /// `read_with_commit` variant reusing the syscall-entry `ProcessArc` (when
    /// available) and using a 128-byte stack buffer on the common single-signal read.
    pub fn read_with_commit_proc(
        &self,
        buf_len: usize,
        entry_proc: Option<&crate::process::ProcessArc>,
        copyout: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if buf_len < SIGNALFD_SIGINFO_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let fallback;
        let proc_arc = match entry_proc {
            Some(arc) => arc,
            None => {
                fallback = get_process(pid).ok_or(SyscallError::ESRCH)?;
                &fallback
            }
        };
        const MAX_BATCH: usize = 8;
        let max_records = (buf_len / SIGNALFD_SIGINFO_SIZE).min(MAX_BATCH);

        // Fast single-record non-blocking check (avoids initializing an 8-element
        // batch on the common 128B `signalfd` read).
        if max_records == 1 && !self.closed.load(Ordering::Acquire) {
            let mask = self.mask();
            let popped = {
                let mut proc = proc_arc.lock();
                proc.take_pending_entry_for_sigwait(mask)
                    .map(|(sig, entry, from_shared)| {
                        (
                            sig,
                            entry,
                            from_shared,
                            (proc.pending_bits_with_ptrace() & mask) != 0,
                        )
                    })
            };
            if let Some((sig, entry, from_shared, more_matching)) = popped {
                let mut wire = [0u8; SIGNALFD_SIGINFO_SIZE];
                encode_signalfd_siginfo(sig, entry.info(), &mut wire);
                if let Err(err) = copyout(&wire) {
                    proc_arc
                        .lock()
                        .requeue_signalfd_rollback_entry(sig, entry, from_shared);
                    self.bump_notify_seq();
                    self.wait_q.wake_all();
                    wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
                    return Err(err);
                }
                drop(entry);
                if more_matching {
                    self.bump_notify_seq();
                    self.wait_q.wake_one();
                    wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
                }
                return Ok(SIGNALFD_SIGINFO_SIZE);
            }
            if self.is_nonblock() {
                return Err(SyscallError::EAGAIN);
            }
        }

        let _sfd_guard = BlockingWaiterGuard::enter(&SIGNALFD_BLOCKING_WAITERS);
        loop {
            if self.closed.load(Ordering::Acquire) {
                return Err(SyscallError::EBADF);
            }
            // Snapshot wait_q wake_epoch BEFORE checking pending signals so a
            // concurrent `notify_signalfds_for_signal` wakeup cannot be missed
            // in the window before sleeping (#442 `kc-events-tty-7`).
            let wait_epoch = self.wait_q.wake_epoch();
            let seq = self.notify_seq.load(Ordering::SeqCst);
            let mask = self.mask();

            let mut popped: [Option<(Signal, crate::signal::QueuedSigEntry, bool)>; MAX_BATCH] =
                [const { None }; MAX_BATCH];
            let mut count = 0usize;
            let mut more_matching = false;
            let mut other_deliverable = false;
            let nonblock = self.is_nonblock();

            {
                let mut proc = proc_arc.lock();
                while count < max_records {
                    if let Some(triple) = proc.take_pending_entry_for_sigwait(mask) {
                        popped[count] = Some(triple);
                        count += 1;
                    } else {
                        break;
                    }
                }
                if count > 0 {
                    more_matching = (proc.pending_bits_with_ptrace() & mask) != 0;
                } else if !nonblock {
                    let actions = proc.sigactions.lock();
                    let ptrace_bit = proc.ptrace_pending_bits();
                    other_deliverable = crate::signal::select_for_delivery(
                        (proc.wait_pending_bits() | ptrace_bit)
                            & !mask
                            & !crate::signal::uncatchable_mask(),
                        proc.blocked,
                        &actions,
                        crate::signal::DeliveryMode::AnyActionable,
                    )
                    .is_some();
                }
            }

            if count > 0 {
                let total_bytes = count * SIGNALFD_SIGINFO_SIZE;
                let copy_res = if count == 1 {
                    let mut wire = [0u8; SIGNALFD_SIGINFO_SIZE];
                    if let Some((sig, ref entry, _)) = popped[0] {
                        encode_signalfd_siginfo(sig, entry.info(), &mut wire);
                    }
                    copyout(&wire)
                } else {
                    let mut wire = [0u8; MAX_BATCH * SIGNALFD_SIGINFO_SIZE];
                    for (i, item) in popped[..count].iter().enumerate() {
                        if let Some((sig, ref entry, _)) = *item {
                            let off = i * SIGNALFD_SIGINFO_SIZE;
                            let slot: &mut [u8; SIGNALFD_SIGINFO_SIZE] = (&mut wire
                                [off..off + SIGNALFD_SIGINFO_SIZE])
                                .try_into()
                                .expect("128B slice");
                            encode_signalfd_siginfo(sig, entry.info(), slot);
                        }
                    }
                    copyout(&wire[..total_bytes])
                };
                if let Err(err) = copy_res {
                    // Roll back popped signals in reverse order to the FIFO head
                    // of their originating queue so EFAULT preserves exact FIFO
                    // ordering, sibling visibility, and `RLIMIT_SIGPENDING` charges.
                    {
                        let mut proc = proc_arc.lock();
                        for slot in popped[..count].iter_mut().rev() {
                            if let Some((sig, entry, from_shared)) = slot.take() {
                                proc.requeue_signalfd_rollback_entry(sig, entry, from_shared);
                            }
                        }
                    }
                    self.bump_notify_seq();
                    self.wait_q.wake_all();
                    wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
                    return Err(err);
                }
                drop(popped);
                if more_matching {
                    self.bump_notify_seq();
                    self.wait_q.wake_one();
                    wait_key::notify_wait_key(WaitKey::SignalFd(self.id));
                }
                return Ok(total_bytes);
            }

            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if crate::process::wait_should_abort(pid) {
                return Err(SyscallError::EINTR);
            }
            match crate::syscall::maybe_handle_ptrace_stop_in_wait(pid) {
                crate::syscall::WaitPtraceAction::None => {}
                crate::syscall::WaitPtraceAction::ContinueWait => continue,
                crate::syscall::WaitPtraceAction::AbortToSyscallExit => {
                    return Err(SyscallError::EINTR);
                }
            }
            if other_deliverable {
                return Err(SyscallError::EINTR);
            }

            if self.notify_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.notify_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            match self.wait_q.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Interrupted => {
                    if crate::process::wait_should_abort(pid)
                        || crate::process::active_ptrace_count() == 0
                    {
                        return Err(SyscallError::EINTR);
                    }
                    continue;
                }
                net::WaitOutcome::Closed => return Err(SyscallError::EBADF),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }
}

static SIGNALFD_TABLE: RwLock<QuotaInstanceTable<SignalFdInstance, SIGNALFD_MAX_INSTANCES>> =
    RwLock::new(QuotaInstanceTable::new(&SIGNALFD_LEDGER));
static NEXT_SIGNALFD_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_SIGNALFDS: AtomicUsize = AtomicUsize::new(0);
static SIGNALFD_BLOCKING_WAITERS: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn has_active_signalfds() -> bool {
    ACTIVE_SIGNALFDS.load(Ordering::Acquire) != 0
}

#[inline]
pub fn has_active_signalfd_waiters() -> bool {
    ACTIVE_SIGNALFDS.load(Ordering::Acquire) != 0
        && (SIGNALFD_BLOCKING_WAITERS.load(Ordering::SeqCst) != 0 || wait_key::has_active_waiters())
}

pub fn get_signalfd(id: u64) -> Option<Arc<SignalFdInstance>> {
    SIGNALFD_TABLE
        .read()
        .instances
        .get(&id)
        .map(|e| Arc::clone(&e.inst))
}

pub fn create_signalfd(
    raw_mask: u64,
    nonblock: bool,
) -> Result<Arc<SignalFdInstance>, SyscallError> {
    create_signalfd_for_principal(raw_mask, nonblock, current_effective_host_principal())
}

#[cfg(test)]
fn create_signalfd_for_host_uid(
    raw_mask: u64,
    nonblock: bool,
    host_uid: u32,
) -> Result<Arc<SignalFdInstance>, SyscallError> {
    create_signalfd_for_principal(
        raw_mask,
        nonblock,
        ResourcePrincipal::effective_host_uid(host_uid, true),
    )
}

fn create_signalfd_for_principal(
    raw_mask: u64,
    nonblock: bool,
    principal: ResourcePrincipal,
) -> Result<Arc<SignalFdInstance>, SyscallError> {
    let host_uid = principal.host_uid().unwrap_or(UNMAPPED_HOST_UID);
    SIGNALFD_LEDGER
        .check_reserve(
            principal,
            1,
            QuotaInstanceTable::<SignalFdInstance, SIGNALFD_MAX_INSTANCES>::POLICY,
        )
        .map_err(map_eventfd_ledger_err)?;
    let id = NEXT_SIGNALFD_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::ENFILE)?;
    let sfd = if let Some(mut reused) = try_pop_recycled_arc(&SIGNALFD_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id = id;
            inst.quota_host_uid = host_uid;
            *inst.mask.get_mut() = raw_mask & !crate::signal::uncatchable_mask();
            *inst.nonblock.get_mut() = nonblock;
            *inst.closed.get_mut() = false;
            *inst.refcount.get_mut() = 1;
            *inst.notify_seq.get_mut() = 0;
            reused
        } else {
            drop(reused);
            SignalFdInstance::try_new_arc(id, raw_mask, nonblock, host_uid)?
        }
    } else {
        SignalFdInstance::try_new_arc(id, raw_mask, nonblock, host_uid)?
    };
    let retired = {
        let mut table = SIGNALFD_TABLE.write();
        match table.try_register(id, sfd.clone(), principal) {
            Ok(retired) => retired,
            Err(err) => {
                drop(table);
                drop(sfd);
                return Err(err);
            }
        }
    };
    drop(retired);
    let _ =
        ACTIVE_SIGNALFDS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    Ok(sfd)
}

pub fn close_signalfd(id: u64) {
    let Some(sfd) = ({
        let mut table = SIGNALFD_TABLE.write();
        let removed = table.unregister(id);
        if removed.is_some() {
            let prev = ACTIVE_SIGNALFDS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0, "ACTIVE_SIGNALFDS underflow");
        }
        removed
    }) else {
        return;
    };
    if Arc::strong_count(&sfd) == 1
        && !wait_key::has_active_waiters()
        && !crate::epoll::has_active_watches()
    {
        let owner_key = sfd._arc_charge.owner_key();
        recycle_or_drop_arc(&SIGNALFD_RECYCLE_POOL, owner_key, sfd);
        return;
    }
    sfd.closed.store(true, Ordering::Release);
    sfd.bump_notify_seq();
    sfd.wait_q.close();
    sfd.wait_q.wake_all();
    wait_key::notify_wait_key(WaitKey::SignalFd(id));
    crate::epoll::detach_watches_for_wait_key(WaitKey::SignalFd(id));
    drop(sfd);
}

/// Wake every `signalfd` watching `signal` (called from `signal::send_signal_inner`
/// strictly AFTER releasing all `Process` locks).
pub fn notify_signalfds_for_signal(signal: Signal) {
    if !has_active_signalfds() {
        return;
    }
    let has_blocking = SIGNALFD_BLOCKING_WAITERS.load(Ordering::SeqCst) != 0;
    let has_poll = wait_key::has_active_waiters();
    if !has_blocking && !has_poll {
        return;
    }
    let bit = signal.bit();
    let mut wake_ids = [0u64; 16];
    let mut wake_n = 0usize;
    let mut overflow = false;
    {
        let table = SIGNALFD_TABLE.read();
        for (&id, entry) in table.instances.iter() {
            let sfd = &entry.inst;
            if (sfd.mask() & bit) != 0 {
                sfd.bump_notify_seq();
                // Always wake when any blocking signalfd reader is active (even if
                // it has not yet registered in `wait_q`), so `wait_q.wake_all()`
                // advances `wake_epoch` for `wait_since` (#442 `kc-events-tty-7`).
                if wake_n < wake_ids.len() {
                    wake_ids[wake_n] = id;
                    wake_n += 1;
                } else {
                    overflow = true;
                }
            }
        }
    }
    if overflow {
        const WAKE_CHUNK: usize = 64;
        let mut cursor = 0u64;
        loop {
            let mut chunk = [0u64; WAKE_CHUNK];
            let mut chunk_len = 0usize;
            let mut last_seen = 0u64;
            {
                let table = SIGNALFD_TABLE.read();
                for (&id, entry) in table.instances.range(cursor..) {
                    let sfd = &entry.inst;
                    last_seen = id;
                    if (sfd.mask() & bit) != 0 {
                        chunk[chunk_len] = id;
                        chunk_len += 1;
                        if chunk_len == WAKE_CHUNK {
                            break;
                        }
                    }
                }
            }
            for &id in &chunk[..chunk_len] {
                if has_blocking {
                    if let Some(sfd) = get_signalfd(id) {
                        sfd.wait_q.wake_all();
                    }
                }
                if has_poll {
                    wait_key::notify_wait_key(WaitKey::SignalFd(id));
                }
            }
            if chunk_len < WAKE_CHUNK {
                break;
            }
            let Some(next) = last_seen.checked_add(1) else {
                break;
            };
            cursor = next;
        }
        return;
    }
    for &id in &wake_ids[..wake_n] {
        if has_blocking {
            if let Some(sfd) = get_signalfd(id) {
                sfd.wait_q.wake_all();
            }
        }
        if has_poll {
            wait_key::notify_wait_key(WaitKey::SignalFd(id));
        }
    }
}

/// Shared status-flags helper for `FileOps::status_flags` on N4.3 descriptors.
#[inline]
pub const fn nonblock_to_o_flags(nonblock: bool) -> u32 {
    if nonblock {
        2 | O_NONBLOCK_FLAG // O_RDWR | O_NONBLOCK
    } else {
        2 // O_RDWR
    }
}

// ============================================================================
// 4. PidFd Engine (Wave 3: pidfd_open / pidfd_send_signal / pidfd_getfd)
// ============================================================================

/// `pidfd_open(2)` flags (Linux x86-64 ABI).
pub const PIDFD_NONBLOCK: u32 = O_NONBLOCK_FLAG;
pub const PIDFD_VALID_FLAGS: u32 = PIDFD_NONBLOCK;
pub const PIDFD_MAX_INSTANCES: usize = 4096;

/// Core kernel object for one `pidfd_open(2)` open file description.
///
/// Binds to `(target_tgid, target_generation)` so PID recycling after reap can
/// never alias a stale `pidfd` onto a newly spawned process.
pub struct PidFdInstance {
    pub id: u64,
    pub target_tgid: crate::process::ProcessId,
    pub target_generation: u64,
    // Preserve group identity without keeping an exited group or its JobSlot live.
    target_group: Weak<crate::process::ThreadGroup>,
    quota_host_uid: u32,
    nonblock: AtomicBool,
    refcount: AtomicUsize,
    _arc_charge: HeapCharge,
}

impl PidFdInstance {
    /// Call with the target PCB locked, before inspecting its memory or files.
    pub(crate) fn matches_target(&self, target: &crate::process::Process) -> bool {
        target.pid == self.target_tgid
            && target.tgid == self.target_tgid
            && target.generation == self.target_generation
            && self
                .target_group
                .upgrade()
                .is_some_and(|group| Arc::ptr_eq(&target.thread_group, &group))
    }

    fn try_new_arc(
        id: u64,
        target_tgid: crate::process::ProcessId,
        target_generation: u64,
        target_group: Weak<crate::process::ThreadGroup>,
        nonblock: bool,
        quota_host_uid: u32,
    ) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            id,
            target_tgid,
            target_generation,
            target_group,
            quota_host_uid,
            nonblock: AtomicBool::new(nonblock),
            refcount: AtomicUsize::new(1),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock.store(nb, Ordering::Release);
    }

    #[inline]
    pub fn increment_refcount(&self) {
        // Bounded by open FD count; never an identity. lint-fetch-add: allow
        self.refcount.fetch_add(1, Ordering::AcqRel);
    }

    /// Increment refcount only while at least one live open-FD reference still
    /// exists (`refcount > 0`), failing closed once final `close()` reaches 0.
    #[inline]
    pub fn try_increment_refcount(&self) -> bool {
        self.refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur == 0 {
                    None
                } else {
                    cur.checked_add(1)
                }
            })
            .is_ok()
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        self.refcount
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1)
    }

    /// Linux `pidfd_poll` semantics:
    /// - Target still alive, mid-teardown, waiting on sibling cleanup, or
    ///   reserved for a non-child tracer (`state != Terminated && !(Zombie &&
    ///   teardown_done && members() == 1 && !ptrace_exit_pending_reap)`): not ready.
    /// - Thread group exited and reapable (`Terminated`, or `Zombie &&
    ///   teardown_done && members() == 1 && !ptrace_exit_pending_reap`, matching
    ///   generation): `POLLIN | POLLRDNORM`.
    /// - Target already reaped (absent or generation changed):
    ///   `POLLIN | POLLRDNORM | POLLHUP`.
    pub fn poll_readiness(&self) -> PollStatus {
        let Some(proc_arc) = get_process(self.target_tgid) else {
            return PollStatus {
                readable: true,
                writable: false,
                hup: true,
                err: false,
                rdhup: false,
            };
        };
        let (same_target, exited) = {
            let p = proc_arc.lock();
            if !self.matches_target(&p) {
                (false, true)
            } else {
                let done = p.state == crate::process::ProcessState::Terminated
                    || (p.state == crate::process::ProcessState::Zombie
                        && p.teardown_done.load(core::sync::atomic::Ordering::Acquire)
                        && p.thread_group.members() == 1
                        && !p.ptrace_exit_pending_reap);
                (true, done)
            }
        };
        if !same_target {
            PollStatus {
                readable: true,
                writable: false,
                hup: true,
                err: false,
                rdhup: false,
            }
        } else if exited {
            PollStatus {
                readable: true,
                writable: false,
                hup: false,
                err: false,
                rdhup: false,
            }
        } else {
            PollStatus::default()
        }
    }
}

static PIDFD_TABLE: RwLock<QuotaInstanceTable<PidFdInstance, PIDFD_MAX_INSTANCES>> =
    RwLock::new(QuotaInstanceTable::new(&PIDFD_LEDGER));
static NEXT_PIDFD_ID: AtomicU64 = AtomicU64::new(1);

/// RAII ownership pin keeping a live `PidFdInstance`'s open-FD refcount > 0
/// across `EPOLL_CTL_ADD` publication so a racing final `close(pidfd)` cannot
/// run `close_pidfd()` / `detach_watches_for_pidfd()` until watch insertion
/// finishes and all epoll locks are released.
pub struct PidFdOwnerPin {
    pfd: Arc<PidFdInstance>,
}

impl Drop for PidFdOwnerPin {
    fn drop(&mut self) {
        if self.pfd.decrement_refcount() == 0 {
            close_pidfd(self.pfd.id);
        }
    }
}

/// Pin a live `PidFdInstance` while holding `PIDFD_TABLE.read()` without
/// cloning an `Arc` if final `close()` has already driven `refcount` to 0
/// (zero heap drops on `None` while callers hold `FilesTable`/`Process` locks).
pub fn try_pin_pidfd(id: u64) -> Option<PidFdOwnerPin> {
    let table = PIDFD_TABLE.read();
    let entry = table.instances.get(&id)?;
    if entry.inst.try_increment_refcount() {
        Some(PidFdOwnerPin {
            pfd: Arc::clone(&entry.inst),
        })
    } else {
        None
    }
}

pub fn get_pidfd(id: u64) -> Option<Arc<PidFdInstance>> {
    PIDFD_TABLE
        .read()
        .instances
        .get(&id)
        .map(|e| Arc::clone(&e.inst))
}

pub fn create_pidfd(
    target_tgid: crate::process::ProcessId,
    target_generation: u64,
    target_group: Weak<crate::process::ThreadGroup>,
    nonblock: bool,
) -> Result<Arc<PidFdInstance>, SyscallError> {
    create_pidfd_for_principal(
        target_tgid,
        target_generation,
        target_group,
        nonblock,
        current_effective_host_principal(),
    )
}

#[cfg(test)]
fn create_pidfd_for_host_uid(
    target_tgid: crate::process::ProcessId,
    target_generation: u64,
    nonblock: bool,
    host_uid: u32,
) -> Result<Arc<PidFdInstance>, SyscallError> {
    create_pidfd_for_principal(
        target_tgid,
        target_generation,
        Weak::new(),
        nonblock,
        ResourcePrincipal::effective_host_uid(host_uid, true),
    )
}

fn create_pidfd_for_principal(
    target_tgid: crate::process::ProcessId,
    target_generation: u64,
    target_group: Weak<crate::process::ThreadGroup>,
    nonblock: bool,
    principal: ResourcePrincipal,
) -> Result<Arc<PidFdInstance>, SyscallError> {
    let host_uid = principal.host_uid().unwrap_or(UNMAPPED_HOST_UID);
    PIDFD_LEDGER
        .check_reserve(
            principal,
            1,
            QuotaInstanceTable::<PidFdInstance, PIDFD_MAX_INSTANCES>::POLICY,
        )
        .map_err(map_eventfd_ledger_err)?;
    let id = NEXT_PIDFD_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
        .map_err(|_| SyscallError::ENFILE)?;
    let pfd = PidFdInstance::try_new_arc(
        id,
        target_tgid,
        target_generation,
        target_group,
        nonblock,
        host_uid,
    )?;
    let retired = {
        let mut table = PIDFD_TABLE.write();
        match table.try_register(id, pfd.clone(), principal) {
            Ok(retired) => retired,
            Err(err) => {
                drop(table);
                drop(pfd);
                return Err(err);
            }
        }
    };
    drop(retired);
    Ok(pfd)
}

pub fn close_pidfd(id: u64) {
    let removed = PIDFD_TABLE.write().unregister(id);
    let target_tgid = removed.as_ref().map(|pfd| pfd.target_tgid);
    drop(removed);
    if let Some(tgid) = target_tgid {
        crate::epoll::detach_watches_for_pidfd(id, tgid);
    }
}

// ============================================================================
// Hosted Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    extern crate std;
    std::thread_local! {
        // Inject a competing wake precisely after the last sequence check.
        static BEFORE_WAIT: core::cell::Cell<Option<fn(&EventFdInstance)>> =
            const { core::cell::Cell::new(None) };
    }

    pub(super) fn run_before_wait_hook(efd: &EventFdInstance) {
        if let Some(hook) = BEFORE_WAIT.take() {
            hook(efd);
        }
    }

    #[test]
    fn issue_908_eventfd_waiters_observe_a_wake_consumed_by_another_waiter() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let efd = create_eventfd(0, false, false).unwrap();
        BEFORE_WAIT.set(Some(|fd| {
            fd.write(&7u64.to_ne_bytes()).unwrap();
            assert!(fd.rx_wait.try_consume_wakeup());
        }));
        assert_eq!(
            efd.read_with_commit(8, &mut |bytes| {
                assert_eq!(bytes, &7u64.to_ne_bytes());
                Ok(())
            }),
            Ok(8)
        );

        efd.write(&(u64::MAX - 1).to_ne_bytes()).unwrap();
        BEFORE_WAIT.set(Some(|fd| {
            fd.read_with_commit(8, &mut |_| Ok(())).unwrap();
            assert!(fd.tx_wait.try_consume_wakeup());
        }));
        assert_eq!(efd.write(&1u64.to_ne_bytes()), Ok(8));
        assert_eq!(efd.inner.lock().count, 1);
        close_eventfd(efd.id);
    }

    #[test]
    fn issue_908_poll_preserves_due_timerfd_for_wait_key_drain() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _drain = TIMERFD_DRAIN_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let timer = create_timerfd(CLOCK_MONOTONIC, true).unwrap();
        let key = WaitKey::TimerFd(timer.id);
        let guard = wait_key::PollWaitGuard::try_acquire(&[key]).unwrap();
        for interval in [0, NS_PER_SEC] {
            timer.settime(0, interval, NS_PER_SEC).unwrap();
            drain_deferred_timerfds();
            // Put only this arm at its deadline, without advancing the global
            // clock or relying on an IRQ to request deferred work.
            let original = {
                let mut g = timer.inner.lock();
                g.expiry_ns = Some(crate::time::monotonic_ns());
                sync_timerfd_deadline(timer.id, g.expiry_ns);
                g.expiry_ns
            };
            guard.prepare_scan();
            let before = timer.wait_q.wake_epoch();
            assert!(timer.poll_readiness().readable);
            assert!(timer.poll_readiness().readable);
            assert!(TIMERFD_DEFERRED.load(Ordering::Acquire));
            assert_eq!(
                TIMERFD_DEADLINES.lock().by_id.get(&timer.id).copied(),
                original
            );
            assert!(!guard.try_consume_wakeup_for_test());
            drain_deferred_timerfds();
            assert!(guard.try_consume_wakeup_for_test());
            assert_ne!(timer.wait_q.wake_epoch(), before);
            let rearmed = TIMERFD_DEADLINES.lock().by_id.get(&timer.id).copied();
            assert_eq!(rearmed.is_some(), interval != 0);
            assert_eq!(
                timer.read_with_commit(8, &mut |b| {
                    assert_eq!(b, &1u64.to_ne_bytes());
                    Ok(())
                }),
                Ok(8)
            );
            assert!(!timer.poll_readiness().readable);
        }
        close_timerfd(timer.id);
    }

    #[test]
    fn eventfd_normal_semaphore_overflow_and_efault_rollback() {
        mm::publish_heap_budgets();

        // 1. Normal mode: initval=3, add 4 => read returns 7, then EAGAIN.
        let efd = create_eventfd(3, false, true).expect("eventfd");
        assert!(efd.poll_readiness().readable);
        assert!(efd.poll_readiness().writable);
        assert_eq!(efd.write(&4u64.to_ne_bytes()), Ok(8));

        // Short read/write rejected with EINVAL.
        assert_eq!(
            efd.read_with_commit(4, &mut |_| Ok(())),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(efd.write(&[1, 2, 3, 4]), Err(SyscallError::EINVAL));
        // u64::MAX rejected with EINVAL.
        assert_eq!(
            efd.write(&u64::MAX.to_ne_bytes()),
            Err(SyscallError::EINVAL)
        );

        // Simulated EFAULT must preserve count=7!
        assert_eq!(
            efd.read_with_commit(8, &mut |_| Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        );
        let mut out = [0u8; 8];
        assert_eq!(
            efd.read_with_commit(8, &mut |b| {
                out.copy_from_slice(b);
                Ok(())
            }),
            Ok(8)
        );
        assert_eq!(u64::from_ne_bytes(out), 7);
        assert!(!efd.poll_readiness().readable);
        assert_eq!(
            efd.read_with_commit(8, &mut |_| Ok(())),
            Err(SyscallError::EAGAIN)
        );

        // Overflow boundary: write u64::MAX - 1 fills counter; next +1 -> EAGAIN.
        assert_eq!(efd.write(&(u64::MAX - 1).to_ne_bytes()), Ok(8));
        assert!(!efd.poll_readiness().writable);
        assert_eq!(efd.write(&1u64.to_ne_bytes()), Err(SyscallError::EAGAIN));
        close_eventfd(efd.id);

        // 2. Semaphore mode: initval=2 -> two reads each return 1, third EAGAIN.
        let sfd = create_eventfd(2, true, true).expect("sem eventfd");
        for _ in 0..2 {
            assert_eq!(
                sfd.read_with_commit(8, &mut |b| {
                    out.copy_from_slice(b);
                    Ok(())
                }),
                Ok(8)
            );
            assert_eq!(u64::from_ne_bytes(out), 1);
        }
        assert_eq!(
            sfd.read_with_commit(8, &mut |_| Ok(())),
            Err(SyscallError::EAGAIN)
        );
        close_eventfd(sfd.id);
    }

    #[test]
    fn timerfd_oneshot_periodic_overrun_disarm_and_abstime() {
        mm::publish_heap_budgets();
        let _drain_test_guard = TIMERFD_DRAIN_TEST_LOCK.lock();

        // Invalid clock rejected with EINVAL.
        assert!(create_timerfd(99, true).is_err());

        let tfd = create_timerfd(CLOCK_MONOTONIC, true).expect("timerfd");
        assert!(!tfd.poll_readiness().readable);
        assert_eq!(
            tfd.read_with_commit(8, &mut |_| Ok(())),
            Err(SyscallError::EAGAIN)
        );

        // Ensure monotonic clock is non-zero in hosted tests (where TICK_COUNT starts at 0)
        // so an absolute deadline in the past is strictly > 0 (0 disarms timerfd).
        for _ in 0..10 {
            crate::time::on_timer_tick();
        }
        let now = crate::time::monotonic_ns();
        let past_exp = now.saturating_sub(3_500_000).max(1);
        let (old_int, old_rem) = tfd
            .settime(TFD_TIMER_ABSTIME, 1_000_000, past_exp)
            .expect("settime abstime");
        assert_eq!((old_int, old_rem), (0, 0));
        assert!(tfd.poll_readiness().readable);

        // EFAULT rollback preserves unread expirations.
        assert_eq!(
            tfd.read_with_commit(8, &mut |_| Err(SyscallError::EFAULT)),
            Err(SyscallError::EFAULT)
        );
        let mut out = [0u8; 8];
        assert_eq!(
            tfd.read_with_commit(8, &mut |b| {
                out.copy_from_slice(b);
                Ok(())
            }),
            Ok(8)
        );
        let exp_count = u64::from_ne_bytes(out);
        assert!(exp_count >= 1, "expected immediate expiry count >= 1");

        // Disarm returns previous interval=1ms and clears armed deadline.
        let (prev_int, _prev_rem) = tfd.settime(0, 0, 0).expect("disarm");
        assert_eq!(prev_int, 1_000_000);
        assert_eq!(tfd.gettime().unwrap(), (0, 0));
        assert!(!tfd.poll_readiness().readable);

        close_timerfd(tfd.id);
    }

    #[test]
    fn signalfd_lifecycle_mask_and_siginfo_wire_layout() {
        mm::publish_heap_budgets();

        // SIGKILL (bit 8) and SIGSTOP (bit 18) must be stripped from mask.
        let raw = Signal::SIGUSR1.bit() | Signal::SIGKILL.bit() | Signal::SIGSTOP.bit();
        let sfd = create_signalfd(raw, true).expect("signalfd");
        assert_eq!(sfd.mask(), Signal::SIGUSR1.bit());
        assert!(has_active_signalfds());

        // Update mask to SIGUSR2.
        sfd.update_mask(Signal::SIGUSR2.bit() | Signal::SIGKILL.bit());
        assert_eq!(sfd.mask(), Signal::SIGUSR2.bit());

        // Verify exact 128-byte Linux signalfd_siginfo wire encoding.
        let info = SigInfo {
            signo: Signal::SIGUSR2.as_u8() as i32,
            errno: 0,
            code: -1, // SI_QUEUE
            pid: 4242,
            uid: 1000,
            value: 0x1122_3344_5566_7788,
            addr: 0,
        };
        let mut wire = [0u8; SIGNALFD_SIGINFO_SIZE];
        encode_signalfd_siginfo(Signal::SIGUSR2, info, &mut wire);
        assert_eq!(u32::from_ne_bytes(wire[0..4].try_into().unwrap()), 12); // SIGUSR2 = 12
        assert_eq!(i32::from_ne_bytes(wire[8..12].try_into().unwrap()), -1);
        assert_eq!(u32::from_ne_bytes(wire[12..16].try_into().unwrap()), 4242);
        assert_eq!(u32::from_ne_bytes(wire[16..20].try_into().unwrap()), 1000);
        assert_eq!(
            i32::from_ne_bytes(wire[44..48].try_into().unwrap()),
            0x5566_7788u32 as i32
        );
        assert_eq!(
            u64::from_ne_bytes(wire[48..56].try_into().unwrap()),
            0x1122_3344_5566_7788
        );

        close_signalfd(sfd.id);
    }

    #[test]
    fn timerfd_realtime_past_abstime_and_lazy_poll_wake() {
        mm::publish_heap_budgets();
        let _drain_test_guard = TIMERFD_DRAIN_TEST_LOCK.lock();

        // Advance monotonic time so a nonzero past deadline is available.
        for _ in 0..5 {
            crate::time::on_timer_tick();
        }
        let now_real = crate::time::realtime_ns();
        let tfd = create_timerfd(CLOCK_REALTIME, true).expect("realtime timerfd");
        // Set deadline 2.5ms in the past with 1ms interval -> exact overrun count = 3.
        let past_real = now_real.saturating_sub(2_500_000).max(1);
        let expected_min = (now_real.saturating_sub(past_real) / 1_000_000) + 1;
        tfd.settime(TFD_TIMER_ABSTIME, 1_000_000, past_real)
            .expect("realtime past abstime");

        let mut out = [0u8; 8];
        assert_eq!(
            tfd.read_with_commit(8, &mut |b| {
                out.copy_from_slice(b);
                Ok(())
            }),
            Ok(8)
        );
        assert!(u64::from_ne_bytes(out) >= expected_min);

        // Poll must leave the due deadline for the deferred wake, so a
        // concurrent blocked read(tfd) is never stranded.
        let tfd2 = create_timerfd(CLOCK_MONOTONIC, true).expect("mono timerfd");
        tfd2.settime(0, 0, 1_000_000).expect("arm 1ms");
        let seq_before = tfd2.notify_seq.load(Ordering::SeqCst);
        for _ in 0..2 {
            crate::time::on_timer_tick();
        }
        assert!(tfd2.poll_readiness().readable);
        drain_deferred_timerfds();
        assert_ne!(tfd2.notify_seq.load(Ordering::SeqCst), seq_before);

        close_timerfd(tfd.id);
        close_timerfd(tfd2.id);
    }

    #[test]
    fn pidfd_lifecycle_and_generation_readiness() {
        mm::publish_heap_budgets();

        // PidFd referencing a non-existent/reaped PID reports POLLIN | POLLHUP.
        let pfd = create_pidfd(999_999, 42, Weak::new(), true).expect("pidfd");
        assert!(pfd.is_nonblock());
        pfd.set_nonblock(false);
        assert!(!pfd.is_nonblock());

        let st = pfd.poll_readiness();
        assert!(st.readable);
        assert!(st.hup);
        assert!(!st.writable);

        pfd.increment_refcount();
        assert_eq!(pfd.decrement_refcount(), 1);
        assert_eq!(pfd.decrement_refcount(), 0);
        close_pidfd(pfd.id);
        assert!(get_pidfd(pfd.id).is_none());
    }

    #[test]
    fn signalfd_notify_advances_wait_epoch_for_blocking_reader_before_sleep() {
        mm::publish_heap_budgets();

        let sfd = create_signalfd(Signal::SIGUSR1.bit(), false).expect("signalfd");
        // Simulate a blocking reader inside `read_with_commit` that has entered
        // `BlockingWaiterGuard` and snapshotted `wait_epoch`, but has NOT yet
        // registered in `sfd.wait_q` (`has_waiters() == false`).
        let _guard = BlockingWaiterGuard::enter(&SIGNALFD_BLOCKING_WAITERS);
        let epoch_before = sfd.wait_q.wake_epoch();
        let seq_before = sfd.notify_seq.load(Ordering::SeqCst);
        assert!(!sfd.wait_q.has_waiters());

        notify_signalfds_for_signal(Signal::SIGUSR1);

        assert_ne!(
            sfd.notify_seq.load(Ordering::SeqCst),
            seq_before,
            "notify_seq must advance"
        );
        assert_ne!(
            sfd.wait_q.wake_epoch(),
            epoch_before,
            "wait_q wake_epoch must advance even before reader registers in wait_q"
        );

        drop(_guard);
        close_signalfd(sfd.id);
    }

    /// Serialize tests that move the wall clock, inspect the deadline index,
    /// or hold an unrelated timer's lock across a deferred drain.
    pub(super) static TIMERFD_DRAIN_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn timerfd_deadline_index_skips_unrelated_timers_and_clamps_tiny_interval() {
        mm::publish_heap_budgets();
        let _drain_test_guard = TIMERFD_DRAIN_TEST_LOCK.lock();

        let unrelated = create_timerfd(CLOCK_MONOTONIC, true).expect("unrelated timerfd");
        let near = create_timerfd(CLOCK_MONOTONIC, true).expect("near timerfd");

        // Arm `unrelated` far in the future (100 seconds).
        unrelated
            .settime(0, 0, 100 * NS_PER_SEC)
            .expect("arm unrelated");

        // Hold `unrelated.inner.lock()` on the CURRENT thread while arming,
        // polling, and draining `near`. If timerfd updates or drains still
        // scanned all timerfds, acquiring `unrelated.inner.lock()` recursively
        // would deadlock immediately; returning cleanly proves lock isolation.
        {
            let _hold = unrelated.inner.lock();
            // 1 ns periodic interval must be clamped to MIN_TIMERFD_INTERVAL_NS.
            near.settime(0, 1, 1_000_000).expect("arm near");
            let (interval, _) = near.gettime().expect("gettime near");
            assert_eq!(interval, MIN_TIMERFD_INTERVAL_NS);

            for _ in 0..3 {
                crate::time::on_timer_tick();
            }
            TIMERFD_DEFERRED.store(true, Ordering::Release);
            drain_deferred_timerfds();
            assert!(near.poll_readiness().readable);
        }

        close_timerfd(near.id);
        close_timerfd(unrelated.id);
    }

    #[test]
    fn timerfd_one_shot_batches_bound_moves_in_both_indexes() {
        mm::publish_heap_budgets();
        const CHUNK: usize = 64;
        // Leave headroom in the shared SocketObject budget for parallel tests.
        const COUNT: usize = 8 * CHUNK;
        let mut index = TimerFdDeadlineIndex::new();
        for id in 1..=COUNT as u64 {
            index.replace(id, Some(100)).unwrap();
        }

        let mut ids = [0; CHUNK];
        let mut moved = [0; 2];
        let sizes =
            |idx: &TimerFdDeadlineIndex| [idx.by_deadline.keys.len(), idx.by_id.slots.len()];
        for done in (0..COUNT).step_by(CHUNK) {
            let before = sizes(&index);
            let (n, more) = index.take_due(100, &mut ids);
            assert_eq!(n, CHUNK.min(COUNT - done));
            assert_eq!(more, done + n < COUNT);
            for (offset, &id) in ids[..n].iter().enumerate() {
                assert_eq!(id, (done + offset + 1) as u64);
                assert_eq!(index.by_id.get(&id), None);
                assert!(index.by_deadline.get(&(100, id)).is_none());
            }
            if more {
                assert_eq!(index.by_id.get(&(ids[n - 1] + 1)), Some(&100));
            }
            // In this ascending-ID case the holes are a prefix in both
            // vectors. Every survivor moves once when that vector shrinks.
            let after = sizes(&index);
            for i in 0..2 {
                if after[i] != before[i] {
                    moved[i] += after[i];
                }
            }
        }
        assert_eq!(sizes(&index), [0, 0]);
        assert_eq!(index.by_deadline.keys.capacity(), 0);
        assert_eq!(index.by_id.slots.capacity(), 0);
        assert_eq!(index.earliest(), u64::MAX);
        assert!(moved.iter().all(|&moves| moves <= COUNT), "{moved:?}");
    }

    #[test]
    fn timerfd_deadline_prefix_survives_reentry_and_earlier_rearm() {
        mm::publish_heap_budgets();
        let mut index = TimerFdDeadlineIndex::new();
        // Interleave ID order, with a tie spanning the batch boundary.
        for (id, exp) in [
            (1, 40),
            (2, 10),
            (3, 30),
            (4, 10),
            (5, 50),
            (6, 10),
            (7, 60),
        ] {
            index.replace(id, Some(exp)).unwrap();
        }
        assert_eq!(index.take_due(9, &mut [0; 2]), (0, false));
        assert_eq!(index.take_due(10, &mut []), (0, true));
        let mut ids = [0; 2];
        assert_eq!(index.take_due(10, &mut ids), (2, true));
        assert_eq!(ids, [2, 4]);
        assert_eq!(index.by_id.get(&4), None);
        assert_eq!(index.by_id.get(&6), Some(&10));

        // Model a periodic reinsertion and a nested drain while the first
        // batch is outside the lock. Cancel both retired and pending IDs.
        index.replace(2, Some(80)).unwrap();
        index.replace(4, None).unwrap();
        index.replace(3, None).unwrap();
        assert_eq!(index.take_due(10, &mut ids), (1, false));
        assert_eq!(ids[0], 6);
        assert_eq!(index.earliest(), 40);
        index.replace(6, Some(5)).unwrap();
        index.replace(1, Some(90)).unwrap();
        assert_eq!(index.earliest(), 5);
        assert_eq!(index.by_id.get(&4), None);
        assert_eq!(index.by_id.get(&6), Some(&5));
        assert_eq!(index.by_id.get(&2), Some(&80));
        assert_eq!(index.by_id.get(&3), None);
        assert!(index.by_deadline.get(&(40, 1)).is_none());
        let mut rest = [0; 8];
        assert_eq!(index.take_due(90, &mut rest), (5, false));
        assert_eq!(&rest[..5], &[6, 5, 7, 2, 1]);
        assert_eq!(index.earliest(), u64::MAX);
    }

    #[test]
    fn timerfd_compaction_preserves_scattered_later_ids_and_full_range_keys() {
        mm::publish_heap_budgets();
        let mut index = TimerFdDeadlineIndex::new();
        for id in 1..=16 {
            let exp = if id % 2 == 0 { 0 } else { u64::MAX };
            index.replace(id, Some(exp)).unwrap();
        }
        let mut ids = [0; 8];
        assert_eq!(index.take_due(0, &mut ids), (8, false));
        assert_eq!(ids, [2, 4, 6, 8, 10, 12, 14, 16]);
        assert_eq!(index.by_id.slots.len(), 8);
        for id in 1..=16 {
            assert_eq!(
                index.by_id.get(&id).copied(),
                (id % 2 == 1).then_some(u64::MAX)
            );
        }
        assert_eq!(index.take_due(u64::MAX, &mut ids), (8, false));
        assert_eq!(ids, [1, 3, 5, 7, 9, 11, 13, 15]);
    }

    #[test]
    fn eventfd_family_per_uid_quotas_and_root_reserve() {
        mm::publish_heap_budgets();

        // 1) Boundary contract for per-UID share (1/4) and root reserve (256).
        type EfdTable = QuotaInstanceTable<EventFdInstance, EVENTFD_MAX_INSTANCES>;
        assert_eq!(
            EfdTable::check_quota(EfdTable::PER_UID_CAP, EfdTable::PER_UID_CAP, 1000),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            EfdTable::check_quota(EfdTable::PER_UID_CAP, 0, 1001),
            Ok(())
        );
        assert_eq!(
            EfdTable::check_quota(EVENTFD_MAX_INSTANCES - EVENT_FD_ROOT_RESERVE, 0, 1001),
            Err(SyscallError::ENFILE)
        );
        assert_eq!(
            EfdTable::check_quota(EVENTFD_MAX_INSTANCES - EVENT_FD_ROOT_RESERVE, 0, 0),
            Ok(())
        );

        // 2) End-to-end UID tracking and cleanup on close across all 4 families.
        let efd = create_eventfd_for_host_uid(0, false, true, 3100).expect("efd");
        let tfd = create_timerfd_for_host_uid(CLOCK_MONOTONIC, true, 3100).expect("tfd");
        let sfd = create_signalfd_for_host_uid(Signal::SIGUSR1.bit(), true, 3100).expect("sfd");
        let pfd = create_pidfd_for_host_uid(999_998, 1, true, 3100).expect("pfd");

        assert_eq!(EVENTFD_TABLE.read().uid_count(3100), 1);
        assert_eq!(TIMERFD_TABLE.read().uid_count(3100), 1);
        assert_eq!(SIGNALFD_TABLE.read().uid_count(3100), 1);
        assert_eq!(PIDFD_TABLE.read().uid_count(3100), 1);

        close_eventfd(efd.id);
        close_timerfd(tfd.id);
        close_signalfd(sfd.id);
        close_pidfd(pfd.id);

        assert_eq!(EVENTFD_TABLE.read().uid_count(3100), 0);
        assert_eq!(TIMERFD_TABLE.read().uid_count(3100), 0);
        assert_eq!(SIGNALFD_TABLE.read().uid_count(3100), 0);
        assert_eq!(PIDFD_TABLE.read().uid_count(3100), 0);
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/event_fd_timer_uid.rs"]
mod event_fd_timer_uid_regression_tests;
