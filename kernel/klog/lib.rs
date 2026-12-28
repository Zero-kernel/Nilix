//! Zero-OS kernel logging (`klog`).
//!
//! This crate provides profile-aware, security-conscious logging macros that
//! replace ungated `println!` usage throughout the kernel.  It is designed to
//! be a lightweight dependency that every kernel sub-crate can import without
//! pulling in heavyweight subsystems.
//!
//! # Macro Overview
//!
//! | Macro | Release build | Profile-aware | Use case |
//! |-------|--------------|---------------|----------|
//! | [`kprintln!`] | Compiled out | No | Debug diagnostics (replaces `println!`) |
//! | [`klog!`] | Active | Yes | Operational logging with level filter |
//! | [`klog_always!`] | Active | Secure-gated | Boot banners, status messages |
//! | [`klog_force!`] | Active | No | Pre-panic diagnostics, critical errors |
//!
//! # Hardening Profile Integration
//!
//! Log filtering is **runtime** and derived from the active hardening profile.
//! The kernel boot path must call [`set_profile`] once the compliance subsystem
//! is initialised:
//!
//! - **Secure** : no output (zero information leak surface)
//! - **Balanced**: `Error` + `Warn` only
//! - **Performance**: all levels
//!
//! The profile sets the ring threshold and the initial console threshold.
//! Syslog console controls subsequently affect only the console.
//!
//! # Pointer Safety
//!
//! This crate intentionally does **not** depend on `security` (kptr_guard) to
//! avoid circular dependencies.  Callers MUST wrap kernel addresses with
//! `security::KptrGuard` before formatting:
//!
//! ```ignore
//! use security::KptrGuard;
//! klog!(Info, "page table root: {}", KptrGuard::from_addr(root));
//! ```
//!
//! Passing raw kernel addresses to any klog macro in production code is a
//! security policy violation.

#![no_std]

use core::cell::UnsafeCell;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

// ============================================================================
// Log Levels
// ============================================================================

/// Severity level for [`klog!`] messages.
///
/// Ordered from least severe ([`Trace`]) to most severe ([`Error`]).
/// The runtime filter allows messages at or above the configured minimum level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Level {
    /// Extremely verbose tracing (compiled out in release).
    Trace = 0,
    /// Developer-oriented debug information (compiled out in release).
    Debug = 1,
    /// Normal operational information.
    Info = 2,
    /// Potential problems that merit attention.
    Warn = 3,
    /// Errors that affect correctness or security.
    Error = 4,
}

// ============================================================================
// Profile Filter
// ============================================================================

/// Sentinel: all output suppressed.
const LEVEL_DISABLED: u8 = u8::MAX;

/// Both sinks start disabled until the boot path calls [`set_profile`].
static RING_MIN_LEVEL: AtomicU8 = AtomicU8::new(LEVEL_DISABLED);
static CONSOLE_MIN_LEVEL: AtomicU8 = AtomicU8::new(LEVEL_DISABLED);

/// Runtime gate for [`klog_always!`].
///
/// Defaults to `false` (fail-closed) until [`set_profile`] is called.
/// In `Secure` profile this remains `false`, suppressing all `klog_always!`
/// output to minimize information leakage.  Use [`klog_force!`] for
/// output that must appear regardless of profile (e.g., pre-panic diagnostics).
static LOG_ALWAYS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Hardening profile identifiers mirroring `compliance::HardeningProfile`.
///
/// Duplicated here to avoid a compile-time dependency on `compliance`.
/// Values MUST stay in sync with `compliance::HardeningProfile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KlogProfile {
    /// Maximum security, no klog output.
    Secure = 0,
    /// Balanced: errors and warnings only.
    Balanced = 1,
    /// Performance/debug: all levels.
    Performance = 2,
}

/// Sticky flag indicating `KlogProfile::Secure` was configured at boot.
/// When set, runtime `syslog(2)` console-level / console-on requests cannot
/// re-enable klog output (preventing privileged bypass of the locked Secure profile).
static SECURE_PROFILE_LOCKED: AtomicBool = AtomicBool::new(false);

/// Set the klog filter from a profile.
///
/// Called once during early boot after the compliance subsystem selects a
/// profile.  Safe to call again if the profile changes at runtime.
///
/// Also gates [`klog_always!`] — Secure profile suppresses all
/// `klog_always!` output.  Use [`klog_force!`] for output that must
/// appear regardless of profile.
#[inline]
pub fn set_profile(profile: KlogProfile) {
    let min = match profile {
        KlogProfile::Secure => LEVEL_DISABLED,
        KlogProfile::Balanced => Level::Warn as u8,
        KlogProfile::Performance => Level::Trace as u8,
    };
    KLOG_RING.with_lock(|inner| {
        inner.saved_console_level = None;
        SECURE_PROFILE_LOCKED.store(profile == KlogProfile::Secure, Ordering::Release);
        RING_MIN_LEVEL.store(min, Ordering::Release);
        CONSOLE_MIN_LEVEL.store(min, Ordering::Release);
    });
    // Secure profile suppresses klog_always! to minimize info leakage.
    LOG_ALWAYS_ENABLED.store(profile != KlogProfile::Secure, Ordering::Release);
}

/// Disable all klog output.  Does **not** affect [`klog_always!`].
#[inline]
pub fn disable() {
    RING_MIN_LEVEL.store(LEVEL_DISABLED, Ordering::Release);
    CONSOLE_MIN_LEVEL.store(LEVEL_DISABLED, Ordering::Release);
}

/// Returns `true` if either sink would accept a message at `level`.
#[inline(always)]
pub fn enabled(level: Level) -> bool {
    _klog_output(level).is_some()
}

/// Select both destinations before evaluating any formatting arguments.
#[doc(hidden)]
#[inline(always)]
pub fn _klog_output(level: Level) -> Option<OutputMode> {
    let ring = level as u8 >= RING_MIN_LEVEL.load(Ordering::Relaxed);
    let console = level as u8 >= CONSOLE_MIN_LEVEL.load(Ordering::Relaxed);
    match (ring, console) {
        (true, true) => Some(OutputMode::NonBlocking),
        (true, false) => Some(OutputMode::RingOnly),
        (false, true) => Some(OutputMode::ConsoleOnly),
        (false, false) => None,
    }
}

/// Returns `true` if [`klog_always!`] output is currently enabled.
///
/// Hot path: single `Relaxed` atomic load.  `klog_always!` output is
/// suppressed in `Secure` profile to minimize information leakage.
#[doc(hidden)]
#[inline(always)]
pub fn _klog_always_enabled() -> bool {
    LOG_ALWAYS_ENABLED.load(Ordering::Relaxed)
}

// ============================================================================
// Kernel Log Ring Buffer (`syslog(2)` / `dmesg`)
// ============================================================================

/// Fixed capacity of the in-kernel `dmesg` ring buffer (16 KiB, zero heap).
pub const KLOG_RING_CAP: usize = 16 * 1024;

struct KlogRingInner {
    buf: [u8; KLOG_RING_CAP],
    /// Monotonic total bytes ever written.
    write_pos: u64,
    /// Monotonic streaming read cursor for `SYSLOG_ACTION_READ` / `SIZE_UNREAD`.
    read_pos: u64,
    /// Monotonic snapshot clear position for `SYSLOG_ACTION_READ_ALL` / `READ_CLEAR` / `CLEAR`.
    clear_pos: u64,
    /// Saved `CONSOLE_MIN_LEVEL` before `SYSLOG_ACTION_CONSOLE_OFF`.
    saved_console_level: Option<u8>,
}

/// Cache-line-isolated spinlock bit to prevent ring buffer writes from bouncing
/// the lock's cache line across CPUs.
#[repr(align(64))]
struct CachePaddedLock(AtomicBool);

struct KlogRing {
    lock: CachePaddedLock,
    inner: UnsafeCell<KlogRingInner>,
}

// SAFETY: Access to `inner` is serialized by `lock` (IRQ-safe acquire/release spinlock).
unsafe impl Sync for KlogRing {}

static KLOG_RING: KlogRing = KlogRing {
    lock: CachePaddedLock(AtomicBool::new(false)),
    inner: UnsafeCell::new(KlogRingInner {
        buf: [0u8; KLOG_RING_CAP],
        write_pos: 0,
        read_pos: 0,
        clear_pos: 0,
        saved_console_level: None,
    }),
};

/// RAII IRQ-save + spinlock release guard for `KLOG_RING`.
///
/// Masking local IRQs while `KLOG_RING.lock` is held prevents both:
/// 1. Priority-inversion livelock when a timer tick preempts a `sys_syslog` reader;
/// 2. Same-CPU IRQ/panic re-entrancy dropping critical diagnostics from `dmesg`.
struct KlogIrqGuard<'a> {
    lock: &'a AtomicBool,
    restore_if: bool,
}

impl<'a> KlogIrqGuard<'a> {
    #[inline]
    fn save_and_disable_irqs() -> bool {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        {
            let rflags: u64;
            // SAFETY: Bare-metal kernel builds disable the System V red zone;
            // saving RFLAGS and executing `cli` masks local interrupts until
            // `restore_irqs` re-enables `IF` if it was previously set.
            // Do not pass `nomem`/`nostack`/`preserves_flags`: `pushfq`/`pop`
            // touches the stack and `cli` modifies `RFLAGS.IF`.
            unsafe {
                core::arch::asm!("pushfq", "pop {}", "cli", out(reg) rflags);
            }
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
            (rflags & (1 << 9)) != 0
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        {
            false
        }
    }

    #[inline]
    fn restore_irqs(enable: bool) {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        if enable {
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
            // SAFETY: Re-enables interrupts only if they were enabled prior to
            // `save_and_disable_irqs`.
            unsafe {
                core::arch::asm!("sti", options(nostack));
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        let _ = enable;
    }
}

impl Drop for KlogIrqGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.lock.store(false, Ordering::Release);
        Self::restore_irqs(self.restore_if);
    }
}

impl KlogRing {
    /// Non-blocking bounded try-lock for `_klog_print` so nested/NMI/panic
    /// prints can never deadlock on the ring buffer.
    #[inline]
    fn try_with<R>(&self, f: impl FnOnce(&mut KlogRingInner) -> R) -> Option<R> {
        let restore_if = KlogIrqGuard::save_and_disable_irqs();
        let mut acquired = false;
        for _ in 0..64 {
            if self
                .lock
                .0
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                acquired = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !acquired {
            KlogIrqGuard::restore_irqs(restore_if);
            return None;
        }
        let _guard = KlogIrqGuard {
            lock: &self.lock.0,
            restore_if,
        };
        // SAFETY: `self.lock` is held exclusively with local IRQs masked.
        Some(f(unsafe { &mut *self.inner.get() }))
    }

    #[inline]
    fn with_lock<R>(&self, f: impl FnOnce(&mut KlogRingInner) -> R) -> R {
        let restore_if = KlogIrqGuard::save_and_disable_irqs();
        while self
            .lock
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        let _guard = KlogIrqGuard {
            lock: &self.lock.0,
            restore_if,
        };
        // SAFETY: `self.lock` is held exclusively with local IRQs masked.
        f(unsafe { &mut *self.inner.get() })
    }
}

impl KlogRingInner {
    fn push_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // Only the trailing `KLOG_RING_CAP` bytes survive a single huge write.
        let tail = if bytes.len() > KLOG_RING_CAP {
            self.write_pos = self
                .write_pos
                .wrapping_add((bytes.len() - KLOG_RING_CAP) as u64);
            &bytes[bytes.len() - KLOG_RING_CAP..]
        } else {
            bytes
        };
        let start = (self.write_pos as usize) & (KLOG_RING_CAP - 1);
        let first = (KLOG_RING_CAP - start).min(tail.len());
        self.buf[start..start + first].copy_from_slice(&tail[..first]);
        let rem = tail.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&tail[first..]);
        }
        self.write_pos = self.write_pos.wrapping_add(tail.len() as u64);
        let oldest = self.write_pos.saturating_sub(KLOG_RING_CAP as u64);
        if self.read_pos < oldest {
            self.read_pos = oldest;
        }
        if self.clear_pos < oldest {
            self.clear_pos = oldest;
        }
    }

    fn copy_range(&self, start: u64, dst: &mut [u8]) -> usize {
        let avail = self.write_pos.saturating_sub(start) as usize;
        let n = avail.min(dst.len()).min(KLOG_RING_CAP);
        if n == 0 {
            return 0;
        }
        let off = (start as usize) & (KLOG_RING_CAP - 1);
        let first = (KLOG_RING_CAP - off).min(n);
        dst[..first].copy_from_slice(&self.buf[off..off + first]);
        let rem = n - first;
        if rem > 0 {
            dst[first..n].copy_from_slice(&self.buf[..rem]);
        }
        n
    }
}

/// Ring writes lost to contention since the last notice.
static PENDING_DROPS: AtomicU64 = AtomicU64::new(0);

// Format the notice directly into the locked ring without re-entering klog.
impl core::fmt::Write for KlogRingInner {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.push_bytes(s.as_bytes());
        Ok(())
    }
}

/// Append raw bytes directly to the kernel log ring buffer.
pub fn ring_write_bytes(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let written = KLOG_RING.try_with(|inner| {
        let dropped = PENDING_DROPS.swap(0, Ordering::Relaxed);
        if dropped != 0 {
            let _ = writeln!(inner, "[klog] {dropped} records dropped");
        }
        inner.push_bytes(bytes);
    });
    if written.is_none() {
        // lint-fetch-add: allow (diagnostic count of dropped ring writes)
        PENDING_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Number of unread bytes currently in the kernel log ring (`SYSLOG_ACTION_SIZE_UNREAD`).
pub fn syslog_size_unread() -> usize {
    KLOG_RING.with_lock(|inner| {
        let oldest = inner.write_pos.saturating_sub(KLOG_RING_CAP as u64);
        let start = inner.read_pos.max(oldest);
        inner.write_pos.saturating_sub(start) as usize
    })
}

/// Read unread bytes from the ring buffer (`SYSLOG_ACTION_READ`), advancing `read_pos`.
pub fn syslog_read_unread(dst: &mut [u8]) -> usize {
    KLOG_RING.with_lock(|inner| {
        let oldest = inner.write_pos.saturating_sub(KLOG_RING_CAP as u64);
        let start = inner.read_pos.max(oldest);
        let n = inner.copy_range(start, dst);
        inner.read_pos = start.wrapping_add(n as u64);
        n
    })
}

/// Read up to the most recent `dst.len()` uncleared bytes from the ring buffer
/// (`SYSLOG_ACTION_READ_ALL` / `SYSLOG_ACTION_READ_CLEAR`).
pub fn syslog_read_all(dst: &mut [u8], clear: bool) -> usize {
    KLOG_RING.with_lock(|inner| {
        let oldest = inner.write_pos.saturating_sub(KLOG_RING_CAP as u64);
        let floor = oldest.max(inner.clear_pos);
        let total = inner.write_pos.saturating_sub(floor) as usize;
        let take = total.min(dst.len());
        let start = inner.write_pos.saturating_sub(take as u64);
        let n = inner.copy_range(start, &mut dst[..take]);
        if clear {
            inner.clear_pos = inner.write_pos;
        }
        n
    })
}

/// Clear the snapshot ring cursor (`SYSLOG_ACTION_CLEAR`), leaving the
/// independent streaming `read_pos` cursor undisturbed.
pub fn syslog_clear() {
    KLOG_RING.with_lock(|inner| {
        inner.clear_pos = inner.write_pos;
    });
}

/// Suppress console klog output (`SYSLOG_ACTION_CONSOLE_OFF`).
pub fn syslog_console_off() {
    KLOG_RING.with_lock(|inner| {
        let cur = CONSOLE_MIN_LEVEL.load(Ordering::Acquire);
        if inner.saved_console_level.is_none() {
            inner.saved_console_level = Some(cur);
        }
        CONSOLE_MIN_LEVEL.store(LEVEL_DISABLED, Ordering::Release);
    });
}

/// Restore console klog output (`SYSLOG_ACTION_CONSOLE_ON`).
///
/// Refuses to re-enable console logging when `KlogProfile::Secure` is active.
pub fn syslog_console_on() {
    KLOG_RING.with_lock(|inner| {
        if SECURE_PROFILE_LOCKED.load(Ordering::Acquire) {
            return;
        }
        if let Some(prev) = inner.saved_console_level.take() {
            CONSOLE_MIN_LEVEL.store(prev, Ordering::Release);
        }
    });
}

/// Map Linux console loglevel (`1..=8`) to Nilix `Level` (`SYSLOG_ACTION_CONSOLE_LEVEL`).
///
/// Returns `false` if `linux_level` is out of range or `KlogProfile::Secure` is locked.
pub fn syslog_set_console_level(linux_level: i32) -> bool {
    if !(1..=8).contains(&linux_level) {
        return false;
    }
    let min = match linux_level {
        1..=4 => Level::Error as u8,
        5 => Level::Warn as u8,
        6 => Level::Info as u8,
        7 => Level::Debug as u8,
        _ => Level::Trace as u8,
    };
    KLOG_RING.with_lock(|inner| {
        if SECURE_PROFILE_LOCKED.load(Ordering::Acquire) {
            return false;
        }
        inner.saved_console_level = None;
        CONSOLE_MIN_LEVEL.store(min, Ordering::Release);
        true
    })
}

/// Stack-buffered ring writer that coalesces all `core::fmt` fragments of a
/// single `klog!` line into one `KLOG_RING` lock acquisition, eliminating
/// mid-line SMP interleaving and per-fragment lock contention, and emits the
/// already-formatted bytes once to the console sink without formatting twice.
struct RingLineBuffer {
    buf: [u8; 512],
    len: usize,
    mode: OutputMode,
}

#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    RingOnly,
    ConsoleOnly,
    NonBlocking,
    Forced,
}

impl RingLineBuffer {
    #[inline]
    fn new(mode: OutputMode) -> Self {
        Self {
            buf: [0u8; 512],
            len: 0,
            mode,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.len > 0 {
            let slice = &self.buf[..self.len];
            if self.mode != OutputMode::ConsoleOnly {
                ring_write_bytes(slice);
            }
            if self.mode != OutputMode::RingOnly {
                if let Ok(text) = core::str::from_utf8(slice) {
                    #[cfg(not(test))]
                    match self.mode {
                        OutputMode::NonBlocking | OutputMode::ConsoleOnly => {
                            drivers::vga_buffer::_print_preformatted_nonblocking(text);
                        }
                        OutputMode::Forced => {
                            drivers::vga_buffer::_print_preformatted(text);
                        }
                        OutputMode::RingOnly => {}
                    }
                    #[cfg(test)]
                    {
                        let _ = text;
                        TEST_CONSOLE_EMIT_BYTES.fetch_add(slice.len(), Ordering::Relaxed);
                    }
                }
            }
            self.len = 0;
        }
    }
}

impl core::fmt::Write for RingLineBuffer {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let mut bytes = s.as_bytes();
        while !bytes.is_empty() {
            let space = self.buf.len() - self.len;
            if space == 0 {
                self.flush();
                continue;
            }
            let take = space.min(bytes.len());
            // Keep UTF-8 codepoints intact when splitting across 512-byte flushes.
            let mut split = take;
            if split < bytes.len() {
                while split > 0 && (bytes[split] & 0xC0) == 0x80 {
                    split -= 1;
                }
                if split == 0 {
                    if self.len > 0 {
                        self.flush();
                        continue;
                    }
                    split = take;
                }
            }
            self.buf[self.len..self.len + split].copy_from_slice(&bytes[..split]);
            self.len += split;
            bytes = &bytes[split..];
        }
        Ok(())
    }
}

// ============================================================================
// Per-Callsite Rate Limiting (`klog_ratelimited!`, `klog_force_ratelimited!`)
// ============================================================================

/// Default rate-limit window duration (5 seconds, matching Linux `DEFAULT_RATELIMIT_INTERVAL`).
pub const DEFAULT_RATELIMIT_INTERVAL_MS: u64 = 5_000;

/// Default maximum messages allowed per callsite per window (matching Linux `DEFAULT_RATELIMIT_BURST`).
pub const DEFAULT_RATELIMIT_BURST: u32 = 10;

/// Lock-free function pointer (`fn() -> u64`) returning monotonic milliseconds.
/// `0` means no clock hook has been registered yet.
static MONOTONIC_MS_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the kernel's monotonic millisecond clock for `klog_ratelimited!`.
#[inline]
pub fn register_monotonic_ms(clock_fn: fn() -> u64) {
    MONOTONIC_MS_HOOK.store(clock_fn as usize, Ordering::Release);
}

#[inline]
fn now_ms() -> u64 {
    let raw = MONOTONIC_MS_HOOK.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: `register_monotonic_ms` only stores valid `fn() -> u64` pointers.
        let clock_fn: fn() -> u64 = unsafe { core::mem::transmute(raw) };
        return clock_fn();
    }
    0
}

/// Outcome of checking a per-callsite [`RateLimitState`] token bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateLimitDecision {
    /// Emit the message; if `suppressed_prev > 0`, first report how many
    /// messages were suppressed in the previous window.
    Allow { suppressed_prev: u32 },
    /// Suppress this message (counted for the next reopened window).
    Suppress,
}

struct RateLimitInner {
    /// Window start timestamp in ms (`0` = uninitialized; active timestamps are `>= 1`).
    window_start_ms: u64,
    /// Number of messages already emitted in the active window.
    emitted: u32,
    /// Number of messages suppressed in the active window.
    suppressed: u32,
}

/// IRQ-safe, zero-heap per-callsite token bucket for `klog_ratelimited!`.
pub struct RateLimitState {
    lock: AtomicBool,
    inner: UnsafeCell<RateLimitInner>,
    interval_ms: u64,
    burst: u32,
}

// SAFETY: Access to `inner` is serialized by `lock` (IRQ-safe acquire/release spinlock).
unsafe impl Sync for RateLimitState {}

impl RateLimitState {
    /// Construct a rate limiter with explicit `interval_ms` and `burst`.
    pub const fn new(interval_ms: u64, burst: u32) -> Self {
        Self {
            lock: AtomicBool::new(false),
            inner: UnsafeCell::new(RateLimitInner {
                window_start_ms: 0,
                emitted: 0,
                suppressed: 0,
            }),
            interval_ms,
            burst,
        }
    }

    /// Construct a rate limiter with [`DEFAULT_RATELIMIT_INTERVAL_MS`] and [`DEFAULT_RATELIMIT_BURST`].
    pub const fn default_new() -> Self {
        Self::new(DEFAULT_RATELIMIT_INTERVAL_MS, DEFAULT_RATELIMIT_BURST)
    }

    /// Check the rate limiter against the registered monotonic clock.
    #[inline]
    pub fn check(&self) -> RateLimitDecision {
        self.check_at(now_ms())
    }

    /// Check the rate limiter at explicit timestamp `now_ms`.
    pub fn check_at(&self, now_ms: u64) -> RateLimitDecision {
        let restore_if = KlogIrqGuard::save_and_disable_irqs();
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        let _guard = KlogIrqGuard {
            lock: &self.lock,
            restore_if,
        };
        // SAFETY: `self.lock` is held exclusively with local IRQs masked.
        let inner = unsafe { &mut *self.inner.get() };
        // Encode active window starts as `now_ms.saturating_add(1)` so `0`
        // remains unambiguously "uninitialized" even when `now_ms == 0`.
        let encoded_now = now_ms.saturating_add(1);
        if inner.window_start_ms == 0
            || encoded_now.saturating_sub(inner.window_start_ms) >= self.interval_ms
        {
            inner.window_start_ms = encoded_now;
            let suppressed_prev = core::mem::replace(&mut inner.suppressed, 0);
            if self.burst > 0 {
                inner.emitted = 1;
                return RateLimitDecision::Allow { suppressed_prev };
            } else {
                inner.emitted = 0;
                inner.suppressed = 1;
                return RateLimitDecision::Suppress;
            }
        }

        if inner.emitted < self.burst {
            inner.emitted += 1;
            RateLimitDecision::Allow { suppressed_prev: 0 }
        } else {
            inner.suppressed = inner.suppressed.saturating_add(1);
            RateLimitDecision::Suppress
        }
    }
}

// ============================================================================
// Output Helpers (not public API — used by macros)
// ============================================================================

#[doc(hidden)]
#[inline(never)]
pub fn _klog_print(mode: OutputMode, args: core::fmt::Arguments) {
    let mut line = RingLineBuffer::new(mode);
    let _ = line.write_fmt(args);
    line.flush();
}

#[doc(hidden)]
#[inline(never)]
pub fn _klog_print_forced(args: core::fmt::Arguments) {
    _klog_print(OutputMode::Forced, args);
}

#[doc(hidden)]
#[inline(never)]
pub fn _klog_print_ratelimited(rl: &RateLimitState, mode: OutputMode, args: core::fmt::Arguments) {
    if let RateLimitDecision::Allow { suppressed_prev } = rl.check() {
        if suppressed_prev > 0 {
            _klog_print(
                mode,
                format_args!("[klog] {} messages suppressed\n", suppressed_prev),
            );
        }
        _klog_print(mode, args);
    }
}

/// Non-blocking ring-only log writer that never acquires VGA display or serial UART locks.
///
/// Safe to call from `IF=0` / `AS_PT_LOCK` critical sections (e.g., TLB shootdown
/// wait loops) where spinning on `DISPLAY_OWNER_CPU` / `SERIAL_OWNER_CPU` could AB-BA deadlock.
#[inline(never)]
pub fn ring_only_print(args: core::fmt::Arguments) {
    _klog_print(OutputMode::RingOnly, args);
}

/// Unconditional non-blocking log writer for both the dmesg ring buffer and console sink.
///
/// Serial output uses the non-blocking path that drops bytes on UART TX backpressure
/// instead of spinning. Callers that manage their own rate limiting or IRQ state
/// (such as user page-fault diagnostics) should call this public entry point rather
/// than reaching into `#[doc(hidden)]` macro helpers.
#[inline(never)]
pub fn nonblocking_print(args: core::fmt::Arguments) {
    _klog_print(OutputMode::NonBlocking, args);
}

// ============================================================================
// Macros
// ============================================================================

/// Profile-gated kernel output (boot banners, status messages).
///
/// Suppressed in [`KlogProfile::Secure`] to minimize information
/// leakage.  For output that must appear regardless of profile (e.g.,
/// pre-panic diagnostics, security policy enforcement messages), use
/// [`klog_force!`] instead.
#[macro_export]
macro_rules! klog_always {
    () => {{
        if $crate::_klog_always_enabled() {
            $crate::_klog_print_forced(format_args!("\n"));
        }
    }};
    ($($arg:tt)+) => {{
        if $crate::_klog_always_enabled() {
            $crate::_klog_print_forced(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
}

/// Truly unconditional kernel output — never suppressed by any profile.
///
/// Use sparingly: only for output that **must** appear regardless of
/// hardening profile.  Examples:
/// - Security policy enforcement messages immediately before `panic!()`
/// - Critical hardware errors that prevent boot
/// - Livepatch ECDSA key placeholder warnings
///
/// All other boot/status output should use [`klog_always!`] (profile-gated).
#[macro_export]
macro_rules! klog_force {
    () => {{
        $crate::_klog_print_forced(format_args!("\n"));
    }};
    ($($arg:tt)+) => {{
        $crate::_klog_print_forced(format_args!("{}\n", format_args!($($arg)+)));
    }};
}

/// Rate-limited unconditional kernel output for user-triggerable failure paths
/// (e.g. page-fault OOM / fatal fault diagnostics) that must still report
/// events under `KlogProfile::Secure` without allowing unprivileged dmesg floods.
#[macro_export]
macro_rules! klog_force_ratelimited {
    ($($arg:tt)+) => {{
        static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
        $crate::_klog_print_ratelimited(
            &__KLOG_RL,
            $crate::OutputMode::Forced,
            format_args!("{}\n", format_args!($($arg)+)),
        );
    }};
}

/// Debug-only kernel print — drop-in replacement for `println!`.
///
/// **Fully compiled out** in release builds (zero cost, zero binary impact).
/// Use this for developer diagnostics that should never appear in production.
#[macro_export]
macro_rules! kprintln {
    () => {{
        #[cfg(debug_assertions)]
        $crate::klog_always!();
    }};
    ($($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        $crate::klog_always!($($arg)+);
    }};
}

/// Profile-aware kernel logging.
///
/// `Debug` and `Trace` levels are additionally compiled out in release builds,
/// so they incur zero cost in production even if the profile would allow them.
///
/// # Examples
///
/// ```ignore
/// klog!(Error, "buddy allocator: OOM at order {}", order);
/// klog!(Warn,  "timer sweep took {}us", elapsed);
/// klog!(Info,  "SMP: {} CPUs online", count);
/// klog!(Debug, "sys_clone flags=0x{:x}", flags);
/// ```
#[macro_export]
macro_rules! klog {
    // ---- Error (always compiled in, runtime-filtered) ----
    (Error, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Error) {
            $crate::_klog_print(mode, format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Warn (always compiled in, runtime-filtered) ----
    (Warn, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Warn) {
            $crate::_klog_print(mode, format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Info (always compiled in, runtime-filtered) ----
    (Info, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Info) {
            $crate::_klog_print(mode, format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Debug (compiled out in release) ----
    (Debug, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if let Some(mode) = $crate::_klog_output($crate::Level::Debug) {
            $crate::_klog_print(mode, format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Trace (compiled out in release) ----
    (Trace, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if let Some(mode) = $crate::_klog_output($crate::Level::Trace) {
            $crate::_klog_print(mode, format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
}

/// Profile-aware, per-callsite rate-limited kernel logging.
///
/// Emits at most [`DEFAULT_RATELIMIT_BURST`] messages per
/// [`DEFAULT_RATELIMIT_INTERVAL_MS`] window at each callsite, then suppresses
/// excess lines and emits one `[klog] N messages suppressed` notice when the
/// next window opens. Use on all user-triggerable warning/error paths so an
/// unprivileged loop cannot flood the serial console or evict `dmesg`.
#[macro_export]
macro_rules! klog_ratelimited {
    (Error, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Error) {
            static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
            $crate::_klog_print_ratelimited(
                &__KLOG_RL,
                mode,
                format_args!("{}\n", format_args!($($arg)+)),
            );
        }
    }};
    (Warn, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Warn) {
            static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
            $crate::_klog_print_ratelimited(
                &__KLOG_RL,
                mode,
                format_args!("{}\n", format_args!($($arg)+)),
            );
        }
    }};
    (Info, $($arg:tt)+) => {{
        if let Some(mode) = $crate::_klog_output($crate::Level::Info) {
            static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
            $crate::_klog_print_ratelimited(
                &__KLOG_RL,
                mode,
                format_args!("{}\n", format_args!($($arg)+)),
            );
        }
    }};
    (Debug, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if let Some(mode) = $crate::_klog_output($crate::Level::Debug) {
            static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
            $crate::_klog_print_ratelimited(
                &__KLOG_RL,
                mode,
                format_args!("{}\n", format_args!($($arg)+)),
            );
        }
    }};
    (Trace, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if let Some(mode) = $crate::_klog_output($crate::Level::Trace) {
            static __KLOG_RL: $crate::RateLimitState = $crate::RateLimitState::default_new();
            $crate::_klog_print_ratelimited(
                &__KLOG_RL,
                mode,
                format_args!("{}\n", format_args!($($arg)+)),
            );
        }
    }};
}

#[cfg(test)]
static TEST_CONSOLE_EMIT_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::sync::{Mutex, MutexGuard};

    // The profile, ring, and hosted console sink are shared by all tests.
    fn setup() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock().unwrap();
        set_profile(KlogProfile::Balanced);
        syslog_clear();
        TEST_CONSOLE_EMIT_BYTES.store(0, Ordering::Relaxed);
        guard
    }

    fn assert_ring(expected: &[u8]) {
        let mut buf = [0u8; 256];
        let n = syslog_read_all(&mut buf, false);
        assert_eq!(&buf[..n], expected);
    }

    #[test]
    fn console_off_preserves_errors_in_dmesg() {
        let _guard = setup();
        syslog_console_off();
        klog!(Error, "muted error");
        assert_ring(b"muted error\n");
        assert_eq!(TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed), 0);

        syslog_console_on();
        klog!(Warn, "restored");
        assert_eq!(
            TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed),
            b"restored\n".len()
        );
    }

    #[test]
    fn console_level_filters_only_the_console() {
        let _guard = setup();
        assert!(syslog_set_console_level(1));
        klog!(Warn, "warning");
        klog_ratelimited!(Warn, "limited warning");
        assert_eq!(TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed), 0);
        klog!(Error, "error");
        assert_eq!(
            TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed),
            b"error\n".len()
        );
        assert_ring(b"warning\nlimited warning\nerror\n");

        // Raising console verbosity must not expand the Balanced ring filter.
        assert!(syslog_set_console_level(6));
        klog!(Info, "info");
        assert_eq!(
            TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed),
            b"error\ninfo\n".len()
        );
        assert_ring(b"warning\nlimited warning\nerror\n");
    }

    #[test]
    fn secure_profile_keeps_both_sinks_disabled() {
        let _guard = setup();
        syslog_console_off();
        set_profile(KlogProfile::Secure);
        syslog_console_on();
        assert!(!syslog_set_console_level(8));
        klog!(Error, "hidden");
        assert_ring(b"");
        assert_eq!(TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn nonblocking_print_writes_ring_and_console() {
        let _guard = setup();
        syslog_console_off();
        set_profile(KlogProfile::Secure);

        nonblocking_print(format_args!("user fault\n"));
        assert_ring(b"user fault\n");
        assert_eq!(
            TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed),
            b"user fault\n".len()
        );
    }

    #[test]
    fn ring_contention_reports_drops_once_on_next_write() {
        let _guard = setup();
        KLOG_RING.with_lock(|_| {
            ring_write_bytes(b"lost first\n");
            ring_write_bytes(b"lost second\n");
        });
        assert_eq!(PENDING_DROPS.load(Ordering::Relaxed), 2);
        assert_ring(b"");

        ring_write_bytes(b"next\n");
        assert_eq!(PENDING_DROPS.load(Ordering::Relaxed), 0);
        assert_ring(b"[klog] 2 records dropped\nnext\n");
        ring_write_bytes(b"later\n");
        assert_ring(b"[klog] 2 records dropped\nnext\nlater\n");
    }

    #[test]
    fn trace_klog1_ratelimit_bounds_dmesg_ring_and_reports_suppressed() {
        static MOCK_MS: AtomicU64 = AtomicU64::new(10_000);
        fn mock_clock() -> u64 {
            MOCK_MS.load(Ordering::Acquire)
        }

        let _guard = setup();
        MOCK_MS.store(10_000, Ordering::Release);
        register_monotonic_ms(mock_clock);

        // Shared callsite helper so the flood and post-window call exercise the
        // same per-callsite `RateLimitState`.
        fn emit_flood_site(label: &str, idx: u32) {
            klog_ratelimited!(Warn, "{} {}", label, idx);
        }

        // Write a marker that must survive a 10,000-iteration user-triggerable flood.
        ring_only_print(format_args!("MARKER_KEEP\n"));

        for i in 0..10_000u32 {
            emit_flood_site("flood-test line", i);
        }
        let console_bytes_during_flood = TEST_CONSOLE_EMIT_BYTES.load(Ordering::Relaxed);
        assert!(
            console_bytes_during_flood > 0 && console_bytes_during_flood < 1024,
            "console output must be bounded to one burst, got {} bytes",
            console_bytes_during_flood
        );

        // An independent callsite must still be allowed while the flood site is muted.
        klog_ratelimited!(Warn, "other-callsite line");

        let mut snap = [0u8; 4096];
        let n = syslog_read_all(&mut snap, false);
        let text = core::str::from_utf8(&snap[..n]).expect("valid utf8");
        assert!(text.contains("MARKER_KEEP\n"), "marker evicted from dmesg");
        assert!(text.contains("other-callsite line\n"));
        let flood_lines = text
            .lines()
            .filter(|l| l.starts_with("flood-test line "))
            .count();
        assert_eq!(flood_lines, DEFAULT_RATELIMIT_BURST as usize);

        // Advance past one rate-limit window: next call at the same callsite must
        // emit one suppression summary line plus the new message.
        MOCK_MS.store(10_000 + DEFAULT_RATELIMIT_INTERVAL_MS, Ordering::Release);
        emit_flood_site("post-window line", 1);

        let n2 = syslog_read_all(&mut snap, false);
        let text2 = core::str::from_utf8(&snap[..n2]).expect("valid utf8");
        let expected_suppressed = 10_000 - DEFAULT_RATELIMIT_BURST;
        let mut expected_msg = RingLineBuffer::new(OutputMode::RingOnly);
        let _ = write!(
            expected_msg,
            "[klog] {} messages suppressed",
            expected_suppressed
        );
        let expected_str = core::str::from_utf8(&expected_msg.buf[..expected_msg.len]).unwrap();
        assert!(
            text2.contains(expected_str),
            "missing suppression count line: got:\n{}",
            text2
        );
        assert!(text2.contains("post-window line 1\n"));
        assert!(text2.contains("MARKER_KEEP\n"));
    }
}
