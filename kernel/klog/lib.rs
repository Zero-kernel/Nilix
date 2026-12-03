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
//! The hot path is a single `Relaxed` atomic load + integer compare.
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
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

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

/// Runtime minimum level.  Messages with `level >= LOG_MIN_LEVEL` are emitted.
/// Initialised to DISABLED; the boot path must call [`set_profile`].
static LOG_MIN_LEVEL: AtomicU8 = AtomicU8::new(LEVEL_DISABLED);

/// P1-1: Runtime gate for [`klog_always!`].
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

/// Set the klog filter from a profile.
///
/// Called once during early boot after the compliance subsystem selects a
/// profile.  Safe to call again if the profile changes at runtime.
///
/// P1-1: Also gates [`klog_always!`] — Secure profile suppresses all
/// `klog_always!` output.  Use [`klog_force!`] for output that must
/// appear regardless of profile.
#[inline]
pub fn set_profile(profile: KlogProfile) {
    let min = match profile {
        KlogProfile::Secure => LEVEL_DISABLED,
        KlogProfile::Balanced => Level::Warn as u8,
        KlogProfile::Performance => Level::Trace as u8,
    };
    LOG_MIN_LEVEL.store(min, Ordering::Release);
    // P1-1: Secure profile suppresses klog_always! to minimize info leakage.
    LOG_ALWAYS_ENABLED.store(profile != KlogProfile::Secure, Ordering::Release);
}

/// Disable all klog output.  Does **not** affect [`klog_always!`].
#[inline]
pub fn disable() {
    LOG_MIN_LEVEL.store(LEVEL_DISABLED, Ordering::Release);
}

/// Returns `true` if a message at `level` would currently be emitted.
///
/// Hot path: single `Relaxed` atomic load + integer compare.
#[inline(always)]
pub fn enabled(level: Level) -> bool {
    level as u8 >= LOG_MIN_LEVEL.load(Ordering::Relaxed)
}

/// P1-1: Returns `true` if [`klog_always!`] output is currently enabled.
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
    /// Saved `LOG_MIN_LEVEL` before `SYSLOG_ACTION_CONSOLE_OFF`.
    saved_console_level: Option<u8>,
}

struct KlogRing {
    lock: AtomicBool,
    inner: UnsafeCell<KlogRingInner>,
}

// SAFETY: Access to `inner` is serialized by `lock` (acquire/release spinlock).
unsafe impl Sync for KlogRing {}

static KLOG_RING: KlogRing = KlogRing {
    lock: AtomicBool::new(false),
    inner: UnsafeCell::new(KlogRingInner {
        buf: [0u8; KLOG_RING_CAP],
        write_pos: 0,
        read_pos: 0,
        clear_pos: 0,
        saved_console_level: None,
    }),
};

impl KlogRing {
    /// Non-blocking bounded try-lock for `_klog_print` so nested/IRQ/panic
    /// prints can never deadlock on the ring buffer.
    #[inline]
    fn try_with<R>(&self, f: impl FnOnce(&mut KlogRingInner) -> R) -> Option<R> {
        let mut acquired = false;
        for _ in 0..64 {
            if self
                .lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                acquired = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !acquired {
            return None;
        }
        // SAFETY: `self.lock` is held exclusively.
        let out = f(unsafe { &mut *self.inner.get() });
        self.lock.store(false, Ordering::Release);
        Some(out)
    }

    #[inline]
    fn with_lock<R>(&self, f: impl FnOnce(&mut KlogRingInner) -> R) -> R {
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: `self.lock` is held exclusively.
        let out = f(unsafe { &mut *self.inner.get() });
        self.lock.store(false, Ordering::Release);
        out
    }
}

impl KlogRingInner {
    fn push_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            let idx = (self.write_pos as usize) & (KLOG_RING_CAP - 1);
            self.buf[idx] = b;
            self.write_pos = self.write_pos.wrapping_add(1);
        }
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
        for (i, slot) in dst.iter_mut().take(n).enumerate() {
            let idx = (start.wrapping_add(i as u64) as usize) & (KLOG_RING_CAP - 1);
            *slot = self.buf[idx];
        }
        n
    }
}

/// Append raw bytes directly to the kernel log ring buffer.
pub fn ring_write_bytes(bytes: &[u8]) {
    let _ = KLOG_RING.try_with(|inner| inner.push_bytes(bytes));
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
        let cur = LOG_MIN_LEVEL.load(Ordering::Acquire);
        if inner.saved_console_level.is_none() {
            inner.saved_console_level = Some(cur);
        }
        LOG_MIN_LEVEL.store(LEVEL_DISABLED, Ordering::Release);
    });
}

/// Restore console klog output (`SYSLOG_ACTION_CONSOLE_ON`).
pub fn syslog_console_on() {
    KLOG_RING.with_lock(|inner| {
        if let Some(prev) = inner.saved_console_level.take() {
            LOG_MIN_LEVEL.store(prev, Ordering::Release);
        }
    });
}

/// Map Linux console loglevel (`1..=8`) to Nilix `Level` (`SYSLOG_ACTION_CONSOLE_LEVEL`).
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
        inner.saved_console_level = None;
        LOG_MIN_LEVEL.store(min, Ordering::Release);
    });
    true
}

struct RingTeeWriter;

impl core::fmt::Write for RingTeeWriter {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        ring_write_bytes(s.as_bytes());
        Ok(())
    }
}

// ============================================================================
// Output Helpers (not public API — used by macros)
// ============================================================================

#[doc(hidden)]
#[inline(always)]
pub fn _klog_print(args: core::fmt::Arguments) {
    let _ = RingTeeWriter.write_fmt(args);
    drivers::vga_buffer::_print(args);
}

// ============================================================================
// Macros
// ============================================================================

/// Profile-gated kernel output (boot banners, status messages).
///
/// P1-1: Suppressed in [`KlogProfile::Secure`] to minimize information
/// leakage.  For output that must appear regardless of profile (e.g.,
/// pre-panic diagnostics, security policy enforcement messages), use
/// [`klog_force!`] instead.
#[macro_export]
macro_rules! klog_always {
    () => {{
        if $crate::_klog_always_enabled() {
            $crate::_klog_print(format_args!("\n"));
        }
    }};
    ($($arg:tt)+) => {{
        if $crate::_klog_always_enabled() {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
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
        $crate::_klog_print(format_args!("\n"));
    }};
    ($($arg:tt)+) => {{
        $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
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
        if $crate::enabled($crate::Level::Error) {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Warn (always compiled in, runtime-filtered) ----
    (Warn, $($arg:tt)+) => {{
        if $crate::enabled($crate::Level::Warn) {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Info (always compiled in, runtime-filtered) ----
    (Info, $($arg:tt)+) => {{
        if $crate::enabled($crate::Level::Info) {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Debug (compiled out in release) ----
    (Debug, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if $crate::enabled($crate::Level::Debug) {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
    // ---- Trace (compiled out in release) ----
    (Trace, $($arg:tt)+) => {{
        #[cfg(debug_assertions)]
        if $crate::enabled($crate::Level::Trace) {
            $crate::_klog_print(format_args!("{}\n", format_args!($($arg)+)));
        }
    }};
}
