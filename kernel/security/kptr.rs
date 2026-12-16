//! Kernel Pointer Guard for Zero-OS
//!
//! This module provides kernel pointer obfuscation to prevent information
//! leakage through kernel logs. Similar to Linux's `%pK` format specifier.
//!
//! # Security Goals
//!
//! 1. **Prevent KASLR Bypass**: Obfuscate kernel addresses in logs
//! 2. **Defense in Depth**: Even if logs are leaked, addresses are masked
//! 3. **Runtime Toggle**: Can be disabled for debugging
//!
//! # Usage
//!
//! ```rust,ignore
//! use security::KptrGuard;
//!
//! let ptr: *const u8 = some_kernel_address();
//! println!("Address: {}", KptrGuard::new(ptr));  // Shows obfuscated address
//! ```

use core::{
    fmt,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

/// Global switch for pointer obfuscation.
/// When enabled, all KptrGuard displays show obfuscated addresses.
static KPTR_GUARD_ENABLED: AtomicBool = AtomicBool::new(true);

/// Seqlock protecting the 128-bit SipHash-2-4 secret `(KPTR_SECRET_K0, KPTR_SECRET_K1)`.
///
/// Sequence value `0` means uninitialized; odd means a writer is updating the
/// key pair; non-zero even means a consistent `(k0, k1)` pair is published.
static KPTR_SEQ: AtomicU64 = AtomicU64::new(0);

/// 128-bit SipHash-2-4 secret material for one-way pointer hashing.
/// Initialized from TSC at early boot and reseeded from CSPRNG once RNG is ready.
static KPTR_SECRET_K0: AtomicU64 = AtomicU64::new(0);
static KPTR_SECRET_K1: AtomicU64 = AtomicU64::new(0);

/// Counter for additional entropy mixing across reseeds.
static KPTR_COUNTER: AtomicU64 = AtomicU64::new(0);
// Track whether kptr has been seeded with strong entropy.
// Before reseed_from_entropy() is called, the TSC-based secret is weak.
static KPTR_STRONG_SEEDED: AtomicBool = AtomicBool::new(false);

/// Wrapper for kernel pointers that renders an obfuscated address.
///
/// When displayed via `Display` or `Debug`, the address is obfuscated
/// if the global kptr guard is enabled. The raw address can still be
/// retrieved via `raw()` for internal kernel use.
#[derive(Clone, Copy)]
pub struct KptrGuard {
    addr: u64,
}

impl KptrGuard {
    /// Create a guard from a raw pointer.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let guard = KptrGuard::new(&some_variable as *const _);
    /// ```
    #[inline]
    pub fn new<T>(ptr: *const T) -> Self {
        KptrGuard { addr: ptr as u64 }
    }

    /// Create a guard from a mutable pointer.
    #[inline]
    pub fn from_mut<T>(ptr: *mut T) -> Self {
        KptrGuard { addr: ptr as u64 }
    }

    /// Create a guard from a known address (for tests or diagnostics).
    #[inline]
    pub fn from_addr(addr: u64) -> Self {
        KptrGuard { addr }
    }

    /// Get the raw underlying address.
    ///
    /// # Security Note
    ///
    /// This returns the actual address. Only use internally in the kernel;
    /// never expose this value to user space or logs.
    #[inline]
    pub fn raw(&self) -> u64 {
        self.addr
    }

    /// Get the value that will be displayed given the current global toggle.
    ///
    /// If kptr guard is enabled, returns the obfuscated value.
    /// If disabled, returns the raw address.
    #[inline]
    pub fn guarded_value(&self) -> u64 {
        if is_enabled() {
            obfuscate(self.addr)
        } else {
            self.addr
        }
    }

    /// Get the obfuscated value regardless of global toggle.
    ///
    /// Useful for testing or when you always want obfuscation.
    #[inline]
    pub fn obfuscated_value(&self) -> u64 {
        obfuscate(self.addr)
    }

    /// Check if this appears to be a kernel address (high half).
    #[inline]
    pub fn is_kernel_address(&self) -> bool {
        self.addr >= 0xFFFF_8000_0000_0000
    }
}

impl fmt::Display for KptrGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.guarded_value())
    }
}

impl fmt::Debug for KptrGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if is_enabled() {
            write!(f, "KptrGuard(0x{:016x})", self.guarded_value())
        } else {
            write!(f, "KptrGuard(0x{:016x} [raw])", self.addr)
        }
    }
}

impl fmt::Pointer for KptrGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.guarded_value())
    }
}

// ============================================================================
// Global Control Functions
// ============================================================================

/// Enable kernel pointer masking (default state).
///
/// When enabled, all `KptrGuard` displays show obfuscated addresses.
#[inline]
pub fn enable() {
    KPTR_GUARD_ENABLED.store(true, Ordering::Release);
}

/// Disable kernel pointer masking.
///
/// # Security Warning
///
/// Only disable for debugging. Production systems should always have
/// kptr guard enabled to prevent information leakage.
#[inline]
pub fn disable() {
    KPTR_GUARD_ENABLED.store(false, Ordering::Release);
}

/// Check whether pointer masking is enabled.
#[inline]
pub fn is_enabled() -> bool {
    KPTR_GUARD_ENABLED.load(Ordering::Acquire)
}

/// Reseed the guard secret with caller-provided entropy.
///
/// Derives a 128-bit SipHash-2-4 key pair `(k0, k1)` from `secret` and a
/// monotonic reseed counter. Returns `k0 ^ k1` (useful for verification).
pub fn reseed_with(secret: u64) -> u64 {
    let counter = KPTR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let k0 = mix64(secret ^ counter);
    let k1 = mix64(secret.rotate_left(31) ^ counter.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    // Any reseed installs a NEW secret of unknown strength, so clear
    // KPTR_STRONG_SEEDED BEFORE publishing the new key so readers never
    // observe strongly_seeded == true paired with a weak key.
    KPTR_STRONG_SEEDED.store(false, Ordering::SeqCst);
    store_secret_pair(k0, k1);
    k0 ^ k1
}

/// Reseed using hardware RNG if available, otherwise TSC.
///
/// This should be called after the RNG subsystem is initialized
/// to get cryptographically strong 128-bit entropy for SipHash-2-4.
pub fn reseed_from_entropy() -> u64 {
    let mut raw = [0u8; 16];
    if super::rng::fill_random(&mut raw).is_ok() {
        let mut k0 = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let mut k1 = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        for b in raw.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        if (k0 | k1) == 0 {
            k0 = 0x736f_6d65_7073_6575;
            k1 = 0x646f_7261_6e64_6f6d;
        }
        store_secret_pair(k0, k1);
        KPTR_STRONG_SEEDED.store(true, Ordering::SeqCst);
        k0 ^ k1
    } else {
        for b in raw.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        // TSC fallback: reseed, leaving KPTR_STRONG_SEEDED false.
        reseed_with(tsc_entropy())
    }
}

/// Query whether the kptr secret has been seeded from the hardware
/// CSPRNG (strong) rather than the TSC fallback (weak). Turns KPTR_STRONG_SEEDED
/// from a write-only flag into a readable property so a caller that must not
/// expose hashed kernel pointers under weak seeding can gate on it.
/// Consumed by the kdump export choke-point (`trace::kdump`), which
/// substitutes a constant sentinel for the obfuscated hash while the secret is
/// still TSC-weak (a weak-secret hash is potentially invertible; a constant is not).
pub fn kptr_strongly_seeded() -> bool {
    KPTR_STRONG_SEEDED.load(Ordering::SeqCst)
}

/// Initialize kptr guard with TSC-based entropy.
///
/// Called during early boot before RNG is available.
pub fn init() {
    let initial = tsc_entropy();
    let _ = reseed_with(initial);
}

// ============================================================================
// Internal Functions
// ============================================================================

/// Execute `f` with hardware interrupts disabled on bare metal so a seqlock
/// write on this CPU can never be interrupted by an IRQ handler calling
/// `obfuscate()` on the same CPU.
#[inline]
fn with_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

/// Publish a consistent 128-bit `(k0, k1)` secret pair under the seqlock.
fn store_secret_pair(k0: u64, k1: u64) {
    with_irqs_disabled(|| {
        let seq = loop {
            let s = KPTR_SEQ.load(Ordering::Acquire);
            if (s & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            match KPTR_SEQ.compare_exchange_weak(
                s,
                s.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break s,
                Err(_) => core::hint::spin_loop(),
            }
        };
        KPTR_SECRET_K0.store(k0, Ordering::Release);
        KPTR_SECRET_K1.store(k1, Ordering::Release);
        // Advance to the next non-zero even sequence number (skip 0 on wrap).
        let next = seq.wrapping_add(2);
        let published = if next == 0 { 2 } else { next };
        KPTR_SEQ.store(published, Ordering::Release);
    });
}

/// Obfuscate an address using keyed SipHash-2-4 (one-way PRF).
///
/// Maps `0` (NULL) to `0` matching Linux `%p` semantics.
#[inline]
fn obfuscate(addr: u64) -> u64 {
    if addr == 0 {
        return 0;
    }
    let (k0, k1) = ensure_secret_pair();
    siphash24_u64(k0, k1, addr)
}

/// Ensure the 128-bit secret is initialized and return a consistent `(k0, k1)` pair.
#[inline]
fn ensure_secret_pair() -> (u64, u64) {
    loop {
        let s1 = KPTR_SEQ.load(Ordering::Acquire);
        if s1 == 0 {
            // Uninitialized: lazily seed from TSC using a race-safe CAS 0 -> 1.
            let seeded = with_irqs_disabled(|| {
                if KPTR_SEQ
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let t = tsc_entropy();
                    let k0 = mix64(t);
                    let k1 = mix64(t.rotate_left(31) ^ 0x517c_c1b7_2722_0a95);
                    KPTR_SECRET_K0.store(k0, Ordering::Release);
                    KPTR_SECRET_K1.store(k1, Ordering::Release);
                    KPTR_SEQ.store(2, Ordering::Release);
                    Some((k0, k1))
                } else {
                    None
                }
            });
            if let Some(pair) = seeded {
                return pair;
            }
            core::hint::spin_loop();
            continue;
        }
        if (s1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        let k0 = KPTR_SECRET_K0.load(Ordering::Acquire);
        let k1 = KPTR_SECRET_K1.load(Ordering::Acquire);
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = KPTR_SEQ.load(Ordering::Acquire);
        if s1 == s2 {
            return (k0, k1);
        }
        core::hint::spin_loop();
    }
}

/// Standard SipHash-2-4 over a single 8-byte little-endian message `m`.
///
/// Matches Aumasson & Bernstein's reference SipHash-2-4 specification (and
/// Linux `ptr_to_hashval`), providing a cryptographically one-way 64-bit PRF
/// keyed by a 128-bit secret `(k0, k1)`.
#[inline]
fn siphash24_u64(k0: u64, k1: u64, m: u64) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    macro_rules! sipround {
        () => {
            v0 = v0.wrapping_add(v1);
            v1 = v1.rotate_left(13);
            v1 ^= v0;
            v0 = v0.rotate_left(32);
            v2 = v2.wrapping_add(v3);
            v3 = v3.rotate_left(16);
            v3 ^= v2;
            v0 = v0.wrapping_add(v3);
            v3 = v3.rotate_left(21);
            v3 ^= v0;
            v2 = v2.wrapping_add(v1);
            v1 = v1.rotate_left(17);
            v1 ^= v2;
            v2 = v2.rotate_left(32);
        };
    }

    // Absorb 8-byte message block.
    v3 ^= m;
    sipround!();
    sipround!();
    v0 ^= m;

    // Absorb final length block (len = 8 bytes -> b = 8 << 56).
    let b = 8u64 << 56;
    v3 ^= b;
    sipround!();
    sipround!();
    v0 ^= b;

    // Finalization (4 rounds).
    v2 ^= 0xff;
    sipround!();
    sipround!();
    sipround!();
    sipround!();

    v0 ^ v1 ^ v2 ^ v3
}

/// SplitMix64-based mixing function used to expand a single-word seed into
/// initial key material (never used directly as a pointer hash).
#[inline]
fn mix64(mut x: u64) -> u64 {
    // Constants derived from splitmix64
    x ^= 0x9e37_79b9_7f4a_7c15;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Get coarse entropy from the timestamp counter.
///
/// Not cryptographically secure, but provides reasonable initial entropy
/// for pointer obfuscation until the RNG subsystem is initialized.
#[inline]
fn tsc_entropy() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        core::arch::asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack, preserves_flags)
        );
    }
    // (operator-precedence / KASLR-in-logs entropy, VD-08):
    // Assemble the full 64-bit TSC FIRST, then XOR the mixing constant across
    // ALL bits. The prior one-liner
    //   ((high as u64) << 32) | (low as u64) ^ 0x5bf0_a8a5_5a5a_f00d
    // parses (Rust: `^` binds tighter than `|`) as
    //   ((high as u64) << 32) | ((low as u64) ^ 0x5bf0_a8a5_5a5a_f00d)
    // so the constant's HIGH half (0x5bf0_a8a5) was OR-ed into the high TSC
    // bits — forcing those bits permanently to 1 (constant, predictable) and
    // leaving only the low 32 bits actually mixed. The two-statement form makes
    // the precedence unambiguous and mixes the constant into the whole value.
    let tsc = ((high as u64) << 32) | (low as u64);
    tsc ^ 0x5bf0_a8a5_5a5a_f00d
}

// ============================================================================
// Convenience Functions
// ============================================================================

/// Format a raw pointer for safe logging.
///
/// This is a convenience function that creates a `KptrGuard` and formats it.
///
/// # Example
///
/// ```rust,ignore
/// println!("Address: {}", kptr::format_ptr(&some_value as *const _));
/// ```
#[inline]
pub fn format_ptr<T>(ptr: *const T) -> KptrGuard {
    KptrGuard::new(ptr)
}

/// Format a raw address for safe logging.
#[inline]
pub fn format_addr(addr: u64) -> KptrGuard {
    KptrGuard::from_addr(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_siphash24_kptr_vector_and_null_preservation() {
        // Reference SipHash-2-4 test vector #8 (key = 0x00..=0x0f,
        // 8-byte message = 0x00..=0x07) from Aumasson & Bernstein.
        let k0 = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        let k1 = u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]);
        let m = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        let h1 = siphash24_u64(k0, k1, m);
        let h2 = siphash24_u64(k0, k1, m);
        let h3 = siphash24_u64(k0, k1, m.wrapping_add(1));
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h1, m);
        assert_eq!(
            h1, 0x93f5_f579_9a93_2462,
            "SipHash-2-4 8-byte reference vector mismatch"
        );

        // NULL must map to 0 (Linux %p semantics); non-NULL kernel addresses obfuscate.
        assert_eq!(KptrGuard::from_addr(0).obfuscated_value(), 0);
        let addr = 0xFFFF_FFFF_8020_1000u64;
        let obf = KptrGuard::from_addr(addr).obfuscated_value();
        assert_ne!(obf, 0);
        assert_ne!(obf, addr);
        assert_eq!(KptrGuard::from_addr(addr).obfuscated_value(), obf);
    }
}
