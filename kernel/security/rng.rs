//! Hardware Random Number Generator and CSPRNG for Zero-OS
//!
//! This module provides cryptographically secure random number generation:
//!
//! - **RDRAND/RDSEED**: Hardware entropy from Intel/AMD processors
//! - **ChaCha20 CSPRNG**: Cryptographically Secure Pseudo-Random Number Generator
//!
//! # Security Design
//!
//! 1. **Primary entropy source**: RDSEED (true random, slower)
//! 2. **Fallback entropy source**: RDRAND (conditioned random, faster)
//! 3. **CSPRNG**: ChaCha20 stream cipher used as PRNG
//! 4. **Reseeding**: Periodically reseed from hardware entropy
//!
//! # Usage
//!
//! ```rust,ignore
//! // Initialize once during boot
//! rng::init_global()?;
//!
//! // Get random numbers
//! let value = rng::random_u64()?;
//!
//! // Fill buffer with random bytes
//! let mut buf = [0u8; 32];
//! rng::fill_random(&mut buf)?;
//! ```

use core::hint::spin_loop;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use spin::Mutex;

use crate::fips::FipsState;

/// RNG errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RngError {
    /// RDRAND instruction not supported by CPU
    RdRandUnsupported,
    /// RDSEED instruction not supported by CPU
    RdSeedUnsupported,
    /// Failed to obtain entropy after multiple attempts
    InsufficientEntropy,
    /// RNG not initialized
    NotInitialized,
    /// FIPS state is Failed/corrupted — all crypto blocked (fail-closed).
    FipsBlocked,
    /// Reseed required (too many bytes generated without reseeding)
    ReseedRequired,
}

/// Maximum bytes to generate before reseeding
const RESEED_INTERVAL: u64 = 1024 * 1024; // 1MB

/// Maximum bytes to generate per lock acquisition.
///
/// `GLOBAL_RNG` is a global spin-mutex; holding it across large buffers (up to
/// 1MB from `sys_getrandom`) causes system-wide cross-core contention.  Chunking
/// keeps worst-case lock hold times bounded to a single 4KB page.
const RNG_FILL_CHUNK_SIZE: usize = 4096;

/// Cache-line-aligned per-CPU CSPRNG slot to eliminate cross-core spinlock
/// contention and false sharing across `getrandom`, TCP ISN, and `execve` ASLR.
#[repr(align(64))]
struct PerCpuRngSlot {
    rng: Mutex<Option<ChaCha20Rng>>,
}

impl PerCpuRngSlot {
    const fn new() -> Self {
        Self {
            rng: Mutex::new(None),
        }
    }
}

/// Per-CPU ChaCha20 CSPRNG instances, lazily seeded from hardware entropy per CPU.
static PER_CPU_RNG: [PerCpuRngSlot; cpu_local::MAX_CPUS] =
    [const { PerCpuRngSlot::new() }; cpu_local::MAX_CPUS];

/// Lock-free readiness flag published after [`init_global`] seeds the BSP slot.
static RNG_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Execute `f` with hardware interrupts masked on bare metal so acquiring a
/// per-CPU RNG slot can never self-deadlock against an IRQ handler on the same CPU.
#[inline]
fn with_rng_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

#[inline]
fn current_rng_slot() -> &'static PerCpuRngSlot {
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    &PER_CPU_RNG[cpu]
}

/// Seed a fresh `ChaCha20Rng` from hardware entropy without holding any lock.
fn seed_new_chacha20() -> Result<ChaCha20Rng, RngError> {
    let mut seed = [0u8; 44];
    if let Err(err) = fill_entropy(&mut seed) {
        explicit_bzero(&mut seed);
        return Err(err);
    }

    let mut key = [0u8; 32];
    let mut nonce = [0u8; 12];
    key.copy_from_slice(&seed[0..32]);
    nonce.copy_from_slice(&seed[32..44]);

    let mut rng = ChaCha20Rng::new(&key, &nonce);

    // Clear seed/key/nonce BEFORE second entropy call so they don't remain on
    // stack if `fill_entropy` fails below.
    explicit_bzero(&mut seed);
    explicit_bzero(&mut key);
    explicit_bzero(&mut nonce);

    // Mix in additional entropy for defense in depth.
    let mut extra = [0u8; 16];
    if let Err(err) = fill_entropy(&mut extra) {
        explicit_bzero(&mut extra);
        return Err(err);
    }
    rng.mix_in(&extra);
    explicit_bzero(&mut extra);

    Ok(rng)
}

/// Initialize the global RNG
///
/// This function:
/// 1. Checks for hardware RNG support (RDRAND/RDSEED)
/// 2. Seeds the boot CPU's ChaCha20 CSPRNG from hardware entropy
/// 3. Marks the per-CPU CSPRNG pool ready (APs lazily seed their own slots)
///
/// # Returns
///
/// `Ok(())` on success, `Err(RngError)` if hardware RNG is unavailable
///
/// # Security Note
///
/// This function should be called early in boot, after CPU feature detection.
pub fn init_global() -> Result<(), RngError> {
    if !rdrand_supported() {
        return Err(RngError::RdRandUnsupported);
    }

    let rng = seed_new_chacha20()?;
    with_rng_irqs_disabled(|| {
        *current_rng_slot().rng.lock() = Some(rng);
    });
    RNG_INITIALIZED.store(true, Ordering::Release);
    Ok(())
}

/// Check if the global CSPRNG is initialized and ready for use (lock-free, IRQ-safe).
///
/// Allows callers to check RNG readiness before security-critical
/// operations that require strong entropy (e.g., ISN generation).
///
/// # Returns
///
/// `true` if CSPRNG is initialized and ready, `false` otherwise
#[inline]
pub fn is_ready() -> bool {
    RNG_INITIALIZED.load(Ordering::Acquire)
}

/// Fill buffer with random bytes from the per-CPU CSPRNG
///
/// # Arguments
///
/// * `out` - Buffer to fill with random bytes
///
/// # Returns
///
/// `Ok(())` on success, `Err(RngError)` if RNG not initialized
///
/// Generates output in `RNG_FILL_CHUNK_SIZE` (4KB) chunks, acquiring both the
/// FIPS non-approved operation guard and the IRQ-safe per-CPU RNG slot inside
/// each chunk iteration. This eliminates cross-core spinlock contention, bounds
/// IRQ-off critical sections, and allows `fips::set_fips_state()` to drain
/// in-flight callers in microseconds without stalling.
pub fn fill_random(out: &mut [u8]) -> Result<(), RngError> {
    if out.is_empty() {
        match crate::fips::begin_non_fips_operation() {
            Ok(_guard) => {
                if !RNG_INITIALIZED.load(Ordering::Acquire) {
                    return Err(RngError::NotInitialized);
                }
                return Ok(());
            }
            Err(FipsState::Enabled) => return Ok(()),
            Err(FipsState::Failed | FipsState::Disabled) => return Err(RngError::FipsBlocked),
        }
    }

    let mut offset = 0usize;
    while offset < out.len() {
        // ChaCha20 is not FIPS 140-2/140-3 approved. Check FIPS state per chunk
        // so enabling FIPS mode drains active callers promptly.
        //  - Enabled: fall back to direct hardware entropy (RDRAND/RDSEED)
        //  - Failed:  fail closed — no crypto operations in indeterminate state
        //  - Disabled: proceed normally with per-CPU ChaCha20 CSPRNG
        let _non_fips = match crate::fips::begin_non_fips_operation() {
            Ok(guard) => guard,
            Err(FipsState::Enabled) => return fill_entropy(&mut out[offset..]),
            Err(FipsState::Failed | FipsState::Disabled) => return Err(RngError::FipsBlocked),
        };

        if !RNG_INITIALIZED.load(Ordering::Acquire) {
            return Err(RngError::NotInitialized);
        }

        let end = (offset + RNG_FILL_CHUNK_SIZE).min(out.len());
        let chunk = &mut out[offset..end];

        // Fast path: try the current CPU's slot under IRQ masking.
        let needs_seed = with_rng_irqs_disabled(|| {
            let slot = current_rng_slot();
            let mut guard = slot.rng.lock();
            if let Some(rng) = guard.as_mut() {
                if rng.bytes_generated >= RESEED_INTERVAL {
                    let mut seed = [0u8; 32];
                    if fill_entropy(&mut seed).is_ok() {
                        rng.bytes_generated = 0;
                        rng.mix_in(&seed);
                    }
                    explicit_bzero(&mut seed);
                }
                rng.fill_bytes(chunk);
                false
            } else {
                true
            }
        });

        if needs_seed {
            // Lazily seed this AP's slot outside the spinlock.
            let fresh = seed_new_chacha20()?;
            with_rng_irqs_disabled(|| {
                let slot = current_rng_slot();
                let mut guard = slot.rng.lock();
                let rng = guard.get_or_insert(fresh);
                rng.fill_bytes(chunk);
            });
        }

        offset = end;
    }

    Ok(())
}

/// Try to fill buffer with random bytes from the per-CPU CSPRNG without blocking.
///
/// This is intended for contexts where spinning on the RNG mutex could deadlock
/// (e.g., panic paths with interrupts disabled). If the current CPU's CSPRNG is
/// available without blocking, it is used. Otherwise, falls back to direct
/// hardware entropy (RDSEED/RDRAND) without taking any locks.
pub fn try_fill_random(out: &mut [u8]) -> Result<(), RngError> {
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled) => return fill_entropy(out),
        Err(FipsState::Failed | FipsState::Disabled) => return Err(RngError::FipsBlocked),
    };

    if RNG_INITIALIZED.load(Ordering::Acquire) {
        let filled = with_rng_irqs_disabled(|| {
            let slot = current_rng_slot();
            if let Some(mut guard) = slot.rng.try_lock() {
                if let Some(rng) = guard.as_mut() {
                    if rng.bytes_generated >= RESEED_INTERVAL {
                        let mut seed = [0u8; 32];
                        if fill_entropy(&mut seed).is_ok() {
                            rng.bytes_generated = 0;
                            rng.mix_in(&seed);
                        }
                        explicit_bzero(&mut seed);
                    }
                    rng.fill_bytes(out);
                    return true;
                }
            }
            false
        });
        if filled {
            return Ok(());
        }
    }

    // Fall back to direct hardware entropy (no locks, panic-safe).
    fill_entropy(out)
}

/// Get a random 64-bit unsigned integer
///
/// Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
/// External callers should use fill_random() instead.
pub(crate) fn random_u64() -> Result<u64, RngError> {
    let mut buf = [0u8; 8];
    fill_random(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

/// Get a random 32-bit unsigned integer
///
/// Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
pub(crate) fn random_u32() -> Result<u32, RngError> {
    let mut buf = [0u8; 4];
    fill_random(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

/// Get a random value in range [0, max)
///
/// Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
pub(crate) fn random_range(max: u64) -> Result<u64, RngError> {
    if max == 0 {
        return Ok(0);
    }

    // Use rejection sampling to avoid modulo bias
    let threshold = u64::MAX - (u64::MAX % max);
    loop {
        let val = random_u64()?;
        if val < threshold {
            return Ok(val % max);
        }
    }
}

/// Public API for ChaCha20 XOR-keystream encryption.
///
/// Constructs a ChaCha20Rng internally and XORs the keystream over `buf`.
/// This provides keyed encryption without exposing the ChaCha20Rng type
/// through the public security API boundary.
///
/// # Arguments
///
/// * `key` - 256-bit encryption key (consumed and zeroed internally)
/// * `nonce` - 96-bit nonce
/// * `buf` - Buffer to XOR with keystream (encrypted in-place)
///
/// # Errors
///
/// Enforce the FIPS boundary INSIDE this public API rather than
/// relying on every caller to gate externally (INV-FIPS-01). ChaCha20 is NOT
/// a FIPS 140-2/140-3 approved algorithm, so it must be blocked whenever FIPS
/// mode is `Enabled` *or* `Failed` (fail-closed). Only `Disabled` proceeds.
/// On the blocked path the caller's `key` copy is zeroized and `buf` is left
/// untouched (it still holds the caller's plaintext, which the caller is
/// responsible for handling). Returns `Err(RngError::FipsBlocked)` so callers
/// cannot silently emit ChaCha-"encrypted" output under FIPS.
fn chacha20_xor_keystream_inner(
    key: &[u8; 32],
    nonce: [u8; 12],
    buf: &mut [u8],
) -> Result<(), RngError> {
    // RFC 8439 §2.4 ChaCha20 encryption (initial block counter = 1, 64B blocks).
    // Implemented directly over `ChaCha20Rng::chacha20_block` rather than
    // routing through the FKE CSPRNG so standard RFC 8439 decryptors can
    // decrypt outputs (e.g. kdump `enc=chacha20`) and no key copy escapes.
    let mut state = [0u32; 16];
    state[0] = ChaCha20Rng::CONSTANTS[0];
    state[1] = ChaCha20Rng::CONSTANTS[1];
    state[2] = ChaCha20Rng::CONSTANTS[2];
    state[3] = ChaCha20Rng::CONSTANTS[3];
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }

    // RFC 8439 starts the stream cipher block counter at 1 (counter 0 is
    // reserved for Poly1305 one-time key derivation in AEAD constructions).
    let mut counter: u32 = 1;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }

    let mut block_words = [0u32; 16];
    let mut keystream = [0u8; 64];
    let mut offset = 0usize;
    let mut result = Ok(());
    while offset < buf.len() {
        state[12] = counter;
        block_words = ChaCha20Rng::chacha20_block(&state);
        ChaCha20Rng::write_words_to_bytes(&block_words, &mut keystream);
        let chunk = (buf.len() - offset).min(keystream.len());
        for i in 0..chunk {
            buf[offset + i] ^= keystream[i];
        }
        offset += chunk;
        if offset < buf.len() {
            match counter.checked_add(1) {
                Some(next) => counter = next,
                None => {
                    result = Err(RngError::ReseedRequired);
                    break;
                }
            }
        }
    }

    // Volatile-zero all expanded key state and keystream buffers.
    for w in state.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    for w in block_words.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    explicit_bzero(&mut keystream);

    result
}

pub fn chacha20_xor_keystream(
    mut key: [u8; 32],
    nonce: [u8; 12],
    buf: &mut [u8],
) -> Result<(), RngError> {
    // Fail-closed FIPS gate. Unlike fill_random() (which can fall
    // back to the FIPS-validated hardware entropy path when Enabled), ChaCha20
    // has no approved path at all — block it under both Enabled and Failed.
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled | FipsState::Failed | FipsState::Disabled) => {
            explicit_bzero(&mut key);
            return Err(RngError::FipsBlocked);
        }
    };

    let result = chacha20_xor_keystream_inner(&key, nonce, buf);
    explicit_bzero(&mut key);
    result
}

/// Constant-time RFC 8439 §2.5 Poly1305 authenticator using pure integer
/// 5x26-bit limb arithmetic (zero FPU/SSE, zero heap).
struct Poly1305 {
    r: [u64; 5],
    s: [u64; 4],
    h: [u64; 5],
    pad: [u32; 4],
    buf: [u8; 16],
    buf_len: usize,
}

impl Poly1305 {
    fn new(key: &[u8; 32]) -> Self {
        let t0 = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
        let t1 = u32::from_le_bytes([key[4], key[5], key[6], key[7]]);
        let t2 = u32::from_le_bytes([key[8], key[9], key[10], key[11]]);
        let t3 = u32::from_le_bytes([key[12], key[13], key[14], key[15]]);

        // Clamp r per RFC 8439 §2.5 while splitting into 26-bit limbs.
        let r0 = (t0 & 0x03ff_ffff) as u64;
        let r1 = (((t0 >> 26) | (t1 << 6)) & 0x03ff_ff03) as u64;
        let r2 = (((t1 >> 20) | (t2 << 12)) & 0x03ff_c0ff) as u64;
        let r3 = (((t2 >> 14) | (t3 << 18)) & 0x03f0_3fff) as u64;
        let r4 = ((t3 >> 8) & 0x000f_ffff) as u64;

        let pad = [
            u32::from_le_bytes([key[16], key[17], key[18], key[19]]),
            u32::from_le_bytes([key[20], key[21], key[22], key[23]]),
            u32::from_le_bytes([key[24], key[25], key[26], key[27]]),
            u32::from_le_bytes([key[28], key[29], key[30], key[31]]),
        ];

        Self {
            r: [r0, r1, r2, r3, r4],
            s: [r1 * 5, r2 * 5, r3 * 5, r4 * 5],
            h: [0; 5],
            pad,
            buf: [0; 16],
            buf_len: 0,
        }
    }

    fn block(&mut self, block: &[u8; 16], is_final: bool) {
        let hibit = if is_final { 0u64 } else { 1u64 << 24 };
        let t0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        let t1 = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let t2 = u32::from_le_bytes([block[8], block[9], block[10], block[11]]);
        let t3 = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);

        let h0 = self.h[0] + ((t0 & 0x03ff_ffff) as u64);
        let h1 = self.h[1] + ((((t0 >> 26) | (t1 << 6)) & 0x03ff_ffff) as u64);
        let h2 = self.h[2] + ((((t1 >> 20) | (t2 << 12)) & 0x03ff_ffff) as u64);
        let h3 = self.h[3] + ((((t2 >> 14) | (t3 << 18)) & 0x03ff_ffff) as u64);
        let h4 = self.h[4] + ((t3 >> 8) as u64) + hibit;

        let [r0, r1, r2, r3, r4] = self.r;
        let [s1, s2, s3, s4] = self.s;

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = d0 >> 26;
        let mut out0 = d0 & 0x03ff_ffff;
        d1 += c;
        c = d1 >> 26;
        let mut out1 = d1 & 0x03ff_ffff;
        d2 += c;
        c = d2 >> 26;
        let out2 = d2 & 0x03ff_ffff;
        d3 += c;
        c = d3 >> 26;
        let out3 = d3 & 0x03ff_ffff;
        d4 += c;
        c = d4 >> 26;
        let out4 = d4 & 0x03ff_ffff;

        out0 += c * 5;
        c = out0 >> 26;
        out0 &= 0x03ff_ffff;
        out1 += c;

        self.h = [out0, out1, out2, out3, out4];
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = (16 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 16 {
                let blk = self.buf;
                self.block(&blk, false);
                self.buf_len = 0;
            }
        }
        while data.len() >= 16 {
            let mut blk = [0u8; 16];
            blk.copy_from_slice(&data[..16]);
            self.block(&blk, false);
            data = &data[16..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn pad16(&mut self) {
        if self.buf_len > 0 {
            let rem = 16 - self.buf_len;
            const ZEROS: [u8; 16] = [0u8; 16];
            self.update(&ZEROS[..rem]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        if self.buf_len > 0 {
            let mut blk = [0u8; 16];
            blk[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            blk[self.buf_len] = 1;
            self.block(&blk, true);
        }

        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;
        let mut c = h1 >> 26;
        h1 &= 0x03ff_ffff;
        h2 += c;
        c = h2 >> 26;
        h2 &= 0x03ff_ffff;
        h3 += c;
        c = h3 >> 26;
        h3 &= 0x03ff_ffff;
        h4 += c;
        c = h4 >> 26;
        h4 &= 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;

        // Compute g = h + 5 - 2^130; select g iff h >= 2^130 - 5.
        let mut g0 = h0.wrapping_add(5);
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = h1.wrapping_add(c);
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = h2.wrapping_add(c);
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = h3.wrapping_add(c);
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

        let mask = (g4 >> 63).wrapping_sub(1); // all-1s if g4 >= 0, else 0
        h0 = (h0 & !mask) | (g0 & mask);
        h1 = (h1 & !mask) | (g1 & mask);
        h2 = (h2 & !mask) | (g2 & mask);
        h3 = (h3 & !mask) | (g3 & mask);
        h4 = (h4 & !mask) | (g4 & mask);

        // Reassemble 128-bit integer mod 2^128 and add pad.
        let mut f0 = ((h0) | (h1 << 26)) as u32 as u64;
        let mut f1 = ((h1 >> 6) | (h2 << 20)) as u32 as u64;
        let mut f2 = ((h2 >> 12) | (h3 << 14)) as u32 as u64;
        let mut f3 = ((h3 >> 18) | (h4 << 8)) as u32 as u64;

        f0 += self.pad[0] as u64;
        f1 += self.pad[1] as u64 + (f0 >> 32);
        f2 += self.pad[2] as u64 + (f1 >> 32);
        f3 += self.pad[3] as u64 + (f2 >> 32);

        let mut tag = [0u8; 16];
        tag[0..4].copy_from_slice(&(f0 as u32).to_le_bytes());
        tag[4..8].copy_from_slice(&(f1 as u32).to_le_bytes());
        tag[8..12].copy_from_slice(&(f2 as u32).to_le_bytes());
        tag[12..16].copy_from_slice(&(f3 as u32).to_le_bytes());
        tag
    }
}

impl Drop for Poly1305 {
    fn drop(&mut self) {
        for w in self.r.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for w in self.s.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for w in self.h.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for w in self.pad.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        explicit_bzero(&mut self.buf);
    }
}

fn poly1305_aead_tag(otk: &[u8; 32], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let mut mac = Poly1305::new(otk);
    mac.update(aad);
    mac.pad16();
    mac.update(ciphertext);
    mac.pad16();
    mac.update(&(aad.len() as u64).to_le_bytes());
    mac.update(&(ciphertext.len() as u64).to_le_bytes());
    mac.finalize()
}

fn derive_poly1305_otk(key: &[u8; 32], nonce: &[u8; 12]) -> [u8; 32] {
    let mut state = [0u32; 16];
    state[0] = ChaCha20Rng::CONSTANTS[0];
    state[1] = ChaCha20Rng::CONSTANTS[1];
    state[2] = ChaCha20Rng::CONSTANTS[2];
    state[3] = ChaCha20Rng::CONSTANTS[3];
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    state[12] = 0; // RFC 8439 §2.6: block counter 0 generates the Poly1305 OTK.
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }
    let mut block_words = ChaCha20Rng::chacha20_block(&state);
    let mut block_bytes = [0u8; 64];
    ChaCha20Rng::write_words_to_bytes(&block_words, &mut block_bytes);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block_bytes[..32]);
    for w in state.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    for w in block_words.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    explicit_bzero(&mut block_bytes);
    otk
}

/// RFC 8439 §2.8 ChaCha20-Poly1305 authenticated encryption in-place.
///
/// Enforces the FIPS boundary identically to [`chacha20_xor_keystream`] (fails
/// closed when FIPS is `Enabled` or `Failed`), encrypts `buf` starting at
/// ChaCha20 block counter 1, computes the 16-byte Poly1305 tag over `aad` and
/// ciphertext using block counter 0's one-time key, and scrubs all key material.
pub fn chacha20_poly1305_seal(
    mut key: [u8; 32],
    nonce: [u8; 12],
    aad: &[u8],
    buf: &mut [u8],
) -> Result<[u8; 16], RngError> {
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled | FipsState::Failed | FipsState::Disabled) => {
            explicit_bzero(&mut key);
            return Err(RngError::FipsBlocked);
        }
    };

    let mut otk = derive_poly1305_otk(&key, &nonce);
    let res = chacha20_xor_keystream_inner(&key, nonce, buf);
    explicit_bzero(&mut key);
    if let Err(err) = res {
        explicit_bzero(&mut otk);
        return Err(err);
    }

    let tag = poly1305_aead_tag(&otk, aad, buf);
    explicit_bzero(&mut otk);
    Ok(tag)
}

/// RFC 8439 §2.8 ChaCha20-Poly1305 authenticated decryption in-place.
///
/// Verifies `expected_tag` in constant time before decrypting `buf`. Returns
/// `Ok(false)` without modifying `buf` if authentication fails.
pub fn chacha20_poly1305_open(
    mut key: [u8; 32],
    nonce: [u8; 12],
    aad: &[u8],
    buf: &mut [u8],
    expected_tag: &[u8; 16],
) -> Result<bool, RngError> {
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled | FipsState::Failed | FipsState::Disabled) => {
            explicit_bzero(&mut key);
            return Err(RngError::FipsBlocked);
        }
    };

    let mut otk = derive_poly1305_otk(&key, &nonce);
    let computed = poly1305_aead_tag(&otk, aad, buf);
    explicit_bzero(&mut otk);

    let mut diff = 0u8;
    for i in 0..16 {
        diff |= computed[i] ^ expected_tag[i];
    }
    if diff != 0 {
        explicit_bzero(&mut key);
        return Ok(false);
    }

    let res = chacha20_xor_keystream_inner(&key, nonce, buf);
    explicit_bzero(&mut key);
    res?;
    Ok(true)
}

// ============================================================================
// Hardware Entropy Sources
// ============================================================================

/// Fill buffer with entropy from hardware RNG
fn fill_entropy(buf: &mut [u8]) -> Result<(), RngError> {
    let mut offset = 0;

    while offset < buf.len() {
        let remaining = buf.len() - offset;
        let chunk_size = remaining.min(8);

        // Try RDSEED first (true random), fall back to RDRAND
        // SECURITY FIX Z-6: Never fall back to zero on entropy failure
        // Both RDSEED and RDRAND must succeed, or propagate error
        let value = if rdseed_supported() {
            rdseed64().or_else(|_| rdrand64())?
        } else {
            rdrand64()?
        };

        let bytes = value.to_le_bytes();
        buf[offset..offset + chunk_size].copy_from_slice(&bytes[..chunk_size]);
        offset += chunk_size;
    }

    Ok(())
}

// ============================================================================
// Early Boot Entropy (Pre-CSPRNG)
// ============================================================================

/// Early RDRAND access for pre-CSPRNG initialization.
///
/// This function provides raw hardware entropy without relying on the global
/// ChaCha20 CSPRNG, enabling early boot code (e.g., heap randomization) to
/// obtain randomness before `init_global()` is called.
///
/// # Use Cases
///
/// - Heap base randomization (Partial KASLR)
/// - Per-CPU stack randomization
/// - Early boot entropy seeding
///
/// # Security Note
///
/// This function directly uses RDRAND without additional mixing or whitening.
/// For cryptographic purposes after boot, prefer `fill_random()` which uses
/// the properly seeded ChaCha20 CSPRNG.
///
/// # Returns
///
/// `Ok(u64)` on success, `Err(RngError)` if RDRAND is unsupported or fails
// Restrict to crate-internal use. External callers should use
// fill_random() which goes through the FIPS-gated path.
pub(crate) fn rdrand64_early() -> Result<u64, RngError> {
    rdrand64()
}

/// Check if hardware RNG (RDRAND) is available for early boot use.
///
/// This is safe to call before CSPRNG initialization.
#[inline]
pub fn rdrand_available() -> bool {
    rdrand_supported()
}

/// Execute RDRAND instruction to get 64-bit random value
fn rdrand64() -> Result<u64, RngError> {
    if !rdrand_supported() {
        return Err(RngError::RdRandUnsupported);
    }

    // RDRAND may fail if entropy is depleted, retry up to 32 times
    for _ in 0..32 {
        let mut value: u64 = 0;
        let ok: u8;

        unsafe {
            core::arch::asm!(
                "rdrand {0}",
                "setc {1}",
                out(reg) value,
                out(reg_byte) ok,
                options(nomem, nostack)
            );
        }

        if ok == 1 {
            return Ok(value);
        }

        spin_loop();
    }

    Err(RngError::InsufficientEntropy)
}

/// Execute RDSEED instruction to get 64-bit true random value
fn rdseed64() -> Result<u64, RngError> {
    if !rdseed_supported() {
        return Err(RngError::RdSeedUnsupported);
    }

    // RDSEED may fail more often than RDRAND, retry up to 64 times
    for _ in 0..64 {
        let mut value: u64 = 0;
        let ok: u8;

        unsafe {
            core::arch::asm!(
                "rdseed {0}",
                "setc {1}",
                out(reg) value,
                out(reg_byte) ok,
                options(nomem, nostack)
            );
        }

        if ok == 1 {
            return Ok(value);
        }

        spin_loop();
    }

    Err(RngError::InsufficientEntropy)
}

/// Cached CPUID hardware RNG capability bits (`RDRAND`, `RDSEED`).
///
/// Eliminates repeated serializing `CPUID` VMEXITs inside `fill_entropy()`
/// (previously 2 CPUID instructions per 8 bytes = 1,024 VMEXITs per 4 KiB page).
const HW_RNG_CAP_PROBED: u8 = 1 << 0;
const HW_RNG_CAP_RDRAND: u8 = 1 << 1;
const HW_RNG_CAP_RDSEED: u8 = 1 << 2;

static HW_RNG_CAPS: AtomicU8 = AtomicU8::new(0);

#[inline]
fn probe_hw_rng_caps() -> u8 {
    let cached = HW_RNG_CAPS.load(Ordering::Acquire);
    if (cached & HW_RNG_CAP_PROBED) != 0 {
        return cached;
    }

    let mut caps = HW_RNG_CAP_PROBED;
    // SAFETY: CPUID is always supported on x86-64; `__cpuid` / `__cpuid_count`
    // avoid manual `push rbx`/`pop rbx` and are red-zone safe on all targets.
    let max_leaf = unsafe { core::arch::x86_64::__cpuid(0).eax };
    if max_leaf >= 1 {
        let leaf1 = unsafe { core::arch::x86_64::__cpuid(1) };
        if (leaf1.ecx & (1 << 30)) != 0 {
            caps |= HW_RNG_CAP_RDRAND;
        }
    }
    if max_leaf >= 7 {
        let leaf7 = unsafe { core::arch::x86_64::__cpuid_count(7, 0) };
        if (leaf7.ebx & (1 << 18)) != 0 {
            caps |= HW_RNG_CAP_RDSEED;
        }
    }
    HW_RNG_CAPS.store(caps, Ordering::Release);
    caps
}

/// Check if RDRAND is supported via cached CPUID leaf 1.
#[inline]
fn rdrand_supported() -> bool {
    (probe_hw_rng_caps() & HW_RNG_CAP_RDRAND) != 0
}

/// Check if RDSEED is supported via cached CPUID leaf 7 (guarded by max leaf >= 7).
#[inline]
fn rdseed_supported() -> bool {
    (probe_hw_rng_caps() & HW_RNG_CAP_RDSEED) != 0
}

// ============================================================================
// ChaCha20 CSPRNG
// ============================================================================

/// ChaCha20-based Cryptographically Secure PRNG
///
/// Restricted to crate-internal visibility to enforce the FIPS
/// boundary. External callers must use `fill_random()` for random bytes or
/// `chacha20_xor_keystream()` for keyed encryption.
pub(crate) struct ChaCha20Rng {
    /// ChaCha20 state (16 x 32-bit words)
    state: [u32; 16],
    /// Batched FKE output buffer (32B from block 0 + 4 * 64B from ephemeral blocks 1..=4).
    /// Every consumed slice is immediately zero-wiped for strict backtracking resistance.
    buffer: [u8; Self::OUTPUT_BYTES_PER_REFILL],
    /// Bytes available in buffer
    available: usize,
    /// Total bytes generated since last reseed
    bytes_generated: u64,
}

impl ChaCha20Rng {
    /// ChaCha20 constants: "expand 32-byte k"
    const CONSTANTS: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];

    /// + Perf Phase 7: Batched Fast-Key-Erasure (FKE) output size per refill.
    ///
    /// Block 0 immediately rekeys `self.state[4..12]` (words 0..8) and emits 32B
    /// (words 8..16); blocks 1..=4 under the wiped ephemeral key emit 256B more.
    /// Consumed bytes in `self.buffer` are wiped immediately on every `fill_bytes`,
    /// preserving strict forward secrecy and backtracking resistance while cutting
    /// amortized scalar ChaCha20 cost for 32-byte `getrandom` calls by ~4.5x.
    const OUTPUT_BYTES_PER_REFILL: usize = 32 + 4 * 64;

    /// Create a new ChaCha20 RNG borrowing `key` and `nonce` so no extra
    /// unzeroized key copy is created on the callee's stack frame.
    pub fn new(key: &[u8; 32], nonce: &[u8; 12]) -> Self {
        let mut rng = ChaCha20Rng {
            state: [0u32; 16],
            buffer: [0u8; Self::OUTPUT_BYTES_PER_REFILL],
            available: 0,
            bytes_generated: 0,
        };

        // Constants
        rng.state[0] = Self::CONSTANTS[0];
        rng.state[1] = Self::CONSTANTS[1];
        rng.state[2] = Self::CONSTANTS[2];
        rng.state[3] = Self::CONSTANTS[3];

        // Key (8 words)
        for i in 0..8 {
            rng.state[4 + i] =
                u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }

        // Counter (starts at 0)
        rng.state[12] = 0;

        // Nonce (3 words)
        for i in 0..3 {
            rng.state[13 + i] = u32::from_le_bytes([
                nonce[i * 4],
                nonce[i * 4 + 1],
                nonce[i * 4 + 2],
                nonce[i * 4 + 3],
            ]);
        }

        // Pre-fill buffer (immediately rekeys `rng.state[4..12]` via FKE).
        rng.refill();
        rng
    }

    /// Mix in additional entropy
    ///
    /// After XOR-mixing entropy into key words, reset the block
    /// counter and force a full rekey via `refill()`.  The counter reset ensures
    /// the new key produces a completely fresh output stream.
    pub fn mix_in(&mut self, extra: &[u8]) {
        // XOR extra bytes into key portion of state
        for (i, byte) in extra.iter().take(32).enumerate() {
            let word_idx = 4 + (i / 4);
            let byte_idx = i % 4;
            let mask = (*byte as u32) << (byte_idx * 8);
            self.state[word_idx] ^= mask;
        }

        // Force regeneration with rekeying
        self.available = 0;
        self.state[12] = 0; // Reset counter for fresh stream
        self.refill();
    }

    /// Fill buffer with random bytes
    ///
    /// + Perf Phase 6: Per-request Fast-Key-Erasure (FKE) construction
    /// matching Linux `crng_fast_key_erasure`. For requests exceeding the
    /// 32-byte buffered remainder, block 0 immediately rekeys `self.state[4..12]`
    /// (preserving strict backtracking resistance) and outputs 32 bytes directly,
    /// while blocks 1..=255 (up to 16 KiB per key) emit 64 full bytes per
    /// ChaCha20 block straight into `out` before a single volatile wipe + fence.
    pub fn fill_bytes(&mut self, out: &mut [u8]) {
        let mut remaining = out.len();
        let mut offset = 0;

        if remaining > 0 && self.available > 0 {
            let to_copy = remaining.min(self.available);
            let buf_start = Self::OUTPUT_BYTES_PER_REFILL - self.available;
            out[offset..offset + to_copy]
                .copy_from_slice(&self.buffer[buf_start..buf_start + to_copy]);
            // Immediate erasure of returned bytes for strict backtracking resistance.
            Self::wipe_bytes(&mut self.buffer[buf_start..buf_start + to_copy]);
            self.available -= to_copy;
            remaining -= to_copy;
            offset += to_copy;
            self.bytes_generated += to_copy as u64;
        }

        if remaining == 0 {
            return;
        }

        if remaining <= Self::OUTPUT_BYTES_PER_REFILL {
            self.refill();
            out[offset..offset + remaining].copy_from_slice(&self.buffer[..remaining]);
            Self::wipe_bytes(&mut self.buffer[..remaining]);
            self.available -= remaining;
            self.bytes_generated += remaining as u64;
            return;
        }

        // Large request fast path (> 32 bytes): per-chunk FKE (up to 255
        // full 64-byte blocks = 16,352 bytes per rekey).
        let mut block_state = [0u32; 16];
        let mut out_block = [0u32; 16];

        while remaining > 0 {
            block_state = self.state;
            block_state[12] = 0;

            // Block 0: words 0..8 immediately overwrite the live RNG key;
            // words 8..16 emit 32 output bytes directly into `out`.
            out_block = Self::chacha20_block(&block_state);
            self.state[4..12].copy_from_slice(&out_block[..8]);
            self.state[12] = 0;

            let take0 = remaining.min(32);
            Self::write_words_to_bytes(&out_block[8..16], &mut out[offset..offset + take0]);
            offset += take0;
            remaining -= take0;
            self.bytes_generated += take0 as u64;

            // Subsequent blocks under the ephemeral key (never persisted in `self.state`):
            // emit 64 bytes per ChaCha20 block directly into `out`.
            let mut counter: u32 = 1;
            while remaining > 0 && counter <= 255 {
                block_state[12] = counter;
                out_block = Self::chacha20_block(&block_state);
                let take = remaining.min(64);
                Self::write_words_to_bytes(&out_block, &mut out[offset..offset + take]);
                offset += take;
                remaining -= take;
                self.bytes_generated += take as u64;
                counter += 1;
            }
        }

        // No ephemeral-key bytes remain buffered in `self.buffer`.
        self.available = 0;

        // Defense-in-depth: wipe ephemeral key and block output once per request.
        for w in block_state.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for w in out_block.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// Write little-endian `u32` words into `dst` (up to `words.len() * 4` bytes).
    #[inline(always)]
    fn write_words_to_bytes(words: &[u32], dst: &mut [u8]) {
        let full_words = dst.len() / 4;
        for (i, &w) in words[..full_words].iter().enumerate() {
            let off = i * 4;
            dst[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let rem = dst.len() & 3;
        if rem != 0 {
            let tail = words[full_words].to_le_bytes();
            let off = full_words * 4;
            dst[off..off + rem].copy_from_slice(&tail[..rem]);
        }
    }

    /// Register-local 20-round ChaCha20 block function (zero array bounds checks).
    #[inline(always)]
    fn chacha20_block(state: &[u32; 16]) -> [u32; 16] {
        let mut x0 = state[0];
        let mut x1 = state[1];
        let mut x2 = state[2];
        let mut x3 = state[3];
        let mut x4 = state[4];
        let mut x5 = state[5];
        let mut x6 = state[6];
        let mut x7 = state[7];
        let mut x8 = state[8];
        let mut x9 = state[9];
        let mut x10 = state[10];
        let mut x11 = state[11];
        let mut x12 = state[12];
        let mut x13 = state[13];
        let mut x14 = state[14];
        let mut x15 = state[15];

        macro_rules! qr {
            ($a:ident, $b:ident, $c:ident, $d:ident) => {
                $a = $a.wrapping_add($b);
                $d = ($d ^ $a).rotate_left(16);
                $c = $c.wrapping_add($d);
                $b = ($b ^ $c).rotate_left(12);
                $a = $a.wrapping_add($b);
                $d = ($d ^ $a).rotate_left(8);
                $c = $c.wrapping_add($d);
                $b = ($b ^ $c).rotate_left(7);
            };
        }

        for _ in 0..10 {
            qr!(x0, x4, x8, x12);
            qr!(x1, x5, x9, x13);
            qr!(x2, x6, x10, x14);
            qr!(x3, x7, x11, x15);
            qr!(x0, x5, x10, x15);
            qr!(x1, x6, x11, x12);
            qr!(x2, x7, x8, x13);
            qr!(x3, x4, x9, x14);
        }

        [
            x0.wrapping_add(state[0]),
            x1.wrapping_add(state[1]),
            x2.wrapping_add(state[2]),
            x3.wrapping_add(state[3]),
            x4.wrapping_add(state[4]),
            x5.wrapping_add(state[5]),
            x6.wrapping_add(state[6]),
            x7.wrapping_add(state[7]),
            x8.wrapping_add(state[8]),
            x9.wrapping_add(state[9]),
            x10.wrapping_add(state[10]),
            x11.wrapping_add(state[11]),
            x12.wrapping_add(state[12]),
            x13.wrapping_add(state[13]),
            x14.wrapping_add(state[14]),
            x15.wrapping_add(state[15]),
        ]
    }

    /// Fast volatile byte wipe (aligned 8-byte volatile stores) for backtracking resistance.
    #[inline(always)]
    fn wipe_bytes(buf: &mut [u8]) {
        let mut ptr = buf.as_mut_ptr();
        let mut rem = buf.len();
        while rem > 0 && (ptr as usize & 7) != 0 {
            unsafe { core::ptr::write_volatile(ptr, 0) };
            ptr = unsafe { ptr.add(1) };
            rem -= 1;
        }
        while rem >= 8 {
            unsafe { core::ptr::write_volatile(ptr.cast::<u64>(), 0) };
            ptr = unsafe { ptr.add(8) };
            rem -= 8;
        }
        while rem > 0 {
            unsafe { core::ptr::write_volatile(ptr, 0) };
            ptr = unsafe { ptr.add(1) };
            rem -= 1;
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// Refill the output buffer with a batched Fast-Key-Erasure (FKE) pass.
    ///
    /// Block 0 immediately rekeys `self.state[4..12]` and emits 32 bytes;
    /// blocks 1..=4 emit 256 bytes under the ephemeral key before wiping both
    /// the ephemeral state and working block.
    fn refill(&mut self) {
        let mut ephemeral = self.state;
        ephemeral[12] = 0;
        let mut working = Self::chacha20_block(&ephemeral);

        // FKE rekeying: use words 0-7 (32 bytes) as the new live key
        self.state[4..12].copy_from_slice(&working[..8]);
        self.state[12] = 0;

        // Block 0 output: words 8-15 (32 bytes)
        Self::write_words_to_bytes(&working[8..16], &mut self.buffer[..32]);

        // Ephemeral blocks 1..=4: 4 * 64 = 256 bytes
        for blk in 0..4usize {
            ephemeral[12] = (blk + 1) as u32;
            working = Self::chacha20_block(&ephemeral);
            let dst_off = 32 + blk * 64;
            Self::write_words_to_bytes(&working, &mut self.buffer[dst_off..dst_off + 64]);
        }

        self.available = Self::OUTPUT_BYTES_PER_REFILL;

        // Defense-in-depth: wipe the ephemeral key state and working block.
        for w in ephemeral.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for w in working.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// ChaCha20 quarter round
    #[inline]
    fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        state[a] = state[a].wrapping_add(state[b]);
        state[d] ^= state[a];
        state[d] = state[d].rotate_left(16);

        state[c] = state[c].wrapping_add(state[d]);
        state[b] ^= state[c];
        state[b] = state[b].rotate_left(12);

        state[a] = state[a].wrapping_add(state[b]);
        state[d] ^= state[a];
        state[d] = state[d].rotate_left(8);

        state[c] = state[c].wrapping_add(state[d]);
        state[b] ^= state[c];
        state[b] = state[b].rotate_left(7);
    }
}

// Volatile-zero all key material when ChaCha20Rng is dropped.
// Without this, chacha20_xor_keystream() leaves the expanded key schedule
// (state[4..12]) and partial output buffer on the kernel stack after return.
impl Drop for ChaCha20Rng {
    fn drop(&mut self) {
        for w in self.state.iter_mut() {
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        for b in self.buffer.iter_mut() {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        unsafe { core::ptr::write_volatile(&mut self.available, 0) };
        unsafe { core::ptr::write_volatile(&mut self.bytes_generated, 0) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Securely zero memory (prevent compiler optimization)
#[inline(never)]
fn explicit_bzero(buf: &mut [u8]) {
    for byte in buf.iter_mut() {
        unsafe {
            core::ptr::write_volatile(byte, 0);
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chacha20_quarter_round() {
        // Test vector from RFC 7539
        let mut state = [
            0x879531e0, 0xc5ecf37d, 0x516461b1, 0xc9a62f8a, 0x44c20ef3, 0x3390af7f, 0xd9fc690b,
            0x2a5f714c, 0x53372767, 0xb00a5631, 0x974c541a, 0x359e9963, 0x5c971061, 0x3d631689,
            0x2098d9d6, 0x91dbd320,
        ];

        ChaCha20Rng::quarter_round(&mut state, 2, 7, 8, 13);

        assert_eq!(state[2], 0xbdb886dc);
        assert_eq!(state[7], 0xcfacafd2);
        assert_eq!(state[8], 0xe46bea80);
        assert_eq!(state[13], 0xccc07c79);
    }

    #[test]
    fn test_chacha20_xor_keystream_rfc8439_vector() {
        // RFC 8439 Section 2.4.2 Test Vector (counter = 1).
        let key: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let nonce: [u8; 12] = [
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x00,
        ];
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ciphertext: [u8; 114] = [
            0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80, 0x41, 0xba, 0x07, 0x28, 0xdd, 0x0d,
            0x69, 0x81, 0xe9, 0x7e, 0x7a, 0xec, 0x1d, 0x43, 0x60, 0xc2, 0x0a, 0x27, 0xaf, 0xcc,
            0xfd, 0x9f, 0xae, 0x0b, 0xf9, 0x1b, 0x65, 0xc5, 0x52, 0x47, 0x33, 0xab, 0x8f, 0x59,
            0x3d, 0xab, 0xcd, 0x62, 0xb3, 0x57, 0x16, 0x39, 0xd6, 0x24, 0xe6, 0x51, 0x52, 0xab,
            0x8f, 0x53, 0x0c, 0x35, 0x9f, 0x08, 0x61, 0xd8, 0x07, 0xca, 0x0d, 0xbf, 0x50, 0x0d,
            0x6a, 0x61, 0x56, 0xa3, 0x8e, 0x08, 0x8a, 0x22, 0xb6, 0x5e, 0x52, 0xbc, 0x51, 0x4d,
            0x16, 0xcc, 0xf8, 0x06, 0x81, 0x8c, 0xe9, 0x1a, 0xb7, 0x79, 0x37, 0x36, 0x5a, 0xf9,
            0x0b, 0xbf, 0x74, 0xa3, 0x5b, 0xe6, 0xb4, 0x0b, 0x8e, 0xed, 0xf2, 0x78, 0x5e, 0x42,
            0x87, 0x4d,
        ];

        let mut buf = *plaintext;
        chacha20_xor_keystream(key, nonce, &mut buf).expect("ChaCha20 encryption must succeed");
        assert_eq!(buf, expected_ciphertext);

        // Encrypting ciphertext again with the same key/nonce recovers plaintext.
        chacha20_xor_keystream(key, nonce, &mut buf).expect("ChaCha20 decryption must succeed");
        assert_eq!(&buf, plaintext);
    }

    #[test]
    fn rfc8439_chacha20_poly1305_seal_and_open_vector() {
        // RFC 8439 Section 2.8.2 AEAD Test Vector.
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct: [u8; 114] = [
            0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef,
            0x7e, 0xc2, 0xa4, 0xad, 0xed, 0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7,
            0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9, 0x67, 0x12, 0x82, 0xfa,
            0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29,
            0x05, 0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77,
            0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3, 0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4,
            0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7, 0xbc, 0x3f, 0xf4,
            0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b,
            0x61, 0x16,
        ];
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let mut buf = *plaintext;
        let tag = chacha20_poly1305_seal(key, nonce, &aad, &mut buf).expect("AEAD seal must pass");
        assert_eq!(buf, expected_ct);
        assert_eq!(tag, expected_tag);

        // Tampered ciphertext must fail authentication without modifying buffer.
        let mut tampered = buf;
        tampered[17] ^= 0x01;
        let snapshot = tampered;
        assert_eq!(
            chacha20_poly1305_open(key, nonce, &aad, &mut tampered, &tag),
            Ok(false)
        );
        assert_eq!(tampered, snapshot);

        // Tampered AAD must fail authentication.
        let mut bad_aad = aad;
        bad_aad[0] ^= 0x80;
        assert_eq!(
            chacha20_poly1305_open(key, nonce, &bad_aad, &mut buf, &tag),
            Ok(false)
        );

        // Valid open recovers exact plaintext.
        assert_eq!(
            chacha20_poly1305_open(key, nonce, &aad, &mut buf, &tag),
            Ok(true)
        );
        assert_eq!(&buf, plaintext);
    }
}
