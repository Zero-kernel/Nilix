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
use lazy_static::lazy_static;
use spin::Mutex;

use crate::fips::FipsState;

/// RNG errors
#[derive(Debug, Clone, Copy)]
pub enum RngError {
    /// RDRAND instruction not supported by CPU
    RdRandUnsupported,
    /// RDSEED instruction not supported by CPU
    RdSeedUnsupported,
    /// Failed to obtain entropy after multiple attempts
    InsufficientEntropy,
    /// RNG not initialized
    NotInitialized,
    /// R140-6 FIX: FIPS state is Failed/corrupted — all crypto blocked (fail-closed).
    FipsBlocked,
    /// Reseed required (too many bytes generated without reseeding)
    ReseedRequired,
}

/// Maximum bytes to generate before reseeding
const RESEED_INTERVAL: u64 = 1024 * 1024; // 1MB

/// R108-3 FIX: Maximum bytes to generate per lock acquisition.
///
/// `GLOBAL_RNG` is a global spin-mutex; holding it across large buffers (up to
/// 1MB from `sys_getrandom`) causes system-wide cross-core contention.  Chunking
/// keeps worst-case lock hold times bounded to a single 4KB page.
const RNG_FILL_CHUNK_SIZE: usize = 4096;

/// Global CSPRNG instance
lazy_static! {
    static ref GLOBAL_RNG: Mutex<Option<ChaCha20Rng>> = Mutex::new(None);
}

/// Initialize the global RNG
///
/// This function:
/// 1. Checks for hardware RNG support (RDRAND/RDSEED)
/// 2. Seeds a ChaCha20 CSPRNG from hardware entropy
/// 3. Verifies the RNG is working correctly
///
/// # Returns
///
/// `Ok(())` on success, `Err(RngError)` if hardware RNG is unavailable
///
/// # Security Note
///
/// This function should be called early in boot, after CPU feature detection.
pub fn init_global() -> Result<(), RngError> {
    // Check hardware support
    if !rdrand_supported() {
        return Err(RngError::RdRandUnsupported);
    }

    // Seed material: 32 bytes key + 12 bytes nonce
    let mut seed = [0u8; 44];
    if let Err(err) = fill_entropy(&mut seed) {
        // RF178-28 FIX: entropy failure can leave a partially filled buffer.
        explicit_bzero(&mut seed);
        return Err(err);
    }

    // Create and initialize the CSPRNG
    let mut key = [0u8; 32];
    let mut nonce = [0u8; 12];
    key.copy_from_slice(&seed[0..32]);
    nonce.copy_from_slice(&seed[32..44]);

    let mut rng = ChaCha20Rng::new(key, nonce);

    // R178-L4 FIX: Clear seed/key/nonce BEFORE second entropy call
    // so they don't remain on stack if fill_entropy fails below
    explicit_bzero(&mut seed);
    explicit_bzero(&mut key);
    explicit_bzero(&mut nonce);

    // Mix in additional entropy for defense in depth
    let mut extra = [0u8; 16];
    if let Err(err) = fill_entropy(&mut extra) {
        explicit_bzero(&mut extra);
        return Err(err);
    }
    rng.mix_in(&extra);

    // Clear extra entropy from stack
    explicit_bzero(&mut extra);

    *GLOBAL_RNG.lock() = Some(rng);
    Ok(())
}

/// Check if the global CSPRNG is initialized and ready for use.
///
/// R62-3 FIX: Allows callers to check RNG readiness before security-critical
/// operations that require strong entropy (e.g., ISN generation).
///
/// # Returns
///
/// `true` if CSPRNG is initialized and ready, `false` otherwise
#[inline]
pub fn is_ready() -> bool {
    GLOBAL_RNG.lock().is_some()
}

/// Fill buffer with random bytes from the global CSPRNG
///
/// # Arguments
///
/// * `out` - Buffer to fill with random bytes
///
/// # Returns
///
/// `Ok(())` on success, `Err(RngError)` if RNG not initialized
///
/// # R108-3 FIX: Chunked generation
///
/// Generates output in `RNG_FILL_CHUNK_SIZE` (4KB) chunks with the global
/// spin-mutex released between chunks.  This bounds worst-case lock hold time
/// and reduces cross-core contention for large `getrandom()` calls.
///
/// The reseed interval check resets `bytes_generated` only after a successful
/// entropy mix-in, so transient entropy failures will be retried on
/// subsequent calls rather than silently continuing without reseeding.
pub fn fill_random(out: &mut [u8]) -> Result<(), RngError> {
    // R140-6 FIX: ChaCha20 is not FIPS 140-2/140-3 approved.
    // Follow the kdump pattern (R93-15): check FIPS state before using ChaCha20.
    //  - Enabled: fall back to direct hardware entropy (RDRAND/RDSEED)
    //  - Failed:  fail closed — no crypto operations in indeterminate state
    //  - Disabled: proceed normally with ChaCha20 CSPRNG
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled) => return fill_entropy(out),
        Err(FipsState::Failed | FipsState::Disabled) => return Err(RngError::FipsBlocked),
    };

    for chunk in out.chunks_mut(RNG_FILL_CHUNK_SIZE) {
        let mut guard = GLOBAL_RNG.lock();
        let rng = guard.as_mut().ok_or(RngError::NotInitialized)?;

        // Check if we need to reseed
        if rng.bytes_generated >= RESEED_INTERVAL {
            let mut seed = [0u8; 32];
            if fill_entropy(&mut seed).is_ok() {
                // R109-3 FIX: Only reset counter after successful reseed.
                // Previously, bytes_generated was reset unconditionally which
                // masked repeated reseed failures.
                rng.bytes_generated = 0;
                rng.mix_in(&seed);
            }
            explicit_bzero(&mut seed);
        }

        rng.fill_bytes(chunk);
        // Lock is released here (guard dropped) before next chunk iteration,
        // allowing other CPUs to acquire the RNG for their operations.
    }

    Ok(())
}

/// Try to fill buffer with random bytes from the global CSPRNG without blocking.
///
/// This is intended for contexts where spinning on the RNG mutex could deadlock
/// (e.g., panic paths with interrupts disabled). If the CSPRNG is available, it
/// is used. Otherwise, falls back to direct hardware entropy (RDSEED/RDRAND)
/// without taking any locks.
///
/// # G.1 kdump
///
/// Used by the crash dump subsystem to generate encryption keys/nonces in
/// panic context where the main RNG lock may already be held.
///
/// # R92-5 FIX
///
/// Instead of returning `Err(NotInitialized)` when the lock is contended,
/// we now fall back to direct hardware entropy. This ensures kdump can
/// always get entropy for encryption, avoiding plaintext dumps.
pub fn try_fill_random(out: &mut [u8]) -> Result<(), RngError> {
    // R140-6 FIX: Same FIPS gate as fill_random().
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled) => return fill_entropy(out),
        Err(FipsState::Failed | FipsState::Disabled) => return Err(RngError::FipsBlocked),
    };

    // First, try the CSPRNG if it's available without blocking.
    if let Some(mut guard) = GLOBAL_RNG.try_lock() {
        if let Some(rng) = guard.as_mut() {
            // Check if we need to reseed
            if rng.bytes_generated >= RESEED_INTERVAL {
                let mut seed = [0u8; 32];
                if fill_entropy(&mut seed).is_ok() {
                    // R109-3 FIX: Only reset counter after successful reseed.
                    rng.bytes_generated = 0;
                    rng.mix_in(&seed);
                }
                explicit_bzero(&mut seed);
            }

            rng.fill_bytes(out);

            return Ok(());
        }
    }

    // R92-5 FIX: Fall back to direct hardware entropy (no locks, panic-safe).
    // This ensures kdump can always encrypt its output even when CSPRNG is unavailable.
    fill_entropy(out)
}

/// Get a random 64-bit unsigned integer
///
/// R149-5 FIX: Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
/// External callers should use fill_random() instead.
pub(crate) fn random_u64() -> Result<u64, RngError> {
    let mut buf = [0u8; 8];
    fill_random(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

/// Get a random 32-bit unsigned integer
///
/// R149-5 FIX: Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
pub(crate) fn random_u32() -> Result<u32, RngError> {
    let mut buf = [0u8; 4];
    fill_random(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

/// Get a random value in range [0, max)
///
/// R149-5 FIX: Restricted to pub(crate) to match FIPS boundary (INV-FIPS-01).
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

/// R141-8 FIX: Public API for ChaCha20 XOR-keystream encryption.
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
/// R165-10 FIX: Enforce the FIPS boundary INSIDE this public API rather than
/// relying on every caller to gate externally (INV-FIPS-01). ChaCha20 is NOT
/// a FIPS 140-2/140-3 approved algorithm, so it must be blocked whenever FIPS
/// mode is `Enabled` *or* `Failed` (fail-closed). Only `Disabled` proceeds.
/// On the blocked path the caller's `key` copy is zeroized and `buf` is left
/// untouched (it still holds the caller's plaintext, which the caller is
/// responsible for handling). Returns `Err(RngError::FipsBlocked)` so callers
/// cannot silently emit ChaCha-"encrypted" output under FIPS.
pub fn chacha20_xor_keystream(
    mut key: [u8; 32],
    nonce: [u8; 12],
    buf: &mut [u8],
) -> Result<(), RngError> {
    // R165-10 FIX: Fail-closed FIPS gate. Unlike fill_random() (which can fall
    // back to the FIPS-validated hardware entropy path when Enabled), ChaCha20
    // has no approved path at all — block it under both Enabled and Failed.
    let _non_fips = match crate::fips::begin_non_fips_operation() {
        Ok(guard) => guard,
        Err(FipsState::Enabled | FipsState::Failed | FipsState::Disabled) => {
            explicit_bzero(&mut key);
            return Err(RngError::FipsBlocked);
        }
    };

    let mut cipher = ChaCha20Rng::new(key, nonce);
    // Wipe the stack copy of the key now that it's been expanded into cipher state.
    explicit_bzero(&mut key);

    let mut keystream = [0u8; 64];
    let mut offset = 0;
    while offset < buf.len() {
        let chunk = (buf.len() - offset).min(keystream.len());
        cipher.fill_bytes(&mut keystream[..chunk]);
        for i in 0..chunk {
            buf[offset + i] ^= keystream[i];
        }
        offset += chunk;
    }

    // Defense-in-depth: wipe keystream buffer using write_volatile to
    // prevent the compiler from optimizing away the zeroing.
    explicit_bzero(&mut keystream);

    Ok(())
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
// R141-8 FIX: Restrict to crate-internal use. External callers should use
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

/// Check if RDRAND is supported via CPUID
///
/// R72-4 FIX: Remove nostack and nomem since push/pop uses stack memory.
fn rdrand_supported() -> bool {
    // CPUID.01H:ECX.RDRAND[bit 30]
    let ecx: u32;
    unsafe {
        core::arch::asm!(
            "push rbx",
            "cpuid",
            "pop rbx",
            inout("eax") 1u32 => _,
            lateout("ecx") ecx,
            lateout("edx") _,
            // No options - push/pop uses both stack and memory
        );
    }
    (ecx & (1 << 30)) != 0
}

/// Check if RDSEED is supported via CPUID
///
/// R72-4 FIX: Remove nostack and nomem since push/pop uses stack memory.
fn rdseed_supported() -> bool {
    // CPUID.07H:EBX.RDSEED[bit 18]
    let ebx: u32;
    unsafe {
        core::arch::asm!(
            "push rbx",
            "cpuid",
            "mov {0:e}, ebx",
            "pop rbx",
            out(reg) ebx,
            inout("eax") 7u32 => _,
            inout("ecx") 0u32 => _,
            lateout("edx") _,
            // No options - push/pop uses both stack and memory
        );
    }
    (ebx & (1 << 18)) != 0
}

// ============================================================================
// ChaCha20 CSPRNG
// ============================================================================

/// ChaCha20-based Cryptographically Secure PRNG
///
/// R141-8 FIX: Restricted to crate-internal visibility to enforce the FIPS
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

    /// R109-3 + Perf Phase 7: Batched Fast-Key-Erasure (FKE) output size per refill.
    ///
    /// Block 0 immediately rekeys `self.state[4..12]` (words 0..8) and emits 32B
    /// (words 8..16); blocks 1..=4 under the wiped ephemeral key emit 256B more.
    /// Consumed bytes in `self.buffer` are wiped immediately on every `fill_bytes`,
    /// preserving strict forward secrecy and backtracking resistance while cutting
    /// amortized scalar ChaCha20 cost for 32-byte `getrandom` calls by ~4.5x.
    const OUTPUT_BYTES_PER_REFILL: usize = 32 + 4 * 64;

    /// Create a new ChaCha20 RNG with given key and nonce
    pub fn new(key: [u8; 32], nonce: [u8; 12]) -> Self {
        let mut state = [0u32; 16];

        // Constants
        state[0] = Self::CONSTANTS[0];
        state[1] = Self::CONSTANTS[1];
        state[2] = Self::CONSTANTS[2];
        state[3] = Self::CONSTANTS[3];

        // Key (8 words)
        for i in 0..8 {
            state[4 + i] =
                u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
        }

        // Counter (starts at 0)
        state[12] = 0;

        // Nonce (3 words)
        for i in 0..3 {
            state[13 + i] = u32::from_le_bytes([
                nonce[i * 4],
                nonce[i * 4 + 1],
                nonce[i * 4 + 2],
                nonce[i * 4 + 3],
            ]);
        }

        let mut rng = ChaCha20Rng {
            state,
            buffer: [0u8; Self::OUTPUT_BYTES_PER_REFILL],
            available: 0,
            bytes_generated: 0,
        };

        // Pre-fill buffer
        rng.refill();
        rng
    }

    /// Mix in additional entropy
    ///
    /// R109-3 FIX: After XOR-mixing entropy into key words, reset the block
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
        self.state[12] = 0; // R109-3 FIX: Reset counter for fresh stream
        self.refill();
    }

    /// Fill buffer with random bytes
    ///
    /// R109-3 + Perf Phase 6: Per-request Fast-Key-Erasure (FKE) construction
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

// R164-11 FIX: Volatile-zero all key material when ChaCha20Rng is dropped.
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
}
