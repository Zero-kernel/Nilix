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
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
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

/// Maximum wall/monotonic age of a per-CPU CSPRNG slot before forced reseed (60 s).
const RESEED_MAX_AGE_NS: u64 = 60 * 1_000_000_000;

/// Number of raw 64-bit samples drawn during startup and per-CPU hardware RNG
/// health probes (catches stuck-zero, stuck-all-ones, constant, and alternating
/// hardware outputs).
const RAW_SOURCE_HEALTH_SAMPLES: usize = 8;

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

/// Cache-line-aligned per-CPU continuous repetition-count and alternating-pattern
/// tracker for raw RDSEED and RDRAND outputs. Always accessed with IRQs disabled
/// on the owning CPU so the per-CPU mutex is never contended on normal/IRQ paths.
#[repr(align(64))]
struct PerCpuRawWordState {
    rdseed: Mutex<RawWordTracker>,
    rdrand: Mutex<RawWordTracker>,
    /// Cached per-CPU CPUID capability bits (`HW_RNG_CAP_PROBED | HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED`)
    /// so heterogeneous APs never execute an unsupported RDRAND/RDSEED (`#UD`).
    cpuid_caps: AtomicU8,
    /// Subset of `HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED` that has passed the
    /// 8-word startup health probe on this CPU.
    validated_caps: AtomicU8,
}

impl PerCpuRawWordState {
    const fn new() -> Self {
        Self {
            rdseed: Mutex::new(RawWordTracker::new()),
            rdrand: Mutex::new(RawWordTracker::new()),
            cpuid_caps: AtomicU8::new(0),
            validated_caps: AtomicU8::new(0),
        }
    }
}

/// Per-CPU ChaCha20 CSPRNG instances, lazily seeded from hardware entropy per CPU.
static PER_CPU_RNG: [PerCpuRngSlot; cpu_local::MAX_CPUS] =
    [const { PerCpuRngSlot::new() }; cpu_local::MAX_CPUS];

/// Per-CPU last accepted raw hardware RNG words for continuous repetition checks.
static PER_CPU_RAW_WORDS: [PerCpuRawWordState; cpu_local::MAX_CPUS] =
    [const { PerCpuRawWordState::new() }; cpu_local::MAX_CPUS];

/// Lock-free readiness flag published after [`init_global`] validates at least
/// one hardware source and seeds the BSP slot.
static RNG_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Global reseed generation bumped on VM-clone / VMGENID / resume events to
/// force immediate discard of pre-snapshot buffered keystream and reseed on
/// every CPU slot.
static RESEED_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Registered monotonic nanosecond clock callback (`fn() -> u64`) for the
/// 60-second time-based reseed policy and backwards clock-jump detection.
static MONOTONIC_NS_CLOCK: AtomicUsize = AtomicUsize::new(0);

/// Boot-time independent entropy accumulator (mixed from `BootInfo`, UEFI
/// layout, KASLR provenance, and boot TSC) folded into every seed and reseed.
static BOOT_ENTROPY: [AtomicU64; 4] = [
    AtomicU64::new(0x243F_6A88_85A3_08D3),
    AtomicU64::new(0x1319_8A2E_0370_7344),
    AtomicU64::new(0xA409_3822_299F_31D0),
    AtomicU64::new(0x082E_FA98_EC4E_6C89),
];

/// Register a monotonic nanosecond clock provider for time-based CSPRNG
/// reseeding (every 60 s) and backwards clock-jump detection.
pub fn register_monotonic_ns_clock(provider: fn() -> u64) {
    MONOTONIC_NS_CLOCK.store(provider as usize, Ordering::Release);
}

#[inline]
fn monotonic_ns_now() -> u64 {
    let ptr = MONOTONIC_NS_CLOCK.load(Ordering::Acquire);
    if ptr == 0 {
        return 0;
    }
    // SAFETY: `register_monotonic_ns_clock` only stores valid `fn() -> u64` pointers.
    let f: fn() -> u64 = unsafe { core::mem::transmute(ptr) };
    f()
}

/// Bump the global CSPRNG reseed generation (e.g., on ACPI VMGENID
/// notification or VM suspend/resume). Every CPU slot whose `last_generation`
/// differs discards any buffered bytes and reseeds before serving output.
pub fn bump_reseed_generation() -> u64 {
    RESEED_GENERATION
        .fetch_add(1, Ordering::AcqRel)
        .wrapping_add(1)
}

/// Query the current global CSPRNG reseed generation.
#[inline]
pub fn reseed_generation() -> u64 {
    RESEED_GENERATION.load(Ordering::Acquire)
}

#[inline]
fn splitmix64_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Fold caller-provided independent boot entropy (such as `BootInfo` fields,
/// UEFI/EFI RNG seed, memory map metadata, or KASLR provenance) into the
/// 256-bit boot entropy pool mixed into every CSPRNG seed and reseed.
pub fn mix_boot_entropy(data: &[u8]) {
    let tsc = read_tsc();
    let mut acc = splitmix64_mix(tsc ^ (data.len() as u64));
    for (idx, chunk) in data.chunks(8).enumerate() {
        let mut word_bytes = [0u8; 8];
        word_bytes[..chunk.len()].copy_from_slice(chunk);
        let word = u64::from_le_bytes(word_bytes);
        acc = splitmix64_mix(acc ^ word ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let lane = idx & 3;
        BOOT_ENTROPY[lane].fetch_xor(acc, Ordering::AcqRel);
    }
    BOOT_ENTROPY[3].fetch_xor(splitmix64_mix(acc ^ read_tsc()), Ordering::AcqRel);
}

#[inline]
fn snapshot_boot_entropy() -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, slot) in BOOT_ENTROPY.iter().enumerate() {
        let w = slot.load(Ordering::Acquire);
        out[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[inline]
fn read_tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Validate an 8-word raw hardware entropy probe.
///
/// Rejects stuck-zero (`0`), stuck-all-ones (`u64::MAX`, e.g. faulty Ryzen 3000
/// / Cyan Skillfish firmware), constant values, and alternating/repeating cycles.
#[inline]
pub(crate) fn validate_raw_health_samples(samples: &[u64; RAW_SOURCE_HEALTH_SAMPLES]) -> bool {
    for (i, &w) in samples.iter().enumerate() {
        if w == 0 || w == u64::MAX {
            return false;
        }
        for &other in &samples[i + 1..] {
            if w == other {
                return false;
            }
        }
    }
    true
}

/// Error returned by [`probe_raw_source`], distinguishing transient CF=0 retry
/// exhaustion from a stuck/repeating hardware RNG source.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RawProbeError {
    /// Hardware instruction transiently failed to produce a word within retries;
    /// callers must NOT permanently disable the source capability bit.
    Transient(RngError),
    /// Hardware emitted degenerate (`0` / `u64::MAX`) or repeating values;
    /// callers MUST disable this source permanently.
    StuckSource,
}

/// Draw `RAW_SOURCE_HEALTH_SAMPLES` (8) consecutive words from a raw hardware
/// entropy source and reject it if any sample is `0`, `u64::MAX`, or repeats.
pub(crate) fn probe_raw_source<F>(
    mut draw: F,
) -> Result<[u64; RAW_SOURCE_HEALTH_SAMPLES], RawProbeError>
where
    F: FnMut() -> Result<u64, RngError>,
{
    let mut samples = [0u64; RAW_SOURCE_HEALTH_SAMPLES];
    for idx in 0..RAW_SOURCE_HEALTH_SAMPLES {
        match draw() {
            Ok(w) => {
                // Reject degenerate or duplicate words immediately so a later
                // transient draw failure cannot mask a demonstrably stuck source.
                if w == 0 || w == u64::MAX || samples[..idx].contains(&w) {
                    for s in samples.iter_mut() {
                        unsafe { core::ptr::write_volatile(s, 0) };
                    }
                    core::sync::atomic::compiler_fence(Ordering::SeqCst);
                    return Err(RawProbeError::StuckSource);
                }
                samples[idx] = w;
            }
            Err(err) => {
                for s in samples.iter_mut() {
                    unsafe { core::ptr::write_volatile(s, 0) };
                }
                core::sync::atomic::compiler_fence(Ordering::SeqCst);
                return Err(RawProbeError::Transient(err));
            }
        }
    }
    if !validate_raw_health_samples(&samples) {
        for slot in samples.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, 0) };
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        return Err(RawProbeError::StuckSource);
    }
    Ok(samples)
}

/// Continuous repetition-count and alternating-pattern detector (NIST SP 800-90B
/// style) for raw 64-bit hardware RNG draws.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RawWordTracker {
    last_word: u64,
    prev_word: u64,
    initialized: bool,
    alt_hits: u8,
}

impl RawWordTracker {
    pub(crate) const fn new() -> Self {
        Self {
            last_word: 0,
            prev_word: 0,
            initialized: false,
            alt_hits: 0,
        }
    }

    /// Returns `true` iff `word` is non-degenerate and does not repeat the
    /// previous sample or lock into an alternating 2-cycle (`A, B, A, B`).
    pub(crate) fn accept(&mut self, word: u64) -> bool {
        if word == 0 || word == u64::MAX {
            return false;
        }
        if self.initialized {
            if word == self.last_word {
                return false;
            }
            if word == self.prev_word {
                self.alt_hits = self.alt_hits.saturating_add(1);
                if self.alt_hits >= 2 {
                    return false;
                }
            } else {
                self.alt_hits = 0;
            }
        }
        self.prev_word = self.last_word;
        self.last_word = word;
        self.initialized = true;
        true
    }
}

/// Cryptographically diffuse hardware entropy, independent boot entropy, TSC,
/// monotonic time, CPU ID, and reseed generation into a 256-bit ChaCha20 key
/// and 96-bit nonce using two 20-round ChaCha20 block mixing passes.
fn derive_mixed_seed(
    hw_primary: &[u8; 44],
    hw_extra: &[u8; 16],
    boot_entropy: &[u8; 32],
    tsc_before: u64,
    tsc_after: u64,
    mono_ns: u64,
    cpu_id: usize,
    reseed_gen: u64,
) -> ([u8; 32], [u8; 12]) {
    let mut st0 = [0u32; 16];
    st0[0..4].copy_from_slice(&ChaCha20Rng::CONSTANTS);
    for i in 0..8 {
        let hw_w = u32::from_le_bytes([
            hw_primary[i * 4],
            hw_primary[i * 4 + 1],
            hw_primary[i * 4 + 2],
            hw_primary[i * 4 + 3],
        ]);
        let boot_w = u32::from_le_bytes([
            boot_entropy[i * 4],
            boot_entropy[i * 4 + 1],
            boot_entropy[i * 4 + 2],
            boot_entropy[i * 4 + 3],
        ]);
        st0[4 + i] = hw_w ^ boot_w;
    }
    st0[12] = (tsc_before as u32) ^ (reseed_gen as u32);
    st0[13] = ((tsc_before >> 32) as u32) ^ (cpu_id as u32);
    st0[14] = (mono_ns as u32)
        ^ u32::from_le_bytes([
            hw_primary[32],
            hw_primary[33],
            hw_primary[34],
            hw_primary[35],
        ]);
    st0[15] = ((mono_ns >> 32) as u32)
        ^ u32::from_le_bytes([
            hw_primary[36],
            hw_primary[37],
            hw_primary[38],
            hw_primary[39],
        ]);

    let mut out0 = ChaCha20Rng::chacha20_block(&st0);

    // Second pass absorbs `hw_extra`, remaining 4 bytes of `hw_primary`,
    // `tsc_after`, and `reseed_gen` high bits with full 20-round diffusion.
    let mut st1 = [0u32; 16];
    st1[0..4].copy_from_slice(&ChaCha20Rng::CONSTANTS);
    for i in 0..8 {
        st1[4 + i] = out0[i] ^ out0[8 + i];
    }
    for i in 0..4 {
        let extra_w = u32::from_le_bytes([
            hw_extra[i * 4],
            hw_extra[i * 4 + 1],
            hw_extra[i * 4 + 2],
            hw_extra[i * 4 + 3],
        ]);
        st1[4 + i] ^= extra_w;
    }
    st1[12] = (tsc_after as u32)
        ^ u32::from_le_bytes([
            hw_primary[40],
            hw_primary[41],
            hw_primary[42],
            hw_primary[43],
        ]);
    st1[13] = ((tsc_after >> 32) as u32) ^ ((reseed_gen >> 32) as u32);
    st1[14] = out0[14] ^ (cpu_id as u32).rotate_left(13);
    st1[15] = out0[15] ^ 0x5A5A_A5A5;

    let mut out1 = ChaCha20Rng::chacha20_block(&st1);

    let mut key = [0u8; 32];
    let mut nonce = [0u8; 12];
    ChaCha20Rng::write_words_to_bytes(&out1[0..8], &mut key);
    ChaCha20Rng::write_words_to_bytes(&out1[8..11], &mut nonce);

    for w in st0.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    for w in out0.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    for w in st1.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    for w in out1.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);

    (key, nonce)
}

/// Derive a 32-byte mixed reseed block combining 32 bytes of fresh hardware
/// entropy with independent boot entropy, TSC, monotonic time, CPU ID, and
/// global reseed generation.
fn derive_reseed_block(
    hw_seed: &[u8; 32],
    tsc: u64,
    mono_ns: u64,
    cpu_id: usize,
    reseed_gen: u64,
) -> [u8; 32] {
    let mut hw_primary = [0u8; 44];
    hw_primary[..32].copy_from_slice(hw_seed);
    hw_primary[32..40].copy_from_slice(&tsc.to_le_bytes());
    hw_primary[40..44].copy_from_slice(&(cpu_id as u32).to_le_bytes());
    let mut hw_extra = [0u8; 16];
    hw_extra[..8].copy_from_slice(&mono_ns.to_le_bytes());
    hw_extra[8..16].copy_from_slice(&reseed_gen.to_le_bytes());
    let mut boot = snapshot_boot_entropy();
    let (key, mut nonce) = derive_mixed_seed(
        &hw_primary,
        &hw_extra,
        &boot,
        tsc,
        read_tsc(),
        mono_ns,
        cpu_id,
        reseed_gen,
    );
    explicit_bzero(&mut hw_primary);
    explicit_bzero(&mut hw_extra);
    explicit_bzero(&mut boot);
    explicit_bzero(&mut nonce);
    key
}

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

/// Run the 8-word startup health probe for a single hardware RNG source on the
/// calling CPU (caller must have IRQs masked so CPU migration cannot occur
/// between probing and recording per-CPU validation).
fn probe_single_hw_source_on_current_cpu(is_rdseed: bool) -> Result<[u64; 8], RawProbeError> {
    let (bit, draw): (u8, fn() -> Result<u64, RngError>) = if is_rdseed {
        (HW_RNG_CAP_RDSEED, rdseed64)
    } else {
        (HW_RNG_CAP_RDRAND, rdrand64)
    };
    if (probe_current_cpu_cpuid_caps_irqs_disabled() & bit) == 0 {
        return Err(RawProbeError::Transient(if is_rdseed {
            RngError::RdSeedUnsupported
        } else {
            RngError::RdRandUnsupported
        }));
    }
    let res = probe_raw_source(|| {
        let w = draw()?;
        match accept_per_cpu_raw_word(is_rdseed, w) {
            RawWordCheck::Accepted => Ok(w),
            RawWordCheck::Stuck => Ok(0),
            RawWordCheck::Contended => Err(RngError::InsufficientEntropy),
        }
    });
    match res {
        Ok(mut samples) => {
            if (HW_RNG_DISABLED.load(Ordering::Acquire) & bit) != 0 {
                for w in samples.iter_mut() {
                    unsafe { core::ptr::write_volatile(w, 0) };
                }
                core::sync::atomic::compiler_fence(Ordering::SeqCst);
                return Err(RawProbeError::StuckSource);
            }
            let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
            PER_CPU_RAW_WORDS[cpu]
                .validated_caps
                .fetch_or(bit, Ordering::AcqRel);
            HW_RNG_VALIDATED.fetch_or(bit, Ordering::AcqRel);
            Ok(samples)
        }
        Err(RawProbeError::StuckSource) => {
            disable_hw_source(bit);
            Err(RawProbeError::StuckSource)
        }
        Err(RawProbeError::Transient(err)) => Err(RawProbeError::Transient(err)),
    }
}

/// Ensure `is_rdseed` has passed the 8-word health probe on the calling CPU
/// before returning any raw hardware entropy from it (caller must have IRQs
/// masked). Returns:
/// - `Ok(true)` if ready on this CPU,
/// - `Ok(false)` if globally disabled / stuck,
/// - `Err(RdSeedUnsupported / RdRandUnsupported)` if this CPU's local CPUID
///   lacks the instruction (without globally disabling the source for other CPUs),
/// - `Err(InsufficientEntropy)` on transient CF=0 retry exhaustion.
fn ensure_current_cpu_hw_source_validated(is_rdseed: bool) -> Result<bool, RngError> {
    let bit = if is_rdseed {
        HW_RNG_CAP_RDSEED
    } else {
        HW_RNG_CAP_RDRAND
    };
    if (HW_RNG_DISABLED.load(Ordering::Acquire) & bit) != 0 {
        return Ok(false);
    }
    if (probe_current_cpu_cpuid_caps_irqs_disabled() & bit) == 0 {
        return Err(if is_rdseed {
            RngError::RdSeedUnsupported
        } else {
            RngError::RdRandUnsupported
        });
    }
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    let validated = PER_CPU_RAW_WORDS[cpu]
        .validated_caps
        .load(Ordering::Acquire);
    if (validated & bit) != 0 {
        return Ok(true);
    }
    match probe_single_hw_source_on_current_cpu(is_rdseed) {
        Ok(mut samples) => {
            for w in samples.iter_mut() {
                unsafe { core::ptr::write_volatile(w, 0) };
            }
            Ok(true)
        }
        Err(RawProbeError::StuckSource) => Ok(false),
        Err(RawProbeError::Transient(err)) => Err(err),
    }
}

/// Probe the currently advertised hardware RNG sources on the calling CPU,
/// marking any stuck/failing source in `HW_RNG_DISABLED`, and return verified
/// hardware seed material if at least one source passes the 8-word health check.
fn health_probe_hw_sources() -> Result<[u8; 64], RngError> {
    with_rng_irqs_disabled(|| {
        let mut caps = probe_current_cpu_hw_rng_caps_irqs_disabled();
        let had_any = (caps & (HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND)) != 0;
        if !had_any {
            return Err(RngError::RdRandUnsupported);
        }

        let mut combined = [0u8; 64];
        let mut any_healthy = false;

        if (caps & HW_RNG_CAP_RDSEED) != 0 {
            match probe_single_hw_source_on_current_cpu(true) {
                Ok(mut samples) => {
                    any_healthy = true;
                    for (i, w) in samples.iter().enumerate() {
                        let bytes = w.to_le_bytes();
                        for j in 0..8 {
                            combined[i * 8 + j] ^= bytes[j];
                        }
                    }
                    for w in samples.iter_mut() {
                        unsafe { core::ptr::write_volatile(w, 0) };
                    }
                }
                Err(RawProbeError::StuckSource) => {
                    caps &= !HW_RNG_CAP_RDSEED;
                }
                Err(RawProbeError::Transient(_)) => {
                    // Transient CF=0 retry exhaustion: try RDRAND without
                    // permanently disabling RDSEED in `HW_RNG_CAPS`, and leave
                    // RDSEED unvalidated until a subsequent probe succeeds.
                }
            }
        }

        if (caps & HW_RNG_CAP_RDRAND) != 0 {
            match probe_single_hw_source_on_current_cpu(false) {
                Ok(mut samples) => {
                    any_healthy = true;
                    for (i, w) in samples.iter().enumerate() {
                        let bytes = w.to_le_bytes();
                        for j in 0..8 {
                            combined[i * 8 + j] ^= bytes[j];
                        }
                    }
                    for w in samples.iter_mut() {
                        unsafe { core::ptr::write_volatile(w, 0) };
                    }
                }
                Err(RawProbeError::StuckSource) | Err(RawProbeError::Transient(_)) => {}
            }
        }

        if !any_healthy {
            explicit_bzero(&mut combined);
            return Err(RngError::InsufficientEntropy);
        }

        Ok(combined)
    })
}

/// Seed a fresh `ChaCha20Rng` from health-checked hardware entropy mixed with
/// independent boot entropy, TSC, monotonic time, CPU ID, and global reseed
/// generation without holding any lock.
fn seed_new_chacha20() -> Result<ChaCha20Rng, RngError> {
    // Retry at most twice if a hardware source is permanently disabled into
    // `HW_RNG_DISABLED` between `health_probe_hw_sources()` and the second
    // `fill_entropy()` call so no bytes from a disabled source survive into
    // key derivation.
    for _ in 0..3 {
        let disabled_before = HW_RNG_DISABLED.load(Ordering::Acquire);
        let tsc_before = read_tsc();
        let gen = reseed_generation();
        let now_ns = monotonic_ns_now();
        let cpu_id = cpu_local::current_cpu_id();

        let mut probe_bytes = health_probe_hw_sources()?;
        let mut seed = [0u8; 44];
        if let Err(err) = fill_entropy(&mut seed) {
            explicit_bzero(&mut probe_bytes);
            explicit_bzero(&mut seed);
            return Err(err);
        }
        let mut extra = [0u8; 16];
        if let Err(err) = fill_entropy(&mut extra) {
            explicit_bzero(&mut probe_bytes);
            explicit_bzero(&mut seed);
            explicit_bzero(&mut extra);
            return Err(err);
        }

        if HW_RNG_DISABLED.load(Ordering::Acquire) != disabled_before {
            explicit_bzero(&mut probe_bytes);
            explicit_bzero(&mut seed);
            explicit_bzero(&mut extra);
            continue;
        }

        for i in 0..44 {
            seed[i] ^= probe_bytes[i];
        }
        for i in 0..16 {
            extra[i] ^= probe_bytes[44 + i];
        }

        let mut boot = snapshot_boot_entropy();
        for i in 0..4 {
            boot[i] ^= probe_bytes[60 + i];
        }
        let tsc_after = read_tsc();
        let (mut key, mut nonce) = derive_mixed_seed(
            &seed, &extra, &boot, tsc_before, tsc_after, now_ns, cpu_id, gen,
        );

        let mut rng = ChaCha20Rng::new(&key, &nonce);
        rng.last_generation = gen;
        rng.last_reseed_ns = now_ns;
        rng.last_reseed_tsc = tsc_after;
        rng.last_observed_tsc = tsc_after;

        explicit_bzero(&mut probe_bytes);
        explicit_bzero(&mut seed);
        explicit_bzero(&mut extra);
        explicit_bzero(&mut boot);
        explicit_bzero(&mut key);
        explicit_bzero(&mut nonce);

        return Ok(rng);
    }

    Err(RngError::InsufficientEntropy)
}

/// Initialize the global RNG
///
/// This function:
/// 1. Probes hardware RNG sources (RDSEED/RDRAND) with an 8-word stuck-value
///    health check, disabling any faulty source bit in `HW_RNG_CAPS`
/// 2. Seeds the boot CPU's ChaCha20 CSPRNG by mixing verified hardware entropy
///    with boot entropy, TSC, monotonic time, and reseed generation
/// 3. Marks the per-CPU CSPRNG pool ready ONLY after health validation passes
///
/// # Returns
///
/// `Ok(())` on success, `Err(RngError)` if hardware RNG is unavailable or stuck
///
/// # Security Note
///
/// This function should be called early in boot, after CPU feature detection.
pub fn init_global() -> Result<(), RngError> {
    if !rdrand_supported() && !rdseed_supported() {
        return Err(RngError::RdRandUnsupported);
    }

    with_rng_irqs_disabled(|| -> Result<(), RngError> {
        let rng = seed_new_chacha20()?;
        *current_rng_slot().rng.lock() = Some(rng);
        Ok(())
    })?;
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
fn has_healthy_hw_rng_source() -> bool {
    (validated_hw_rng_caps() & (HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED)) != 0
}

#[inline]
pub fn is_ready() -> bool {
    RNG_INITIALIZED.load(Ordering::Acquire) && has_healthy_hw_rng_source()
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

        // Perform CPU-pinned lazy startup health probes, clock/word draws, and
        // per-CPU slot access strictly under IRQ masking so migration or
        // same-CPU IRQs cannot race `PER_CPU_RAW_WORDS` or `PER_CPU_RNG`.
        let status = with_rng_irqs_disabled(|| -> Result<(), RngError> {
            let mut guard = current_rng_slot().rng.lock();
            if guard.is_none() {
                drop(guard);
                let fresh = seed_new_chacha20()?;
                guard = current_rng_slot().rng.lock();
                if guard.is_none() {
                    *guard = Some(fresh);
                }
            }
            let gen = reseed_generation();
            let now_ns = monotonic_ns_now();
            let now_tsc = read_tsc();
            let cpu_id = cpu_local::current_cpu_id();
            let rng = guard.as_mut().expect("RNG slot populated above");
            if rng.needs_reseed(gen, now_ns, now_tsc) {
                let mut hw_seed = [0u8; 32];
                if let Err(err) = fill_entropy(&mut hw_seed) {
                    rng.reseed_required = true;
                    explicit_bzero(&mut hw_seed);
                    return Err(err);
                }
                let mut mixed = derive_reseed_block(&hw_seed, now_tsc, now_ns, cpu_id, gen);
                rng.reseed(&mixed, gen, now_ns, now_tsc);
                explicit_bzero(&mut mixed);
                explicit_bzero(&mut hw_seed);
                rng.fill_bytes(&mut out[offset..end]);
            } else {
                // Interim VM-clone defence: mix a fresh health-checked hardware
                // word into EVERY chunk. Fail closed when no healthy hardware
                // source remains; if a validated source only experienced a
                // transient CF=0 miss, let the already-seeded CSPRNG continue
                // without degrading boot KASLR/canary/kptr initialization.
                let fresh_word = draw_fresh_hw_word()?;
                rng.fill_bytes_with_fresh_word(&mut out[offset..end], fresh_word);
                rng.note_tsc(now_tsc);
            }
            Ok(())
        });

        if let Err(err) = status {
            explicit_bzero(&mut out[..offset]);
            return Err(err);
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
        enum TryStatus {
            Filled,
            Fallback,
            Err(RngError),
        }
        let status = with_rng_irqs_disabled(|| {
            let gen = reseed_generation();
            let now_ns = monotonic_ns_now();
            let now_tsc = read_tsc();
            let cpu_id = cpu_local::current_cpu_id();
            let slot = current_rng_slot();
            if let Some(mut guard) = slot.rng.try_lock() {
                if let Some(rng) = guard.as_mut() {
                    if rng.needs_reseed(gen, now_ns, now_tsc) {
                        let mut hw_seed = [0u8; 32];
                        if let Err(err) = fill_entropy(&mut hw_seed) {
                            rng.reseed_required = true;
                            explicit_bzero(&mut hw_seed);
                            return TryStatus::Err(err);
                        }
                        let mut mixed = derive_reseed_block(&hw_seed, now_tsc, now_ns, cpu_id, gen);
                        rng.reseed(&mixed, gen, now_ns, now_tsc);
                        explicit_bzero(&mut mixed);
                        explicit_bzero(&mut hw_seed);
                        rng.fill_bytes(out);
                    } else {
                        let fresh_word = match draw_fresh_hw_word() {
                            Ok(w) => w,
                            Err(err) => return TryStatus::Err(err),
                        };
                        rng.fill_bytes_with_fresh_word(out, fresh_word);
                        rng.note_tsc(now_tsc);
                    }
                    return TryStatus::Filled;
                }
            }
            TryStatus::Fallback
        });
        match status {
            TryStatus::Filled => return Ok(()),
            TryStatus::Err(err) => return Err(err),
            TryStatus::Fallback => {}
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawWordCheck {
    Accepted,
    Contended,
    Stuck,
}

/// Check a single raw hardware word against degenerate stuck outputs (`0`,
/// `u64::MAX`), consecutive repetition, and alternating two-value cycles on the
/// calling CPU (NIST SP 800-90B continuous health test). Distinguishes lock
/// contention (e.g. concurrent hosted callers sharing CPU 0) from actual
/// stuck hardware so contention never permanently disables a healthy source.
#[inline]
fn accept_per_cpu_raw_word(is_rdseed: bool, word: u64) -> RawWordCheck {
    if word == 0 || word == u64::MAX {
        return RawWordCheck::Stuck;
    }
    with_rng_irqs_disabled(|| {
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        let slot = if is_rdseed {
            &PER_CPU_RAW_WORDS[cpu].rdseed
        } else {
            &PER_CPU_RAW_WORDS[cpu].rdrand
        };
        #[cfg(target_os = "none")]
        let Some(mut tracker) = slot.try_lock() else {
            return RawWordCheck::Contended;
        };
        #[cfg(not(target_os = "none"))]
        let mut tracker = slot.lock();
        if tracker.accept(word) {
            RawWordCheck::Accepted
        } else {
            RawWordCheck::Stuck
        }
    })
}

/// Draw one health-checked 64-bit hardware entropy word, preferring fast
/// RDRAND for per-request mixing and falling back to RDSEED if RDRAND is
/// unavailable or disabled. Clears any source that fails the continuous check.
/// Returns `Ok(None)` only when a validated hardware source remains healthy
/// after a transient CF=0 miss; returns `Err(InsufficientEntropy)` once no
/// healthy hardware source remains.
fn draw_fresh_hw_word() -> Result<Option<u64>, RngError> {
    with_rng_irqs_disabled(|| {
        if matches!(ensure_current_cpu_hw_source_validated(false), Ok(true)) {
            if let Ok(w) = rdrand64() {
                match accept_per_cpu_raw_word(false, w) {
                    RawWordCheck::Accepted => {
                        if (HW_RNG_DISABLED.load(Ordering::Acquire) & HW_RNG_CAP_RDRAND) == 0 {
                            return Ok(Some(w));
                        }
                    }
                    RawWordCheck::Stuck => {
                        disable_hw_source(HW_RNG_CAP_RDRAND);
                    }
                    RawWordCheck::Contended => {}
                }
            }
        }
        if matches!(ensure_current_cpu_hw_source_validated(true), Ok(true)) {
            if let Ok(w) = rdseed64() {
                match accept_per_cpu_raw_word(true, w) {
                    RawWordCheck::Accepted => {
                        if (HW_RNG_DISABLED.load(Ordering::Acquire) & HW_RNG_CAP_RDSEED) == 0 {
                            return Ok(Some(w));
                        }
                    }
                    RawWordCheck::Stuck => {
                        disable_hw_source(HW_RNG_CAP_RDSEED);
                    }
                    RawWordCheck::Contended => {}
                }
            }
        }
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        let local_validated = PER_CPU_RAW_WORDS[cpu]
            .validated_caps
            .load(Ordering::Acquire)
            & probe_current_cpu_hw_rng_caps_irqs_disabled();
        if (local_validated & (HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED)) != 0 {
            Ok(None)
        } else {
            Err(RngError::InsufficientEntropy)
        }
    })
}

/// Injectable raw-source entropy fill with continuous repetition-count and
/// alternating-cycle checking. Disables a stuck RDSEED source in `caps`,
/// discards any prior words drawn from it, and restarts cleanly on RDRAND;
/// disables RDRAND and fails closed if RDRAND is also stuck.
pub(crate) fn fill_entropy_with_sources<FS, FR>(
    buf: &mut [u8],
    caps: &mut u8,
    draw_rdseed: FS,
    draw_rdrand: FR,
) -> Result<(), RngError>
where
    FS: FnMut() -> Result<u64, RngError>,
    FR: FnMut() -> Result<u64, RngError>,
{
    fill_entropy_with_sources_checked(buf, caps, draw_rdseed, draw_rdrand, || {
        HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND
    })
}

/// Like [`fill_entropy_with_sources`], plus a post-fill `live_caps()` recheck:
/// if any source that contributed bytes to `buf` was permanently disabled on
/// another CPU mid-fill (for example, an RDRAND prefix drawn during transient
/// RDSEED exhaustion before another CPU disables stuck RDRAND), `buf` is wiped
/// and regenerated exclusively from the remaining live source (or fails closed
/// if none remain).
pub(crate) fn fill_entropy_with_sources_checked<FS, FR, FC>(
    buf: &mut [u8],
    caps: &mut u8,
    mut draw_rdseed: FS,
    mut draw_rdrand: FR,
    mut live_caps: FC,
) -> Result<(), RngError>
where
    FS: FnMut() -> Result<u64, RngError>,
    FR: FnMut() -> Result<u64, RngError>,
    FC: FnMut() -> u8,
{
    let mut rdseed_tracker = RawWordTracker::new();
    let mut rdrand_tracker = RawWordTracker::new();
    let mut offset = 0;
    let mut used_sources: u8 = 0;

    loop {
        while offset < buf.len() {
            let remaining = buf.len() - offset;
            let chunk_size = remaining.min(8);

            let mut value = None;
            let mut from_rdseed = false;

            if (*caps & HW_RNG_CAP_RDSEED) != 0 {
                if let Ok(w) = draw_rdseed() {
                    if rdseed_tracker.accept(w) {
                        value = Some(w);
                        from_rdseed = true;
                    } else {
                        *caps &= !HW_RNG_CAP_RDSEED;
                        if (used_sources & HW_RNG_CAP_RDSEED) != 0 {
                            // Discard previously accepted words from the now-failed
                            // RDSEED source and regenerate the full buffer from RDRAND.
                            explicit_bzero(&mut buf[..offset]);
                            offset = 0;
                            used_sources = 0;
                            continue;
                        }
                    }
                }
            }

            if value.is_none() && (*caps & HW_RNG_CAP_RDRAND) != 0 {
                match draw_rdrand() {
                    Ok(w) => {
                        if rdrand_tracker.accept(w) {
                            value = Some(w);
                        } else {
                            *caps &= !HW_RNG_CAP_RDRAND;
                            explicit_bzero(&mut buf[..offset]);
                            return Err(RngError::InsufficientEntropy);
                        }
                    }
                    Err(_) => {}
                }
            }

            let Some(word) = value else {
                explicit_bzero(&mut buf[..offset]);
                return Err(RngError::InsufficientEntropy);
            };

            let bytes = word.to_le_bytes();
            buf[offset..offset + chunk_size].copy_from_slice(&bytes[..chunk_size]);
            offset += chunk_size;
            used_sources |= if from_rdseed {
                HW_RNG_CAP_RDSEED
            } else {
                HW_RNG_CAP_RDRAND
            };
        }

        let current_live = live_caps();
        *caps &= current_live | HW_RNG_CAP_PROBED;
        if (used_sources & !current_live) != 0 {
            explicit_bzero(buf);
            if (*caps & (HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND)) != 0 {
                offset = 0;
                used_sources = 0;
                continue;
            }
            return Err(RngError::InsufficientEntropy);
        }

        return Ok(());
    }
}

/// Fill buffer with entropy from hardware RNG, applying both a call-local
/// `RawWordTracker` and the per-CPU continuous repetition/alternating check.
/// Any source that emits a stuck/repeating/alternating word has its capability
/// bit cleared in `HW_RNG_CAPS` and returns degenerate `0` so
/// `fill_entropy_with_sources_checked` wipes any partial prefix from that
/// source and cleanly fails over or fails closed.
fn fill_entropy(buf: &mut [u8]) -> Result<(), RngError> {
    let initial_caps = hw_rng_enabled_mask();
    let mut caps = initial_caps;
    let res = fill_entropy_with_sources_checked(
        buf,
        &mut caps,
        || {
            with_rng_irqs_disabled(|| {
                if !ensure_current_cpu_hw_source_validated(true)? {
                    return Ok(0);
                }
                let w = match rdseed64() {
                    Ok(w) => w,
                    // Another CPU permanently disabled RDSEED mid-fill: signal
                    // source failure (`0`) only if global RDSEED was disabled;
                    // a CPU-local lack of RDSEED returns `Err` without poisoning
                    // global `HW_RNG_DISABLED`.
                    Err(RngError::RdSeedUnsupported) => {
                        if (HW_RNG_DISABLED.load(Ordering::Acquire) & HW_RNG_CAP_RDSEED) != 0 {
                            return Ok(0);
                        }
                        return Err(RngError::RdSeedUnsupported);
                    }
                    Err(err) => return Err(err),
                };
                match accept_per_cpu_raw_word(true, w) {
                    RawWordCheck::Accepted => Ok(w),
                    RawWordCheck::Stuck => {
                        disable_hw_source(HW_RNG_CAP_RDSEED);
                        Ok(0)
                    }
                    RawWordCheck::Contended => Err(RngError::InsufficientEntropy),
                }
            })
        },
        || {
            with_rng_irqs_disabled(|| {
                if !ensure_current_cpu_hw_source_validated(false)? {
                    return Ok(0);
                }
                let w = match rdrand64() {
                    Ok(w) => w,
                    Err(RngError::RdRandUnsupported) => {
                        if (HW_RNG_DISABLED.load(Ordering::Acquire) & HW_RNG_CAP_RDRAND) != 0 {
                            return Ok(0);
                        }
                        return Err(RngError::RdRandUnsupported);
                    }
                    Err(err) => return Err(err),
                };
                match accept_per_cpu_raw_word(false, w) {
                    RawWordCheck::Accepted => Ok(w),
                    RawWordCheck::Stuck => {
                        disable_hw_source(HW_RNG_CAP_RDRAND);
                        Ok(0)
                    }
                    RawWordCheck::Contended => Err(RngError::InsufficientEntropy),
                }
            })
        },
        hw_rng_enabled_mask,
    );
    if (initial_caps & HW_RNG_CAP_RDSEED) != 0 && (caps & HW_RNG_CAP_RDSEED) == 0 {
        disable_hw_source(HW_RNG_CAP_RDSEED);
    }
    if (initial_caps & HW_RNG_CAP_RDRAND) != 0 && (caps & HW_RNG_CAP_RDRAND) == 0 {
        disable_hw_source(HW_RNG_CAP_RDRAND);
    }
    res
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

/// Bitmask of hardware RNG sources (`HW_RNG_CAP_RDRAND` / `HW_RNG_CAP_RDSEED`)
/// permanently disabled globally after emitting stuck/degenerate/repeating
/// outputs. Using a global denylist paired with per-CPU cached CPUID bits
/// allows heterogeneous APs (e.g., an RDSEED-only AP with an RDRAND-only BSP)
/// to use their own healthy local hardware sources without `#UD`.
static HW_RNG_DISABLED: AtomicU8 = AtomicU8::new(0);
/// Subset of `HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED` that has passed the 8-word
/// startup health probe and has not subsequently been disabled for stuck output.
static HW_RNG_VALIDATED: AtomicU8 = AtomicU8::new(0);

#[inline]
fn hw_rng_enabled_mask() -> u8 {
    (HW_RNG_CAP_PROBED | HW_RNG_CAP_RDRAND | HW_RNG_CAP_RDSEED)
        & !HW_RNG_DISABLED.load(Ordering::Acquire)
}

#[inline]
fn disable_hw_source(bit: u8) {
    HW_RNG_DISABLED.fetch_or(bit, Ordering::AcqRel);
    HW_RNG_VALIDATED.fetch_and(!bit, Ordering::AcqRel);
}

#[inline]
fn validated_hw_rng_caps() -> u8 {
    HW_RNG_VALIDATED.load(Ordering::Acquire) & !HW_RNG_DISABLED.load(Ordering::Acquire)
}

/// Query CPUID leaf 1 / leaf 7 directly on the currently executing CPU.
#[inline]
fn probe_local_cpuid_caps_raw() -> u8 {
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
    caps
}

/// Return cached per-CPU CPUID capability bits for the currently pinned CPU
/// (caller must have IRQs disabled so CPU migration cannot occur).
#[inline]
fn probe_current_cpu_cpuid_caps_irqs_disabled() -> u8 {
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    let cached = PER_CPU_RAW_WORDS[cpu].cpuid_caps.load(Ordering::Acquire);
    if (cached & HW_RNG_CAP_PROBED) != 0 {
        return cached;
    }
    let probed = probe_local_cpuid_caps_raw();
    PER_CPU_RAW_WORDS[cpu]
        .cpuid_caps
        .store(probed, Ordering::Release);
    probed
}

/// Return the currently pinned CPU's locally supported hardware RNG sources
/// masked against the global stuck-source denylist (`HW_RNG_DISABLED`).
#[inline]
fn probe_current_cpu_hw_rng_caps_irqs_disabled() -> u8 {
    probe_current_cpu_cpuid_caps_irqs_disabled() & !HW_RNG_DISABLED.load(Ordering::Acquire)
}

/// Check if RDRAND is supported on the current CPU and not globally disabled.
#[inline]
fn rdrand_supported() -> bool {
    with_rng_irqs_disabled(|| {
        (probe_current_cpu_hw_rng_caps_irqs_disabled() & HW_RNG_CAP_RDRAND) != 0
    })
}

/// Check if RDSEED is supported on the current CPU and not globally disabled.
#[inline]
fn rdseed_supported() -> bool {
    with_rng_irqs_disabled(|| {
        (probe_current_cpu_hw_rng_caps_irqs_disabled() & HW_RNG_CAP_RDSEED) != 0
    })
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
    /// Global reseed generation active when this slot was last seeded/reseeded.
    last_generation: u64,
    /// Monotonic timestamp (ns) when this slot was last seeded/reseeded.
    last_reseed_ns: u64,
    /// Raw hardware TSC captured at last seed/reseed (unclamped, catches VM
    /// snapshot rollbacks even when `monotonic_ns()` clamps backwards jumps).
    last_reseed_tsc: u64,
    /// Most recent unclamped raw TSC observed during generation, catching
    /// intra-interval snapshot rollbacks (e.g. reseed at 100, generate at 300,
    /// rollback to 200).
    last_observed_tsc: u64,
    /// Sticky latch set whenever a mandatory reseed fails so subsequent calls
    /// cannot resume generation even if the TSC later catches up.
    reseed_required: bool,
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
            last_generation: 0,
            last_reseed_ns: 0,
            last_reseed_tsc: 0,
            last_observed_tsc: 0,
            reseed_required: false,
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

    /// Returns `true` when this slot must perform a full reseed:
    /// - output byte count reached `RESEED_INTERVAL` (1 MiB),
    /// - global VM-clone / VMGENID / resume `reseed_generation` changed,
    /// - unclamped raw TSC or monotonic clock moved backwards (snapshot rollback), or
    /// - slot age reached `RESEED_MAX_AGE_NS` (60 s).
    #[inline]
    pub(crate) const fn needs_reseed(&self, current_gen: u64, now_ns: u64, now_tsc: u64) -> bool {
        if self.reseed_required
            || self.bytes_generated >= RESEED_INTERVAL
            || self.last_generation != current_gen
        {
            return true;
        }
        if now_tsc != 0
            && ((self.last_reseed_tsc != 0 && now_tsc < self.last_reseed_tsc)
                || (self.last_observed_tsc != 0 && now_tsc < self.last_observed_tsc))
        {
            return true;
        }
        if now_ns == 0 {
            return false;
        }
        if now_ns < self.last_reseed_ns {
            return true;
        }
        (now_ns - self.last_reseed_ns) >= RESEED_MAX_AGE_NS
    }

    #[inline]
    pub(crate) fn note_tsc(&mut self, now_tsc: u64) {
        if now_tsc != 0 {
            self.last_observed_tsc = now_tsc;
        }
    }

    /// Perform a full reseed: wipe and discard any pre-existing buffered
    /// keystream, mix fresh entropy into the key, reset byte counters, record
    /// the new generation/timestamp/TSC, and refill with FKE rekeying.
    pub(crate) fn reseed(&mut self, seed: &[u8], generation: u64, now_ns: u64, now_tsc: u64) {
        Self::wipe_bytes(&mut self.buffer);
        self.available = 0;
        self.bytes_generated = 0;
        self.last_generation = generation;
        self.last_reseed_ns = now_ns;
        self.last_reseed_tsc = now_tsc;
        self.last_observed_tsc = now_tsc;
        self.reseed_required = false;
        self.mix_in(seed);
    }

    /// Mix in additional entropy
    ///
    /// After XOR-mixing entropy into key words, wipe any buffered output, reset
    /// the block counter, and force a full rekey via `refill()`.
    pub fn mix_in(&mut self, extra: &[u8]) {
        // XOR extra bytes into key portion of state
        for (i, byte) in extra.iter().take(32).enumerate() {
            let word_idx = 4 + (i / 4);
            let byte_idx = i % 4;
            let mask = (*byte as u32) << (byte_idx * 8);
            self.state[word_idx] ^= mask;
        }

        // Discard and wipe any stale buffered bytes and force fresh FKE rekeying.
        Self::wipe_bytes(&mut self.buffer);
        self.available = 0;
        self.state[12] = 0; // Reset counter for fresh stream
        self.refill();
    }

    /// Fill `out` after optionally mixing one fresh hardware entropy word into
    /// the key and discarding any pre-buffered bytes. This protects BOTH small
    /// (`<= 288 B`) and large (`> 288 B`, inline FKE) requests against VM
    /// snapshot clones repeating buffered or deterministic keystream.
    pub(crate) fn fill_bytes_with_fresh_word(&mut self, out: &mut [u8], fresh_word: Option<u64>) {
        if out.is_empty() {
            return;
        }
        if let Some(word) = fresh_word {
            let tsc = read_tsc();
            self.state[4] ^= word as u32;
            self.state[5] ^= (word >> 32) as u32;
            self.state[6] ^= tsc as u32;
            self.state[7] ^= (tsc >> 32) as u32;
            if self.available > 0 {
                Self::wipe_bytes(&mut self.buffer);
                self.available = 0;
            }
            self.state[12] = 0;
        }
        self.fill_bytes(out);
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

    #[test]
    fn test_stuck_hw_sources_rejected_and_healthy_fallback_accepted() {
        // All-ones stuck hardware source (e.g., buggy Ryzen 3000 / Cyan Skillfish firmware)
        assert!(matches!(
            probe_raw_source(|| Ok(u64::MAX)),
            Err(RawProbeError::StuckSource)
        ));

        // All-zeros stuck hardware source
        assert!(matches!(
            probe_raw_source(|| Ok(0)),
            Err(RawProbeError::StuckSource)
        ));

        // Transient retry exhaustion is distinguished from a stuck source
        assert!(matches!(
            probe_raw_source(|| Err(RngError::InsufficientEntropy)),
            Err(RawProbeError::Transient(RngError::InsufficientEntropy))
        ));

        // Constant non-zero stuck source
        assert!(probe_raw_source(|| Ok(0xDEAD_BEEF_CAFE_BABEu64)).is_err());

        // Alternating-constant 2-cycle source
        let mut toggle = false;
        assert!(probe_raw_source(|| {
            toggle = !toggle;
            Ok(if toggle {
                0x1111_2222_3333_4444u64
            } else {
                0x5555_6666_7777_8888u64
            })
        })
        .is_err());

        // Healthy distinct source passes the 8-word probe
        let mut ctr = 1u64;
        let samples = probe_raw_source(|| {
            ctr = ctr.wrapping_add(1);
            Ok(splitmix64_mix(ctr))
        })
        .expect("healthy distinct source must pass 8-word health probe");
        assert!(validate_raw_health_samples(&samples));

        // Stuck RDSEED + healthy RDRAND: RDSEED capability bit is cleared and
        // fill_entropy_with_sources succeeds using RDRAND.
        let mut caps = HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND;
        let mut out = [0u8; 32];
        let mut rdrand_ctr = 100u64;
        fill_entropy_with_sources(
            &mut out,
            &mut caps,
            || Ok(u64::MAX),
            || {
                rdrand_ctr += 1;
                Ok(splitmix64_mix(rdrand_ctr))
            },
        )
        .expect("healthy RDRAND must rescue stuck RDSEED");
        assert_eq!(caps & HW_RNG_CAP_RDSEED, 0);
        assert_ne!(caps & HW_RNG_CAP_RDRAND, 0);

        // Both RDSEED and RDRAND stuck -> fail closed, output wiped, both bits cleared.
        let mut both_stuck_caps = HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND;
        let mut out2 = [0xAAu8; 32];
        assert!(matches!(
            fill_entropy_with_sources(&mut out2, &mut both_stuck_caps, || Ok(u64::MAX), || Ok(0)),
            Err(RngError::InsufficientEntropy)
        ));
        assert_eq!(both_stuck_caps & (HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND), 0);
        assert!(!is_ready());

        // Mid-fill concurrent RDRAND disable after accepting an RDRAND prefix
        // during transient RDSEED exhaustion must wipe the prefix and regenerate
        // purely from RDSEED.
        let mut caps_mid = HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND;
        let mut out_mid = [0u8; 24];
        let mut rdseed_calls = 0u64;
        let rdrand_disabled = AtomicBool::new(false);
        let rdrand_sentinel: u64 = 0xDEAD_BEEF_1234_5678;
        fill_entropy_with_sources_checked(
            &mut out_mid,
            &mut caps_mid,
            || {
                rdseed_calls += 1;
                if rdseed_calls == 1 {
                    // Transient RDSEED miss forces word 0 onto RDRAND.
                    Err(RngError::InsufficientEntropy)
                } else {
                    // Simulate another CPU permanently disabling RDRAND mid-fill.
                    rdrand_disabled.store(true, Ordering::Release);
                    Ok(splitmix64_mix(0x5000 + rdseed_calls))
                }
            },
            || Ok(rdrand_sentinel),
            || {
                if rdrand_disabled.load(Ordering::Acquire) {
                    HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED
                } else {
                    HW_RNG_CAP_PROBED | HW_RNG_CAP_RDSEED | HW_RNG_CAP_RDRAND
                }
            },
        )
        .expect("mid-fill RDRAND disable must regenerate cleanly from RDSEED");
        assert_eq!(caps_mid & HW_RNG_CAP_RDRAND, 0);
        assert_ne!(caps_mid & HW_RNG_CAP_RDSEED, 0);
        assert_ne!(
            &out_mid[..8],
            &rdrand_sentinel.to_le_bytes(),
            "RDRAND prefix from concurrently disabled source must not survive"
        );
    }

    #[test]
    fn test_continuous_repetition_count_test_rejects_stuck_stream() {
        let mut tracker = RawWordTracker::new();
        assert!(!tracker.accept(0));
        assert!(!tracker.accept(u64::MAX));
        assert!(tracker.accept(0x1234_5678_9ABC_DEF0));
        // Consecutive duplicate rejected immediately
        assert!(!tracker.accept(0x1234_5678_9ABC_DEF0));

        // Alternating 2-cycle rejected once repetition locks in
        let mut alt = RawWordTracker::new();
        assert!(alt.accept(0xAAAA_BBBB_CCCC_DDDD));
        assert!(alt.accept(0x1111_2222_3333_4444));
        assert!(alt.accept(0xAAAA_BBBB_CCCC_DDDD));
        assert!(!alt.accept(0x1111_2222_3333_4444));
    }

    #[test]
    fn test_reseed_generation_bump_diverges_cloned_rng() {
        let key = [0x42u8; 32];
        let nonce = [0x17u8; 12];
        let mut clone_a = ChaCha20Rng::new(&key, &nonce);
        clone_a.last_generation = 1;
        clone_a.last_reseed_ns = 1_000_000;

        // Exact snapshot clone (including buffered pre-generated bytes)
        let mut clone_b = ChaCha20Rng {
            state: clone_a.state,
            buffer: clone_a.buffer,
            available: clone_a.available,
            bytes_generated: clone_a.bytes_generated,
            last_generation: clone_a.last_generation,
            last_reseed_ns: clone_a.last_reseed_ns,
            last_reseed_tsc: clone_a.last_reseed_tsc,
            last_observed_tsc: clone_a.last_observed_tsc,
            reseed_required: clone_a.reseed_required,
        };
        assert!(clone_a.available > 0);
        assert!(!clone_a.needs_reseed(1, 2_000_000, 1_000));

        // Simulate VMGENID / restore notification bumping generation to 2
        assert!(clone_a.needs_reseed(2, 2_000_000, 1_000));
        assert!(clone_b.needs_reseed(2, 2_000_000, 1_000));
        clone_a.reseed(&[0x11u8; 32], 2, 2_000_000, 2_000);
        clone_b.reseed(&[0x22u8; 32], 2, 2_000_000, 2_000);

        let mut out_a = [0u8; 32];
        let mut out_b = [0u8; 32];
        clone_a.fill_bytes(&mut out_a);
        clone_b.fill_bytes(&mut out_b);
        assert_ne!(out_a, out_b);
        assert!(!clone_a.needs_reseed(2, 2_000_000, 2_500));
    }

    #[test]
    fn test_time_based_rollback_reseed_and_fresh_word_diverge_all_sizes() {
        let key = [0x99u8; 32];
        let nonce = [0x33u8; 12];
        let mut rng = ChaCha20Rng::new(&key, &nonce);
        rng.last_generation = 5;
        rng.last_reseed_ns = 10_000_000_000; // 10 s
        rng.last_reseed_tsc = 500_000;

        // Under 60 s and forward TSC -> no reseed
        assert!(!rng.needs_reseed(5, 69_999_999_999, 600_000));
        // At 60 s age limit -> must reseed
        assert!(rng.needs_reseed(5, 70_000_000_000, 600_000));
        // Clock moved backwards (snapshot rollback) -> must reseed
        assert!(rng.needs_reseed(5, 9_999_999_999, 600_000));
        // Unclamped raw TSC moved backwards (even if monotonic_ns clamped) -> must reseed
        assert!(rng.needs_reseed(5, 11_000_000_000, 400_000));
        // Intra-interval TSC rollback (reseed@500k -> generate@700k -> rollback@600k) -> must reseed
        rng.note_tsc(700_000);
        assert!(!rng.needs_reseed(5, 11_000_000_000, 700_000));
        assert!(rng.needs_reseed(5, 11_000_000_000, 600_000));
        // Degenerate sample followed by transient error must report StuckSource, not Transient
        let mut idx = 0usize;
        assert!(matches!(
            probe_raw_source(|| {
                idx += 1;
                if idx == 1 {
                    Ok(0)
                } else {
                    Err(RngError::InsufficientEntropy)
                }
            }),
            Err(RawProbeError::StuckSource)
        ));
        // Byte interval hit -> must reseed
        rng.bytes_generated = RESEED_INTERVAL;
        assert!(rng.needs_reseed(5, 11_000_000_000, 600_000));

        // Interim VM-clone defence: per-request fresh word diverges cloned RNGs
        // for BOTH small buffered (32 B) and large inline-FKE (512 B > 288 B) calls.
        let mut small_a = ChaCha20Rng::new(&key, &nonce);
        let mut small_b = ChaCha20Rng::new(&key, &nonce);
        let mut sb_a = [0u8; 32];
        let mut sb_b = [0u8; 32];
        small_a.fill_bytes_with_fresh_word(&mut sb_a, Some(0x1111_2222_3333_4444));
        small_b.fill_bytes_with_fresh_word(&mut sb_b, Some(0x5555_6666_7777_8888));
        assert_ne!(sb_a, sb_b);

        let mut large_a = ChaCha20Rng::new(&key, &nonce);
        let mut large_b = ChaCha20Rng::new(&key, &nonce);
        let mut lb_a = [0u8; 512];
        let mut lb_b = [0u8; 512];
        large_a.fill_bytes_with_fresh_word(&mut lb_a, Some(0xAAAA_BBBB_CCCC_DDDD));
        large_b.fill_bytes_with_fresh_word(&mut lb_b, Some(0xEEEE_FFFF_0000_1111));
        assert_ne!(lb_a, lb_b);
    }

    #[test]
    fn test_fips_drain_timeout_returns_failed() {
        crate::fips::assert_non_fips_guard_drain_timeout_returns_failed();
    }
}
