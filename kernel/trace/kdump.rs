//! kdump: Encrypted, Authenticated, Redacted Kernel Crash Dump
//!
//! Provides crash dump functionality for post-mortem analysis with:
//! - **Boot-time key agreement**: Pre-derives an ephemeral X25519 + HKDF-SHA256
//!   symmetric key at boot against a provisioned recipient public key, erasing
//!   the ephemeral private key before any panic can occur
//! - **Authenticated encryption**: RFC 8439 ChaCha20-Poly1305 protects dump
//!   confidentiality and detects serial corruption or header tampering
//! - **Pointer redaction**: KptrGuard obfuscates kernel addresses (KASLR protection)
//! - **Size-bounded & no heap**: Safe to call in panic context
//!
//! # Output Format (v=2)
//!
//! ```text
//! --BEGIN ZOS-KDUMP--
//! v=2 enc=x25519-chacha20poly1305 epk=<64-hex> nonce=<24-hex> tag=<32-hex> len=<bytes>
//! <base64-encoded ciphertext>
//! --END ZOS-KDUMP--
//! ```
//!
//! If no recipient public key was provisioned at build time
//! (`NILIX_KDUMP_RECIPIENT_PUBKEY`) or boot (`kdump_pubkey=<64-hex>`), kdump
//! emits a clear disabled notice and skips encryption rather than discarding an
//! unrecoverable random key.
//!
//! # Usage
//!
//! Called automatically from the panic handler:
//! ```rust,ignore
//! #[panic_handler]
//! fn panic(info: &PanicInfo) -> ! {
//!     let dump = trace::kdump::capture_crash_context(info);
//!     // ... print panic message ...
//!     trace::kdump::emit_encrypted_dump(dump);
//!     loop { hlt(); }
//! }
//! ```

use core::{
    arch::asm,
    fmt,
    panic::PanicInfo,
    sync::atomic::{AtomicBool, AtomicU8, Ordering},
};

use compliance::{fips_state, FipsState};
use crypto::sha256::Sha256;
// Use chacha20_poly1305_seal instead of direct ChaCha20Rng access
// to respect the FIPS API boundary.
use security::{chacha20_poly1305_seal, kptr_strongly_seeded, try_fill_random, KptrGuard};

// ============================================================================
// Constants
// ============================================================================

/// Magic header for kdump format validation
const KDUMP_MAGIC: [u8; 4] = *b"ZKD1";

/// Kdump format version
const KDUMP_VERSION: u16 = 1;

/// Maximum plaintext dump size before encryption (~3KB)
const KDUMP_MAX_PLAINTEXT: usize = 3072;

/// Maximum panic file path length
const PANIC_FILE_MAX: usize = 128;

/// Maximum panic message length
const PANIC_MSG_MAX: usize = 384;

/// Stack dump size in bytes (~1.5KB)
const STACK_DUMP_BYTES: usize = 1536;

/// Serial port for dump output
const SERIAL_PORT: u16 = 0x3F8;

/// Base64 line length for readability
const BASE64_LINE: usize = 64;

// Flag bits for dump metadata
const FLAG_PANIC_MSG_TRUNC: u16 = 1 << 0;
const FLAG_PANIC_FILE_TRUNC: u16 = 1 << 1;
const FLAG_STACK_SKIPPED: u16 = 1 << 2;
const FLAG_REDACTED_PTRS: u16 = 1 << 3;
const FLAG_ENCRYPTED: u16 = 1 << 4;

// ============================================================================
// CPU Register State
// ============================================================================

/// CPU register snapshot at crash time.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CpuRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cr3: u64,
}

impl CpuRegs {
    /// Create a zeroed register set.
    pub const fn zeroed() -> Self {
        Self {
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rip: 0,
            rsp: 0,
            rflags: 0,
            cr3: 0,
        }
    }
}

// ============================================================================
// Crash Dump Structure
// ============================================================================

/// Complete crash dump structure.
///
/// All fields are fixed-size to avoid heap allocation in panic context.
pub struct CrashDump {
    /// Format version
    pub version: u16,
    /// Metadata flags
    pub flags: u16,
    /// TSC timestamp at crash
    pub tsc: u64,
    /// CPU register state (redacted)
    pub regs: CpuRegs,

    /// Panic file path length
    pub panic_file_len: u16,
    /// Panic file path (truncated)
    pub panic_file: [u8; PANIC_FILE_MAX],
    /// Panic line number
    pub panic_line: u32,
    /// Panic column number
    pub panic_col: u32,

    /// Panic message length
    pub panic_msg_len: u16,
    /// Panic message (truncated)
    pub panic_msg: [u8; PANIC_MSG_MAX],

    /// Stack dump start address (redacted)
    pub stack_addr: u64,
    /// Stack dump length
    pub stack_len: u16,
    /// Stack dump bytes (with redacted pointers)
    pub stack: [u8; STACK_DUMP_BYTES],
}

impl CrashDump {
    /// Create an empty crash dump.
    pub const fn empty() -> Self {
        Self {
            version: KDUMP_VERSION,
            flags: 0,
            tsc: 0,
            regs: CpuRegs::zeroed(),
            panic_file_len: 0,
            panic_file: [0u8; PANIC_FILE_MAX],
            panic_line: 0,
            panic_col: 0,
            panic_msg_len: 0,
            panic_msg: [0u8; PANIC_MSG_MAX],
            stack_addr: 0,
            stack_len: 0,
            stack: [0u8; STACK_DUMP_BYTES],
        }
    }

    /// Capture crash context from panic info.
    fn capture(&mut self, info: &PanicInfo) {
        *self = Self::empty();
        self.tsc = read_tsc();

        // Read current CPU registers
        let raw_regs = read_regs();

        // Capture stack (may fail if RSP is invalid)
        let stack_len = capture_stack_bytes(&mut self.stack, raw_regs.rsp);
        self.stack_len = stack_len as u16;
        if stack_len == 0 {
            self.flags |= FLAG_STACK_SKIPPED;
        }

        // Redact kernel pointers in stack
        redact_stack_words(&mut self.stack[..stack_len]);

        // Redact registers and store
        self.regs = redact_regs(raw_regs);
        self.stack_addr = redact_if_kernel_ptr(raw_regs.rsp);
        self.flags |= FLAG_REDACTED_PTRS;

        // Capture panic location
        if let Some(location) = info.location() {
            self.panic_line = location.line();
            self.panic_col = location.column();

            let file_bytes = location.file().as_bytes();
            let to_copy = file_bytes.len().min(self.panic_file.len());
            self.panic_file[..to_copy].copy_from_slice(&file_bytes[..to_copy]);
            self.panic_file_len = to_copy as u16;
            if to_copy != file_bytes.len() {
                self.flags |= FLAG_PANIC_FILE_TRUNC;
            }
        }

        // Capture panic message
        let mut msg = FixedBuf::new(&mut self.panic_msg);
        // PanicInfo::message() returns PanicMessage which implements Display
        let _ = fmt::write(&mut msg, format_args!("{}", info.message()));
        self.panic_msg_len = msg.len as u16;
        if msg.truncated {
            self.flags |= FLAG_PANIC_MSG_TRUNC;
        }

        // Redact kernel pointers that may have been formatted into the message.
        redact_ascii_hex_kernel_ptrs(&mut self.panic_msg[..self.panic_msg_len as usize]);
    }

    /// Serialize dump into a byte buffer.
    ///
    /// Returns the number of bytes written.
    fn serialize_into(&self, out: &mut [u8]) -> usize {
        let mut w = Writer::new(out);

        // Header
        w.bytes(&KDUMP_MAGIC);
        w.u16(self.version);
        w.u16(self.flags);
        w.u64(self.tsc);

        // Registers (19 x u64 = 152 bytes)
        w.u64(self.regs.rax);
        w.u64(self.regs.rbx);
        w.u64(self.regs.rcx);
        w.u64(self.regs.rdx);
        w.u64(self.regs.rsi);
        w.u64(self.regs.rdi);
        w.u64(self.regs.rbp);
        w.u64(self.regs.r8);
        w.u64(self.regs.r9);
        w.u64(self.regs.r10);
        w.u64(self.regs.r11);
        w.u64(self.regs.r12);
        w.u64(self.regs.r13);
        w.u64(self.regs.r14);
        w.u64(self.regs.r15);
        w.u64(self.regs.rip);
        w.u64(self.regs.rsp);
        w.u64(self.regs.rflags);
        w.u64(self.regs.cr3);

        // Panic location
        w.u16(self.panic_file_len);
        w.bytes(&self.panic_file[..self.panic_file_len as usize]);
        w.u32(self.panic_line);
        w.u32(self.panic_col);

        // Panic message
        w.u16(self.panic_msg_len);
        w.bytes(&self.panic_msg[..self.panic_msg_len as usize]);

        // Stack dump
        w.u64(self.stack_addr);
        w.u16(self.stack_len);
        w.bytes(&self.stack[..self.stack_len as usize]);

        w.pos
    }
}

// ============================================================================
// Global State (static, no heap)
// ============================================================================

/// Kdump capture state machine: 0=idle, 1=capturing, 2=captured
static KDUMP_STATE: AtomicU8 = AtomicU8::new(0);

/// Guard against double emission
static KDUMP_EMITTED: AtomicBool = AtomicBool::new(false);

/// Static storage for crash dump (no heap allocation)
static mut KDUMP_STORAGE: CrashDump = CrashDump::empty();

/// Immutable empty dump used as a safe fallback on cross-CPU contention.
/// Return this instead of KDUMP_STORAGE on timeout to avoid data race.
static KDUMP_EMPTY: CrashDump = CrashDump::empty();

/// Static buffer for serialized dump
static mut KDUMP_BUF: [u8; KDUMP_MAX_PLAINTEXT] = [0u8; KDUMP_MAX_PLAINTEXT];

// ============================================================================
// RFC 7748 X25519 + RFC 5869 HKDF-SHA256 (Pure Integer, No Heap, No FPU)
// ============================================================================

const KDUMP_HKDF_SALT: &[u8] = b"nilix-kdump-v2-salt";
const KDUMP_HKDF_INFO_PREFIX: &[u8] = b"nilix-kdump-v2-aead";

/// Field element modulo `2^255 - 19` in 5x51-bit limbs.
#[derive(Clone, Copy)]
struct Fe([u64; 5]);

impl Fe {
    const MASK51: u64 = (1u64 << 51) - 1;
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    #[inline]
    fn from_bytes(b: &[u8; 32]) -> Self {
        let l0 =
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) & Self::MASK51;
        let l1 = (u64::from_le_bytes([b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13]]) >> 3)
            & Self::MASK51;
        let l2 = (u64::from_le_bytes([b[12], b[13], b[14], b[15], b[16], b[17], b[18], b[19]])
            >> 6)
            & Self::MASK51;
        let l3 = (u64::from_le_bytes([b[19], b[20], b[21], b[22], b[23], b[24], b[25], b[26]])
            >> 1)
            & Self::MASK51;
        let l4 = (u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]])
            >> 12)
            & Self::MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    #[inline]
    fn reduce(mut self) -> Self {
        let c0 = self.0[0] >> 51;
        self.0[0] &= Self::MASK51;
        self.0[1] += c0;
        let c1 = self.0[1] >> 51;
        self.0[1] &= Self::MASK51;
        self.0[2] += c1;
        let c2 = self.0[2] >> 51;
        self.0[2] &= Self::MASK51;
        self.0[3] += c2;
        let c3 = self.0[3] >> 51;
        self.0[3] &= Self::MASK51;
        self.0[4] += c3;
        let c4 = self.0[4] >> 51;
        self.0[4] &= Self::MASK51;
        self.0[0] += c4 * 19;
        let c0b = self.0[0] >> 51;
        self.0[0] &= Self::MASK51;
        self.0[1] += c0b;
        self
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
        .reduce()
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        // Add 2 * (2^255 - 19) before subtracting so every limb stays positive.
        const TWO_P0: u64 = 0x000f_ffff_ffff_ffda;
        const TWO_PN: u64 = 0x000f_ffff_ffff_fffe;
        Self([
            (self.0[0] + TWO_P0) - rhs.0[0],
            (self.0[1] + TWO_PN) - rhs.0[1],
            (self.0[2] + TWO_PN) - rhs.0[2],
            (self.0[3] + TWO_PN) - rhs.0[3],
            (self.0[4] + TWO_PN) - rhs.0[4],
        ])
        .reduce()
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let b1_19 = (b[1] as u128) * 19;
        let b2_19 = (b[2] as u128) * 19;
        let b3_19 = (b[3] as u128) * 19;
        let b4_19 = (b[4] as u128) * 19;

        let t0 = (a[0] as u128) * (b[0] as u128)
            + (a[1] as u128) * b4_19
            + (a[2] as u128) * b3_19
            + (a[3] as u128) * b2_19
            + (a[4] as u128) * b1_19;
        let mut t1 = (a[0] as u128) * (b[1] as u128)
            + (a[1] as u128) * (b[0] as u128)
            + (a[2] as u128) * b4_19
            + (a[3] as u128) * b3_19
            + (a[4] as u128) * b2_19;
        let mut t2 = (a[0] as u128) * (b[2] as u128)
            + (a[1] as u128) * (b[1] as u128)
            + (a[2] as u128) * (b[0] as u128)
            + (a[3] as u128) * b4_19
            + (a[4] as u128) * b3_19;
        let mut t3 = (a[0] as u128) * (b[3] as u128)
            + (a[1] as u128) * (b[2] as u128)
            + (a[2] as u128) * (b[1] as u128)
            + (a[3] as u128) * (b[0] as u128)
            + (a[4] as u128) * b4_19;
        let mut t4 = (a[0] as u128) * (b[4] as u128)
            + (a[1] as u128) * (b[3] as u128)
            + (a[2] as u128) * (b[2] as u128)
            + (a[3] as u128) * (b[1] as u128)
            + (a[4] as u128) * (b[0] as u128);

        let mask = Self::MASK51 as u128;
        let mut r0 = (t0 & mask) as u64;
        t1 += t0 >> 51;
        let mut r1 = (t1 & mask) as u64;
        t2 += t1 >> 51;
        let r2 = (t2 & mask) as u64;
        t3 += t2 >> 51;
        let r3 = (t3 & mask) as u64;
        t4 += t3 >> 51;
        let r4 = (t4 & mask) as u64;
        let c = (t4 >> 51) as u64;

        r0 += c * 19;
        r1 += r0 >> 51;
        r0 &= Self::MASK51;
        Self([r0, r1, r2, r3, r4])
    }

    #[inline]
    fn sq(self) -> Self {
        self.mul(self)
    }

    #[inline]
    fn pow2k(mut self, k: u32) -> Self {
        for _ in 0..k {
            self = self.sq();
        }
        self
    }

    #[inline]
    fn mul_a24(self) -> Self {
        const A24: u128 = 121_665;
        let t0 = (self.0[0] as u128) * A24;
        let mut t1 = (self.0[1] as u128) * A24;
        let mut t2 = (self.0[2] as u128) * A24;
        let mut t3 = (self.0[3] as u128) * A24;
        let mut t4 = (self.0[4] as u128) * A24;

        let mask = Self::MASK51 as u128;
        let mut r0 = (t0 & mask) as u64;
        t1 += t0 >> 51;
        let mut r1 = (t1 & mask) as u64;
        t2 += t1 >> 51;
        let r2 = (t2 & mask) as u64;
        t3 += t2 >> 51;
        let r3 = (t3 & mask) as u64;
        t4 += t3 >> 51;
        let r4 = (t4 & mask) as u64;
        let c = (t4 >> 51) as u64;

        r0 += c * 19;
        r1 += r0 >> 51;
        r0 &= Self::MASK51;
        Self([r0, r1, r2, r3, r4])
    }

    fn invert(self) -> Self {
        // Computes self^(2^255 - 21) mod (2^255 - 19).
        let z2 = self.sq();
        let z9 = z2.pow2k(2).mul(self);
        let z11 = z9.mul(z2);
        let t0 = z11.sq().mul(z9); // 2^5 - 1
        let t1 = t0.pow2k(5).mul(t0); // 2^10 - 1
        let t2 = t1.pow2k(10).mul(t1); // 2^20 - 1
        let t3 = t2.pow2k(20).mul(t2); // 2^40 - 1
        let t4 = t3.pow2k(10).mul(t1); // 2^50 - 1
        let t5 = t4.pow2k(50).mul(t4); // 2^100 - 1
        let t6 = t5.pow2k(100).mul(t5); // 2^200 - 1
        let t7 = t6.pow2k(50).mul(t4); // 2^250 - 1
        t7.pow2k(5).mul(z11)
    }

    #[inline]
    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let diff = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= diff;
            b.0[i] ^= diff;
        }
    }

    fn to_bytes(self) -> [u8; 32] {
        let r = self.reduce().reduce();
        let mut t = r.0;

        // Canonical reduction mod (2^255 - 19).
        let mut q = (t[0] + 19) >> 51;
        q = (t[1] + q) >> 51;
        q = (t[2] + q) >> 51;
        q = (t[3] + q) >> 51;
        q = (t[4] + q) >> 51;

        t[0] += 19 * q;
        let c0 = t[0] >> 51;
        t[0] &= Self::MASK51;
        t[1] += c0;
        let c1 = t[1] >> 51;
        t[1] &= Self::MASK51;
        t[2] += c1;
        let c2 = t[2] >> 51;
        t[2] &= Self::MASK51;
        t[3] += c2;
        let c3 = t[3] >> 51;
        t[3] &= Self::MASK51;
        t[4] += c3;
        t[4] &= Self::MASK51;

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&(t[0] | (t[1] << 51)).to_le_bytes());
        out[8..16].copy_from_slice(&((t[1] >> 13) | (t[2] << 38)).to_le_bytes());
        out[16..24].copy_from_slice(&((t[2] >> 26) | (t[3] << 25)).to_le_bytes());
        out[24..32].copy_from_slice(&((t[3] >> 39) | (t[4] << 12)).to_le_bytes());
        out
    }
}

/// Constant-time RFC 7748 X25519 scalar multiplication.
pub fn x25519(mut scalar: [u8; 32], u_bytes: [u8; 32]) -> [u8; 32] {
    scalar[0] &= 248;
    scalar[31] &= 127;
    scalar[31] |= 64;

    let x_1 = Fe::from_bytes(&u_bytes);
    let mut x_2 = Fe::ONE;
    let mut z_2 = Fe::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe::ONE;
    let mut swap: u64 = 0;

    for t in (0..255).rev() {
        let k_t = ((scalar[t >> 3] >> (t & 7)) & 1) as u64;
        swap ^= k_t;
        Fe::cswap(swap, &mut x_2, &mut x_3);
        Fe::cswap(swap, &mut z_2, &mut z_3);
        swap = k_t;

        let a = x_2.add(z_2);
        let aa = a.sq();
        let b = x_2.sub(z_2);
        let bb = b.sq();
        let e = aa.sub(bb);
        let c = x_3.add(z_3);
        let d = x_3.sub(z_3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x_3 = da.add(cb).sq();
        z_3 = x_1.mul(da.sub(cb).sq());
        x_2 = aa.mul(bb);
        z_2 = e.mul(aa.add(e.mul_a24()));
    }

    Fe::cswap(swap, &mut x_2, &mut x_3);
    Fe::cswap(swap, &mut z_2, &mut z_3);
    secure_bzero(&mut scalar);

    x_2.mul(z_2.invert()).to_bytes()
}

/// Compute X25519 public key `x25519(scalar, 9)`.
pub fn x25519_basepoint(scalar: [u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519(scalar, base)
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let mut inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    let out = outer.finalize();

    secure_bzero(&mut k_block);
    secure_bzero(&mut ipad);
    secure_bzero(&mut opad);
    secure_bzero(&mut inner_hash);
    out
}

/// Derive the 32-byte ChaCha20-Poly1305 dump key via HKDF-SHA256, binding both
/// ephemeral and recipient public keys into the info transcript.
fn derive_kdump_aead_key(
    shared: &[u8; 32],
    eph_pub: &[u8; 32],
    recipient_pub: &[u8; 32],
) -> [u8; 32] {
    let mut prk = hmac_sha256(KDUMP_HKDF_SALT, shared);
    let mut info = [0u8; KDUMP_HKDF_INFO_PREFIX.len() + 32 + 32 + 1];
    let mut pos = 0usize;
    info[pos..pos + KDUMP_HKDF_INFO_PREFIX.len()].copy_from_slice(KDUMP_HKDF_INFO_PREFIX);
    pos += KDUMP_HKDF_INFO_PREFIX.len();
    info[pos..pos + 32].copy_from_slice(eph_pub);
    pos += 32;
    info[pos..pos + 32].copy_from_slice(recipient_pub);
    pos += 32;
    info[pos] = 0x01; // HKDF-Expand block 1

    let key = hmac_sha256(&prk, &info);
    secure_bzero(&mut prk);
    key
}

// ============================================================================
// Boot-Time Pre-Derived Key Bundle (Excluded From CrashDump)
// ============================================================================

/// Pre-derived kdump key bundle populated at boot once CSPRNG is ready.
/// Stored in its own static outside `KDUMP_STORAGE` / `CrashDump` and scrubbed
/// immediately when consumed by `emit_encrypted_dump`.
struct KdumpKeyBundle {
    eph_pub: [u8; 32],
    aead_key: [u8; 32],
}

impl KdumpKeyBundle {
    const fn empty() -> Self {
        Self {
            eph_pub: [0u8; 32],
            aead_key: [0u8; 32],
        }
    }
}

/// Key bundle state machine:
/// 0 = uninitialized / disabled, 1 = initializing, 2 = ready, 3 = consumed/scrubbed
static KDUMP_KEY_STATE: AtomicU8 = AtomicU8::new(0);
static mut KDUMP_KEY_BUNDLE: KdumpKeyBundle = KdumpKeyBundle::empty();

/// Parse a 64-character hex-encoded 32-byte X25519 public key without heap.
pub fn parse_hex_pubkey_32(hex: &str) -> Option<[u8; 32]> {
    let trimmed = hex.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let hex_val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_val(bytes[i * 2])?;
        let lo = hex_val(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    if crypto::ct_eq(&out, &[0u8; 32]) {
        return None;
    }
    Some(out)
}

fn init_recipient_pubkey_with_ephemeral(recipient_pub: [u8; 32], eph_priv: &mut [u8; 32]) -> bool {
    // RFC 7748 §5: canonically reduce the u-coordinate modulo 2^255 - 19
    // (clearing bit 255 and reducing values >= p) before zero-check, X25519,
    // and HKDF context binding so non-canonical inputs (e.g. p + 9) derive the
    // exact same AEAD key as external canonicalizing decryptors.
    let recipient_pub = Fe::from_bytes(&recipient_pub).to_bytes();
    if crypto::ct_eq(&recipient_pub, &[0u8; 32]) || KDUMP_EMITTED.load(Ordering::SeqCst) {
        secure_bzero(eph_priv);
        return false;
    }
    if KDUMP_KEY_STATE
        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        secure_bzero(eph_priv);
        return false;
    }

    let eph_pub = x25519_basepoint(*eph_priv);
    let mut shared = x25519(*eph_priv, recipient_pub);
    secure_bzero(eph_priv);

    if crypto::ct_eq(&shared, &[0u8; 32]) {
        secure_bzero(&mut shared);
        KDUMP_KEY_STATE.store(0, Ordering::Release);
        return false;
    }

    let mut aead_key = derive_kdump_aead_key(&shared, &eph_pub, &recipient_pub);
    secure_bzero(&mut shared);

    unsafe {
        let bundle = &mut *core::ptr::addr_of_mut!(KDUMP_KEY_BUNDLE);
        bundle.eph_pub = eph_pub;
        bundle.aead_key = aead_key;
    }
    secure_bzero(&mut aead_key);
    KDUMP_KEY_STATE.store(2, Ordering::SeqCst);
    // Dekker-paired with `KDUMP_EMITTED.swap(true, SeqCst)` + `take_and_scrub_key_bundle`:
    // if a concurrent emission already consumed `KDUMP_EMITTED` while we were
    // initializing, immediately scrub the bundle so no armed key lingers.
    if KDUMP_EMITTED.load(Ordering::SeqCst) {
        scrub_key_bundle_if_ready();
        return false;
    }
    true
}

/// Pre-derive the ephemeral X25519 + HKDF-SHA256 kdump AEAD key at boot against
/// `recipient_pub`. The ephemeral private key is zeroed immediately before
/// returning, so panic context performs only symmetric AEAD with no asymmetric
/// math and no unrecoverable random key generation.
pub fn init_recipient_pubkey(recipient_pub: [u8; 32]) -> bool {
    let mut eph_priv = [0u8; 32];
    if try_fill_random(&mut eph_priv).is_err() {
        secure_bzero(&mut eph_priv);
        return false;
    }
    init_recipient_pubkey_with_ephemeral(recipient_pub, &mut eph_priv)
}

/// Provision the kdump recipient X25519 public key from either the kernel
/// command line (`kdump_pubkey=<64-hex>`) or compile-time
/// `NILIX_KDUMP_RECIPIENT_PUBKEY`.
///
/// Returns `true` if encrypted kdump is armed, or `false` if no valid recipient
/// key was provisioned (in which case `emit_encrypted_dump` reports kdump
/// disabled rather than emitting an undecryptable dump).
pub fn init_from_cmdline_or_build(cmdline: Option<&str>) -> bool {
    if let Some(cmd) = cmdline {
        for tok in cmd.split_ascii_whitespace() {
            if let Some(hex) = tok.strip_prefix("kdump_pubkey=") {
                if let Some(pk) = parse_hex_pubkey_32(hex) {
                    return init_recipient_pubkey(pk);
                }
                return false;
            }
        }
    }
    if let Some(hex) = option_env!("NILIX_KDUMP_RECIPIENT_PUBKEY") {
        if let Some(pk) = parse_hex_pubkey_32(hex) {
            return init_recipient_pubkey(pk);
        }
    }
    false
}

/// Check whether a pre-derived encrypted kdump key is armed and ready.
pub fn is_kdump_key_ready() -> bool {
    KDUMP_KEY_STATE.load(Ordering::Acquire) == 2
}

/// Atomically take and scrub the pre-derived `(eph_pub, aead_key)` bundle so
/// the symmetric key cannot linger in memory after emission or suppression.
fn take_and_scrub_key_bundle() -> Option<([u8; 32], [u8; 32])> {
    if KDUMP_KEY_STATE
        .compare_exchange(2, 3, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return None;
    }
    let (eph_pub, aead_key) = unsafe {
        let bundle = &mut *core::ptr::addr_of_mut!(KDUMP_KEY_BUNDLE);
        let epk = bundle.eph_pub;
        let key = bundle.aead_key;
        secure_bzero(&mut bundle.eph_pub);
        secure_bzero(&mut bundle.aead_key);
        (epk, key)
    };
    Some((eph_pub, aead_key))
}

fn scrub_key_bundle_if_ready() {
    if let Some((mut epk, mut key)) = take_and_scrub_key_bundle() {
        secure_bzero(&mut epk);
        secure_bzero(&mut key);
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Capture crash context from a panic.
///
/// This function is safe to call multiple times (from different CPUs);
/// only the first caller actually captures the dump.
///
/// # Safety
///
/// Must be called with interrupts disabled (cli).
pub fn capture_crash_context(info: &PanicInfo) -> &'static CrashDump {
    let state = KDUMP_STATE.load(Ordering::Acquire);
    if state == 2 {
        // Already captured - return existing dump
        // Use raw pointer to avoid `static mut` reference UB.
        return unsafe { &*core::ptr::addr_of!(KDUMP_STORAGE) };
    }
    if state >= 3 {
        // Storage has already been scrubbed after emission; never hand out a
        // reference to scrubbed/mutated static storage.
        return &KDUMP_EMPTY;
    }

    // Try to be the capturing CPU
    if KDUMP_STATE
        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        // We are the capturing CPU
        // Use raw mut pointer to avoid `static mut` reference UB.
        unsafe {
            (*core::ptr::addr_of_mut!(KDUMP_STORAGE)).capture(info);
        }
        KDUMP_STATE.store(2, Ordering::Release);
        unsafe { &*core::ptr::addr_of!(KDUMP_STORAGE) }
    } else {
        // Another CPU is capturing - spin briefly until capture completes.
        for _ in 0..10_000 {
            if KDUMP_STATE.load(Ordering::Acquire) == 2 {
                // Only return KDUMP_STORAGE after confirmed complete.
                // Use raw pointer to avoid `static mut` reference UB.
                return unsafe { &*core::ptr::addr_of!(KDUMP_STORAGE) };
            }
            core::hint::spin_loop();
        }
        // Timed out - return immutable empty dump to avoid racing KDUMP_STORAGE.
        &KDUMP_EMPTY
    }
}

/// Emit the encrypted crash dump over serial.
///
/// Only emits once per boot. Subsequent calls are no-ops.
///
/// # Output (v=2)
///
/// Writes to serial port 0x3F8 in the format:
/// ```text
/// --BEGIN ZOS-KDUMP--
/// v=2 enc=x25519-chacha20poly1305 epk=<64-hex> nonce=<24-hex> tag=<32-hex> len=<bytes>
/// <base64-encoded ciphertext>
/// --END ZOS-KDUMP--
/// ```
///
/// If no recipient public key was provisioned at boot or build time, emits a
/// clear disabled notice (`[kdump] kdump disabled: no recipient key provisioned`)
/// and skips emission rather than generating an unrecoverable random key.
pub fn emit_encrypted_dump(dump: &CrashDump) {
    emit_encrypted_dump_to_sink(dump, None, |bytes| {
        for &b in bytes {
            serial_write_byte(b);
        }
    });
}

fn emit_encrypted_dump_to_sink<F: FnMut(&[u8])>(
    dump: &CrashDump,
    explicit_nonce: Option<[u8; 12]>,
    mut sink: F,
) {
    // Check if dump is essentially empty BEFORE consuming emit-once flag.
    let is_empty_dump = dump.tsc == 0 && dump.panic_msg_len == 0 && dump.stack_len == 0;
    if is_empty_dump {
        return;
    }

    // Only emit once - this must be BEFORE any buffer operations to maintain
    // concurrency safety on KDUMP_BUF (single writer guarantee).
    if KDUMP_EMITTED.swap(true, Ordering::SeqCst) {
        return;
    }

    // Use raw mut pointer to avoid `static mut` reference UB.
    let out = unsafe { &mut *core::ptr::addr_of_mut!(KDUMP_BUF) };
    let len = dump.serialize_into(out);
    if len == 0 {
        scrub_key_bundle_if_ready();
        scrub_kdump_storage_if_captured();
        return;
    }

    // Fail closed when no recipient public key was provisioned at boot/build.
    let Some((mut eph_pub, mut aead_key)) = take_and_scrub_key_bundle() else {
        secure_bzero(&mut out[..len]);
        scrub_kdump_storage_if_captured();
        sink(b"\n[kdump] kdump disabled: no recipient key provisioned\n");
        return;
    };

    // Suppress dump in FIPS mode (ChaCha20-Poly1305 is not FIPS-approved).
    match fips_state() {
        FipsState::Enabled => {
            sink(b"\n[kdump] FIPS mode active - ChaCha20-Poly1305 not permitted\n");
            sink(b"[kdump] Crash dump suppressed for FIPS compliance\n");
            secure_bzero(&mut eph_pub);
            secure_bzero(&mut aead_key);
            secure_bzero(&mut out[..len]);
            scrub_kdump_storage_if_captured();
            return;
        }
        FipsState::Failed => {
            sink(b"\n[kdump] FIPS state corrupted/failed - dump suppressed\n");
            secure_bzero(&mut eph_pub);
            secure_bzero(&mut aead_key);
            secure_bzero(&mut out[..len]);
            scrub_kdump_storage_if_captured();
            return;
        }
        FipsState::Disabled => {}
    }

    // Generate a fresh 96-bit nonce in a single RNG call (or use test nonce).
    let mut nonce = match explicit_nonce {
        Some(n) => n,
        None => {
            let mut n = [0u8; 12];
            if try_fill_random(&mut n).is_err() {
                secure_bzero(&mut n);
                secure_bzero(&mut eph_pub);
                secure_bzero(&mut aead_key);
                secure_bzero(&mut out[..len]);
                scrub_kdump_storage_if_captured();
                sink(b"\n[kdump] Encryption failed - dump suppressed for security\n");
                return;
            }
            n
        }
    };

    // Build AAD binding version, algorithm, ephemeral public key, nonce, and length.
    let mut aad_buf = [0u8; 192];
    let aad_len = format_kdump_aad(&mut aad_buf, &eph_pub, &nonce, len as u32);

    // Seal dump in-place with RFC 8439 ChaCha20-Poly1305 (enforces FIPS gate).
    let mut tag =
        match chacha20_poly1305_seal(aead_key, nonce, &aad_buf[..aad_len], &mut out[..len]) {
            Ok(t) => t,
            Err(_) => {
                secure_bzero(&mut nonce);
                secure_bzero(&mut eph_pub);
                secure_bzero(&mut aead_key);
                secure_bzero(&mut out[..len]);
                scrub_kdump_storage_if_captured();
                sink(b"\n[kdump] Encryption unavailable (FIPS) - dump suppressed for security\n");
                return;
            }
        };
    secure_bzero(&mut aead_key);

    // Emit authenticated v=2 header + base64 ciphertext.
    sink(b"\n--BEGIN ZOS-KDUMP--\n");
    sink(b"v=2 enc=x25519-chacha20poly1305 epk=");
    emit_hex_to_sink(&eph_pub, &mut sink);
    sink(b" nonce=");
    emit_hex_to_sink(&nonce, &mut sink);
    sink(b" tag=");
    emit_hex_to_sink(&tag, &mut sink);
    sink(b" len=");
    emit_dec_u32_to_sink(len as u32, &mut sink);
    sink(b"\n");

    emit_base64_to_sink(&out[..len], &mut sink);
    sink(b"--END ZOS-KDUMP--\n");

    // Scrub all sensitive material.
    secure_bzero(&mut tag);
    secure_bzero(&mut nonce);
    secure_bzero(&mut eph_pub);
    secure_bzero(&mut out[..len]);
    scrub_kdump_storage_if_captured();
}

fn format_kdump_aad(buf: &mut [u8], eph_pub: &[u8; 32], nonce: &[u8; 12], len: u32) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut w = FixedBuf::new(buf);
    let _ = fmt::Write::write_str(&mut w, "v=2 enc=x25519-chacha20poly1305 epk=");
    for &b in eph_pub {
        let pair = [HEX[(b >> 4) as usize], HEX[(b & 0x0f) as usize]];
        if let Ok(s) = core::str::from_utf8(&pair) {
            let _ = fmt::Write::write_str(&mut w, s);
        }
    }
    let _ = fmt::Write::write_str(&mut w, " nonce=");
    for &b in nonce {
        let pair = [HEX[(b >> 4) as usize], HEX[(b & 0x0f) as usize]];
        if let Ok(s) = core::str::from_utf8(&pair) {
            let _ = fmt::Write::write_str(&mut w, s);
        }
    }
    let _ = fmt::write(&mut w, format_args!(" len={}", len));
    w.len
}

fn emit_hex_to_sink<F: FnMut(&[u8])>(bytes: &[u8], sink: &mut F) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        let pair = [HEX[(b >> 4) as usize], HEX[(b & 0x0f) as usize]];
        sink(&pair);
    }
}

fn emit_dec_u32_to_sink<F: FnMut(&[u8])>(mut n: u32, sink: &mut F) {
    let mut buf = [0u8; 10];
    let mut i = 0usize;
    loop {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        i += 1;
        if n == 0 {
            break;
        }
    }
    while i > 0 {
        i -= 1;
        sink(&buf[i..i + 1]);
    }
}

fn emit_base64_to_sink<F: FnMut(&[u8])>(data: &[u8], sink: &mut F) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut col = 0usize;
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let b0 = data[i];
        let b1 = data[i + 1];
        let b2 = data[i + 2];
        i += 3;
        let out = [
            TABLE[(b0 >> 2) as usize],
            TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize],
            TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize],
            TABLE[(b2 & 0x3f) as usize],
        ];
        for ch in out {
            sink(&[ch]);
            col += 1;
            if col == BASE64_LINE {
                sink(b"\n");
                col = 0;
            }
        }
    }
    let rem = data.len() - i;
    if rem == 1 {
        let b0 = data[i];
        let out = [
            TABLE[(b0 >> 2) as usize],
            TABLE[((b0 & 0x03) << 4) as usize],
            b'=',
            b'=',
        ];
        for ch in out {
            sink(&[ch]);
            col += 1;
            if col == BASE64_LINE {
                sink(b"\n");
                col = 0;
            }
        }
    } else if rem == 2 {
        let b0 = data[i];
        let b1 = data[i + 1];
        let out = [
            TABLE[(b0 >> 2) as usize],
            TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize],
            TABLE[((b1 & 0x0f) << 2) as usize],
            b'=',
        ];
        for ch in out {
            sink(&[ch]);
            col += 1;
            if col == BASE64_LINE {
                sink(b"\n");
                col = 0;
            }
        }
    }
    if col != 0 {
        sink(b"\n");
    }
}

// ============================================================================
// Fixed-size Write Buffer (no heap)
// ============================================================================

struct FixedBuf<'a> {
    buf: &'a mut [u8],
    len: usize,
    truncated: bool,
}

impl<'a> FixedBuf<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            len: 0,
            truncated: false,
        }
    }
}

impl fmt::Write for FixedBuf<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let remaining = self.buf.len().saturating_sub(self.len);
        let to_copy = remaining.min(bytes.len());
        if to_copy < bytes.len() {
            self.truncated = true;
        }
        if to_copy != 0 {
            self.buf[self.len..self.len + to_copy].copy_from_slice(&bytes[..to_copy]);
            self.len += to_copy;
        }
        Ok(())
    }
}

// ============================================================================
// Binary Serialization Writer
// ============================================================================

struct Writer<'a> {
    out: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    fn new(out: &'a mut [u8]) -> Self {
        Self { out, pos: 0 }
    }

    fn bytes(&mut self, bytes: &[u8]) {
        let remaining = self.out.len().saturating_sub(self.pos);
        let to_copy = remaining.min(bytes.len());
        if to_copy != 0 {
            self.out[self.pos..self.pos + to_copy].copy_from_slice(&bytes[..to_copy]);
            self.pos += to_copy;
        }
    }

    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

// ============================================================================
// CPU State Reading (x86_64)
// ============================================================================

#[cfg(target_arch = "x86_64")]
fn read_regs() -> CpuRegs {
    let mut regs = CpuRegs::zeroed();
    unsafe {
        asm!("mov {0}, rax", out(reg) regs.rax, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rbx", out(reg) regs.rbx, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rcx", out(reg) regs.rcx, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rdx", out(reg) regs.rdx, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rsi", out(reg) regs.rsi, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rdi", out(reg) regs.rdi, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rbp", out(reg) regs.rbp, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r8", out(reg) regs.r8, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r9", out(reg) regs.r9, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r10", out(reg) regs.r10, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r11", out(reg) regs.r11, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r12", out(reg) regs.r12, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r13", out(reg) regs.r13, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r14", out(reg) regs.r14, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, r15", out(reg) regs.r15, options(nomem, nostack, preserves_flags));

        asm!("lea {0}, [rip]", out(reg) regs.rip, options(nomem, nostack, preserves_flags));
        asm!("mov {0}, rsp", out(reg) regs.rsp, options(nomem, nostack, preserves_flags));
        asm!("pushfq", "pop {0}", out(reg) regs.rflags);
        asm!("mov {0}, cr3", out(reg) regs.cr3, options(nomem, nostack, preserves_flags));
    }
    regs
}

#[cfg(not(target_arch = "x86_64"))]
fn read_regs() -> CpuRegs {
    CpuRegs::zeroed()
}

/// Read TSC (Time Stamp Counter) for precise timing.
#[inline]
fn read_tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let low: u32;
        let high: u32;
        unsafe {
            asm!(
                "rdtsc",
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags)
            );
        }
        ((high as u64) << 32) | (low as u64)
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

// ============================================================================
// Stack Capture
// ============================================================================

/// Walk the active CR3 page table (via direct physical map `0xffff_8880_0000_0000`)
/// to verify that `vaddr` is backed by a PRESENT mapping before dereferencing it
/// in panic context (prevents `#PF` -> double/triple-fault on stack-overflow guard pages).
#[cfg(all(target_os = "none", target_arch = "x86_64"))]
fn is_kernel_vaddr_mapped_present(vaddr: u64) -> bool {
    const DIRECT_MAP_BASE: u64 = 0xffff_8880_0000_0000;
    const DIRECT_MAP_LIMIT: u64 = 64 * 1024 * 1024 * 1024; // 64 GiB conservative bound
    const PTE_PRESENT: u64 = 1 << 0;
    const PTE_HUGE: u64 = 1 << 7;
    const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;

    let cr3: u64;
    unsafe {
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
    }
    let mut table_phys = cr3 & PTE_ADDR_MASK;
    if table_phys == 0 || table_phys >= DIRECT_MAP_LIMIT {
        return false;
    }

    let indices = [
        ((vaddr >> 39) & 0x1ff) as usize,
        ((vaddr >> 30) & 0x1ff) as usize,
        ((vaddr >> 21) & 0x1ff) as usize,
        ((vaddr >> 12) & 0x1ff) as usize,
    ];

    for (level, &idx) in indices.iter().enumerate() {
        let entry_va = DIRECT_MAP_BASE.wrapping_add(table_phys) + (idx as u64) * 8;
        let entry = unsafe { core::ptr::read_volatile(entry_va as *const u64) };
        if (entry & PTE_PRESENT) == 0 {
            return false;
        }
        // 1 GiB (level 1) or 2 MiB (level 2) huge page leaf.
        if (level == 1 || level == 2) && (entry & PTE_HUGE) != 0 {
            return true;
        }
        if level == 3 {
            return true;
        }
        table_phys = entry & PTE_ADDR_MASK;
        if table_phys == 0 || table_phys >= DIRECT_MAP_LIMIT {
            return false;
        }
    }
    false
}

#[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
fn is_kernel_vaddr_mapped_present(_vaddr: u64) -> bool {
    true
}

/// Capture stack bytes from the given RSP.
///
/// Requires a high-half kernel address (`is_kernel_address`), aligns up to an
/// 8-byte boundary so `redact_stack_words` (`chunks_exact_mut(8)`) never misses
/// straddling kernel pointers, verifies the page is mapped in CR3 (guard-page
/// safe), and never crosses a 4 KiB page boundary.
fn capture_stack_bytes(dst: &mut [u8], rsp: u64) -> usize {
    if rsp == 0 || !is_kernel_address(rsp) {
        return 0;
    }

    const PAGE_SIZE: usize = 4096;
    let Some(aligned_rsp) = rsp.checked_add(7).map(|v| v & !7) else {
        return 0;
    };
    // Stay within the original 4 KiB page (do not cross into an adjacent guard page).
    if (aligned_rsp & !0xFFF) != (rsp & !0xFFF) {
        return 0;
    }
    if !is_kernel_vaddr_mapped_present(aligned_rsp) {
        return 0;
    }

    let page_off = (aligned_rsp as usize) & (PAGE_SIZE - 1);
    let to_read = (dst.len().min(PAGE_SIZE - page_off)) & !7;
    if to_read == 0 {
        return 0;
    }

    let src = aligned_rsp as *const u8;
    for (i, b) in dst.iter_mut().take(to_read).enumerate() {
        // Use volatile read to prevent optimization
        *b = unsafe { core::ptr::read_volatile(src.add(i)) };
    }
    to_read
}

// ============================================================================
// Pointer Redaction
// ============================================================================

/// Recognizable sentinel substituted for kernel pointers whenever the
/// kptr secret is still TSC-weak. A hash under a weak/guessable secret is
/// potentially invertible (splitmix64 is bijective; a known-plaintext pair can
/// recover the secret), so exporting it into the dump would leak KASLR layout.
/// A constant carries no pointer identity at all. Non-canonical on purpose so
/// dump analysis can never mistake it for a live kernel address.
const KDUMP_WEAK_SEED_SENTINEL: u64 = 0x5eed_dead_0000_0000;

/// Pure decision core for the kdump export redaction — testable without
/// touching the global seeding state.
#[inline]
fn redacted_word_for(val: u64, strongly_seeded: bool) -> u64 {
    if strongly_seeded {
        KptrGuard::from_addr(val).obfuscated_value()
    } else {
        KDUMP_WEAK_SEED_SENTINEL
    }
}

/// Single owner for every kernel-pointer export into the dump.
/// Strong seed ⇒ obfuscated hash (correlatable for offline dedup, not
/// invertible); weak seed ⇒ constant sentinel (leaks nothing).
#[inline]
fn redact_kernel_word(val: u64) -> u64 {
    redacted_word_for(val, kptr_strongly_seeded())
}

/// S-5 boot self-test: pin the redaction decision core.
///
/// Asserts on the PURE predicate (`redacted_word_for`), not the global state,
/// so it is deterministic regardless of whether the boot reseed succeeded:
/// (a) weak seed ⇒ the constant sentinel, independent of the input pointer
///     (two distinct pointers must collapse to the identical constant);
/// (b) strong seed ⇒ exactly the KptrGuard obfuscated hash (delegation), and
///     never the raw pointer value for a kernel address.
pub fn run_kdump_redaction_self_test() {
    const PTR_A: u64 = 0xffff_8000_0000_1000;
    const PTR_B: u64 = 0xffff_8000_1234_5000;

    assert_eq!(
        redacted_word_for(PTR_A, false),
        KDUMP_WEAK_SEED_SENTINEL,
        "S-5: weak-seed redaction must be the constant sentinel"
    );
    assert_eq!(
        redacted_word_for(PTR_B, false),
        KDUMP_WEAK_SEED_SENTINEL,
        "S-5: weak-seed redaction must not depend on the pointer value"
    );
    assert_eq!(
        redacted_word_for(PTR_A, true),
        KptrGuard::from_addr(PTR_A).obfuscated_value(),
        "S-5: strong-seed redaction must delegate to the kptr hash"
    );
}

/// Redact all kernel pointers in registers.
fn redact_regs(mut regs: CpuRegs) -> CpuRegs {
    regs.rax = redact_if_kernel_ptr(regs.rax);
    regs.rbx = redact_if_kernel_ptr(regs.rbx);
    regs.rcx = redact_if_kernel_ptr(regs.rcx);
    regs.rdx = redact_if_kernel_ptr(regs.rdx);
    regs.rsi = redact_if_kernel_ptr(regs.rsi);
    regs.rdi = redact_if_kernel_ptr(regs.rdi);
    regs.rbp = redact_if_kernel_ptr(regs.rbp);
    regs.r8 = redact_if_kernel_ptr(regs.r8);
    regs.r9 = redact_if_kernel_ptr(regs.r9);
    regs.r10 = redact_if_kernel_ptr(regs.r10);
    regs.r11 = redact_if_kernel_ptr(regs.r11);
    regs.r12 = redact_if_kernel_ptr(regs.r12);
    regs.r13 = redact_if_kernel_ptr(regs.r13);
    regs.r14 = redact_if_kernel_ptr(regs.r14);
    regs.r15 = redact_if_kernel_ptr(regs.r15);
    regs.rip = redact_if_kernel_ptr(regs.rip);
    regs.rsp = redact_if_kernel_ptr(regs.rsp);

    // CR3 is always sensitive - always redact
    regs.cr3 = redact_kernel_word(regs.cr3);
    regs
}

/// Redact kernel pointer words in stack dump.
fn redact_stack_words(stack: &mut [u8]) {
    for chunk in stack.chunks_exact_mut(8) {
        let mut word_bytes = [0u8; 8];
        word_bytes.copy_from_slice(chunk);
        let word = u64::from_le_bytes(word_bytes);
        if is_kernel_address(word) {
            let redacted = redact_kernel_word(word);
            chunk.copy_from_slice(&redacted.to_le_bytes());
        }
    }
}

/// Redact kernel pointers that appear as ASCII hex literals in a buffer.
///
/// Best-effort heuristic to redact pointers that may have been
/// formatted into panic messages. Scans for `0x`/`0X` followed by 16 hex
/// digits and obfuscates values that look like kernel virtual addresses.
fn redact_ascii_hex_kernel_ptrs(buf: &mut [u8]) {
    let mut i = 0usize;
    while i + 18 <= buf.len() {
        if buf[i] == b'0' && (buf[i + 1] == b'x' || buf[i + 1] == b'X') {
            if let Some(val) = parse_hex_u64_16(&buf[i + 2..i + 18]) {
                if is_kernel_address(val) {
                    let redacted = redact_kernel_word(val);
                    write_hex_u64_16(&mut buf[i + 2..i + 18], redacted);
                    i += 18;
                    continue;
                }
            }
        }
        i += 1;
    }
}

/// Parse 16 hex digits into a u64.
fn parse_hex_u64_16(hex: &[u8]) -> Option<u64> {
    if hex.len() != 16 {
        return None;
    }

    let mut v: u64 = 0;
    for &b in hex {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u64,
            b'a'..=b'f' => (b - b'a' + 10) as u64,
            b'A'..=b'F' => (b - b'A' + 10) as u64,
            _ => return None,
        };
        v = (v << 4) | digit;
    }
    Some(v)
}

/// Write a u64 as 16 lowercase hex digits.
fn write_hex_u64_16(out: &mut [u8], v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    if out.len() < 16 {
        return;
    }
    for i in 0..16 {
        let shift = 60 - (i * 4);
        out[i] = HEX[((v >> shift) & 0xF) as usize];
    }
}

#[inline]
fn is_kernel_address(addr: u64) -> bool {
    addr >= 0xFFFF_8000_0000_0000
}

#[inline]
fn is_canonical_address(addr: u64) -> bool {
    let sign = (addr >> 47) & 1;
    let top = addr >> 48;
    if sign == 0 {
        top == 0
    } else {
        top == 0xFFFF
    }
}

#[inline]
fn redact_if_kernel_ptr(val: u64) -> u64 {
    if is_kernel_address(val) {
        redact_kernel_word(val)
    } else {
        val
    }
}

// ============================================================================
// Base64 Output
// ============================================================================

/// Emit data as base64 over serial.
fn emit_base64(data: &[u8]) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut col = 0usize;

    let mut i = 0usize;
    while i + 3 <= data.len() {
        let b0 = data[i];
        let b1 = data[i + 1];
        let b2 = data[i + 2];
        i += 3;

        let out0 = TABLE[(b0 >> 2) as usize];
        let out1 = TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize];
        let out2 = TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize];
        let out3 = TABLE[(b2 & 0x3f) as usize];

        for ch in [out0, out1, out2, out3] {
            serial_write_byte(ch);
            col += 1;
            if col == BASE64_LINE {
                serial_write_byte(b'\n');
                col = 0;
            }
        }
    }

    // Handle remaining bytes
    let rem = data.len() - i;
    if rem == 1 {
        let b0 = data[i];
        let out0 = TABLE[(b0 >> 2) as usize];
        let out1 = TABLE[((b0 & 0x03) << 4) as usize];
        for ch in [out0, out1, b'=', b'='] {
            serial_write_byte(ch);
            col += 1;
            if col == BASE64_LINE {
                serial_write_byte(b'\n');
                col = 0;
            }
        }
    } else if rem == 2 {
        let b0 = data[i];
        let b1 = data[i + 1];
        let out0 = TABLE[(b0 >> 2) as usize];
        let out1 = TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize];
        let out2 = TABLE[((b1 & 0x0f) << 2) as usize];
        for ch in [out0, out1, out2, b'='] {
            serial_write_byte(ch);
            col += 1;
            if col == BASE64_LINE {
                serial_write_byte(b'\n');
                col = 0;
            }
        }
    }

    if col != 0 {
        serial_write_byte(b'\n');
    }
}

// ============================================================================
// Serial I/O (low-level, no locks)
// ============================================================================

#[inline(always)]
unsafe fn outb(port: u16, val: u8) {
    asm!(
        "out dx, al",
        in("dx") port,
        in("al") val,
        options(nomem, nostack, preserves_flags)
    );
}

#[inline(always)]
unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    asm!(
        "in al, dx",
        out("al") val,
        in("dx") port,
        options(nomem, nostack, preserves_flags)
    );
    val
}

/// Wait for UART Transmitter Holding Register (THR) to be empty
/// before writing each byte, preventing character drops on slow serial lines.
/// The busy-wait is bounded to avoid infinite loops if the serial port is dead.
#[inline]
fn serial_write_byte(byte: u8) {
    const LSR_OFFSET: u16 = 5; // Line Status Register offset from base
    const LSR_THRE: u8 = 1 << 5; // Transmitter Holding Register Empty bit
    const MAX_WAIT: u32 = 10_000; // Bounded wait to avoid hang on dead UART

    // Poll LSR bit 5 (THR empty) before writing
    for _ in 0..MAX_WAIT {
        if unsafe { inb(SERIAL_PORT + LSR_OFFSET) } & LSR_THRE != 0 {
            break;
        }
        core::hint::spin_loop();
    }
    unsafe {
        outb(SERIAL_PORT, byte);
    }
}

fn serial_write_str(s: &str) {
    for b in s.bytes() {
        serial_write_byte(b);
    }
}

fn serial_write_dec_u32(mut n: u32) {
    let mut buf = [0u8; 10];
    let mut i = 0usize;
    loop {
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        i += 1;
        if n == 0 {
            break;
        }
    }
    while i > 0 {
        i -= 1;
        serial_write_byte(buf[i]);
    }
}

fn serial_write_hex_bytes(bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        serial_write_byte(HEX[(b >> 4) as usize]);
        serial_write_byte(HEX[(b & 0x0f) as usize]);
    }
}

// ============================================================================
// Secure Memory Clearing
// ============================================================================

/// Securely zero a buffer (prevents compiler from optimizing away).
fn secure_bzero(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe {
            core::ptr::write_volatile(b, 0);
        }
    }
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Securely scrub KDUMP_STORAGE after emission.
///
/// This function clears sensitive crash data from static storage after
/// the dump has been emitted or suppressed. It is defense-in-depth against
/// memory disclosure attacks that could occur after panic recovery.
///
/// # Safety
///
/// Only called after the dump has been captured (state == 2) or emission
/// has been attempted. Uses volatile writes to ensure the compiler does
/// not optimize away the zeroing.
fn scrub_kdump_storage_if_captured() {
    // Transition `2 (captured) -> 3 (scrubbed)` atomically so no future caller
    // can obtain `&'static CrashDump` to `KDUMP_STORAGE`, and wipe raw bytes
    // directly through a `*mut u8` pointer without materializing `&mut CrashDump`
    // (avoiding Rust aliasing UB with any earlier `&'static` reference).
    if KDUMP_STATE
        .compare_exchange(2, 3, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        unsafe {
            let base = core::ptr::addr_of_mut!(KDUMP_STORAGE).cast::<u8>();
            let len = core::mem::size_of::<CrashDump>();
            for i in 0..len {
                core::ptr::write_volatile(base.add(i), 0);
            }
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

// ============================================================================
// Crashkernel ELF64 `vmcore` Image Builder
// ============================================================================

/// ELF64 `PT_LOAD` physical memory segment descriptor for `vmcore` generation.
#[derive(Debug, Clone, Copy)]
pub struct VmcoreSegment<'a> {
    pub paddr: u64,
    pub vaddr: u64,
    pub data: &'a [u8],
}

/// Crash register snapshot embedded in the `vmcore` `NT_PRSTATUS` note.
#[derive(Debug, Clone, Copy, Default)]
pub struct VmcoreRegs {
    pub rip: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub rflags: u64,
}

fn append_elf64_note(out: &mut alloc::vec::Vec<u8>, name: &[u8], note_type: u32, desc: &[u8]) {
    let namesz = name.len() as u32;
    let descsz = desc.len() as u32;
    out.extend_from_slice(&namesz.to_le_bytes());
    out.extend_from_slice(&descsz.to_le_bytes());
    out.extend_from_slice(&note_type.to_le_bytes());
    out.extend_from_slice(name);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out.extend_from_slice(desc);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// Build a standards-compliant ELF64 `ET_CORE` (`vmcore`) crash dump image containing:
/// - `Elf64_Ehdr` (`ET_CORE`, `EM_X86_64`)
/// - `PT_NOTE` with `CORE` (`NT_PRSTATUS`) and `VMCOREINFO` (`OSRELEASE`, `PAGESIZE`, `CRASHTIME`)
/// - One `PT_LOAD` program header per physical memory segment
///
/// When `redact_kptrs` is `true`, kernel virtual addresses and register pointers are zeroed
/// so unprivileged/restricted exports cannot leak KASLR layout.
pub fn build_vmcore_elf64(
    regs: VmcoreRegs,
    crashtime_secs: u64,
    segments: &[VmcoreSegment<'_>],
    redact_kptrs: bool,
) -> alloc::vec::Vec<u8> {
    const EHDR_SIZE: usize = 64;
    const PHDR_SIZE: usize = 56;
    const PT_LOAD: u32 = 1;
    const PT_NOTE: u32 = 4;
    const PF_R: u32 = 4;
    const PF_W: u32 = 2;
    const PF_X: u32 = 1;
    const NT_PRSTATUS: u32 = 1;
    const NT_VMCOREINFO: u32 = 0;

    // 1. Build PT_NOTE payload.
    let mut notes = alloc::vec::Vec::new();
    let eff_regs = if redact_kptrs {
        VmcoreRegs::default()
    } else {
        regs
    };
    let mut prstatus = [0u8; 48];
    prstatus[0..8].copy_from_slice(&eff_regs.rip.to_le_bytes());
    prstatus[8..16].copy_from_slice(&eff_regs.rsp.to_le_bytes());
    prstatus[16..24].copy_from_slice(&eff_regs.rbp.to_le_bytes());
    prstatus[24..32].copy_from_slice(&eff_regs.cr2.to_le_bytes());
    prstatus[32..40].copy_from_slice(&eff_regs.cr3.to_le_bytes());
    prstatus[40..48].copy_from_slice(&eff_regs.rflags.to_le_bytes());
    append_elf64_note(&mut notes, b"CORE\0", NT_PRSTATUS, &prstatus);

    let vmcoreinfo = alloc::format!(
        "OSRELEASE=nilix-0.1.0\nPAGESIZE=4096\nCRASHTIME={}\nREDACTED={}\n",
        crashtime_secs,
        if redact_kptrs { 1 } else { 0 }
    );
    append_elf64_note(
        &mut notes,
        b"VMCOREINFO\0",
        NT_VMCOREINFO,
        vmcoreinfo.as_bytes(),
    );

    // 2. Compute layout with overflow and `u16` program-header bounds checks.
    let Some(phnum) = 1usize.checked_add(segments.len()) else {
        return alloc::vec::Vec::new();
    };
    if phnum > u16::MAX as usize {
        return alloc::vec::Vec::new();
    }
    let Some(phdr_bytes) = phnum.checked_mul(PHDR_SIZE) else {
        return alloc::vec::Vec::new();
    };
    let Some(notes_offset) = EHDR_SIZE.checked_add(phdr_bytes) else {
        return alloc::vec::Vec::new();
    };
    let Some(mut cur_off) = notes_offset.checked_add(notes.len()) else {
        return alloc::vec::Vec::new();
    };
    let mut seg_offsets = alloc::vec::Vec::new();
    if seg_offsets.try_reserve_exact(segments.len()).is_err() {
        return alloc::vec::Vec::new();
    }
    for seg in segments {
        seg_offsets.push(cur_off);
        match cur_off.checked_add(seg.data.len()) {
            Some(next) => cur_off = next,
            None => return alloc::vec::Vec::new(),
        }
    }

    let mut out = alloc::vec::Vec::new();
    if out.try_reserve_exact(cur_off).is_err() {
        return alloc::vec::Vec::new();
    }
    // ELF64 header (64 bytes)
    out.extend_from_slice(&[
        0x7f, b'E', b'L', b'F', // e_ident[0..4]
        2,    // ELFCLASS64
        1,    // ELFDATA2LSB
        1,    // EV_CURRENT
        0,    // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    out.extend_from_slice(&4u16.to_le_bytes()); // e_type = ET_CORE
    out.extend_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    out.extend_from_slice(&(EHDR_SIZE as u64).to_le_bytes()); // e_phoff
    out.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    out.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes()); // e_ehsize
    out.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
    out.extend_from_slice(&(phnum as u16).to_le_bytes()); // e_phnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx

    // PT_NOTE program header (56 bytes)
    out.extend_from_slice(&PT_NOTE.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // p_flags
    out.extend_from_slice(&(notes_offset as u64).to_le_bytes()); // p_offset
    out.extend_from_slice(&0u64.to_le_bytes()); // p_vaddr
    out.extend_from_slice(&0u64.to_le_bytes()); // p_paddr
    out.extend_from_slice(&(notes.len() as u64).to_le_bytes()); // p_filesz
    out.extend_from_slice(&0u64.to_le_bytes()); // p_memsz
    out.extend_from_slice(&4u64.to_le_bytes()); // p_align

    // PT_LOAD program headers
    for (seg, &off) in segments.iter().zip(seg_offsets.iter()) {
        let vaddr = if redact_kptrs { 0 } else { seg.vaddr };
        let paddr = if redact_kptrs { 0 } else { seg.paddr };
        out.extend_from_slice(&PT_LOAD.to_le_bytes());
        out.extend_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
        out.extend_from_slice(&vaddr.to_le_bytes());
        out.extend_from_slice(&paddr.to_le_bytes());
        out.extend_from_slice(&(seg.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&(seg.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&4096u64.to_le_bytes());
    }

    out.extend_from_slice(&notes);
    for seg in segments {
        let seg_start = out.len();
        out.extend_from_slice(seg.data);
        if redact_kptrs {
            // Scrub any 8-byte kernel virtual addresses embedded in memory segments.
            redact_stack_words(&mut out[seg_start..]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use security::chacha20_poly1305_open;
    use std::string::String;
    use std::sync::Mutex;
    use std::vec::Vec;

    static KDUMP_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset_kdump_globals_for_test() {
        KDUMP_STATE.store(0, Ordering::SeqCst);
        KDUMP_EMITTED.store(false, Ordering::SeqCst);
        KDUMP_KEY_STATE.store(0, Ordering::SeqCst);
        unsafe {
            let bundle = &mut *core::ptr::addr_of_mut!(KDUMP_KEY_BUNDLE);
            bundle.eph_pub = [0u8; 32];
            bundle.aead_key = [0u8; 32];
        }
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        assert_eq!(s.len() % 2, 0);
        let b = s.as_bytes();
        let val = |c: u8| match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("invalid hex byte"),
        };
        let mut out = Vec::with_capacity(s.len() / 2);
        for i in (0..s.len()).step_by(2) {
            out.push((val(b[i]) << 4) | val(b[i + 1]));
        }
        out
    }

    fn decode_base64(input: &str) -> Vec<u8> {
        let mut vals = Vec::new();
        for &c in input.as_bytes() {
            if c.is_ascii_whitespace() {
                continue;
            }
            if c == b'=' {
                vals.push(0xFFu8);
                continue;
            }
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("invalid base64 byte"),
            };
            vals.push(v);
        }
        assert_eq!(vals.len() % 4, 0);
        let mut out = Vec::new();
        for chunk in vals.chunks_exact(4) {
            let v0 = chunk[0] as u32;
            let v1 = chunk[1] as u32;
            let pad2 = chunk[2] == 0xFF;
            let pad3 = chunk[3] == 0xFF;
            let v2 = if pad2 { 0 } else { chunk[2] as u32 };
            let v3 = if pad3 { 0 } else { chunk[3] as u32 };
            let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
            out.push(((n >> 16) & 0xff) as u8);
            if !pad2 {
                out.push(((n >> 8) & 0xff) as u8);
            }
            if !pad3 {
                out.push((n & 0xff) as u8);
            }
        }
        out
    }

    #[test]
    fn trace_klog3_x25519_rfc7748_test_vectors() {
        // RFC 7748 Section 6.1 Diffie-Hellman test vector.
        let alice_priv: [u8; 32] =
            decode_hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
                .try_into()
                .unwrap();
        let expected_alice_pub: [u8; 32] =
            decode_hex("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
                .try_into()
                .unwrap();
        let bob_priv: [u8; 32] =
            decode_hex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
                .try_into()
                .unwrap();
        let expected_bob_pub: [u8; 32] =
            decode_hex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
                .try_into()
                .unwrap();
        let expected_shared: [u8; 32] =
            decode_hex("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")
                .try_into()
                .unwrap();

        let alice_pub = x25519_basepoint(alice_priv);
        let bob_pub = x25519_basepoint(bob_priv);
        assert_eq!(alice_pub, expected_alice_pub);
        assert_eq!(bob_pub, expected_bob_pub);
        assert_eq!(x25519(alice_priv, bob_pub), expected_shared);
        assert_eq!(x25519(bob_priv, alice_pub), expected_shared);
    }

    #[test]
    fn trace_klog3_kdump_ecdh_aead_roundtrip_and_tamper_detection() {
        let _guard = KDUMP_TEST_LOCK.lock().unwrap();
        reset_kdump_globals_for_test();

        let mut sample = CrashDump::empty();
        sample.tsc = 0x1234_5678_9abc_def0;
        sample.regs.rip = 0xdead_beef_cafe_babe;
        let msg = b"trace-klog-coverage-3 panic payload";
        sample.panic_msg[..msg.len()].copy_from_slice(msg);
        sample.panic_msg_len = msg.len() as u16;
        let file = b"kernel/trace/kdump.rs";
        sample.panic_file[..file.len()].copy_from_slice(file);
        sample.panic_file_len = file.len() as u16;
        sample.panic_line = 42;
        sample.panic_col = 7;

        let mut expected_plain = [0u8; KDUMP_MAX_PLAINTEXT];
        let expected_len = sample.serialize_into(&mut expected_plain);
        assert!(expected_len > 0);

        // 1. Without a provisioned recipient key, kdump must emit a clear
        //    disabled notice instead of unrecoverable ciphertext.
        let mut disabled_out = Vec::new();
        emit_encrypted_dump_to_sink(&sample, None, |b| disabled_out.extend_from_slice(b));
        let disabled_text = String::from_utf8(disabled_out).unwrap();
        assert!(
            disabled_text.contains("kdump disabled: no recipient key provisioned"),
            "unexpected disabled output: {}",
            disabled_text
        );
        assert!(!disabled_text.contains("--BEGIN ZOS-KDUMP--"));

        // 2. Provision recipient key pair (boot-time ECDH+HKDF), emit dump,
        //    and decrypt using ONLY the recipient's private key and the
        //    emitted text block.
        reset_kdump_globals_for_test();
        let recipient_priv: [u8; 32] =
            decode_hex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
                .try_into()
                .unwrap();
        let recipient_pub = x25519_basepoint(recipient_priv);
        let mut eph_priv: [u8; 32] =
            decode_hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
                .try_into()
                .unwrap();
        // Verify non-canonical high-bit and unreduced >= p inputs canonicalize identically.
        let mut p_plus_9 = [0u8; 32];
        p_plus_9[0] = 0xf6; // (2^255 - 19) + 9 = 2^255 - 10 => low byte 0xf6, middle 0xff, high 0x7f
        for b in &mut p_plus_9[1..31] {
            *b = 0xff;
        }
        p_plus_9[31] = 0x7f;
        let mut nine = [0u8; 32];
        nine[0] = 9;
        assert_eq!(Fe::from_bytes(&p_plus_9).to_bytes(), nine);

        let mut non_canonical_pub = recipient_pub;
        non_canonical_pub[31] |= 0x80;
        assert!(init_recipient_pubkey_with_ephemeral(
            non_canonical_pub,
            &mut eph_priv
        ));
        assert_eq!(
            eph_priv, [0u8; 32],
            "caller ephemeral secret must be scrubbed"
        );
        assert!(is_kdump_key_ready());

        let mut emitted_bytes = Vec::new();
        let test_nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        emit_encrypted_dump_to_sink(&sample, Some(test_nonce), |b| {
            emitted_bytes.extend_from_slice(b)
        });
        // Key bundle must be scrubbed after one-shot emission.
        assert!(!is_kdump_key_ready());

        let text = String::from_utf8(emitted_bytes).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines[0], "--BEGIN ZOS-KDUMP--");
        assert_eq!(*lines.last().unwrap(), "--END ZOS-KDUMP--");

        // Parse header fields.
        let header = lines[1];
        let mut epk_hex = "";
        let mut nonce_hex = "";
        let mut tag_hex = "";
        let mut len_str = "";
        let mut enc_val = "";
        let mut ver_val = "";
        for part in header.split_ascii_whitespace() {
            if let Some(v) = part.strip_prefix("v=") {
                ver_val = v;
            } else if let Some(v) = part.strip_prefix("enc=") {
                enc_val = v;
            } else if let Some(v) = part.strip_prefix("epk=") {
                epk_hex = v;
            } else if let Some(v) = part.strip_prefix("nonce=") {
                nonce_hex = v;
            } else if let Some(v) = part.strip_prefix("tag=") {
                tag_hex = v;
            } else if let Some(v) = part.strip_prefix("len=") {
                len_str = v;
            }
        }
        assert_eq!(ver_val, "2");
        assert_eq!(enc_val, "x25519-chacha20poly1305");
        let epk: [u8; 32] = decode_hex(epk_hex).try_into().unwrap();
        let nonce: [u8; 12] = decode_hex(nonce_hex).try_into().unwrap();
        let tag: [u8; 16] = decode_hex(tag_hex).try_into().unwrap();
        let declared_len: usize = len_str.parse().unwrap();
        assert_eq!(declared_len, expected_len);

        let b64_body: String = lines[2..lines.len() - 1].concat();
        let ciphertext = decode_base64(&b64_body);
        assert_eq!(ciphertext.len(), expected_len);

        // Recipient derives the exact same symmetric AEAD key using its private
        // key and the emitted ephemeral public key.
        let shared = x25519(recipient_priv, epk);
        let aead_key = derive_kdump_aead_key(&shared, &epk, &recipient_pub);
        let mut aad_buf = [0u8; 192];
        let aad_len = format_kdump_aad(&mut aad_buf, &epk, &nonce, declared_len as u32);

        // 3. Flip one byte in ciphertext -> authentication MUST fail.
        let mut tampered = ciphertext.clone();
        tampered[0] ^= 0x01;
        assert_eq!(
            chacha20_poly1305_open(aead_key, nonce, &aad_buf[..aad_len], &mut tampered, &tag),
            Ok(false),
            "tampered ciphertext must fail Poly1305 verification"
        );

        // 4. Flip one byte in tag -> authentication MUST fail.
        let mut bad_tag = tag;
        bad_tag[15] ^= 0x80;
        let mut ct_copy = ciphertext.clone();
        assert_eq!(
            chacha20_poly1305_open(aead_key, nonce, &aad_buf[..aad_len], &mut ct_copy, &bad_tag),
            Ok(false),
            "tampered tag must fail Poly1305 verification"
        );

        // 5. Valid decryption recovers exact serialized dump byte-for-byte.
        let mut recovered = ciphertext;
        assert_eq!(
            chacha20_poly1305_open(aead_key, nonce, &aad_buf[..aad_len], &mut recovered, &tag),
            Ok(true)
        );
        assert_eq!(&recovered[..], &expected_plain[..expected_len]);
    }
}
