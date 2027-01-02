//! Dynamic `int3` (`0xCC`) kprobe / uprobe text-patching and single-step engine.
//!
//! Architecture:
//! - **W^X-preserving kernel `.text` patching + XOL (Execute-Out-Of-Line)**:
//!   kernel code pages remain `R-X` and their `PML4[273]` direct-map aliases
//!   remain `RO+NX` at all times. Kprobe arm/disarm byte updates go strictly
//!   through [`mm::with_text_poke_page`] (`TEXT_POKE_WINDOW_VA`), never through
//!   the read-only direct-map alias, followed by local serialization and SMP
//!   `sync_core`. Original instructions are decoded fail-closed and copied into
//!   W^X-sealed `R-X` XOL pages ([`mm::map_bpf_jit_code`]) so `#BP` and `#DB`
//!   never modify `.text`, never take `TEXT_POKE_LOCK`, and leave no SMP window
//!   where `0xCC` is missing.
//! - **Private COW user `.text` patching**: uprobe installation breaks CoW on
//!   private executable user pages (matching `PTRACE_POKETEXT` invariants, never
//!   touching `[vvar]/[vdso]`, `memfd_secret`, or shared read-only mappings)
//!   while keeping the user PTE strictly `R-X`.
//! - **Address-space keyed uprobes (`tgid` + `mm_root_phys`)**: all `CLONE_VM` /
//!   `CLONE_THREAD` sibling threads share uprobe slots cleanly while per-thread
//!   steps borrow an immutable RX copy of the instruction. A trailing int3
//!   returns through #BP (the user #DB ABI has no writable RIP). Per-TID
//!   stacks pin the copy across faults, migration and nested signal handlers.
//! - **IST-safe `#BP` & `#DB` dispatch**: `#BP` and `#DB` run on paranoid IST
//!   stacks with `IF=0`. Probe slots use fixed-size static arrays with tiny
//!   IRQ-disabled per-slot `step_lock` critical sections (zero heap allocations,
//!   zero `Process`/`MmState` locks in `#BP`/`#DB`), `SLOT_DISARMING` stays
//!   visible to `#BP` so racing CPUs rewind `RIP` cleanly without skipping
//!   instructions, and `BpfProgActiveGuard` provides an exclusive per-CPU
//!   zero-allocation [`crate::ebpf::BpfIrqScratch`] buffer for tracing eBPF.

use core::cell::UnsafeCell;
use core::sync::atomic::{
    AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use spin::Mutex;
use trace::probes::{ProbeError, ProbeKind};

use crate::ebpf::{BpfIrqScratch, BPF_STATIC_CTX_SIZE};
use crate::process::ProcessId;
use crate::syscall::SyscallError;

/// Maximum concurrently armed `int3` kernel probes.
pub const MAX_INT3_KPROBES: usize = 64;
/// Maximum concurrently armed `int3` userspace probes.
pub const MAX_INT3_UPROBES: usize = 64;
/// Maximum CPUs supported by per-CPU probe/eBPF state arrays.
const MAX_PROBE_CPUS: usize = 64;
/// Maximum length in bytes of a single x86_64 instruction (Intel SDM Vol. 2A).
pub const MAX_X86_INSN_LEN: usize = 15;
/// Maximum blacklisted kernel address ranges (`#BP`/`#DB`/probe/syscall internals).
const MAX_BLACKLIST_RANGES: usize = 64;

/// x86_64 `int3` breakpoint opcode.
pub const INT3_OPCODE: u8 = 0xCC;
/// x86_64 `RFLAGS.TF` (Trap Flag — single-step `#DB`).
pub const RFLAGS_TF: u64 = 1 << 8;
/// x86_64 `RFLAGS.IF` (Interrupt Flag).
pub const RFLAGS_IF: u64 = 1 << 9;

const SLOT_EMPTY: u8 = 0;
const SLOT_ARMED: u8 = 1;
const SLOT_DISARMING: u8 = 2;
const SLOT_RETIRED: u8 = 3;
const SLOT_INSTALLING: u8 = 4;

/// Register snapshot passed from `#BP` (`breakpoint_handler`) into kprobe/uprobe
/// and attached `BPF_PROG_TYPE_KPROBE` programs.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbePtRegs {
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub r8: u64,
    pub r9: u64,
    pub rax: u64,
    pub rip: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

impl ProbePtRegs {
    /// Pack primary x86_64 ABI registers `[rdi, rsi, rdx, rcx, r8, r9, rax, rip]`
    /// into the 64-byte `BPF_STATIC_CTX_SIZE` context buffer.
    pub fn to_bpf_ctx(&self) -> [u8; BPF_STATIC_CTX_SIZE] {
        let mut buf = [0u8; BPF_STATIC_CTX_SIZE];
        buf[0..8].copy_from_slice(&self.rdi.to_ne_bytes());
        buf[8..16].copy_from_slice(&self.rsi.to_ne_bytes());
        buf[16..24].copy_from_slice(&self.rdx.to_ne_bytes());
        buf[24..32].copy_from_slice(&self.rcx.to_ne_bytes());
        buf[32..40].copy_from_slice(&self.r8.to_ne_bytes());
        buf[40..48].copy_from_slice(&self.r9.to_ne_bytes());
        buf[48..56].copy_from_slice(&self.rax.to_ne_bytes());
        buf[56..64].copy_from_slice(&self.rip.to_ne_bytes());
        buf
    }
}

/// Outcome of `#DB` (`debug_handler`) Ring-3 uprobe single-step restoration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UprobeStepOutcome {
    /// `#DB` did not belong to an active uprobe single-step.
    NotHandled,
    /// `#DB` completed a uprobe single-step and restored `TF=0` (consume trap).
    Handled,
    /// `#DB` completed a uprobe single-step, but `TF=1` was already set (e.g.
    /// `PTRACE_SINGLESTEP`); forward to the ptrace `#DB` handler.
    HandledForwardToPtrace,
}

// ============================================================================
// Per-CPU eBPF Recursion Guard & Zero-Allocation IRQ Scratch Storage
// ============================================================================

struct PerCpuIrqScratchCell(UnsafeCell<BpfIrqScratch>);

// SAFETY: Access to `PerCpuIrqScratchCell[cpu]` is strictly serialized by
// `BPF_PROG_ACTIVE[cpu]` atomic CAS (`0 -> 1` Acquire, `1 -> 0` Release) with
// local interrupts disabled (or per-CPU exclusivity).
unsafe impl Sync for PerCpuIrqScratchCell {}

impl PerCpuIrqScratchCell {
    const fn empty() -> Self {
        Self(UnsafeCell::new(BpfIrqScratch::empty()))
    }
}

static BPF_PROG_ACTIVE: [AtomicU32; MAX_PROBE_CPUS] = [const { AtomicU32::new(0) }; MAX_PROBE_CPUS];
static BPF_IRQ_SCRATCHES: [PerCpuIrqScratchCell; MAX_PROBE_CPUS] =
    [const { PerCpuIrqScratchCell::empty() }; MAX_PROBE_CPUS];

/// RAII per-CPU recursion guard ensuring an eBPF program cannot recursively
/// re-enter another tracing/probe eBPF program on the same CPU, and granting
/// exclusive access to that CPU's static zero-allocation [`BpfIrqScratch`].
pub struct BpfProgActiveGuard {
    cpu: usize,
    restore_irq: bool,
}

impl BpfProgActiveGuard {
    /// Raw pointer to this CPU's exclusively borrowed [`BpfIrqScratch`].
    #[inline]
    pub fn scratch_ptr(&self) -> *mut BpfIrqScratch {
        BPF_IRQ_SCRATCHES[self.cpu].0.get()
    }
}

impl Drop for BpfProgActiveGuard {
    #[inline]
    fn drop(&mut self) {
        BPF_PROG_ACTIVE[self.cpu].store(0, Ordering::Release);
        restore_irq(self.restore_irq);
    }
}

/// Attempt to enter an IRQ/trap-safe eBPF execution section on `cpu_id`.
/// Disables local interrupts for the duration so timer/PMU IRQs cannot
/// preempt this CPU while borrowing its static `BpfIrqScratch`.
/// Returns `None` if an eBPF program is already active on this CPU.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn enter_bpf_prog_guard(cpu_id: usize) -> Option<BpfProgActiveGuard> {
    let was_irq = save_and_disable_irq();
    let idx = cpu_id.min(MAX_PROBE_CPUS - 1);
    if BPF_PROG_ACTIVE[idx]
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        Some(BpfProgActiveGuard {
            cpu: idx,
            restore_irq: was_irq,
        })
    } else {
        restore_irq(was_irq);
        None
    }
}

// ============================================================================
// Kprobe Blacklist & Prefix-Decoding Instruction Safety Validator
// ============================================================================

struct BlacklistRange {
    start: AtomicU64,
    end: AtomicU64,
}

impl BlacklistRange {
    const fn empty() -> Self {
        Self {
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
        }
    }
}

static KPROBE_BLACKLIST: [BlacklistRange; MAX_BLACKLIST_RANGES] =
    [const { BlacklistRange::empty() }; MAX_BLACKLIST_RANGES];
static KPROBE_BLACKLIST_LEN: AtomicUsize = AtomicUsize::new(0);

/// Register a kernel `.text` address range `[start, end)` that must never be
/// patched by kprobes (e.g., `#BP`/`#DB`/`#NMI`/`#PF` stubs/handlers and probe internals).
pub fn register_kprobe_blacklist_range(start: u64, end: u64) {
    if start == 0 || end <= start {
        return;
    }
    let idx = KPROBE_BLACKLIST_LEN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur < MAX_BLACKLIST_RANGES {
            Some(cur + 1)
        } else {
            None
        }
    });
    if let Ok(slot) = idx {
        KPROBE_BLACKLIST[slot].start.store(start, Ordering::Relaxed);
        KPROBE_BLACKLIST[slot].end.store(end, Ordering::Release);
    }
}

fn is_kprobe_blacklisted(addr: u64) -> bool {
    let count = KPROBE_BLACKLIST_LEN
        .load(Ordering::Acquire)
        .min(MAX_BLACKLIST_RANGES);
    for slot in &KPROBE_BLACKLIST[..count] {
        let end = slot.end.load(Ordering::Acquire);
        let start = slot.start.load(Ordering::Relaxed);
        if end > start && addr >= start && addr < end {
            return true;
        }
    }
    false
}

/// Validate that the instruction starting at `bytes` is safe to patch with
/// `0xCC` (`int3`) and single-step in-place under `RFLAGS.TF`.
///
/// Decodes x86_64 legacy prefixes (`F0/F2/F3/2E/36/3E/26/64/65/66/67`) and REX
/// prefixes (`40..=4F`) so 64-bit encodings such as `48 CF` (`iretq`),
/// `48 0F 07` (`sysretq`), `66/48 9C/9D` (`pushf`/`popf`), `MOV/POP SS`, and
/// page-boundary truncated `0x0F` opcodes are rejected fail-closed.
#[inline]
pub fn is_probe_opcode_safe(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes[0] == INT3_OPCODE {
        return false;
    }
    let mut idx = 0usize;
    // Skip legacy prefixes (up to 4)
    while idx < bytes.len() && idx < 4 {
        match bytes[idx] {
            0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x66 | 0x67 => {
                idx += 1;
            }
            _ => break,
        }
    }
    // Skip optional REX prefix (0x40..=0x4F)
    if idx < bytes.len() && (0x40..=0x4F).contains(&bytes[idx]) {
        idx += 1;
    }
    if idx >= bytes.len() {
        // Fail closed when prefix bytes exhaust the readable window.
        return false;
    }
    let op = bytes[idx];
    match op {
        // P2-1: Reject any trailing legacy prefix (>4) or redundant REX prefix (>=2) fail-closed.
        0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x66 | 0x67
        | 0x40..=0x4F
        | INT3_OPCODE // int3
        | 0xCF // iret / iretq
        | 0x9C // pushf / pushfq
        | 0x9D // popf / popfq (clobbers TF/IF)
        | 0xFA // cli
        | 0xFB // sti
        | 0xCD // int imm8
        | 0xCE // into
        | 0xF1 // icebp / int1
        | 0xF4 // hlt
        | 0x17 // pop ss (blocks #DB for next instruction)
        | 0x8E // mov sreg, r/m16 (mov ss blocks #DB)
        => false,
        0x0F => {
            // Require second opcode byte; fail closed across page/text boundaries.
            let Some(&op2) = bytes.get(idx + 1) else {
                return false;
            };
            !matches!(op2, 0x01 | 0x05 | 0x07 | 0x34 | 0x35)
        }
        _ => true,
    }
}

// ============================================================================
// Dedicated Safe Self-Test Target & Boot Symbol Registration
// ============================================================================

/// Decode a single 64-bit x86_64 instruction starting at `bytes` and return
/// its exact byte length (`1..=15`) if and only if it is safe to execute
/// out-of-line (XOL) from an arbitrary `R-X` page under `RFLAGS.TF=1, IF=0`
/// and resume linearly at `probe_addr + insn_len`.
///
/// Fails closed (`None`) on:
/// - Any RIP-relative ModRM operand (`mod == 0 && rm == 5` in 64-bit mode),
/// - Any control-flow instruction (`call`, `jmp`, `jcc`, `ret`, `loop`,
///   `jrcxz`, `syscall`, `sysret`, `int*`, `iret*`),
/// - Any flag/interrupt/trap-shadow instruction (`cli`, `sti`, `hlt`, `pushf`,
///   `popf`, `mov ss`, `pop ss`),
/// - Address-size override (`0x67`), >4 legacy prefixes, redundant REX,
///   unrecognized opcodes, or truncated encodings.
pub fn decode_xol_instruction(bytes: &[u8]) -> Option<usize> {
    let layout = decode_xol_layout(bytes)?;
    layout.rip_disp.is_none().then_some(layout.len)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct XolLayout {
    len: usize,
    rip_disp: Option<usize>,
    /// Operand width in bytes for RIP-relative memory accesses (`0` for `LEA`/NOPs).
    mem_access_bytes: u8,
}

/// Check whether a RIP-relative memory-accessing instruction's effective address
/// range `[ea, ea + mem_access_bytes)` overlaps `user_va` (where `0xCC` remains
/// patched during XOL execution).
fn rip_rel_overlaps_probe_byte(layout: XolLayout, insn: &[u8]) -> bool {
    if layout.mem_access_bytes == 0 {
        return false;
    }
    let Some(disp_off) = layout.rip_disp else {
        return false;
    };
    let Some(disp_bytes) = insn.get(disp_off..disp_off + 4) else {
        return true;
    };
    let old_disp = i32::from_le_bytes(disp_bytes.try_into().unwrap()) as i64;
    // `ea = user_va + len + old_disp`; overlaps `user_va` iff
    // `ea <= user_va < ea + mem_access_bytes`.
    let delta = layout.len as i64 + old_disp;
    delta <= 0 && delta > -(layout.mem_access_bytes as i64)
}

/// Byte length, optional disp32 offset, and memory access width.
/// Only user XOL relocates RIP operands.
fn decode_xol_layout(bytes: &[u8]) -> Option<XolLayout> {
    #[inline]
    fn imm_size_op(has_66: bool, rex_w: bool) -> usize {
        if has_66 && !rex_w {
            2
        } else {
            4
        }
    }

    #[inline]
    fn op_mem_bytes(has_66: bool, rex_w: bool) -> u8 {
        if rex_w {
            8
        } else if has_66 {
            2
        } else {
            4
        }
    }

    let mut rip_disp = None;
    let mut decode_modrm = |bytes: &[u8], pos: usize| -> Option<(u8, usize)> {
        let &modrm = bytes.get(pos)?;
        let mod_bits = modrm >> 6;
        let rm = modrm & 0x07;
        let mut next = pos + 1;
        if mod_bits == 0 && rm == 5 {
            rip_disp = Some(next);
            next += 4;
        }
        // SIB byte when `mod != 3 && rm == 4`.
        if mod_bits != 3 && rm == 4 {
            let &sib = bytes.get(next)?;
            next += 1;
            if mod_bits == 0 && (sib & 0x07) == 5 {
                next += 4;
            }
        }
        match mod_bits {
            1 => next += 1,
            2 => next += 4,
            _ => {}
        }
        if next <= bytes.len() && next <= MAX_X86_INSN_LEN {
            Some((modrm, next))
        } else {
            None
        }
    };

    if bytes.is_empty() || bytes[0] == INT3_OPCODE {
        return None;
    }
    let mut idx = 0usize;
    let mut has_66 = false;
    let mut has_fs_gs = false;
    while idx < bytes.len() && idx < 4 {
        match bytes[idx] {
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 => {
                idx += 1;
            }
            0x64 | 0x65 => {
                has_fs_gs = true;
                idx += 1;
            }
            0x66 => {
                has_66 = true;
                idx += 1;
            }
            // Reject LOCK (`0xF0`, invalid on register/non-lockable opcodes) and
            // 32-bit address-size override (`0x67`) fail-closed.
            0xF0 | 0x67 => return None,
            _ => break,
        }
    }
    let mut rex_w = false;
    if idx < bytes.len() && (0x40..=0x4F).contains(&bytes[idx]) {
        rex_w = (bytes[idx] & 0x08) != 0;
        idx += 1;
    }
    let &op = bytes.get(idx)?;
    let (end, mem_access_bytes) = match op {
        // Reject trailing legacy prefixes (>4), redundant REX, and unsafe/control-flow opcodes.
        0xF0
        | 0xF2
        | 0xF3
        | 0x2E
        | 0x36
        | 0x3E
        | 0x26
        | 0x64
        | 0x65
        | 0x66
        | 0x67
        | 0x40..=0x4F => return None,
        // PUSH/POP r64 (`50..=5F`), NOP/XCHG rAX,r8 (`90`), CBW/CWDE/CDQE (`98`),
        // CWD/CDQ/CQO (`99`), LEAVE (`C9`).
        0x50..=0x5F | 0x90 | 0x98 | 0x99 | 0xC9 => (idx + 1, 0u8),
        // 8-bit ALU/TEST/XCHG/MOV/Shift r/m8, r8 / r8, r/m8.
        0x00 | 0x02 | 0x08 | 0x0A | 0x10 | 0x12 | 0x18 | 0x1A | 0x20 | 0x22 | 0x28 | 0x2A
        | 0x30 | 0x32 | 0x38 | 0x3A | 0x84 | 0x86 | 0x88 | 0x8A | 0xD0 | 0xD2 => {
            (decode_modrm(bytes, idx + 1)?.1, 1u8)
        }
        // Word/dword/qword ALU/TEST/XCHG/MOV/Shift r/m, r / r, r/m.
        0x01 | 0x03 | 0x09 | 0x0B | 0x11 | 0x13 | 0x19 | 0x1B | 0x21 | 0x23 | 0x29 | 0x2B
        | 0x31 | 0x33 | 0x39 | 0x3B | 0x85 | 0x87 | 0x89 | 0x8B | 0xD1 | 0xD3 => {
            (decode_modrm(bytes, idx + 1)?.1, op_mem_bytes(has_66, rex_w))
        }
        // MOVSXD r32/64, r/m32 (source memory operand is 32-bit).
        0x63 => (decode_modrm(bytes, idx + 1)?.1, 4u8),
        // LEA r, m (requires memory operand: `mod != 3`; computes address only, no memory read).
        0x8D => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            if (modrm >> 6) == 3 {
                return None;
            }
            (next, 0u8)
        }
        // ALU/TEST AL, imm8; PUSH imm8; MOV r8, imm8.
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0x6A | 0xA8 | 0xB0..=0xB7 => {
            (idx + 2, 0u8)
        }
        // ALU/TEST rAX, imm16/32; PUSH imm16/32.
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0x68 | 0xA9 => {
            (idx + 1 + imm_size_op(has_66, rex_w), 0u8)
        }
        // IMUL r, r/m, imm16/32; Group 1 r/m, imm16/32.
        0x69 | 0x81 => (
            decode_modrm(bytes, idx + 1)?.1 + imm_size_op(has_66, rex_w),
            op_mem_bytes(has_66, rex_w),
        ),
        // Group 1 r/m8, imm8; Shift/rotate r/m8, imm8.
        0x80 | 0xC0 => (decode_modrm(bytes, idx + 1)?.1 + 1, 1u8),
        // IMUL r, r/m, imm8; Group 1 r/m16/32/64, imm8; Shift/rotate r/m16/32/64, imm8.
        0x6B | 0x83 | 0xC1 => (
            decode_modrm(bytes, idx + 1)?.1 + 1,
            op_mem_bytes(has_66, rex_w),
        ),
        // MOV r16/32/64, imm16/32/64.
        0xB8..=0xBF => {
            let imm = if rex_w {
                8
            } else if has_66 {
                2
            } else {
                4
            };
            (idx + 1 + imm, 0u8)
        }
        // MOV r/m8, imm8 (`/0` only).
        0xC6 => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            if ((modrm >> 3) & 0x07) != 0 {
                return None;
            }
            (next + 1, 1u8)
        }
        // MOV r/m16/32/64, imm16/32 (`/0` only).
        0xC7 => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            if ((modrm >> 3) & 0x07) != 0 {
                return None;
            }
            (
                next + imm_size_op(has_66, rex_w),
                op_mem_bytes(has_66, rex_w),
            )
        }
        // Group 3 byte (`TEST` `/0`/`/1` has imm8; `NOT`/`NEG`/`MUL`/`IMUL`/`DIV`/`IDIV` none).
        0xF6 => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            let reg = (modrm >> 3) & 0x07;
            if reg <= 1 {
                (next + 1, 1u8)
            } else {
                (next, 1u8)
            }
        }
        // Group 3 word/dword/qword.
        0xF7 => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            let reg = (modrm >> 3) & 0x07;
            let width = op_mem_bytes(has_66, rex_w);
            if reg <= 1 {
                (next + imm_size_op(has_66, rex_w), width)
            } else {
                (next, width)
            }
        }
        // INC/DEC r/m8 (`/0`, `/1` only).
        0xFE => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            if ((modrm >> 3) & 0x07) > 1 {
                return None;
            }
            (next, 1u8)
        }
        // Group 5: allow ONLY INC (`/0`), DEC (`/1`), PUSH (`/6`); reject CALL/JMP (`/2..=/5`).
        0xFF => {
            let (modrm, next) = decode_modrm(bytes, idx + 1)?;
            match (modrm >> 3) & 0x07 {
                0 | 1 => (next, op_mem_bytes(has_66, rex_w)),
                // PUSH r/m16/64 (defaults to 64-bit in 64-bit mode; `66` makes it 16-bit).
                6 => (next, if has_66 && !rex_w { 2u8 } else { 8u8 }),
                _ => return None,
            }
        }
        // 2-byte opcodes (`0x0F ...`).
        0x0F => {
            let &op2 = bytes.get(idx + 1)?;
            match op2 {
                // ENDBR64 (`F3 0F 1E FA`) / hintable NOP (`0F 1E`): performs no memory access.
                0x1E => {
                    let (_, next) = decode_modrm(bytes, idx + 2)?;
                    rip_disp = None;
                    (next, 0u8)
                }
                // Multi-byte NOP (`0F 1F /0`): consumes full ModRM/SIB/disp, performs no memory access.
                0x1F => {
                    let (modrm, next) = decode_modrm(bytes, idx + 2)?;
                    if ((modrm >> 3) & 0x07) != 0 {
                        return None;
                    }
                    rip_disp = None;
                    (next, 0u8)
                }
                // CMOVcc, IMUL r,r/m, BSF/BSR, XADD r/m,r.
                0x40..=0x4F | 0xAF | 0xBC | 0xBD | 0xC1 => {
                    (decode_modrm(bytes, idx + 2)?.1, op_mem_bytes(has_66, rex_w))
                }
                // Register-indexed BT/BTS/BTR/BTC r/m, r: runtime bit index can offset
                // effective memory address arbitrarily; reject RIP-relative forms fail-closed.
                0xA3 | 0xAB | 0xB3 | 0xBB => {
                    let (_, next) = decode_modrm(bytes, idx + 2)?;
                    if rip_disp.is_some() {
                        return None;
                    }
                    (next, op_mem_bytes(has_66, rex_w))
                }
                // SETcc r/m8, MOVZX/MOVSX r,r/m8, XADD r/m8,r8.
                0x90..=0x9F | 0xB6 | 0xBE | 0xC0 => (decode_modrm(bytes, idx + 2)?.1, 1u8),
                // MOVZX/MOVSX r,r/m16.
                0xB7 | 0xBF => (decode_modrm(bytes, idx + 2)?.1, 2u8),
                // BT/BTS/BTR/BTC r/m, imm8 (`/4..=/7` only; `/0..=/3` are `#UD`).
                0xBA => {
                    let (modrm, next) = decode_modrm(bytes, idx + 2)?;
                    if ((modrm >> 3) & 0x07) < 4 {
                        return None;
                    }
                    (next + 1, op_mem_bytes(has_66, rex_w))
                }
                // BSWAP r32/64.
                0xC8..=0xCF => (idx + 2, 0u8),
                _ => return None,
            }
        }
        _ => return None,
    };
    // Reject FS/GS-prefixed RIP-relative operands fail-closed (runtime segment base).
    if has_fs_gs && rip_disp.is_some() {
        return None;
    }
    if end > idx && end <= bytes.len() && end <= MAX_X86_INSN_LEN {
        Some(XolLayout {
            len: end,
            rip_disp,
            mem_access_bytes,
        })
    } else {
        None
    }
}

/// Safe, exported kernel `.text` function for runtime kprobe `int3` verification.
/// Placed in `.text.kprobe_selftest` (immediately after `.text._start`, strictly
/// before general `.text.*` probe/arch/livepatch internals) so generous
/// blacklist spans on probe helpers can never accidentally swallow it.
/// Its entry instruction is a regular arithmetic/register op safe to patch and single-step.
#[inline(never)]
#[no_mangle]
#[cfg_attr(target_os = "none", link_section = ".text.kprobe_selftest")]
pub extern "C" fn kprobe_selftest_target(arg0: u64, arg1: u64) -> u64 {
    core::hint::black_box(arg0.wrapping_add(arg1))
}

/// Initialize the dynamic probe subsystem at boot:
/// - Register core kernel symbols in `trace::probes`.
/// - Blacklist linker-bounded `.noprobe.text` internals (probes, livepatch,
///   usercopy probe helpers, and CPU-local helpers) with byte-exact bounds.
/// - Wire `trace::probes` `kprobe_events`/`uprobe_events` patch hooks.
pub fn init_probe_subsystem() {
    #[cfg(target_os = "none")]
    {
        let (noprobe_start, noprobe_end) = livepatch::noprobe_text_bounds();
        if noprobe_start != 0 && noprobe_end > noprobe_start {
            register_kprobe_blacklist_range(noprobe_start as u64, noprobe_end as u64);
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        for (fn_addr, span) in livepatch::protected_runtime_ranges() {
            if fn_addr != 0 {
                let start = fn_addr as u64;
                register_kprobe_blacklist_range(start, start.saturating_add(span as u64));
            }
        }
        for (fn_addr, span) in crate::livepatch_ops::protected_ops_ranges() {
            if fn_addr != 0 {
                let start = fn_addr as u64;
                register_kprobe_blacklist_range(start, start.saturating_add(span as u64));
            }
        }
    }

    // Export safe kernel symbols resolvable by `kprobe_events` and `perf_event_open(PERF_TYPE_KPROBE)`.
    #[cfg(target_os = "none")]
    {
        // Pre-allocate page-table levels backing `TEXT_POKE_WINDOW_VA` even when
        // livepatch is disabled, so kprobe arm/disarm text-poking is ready.
        let _ = mm::prepare_text_poke_window();
    }
    trace::probes::register_kernel_symbol(
        "kprobe_selftest_target",
        kprobe_selftest_target as *const () as usize as u64,
    );
    crate::syscall::register_syscall_kprobe_symbols();

    // Connect `/sys/kernel/tracing/kprobe_events` & `uprobe_events` to live `int3` patching.
    trace::probes::set_kprobe_patch_hooks(
        on_tracefs_kprobe_install,
        on_tracefs_kprobe_remove,
        |op| {
            static TRACEFS_KPROBE_ADMIN: ProbeAdmin = ProbeAdmin::new();
            let _guard = TRACEFS_KPROBE_ADMIN.acquire();
            op()
        },
    );
    trace::probes::set_uprobe_patch_hooks(on_tracefs_uprobe_install, on_tracefs_uprobe_remove);
}

fn on_tracefs_kprobe_install(
    name: &str,
    symbol: &str,
    offset: u64,
    kind: ProbeKind,
) -> Result<(), ProbeError> {
    let Some(addr) = trace::probes::resolve_kprobe_target_addr(symbol, offset) else {
        // Software-only symbolic probes (not mapped to a live kernel address) remain
        // eligible for `trace::probes::dispatch_kprobe` without patching `.text`.
        return Ok(());
    };
    if kind == ProbeKind::Return {
        return Err(ProbeError::InvalidSpec);
    }
    install_int3_kprobe(name, symbol, offset, addr, kind, 0)
        .map(|_| ())
        .map_err(|e| match e {
            SyscallError::EBUSY => ProbeError::AlreadyExists,
            SyscallError::ENOSPC => ProbeError::TableFull,
            _ => ProbeError::InvalidSpec,
        })
}

fn on_tracefs_kprobe_remove(name: &str) -> Result<(), ProbeError> {
    remove_int3_kprobe_by_name(name).map_err(|_| ProbeError::UnpatchFailed)
}

fn on_tracefs_uprobe_install(
    _name: &str,
    _binary_path: &str,
    _offset: u64,
    _kind: ProbeKind,
) -> Result<(), ProbeError> {
    // Process-scoped `int3` uprobes are installed via `perf_event_open(PERF_TYPE_UPROBE)`;
    // tracefs entries remain active for `dispatch_uprobe`.
    Ok(())
}

fn on_tracefs_uprobe_remove(_name: &str) {
    // Paired with the software-only install above. No live slot belongs
    // to this entry. Never wait for perf teardown under the tracefs lock.
}

// ============================================================================
// Low-Level W^X-Safe Atomic Byte Patching & Cross-CPU Serialization
// ============================================================================

#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
unsafe fn patch_code_byte_atomic(alias_va: u64, byte: u8) {
    let p = alias_va as *const AtomicU8;
    (*p).store(byte, Ordering::SeqCst);
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        // Local serializing instruction (`cpuid` is architecturally serializing
        // for instruction prefetch pipelines per Intel SDM Vol. 3A §8.1.3).
        core::arch::asm!(
            "push rbx",
            "cpuid",
            "pop rbx",
            inout("eax") 0u32 => _,
            out("ecx") _,
            out("edx") _,
            options(preserves_flags)
        );
    }
}

/// Broadcast a cross-CPU serializing IPI barrier (`sync_core`) after arming or
/// disarming a kernel `int3` probe so every remote CPU drains stale prefetched
/// bytes and exits any in-flight `#BP` window before slot teardown (P0-2 / P1-8).
#[inline]
fn sync_all_cores_icache() {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        if cpu_local::num_online_cpus() > 1 && x86_64::instructions::interrupts::are_enabled() {
            mm::flush_all_address_spaces();
        }
    }
}

#[inline]
fn next_probe_slot_id() -> Result<u64, SyscallError> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::EOVERFLOW)
}

#[cfg(not(target_os = "none"))]
static HOSTED_TEXT_RANGE: Mutex<Option<(u64, usize)>> = Mutex::new(None);

#[cfg(test)]
pub(crate) static HOSTED_PROBE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn set_hosted_text_range_for_test(range: Option<(u64, usize)>) {
    *HOSTED_TEXT_RANGE.lock() = range;
}

#[cfg(not(target_os = "none"))]
fn resolve_hosted_alias(addr: u64) -> Option<u64> {
    let guard = HOSTED_TEXT_RANGE.lock();
    let (base, len) = (*guard)?;
    if addr >= base && addr < base.saturating_add(len as u64) {
        Some(addr)
    } else {
        None
    }
}

#[inline]
pub(crate) fn sync_all_cores_icache_pub() {
    sync_all_cores_icache();
}

/// Resolve a validated executable kernel `.text` virtual address into its
/// backing physical address and `.text` upper bound.
#[cfg(target_os = "none")]
fn resolve_kernel_text_phys(addr: u64) -> Result<(u64, u64), SyscallError> {
    if is_kprobe_blacklisted(addr) {
        return Err(SyscallError::EACCES);
    }

    use x86_64::structures::paging::PageTableFlags;
    use x86_64::{PhysAddr, VirtAddr};

    const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    let layout = security::get_kernel_layout();
    let text_end = layout.text_start.saturating_add(layout.text_size);
    if layout.text_size == 0 || addr < layout.text_start || addr >= text_end {
        return Err(SyscallError::EACCES);
    }

    let (cr3_frame, _) = x86_64::registers::control::Cr3::read();
    let cr3_phys = cr3_frame.start_address().as_u64();
    let read_pte = |table_phys: u64, idx: usize| -> Option<(PageTableFlags, u64)> {
        let phys = PhysAddr::try_new(table_phys).ok()?;
        let table_va = mm::page_table::try_phys_to_virt(phys, 4096)?.as_u64();
        let entry_va = table_va.checked_add((idx as u64) * 8)? as usize;
        let raw = crate::usercopy::probe_read_kernel_u64_ex(entry_va)?;
        Some((
            PageTableFlags::from_bits_truncate(raw),
            raw & PHYS_ADDR_MASK,
        ))
    };

    let v = VirtAddr::try_new(addr).map_err(|_| SyscallError::EINVAL)?;
    let (f4, p3_phys) =
        read_pte(cr3_phys, usize::from(v.p4_index())).ok_or(SyscallError::EFAULT)?;
    if !f4.contains(PageTableFlags::PRESENT) || f4.contains(PageTableFlags::HUGE_PAGE) {
        return Err(SyscallError::EFAULT);
    }
    let (f3, p2_phys) = read_pte(p3_phys, usize::from(v.p3_index())).ok_or(SyscallError::EFAULT)?;
    if !f3.contains(PageTableFlags::PRESENT) {
        return Err(SyscallError::EFAULT);
    }
    let leaf_phys = if f3.contains(PageTableFlags::HUGE_PAGE) {
        if f3.contains(PageTableFlags::NO_EXECUTE) || f3.contains(PageTableFlags::NO_CACHE) {
            return Err(SyscallError::EACCES);
        }
        (p2_phys & !0x3fff_ffff) | (addr & 0x3fff_ffff)
    } else {
        let (f2, p1_phys) =
            read_pte(p2_phys, usize::from(v.p2_index())).ok_or(SyscallError::EFAULT)?;
        if !f2.contains(PageTableFlags::PRESENT) {
            return Err(SyscallError::EFAULT);
        }
        if f2.contains(PageTableFlags::HUGE_PAGE) {
            if f2.contains(PageTableFlags::NO_EXECUTE) || f2.contains(PageTableFlags::NO_CACHE) {
                return Err(SyscallError::EACCES);
            }
            (p1_phys & !0x1f_ffff) | (addr & 0x1f_ffff)
        } else {
            let (f1, page_phys) =
                read_pte(p1_phys, usize::from(v.p1_index())).ok_or(SyscallError::EFAULT)?;
            if !f1.contains(PageTableFlags::PRESENT) {
                return Err(SyscallError::EFAULT);
            }
            if f1.contains(PageTableFlags::NO_EXECUTE) || f1.contains(PageTableFlags::NO_CACHE) {
                return Err(SyscallError::EACCES);
            }
            page_phys | (addr & 0xfff)
        }
    };

    let phys = PhysAddr::try_new(leaf_phys).map_err(|_| SyscallError::EFAULT)?;
    let _ = mm::page_table::try_phys_to_virt(phys, 1).ok_or(SyscallError::EFAULT)?;
    Ok((leaf_phys, text_end))
}

/// Resolve a validated kernel `.text` virtual address into its direct-map
/// alias address without ever marking kernel `.text` writable.
fn resolve_kernel_text_alias_va(addr: u64) -> Result<(u64, u64), SyscallError> {
    if is_kprobe_blacklisted(addr) {
        return Err(SyscallError::EACCES);
    }

    #[cfg(target_os = "none")]
    {
        let (leaf_phys, text_end) = resolve_kernel_text_phys(addr)?;
        let phys = x86_64::PhysAddr::try_new(leaf_phys).map_err(|_| SyscallError::EFAULT)?;
        let alias_va = mm::page_table::try_phys_to_virt(phys, 1)
            .ok_or(SyscallError::EFAULT)?
            .as_u64();
        Ok((alias_va, text_end))
    }

    #[cfg(not(target_os = "none"))]
    {
        let alias_va = resolve_hosted_alias(addr).ok_or(SyscallError::EACCES)?;
        Ok((alias_va, u64::MAX))
    }
}

/// Validate a livepatch target against the shared kprobe/arch/livepatch blacklist
/// and active kprobe slots so kprobes and livepatches stay strictly mutually exclusive.
pub(crate) fn validate_livepatch_target(addr: u64) -> Result<(), SyscallError> {
    if is_kprobe_blacklisted(addr) {
        return Err(SyscallError::EACCES);
    }
    let _admin = KPROBE_ADMIN_LOCK.lock();
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.addr.load(Ordering::Acquire) == addr
        {
            return Err(SyscallError::EBUSY);
        }
    }
    let _ = resolve_kernel_text_alias_va(addr)?;
    Ok(())
}

/// Atomically inspect and patch a single byte in kernel `.text` through a
/// temporary W^X-safe `RW+NX` text-poke mapping ([`mm::TEXT_POKE_WINDOW_VA`])
/// without ever marking kernel `.text` or its `PML4[273]` direct-map alias
/// writable.
///
/// Write access is established and verified BEFORE `before_write` runs.
/// `before_write` runs under `KPROBE_ADMIN_LOCK` with local IRQs disabled after
/// every blacklist, kprobe-exclusivity, page-table setup, and expected-byte
/// check has passed, immediately before the atomic byte store.
pub(crate) fn livepatch_text_poke_u8(
    addr: u64,
    expected: Option<u8>,
    new_byte: u8,
    mismatch_err: livepatch::Errno,
    before_write: &dyn Fn(),
) -> Result<u8, livepatch::Errno> {
    if is_kprobe_blacklisted(addr) {
        return Err(livepatch::Errno::EINVAL);
    }
    let _admin = KPROBE_ADMIN_LOCK.lock();
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.addr.load(Ordering::Acquire) == addr
        {
            return Err(livepatch::Errno::EBUSY);
        }
    }

    #[cfg(target_os = "none")]
    {
        let (leaf_phys, _) =
            resolve_kernel_text_phys(addr).map_err(|_| livepatch::Errno::EINVAL)?;
        let phys_page =
            x86_64::PhysAddr::try_new(leaf_phys & !0xfff).map_err(|_| livepatch::Errno::EINVAL)?;
        let page_off = leaf_phys & 0xfff;
        mm::with_text_poke_page(phys_page, |poke_page_va| {
            let poke_va = poke_page_va.as_u64().wrapping_add(page_off);
            let was_irq = save_and_disable_irq();
            let current = unsafe { core::ptr::read_volatile(poke_va as *const u8) };
            let matches = match expected {
                Some(exp) => current == exp,
                None => current != INT3_OPCODE,
            };
            if !matches {
                restore_irq(was_irq);
                return Err(mismatch_err);
            }
            before_write();
            unsafe {
                patch_code_byte_atomic(poke_va, new_byte);
            }
            restore_irq(was_irq);
            Ok(current)
        })
        .map_err(|err| match err {
            mm::MapError::FrameAllocationFailed => livepatch::Errno::ENOMEM,
            _ => livepatch::Errno::EINVAL,
        })?
    }

    #[cfg(not(target_os = "none"))]
    {
        let (alias_va, _) =
            resolve_kernel_text_alias_va(addr).map_err(|_| livepatch::Errno::EINVAL)?;
        let was_irq = save_and_disable_irq();
        let current = unsafe { core::ptr::read_volatile(alias_va as *const u8) };
        let matches = match expected {
            Some(exp) => current == exp,
            None => current != INT3_OPCODE,
        };
        if !matches {
            restore_irq(was_irq);
            return Err(mismatch_err);
        }
        before_write();
        unsafe {
            patch_code_byte_atomic(alias_va, new_byte);
        }
        restore_irq(was_irq);
        Ok(current)
    }
}

/// Verify that the `PML4[273]` direct-map alias for a validated kernel `.text`
/// address is mapped strictly `RO+NX` (`PRESENT | NO_EXECUTE`, `!WRITABLE`).
#[cfg(target_os = "none")]
pub fn is_kernel_text_direct_map_ro_nx(addr: u64) -> Result<bool, SyscallError> {
    use x86_64::structures::paging::PageTableFlags;
    use x86_64::{PhysAddr, VirtAddr};

    const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    let (leaf_phys, _) = resolve_kernel_text_phys(addr)?;
    let phys = PhysAddr::try_new(leaf_phys).map_err(|_| SyscallError::EFAULT)?;
    let alias_va = mm::page_table::try_phys_to_virt(phys, 1)
        .ok_or(SyscallError::EFAULT)?
        .as_u64();

    let (cr3_frame, _) = x86_64::registers::control::Cr3::read();
    let cr3_phys = cr3_frame.start_address().as_u64();
    let read_pte = |table_phys: u64, idx: usize| -> Option<(PageTableFlags, u64)> {
        let p = PhysAddr::try_new(table_phys).ok()?;
        let table_va = mm::page_table::try_phys_to_virt(p, 4096)?.as_u64();
        let entry_va = table_va.checked_add((idx as u64) * 8)? as usize;
        let raw = crate::usercopy::probe_read_kernel_u64_ex(entry_va)?;
        Some((
            PageTableFlags::from_bits_truncate(raw),
            raw & PHYS_ADDR_MASK,
        ))
    };

    let v = VirtAddr::try_new(alias_va).map_err(|_| SyscallError::EINVAL)?;
    let (f4, p3_phys) =
        read_pte(cr3_phys, usize::from(v.p4_index())).ok_or(SyscallError::EFAULT)?;
    if !f4.contains(PageTableFlags::PRESENT) || f4.contains(PageTableFlags::HUGE_PAGE) {
        return Err(SyscallError::EFAULT);
    }
    let (f3, p2_phys) = read_pte(p3_phys, usize::from(v.p3_index())).ok_or(SyscallError::EFAULT)?;
    if !f3.contains(PageTableFlags::PRESENT) {
        return Err(SyscallError::EFAULT);
    }
    let leaf_flags = if f3.contains(PageTableFlags::HUGE_PAGE) {
        f3
    } else {
        let (f2, p1_phys) =
            read_pte(p2_phys, usize::from(v.p2_index())).ok_or(SyscallError::EFAULT)?;
        if !f2.contains(PageTableFlags::PRESENT) {
            return Err(SyscallError::EFAULT);
        }
        if f2.contains(PageTableFlags::HUGE_PAGE) {
            f2
        } else {
            let (f1, _) =
                read_pte(p1_phys, usize::from(v.p1_index())).ok_or(SyscallError::EFAULT)?;
            if !f1.contains(PageTableFlags::PRESENT) {
                return Err(SyscallError::EFAULT);
            }
            f1
        }
    };

    Ok(
        leaf_flags.contains(PageTableFlags::PRESENT | PageTableFlags::NO_EXECUTE)
            && !leaf_flags.contains(PageTableFlags::WRITABLE),
    )
}

/// Resolve a validated kernel `.text` virtual address into its backing
/// physical address (bare-metal) or simulated address (hosted) and decode
/// the full x86_64 instruction for out-of-line (XOL) execution.
fn validate_and_decode_kprobe_target(
    addr: u64,
) -> Result<(u64, [u8; MAX_X86_INSN_LEN], usize), SyscallError> {
    if is_kprobe_blacklisted(addr) {
        return Err(SyscallError::EACCES);
    }

    #[cfg(target_os = "none")]
    {
        let (leaf_phys, text_end) = resolve_kernel_text_phys(addr)?;
        let mut opcode_buf = [0u8; MAX_X86_INSN_LEN];
        let mut opcode_len = 0usize;
        for i in 0..opcode_buf.len() {
            let Some(cur_va) = addr.checked_add(i as u64) else {
                break;
            };
            if cur_va >= text_end {
                break;
            }
            let Some(byte) = crate::usercopy::probe_read_kernel_u8_ex(cur_va as usize) else {
                break;
            };
            opcode_buf[opcode_len] = byte;
            opcode_len += 1;
        }
        if opcode_len == 0 {
            return Err(SyscallError::EFAULT);
        }
        if opcode_buf[0] == INT3_OPCODE {
            return Err(SyscallError::EBUSY);
        }
        let insn_len =
            decode_xol_instruction(&opcode_buf[..opcode_len]).ok_or(SyscallError::EINVAL)?;
        Ok((leaf_phys, opcode_buf, insn_len))
    }

    #[cfg(not(target_os = "none"))]
    {
        let hosted_va = resolve_hosted_alias(addr).ok_or(SyscallError::EACCES)?;
        let mut opcode_buf = [0u8; MAX_X86_INSN_LEN];
        let mut opcode_len = 0usize;
        for i in 0..opcode_buf.len() {
            let Some(cur) = addr.checked_add(i as u64).and_then(resolve_hosted_alias) else {
                break;
            };
            opcode_buf[opcode_len] = unsafe { core::ptr::read_volatile(cur as *const u8) };
            opcode_len += 1;
        }
        if opcode_len == 0 {
            return Err(SyscallError::EFAULT);
        }
        if opcode_buf[0] == INT3_OPCODE {
            return Err(SyscallError::EBUSY);
        }
        let insn_len =
            decode_xol_instruction(&opcode_buf[..opcode_len]).ok_or(SyscallError::EINVAL)?;
        Ok((hosted_va, opcode_buf, insn_len))
    }
}

#[cfg(not(target_os = "none"))]
static HOSTED_KPROBE_TEXT_POKE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Atomically patch a single kprobe byte in kernel `.text` via
/// [`mm::with_text_poke_page`] (mapping `TEXT_POKE_WINDOW_VA` strictly BEFORE
/// disabling IRQs or acquiring `slot.step_lock`).
///
/// The `before_write` callback runs with local IRQs disabled and `slot.step_lock`
/// held; if it returns `false`, the byte is NOT written.
fn kprobe_text_poke_u8(
    slot: &KprobeInt3Slot,
    text_phys_or_hosted: u64,
    new_byte: u8,
    before_write: impl FnOnce() -> bool,
) -> Result<bool, SyscallError> {
    #[cfg(target_os = "none")]
    {
        let phys_page = x86_64::PhysAddr::try_new(text_phys_or_hosted & !0xfff)
            .map_err(|_| SyscallError::EFAULT)?;
        let page_off = text_phys_or_hosted & 0xfff;
        mm::with_text_poke_page(phys_page, |poke_page_va| {
            let poke_va = poke_page_va.as_u64().wrapping_add(page_off);
            let was_irq = save_and_disable_irq();
            let applied = {
                let _step = slot.step_lock.lock();
                if before_write() {
                    unsafe {
                        patch_code_byte_atomic(poke_va, new_byte);
                    }
                    true
                } else {
                    false
                }
            };
            restore_irq(was_irq);
            Ok::<bool, SyscallError>(applied)
        })
        .map_err(|err| match err {
            mm::MapError::FrameAllocationFailed => SyscallError::ENOMEM,
            _ => SyscallError::EFAULT,
        })?
    }

    #[cfg(not(target_os = "none"))]
    {
        let was_irq = save_and_disable_irq();
        let applied = {
            let _step = slot.step_lock.lock();
            if before_write() {
                // lint-fetch-add: allow (monotonic hosted test counter)
                HOSTED_KPROBE_TEXT_POKE_COUNT.fetch_add(1, Ordering::AcqRel);
                unsafe {
                    patch_code_byte_atomic(text_phys_or_hosted, new_byte);
                }
                true
            } else {
                false
            }
        };
        restore_irq(was_irq);
        Ok(applied)
    }
}

/// Result of lock-free uprobe PTE translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserUprobeAlias {
    /// PTE is `PRESENT | USER_ACCESSIBLE | !NO_EXECUTE`, non-CoW, and maps to `expected_phys`.
    Ready(u64),
    /// PTE maps to `expected_phys` with valid exec permissions, but a concurrent
    /// `fork()` temporarily marked it CoW (`cow_flag` / `cow_readonly_flag`).
    /// Still executable by readers. Never write through this shared frame.
    CowBusy,
    /// Unmapped, mismatched physical frame, or non-executable.
    Invalid,
}

/// Lock-free page-table walk on explicit `mm_root_phys` for uprobe `#BP`/`#DB`
/// and cross-process thread teardown (`P1-4`, `P0-1`).
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn resolve_user_uprobe_alias_in_mm(
    mm_root_phys: u64,
    user_va: u64,
    expected_phys: u64,
) -> UserUprobeAlias {
    #[cfg(target_os = "none")]
    {
        use x86_64::structures::paging::PageTableFlags;
        use x86_64::{PhysAddr, VirtAddr};

        const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
        if mm_root_phys == 0 || user_va >= 0x0000_8000_0000_0000 {
            return UserUprobeAlias::Invalid;
        }
        let read_pte = |table_phys: u64, idx: usize| -> Option<(PageTableFlags, u64)> {
            let phys = PhysAddr::try_new(table_phys).ok()?;
            let table_va = mm::page_table::try_phys_to_virt(phys, 4096)?.as_u64();
            let entry_va = table_va.checked_add((idx as u64) * 8)? as usize;
            let raw = crate::usercopy::probe_read_kernel_u64_ex(entry_va)?;
            Some((
                PageTableFlags::from_bits_truncate(raw),
                raw & PHYS_ADDR_MASK,
            ))
        };
        let Some(v) = VirtAddr::try_new(user_va).ok() else {
            return UserUprobeAlias::Invalid;
        };
        let req = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        let Some((f4, p3_phys)) = read_pte(mm_root_phys, usize::from(v.p4_index())) else {
            return UserUprobeAlias::Invalid;
        };
        if !f4.contains(req) || f4.contains(PageTableFlags::HUGE_PAGE) {
            return UserUprobeAlias::Invalid;
        }
        let Some((f3, p2_phys)) = read_pte(p3_phys, usize::from(v.p3_index())) else {
            return UserUprobeAlias::Invalid;
        };
        if !f3.contains(req) || f3.contains(PageTableFlags::HUGE_PAGE) {
            return UserUprobeAlias::Invalid;
        }
        let Some((f2, p1_phys)) = read_pte(p2_phys, usize::from(v.p2_index())) else {
            return UserUprobeAlias::Invalid;
        };
        if !f2.contains(req) || f2.contains(PageTableFlags::HUGE_PAGE) {
            return UserUprobeAlias::Invalid;
        }
        let Some((f1, page_phys)) = read_pte(p1_phys, usize::from(v.p1_index())) else {
            return UserUprobeAlias::Invalid;
        };
        if !f1.contains(req) || f1.intersects(PageTableFlags::NO_EXECUTE | PageTableFlags::WRITABLE)
        {
            return UserUprobeAlias::Invalid;
        }
        let full_phys = page_phys | (user_va & 0xfff);
        if expected_phys != 0 && full_phys != expected_phys {
            return UserUprobeAlias::Invalid;
        }
        if f1.contains(crate::fork::cow_flag()) || f1.contains(crate::fork::cow_readonly_flag()) {
            return UserUprobeAlias::CowBusy;
        }
        let Some(phys) = PhysAddr::try_new(full_phys).ok() else {
            return UserUprobeAlias::Invalid;
        };
        match mm::page_table::try_phys_to_virt(phys, 1) {
            Some(va) => UserUprobeAlias::Ready(va.as_u64()),
            None => UserUprobeAlias::Invalid,
        }
    }

    #[cfg(not(target_os = "none"))]
    {
        let _ = mm_root_phys;
        if expected_phys != 0 && expected_phys == user_va {
            match resolve_hosted_alias(user_va) {
                Some(a) => UserUprobeAlias::Ready(a),
                None => UserUprobeAlias::Invalid,
            }
        } else {
            UserUprobeAlias::Invalid
        }
    }
}

/// Validate an executable source or XOL mapping in the active address space.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn resolve_active_user_uprobe_alias(user_va: u64, expected_phys: u64) -> UserUprobeAlias {
    resolve_user_uprobe_alias_in_mm(active_cr3_phys(), user_va, expected_phys)
}

/// Disable local interrupts for a tiny non-allocating critical section and
/// return whether `IF` was previously set.
#[inline]
fn save_and_disable_irq() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let enabled = x86_64::instructions::interrupts::are_enabled();
        if enabled {
            x86_64::instructions::interrupts::disable();
        }
        enabled
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        false
    }
}

#[inline]
fn restore_irq(was_enabled: bool) {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    if was_enabled {
        x86_64::instructions::interrupts::enable();
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    let _ = was_enabled;
}

/// Best-effort lock-free/try-lock task metadata `(tid, tgid, cgroup_id, comm)`
/// for tracing eBPF helpers (`bpf_get_current_{pid_tgid,cgroup_id,comm}`).
///
/// Uses `try_with_process_ref` so zero `Arc` clones/drops occur inside `#BP`/IRQ
/// context (P0-5: never risk running `Process::drop` from trap/IRQ context).
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn try_current_task_trace_meta(cpu: usize) -> (u64, u64, u64, [u8; 16]) {
    let tid = crate::process::current_pid_on_cpu(cpu).unwrap_or(0);
    if tid == 0 {
        return (0, 0, 0, [0u8; 16]);
    }
    if let Some(Some(Some(meta))) = crate::process::try_with_process_ref(tid, |proc_arc| {
        proc_arc.try_lock().map(|p| {
            let mut comm = [0u8; 16];
            let n = p.name.len().min(15);
            comm[..n].copy_from_slice(&p.name.as_bytes()[..n]);
            (tid as u64, p.tgid as u64, p.cgroup_id, comm)
        })
    }) {
        return meta;
    }
    (tid as u64, tid as u64, 0, [0u8; 16])
}

// ============================================================================
// Kprobe `int3` Slots & Per-CPU Single-Step State
// ============================================================================

struct KprobeInt3Slot {
    /// Tiny IRQ-disabled spinlock protecting `state`, `stepping_cpus`, and
    /// slot metadata transitions. Never held across `IRETQ`, callbacks, or
    /// `mm::with_text_poke_page` page-table setup.
    step_lock: Mutex<()>,
    state: AtomicU8,
    id: AtomicU64,
    addr: AtomicU64,
    /// Backing physical address of `addr` on bare-metal (used exclusively with
    /// [`mm::with_text_poke_page`]) or simulated `.text` address in hosted tests.
    text_phys: AtomicU64,
    /// Start address of this slot's W^X `R-X` Execute-Out-Of-Line (XOL) buffer.
    xol_va: AtomicU64,
    /// Decoded length (`1..=15`) of the original instruction copied into `xol_va`.
    insn_len: AtomicU8,
    symbol_offset: AtomicU64,
    orig_byte: AtomicU8,
    kind: AtomicU8,
    stepping_cpus: AtomicU32,
    in_flight: AtomicU32,
    hits: AtomicU64,
    nmissed: AtomicU64,
    perf_event_id: AtomicU64,
    /// Lock-free fallback flag set when a non-sleepable perf retirement cannot
    /// fit into `DEFERRED_PERF_PROBE_REMOVALS` or when kprobe disarm transiently
    /// fails; reaped by `reap_deferred_perf_probes()`.
    /// Identity-tagged deferred removal marker (`0` = none, otherwise the exact
    /// monotonic `slot.id` requested for deferred removal when the perf probe
    /// overflow queue is saturated). Prevents ABA/slot-reuse mismatches.
    deferred_remove_id: AtomicU64,
    name_len: AtomicU8,
    symbol_len: AtomicU8,
    name: Mutex<[u8; 32]>,
    symbol: Mutex<[u8; 64]>,
    #[cfg(not(target_os = "none"))]
    hosted_xol_buf: UnsafeCell<[u8; 16]>,
}

#[cfg(not(target_os = "none"))]
unsafe impl Sync for KprobeInt3Slot {}

impl KprobeInt3Slot {
    const fn empty() -> Self {
        Self {
            step_lock: Mutex::new(()),
            state: AtomicU8::new(SLOT_EMPTY),
            id: AtomicU64::new(0),
            addr: AtomicU64::new(0),
            text_phys: AtomicU64::new(0),
            xol_va: AtomicU64::new(0),
            insn_len: AtomicU8::new(0),
            symbol_offset: AtomicU64::new(0),
            orig_byte: AtomicU8::new(0),
            kind: AtomicU8::new(0),
            stepping_cpus: AtomicU32::new(0),
            in_flight: AtomicU32::new(0),
            hits: AtomicU64::new(0),
            nmissed: AtomicU64::new(0),
            perf_event_id: AtomicU64::new(0),
            deferred_remove_id: AtomicU64::new(0),
            name_len: AtomicU8::new(0),
            symbol_len: AtomicU8::new(0),
            name: Mutex::new([u8::MIN; 32]),
            symbol: Mutex::new([u8::MIN; 64]),
            #[cfg(not(target_os = "none"))]
            hosted_xol_buf: UnsafeCell::new([INT3_OPCODE; 16]),
        }
    }
}

/// Maximum nested Ring-0 kprobe single-step depth per CPU (`normal -> #PF/#NM -> #NMI` etc., P0-4).
const MAX_KPROBE_NEST: usize = 8;

struct PendingKprobeStep {
    slot_idx: AtomicUsize,
    slot_id: AtomicU64,
    addr: AtomicU64,
    xol_va: AtomicU64,
    insn_len: AtomicU8,
    saved_if: AtomicBool,
    saved_tf: AtomicBool,
}

impl PendingKprobeStep {
    const fn empty() -> Self {
        Self {
            slot_idx: AtomicUsize::new(0),
            slot_id: AtomicU64::new(0),
            addr: AtomicU64::new(0),
            xol_va: AtomicU64::new(0),
            insn_len: AtomicU8::new(0),
            saved_if: AtomicBool::new(false),
            saved_tf: AtomicBool::new(false),
        }
    }
}

struct PendingKprobeStack {
    depth: AtomicUsize,
    frames: [PendingKprobeStep; MAX_KPROBE_NEST],
}

impl PendingKprobeStack {
    const fn empty() -> Self {
        Self {
            depth: AtomicUsize::new(0),
            frames: [const { PendingKprobeStep::empty() }; MAX_KPROBE_NEST],
        }
    }
}

static KPROBE_ADMIN_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_INT3_KPROBES: AtomicUsize = AtomicUsize::new(0);
static KPROBE_SLOTS: [KprobeInt3Slot; MAX_INT3_KPROBES] =
    [const { KprobeInt3Slot::empty() }; MAX_INT3_KPROBES];
#[cfg(target_os = "none")]
static KPROBE_XOL_REGIONS: Mutex<[Option<mm::KernelJitExecRegion>; MAX_INT3_KPROBES]> =
    Mutex::new([const { None }; MAX_INT3_KPROBES]);
static PENDING_KPROBE_STACK: [PendingKprobeStack; MAX_PROBE_CPUS] =
    [const { PendingKprobeStack::empty() }; MAX_PROBE_CPUS];
static KPROBE_IN_HANDLER: [AtomicBool; MAX_PROBE_CPUS] =
    [const { AtomicBool::new(false) }; MAX_PROBE_CPUS];

/// Fast lock-free check for `#BP` Ring-0 entry.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn has_active_int3_kprobes() -> bool {
    ACTIVE_INT3_KPROBES.load(Ordering::Acquire) != 0
}

/// Maximum byte offset from a registered kernel symbol entry allowed for
/// kprobe installation (#441 `kc-ebpf-probes-kexec-8`).
const MAX_KPROBE_SYMBOL_OFFSET: u64 = 4096;

/// Decode the byte length of an x86_64 instruction for forward symbol-offset
/// boundary walking. Extends [`decode_xol_layout`] with common control-flow
/// encodings (`call`/`jmp`/`jcc`/`ret`) that may precede the probed offset in
/// a function body, while still failing closed on unrecognized opcodes.
fn decode_boundary_insn_len(bytes: &[u8]) -> Option<usize> {
    if let Some(layout) = decode_xol_layout(bytes) {
        return Some(layout.len);
    }
    if bytes.is_empty() || bytes[0] == INT3_OPCODE {
        return None;
    }
    let mut idx = 0usize;
    let mut has_66 = false;
    while idx < bytes.len() && idx < 4 {
        match bytes[idx] {
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => idx += 1,
            0x66 => {
                has_66 = true;
                idx += 1;
            }
            _ => break,
        }
    }
    if idx < bytes.len() && (0x40..=0x4F).contains(&bytes[idx]) {
        idx += 1;
    }
    let &op = bytes.get(idx)?;
    let end = match op {
        // RET (`C3`), NOP/PAUSE already handled; RET imm16 (`C2`)
        0xC3 => {
            if has_66 {
                return None;
            }
            idx + 1
        }
        0xC2 => {
            if has_66 {
                return None;
            }
            idx + 3
        }
        // Short Jcc (`70..=7F`), short JMP (`EB`), LOOP*/JRCXZ (`E0..=E3`)
        0x70..=0x7F | 0xE0..=0xE3 | 0xEB => idx + 2,
        // Near CALL rel32 (`E8`), near JMP rel32 (`E9`): fail closed on `0x66`
        // operand-size override (`rel16` vs `rel32` width divergence).
        0xE8 | 0xE9 => {
            if has_66 {
                return None;
            }
            idx + 5
        }
        // Near Jcc rel32 (`0F 80..=8F`): fail closed on `0x66` prefix.
        0x0F => match bytes.get(idx + 1).copied()? {
            0x80..=0x8F if !has_66 => idx + 6,
            _ => return None,
        },
        _ => return None,
    };
    if end > idx && end <= bytes.len() && end <= MAX_X86_INSN_LEN {
        Some(end)
    } else {
        None
    }
}

/// Read up to [`MAX_X86_INSN_LEN`] bytes from validated kernel `.text` at
/// `addr`, substituting the saved original opcode byte for any currently armed
/// or disarming kprobe slot so instruction-boundary walking works even when
/// another kprobe is already active earlier in the same function.
/// Caller MUST hold `KPROBE_ADMIN_LOCK`.
fn read_kprobe_walk_window(addr: u64, text_end: u64, out: &mut [u8; MAX_X86_INSN_LEN]) -> usize {
    let mut len = 0usize;
    for i in 0..out.len() {
        let Some(cur_va) = addr.checked_add(i as u64) else {
            break;
        };
        if cur_va >= text_end {
            break;
        }
        #[cfg(target_os = "none")]
        let Some(mut byte) = crate::usercopy::probe_read_kernel_u8_ex(cur_va as usize) else {
            break;
        };
        #[cfg(not(target_os = "none"))]
        let mut byte = {
            let Some(hosted_va) = resolve_hosted_alias(cur_va) else {
                break;
            };
            unsafe { core::ptr::read_volatile(hosted_va as *const u8) }
        };
        if byte == INT3_OPCODE {
            for slot in KPROBE_SLOTS.iter() {
                let st = slot.state.load(Ordering::Acquire);
                if st != SLOT_EMPTY && slot.addr.load(Ordering::Acquire) == cur_va {
                    byte = slot.orig_byte.load(Ordering::Acquire);
                    break;
                }
            }
        }
        out[len] = byte;
        len += 1;
    }
    len
}

/// Walk x86_64 instructions forward from function symbol entry `base` to
/// `target_addr` and reject any mid-instruction, out-of-symbol, or undecodable
/// offset with `EINVAL` (#441 `kc-ebpf-probes-kexec-8`).
/// Caller MUST hold `KPROBE_ADMIN_LOCK`.
fn verify_kprobe_instruction_boundary(
    base: u64,
    target_addr: u64,
    max_symbol_size: Option<u64>,
) -> Result<(), SyscallError> {
    if target_addr < base {
        return Err(SyscallError::EINVAL);
    }
    let offset = target_addr - base;
    if let Some(limit) = max_symbol_size {
        if offset >= limit {
            return Err(SyscallError::EINVAL);
        }
    }
    if offset == 0 {
        return Ok(());
    }
    if offset > MAX_KPROBE_SYMBOL_OFFSET {
        return Err(SyscallError::EINVAL);
    }
    #[cfg(target_os = "none")]
    let (_, text_end) = resolve_kernel_text_phys(base)?;
    #[cfg(not(target_os = "none"))]
    let text_end = {
        let _ = resolve_hosted_alias(base).ok_or(SyscallError::EACCES)?;
        u64::MAX
    };

    let mut cur = base;
    let mut window = [0u8; MAX_X86_INSN_LEN];
    while cur < target_addr {
        let wlen = read_kprobe_walk_window(cur, text_end, &mut window);
        if wlen == 0 {
            return Err(SyscallError::EINVAL);
        }
        let insn_len = decode_boundary_insn_len(&window[..wlen]).ok_or(SyscallError::EINVAL)?;
        cur = cur
            .checked_add(insn_len as u64)
            .ok_or(SyscallError::EINVAL)?;
    }
    if cur == target_addr {
        Ok(())
    } else {
        Err(SyscallError::EINVAL)
    }
}

/// Install and arm a real `int3` (`0xCC`) kprobe at validated kernel `.text` address `addr`.
/// Returns the unique kprobe slot ID on success.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn install_int3_kprobe(
    name: &str,
    symbol: &str,
    symbol_offset: u64,
    addr: u64,
    kind: ProbeKind,
    perf_event_id: u64,
) -> Result<u64, SyscallError> {
    if kind == ProbeKind::Return {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if symbol.is_empty() || symbol_offset > MAX_KPROBE_SYMBOL_OFFSET {
        return Err(SyscallError::EINVAL);
    }
    let sym_base = addr
        .checked_sub(symbol_offset)
        .ok_or(SyscallError::EINVAL)?;
    let _admin = KPROBE_ADMIN_LOCK.lock();

    if livepatch::is_target_registered(addr as usize) {
        return Err(SyscallError::EBUSY);
    }

    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.addr.load(Ordering::Acquire) == addr
        {
            return Err(SyscallError::EBUSY);
        }
    }

    let sym_bound = match trace::probes::resolve_kernel_symbol_bounds(symbol) {
        Some((resolved_base, bound)) => {
            if resolved_base != sym_base {
                return Err(SyscallError::EINVAL);
            }
            bound
        }
        None => None,
    };
    if let Some(limit) = sym_bound {
        if symbol_offset >= limit {
            return Err(SyscallError::EINVAL);
        }
    }
    if symbol_offset > 0 {
        verify_kprobe_instruction_boundary(sym_base, addr, sym_bound)?;
    }

    let (text_phys, insn_buf, insn_len) = validate_and_decode_kprobe_target(addr)?;
    if let Some(limit) = sym_bound {
        let Some(insn_end) = symbol_offset.checked_add(insn_len as u64) else {
            return Err(SyscallError::EINVAL);
        };
        if insn_end > limit {
            return Err(SyscallError::EINVAL);
        }
    }
    let orig_byte = insn_buf[0];
    let slot_id = next_probe_slot_id()?;

    let (slot_idx, slot) = KPROBE_SLOTS
        .iter()
        .enumerate()
        .find(|(_, s)| s.state.load(Ordering::Acquire) == SLOT_EMPTY)
        .ok_or(SyscallError::ENOSPC)?;

    let mut xol_code = [INT3_OPCODE; 16];
    xol_code[..insn_len].copy_from_slice(&insn_buf[..insn_len]);

    #[cfg(target_os = "none")]
    let xol_region = mm::map_bpf_jit_code(&xol_code).map_err(|err| match err {
        mm::MapError::FrameAllocationFailed => SyscallError::ENOMEM,
        _ => SyscallError::EFAULT,
    })?;
    #[cfg(target_os = "none")]
    let xol_va = xol_region.entry_addr();

    #[cfg(not(target_os = "none"))]
    let xol_va = unsafe {
        let buf = &mut *slot.hosted_xol_buf.get();
        *buf = xol_code;
        buf.as_ptr() as usize as u64
    };

    {
        let mut nbuf = slot.name.lock();
        nbuf.fill(0);
        let nlen = name.len().min(nbuf.len());
        nbuf[..nlen].copy_from_slice(&name.as_bytes()[..nlen]);
        slot.name_len.store(nlen as u8, Ordering::Relaxed);
    }
    {
        let mut sbuf = slot.symbol.lock();
        sbuf.fill(0);
        let slen = symbol.len().min(sbuf.len());
        sbuf[..slen].copy_from_slice(&symbol.as_bytes()[..slen]);
        slot.symbol_len.store(slen as u8, Ordering::Relaxed);
    }

    #[cfg(target_os = "none")]
    {
        let prev = KPROBE_XOL_REGIONS.lock()[slot_idx].replace(xol_region);
        debug_assert!(prev.is_none());
    }
    #[cfg(not(target_os = "none"))]
    let _ = slot_idx;

    let poke_res = kprobe_text_poke_u8(slot, text_phys, INT3_OPCODE, || {
        slot.id.store(slot_id, Ordering::Relaxed);
        slot.addr.store(addr, Ordering::Relaxed);
        slot.text_phys.store(text_phys, Ordering::Relaxed);
        slot.xol_va.store(xol_va, Ordering::Relaxed);
        slot.insn_len.store(insn_len as u8, Ordering::Relaxed);
        slot.symbol_offset.store(symbol_offset, Ordering::Relaxed);
        slot.orig_byte.store(orig_byte, Ordering::Relaxed);
        slot.kind.store(0, Ordering::Relaxed);
        slot.stepping_cpus.store(0, Ordering::Relaxed);
        slot.in_flight.store(0, Ordering::Relaxed);
        slot.hits.store(0, Ordering::Relaxed);
        slot.nmissed.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(perf_event_id, Ordering::Relaxed);
        // Clear any stale deferred-remove ID left from a previously retired slot
        // before publishing the new `slot.id` and `SLOT_ARMED`.
        let _ = slot
            .deferred_remove_id
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur != slot_id).then_some(0)
            });
        slot.state.store(SLOT_ARMED, Ordering::Release);
        // lint-fetch-add: allow (bounded by MAX_INT3_KPROBES = 64)
        ACTIVE_INT3_KPROBES.fetch_add(1, Ordering::AcqRel);
        true
    });
    if let Err(err) = poke_res {
        #[cfg(target_os = "none")]
        let stale_xol = KPROBE_XOL_REGIONS.lock()[slot_idx].take();
        drop(_admin);
        #[cfg(target_os = "none")]
        drop(stale_xol);
        return Err(err);
    }
    sync_all_cores_icache();
    Ok(slot_id)
}

#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn disarm_kprobe_slot(
    slot_idx: usize,
    slot: &KprobeInt3Slot,
    admin: spin::MutexGuard<'_, ()>,
) -> Result<(), SyscallError> {
    let slot_id = slot.id.load(Ordering::Acquire);
    let text_phys = slot.text_phys.load(Ordering::Acquire);
    let orig = slot.orig_byte.load(Ordering::Acquire);
    if slot.state.load(Ordering::Acquire) != SLOT_ARMED || text_phys == 0 {
        return Err(SyscallError::ENOENT);
    }

    // Map `TEXT_POKE_WINDOW_VA` BEFORE disabling IRQs or taking `step_lock`.
    // Because `#BP`/`#DB` execute out-of-line in `xol_va` and never write `.text`,
    // restoring `orig_byte` unconditionally here is race-free even when remote
    // CPUs are currently stepping this slot's XOL instruction.
    let ok = kprobe_text_poke_u8(slot, text_phys, orig, || {
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
            false
        } else {
            // Keep `SLOT_DISARMING` visible to racing `#BP` handlers (P0-2).
            slot.state.store(SLOT_DISARMING, Ordering::Release);
            true
        }
    })?;
    if !ok {
        return Err(SyscallError::ENOENT);
    }

    // The disarming slot reserves its address against both livepatch and
    // new installs. No other remover can claim it. Drop the spinlock before
    // a handler drain can yield to a task that needs this same lock.
    drop(admin);
    // Cross-CPU serializing IPI ensures every remote CPU observes `orig_byte`
    // and flushes any prefetched `0xCC` before we drain & retire the slot.
    sync_all_cores_icache();

    // Wait until EVERY in-flight `#BP` handler and XOL single-stepping CPU completes
    // (P0-3: never free or unmap the slot's XOL page while `in_flight > 0 || stepping_cpus > 0`).
    while slot.in_flight.load(Ordering::Acquire) != 0
        || slot.stepping_cpus.load(Ordering::Acquire) != 0
    {
        core::hint::spin_loop();
        crate::scheduler_hook::cond_resched();
    }

    // Second cross-CPU barrier guarantees no CPU is entering `#BP` from a stale
    // pre-restore `0xCC` right before `SLOT_DISARMING -> SLOT_EMPTY`.
    sync_all_cores_icache();

    let admin2 = KPROBE_ADMIN_LOCK.lock();
    if slot.state.load(Ordering::Acquire) != SLOT_DISARMING
        || slot.id.load(Ordering::Acquire) != slot_id
    {
        return Err(SyscallError::ENOENT);
    }
    let was_irq2 = save_and_disable_irq();
    {
        let _step = slot.step_lock.lock();
        slot.addr.store(0, Ordering::Relaxed);
        slot.text_phys.store(0, Ordering::Relaxed);
        slot.xol_va.store(0, Ordering::Relaxed);
        slot.insn_len.store(0, Ordering::Relaxed);
        slot.id.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(0, Ordering::Relaxed);
        let _ = slot.deferred_remove_id.compare_exchange(
            slot_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        let _ = ACTIVE_INT3_KPROBES
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }
    restore_irq(was_irq2);

    #[cfg(target_os = "none")]
    let retired_xol = KPROBE_XOL_REGIONS.lock()[slot_idx].take();
    #[cfg(not(target_os = "none"))]
    let _ = slot_idx;

    // Release `KPROBE_ADMIN_LOCK` before dropping `KernelJitExecRegion` so its
    // page-table unmap + cross-CPU TLB shootdown runs completely unlocked.
    drop(admin2);
    #[cfg(target_os = "none")]
    drop(retired_xol);
    Ok(())
}

/// Remove and unpatch an armed `int3` kprobe by its slot ID.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn remove_int3_kprobe(slot_id: u64) -> Result<(), SyscallError> {
    if slot_id == 0 {
        return Err(SyscallError::ENOENT);
    }
    let admin = KPROBE_ADMIN_LOCK.lock();
    for (slot_idx, slot) in KPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return disarm_kprobe_slot(slot_idx, slot, admin);
        }
    }
    Err(SyscallError::ENOENT)
}

/// Remove and unpatch a tracefs-owned (`perf_event_id == 0`) `int3` kprobe by name (P1-7).
/// A software-only registration has no slot. Once a slot matches, propagate
/// every disarm error, including `ENOENT` from inconsistent slot metadata.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn remove_int3_kprobe_by_name(name: &str) -> Result<(), SyscallError> {
    let admin = KPROBE_ADMIN_LOCK.lock();
    for (slot_idx, slot) in KPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.perf_event_id.load(Ordering::Acquire) != 0
        {
            continue;
        }
        let nlen = slot.name_len.load(Ordering::Relaxed) as usize;
        let matches = {
            let nbuf = slot.name.lock();
            nlen <= nbuf.len() && &nbuf[..nlen] == name.as_bytes()
        };
        if matches {
            return disarm_kprobe_slot(slot_idx, slot, admin);
        }
    }
    Ok(())
}

/// Return hit count for an armed kprobe slot ID.
pub fn kprobe_slot_hits(slot_id: u64) -> u64 {
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return slot.hits.load(Ordering::Acquire);
        }
    }
    0
}

/// Handle a Ring-0 `#BP` (`int3`) exception.
///
/// Called from `arch::interrupts::breakpoint_handler` with `IF=0` on the `#BP` IST stack.
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn handle_kprobe_breakpoint(
    rip_after_int3: u64,
    regs: &ProbePtRegs,
    rflags: &mut u64,
) -> Option<u64> {
    if !has_active_int3_kprobes() {
        return None;
    }
    let probe_addr = rip_after_int3.wrapping_sub(1);
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);

    let mut matched_idx = None;
    for (idx, slot) in KPROBE_SLOTS.iter().enumerate() {
        let st = slot.state.load(Ordering::Acquire);
        if (st == SLOT_ARMED || st == SLOT_DISARMING)
            && slot.addr.load(Ordering::Acquire) == probe_addr
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let slot_idx = matched_idx?;
    let slot = &KPROBE_SLOTS[slot_idx];
    let pstack = &PENDING_KPROBE_STACK[cpu];

    let (slot_id, perf_event_id, sym_offset, kind_raw, frame_depth, xol_va, insn_len, skip_handler) = {
        let _step = slot.step_lock.lock();
        if slot.addr.load(Ordering::Acquire) != probe_addr {
            return None;
        }
        let st = slot.state.load(Ordering::Acquire);
        if st == SLOT_DISARMING {
            // P0-2: Disarming race — `orig_byte` was already restored via
            // `mm::with_text_poke_page`; rewind `RIP` cleanly without setting `TF`.
            return Some(probe_addr);
        }
        if st != SLOT_ARMED {
            return None;
        }
        let xol_va = slot.xol_va.load(Ordering::Acquire);
        let insn_len = slot.insn_len.load(Ordering::Acquire);
        if xol_va == 0 || insn_len == 0 {
            return None;
        }
        let cur_depth = pstack.depth.load(Ordering::Acquire);
        if cur_depth >= MAX_KPROBE_NEST {
            // Architecturally unreachable on x86_64 (nesting depth 8); never
            // write to `.text` from `#BP`.
            // lint-fetch-add: allow (monotonic u64 nmissed counter)
            slot.nmissed.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut already_on_stack = false;
        for i in 0..cur_depth.min(MAX_KPROBE_NEST) {
            if pstack.frames[i].slot_idx.load(Ordering::Relaxed) == slot_idx {
                already_on_stack = true;
                break;
            }
        }
        // XOL keeps `0xCC` armed continuously in `.text` without any write in
        // `#BP`, removing both the RO direct-map write and the SMP miss window.
        // lint-fetch-add: allow (bounded by CPU count * MAX_KPROBE_NEST)
        slot.stepping_cpus.fetch_add(1, Ordering::AcqRel);
        // lint-fetch-add: allow (bounded by CPU count * MAX_KPROBE_NEST)
        slot.in_flight.fetch_add(1, Ordering::AcqRel);
        if already_on_stack {
            // lint-fetch-add: allow (monotonic u64 nmissed counter)
            slot.nmissed.fetch_add(1, Ordering::Relaxed);
        } else {
            // lint-fetch-add: allow (monotonic u64 hit counter)
            slot.hits.fetch_add(1, Ordering::Relaxed);
        }
        (
            slot.id.load(Ordering::Acquire),
            slot.perf_event_id.load(Ordering::Acquire),
            slot.symbol_offset.load(Ordering::Relaxed),
            slot.kind.load(Ordering::Relaxed),
            cur_depth,
            xol_va,
            insn_len,
            already_on_stack,
        )
    };

    if !skip_handler {
        if KPROBE_IN_HANDLER[cpu]
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            let mut sym_copy = [0u8; 64];
            let mut sym_len = 0usize;
            if let Some(sbuf) = slot.symbol.try_lock() {
                sym_len = (slot.symbol_len.load(Ordering::Relaxed) as usize).min(sym_copy.len());
                sym_copy[..sym_len].copy_from_slice(&sbuf[..sym_len]);
            }
            let sym_str = core::str::from_utf8(&sym_copy[..sym_len]).unwrap_or("");
            let kind = if kind_raw == 0 {
                ProbeKind::Entry
            } else {
                ProbeKind::Return
            };
            let (tid, tgid, cgroup_id, comm) = try_current_task_trace_meta(cpu);
            if !sym_str.is_empty() {
                let _ = trace::probes::dispatch_kprobe_at(
                    sym_str,
                    Some(sym_offset),
                    kind,
                    tid,
                    regs.rdi,
                    regs.rsi,
                );
            }
            let mut fixed_regs = *regs;
            fixed_regs.rip = probe_addr;
            crate::syscall::uring_security::dispatch_probe_bpf_and_perf(
                false,
                slot_id,
                perf_event_id,
                probe_addr,
                tid,
                tgid,
                cgroup_id,
                comm,
                cpu as u32,
                &fixed_regs,
            );
            KPROBE_IN_HANDLER[cpu].store(false, Ordering::Release);
        } else {
            // lint-fetch-add: allow (monotonic u64 nmissed counter)
            slot.nmissed.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Push nested `PendingKprobeStep` frame BEFORE releasing `in_flight` (P0-3, P0-4).
    let saved_if = (*rflags & RFLAGS_IF) != 0;
    let saved_tf = (*rflags & RFLAGS_TF) != 0;
    let frame = &pstack.frames[frame_depth];
    frame.slot_idx.store(slot_idx, Ordering::Relaxed);
    frame.slot_id.store(slot_id, Ordering::Relaxed);
    frame.addr.store(probe_addr, Ordering::Relaxed);
    frame.xol_va.store(xol_va, Ordering::Relaxed);
    frame.insn_len.store(insn_len, Ordering::Relaxed);
    frame.saved_if.store(saved_if, Ordering::Relaxed);
    frame.saved_tf.store(saved_tf, Ordering::Relaxed);
    pstack.depth.store(frame_depth + 1, Ordering::Release);

    let _ = slot
        .in_flight
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));

    *rflags = (*rflags | RFLAGS_TF) & !RFLAGS_IF;
    Some(xol_va)
}

#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn pending_kprobe_stack() -> &'static PendingKprobeStack {
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);
    &PENDING_KPROBE_STACK[cpu]
}

/// An execution breakpoint at the displaced instruction precedes its execution.
/// The debug handler must keep TF set when it resumes that instruction with RF.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn at_kprobe_xol_start(rip: u64) -> bool {
    let stack = pending_kprobe_stack();
    let depth = stack.depth.load(Ordering::Acquire);
    depth != 0 && stack.frames[depth - 1].xol_va.load(Ordering::Relaxed) == rip
}

/// Complete a Ring-0 kprobe XOL single-step (`DR6.BS`) trap on the current CPU
/// (LIFO nesting, P0-4) and redirect `rip` from `xol_va + insn_len` back to
/// `probe_addr + insn_len` without ever writing to kernel `.text`.
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn handle_kprobe_singlestep(rip: &mut u64, rflags: &mut u64) -> bool {
    let pstack = pending_kprobe_stack();
    let cur_depth = pstack.depth.load(Ordering::Acquire);
    if cur_depth == 0 {
        return false;
    }
    let top_idx = cur_depth - 1;
    let frame = &pstack.frames[top_idx];
    let slot_idx = frame.slot_idx.load(Ordering::Relaxed);
    let slot_id = frame.slot_id.load(Ordering::Relaxed);
    let probe_addr = frame.addr.load(Ordering::Relaxed);
    let xol_va = frame.xol_va.load(Ordering::Relaxed);
    let insn_len = frame.insn_len.load(Ordering::Relaxed) as u64;
    // Only linear instructions are admitted by decode_xol_instruction. A
    // completed step must be exactly at the end, never in the slot padding,
    // an enclosing frame, or an unrelated interrupted kernel context.
    if xol_va.checked_add(insn_len) != Some(*rip) {
        return false;
    }
    let saved_if = frame.saved_if.load(Ordering::Relaxed);
    let saved_tf = frame.saved_tf.load(Ordering::Relaxed);
    pstack.depth.store(top_idx, Ordering::Release);

    if let Some(slot) = KPROBE_SLOTS.get(slot_idx) {
        let _step = slot.step_lock.lock();
        if slot.id.load(Ordering::Acquire) == slot_id {
            let _ = slot
                .stepping_cpus
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
        }
    }

    // Redirect RIP from the XOL slot back to the instruction immediately
    // following the probed instruction in kernel `.text`.
    *rip = probe_addr.wrapping_add(insn_len);

    if saved_tf {
        *rflags |= RFLAGS_TF;
    } else {
        *rflags &= !RFLAGS_TF;
    }
    if saved_if {
        *rflags |= RFLAGS_IF;
    } else {
        *rflags &= !RFLAGS_IF;
    }
    true
}

/// Bare-metal regression self-test for `kc-ebpf-probes-kexec-3`:
/// arms a real `int3` kprobe on [`kprobe_selftest_target`] via
/// [`mm::with_text_poke_page`], invokes it twice to exercise `#BP` -> XOL ->
/// `#DB`, verifies hit count and return values, disarms it, and asserts the
/// `PML4[273]` direct-map alias stays strictly `RO+NX` throughout.
#[cfg(target_os = "none")]
pub fn run_kprobe_text_poke_selftest() -> Result<(), &'static str> {
    let target_addr = kprobe_selftest_target as *const () as usize as u64;
    if !is_kernel_text_direct_map_ro_nx(target_addr)
        .map_err(|_| "failed to inspect kprobe_selftest_target direct-map PTE before arm")?
    {
        return Err("kprobe_selftest_target direct-map alias was not RO+NX before arm");
    }

    let slot_id = install_int3_kprobe(
        "kprobe_selftest",
        "kprobe_selftest_target",
        0,
        target_addr,
        ProbeKind::Entry,
        0,
    )
    .map_err(|_| "install_int3_kprobe failed on kprobe_selftest_target")?;

    let armed_ro_nx = is_kernel_text_direct_map_ro_nx(target_addr);
    let r1 = kprobe_selftest_target(19, 23);
    let r2 = kprobe_selftest_target(100, 23);
    let hits = kprobe_slot_hits(slot_id);
    let disarm_res = remove_int3_kprobe(slot_id);
    let after_ro_nx = is_kernel_text_direct_map_ro_nx(target_addr);
    let r3 = kprobe_selftest_target(5, 6);

    if armed_ro_nx != Ok(true) {
        return Err("kprobe_selftest_target direct-map alias lost RO+NX while armed");
    }
    if r1 != 42 || r2 != 123 {
        return Err("kprobe_selftest_target returned wrong result under XOL single-step");
    }
    if hits != 2 {
        return Err("kprobe_selftest_target did not record 2 kprobe hits");
    }
    if disarm_res.is_err() {
        return Err("remove_int3_kprobe failed on kprobe_selftest_target");
    }
    if after_ro_nx != Ok(true) {
        return Err("kprobe_selftest_target direct-map alias lost RO+NX after disarm");
    }
    if r3 != 11 {
        return Err("kprobe_selftest_target returned wrong result after disarm");
    }
    Ok(())
}

/// Hosted compile-check stub for [`run_kprobe_text_poke_selftest`].
#[cfg(not(target_os = "none"))]
pub fn run_kprobe_text_poke_selftest() -> Result<(), &'static str> {
    Ok(())
}

// ============================================================================
// Uprobe `int3` Slots (Address-Space Keyed) & Per-TID Single-Step State
// ============================================================================

struct UprobeInt3Slot {
    step_lock: Mutex<()>,
    state: AtomicU8,
    id: AtomicU64,
    /// Thread-group ID owning this address space (shared by all `CLONE_VM` siblings).
    tgid: AtomicU64,
    /// Physical root page-table address (`memory_space`) of the target address space (`0` in hosted tests).
    mm_root_phys: AtomicU64,
    user_va: AtomicU64,
    pinned_phys: AtomicU64,
    file_offset: AtomicU64,
    orig_byte: AtomicU8,
    kind: AtomicU8,
    xol_va: AtomicU64,
    xol_phys: AtomicU64,
    insn_len: AtomicU8,
    stepping_threads: AtomicU32,
    in_flight: AtomicU32,
    pending_disarm: AtomicBool,
    /// Identity-tagged deferred removal marker (`0` = none, otherwise the exact
    /// monotonic `slot.id` requested for deferred removal when the perf probe
    /// overflow queue is saturated). Prevents ABA/slot-reuse mismatches.
    deferred_remove_id: AtomicU64,
    hits: AtomicU64,
    perf_event_id: AtomicU64,
    name_len: AtomicU8,
    path_len: AtomicU8,
    name: Mutex<[u8; 32]>,
    binary_path: Mutex<[u8; 128]>,
}

impl UprobeInt3Slot {
    const fn empty() -> Self {
        Self {
            step_lock: Mutex::new(()),
            state: AtomicU8::new(SLOT_EMPTY),
            id: AtomicU64::new(0),
            tgid: AtomicU64::new(0),
            mm_root_phys: AtomicU64::new(0),
            user_va: AtomicU64::new(0),
            pinned_phys: AtomicU64::new(0),
            file_offset: AtomicU64::new(0),
            orig_byte: AtomicU8::new(0),
            kind: AtomicU8::new(0),
            xol_va: AtomicU64::new(0),
            xol_phys: AtomicU64::new(0),
            insn_len: AtomicU8::new(0),
            stepping_threads: AtomicU32::new(0),
            in_flight: AtomicU32::new(0),
            pending_disarm: AtomicBool::new(false),
            deferred_remove_id: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            perf_event_id: AtomicU64::new(0),
            name_len: AtomicU8::new(0),
            path_len: AtomicU8::new(0),
            name: Mutex::new([0u8; 32]),
            binary_path: Mutex::new([0u8; 128]),
        }
    }

    #[inline]
    fn matches_as(&self, tgid: u64, cr3_phys: u64) -> bool {
        let slot_root = self.mm_root_phys.load(Ordering::Acquire);
        if slot_root != 0 && cr3_phys != 0 {
            slot_root == cr3_phys
        } else {
            self.tgid.load(Ordering::Acquire) == tgid
        }
    }
}

// Each live TID has its own stack. A reference prevents slot reuse, so the
// index alone identifies the original instruction even after disarm.
const MAX_UPROBE_NEST: usize = 16;

#[derive(Clone, Copy)]
struct UprobeStepEntry {
    slot_idx: u8,
    sig_depth: u16,
}

impl UprobeStepEntry {
    const fn empty() -> Self {
        Self {
            slot_idx: 0,
            sig_depth: 0,
        }
    }
}

struct UprobeSteps {
    entries: [UprobeStepEntry; MAX_UPROBE_NEST],
    depth: usize,
}

static UPROBE_STEPS: [Mutex<UprobeSteps>; crate::process::PID_MAX + 1] = [const {
    Mutex::new(UprobeSteps {
        entries: [UprobeStepEntry::empty(); MAX_UPROBE_NEST],
        depth: 0,
    })
};
    crate::process::PID_MAX + 1];

/// Lock-free authoritative per-TID signal-frame nesting depth mirrored from
/// `SignalFrameTracker::depth()`. Updated unconditionally on every signal-frame
/// transition so depth never goes stale across probe-free intervals.
static UPROBE_SIG_DEPTH: [AtomicU16; crate::process::PID_MAX + 1] =
    [const { AtomicU16::new(0) }; crate::process::PID_MAX + 1];

#[cfg(target_os = "none")]
static REAP_WORK_ARMED: AtomicBool = AtomicBool::new(false);
static RETIRED_REAP_READY: AtomicBool = AtomicBool::new(false);

/// Serialize process-context operations across fork retries, PTE changes and
/// handler drains. Trap paths use only the IRQ-safe per-slot locks. Contenders
/// sleep rather than spinning on a descheduled owner.
struct ProbeAdmin {
    state: AtomicU8,
    wait: net::WaitQueue,
}

struct ProbeAdminGuard<'a>(&'a ProbeAdmin);

impl ProbeAdmin {
    const FREE: u8 = 0;
    const OWNED: u8 = 1;
    const CONTENDED: u8 = 2;

    const fn new() -> Self {
        Self {
            state: AtomicU8::new(Self::FREE),
            wait: net::WaitQueue::new_const(),
        }
    }

    fn acquire(&self) -> ProbeAdminGuard<'_> {
        if self
            .state
            .compare_exchange(
                Self::FREE,
                Self::OWNED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            return ProbeAdminGuard(self);
        }
        loop {
            // Snapshot before publishing contention. An unlock either lets
            // us acquire via swap or advances the epoch before we park.
            let epoch = self.wait.wake_epoch();
            if let Some(guard) = self.acquire_or_mark_contended() {
                return guard;
            }
            if !matches!(
                crate::syscall::wait_queue_uninterruptible_since(&self.wait, epoch, None),
                net::WaitOutcome::Woken
            ) {
                crate::scheduler_hook::cond_resched();
            }
        }
    }

    fn acquire_or_mark_contended(&self) -> Option<ProbeAdminGuard<'_>> {
        if self.state.swap(Self::CONTENDED, Ordering::AcqRel) == Self::FREE {
            Some(ProbeAdminGuard(self))
        } else {
            None
        }
    }
}

impl Drop for ProbeAdminGuard<'_> {
    fn drop(&mut self) {
        if self.0.state.swap(ProbeAdmin::FREE, Ordering::Release) == ProbeAdmin::CONTENDED {
            self.0.wait.wake_all();
        }
    }
}

static UPROBE_ADMIN: ProbeAdmin = ProbeAdmin::new();
static ACTIVE_INT3_UPROBES: AtomicUsize = AtomicUsize::new(0);
static UPROBE_SLOTS: [UprobeInt3Slot; MAX_INT3_UPROBES] =
    [const { UprobeInt3Slot::empty() }; MAX_INT3_UPROBES];

/// Fast lock-free check for Ring-3 `#BP` / `munmap` / `mremap` / `exit` / `fork`.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn has_active_int3_uprobes() -> bool {
    ACTIVE_INT3_UPROBES.load(Ordering::Acquire) != 0
}

fn resolve_target_tgid_and_root_checked(
    target_pid: ProcessId,
    expected_target_gen: Option<(u64, u64)>,
) -> Result<(u64, u64), SyscallError> {
    if let Some((exp_pid_gen, exp_mm_exec_gen)) = expected_target_gen {
        let Some(arc) = crate::process::get_process(target_pid) else {
            return Err(SyscallError::ESRCH);
        };
        let p = arc.lock();
        if !p.is_perf_target_eligible()
            || p.generation != exp_pid_gen
            || p.mm.exec_gen() != exp_mm_exec_gen
        {
            return Err(SyscallError::ESRCH);
        }
        #[cfg(target_os = "none")]
        {
            return Ok((p.tgid as u64, p.memory_space as u64));
        }
        #[cfg(not(target_os = "none"))]
        {
            return Ok((p.tgid as u64, 0));
        }
    }
    #[cfg(target_os = "none")]
    {
        if let Some(arc) = crate::process::get_process(target_pid) {
            let p = arc.lock();
            return Ok((p.tgid as u64, p.memory_space as u64));
        }
        Ok((target_pid as u64, 0))
    }
    #[cfg(not(target_os = "none"))]
    {
        Ok((target_pid as u64, 0))
    }
}

#[inline]
fn active_cr3_phys() -> u64 {
    #[cfg(target_os = "none")]
    {
        let (cr3_frame, _) = x86_64::registers::control::Cr3::read();
        cr3_frame.start_address().as_u64()
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

fn patch_user_code_byte_for_pid_with_hook<F>(
    target_pid: ProcessId,
    user_va: u64,
    new_byte: Option<u8>,
    expected_existing_byte: Option<u8>,
    force_cow_restore: bool,
    on_atomic_commit: F,
) -> Result<(u8, u64), SyscallError>
where
    F: FnMut(
        u8,
        u64,
        u64,
        &mut dyn FnMut() -> Result<(), SyscallError>,
    ) -> Result<(), SyscallError>,
{
    patch_user_code_byte_for_pid_with_hook_for_gen(
        target_pid,
        user_va,
        new_byte,
        expected_existing_byte,
        force_cow_restore,
        None,
        on_atomic_commit,
    )
}

fn patch_user_code_byte_for_pid_with_hook_for_gen<F>(
    target_pid: ProcessId,
    user_va: u64,
    new_byte: Option<u8>,
    expected_existing_byte: Option<u8>,
    force_cow_restore: bool,
    expected_target_gen: Option<(u64, u64)>,
    mut on_atomic_commit: F,
) -> Result<(u8, u64), SyscallError>
where
    F: FnMut(
        u8,
        u64,
        u64,
        &mut dyn FnMut() -> Result<(), SyscallError>,
    ) -> Result<(), SyscallError>,
{
    #[cfg(target_os = "none")]
    {
        crate::syscall::ptrace::patch_user_uprobe_byte_cow_for_gen(
            target_pid,
            user_va,
            new_byte,
            expected_existing_byte,
            force_cow_restore,
            expected_target_gen,
            on_atomic_commit,
        )
    }
    #[cfg(not(target_os = "none"))]
    {
        if let Some((exp_pid_gen, exp_mm_exec_gen)) = expected_target_gen {
            let Some(arc) = crate::process::get_process(target_pid) else {
                return Err(SyscallError::ESRCH);
            };
            let p = arc.lock();
            if !p.is_perf_target_eligible()
                || p.generation != exp_pid_gen
                || p.mm.exec_gen() != exp_mm_exec_gen
            {
                return Err(SyscallError::ESRCH);
            }
        }
        let alias = resolve_hosted_alias(user_va).ok_or(SyscallError::EFAULT)?;
        let cur = unsafe { core::ptr::read_volatile(alias as *const u8) };
        if !force_cow_restore {
            if let Some(exp) = expected_existing_byte {
                if cur != exp {
                    return Err(SyscallError::EINVAL);
                }
            } else {
                let mut opcode_buf = [0u8; 6];
                let mut opcode_len = 0usize;
                for i in 0..opcode_buf.len() {
                    let Some(a) = user_va.checked_add(i as u64).and_then(resolve_hosted_alias)
                    else {
                        break;
                    };
                    opcode_buf[opcode_len] = unsafe { core::ptr::read_volatile(a as *const u8) };
                    opcode_len += 1;
                }
                if opcode_len == 0 {
                    return Err(SyscallError::EFAULT);
                }
                if opcode_buf[0] == INT3_OPCODE {
                    return Err(SyscallError::EBUSY);
                }
                if !is_probe_opcode_safe(&opcode_buf[..opcode_len]) {
                    return Err(SyscallError::EINVAL);
                }
            }
        }
        let mut commit_fn = || -> Result<(), SyscallError> {
            if let Some(nb) = new_byte {
                unsafe {
                    patch_code_byte_atomic(alias, nb);
                }
            }
            Ok(())
        };
        #[cfg(test)]
        if expected_existing_byte == Some(INT3_OPCODE) {
            if let Some(err) = HOSTED_INJECT_RESTORE_ERR.lock().take() {
                return Err(err);
            }
        }
        #[cfg(test)]
        let reported_phys = if expected_existing_byte == Some(INT3_OPCODE) {
            let injected = HOSTED_INJECT_DISARM_NEW_PHYS.swap(0, Ordering::AcqRel);
            if injected != 0 {
                injected
            } else {
                user_va
            }
        } else {
            user_va
        };
        #[cfg(not(test))]
        let reported_phys = user_va;
        on_atomic_commit(cur, reported_phys, 0, &mut commit_fn)?;
        Ok((cur, reported_phys))
    }
}

fn patch_user_code_byte_for_pid(
    target_pid: ProcessId,
    user_va: u64,
    new_byte: Option<u8>,
    expected_existing_byte: Option<u8>,
    force_cow_restore: bool,
) -> Result<(u8, u64), SyscallError> {
    patch_user_code_byte_for_pid_with_hook(
        target_pid,
        user_va,
        new_byte,
        expected_existing_byte,
        force_cow_restore,
        |_orig, _phys, _root, commit| commit(),
    )
}

/// Re-arm `0xCC` at `(user_va, phys_addr)` while the caller holds `slot.step_lock`
/// with `IF=0` and `slot.state == SLOT_ARMED`.
#[inline]
fn rearm_uprobe_byte_at_phys(user_va: u64, phys_addr: u64) {
    #[cfg(target_os = "none")]
    {
        let _ = user_va;
        if let Ok(phys) = x86_64::PhysAddr::try_new(phys_addr) {
            if let Some(direct) = mm::page_table::try_phys_to_virt(phys, 1) {
                unsafe {
                    patch_code_byte_atomic(direct.as_u64(), INT3_OPCODE);
                }
            }
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = phys_addr;
        if let Some(alias) = resolve_hosted_alias(user_va) {
            unsafe {
                patch_code_byte_atomic(alias, INT3_OPCODE);
            }
        }
    }
}

/// Update `pinned_phys` (and re-arm `0xCC` if `SLOT_ARMED`)
/// for every sibling uprobe slot sharing `(tgid, live_root_phys, page_base)` whose
/// `step_lock` is currently held in `guards`. Must be called only AFTER
/// `commit_pte_and_byte()` succeeds inside the same `(IF=0)` critical section so
/// a 4 KiB CoW `ReplaceFrame(P0 -> P1)` never leaves sibling slots on the same
/// page with a stale `pinned_phys` (Round-5 P0-1).
fn sync_same_page_sibling_uprobe_slots(
    guards: &[Option<spin::MutexGuard<'_, ()>>; MAX_INT3_UPROBES],
    primary_slot_idx: usize,
    tgid: u64,
    live_root_phys: u64,
    page_base: u64,
    new_page_phys: u64,
) {
    for (i, guard_opt) in guards.iter().enumerate() {
        if i == primary_slot_idx || guard_opt.is_none() {
            continue;
        }
        let sib = &UPROBE_SLOTS[i];
        let sib_st = sib.state.load(Ordering::Acquire);
        if (sib_st != SLOT_ARMED && sib_st != SLOT_DISARMING)
            || !sib.matches_as(tgid, live_root_phys)
        {
            continue;
        }
        let sib_va = sib.user_va.load(Ordering::Acquire);
        if (sib_va & !0xfff) != page_base {
            continue;
        }
        let sib_new_phys = new_page_phys | (sib_va & 0xfff);
        sib.pinned_phys.store(sib_new_phys, Ordering::Release);
        if sib_st == SLOT_ARMED {
            rearm_uprobe_byte_at_phys(sib_va, sib_new_phys);
        }
    }
}

/// Read only the portion of the instruction in the locked executable leaf.
/// Never decode bytes from a physically adjacent, unrelated frame.
fn uprobe_bytes(phys: u64) -> Result<([u8; MAX_X86_INSN_LEN], usize), SyscallError> {
    let mut bytes = [0; MAX_X86_INSN_LEN];
    let limit = bytes.len().min(4096 - (phys as usize & 4095));
    #[cfg(target_os = "none")]
    let alias = mm::try_phys_to_virt(x86_64::PhysAddr::new(phys), limit as u64)
        .ok_or(SyscallError::EFAULT)?
        .as_u64();
    let mut n = 0;
    while n < limit {
        #[cfg(not(target_os = "none"))]
        let Some(alias) = resolve_hosted_alias(phys + n as u64).map(|_| phys) else {
            break;
        };
        bytes[n] = unsafe { core::ptr::read_volatile((alias as *const u8).add(n)) };
        n += 1;
    }
    Ok((bytes, n))
}

fn xol_code(
    insn: &[u8],
    disp: Option<usize>,
    from: u64,
    to: u64,
) -> Result<[u8; MAX_X86_INSN_LEN + 1], SyscallError> {
    let mut code = [INT3_OPCODE; MAX_X86_INSN_LEN + 1];
    code[..insn.len()].copy_from_slice(insn);
    if let Some(offset) = disp {
        // Both next-RIPs include the same instruction length (including
        // trailing immediates), so only the delta between starts is needed.
        let field: &mut [u8; 4] = (&mut code[offset..offset + 4]).try_into().unwrap();
        let old = i32::from_le_bytes(*field);
        *field = i32::try_from(old as i64 + from as i64 - to as i64)
            .map_err(|_| SyscallError::ERANGE)?
            .to_le_bytes();
    }
    Ok(code)
}

#[cfg(test)]
static HOSTED_INJECT_RESTORE_ERR: Mutex<Option<SyscallError>> = Mutex::new(None);

#[cfg(test)]
static HOSTED_INJECT_DISARM_NEW_PHYS: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_os = "none"))]
static HOSTED_XOL: [Mutex<[u8; MAX_X86_INSN_LEN + 1]>; MAX_INT3_UPROBES] =
    [const { Mutex::new([INT3_OPCODE; MAX_X86_INSN_LEN + 1]) }; MAX_INT3_UPROBES];

#[cfg(target_os = "none")]
const XOL_VMA: crate::syscall::MmapEntry = crate::syscall::MmapEntry::from_len_flags(
    4096,
    crate::syscall::MMAP_REGION_FLAG_PROT_READ | crate::syscall::MMAP_REGION_FLAG_PROT_EXEC,
);

#[cfg(target_os = "none")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnmapXolOutcome {
    Reclaimed,
    MmGone,
    Busy,
    NotOwned,
}

/// Publish a fully initialized, private RX page and atomically mark `slot` as
/// `SLOT_INSTALLING` under the same `MmState` lock so concurrent memory syscalls
/// observe XOL ownership immediately without a TOCTOU gap.
#[allow(clippy::too_many_arguments)]
fn map_uprobe_xol(
    slot: &UprobeInt3Slot,
    tgid: u64,
    target: ProcessId,
    root: u64,
    user_va: u64,
    insn: &[u8],
    disp: Option<usize>,
    slot_idx: usize,
    expected_target_gen: Option<(u64, u64)>,
) -> Result<(u64, u64), SyscallError> {
    #[cfg(not(target_os = "none"))]
    {
        if let Some((exp_pid_gen, exp_mm_exec_gen)) = expected_target_gen {
            let task = crate::process::get_process(target).ok_or(SyscallError::ESRCH)?;
            let proc = task.lock();
            if !proc.is_perf_target_eligible()
                || proc.generation != exp_pid_gen
                || proc.mm.exec_gen() != exp_mm_exec_gen
            {
                return Err(SyscallError::ESRCH);
            }
        }
        let va = (user_va & !4095) + (slot_idx as u64 + 1) * 4096;
        *HOSTED_XOL[slot_idx].lock() = xol_code(insn, disp, user_va, va)?;
        let was_irq = save_and_disable_irq();
        {
            let _step = slot.step_lock.lock();
            slot.tgid.store(tgid, Ordering::Relaxed);
            slot.mm_root_phys.store(root, Ordering::Relaxed);
            slot.user_va.store(0, Ordering::Relaxed);
            slot.xol_va.store(va, Ordering::Relaxed);
            slot.xol_phys.store(va, Ordering::Relaxed);
            slot.state.store(SLOT_INSTALLING, Ordering::Release);
            // lint-fetch-add: allow (bounded by MAX_INT3_UPROBES = 64)
            ACTIVE_INT3_UPROBES.fetch_add(1, Ordering::AcqRel);
        }
        restore_irq(was_irq);
        Ok((va, va))
    }
    #[cfg(target_os = "none")]
    {
        use crate::{cgroup, process, syscall};
        use x86_64::structures::paging::{Page, PageTableFlags};
        use x86_64::VirtAddr;
        let _ = slot_idx;
        let task = process::get_process(target).ok_or(SyscallError::ESRCH)?;
        let proc = task.lock();
        if proc.memory_space as u64 != root
            || proc.exec_in_progress
            || proc.teardown_claimed.load(Ordering::Acquire)
            || expected_target_gen.is_some_and(|(exp_pid_gen, exp_mm_exec_gen)| {
                proc.generation != exp_pid_gen
                    || proc.mm.exec_gen() != exp_mm_exec_gen
                    || !proc.is_perf_target_eligible()
            })
        {
            return Err(SyscallError::ESRCH);
        }
        let mut mm = proc.mm.lock();
        if expected_target_gen.is_some_and(|(_, exp_mm_exec_gen)| mm.mm_exec_gen != exp_mm_exec_gen)
        {
            return Err(SyscallError::ESRCH);
        }
        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if mm.mmap_regions.len() >= syscall::runtime_max_map_count()
            || mm
                .vm_charged_bytes
                .saturating_add(mm.elf_charged_bytes)
                .saturating_add(4096)
                > proc.effective_rlimit(process::RLIMIT_AS).rlim_cur
        {
            return Err(SyscallError::ENOMEM);
        }
        let exclude = [
            crate::elf_loader::user_mapping_reserved_window(),
            (mm.brk_grow_resv_lo, mm.brk_grow_resv_hi),
            (mm.brk_start, mm.brk),
            (mm.vvar_va, mm.vvar_va.saturating_add(4096)),
            (mm.vdso_va, mm.vdso_va.saturating_add(4096)),
            (user_va as usize & !4095, (user_va as usize & !4095) + 4096),
        ];
        // Restrict the search itself to the signed disp32 window.
        let mut lo = crate::usercopy::MMAP_MIN_ADDR;
        let mut hi = crate::usercopy::USER_SPACE_TOP - 4096;
        if let Some(i) = disp {
            let target =
                user_va as i64 + i32::from_le_bytes(insn[i..i + 4].try_into().unwrap()) as i64;
            lo = lo.max((target - i32::MAX as i64).max(0) as usize);
            hi = hi.min((target - i32::MIN as i64 + 4096) as usize);
        }
        let va = mm
            .find_free_vma_gap(user_va as usize, 4096, 4096, lo, hi, &exclude)
            .ok_or(SyscallError::ENOMEM)?;
        let code = xol_code(insn, disp, user_va, va as u64)?;
        mm.mmap_regions
            .try_insert(va, XOL_VMA)
            .map_err(|_| SyscallError::ENOMEM)?;
        if let Err(e) = mm.update_madv_flags(va, va + 4096, process::VMA_MADV_DONTFORK, 0) {
            mm.mmap_regions.remove(&va);
            return Err(e);
        }
        let result = (|| {
            let mut alloc = syscall::RecordingFrameAllocator::new();
            let frame = alloc.allocate_data_frame().ok_or(SyscallError::ENOMEM)?;
            let phys = frame.start_address();
            let Some(alias) = mm::try_phys_to_virt(phys, 4096) else {
                alloc.deallocate_frame(frame);
                return Err(SyscallError::EFAULT);
            };
            // SAFETY: exclusive newly allocated frame, initialized before mapping.
            unsafe {
                core::ptr::write_bytes(alias.as_mut_ptr::<u8>(), INT3_OPCODE, 4096);
                core::ptr::copy_nonoverlapping(code.as_ptr(), alias.as_mut_ptr::<u8>(), code.len());
            }
            if cgroup::try_charge_memory(proc.cgroup_id, 4096).is_err() {
                alloc.deallocate_frame(frame);
                return Err(SyscallError::ENOMEM);
            }
            let flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            // SAFETY: the locked target owns both roots and the empty VMA gap.
            let mapped = unsafe {
                mm::page_table::with_user_root_manager_sync(
                    root,
                    proc.user_memory_space as u64,
                    |mgr| {
                        let page = Page::containing_address(VirtAddr::new(va as u64));
                        if !mgr.page_slot_is_unused(page) {
                            return (false, false);
                        }
                        (mgr.map_page(page, frame, flags, &mut alloc).is_ok(), true)
                    },
                )
            };
            let tables = alloc.take_pt_frames();
            if !tables.is_empty() {
                cgroup::charge_memory_forced(proc.cgroup_id, tables.len() as u64 * 4096);
                mm.record_pt_charge(&tables);
            }
            if mapped != Some(true) {
                cgroup::uncharge_memory(proc.cgroup_id, 4096);
                mm::memory::FrameAllocator::new().deallocate_frame(frame);
                return Err(SyscallError::ENOMEM);
            }
            Ok((va as u64, phys.as_u64()))
        })();
        if let Ok((xol_va, xol_phys)) = result {
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(4096);
            // Publish `SLOT_INSTALLING` while still holding `MmState` lock so
            // concurrent memory syscalls cannot observe an unprotected XOL VMA.
            let was_irq = save_and_disable_irq();
            {
                let _step = slot.step_lock.lock();
                slot.tgid.store(tgid, Ordering::Relaxed);
                slot.mm_root_phys.store(root, Ordering::Relaxed);
                slot.user_va.store(0, Ordering::Relaxed);
                slot.xol_va.store(xol_va, Ordering::Relaxed);
                slot.xol_phys.store(xol_phys, Ordering::Relaxed);
                slot.state.store(SLOT_INSTALLING, Ordering::Release);
                // lint-fetch-add: allow (bounded by MAX_INT3_UPROBES = 64)
                ACTIVE_INT3_UPROBES.fetch_add(1, Ordering::AcqRel);
            }
            restore_irq(was_irq);
        } else {
            mm.mmap_regions.remove(&va);
            mm.clear_madv_flags_range(va, va + 4096);
        }
        result
    }
}

#[cfg(target_os = "none")]
fn unmap_uprobe_xol(tgid: ProcessId, root: u64, va: u64, phys: u64) -> UnmapXolOutcome {
    use x86_64::{
        structures::paging::{Page, PhysFrame},
        PhysAddr, VirtAddr,
    };
    if va == 0 || phys == 0 {
        return UnmapXolOutcome::NotOwned;
    }
    // A detached mm is reclaimed by normal address-space teardown. Never
    // unmap a replacement VMA or a different frame at a recycled address.
    for _ in 0..64 {
        let Some(tid) = crate::process::find_live_tid_for_mm_root(tgid, root) else {
            return UnmapXolOutcome::MmGone;
        };
        let Some(task) = crate::process::get_process(tid) else {
            crate::scheduler_hook::cond_resched();
            continue;
        };
        let proc = task.lock();
        if proc.memory_space as u64 != root || proc.teardown_claimed.load(Ordering::Acquire) {
            drop(proc);
            crate::scheduler_hook::cond_resched();
            continue;
        }
        let mut mm = proc.mm.lock();
        if mm.fork_in_progress {
            drop(mm);
            drop(proc);
            crate::scheduler_hook::cond_resched();
            continue;
        }
        let base = va as usize;
        let Some(&entry) = mm.mmap_regions.get(&base) else {
            return UnmapXolOutcome::NotOwned;
        };
        if entry.without_mlocked() != XOL_VMA {
            return UnmapXolOutcome::NotOwned;
        }
        let was_mlocked = entry.is_mlocked();
        let addr = VirtAddr::new(va);
        // SAFETY: Process and MmState pin the target roots and serialize VMA
        // mutation. Verify ownership, detach the leaf + prune empty tables, and
        // execute the synchronous cross-CPU shootdown inside PT_LOCK before
        // releasing PT_LOCK or freeing any frame.
        let unmap_res = unsafe {
            mm::page_table::with_user_root_manager_sync(
                root,
                proc.user_memory_space as u64,
                |mgr| {
                    let matches = mgr
                        .lookup_present_leaf_mut(Page::containing_address(addr))
                        .is_ok_and(|leaf| leaf.frame().start_address().as_u64() == phys);
                    if !matches {
                        return ((None, [None, None], 0usize), false);
                    }
                    let triple = mgr.unmap_single_user_page_and_prune_no_flush(addr);
                    if triple.0.is_some() || triple.2 > 0 {
                        mm::flush_address_space_page(PhysAddr::new(root), addr);
                    }
                    (triple, false)
                },
            )
        };
        let Some((Some(frame), pruned, pruned_len)) = unmap_res else {
            return UnmapXolOutcome::NotOwned;
        };
        mm.mmap_regions.remove(&base);
        mm.clear_madv_flags_range(base, base + 4096);
        mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(4096);
        if was_mlocked {
            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(4096);
        }
        let mut total_uncharge = 4096u64;
        if mm.pt_ledger_authoritative && pruned_len > 0 {
            let pt_freed = mm.reclaim_pt_charges(
                pruned
                    .iter()
                    .take(pruned_len)
                    .flatten()
                    .map(|f| f.start_address().as_u64()),
            );
            if pt_freed > 0 {
                mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                total_uncharge = total_uncharge.saturating_add(pt_freed);
            }
        }
        crate::cgroup::uncharge_memory(proc.cgroup_id, total_uncharge);
        drop(mm);
        drop(proc);
        if crate::fork::PAGE_REF_COUNT
            .release(phys as usize)
            .should_free_unmapped()
        {
            mm::memory::FrameAllocator::new().deallocate_frame(frame);
        }
        if pruned_len > 0 {
            let mut buf = [PhysFrame::containing_address(PhysAddr::new(0)); 2];
            let mut n = 0usize;
            for f in pruned.iter().take(pruned_len).flatten() {
                buf[n] = *f;
                n += 1;
            }
            if n > 0 {
                // SAFETY: pruned tables were proven 100% zero and TLB-flushed.
                unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&buf[..n]) };
            }
        }
        return UnmapXolOutcome::Reclaimed;
    }
    UnmapXolOutcome::Busy
}

/// Install and arm a real `int3` (`0xCC`) uprobe on the address space of `target_pid` at `user_va`.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn install_int3_uprobe(
    name: &str,
    target_pid: ProcessId,
    user_va: u64,
    binary_path: &str,
    file_offset: u64,
    kind: ProbeKind,
    perf_event_id: u64,
) -> Result<u64, SyscallError> {
    install_int3_uprobe_for_gen(
        name,
        target_pid,
        user_va,
        binary_path,
        file_offset,
        kind,
        perf_event_id,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn install_int3_uprobe_for_gen(
    name: &str,
    target_pid: ProcessId,
    user_va: u64,
    binary_path: &str,
    file_offset: u64,
    kind: ProbeKind,
    perf_event_id: u64,
    expected_target_gen: Option<(u64, u64)>,
) -> Result<u64, SyscallError> {
    if kind == ProbeKind::Return {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if user_va < 0x1000 || user_va >= 0x0000_8000_0000_0000 {
        return Err(SyscallError::EINVAL);
    }
    let _admin = UPROBE_ADMIN.acquire();
    let (tgid, mm_root_phys) =
        resolve_target_tgid_and_root_checked(target_pid, expected_target_gen)?;
    reap_retired_uprobes();

    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.matches_as(tgid, mm_root_phys)
            && ((slot.state.load(Ordering::Acquire) != SLOT_RETIRED
                && slot.user_va.load(Ordering::Acquire) == user_va)
                || slot.xol_va.load(Ordering::Acquire) == user_va & !4095)
        {
            return Err(SyscallError::EBUSY);
        }
    }

    let slot_id = next_probe_slot_id()?;
    let (slot_idx, slot) = UPROBE_SLOTS
        .iter()
        .enumerate()
        .find(|(_, s)| s.state.load(Ordering::Acquire) == SLOT_EMPTY)
        .ok_or(SyscallError::ENOSPC)?;

    {
        let mut nbuf = slot.name.lock();
        nbuf.fill(0);
        let nlen = name.len().min(nbuf.len());
        nbuf[..nlen].copy_from_slice(&name.as_bytes()[..nlen]);
        slot.name_len.store(nlen as u8, Ordering::Relaxed);
    }
    {
        let mut pbuf = slot.binary_path.lock();
        pbuf.fill(0);
        let plen = binary_path.len().min(pbuf.len());
        pbuf[..plen].copy_from_slice(&binary_path.as_bytes()[..plen]);
        slot.path_len.store(plen as u8, Ordering::Relaxed);
    }

    // Snapshot under the same user-leaf checks as installation. Revalidate
    // the full instruction below after dropping locks to build the RX page.
    let mut captured = None;
    let result = patch_user_code_byte_for_pid_with_hook_for_gen(
        target_pid,
        user_va,
        None,
        None,
        false,
        expected_target_gen,
        |_, phys, root, _commit| {
            if root != mm_root_phys {
                return Err(SyscallError::ESRCH);
            }
            captured = Some(uprobe_bytes(phys)?);
            // Abort the prepared CoW plan. Only the final atomic commit
            // below may replace a frame shared with sibling probes.
            Err(SyscallError::EAGAIN)
        },
    );
    let snapshot = match (result, captured) {
        (Err(SyscallError::EAGAIN), Some(bytes)) => bytes,
        (Err(e), _) => return Err(e),
        _ => return Err(SyscallError::EIO),
    };
    let layout = decode_xol_layout(&snapshot.0[..snapshot.1]).ok_or(SyscallError::EINVAL)?;
    let len = layout.len;
    let insn = &snapshot.0[..len];
    if rip_rel_overlaps_probe_byte(layout, insn) {
        return Err(SyscallError::EINVAL);
    }
    for other in &UPROBE_SLOTS {
        let other_st = other.state.load(Ordering::Acquire);
        if (other_st == SLOT_ARMED || other_st == SLOT_DISARMING)
            && other.matches_as(tgid, mm_root_phys)
        {
            let start = other.user_va.load(Ordering::Relaxed);
            if start < user_va + len as u64
                && user_va < start + other.insn_len.load(Ordering::Relaxed) as u64
            {
                return Err(SyscallError::EBUSY);
            }
        }
    }
    let (xol_va, xol_phys) = map_uprobe_xol(
        slot,
        tgid,
        target_pid,
        mm_root_phys,
        user_va,
        insn,
        layout.rip_disp,
        slot_idx,
        expected_target_gen,
    )?;

    // P0-1 / P0-2 / Round-5 P0-1: Hold `Process -> MmState -> AS_PT_LOCK` across
    // opcode check, CoW break, slot publication (`SLOT_INSTALLING -> SLOT_ARMED`),
    // PTE replacement, sibling same-page `pinned_phys` sync, and atomic `0xCC` patching
    // inside ONE leaf `(IF=0)` critical section locking all same-page slots in ascending
    // index order.
    let page_base = user_va & !0xfff;
    let armed = patch_user_code_byte_for_pid_with_hook_for_gen(
        target_pid,
        user_va,
        Some(INT3_OPCODE),
        None,
        false,
        expected_target_gen,
        |orig_byte, pinned_phys, live_root_phys, commit_pte_and_byte| {
            // Reject if target switched address spaces (e.g. concurrent `execve`)
            // between resolving `user_va` and locking `Process -> MmState -> AS_PT_LOCK`.
            if live_root_phys != mm_root_phys {
                return Err(SyscallError::ESRCH);
            }
            let (now, n) = uprobe_bytes(pinned_phys)?;
            if n < len || &now[..len] != insn {
                return Err(SyscallError::EAGAIN);
            }
            // The pending CoW frame may differ from the live source. Check
            // source permissions here, then pin the committed physical address.
            #[cfg(target_os = "none")]
            if matches!(
                resolve_user_uprobe_alias_in_mm(live_root_phys, user_va, 0),
                UserUprobeAlias::Invalid
            ) || !matches!(
                resolve_user_uprobe_alias_in_mm(live_root_phys, xol_va, xol_phys),
                UserUprobeAlias::Ready(_)
            ) {
                return Err(SyscallError::EAGAIN);
            }
            let was_irq = save_and_disable_irq();
            let res = {
                let mut guards: [Option<spin::MutexGuard<'_, ()>>; MAX_INT3_UPROBES] =
                    [const { None }; MAX_INT3_UPROBES];
                for (i, s) in UPROBE_SLOTS.iter().enumerate() {
                    let s_st = s.state.load(Ordering::Acquire);
                    if i == slot_idx
                        || ((s_st == SLOT_ARMED || s_st == SLOT_DISARMING)
                            && s.matches_as(tgid, live_root_phys)
                            && (s.user_va.load(Ordering::Acquire) & !0xfff) == page_base)
                    {
                        guards[i] = Some(s.step_lock.lock());
                    }
                }
                slot.id.store(slot_id, Ordering::Relaxed);
                slot.tgid.store(tgid, Ordering::Relaxed);
                slot.mm_root_phys.store(live_root_phys, Ordering::Relaxed);
                slot.user_va.store(user_va, Ordering::Relaxed);
                slot.pinned_phys.store(pinned_phys, Ordering::Relaxed);
                slot.file_offset.store(file_offset, Ordering::Relaxed);
                slot.orig_byte.store(orig_byte, Ordering::Relaxed);
                slot.kind.store(0, Ordering::Relaxed);
                slot.xol_va.store(xol_va, Ordering::Relaxed);
                slot.xol_phys.store(xol_phys, Ordering::Relaxed);
                slot.insn_len.store(len as u8, Ordering::Relaxed);
                slot.stepping_threads.store(0, Ordering::Relaxed);
                slot.in_flight.store(0, Ordering::Relaxed);
                slot.pending_disarm.store(false, Ordering::Relaxed);
                let _ = slot.deferred_remove_id.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |cur| (cur != slot_id).then_some(0),
                );
                slot.hits.store(0, Ordering::Relaxed);
                slot.perf_event_id.store(perf_event_id, Ordering::Relaxed);
                slot.state.store(SLOT_ARMED, Ordering::Release);
                match commit_pte_and_byte() {
                    Ok(()) => {
                        sync_same_page_sibling_uprobe_slots(
                            &guards,
                            slot_idx,
                            tgid,
                            live_root_phys,
                            page_base,
                            pinned_phys & !0xfff,
                        );
                        Ok(())
                    }
                    Err(e) => {
                        // Revert to `SLOT_INSTALLING` while keeping XOL ownership active
                        // until rollback below unmaps the XOL page and frees the slot.
                        slot.id.store(0, Ordering::Relaxed);
                        slot.user_va.store(0, Ordering::Relaxed);
                        slot.pinned_phys.store(0, Ordering::Relaxed);
                        slot.insn_len.store(0, Ordering::Relaxed);
                        slot.perf_event_id.store(0, Ordering::Relaxed);
                        slot.state.store(SLOT_INSTALLING, Ordering::Release);
                        Err(e)
                    }
                }
            };
            restore_irq(was_irq);
            res
        },
    );
    if let Err(e) = armed {
        #[cfg(target_os = "none")]
        let unmap_outcome = unmap_uprobe_xol(tgid as ProcessId, mm_root_phys, xol_va, xol_phys);
        #[cfg(target_os = "none")]
        if unmap_outcome == UnmapXolOutcome::Busy {
            // Leave XOL protected in `SLOT_RETIRED` so deferred reaping retries unmap.
            let was_irq = save_and_disable_irq();
            {
                let _step = slot.step_lock.lock();
                slot.id.store(0, Ordering::Relaxed);
                slot.user_va.store(0, Ordering::Relaxed);
                slot.pinned_phys.store(0, Ordering::Relaxed);
                slot.insn_len.store(0, Ordering::Relaxed);
                slot.perf_event_id.store(0, Ordering::Relaxed);
                slot.state.store(SLOT_RETIRED, Ordering::Release);
            }
            restore_irq(was_irq);
            schedule_uprobe_reap(10);
            return Err(e);
        }
        let was_irq = save_and_disable_irq();
        {
            let _step = slot.step_lock.lock();
            clear_uprobe_slot_locked(slot);
        }
        restore_irq(was_irq);
        return Err(e);
    }

    sync_all_cores_icache();
    Ok(slot_id)
}

/// Clear all metadata on `slot`, transition to `SLOT_EMPTY`, and decrement
/// `ACTIVE_INT3_UPROBES`. Caller MUST hold `UPROBE_ADMIN`, `IF=0`, and `slot.step_lock`.
fn clear_uprobe_slot_locked(slot: &UprobeInt3Slot) {
    let old_id = slot.id.swap(0, Ordering::AcqRel);
    slot.tgid.store(0, Ordering::Relaxed);
    slot.mm_root_phys.store(0, Ordering::Relaxed);
    slot.user_va.store(0, Ordering::Relaxed);
    slot.pinned_phys.store(0, Ordering::Relaxed);
    slot.file_offset.store(0, Ordering::Relaxed);
    slot.orig_byte.store(0, Ordering::Relaxed);
    slot.kind.store(0, Ordering::Relaxed);
    slot.xol_va.store(0, Ordering::Relaxed);
    slot.xol_phys.store(0, Ordering::Relaxed);
    slot.insn_len.store(0, Ordering::Relaxed);
    slot.stepping_threads.store(0, Ordering::Relaxed);
    slot.in_flight.store(0, Ordering::Relaxed);
    slot.pending_disarm.store(false, Ordering::Relaxed);
    if old_id != 0 {
        let _ = slot.deferred_remove_id.compare_exchange(
            old_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    slot.hits.store(0, Ordering::Relaxed);
    slot.perf_event_id.store(0, Ordering::Relaxed);
    slot.state.store(SLOT_EMPTY, Ordering::Release);
    let _ =
        ACTIVE_INT3_UPROBES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
}

// Called with UPROBE_ADMIN held, never in a trap. Retries any deferred disarms
// (from infallible teardown paths that hit transient `ENOMEM`), then reaps
// `SLOT_RETIRED` slots whose last borrower has finished. Returns `true` if any
// retired or pending-disarm slots still remain.
fn reap_retired_uprobes() -> bool {
    let mut any_remaining = false;
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.pending_disarm.load(Ordering::Acquire)
        {
            if disarm_uprobe_slot_no_reap(slot_idx, slot, true).is_err() {
                any_remaining = true;
            }
        }
    }
    for slot in &UPROBE_SLOTS {
        if slot.state.load(Ordering::Acquire) != SLOT_RETIRED {
            continue;
        }
        if slot.stepping_threads.load(Ordering::Acquire) != 0 {
            any_remaining = true;
            continue;
        }
        #[cfg(target_os = "none")]
        {
            let outcome = unmap_uprobe_xol(
                slot.tgid.load(Ordering::Relaxed) as ProcessId,
                slot.mm_root_phys.load(Ordering::Relaxed),
                slot.xol_va.load(Ordering::Relaxed),
                slot.xol_phys.load(Ordering::Relaxed),
            );
            if outcome == UnmapXolOutcome::Busy {
                any_remaining = true;
                continue;
            }
        }
        let was_irq = save_and_disable_irq();
        {
            let _step = slot.step_lock.lock();
            if slot.state.load(Ordering::Acquire) == SLOT_RETIRED
                && slot.stepping_threads.load(Ordering::Acquire) == 0
            {
                clear_uprobe_slot_locked(slot);
            } else if slot.state.load(Ordering::Acquire) == SLOT_RETIRED {
                any_remaining = true;
            }
        }
        restore_irq(was_irq);
    }
    if !any_remaining {
        RETIRED_REAP_READY.store(false, Ordering::Release);
    }
    any_remaining
}

#[cfg(target_os = "none")]
fn schedule_uprobe_reap(delay_ms: u64) {
    // Dekker SeqCst pair with `reap_uprobe_work` clearing `REAP_WORK_ARMED`
    // and re-checking `RETIRED_REAP_READY`: a concurrent retire/Busy cannot be lost.
    RETIRED_REAP_READY.store(true, Ordering::SeqCst);
    if REAP_WORK_ARMED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
    {
        if crate::workqueue::schedule_delayed_work(reap_uprobe_work, 0, delay_ms).is_err() {
            REAP_WORK_ARMED.store(false, Ordering::SeqCst);
        }
    }
}

#[cfg(target_os = "none")]
fn reap_uprobe_work(_arg: usize) {
    RETIRED_REAP_READY.store(false, Ordering::SeqCst);
    let any_remaining = {
        let _admin = UPROBE_ADMIN.acquire();
        reap_retired_uprobes()
    };
    REAP_WORK_ARMED.store(false, Ordering::SeqCst);
    let ready_again = RETIRED_REAP_READY.load(Ordering::SeqCst);
    if any_remaining || ready_again {
        schedule_uprobe_reap(if ready_again { 10 } else { 100 });
    }
}

/// Fast-path process-context hook to drain any retired or deferred-disarm uprobe
/// slots (zero lock cost when nothing is pending).
pub fn poll_reap_retired_uprobes() {
    if !RETIRED_REAP_READY.load(Ordering::Acquire) {
        return;
    }
    RETIRED_REAP_READY.store(false, Ordering::SeqCst);
    let any_remaining = {
        let _admin = UPROBE_ADMIN.acquire();
        reap_retired_uprobes()
    };
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(100);
    }
    #[cfg(not(target_os = "none"))]
    if any_remaining {
        RETIRED_REAP_READY.store(true, Ordering::Release);
    }
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn disarm_uprobe_slot_no_reap(
    slot_idx: usize,
    slot: &UprobeInt3Slot,
    restore_in_target_mm: bool,
) -> Result<(), SyscallError> {
    let (target_tgid, target_mm_root, user_va, orig_byte) = {
        let was_irq = save_and_disable_irq();
        let res = {
            let _step = slot.step_lock.lock();
            if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
                None
            } else {
                // Keep `SLOT_DISARMING` visible to racing `#BP` threads (P0-2).
                slot.state.store(SLOT_DISARMING, Ordering::Release);
                Some((
                    slot.tgid.load(Ordering::Acquire) as ProcessId,
                    slot.mm_root_phys.load(Ordering::Acquire),
                    slot.user_va.load(Ordering::Acquire),
                    slot.orig_byte.load(Ordering::Acquire),
                ))
            }
        };
        restore_irq(was_irq);
        match res {
            Some(v) => v,
            None => return Err(SyscallError::ENOENT),
        }
    };

    // Wait for any in-flight `#BP` handlers to finish (bounded trap duration).
    while slot.in_flight.load(Ordering::Acquire) != 0 {
        core::hint::spin_loop();
        crate::scheduler_hook::cond_resched();
    }

    // Restore original user byte safely under `Process -> MmState -> AS_PT_LOCK`.
    // P0-3 / Round-4 P0-1 / Round-5 P0-2: Resolve any live task still owning
    // `target_mm_root`, retry across transient `EAGAIN` (`fork_in_progress`),
    // synchronize same-page sibling `pinned_phys` if CoW break replaces the
    // page frame, and roll back `SLOT_DISARMING -> SLOT_ARMED` on genuine
    // restoration failure (`ENOMEM`/`EIO`) so an orphaned `0xCC` is never left.
    if restore_in_target_mm {
        let page_base = user_va & !0xfff;
        let restore_err: Option<SyscallError> = loop {
            let live_tid = {
                #[cfg(target_os = "none")]
                {
                    crate::process::find_live_tid_for_mm_root(target_tgid, target_mm_root)
                }
                #[cfg(not(target_os = "none"))]
                {
                    let _ = target_mm_root;
                    Some(target_tgid)
                }
            };
            let Some(tid) = live_tid else {
                break None;
            };
            match patch_user_code_byte_for_pid_with_hook(
                tid,
                user_va,
                Some(orig_byte),
                Some(INT3_OPCODE),
                false,
                |_orig, new_phys, live_root, commit| {
                    // Round-7 P2-1: Ensure `tid` did not `execve` onto a new address
                    // space between `find_live_tid_for_mm_root` and locking `Process`.
                    if target_mm_root != 0 && live_root != 0 && live_root != target_mm_root {
                        return Err(SyscallError::ESRCH);
                    }
                    let was_irq = save_and_disable_irq();
                    let inner = {
                        let mut guards: [Option<spin::MutexGuard<'_, ()>>; MAX_INT3_UPROBES] =
                            [const { None }; MAX_INT3_UPROBES];
                        for (i, s) in UPROBE_SLOTS.iter().enumerate() {
                            let s_st = s.state.load(Ordering::Acquire);
                            if i == slot_idx
                                || ((s_st == SLOT_ARMED || s_st == SLOT_DISARMING)
                                    && s.matches_as(target_tgid as u64, live_root)
                                    && (s.user_va.load(Ordering::Acquire) & !0xfff) == page_base)
                            {
                                guards[i] = Some(s.step_lock.lock());
                            }
                        }
                        match commit() {
                            Ok(()) => {
                                sync_same_page_sibling_uprobe_slots(
                                    &guards,
                                    slot_idx,
                                    target_tgid as u64,
                                    live_root,
                                    page_base,
                                    new_phys & !0xfff,
                                );
                                Ok(())
                            }
                            Err(e) => Err(e),
                        }
                    };
                    restore_irq(was_irq);
                    inner
                },
            ) {
                Ok(_) => break None,
                // Mapping disappeared, is no longer private-executable, or byte is no longer `0xCC`.
                Err(SyscallError::EFAULT | SyscallError::EACCES | SyscallError::EINVAL) => {
                    break None;
                }
                Err(SyscallError::EAGAIN) => {
                    core::hint::spin_loop();
                    crate::scheduler_hook::cond_resched();
                }
                Err(SyscallError::ESRCH) => {
                    // Resolved thread exited concurrently; re-scan for surviving siblings.
                    #[cfg(target_os = "none")]
                    {
                        core::hint::spin_loop();
                        crate::scheduler_hook::cond_resched();
                    }
                    #[cfg(not(target_os = "none"))]
                    break None;
                }
                Err(e) => break Some(e),
            }
        };
        if let Some(err) = restore_err {
            let was_irq = save_and_disable_irq();
            {
                let _step = slot.step_lock.lock();
                if slot.state.load(Ordering::Acquire) == SLOT_DISARMING {
                    slot.state.store(SLOT_ARMED, Ordering::Release);
                }
            }
            restore_irq(was_irq);
            return Err(err);
        }
    }
    sync_all_cores_icache();

    // Never wait under UPROBE_ADMIN for an instruction that may be blocked
    // in a user fault. Retain its return trap until completion or task exit.
    let was_irq = save_and_disable_irq();
    {
        let _step = slot.step_lock.lock();
        slot.pending_disarm.store(false, Ordering::Relaxed);
        slot.state.store(SLOT_RETIRED, Ordering::Release);
    }
    restore_irq(was_irq);
    Ok(())
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn disarm_uprobe_slot(
    slot_idx: usize,
    slot: &UprobeInt3Slot,
    restore_in_target_mm: bool,
) -> Result<(), SyscallError> {
    disarm_uprobe_slot_no_reap(slot_idx, slot, restore_in_target_mm)?;
    let any_remaining = reap_retired_uprobes();
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(10);
    }
    #[cfg(not(target_os = "none"))]
    if any_remaining {
        RETIRED_REAP_READY.store(true, Ordering::Release);
    }
    Ok(())
}

fn defer_failed_uprobe_disarm(slot: &UprobeInt3Slot) {
    slot.pending_disarm.store(true, Ordering::Release);
    RETIRED_REAP_READY.store(true, Ordering::SeqCst);
    #[cfg(target_os = "none")]
    schedule_uprobe_reap(10);
}

/// Remove and unpatch an armed `int3` uprobe by its slot ID.
pub fn remove_int3_uprobe(slot_id: u64) -> Result<(), SyscallError> {
    if slot_id == 0 {
        return Err(SyscallError::ENOENT);
    }
    let _admin = UPROBE_ADMIN.acquire();
    let _ = reap_retired_uprobes();
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return disarm_uprobe_slot(slot_idx, slot, true);
        }
    }
    Err(SyscallError::ENOENT)
}

/// Remove an armed `int3` uprobe from an infallible teardown path (e.g. `Drop`
/// of a perf event descriptor). If restoring a CoW-shared page fails with a
/// transient error like `ENOMEM`, the slot stays armed and is marked for
/// deferred disarm retry so no orphaned `0xCC` is left and teardown converges.
pub fn remove_int3_uprobe_or_defer(slot_id: u64) {
    if slot_id == 0 {
        return;
    }
    let _admin = UPROBE_ADMIN.acquire();
    let _ = reap_retired_uprobes();
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            if disarm_uprobe_slot(slot_idx, slot, true).is_err() {
                defer_failed_uprobe_disarm(slot);
            }
            return;
        }
    }
}

#[cfg(test)]
static TEST_PROBE_MARK_AFTER_VALIDATE_HOOK: spin::Mutex<Option<fn(u64)>> = spin::Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_test_probe_mark_after_validate_hook(hook: Option<fn(u64)>) {
    *TEST_PROBE_MARK_AFTER_VALIDATE_HOOK.lock() = hook;
}

/// Lock-free, IRQ/softirq-safe, infallible fallback that transfers deferred
/// removal ownership onto the `.bss` probe slot tagged with the exact
/// monotonic `slot_id` so queue saturation (including during final
/// non-sleepable `PerfEventState::drop`) can NEVER lose cleanup ownership or
/// disturb a reused slot with a newer ID.
///
/// Monotonicity invariant: `next_probe_slot_id()` assigns strictly increasing
/// non-zero 64-bit IDs (never wrapping). Therefore, monotonic `fetch_max`
/// guarantees:
/// - A stale publisher for `old_id` can NEVER overwrite a newer occupant's
///   `new_id > old_id` marker.
/// - Publishing `slot_id` onto an armed matching slot succeeds in a single
///   lock-free atomic operation with zero retry failure path.
/// - Post-publish revalidation revokes ONLY `slot_id` (`CAS(slot_id -> 0)`)
///   when `prev < slot_id` and the slot was concurrently disarmed/reused,
///   leaving any strictly newer occupant's marker untouched.
pub(crate) fn mark_int3_probe_deferred_remove(is_uprobe: bool, slot_id: u64) {
    if slot_id == 0 {
        return;
    }
    let mark_slot = |state: &AtomicU8, id: &AtomicU64, deferred: &AtomicU64| -> bool {
        if state.load(Ordering::Acquire) != SLOT_ARMED || id.load(Ordering::Acquire) != slot_id {
            return false;
        }
        #[cfg(test)]
        {
            let hook = *TEST_PROBE_MARK_AFTER_VALIDATE_HOOK.lock();
            if let Some(f) = hook {
                f(slot_id);
            }
        }
        let prev = deferred.fetch_max(slot_id, Ordering::AcqRel);
        if prev < slot_id
            && (state.load(Ordering::Acquire) != SLOT_ARMED
                || id.load(Ordering::Acquire) != slot_id)
        {
            let _ = deferred.compare_exchange(slot_id, 0, Ordering::AcqRel, Ordering::Acquire);
        }
        true
    };
    if is_uprobe {
        for slot in UPROBE_SLOTS.iter() {
            if mark_slot(&slot.state, &slot.id, &slot.deferred_remove_id) {
                return;
            }
        }
    } else {
        for slot in KPROBE_SLOTS.iter() {
            if mark_slot(&slot.state, &slot.id, &slot.deferred_remove_id) {
                return;
            }
        }
    }
}

/// Sleepable process-context reconciliation for any `.bss` kprobe/uprobe slots
/// tagged with an identity-verified `deferred_remove_id`. Returns `true` when
/// all tagged slots have been disarmed or handed off to uprobe deferred-disarm,
/// or `false` if a kprobe text-poke restoration transiently failed and requires
/// a retry.
pub(crate) fn reap_deferred_perf_probes() -> bool {
    let mut all_ok = true;
    for slot in KPROBE_SLOTS.iter() {
        let pending_id = slot.deferred_remove_id.load(Ordering::Acquire);
        if pending_id == 0 {
            continue;
        }
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.id.load(Ordering::Acquire) != pending_id
        {
            let _ = slot.deferred_remove_id.compare_exchange(
                pending_id,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            continue;
        }
        match remove_int3_kprobe(pending_id) {
            Ok(()) | Err(SyscallError::ENOENT) => {
                let _ = slot.deferred_remove_id.compare_exchange(
                    pending_id,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
            Err(_) => {
                all_ok = false;
            }
        }
    }
    for slot in UPROBE_SLOTS.iter() {
        let pending_id = slot.deferred_remove_id.load(Ordering::Acquire);
        if pending_id == 0 {
            continue;
        }
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.id.load(Ordering::Acquire) != pending_id
        {
            let _ = slot.deferred_remove_id.compare_exchange(
                pending_id,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            continue;
        }
        remove_int3_uprobe_or_defer(pending_id);
        let _ = slot.deferred_remove_id.compare_exchange(
            pending_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    all_ok
}

/// Remove and unpatch tracefs-owned (`perf_event_id == 0`) `int3` uprobes by name (P1-7).
pub fn remove_int3_uprobe_by_name(name: &str) -> Result<(), SyscallError> {
    let _admin = UPROBE_ADMIN.acquire();
    let _ = reap_retired_uprobes();
    let mut removed = false;
    let mut first_err: Option<SyscallError> = None;
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.perf_event_id.load(Ordering::Acquire) != 0
        {
            continue;
        }
        let nlen = slot.name_len.load(Ordering::Relaxed) as usize;
        let matches = {
            let nbuf = slot.name.lock();
            nlen <= nbuf.len() && &nbuf[..nlen] == name.as_bytes()
        };
        if matches {
            match disarm_uprobe_slot(slot_idx, slot, true) {
                Ok(()) => removed = true,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
    }
    if let Some(err) = first_err {
        Err(err)
    } else if removed {
        Ok(())
    } else {
        Err(SyscallError::ENOENT)
    }
}

/// Return hit count for an armed uprobe slot ID.
pub fn uprobe_slot_hits(slot_id: u64) -> u64 {
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return slot.hits.load(Ordering::Acquire);
        }
    }
    0
}

/// Drop all borrowed XOL slots, including interrupted signal-handler steps.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn cleanup_pending_uprobe_step_for_tid(tid: ProcessId) {
    if let Some(d) = UPROBE_SIG_DEPTH.get(tid) {
        d.store(0, Ordering::Release);
    }
    let Some(stack) = UPROBE_STEPS.get(tid) else {
        return;
    };
    let was_irq = save_and_disable_irq();
    {
        let mut steps = stack.lock();
        while steps.depth != 0 {
            steps.depth -= 1;
            release_uprobe_step(&UPROBE_SLOTS[steps.entries[steps.depth].slot_idx as usize]);
        }
    }
    restore_irq(was_irq);
}

#[inline]
fn rip_inside_xol_slot(slot: &UprobeInt3Slot, rip: u64) -> bool {
    let xol = slot.xol_va.load(Ordering::Acquire);
    let len = slot.insn_len.load(Ordering::Acquire) as u64;
    xol != 0 && len != 0 && rip >= xol && rip <= xol.saturating_add(len)
}

/// Synchronize a thread's XOL step stack when delivering a signal frame:
/// always update the lock-free authoritative signal depth, then unwind any
/// abandoned steps from signal frames retired during `push()`
/// (`sig_depth > depth_before_push`).
#[inline]
pub fn on_signal_frame_push(tid: ProcessId, depth_before_push: u32, depth_after_push: u32) {
    let before = depth_before_push.min(u16::MAX as u32) as u16;
    let after = depth_after_push.min(u16::MAX as u32) as u16;
    if let Some(d) = UPROBE_SIG_DEPTH.get(tid) {
        d.store(after, Ordering::Release);
    }
    if !has_active_int3_uprobes() {
        return;
    }
    let Some(stack) = UPROBE_STEPS.get(tid) else {
        return;
    };
    let was_irq = save_and_disable_irq();
    {
        let mut steps = stack.lock();
        while steps.depth != 0 && steps.entries[steps.depth - 1].sig_depth > before {
            steps.depth -= 1;
            release_uprobe_step(&UPROBE_SLOTS[steps.entries[steps.depth].slot_idx as usize]);
        }
    }
    restore_irq(was_irq);
}

/// Synchronize a thread's XOL step stack after `rt_sigreturn` or `siglongjmp`
/// frame unwinding: always update the lock-free authoritative signal depth,
/// pop any step pushed at a deeper signal-frame nesting level, and when
/// `resumed_rip` is provided (`rt_sigreturn`), also pop the top step at the
/// resumed nesting level if the handler redirected RIP away from its XOL slot.
#[inline]
pub fn sync_uprobe_steps_sig_depth(tid: ProcessId, remaining_depth: u32, resumed_rip: Option<u64>) {
    let depth_u16 = remaining_depth.min(u16::MAX as u32) as u16;
    if let Some(d) = UPROBE_SIG_DEPTH.get(tid) {
        d.store(depth_u16, Ordering::Release);
    }
    if !has_active_int3_uprobes() {
        return;
    }
    let Some(stack) = UPROBE_STEPS.get(tid) else {
        return;
    };
    let was_irq = save_and_disable_irq();
    {
        let mut steps = stack.lock();
        while steps.depth != 0 && steps.entries[steps.depth - 1].sig_depth > depth_u16 {
            steps.depth -= 1;
            release_uprobe_step(&UPROBE_SLOTS[steps.entries[steps.depth].slot_idx as usize]);
        }
        if let Some(rip) = resumed_rip {
            if steps.depth != 0 && steps.entries[steps.depth - 1].sig_depth == depth_u16 {
                let slot = &UPROBE_SLOTS[steps.entries[steps.depth - 1].slot_idx as usize];
                if !rip_inside_xol_slot(slot, rip) {
                    steps.depth -= 1;
                    release_uprobe_step(slot);
                }
            }
        }
    }
    restore_irq(was_irq);
}

/// Release the top pending XOL step for `tid` if a debugger (`PTRACE_SETREGS` /
/// `PTRACE_SETREGSET` / `PTRACE_POKEUSER`) redirects RIP outside its XOL slot
/// at the CURRENT signal-frame nesting depth (never cancelling a suspended outer
/// step when editing a nested signal handler's RIP).
#[inline]
pub fn cancel_uprobe_step_if_rip_changed(tid: ProcessId, new_rip: u64) {
    if !has_active_int3_uprobes() {
        return;
    }
    let cur_sig_depth = UPROBE_SIG_DEPTH
        .get(tid)
        .map(|d| d.load(Ordering::Acquire))
        .unwrap_or(0);
    let Some(stack) = UPROBE_STEPS.get(tid) else {
        return;
    };
    let was_irq = save_and_disable_irq();
    {
        let mut steps = stack.lock();
        if steps.depth != 0 {
            let top = steps.entries[steps.depth - 1];
            if top.sig_depth == cur_sig_depth {
                let slot = &UPROBE_SLOTS[top.slot_idx as usize];
                if !rip_inside_xol_slot(slot, new_rip) {
                    steps.depth -= 1;
                    release_uprobe_step(slot);
                }
            }
        }
    }
    restore_irq(was_irq);
}

fn release_uprobe_step(slot: &UprobeInt3Slot) {
    let prev = slot
        .stepping_threads
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1))
        .unwrap_or(0);
    if prev == 1 && slot.state.load(Ordering::Acquire) == SLOT_RETIRED {
        RETIRED_REAP_READY.store(true, Ordering::Release);
        #[cfg(target_os = "none")]
        crate::scheduler_hook::request_soft_progress_from_irq();
    }
}

/// Clean up all address-space uprobes owned by `tgid` on final-thread exit.
/// Round-5 P0-3: If another live `CLONE_VM` / `vfork` sharer still owns `slot.mm_root_phys`
/// (e.g. `vfork` child exiting via `_exit()` or parent exiting before a `CLONE_VM` child),
/// restore `orig_byte` in the surviving shared address space before clearing the slot.
pub fn cleanup_uprobes_for_tgid(tgid: ProcessId) {
    if !has_active_int3_uprobes() {
        return;
    }
    let _admin = UPROBE_ADMIN.acquire();
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.tgid.load(Ordering::Acquire) == tgid as u64
        {
            let slot_root = slot.mm_root_phys.load(Ordering::Acquire);
            let restore_shared_mm = {
                #[cfg(target_os = "none")]
                {
                    slot_root != 0
                        && crate::process::find_live_tid_for_mm_root(tgid, slot_root).is_some()
                }
                #[cfg(not(target_os = "none"))]
                {
                    let _ = slot_root;
                    false
                }
            };
            if disarm_uprobe_slot_no_reap(slot_idx, slot, restore_shared_mm).is_err() {
                defer_failed_uprobe_disarm(slot);
            }
        }
    }
    let any_remaining = reap_retired_uprobes();
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(10);
    }
    #[cfg(not(target_os = "none"))]
    let _ = any_remaining;
}

/// Clean up uprobes belonging to `tgid`'s old address space on `execve` (Round-4 P0-1).
/// Only disarms slots tied to `old_mm_root_phys`, and restores `orig_byte` when
/// `restore_in_shared_mm` is `true` (e.g. `CLONE_VFORK | CLONE_VM` detaching from a
/// still-live parent address space).
pub fn cleanup_uprobes_for_exec(
    tgid: ProcessId,
    old_mm_root_phys: u64,
    restore_in_shared_mm: bool,
) {
    if !has_active_int3_uprobes() {
        return;
    }
    let _admin = UPROBE_ADMIN.acquire();
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.tgid.load(Ordering::Acquire) == tgid as u64
        {
            let slot_root = slot.mm_root_phys.load(Ordering::Acquire);
            if old_mm_root_phys == 0 || slot_root == 0 || slot_root == old_mm_root_phys {
                if disarm_uprobe_slot_no_reap(slot_idx, slot, restore_in_shared_mm).is_err() {
                    defer_failed_uprobe_disarm(slot);
                }
            }
        }
    }
    let any_remaining = reap_retired_uprobes();
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(10);
    }
    #[cfg(not(target_os = "none"))]
    let _ = any_remaining;
}

/// Lock-free fast-path check whether `(tgid, mm_root_phys)` has any active uprobe
/// on the 4 KiB page containing `page_base` (used by `swap_out_range`, Round-4 P0-2).
#[inline]
pub fn has_uprobe_on_page(tgid: ProcessId, mm_root_phys: u64, page_base: u64) -> bool {
    if !has_active_int3_uprobes() {
        return false;
    }
    let target_page = page_base & !0xfff;
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let va = slot.user_va.load(Ordering::Acquire);
            let xol = slot.xol_va.load(Ordering::Acquire);
            if (va != 0 && (va & !0xfff) == target_page) || (xol != 0 && xol == target_page) {
                return true;
            }
        }
    }
    false
}

/// Lock-free fast-path check whether `[start, end)` overlaps any kernel-owned
/// uprobe XOL page (installing, armed, disarming, or retired) in `(tgid, mm_root_phys)`.
#[inline]
pub fn has_uprobe_xol_in_range(
    tgid: ProcessId,
    mm_root_phys: u64,
    start: usize,
    end: usize,
) -> bool {
    if !has_active_int3_uprobes() || start >= end {
        return false;
    }
    let start_u = start as u64;
    let end_u = end as u64;
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let xol = slot.xol_va.load(Ordering::Acquire);
            if xol != 0 && start_u < xol.saturating_add(4096) && xol < end_u {
                return true;
            }
        }
    }
    false
}

/// Return `true` if any currently `SLOT_ARMED` int3 uprobe source address
/// (`user_va`) in `(tgid, mm_root_phys)` falls inside `[start, end)`.
#[inline]
pub fn has_armed_uprobe_in_range(
    tgid: ProcessId,
    mm_root_phys: u64,
    start: usize,
    end: usize,
) -> bool {
    if !has_active_int3_uprobes() || start >= end {
        return false;
    }
    let start_u = start as u64;
    let end_u = end as u64;
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let va = slot.user_va.load(Ordering::Acquire);
            if va != 0 && va >= start_u && va < end_u {
                return true;
            }
        }
    }
    false
}

/// Return `true` if any active/installing/retired int3 uprobe source or XOL page
/// in `(tgid, mm_root_phys)` overlaps `[start, end)`.
pub fn has_uprobe_in_range(tgid: ProcessId, mm_root_phys: u64, start: usize, end: usize) -> bool {
    if !has_active_int3_uprobes() || start >= end {
        return false;
    }
    let start_u = start as u64;
    let end_u = end as u64;
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let va = slot.user_va.load(Ordering::Acquire);
            let xol = slot.xol_va.load(Ordering::Acquire);
            if (va != 0 && va >= start_u && va < end_u)
                || (xol != 0 && start_u < xol.saturating_add(4096) && xol < end_u)
            {
                return true;
            }
        }
    }
    false
}

/// Fallible range disarm for callers whose mapping stays live if restoration
/// fails (e.g. `mprotect` removing `PROT_EXEC` or adding `PROT_WRITE`).
pub fn try_cleanup_uprobes_for_range(
    tgid: ProcessId,
    mm_root_phys: u64,
    start: usize,
    end: usize,
    restore_orig: bool,
) -> Result<(), SyscallError> {
    if !has_active_int3_uprobes() || end <= start {
        return Ok(());
    }
    let start_u = start as u64;
    let end_u = end as u64;
    let _admin = UPROBE_ADMIN.acquire();
    let mut first_err: Option<SyscallError> = None;
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let va = slot.user_va.load(Ordering::Acquire);
            let xol = slot.xol_va.load(Ordering::Acquire);
            let va_hit = va != 0 && va >= start_u && va < end_u;
            let xol_hit = xol != 0 && start_u < xol.saturating_add(4096) && xol < end_u;
            if va_hit || xol_hit {
                if let Err(e) = disarm_uprobe_slot_no_reap(slot_idx, slot, restore_orig || !va_hit)
                {
                    first_err = Some(e);
                    break;
                }
            }
        }
    }
    let any_remaining = reap_retired_uprobes();
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(10);
    }
    #[cfg(not(target_os = "none"))]
    if any_remaining {
        RETIRED_REAP_READY.store(true, Ordering::Release);
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(())
}

/// Clean up any armed uprobes for address space `(tgid, mm_root_phys)` whose `user_va`
/// or XOL page overlaps `[start, end)` (used by `munmap`, `mmap(MAP_FIXED)`, `mremap`,
/// and `madvise(MADV_DONTNEED)`). Matches by `mm_root_phys` when available so `CLONE_VM`
/// tasks with distinct TGIDs never miss shared-address-space uprobes.
pub fn cleanup_uprobes_for_range(
    tgid: ProcessId,
    mm_root_phys: u64,
    start: usize,
    end: usize,
    restore_orig: bool,
) {
    if !has_active_int3_uprobes() || end <= start {
        return;
    }
    let start_u = start as u64;
    let end_u = end as u64;
    let _admin = UPROBE_ADMIN.acquire();
    for (slot_idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.matches_as(tgid as u64, mm_root_phys)
        {
            let va = slot.user_va.load(Ordering::Acquire);
            let xol = slot.xol_va.load(Ordering::Acquire);
            let va_hit = va != 0 && va >= start_u && va < end_u;
            let xol_hit = xol != 0 && start_u < xol.saturating_add(4096) && xol < end_u;
            if va_hit || xol_hit {
                if disarm_uprobe_slot_no_reap(slot_idx, slot, restore_orig || !va_hit).is_err() {
                    if va_hit {
                        // The page containing `va` is being unmapped/discarded; retire
                        // the slot without CoW allocation so no armed slot is stranded.
                        let _ = disarm_uprobe_slot_no_reap(slot_idx, slot, false);
                    } else {
                        defer_failed_uprobe_disarm(slot);
                    }
                }
            }
        }
    }
    let any_remaining = reap_retired_uprobes();
    #[cfg(target_os = "none")]
    if any_remaining {
        schedule_uprobe_reap(10);
    }
    #[cfg(not(target_os = "none"))]
    let _ = any_remaining;
}

/// Reclaim unique ownership (`cow_readonly_flag()` / `cow_flag()` cleared) on
/// the parent's uprobe PTEs after `fork()` breaks child CoW or rolls back (P0-1).
/// Atomically updates `pinned_phys` and re-arms `0xCC` for EVERY uprobe slot on
/// each reclaimed 4 KiB page (Round-5 P0-1), matches across `CLONE_VM` sharers via
/// `parent_mm_root_phys` (Round-5 P0-3), and retries transient `EAGAIN` across
/// concurrent `fork_in_progress` windows (Round-5 P0-2).
pub fn reclaim_parent_uprobe_cow_for_as(parent_tgid: ProcessId, parent_mm_root_phys: u64) {
    if !has_active_int3_uprobes() {
        return;
    }
    let mut entries: [(usize, u64, u64); MAX_INT3_UPROBES] = [(0, 0, 0); MAX_INT3_UPROBES];
    let mut count = 0usize;
    {
        let _admin = UPROBE_ADMIN.acquire();
        for (idx, slot) in UPROBE_SLOTS.iter().enumerate() {
            let st = slot.state.load(Ordering::Acquire);
            if (st == SLOT_ARMED || st == SLOT_DISARMING)
                && slot.matches_as(parent_tgid as u64, parent_mm_root_phys)
                && count < entries.len()
            {
                entries[count] = (
                    idx,
                    slot.id.load(Ordering::Acquire),
                    slot.user_va.load(Ordering::Acquire),
                );
                count += 1;
            }
        }
    }
    let mut any_reclaimed = false;
    for &(slot_idx, slot_id, va) in &entries[..count] {
        let slot = &UPROBE_SLOTS[slot_idx];
        let page_base = va & !0xfff;
        // Round-5 P0-1 / P0-2: Retry across transient `EAGAIN` (`fork_in_progress`) and
        // lock ALL same-page uprobe slots in ascending index order across `commit_pte()`
        // so `ReplaceFrame(P0 -> P1)` updates every slot on `page_base` atomically.
        loop {
            let live_tid = {
                #[cfg(target_os = "none")]
                {
                    match crate::process::find_live_tid_for_mm_root(
                        parent_tgid,
                        parent_mm_root_phys,
                    ) {
                        Some(t) => t,
                        None => return,
                    }
                }
                #[cfg(not(target_os = "none"))]
                {
                    parent_tgid
                }
            };
            let res = patch_user_code_byte_for_pid_with_hook(
                live_tid,
                va,
                None,
                None,
                true,
                |_orig, new_phys, live_root, commit_pte| {
                    if parent_mm_root_phys != 0
                        && live_root != 0
                        && live_root != parent_mm_root_phys
                    {
                        return Err(SyscallError::ESRCH);
                    }
                    let was_irq = save_and_disable_irq();
                    let inner = {
                        let mut guards: [Option<spin::MutexGuard<'_, ()>>; MAX_INT3_UPROBES] =
                            [const { None }; MAX_INT3_UPROBES];
                        for (i, s) in UPROBE_SLOTS.iter().enumerate() {
                            let s_st = s.state.load(Ordering::Acquire);
                            if i == slot_idx
                                || ((s_st == SLOT_ARMED || s_st == SLOT_DISARMING)
                                    && s.matches_as(parent_tgid as u64, live_root)
                                    && (s.user_va.load(Ordering::Acquire) & !0xfff) == page_base)
                            {
                                guards[i] = Some(s.step_lock.lock());
                            }
                        }
                        // Round-4 P0-3: Validate monotonic `slot_id` BEFORE calling
                        // `commit_pte()` so a recycled slot can never have its PTE
                        // swapped to `P1` without updating `slot.pinned_phys`.
                        if slot.id.load(Ordering::Acquire) != slot_id {
                            Err(SyscallError::ENOENT)
                        } else {
                            match commit_pte() {
                                Ok(()) => {
                                    slot.pinned_phys.store(new_phys, Ordering::Release);
                                    if slot.state.load(Ordering::Acquire) == SLOT_ARMED {
                                        rearm_uprobe_byte_at_phys(va, new_phys);
                                    }
                                    sync_same_page_sibling_uprobe_slots(
                                        &guards,
                                        slot_idx,
                                        parent_tgid as u64,
                                        live_root,
                                        page_base,
                                        new_phys & !0xfff,
                                    );
                                    Ok(())
                                }
                                Err(e) => Err(e),
                            }
                        }
                    };
                    restore_irq(was_irq);
                    inner
                },
            );
            match res {
                Ok(_) => {
                    any_reclaimed = true;
                    break;
                }
                Err(SyscallError::EAGAIN) => {
                    core::hint::spin_loop();
                    crate::scheduler_hook::cond_resched();
                }
                Err(SyscallError::ESRCH) => {
                    #[cfg(target_os = "none")]
                    {
                        core::hint::spin_loop();
                        crate::scheduler_hook::cond_resched();
                    }
                    #[cfg(not(target_os = "none"))]
                    break;
                }
                Err(_) => break,
            }
        }
    }
    if any_reclaimed {
        sync_all_cores_icache();
    }
}

/// Stack-allocated, zero-heap snapshot of `(user_va, orig_byte)` pairs captured
/// lock-free inside `fork_inner` while `mm.fork_in_progress == true` (Round-6 P0-1).
///
/// Holding `fork_in_progress == true` excludes both `install_int3_uprobe` and
/// `disarm_uprobe_slot` from adding or retiring slots for `(parent_tgid, parent_mm_root_phys)`,
/// so this snapshot is the exact set of uprobes whose `0xCC` bytes could have been
/// copied into the forked child's page tables.
pub struct ForkUprobeSnapshot {
    vas: [u64; MAX_INT3_UPROBES],
    origs: [u8; MAX_INT3_UPROBES],
    len: usize,
}

impl ForkUprobeSnapshot {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            vas: [0u64; MAX_INT3_UPROBES],
            origs: [0u8; MAX_INT3_UPROBES],
            len: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Capture all `SLOT_ARMED | SLOT_DISARMING` uprobes belonging to
/// `(parent_tgid, parent_mm_root_phys)` lock-free while `fork_inner` holds
/// `mm.fork_in_progress == true` (Round-6 P0-1).
pub fn snapshot_uprobes_for_fork_as(
    parent_tgid: ProcessId,
    parent_mm_root_phys: u64,
) -> ForkUprobeSnapshot {
    let mut snap = ForkUprobeSnapshot::empty();
    if !has_active_int3_uprobes() {
        return snap;
    }
    for slot in UPROBE_SLOTS.iter() {
        let st = slot.state.load(Ordering::Acquire);
        if (st == SLOT_ARMED || st == SLOT_DISARMING)
            && slot.matches_as(parent_tgid as u64, parent_mm_root_phys)
            && snap.len < MAX_INT3_UPROBES
        {
            let va = slot.user_va.load(Ordering::Acquire);
            let orig = slot.orig_byte.load(Ordering::Acquire);
            // Re-verify slot identity to ignore any concurrent unrelated-AS slot
            // initialization that hadn't finished before our Acquire load.
            let st2 = slot.state.load(Ordering::Acquire);
            if (st2 == SLOT_ARMED || st2 == SLOT_DISARMING)
                && slot.matches_as(parent_tgid as u64, parent_mm_root_phys)
            {
                snap.vas[snap.len] = va;
                snap.origs[snap.len] = orig;
                snap.len += 1;
            }
        }
    }
    snap
}

/// Unconditionally break CoW and restore `orig_byte` in `child_pid` for every
/// uprobe captured in `snapshot` (from `fork_inner` under `fork_in_progress == true`)
/// so forked children NEVER share a uprobe-patched physical frame or encounter
/// orphaned `int3` traps — even if `remove_int3_uprobe` retires a slot between
/// `fork_inner` releasing `fork_in_progress` and this cleanup running (P0-5 / Round-6 P0-1) —
/// then immediately reclaim unique ownership on the parent's uprobe PTEs (P0-1).
pub fn cleanup_uprobes_on_fork_child(
    parent_tgid: ProcessId,
    parent_mm_root_phys: u64,
    child_pid: ProcessId,
    snapshot: &ForkUprobeSnapshot,
) -> Result<(), SyscallError> {
    if snapshot.len == 0 {
        return Ok(());
    }
    for idx in 0..snapshot.len {
        let va = snapshot.vas[idx];
        let orig_byte = snapshot.origs[idx];
        // Force private CoW split + `orig_byte` write in child even if parent
        // currently holds `orig_byte` mid-single-step (P0-5) or retired the slot
        // right after `fork_inner` released `fork_in_progress` (Round-6 P0-1).
        loop {
            match patch_user_code_byte_for_pid(child_pid, va, Some(orig_byte), None, true) {
                Ok(_) => break,
                Err(SyscallError::EFAULT) => {
                    // Page was not present/mapped in child; safe to skip.
                    break;
                }
                Err(SyscallError::EAGAIN) => {
                    core::hint::spin_loop();
                    crate::scheduler_hook::cond_resched();
                }
                Err(e) => return Err(e),
            }
        }
    }
    // P0-1: Child CoW break decremented `PAGE_REF_COUNT` back to 1; now clear
    // `cow_readonly_flag()` on parent's PTEs so parent's next uprobe hit succeeds.
    reclaim_parent_uprobe_cow_for_as(parent_tgid, parent_mm_root_phys);
    Ok(())
}

/// Handle a Ring-3 `#BP` (`int3`) exception for an armed uprobe.
///
/// Called from `arch::interrupts::breakpoint_handler` BEFORE ptrace/SIGTRAP
/// with `IF=0`. Matches any thread in the probed address space (`tgid` / `cr3`).
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn handle_uprobe_breakpoint(
    tid: u64,
    rip_after_int3: u64,
    regs: &ProbePtRegs,
    rflags: &mut u64,
) -> Option<u64> {
    uprobe_breakpoint_in_mm(tid, tid, active_cr3_phys(), rip_after_int3, regs, rflags)
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn uprobe_breakpoint_in_mm(
    tid: u64,
    fallback_tgid: u64,
    cr3_phys: u64,
    rip_after_int3: u64,
    regs: &ProbePtRegs,
    rflags: &mut u64,
) -> Option<u64> {
    if !has_active_int3_uprobes() {
        return None;
    }
    let probe_addr = rip_after_int3.wrapping_sub(1);
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);
    let (meta_tid, tgid, cgroup_id, comm) = try_current_task_trace_meta(cpu);
    let eff_tid = if meta_tid != 0 { meta_tid } else { tid };
    let eff_tgid = if tgid != 0 { tgid } else { fallback_tgid };

    let mut steps = UPROBE_STEPS.get(tid as usize)?.lock();
    if steps.depth != 0 {
        let slot = &UPROBE_SLOTS[steps.entries[steps.depth - 1].slot_idx as usize];
        let len = slot.insn_len.load(Ordering::Relaxed) as u64;
        if slot.matches_as(eff_tgid, cr3_phys)
            && probe_addr == slot.xol_va.load(Ordering::Relaxed) + len
        {
            let next = slot.user_va.load(Ordering::Relaxed) + len;
            steps.depth -= 1;
            release_uprobe_step(slot);
            return Some(next);
        }
    }

    let mut matched_idx = None;
    for (idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        let st = slot.state.load(Ordering::Acquire);
        if (st == SLOT_ARMED || st == SLOT_DISARMING)
            && slot.matches_as(eff_tgid, cr3_phys)
            && slot.user_va.load(Ordering::Acquire) == probe_addr
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let slot_idx = matched_idx?;
    let slot = &UPROBE_SLOTS[slot_idx];

    let (slot_id, perf_event_id, file_offset, kind_raw, xol_va) = {
        let _step = slot.step_lock.lock();
        if !slot.matches_as(eff_tgid, cr3_phys)
            || slot.user_va.load(Ordering::Acquire) != probe_addr
        {
            return None;
        }
        match slot.state.load(Ordering::Acquire) {
            SLOT_DISARMING => return Some(probe_addr),
            SLOT_ARMED => {}
            _ => return None,
        }
        // A fork's transient read-only CoW mapping is safe: neither trap
        // writes user text. Reject stale translations and excessive nesting
        // through normal SIGTRAP delivery, never by spinning on int3.
        if steps.depth == MAX_UPROBE_NEST
            || matches!(
                resolve_active_user_uprobe_alias(
                    probe_addr,
                    slot.pinned_phys.load(Ordering::Acquire)
                ),
                UserUprobeAlias::Invalid
            )
        {
            return None;
        }
        let xol = slot.xol_va.load(Ordering::Relaxed);
        #[cfg(target_os = "none")]
        if matches!(
            resolve_active_user_uprobe_alias(xol, slot.xol_phys.load(Ordering::Relaxed)),
            UserUprobeAlias::Invalid
        ) {
            return None;
        }
        let depth = steps.depth;
        let cur_sig_depth = UPROBE_SIG_DEPTH
            .get(tid as usize)
            .map(|d| d.load(Ordering::Acquire))
            .unwrap_or(0);
        steps.entries[depth] = UprobeStepEntry {
            slot_idx: slot_idx as u8,
            sig_depth: cur_sig_depth,
        };
        steps.depth += 1;
        // lint-fetch-add: allow (bounded by PID_MAX * MAX_UPROBE_NEST)
        slot.stepping_threads.fetch_add(1, Ordering::AcqRel);
        // lint-fetch-add: allow (bounded by CPU count)
        slot.in_flight.fetch_add(1, Ordering::AcqRel);
        // lint-fetch-add: allow (monotonic u64 hit counter)
        slot.hits.fetch_add(1, Ordering::Relaxed);
        (
            slot.id.load(Ordering::Acquire),
            slot.perf_event_id.load(Ordering::Acquire),
            slot.file_offset.load(Ordering::Acquire),
            slot.kind.load(Ordering::Relaxed),
            xol,
        )
    };
    drop(steps);

    let mut path_copy = [0u8; 128];
    let mut path_len = 0usize;
    if let Some(pbuf) = slot.binary_path.try_lock() {
        path_len = (slot.path_len.load(Ordering::Relaxed) as usize).min(path_copy.len());
        path_copy[..path_len].copy_from_slice(&pbuf[..path_len]);
    }
    let path_str = core::str::from_utf8(&path_copy[..path_len]).unwrap_or("");
    let kind = if kind_raw == 0 {
        ProbeKind::Entry
    } else {
        ProbeKind::Return
    };
    if !path_str.is_empty() {
        let _ = trace::probes::dispatch_uprobe(path_str, file_offset, kind, eff_tid, probe_addr);
    }
    let mut fixed_regs = *regs;
    fixed_regs.rip = probe_addr;
    crate::syscall::uring_security::dispatch_probe_bpf_and_perf(
        true,
        slot_id,
        perf_event_id,
        probe_addr,
        eff_tid,
        eff_tgid,
        cgroup_id,
        comm,
        cpu as u32,
        &fixed_regs,
    );

    let _ = slot
        .in_flight
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));

    // The trailing int3 completes the step without borrowing TF from ptrace;
    // when TF=1 was already set (e.g. PTRACE_SINGLESTEP), `#DB` completes the
    // step at `xol_va + insn_len` and forwards to ptrace at `user_va + insn_len`.
    let _ = rflags;
    Some(xol_va)
}

/// Complete a Ring-3 uprobe XOL step when a hardware `#DB` trap (pre-existing
/// `RFLAGS.TF = 1` single-step or trap-class data watchpoint) fires at
/// `xol_va + insn_len` immediately after executing the displaced instruction
/// and before the trailing `int3`.
///
/// Rewrites `*rip` to `user_va + insn_len`, releases the borrowed XOL slot,
/// preserves `*rflags` (including debugger-owned `TF`), and returns
/// [`UprobeStepOutcome::HandledForwardToPtrace`] so the debugger stops at the
/// exact architectural continuation address.
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn handle_uprobe_singlestep(tid: u64, rip: &mut u64, rflags: &mut u64) -> UprobeStepOutcome {
    uprobe_singlestep_in_mm(tid, tid, active_cr3_phys(), rip, rflags)
}

#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn uprobe_singlestep_in_mm(
    tid: u64,
    fallback_tgid: u64,
    cr3_phys: u64,
    rip: &mut u64,
    rflags: &mut u64,
) -> UprobeStepOutcome {
    let _ = rflags;
    if !has_active_int3_uprobes() {
        return UprobeStepOutcome::NotHandled;
    }
    let Some(stack) = UPROBE_STEPS.get(tid as usize) else {
        return UprobeStepOutcome::NotHandled;
    };
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);
    let (_, tgid, _, _) = try_current_task_trace_meta(cpu);
    let eff_tgid = if tgid != 0 { tgid } else { fallback_tgid };

    let mut steps = stack.lock();
    if steps.depth != 0 {
        let slot = &UPROBE_SLOTS[steps.entries[steps.depth - 1].slot_idx as usize];
        let len = slot.insn_len.load(Ordering::Relaxed) as u64;
        let xol = slot.xol_va.load(Ordering::Relaxed);
        if len != 0
            && xol != 0
            && slot.matches_as(eff_tgid, cr3_phys)
            && *rip == xol.saturating_add(len)
        {
            *rip = slot.user_va.load(Ordering::Relaxed).saturating_add(len);
            steps.depth -= 1;
            release_uprobe_step(slot);
            return UprobeStepOutcome::HandledForwardToPtrace;
        }
    }
    UprobeStepOutcome::NotHandled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracefs_failed_unpatch_keeps_live_kprobe_until_retry() {
        use trace::probes::{
            clear_kprobes, has_active_kprobes, register_kprobe, unregister_kprobe,
        };

        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _ = trace::install_read_guard(|| true);
        trace::probes::set_kprobe_patch_hooks(
            on_tracefs_kprobe_install,
            on_tracefs_kprobe_remove,
            |op| op(),
        );
        // Registered symbols outlive the test, so keep the backing bytes static.
        static TEXT: [AtomicU8; 16] = [const { AtomicU8::new(0x90) }; 16];
        let base = TEXT.as_ptr() as u64;
        set_hosted_text_range_for_test(Some((base, TEXT.len())));
        trace::probes::register_kernel_symbol_with_size("test_unpatch", base, Some(16));
        register_kprobe("software_a", "unmapped", 0, ProbeKind::Entry).unwrap();
        register_kprobe("live", "test_unpatch", 0, ProbeKind::Entry).unwrap();
        register_kprobe("software_b", "unmapped", 0, ProbeKind::Entry).unwrap();
        let slot = KPROBE_SLOTS
            .iter()
            .find(|s| s.addr.load(Ordering::Acquire) == base)
            .unwrap();
        // Simulate unavailable text backing. A matched slot's ENOENT is a
        // real error, unlike the absence of any slot for a symbolic probe.
        let phys = slot.text_phys.swap(0, Ordering::AcqRel);
        assert_eq!(unregister_kprobe("live"), Err(ProbeError::UnpatchFailed));
        assert_eq!(clear_kprobes(), Err(ProbeError::UnpatchFailed));
        assert_eq!(TEXT[0].load(Ordering::Acquire), INT3_OPCODE);
        assert!(has_active_kprobes());
        assert_eq!(
            trace::probes::format_kprobe_events(),
            "p:live test_unpatch\n"
        );
        assert_eq!(
            trace::probes::dispatch_kprobe("test_unpatch", ProbeKind::Entry, 1, 0, 0),
            1
        );

        slot.text_phys.store(phys, Ordering::Release);
        unregister_kprobe("live").unwrap();
        assert_eq!(TEXT[0].load(Ordering::Acquire), 0x90);
        assert!(!has_active_kprobes());
        set_hosted_text_range_for_test(None);
    }

    #[test]
    fn kprobe_and_uprobe_int3_patch_singlestep_restore_and_cleanup() {
        let _test_guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        // Unlock between announcing contention and actually parking. The
        // epoch-aware wait must complete even before wait hooks are installed.
        let gate = ProbeAdmin::new();
        let guard = gate.acquire();
        let epoch = gate.wait.wake_epoch();
        assert!(gate.acquire_or_mark_contended().is_none());
        drop(guard);
        assert!(matches!(
            crate::syscall::wait_queue_uninterruptible_since(&gate.wait, epoch, None),
            net::WaitOutcome::Woken
        ));
        let slow = gate.acquire_or_mark_contended().expect("owner released");
        assert!(gate.acquire_or_mark_contended().is_none());
        drop(slow);
        drop(gate.acquire());
        assert_eq!(gate.state.load(Ordering::Acquire), ProbeAdmin::FREE);

        // Test-only simulated executable text buffer.
        let mut code_buf = [0x90u8; 40]; // NOP sled
        code_buf[4] = 0x55; // push rbp
        code_buf[8] = 0x48; // REX.W + mov
        code_buf[9] = 0x89;
        code_buf[10] = 0xe5;
        code_buf[12] = 0xCF; // iret (must be rejected)
        code_buf[16] = 0x0F;
        code_buf[17] = 0x05; // syscall (must be rejected)
        code_buf[20] = 0x48;
        code_buf[21] = 0xCF; // iretq (REX.W + CF — must be rejected, P0-4)
        code_buf[24] = 0x48;
        code_buf[25] = 0x0F;
        code_buf[26] = 0x07; // sysretq (REX.W + 0F 07 — must be rejected, P0-4)
        code_buf[39] = 0x0F; // truncated 0x0F at end of buffer — must fail closed (P0-4)
        let base = code_buf.as_mut_ptr() as usize as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, code_buf.len()));

        // 1. Disallowed opcodes & prefix encodings rejected fail-closed.
        assert_eq!(
            install_int3_kprobe("bad_iret", "bad", 0, base + 12, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            install_int3_kprobe("bad_sc", "bad", 0, base + 16, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            install_int3_kprobe("bad_iretq", "bad", 0, base + 20, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            install_int3_kprobe("bad_sysretq", "bad", 0, base + 24, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            install_int3_kprobe("bad_trunc", "bad", 0, base + 39, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        // Return probes fail closed with EOPNOTSUPP (P1-4).
        assert_eq!(
            install_int3_kprobe("ret_kp", "kp_sym", 0, base + 4, ProbeKind::Return, 0).err(),
            Some(SyscallError::EOPNOTSUPP)
        );

        // 2. Install kprobe at base + 4 (`0x55`) -> byte patched to `0xCC`.
        let kp_id = install_int3_kprobe("kp_test", "kp_sym", 0, base + 4, ProbeKind::Entry, 0)
            .expect("install kprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        // Duplicate probe on same address rejected with EBUSY.
        assert_eq!(
            install_int3_kprobe("kp_dup", "kp_sym", 0, base + 4, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EBUSY)
        );
        // Livepatch targeting an address with an armed kprobe must fail with EBUSY.
        assert_eq!(
            validate_livepatch_target(base + 4).err(),
            Some(SyscallError::EBUSY)
        );
        let armed_called = core::sync::atomic::AtomicBool::new(false);
        assert_eq!(
            livepatch_text_poke_u8(
                base + 4,
                None,
                INT3_OPCODE,
                livepatch::Errno::EBUSY,
                &|| {
                    armed_called.store(true, Ordering::SeqCst);
                }
            ),
            Err(livepatch::Errno::EBUSY)
        );
        assert!(
            !armed_called.load(Ordering::SeqCst),
            "before_write must not run when kprobe occupies target"
        );

        // 3. Simulate `#BP` hit at `(base + 4) + 1`: redirects RIP to XOL slot,
        //    leaves `0xCC` armed in `.text` (no `#BP` text poke), sets TF=1, IF=0.
        let pokes_after_arm = HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire);
        let regs = ProbePtRegs {
            rdi: 0x11,
            rsi: 0x22,
            ..Default::default()
        };
        let mut rflags = RFLAGS_IF | 0x2;
        let xol_va = handle_kprobe_breakpoint(base + 5, &regs, &mut rflags)
            .expect("kprobe #BP must return XOL address");
        assert_ne!(xol_va, base + 4, "XOL slot must be distinct from .text");
        assert_eq!(
            unsafe { core::ptr::read_volatile(xol_va as *const u8) },
            0x55
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE,
            "0xCC must stay armed in .text during XOL single-step"
        );
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_after_arm,
            "#BP must never write to .text"
        );
        assert_ne!(rflags & RFLAGS_TF, 0);
        assert_eq!(rflags & RFLAGS_IF, 0);
        assert_eq!(kprobe_slot_hits(kp_id), 1);

        // 4. Simulate `#DB` single-step completion: redirects RIP from `xol_va + 1`
        //    to `base + 5`, keeps `0xCC` armed without poking `.text`, restores TF/IF.
        let mut step_rip = xol_va + 1;
        assert!(handle_kprobe_singlestep(&mut step_rip, &mut rflags));
        assert_eq!(step_rip, base + 5);
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_after_arm,
            "#DB must never write to .text"
        );
        assert_eq!(rflags & RFLAGS_TF, 0);
        assert_ne!(rflags & RFLAGS_IF, 0);

        // 5. Remove kprobe: restores original `0x55` via text poke.
        remove_int3_kprobe(kp_id).expect("remove kprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            0x55
        );
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_after_arm + 1
        );

        // 5b. Livepatch alias text-poke installs `0xCC`, rejects double-poke and wrong expected byte
        //     without invoking `before_write`, and cleanly restores `0x55`.
        assert!(validate_livepatch_target(base + 4).is_ok());
        let armed_ok = core::sync::atomic::AtomicBool::new(false);
        assert_eq!(
            livepatch_text_poke_u8(
                base + 4,
                None,
                INT3_OPCODE,
                livepatch::Errno::EBUSY,
                &|| {
                    armed_ok.store(true, Ordering::SeqCst);
                }
            ),
            Ok(0x55)
        );
        assert!(armed_ok.load(Ordering::SeqCst));
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        let armed_fail = core::sync::atomic::AtomicBool::new(false);
        assert_eq!(
            livepatch_text_poke_u8(
                base + 4,
                None,
                INT3_OPCODE,
                livepatch::Errno::EBUSY,
                &|| {
                    armed_fail.store(true, Ordering::SeqCst);
                }
            ),
            Err(livepatch::Errno::EBUSY)
        );
        assert!(!armed_fail.load(Ordering::SeqCst));
        assert_eq!(
            livepatch_text_poke_u8(
                base + 4,
                Some(0x90),
                0x55,
                livepatch::Errno::EINVAL,
                &|| {
                    armed_fail.store(true, Ordering::SeqCst);
                }
            ),
            Err(livepatch::Errno::EINVAL)
        );
        assert!(!armed_fail.load(Ordering::SeqCst));
        assert_eq!(
            livepatch_text_poke_u8(
                base + 4,
                Some(INT3_OPCODE),
                0x55,
                livepatch::Errno::EINVAL,
                &|| {},
            ),
            Ok(INT3_OPCODE)
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            0x55
        );

        // 6. Install uprobe at base + 8 (`0x48 0x89`) for TGID 4242 -> patches `0xCC`.
        let up_id = install_int3_uprobe(
            "up_test",
            4242,
            base + 8,
            "/bin/test",
            0x8,
            ProbeKind::Entry,
            0,
        )
        .expect("install uprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 8) as *const u8) },
            INT3_OPCODE
        );

        // Wrong TGID ignores uprobe `#BP`.
        let mut urflags = RFLAGS_IF | 0x2;
        assert_eq!(
            handle_uprobe_breakpoint(9999, base + 9, &regs, &mut urflags),
            None
        );

        let xol = handle_uprobe_breakpoint(4242, base + 9, &regs, &mut urflags).unwrap();
        assert_ne!(xol, base + 8);
        assert_eq!(code_buf[8], INT3_OPCODE);
        assert_eq!(urflags, RFLAGS_IF | 0x2);
        assert_eq!(uprobe_slot_hits(up_id), 1);

        // Removing a probe cannot invalidate a thread's saved XOL RIP.
        remove_int3_uprobe(up_id).expect("remove uprobe mid-step");
        assert_eq!(code_buf[8], 0x48);
        assert_eq!(
            handle_uprobe_breakpoint(4242, xol + 4, &regs, &mut urflags),
            Some(base + 11)
        );
        reap_retired_uprobes();
        assert!(!has_active_int3_uprobes());

        // 7. Nested Ring-0 kprobe XOL single-step stack (P0-4): outer kprobe A + nested
        //    kprobe B both execute out of their XOL slots and restore RIP/RFLAGS in LIFO
        //    order while keeping `0xCC` continuously armed in `.text`.
        let kp_a = install_int3_kprobe("kp_a", "sym_a", 0, base + 4, ProbeKind::Entry, 0)
            .expect("install kp_a");
        let kp_b = install_int3_kprobe("kp_b", "sym_b", 0, base + 28, ProbeKind::Entry, 0)
            .expect("install kp_b");
        let pokes_before_nested = HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire);
        let mut rflags_outer = RFLAGS_IF | 0x2;
        let xol_a = handle_kprobe_breakpoint(base + 5, &regs, &mut rflags_outer)
            .expect("outer #BP XOL address");
        assert_eq!(
            unsafe { core::ptr::read_volatile(xol_a as *const u8) },
            0x55
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        let mut rflags_inner = 0x2u64; // IF=0 inside nested exception
        let xol_b = handle_kprobe_breakpoint(base + 29, &regs, &mut rflags_inner)
            .expect("inner #BP XOL address");
        assert_eq!(
            unsafe { core::ptr::read_volatile(xol_b as *const u8) },
            0x90
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 28) as *const u8) },
            INT3_OPCODE
        );
        assert_ne!(rflags_inner & RFLAGS_TF, 0);
        // An unrelated #DB, the outer frame, a pre-execution breakpoint and
        // the inner slot's padding cannot release either pending frame.
        let inner_slot = KPROBE_SLOTS
            .iter()
            .find(|s| s.id.load(Ordering::Acquire) == kp_b)
            .unwrap();
        assert!(at_kprobe_xol_start(xol_b));
        assert!(!at_kprobe_xol_start(xol_a));
        for unrelated in [base + 5, xol_a + 1, xol_b, xol_b + 2, xol_b + 16] {
            let mut rip = unrelated;
            let mut flags = rflags_inner;
            assert!(!handle_kprobe_singlestep(&mut rip, &mut flags));
            assert_eq!((rip, flags), (unrelated, rflags_inner));
            assert_eq!(inner_slot.stepping_cpus.load(Ordering::Acquire), 1);
        }
        // Inner `#DB` completes first, advancing RIP back to `base + 29`.
        let mut rip_inner = xol_b + 1;
        assert!(handle_kprobe_singlestep(&mut rip_inner, &mut rflags_inner));
        assert_eq!(rip_inner, base + 29);
        assert_eq!(rflags_inner & RFLAGS_TF, 0);
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 28) as *const u8) },
            INT3_OPCODE
        );
        // Outer `#DB` completes second, advancing RIP back to `base + 5` and restoring IF=1.
        let mut rip_outer = xol_a + 1;
        assert!(handle_kprobe_singlestep(&mut rip_outer, &mut rflags_outer));
        assert_eq!(rip_outer, base + 5);
        assert_eq!(rflags_outer & RFLAGS_TF, 0);
        assert_ne!(rflags_outer & RFLAGS_IF, 0);
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_before_nested,
            "nested #BP/#DB must never write to .text"
        );
        remove_int3_kprobe(kp_b).expect("remove kp_b");
        remove_int3_kprobe(kp_a).expect("remove kp_a");

        // 8. Prefix-decoder hardening (P2-1): reject redundant REX and >4 legacy prefixes.
        assert!(!is_probe_opcode_safe(&[0x48, 0x48, 0xCF]));
        assert!(!is_probe_opcode_safe(&[0x66, 0x66, 0x66, 0x66, 0x66, 0x9D]));
        assert!(is_probe_opcode_safe(&[0x48, 0x89, 0xE5]));

        // 9. Per-CPU eBPF recursion guard blocks nested entry on the same CPU.
        let g1 = enter_bpf_prog_guard(0).expect("first guard");
        assert!(!g1.scratch_ptr().is_null());
        assert!(enter_bpf_prog_guard(0).is_none());
        drop(g1);
        assert!(enter_bpf_prog_guard(0).is_some());

        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_relocates_disp_before_immediate() {
        let insn = [0x83, 0x3d, 0xf0, 0xff, 0xff, 0xff, 0x12];
        assert_eq!(decode_xol_instruction(&insn), None);
        let layout = decode_xol_layout(&insn).unwrap();
        assert_eq!(
            (layout.len, layout.rip_disp, layout.mem_access_bytes),
            (7, Some(2), 4)
        );
        assert_eq!(decode_xol_layout(&insn[..6]), None);
        let code = xol_code(&insn, layout.rip_disp, 0x2000, 0x4000).unwrap();
        assert_eq!(
            &code[..8],
            &[0x83, 0x3d, 0xf0, 0xdf, 0xff, 0xff, 0x12, INT3_OPCODE]
        );
        assert!(xol_code(&insn, layout.rip_disp, 0x2000, 0x8000_2000).is_err());
    }

    #[test]
    fn uprobe_xol_concurrent_borrowers_and_exit() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[..7].copy_from_slice(&[0x48, 0x8b, 0x05, 0x21, 0, 0, 0]);
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));
        let id =
            install_int3_uprobe("shared", 1234, base, "/bin/test", 0, ProbeKind::Entry, 0).unwrap();
        let idx = UPROBE_SLOTS
            .iter()
            .position(|s| {
                s.id.load(Ordering::Relaxed) == id && s.state.load(Ordering::Acquire) == SLOT_ARMED
            })
            .unwrap();
        let slot = &UPROBE_SLOTS[idx];
        let xol = slot.xol_va.load(Ordering::Acquire);
        assert_ne!(xol, base);
        let code = *HOSTED_XOL[idx].lock();
        let disp = i32::from_le_bytes(code[3..7].try_into().unwrap());
        assert_eq!(xol as i64 + 7 + disp as i64, base as i64 + 7 + 0x21);
        assert_eq!(code[7], INT3_OPCODE);
        let regs = ProbePtRegs::default();
        let mut flags = RFLAGS_TF | RFLAGS_IF;
        // Simulate siblings in one mm, all paused at the displaced load.
        for tid in 1234..1300 {
            assert_eq!(text.0[0], INT3_OPCODE);
            assert_eq!(
                uprobe_breakpoint_in_mm(tid, 1234, 0, base + 1, &regs, &mut flags),
                Some(xol)
            );
        }
        assert_eq!(uprobe_slot_hits(id), 66);
        assert_eq!(slot.stepping_threads.load(Ordering::Acquire), 66);
        // Unrelated `#DB` (e.g. fault-class HW exec breakpoint at `xol` before instruction
        // finishes) must return `NotHandled` and leave the step pinned.
        let mut unrelated_rip = xol;
        assert_eq!(
            handle_uprobe_singlestep(1234, &mut unrelated_rip, &mut flags),
            UprobeStepOutcome::NotHandled
        );
        assert_eq!(unrelated_rip, xol);
        assert_eq!(flags, RFLAGS_TF | RFLAGS_IF);
        assert_eq!(slot.stepping_threads.load(Ordering::Acquire), 66);
        assert_eq!(
            uprobe_breakpoint_in_mm(1300, 1234, 0, xol + 8, &regs, &mut flags),
            None
        );
        assert_eq!(
            uprobe_breakpoint_in_mm(1234, 1234, 0, xol + 8, &regs, &mut flags),
            Some(base + 7)
        );
        assert_eq!(slot.stepping_threads.load(Ordering::Acquire), 65);
        for tid in 1235..1300 {
            cleanup_pending_uprobe_step_for_tid(tid);
        }
        assert_eq!(slot.stepping_threads.load(Ordering::Acquire), 0);
        assert_eq!(text.0[0], INT3_OPCODE);
        remove_int3_uprobe(id).unwrap();
        assert_eq!(text.0[0], 0x48);
        assert_eq!(slot.state.load(Ordering::Acquire), SLOT_EMPTY);
        assert_eq!(slot.xol_va.load(Ordering::Acquire), 0);
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_same_page_sibling_sync_and_clone_vm_cleanup() {
        let _test_guard = HOSTED_PROBE_TEST_LOCK.lock();

        // Allocate an aligned 4 KiB simulated user text page so `va1` and `va2`
        // strictly share the same 4 KiB page (`(va1 & !0xfff) == (va2 & !0xfff)`).
        #[repr(align(4096))]
        struct AlignedPage([u8; 4096]);
        let mut page = AlignedPage([0x90u8; 4096]);
        page.0[0x10] = 0x55; // push rbp
        page.0[0x20] = 0x53; // push rbx
        let base = page.0.as_mut_ptr() as usize as u64;
        let va1 = base + 0x10;
        let va2 = base + 0x20;
        assert_eq!(va1 & !0xfff, va2 & !0xfff);
        *HOSTED_TEXT_RANGE.lock() = Some((base, page.0.len()));

        // 1. Install two uprobes on the same 4 KiB page for TGID 5000.
        let up1 = install_int3_uprobe("up_p1", 5000, va1, "/bin/app", 0x10, ProbeKind::Entry, 0)
            .expect("install up1");
        let up2 = install_int3_uprobe("up_p2", 5000, va2, "/bin/app", 0x20, ProbeKind::Entry, 0)
            .expect("install up2");
        assert_eq!(
            unsafe { core::ptr::read_volatile(va1 as *const u8) },
            INT3_OPCODE
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile(va2 as *const u8) },
            INT3_OPCODE
        );

        // Simulate a stale `pinned_phys` + disarmed `orig_byte` on `up2` (as if a
        // concurrent fork CoW split moved the page and a `#DB` hit `CowBusy`).
        let idx2 = UPROBE_SLOTS
            .iter()
            .position(|s| {
                s.state.load(Ordering::Acquire) == SLOT_ARMED && s.id.load(Ordering::Acquire) == up2
            })
            .expect("find up2 slot");
        UPROBE_SLOTS[idx2]
            .pinned_phys
            .store(0xdead_0020, Ordering::Release);
        unsafe {
            core::ptr::write_volatile(va2 as *mut u8, 0x53);
        }

        // Single reclaim pass must atomically sync sibling `up2`'s `pinned_phys`
        // and re-arm `0xCC` on `va2` alongside `up1`.
        reclaim_parent_uprobe_cow_for_as(5000, 0);
        assert_eq!(UPROBE_SLOTS[idx2].pinned_phys.load(Ordering::Acquire), va2);
        assert_eq!(
            unsafe { core::ptr::read_volatile(va2 as *const u8) },
            INT3_OPCODE
        );

        // 2. Simulate `CLONE_VM` (non-`CLONE_THREAD`): attach a shared `mm_root_phys`
        //    to both slots owned by TGID 5000, then invoke `cleanup_uprobes_for_range`
        //    from a DISTINCT TGID (5001) sharing the same `mm_root_phys`.
        const SHARED_ROOT: u64 = 0x1234_5000;
        for slot in UPROBE_SLOTS.iter() {
            let id = slot.id.load(Ordering::Acquire);
            if id == up1 || id == up2 {
                slot.mm_root_phys.store(SHARED_ROOT, Ordering::Release);
            }
        }
        cleanup_uprobes_for_range(
            5001,
            SHARED_ROOT,
            base as usize,
            (base + 4096) as usize,
            true,
        );
        assert_eq!(unsafe { core::ptr::read_volatile(va1 as *const u8) }, 0x55);
        assert_eq!(unsafe { core::ptr::read_volatile(va2 as *const u8) }, 0x53);
        assert!(!has_active_int3_uprobes());

        // 3. Round-6 P0-1: Fork snapshot captured while `fork_in_progress == true`
        //    must still strip `0xCC` from the forked child even if the parent's
        //    uprobe slot is retired to `SLOT_EMPTY` before `cleanup_uprobes_on_fork_child`.
        let up3 = install_int3_uprobe("up_fork", 6000, va1, "/bin/app", 0x10, ProbeKind::Entry, 0)
            .expect("install up3");
        let fork_snap = snapshot_uprobes_for_fork_as(6000, 0);
        assert!(!fork_snap.is_empty());
        // Simulate parent disarming & retiring `up3` while child still has `0xCC` in its copy.
        remove_int3_uprobe(up3).expect("remove up3 before child cleanup");
        assert!(!has_active_int3_uprobes());
        unsafe {
            core::ptr::write_volatile(va1 as *mut u8, INT3_OPCODE);
        }
        cleanup_uprobes_on_fork_child(6000, 0, 6001, &fork_snap)
            .expect("strip child using fork snapshot");
        assert_eq!(unsafe { core::ptr::read_volatile(va1 as *const u8) }, 0x55);

        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn kprobe_xol_decoder_and_text_poke_isolation() {
        let _test_guard = HOSTED_PROBE_TEST_LOCK.lock();

        // Common x86_64 kernel function entry instructions decode with exact lengths.
        assert_eq!(decode_xol_instruction(&[0x55]), Some(1)); // push rbp
        assert_eq!(decode_xol_instruction(&[0x41, 0x54]), Some(2)); // push r12
        assert_eq!(decode_xol_instruction(&[0x48, 0x89, 0xE5]), Some(3)); // mov rbp, rsp
        assert_eq!(decode_xol_instruction(&[0x48, 0x83, 0xEC, 0x28]), Some(4)); // sub rsp, 0x28
        assert_eq!(
            decode_xol_instruction(&[0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00]),
            Some(7)
        ); // sub rsp, 0x100
        assert_eq!(decode_xol_instruction(&[0x48, 0x8D, 0x04, 0x37]), Some(4)); // lea rax, [rdi+rsi]
        assert_eq!(decode_xol_instruction(&[0xF3, 0x0F, 0x1E, 0xFA]), Some(4)); // endbr64
        assert_eq!(
            decode_xol_instruction(&[0x0F, 0x1F, 0x44, 0x00, 0x00]),
            Some(5)
        ); // 5-byte nop
        assert_eq!(
            decode_xol_instruction(&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8]),
            Some(10)
        ); // movabs rax, imm64

        // RIP-relative operands, control-flow, privileged/flag ops, and truncated encodings fail closed.
        assert_eq!(
            decode_xol_instruction(&[0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00]),
            None
        ); // mov rax, [rip+0x10]
        assert_eq!(
            decode_xol_instruction(&[0x48, 0x8D, 0x3D, 0x00, 0x00, 0x00, 0x00]),
            None
        ); // lea rdi, [rip+0]
        assert_eq!(decode_xol_instruction(&[0xE8, 0, 0, 0, 0]), None); // call rel32
        assert_eq!(decode_xol_instruction(&[0xE9, 0, 0, 0, 0]), None); // jmp rel32
        assert_eq!(decode_xol_instruction(&[0xEB, 0x02]), None); // jmp rel8
        assert_eq!(decode_xol_instruction(&[0x74, 0x05]), None); // je rel8
        assert_eq!(decode_xol_instruction(&[0x0F, 0x84, 0, 0, 0, 0]), None); // je rel32
        assert_eq!(decode_xol_instruction(&[0xC3]), None); // ret
        assert_eq!(decode_xol_instruction(&[0xFF, 0xD0]), None); // call rax
        assert_eq!(decode_xol_instruction(&[0xFF, 0xE0]), None); // jmp rax
        assert_eq!(decode_xol_instruction(&[0x48, 0x83, 0xEC]), None); // truncated sub rsp, imm8
        assert_eq!(decode_xol_instruction(&[0x67, 0x8B, 0x00]), None); // 0x67 addrsize override

        // Multi-byte instruction (`lea rax, [rdi+rsi]` = 48 8D 04 37): XOL copies all 4 bytes,
        // `#BP` redirects to XOL without poking `.text`, `#DB` resumes at `probe_addr + 4`,
        // and RIP-relative instruction at offset 8 is rejected with `EINVAL`.
        let mut code_buf = [0x90u8; 32];
        code_buf[0..4].copy_from_slice(&[0x48, 0x8D, 0x04, 0x37]);
        code_buf[8..15].copy_from_slice(&[0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00]);
        let base = code_buf.as_mut_ptr() as usize as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, code_buf.len()));

        assert_eq!(
            install_int3_kprobe("rip_rel", "rip_sym", 0, base + 8, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );

        let pokes_before = HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire);
        let kp = install_int3_kprobe("lea_kp", "lea_sym", 0, base, ProbeKind::Entry, 0)
            .expect("arm multi-byte kprobe");
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_before + 1
        );
        assert_eq!(code_buf[0], INT3_OPCODE);
        assert_eq!(&code_buf[1..4], &[0x8D, 0x04, 0x37]);

        let regs = ProbePtRegs::default();
        let mut rflags = RFLAGS_IF | 0x2;
        let xol_va = handle_kprobe_breakpoint(base + 1, &regs, &mut rflags)
            .expect("multi-byte #BP XOL address");
        let xol_bytes = unsafe { core::slice::from_raw_parts(xol_va as *const u8, 5) };
        assert_eq!(xol_bytes, &[0x48, 0x8D, 0x04, 0x37, INT3_OPCODE]);
        assert_eq!(code_buf[0], INT3_OPCODE);
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_before + 1
        );

        let mut step_rip = xol_va + 4;
        assert!(handle_kprobe_singlestep(&mut step_rip, &mut rflags));
        assert_eq!(step_rip, base + 4);
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_before + 1
        );

        remove_int3_kprobe(kp).expect("disarm multi-byte kprobe");
        assert_eq!(
            HOSTED_KPROBE_TEXT_POKE_COUNT.load(Ordering::Acquire),
            pokes_before + 2
        );
        assert_eq!(&code_buf[0..4], &[0x48, 0x8D, 0x04, 0x37]);

        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_singlestep_tf_completion_and_hw_bp_preservation() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0..3].copy_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));

        let id = install_int3_uprobe("tf_step", 2100, base, "/bin/test", 0, ProbeKind::Entry, 0)
            .unwrap();
        let regs = ProbePtRegs::default();
        let mut rflags = RFLAGS_TF | RFLAGS_IF;
        let xol = handle_uprobe_breakpoint(2100, base + 1, &regs, &mut rflags).unwrap();
        assert_eq!(rflags, RFLAGS_TF | RFLAGS_IF);

        // Fault-class HW exec breakpoint at `xol` does NOT complete the step.
        let mut bp_rip = xol;
        assert_eq!(
            handle_uprobe_singlestep(2100, &mut bp_rip, &mut rflags),
            UprobeStepOutcome::NotHandled
        );
        assert_eq!(bp_rip, xol);

        // Disarming mid-step transitions to `SLOT_RETIRED` while keeping XOL intact.
        remove_int3_uprobe(id).expect("remove mid-step");
        assert!(has_active_int3_uprobes());

        // Hardware `#DB` at `xol + 3` completes the XOL step, rewrites RIP to `base + 3`,
        // preserves debugger `TF=1`, and flags `RETIRED_REAP_READY`.
        let mut step_rip = xol + 3;
        assert_eq!(
            handle_uprobe_singlestep(2100, &mut step_rip, &mut rflags),
            UprobeStepOutcome::HandledForwardToPtrace
        );
        assert_eq!(step_rip, base + 3);
        assert_ne!(rflags & RFLAGS_TF, 0);
        assert!(RETIRED_REAP_READY.load(Ordering::Acquire));

        // Subsequent `#DB` at `base + 3` is unrelated.
        assert_eq!(
            handle_uprobe_singlestep(2100, &mut step_rip, &mut rflags),
            UprobeStepOutcome::NotHandled
        );

        poll_reap_retired_uprobes();
        assert!(!has_active_int3_uprobes());
        assert!(!RETIRED_REAP_READY.load(Ordering::Acquire));
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_reinstall_while_retired_and_nested_steps() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0..3].copy_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp (3B)
        text.0[0x10..0x14].copy_from_slice(&[0x48, 0x83, 0xEC, 0x10]); // sub rsp, 0x10 (4B)
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));

        let id1 =
            install_int3_uprobe("first", 2200, base, "/bin/test", 0, ProbeKind::Entry, 0).unwrap();
        let regs = ProbePtRegs::default();
        let mut rflags = RFLAGS_IF | 0x2;
        let xol1 = uprobe_breakpoint_in_mm(2201, 2200, 0, base + 1, &regs, &mut rflags).unwrap();

        // Remove `id1` while TID 2201 still holds `xol1`; interior sub-page range
        // check must still identify `xol1` as kernel-owned.
        remove_int3_uprobe(id1).unwrap();
        assert!(has_uprobe_xol_in_range(
            2200,
            0,
            (xol1 + 0x100) as usize,
            (xol1 + 0x200) as usize
        ));
        assert!(has_uprobe_in_range(
            2200,
            0,
            (xol1 + 0x100) as usize,
            (xol1 + 0x200) as usize
        ));

        // Re-install at the SAME `base` while `id1` is still `SLOT_RETIRED`.
        let id2 =
            install_int3_uprobe("second", 2200, base, "/bin/test", 0, ProbeKind::Entry, 0).unwrap();
        let id3 = install_int3_uprobe(
            "nested_target",
            2200,
            base + 0x10,
            "/bin/test",
            0x10,
            ProbeKind::Entry,
            0,
        )
        .unwrap();
        let xol2 = uprobe_breakpoint_in_mm(2202, 2200, 0, base + 1, &regs, &mut rflags).unwrap();
        assert_ne!(xol1, xol2);

        // Old borrower finishes `xol1` cleanly -> triggers reap of retired slot `id1`
        // while `id2` and `id3` stay armed.
        assert_eq!(
            uprobe_breakpoint_in_mm(2201, 2200, 0, xol1 + 4, &regs, &mut rflags),
            Some(base + 3)
        );
        poll_reap_retired_uprobes();
        assert!(!has_uprobe_xol_in_range(
            2200,
            0,
            xol1 as usize,
            (xol1 + 4096) as usize
        ));
        assert!(has_uprobe_xol_in_range(
            2200,
            0,
            xol2 as usize,
            (xol2 + 4096) as usize
        ));

        // New borrower finishes `xol2`.
        assert_eq!(
            uprobe_breakpoint_in_mm(2202, 2200, 0, xol2 + 4, &regs, &mut rflags),
            Some(base + 3)
        );

        // Nested same-TID steps (`id2` -> `id3`), LIFO completion, and depth exhaustion.
        let n1 = uprobe_breakpoint_in_mm(2203, 2200, 0, base + 1, &regs, &mut rflags).unwrap();
        let n2 = uprobe_breakpoint_in_mm(2203, 2200, 0, base + 0x11, &regs, &mut rflags).unwrap();
        assert_eq!(
            uprobe_breakpoint_in_mm(2203, 2200, 0, n2 + 5, &regs, &mut rflags),
            Some(base + 0x14)
        );
        assert_eq!(
            uprobe_breakpoint_in_mm(2203, 2200, 0, n1 + 4, &regs, &mut rflags),
            Some(base + 3)
        );

        // Exhaust `MAX_UPROBE_NEST`: the (MAX_UPROBE_NEST + 1)-th nested hit returns `None`.
        for _ in 0..MAX_UPROBE_NEST {
            assert_eq!(
                uprobe_breakpoint_in_mm(2204, 2200, 0, base + 1, &regs, &mut rflags),
                Some(xol2)
            );
        }
        assert_eq!(
            uprobe_breakpoint_in_mm(2204, 2200, 0, base + 1, &regs, &mut rflags),
            None
        );
        cleanup_pending_uprobe_step_for_tid(2204);

        remove_int3_uprobe(id2).unwrap();
        remove_int3_uprobe(id3).unwrap();
        assert!(!has_active_int3_uprobes());
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_abandoned_step_unwinding_signal_and_ptrace() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0..3].copy_from_slice(&[0x48, 0x89, 0xE5]);
        text.0[0x10..0x14].copy_from_slice(&[0x48, 0x83, 0xEC, 0x10]);
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));

        let id_a =
            install_int3_uprobe("outer", 2300, base, "/bin/test", 0, ProbeKind::Entry, 0).unwrap();
        let id_b = install_int3_uprobe(
            "inner",
            2300,
            base + 0x10,
            "/bin/test",
            0x10,
            ProbeKind::Entry,
            0,
        )
        .unwrap();
        let regs = ProbePtRegs::default();
        let mut rflags = RFLAGS_IF | 0x2;

        // Outer step A at `sig_depth = 0`, then signal delivered -> inner step B at `sig_depth = 1`.
        let xol_a = uprobe_breakpoint_in_mm(2300, 2300, 0, base + 1, &regs, &mut rflags).unwrap();
        on_signal_frame_push(2300, 0, 1);
        let _xol_b =
            uprobe_breakpoint_in_mm(2300, 2300, 0, base + 0x11, &regs, &mut rflags).unwrap();

        // Simulate `siglongjmp` unwinding handler 1 immediately followed by handler 2 delivery:
        // `depth_before_push = 0, depth_after_push = 1` must unwind abandoned step B while
        // preserving outer step A so A's trailing `#BP` still completes!
        on_signal_frame_push(2300, 0, 1);
        // Normal `rt_sigreturn` back to `xol_a` preserves outer step A.
        sync_uprobe_steps_sig_depth(2300, 0, Some(xol_a));
        assert_eq!(
            uprobe_breakpoint_in_mm(2300, 2300, 0, xol_a + 4, &regs, &mut rflags),
            Some(base + 3)
        );

        // `rt_sigreturn` redirecting `ucontext.rip` away from `xol_a` unwinds outer step A.
        let _xol_a2 = uprobe_breakpoint_in_mm(2300, 2300, 0, base + 1, &regs, &mut rflags).unwrap();
        on_signal_frame_push(2300, 0, 1);
        sync_uprobe_steps_sig_depth(2300, 0, Some(base + 0x200));
        assert_eq!(UPROBE_STEPS[2300].lock().depth, 0);

        // `PTRACE_SETREGS` changing a nested signal handler's RIP must NOT cancel
        // a suspended outer step at `sig_depth == 0`.
        let xol_a3 = uprobe_breakpoint_in_mm(2300, 2300, 0, base + 1, &regs, &mut rflags).unwrap();
        on_signal_frame_push(2300, 0, 1);
        cancel_uprobe_step_if_rip_changed(2300, base + 0x300);
        assert_eq!(
            UPROBE_STEPS[2300].lock().depth,
            1,
            "ptrace edit in signal handler must not cancel outer step"
        );
        sync_uprobe_steps_sig_depth(2300, 0, Some(xol_a3));
        cancel_uprobe_step_if_rip_changed(2300, xol_a3); // still inside XOL -> kept
        assert_eq!(UPROBE_STEPS[2300].lock().depth, 1);
        cancel_uprobe_step_if_rip_changed(2300, base + 0x300); // left XOL at same sig_depth -> unwound
        assert_eq!(UPROBE_STEPS[2300].lock().depth, 0);

        // Removing the last probe while inside a signal handler, returning from the handler,
        // and installing a new probe must NOT leave `UPROBE_SIG_DEPTH` stale at 1.
        on_signal_frame_push(2300, 0, 1);
        remove_int3_uprobe(id_a).unwrap();
        remove_int3_uprobe(id_b).unwrap();
        assert!(!has_active_int3_uprobes());
        sync_uprobe_steps_sig_depth(2300, 0, Some(base + 0x100));
        assert_eq!(UPROBE_SIG_DEPTH[2300].load(Ordering::Acquire), 0);

        let id_c =
            install_int3_uprobe("fresh", 2300, base, "/bin/test", 0, ProbeKind::Entry, 0).unwrap();
        let xol_c = uprobe_breakpoint_in_mm(2300, 2300, 0, base + 1, &regs, &mut rflags).unwrap();
        on_signal_frame_push(2300, 0, 1);
        assert_eq!(
            UPROBE_STEPS[2300].lock().depth,
            1,
            "outer step must not be discarded by stale sig_depth"
        );
        sync_uprobe_steps_sig_depth(2300, 0, Some(xol_c));
        assert_eq!(
            uprobe_breakpoint_in_mm(2300, 2300, 0, xol_c + 4, &regs, &mut rflags),
            Some(base + 3)
        );
        remove_int3_uprobe(id_c).unwrap();
        assert!(!has_active_int3_uprobes());
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_disarm_restore_failure_rollback_and_sibling_sync() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0x10] = 0x55;
        text.0[0x20] = 0x53;
        let base = text.0.as_mut_ptr() as u64;
        let va1 = base + 0x10;
        let va2 = base + 0x20;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));

        let up1 =
            install_int3_uprobe("r1", 2400, va1, "/bin/test", 0x10, ProbeKind::Entry, 0).unwrap();
        let up2 =
            install_int3_uprobe("r2", 2400, va2, "/bin/test", 0x20, ProbeKind::Entry, 0).unwrap();

        // Inject transient `ENOMEM` on restore: `remove_int3_uprobe(up1)` must fail with
        // `ENOMEM`, roll `up1` back to `SLOT_ARMED`, keep `0xCC` armed, and remain functional.
        *HOSTED_INJECT_RESTORE_ERR.lock() = Some(SyscallError::ENOMEM);
        assert_eq!(remove_int3_uprobe(up1), Err(SyscallError::ENOMEM));
        assert_eq!(text.0[0x10], INT3_OPCODE);
        let regs = ProbePtRegs::default();
        let mut rflags = RFLAGS_IF | 0x2;
        let xol1 = handle_uprobe_breakpoint(2400, va1 + 1, &regs, &mut rflags)
            .expect("rolled-back uprobe remains armed and functional");
        assert_eq!(
            handle_uprobe_breakpoint(2400, xol1 + 2, &regs, &mut rflags),
            Some(va1 + 1)
        );

        // Simulate CoW frame replacement during disarm of `up1`: sibling `up2` on the same
        // page must have its `pinned_phys` updated to the new physical frame atomically.
        let idx2 = UPROBE_SLOTS
            .iter()
            .position(|s| {
                s.state.load(Ordering::Acquire) == SLOT_ARMED && s.id.load(Ordering::Acquire) == up2
            })
            .unwrap();
        let fake_new_page_phys = 0x0000_5555_0000u64;
        HOSTED_INJECT_DISARM_NEW_PHYS.store(fake_new_page_phys | 0x10, Ordering::Release);
        remove_int3_uprobe(up1).expect("disarm up1 succeeds");
        assert_eq!(text.0[0x10], 0x55);
        assert_eq!(
            UPROBE_SLOTS[idx2].pinned_phys.load(Ordering::Acquire),
            fake_new_page_phys | 0x20
        );
        assert_eq!(text.0[0x20], INT3_OPCODE);

        // Deferred-disarm path (`remove_int3_uprobe_or_defer`) marks `pending_disarm` on
        // transient `ENOMEM` and converges once `poll_reap_retired_uprobes()` retries.
        *HOSTED_INJECT_RESTORE_ERR.lock() = Some(SyscallError::ENOMEM);
        remove_int3_uprobe_or_defer(up2);
        assert_eq!(text.0[0x20], INT3_OPCODE);
        assert!(has_active_int3_uprobes());
        assert!(RETIRED_REAP_READY.load(Ordering::Acquire));
        poll_reap_retired_uprobes();
        assert_eq!(text.0[0x20], 0x53);
        assert!(!has_active_int3_uprobes());
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_decoder_hardening() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        // Reject LOCK prefix (`0xF0`), invalid LEA `mod == 3`, invalid Group 8 `/0..=/3`,
        // register-indexed RIP-rel `BT`, and FS/GS-prefixed RIP-rel operands.
        assert_eq!(decode_xol_layout(&[0xF0, 0x90]), None);
        assert_eq!(decode_xol_layout(&[0xF0, 0x48, 0x89, 0x08]), None);
        assert_eq!(decode_xol_layout(&[0x48, 0x8D, 0xC0]), None); // LEA rax, rax (#UD)
        assert_eq!(decode_xol_layout(&[0x0F, 0xBA, 0xC0, 0x01]), None); // Group 8 /0 (#UD)
        assert_eq!(decode_xol_layout(&[0x0F, 0xBA, 0xD8, 0x01]), None); // Group 8 /3 (#UD)
        assert_eq!(
            decode_xol_layout(&[0x48, 0x0F, 0xA3, 0x05, 0x10, 0, 0, 0]),
            None
        ); // BT [rip+0x10], rax
        assert_eq!(
            decode_xol_layout(&[0x64, 0x48, 0x8B, 0x05, 0x10, 0, 0, 0]),
            None
        ); // FS: mov rax, [rip+0x10]

        // Valid Group 8 `/4` (`bt eax, 1`).
        assert_eq!(
            decode_xol_layout(&[0x0F, 0xBA, 0xE0, 0x01]),
            Some(XolLayout {
                len: 4,
                rip_disp: None,
                mem_access_bytes: 4,
            })
        );

        // Multi-byte NOP (`0F 1F /0`) with RIP-relative ModRM consumes full encoding
        // and discards `rip_disp` (no memory access, no placement constraint).
        let nop7 = [0x0F, 0x1F, 0x05, 0x00, 0x00, 0x00, 0x80];
        assert_eq!(
            decode_xol_layout(&nop7),
            Some(XolLayout {
                len: 7,
                rip_disp: None,
                mem_access_bytes: 0,
            })
        );
        assert_eq!(decode_xol_instruction(&nop7), Some(7));
        // Invalid `0F 1F /1` rejected.
        assert_eq!(decode_xol_layout(&[0x0F, 0x1F, 0x0D, 0, 0, 0, 0]), None);

        // Self-referential RIP-relative memory read overlaps `user_va` (`0xCC`) -> rejected.
        let self_load_byte = [0x0F, 0xB6, 0x05, 0xF9, 0xFF, 0xFF, 0xFF]; // movzx eax, byte [rip-7]
        let lay_byte = decode_xol_layout(&self_load_byte).unwrap();
        assert!(rip_rel_overlaps_probe_byte(lay_byte, &self_load_byte));

        let self_load_qword = [0x48, 0x8B, 0x05, 0xF8, 0xFF, 0xFF, 0xFF]; // mov rax, [rip-8]
        let lay_qword = decode_xol_layout(&self_load_qword).unwrap();
        assert!(rip_rel_overlaps_probe_byte(lay_qword, &self_load_qword));

        // `LEA rax, [rip - 7]` computes address only (no memory read) -> allowed.
        let self_lea = [0x48, 0x8D, 0x05, 0xF9, 0xFF, 0xFF, 0xFF];
        let lay_lea = decode_xol_layout(&self_lea).unwrap();
        assert!(!rip_rel_overlaps_probe_byte(lay_lea, &self_lea));

        // End-to-end `install_int3_uprobe` rejects self-referential load with `EINVAL`
        // while accepting `LEA [rip - 7]`.
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0..7].copy_from_slice(&self_load_byte);
        text.0[0x20..0x27].copy_from_slice(&self_lea);
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));
        assert_eq!(
            install_int3_uprobe("self_rd", 2500, base, "/bin/test", 0, ProbeKind::Entry, 0),
            Err(SyscallError::EINVAL)
        );
        let lea_id = install_int3_uprobe(
            "self_lea",
            2500,
            base + 0x20,
            "/bin/test",
            0x20,
            ProbeKind::Entry,
            0,
        )
        .expect("LEA [rip-7] must be allowed");
        remove_int3_uprobe(lea_id).unwrap();
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn uprobe_xol_multithreaded_concurrent_hits_and_disarm() {
        extern crate std;
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        #[repr(align(4096))]
        struct Text([u8; 4096]);
        let mut text = Text([0x90; 4096]);
        text.0[0..3].copy_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp (3B)
        let base = text.0.as_mut_ptr() as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, 4096));

        let id = install_int3_uprobe("mt_uprobe", 2600, base, "/bin/test", 0, ProbeKind::Entry, 0)
            .unwrap();

        let workers = 8usize;
        let phase1_enter = alloc::sync::Arc::new(std::sync::Barrier::new(workers + 1));
        let phase1_release = alloc::sync::Arc::new(std::sync::Barrier::new(workers + 1));
        let borrowed_before_remove = alloc::sync::Arc::new(AtomicUsize::new(0));
        let mut handles = alloc::vec::Vec::new();
        for w in 0..workers {
            let b_enter = alloc::sync::Arc::clone(&phase1_enter);
            let b_release = alloc::sync::Arc::clone(&phase1_release);
            let borrowed = alloc::sync::Arc::clone(&borrowed_before_remove);
            let tid = 2600 + w as u64;
            handles.push(std::thread::spawn(move || {
                let regs = ProbePtRegs::default();
                let mut rflags = RFLAGS_IF | 0x2;
                // Deterministically borrow XOL slot BEFORE `remove_int3_uprobe` runs.
                // Always enter both barriers before asserting so a failure never hangs.
                let xol_opt = uprobe_breakpoint_in_mm(tid, 2600, 0, base + 1, &regs, &mut rflags);
                if let Some(xol) = xol_opt {
                    if xol != base {
                        // lint-fetch-add: allow (bounded by hosted test worker count = 8)
                        borrowed.fetch_add(1, Ordering::AcqRel);
                    }
                }
                b_enter.wait();
                // Wait until `remove_int3_uprobe` transitions the slot to `SLOT_RETIRED`.
                b_release.wait();
                let xol = xol_opt.expect("worker must borrow armed XOL slot before remove");
                assert_ne!(xol, base);
                assert_eq!(
                    uprobe_breakpoint_in_mm(tid, 2600, 0, xol + 4, &regs, &mut rflags),
                    Some(base + 3)
                );
            }));
        }

        // All 8 workers now hold references on the armed slot; disarm mid-step.
        phase1_enter.wait();
        assert_eq!(borrowed_before_remove.load(Ordering::Acquire), workers);
        remove_int3_uprobe(id).expect("remove succeeds mid-step");
        assert_eq!(text.0[0], 0x48);
        assert!(
            has_active_int3_uprobes(),
            "slot stays retired while workers hold XOL"
        );
        phase1_release.wait();
        for h in handles {
            h.join().expect("worker joined cleanly");
        }
        poll_reap_retired_uprobes();
        assert!(!has_active_int3_uprobes());

        // Phase 2: unbarriered concurrent hits racing a live removal.
        let id2 = install_int3_uprobe(
            "mt_uprobe2",
            2600,
            base,
            "/bin/test",
            0,
            ProbeKind::Entry,
            0,
        )
        .unwrap();
        let race_start = alloc::sync::Arc::new(std::sync::Barrier::new(workers + 1));
        let mut race_handles = alloc::vec::Vec::new();
        for w in 0..workers {
            let b = alloc::sync::Arc::clone(&race_start);
            let tid = 2600 + w as u64;
            race_handles.push(std::thread::spawn(move || {
                let regs = ProbePtRegs::default();
                let mut rflags = RFLAGS_IF | 0x2;
                b.wait();
                for _ in 0..64 {
                    if let Some(target) =
                        uprobe_breakpoint_in_mm(tid, 2600, 0, base + 1, &regs, &mut rflags)
                    {
                        if target != base {
                            let next = uprobe_breakpoint_in_mm(
                                tid,
                                2600,
                                0,
                                target + 4,
                                &regs,
                                &mut rflags,
                            );
                            assert_eq!(next, Some(base + 3));
                        }
                    }
                }
            }));
        }
        race_start.wait();
        remove_int3_uprobe(id2).expect("concurrent remove succeeds");
        for h in race_handles {
            h.join().expect("race worker joined cleanly");
        }
        poll_reap_retired_uprobes();
        assert!(!has_active_int3_uprobes());
        assert_eq!(text.0[0], 0x48);
        *HOSTED_TEXT_RANGE.lock() = None;
    }

    #[test]
    fn kprobe_rejects_raw_addresses_and_mid_instruction_offsets() {
        let _guard = HOSTED_PROBE_TEST_LOCK.lock();
        // Raw hex addresses and empty symbols must never resolve via trace::probes.
        assert_eq!(
            trace::probes::resolve_kprobe_target_addr("0xffffffff80100000", 0),
            None
        );
        assert_eq!(trace::probes::resolve_kprobe_target_addr("", 0), None);

        // Construct a small valid x86_64 function image:
        // [0..4]:  48 8d 04 37  => lea rax, [rdi + rsi] (4 bytes)
        // [4..7]:  48 89 c2     => mov rdx, rax         (3 bytes)
        // [7..12]: e8 00 00 00 00 => call rel32         (5 bytes)
        // [12..13]: 90          => nop                  (1 byte)
        // [13..14]: c3          => ret                  (1 byte)
        let mut code = [0x90u8; 32];
        code[0..4].copy_from_slice(&[0x48, 0x8D, 0x04, 0x37]);
        code[4..7].copy_from_slice(&[0x48, 0x89, 0xC2]);
        code[7..12].copy_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
        code[12] = 0x90;
        code[13] = 0xC3;
        let base = code.as_mut_ptr() as usize as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, code.len()));

        // Empty symbol name rejected fail-closed.
        assert_eq!(
            install_int3_kprobe("raw_addr", "", 0, base, ProbeKind::Entry, 0),
            Err(SyscallError::EINVAL)
        );
        // Mid-instruction offsets (+1/+2/+3 inside 4-byte LEA, +5 inside 3-byte MOV,
        // +8 inside 5-byte CALL) must all be rejected with EINVAL.
        for bad_off in [1u64, 2, 3, 5, 6, 8, 9, 10, 11] {
            assert_eq!(
                install_int3_kprobe(
                    "mid_insn",
                    "test_fn",
                    bad_off,
                    base + bad_off,
                    ProbeKind::Entry,
                    0
                ),
                Err(SyscallError::EINVAL),
                "expected mid-instruction offset +{bad_off} to fail with EINVAL"
            );
        }
        // Excessive offset > MAX_KPROBE_SYMBOL_OFFSET rejected.
        assert_eq!(
            install_int3_kprobe(
                "huge_off",
                "test_fn",
                MAX_KPROBE_SYMBOL_OFFSET + 1,
                base + MAX_KPROBE_SYMBOL_OFFSET + 1,
                ProbeKind::Entry,
                0
            ),
            Err(SyscallError::EINVAL)
        );

        // Valid entry (+0), post-LEA (+4), and post-CALL (+12) boundaries succeed,
        // even when an earlier kprobe is already armed at +0 (INT3 orig_byte walk).
        let id0 = install_int3_kprobe("kp_0", "test_fn", 0, base, ProbeKind::Entry, 0)
            .expect("entry +0 should succeed");
        let id4 = install_int3_kprobe("kp_4", "test_fn", 4, base + 4, ProbeKind::Entry, 0)
            .expect("boundary +4 should succeed across armed +0");
        let id12 = install_int3_kprobe("kp_12", "test_fn", 12, base + 12, ProbeKind::Entry, 0)
            .expect("boundary +12 should succeed across call rel32");

        remove_int3_kprobe(id12).expect("remove +12");
        remove_int3_kprobe(id4).expect("remove +4");
        remove_int3_kprobe(id0).expect("remove +0");
        assert_eq!(code[0], 0x48);
        assert_eq!(code[4], 0x48);
        assert_eq!(code[12], 0x90);

        // `0x66` operand-size override on near CALL/JMP/Jcc/RET must fail closed.
        assert_eq!(
            decode_boundary_insn_len(&[0x66, 0xE8, 0x00, 0x00, 0x00, 0x00]),
            None
        );
        assert_eq!(
            decode_boundary_insn_len(&[0x66, 0xE9, 0x00, 0x00, 0x00, 0x00]),
            None
        );
        assert_eq!(
            decode_boundary_insn_len(&[0x66, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]),
            None
        );
        assert_eq!(decode_boundary_insn_len(&[0x66, 0xC3]), None);
        assert_eq!(decode_boundary_insn_len(&[0x66, 0xC2, 0x08, 0x00]), None);

        // Explicit symbol size upper bound prevents walking past a function end
        // into adjacent code even when bytes are decodable, and next-symbol
        // clamping rejects offsets reaching an adjacent registered symbol.
        trace::probes::register_kernel_symbol_with_size("test_fn_bounded", base, Some(12));
        trace::probes::register_kernel_symbol("test_fn_next_neighbor", base + 7);
        assert_eq!(
            install_int3_kprobe(
                "oob_sym",
                "test_fn_bounded",
                12,
                base + 12,
                ProbeKind::Entry,
                0
            ),
            Err(SyscallError::EINVAL)
        );
        // Clamped by `test_fn_next_neighbor` at base + 7 (offset +4 is 3-byte MOV [4..7], valid;
        // offset +7 reaches neighbor, rejected).
        assert_eq!(
            install_int3_kprobe(
                "oob_neighbor",
                "test_fn_bounded",
                7,
                base + 7,
                ProbeKind::Entry,
                0
            ),
            Err(SyscallError::EINVAL)
        );
        // Mismatched base address for a registered symbol is rejected fail-closed.
        assert_eq!(
            install_int3_kprobe(
                "bad_base",
                "test_fn_bounded",
                0,
                base + 4,
                ProbeKind::Entry,
                0
            ),
            Err(SyscallError::EINVAL)
        );
        let id_in = install_int3_kprobe(
            "in_sym",
            "test_fn_bounded",
            4,
            base + 4,
            ProbeKind::Entry,
            0,
        )
        .expect("in-bounds offset +4 succeeds");
        remove_int3_kprobe(id_in).expect("remove bounded +4");

        *HOSTED_TEXT_RANGE.lock() = None;
    }

    /// Regression test for PR #503: `disarm_kprobe_slot` must release
    /// `KPROBE_ADMIN_LOCK` before draining active `#BP` handlers (`in_flight > 0`)
    /// so concurrent kprobe administrative operations cannot deadlock against the
    /// drain loop.
    #[test]
    fn kprobe_disarm_releases_admin_lock_while_draining_active_handler() {
        extern crate std;

        let _test_guard = HOSTED_PROBE_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        struct RangeCleanup;
        impl Drop for RangeCleanup {
            fn drop(&mut self) {
                *HOSTED_TEXT_RANGE.lock() = None;
            }
        }
        let _range_cleanup = RangeCleanup;

        let mut code_buf = [0x90u8; 32];
        let base = code_buf.as_mut_ptr() as usize as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, code_buf.len()));

        let id_a = install_int3_kprobe("kp_drain_a", "drain_fn", 0, base + 4, ProbeKind::Entry, 0)
            .expect("install slot A");
        let id_b = install_int3_kprobe("kp_drain_b", "drain_fn", 8, base + 12, ProbeKind::Entry, 0)
            .expect("install slot B");

        let slot_a_idx = KPROBE_SLOTS
            .iter()
            .position(|s| s.id.load(Ordering::Acquire) == id_a)
            .expect("locate slot A");

        struct DrainGuard {
            slot_a_idx: usize,
            pinned: bool,
            remover: Option<std::thread::JoinHandle<Result<(), SyscallError>>>,
            id_a: Option<u64>,
            id_b: Option<u64>,
        }
        impl Drop for DrainGuard {
            fn drop(&mut self) {
                if self.pinned {
                    KPROBE_SLOTS[self.slot_a_idx]
                        .in_flight
                        .fetch_sub(1, Ordering::AcqRel);
                    self.pinned = false;
                }
                let removed_a = if let Some(handle) = self.remover.take() {
                    matches!(handle.join(), Ok(Ok(())))
                } else {
                    false
                };
                if !removed_a {
                    if let Some(id_a) = self.id_a.take() {
                        let _ = remove_int3_kprobe(id_a);
                    }
                }
                if let Some(id_b) = self.id_b.take() {
                    let _ = remove_int3_kprobe(id_b);
                }
            }
        }
        let mut drain_guard = DrainGuard {
            slot_a_idx,
            pinned: false,
            remover: None,
            id_a: Some(id_a),
            id_b: Some(id_b),
        };

        // Pin slot A in active-handler drain so `disarm_kprobe_slot` stays in
        // its drain loop until we release `in_flight`.
        KPROBE_SLOTS[slot_a_idx]
            .in_flight
            // lint-fetch-add: allow (test-only active handler pin)
            .fetch_add(1, Ordering::AcqRel);
        drain_guard.pinned = true;

        drain_guard.remover = Some(std::thread::spawn(move || remove_int3_kprobe(id_a)));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut saw_disarming = false;
        let mut spins = 0u32;
        while std::time::Instant::now() < deadline {
            if KPROBE_SLOTS[slot_a_idx].state.load(Ordering::Acquire) == SLOT_DISARMING {
                saw_disarming = true;
                break;
            }
            spins = spins.saturating_add(1);
            if spins < 1024 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
        assert!(
            saw_disarming,
            "slot A did not enter SLOT_DISARMING while in_flight > 0"
        );

        // `disarm_kprobe_slot` transitions the slot to `SLOT_DISARMING` and then
        // drops `KPROBE_ADMIN_LOCK` before entering the `in_flight` drain loop.
        // Wait until `KPROBE_ADMIN_LOCK` becomes acquirable while `in_flight == 1`;
        // if the lock were held across the drain loop, `try_lock()` would stay
        // contended forever.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut saw_unlocked_while_draining = false;
        let mut spins = 0u32;
        while std::time::Instant::now() < deadline {
            if let Some(admin_guard) = KPROBE_ADMIN_LOCK.try_lock() {
                if KPROBE_SLOTS[slot_a_idx].state.load(Ordering::Acquire) == SLOT_DISARMING {
                    saw_unlocked_while_draining = true;
                    drop(admin_guard);
                    break;
                }
            }
            spins = spins.saturating_add(1);
            if spins < 1024 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
        assert!(
            saw_unlocked_while_draining,
            "KPROBE_ADMIN_LOCK was not released before draining active kprobe handlers"
        );
        assert_eq!(
            remove_int3_kprobe(id_b),
            Ok(()),
            "concurrent kprobe removal must succeed while sibling slot drains"
        );
        drain_guard.id_b = None;
        assert_eq!(
            KPROBE_SLOTS[slot_a_idx].state.load(Ordering::Acquire),
            SLOT_DISARMING,
            "slot A must remain SLOT_DISARMING until in_flight drops to 0"
        );

        KPROBE_SLOTS[slot_a_idx]
            .in_flight
            .fetch_sub(1, Ordering::AcqRel);
        drain_guard.pinned = false;
        let res = drain_guard
            .remover
            .take()
            .unwrap()
            .join()
            .expect("join slot A remover");
        if res.is_ok() {
            drain_guard.id_a = None;
        }
        assert_eq!(res, Ok(()));
        assert_eq!(
            KPROBE_SLOTS[slot_a_idx].state.load(Ordering::Acquire),
            SLOT_EMPTY
        );
        assert_eq!(code_buf[4], 0x90);
        assert_eq!(code_buf[12], 0x90);
    }
}
