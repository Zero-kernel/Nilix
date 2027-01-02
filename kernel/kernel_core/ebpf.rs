//! Static eBPF verifier, reference interpreter, and W^X-safe x86_64 JIT compiler.
//!
//! Provides Linux-compatible eBPF verification (DAG acyclicity, register liveness and
//! type tracking, 512-byte stack bounds & initialization, path-sensitive nullable map
//! value checks, whitelisted helper validation, and bounded state exploration), a
//! reference interpreter, and a native x86_64 System V AMD64 JIT compiler backed by
//! W^X-sealed `R-X` pages in `mm::BPF_JIT_REGION`.

use crate::syscall::SyscallError;
use alloc::sync::Arc;
#[cfg(test)]
use alloc::vec::Vec;

// ============================================================================
// eBPF ISA Constants & Limits
// ============================================================================

pub const BPF_MAX_INSNS: usize = 4096;
pub const BPF_STACK_SIZE: usize = 512;
pub const BPF_STATIC_CTX_SIZE: usize = 64;
pub const BPF_MAX_VERIFIER_STATES: usize = 16384;
pub const BPF_MAX_LOOKUP_SLOTS: usize = 32;
/// Update flag: the entry must exist.
const BPF_EXIST: u64 = 2;
pub const BPF_MAX_RINGBUF_SLOTS: usize = 16;
pub const BPF_MAX_RINGBUF_RESERVE: u32 = 4096;
pub const BPF_MAX_CALL_FRAMES: usize = 8;
pub const BPF_MAX_SUBPROGS: usize = 64;
pub const BPF_MAX_TAIL_CALLS: u32 = 33;
pub const BPF_MAX_LOOPS: u64 = 1 << 16;
pub const BPF_MAX_RUNTIME_INSNS: usize = 1_000_000;

// Instruction classes (code & 0x07)
pub const BPF_LD: u8 = 0x00;
pub const BPF_LDX: u8 = 0x01;
pub const BPF_ST: u8 = 0x02;
pub const BPF_STX: u8 = 0x03;
pub const BPF_ALU: u8 = 0x04;
pub const BPF_JMP: u8 = 0x05;
pub const BPF_JMP32: u8 = 0x06;
pub const BPF_ALU64: u8 = 0x07;

// Size modifiers (code & 0x18)
pub const BPF_W: u8 = 0x00; // 4 bytes
pub const BPF_H: u8 = 0x08; // 2 bytes
pub const BPF_B: u8 = 0x10; // 1 byte
pub const BPF_DW: u8 = 0x18; // 8 bytes

// Mode modifiers (code & 0xe0)
pub const BPF_IMM: u8 = 0x00;
pub const BPF_MEM: u8 = 0x60;

// Source operand (code & 0x08)
pub const BPF_K: u8 = 0x00;
pub const BPF_X: u8 = 0x08;

// ALU / ALU64 operations (code & 0xf0)
pub const BPF_ADD: u8 = 0x00;
pub const BPF_SUB: u8 = 0x10;
pub const BPF_MUL: u8 = 0x20;
pub const BPF_DIV: u8 = 0x30;
pub const BPF_OR: u8 = 0x40;
pub const BPF_AND: u8 = 0x50;
pub const BPF_LSH: u8 = 0x60;
pub const BPF_RSH: u8 = 0x70;
pub const BPF_NEG: u8 = 0x80;
pub const BPF_MOD: u8 = 0x90;
pub const BPF_XOR: u8 = 0xa0;
pub const BPF_MOV: u8 = 0xb0;
pub const BPF_ARSH: u8 = 0xc0;
pub const BPF_END: u8 = 0xd0;

// Endianness source modifiers for BPF_END
pub const BPF_TO_LE: u8 = 0x00;
pub const BPF_TO_BE: u8 = 0x08;

// JMP / JMP32 operations (code & 0xf0)
pub const BPF_JA: u8 = 0x00;
pub const BPF_JEQ: u8 = 0x10;
pub const BPF_JGT: u8 = 0x20;
pub const BPF_JGE: u8 = 0x30;
pub const BPF_JSET: u8 = 0x40;
pub const BPF_JNE: u8 = 0x50;
pub const BPF_JSGT: u8 = 0x60;
pub const BPF_JSGE: u8 = 0x70;
pub const BPF_CALL: u8 = 0x80;
pub const BPF_EXIT: u8 = 0x90;
pub const BPF_JLT: u8 = 0xa0;
pub const BPF_JLE: u8 = 0xb0;
pub const BPF_JSLT: u8 = 0xc0;
pub const BPF_JSLE: u8 = 0xd0;

// Pseudo markers in `LD_IMM64` / `BPF_CALL` src_reg
pub const BPF_PSEUDO_MAP_FD: u8 = 1;
pub const BPF_PSEUDO_CALL: u8 = 1;
pub const BPF_PSEUDO_FUNC: u8 = 4;

// Whitelisted Linux eBPF helper function IDs
pub const BPF_FUNC_MAP_LOOKUP_ELEM: i32 = 1;
pub const BPF_FUNC_MAP_UPDATE_ELEM: i32 = 2;
pub const BPF_FUNC_MAP_DELETE_ELEM: i32 = 3;
pub const BPF_FUNC_PROBE_READ: i32 = 4;
pub const BPF_FUNC_KTIME_GET_NS: i32 = 5;
pub const BPF_FUNC_GET_PRANDOM_U32: i32 = 7;
pub const BPF_FUNC_GET_SMP_PROCESSOR_ID: i32 = 8;
pub const BPF_FUNC_TAIL_CALL: i32 = 12;
pub const BPF_FUNC_GET_CURRENT_PID_TGID: i32 = 14;
pub const BPF_FUNC_GET_CURRENT_UID_GID: i32 = 15;
pub const BPF_FUNC_GET_CURRENT_COMM: i32 = 16;
pub const BPF_FUNC_REDIRECT: i32 = 23;
pub const BPF_FUNC_REDIRECT_MAP: i32 = 51;
pub const BPF_FUNC_GET_CURRENT_CGROUP_ID: i32 = 80;
pub const BPF_FUNC_PROBE_READ_USER: i32 = 112;
pub const BPF_FUNC_PROBE_READ_KERNEL: i32 = 113;
pub const BPF_FUNC_PROBE_READ_USER_STR: i32 = 114;
pub const BPF_FUNC_PROBE_READ_KERNEL_STR: i32 = 115;
pub const BPF_FUNC_KTIME_GET_BOOT_NS: i32 = 125;
pub const BPF_FUNC_RINGBUF_OUTPUT: i32 = 130;
pub const BPF_FUNC_RINGBUF_RESERVE: i32 = 131;
pub const BPF_FUNC_RINGBUF_SUBMIT: i32 = 132;
pub const BPF_FUNC_RINGBUF_DISCARD: i32 = 133;
pub const BPF_FUNC_RINGBUF_QUERY: i32 = 134;
pub const BPF_FUNC_KTIME_GET_COARSE_NS: i32 = 160;
pub const BPF_FUNC_LOOP: i32 = 181;

// BPF map type constants (mirrored from syscall/uring_security.rs)
pub const BPF_MAP_TYPE_HASH: u32 = 1;
pub const BPF_MAP_TYPE_ARRAY: u32 = 2;
pub const BPF_MAP_TYPE_PROG_ARRAY: u32 = 3;
pub const BPF_MAP_TYPE_PERCPU_HASH: u32 = 5;
pub const BPF_MAP_TYPE_PERCPU_ARRAY: u32 = 6;
pub const BPF_MAP_TYPE_LRU_HASH: u32 = 9;
pub const BPF_MAP_TYPE_DEVMAP: u32 = 14;
pub const BPF_MAP_TYPE_CPUMAP: u32 = 16;
pub const BPF_MAP_TYPE_RINGBUF: u32 = 27;

/// Encoded `BpfExecEnv::xdp_redirect` kinds.
pub const BPF_XDP_REDIRECT_NONE: u32 = 0;
pub const BPF_XDP_REDIRECT_DEV: u32 = 1;
pub const BPF_XDP_REDIRECT_CPU: u32 = 2;

// ============================================================================
// Decoded Instruction & Map Descriptor
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpfInsn {
    pub code: u8,
    pub dst_reg: u8,
    pub src_reg: u8,
    pub off: i16,
    pub imm: i32,
}

impl BpfInsn {
    #[inline]
    pub fn from_raw(raw: [u8; 8]) -> Self {
        Self {
            code: raw[0],
            dst_reg: raw[1] & 0x0f,
            src_reg: (raw[1] >> 4) & 0x0f,
            off: i16::from_ne_bytes([raw[2], raw[3]]),
            imm: i32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
        }
    }

    #[inline]
    pub fn to_raw(self) -> [u8; 8] {
        let off = self.off.to_ne_bytes();
        let imm = self.imm.to_ne_bytes();
        [
            self.code,
            (self.dst_reg & 0x0f) | ((self.src_reg & 0x0f) << 4),
            off[0],
            off[1],
            imm[0],
            imm[1],
            imm[2],
            imm[3],
        ]
    }
}

/// Metadata for a map referenced via `BPF_PSEUDO_MAP_FD` during verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpfMapMeta {
    pub map_idx: usize,
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub can_read: bool,
    pub can_write: bool,
}

/// Verified and map-relocated eBPF program ready for JIT compilation or interpretation.
pub struct VerifiedEbpfProgram {
    pub insns: mm::AdmittedVec<BpfInsn>,
    /// Sorted unique instruction offsets of every subprogram entry (`subprog_starts[0] == 0`).
    pub subprog_starts: mm::AdmittedVec<usize>,
    /// True when the program contains at least one verified `BPF_FUNC_TAIL_CALL`.
    pub has_tail_call: bool,
}

// ============================================================================
// Static Verifier
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegState {
    NotInit,
    Scalar {
        const_val: Option<i64>,
        umin: u64,
        umax: u64,
    },
    PtrToCtx {
        off: i32,
    },
    PtrToStack {
        frame: usize,
        off: i32,
    },
    PtrToFunc {
        subprog_idx: usize,
        entry_pc: usize,
    },
    ConstMapPtr {
        map_idx: usize,
        map_type: u32,
        key_size: u32,
        value_size: u32,
        can_read: bool,
        can_write: bool,
    },
    PtrToMapValue {
        map_idx: usize,
        value_size: u32,
        off: i32,
        can_write: bool,
    },
    PtrToMapValueOrNull {
        map_idx: usize,
        value_size: u32,
        can_write: bool,
    },
    PtrToRingbufMem {
        ref_id: u32,
        map_idx: usize,
        size: u32,
        off: i32,
    },
    PtrToRingbufMemOrNull {
        ref_id: u32,
        map_idx: usize,
        size: u32,
    },
}

impl RegState {
    #[inline]
    fn scalar_unknown() -> Self {
        Self::Scalar {
            const_val: None,
            umin: 0,
            umax: u64::MAX,
        }
    }

    #[inline]
    fn scalar_const(v: i64) -> Self {
        Self::Scalar {
            const_val: Some(v),
            umin: v as u64,
            umax: v as u64,
        }
    }

    #[inline]
    fn scalar_range(umin: u64, umax: u64) -> Self {
        if umin == umax {
            Self::scalar_const(umin as i64)
        } else {
            Self::Scalar {
                const_val: None,
                umin,
                umax,
            }
        }
    }

    #[inline]
    fn is_init(self) -> bool {
        !matches!(self, RegState::NotInit)
    }

    #[inline]
    fn is_scalar(self) -> bool {
        matches!(self, RegState::Scalar { .. })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct CallFrame {
    pc: usize,
    subprog_idx: usize,
    regs: [RegState; 11],
    stack_init: [u64; 8], // 512 bits = 512 stack bytes
    is_callback: bool,
    callback_entry_refs: u32,
}

impl CallFrame {
    fn main_entry() -> Self {
        let mut regs = [RegState::NotInit; 11];
        regs[1] = RegState::PtrToCtx { off: 0 };
        regs[10] = RegState::PtrToStack { frame: 0, off: 0 };
        Self {
            pc: 0,
            subprog_idx: 0,
            regs,
            stack_init: [0u64; 8],
            is_callback: false,
            callback_entry_refs: 0,
        }
    }

    #[inline]
    fn mark_stack_init(&mut self, offset_from_fp: i32, size: usize) {
        let start = (BPF_STACK_SIZE as i32 + offset_from_fp) as usize;
        for byte_idx in start..(start + size) {
            self.stack_init[byte_idx / 64] |= 1u64 << (byte_idx % 64);
        }
    }

    #[inline]
    fn is_stack_range_init(&self, offset_from_fp: i32, size: usize) -> bool {
        let Some(end_fp) = offset_from_fp.checked_add(size as i32) else {
            return false;
        };
        if offset_from_fp < -(BPF_STACK_SIZE as i32) || end_fp > 0 {
            return false;
        }
        let start = (BPF_STACK_SIZE as i32 + offset_from_fp) as usize;
        for byte_idx in start..(start + size) {
            if (self.stack_init[byte_idx / 64] & (1u64 << (byte_idx % 64))) == 0 {
                return false;
            }
        }
        true
    }
}

struct VerifierState {
    frames: mm::AdmittedVec<CallFrame>,
    /// Bitmask of currently acquired ringbuf reservation reference IDs (`0..32`).
    acquired_refs: u32,
}

impl VerifierState {
    fn entry() -> Result<Self, SyscallError> {
        let frames = mm::AdmittedVec::try_copy_from_slice(
            mm::HeapClass::CoreProcess,
            &[CallFrame::main_entry()],
        )
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self {
            frames,
            acquired_refs: 0,
        })
    }

    fn try_clone(&self) -> Result<Self, SyscallError> {
        Ok(Self {
            frames: mm::AdmittedVec::try_copy_from_slice(
                mm::HeapClass::CoreProcess,
                self.frames.as_slice(),
            )
            .map_err(|_| SyscallError::ENOMEM)?,
            acquired_refs: self.acquired_refs,
        })
    }

    #[inline]
    fn cur_frame_idx(&self) -> usize {
        self.frames.len() - 1
    }

    #[inline]
    fn cur(&self) -> &CallFrame {
        self.frames.last().expect("non-empty verifier call stack")
    }

    #[inline]
    fn cur_mut(&mut self) -> &mut CallFrame {
        self.frames
            .last_mut()
            .expect("non-empty verifier call stack")
    }

    #[inline]
    fn is_stack_range_init(&self, frame: usize, offset_from_fp: i32, size: usize) -> bool {
        self.frames
            .get(frame)
            .is_some_and(|f| f.is_stack_range_init(offset_from_fp, size))
    }

    #[inline]
    fn mark_stack_init(&mut self, frame: usize, offset_from_fp: i32, size: usize) -> bool {
        if let Some(f) = self.frames.get_mut(frame) {
            f.mark_stack_init(offset_from_fp, size);
            true
        } else {
            false
        }
    }

    fn alloc_ringbuf_ref(&mut self) -> Result<u32, SyscallError> {
        let free = !self.acquired_refs;
        if free == 0 {
            return Err(SyscallError::E2BIG);
        }
        let id = free.trailing_zeros();
        self.acquired_refs |= 1u32 << id;
        Ok(id)
    }

    fn release_ringbuf_ref(&mut self, ref_id: u32, replacement: RegState) {
        if ref_id < 32 {
            self.acquired_refs &= !(1u32 << ref_id);
        }
        for frame in &mut self.frames {
            for r in &mut frame.regs {
                if matches!(
                    *r,
                    RegState::PtrToRingbufMem { ref_id: id, .. }
                        | RegState::PtrToRingbufMemOrNull { ref_id: id, .. }
                        if id == ref_id
                ) {
                    *r = replacement;
                }
            }
        }
    }

    fn narrow_ringbuf_non_null(&mut self, ref_id: u32, map_idx: usize, size: u32) {
        let non_null = RegState::PtrToRingbufMem {
            ref_id,
            map_idx,
            size,
            off: 0,
        };
        for frame in &mut self.frames {
            for r in &mut frame.regs {
                if matches!(*r, RegState::PtrToRingbufMemOrNull { ref_id: id, .. } if id == ref_id)
                {
                    *r = non_null;
                }
            }
        }
    }
}

#[inline]
fn access_size_bytes(code: u8) -> usize {
    match code & 0x18 {
        BPF_B => 1,
        BPF_H => 2,
        BPF_W => 4,
        BPF_DW => 8,
        _ => unreachable!(),
    }
}

#[inline]
fn verify_log_write(log: &mut Option<&mut mm::AdmittedVec<u8>>, msg: &str) {
    if let Some(buf) = log.as_deref_mut() {
        for &b in msg.as_bytes() {
            if buf.try_push(b).is_err() {
                break;
            }
        }
    }
}

fn check_stack_bounds(off: i32, size: usize) -> Result<(), SyscallError> {
    let end = off.checked_add(size as i32).ok_or(SyscallError::EACCES)?;
    if off < -(BPF_STACK_SIZE as i32) || end > 0 {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

fn check_range_bounds(off: i32, size: usize, limit: usize) -> Result<(), SyscallError> {
    if off < 0 {
        return Err(SyscallError::EACCES);
    }
    let end = (off as usize)
        .checked_add(size)
        .ok_or(SyscallError::EACCES)?;
    if end > limit {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

/// Find the subprogram `(subprog_idx, start_pc, end_pc)` containing `pc`.
fn subprog_bounds(
    subprog_starts: &[usize],
    total_insns: usize,
    pc: usize,
) -> (usize, usize, usize) {
    let idx = match subprog_starts.binary_search(&pc) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    };
    let start = subprog_starts[idx];
    let end = subprog_starts.get(idx + 1).copied().unwrap_or(total_insns);
    (idx, start, end)
}

/// Evaluate a constant conditional jump predicate for static branch pruning.
fn eval_const_cond(op: u8, is_64: bool, lhs: i64, rhs: i64) -> bool {
    if is_64 {
        let lu = lhs as u64;
        let ru = rhs as u64;
        match op {
            BPF_JEQ => lu == ru,
            BPF_JNE => lu != ru,
            BPF_JGT => lu > ru,
            BPF_JGE => lu >= ru,
            BPF_JLT => lu < ru,
            BPF_JLE => lu <= ru,
            BPF_JSET => (lu & ru) != 0,
            BPF_JSGT => lhs > rhs,
            BPF_JSGE => lhs >= rhs,
            BPF_JSLT => lhs < rhs,
            BPF_JSLE => lhs <= rhs,
            _ => false,
        }
    } else {
        let lu = lhs as u32;
        let ru = rhs as u32;
        let ls = lu as i32;
        let rs = ru as i32;
        match op {
            BPF_JEQ => lu == ru,
            BPF_JNE => lu != ru,
            BPF_JGT => lu > ru,
            BPF_JGE => lu >= ru,
            BPF_JLT => lu < ru,
            BPF_JLE => lu <= ru,
            BPF_JSET => (lu & ru) != 0,
            BPF_JSGT => ls > rs,
            BPF_JSGE => ls >= rs,
            BPF_JSLT => ls < rs,
            BPF_JSLE => ls <= rs,
            _ => false,
        }
    }
}

/// Narrow unsigned scalar interval `[umin..=umax]` against a constant comparison `op c`.
/// Returns `(Option<taken_state>, Option<fallthrough_state>)`.
fn refine_scalar_branch(
    op: u8,
    is_64: bool,
    lhs: RegState,
    rhs_const: i64,
) -> (Option<RegState>, Option<RegState>) {
    let RegState::Scalar {
        const_val,
        umin,
        umax,
    } = lhs
    else {
        return (Some(lhs), Some(lhs));
    };
    if let Some(lv) = const_val {
        return if eval_const_cond(op, is_64, lv, rhs_const) {
            (Some(lhs), None)
        } else {
            (None, Some(lhs))
        };
    }
    // For 32-bit comparisons, only narrow when upper 32 bits are guaranteed zero.
    if !is_64 && umax > u64::from(u32::MAX) {
        return (Some(lhs), Some(lhs));
    }
    let c = if is_64 {
        rhs_const as u64
    } else {
        u64::from(rhs_const as u32)
    };
    let mk = |lo: u64, hi: u64| -> Option<RegState> {
        if lo > hi {
            None
        } else {
            Some(RegState::scalar_range(lo, hi))
        }
    };
    match op {
        BPF_JEQ => {
            let taken = if c >= umin && c <= umax {
                Some(RegState::scalar_const(c as i64))
            } else {
                None
            };
            let fall = if c < umin || c > umax {
                Some(lhs)
            } else if umin == umax {
                None
            } else if c == umin {
                mk(umin.saturating_add(1), umax)
            } else if c == umax {
                mk(umin, umax.saturating_sub(1))
            } else {
                Some(lhs)
            };
            (taken, fall)
        }
        BPF_JNE => {
            let (eq_t, eq_f) = refine_scalar_branch(BPF_JEQ, is_64, lhs, rhs_const);
            (eq_f, eq_t)
        }
        BPF_JLT => {
            let taken = if c == 0 {
                None
            } else {
                mk(umin, umax.min(c - 1))
            };
            let fall = mk(umin.max(c), umax);
            (taken, fall)
        }
        BPF_JLE => {
            let taken = mk(umin, umax.min(c));
            let fall = if c == u64::MAX {
                None
            } else {
                mk(umin.max(c + 1), umax)
            };
            (taken, fall)
        }
        BPF_JGT => {
            let taken = if c == u64::MAX {
                None
            } else {
                mk(umin.max(c + 1), umax)
            };
            let fall = mk(umin, umax.min(c));
            (taken, fall)
        }
        BPF_JGE => {
            let taken = mk(umin.max(c), umax);
            let fall = if c == 0 {
                None
            } else {
                mk(umin, umax.min(c - 1))
            };
            (taken, fall)
        }
        _ => (Some(lhs), Some(lhs)),
    }
}

/// Let other tasks run during a long verification, and end it if the caller is being
/// killed.
fn verifier_checkpoint() -> Result<(), SyscallError> {
    #[cfg(target_os = "none")]
    {
        crate::scheduler_hook::cond_resched();
        if crate::process::current_pid().is_some_and(crate::process::wait_should_abort) {
            return Err(SyscallError::EINTR);
        }
    }
    Ok(())
}

/// Statically verify an eBPF program, resolving `BPF_PSEUDO_MAP_FD` and `BPF_PSEUDO_FUNC`
/// references and discovering `BPF_PSEUDO_CALL` subprograms.
///
/// Enforces:
/// - Instruction bounds (`1..=BPF_MAX_INSNS`) and valid opcodes/register indices.
/// - Bounded loop verification via 3-color iterative DFS (rejecting infinite loops and
///   exceeding `BPF_MAX_VERIFIER_STATES` while accepting statically bounded loops).
/// - `BPF_PSEUDO_CALL` subprogram boundary isolation, max depth (`BPF_MAX_CALL_FRAMES`),
///   non-recursion, and caller-frame stack pointer tracking.
/// - `bpf_loop` (`BPF_FUNC_LOOP`) callback verification.
/// - `bpf_tail_call` (`BPF_FUNC_TAIL_CALL`) `PROG_ARRAY` verification.
/// - `bpf_ringbuf_{reserve,submit,discard,query,output}` acquired-reference leak & UAF prevention.
/// - `bpf_probe_read{,_kernel,_user,_kernel_str,_user_str}` destination buffer bounds safety.
/// - Register initialization & type safety (`R10` read-only, `R0` scalar at main `BPF_EXIT`).
pub fn verify_ebpf_program<F>(
    raw_insns: &[[u8; 8]],
    resolve_map_fd: F,
    log: Option<&mut mm::AdmittedVec<u8>>,
) -> Result<VerifiedEbpfProgram, SyscallError>
where
    F: FnMut(i32) -> Result<BpfMapMeta, SyscallError>,
{
    verify_ebpf_program_with_policy(raw_insns, resolve_map_fd, log, false)
}

/// Verify an eBPF program with explicit tracing helper privilege policy.
///
/// `allow_probe_read` must only be `true` for tracing program types
/// (`KPROBE`/`TRACEPOINT`/`PERF_EVENT`/`TRACING`/`LSM`) loaded by a caller holding
/// `CAP_PERFMON` or `CAP_SYS_ADMIN`.
pub fn verify_ebpf_program_with_policy<F>(
    raw_insns: &[[u8; 8]],
    resolve_map_fd: F,
    log: Option<&mut mm::AdmittedVec<u8>>,
    allow_probe_read: bool,
) -> Result<VerifiedEbpfProgram, SyscallError>
where
    F: FnMut(i32) -> Result<BpfMapMeta, SyscallError>,
{
    verify_ebpf_program_with_options(raw_insns, resolve_map_fd, log, allow_probe_read, false)
}

/// Verify an eBPF program with explicit helper-policy controls (`allow_probe_read`
/// for tracing programs, `allow_xdp_redirect` for `BPF_PROG_TYPE_XDP`).
pub fn verify_ebpf_program_with_options<F>(
    raw_insns: &[[u8; 8]],
    mut resolve_map_fd: F,
    mut log: Option<&mut mm::AdmittedVec<u8>>,
    allow_probe_read: bool,
    allow_xdp_redirect: bool,
) -> Result<VerifiedEbpfProgram, SyscallError>
where
    F: FnMut(i32) -> Result<BpfMapMeta, SyscallError>,
{
    if raw_insns.is_empty() || raw_insns.len() > BPF_MAX_INSNS {
        verify_log_write(&mut log, "ebpf: invalid instruction count\n");
        return Err(SyscallError::EINVAL);
    }

    let n = raw_insns.len();
    let mut insns = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    insns.try_reserve(n).map_err(|_| SyscallError::ENOMEM)?;
    let mut is_imm64_second = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, n)
        .map_err(|_| SyscallError::ENOMEM)?;

    // Pass 1: decode instructions, validate syntactic structure, resolve pseudo map FDs
    // and pseudo function pointers, mark second slots of `LD_IMM64`, and collect subprogram starts.
    let mut resolved_maps = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut resolved_funcs = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut subprog_starts: mm::AdmittedVec<usize> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    subprog_starts
        .try_push(0)
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut i = 0usize;
    while i < n {
        let mut insn = BpfInsn::from_raw(raw_insns[i]);
        if insn.dst_reg > 10 || insn.src_reg > 10 {
            verify_log_write(&mut log, "ebpf: register index out of range\n");
            return Err(SyscallError::EACCES);
        }
        if insn.code == (BPF_LD | BPF_DW | BPF_IMM) {
            if i + 1 >= n || insn.off != 0 || insn.dst_reg == 10 {
                verify_log_write(&mut log, "ebpf: malformed LD_IMM64\n");
                return Err(SyscallError::EINVAL);
            }
            let second = BpfInsn::from_raw(raw_insns[i + 1]);
            if second.code != 0 || second.dst_reg != 0 || second.src_reg != 0 || second.off != 0 {
                verify_log_write(&mut log, "ebpf: malformed LD_IMM64 second slot\n");
                return Err(SyscallError::EINVAL);
            }
            if insn.src_reg == BPF_PSEUDO_MAP_FD {
                if second.imm != 0 {
                    verify_log_write(&mut log, "ebpf: non-zero high imm on map FD\n");
                    return Err(SyscallError::EINVAL);
                }
                let meta = resolve_map_fd(insn.imm)?;
                resolved_maps
                    .try_push((i, meta))
                    .map_err(|_| SyscallError::ENOMEM)?;
                insn.imm = meta.map_idx as i32;
            } else if insn.src_reg == BPF_PSEUDO_FUNC {
                if second.imm != 0 {
                    verify_log_write(&mut log, "ebpf: non-zero high imm on pseudo func\n");
                    return Err(SyscallError::EINVAL);
                }
                let target_isize = (i as isize)
                    .checked_add(1)
                    .and_then(|v| v.checked_add(insn.imm as isize))
                    .ok_or(SyscallError::EACCES)?;
                if target_isize <= 0 || target_isize as usize >= n {
                    verify_log_write(&mut log, "ebpf: pseudo func target out of bounds\n");
                    return Err(SyscallError::EACCES);
                }
                let target_pc = target_isize as usize;
                if !subprog_starts.as_slice().contains(&target_pc) {
                    if subprog_starts.len() >= BPF_MAX_SUBPROGS {
                        verify_log_write(&mut log, "ebpf: too many subprograms\n");
                        return Err(SyscallError::E2BIG);
                    }
                    subprog_starts
                        .try_push(target_pc)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                resolved_funcs
                    .try_push((i, target_pc))
                    .map_err(|_| SyscallError::ENOMEM)?;
                insn.imm = target_pc as i32;
            } else if insn.src_reg != 0 {
                verify_log_write(&mut log, "ebpf: unsupported LD_IMM64 src_reg\n");
                return Err(SyscallError::EINVAL);
            }
            insns.try_push(insn).map_err(|_| SyscallError::ENOMEM)?;
            insns.try_push(second).map_err(|_| SyscallError::ENOMEM)?;
            is_imm64_second.as_mut_slice()[i + 1] = 1;
            i += 2;
        } else {
            if insn.code == (BPF_JMP | BPF_CALL) && insn.src_reg == BPF_PSEUDO_CALL {
                if insn.dst_reg != 0 || insn.off != 0 {
                    verify_log_write(&mut log, "ebpf: malformed BPF_PSEUDO_CALL\n");
                    return Err(SyscallError::EINVAL);
                }
                let target_isize = (i as isize)
                    .checked_add(1)
                    .and_then(|v| v.checked_add(insn.imm as isize))
                    .ok_or(SyscallError::EACCES)?;
                if target_isize <= 0 || target_isize as usize >= n {
                    verify_log_write(&mut log, "ebpf: subprogram call target out of bounds\n");
                    return Err(SyscallError::EACCES);
                }
                let target_pc = target_isize as usize;
                if !subprog_starts.as_slice().contains(&target_pc) {
                    if subprog_starts.len() >= BPF_MAX_SUBPROGS {
                        verify_log_write(&mut log, "ebpf: too many subprograms\n");
                        return Err(SyscallError::E2BIG);
                    }
                    subprog_starts
                        .try_push(target_pc)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            insns.try_push(insn).map_err(|_| SyscallError::ENOMEM)?;
            i += 1;
        }
    }

    subprog_starts.as_mut_slice().sort_unstable();
    for &sp in subprog_starts.as_slice() {
        if sp >= n || is_imm64_second.as_slice()[sp] != 0 {
            verify_log_write(&mut log, "ebpf: subprogram entry lands mid-LD_IMM64\n");
            return Err(SyscallError::EACCES);
        }
    }

    // Pass 2: 3-color iterative DFS abstract interpretation supporting bounded loops,
    // subprograms (`BPF_PSEUDO_CALL`), and `bpf_loop` callbacks.
    enum DfsEntry {
        Enter(VerifierState),
        Leave(usize),
    }

    let mut reachable = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, n)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut dfs_stack: mm::AdmittedVec<DfsEntry> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    // Index snapshots by instruction. Leave marks the exact snapshot
    // complete, so the cycle check still compares *all* frames and refs.
    struct Visit {
        state: VerifierState,
        previous: Option<usize>,
        active: bool,
    }
    let mut visits: mm::AdmittedVec<Visit> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut heads = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    heads
        .try_reserve_exact(n)
        .map_err(|_| SyscallError::ENOMEM)?;
    for _ in 0..n {
        heads
            .push_reserved(None::<usize>)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    // A loop may revisit one PC with many different register ranges, and each new
    // state is compared with all of them. The limits on steps and memory bound that
    // work, but it can take long, so it needs checkpoints too.
    let mut comparisons = 0usize;

    dfs_stack
        .try_push(DfsEntry::Enter(VerifierState::entry()?))
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut steps = 0usize;
    let mut has_tail_call = false;

    'dfs: while let Some(entry) = dfs_stack.pop() {
        let mut state = match entry {
            DfsEntry::Leave(idx) => {
                visits.as_mut_slice()[idx].active = false;
                continue;
            }
            DfsEntry::Enter(s) => s,
        };

        let head = heads.get_mut(state.cur().pc).ok_or(SyscallError::EACCES)?;
        let mut cursor = *head;
        while let Some(idx) = cursor {
            comparisons += 1;
            if comparisons % 1024 == 0 {
                verifier_checkpoint()?;
            }
            let visit = &visits.as_slice()[idx];
            if state.acquired_refs == visit.state.acquired_refs
                && state.frames.as_slice() == visit.state.frames.as_slice()
            {
                if visit.active {
                    verify_log_write(&mut log, "ebpf: infinite loop cycle detected\n");
                    return Err(SyscallError::EACCES);
                }
                continue 'dfs;
            }
            cursor = visit.previous;
        }
        let idx = visits.len();
        visits
            .try_push(Visit {
                state: state.try_clone()?,
                previous: *head,
                active: true,
            })
            .map_err(|_| SyscallError::ENOMEM)?;
        *head = Some(idx);
        dfs_stack
            .try_push(DfsEntry::Leave(idx))
            .map_err(|_| SyscallError::ENOMEM)?;

        loop {
            steps += 1;
            if steps % 256 == 0 {
                verifier_checkpoint()?;
            }
            if steps > BPF_MAX_VERIFIER_STATES {
                verify_log_write(&mut log, "ebpf: verifier state complexity limit exceeded\n");
                return Err(SyscallError::E2BIG);
            }
            let cur_pc = state.cur().pc;
            let (cur_subprog_idx, sub_start, sub_end) =
                subprog_bounds(subprog_starts.as_slice(), n, cur_pc);
            if cur_pc >= sub_end
                || cur_pc < sub_start
                || cur_subprog_idx != state.cur().subprog_idx
                || is_imm64_second.as_slice()[cur_pc] != 0
            {
                verify_log_write(
                    &mut log,
                    "ebpf: pc out of subprogram bounds or mid-LD_IMM64\n",
                );
                return Err(SyscallError::EACCES);
            }
            reachable.as_mut_slice()[cur_pc] = 1;

            let insn = insns.as_slice()[cur_pc];
            let class = insn.code & 0x07;
            let op = insn.code & 0xf0;
            let src_mode = insn.code & 0x08;

            match class {
                BPF_LD => {
                    if insn.code != (BPF_LD | BPF_DW | BPF_IMM) {
                        verify_log_write(&mut log, "ebpf: unsupported BPF_LD opcode\n");
                        return Err(SyscallError::EACCES);
                    }
                    if cur_pc + 1 >= sub_end {
                        verify_log_write(&mut log, "ebpf: LD_IMM64 crosses subprogram boundary\n");
                        return Err(SyscallError::EACCES);
                    }
                    reachable.as_mut_slice()[cur_pc + 1] = 1;
                    if insn.src_reg == BPF_PSEUDO_MAP_FD {
                        let meta = resolved_maps
                            .as_slice()
                            .iter()
                            .find(|(pc, _)| *pc == cur_pc)
                            .map(|(_, m)| *m)
                            .ok_or(SyscallError::EINVAL)?;
                        state.cur_mut().regs[insn.dst_reg as usize] = RegState::ConstMapPtr {
                            map_idx: meta.map_idx,
                            map_type: meta.map_type,
                            key_size: meta.key_size,
                            value_size: meta.value_size,
                            can_read: meta.can_read,
                            can_write: meta.can_write,
                        };
                    } else if insn.src_reg == BPF_PSEUDO_FUNC {
                        let entry_pc = resolved_funcs
                            .as_slice()
                            .iter()
                            .find(|(pc, _)| *pc == cur_pc)
                            .map(|(_, target)| *target)
                            .ok_or(SyscallError::EINVAL)?;
                        let target_subprog_idx = subprog_starts
                            .as_slice()
                            .binary_search(&entry_pc)
                            .map_err(|_| SyscallError::EINVAL)?;
                        state.cur_mut().regs[insn.dst_reg as usize] = RegState::PtrToFunc {
                            subprog_idx: target_subprog_idx,
                            entry_pc,
                        };
                    } else {
                        let lo = insn.imm as u32 as u64;
                        let hi = insns.as_slice()[cur_pc + 1].imm as u32 as u64;
                        state.cur_mut().regs[insn.dst_reg as usize] =
                            RegState::scalar_const((lo | (hi << 32)) as i64);
                    }
                    state.cur_mut().pc += 2;
                }

                BPF_LDX => {
                    if (insn.code & 0xe0) != BPF_MEM || insn.imm != 0 {
                        verify_log_write(&mut log, "ebpf: unsupported BPF_LDX mode\n");
                        return Err(SyscallError::EACCES);
                    }
                    if insn.dst_reg == 10 {
                        verify_log_write(&mut log, "ebpf: write to read-only R10\n");
                        return Err(SyscallError::EACCES);
                    }
                    let size = access_size_bytes(insn.code);
                    match state.cur().regs[insn.src_reg as usize] {
                        RegState::PtrToStack { frame, off } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_stack_bounds(eff, size)?;
                            if !state.is_stack_range_init(frame, eff, size) {
                                verify_log_write(&mut log, "ebpf: read of uninitialized stack\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        RegState::PtrToCtx { off } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_range_bounds(eff, size, BPF_STATIC_CTX_SIZE)?;
                        }
                        RegState::PtrToMapValue {
                            value_size, off, ..
                        } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_range_bounds(eff, size, value_size as usize)?;
                        }
                        RegState::PtrToRingbufMem {
                            size: rb_sz, off, ..
                        } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_range_bounds(eff, size, rb_sz as usize)?;
                        }
                        RegState::PtrToMapValueOrNull { .. }
                        | RegState::PtrToRingbufMemOrNull { .. } => {
                            verify_log_write(&mut log, "ebpf: dereference of nullable pointer\n");
                            return Err(SyscallError::EACCES);
                        }
                        _ => {
                            verify_log_write(&mut log, "ebpf: invalid LDX base register\n");
                            return Err(SyscallError::EACCES);
                        }
                    }
                    let max_loaded = match size {
                        1 => u64::from(u8::MAX),
                        2 => u64::from(u16::MAX),
                        4 => u64::from(u32::MAX),
                        _ => u64::MAX,
                    };
                    state.cur_mut().regs[insn.dst_reg as usize] =
                        RegState::scalar_range(0, max_loaded);
                    state.cur_mut().pc += 1;
                }

                BPF_ST | BPF_STX => {
                    if (insn.code & 0xe0) != BPF_MEM {
                        verify_log_write(&mut log, "ebpf: unsupported ST/STX mode\n");
                        return Err(SyscallError::EACCES);
                    }
                    if class == BPF_ST && insn.src_reg != 0 {
                        verify_log_write(&mut log, "ebpf: non-zero src_reg in BPF_ST\n");
                        return Err(SyscallError::EINVAL);
                    }
                    if class == BPF_STX {
                        if insn.imm != 0 {
                            verify_log_write(&mut log, "ebpf: non-zero imm in BPF_STX\n");
                            return Err(SyscallError::EINVAL);
                        }
                        if !state.cur().regs[insn.src_reg as usize].is_scalar() {
                            verify_log_write(
                                &mut log,
                                "ebpf: STX requires initialized scalar source\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                    }
                    let size = access_size_bytes(insn.code);
                    match state.cur().regs[insn.dst_reg as usize] {
                        RegState::PtrToStack { frame, off } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_stack_bounds(eff, size)?;
                            if !state.mark_stack_init(frame, eff, size) {
                                return Err(SyscallError::EACCES);
                            }
                        }
                        RegState::PtrToMapValue {
                            value_size,
                            off,
                            can_write,
                            ..
                        } => {
                            if !can_write {
                                verify_log_write(
                                    &mut log,
                                    "ebpf: store to read-only map value rejected\n",
                                );
                                return Err(SyscallError::EACCES);
                            }
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_range_bounds(eff, size, value_size as usize)?;
                        }
                        RegState::PtrToRingbufMem {
                            size: rb_sz, off, ..
                        } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_range_bounds(eff, size, rb_sz as usize)?;
                        }
                        RegState::PtrToMapValueOrNull { .. }
                        | RegState::PtrToRingbufMemOrNull { .. } => {
                            verify_log_write(&mut log, "ebpf: store through nullable pointer\n");
                            return Err(SyscallError::EACCES);
                        }
                        _ => {
                            verify_log_write(&mut log, "ebpf: invalid store target register\n");
                            return Err(SyscallError::EACCES);
                        }
                    }
                    state.cur_mut().pc += 1;
                }

                BPF_ALU | BPF_ALU64 => {
                    let is_64 = class == BPF_ALU64;
                    if insn.dst_reg == 10 {
                        verify_log_write(&mut log, "ebpf: ALU write to read-only R10\n");
                        return Err(SyscallError::EACCES);
                    }
                    if insn.off != 0 {
                        verify_log_write(&mut log, "ebpf: non-zero offset in ALU\n");
                        return Err(SyscallError::EINVAL);
                    }

                    if op == BPF_END {
                        if is_64 || insn.src_reg != 0 || !matches!(insn.imm, 16 | 32 | 64) {
                            verify_log_write(&mut log, "ebpf: invalid BPF_END\n");
                            return Err(SyscallError::EINVAL);
                        }
                        if !state.cur().regs[insn.dst_reg as usize].is_scalar() {
                            verify_log_write(&mut log, "ebpf: BPF_END on non-scalar\n");
                            return Err(SyscallError::EACCES);
                        }
                        let max_v = match insn.imm {
                            16 => u64::from(u16::MAX),
                            32 => u64::from(u32::MAX),
                            _ => u64::MAX,
                        };
                        state.cur_mut().regs[insn.dst_reg as usize] =
                            RegState::scalar_range(0, max_v);
                        state.cur_mut().pc += 1;
                        continue;
                    }

                    if op == BPF_NEG {
                        if src_mode != BPF_K || insn.src_reg != 0 || insn.imm != 0 {
                            verify_log_write(&mut log, "ebpf: invalid BPF_NEG\n");
                            return Err(SyscallError::EINVAL);
                        }
                        let dst_s = state.cur().regs[insn.dst_reg as usize];
                        let RegState::Scalar { const_val, .. } = dst_s else {
                            verify_log_write(&mut log, "ebpf: BPF_NEG on non-scalar\n");
                            return Err(SyscallError::EACCES);
                        };
                        state.cur_mut().regs[insn.dst_reg as usize] = match const_val {
                            Some(v) => {
                                if is_64 {
                                    RegState::scalar_const(v.wrapping_neg())
                                } else {
                                    RegState::scalar_const(u64::from(
                                        (v as i32).wrapping_neg() as u32
                                    )
                                        as i64)
                                }
                            }
                            None => {
                                if is_64 {
                                    RegState::scalar_unknown()
                                } else {
                                    RegState::scalar_range(0, u64::from(u32::MAX))
                                }
                            }
                        };
                        state.cur_mut().pc += 1;
                        continue;
                    }

                    if !matches!(
                        op,
                        BPF_ADD
                            | BPF_SUB
                            | BPF_MUL
                            | BPF_DIV
                            | BPF_OR
                            | BPF_AND
                            | BPF_LSH
                            | BPF_RSH
                            | BPF_MOD
                            | BPF_XOR
                            | BPF_MOV
                            | BPF_ARSH
                    ) {
                        verify_log_write(&mut log, "ebpf: unsupported ALU opcode\n");
                        return Err(SyscallError::EINVAL);
                    }

                    if src_mode == BPF_K && insn.src_reg != 0 {
                        verify_log_write(&mut log, "ebpf: non-zero src_reg in ALU_K\n");
                        return Err(SyscallError::EINVAL);
                    }
                    if src_mode == BPF_X && insn.imm != 0 {
                        verify_log_write(&mut log, "ebpf: non-zero imm in ALU_X\n");
                        return Err(SyscallError::EINVAL);
                    }

                    if op == BPF_MOV {
                        if src_mode == BPF_K {
                            let val = if is_64 {
                                i64::from(insn.imm)
                            } else {
                                u64::from(insn.imm as u32) as i64
                            };
                            state.cur_mut().regs[insn.dst_reg as usize] =
                                RegState::scalar_const(val);
                        } else {
                            let src_state = state.cur().regs[insn.src_reg as usize];
                            if !src_state.is_init() {
                                verify_log_write(&mut log, "ebpf: MOV from uninitialized reg\n");
                                return Err(SyscallError::EACCES);
                            }
                            if is_64 {
                                state.cur_mut().regs[insn.dst_reg as usize] = src_state;
                            } else if let RegState::Scalar {
                                const_val,
                                umin,
                                umax,
                            } = src_state
                            {
                                state.cur_mut().regs[insn.dst_reg as usize] = match const_val {
                                    Some(v) => RegState::scalar_const(u64::from(v as u32) as i64),
                                    None if umax <= u64::from(u32::MAX) => {
                                        RegState::scalar_range(umin, umax)
                                    }
                                    None => RegState::scalar_range(0, u64::from(u32::MAX)),
                                };
                            } else {
                                verify_log_write(&mut log, "ebpf: 32-bit MOV on pointer\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        state.cur_mut().pc += 1;
                        continue;
                    }

                    // Non-MOV ALU requires dst initialized.
                    let dst_state = state.cur().regs[insn.dst_reg as usize];
                    if !dst_state.is_init() {
                        verify_log_write(&mut log, "ebpf: ALU on uninitialized dst reg\n");
                        return Err(SyscallError::EACCES);
                    }

                    // Validate shift/div constants.
                    if src_mode == BPF_K {
                        if matches!(op, BPF_DIV | BPF_MOD) && insn.imm == 0 {
                            verify_log_write(&mut log, "ebpf: division by zero\n");
                            return Err(SyscallError::EACCES);
                        }
                        if matches!(op, BPF_LSH | BPF_RSH | BPF_ARSH) {
                            let max_shift = if is_64 { 64 } else { 32 };
                            if insn.imm < 0 || insn.imm >= max_shift {
                                verify_log_write(&mut log, "ebpf: shift out of range\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                    } else if !state.cur().regs[insn.src_reg as usize].is_scalar() {
                        verify_log_write(&mut log, "ebpf: ALU_X requires scalar src reg\n");
                        return Err(SyscallError::EACCES);
                    }

                    // Handle bounded pointer arithmetic (`ALU64 ADD/SUB` by constant).
                    if !dst_state.is_scalar() {
                        let const_delta = if src_mode == BPF_K {
                            Some(i64::from(insn.imm))
                        } else if let RegState::Scalar {
                            const_val: Some(v), ..
                        } = state.cur().regs[insn.src_reg as usize]
                        {
                            Some(v)
                        } else {
                            None
                        };
                        if !is_64 || !matches!(op, BPF_ADD | BPF_SUB) || const_delta.is_none() {
                            verify_log_write(&mut log, "ebpf: illegal pointer arithmetic\n");
                            return Err(SyscallError::EACCES);
                        }
                        let raw_delta = const_delta.unwrap();
                        let signed_delta = if op == BPF_ADD {
                            raw_delta
                        } else {
                            raw_delta.checked_neg().ok_or(SyscallError::EACCES)?
                        };
                        let delta_i32 =
                            i32::try_from(signed_delta).map_err(|_| SyscallError::EACCES)?;
                        match dst_state {
                            RegState::PtrToStack { frame, off } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < -(BPF_STACK_SIZE as i32) || new_off > 0 {
                                    verify_log_write(&mut log, "ebpf: stack ptr out of bounds\n");
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[insn.dst_reg as usize] =
                                    RegState::PtrToStack {
                                        frame,
                                        off: new_off,
                                    };
                            }
                            RegState::PtrToCtx { off } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < 0 || new_off as usize > BPF_STATIC_CTX_SIZE {
                                    verify_log_write(&mut log, "ebpf: ctx ptr out of bounds\n");
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[insn.dst_reg as usize] =
                                    RegState::PtrToCtx { off: new_off };
                            }
                            RegState::PtrToMapValue {
                                map_idx,
                                value_size,
                                off,
                                can_write,
                            } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < 0 || new_off as usize > value_size as usize {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map value ptr out of bounds\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[insn.dst_reg as usize] =
                                    RegState::PtrToMapValue {
                                        map_idx,
                                        value_size,
                                        off: new_off,
                                        can_write,
                                    };
                            }
                            RegState::PtrToRingbufMem {
                                ref_id,
                                map_idx,
                                size,
                                off,
                            } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < 0 || new_off as usize > size as usize {
                                    verify_log_write(&mut log, "ebpf: ringbuf ptr out of bounds\n");
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[insn.dst_reg as usize] =
                                    RegState::PtrToRingbufMem {
                                        ref_id,
                                        map_idx,
                                        size,
                                        off: new_off,
                                    };
                            }
                            _ => {
                                verify_log_write(&mut log, "ebpf: arithmetic on non-offset ptr\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        state.cur_mut().pc += 1;
                        continue;
                    }

                    // Scalar ALU constant propagation & unsigned interval tracking for bounded loops.
                    let RegState::Scalar {
                        const_val: dst_c,
                        umin: dst_umin,
                        umax: dst_umax,
                    } = dst_state
                    else {
                        unreachable!();
                    };
                    let rhs_c = if src_mode == BPF_K {
                        Some(if is_64 {
                            i64::from(insn.imm)
                        } else {
                            u64::from(insn.imm as u32) as i64
                        })
                    } else if let RegState::Scalar { const_val, .. } =
                        state.cur().regs[insn.src_reg as usize]
                    {
                        const_val
                    } else {
                        None
                    };

                    let next_scalar = if let (Some(a), Some(b)) = (dst_c, rhs_c) {
                        let res = if is_64 {
                            let au = a as u64;
                            let bu = b as u64;
                            match op {
                                BPF_ADD => au.wrapping_add(bu),
                                BPF_SUB => au.wrapping_sub(bu),
                                BPF_MUL => au.wrapping_mul(bu),
                                BPF_DIV => {
                                    if bu == 0 {
                                        0
                                    } else {
                                        au / bu
                                    }
                                }
                                BPF_MOD => {
                                    if bu == 0 {
                                        0
                                    } else {
                                        au % bu
                                    }
                                }
                                BPF_OR => au | bu,
                                BPF_AND => au & bu,
                                BPF_XOR => au ^ bu,
                                BPF_LSH => au.wrapping_shl((bu & 63) as u32),
                                BPF_RSH => au.wrapping_shr((bu & 63) as u32),
                                BPF_ARSH => (a.wrapping_shr((bu & 63) as u32)) as u64,
                                _ => au,
                            }
                        } else {
                            let au = a as u32;
                            let bu = b as u32;
                            u64::from(match op {
                                BPF_ADD => au.wrapping_add(bu),
                                BPF_SUB => au.wrapping_sub(bu),
                                BPF_MUL => au.wrapping_mul(bu),
                                BPF_DIV => {
                                    if bu == 0 {
                                        0
                                    } else {
                                        au / bu
                                    }
                                }
                                BPF_MOD => {
                                    if bu == 0 {
                                        0
                                    } else {
                                        au % bu
                                    }
                                }
                                BPF_OR => au | bu,
                                BPF_AND => au & bu,
                                BPF_XOR => au ^ bu,
                                BPF_LSH => au.wrapping_shl(bu & 31),
                                BPF_RSH => au.wrapping_shr(bu & 31),
                                BPF_ARSH => ((au as i32).wrapping_shr(bu & 31)) as u32,
                                _ => au,
                            })
                        };
                        RegState::scalar_const(res as i64)
                    } else if let Some(b) = rhs_c {
                        let full_max = if is_64 { u64::MAX } else { u64::from(u32::MAX) };
                        let eff_umax = dst_umax.min(full_max);
                        let eff_umin = if is_64 || dst_umax <= full_max {
                            dst_umin
                        } else {
                            0
                        };
                        match op {
                            BPF_ADD if b >= 0 => {
                                let bu = b as u64;
                                if let (Some(lo), Some(hi)) =
                                    (eff_umin.checked_add(bu), eff_umax.checked_add(bu))
                                {
                                    if hi <= full_max {
                                        RegState::scalar_range(lo, hi)
                                    } else {
                                        RegState::scalar_range(0, full_max)
                                    }
                                } else {
                                    RegState::scalar_range(0, full_max)
                                }
                            }
                            BPF_ADD if b < 0 => {
                                let sub = b.unsigned_abs();
                                if eff_umin >= sub {
                                    RegState::scalar_range(eff_umin - sub, eff_umax - sub)
                                } else {
                                    RegState::scalar_range(0, full_max)
                                }
                            }
                            BPF_SUB if b >= 0 => {
                                let bu = b as u64;
                                if eff_umin >= bu {
                                    RegState::scalar_range(eff_umin - bu, eff_umax - bu)
                                } else {
                                    RegState::scalar_range(0, full_max)
                                }
                            }
                            BPF_AND => {
                                let bu = if is_64 { b as u64 } else { u64::from(b as u32) };
                                RegState::scalar_range(0, eff_umax.min(bu))
                            }
                            BPF_RSH => {
                                let sh = (b as u32) & if is_64 { 63 } else { 31 };
                                RegState::scalar_range(eff_umin >> sh, eff_umax >> sh)
                            }
                            _ => RegState::scalar_range(0, full_max),
                        }
                    } else if is_64 {
                        RegState::scalar_unknown()
                    } else {
                        RegState::scalar_range(0, u64::from(u32::MAX))
                    };
                    state.cur_mut().regs[insn.dst_reg as usize] = next_scalar;
                    state.cur_mut().pc += 1;
                }

                BPF_JMP | BPF_JMP32 => {
                    let is_64 = class == BPF_JMP;
                    if op == BPF_EXIT {
                        if !is_64
                            || src_mode != BPF_K
                            || insn.dst_reg != 0
                            || insn.src_reg != 0
                            || insn.off != 0
                            || insn.imm != 0
                        {
                            verify_log_write(&mut log, "ebpf: malformed BPF_EXIT\n");
                            return Err(SyscallError::EINVAL);
                        }
                        let r0 = state.cur().regs[0];
                        if state.cur().is_callback {
                            if !r0.is_scalar() {
                                verify_log_write(
                                    &mut log,
                                    "ebpf: bpf_loop callback R0 must be scalar\n",
                                );
                                return Err(SyscallError::EACCES);
                            }
                            if state.acquired_refs != state.cur().callback_entry_refs {
                                verify_log_write(
                                    &mut log,
                                    "ebpf: bpf_loop callback leaked or mutated ringbuf ref\n",
                                );
                                return Err(SyscallError::EACCES);
                            }
                            break;
                        }
                        if state.frames.len() > 1 {
                            let dying_frame = state.cur_frame_idx();
                            if !r0.is_init()
                                || matches!(r0, RegState::PtrToStack { frame, .. } if frame == dying_frame)
                            {
                                verify_log_write(
                                    &mut log,
                                    "ebpf: subprogram EXIT with uninit R0 or dying stack ptr\n",
                                );
                                return Err(SyscallError::EACCES);
                            }
                            state.frames.pop();
                            state.cur_mut().regs[0] = r0;
                            for r in 1..=5 {
                                state.cur_mut().regs[r] = RegState::NotInit;
                            }
                            dfs_stack
                                .try_push(DfsEntry::Enter(state))
                                .map_err(|_| SyscallError::ENOMEM)?;
                            break;
                        }
                        if !r0.is_scalar() {
                            verify_log_write(&mut log, "ebpf: R0 not initialized scalar at EXIT\n");
                            return Err(SyscallError::EACCES);
                        }
                        if state.acquired_refs != 0 {
                            verify_log_write(
                                &mut log,
                                "ebpf: unreleased ringbuf reservation at EXIT\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                        break; // Main program path terminated cleanly.
                    }

                    if op == BPF_CALL {
                        if !is_64 || src_mode != BPF_K || insn.dst_reg != 0 || insn.off != 0 {
                            verify_log_write(&mut log, "ebpf: malformed BPF_CALL\n");
                            return Err(SyscallError::EINVAL);
                        }
                        if insn.src_reg == BPF_PSEUDO_CALL {
                            let target_isize = (cur_pc as isize)
                                .checked_add(1)
                                .and_then(|v| v.checked_add(insn.imm as isize))
                                .ok_or(SyscallError::EACCES)?;
                            if target_isize <= 0 || target_isize as usize >= n {
                                return Err(SyscallError::EACCES);
                            }
                            let target_pc = target_isize as usize;
                            let target_subprog_idx = subprog_starts
                                .as_slice()
                                .binary_search(&target_pc)
                                .map_err(|_| SyscallError::EACCES)?;
                            if state.frames.len() >= BPF_MAX_CALL_FRAMES {
                                verify_log_write(&mut log, "ebpf: max call depth exceeded\n");
                                return Err(SyscallError::EACCES);
                            }
                            if state
                                .frames
                                .iter()
                                .any(|f| f.subprog_idx == target_subprog_idx)
                            {
                                verify_log_write(
                                    &mut log,
                                    "ebpf: recursive BPF_PSEUDO_CALL rejected\n",
                                );
                                return Err(SyscallError::EACCES);
                            }
                            let mut callee_regs = [RegState::NotInit; 11];
                            for r in 1..=5 {
                                callee_regs[r] = state.cur().regs[r];
                            }
                            let callee_frame_idx = state.frames.len();
                            callee_regs[10] = RegState::PtrToStack {
                                frame: callee_frame_idx,
                                off: 0,
                            };
                            state.cur_mut().pc = cur_pc + 1;
                            state
                                .frames
                                .try_push(CallFrame {
                                    pc: target_pc,
                                    subprog_idx: target_subprog_idx,
                                    regs: callee_regs,
                                    stack_init: [0u64; 8],
                                    is_callback: false,
                                    callback_entry_refs: state.acquired_refs,
                                })
                                .map_err(|_| SyscallError::ENOMEM)?;
                            dfs_stack
                                .try_push(DfsEntry::Enter(state))
                                .map_err(|_| SyscallError::ENOMEM)?;
                            break;
                        }
                        if insn.src_reg != 0 {
                            verify_log_write(&mut log, "ebpf: unsupported BPF_CALL src_reg\n");
                            return Err(SyscallError::EINVAL);
                        }
                        match insn.imm {
                            BPF_FUNC_MAP_LOOKUP_ELEM => {
                                let RegState::ConstMapPtr {
                                    map_idx,
                                    map_type,
                                    key_size,
                                    value_size,
                                    can_read,
                                    can_write,
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_read
                                    || !matches!(
                                        map_type,
                                        BPF_MAP_TYPE_HASH
                                            | BPF_MAP_TYPE_ARRAY
                                            | BPF_MAP_TYPE_PERCPU_HASH
                                            | BPF_MAP_TYPE_PERCPU_ARRAY
                                            | BPF_MAP_TYPE_LRU_HASH
                                    )
                                {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { frame, off } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(frame, off, key_size as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup key stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::PtrToMapValueOrNull {
                                    map_idx,
                                    value_size,
                                    can_write,
                                };
                            }
                            BPF_FUNC_MAP_UPDATE_ELEM => {
                                let RegState::ConstMapPtr {
                                    map_type,
                                    key_size,
                                    value_size,
                                    can_write,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_write
                                    || !matches!(
                                        map_type,
                                        BPF_MAP_TYPE_HASH
                                            | BPF_MAP_TYPE_ARRAY
                                            | BPF_MAP_TYPE_PERCPU_HASH
                                            | BPF_MAP_TYPE_PERCPU_ARRAY
                                            | BPF_MAP_TYPE_LRU_HASH
                                    )
                                {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack {
                                    frame: kf,
                                    off: koff,
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::PtrToStack {
                                    frame: vf,
                                    off: voff,
                                } = state.cur().regs[3]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R3 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(kf, koff, key_size as usize)
                                    || !state.is_stack_range_init(vf, voff, value_size as usize)
                                {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update key/value stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[4].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R4 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_MAP_DELETE_ELEM => {
                                let RegState::ConstMapPtr {
                                    map_type,
                                    key_size,
                                    can_write,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_delete R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_write
                                    || !matches!(
                                        map_type,
                                        BPF_MAP_TYPE_HASH
                                            | BPF_MAP_TYPE_PERCPU_HASH
                                            | BPF_MAP_TYPE_LRU_HASH
                                    )
                                {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { frame, off } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_delete R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(frame, off, key_size as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_delete key stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_TAIL_CALL => {
                                if state.frames.iter().any(|f| f.is_callback) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_tail_call forbidden inside bpf_loop callback\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if state.acquired_refs != 0 {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_tail_call with unreleased ringbuf reservation\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToCtx { off: 0 } = state.cur().regs[1] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: tail_call R1 must be PtrToCtx(0)\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::ConstMapPtr {
                                    map_type: BPF_MAP_TYPE_PROG_ARRAY,
                                    can_read: true,
                                    ..
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: tail_call R2 must be readable PROG_ARRAY map\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.cur().regs[3].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: tail_call R3 index must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                has_tail_call = true;
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_REDIRECT => {
                                if !allow_xdp_redirect {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_redirect is only allowed for XDP programs\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[1].is_scalar()
                                    || !state.cur().regs[2].is_scalar()
                                {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_redirect R1/R2 must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_range(0, 4);
                            }
                            BPF_FUNC_REDIRECT_MAP => {
                                if !allow_xdp_redirect {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_redirect_map is only allowed for XDP programs\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::ConstMapPtr {
                                    map_type: BPF_MAP_TYPE_DEVMAP | BPF_MAP_TYPE_CPUMAP,
                                    can_read: true,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_redirect_map R1 must be readable DEVMAP/CPUMAP\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.cur().regs[2].is_scalar()
                                    || !state.cur().regs[3].is_scalar()
                                {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_redirect_map R2/R3 must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_range(0, 4);
                            }
                            BPF_FUNC_KTIME_GET_NS
                            | BPF_FUNC_KTIME_GET_BOOT_NS
                            | BPF_FUNC_KTIME_GET_COARSE_NS
                            | BPF_FUNC_GET_PRANDOM_U32
                            | BPF_FUNC_GET_SMP_PROCESSOR_ID
                            | BPF_FUNC_GET_CURRENT_PID_TGID
                            | BPF_FUNC_GET_CURRENT_UID_GID
                            | BPF_FUNC_GET_CURRENT_CGROUP_ID => {
                                let max_v = match insn.imm {
                                    BPF_FUNC_GET_PRANDOM_U32 | BPF_FUNC_GET_SMP_PROCESSOR_ID => {
                                        u64::from(u32::MAX)
                                    }
                                    _ => u64::MAX,
                                };
                                state.cur_mut().regs[0] = RegState::scalar_range(0, max_v);
                            }
                            BPF_FUNC_GET_CURRENT_COMM => {
                                let RegState::PtrToStack { frame, off } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: get_current_comm R1 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                    ..
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: get_current_comm R2 must be constant scalar size\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if sz_raw <= 0 || sz_raw > BPF_STACK_SIZE as i64 {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: get_current_comm R2 size out of range\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let sz = sz_raw as usize;
                                check_stack_bounds(off, sz)?;
                                // Runtime helper unconditionally zeroes [off..off+sz) before writing comm.
                                if !state.mark_stack_init(frame, off, sz) {
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_PROBE_READ
                            | BPF_FUNC_PROBE_READ_USER
                            | BPF_FUNC_PROBE_READ_KERNEL
                            | BPF_FUNC_PROBE_READ_USER_STR
                            | BPF_FUNC_PROBE_READ_KERNEL_STR => {
                                if !allow_probe_read {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: probe_read requires CAP_PERFMON/CAP_SYS_ADMIN and tracing prog_type\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                    ..
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: probe_read R2 must be constant scalar size\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if sz_raw <= 0 || sz_raw > BPF_STACK_SIZE as i64 {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: probe_read R2 size out of range\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let sz = sz_raw as usize;
                                if !state.cur().regs[3].is_init() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: probe_read R3 unsafe_ptr uninitialized\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                match state.cur().regs[1] {
                                    RegState::PtrToStack { frame, off } => {
                                        check_stack_bounds(off, sz)?;
                                        if !state.mark_stack_init(frame, off, sz) {
                                            return Err(SyscallError::EACCES);
                                        }
                                    }
                                    RegState::PtrToMapValue {
                                        value_size,
                                        off,
                                        can_write,
                                        ..
                                    } => {
                                        if !can_write {
                                            return Err(SyscallError::EACCES);
                                        }
                                        check_range_bounds(off, sz, value_size as usize)?;
                                    }
                                    RegState::PtrToRingbufMem {
                                        size: rb_sz, off, ..
                                    } => {
                                        check_range_bounds(off, sz, rb_sz as usize)?;
                                    }
                                    _ => {
                                        verify_log_write(
                                            &mut log,
                                            "ebpf: probe_read R1 must be writable stack/map/ringbuf ptr\n",
                                        );
                                        return Err(SyscallError::EACCES);
                                    }
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_RINGBUF_OUTPUT => {
                                let RegState::ConstMapPtr {
                                    map_type,
                                    can_write,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_write || map_type != BPF_MAP_TYPE_RINGBUF {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R1 must be writable RINGBUF map\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { frame, off } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                    ..
                                } = state.cur().regs[3]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R3 must be constant scalar size\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if sz_raw <= 0 || sz_raw > BPF_STACK_SIZE as i64 {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R3 size out of range\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.is_stack_range_init(frame, off, sz_raw as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output data stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[4].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R4 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_RINGBUF_RESERVE => {
                                let RegState::ConstMapPtr {
                                    map_idx,
                                    map_type,
                                    can_write,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_reserve R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_write || map_type != BPF_MAP_TYPE_RINGBUF {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_reserve R1 must be writable RINGBUF map\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                    ..
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_reserve R2 must be constant scalar size\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if sz_raw <= 0 || sz_raw > i64::from(BPF_MAX_RINGBUF_RESERVE) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_reserve R2 size out of range\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[3].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_reserve R3 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                let ref_id = state.alloc_ringbuf_ref()?;
                                state.cur_mut().regs[0] = RegState::PtrToRingbufMemOrNull {
                                    ref_id,
                                    map_idx,
                                    size: sz_raw as u32,
                                };
                            }
                            BPF_FUNC_RINGBUF_SUBMIT | BPF_FUNC_RINGBUF_DISCARD => {
                                let RegState::PtrToRingbufMem { ref_id, off: 0, .. } =
                                    state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_submit/discard R1 must be PtrToRingbufMem(0)\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.cur().regs[2].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_submit/discard R2 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.release_ringbuf_ref(ref_id, RegState::NotInit);
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_RINGBUF_QUERY => {
                                let RegState::ConstMapPtr {
                                    map_type: BPF_MAP_TYPE_RINGBUF,
                                    can_read,
                                    ..
                                } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_query R1 must be RINGBUF ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_read {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_query denied on write-only map\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[2].is_scalar() {
                                    return Err(SyscallError::EACCES);
                                }
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            BPF_FUNC_LOOP => {
                                let RegState::Scalar { umax: nr_max, .. } = state.cur().regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_loop R1 nr_loops must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::PtrToFunc {
                                    subprog_idx: cb_subprog_idx,
                                    entry_pc: cb_entry_pc,
                                } = state.cur().regs[2]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_loop R2 callback_fn must be PtrToFunc\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let cb_ctx_reg = state.cur().regs[3];
                                if !cb_ctx_reg.is_init()
                                    || matches!(
                                        cb_ctx_reg,
                                        RegState::PtrToMapValueOrNull { .. }
                                            | RegState::PtrToRingbufMem { .. }
                                            | RegState::PtrToRingbufMemOrNull { .. }
                                    )
                                {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_loop R3 callback_ctx invalid\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.cur().regs[4].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_loop R4 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if state.frames.len() >= BPF_MAX_CALL_FRAMES {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: bpf_loop max call depth exceeded\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if state.frames.iter().any(|f| f.subprog_idx == cb_subprog_idx) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: recursive bpf_loop callback rejected\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                // Push callback verification state onto DFS stack.
                                let mut cb_state = state.try_clone()?;
                                let cb_frame_idx = cb_state.frames.len();
                                let mut cb_regs = [RegState::NotInit; 11];
                                cb_regs[1] = RegState::scalar_range(
                                    0,
                                    nr_max.min(BPF_MAX_LOOPS).saturating_sub(1),
                                );
                                cb_regs[2] = cb_ctx_reg;
                                cb_regs[10] = RegState::PtrToStack {
                                    frame: cb_frame_idx,
                                    off: 0,
                                };
                                cb_state
                                    .frames
                                    .try_push(CallFrame {
                                        pc: cb_entry_pc,
                                        subprog_idx: cb_subprog_idx,
                                        regs: cb_regs,
                                        stack_init: [0u64; 8],
                                        is_callback: true,
                                        callback_entry_refs: cb_state.acquired_refs,
                                    })
                                    .map_err(|_| SyscallError::ENOMEM)?;
                                dfs_stack
                                    .try_push(DfsEntry::Enter(cb_state))
                                    .map_err(|_| SyscallError::ENOMEM)?;
                                state.cur_mut().regs[0] = RegState::scalar_unknown();
                            }
                            _ => {
                                verify_log_write(&mut log, "ebpf: unknown or disallowed helper\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        // Caller-saved registers R1..=R5 are clobbered by helper calls.
                        for r in 1..=5 {
                            state.cur_mut().regs[r] = RegState::NotInit;
                        }
                        state.cur_mut().pc += 1;
                        continue;
                    }

                    if op == BPF_JA {
                        if !is_64
                            || src_mode != BPF_K
                            || insn.dst_reg != 0
                            || insn.src_reg != 0
                            || insn.imm != 0
                        {
                            verify_log_write(&mut log, "ebpf: malformed BPF_JA\n");
                            return Err(SyscallError::EINVAL);
                        }
                        let target_isize = (cur_pc as isize)
                            .checked_add(1)
                            .and_then(|v| v.checked_add(insn.off as isize))
                            .ok_or(SyscallError::EACCES)?;
                        if target_isize < sub_start as isize
                            || target_isize as usize >= sub_end
                            || is_imm64_second.as_slice()[target_isize as usize] != 0
                        {
                            verify_log_write(&mut log, "ebpf: jump target out of bounds\n");
                            return Err(SyscallError::EACCES);
                        }
                        state.cur_mut().pc = target_isize as usize;
                        dfs_stack
                            .try_push(DfsEntry::Enter(state))
                            .map_err(|_| SyscallError::ENOMEM)?;
                        break;
                    }

                    if !matches!(
                        op,
                        BPF_JEQ
                            | BPF_JGT
                            | BPF_JGE
                            | BPF_JSET
                            | BPF_JNE
                            | BPF_JSGT
                            | BPF_JSGE
                            | BPF_JLT
                            | BPF_JLE
                            | BPF_JSLT
                            | BPF_JSLE
                    ) {
                        verify_log_write(&mut log, "ebpf: unsupported JMP opcode\n");
                        return Err(SyscallError::EINVAL);
                    }

                    let target_isize = (cur_pc as isize)
                        .checked_add(1)
                        .and_then(|v| v.checked_add(insn.off as isize))
                        .ok_or(SyscallError::EACCES)?;
                    let fallthrough = cur_pc + 1;
                    if target_isize < sub_start as isize
                        || target_isize as usize >= sub_end
                        || fallthrough >= sub_end
                        || is_imm64_second.as_slice()[target_isize as usize] != 0
                        || is_imm64_second.as_slice()[fallthrough] != 0
                    {
                        verify_log_write(&mut log, "ebpf: conditional jump target out of bounds\n");
                        return Err(SyscallError::EACCES);
                    }
                    let target = target_isize as usize;
                    if src_mode == BPF_K && insn.src_reg != 0 {
                        return Err(SyscallError::EINVAL);
                    }
                    if src_mode == BPF_X && insn.imm != 0 {
                        return Err(SyscallError::EINVAL);
                    }

                    let dst_state = state.cur().regs[insn.dst_reg as usize];
                    let is_nullable_map = is_64
                        && src_mode == BPF_K
                        && insn.imm == 0
                        && matches!(op, BPF_JEQ | BPF_JNE)
                        && matches!(dst_state, RegState::PtrToMapValueOrNull { .. });
                    let is_nullable_rb = is_64
                        && src_mode == BPF_K
                        && insn.imm == 0
                        && matches!(op, BPF_JEQ | BPF_JNE)
                        && matches!(dst_state, RegState::PtrToRingbufMemOrNull { .. });
                    if !is_nullable_map && !is_nullable_rb {
                        if !dst_state.is_scalar() {
                            verify_log_write(
                                &mut log,
                                "ebpf: jump requires scalar dst (pointer comparison rejected)\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                        if src_mode == BPF_X && !state.cur().regs[insn.src_reg as usize].is_scalar()
                        {
                            verify_log_write(
                                &mut log,
                                "ebpf: jump requires scalar src (pointer comparison rejected)\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                    }

                    // Determine statically feasible branches + refined register bounds.
                    let (mut taken_opt, mut fall_opt) = if is_nullable_map {
                        let mut taken = state.try_clone()?;
                        taken.cur_mut().pc = target;
                        state.cur_mut().pc = fallthrough;
                        if let RegState::PtrToMapValueOrNull {
                            map_idx,
                            value_size,
                            can_write,
                        } = dst_state
                        {
                            let non_null = RegState::PtrToMapValue {
                                map_idx,
                                value_size,
                                off: 0,
                                can_write,
                            };
                            let null_scalar = RegState::scalar_const(0);
                            if op == BPF_JEQ {
                                taken.cur_mut().regs[insn.dst_reg as usize] = null_scalar;
                                state.cur_mut().regs[insn.dst_reg as usize] = non_null;
                            } else {
                                taken.cur_mut().regs[insn.dst_reg as usize] = non_null;
                                state.cur_mut().regs[insn.dst_reg as usize] = null_scalar;
                            }
                        }
                        (Some(taken), Some(state))
                    } else if is_nullable_rb {
                        let mut taken = state.try_clone()?;
                        taken.cur_mut().pc = target;
                        state.cur_mut().pc = fallthrough;
                        if let RegState::PtrToRingbufMemOrNull {
                            ref_id,
                            map_idx,
                            size,
                        } = dst_state
                        {
                            let null_scalar = RegState::scalar_const(0);
                            if op == BPF_JEQ {
                                taken.release_ringbuf_ref(ref_id, null_scalar);
                                state.narrow_ringbuf_non_null(ref_id, map_idx, size);
                            } else {
                                taken.narrow_ringbuf_non_null(ref_id, map_idx, size);
                                state.release_ringbuf_ref(ref_id, null_scalar);
                            }
                        }
                        (Some(taken), Some(state))
                    } else {
                        let rhs_const = if src_mode == BPF_K {
                            Some(i64::from(insn.imm))
                        } else if let RegState::Scalar {
                            const_val: Some(v), ..
                        } = state.cur().regs[insn.src_reg as usize]
                        {
                            Some(v)
                        } else {
                            None
                        };
                        if let Some(rc) = rhs_const {
                            let (t_reg, f_reg) = refine_scalar_branch(op, is_64, dst_state, rc);
                            let t_st = if let Some(r) = t_reg {
                                let mut s = state.try_clone()?;
                                s.cur_mut().regs[insn.dst_reg as usize] = r;
                                s.cur_mut().pc = target;
                                Some(s)
                            } else {
                                None
                            };
                            let f_st = if let Some(r) = f_reg {
                                let mut s = state.try_clone()?;
                                s.cur_mut().regs[insn.dst_reg as usize] = r;
                                s.cur_mut().pc = fallthrough;
                                Some(s)
                            } else {
                                None
                            };
                            (t_st, f_st)
                        } else {
                            let mut taken = state.try_clone()?;
                            taken.cur_mut().pc = target;
                            state.cur_mut().pc = fallthrough;
                            (Some(taken), Some(state))
                        }
                    };

                    if let Some(f_st) = fall_opt.take() {
                        dfs_stack
                            .try_push(DfsEntry::Enter(f_st))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                    if let Some(t_st) = taken_opt.take() {
                        dfs_stack
                            .try_push(DfsEntry::Enter(t_st))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                    break;
                }

                _ => {
                    verify_log_write(&mut log, "ebpf: unknown instruction class\n");
                    return Err(SyscallError::EINVAL);
                }
            }
        }
    }

    if reachable.as_slice().iter().any(|&r| r == 0) {
        verify_log_write(&mut log, "ebpf: unreachable instruction rejected\n");
        return Err(SyscallError::EACCES);
    }

    verify_log_write(&mut log, "ebpf: verification succeeded\n");
    Ok(VerifiedEbpfProgram {
        insns,
        subprog_starts,
        has_tail_call,
    })
}

// ============================================================================
// Runtime Helper Interface & Scratchpad for Map Lookups
// ============================================================================

/// Result of executing one non-recursive eBPF hop (either finished with `u64`
/// return value or transferring control via `bpf_tail_call` to the next program
/// on an unwound `O(1)` kernel stack).
pub enum BpfHopOutcome {
    Done(u64),
    TailCall {
        target: Arc<dyn BpfTailCallTarget>,
        ctx: [u8; BPF_STATIC_CTX_SIZE],
        remaining_loop_iters: u64,
    },
}

/// Tail-call target executable stored inside a `BPF_MAP_TYPE_PROG_ARRAY` slot.
pub trait BpfTailCallTarget: Send + Sync {
    fn prog_type(&self) -> u32;
    /// Execute a single non-recursive hop of this program. Any nested
    /// `bpf_tail_call` returns `BpfHopOutcome::TailCall` so the top-level
    /// trampoline loop runs every hop with `O(1)` kernel stack usage.
    fn execute_single_hop(
        &self,
        ctx: &[u8; BPF_STATIC_CTX_SIZE],
        parent_env: &BpfExecEnv<'_>,
        tail_call_cnt: u32,
        remaining_loop_iters: u64,
    ) -> BpfHopOutcome;
}

/// Abstract map operations table consumed by both the interpreter and the x86_64 JIT.
pub trait BpfMapRuntime: Send + Sync {
    /// Stable kernel-wide map object ID (`0` for anonymous test mocks).
    fn map_id(&self) -> u32 {
        0
    }
    /// Whether this map handle permits writes (`false` for `BPF_F_RDONLY` FDs).
    fn can_write(&self) -> bool {
        true
    }
    fn map_type(&self) -> u32;
    fn key_size(&self) -> u32;
    fn value_size(&self) -> u32;
    fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool;
    fn update_copy(&self, key: &[u8], val: &[u8], flags: u64) -> i64;
    fn delete_key(&self, key: &[u8]) -> i64;
    /// Per-CPU lookup (defaults to `lookup_copy` for non-per-CPU maps).
    fn lookup_copy_cpu(&self, key: &[u8], _cpu_id: u32, out: &mut [u8]) -> bool {
        self.lookup_copy(key, out)
    }
    /// Per-CPU update (defaults to `update_copy` for non-per-CPU maps).
    fn update_copy_cpu(&self, key: &[u8], _cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        self.update_copy(key, val, flags)
    }
    /// Resolve a target program from a `BPF_MAP_TYPE_PROG_ARRAY` slot (`bpf_tail_call`).
    fn lookup_tail_call(&self, _index: u32) -> Option<Arc<dyn BpfTailCallTarget>> {
        None
    }
    /// Append a record to a `BPF_MAP_TYPE_RINGBUF` map (`bpf_ringbuf_output`).
    fn ringbuf_output(&self, _data: &[u8], _flags: u64) -> i64 {
        -22 // -EINVAL
    }
    /// Reserve `size` payload bytes in a `BPF_MAP_TYPE_RINGBUF` map (`bpf_ringbuf_reserve`).
    /// Returns `Some(rec_pos)` on success or `None` when full/invalid.
    fn ringbuf_reserve(&self, _size: u32, _flags: u64) -> Option<u64> {
        None
    }
    /// Commit payload bytes to a previously reserved ringbuf record (`bpf_ringbuf_submit`).
    fn ringbuf_commit(&self, _rec_pos: u64, _data: &[u8], _flags: u64) {}
    /// Mark a previously reserved ringbuf record as discarded (`bpf_ringbuf_discard`).
    fn ringbuf_discard(&self, _rec_pos: u64, _size: u32, _flags: u64) {}
    /// Query ringbuf metrics (`BPF_RB_AVAIL_DATA = 0`, `BPF_RB_RING_SIZE = 1`,
    /// `BPF_RB_CONS_POS = 2`, `BPF_RB_PROD_POS = 3`).
    fn ringbuf_query(&self, _flags: u64) -> u64 {
        0
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe per-CPU map lookup (`try_lock`-only).
    fn lookup_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, out: &mut [u8]) -> bool {
        self.lookup_copy_cpu(key, cpu_id, out)
    }
    /// Non-blocking IRQ-safe `DEVMAP` target lookup returning `(ifindex, link_gen)`.
    fn lookup_devmap_target_irq(&self, key: &[u8]) -> Option<(u32, u64)> {
        let mut out = [0u8; 4];
        if self.lookup_copy_cpu_irq(key, 0, &mut out) {
            Some((u32::from_ne_bytes(out), 0))
        } else {
            None
        }
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe per-CPU map update (`try_lock`-only).
    fn update_copy_cpu_irq(&self, key: &[u8], cpu_id: u32, val: &[u8], flags: u64) -> i64 {
        self.update_copy_cpu(key, cpu_id, val, flags)
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe key deletion (`try_lock`-only).
    fn delete_key_irq(&self, key: &[u8]) -> i64 {
        self.delete_key(key)
    }
    /// Writes a program's copy `val` of a value back to its entry. `orig` is what
    /// the lookup returned: only 8-byte words that differ from it are written, so
    /// the others keep what was stored since. A deleted entry stays deleted.
    ///
    /// The entry is found by its key, so one that was deleted and created again
    /// gets the changed words. A program that stores the value it looked up
    /// changes nothing.
    ///
    /// The default writes the whole value.
    fn write_back(&self, key: &[u8], cpu_id: u32, _orig: &[u8], val: &[u8]) -> i64 {
        self.update_copy_cpu(key, cpu_id, val, BPF_EXIST)
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe `write_back` (`try_lock`-only).
    fn write_back_irq(&self, key: &[u8], cpu_id: u32, _orig: &[u8], val: &[u8]) -> i64 {
        self.update_copy_cpu_irq(key, cpu_id, val, BPF_EXIST)
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe ringbuf output (`try_lock`-only).
    fn ringbuf_output_irq(&self, data: &[u8], flags: u64) -> i64 {
        self.ringbuf_output(data, flags)
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe ringbuf reserve (`try_lock`-only).
    fn ringbuf_reserve_irq(&self, size: u32, flags: u64) -> Option<u64> {
        self.ringbuf_reserve(size, flags)
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe ringbuf commit (no blocking wakeups).
    fn ringbuf_commit_irq(&self, rec_pos: u64, data: &[u8], flags: u64) {
        self.ringbuf_commit(rec_pos, data, flags);
    }
    /// Non-blocking, zero-allocation IRQ/trap-safe ringbuf discard (no blocking wakeups).
    fn ringbuf_discard_irq(&self, rec_pos: u64, size: u32, flags: u64) {
        self.ringbuf_discard(rec_pos, size, flags);
    }
}

/// Fixed-capacity zero-allocation scratchpad used by tracing/IRQ eBPF programs
/// (`execute_trace_ctx`) so `#BP`/IRQ/tracepoint execution never touches the
/// kernel heap allocator, slab/buddy locks, or `AdmittedVec` deallocation.
pub const BPF_IRQ_LOOKUP_SLOTS: usize = 4;
pub const BPF_IRQ_MAX_KEY_SIZE: usize = 64;
pub const BPF_IRQ_MAX_VAL_SIZE: usize = 256;
pub const BPF_IRQ_RINGBUF_SLOTS: usize = 2;
pub const BPF_IRQ_RINGBUF_MAX_SIZE: usize = 512;
pub const BPF_IRQ_RUNTIME_INSNS: usize = 65_536;
pub const BPF_IRQ_MAX_LOOPS: u64 = 4_096;

pub struct BpfIrqLookupSlot {
    map_idx: usize,
    map_id: u32,
    cpu_id: u32,
    key_len: u16,
    val_len: u16,
    key: [u8; BPF_IRQ_MAX_KEY_SIZE],
    val: [u8; BPF_IRQ_MAX_VAL_SIZE],
    /// `val` as the lookup returned it.
    orig: [u8; BPF_IRQ_MAX_VAL_SIZE],
    active: bool,
    /// No longer written back, but the program may still hold a pointer to
    /// `val`. Until the run ends, only the same entry may use the slot again.
    retired: bool,
}

impl BpfIrqLookupSlot {
    pub const fn empty() -> Self {
        Self {
            map_idx: 0,
            map_id: 0,
            cpu_id: 0,
            key_len: 0,
            val_len: 0,
            key: [0u8; BPF_IRQ_MAX_KEY_SIZE],
            val: [0u8; BPF_IRQ_MAX_VAL_SIZE],
            orig: [0u8; BPF_IRQ_MAX_VAL_SIZE],
            active: false,
            retired: false,
        }
    }

    #[inline]
    fn matches_map(&self, map_idx: usize, map_id: u32) -> bool {
        (map_id != 0 && self.map_id == map_id) || self.map_idx == map_idx
    }
}

pub struct BpfIrqRingbufSlot {
    map_idx: usize,
    rec_pos: u64,
    len: u16,
    buf: [u8; BPF_IRQ_RINGBUF_MAX_SIZE],
    active: bool,
}

impl BpfIrqRingbufSlot {
    pub const fn empty() -> Self {
        Self {
            map_idx: 0,
            rec_pos: 0,
            len: 0,
            buf: [0u8; BPF_IRQ_RINGBUF_MAX_SIZE],
            active: false,
        }
    }
}

/// Per-CPU static scratch buffer exclusively borrowed while `BpfProgActiveGuard`
/// is held on that CPU.
pub struct BpfIrqScratch {
    lookup_slots: [BpfIrqLookupSlot; BPF_IRQ_LOOKUP_SLOTS],
    ringbuf_slots: [BpfIrqRingbufSlot; BPF_IRQ_RINGBUF_SLOTS],
    interp_stacks: [[u8; BPF_STACK_SIZE]; BPF_MAX_CALL_FRAMES],
}

impl BpfIrqScratch {
    pub const fn empty() -> Self {
        Self {
            lookup_slots: [const { BpfIrqLookupSlot::empty() }; BPF_IRQ_LOOKUP_SLOTS],
            ringbuf_slots: [const { BpfIrqRingbufSlot::empty() }; BPF_IRQ_RINGBUF_SLOTS],
            interp_stacks: [[0u8; BPF_STACK_SIZE]; BPF_MAX_CALL_FRAMES],
        }
    }

    #[inline]
    pub fn reset_slots(&mut self) {
        for s in self.lookup_slots.iter_mut() {
            s.active = false;
            s.retired = false;
        }
        for r in self.ringbuf_slots.iter_mut() {
            r.active = false;
        }
    }
}

/// Whether an update or delete that returned `rc` settled the entry, so that an
/// earlier lookup of it must not be written back. After any other error the
/// entry is as before, and so are the program's writes to it.
#[inline]
fn ends_lookup_writeback(rc: i64) -> bool {
    rc == 0 || rc == SyscallError::ENOENT as i64
}

struct LookupSlot {
    map_idx: usize,
    map_id: u32,
    cpu_id: u32,
    key: mm::AdmittedVec<u8>,
    val: mm::AdmittedVec<u8>,
    /// `val` as the lookup returned it.
    orig: mm::AdmittedVec<u8>,
    active: bool,
}

impl LookupSlot {
    #[inline]
    fn matches_map(&self, map_idx: usize, map_id: u32) -> bool {
        (map_id != 0 && self.map_id == map_id) || self.map_idx == map_idx
    }
}

struct RingbufReserveSlot {
    map_idx: usize,
    rec_pos: u64,
    buf: mm::AdmittedVec<u8>,
    active: bool,
}

/// Optional fault-safe memory probe callbacks for `bpf_probe_read_{kernel,user}`.
pub type ProbeReadFn = fn(&mut [u8], u64) -> Result<(), i64>;

/// Execution environment shared by one invocation of a verified eBPF program
/// (either via native x86_64 JIT or reference interpreter).
///
/// `#[repr(C)]` pins `tail_active` at offset 0 and `tail_ret` at offset 8 so the
/// x86_64 JIT can unwind tail calls directly without fragile layout assumptions.
/// Function signature for injectable live eBPF clock readers (used by tests).
pub type KtimeClockFn = fn() -> u64;

#[repr(C)]
pub struct BpfExecEnv<'a> {
    pub tail_active: u64,
    pub tail_ret: u64,
    /// Shared by all native frames of this hop, including nested loop callbacks.
    /// A negative value means a frame tried to execute past the last instruction.
    jit_remaining_insns: i64,
    maps: &'a [Arc<dyn BpfMapRuntime>],
    lookup_slots: mm::AdmittedVec<LookupSlot>,
    ringbuf_slots: mm::AdmittedVec<RingbufReserveSlot>,
    ktime_ns: u64,
    pid_tgid: u64,
    uid_gid: u64,
    cpu_id: u32,
    tail_call_cnt: u32,
    caller_prog_type: u32,
    cgroup_id: u64,
    comm: [u8; 16],
    probe_read_kernel_fn: Option<ProbeReadFn>,
    probe_read_user_fn: Option<ProbeReadFn>,
    ktime_boot_fn: Option<KtimeClockFn>,
    ktime_coarse_fn: Option<KtimeClockFn>,
    pub remaining_loop_iters: u64,
    pending_tail_target: Option<Arc<dyn BpfTailCallTarget>>,
    pending_tail_ctx: [u8; BPF_STATIC_CTX_SIZE],
    /// Non-null only in `execute_trace_ctx` (`#BP` / hard-IRQ / tracepoint):
    /// forces zero-allocation, `try_lock`-only map/ringbuf helpers and disables
    /// `bpf_tail_call` `Arc` cloning/dropping.
    irq_scratch: *mut BpfIrqScratch,
    /// Packed `(kind: u32 << 32) | (target: u32)` populated by `bpf_redirect`
    /// and `bpf_redirect_map` (`0` = none, `1` = dev ifindex, `2` = cpu index).
    xdp_redirect: core::sync::atomic::AtomicU64,
    /// Optional monotonic virtual-link generation pinned by `BPF_MAP_TYPE_DEVMAP`
    /// (`u64::MAX` means unpinned direct `bpf_redirect`).
    xdp_redirect_link_gen: core::sync::atomic::AtomicU64,
}

const _: () = assert!(core::mem::offset_of!(BpfExecEnv<'_>, tail_active) == 0);
const _: () = assert!(core::mem::offset_of!(BpfExecEnv<'_>, tail_ret) == 8);

impl<'a> BpfExecEnv<'a> {
    pub fn new(
        maps: &'a [Arc<dyn BpfMapRuntime>],
        ktime_ns: u64,
        pid_tgid: u64,
        uid_gid: u64,
    ) -> Self {
        Self {
            tail_active: 0,
            tail_ret: 0,
            jit_remaining_insns: BPF_MAX_RUNTIME_INSNS as i64,
            maps,
            lookup_slots: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            ringbuf_slots: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            ktime_ns,
            pid_tgid,
            uid_gid,
            cpu_id: 0,
            tail_call_cnt: 0,
            caller_prog_type: 0,
            cgroup_id: 0,
            comm: [0u8; 16],
            probe_read_kernel_fn: None,
            probe_read_user_fn: None,
            ktime_boot_fn: None,
            ktime_coarse_fn: None,
            remaining_loop_iters: BPF_MAX_LOOPS,
            pending_tail_target: None,
            pending_tail_ctx: [0u8; BPF_STATIC_CTX_SIZE],
            irq_scratch: core::ptr::null_mut(),
            xdp_redirect: core::sync::atomic::AtomicU64::new(0),
            xdp_redirect_link_gen: core::sync::atomic::AtomicU64::new(u64::MAX),
        }
    }

    /// Record an `XDP_REDIRECT` target (`BPF_XDP_REDIRECT_{NONE,DEV,CPU}`).
    #[inline]
    pub fn set_xdp_redirect(&self, kind: u32, target: u32) {
        self.xdp_redirect_link_gen
            .store(u64::MAX, core::sync::atomic::Ordering::Release);
        let packed = (u64::from(kind) << 32) | u64::from(target);
        self.xdp_redirect
            .store(packed, core::sync::atomic::Ordering::Release);
    }

    /// Record a `DEVMAP` `XDP_REDIRECT` target pinned to monotonic `link_gen`.
    #[inline]
    pub fn set_xdp_redirect_dev_gen(&self, target: u32, link_gen: u64) {
        self.xdp_redirect_link_gen
            .store(link_gen, core::sync::atomic::Ordering::Release);
        let packed = (u64::from(BPF_XDP_REDIRECT_DEV) << 32) | u64::from(target);
        self.xdp_redirect
            .store(packed, core::sync::atomic::Ordering::Release);
    }

    /// Read the recorded `XDP_REDIRECT` target as `(kind, target)`.
    #[inline]
    pub fn xdp_redirect(&self) -> (u32, u32) {
        let packed = self
            .xdp_redirect
            .load(core::sync::atomic::Ordering::Acquire);
        ((packed >> 32) as u32, packed as u32)
    }

    /// Read the optional `DEVMAP` link generation pinned for the current redirect.
    #[inline]
    pub fn xdp_redirect_link_gen(&self) -> Option<u64> {
        let gen = self
            .xdp_redirect_link_gen
            .load(core::sync::atomic::Ordering::Acquire);
        if gen == u64::MAX {
            None
        } else {
            Some(gen)
        }
    }

    /// Attach a per-CPU static [`BpfIrqScratch`] buffer to switch this execution
    /// environment into strict zero-allocation, `try_lock`-only IRQ/trap mode.
    ///
    /// # Safety
    /// `scratch` must remain uniquely borrowed and valid for the entire lifetime
    /// of this `BpfExecEnv` (guaranteed by `probes::BpfProgActiveGuard`).
    pub unsafe fn with_irq_scratch(mut self, scratch: *mut BpfIrqScratch) -> Self {
        if !scratch.is_null() {
            (*scratch).reset_slots();
            self.irq_scratch = scratch;
            self.remaining_loop_iters = BPF_IRQ_MAX_LOOPS;
            self.jit_remaining_insns = BPF_IRQ_RUNTIME_INSNS as i64;
        }
        self
    }

    #[inline]
    fn is_irq_safe(&self) -> bool {
        !self.irq_scratch.is_null()
    }

    fn runtime_insn_limit(&self) -> usize {
        if self.is_irq_safe() {
            BPF_IRQ_RUNTIME_INSNS
        } else {
            BPF_MAX_RUNTIME_INSNS
        }
    }

    /// Populate per-invocation CPU, cgroup v2 ID, and task comm metadata.
    pub fn with_context(mut self, cpu_id: u32, cgroup_id: u64, comm: [u8; 16]) -> Self {
        self.cpu_id = cpu_id;
        self.cgroup_id = cgroup_id;
        self.comm = comm;
        self
    }

    /// Configure caller program type and current tail-call depth.
    pub fn with_tail_call_meta(mut self, caller_prog_type: u32, tail_call_cnt: u32) -> Self {
        self.caller_prog_type = caller_prog_type;
        self.tail_call_cnt = tail_call_cnt;
        self
    }

    /// Install custom fault-safe probe readers (used in hosted tests and syscall runtime).
    pub fn with_probe_readers(
        mut self,
        kernel_reader: Option<ProbeReadFn>,
        user_reader: Option<ProbeReadFn>,
    ) -> Self {
        self.probe_read_kernel_fn = kernel_reader;
        self.probe_read_user_fn = user_reader;
        self
    }

    /// Install custom live clock readers for `bpf_ktime_get_boot_ns` and
    /// `bpf_ktime_get_coarse_ns` (used for deterministic hosted tests).
    pub fn with_ktime_clocks(
        mut self,
        boot_fn: Option<KtimeClockFn>,
        coarse_fn: Option<KtimeClockFn>,
    ) -> Self {
        self.ktime_boot_fn = boot_fn;
        self.ktime_coarse_fn = coarse_fn;
        self
    }

    #[inline]
    pub fn helper_ktime_get_boot_ns(&self) -> u64 {
        if let Some(f) = self.ktime_boot_fn {
            f()
        } else {
            crate::time::boottime_ns()
        }
    }

    #[inline]
    pub fn helper_ktime_get_coarse_ns(&self) -> u64 {
        if let Some(f) = self.ktime_coarse_fn {
            f()
        } else {
            crate::time::monotonic_coarse_ns()
        }
    }

    /// Clone execution context metadata for a tail-called target program with its own maps.
    pub fn child_for_tail_call<'b>(
        &self,
        child_maps: &'b [Arc<dyn BpfMapRuntime>],
        child_prog_type: u32,
        next_tail_cnt: u32,
        remaining_loop_iters: u64,
    ) -> BpfExecEnv<'b> {
        let mut child = BpfExecEnv::new(child_maps, self.ktime_ns, self.pid_tgid, self.uid_gid)
            .with_context(self.cpu_id, self.cgroup_id, self.comm)
            .with_tail_call_meta(child_prog_type, next_tail_cnt)
            .with_probe_readers(self.probe_read_kernel_fn, self.probe_read_user_fn)
            .with_ktime_clocks(self.ktime_boot_fn, self.ktime_coarse_fn);
        child.remaining_loop_iters = remaining_loop_iters;
        child
    }

    /// Take any pending tail call stashed by `helper_tail_call` during this hop.
    pub fn take_pending_tail_call(
        &mut self,
    ) -> Option<(Arc<dyn BpfTailCallTarget>, [u8; BPF_STATIC_CTX_SIZE])> {
        self.tail_active = 0;
        self.pending_tail_target
            .take()
            .map(|target| (target, self.pending_tail_ctx))
    }

    /// Convert a finished single hop's return value into a [`BpfHopOutcome`].
    pub fn into_hop_outcome(&mut self, ret: u64) -> BpfHopOutcome {
        if let Some((target, ctx)) = self.take_pending_tail_call() {
            BpfHopOutcome::TailCall {
                target,
                ctx,
                remaining_loop_iters: self.remaining_loop_iters,
            }
        } else {
            BpfHopOutcome::Done(ret)
        }
    }

    /// Top-level `O(1)`-stack trampoline loop draining any chained `bpf_tail_call`
    /// transfers after the initial hop unwinds all BPF/JIT frames.
    pub fn finish_hop_with_trampoline(&mut self, mut ret: u64) -> u64 {
        let mut tail_cnt = self.tail_call_cnt;
        let mut rem_loops = self.remaining_loop_iters;
        let mut pending = self.take_pending_tail_call();
        while let Some((target, ctx_buf)) = pending {
            if tail_cnt >= BPF_MAX_TAIL_CALLS {
                break;
            }
            tail_cnt += 1;
            match target.execute_single_hop(&ctx_buf, self, tail_cnt, rem_loops) {
                BpfHopOutcome::Done(r) => {
                    ret = r;
                    break;
                }
                BpfHopOutcome::TailCall {
                    target: next_target,
                    ctx: next_ctx,
                    remaining_loop_iters: next_rem,
                } => {
                    rem_loops = next_rem;
                    pending = Some((next_target, next_ctx));
                }
            }
        }
        self.remaining_loop_iters = rem_loops;
        ret
    }

    /// Flush any in-place modifications made to returned lookup pointers back into
    /// their backing maps, and defense-in-depth discard any leaked ringbuf slots.
    pub fn flush_lookup_writebacks(&mut self) {
        if !self.irq_scratch.is_null() {
            let lookup_slots =
                unsafe { &mut *core::ptr::addr_of_mut!((*self.irq_scratch).lookup_slots) };
            for slot in lookup_slots.iter_mut() {
                if slot.active {
                    if let Some(map) = self.maps.get(slot.map_idx) {
                        let klen = slot.key_len as usize;
                        let vlen = slot.val_len as usize;
                        let (orig, val) = (&slot.orig[..vlen], &slot.val[..vlen]);
                        if map.can_write() && val != orig {
                            let _ = map.write_back_irq(&slot.key[..klen], slot.cpu_id, orig, val);
                        }
                    }
                    slot.active = false;
                }
            }
            let ringbuf_slots =
                unsafe { &mut *core::ptr::addr_of_mut!((*self.irq_scratch).ringbuf_slots) };
            for rb in ringbuf_slots.iter_mut() {
                if rb.active {
                    if let Some(map) = self.maps.get(rb.map_idx) {
                        map.ringbuf_discard_irq(rb.rec_pos, u32::from(rb.len), 0);
                    }
                    rb.active = false;
                }
            }
            return;
        }
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active {
                if let Some(map) = self.maps.get(slot.map_idx) {
                    let (orig, val) = (slot.orig.as_slice(), slot.val.as_slice());
                    if map.can_write() && val != orig {
                        let _ = map.write_back(slot.key.as_slice(), slot.cpu_id, orig, val);
                    }
                }
                slot.active = false;
            }
        }
        for rb in self.ringbuf_slots.as_mut_slice().iter_mut() {
            if rb.active {
                if let Some(map) = self.maps.get(rb.map_idx) {
                    map.ringbuf_discard(rb.rec_pos, rb.buf.len() as u32, 0);
                }
                rb.active = false;
            }
        }
    }

    unsafe fn helper_map_lookup(&mut self, map_idx: usize, key_ptr: *const u8) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return 0;
        };
        if key_ptr.is_null() {
            return 0;
        }
        let map_id = map.map_id();
        let map_writable = map.can_write();
        let ksz = map.key_size() as usize;
        let vsz = map.value_size() as usize;
        if !self.irq_scratch.is_null() {
            if ksz > BPF_IRQ_MAX_KEY_SIZE || vsz > BPF_IRQ_MAX_VAL_SIZE {
                return 0;
            }
            // Round-5 P1-1: Copy key to local stack BEFORE taking `&mut lookup_slots`
            // so passing a `PTR_TO_MAP_VALUE` returned by an earlier lookup (pointing
            // into `irq_scratch.lookup_slots`) as `key_ptr` never creates overlapping
            // `&` / `&mut` aliasing UB.
            let mut key_copy = [0u8; BPF_IRQ_MAX_KEY_SIZE];
            core::ptr::copy_nonoverlapping(key_ptr, key_copy.as_mut_ptr(), ksz);
            let key_slice = &key_copy[..ksz];
            let lookup_slots = &mut *core::ptr::addr_of_mut!((*self.irq_scratch).lookup_slots);
            for slot in lookup_slots.iter_mut() {
                if slot.active
                    && slot.matches_map(map_idx, map_id)
                    && slot.cpu_id == self.cpu_id
                    && slot.key_len as usize == ksz
                    && &slot.key[..ksz] == key_slice
                {
                    if map_writable
                        && self
                            .maps
                            .get(slot.map_idx)
                            .map(|m| !m.can_write())
                            .unwrap_or(true)
                    {
                        slot.map_idx = map_idx;
                    }
                    return slot.val.as_mut_ptr() as u64;
                }
            }
            let same_entry = lookup_slots.iter().position(|slot| {
                slot.retired
                    && slot.matches_map(map_idx, map_id)
                    && slot.cpu_id == self.cpu_id
                    && slot.key_len as usize == ksz
                    && &slot.key[..ksz] == key_slice
            });
            let Some(free) = same_entry.or_else(|| {
                lookup_slots
                    .iter()
                    .position(|slot| !slot.active && !slot.retired)
            }) else {
                return 0;
            };
            let mut val_copy = [0u8; BPF_IRQ_MAX_VAL_SIZE];
            val_copy[..vsz].fill(0);
            if !map.lookup_copy_cpu_irq(key_slice, self.cpu_id, &mut val_copy[..vsz]) {
                return 0;
            }
            let slot = &mut lookup_slots[free];
            slot.key[..ksz].copy_from_slice(key_slice);
            slot.val[..vsz].clone_from_slice(&val_copy[..vsz]);
            slot.orig[..vsz].clone_from_slice(&val_copy[..vsz]);
            slot.map_idx = map_idx;
            slot.map_id = map_id;
            slot.cpu_id = self.cpu_id;
            slot.key_len = ksz as u16;
            slot.val_len = vsz as u16;
            slot.active = true;
            slot.retired = false;
            return slot.val.as_mut_ptr() as u64;
        }
        let Ok(mut key_buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, ksz) else {
            return 0;
        };
        core::ptr::copy_nonoverlapping(key_ptr, key_buf.as_mut_slice().as_mut_ptr(), ksz);
        // Reuse an existing active scratch slot for the same `(map_id|map_idx, cpu_id, key)` so
        // repeated lookups (even across distinct FDs to the same map) observe in-place updates
        // coherently and never clobber earlier writes during exit writeback.
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active
                && slot.matches_map(map_idx, map_id)
                && slot.cpu_id == self.cpu_id
                && slot.key.as_slice() == key_buf.as_slice()
            {
                if map_writable
                    && self
                        .maps
                        .get(slot.map_idx)
                        .map(|m| !m.can_write())
                        .unwrap_or(true)
                {
                    slot.map_idx = map_idx;
                }
                return slot.val.as_mut_slice().as_mut_ptr() as u64;
            }
        }
        if self.lookup_slots.len() >= BPF_MAX_LOOKUP_SLOTS {
            return 0;
        }
        let Ok(mut val_buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, vsz) else {
            return 0;
        };
        if !map.lookup_copy_cpu(key_buf.as_slice(), self.cpu_id, val_buf.as_mut_slice()) {
            return 0;
        }
        let Ok(orig) =
            mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, val_buf.as_slice())
        else {
            return 0;
        };
        let val_ptr = val_buf.as_mut_slice().as_mut_ptr() as u64;
        if self
            .lookup_slots
            .try_push(LookupSlot {
                map_idx,
                map_id,
                cpu_id: self.cpu_id,
                key: key_buf,
                val: val_buf,
                orig,
                active: true,
            })
            .is_err()
        {
            return 0;
        }
        val_ptr
    }

    unsafe fn helper_map_update(
        &mut self,
        map_idx: usize,
        key_ptr: *const u8,
        val_ptr: *const u8,
        flags: u64,
    ) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return (-22i64) as u64; // -EINVAL
        };
        if key_ptr.is_null() || val_ptr.is_null() {
            return (-22i64) as u64;
        }
        let map_id = map.map_id();
        let ksz = map.key_size() as usize;
        let vsz = map.value_size() as usize;
        if !self.irq_scratch.is_null() {
            // Round-5 P1-1: Copy key to stack and drop `&mut lookup_slots` BEFORE
            // borrowing `key_ptr`/`val_ptr` slices so a `PTR_TO_MAP_VALUE` argument
            // into `irq_scratch.lookup_slots` never aliases `&mut lookup_slots`.
            let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
            let val_slice = core::slice::from_raw_parts(val_ptr, vsz);
            let rc = map.update_copy_cpu_irq(key_slice, self.cpu_id, val_slice, flags);
            if ksz <= BPF_IRQ_MAX_KEY_SIZE && ends_lookup_writeback(rc) {
                let mut key_copy = [0u8; BPF_IRQ_MAX_KEY_SIZE];
                core::ptr::copy_nonoverlapping(key_ptr, key_copy.as_mut_ptr(), ksz);
                let key_tmp = &key_copy[..ksz];
                let lookup_slots = &mut *core::ptr::addr_of_mut!((*self.irq_scratch).lookup_slots);
                for slot in lookup_slots.iter_mut() {
                    if slot.active
                        && slot.matches_map(map_idx, map_id)
                        && slot.cpu_id == self.cpu_id
                        && slot.key_len as usize == ksz
                        && &slot.key[..ksz] == key_tmp
                    {
                        slot.active = false;
                        slot.retired = true;
                    }
                }
            }
            return rc as u64;
        }
        let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
        let val_slice = core::slice::from_raw_parts(val_ptr, vsz);
        let rc = map.update_copy_cpu(key_slice, self.cpu_id, val_slice, flags);
        if !ends_lookup_writeback(rc) {
            return rc as u64;
        }
        // Deactivate any older lookup writeback for this exact `(map_id|map_idx, cpu_id, key)`.
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active
                && slot.matches_map(map_idx, map_id)
                && slot.cpu_id == self.cpu_id
                && slot.key.as_slice() == key_slice
            {
                slot.active = false;
            }
        }
        rc as u64
    }

    unsafe fn helper_map_delete(&mut self, map_idx: usize, key_ptr: *const u8) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return (-22i64) as u64;
        };
        if key_ptr.is_null() {
            return (-22i64) as u64;
        }
        let map_id = map.map_id();
        let ksz = map.key_size() as usize;
        if !self.irq_scratch.is_null() {
            // Round-5 P1-1: Copy key to stack and drop `&mut lookup_slots` BEFORE
            // borrowing `key_ptr` slice.
            let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
            let rc = map.delete_key_irq(key_slice);
            if ksz <= BPF_IRQ_MAX_KEY_SIZE && ends_lookup_writeback(rc) {
                let mut key_copy = [0u8; BPF_IRQ_MAX_KEY_SIZE];
                core::ptr::copy_nonoverlapping(key_ptr, key_copy.as_mut_ptr(), ksz);
                let key_tmp = &key_copy[..ksz];
                let lookup_slots = &mut *core::ptr::addr_of_mut!((*self.irq_scratch).lookup_slots);
                for slot in lookup_slots.iter_mut() {
                    if slot.active
                        && slot.matches_map(map_idx, map_id)
                        && slot.key_len as usize == ksz
                        && &slot.key[..ksz] == key_tmp
                    {
                        slot.active = false;
                        slot.retired = true;
                    }
                }
            }
            return rc as u64;
        }
        let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
        let rc = map.delete_key(key_slice);
        if !ends_lookup_writeback(rc) {
            return rc as u64;
        }
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active && slot.matches_map(map_idx, map_id) && slot.key.as_slice() == key_slice
            {
                slot.active = false;
            }
        }
        rc as u64
    }

    unsafe fn helper_tail_call(&mut self, ctx_ptr: *const u8, map_idx: usize, index: u64) -> u64 {
        // Never clone/drop `Arc<BpfProgState>` (or trigger `BpfJitImage::drop`) inside `#BP`/IRQ.
        if self.is_irq_safe() || ctx_ptr.is_null() || self.tail_call_cnt >= BPF_MAX_TAIL_CALLS {
            return 0;
        }
        let Some(map) = self.maps.get(map_idx) else {
            return 0;
        };
        if map.map_type() != BPF_MAP_TYPE_PROG_ARRAY {
            return 0;
        }
        // Linux ABI truncates R3 to u32 for `bpf_tail_call(ctx, prog_array, u32 index)`.
        let Some(target) = map.lookup_tail_call(index as u32) else {
            return 0;
        };
        if self.caller_prog_type != 0
            && target.prog_type() != 0
            && target.prog_type() != self.caller_prog_type
        {
            return 0;
        }
        // Commit any caller in-place map mutations before unwinding to the trampoline.
        self.flush_lookup_writebacks();
        core::ptr::copy_nonoverlapping(
            ctx_ptr,
            self.pending_tail_ctx.as_mut_ptr(),
            BPF_STATIC_CTX_SIZE,
        );
        self.pending_tail_target = Some(target);
        self.tail_active = 1;
        self.tail_ret = 0;
        1
    }

    unsafe fn helper_get_current_comm(&self, buf_ptr: *mut u8, size: u64) -> u64 {
        if buf_ptr.is_null() || size == 0 || size > BPF_STACK_SIZE as u64 {
            return (-22i64) as u64; // -EINVAL
        }
        let sz = size as usize;
        let dst = core::slice::from_raw_parts_mut(buf_ptr, sz);
        dst.fill(0);
        let max_copy = sz.saturating_sub(1).min(self.comm.len());
        let mut copy_len = 0usize;
        while copy_len < max_copy && self.comm[copy_len] != 0 {
            dst[copy_len] = self.comm[copy_len];
            copy_len += 1;
        }
        dst[copy_len] = 0;
        0
    }

    unsafe fn helper_probe_read_kernel(
        &self,
        dst_ptr: *mut u8,
        size: u64,
        unsafe_ptr: u64,
        is_str: bool,
    ) -> u64 {
        if dst_ptr.is_null() || size == 0 || size > BPF_STACK_SIZE as u64 {
            return (-22i64) as u64; // -EINVAL
        }
        let dst = core::slice::from_raw_parts_mut(dst_ptr, size as usize);
        dst.fill(0);
        let res = if let Some(reader) = self.probe_read_kernel_fn {
            if is_str {
                probe_read_str_via(dst, unsafe_ptr, reader)
            } else {
                reader(dst, unsafe_ptr).map(|()| 0i64)
            }
        } else if is_str {
            probe_read_str_via(dst, unsafe_ptr, default_probe_read_kernel)
        } else {
            default_probe_read_kernel(dst, unsafe_ptr).map(|()| 0i64)
        };
        match res {
            Ok(v) => v as u64,
            Err(e) => {
                dst.fill(0);
                e as u64
            }
        }
    }

    unsafe fn helper_probe_read_user(
        &self,
        dst_ptr: *mut u8,
        size: u64,
        unsafe_ptr: u64,
        is_str: bool,
    ) -> u64 {
        if dst_ptr.is_null() || size == 0 || size > BPF_STACK_SIZE as u64 {
            return (-22i64) as u64; // -EINVAL
        }
        let dst = core::slice::from_raw_parts_mut(dst_ptr, size as usize);
        dst.fill(0);
        let res = if let Some(reader) = self.probe_read_user_fn {
            if is_str {
                probe_read_str_via(dst, unsafe_ptr, reader)
            } else {
                reader(dst, unsafe_ptr).map(|()| 0i64)
            }
        } else if is_str {
            probe_read_str_via(dst, unsafe_ptr, default_probe_read_user)
        } else {
            default_probe_read_user(dst, unsafe_ptr).map(|()| 0i64)
        };
        match res {
            Ok(v) => v as u64,
            Err(e) => {
                dst.fill(0);
                e as u64
            }
        }
    }

    unsafe fn helper_ringbuf_output(
        &self,
        map_idx: usize,
        data_ptr: *const u8,
        size: u64,
        flags: u64,
    ) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return (-22i64) as u64;
        };
        if map.map_type() != BPF_MAP_TYPE_RINGBUF
            || data_ptr.is_null()
            || size == 0
            || size > BPF_STACK_SIZE as u64
        {
            return (-22i64) as u64;
        }
        let slice = core::slice::from_raw_parts(data_ptr, size as usize);
        if self.is_irq_safe() {
            map.ringbuf_output_irq(slice, flags) as u64
        } else {
            map.ringbuf_output(slice, flags) as u64
        }
    }

    unsafe fn helper_ringbuf_reserve(&mut self, map_idx: usize, size: u64, flags: u64) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return 0;
        };
        if map.map_type() != BPF_MAP_TYPE_RINGBUF
            || size == 0
            || size > u64::from(BPF_MAX_RINGBUF_RESERVE)
            || flags != 0
        {
            return 0;
        }
        if !self.irq_scratch.is_null() {
            let sz = size as usize;
            if sz > BPF_IRQ_RINGBUF_MAX_SIZE {
                return 0;
            }
            let ringbuf_slots = &mut *core::ptr::addr_of_mut!((*self.irq_scratch).ringbuf_slots);
            let Some(slot) = ringbuf_slots.iter_mut().find(|s| !s.active) else {
                return 0;
            };
            let Some(rec_pos) = map.ringbuf_reserve_irq(size as u32, flags) else {
                return 0;
            };
            slot.map_idx = map_idx;
            slot.rec_pos = rec_pos;
            slot.len = sz as u16;
            slot.buf[..sz].fill(0);
            slot.active = true;
            return slot.buf.as_mut_ptr() as u64;
        }
        // Count currently active slots so repeated reserve+submit in a loop reuses capacity.
        let active_cnt = self
            .ringbuf_slots
            .as_slice()
            .iter()
            .filter(|s| s.active)
            .count();
        if active_cnt >= BPF_MAX_RINGBUF_SLOTS {
            return 0;
        }
        let Ok(mut buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, size as usize)
        else {
            return 0;
        };
        let Some(rec_pos) = map.ringbuf_reserve(size as u32, flags) else {
            return 0;
        };
        let ptr = buf.as_mut_slice().as_mut_ptr() as u64;
        // Reuse an inactive slot if available so loops never grow `ringbuf_slots` unboundedly.
        for slot in self.ringbuf_slots.as_mut_slice().iter_mut() {
            if !slot.active {
                slot.map_idx = map_idx;
                slot.rec_pos = rec_pos;
                slot.buf = buf;
                slot.active = true;
                return ptr;
            }
        }
        if self
            .ringbuf_slots
            .try_push(RingbufReserveSlot {
                map_idx,
                rec_pos,
                buf,
                active: true,
            })
            .is_err()
        {
            map.ringbuf_discard(rec_pos, size as u32, 0);
            return 0;
        }
        ptr
    }

    unsafe fn helper_ringbuf_submit_or_discard(
        &mut self,
        data_ptr: *const u8,
        flags: u64,
        commit: bool,
    ) -> u64 {
        if data_ptr.is_null() {
            return 0;
        }
        let target_addr = data_ptr as usize;
        if !self.irq_scratch.is_null() {
            let ringbuf_slots = &mut *core::ptr::addr_of_mut!((*self.irq_scratch).ringbuf_slots);
            for slot in ringbuf_slots.iter_mut() {
                if slot.active && (slot.buf.as_ptr() as usize) == target_addr {
                    slot.active = false;
                    let len = slot.len as usize;
                    if let Some(map) = self.maps.get(slot.map_idx) {
                        if commit {
                            map.ringbuf_commit_irq(slot.rec_pos, &slot.buf[..len], flags);
                        } else {
                            map.ringbuf_discard_irq(slot.rec_pos, len as u32, flags);
                        }
                    }
                    return 0;
                }
            }
            return 0;
        }
        for slot in self.ringbuf_slots.as_mut_slice().iter_mut() {
            if slot.active && (slot.buf.as_slice().as_ptr() as usize) == target_addr {
                slot.active = false;
                if let Some(map) = self.maps.get(slot.map_idx) {
                    if commit {
                        map.ringbuf_commit(slot.rec_pos, slot.buf.as_slice(), flags);
                    } else {
                        map.ringbuf_discard(slot.rec_pos, slot.buf.len() as u32, flags);
                    }
                }
                return 0;
            }
        }
        0
    }

    unsafe fn helper_ringbuf_query(&self, map_idx: usize, flags: u64) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return 0;
        };
        if map.map_type() != BPF_MAP_TYPE_RINGBUF {
            return 0;
        }
        map.ringbuf_query(flags)
    }
}

impl Drop for BpfExecEnv<'_> {
    fn drop(&mut self) {
        self.flush_lookup_writebacks();
    }
}

fn probe_read_str_via(dst: &mut [u8], src_addr: u64, reader: ProbeReadFn) -> Result<i64, i64> {
    if dst.is_empty() {
        return Err(-22);
    }
    let mut i = 0usize;
    while i < dst.len() {
        let Some(addr) = src_addr.checked_add(i as u64) else {
            return Err(-14);
        };
        let mut b = [0u8; 1];
        reader(&mut b, addr)?;
        dst[i] = b[0];
        if b[0] == 0 {
            return Ok((i + 1) as i64);
        }
        i += 1;
    }
    dst[dst.len() - 1] = 0;
    Ok(dst.len() as i64)
}

/// Lock-free, `.ex_table`-protected kernel virtual memory probe reader (`bpf_probe_read_kernel`).
///
/// Pre-validates canonical higher-half kernel address range and walks active CR3
/// page tables (using `.ex_table`-protected 64-bit loads) to reject unmapped or
/// `NO_CACHE` (MMIO) pages, then performs each byte load through `.ex_table` so
/// concurrent kernel unmaps cleanly return `-EFAULT` instead of panicking.
pub fn default_probe_read_kernel(dst: &mut [u8], src_addr: u64) -> Result<(), i64> {
    #[cfg(target_os = "none")]
    {
        use x86_64::structures::paging::PageTableFlags;
        use x86_64::{PhysAddr, VirtAddr};

        const KERNEL_CANONICAL_BASE: u64 = 0xffff_8000_0000_0000;
        const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
        if dst.is_empty() {
            return Ok(());
        }
        if src_addr < KERNEL_CANONICAL_BASE {
            return Err(-14); // -EFAULT
        }
        let end_addr = src_addr.checked_add(dst.len() as u64).ok_or(-14i64)?;
        if end_addr < KERNEL_CANONICAL_BASE {
            return Err(-14);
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

        let check_kernel_page_readable = |va: u64| -> bool {
            let v = VirtAddr::new_truncate(va);
            let Some((f4, p3_phys)) = read_pte(cr3_phys, usize::from(v.p4_index())) else {
                return false;
            };
            if !f4.contains(PageTableFlags::PRESENT) || f4.contains(PageTableFlags::HUGE_PAGE) {
                return false;
            }
            let Some((f3, p2_phys)) = read_pte(p3_phys, usize::from(v.p3_index())) else {
                return false;
            };
            if !f3.contains(PageTableFlags::PRESENT) {
                return false;
            }
            if f3.contains(PageTableFlags::HUGE_PAGE) {
                return !f3.contains(PageTableFlags::NO_CACHE);
            }
            let Some((f2, p1_phys)) = read_pte(p2_phys, usize::from(v.p2_index())) else {
                return false;
            };
            if !f2.contains(PageTableFlags::PRESENT) {
                return false;
            }
            if f2.contains(PageTableFlags::HUGE_PAGE) {
                return !f2.contains(PageTableFlags::NO_CACHE);
            }
            let Some((f1, _)) = read_pte(p1_phys, usize::from(v.p1_index())) else {
                return false;
            };
            f1.contains(PageTableFlags::PRESENT) && !f1.contains(PageTableFlags::NO_CACHE)
        };

        let mut page = src_addr & !0xfff;
        let last_page = (end_addr - 1) & !0xfff;
        loop {
            if !check_kernel_page_readable(page) {
                return Err(-14); // -EFAULT
            }
            if page == last_page {
                break;
            }
            page = page.checked_add(0x1000).ok_or(-14i64)?;
        }
        for (idx, slot) in dst.iter_mut().enumerate() {
            let Some(byte) = crate::usercopy::probe_read_kernel_u8_ex(src_addr as usize + idx)
            else {
                return Err(-14); // -EFAULT on concurrent kernel unmap
            };
            *slot = byte;
        }
        Ok(())
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = (dst, src_addr);
        Err(-14) // Fail closed on hosted builds unless an explicit test probe reader is installed
    }
}

/// Strictly non-faulting user-space probe reader (`bpf_probe_read_user`).
///
/// Uses `copy_from_user_no_fault` (`pagefault_disable` semantics) so eBPF programs
/// never acquire `PROCESS_TABLE`/`MmState`/`PT_LOCK` or sleep on non-present pages.
pub fn default_probe_read_user(dst: &mut [u8], src_addr: u64) -> Result<(), i64> {
    #[cfg(target_os = "none")]
    {
        if dst.is_empty() {
            return Ok(());
        }
        crate::usercopy::copy_from_user_no_fault(dst, src_addr as *const u8).map_err(|_| -14i64)
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = (dst, src_addr);
        Err(-14)
    }
}

/// Lock-free xorshift64* PRNG state for `bpf_get_prandom_u32()`.
static BPF_PRANDOM_STATE: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0x9e37_79b9_7f4a_7c15);

extern "C" fn jit_helper_get_prandom_u32(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    let ktime = unsafe { (*(env as *const BpfExecEnv<'_>)).ktime_ns };
    let mut updated = 0x2545_f491_4f6c_dd1du64;
    let _ = BPF_PRANDOM_STATE.fetch_update(
        core::sync::atomic::Ordering::Relaxed,
        core::sync::atomic::Ordering::Relaxed,
        |cur| {
            let mut x = (cur ^ ktime).wrapping_add(0x9e37_79b9_7f4a_7c15);
            if x == 0 {
                x = 0x2545_f491_4f6c_dd1d;
            }
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            updated = x;
            Some(x)
        },
    );
    let mixed = updated.wrapping_mul(0x2545_f491_4f6c_dd1d);
    u64::from((mixed >> 32) as u32)
}

extern "C" fn jit_helper_get_smp_processor_id(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe { u64::from((*(env as *const BpfExecEnv<'_>)).cpu_id) }
}

extern "C" fn jit_helper_get_current_comm(
    buf_ptr: u64,
    size: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_get_current_comm(buf_ptr as *mut u8, size)
    }
}

extern "C" fn jit_helper_get_current_cgroup_id(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe { (*(env as *const BpfExecEnv<'_>)).cgroup_id }
}

extern "C" fn jit_helper_ringbuf_output(
    map_idx: u64,
    data_ptr: u64,
    size: u64,
    flags: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_ringbuf_output(map_idx as usize, data_ptr as *const u8, size, flags)
    }
}

extern "C" fn jit_helper_ringbuf_reserve(
    map_idx: u64,
    size: u64,
    flags: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_ringbuf_reserve(map_idx as usize, size, flags)
    }
}

extern "C" fn jit_helper_ringbuf_submit(
    data_ptr: u64,
    flags: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_ringbuf_submit_or_discard(data_ptr as *const u8, flags, true)
    }
}

extern "C" fn jit_helper_ringbuf_discard(
    data_ptr: u64,
    flags: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_ringbuf_submit_or_discard(data_ptr as *const u8, flags, false)
    }
}

extern "C" fn jit_helper_ringbuf_query(
    map_idx: u64,
    flags: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_ringbuf_query(map_idx as usize, flags)
    }
}

extern "C" fn jit_helper_probe_read(
    dst_ptr: u64,
    size: u64,
    unsafe_ptr: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        if unsafe_ptr >= 0xffff_8000_0000_0000 {
            env.helper_probe_read_kernel(dst_ptr as *mut u8, size, unsafe_ptr, false)
        } else {
            env.helper_probe_read_user(dst_ptr as *mut u8, size, unsafe_ptr, false)
        }
    }
}

extern "C" fn jit_helper_probe_read_kernel(
    dst_ptr: u64,
    size: u64,
    unsafe_ptr: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_probe_read_kernel(dst_ptr as *mut u8, size, unsafe_ptr, false)
    }
}

extern "C" fn jit_helper_probe_read_user(
    dst_ptr: u64,
    size: u64,
    unsafe_ptr: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_probe_read_user(dst_ptr as *mut u8, size, unsafe_ptr, false)
    }
}

extern "C" fn jit_helper_probe_read_kernel_str(
    dst_ptr: u64,
    size: u64,
    unsafe_ptr: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_probe_read_kernel(dst_ptr as *mut u8, size, unsafe_ptr, true)
    }
}

extern "C" fn jit_helper_probe_read_user_str(
    dst_ptr: u64,
    size: u64,
    unsafe_ptr: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_probe_read_user(dst_ptr as *mut u8, size, unsafe_ptr, true)
    }
}

extern "C" fn jit_helper_tail_call(
    ctx_ptr: u64,
    map_idx: u64,
    index: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_tail_call(ctx_ptr as *const u8, map_idx as usize, index)
    }
}

extern "C" fn jit_helper_bpf_loop(
    nr_loops: u64,
    callback_addr: u64,
    callback_ctx: u64,
    flags: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    if flags != 0 {
        return (-22i64) as u64; // -EINVAL
    }
    let nr = nr_loops as u32 as u64;
    if nr > BPF_MAX_LOOPS {
        return (-7i64) as u64; // -E2BIG
    }
    if callback_addr == 0 {
        return (-22i64) as u64;
    }
    type JitSubprogFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, *mut ()) -> u64;
    let cb: JitSubprogFn = unsafe { core::mem::transmute(callback_addr as usize) };
    let env_typed = env as *mut BpfExecEnv<'_>;
    let mut done = 0u64;
    while done < nr {
        // Use raw pointer accesses so no `&mut BpfExecEnv` is held live across `cb(...)`
        // when nested helpers re-borrow `env`.
        let rem_ptr = unsafe { core::ptr::addr_of_mut!((*env_typed).remaining_loop_iters) };
        let rem = unsafe { *rem_ptr };
        if rem == 0 {
            break;
        }
        unsafe { *rem_ptr = rem - 1 };
        let rc = unsafe { cb(done, callback_ctx, 0, 0, 0, env) };
        if unsafe { *core::ptr::addr_of!((*env_typed).tail_active) } != 0 {
            return 0;
        }
        done += 1;
        // Count the last (possibly partial) iteration just as interpret_ebpf_at
        // does. The callback itself charged the exact path it executed.
        // SAFETY: The original execution environment outlives this helper and
        // the callback has returned, ending any nested borrow.
        if rc != 0 || unsafe { (*env_typed).jit_remaining_insns } <= 0 {
            break;
        }
    }
    done
}

extern "C" fn jit_helper_map_lookup(
    map_idx: u64,
    key_ptr: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_map_lookup(map_idx as usize, key_ptr as *const u8)
    }
}

extern "C" fn jit_helper_map_update(
    map_idx: u64,
    key_ptr: u64,
    val_ptr: u64,
    flags: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_map_update(
            map_idx as usize,
            key_ptr as *const u8,
            val_ptr as *const u8,
            flags,
        )
    }
}

extern "C" fn jit_helper_map_delete(
    map_idx: u64,
    key_ptr: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &mut *(env as *mut BpfExecEnv<'_>);
        env.helper_map_delete(map_idx as usize, key_ptr as *const u8)
    }
}

extern "C" fn jit_helper_ktime_get_ns(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.ktime_ns
    }
}

extern "C" fn jit_helper_ktime_get_boot_ns(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_ktime_get_boot_ns()
    }
}

extern "C" fn jit_helper_ktime_get_coarse_ns(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.helper_ktime_get_coarse_ns()
    }
}

extern "C" fn jit_helper_get_pid_tgid(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.pid_tgid
    }
}

extern "C" fn jit_helper_get_uid_gid(
    _r1: u64,
    _r2: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        env.uid_gid
    }
}

extern "C" fn jit_helper_redirect(
    ifindex: u64,
    flags: u64,
    _r3: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        if flags != 0 || ifindex == 0 || ifindex > u64::from(u32::MAX) {
            env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
            return 0; // XDP_ABORTED
        }
        env.set_xdp_redirect(BPF_XDP_REDIRECT_DEV, ifindex as u32);
        4 // XDP_REDIRECT
    }
}

extern "C" fn jit_helper_redirect_map(
    map_idx: u64,
    key: u64,
    flags: u64,
    _r4: u64,
    _r5: u64,
    env: *mut (),
) -> u64 {
    unsafe {
        let env = &*(env as *const BpfExecEnv<'_>);
        // Lower 2 bits of `flags` carry the fallback XDP action (ABORTED/DROP/PASS/TX).
        if (flags & !3u64) != 0 {
            env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
            return 0; // XDP_ABORTED
        }
        let fallback = flags & 3u64;
        let Some(map) = env.maps.get(map_idx as usize) else {
            env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
            return fallback;
        };
        if key > u64::from(u32::MAX) {
            env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
            return fallback;
        }
        let key_bytes = (key as u32).to_ne_bytes();
        match map.map_type() {
            BPF_MAP_TYPE_DEVMAP => {
                let Some((val, link_gen)) = map.lookup_devmap_target_irq(&key_bytes) else {
                    env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
                    return fallback;
                };
                if val == 0 {
                    env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
                    return fallback;
                }
                env.set_xdp_redirect_dev_gen(val, link_gen);
                4 // XDP_REDIRECT
            }
            BPF_MAP_TYPE_CPUMAP => {
                let mut val_bytes = [0u8; 4];
                if !map.lookup_copy_cpu_irq(&key_bytes, env.cpu_id, &mut val_bytes) {
                    env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
                    return fallback;
                }
                let val = u32::from_ne_bytes(val_bytes);
                if val == 0 {
                    env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
                    return fallback;
                }
                env.set_xdp_redirect(BPF_XDP_REDIRECT_CPU, key as u32);
                4 // XDP_REDIRECT
            }
            _ => {
                env.set_xdp_redirect(BPF_XDP_REDIRECT_NONE, 0);
                0 // XDP_ABORTED
            }
        }
    }
}

fn helper_fn_address(helper_id: i32) -> Option<u64> {
    match helper_id {
        BPF_FUNC_MAP_LOOKUP_ELEM => Some(jit_helper_map_lookup as *const () as usize as u64),
        BPF_FUNC_MAP_UPDATE_ELEM => Some(jit_helper_map_update as *const () as usize as u64),
        BPF_FUNC_MAP_DELETE_ELEM => Some(jit_helper_map_delete as *const () as usize as u64),
        BPF_FUNC_PROBE_READ => Some(jit_helper_probe_read as *const () as usize as u64),
        BPF_FUNC_KTIME_GET_NS => Some(jit_helper_ktime_get_ns as *const () as usize as u64),
        BPF_FUNC_KTIME_GET_BOOT_NS => {
            Some(jit_helper_ktime_get_boot_ns as *const () as usize as u64)
        }
        BPF_FUNC_KTIME_GET_COARSE_NS => {
            Some(jit_helper_ktime_get_coarse_ns as *const () as usize as u64)
        }
        BPF_FUNC_GET_PRANDOM_U32 => Some(jit_helper_get_prandom_u32 as *const () as usize as u64),
        BPF_FUNC_GET_SMP_PROCESSOR_ID => {
            Some(jit_helper_get_smp_processor_id as *const () as usize as u64)
        }
        BPF_FUNC_TAIL_CALL => Some(jit_helper_tail_call as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_PID_TGID => Some(jit_helper_get_pid_tgid as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_UID_GID => Some(jit_helper_get_uid_gid as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_COMM => Some(jit_helper_get_current_comm as *const () as usize as u64),
        BPF_FUNC_REDIRECT => Some(jit_helper_redirect as *const () as usize as u64),
        BPF_FUNC_REDIRECT_MAP => Some(jit_helper_redirect_map as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_CGROUP_ID => {
            Some(jit_helper_get_current_cgroup_id as *const () as usize as u64)
        }
        BPF_FUNC_PROBE_READ_USER => Some(jit_helper_probe_read_user as *const () as usize as u64),
        BPF_FUNC_PROBE_READ_KERNEL => {
            Some(jit_helper_probe_read_kernel as *const () as usize as u64)
        }
        BPF_FUNC_PROBE_READ_USER_STR => {
            Some(jit_helper_probe_read_user_str as *const () as usize as u64)
        }
        BPF_FUNC_PROBE_READ_KERNEL_STR => {
            Some(jit_helper_probe_read_kernel_str as *const () as usize as u64)
        }
        BPF_FUNC_RINGBUF_OUTPUT => Some(jit_helper_ringbuf_output as *const () as usize as u64),
        BPF_FUNC_RINGBUF_RESERVE => Some(jit_helper_ringbuf_reserve as *const () as usize as u64),
        BPF_FUNC_RINGBUF_SUBMIT => Some(jit_helper_ringbuf_submit as *const () as usize as u64),
        BPF_FUNC_RINGBUF_DISCARD => Some(jit_helper_ringbuf_discard as *const () as usize as u64),
        BPF_FUNC_RINGBUF_QUERY => Some(jit_helper_ringbuf_query as *const () as usize as u64),
        BPF_FUNC_LOOP => Some(jit_helper_bpf_loop as *const () as usize as u64),
        _ => None,
    }
}

// ============================================================================
// Reference eBPF Interpreter
// ============================================================================

enum InterpStackBuf {
    Heap(mm::AdmittedVec<u8>),
    IrqStatic(usize),
}

struct InterpFrame {
    ret_pc: usize,
    saved_callee_regs: [u64; 5], // R6..=R10
    stack: InterpStackBuf,
}

/// Execute an eBPF subprogram/entry at `entry_pc` with initial `r1..r5`.
/// Uses per-CPU static [`BpfIrqScratch::interp_stacks`] (zero heap allocation)
/// when `env.irq_scratch` is set, and heap-admitted frames in task context.
fn interpret_ebpf_at(
    prog: &VerifiedEbpfProgram,
    entry_pc: usize,
    init_args: [u64; 5],
    env: &mut BpfExecEnv<'_>,
    budget: &mut usize,
    depth: usize,
) -> u64 {
    if depth >= BPF_MAX_CALL_FRAMES {
        return 0;
    }
    let insns = prog.insns.as_slice();
    let irq_scratch = env.irq_scratch;
    let (mut cur_stack, init_r10) = if !irq_scratch.is_null() {
        let frame_slice = unsafe {
            let ptr = core::ptr::addr_of_mut!((*irq_scratch).interp_stacks)
                .cast::<[u8; BPF_STACK_SIZE]>()
                .add(depth);
            &mut *ptr
        };
        frame_slice.fill(0);
        let r10 = unsafe { frame_slice.as_mut_ptr().add(BPF_STACK_SIZE) as usize as u64 };
        (InterpStackBuf::IrqStatic(depth), r10)
    } else {
        let Ok(mut s) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, BPF_STACK_SIZE)
        else {
            return 0;
        };
        let r10 = unsafe { s.as_mut_slice().as_mut_ptr().add(BPF_STACK_SIZE) as usize as u64 };
        (InterpStackBuf::Heap(s), r10)
    };
    let mut call_stack: [Option<InterpFrame>; BPF_MAX_CALL_FRAMES] =
        [const { None }; BPF_MAX_CALL_FRAMES];
    let mut call_depth = 0usize;
    let mut regs = [0u64; 11];
    for idx in 0..5 {
        regs[idx + 1] = init_args[idx];
    }
    regs[10] = init_r10;

    let mut pc = entry_pc;
    while pc < insns.len() {
        if *budget == 0 {
            break;
        }
        *budget -= 1;

        let insn = insns[pc];
        let class = insn.code & 0x07;
        let op = insn.code & 0xf0;
        let src_mode = insn.code & 0x08;
        let dst = insn.dst_reg as usize;
        let src = insn.src_reg as usize;

        match class {
            BPF_LD => {
                let lo = insn.imm as u32 as u64;
                let hi = insns[pc + 1].imm as u32 as u64;
                regs[dst] = lo | (hi << 32);
                pc += 2;
            }
            BPF_LDX => {
                let addr = (regs[src] as i64).wrapping_add(i64::from(insn.off)) as usize;
                regs[dst] = unsafe {
                    match insn.code & 0x18 {
                        BPF_B => u64::from(core::ptr::read_unaligned(addr as *const u8)),
                        BPF_H => u64::from(core::ptr::read_unaligned(addr as *const u16)),
                        BPF_W => u64::from(core::ptr::read_unaligned(addr as *const u32)),
                        BPF_DW => core::ptr::read_unaligned(addr as *const u64),
                        _ => 0,
                    }
                };
                pc += 1;
            }
            BPF_ST | BPF_STX => {
                let addr = (regs[dst] as i64).wrapping_add(i64::from(insn.off)) as usize;
                let val = if class == BPF_ST {
                    i64::from(insn.imm) as u64
                } else {
                    regs[src]
                };
                unsafe {
                    match insn.code & 0x18 {
                        BPF_B => core::ptr::write_unaligned(addr as *mut u8, val as u8),
                        BPF_H => core::ptr::write_unaligned(addr as *mut u16, val as u16),
                        BPF_W => core::ptr::write_unaligned(addr as *mut u32, val as u32),
                        BPF_DW => core::ptr::write_unaligned(addr as *mut u64, val),
                        _ => {}
                    }
                }
                pc += 1;
            }
            BPF_ALU64 => {
                let rhs = if src_mode == BPF_X {
                    regs[src]
                } else {
                    i64::from(insn.imm) as u64
                };
                let lhs = regs[dst];
                regs[dst] = match op {
                    BPF_ADD => lhs.wrapping_add(rhs),
                    BPF_SUB => lhs.wrapping_sub(rhs),
                    BPF_MUL => lhs.wrapping_mul(rhs),
                    BPF_DIV => {
                        if rhs == 0 {
                            0
                        } else {
                            lhs / rhs
                        }
                    }
                    BPF_MOD => {
                        if rhs == 0 {
                            0
                        } else {
                            lhs % rhs
                        }
                    }
                    BPF_OR => lhs | rhs,
                    BPF_AND => lhs & rhs,
                    BPF_XOR => lhs ^ rhs,
                    BPF_LSH => lhs.wrapping_shl((rhs & 63) as u32),
                    BPF_RSH => lhs.wrapping_shr((rhs & 63) as u32),
                    BPF_ARSH => ((lhs as i64).wrapping_shr((rhs & 63) as u32)) as u64,
                    BPF_NEG => (lhs as i64).wrapping_neg() as u64,
                    BPF_MOV => rhs,
                    _ => lhs,
                };
                pc += 1;
            }
            BPF_ALU => {
                if op == BPF_END {
                    let v = regs[dst];
                    regs[dst] = if src_mode == BPF_TO_BE {
                        match insn.imm {
                            16 => u64::from((v as u16).to_be()),
                            32 => u64::from((v as u32).to_be()),
                            64 => v.to_be(),
                            _ => v,
                        }
                    } else {
                        match insn.imm {
                            16 => u64::from(v as u16),
                            32 => u64::from(v as u32),
                            64 => v,
                            _ => v,
                        }
                    };
                    pc += 1;
                    continue;
                }
                let rhs = if src_mode == BPF_X {
                    regs[src] as u32
                } else {
                    insn.imm as u32
                };
                let lhs = regs[dst] as u32;
                let res32 = match op {
                    BPF_ADD => lhs.wrapping_add(rhs),
                    BPF_SUB => lhs.wrapping_sub(rhs),
                    BPF_MUL => lhs.wrapping_mul(rhs),
                    BPF_DIV => {
                        if rhs == 0 {
                            0
                        } else {
                            lhs / rhs
                        }
                    }
                    BPF_MOD => {
                        if rhs == 0 {
                            0
                        } else {
                            lhs % rhs
                        }
                    }
                    BPF_OR => lhs | rhs,
                    BPF_AND => lhs & rhs,
                    BPF_XOR => lhs ^ rhs,
                    BPF_LSH => lhs.wrapping_shl(rhs & 31),
                    BPF_RSH => lhs.wrapping_shr(rhs & 31),
                    BPF_ARSH => ((lhs as i32).wrapping_shr(rhs & 31)) as u32,
                    BPF_NEG => (lhs as i32).wrapping_neg() as u32,
                    BPF_MOV => rhs,
                    _ => lhs,
                };
                regs[dst] = u64::from(res32);
                pc += 1;
            }
            BPF_JMP | BPF_JMP32 => {
                if op == BPF_EXIT {
                    if call_depth > 0 {
                        call_depth -= 1;
                        if let Some(frame) = call_stack[call_depth].take() {
                            regs[6] = frame.saved_callee_regs[0];
                            regs[7] = frame.saved_callee_regs[1];
                            regs[8] = frame.saved_callee_regs[2];
                            regs[9] = frame.saved_callee_regs[3];
                            regs[10] = frame.saved_callee_regs[4];
                            cur_stack = frame.stack;
                            pc = frame.ret_pc;
                            continue;
                        }
                    }
                    return regs[0];
                }
                if op == BPF_CALL {
                    if insn.src_reg == BPF_PSEUDO_CALL {
                        let next_depth = depth + call_depth + 1;
                        if next_depth >= BPF_MAX_CALL_FRAMES {
                            return 0;
                        }
                        let (new_stack, new_r10) = if !irq_scratch.is_null() {
                            let frame_slice = unsafe {
                                let ptr = core::ptr::addr_of_mut!((*irq_scratch).interp_stacks)
                                    .cast::<[u8; BPF_STACK_SIZE]>()
                                    .add(next_depth);
                                &mut *ptr
                            };
                            frame_slice.fill(0);
                            let r10 = unsafe {
                                frame_slice.as_mut_ptr().add(BPF_STACK_SIZE) as usize as u64
                            };
                            (InterpStackBuf::IrqStatic(next_depth), r10)
                        } else {
                            let Ok(mut s) = mm::AdmittedVec::try_zeroed(
                                mm::HeapClass::CoreProcess,
                                BPF_STACK_SIZE,
                            ) else {
                                return 0;
                            };
                            let r10 = unsafe {
                                s.as_mut_slice().as_mut_ptr().add(BPF_STACK_SIZE) as usize as u64
                            };
                            (InterpStackBuf::Heap(s), r10)
                        };
                        let saved = [regs[6], regs[7], regs[8], regs[9], regs[10]];
                        let old_stack = core::mem::replace(&mut cur_stack, new_stack);
                        call_stack[call_depth] = Some(InterpFrame {
                            ret_pc: pc + 1,
                            saved_callee_regs: saved,
                            stack: old_stack,
                        });
                        call_depth += 1;
                        regs[10] = new_r10;
                        pc = ((pc as isize) + 1 + (insn.imm as isize)) as usize;
                        continue;
                    }
                    if insn.imm == BPF_FUNC_LOOP {
                        let nr = regs[1] as u32 as u64;
                        let cb_pc = regs[2] as usize;
                        let cb_ctx = regs[3];
                        let flags = regs[4];
                        if flags != 0 {
                            regs[0] = (-22i64) as u64;
                        } else if nr > BPF_MAX_LOOPS {
                            regs[0] = (-7i64) as u64;
                        } else {
                            let mut done = 0u64;
                            while done < nr {
                                if env.remaining_loop_iters == 0 {
                                    break;
                                }
                                env.remaining_loop_iters -= 1;
                                let rc = interpret_ebpf_at(
                                    prog,
                                    cb_pc,
                                    [done, cb_ctx, 0, 0, 0],
                                    env,
                                    budget,
                                    depth + call_depth + 1,
                                );
                                if env.tail_active != 0 {
                                    return env.tail_ret;
                                }
                                done += 1;
                                if rc != 0 || *budget == 0 {
                                    break;
                                }
                            }
                            regs[0] = done;
                        }
                        pc += 1;
                        continue;
                    }
                    let env_ptr = env as *mut BpfExecEnv<'_> as *mut ();
                    regs[0] = match insn.imm {
                        BPF_FUNC_MAP_LOOKUP_ELEM => jit_helper_map_lookup(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_MAP_UPDATE_ELEM => jit_helper_map_update(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_MAP_DELETE_ELEM => jit_helper_map_delete(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_PROBE_READ => jit_helper_probe_read(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_KTIME_GET_NS => jit_helper_ktime_get_ns(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_KTIME_GET_BOOT_NS => jit_helper_ktime_get_boot_ns(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_KTIME_GET_COARSE_NS => jit_helper_ktime_get_coarse_ns(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_PRANDOM_U32 => jit_helper_get_prandom_u32(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_SMP_PROCESSOR_ID => jit_helper_get_smp_processor_id(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_TAIL_CALL => {
                            let _ = jit_helper_tail_call(
                                regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                            );
                            if env.tail_active != 0 {
                                return env.tail_ret;
                            }
                            0
                        }
                        BPF_FUNC_GET_CURRENT_PID_TGID => jit_helper_get_pid_tgid(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_UID_GID => jit_helper_get_uid_gid(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_COMM => jit_helper_get_current_comm(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_REDIRECT => jit_helper_redirect(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_REDIRECT_MAP => jit_helper_redirect_map(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_CGROUP_ID => jit_helper_get_current_cgroup_id(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_PROBE_READ_USER => jit_helper_probe_read_user(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_PROBE_READ_KERNEL => jit_helper_probe_read_kernel(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_PROBE_READ_USER_STR => jit_helper_probe_read_user_str(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_PROBE_READ_KERNEL_STR => jit_helper_probe_read_kernel_str(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_OUTPUT => jit_helper_ringbuf_output(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_RESERVE => jit_helper_ringbuf_reserve(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_SUBMIT => jit_helper_ringbuf_submit(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_DISCARD => jit_helper_ringbuf_discard(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_QUERY => jit_helper_ringbuf_query(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        _ => 0,
                    };
                    pc += 1;
                    continue;
                }
                if op == BPF_JA {
                    pc = ((pc as isize) + 1 + (insn.off as isize)) as usize;
                    continue;
                }
                let taken = if class == BPF_JMP {
                    let lhs = regs[dst];
                    let rhs = if src_mode == BPF_X {
                        regs[src]
                    } else {
                        i64::from(insn.imm) as u64
                    };
                    match op {
                        BPF_JEQ => lhs == rhs,
                        BPF_JNE => lhs != rhs,
                        BPF_JGT => lhs > rhs,
                        BPF_JGE => lhs >= rhs,
                        BPF_JLT => lhs < rhs,
                        BPF_JLE => lhs <= rhs,
                        BPF_JSET => (lhs & rhs) != 0,
                        BPF_JSGT => (lhs as i64) > (rhs as i64),
                        BPF_JSGE => (lhs as i64) >= (rhs as i64),
                        BPF_JSLT => (lhs as i64) < (rhs as i64),
                        BPF_JSLE => (lhs as i64) <= (rhs as i64),
                        _ => false,
                    }
                } else {
                    let lhs = regs[dst] as u32;
                    let rhs = if src_mode == BPF_X {
                        regs[src] as u32
                    } else {
                        insn.imm as u32
                    };
                    match op {
                        BPF_JEQ => lhs == rhs,
                        BPF_JNE => lhs != rhs,
                        BPF_JGT => lhs > rhs,
                        BPF_JGE => lhs >= rhs,
                        BPF_JLT => lhs < rhs,
                        BPF_JLE => lhs <= rhs,
                        BPF_JSET => (lhs & rhs) != 0,
                        BPF_JSGT => (lhs as i32) > (rhs as i32),
                        BPF_JSGE => (lhs as i32) >= (rhs as i32),
                        BPF_JSLT => (lhs as i32) < (rhs as i32),
                        BPF_JSLE => (lhs as i32) <= (rhs as i32),
                        _ => false,
                    }
                };
                if taken {
                    pc = ((pc as isize) + 1 + (insn.off as isize)) as usize;
                } else {
                    pc += 1;
                }
            }
            _ => break,
        }
    }
    regs[0]
}

/// Execute a single non-recursive hop of a verified eBPF program in the reference interpreter.
pub fn interpret_ebpf_single_hop(
    prog: &VerifiedEbpfProgram,
    ctx: &[u8; BPF_STATIC_CTX_SIZE],
    env: &mut BpfExecEnv<'_>,
) -> BpfHopOutcome {
    let mut budget = env.runtime_insn_limit();
    let ret = interpret_ebpf_at(
        prog,
        0,
        [ctx.as_ptr() as usize as u64, 0, 0, 0, 0],
        env,
        &mut budget,
        0,
    );
    env.flush_lookup_writebacks();
    env.into_hop_outcome(ret)
}

/// Execute a verified eBPF program in the reference interpreter (including an
/// `O(1)`-stack trampoline loop for any chained `bpf_tail_call` transfers).
///
/// `ctx` must be at least `BPF_STATIC_CTX_SIZE` (64) bytes long.
pub fn interpret_ebpf(
    prog: &VerifiedEbpfProgram,
    ctx: &[u8; BPF_STATIC_CTX_SIZE],
    env: &mut BpfExecEnv<'_>,
) -> u64 {
    let mut budget = env.runtime_insn_limit();
    let ret = interpret_ebpf_at(
        prog,
        0,
        [ctx.as_ptr() as usize as u64, 0, 0, 0, 0],
        env,
        &mut budget,
        0,
    );
    env.flush_lookup_writebacks();
    env.finish_hop_with_trampoline(ret)
}

// ============================================================================
// Native x86_64 JIT Compiler (System V AMD64 ABI)
// ============================================================================

// Hardware x86_64 register encodings:
const HW_RAX: u8 = 0;
const HW_RCX: u8 = 1;
const HW_RDX: u8 = 2;
const HW_RBX: u8 = 3;
const HW_RSP: u8 = 4;
const HW_RBP: u8 = 5;
const HW_RSI: u8 = 6;
const HW_RDI: u8 = 7;
const HW_R8: u8 = 8;
const HW_R9: u8 = 9;
const HW_R10: u8 = 10;
const HW_R11: u8 = 11;
const HW_R12: u8 = 12;
const HW_R13: u8 = 13;
const HW_R14: u8 = 14;
const HW_R15: u8 = 15;

/// Map BPF register `0..=10` to its x86_64 hardware register.
/// Notice: NO BPF register maps to `RSP(4)` or `R12(12)` (no SIB byte traps).
#[inline]
fn bpf_to_hw(bpf_reg: u8) -> u8 {
    match bpf_reg {
        0 => HW_RAX,
        1 => HW_RDI,
        2 => HW_RSI,
        3 => HW_RDX,
        4 => HW_RCX,
        5 => HW_R8,
        6 => HW_RBX,
        7 => HW_R13,
        8 => HW_R14,
        9 => HW_R15,
        10 => HW_RBP,
        _ => HW_RAX,
    }
}

struct X86Emitter {
    buf: mm::AdmittedVec<u8>,
    thunk_fixups: mm::AdmittedVec<usize>,
    placement_sensitive: bool,
}

impl X86Emitter {
    fn new() -> Self {
        Self {
            buf: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            thunk_fixups: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            placement_sensitive: false,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn emit(&mut self, b: u8) -> Result<(), SyscallError> {
        self.buf.try_push(b).map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    fn emit_slice(&mut self, bytes: &[u8]) -> Result<(), SyscallError> {
        for &b in bytes {
            self.emit(b)?;
        }
        Ok(())
    }

    #[inline]
    fn emit_u32(&mut self, v: u32) -> Result<(), SyscallError> {
        self.emit_slice(&v.to_le_bytes())
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) -> Result<(), SyscallError> {
        self.emit_slice(&v.to_le_bytes())
    }

    #[inline]
    fn patch_i32(&mut self, offset: usize, v: i32) {
        self.buf.as_mut_slice()[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Emit REX prefix. `force` emits `0x40` even when W/R/X/B are all 0 (needed for `sil`/`dil`/`bpl`).
    #[inline]
    fn emit_rex(&mut self, w: bool, reg: u8, rm: u8, force: bool) -> Result<(), SyscallError> {
        let mut rex = 0x40u8;
        if w {
            rex |= 0x08;
        }
        if (reg & 8) != 0 {
            rex |= 0x04;
        }
        if (rm & 8) != 0 {
            rex |= 0x01;
        }
        if rex != 0x40 || force {
            self.emit(rex)?;
        }
        Ok(())
    }

    #[inline]
    fn emit_modrm_reg(&mut self, reg: u8, rm: u8) -> Result<(), SyscallError> {
        self.emit(0xc0 | ((reg & 7) << 3) | (rm & 7))
    }

    /// Emit `[base + disp32]` ModR/M (mod=10, always safe for `rbp`/`r13`).
    #[inline]
    fn emit_modrm_mem32(&mut self, reg: u8, base: u8, disp: i32) -> Result<(), SyscallError> {
        self.emit(0x80 | ((reg & 7) << 3) | (base & 7))?;
        if (base & 7) == 4 {
            self.emit(0x24)?; // SIB for rsp/r12 if ever used
        }
        self.emit_u32(disp as u32)
    }

    fn push(&mut self, reg: u8) -> Result<(), SyscallError> {
        if (reg & 8) != 0 {
            self.emit(0x41)?;
        }
        self.emit(0x50 | (reg & 7))
    }

    fn pop(&mut self, reg: u8) -> Result<(), SyscallError> {
        if (reg & 8) != 0 {
            self.emit(0x41)?;
        }
        self.emit(0x58 | (reg & 7))
    }

    fn mov_rr(&mut self, is_64: bool, dst: u8, src: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, src, dst, false)?;
        self.emit(0x89)?;
        self.emit_modrm_reg(src, dst)
    }

    /// `mov dst, imm64` (full 64-bit immediate)
    fn mov_ri64(&mut self, dst: u8, imm: u64) -> Result<(), SyscallError> {
        self.emit_rex(true, 0, dst, false)?;
        self.emit(0xb8 | (dst & 7))?;
        self.emit_u64(imm)
    }

    /// `mov dst64, sign_ext(imm32)` or `mov dst32, imm32` (zero-extends to 64-bit)
    fn mov_ri32(&mut self, is_64: bool, dst: u8, imm: i32) -> Result<(), SyscallError> {
        if is_64 {
            self.emit_rex(true, 0, dst, false)?;
            self.emit(0xc7)?;
            self.emit_modrm_reg(0, dst)?;
            self.emit_u32(imm as u32)
        } else {
            if (dst & 8) != 0 {
                self.emit(0x41)?;
            }
            self.emit(0xb8 | (dst & 7))?;
            self.emit_u32(imm as u32)
        }
    }

    fn xor_zero(&mut self, dst: u8) -> Result<(), SyscallError> {
        self.emit_rex(false, dst, dst, false)?;
        self.emit(0x31)?;
        self.emit_modrm_reg(dst, dst)
    }

    fn alu_rr(&mut self, is_64: bool, opcode: u8, dst: u8, src: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, src, dst, false)?;
        self.emit(opcode)?;
        self.emit_modrm_reg(src, dst)
    }

    fn alu_ri32(&mut self, is_64: bool, subop: u8, dst: u8, imm: i32) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, dst, false)?;
        self.emit(0x81)?;
        self.emit_modrm_reg(subop, dst)?;
        self.emit_u32(imm as u32)
    }

    fn imul_rr(&mut self, is_64: bool, dst: u8, src: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, dst, src, false)?;
        self.emit_slice(&[0x0f, 0xaf])?;
        self.emit_modrm_reg(dst, src)
    }

    fn imul_rri32(&mut self, is_64: bool, dst: u8, src: u8, imm: i32) -> Result<(), SyscallError> {
        self.emit_rex(is_64, dst, src, false)?;
        self.emit(0x69)?;
        self.emit_modrm_reg(dst, src)?;
        self.emit_u32(imm as u32)
    }

    fn shift_ri8(&mut self, is_64: bool, subop: u8, dst: u8, imm: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, dst, false)?;
        self.emit(0xc1)?;
        self.emit_modrm_reg(subop, dst)?;
        self.emit(imm)
    }

    fn shift_cl(&mut self, is_64: bool, subop: u8, dst: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, dst, false)?;
        self.emit(0xd3)?;
        self.emit_modrm_reg(subop, dst)
    }

    fn neg_r(&mut self, is_64: bool, dst: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, dst, false)?;
        self.emit(0xf7)?;
        self.emit_modrm_reg(3, dst)
    }

    fn test_rr(&mut self, is_64: bool, a: u8, b: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, b, a, false)?;
        self.emit(0x85)?;
        self.emit_modrm_reg(b, a)
    }

    fn test_ri32(&mut self, is_64: bool, dst: u8, imm: i32) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, dst, false)?;
        self.emit(0xf7)?;
        self.emit_modrm_reg(0, dst)?;
        self.emit_u32(imm as u32)
    }

    fn cmp_rr(&mut self, is_64: bool, dst: u8, src: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, src, dst, false)?;
        self.emit(0x39)?;
        self.emit_modrm_reg(src, dst)
    }

    fn cmp_ri32(&mut self, is_64: bool, dst: u8, imm: i32) -> Result<(), SyscallError> {
        self.alu_ri32(is_64, 7, dst, imm)
    }

    fn div_r(&mut self, is_64: bool, divisor: u8) -> Result<(), SyscallError> {
        self.emit_rex(is_64, 0, divisor, false)?;
        self.emit(0xf7)?;
        self.emit_modrm_reg(6, divisor)
    }

    fn jmp_rel32_placeholder(&mut self) -> Result<usize, SyscallError> {
        self.emit(0xe9)?;
        let patch_off = self.len();
        self.emit_u32(0)?;
        Ok(patch_off)
    }

    fn call_rel32_placeholder(&mut self) -> Result<usize, SyscallError> {
        self.emit(0xe8)?;
        let patch_off = self.len();
        self.emit_u32(0)?;
        Ok(patch_off)
    }

    fn call_helper(&mut self, rx_base: Option<u64>, target: u64) -> Result<(), SyscallError> {
        if let Some(base) = rx_base {
            let next_rip = i128::from(base) + self.len() as i128 + 5;
            if let Ok(rel) = i32::try_from(i128::from(target) - next_rip) {
                self.placement_sensitive = true;
                self.emit(0xe8)?;
                return self.emit_slice(&rel.to_le_bytes());
            }
            // A miss near the rel32 boundary may become reachable in another
            // slot. Skip remapping when no RIP in the JIT region could reach it.
            let lowest = i128::from(mm::BPF_JIT_REGION_BASE) + i128::from(i32::MIN);
            let highest = i128::from(mm::BPF_JIT_REGION_END) + i128::from(i32::MAX);
            self.placement_sensitive |= (lowest..=highest).contains(&i128::from(target));
        }
        self.mov_ri64(HW_RAX, target)?;
        let patch = self.call_rel32_placeholder()?;
        self.thunk_fixups
            .try_push(patch)
            .map_err(|_| SyscallError::ENOMEM)
    }

    /// The outer call supplies the helper's return address. The thunk's inner
    /// call feeds the capture loop to the RSB, then replaces only its own
    /// stack slot with RAX. At helper entry RSP is identical to a direct call.
    fn emit_rax_retpoline(&mut self) -> Result<(), SyscallError> {
        self.emit_slice(&[
            0xe8, 7, 0, 0, 0, // call setup
            0xf3, 0x90, // capture: pause
            0x0f, 0xae, 0xe8, // lfence
            0xeb, 0xf9, // jmp capture (-7)
            0x48, 0x89, 0x04, 0x24, // setup: mov [rsp], rax
            0xc3, // ret
        ])
    }

    /// Emit `lea dst64, [rip + disp32]` with a rel32 placeholder for `BPF_PSEUDO_FUNC`.
    fn lea_rip_rel32_placeholder(&mut self, dst: u8) -> Result<usize, SyscallError> {
        self.emit_rex(true, dst, 0, false)?;
        self.emit(0x8d)?;
        self.emit(0x05 | ((dst & 7) << 3))?;
        let patch_off = self.len();
        self.emit_u32(0)?;
        Ok(patch_off)
    }

    fn jcc_rel32_placeholder(&mut self, cc: u8) -> Result<usize, SyscallError> {
        self.emit(0x0f)?;
        self.emit(0x80 | (cc & 0x0f))?;
        let patch_off = self.len();
        self.emit_u32(0)?;
        Ok(patch_off)
    }

    /// Emit `BPF_LDX` load from `[base + off]` into `dst` (zero-extended to 64 bits).
    fn emit_load(
        &mut self,
        size_code: u8,
        dst: u8,
        base: u8,
        off: i16,
    ) -> Result<(), SyscallError> {
        let disp = i32::from(off);
        match size_code {
            BPF_B => {
                // movzx dst32, byte ptr [base + disp32]
                self.emit_rex(false, dst, base, false)?;
                self.emit_slice(&[0x0f, 0xb6])?;
                self.emit_modrm_mem32(dst, base, disp)
            }
            BPF_H => {
                // movzx dst32, word ptr [base + disp32]
                self.emit_rex(false, dst, base, false)?;
                self.emit_slice(&[0x0f, 0xb7])?;
                self.emit_modrm_mem32(dst, base, disp)
            }
            BPF_W => {
                // mov dst32, dword ptr [base + disp32]
                self.emit_rex(false, dst, base, false)?;
                self.emit(0x8b)?;
                self.emit_modrm_mem32(dst, base, disp)
            }
            BPF_DW => {
                // mov dst64, qword ptr [base + disp32]
                self.emit_rex(true, dst, base, false)?;
                self.emit(0x8b)?;
                self.emit_modrm_mem32(dst, base, disp)
            }
            _ => Err(SyscallError::EINVAL),
        }
    }

    /// Emit `BPF_STX` store from `src` into `[base + off]`.
    fn emit_store_reg(
        &mut self,
        size_code: u8,
        base: u8,
        off: i16,
        src: u8,
    ) -> Result<(), SyscallError> {
        let disp = i32::from(off);
        match size_code {
            BPF_B => {
                // Force REX so rdi/rsi/rbp/rbx encode dil/sil/bpl/bl instead of bh/dh/ch.
                self.emit_rex(false, src, base, true)?;
                self.emit(0x88)?;
                self.emit_modrm_mem32(src, base, disp)
            }
            BPF_H => {
                self.emit(0x66)?;
                self.emit_rex(false, src, base, false)?;
                self.emit(0x89)?;
                self.emit_modrm_mem32(src, base, disp)
            }
            BPF_W => {
                self.emit_rex(false, src, base, false)?;
                self.emit(0x89)?;
                self.emit_modrm_mem32(src, base, disp)
            }
            BPF_DW => {
                self.emit_rex(true, src, base, false)?;
                self.emit(0x89)?;
                self.emit_modrm_mem32(src, base, disp)
            }
            _ => Err(SyscallError::EINVAL),
        }
    }

    /// Emit `BPF_ST` store of immediate into `[base + off]`.
    fn emit_store_imm(
        &mut self,
        size_code: u8,
        base: u8,
        off: i16,
        imm: i32,
    ) -> Result<(), SyscallError> {
        let disp = i32::from(off);
        match size_code {
            BPF_B => {
                self.emit_rex(false, 0, base, false)?;
                self.emit(0xc6)?;
                self.emit_modrm_mem32(0, base, disp)?;
                self.emit(imm as u8)
            }
            BPF_H => {
                self.emit(0x66)?;
                self.emit_rex(false, 0, base, false)?;
                self.emit(0xc7)?;
                self.emit_modrm_mem32(0, base, disp)?;
                self.emit_slice(&(imm as u16).to_le_bytes())
            }
            BPF_W => {
                self.emit_rex(false, 0, base, false)?;
                self.emit(0xc7)?;
                self.emit_modrm_mem32(0, base, disp)?;
                self.emit_u32(imm as u32)
            }
            BPF_DW => {
                // `mov qword ptr [base + disp32], sign_ext(imm32)`
                self.emit_rex(true, 0, base, false)?;
                self.emit(0xc7)?;
                self.emit_modrm_mem32(0, base, disp)?;
                self.emit_u32(imm as u32)
            }
            _ => Err(SyscallError::EINVAL),
        }
    }
}

/// Compile a verified eBPF program (including bounded loops, `BPF_PSEUDO_CALL`
/// subprograms, `BPF_PSEUDO_FUNC` / `bpf_loop` callbacks, and `bpf_tail_call`)
/// into raw System V AMD64 x86_64 machine code.
///
/// Generated main function signature:
/// `extern "C" fn(ctx_ptr: *const u8, env_ptr: *mut ()) -> u64`
/// Generated helper subprogram signature (`subprog_idx > 0`):
/// `extern "C" fn(r1: u64, r2: u64, r3: u64, r4: u64, r5: u64, env_ptr: *mut ()) -> u64`
pub fn jit_compile_x86_64(prog: &VerifiedEbpfProgram) -> Result<mm::AdmittedVec<u8>, SyscallError> {
    // Raw output can be copied anywhere. Its heap address is never an RX base.
    Ok(jit_compile_x86_64_at(prog, None)?.0)
}

/// Compile for a proposed RX address. The flag indicates that placement can
/// affect helper calls and must be checked against the actual mapping.
fn jit_compile_x86_64_at(
    prog: &VerifiedEbpfProgram,
    rx_base: Option<u64>,
) -> Result<(mm::AdmittedVec<u8>, bool), SyscallError> {
    let insns = prog.insns.as_slice();
    let subprog_starts = prog.subprog_starts.as_slice();
    if subprog_starts.is_empty() || subprog_starts[0] != 0 {
        return Err(SyscallError::EINVAL);
    }

    // A single forward-only subprogram cannot exceed the smaller budget.
    // Otherwise meter every dynamic instruction, including calls and exits.
    let meter = subprog_starts.len() > 1
        || insns.len() > BPF_IRQ_RUNTIME_INSNS.min(BPF_MAX_RUNTIME_INSNS)
        || insns
            .iter()
            .any(|insn| matches!(insn.code & 0x07, BPF_JMP | BPF_JMP32) && insn.off < 0);
    let mut e = X86Emitter::new();
    let mut insn_offsets: mm::AdmittedVec<Option<usize>> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    insn_offsets
        .try_reserve(insns.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for _ in 0..insns.len() {
        insn_offsets
            .try_push(None)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    let mut subprog_entry_offsets: mm::AdmittedVec<usize> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    subprog_entry_offsets
        .try_reserve(subprog_starts.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut fixups: mm::AdmittedVec<(usize, usize)> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut subprog_fixups: mm::AdmittedVec<(usize, usize)> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut exit_fixups: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);

    // Emit each subprogram `[sub_start .. sub_end)` with its own prologue so
    // `BPF_PSEUDO_CALL` and `BPF_PSEUDO_FUNC` target the prologue while loops inside
    // the subprogram target `insn_offsets[pc]` (strictly after the prologue).
    for (sub_idx, &sub_start) in subprog_starts.iter().enumerate() {
        let sub_end = subprog_starts
            .get(sub_idx + 1)
            .copied()
            .unwrap_or(insns.len());
        subprog_entry_offsets
            .try_push(e.len())
            .map_err(|_| SyscallError::ENOMEM)?;

        // ---- Subprogram Prologue ----
        // Entry: rsp % 16 == 8.
        e.push(HW_RBP)?; // rsp % 16 == 0
        e.mov_rr(true, HW_RBP, HW_RSP)?; // rbp = top of 512-byte BPF stack (BPF R10)
        e.alu_ri32(true, 5, HW_RSP, BPF_STACK_SIZE as i32)?; // sub rsp, 512
        e.push(HW_RBX)?;
        e.push(HW_R12)?;
        e.push(HW_R13)?;
        e.push(HW_R14)?;
        e.push(HW_R15)?;
        e.alu_ri32(true, 5, HW_RSP, 8)?; // rsp % 16 == 0

        if sub_idx == 0 {
            // Main entry: rdi = ctx_ptr, rsi = env_ptr.
            e.mov_rr(true, HW_R10, HW_RDI)?;
            e.mov_rr(true, HW_R12, HW_RSI)?;
            // Zero 512-byte stack: lea rdi, [rbp - 512]; xor eax, eax; mov ecx, 64; cld; rep stosq
            e.emit_rex(true, HW_RDI, HW_RBP, false)?;
            e.emit(0x8d)?;
            e.emit_modrm_mem32(HW_RDI, HW_RBP, -(BPF_STACK_SIZE as i32))?;
            e.xor_zero(HW_RAX)?;
            e.mov_ri32(false, HW_RCX, (BPF_STACK_SIZE / 8) as i32)?;
            e.emit_slice(&[0xfc, 0xf3, 0x48, 0xab])?;
            // Initialize BPF R1 = ctx_ptr, zero R0/R2..R9.
            e.mov_rr(true, HW_RDI, HW_R10)?;
            e.xor_zero(HW_RAX)?;
            e.xor_zero(HW_RSI)?;
            e.xor_zero(HW_RDX)?;
            e.xor_zero(HW_RCX)?;
            e.xor_zero(HW_R8)?;
            e.xor_zero(HW_RBX)?;
            e.xor_zero(HW_R13)?;
            e.xor_zero(HW_R14)?;
            e.xor_zero(HW_R15)?;
        } else {
            // Helper subprogram entry: rdi=R1, rsi=R2, rdx=R3, rcx=R4, r8=R5, r9=env_ptr.
            e.mov_rr(true, HW_R12, HW_R9)?;
            // Preserve R1..R5 around stack zeroing (which clobbers rdi, rcx, rax).
            e.push(HW_RDI)?;
            e.push(HW_RSI)?;
            e.push(HW_RDX)?;
            e.push(HW_RCX)?;
            e.push(HW_R8)?;
            e.alu_ri32(true, 5, HW_RSP, 8)?;
            e.emit_rex(true, HW_RDI, HW_RBP, false)?;
            e.emit(0x8d)?;
            e.emit_modrm_mem32(HW_RDI, HW_RBP, -(BPF_STACK_SIZE as i32))?;
            e.xor_zero(HW_RAX)?;
            e.mov_ri32(false, HW_RCX, (BPF_STACK_SIZE / 8) as i32)?;
            e.emit_slice(&[0xfc, 0xf3, 0x48, 0xab])?;
            e.alu_ri32(true, 0, HW_RSP, 8)?;
            e.pop(HW_R8)?;
            e.pop(HW_RCX)?;
            e.pop(HW_RDX)?;
            e.pop(HW_RSI)?;
            e.pop(HW_RDI)?;
            // Zero callee-saved BPF R6..R9 (rax is already 0).
            e.xor_zero(HW_RBX)?;
            e.xor_zero(HW_R13)?;
            e.xor_zero(HW_R14)?;
            e.xor_zero(HW_R15)?;
        }

        // ---- Instruction Translation for `[sub_start .. sub_end)` ----
        let mut i = sub_start;
        while i < sub_end {
            insn_offsets.as_mut_slice()[i] = Some(e.len());
            if meter {
                // dec qword ptr [r12 + disp8]; js epilogue. R12 is the same
                // environment across calls. Back edges land on the charge,
                // LD_IMM64 is charged once, and an exhausted caller also
                // unwinds before executing its next instruction. At most
                // BPF_MAX_CALL_FRAMES decrements can run below zero.
                const DISP: usize = core::mem::offset_of!(BpfExecEnv<'_>, jit_remaining_insns);
                const _: () = assert!(DISP <= i8::MAX as usize);
                e.emit_slice(&[0x49, 0xff, 0x4c, 0x24, DISP as u8])?;
                let exhausted = e.jcc_rel32_placeholder(0x8)?;
                exit_fixups
                    .try_push(exhausted)
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            let insn = insns[i];
            let class = insn.code & 0x07;
            let op = insn.code & 0xf0;
            let src_mode = insn.code & 0x08;
            let dst = bpf_to_hw(insn.dst_reg);
            let src = bpf_to_hw(insn.src_reg);

            match class {
                BPF_LD => {
                    if insn.code != (BPF_LD | BPF_DW | BPF_IMM) || i + 1 >= sub_end {
                        return Err(SyscallError::EINVAL);
                    }
                    if insn.src_reg == BPF_PSEUDO_FUNC {
                        let target_pc = insn.imm as usize;
                        let target_sub = subprog_starts
                            .binary_search(&target_pc)
                            .map_err(|_| SyscallError::EINVAL)?;
                        let patch = e.lea_rip_rel32_placeholder(dst)?;
                        subprog_fixups
                            .try_push((patch, target_sub))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    } else {
                        let lo = insn.imm as u32 as u64;
                        let hi = insns[i + 1].imm as u32 as u64;
                        e.mov_ri64(dst, lo | (hi << 32))?;
                    }
                    i += 2;
                    continue;
                }
                BPF_LDX => {
                    e.emit_load(insn.code & 0x18, dst, src, insn.off)?;
                }
                BPF_ST => {
                    e.emit_store_imm(insn.code & 0x18, dst, insn.off, insn.imm)?;
                }
                BPF_STX => {
                    e.emit_store_reg(insn.code & 0x18, dst, insn.off, src)?;
                }
                BPF_ALU | BPF_ALU64 => {
                    let is_64 = class == BPF_ALU64;
                    match op {
                        BPF_MOV => {
                            if src_mode == BPF_X {
                                e.mov_rr(is_64, dst, src)?;
                            } else {
                                e.mov_ri32(is_64, dst, insn.imm)?;
                            }
                        }
                        BPF_ADD => {
                            if src_mode == BPF_X {
                                e.alu_rr(is_64, 0x01, dst, src)?;
                            } else {
                                e.alu_ri32(is_64, 0, dst, insn.imm)?;
                            }
                        }
                        BPF_SUB => {
                            if src_mode == BPF_X {
                                e.alu_rr(is_64, 0x29, dst, src)?;
                            } else {
                                e.alu_ri32(is_64, 5, dst, insn.imm)?;
                            }
                        }
                        BPF_OR => {
                            if src_mode == BPF_X {
                                e.alu_rr(is_64, 0x09, dst, src)?;
                            } else {
                                e.alu_ri32(is_64, 1, dst, insn.imm)?;
                            }
                        }
                        BPF_AND => {
                            if src_mode == BPF_X {
                                e.alu_rr(is_64, 0x21, dst, src)?;
                            } else {
                                e.alu_ri32(is_64, 4, dst, insn.imm)?;
                            }
                        }
                        BPF_XOR => {
                            if src_mode == BPF_X {
                                e.alu_rr(is_64, 0x31, dst, src)?;
                            } else {
                                e.alu_ri32(is_64, 6, dst, insn.imm)?;
                            }
                        }
                        BPF_MUL => {
                            if src_mode == BPF_X {
                                e.imul_rr(is_64, dst, src)?;
                            } else {
                                e.imul_rri32(is_64, dst, dst, insn.imm)?;
                            }
                        }
                        BPF_NEG => {
                            e.neg_r(is_64, dst)?;
                        }
                        BPF_LSH | BPF_RSH | BPF_ARSH => {
                            let subop = match op {
                                BPF_LSH => 4,
                                BPF_RSH => 5,
                                BPF_ARSH => 7,
                                _ => unreachable!(),
                            };
                            if src_mode == BPF_K {
                                e.shift_ri8(is_64, subop, dst, insn.imm as u8)?;
                            } else {
                                e.mov_rr(is_64, HW_R11, dst)?;
                                e.mov_rr(true, HW_R10, HW_RCX)?;
                                e.mov_rr(true, HW_RCX, src)?;
                                e.shift_cl(is_64, subop, HW_R11)?;
                                e.mov_rr(true, HW_RCX, HW_R10)?;
                                e.mov_rr(is_64, dst, HW_R11)?;
                            }
                        }
                        BPF_DIV | BPF_MOD => {
                            if src_mode == BPF_X {
                                e.mov_rr(is_64, HW_R11, src)?;
                            } else {
                                e.mov_ri32(is_64, HW_R11, insn.imm)?;
                            }
                            e.test_rr(is_64, HW_R11, HW_R11)?;
                            let jnz_ok = e.jcc_rel32_placeholder(0x5)?;
                            e.xor_zero(dst)?;
                            let jmp_done = e.jmp_rel32_placeholder()?;
                            let non_zero_off = e.len();
                            e.patch_i32(jnz_ok, (non_zero_off as i64 - (jnz_ok as i64 + 4)) as i32);
                            e.mov_rr(true, HW_R10, HW_RAX)?;
                            e.mov_rr(true, HW_R9, HW_RDX)?;
                            e.mov_rr(is_64, HW_RAX, dst)?;
                            e.xor_zero(HW_RDX)?;
                            e.div_r(is_64, HW_R11)?;
                            if op == BPF_DIV {
                                e.mov_rr(is_64, HW_R11, HW_RAX)?;
                            } else {
                                e.mov_rr(is_64, HW_R11, HW_RDX)?;
                            }
                            e.mov_rr(true, HW_RAX, HW_R10)?;
                            e.mov_rr(true, HW_RDX, HW_R9)?;
                            e.mov_rr(is_64, dst, HW_R11)?;
                            let done_off = e.len();
                            e.patch_i32(jmp_done, (done_off as i64 - (jmp_done as i64 + 4)) as i32);
                        }
                        BPF_END => {
                            if src_mode == BPF_TO_BE {
                                match insn.imm {
                                    16 => {
                                        e.emit(0x66)?;
                                        e.emit_rex(false, 0, dst, false)?;
                                        e.emit(0xc1)?;
                                        e.emit_modrm_reg(0, dst)?;
                                        e.emit(8)?;
                                        e.emit_rex(false, dst, dst, false)?;
                                        e.emit_slice(&[0x0f, 0xb7])?;
                                        e.emit_modrm_reg(dst, dst)?;
                                    }
                                    32 => {
                                        e.emit_rex(false, 0, dst, false)?;
                                        e.emit(0x0f)?;
                                        e.emit(0xc8 | (dst & 7))?;
                                    }
                                    64 => {
                                        e.emit_rex(true, 0, dst, false)?;
                                        e.emit(0x0f)?;
                                        e.emit(0xc8 | (dst & 7))?;
                                    }
                                    _ => return Err(SyscallError::EINVAL),
                                }
                            } else {
                                match insn.imm {
                                    16 => {
                                        e.emit_rex(false, dst, dst, false)?;
                                        e.emit_slice(&[0x0f, 0xb7])?;
                                        e.emit_modrm_reg(dst, dst)?;
                                    }
                                    32 => {
                                        e.mov_rr(false, dst, dst)?;
                                    }
                                    64 => {}
                                    _ => return Err(SyscallError::EINVAL),
                                }
                            }
                        }
                        _ => return Err(SyscallError::EINVAL),
                    }
                }
                BPF_JMP | BPF_JMP32 => {
                    let is_64 = class == BPF_JMP;
                    match op {
                        BPF_EXIT => {
                            let patch = e.jmp_rel32_placeholder()?;
                            exit_fixups
                                .try_push(patch)
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        BPF_CALL => {
                            if insn.src_reg == BPF_PSEUDO_CALL {
                                let target_pc = (i as isize)
                                    .checked_add(1)
                                    .and_then(|v| v.checked_add(insn.imm as isize))
                                    .filter(|&t| t > 0 && (t as usize) < insns.len())
                                    .ok_or(SyscallError::EINVAL)?
                                    as usize;
                                let target_sub = subprog_starts
                                    .binary_search(&target_pc)
                                    .map_err(|_| SyscallError::EINVAL)?;
                                e.mov_rr(true, HW_R9, HW_R12)?;
                                let patch = e.call_rel32_placeholder()?;
                                subprog_fixups
                                    .try_push((patch, target_sub))
                                    .map_err(|_| SyscallError::ENOMEM)?;
                                if prog.has_tail_call {
                                    e.emit_load(BPF_DW, HW_R11, HW_R12, 0)?;
                                    e.test_rr(true, HW_R11, HW_R11)?;
                                    let jz_skip = e.jcc_rel32_placeholder(0x4)?;
                                    e.emit_load(BPF_DW, HW_RAX, HW_R12, 8)?;
                                    let jmp_exit = e.jmp_rel32_placeholder()?;
                                    exit_fixups
                                        .try_push(jmp_exit)
                                        .map_err(|_| SyscallError::ENOMEM)?;
                                    let skip_off = e.len();
                                    e.patch_i32(
                                        jz_skip,
                                        (skip_off as i64 - (jz_skip as i64 + 4)) as i32,
                                    );
                                }
                            } else {
                                let fn_addr =
                                    helper_fn_address(insn.imm).ok_or(SyscallError::EACCES)?;
                                e.mov_rr(true, HW_R9, HW_R12)?;
                                e.call_helper(rx_base, fn_addr)?;
                                if insn.imm == BPF_FUNC_TAIL_CALL
                                    || (insn.imm == BPF_FUNC_LOOP && prog.has_tail_call)
                                {
                                    // If tail call succeeded (`env.tail_active != 0`), unwind immediately.
                                    e.emit_load(BPF_DW, HW_R11, HW_R12, 0)?;
                                    e.test_rr(true, HW_R11, HW_R11)?;
                                    let jz_skip = e.jcc_rel32_placeholder(0x4)?;
                                    e.emit_load(BPF_DW, HW_RAX, HW_R12, 8)?;
                                    let jmp_exit = e.jmp_rel32_placeholder()?;
                                    exit_fixups
                                        .try_push(jmp_exit)
                                        .map_err(|_| SyscallError::ENOMEM)?;
                                    let skip_off = e.len();
                                    e.patch_i32(
                                        jz_skip,
                                        (skip_off as i64 - (jz_skip as i64 + 4)) as i32,
                                    );
                                }
                            }
                        }
                        BPF_JA => {
                            let target = (i as isize)
                                .checked_add(1)
                                .and_then(|next| next.checked_add(insn.off as isize))
                                .filter(|&t| t >= sub_start as isize && (t as usize) < sub_end)
                                .ok_or(SyscallError::EINVAL)?
                                as usize;
                            let patch = e.jmp_rel32_placeholder()?;
                            fixups
                                .try_push((patch, target))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        BPF_JSET => {
                            if src_mode == BPF_X {
                                e.test_rr(is_64, dst, src)?;
                            } else {
                                e.test_ri32(is_64, dst, insn.imm)?;
                            }
                            let target = (i as isize)
                                .checked_add(1)
                                .and_then(|next| next.checked_add(insn.off as isize))
                                .filter(|&t| t >= sub_start as isize && (t as usize) < sub_end)
                                .ok_or(SyscallError::EINVAL)?
                                as usize;
                            let patch = e.jcc_rel32_placeholder(0x5)?; // jnz
                            fixups
                                .try_push((patch, target))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        BPF_JEQ | BPF_JNE | BPF_JGT | BPF_JGE | BPF_JLT | BPF_JLE | BPF_JSGT
                        | BPF_JSGE | BPF_JSLT | BPF_JSLE => {
                            if src_mode == BPF_X {
                                e.cmp_rr(is_64, dst, src)?;
                            } else {
                                e.cmp_ri32(is_64, dst, insn.imm)?;
                            }
                            let cc = match op {
                                BPF_JEQ => 0x4,  // je
                                BPF_JNE => 0x5,  // jne
                                BPF_JGT => 0x7,  // ja
                                BPF_JGE => 0x3,  // jae
                                BPF_JLT => 0x2,  // jb
                                BPF_JLE => 0x6,  // jbe
                                BPF_JSGT => 0xf, // jg
                                BPF_JSGE => 0xd, // jge
                                BPF_JSLT => 0xc, // jl
                                BPF_JSLE => 0xe, // jle
                                _ => unreachable!(),
                            };
                            let target = (i as isize)
                                .checked_add(1)
                                .and_then(|next| next.checked_add(insn.off as isize))
                                .filter(|&t| t >= sub_start as isize && (t as usize) < sub_end)
                                .ok_or(SyscallError::EINVAL)?
                                as usize;
                            let patch = e.jcc_rel32_placeholder(cc)?;
                            fixups
                                .try_push((patch, target))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                        _ => return Err(SyscallError::EINVAL),
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            }

            i += 1;
        }
    }

    // Verified subprograms cannot fall through. EXIT fixups skip the thunk.
    if !e.thunk_fixups.is_empty() {
        let thunk = e.len();
        e.emit_rax_retpoline()?;
        while let Some(patch) = e.thunk_fixups.pop() {
            let rel = i32::try_from(thunk - (patch + 4)).map_err(|_| SyscallError::E2BIG)?;
            e.patch_i32(patch, rel);
        }
    }

    // ---- Shared Epilogue (identical frame layout across main & all subprograms) ----
    let epilogue_off = e.len();
    e.alu_ri32(true, 0, HW_RSP, 8)?; // add rsp, 8
    e.pop(HW_R15)?;
    e.pop(HW_R14)?;
    e.pop(HW_R13)?;
    e.pop(HW_R12)?;
    e.pop(HW_RBX)?;
    // leave; ret (restores rsp = rbp; pops rbp; returns rax)
    e.emit_slice(&[0xc9, 0xc3])?;

    // ---- Patch all relative intra-subprogram branch targets ----
    for &(patch_off, target_insn) in fixups.as_slice() {
        let target_byte = insn_offsets
            .as_slice()
            .get(target_insn)
            .copied()
            .flatten()
            .ok_or(SyscallError::EINVAL)?;
        let rel = (target_byte as i64) - (patch_off as i64 + 4);
        let rel32 = i32::try_from(rel).map_err(|_| SyscallError::E2BIG)?;
        e.patch_i32(patch_off, rel32);
    }
    // ---- Patch all subprogram call & BPF_PSEUDO_FUNC lea targets ----
    for &(patch_off, target_sub) in subprog_fixups.as_slice() {
        let target_byte = subprog_entry_offsets
            .as_slice()
            .get(target_sub)
            .copied()
            .ok_or(SyscallError::EINVAL)?;
        let rel = (target_byte as i64) - (patch_off as i64 + 4);
        let rel32 = i32::try_from(rel).map_err(|_| SyscallError::E2BIG)?;
        e.patch_i32(patch_off, rel32);
    }
    for &patch_off in exit_fixups.as_slice() {
        let rel = (epilogue_off as i64) - (patch_off as i64 + 4);
        let rel32 = i32::try_from(rel).map_err(|_| SyscallError::E2BIG)?;
        e.patch_i32(patch_off, rel32);
    }

    Ok((e.buf, e.placement_sensitive))
}

// ============================================================================
// Sealed Executable JIT Image
// ============================================================================

/// # Safety
/// `addr` must remain a sealed executable mapping of a verified JIT entry
/// compiled for this environment and its bound maps throughout the call.
unsafe fn run_jit_hop(addr: u64, ctx: &[u8; BPF_STATIC_CTX_SIZE], env: &mut BpfExecEnv<'_>) -> u64 {
    env.jit_remaining_insns = env.runtime_insn_limit() as i64;
    type JitEntryFn = unsafe extern "C" fn(*const u8, *mut ()) -> u64;
    // SAFETY: The caller guarantees the entry ABI and mapping lifetime. The
    // context and exclusive environment remain valid until all frames unwind.
    let retval = unsafe {
        let entry: JitEntryFn = core::mem::transmute(addr as usize);
        entry(ctx.as_ptr(), env as *mut BpfExecEnv<'_> as *mut ())
    };
    env.flush_lookup_writebacks();
    retval
}

/// A verified eBPF program compiled into a W^X-sealed native x86_64 RX mapping.
pub struct BpfJitImage {
    region: mm::KernelJitExecRegion,
}

impl BpfJitImage {
    /// Compile `prog` and seal the emitted x86_64 machine code into `mm::BPF_JIT_REGION`.
    pub fn compile_and_seal(prog: &VerifiedEbpfProgram) -> Result<Self, SyscallError> {
        // The first-fit mapper selects the RX slot only after copying the bytes.
        // Never publish a direct call at the wrong base or write to sealed code.
        // Retry at the observed slot, then use relocatable code if it moves again.
        let mut base = mm::BPF_JIT_REGION_BASE;
        for _ in 0..2 {
            let (code, placement_sensitive) = jit_compile_x86_64_at(prog, Some(base))?;
            let region = mm::map_bpf_jit_code(code.as_slice()).map_err(|_| SyscallError::ENOMEM)?;
            if !placement_sensitive || region.entry_addr() == base {
                return Ok(Self { region });
            }
            base = region.entry_addr();
        }
        let code = jit_compile_x86_64(prog)?;
        let region = mm::map_bpf_jit_code(code.as_slice()).map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self { region })
    }

    #[inline]
    pub fn jited_len(&self) -> u32 {
        self.region.code_len() as u32
    }

    /// Execute a single non-recursive hop of the sealed native x86_64 JIT image.
    pub fn execute_single_hop(
        &self,
        ctx: &[u8; BPF_STATIC_CTX_SIZE],
        env: &mut BpfExecEnv<'_>,
    ) -> BpfHopOutcome {
        // SAFETY: The image owns the sealed RX mapping for this entire call.
        let retval = unsafe { run_jit_hop(self.region.entry_addr(), ctx, env) };
        env.into_hop_outcome(retval)
    }

    /// Execute the sealed native x86_64 JIT image against `ctx` and `env`
    /// (including an `O(1)`-stack trampoline loop for any chained `bpf_tail_call` transfers).
    pub fn execute(&self, ctx: &[u8; BPF_STATIC_CTX_SIZE], env: &mut BpfExecEnv<'_>) -> u64 {
        // SAFETY: The image owns the sealed RX mapping for this entire call.
        let retval = unsafe { run_jit_hop(self.region.entry_addr(), ctx, env) };
        env.finish_hop_with_trampoline(retval)
    }
}

// ============================================================================
// Hosted Unit Tests
// ============================================================================

/// Maximum classic BPF (`struct sock_filter`) instructions accepted by `SO_ATTACH_FILTER`.
pub const CBPF_MAX_INSNS: usize = 512;

#[inline]
fn encode_ebpf_insn(code: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0] = code;
    out[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
    out[2..4].copy_from_slice(&off.to_le_bytes());
    out[4..8].copy_from_slice(&imm.to_le_bytes());
    out
}

/// Translate classic Linux socket BPF (`struct sock_filter`: `{ code: u16, jt: u8, jf: u8, k: u32 }`)
/// into verified eBPF bytecode operating on the 64-byte packet context (`0..4 = len`, `16..64 = pkt[0..48]`).
///
/// Register convention:
/// - `R6`: saved context pointer (`R1`)
/// - `R0`: classic accumulator `A`
/// - `R7`: classic index register `X`
pub fn translate_cbpf_to_ebpf(
    raw_cbpf: &[[u8; 8]],
) -> Result<mm::AdmittedVec<[u8; 8]>, SyscallError> {
    if raw_cbpf.is_empty() || raw_cbpf.len() > CBPF_MAX_INSNS {
        return Err(SyscallError::EINVAL);
    }

    // First pass: validate every classic BPF instruction (even unreachable ones,
    // matching Linux `bpf_check_classic`) and mark forward-reachable instructions
    // so dead trailing instructions (e.g. systemd/libudev fallback `RET`) are
    // pruned before eBPF translation without weakening the eBPF verifier's
    // unreachable-instruction rejection.
    let mut cbpf_reachable =
        mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, raw_cbpf.len())
            .map_err(|_| SyscallError::ENOMEM)?;
    cbpf_reachable.as_mut_slice()[0] = 1;

    let mut emit_counts: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    emit_counts
        .try_reserve(raw_cbpf.len())
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut has_abs_load = false;
    for (idx, raw) in raw_cbpf.iter().enumerate() {
        let code = u16::from_ne_bytes([raw[0], raw[1]]);
        let jt = raw[2] as usize;
        let jf = raw[3] as usize;
        let k = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let is_reach = cbpf_reachable.as_slice()[idx] != 0;
        let emit_cnt = match code {
            // LD/LDX immediate or LEN, MISC TAX/TXA
            0x00 | 0x01 | 0x80 | 0x81 | 0x07 | 0x87 => {
                if idx + 1 >= raw_cbpf.len() {
                    return Err(SyscallError::EINVAL);
                }
                if is_reach {
                    cbpf_reachable.as_mut_slice()[idx + 1] = 1;
                }
                1
            }
            // LD ABS byte (pkt.len bounds check + load)
            0x30 => {
                if k >= 48 || idx + 1 >= raw_cbpf.len() {
                    return Err(SyscallError::EINVAL);
                }
                if is_reach {
                    has_abs_load = true;
                    cbpf_reachable.as_mut_slice()[idx + 1] = 1;
                }
                3
            }
            // LD ABS half/word (pkt.len bounds check + load + big-endian byte swap)
            0x28 => {
                if k > 46 || idx + 1 >= raw_cbpf.len() {
                    return Err(SyscallError::EINVAL);
                }
                if is_reach {
                    has_abs_load = true;
                    cbpf_reachable.as_mut_slice()[idx + 1] = 1;
                }
                4
            }
            0x20 => {
                if k > 44 || idx + 1 >= raw_cbpf.len() {
                    return Err(SyscallError::EINVAL);
                }
                if is_reach {
                    has_abs_load = true;
                    cbpf_reachable.as_mut_slice()[idx + 1] = 1;
                }
                4
            }
            // ALU_K / ALU_X (ADD, SUB, MUL, DIV, OR, AND, LSH, RSH, XOR, MOD)
            0x04 | 0x14 | 0x24 | 0x34 | 0x44 | 0x54 | 0x64 | 0x74 | 0x94 | 0xa4 | 0x0c | 0x1c
            | 0x2c | 0x3c | 0x4c | 0x5c | 0x6c | 0x7c | 0x9c | 0xac => {
                if idx + 1 >= raw_cbpf.len() {
                    return Err(SyscallError::EINVAL);
                }
                if matches!(code, 0x64 | 0x74) && k >= 32 {
                    return Err(SyscallError::EACCES);
                }
                if matches!(code, 0x34 | 0x94) && k == 0 {
                    return Err(SyscallError::EINVAL);
                }
                if is_reach {
                    cbpf_reachable.as_mut_slice()[idx + 1] = 1;
                }
                1
            }
            // JMP JA
            0x05 => {
                let target = idx.checked_add(1).and_then(|v| v.checked_add(k as usize));
                let Some(t) = target.filter(|&t| t < raw_cbpf.len()) else {
                    return Err(SyscallError::EINVAL);
                };
                if is_reach {
                    cbpf_reachable.as_mut_slice()[t] = 1;
                }
                1
            }
            // Conditional JMP (JEQ/JGT/JGE/JSET with K or X)
            0x15 | 0x25 | 0x35 | 0x45 | 0x1d | 0x2d | 0x3d | 0x4d => {
                let t_true = idx.checked_add(1).and_then(|v| v.checked_add(jt));
                let t_false = idx.checked_add(1).and_then(|v| v.checked_add(jf));
                let (Some(tt), Some(tf)) = (
                    t_true.filter(|&t| t < raw_cbpf.len()),
                    t_false.filter(|&t| t < raw_cbpf.len()),
                ) else {
                    return Err(SyscallError::EINVAL);
                };
                if is_reach {
                    cbpf_reachable.as_mut_slice()[tt] = 1;
                    cbpf_reachable.as_mut_slice()[tf] = 1;
                }
                if jf > 0 {
                    2
                } else {
                    1
                }
            }
            // RET K (mov r0, k; exit)
            0x06 => 2,
            // RET A (exit)
            0x16 => 1,
            _ => return Err(SyscallError::EINVAL),
        };
        emit_counts
            .try_push(if is_reach { emit_cnt } else { 0 })
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let mut starts: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    starts
        .try_reserve(raw_cbpf.len() + 1)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut cursor: usize = 3; // Prologue: R6=R1, R0=0, R7=0
    for &cnt in emit_counts.as_slice() {
        starts.try_push(cursor).map_err(|_| SyscallError::ENOMEM)?;
        cursor = cursor.checked_add(cnt).ok_or(SyscallError::EINVAL)?;
        if cursor > BPF_MAX_INSNS {
            return Err(SyscallError::EINVAL);
        }
    }
    starts.try_push(cursor).map_err(|_| SyscallError::ENOMEM)?;
    let ret_zero_pc = cursor;
    let total_insns = if has_abs_load {
        cursor.checked_add(2).ok_or(SyscallError::EINVAL)?
    } else {
        cursor
    };
    if total_insns > BPF_MAX_INSNS {
        return Err(SyscallError::EINVAL);
    }

    // Second pass: emit eBPF instructions with resolved forward jump offsets.
    let mut out: mm::AdmittedVec<[u8; 8]> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    out.try_reserve(total_insns)
        .map_err(|_| SyscallError::ENOMEM)?;
    // Prologue: R6 = R1; R0 = 0; R7 = 0
    out.try_push(encode_ebpf_insn(BPF_ALU64 | BPF_MOV | BPF_X, 6, 1, 0, 0))
        .map_err(|_| SyscallError::ENOMEM)?;
    out.try_push(encode_ebpf_insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0))
        .map_err(|_| SyscallError::ENOMEM)?;
    out.try_push(encode_ebpf_insn(BPF_ALU64 | BPF_MOV | BPF_K, 7, 0, 0, 0))
        .map_err(|_| SyscallError::ENOMEM)?;

    for (idx, raw) in raw_cbpf.iter().enumerate() {
        if cbpf_reachable.as_slice()[idx] == 0 {
            continue;
        }
        let code = u16::from_ne_bytes([raw[0], raw[1]]);
        let jt = raw[2] as usize;
        let jf = raw[3] as usize;
        let k = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let k_i32 = k as i32;
        match code {
            0x00 => out
                .try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_K, 0, 0, 0, k_i32))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x01 => out
                .try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_K, 7, 0, 0, k_i32))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x80 => out
                .try_push(encode_ebpf_insn(BPF_LDX | BPF_MEM | BPF_W, 0, 6, 0, 0))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x81 => out
                .try_push(encode_ebpf_insn(BPF_LDX | BPF_MEM | BPF_W, 7, 6, 0, 0))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x07 => out
                .try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_X, 7, 0, 0, 0))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x87 => out
                .try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_X, 0, 7, 0, 0))
                .map_err(|_| SyscallError::ENOMEM)?,
            0x30 => {
                // Classic BPF LD ABS B aborts with verdict 0 if k + 1 > pkt.len().
                out.try_push(encode_ebpf_insn(BPF_LDX | BPF_MEM | BPF_W, 8, 6, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
                let jlt_pc = out.len();
                let drop_off = i16::try_from(ret_zero_pc as isize - (jlt_pc as isize + 1))
                    .map_err(|_| SyscallError::EINVAL)?;
                out.try_push(encode_ebpf_insn(
                    BPF_JMP32 | BPF_JLT | BPF_K,
                    8,
                    0,
                    drop_off,
                    (k + 1) as i32,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(
                    BPF_LDX | BPF_MEM | BPF_B,
                    0,
                    6,
                    (16 + k) as i16,
                    0,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x28 => {
                out.try_push(encode_ebpf_insn(BPF_LDX | BPF_MEM | BPF_W, 8, 6, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
                let jlt_pc = out.len();
                let drop_off = i16::try_from(ret_zero_pc as isize - (jlt_pc as isize + 1))
                    .map_err(|_| SyscallError::EINVAL)?;
                out.try_push(encode_ebpf_insn(
                    BPF_JMP32 | BPF_JLT | BPF_K,
                    8,
                    0,
                    drop_off,
                    (k + 2) as i32,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(
                    BPF_LDX | BPF_MEM | BPF_H,
                    0,
                    6,
                    (16 + k) as i16,
                    0,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(BPF_ALU | BPF_END | BPF_TO_BE, 0, 0, 0, 16))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x20 => {
                out.try_push(encode_ebpf_insn(BPF_LDX | BPF_MEM | BPF_W, 8, 6, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
                let jlt_pc = out.len();
                let drop_off = i16::try_from(ret_zero_pc as isize - (jlt_pc as isize + 1))
                    .map_err(|_| SyscallError::EINVAL)?;
                out.try_push(encode_ebpf_insn(
                    BPF_JMP32 | BPF_JLT | BPF_K,
                    8,
                    0,
                    drop_off,
                    (k + 4) as i32,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(
                    BPF_LDX | BPF_MEM | BPF_W,
                    0,
                    6,
                    (16 + k) as i16,
                    0,
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(BPF_ALU | BPF_END | BPF_TO_BE, 0, 0, 0, 32))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x04 | 0x14 | 0x24 | 0x34 | 0x44 | 0x54 | 0x64 | 0x74 | 0x94 | 0xa4 => {
                let alu_op = (code as u8) & 0xf0;
                out.try_push(encode_ebpf_insn(BPF_ALU | alu_op | BPF_K, 0, 0, 0, k_i32))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x0c | 0x1c | 0x2c | 0x3c | 0x4c | 0x5c | 0x6c | 0x7c | 0x9c | 0xac => {
                let alu_op = (code as u8) & 0xf0;
                out.try_push(encode_ebpf_insn(BPF_ALU | alu_op | BPF_X, 0, 7, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x05 => {
                let cur_pc = out.len();
                let target_pc = starts.as_slice()[idx + 1 + k as usize];
                let off = i16::try_from(target_pc as isize - (cur_pc as isize + 1))
                    .map_err(|_| SyscallError::EINVAL)?;
                out.try_push(encode_ebpf_insn(BPF_JMP | BPF_JA, 0, 0, off, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x15 | 0x25 | 0x35 | 0x45 | 0x1d | 0x2d | 0x3d | 0x4d => {
                let is_x = (code & 0x08) != 0;
                let jmp_op = (code as u8) & 0xf0;
                let cur_pc = out.len();
                let true_pc = starts.as_slice()[idx + 1 + jt];
                let true_off = i16::try_from(true_pc as isize - (cur_pc as isize + 1))
                    .map_err(|_| SyscallError::EINVAL)?;
                let ebpf_op = BPF_JMP32 | jmp_op | if is_x { BPF_X } else { BPF_K };
                out.try_push(encode_ebpf_insn(
                    ebpf_op,
                    0,
                    if is_x { 7 } else { 0 },
                    true_off,
                    if is_x { 0 } else { k_i32 },
                ))
                .map_err(|_| SyscallError::ENOMEM)?;
                if jf > 0 {
                    let cur_pc2 = out.len();
                    let false_pc = starts.as_slice()[idx + 1 + jf];
                    let false_off = i16::try_from(false_pc as isize - (cur_pc2 as isize + 1))
                        .map_err(|_| SyscallError::EINVAL)?;
                    out.try_push(encode_ebpf_insn(BPF_JMP | BPF_JA, 0, 0, false_off, 0))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            0x06 => {
                out.try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_K, 0, 0, 0, k_i32))
                    .map_err(|_| SyscallError::ENOMEM)?;
                out.try_push(encode_ebpf_insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            0x16 => {
                out.try_push(encode_ebpf_insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            _ => return Err(SyscallError::EINVAL),
        }
    }
    if has_abs_load {
        out.try_push(encode_ebpf_insn(BPF_ALU | BPF_MOV | BPF_K, 0, 0, 0, 0))
            .map_err(|_| SyscallError::ENOMEM)?;
        out.try_push(encode_ebpf_insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0))
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(out)
}

/// Verify the closed classic socket-filter subset in linear time. Only
/// accept raw cBPF here: the translator checks every opcode, both forward
/// successors, immediate shifts/divisors, and packet offsets. It rejects
/// scratch memory, helpers and calls. Its fixed prologue initializes A and
/// X to zero and saves the sole context pointer in R6. No user operand
/// selects a register or a memory base. Fallthrough off the end is rejected
/// on the first pass, including for instructions that will be pruned.
pub(crate) fn verify_socket_cbpf(raw: &[[u8; 8]]) -> Result<VerifiedEbpfProgram, SyscallError> {
    const _: () = assert!(BPF_STATIC_CTX_SIZE >= 16 + 48);
    let translated = translate_cbpf_to_ebpf(raw)?;
    let mut insns = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    insns
        .try_reserve_exact(translated.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for (pc, &bytes) in translated.iter().enumerate() {
        let insn = BpfInsn::from_raw(bytes);
        // Check the emitted branch offsets too, after pruning and expansion.
        match insn.code & 7 {
            BPF_JMP | BPF_JMP32 if insn.code != (BPF_JMP | BPF_EXIT) => {
                if insn.off < 0 || pc + 1 + insn.off as usize >= translated.len() {
                    return Err(SyscallError::EACCES);
                }
            }
            BPF_LDX => {
                if insn.src_reg != 6 {
                    return Err(SyscallError::EACCES);
                }
                check_range_bounds(
                    i32::from(insn.off),
                    access_size_bytes(insn.code),
                    BPF_STATIC_CTX_SIZE,
                )?;
            }
            BPF_ALU | BPF_ALU64 | BPF_JMP => {}
            _ => return Err(SyscallError::EACCES),
        }
        insns
            .push_reserved(insn)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    if !insns.last().is_some_and(|i| i.code == (BPF_JMP | BPF_EXIT)) {
        return Err(SyscallError::EACCES);
    }
    Ok(VerifiedEbpfProgram {
        insns,
        subprog_starts: mm::AdmittedVec::try_copy_from_slice(mm::HeapClass::CoreProcess, &[0])
            .map_err(|_| SyscallError::ENOMEM)?,
        has_tail_call: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use spin::Mutex;

    const NOEXIST: u64 = 1;
    const EXIST: u64 = BPF_EXIST;

    struct MockHashMap {
        key_size: u32,
        value_size: u32,
        entries: Mutex<Vec<(Vec<u8>, Vec<u8>)>>,
    }

    impl MockHashMap {
        fn new(key_size: u32, value_size: u32) -> Arc<Self> {
            Arc::new(Self {
                key_size,
                value_size,
                entries: Mutex::new(Vec::new()),
            })
        }
    }

    impl BpfMapRuntime for MockHashMap {
        fn map_type(&self) -> u32 {
            BPF_MAP_TYPE_HASH
        }
        fn key_size(&self) -> u32 {
            self.key_size
        }
        fn value_size(&self) -> u32 {
            self.value_size
        }
        fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool {
            let guard = self.entries.lock();
            if let Some((_, v)) = guard.iter().find(|(k, _)| k.as_slice() == key) {
                out.copy_from_slice(v);
                true
            } else {
                false
            }
        }
        fn update_copy(&self, key: &[u8], val: &[u8], flags: u64) -> i64 {
            let mut guard = self.entries.lock();
            if let Some((_, existing)) = guard.iter_mut().find(|(k, _)| k.as_slice() == key) {
                if flags == NOEXIST {
                    return SyscallError::EEXIST as i64;
                }
                existing.copy_from_slice(val);
            } else if flags == EXIST {
                return SyscallError::ENOENT as i64;
            } else {
                guard.push((key.to_vec(), val.to_vec()));
            }
            0
        }
        fn delete_key_irq(&self, _key: &[u8]) -> i64 {
            // Like the real map, which never frees memory in an interrupt.
            SyscallError::EAGAIN as i64
        }
        fn delete_key(&self, key: &[u8]) -> i64 {
            let mut guard = self.entries.lock();
            if let Some(pos) = guard.iter().position(|(k, _)| k.as_slice() == key) {
                guard.remove(pos);
                0
            } else {
                -2
            }
        }
    }

    impl MockHashMap {
        fn get(&self, key: u32) -> Option<u32> {
            let mut out = [0u8; 4];
            self.lookup_copy(&key.to_ne_bytes(), &mut out)
                .then(|| u32::from_ne_bytes(out))
        }
        fn set(&self, key: u32, val: u32) {
            assert_eq!(
                self.update_copy(&key.to_ne_bytes(), &val.to_ne_bytes(), 0),
                0
            );
        }
    }

    /// Calls the map helpers as one run of a program would, and then ends the
    /// run, in task context (`irq == false`) or with the interrupt scratchpad.
    fn with_map_helpers(
        irq: bool,
        maps: &[Arc<MockHashMap>],
        run: impl FnOnce(&mut MapHelpers<'_, '_>),
    ) {
        let maps: Vec<Arc<dyn BpfMapRuntime>> = maps
            .iter()
            .map(|m| m.clone() as Arc<dyn BpfMapRuntime>)
            .collect();
        let mut scratch = Box::new(BpfIrqScratch::empty());
        let mut env = BpfExecEnv::new(&maps, 0, 0, 0);
        if irq {
            // SAFETY: `scratch` outlives `env`, and nothing else uses it.
            env = unsafe { env.with_irq_scratch(&mut *scratch) };
        }
        run(&mut MapHelpers(&mut env));
        env.flush_lookup_writebacks();
    }

    struct MapHelpers<'a, 'm>(&'a mut BpfExecEnv<'m>);

    impl MapHelpers<'_, '_> {
        fn lookup(&mut self, map: usize, key: u32) -> *mut u32 {
            // SAFETY: every map here has 4-byte keys.
            unsafe { self.0.helper_map_lookup(map, (&raw const key).cast()) as *mut u32 }
        }
        fn update(&mut self, map: usize, key: u32, val: u32, flags: u64) -> i64 {
            let (key, val) = ((&raw const key).cast(), (&raw const val).cast());
            // SAFETY: every map here has 4-byte keys and values.
            unsafe { self.0.helper_map_update(map, key, val, flags) as i64 }
        }
        fn delete(&mut self, map: usize, key: u32) -> i64 {
            // SAFETY: every map here has 4-byte keys.
            unsafe { self.0.helper_map_delete(map, (&raw const key).cast()) as i64 }
        }
    }

    #[test]
    fn ebpf_failed_update_or_delete_keeps_the_earlier_write() {
        mm::publish_heap_budgets();
        let map = MockHashMap::new(4, 4);
        for irq in [false, true] {
            map.set(1, 10);
            with_map_helpers(irq, &[map.clone()], |env| {
                let value = env.lookup(0, 1);
                // SAFETY: a successful lookup returns the 4-byte value.
                unsafe { value.write_unaligned(11) };
                assert_eq!(env.update(0, 1, 99, NOEXIST), SyscallError::EEXIST as i64);
            });
            assert_eq!(map.get(1), Some(11), "update, irq={irq}");
        }
        with_map_helpers(true, &[map.clone()], |env| {
            let value = env.lookup(0, 1);
            // SAFETY: as above.
            unsafe { value.write_unaligned(12) };
            assert_eq!(env.delete(0, 1), SyscallError::EAGAIN as i64);
        });
        assert_eq!(map.get(1), Some(12), "delete in an interrupt");
    }

    #[test]
    fn ebpf_update_or_delete_replaces_the_earlier_write() {
        mm::publish_heap_budgets();
        let map = MockHashMap::new(4, 4);
        for irq in [false, true] {
            map.set(1, 10);
            with_map_helpers(irq, &[map.clone()], |env| {
                let value = env.lookup(0, 1);
                // SAFETY: a successful lookup returns the 4-byte value.
                unsafe { value.write_unaligned(11) };
                assert_eq!(env.update(0, 1, 99, EXIST), 0);
            });
            assert_eq!(map.get(1), Some(99), "irq={irq}");
        }
        with_map_helpers(false, &[map.clone()], |env| {
            assert!(!env.lookup(0, 1).is_null());
            assert_eq!(env.delete(0, 1), 0);
        });
        assert_eq!(map.get(1), None);

        // The entry goes away between the lookup and the call that fails. The
        // end of the run must not bring it back.
        for update in [false, true] {
            map.set(1, 10);
            with_map_helpers(false, &[map.clone()], |env| {
                assert!(!env.lookup(0, 1).is_null());
                assert_eq!(map.delete_key(&1u32.to_ne_bytes()), 0);
                let rc = if update {
                    env.update(0, 1, 99, EXIST)
                } else {
                    env.delete(0, 1)
                };
                assert_eq!(rc, SyscallError::ENOENT as i64);
            });
            assert_eq!(map.get(1), None, "update={update}");
        }
    }

    #[test]
    fn ebpf_lookup_alone_changes_nothing() {
        mm::publish_heap_budgets();
        let map = MockHashMap::new(4, 4);
        for irq in [false, true] {
            map.set(1, 10);
            with_map_helpers(irq, &[map.clone()], |env| {
                assert!(!env.lookup(0, 1).is_null());
                // User space or another CPU updates the entry meanwhile.
                map.set(1, 20);
            });
            assert_eq!(map.get(1), Some(20), "irq={irq}");
        }
        with_map_helpers(false, &[map.clone()], |env| {
            assert!(!env.lookup(0, 1).is_null());
            assert_eq!(map.delete_key(&1u32.to_ne_bytes()), 0);
        });
        assert_eq!(map.get(1), None);
    }

    #[test]
    fn ebpf_write_to_a_deleted_entry_is_dropped() {
        mm::publish_heap_budgets();
        let map = MockHashMap::new(4, 4);
        map.set(1, 10);
        with_map_helpers(false, &[map.clone()], |env| {
            let value = env.lookup(0, 1);
            // SAFETY: a successful lookup returns the 4-byte value.
            unsafe { value.write_unaligned(11) };
            assert_eq!(map.delete_key(&1u32.to_ne_bytes()), 0);
        });
        assert_eq!(map.get(1), None);
    }

    #[test]
    fn ebpf_irq_lookup_buffer_serves_one_entry_per_run() {
        mm::publish_heap_budgets();
        let (a, b) = (MockHashMap::new(4, 4), MockHashMap::new(4, 4));
        for key in 0..8 {
            a.set(key, 10 + key);
            b.set(key, 20 + key);
        }
        with_map_helpers(true, &[a.clone(), b.clone()], |env| {
            let old = env.lookup(0, 1);
            assert_eq!(env.update(0, 1, 99, 0), 0);
            let other = env.lookup(1, 2);
            assert!(!old.is_null() && !other.is_null() && old != other);
            // SAFETY: a successful lookup returns the 4-byte value, and the
            // verifier lets a program keep using it after the update.
            unsafe { old.write_unaligned(77) };
            // SAFETY: as above.
            assert_eq!(unsafe { other.read_unaligned() }, 22);

            // A failed refresh of the retired slot must not clobber the
            // retained pointer's bytes before returning null.
            assert_eq!(a.delete_key(&1u32.to_ne_bytes()), 0);
            assert!(env.lookup(0, 1).is_null());
            // SAFETY: as above.
            assert_eq!(unsafe { old.read_unaligned() }, 77);
            a.set(1, 99);

            // The same entry gets its buffer back, with the current value.
            assert_eq!(env.lookup(0, 1), old);
            // SAFETY: as above.
            assert_eq!(unsafe { old.read_unaligned() }, 99);
        });
        assert_eq!((a.get(1), b.get(2)), (Some(99), Some(22)));

        // A run that needs more buffers than there are finds nothing, instead
        // of taking one that the program can still write to.
        with_map_helpers(true, &[a.clone()], |env| {
            for key in 0..BPF_IRQ_LOOKUP_SLOTS as u32 {
                assert!(!env.lookup(0, key).is_null());
                assert_eq!(env.update(0, key, 50 + key, 0), 0);
            }
            assert!(env.lookup(0, 7).is_null());
            assert!(!env.lookup(0, 0).is_null());
        });
        // The next run starts with all of them.
        with_map_helpers(true, &[a.clone()], |env| {
            assert!(!env.lookup(0, 7).is_null());
        });
        assert_eq!((a.get(0), a.get(7)), (Some(50), Some(17)));
    }

    fn insn(code: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        BpfInsn {
            code,
            dst_reg: dst,
            src_reg: src,
            off,
            imm,
        }
        .to_raw()
    }

    #[test]
    fn ebpf_verifier_rejects_unsafe_programs() {
        mm::publish_heap_budgets();
        let no_maps = |_fd: i32| Err(SyscallError::EBADF);

        // 1. Backward jump (loop) rejected.
        let loop_prog = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 1),
            insn(BPF_JMP | BPF_JA | BPF_K, 0, 0, -1, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&loop_prog, no_maps, None).is_err());

        // 2. Uninitialized R0 at EXIT rejected.
        let uninit_r0 = [insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0)];
        assert!(verify_ebpf_program(&uninit_r0, no_maps, None).is_err());

        // 3. Write to read-only R10 rejected.
        let write_r10 = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 10, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&write_r10, no_maps, None).is_err());

        // 4. Out-of-bounds stack store (-520) rejected.
        let oob_stack = [
            insn(BPF_ST | BPF_DW | BPF_MEM, 10, 0, -520, 7),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&oob_stack, no_maps, None).is_err());

        // 5. Read of uninitialized stack slot rejected.
        let uninit_stack = [
            insn(BPF_LDX | BPF_DW | BPF_MEM, 0, 10, -8, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&uninit_stack, no_maps, None).is_err());

        // 6. Static division by zero rejected.
        let div_zero = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 42),
            insn(BPF_ALU64 | BPF_DIV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&div_zero, no_maps, None).is_err());

        // 7. Shift >= 64 rejected.
        let bad_shift = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 1),
            insn(BPF_ALU64 | BPF_LSH | BPF_K, 0, 0, 0, 64),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&bad_shift, no_maps, None).is_err());

        // 8. Disallowed helper ID rejected.
        let bad_helper = [
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, 999),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&bad_helper, no_maps, None).is_err());

        // 9. Unchecked dereference of nullable map_lookup_elem result rejected.
        let unchecked_null = [
            insn(BPF_ST | BPF_W | BPF_MEM, 10, 0, -4, 1),
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 3),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -4),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_MAP_LOOKUP_ELEM),
            // Dereference R0 without checking `if (r0 == 0)`!
            insn(BPF_LDX | BPF_DW | BPF_MEM, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        let one_map = |fd: i32| {
            if fd == 3 {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_HASH,
                    key_size: 4,
                    value_size: 8,
                    can_read: true,
                    can_write: true,
                })
            } else {
                Err(SyscallError::EBADF)
            }
        };
        assert!(verify_ebpf_program(&unchecked_null, one_map, None).is_err());

        // 10. Unreachable malformed BPF_LD instruction (verifier-to-JIT desync) rejected.
        let unreachable_ld = [
            insn(BPF_JMP | BPF_JA | BPF_K, 0, 0, 2, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_LD | BPF_B | BPF_IMM, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 42),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&unreachable_ld, no_maps, None).is_err());

        // 11. Pointer comparison in conditional jump (kernel pointer disclosure) rejected.
        let ptr_leak_jset = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 1),
            insn(BPF_JMP | BPF_JSET | BPF_X, 10, 0, 1, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert!(verify_ebpf_program(&ptr_leak_jset, no_maps, None).is_err());
    }

    // Branch across the call so both layouts exercise instruction and EXIT fixups.
    fn helper_program() -> VerifiedEbpfProgram {
        mm::publish_heap_budgets();
        let raw = [
            insn(BPF_LDX | BPF_W | BPF_MEM, 0, 1, 0, 0),
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 1, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_NS),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        verify_ebpf_program(&raw, |_| Err(SyscallError::EBADF), None).unwrap()
    }

    fn rel32(code: &[u8], end: usize) -> i32 {
        i32::from_le_bytes(code[end - 4..end].try_into().unwrap())
    }

    fn helper_site(code: &[u8], call_len: usize) -> usize {
        let je = code.windows(2).position(|w| w == [0x0f, 0x84]).unwrap();
        let site = je + 6 + 3;
        assert_eq!(&code[je + 6..site], &[0x4d, 0x89, 0xe1]); // mov r9,r12
        assert_eq!(je + 6 + rel32(code, je + 6) as usize, site + call_len);
        assert_eq!(code[site + call_len], 0xe9); // EXIT
        site
    }

    #[test]
    fn jit_near_helper_calls_exact_target() {
        let prog = helper_program();
        let target = helper_fn_address(BPF_FUNC_KTIME_GET_NS).unwrap();
        let base = target - 4096;
        let (code, sensitive) = jit_compile_x86_64_at(&prog, Some(base)).unwrap();
        assert!(sensitive);
        let code = code.as_slice();
        let site = helper_site(code, 5);
        assert_eq!(code[site], 0xe8);
        let end = site + 5;
        assert_eq!(
            (base + end as u64).wrapping_add_signed(rel32(code, end) as i64),
            target
        );
        assert!(!code.windows(2).any(|w| w == [0xff, 0xd0]));
        assert_eq!(rel32(code, end + 5), 0); // EXIT directly precedes epilogue
    }

    #[test]
    fn jit_far_helper_calls_rax_retpoline() {
        let prog = helper_program();
        let target = helper_fn_address(BPF_FUNC_KTIME_GET_NS).unwrap();
        let base = target + (1 << 32);
        let (code, _) = jit_compile_x86_64_at(&prog, Some(base)).unwrap();
        let code = code.as_slice();
        assert_eq!(code, jit_compile_x86_64(&prog).unwrap().as_slice());
        let site = helper_site(code, 15);
        assert_eq!(&code[site..site + 2], &[0x48, 0xb8]);
        assert_eq!(&code[site + 2..site + 10], &target.to_le_bytes());
        assert_eq!(code[site + 10], 0xe8);
        let end = site + 15;
        let thunk = end + rel32(code, end) as usize;
        assert_eq!(thunk, end + 5);
        // Exclude the address literal, which can contain arbitrary byte pairs.
        assert!(!code[site + 10..thunk + 17].contains(&0xff));
        assert_eq!(rel32(code, end + 5), 17); // EXIT skips the entire thunk
        assert_eq!(&code[thunk..thunk + 5], &[0xe8, 7, 0, 0, 0]);
        assert_eq!(
            &code[thunk + 5..thunk + 12],
            &[0xf3, 0x90, 0x0f, 0xae, 0xe8, 0xeb, 0xf9]
        );
        assert_eq!(
            &code[thunk + 12..thunk + 17],
            &[0x48, 0x89, 0x04, 0x24, 0xc3]
        );
    }

    #[test]
    fn jit_helper_rel32_limits() {
        mm::publish_heap_budgets();
        let base = mm::BPF_JIT_REGION_BASE;
        let min = i64::from(i32::MIN);
        let max = i64::from(i32::MAX);
        for delta in [min - 1, min, max, max + 1] {
            let mut e = X86Emitter::new();
            e.call_helper(Some(base), (base + 5).wrapping_add_signed(delta))
                .unwrap();
            if (min..=max).contains(&delta) {
                assert_eq!(e.len(), 5);
                assert_eq!(e.buf.as_slice()[0], 0xe8);
                assert_eq!(i64::from(rel32(e.buf.as_slice(), 5)), delta);
            } else {
                assert_eq!(e.len(), 15);
                assert_eq!(e.thunk_fixups.as_slice(), &[11]);
            }
        }
    }

    #[test]
    fn ebpf_verifier_interpreter_and_x86_64_jit_codegen() {
        mm::publish_heap_budgets();
        let map = MockHashMap::new(4, 8);
        map.update_copy(&1u32.to_ne_bytes(), &100u64.to_ne_bytes(), 0);

        // Program:
        //   key = 1 on stack [-4]
        //   val_ptr = map_lookup_elem(map0, &key)
        //   if val_ptr == NULL goto not_found
        //   r6 = *val_ptr + *(u32*)(ctx + 0)
        //   *val_ptr = r6
        //   r0 = r6 + 7
        //   exit
        // not_found:
        //   r0 = 0
        //   exit
        let prog_raw = [
            // 0: r6 = *(u32*)(r1 + 0)
            insn(BPF_LDX | BPF_W | BPF_MEM, 6, 1, 0, 0),
            // 1: *(u32*)(r10 - 4) = 1
            insn(BPF_ST | BPF_W | BPF_MEM, 10, 0, -4, 1),
            // 2..3: r1 = map_fd(3)
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 3),
            insn(0, 0, 0, 0, 0),
            // 4: r2 = r10; r2 += -4
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -4),
            // 6: call map_lookup_elem
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_MAP_LOOKUP_ELEM),
            // 7: if r0 == 0 goto +5 (pc 13)
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 5, 0),
            // 8: r7 = *(u64*)(r0 + 0)
            insn(BPF_LDX | BPF_DW | BPF_MEM, 7, 0, 0, 0),
            // 9: r7 += r6
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 7, 6, 0, 0),
            // 10: *(u64*)(r0 + 0) = r7
            insn(BPF_STX | BPF_DW | BPF_MEM, 0, 7, 0, 0),
            // 11: r0 = r7; r0 += 7; exit (wait: jump over not_found)
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 0, 7, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 0, 0, 0, 7),
            // 13: exit (when r0 == 0, returns 0; when found, returns r7 + 7!)
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];

        let mut log = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        let verified = verify_ebpf_program(
            &prog_raw,
            |fd| {
                assert_eq!(fd, 3);
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_HASH,
                    key_size: 4,
                    value_size: 8,
                    can_read: true,
                    can_write: true,
                })
            },
            Some(&mut log),
        )
        .expect("valid map lookup + null-check + writeback program must verify");
        assert!(core::str::from_utf8(log.as_slice())
            .unwrap()
            .contains("succeeded"));

        // Verify x86_64 JIT codegen succeeds and produces non-empty machine code ending with leave; ret (c9 c3).
        let jit_code = jit_compile_x86_64(&verified).expect("x86_64 JIT codegen must succeed");
        assert!(jit_code.len() > 32);
        assert_eq!(&jit_code.as_slice()[jit_code.len() - 2..], &[0xc9, 0xc3]);

        // Run in reference interpreter with ctx[0..4] = 23u32.
        let mut ctx = [0u8; BPF_STATIC_CTX_SIZE];
        ctx[0..4].copy_from_slice(&23u32.to_ne_bytes());
        let maps: [Arc<dyn BpfMapRuntime>; 1] = [map.clone()];
        let mut env = BpfExecEnv::new(&maps, 12345, 42, 0);
        let ret = interpret_ebpf(&verified, &ctx, &mut env);
        assert_eq!(ret, 130); // 100 + 23 + 7

        // Confirm in-place writeback mutated the backing map entry to 123.
        let mut out = [0u8; 8];
        assert!(map.lookup_copy(&1u32.to_ne_bytes(), &mut out));
        assert_eq!(u64::from_ne_bytes(out), 123);
    }

    #[test]
    fn ebpf_alu_div_mod_shift_and_branches() {
        mm::publish_heap_budgets();
        // Test dynamic DIV/MOD (including divisor==0 -> 0), variable shifts on R4(rcx),
        // signed/unsigned jumps, and helper ktime/pid_tgid/uid_gid.
        let prog_raw = [
            // r0 = 100
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 100),
            // r3 = 7
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 7),
            // r0 /= r3 -> 14
            insn(BPF_ALU64 | BPF_DIV | BPF_X, 0, 3, 0, 0),
            // r4 = 2 (HW_RCX)
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 4, 0, 0, 2),
            // r0 <<= r4 -> 56
            insn(BPF_ALU64 | BPF_LSH | BPF_X, 0, 4, 0, 0),
            // r6 = r0 (56)
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 6, 0, 0, 0),
            // r2 = 0; r7 = 99; r7 /= r2 -> 0 (div-by-zero guarded)
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 7, 0, 0, 99),
            insn(BPF_ALU64 | BPF_DIV | BPF_X, 7, 2, 0, 0),
            // r6 += r7 (still 56)
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 6, 7, 0, 0),
            // call ktime_get_ns -> 1000
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_NS),
            // r0 += r6 -> 1056
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 6, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];

        let verified = verify_ebpf_program(&prog_raw, |_| Err(SyscallError::EBADF), None)
            .expect("ALU/div/shift/helper program must verify");
        let jit_code = jit_compile_x86_64(&verified).expect("JIT codegen must succeed");
        assert!(jit_code.len() > 32);

        let ctx = [0u8; BPF_STATIC_CTX_SIZE];
        let mut env = BpfExecEnv::new(&[], 1000, 99, 1000);
        assert_eq!(interpret_ebpf(&verified, &ctx, &mut env), 1056);

        // Verify `BPF_FUNC_KTIME_GET_BOOT_NS` (125) and `BPF_FUNC_KTIME_GET_COARSE_NS` (160)
        // dispatch to live boot-time and coarse monotonic clocks (distinct from env.ktime_ns),
        // advancing between consecutive calls in the same program.
        static TEST_BOOT_CLOCK: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(10_000);
        fn fake_boot_ns() -> u64 {
            TEST_BOOT_CLOCK.fetch_add(250, core::sync::atomic::Ordering::Relaxed)
        }
        fn fake_coarse_ns() -> u64 {
            5_000_000
        }
        TEST_BOOT_CLOCK.store(10_000, core::sync::atomic::Ordering::Relaxed);
        assert_ne!(
            helper_fn_address(BPF_FUNC_KTIME_GET_BOOT_NS),
            helper_fn_address(BPF_FUNC_KTIME_GET_NS)
        );
        assert_ne!(
            helper_fn_address(BPF_FUNC_KTIME_GET_COARSE_NS),
            helper_fn_address(BPF_FUNC_KTIME_GET_BOOT_NS)
        );
        let ktime_ext_raw = [
            // r6 = boot_ns() (10_000)
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_BOOT_NS),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 6, 0, 0, 0),
            // r0 = boot_ns() (10_250); r0 -= r6 -> elapsed 250
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_BOOT_NS),
            insn(BPF_ALU64 | BPF_SUB | BPF_X, 0, 6, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 7, 0, 0, 0),
            // r0 = coarse_ns() (5_000_000); r0 += r7 -> 5_000_250
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_COARSE_NS),
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 7, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        let verified_ktime =
            verify_ebpf_program(&ktime_ext_raw, |_| Err(SyscallError::EBADF), None)
                .expect("ktime_get_boot_ns + ktime_get_coarse_ns must verify");
        let jit_ktime = jit_compile_x86_64(&verified_ktime).expect("ktime JIT codegen");
        assert!(jit_ktime.len() > 16);
        let mut live_env = BpfExecEnv::new(&[], 1000, 99, 1000)
            .with_ktime_clocks(Some(fake_boot_ns), Some(fake_coarse_ns));
        assert_eq!(
            interpret_ebpf(&verified_ktime, &ctx, &mut live_env),
            5_000_250
        );
    }

    #[test]
    fn cbpf_socket_filter_translation_and_execution() {
        mm::publish_heap_budgets();
        fn cbpf(code: u16, jt: u8, jf: u8, k: u32) -> [u8; 8] {
            let mut b = [0u8; 8];
            b[0..2].copy_from_slice(&code.to_ne_bytes());
            b[2] = jt;
            b[3] = jf;
            b[4..8].copy_from_slice(&k.to_ne_bytes());
            b
        }
        // Classic BPF: load byte at pkt[0]; if == 0xAA return 64, else return 0.
        let prog = [
            cbpf(0x30, 0, 0, 0),    // ldb [0]
            cbpf(0x15, 0, 1, 0xAA), // jeq #0xAA, next, +1
            cbpf(0x06, 0, 0, 64),   // ret #64
            cbpf(0x06, 0, 0, 0),    // ret #0
        ];
        let translated = translate_cbpf_to_ebpf(&prog).expect("cbpf translate");
        let reference =
            verify_ebpf_program(translated.as_slice(), |_| Err(SyscallError::EBADF), None)
                .expect("translated cbpf must verify");
        let verified = verify_socket_cbpf(&prog).expect("classic filter must verify");
        assert_eq!(verified.insns.as_slice(), reference.insns.as_slice());
        for invalid in [
            cbpf(0x64, 0, 0, 32), // invalid immediate shift
            cbpf(0x34, 0, 0, 0),  // zero divisor
            cbpf(0x05, 0, 0, 1),  // past the final return
            cbpf(0x20, 0, 0, 45), // outside the packet snapshot
            cbpf(0x60, 0, 0, 0),  // scratch loads are unsupported
        ] {
            assert!(verify_socket_cbpf(&[invalid, cbpf(0x16, 0, 0, 0)]).is_err());
        }
        assert!(verify_socket_cbpf(&[cbpf(0x00, 0, 0, 0)]).is_err());

        // A filter of the maximum length with a branch in every third instruction.
        // Following each of its paths would never end.
        let mut long = alloc::vec::Vec::new();
        while long.len() + 3 < CBPF_MAX_INSNS {
            long.push(cbpf(0x80, 0, 0, 0)); // ld len
            long.push(cbpf(0x25, 0, 1, long.len() as u32)); // jgt #k, +0, +1
            long.push(cbpf(0x07, 0, 0, 0)); // tax
        }
        long.push(cbpf(0x87, 0, 0, 0)); // txa
        long.push(cbpf(0x16, 0, 0, 0)); // ret a
        let long = verify_socket_cbpf(&long).expect("a long filter must verify");
        let mut ctx_long = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_long[0..4].copy_from_slice(&1000u32.to_ne_bytes());
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&long, &ctx_long, &mut env), 1000);

        let mut ctx_pass = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_pass[0..4].copy_from_slice(&4u32.to_ne_bytes());
        ctx_pass[16] = 0xAA;
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&verified, &ctx_pass, &mut env), 64);

        let mut ctx_drop = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_drop[0..4].copy_from_slice(&4u32.to_ne_bytes());
        ctx_drop[16] = 0x55;
        assert_eq!(interpret_ebpf(&verified, &ctx_drop, &mut env), 0);

        // Short/empty packet (len == 0) must abort LD ABS and return 0 (drop).
        let mut ctx_short = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_short[16] = 0xAA;
        assert_eq!(interpret_ebpf(&verified, &ctx_short, &mut env), 0);
    }

    #[test]
    fn ebpf_extended_helpers_comm_cgroup_cpu_prandom_and_ringbuf() {
        mm::publish_heap_budgets();

        struct TestRingbufMap {
            records: spin::Mutex<alloc::vec::Vec<alloc::vec::Vec<u8>>>,
        }
        impl BpfMapRuntime for TestRingbufMap {
            fn map_type(&self) -> u32 {
                BPF_MAP_TYPE_RINGBUF
            }
            fn key_size(&self) -> u32 {
                0
            }
            fn value_size(&self) -> u32 {
                0
            }
            fn lookup_copy(&self, _key: &[u8], _out: &mut [u8]) -> bool {
                false
            }
            fn update_copy(&self, _key: &[u8], _val: &[u8], _flags: u64) -> i64 {
                -22
            }
            fn delete_key(&self, _key: &[u8]) -> i64 {
                -22
            }
            fn ringbuf_output(&self, data: &[u8], flags: u64) -> i64 {
                if flags != 0 {
                    return -22;
                }
                self.records.lock().push(data.to_vec());
                0
            }
        }

        let rb = Arc::new(TestRingbufMap {
            records: spin::Mutex::new(alloc::vec::Vec::new()),
        });

        // Program:
        //   r1 = r10 - 16; r2 = 16; call get_current_comm -> writes NUL-terminated comm
        //   r1 = map_fd(7) [RINGBUF]; r2 = r10 - 16; r3 = 16; r4 = 0; call ringbuf_output
        //   r6 = get_smp_processor_id()
        //   r7 = get_current_cgroup_id()
        //   r8 = get_prandom_u32() (verify scalar u32)
        //   r0 = r6 + r7 (deterministic sum, ignores r8 non-determinism)
        let prog_raw = [
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, -16),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 16),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_GET_CURRENT_COMM),
            // LD_IMM64 r1 = map_fd 7
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 7),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -16),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 16),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 4, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_OUTPUT),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_GET_SMP_PROCESSOR_ID),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 6, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_GET_CURRENT_CGROUP_ID),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 7, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_GET_PRANDOM_U32),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 0, 6, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 7, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];

        let verified = verify_ebpf_program(
            &prog_raw,
            |fd| {
                assert_eq!(fd, 7);
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_RINGBUF,
                    key_size: 0,
                    value_size: 0,
                    can_read: true,
                    can_write: true,
                })
            },
            None,
        )
        .expect("extended helpers program must verify");

        // JIT codegen must succeed for all 5 new helpers.
        let jit = jit_compile_x86_64(&verified).expect("JIT codegen must succeed");
        assert!(jit.len() > 32);

        let ctx = [0u8; BPF_STATIC_CTX_SIZE];
        let maps: [Arc<dyn BpfMapRuntime>; 1] = [rb.clone()];
        let mut comm = [0u8; 16];
        comm[..5].copy_from_slice(b"nilix");
        let mut env = BpfExecEnv::new(&maps, 555_000, 10, 0).with_context(3, 42, comm);
        let ret = interpret_ebpf(&verified, &ctx, &mut env);
        assert_eq!(ret, 45); // cpu_id(3) + cgroup_id(42)

        let recs = rb.records.lock();
        assert_eq!(recs.len(), 1);
        assert_eq!(&recs[0][..6], b"nilix\0");
        assert!(recs[0][6..].iter().all(|&b| b == 0));

        // Negative verifier checks:
        // (a) ringbuf_output with uninitialized stack must fail.
        let bad_uninit_rb = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 7),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -16),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 16),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 4, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_OUTPUT),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert_eq!(
            verify_ebpf_program(
                &bad_uninit_rb,
                |_| Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_RINGBUF,
                    key_size: 0,
                    value_size: 0,
                    can_read: true,
                    can_write: true,
                }),
                None
            )
            .err(),
            Some(SyscallError::EACCES)
        );

        // (b) read-only ringbuf map rejects BPF_FUNC_RINGBUF_OUTPUT; read-only hash rejects store.
        assert_eq!(
            verify_ebpf_program(
                &prog_raw,
                |_| Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_RINGBUF,
                    key_size: 0,
                    value_size: 0,
                    can_read: true,
                    can_write: false,
                }),
                None
            )
            .err(),
            Some(SyscallError::EACCES)
        );
        // (c) write-only hash map rejects BPF_FUNC_MAP_LOOKUP_ELEM.
        let lookup_prog = [
            insn(BPF_ST | BPF_MEM | BPF_W, 10, 0, -4, 1),
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 7),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 10, 0, 0),
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, -4),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_MAP_LOOKUP_ELEM),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert_eq!(
            verify_ebpf_program(
                &lookup_prog,
                |_| Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_HASH,
                    key_size: 4,
                    value_size: 8,
                    can_read: false,
                    can_write: true,
                }),
                None
            )
            .err(),
            Some(SyscallError::EACCES)
        );

        // (d) get_current_comm negative verifier checks: size 0, size > 512, stack OOB.
        for (off, sz) in [(-16i32, 0i32), (-512, 513), (-8, 16)] {
            let bad_comm = [
                insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0),
                insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, off),
                insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, sz),
                insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_GET_CURRENT_COMM),
                insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
            ];
            assert_eq!(
                verify_ebpf_program(&bad_comm, |_| Err(SyscallError::EBADF), None).err(),
                Some(SyscallError::EACCES),
                "get_current_comm(off={off}, sz={sz}) must be rejected"
            );
        }

        // (e) get_prandom_u32 uses updated PRNG state (non-constant across consecutive calls).
        let env_ptr = &mut env as *mut BpfExecEnv<'_> as *mut ();
        let r1 = jit_helper_get_prandom_u32(0, 0, 0, 0, 0, env_ptr);
        let r2 = jit_helper_get_prandom_u32(0, 0, 0, 0, 0, env_ptr);
        assert_ne!(r1, r2);
    }

    // The kernel's page-table mapper is unavailable on a hosted target. Test
    // the actual relocatable image and entry ABI with a private W^X mapping.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn run_hosted_jit(prog: &VerifiedEbpfProgram, env: &mut BpfExecEnv<'_>) -> u64 {
        unsafe extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
                -> *mut u8;
            fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut u8, len: usize) -> i32;
        }
        const RW: i32 = 1 | 2;
        const RX: i32 = 1 | 4;
        const PRIVATE_ANON: i32 = 2 | 0x20;
        let code = jit_compile_x86_64(prog).unwrap();
        let len = code.len();
        // SAFETY: mmap returns a fresh page-aligned range covering the code.
        // After copying, remove write access before calling the verified image.
        // No pointer into the mapping is used after the synchronous return.
        unsafe {
            let addr = mmap(core::ptr::null_mut(), len, RW, PRIVATE_ANON, -1, 0);
            assert_ne!(addr as isize, -1);
            core::ptr::copy_nonoverlapping(code.as_slice().as_ptr(), addr, len);
            assert_eq!(mprotect(addr, len, RX), 0);
            let ret = run_jit_hop(addr as u64, &[0; BPF_STATIC_CTX_SIZE], env);
            assert_eq!(munmap(addr, len), 0);
            ret
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn jit_bpf_loop_matches_irq_and_task_instruction_and_iteration_budgets() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        fn count_call() -> u64 {
            // lint-fetch-add: allow (bounded by BPF_MAX_LOOPS per test run)
            CALLS.fetch_add(1, Ordering::Relaxed);
            0
        }
        // Task-mode interpreter callbacks allocate a fresh CoreProcess frame
        // each iteration. Keep their CPU/heap context stable across the comparison.
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        for expensive in [true, false] {
            let mut raw = alloc::vec![
                insn(BPF_ALU64 | BPF_MOV, 1, 0, 0, BPF_MAX_LOOPS as i32),
                insn(BPF_LD | BPF_DW, 2, BPF_PSEUDO_FUNC, 0, 6), // callback at pc 8
                insn(0, 0, 0, 0, 0),
                insn(BPF_ALU64 | BPF_MOV, 3, 0, 0, 0),
                insn(BPF_ALU64 | BPF_MOV, 4, 0, 0, 0),
                insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_LOOP),
                insn(BPF_ALU64 | BPF_ADD, 0, 0, 0, 100_000), // skipped on exhaustion
                insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
            ];
            if expensive {
                // A back edge adds 17 executed instructions to the callback.
                raw.extend([
                    insn(BPF_ALU64 | BPF_MOV, 1, 0, 0, 0),
                    insn(BPF_ALU64 | BPF_ADD, 1, 0, 0, 1),
                    insn(BPF_JMP | BPF_JLT, 1, 0, -2, 8),
                ]);
            }
            raw.extend([
                insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_KTIME_GET_BOOT_NS),
                insn(BPF_ALU64 | BPF_MOV, 0, 0, 0, 0),
                insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
            ]);
            let prog = verify_ebpf_program(&raw, |_| Err(SyscallError::EBADF), None).unwrap();
            for irq in [true, false] {
                let (limit, iterations) = if irq {
                    (BPF_IRQ_RUNTIME_INSNS, BPF_IRQ_MAX_LOOPS)
                } else {
                    (BPF_MAX_RUNTIME_INSNS, BPF_MAX_LOOPS)
                };
                for native in [false, true] {
                    let mut scratch = Box::new(BpfIrqScratch::empty());
                    let mut env =
                        BpfExecEnv::new(&[], 0, 0, 0).with_ktime_clocks(Some(count_call), None);
                    if irq {
                        // SAFETY: scratch stays exclusively owned until env drops.
                        env = unsafe { env.with_irq_scratch(&mut *scratch) };
                    }
                    CALLS.store(0, Ordering::Relaxed);
                    let ret = if native {
                        run_hosted_jit(&prog, &mut env)
                    } else {
                        interpret_ebpf(&prog, &[0; BPF_STATIC_CTX_SIZE], &mut env)
                    };
                    let calls = CALLS.load(Ordering::Relaxed) as u64;
                    if expensive {
                        // Five main instructions (LD_IMM64 counts once). In both
                        // modes the final partial iteration stops before its helper.
                        let attempted = (limit - 5).div_ceil(20) as u64;
                        assert_eq!(ret, attempted);
                        assert_eq!(calls, attempted - 1);
                        assert_eq!(env.remaining_loop_iters, iterations - attempted);
                    } else {
                        assert_eq!(ret, iterations + 100_000);
                        assert_eq!(calls, iterations);
                        assert_eq!(env.remaining_loop_iters, 0);
                        if native {
                            assert_eq!(
                                env.jit_remaining_insns,
                                limit as i64 - 7 - 3 * iterations as i64
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ebpf_bounded_loops_and_bpf_loop_callback_verification_and_exec() {
        mm::publish_heap_budgets();
        let no_maps = |_fd: i32| Err(SyscallError::EBADF);

        // 1. Statically bounded loop: sum i = 0..8 -> 28.
        let const_loop = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0), // 0: r0 = 0 (sum)
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 1, 0, 0, 0), // 1: r1 = 0 (i)
            // loop (pc=2):
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 1, 0, 0), // 2: r0 += r1
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, 1), // 3: r1 += 1
            insn(BPF_JMP | BPF_JLT | BPF_K, 1, 0, -3, 8),  // 4: if r1 < 8 goto 2
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),          // 5: exit
        ];
        let v_const = verify_ebpf_program(&const_loop, no_maps, None)
            .expect("statically bounded loop must verify");
        let jit = jit_compile_x86_64(&v_const).expect("bounded loop JIT must compile");
        assert!(jit.len() > 32);
        let ctx = [0u8; BPF_STATIC_CTX_SIZE];
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_const, &ctx, &mut env), 28);

        // 2. Runtime-bounded loop using unsigned interval narrowing:
        //    r2 = *(u32*)(r1 + 0); if r2 > 10 goto out; while r2 > 0 { r0 += r2; r2 -= 1; }
        let rt_loop = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0), // 0: r0 = 0
            insn(BPF_LDX | BPF_MEM | BPF_W, 2, 1, 0, 0),   // 1: r2 = *(u32*)(ctx + 0)
            insn(BPF_JMP | BPF_JGT | BPF_K, 2, 0, 4, 10),  // 2: if r2 > 10 goto 7 (exit)
            // loop (pc=3):
            insn(BPF_JMP | BPF_JEQ | BPF_K, 2, 0, 3, 0), // 3: if r2 == 0 goto 7 (exit)
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 2, 0, 0), // 4: r0 += r2
            insn(BPF_ALU64 | BPF_SUB | BPF_K, 2, 0, 0, 1), // 5: r2 -= 1
            insn(BPF_JMP | BPF_JA | BPF_K, 0, 0, -4, 0), // 6: goto 3
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),        // 7: exit
        ];
        let v_rt = verify_ebpf_program(&rt_loop, no_maps, None)
            .expect("runtime interval-bounded loop must verify");
        let _ = jit_compile_x86_64(&v_rt).expect("runtime bounded loop JIT must compile");
        let mut ctx5 = [0u8; BPF_STATIC_CTX_SIZE];
        ctx5[0..4].copy_from_slice(&5u32.to_ne_bytes());
        assert_eq!(interpret_ebpf(&v_rt, &ctx5, &mut env), 15);
        let mut ctx12 = [0u8; BPF_STATIC_CTX_SIZE];
        ctx12[0..4].copy_from_slice(&12u32.to_ne_bytes());
        assert_eq!(interpret_ebpf(&v_rt, &ctx12, &mut env), 0);

        // 3. Unbounded/infinite loop MUST be rejected by 3-color cycle detection.
        let inf_loop = [
            insn(BPF_LDX | BPF_MEM | BPF_DW, 2, 1, 0, 0), // 0: r2 = *(u64*)(ctx + 0) ([0..u64::MAX])
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0), // 1: r0 = 0
            // loop (pc=2):
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 2, 0, 0, 1), // 2: r2 += 1 (unknown range stays [0..MAX])
            insn(BPF_JMP | BPF_JNE | BPF_K, 2, 0, -2, 0),  // 3: if r2 != 0 goto 2
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),          // 4: exit
        ];
        assert_eq!(
            verify_ebpf_program(&inf_loop, no_maps, None).err(),
            Some(SyscallError::EACCES)
        );

        // 4. `bpf_loop` helper with `LD_IMM64(BPF_PSEUDO_FUNC)` callback accumulating into
        //    caller's stack `[r10 - 8]` and breaking early at idx == 4.
        let bpf_loop_prog = [
            // Main (pc 0..10):
            insn(BPF_ST | BPF_MEM | BPF_DW, 10, 0, -8, 0), // 0: *(u64*)(r10 - 8) = 0
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 1, 0, 0, 10), // 1: nr_loops = 10
            insn(BPF_LD | BPF_DW | BPF_IMM, 2, BPF_PSEUDO_FUNC, 0, 7), // 2..3: r2 = &cb (pc=10 = 2+1+7)
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 3, 10, 0, 0), // 4: r3 = r10 - 8 (callback_ctx)
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 3, 0, 0, -8), // 5
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 4, 0, 0, 0),  // 6: flags = 0
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_LOOP), // 7: r0 = bpf_loop(10, cb, &acc, 0)
            // r6 = acc; r0 = r0 * 100 + r6 -> 5 * 100 + 10 = 510
            insn(BPF_LDX | BPF_MEM | BPF_DW, 6, 10, -8, 0), // 8
            insn(BPF_ALU64 | BPF_MUL | BPF_K, 0, 0, 0, 100), // 9: wait -> put exit after add
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 6, 0, 0),  // 10
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),           // 11
            // Callback (pc 12..19): r1 = idx, r2 = &acc
            insn(BPF_LDX | BPF_MEM | BPF_DW, 3, 2, 0, 0), // 12: r3 = *acc
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 3, 1, 0, 0), // 13: r3 += idx
            insn(BPF_STX | BPF_MEM | BPF_DW, 2, 3, 0, 0), // 14: *acc = r3
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0), // 15: continue (0)
            insn(BPF_JMP | BPF_JNE | BPF_K, 1, 0, 1, 4),  // 16: if idx != 4 goto 18
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 1), // 17: stop (1)
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),         // 18: return r0
        ];
        // Fix relative offset for LD_IMM64 at pc=2 targeting pc=12: 12 - (2 + 1) = 9.
        let mut bpf_loop_prog = bpf_loop_prog;
        bpf_loop_prog[2] = insn(BPF_LD | BPF_DW | BPF_IMM, 2, BPF_PSEUDO_FUNC, 0, 9);
        let v_loop = verify_ebpf_program(&bpf_loop_prog, no_maps, None)
            .expect("bpf_loop callback program must verify");
        assert_eq!(v_loop.subprog_starts.as_slice(), &[0, 12]);
        let _ = jit_compile_x86_64(&v_loop).expect("bpf_loop JIT must compile");
        assert_eq!(interpret_ebpf(&v_loop, &ctx, &mut env), 510);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert_eq!(run_hosted_jit(&v_loop, &mut env), 510);
    }

    #[test]
    fn ebpf_subprograms_tail_call_ringbuf_reserve_and_probe_read() {
        mm::publish_heap_budgets();
        let no_maps = |_fd: i32| Err(SyscallError::EBADF);
        let ctx = [0u8; BPF_STATIC_CTX_SIZE];

        // 1. `BPF_PSEUDO_CALL` subprogram passing caller stack pointer + scalar args.
        let subprog_raw = [
            // Main (pc 0..8):
            insn(BPF_ST | BPF_MEM | BPF_DW, 10, 0, -8, 40), // 0: *(r10 - 8) = 40
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0), // 1: r1 = r10 - 8
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, -8), // 2
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 2),  // 3: r2 = 2
            insn(BPF_JMP | BPF_CALL, 0, BPF_PSEUDO_CALL, 0, 3), // 4: call pc 8 (4+1+3)
            insn(BPF_LDX | BPF_MEM | BPF_DW, 6, 10, -8, 0), // 5: r6 = updated *(r10 - 8) = 42
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 6, 0, 0),  // 6: r0 = 42 + 42 = 84
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),           // 7
            // Subprogram (pc 8..12): *r1 += r2; return *r1
            insn(BPF_LDX | BPF_MEM | BPF_DW, 0, 1, 0, 0), // 8
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 2, 0, 0), // 9
            insn(BPF_STX | BPF_MEM | BPF_DW, 1, 0, 0, 0), // 10
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),         // 11
        ];
        let v_sub = verify_ebpf_program(&subprog_raw, no_maps, None)
            .expect("BPF_PSEUDO_CALL subprogram must verify");
        let _ = jit_compile_x86_64(&v_sub).expect("BPF_PSEUDO_CALL JIT must compile");
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_sub, &ctx, &mut env), 84);

        // Negative: recursive BPF_PSEUDO_CALL rejected.
        let rec_prog = [
            insn(BPF_JMP | BPF_CALL, 0, BPF_PSEUDO_CALL, 0, 1), // 0: call pc 2
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),               // 1
            insn(BPF_JMP | BPF_CALL, 0, BPF_PSEUDO_CALL, 0, -1), // 2: recursive call pc 2
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),      // 3
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),               // 4
        ];
        assert_eq!(
            verify_ebpf_program(&rec_prog, no_maps, None).err(),
            Some(SyscallError::EACCES)
        );

        // Negative: subprogram returning pointer to its own dying stack frame rejected.
        let bad_ret_stack = [
            insn(BPF_JMP | BPF_CALL, 0, BPF_PSEUDO_CALL, 0, 2), // 0: call pc 3
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),      // 1
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),               // 2
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 0, 10, 0, 0),     // 3: r0 = r10 (dying!)
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),               // 4
        ];
        assert_eq!(
            verify_ebpf_program(&bad_ret_stack, no_maps, None).err(),
            Some(SyscallError::EACCES)
        );

        // 2. `BPF_MAP_TYPE_PROG_ARRAY` + `bpf_tail_call` (O(1) trampoline + 33-hop cap + u32 index truncation).
        struct StaticTailTarget(VerifiedEbpfProgram);
        impl BpfTailCallTarget for StaticTailTarget {
            fn prog_type(&self) -> u32 {
                1
            }
            fn execute_single_hop(
                &self,
                ctx: &[u8; BPF_STATIC_CTX_SIZE],
                parent_env: &BpfExecEnv<'_>,
                tail_call_cnt: u32,
                remaining_loop_iters: u64,
            ) -> BpfHopOutcome {
                let mut child_env =
                    parent_env.child_for_tail_call(&[], 1, tail_call_cnt, remaining_loop_iters);
                interpret_ebpf_single_hop(&self.0, ctx, &mut child_env)
            }
        }
        struct TestProgArray(spin::Mutex<[Option<Arc<dyn BpfTailCallTarget>>; 2]>);
        impl BpfMapRuntime for TestProgArray {
            fn map_type(&self) -> u32 {
                BPF_MAP_TYPE_PROG_ARRAY
            }
            fn key_size(&self) -> u32 {
                4
            }
            fn value_size(&self) -> u32 {
                4
            }
            fn lookup_copy(&self, _: &[u8], _: &mut [u8]) -> bool {
                false
            }
            fn update_copy(&self, _: &[u8], _: &[u8], _: u64) -> i64 {
                -22
            }
            fn delete_key(&self, _: &[u8]) -> i64 {
                -22
            }
            fn lookup_tail_call(&self, index: u32) -> Option<Arc<dyn BpfTailCallTarget>> {
                self.0.lock().get(index as usize).and_then(|s| s.clone())
            }
        }
        let callee_raw = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 777),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        let v_callee = verify_ebpf_program(&callee_raw, no_maps, None).expect("callee verify");
        let prog_array = Arc::new(TestProgArray(spin::Mutex::new([
            Some(Arc::new(StaticTailTarget(v_callee))),
            None,
        ])));
        let caller_raw = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 2, BPF_PSEUDO_MAP_FD, 0, 9), // 0..1: r2 = prog_array
            insn(0, 0, 0, 0, 0),
            insn(BPF_LDX | BPF_MEM | BPF_W, 3, 1, 0, 0), // 2: r3 = *(u32*)(ctx + 0) (index)
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_TAIL_CALL), // 3: tail_call(r1, r2, r3)
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 999), // 4: fallback if slot empty
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),        // 5
        ];
        let v_caller = verify_ebpf_program(
            &caller_raw,
            |_| {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_PROG_ARRAY,
                    key_size: 4,
                    value_size: 4,
                    can_read: true,
                    can_write: true,
                })
            },
            None,
        )
        .expect("tail_call caller must verify");
        assert!(v_caller.has_tail_call);
        let _ = jit_compile_x86_64(&v_caller).expect("tail_call JIT must compile");
        let maps_tc: [Arc<dyn BpfMapRuntime>; 1] = [prog_array];
        let mut ctx_idx0 = [0u8; BPF_STATIC_CTX_SIZE];
        let mut env_tc = BpfExecEnv::new(&maps_tc, 0, 1, 0).with_tail_call_meta(1, 0);
        assert_eq!(interpret_ebpf(&v_caller, &ctx_idx0, &mut env_tc), 777);
        // Empty slot 1 falls through to 999.
        ctx_idx0[0..4].copy_from_slice(&1u32.to_ne_bytes());
        let mut env_tc2 = BpfExecEnv::new(&maps_tc, 0, 1, 0).with_tail_call_meta(1, 0);
        assert_eq!(interpret_ebpf(&v_caller, &ctx_idx0, &mut env_tc2), 999);
        // Depth >= BPF_MAX_TAIL_CALLS (33) refuses further tail calls and falls through to 999.
        ctx_idx0[0..4].copy_from_slice(&0u32.to_ne_bytes());
        let mut env_cap =
            BpfExecEnv::new(&maps_tc, 0, 1, 0).with_tail_call_meta(1, BPF_MAX_TAIL_CALLS);
        assert_eq!(interpret_ebpf(&v_caller, &ctx_idx0, &mut env_cap), 999);

        // 2b. Self-tail-calling trampoline loop: verify 33 consecutive hops complete with
        //     O(1) stack and terminate cleanly at `BPF_MAX_TAIL_CALLS` (plus dirty upper-32 R3 truncation).
        struct SelfTailTarget {
            prog: VerifiedEbpfProgram,
            maps: [Arc<dyn BpfMapRuntime>; 1],
            hops: core::sync::atomic::AtomicU32,
        }
        impl BpfTailCallTarget for SelfTailTarget {
            fn prog_type(&self) -> u32 {
                1
            }
            fn execute_single_hop(
                &self,
                ctx: &[u8; BPF_STATIC_CTX_SIZE],
                parent_env: &BpfExecEnv<'_>,
                tail_call_cnt: u32,
                remaining_loop_iters: u64,
            ) -> BpfHopOutcome {
                let _ = self.hops.fetch_update(
                    core::sync::atomic::Ordering::Relaxed,
                    core::sync::atomic::Ordering::Relaxed,
                    |v| v.checked_add(1),
                );
                let mut child_env = parent_env.child_for_tail_call(
                    &self.maps,
                    1,
                    tail_call_cnt,
                    remaining_loop_iters,
                );
                interpret_ebpf_single_hop(&self.prog, ctx, &mut child_env)
            }
        }
        let self_tc_raw = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 2, BPF_PSEUDO_MAP_FD, 0, 9), // 0..1: r2 = prog_array
            insn(0, 0, 0, 0, 0),
            insn(BPF_LD | BPF_DW | BPF_IMM, 3, 0, 0, 0), // 2..3: r3 = 0xdeadbeef_00000000 (upper 32 bits dirty!)
            insn(0, 0, 0, 0, 0xdead_beefu32 as i32),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_TAIL_CALL), // 4: tail_call(ctx, prog_array, 0)
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 4242),      // 5: returned after 33rd hop cap
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),                  // 6
        ];
        let v_self_tc = verify_ebpf_program(
            &self_tc_raw,
            |_| {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_PROG_ARRAY,
                    key_size: 4,
                    value_size: 4,
                    can_read: true,
                    can_write: true,
                })
            },
            None,
        )
        .expect("self tail_call must verify");
        let self_pa = Arc::new(TestProgArray(spin::Mutex::new([None, None])));
        let self_target = Arc::new(SelfTailTarget {
            prog: v_self_tc,
            maps: [self_pa.clone()],
            hops: core::sync::atomic::AtomicU32::new(0),
        });
        self_pa.0.lock()[0] = Some(self_target.clone());
        let mut env_self_tc = BpfExecEnv::new(&self_target.maps, 0, 1, 0).with_tail_call_meta(1, 0);
        assert_eq!(
            interpret_ebpf(&self_target.prog, &ctx_idx0, &mut env_self_tc),
            4242
        );
        assert_eq!(
            self_target.hops.load(core::sync::atomic::Ordering::Relaxed),
            BPF_MAX_TAIL_CALLS
        );
        self_pa.0.lock()[0] = None; // break test cycle

        // 3. `bpf_ringbuf_reserve` + direct `BPF_ST` + `submit` / `discard` + leak/UAF rejection.
        struct MockRb {
            next_pos: spin::Mutex<u64>,
            committed: spin::Mutex<alloc::vec::Vec<alloc::vec::Vec<u8>>>,
            discarded: spin::Mutex<u32>,
        }
        impl BpfMapRuntime for MockRb {
            fn map_type(&self) -> u32 {
                BPF_MAP_TYPE_RINGBUF
            }
            fn key_size(&self) -> u32 {
                0
            }
            fn value_size(&self) -> u32 {
                0
            }
            fn lookup_copy(&self, _: &[u8], _: &mut [u8]) -> bool {
                false
            }
            fn update_copy(&self, _: &[u8], _: &[u8], _: u64) -> i64 {
                -22
            }
            fn delete_key(&self, _: &[u8]) -> i64 {
                -22
            }
            fn ringbuf_reserve(&self, size: u32, flags: u64) -> Option<u64> {
                if flags != 0 || size == 0 {
                    return None;
                }
                let mut p = self.next_pos.lock();
                let pos = *p;
                *p += u64::from(size);
                Some(pos)
            }
            fn ringbuf_commit(&self, _rec_pos: u64, data: &[u8], _flags: u64) {
                self.committed.lock().push(data.to_vec());
            }
            fn ringbuf_discard(&self, _rec_pos: u64, _size: u32, _flags: u64) {
                *self.discarded.lock() += 1;
            }
            fn ringbuf_query(&self, _flags: u64) -> u64 {
                4096
            }
        }
        let rb_meta = |_| {
            Ok(BpfMapMeta {
                map_idx: 0,
                map_type: BPF_MAP_TYPE_RINGBUF,
                key_size: 0,
                value_size: 0,
                can_read: true,
                can_write: true,
            })
        };
        let rb_prog = [
            // Reserve 4 bytes, NULL-check, write 0x4556494c ("LIVE"), submit; then reserve 4 & discard.
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5), // 0..1
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4), // 2
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 0), // 3
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_RESERVE), // 4
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 3, 0),   // 5: if r0 == 0 goto 9
            insn(BPF_ST | BPF_MEM | BPF_W, 0, 0, 0, 0x4556_494c), // 6: "LIVE"
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 0, 0, 0), // 7
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0), // 8 -> oops need call before pc 9!
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        // Build clean reserve+submit + reserve+discard sequence.
        let _ = rb_prog;
        let rb_prog_ok = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5), // 0..1
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4), // 2
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 0), // 3
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_RESERVE), // 4
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 4, 0),   // 5: if r0 == 0 goto 10
            insn(BPF_ST | BPF_MEM | BPF_W, 0, 0, 0, 0x4556_494c), // 6: "LIVE"
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 0, 0, 0), // 7
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0), // 8
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_SUBMIT), // 9
            // Second reservation -> discard!
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5), // 10..11
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4), // 12
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 0), // 13
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_RESERVE), // 14
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 3, 0),   // 15: if r0 == 0 goto 19
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 0, 0, 0), // 16
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0), // 17
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_DISCARD), // 18
            // Query ring size -> returns 4096.
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5), // 19..20
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 1), // 21: BPF_RB_RING_SIZE
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_QUERY), // 22
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),          // 23
        ];
        let v_rb = verify_ebpf_program(&rb_prog_ok, rb_meta, None)
            .expect("ringbuf reserve+submit+discard+query must verify");
        let _ = jit_compile_x86_64(&v_rb).expect("ringbuf reserve JIT must compile");
        let mock_rb = Arc::new(MockRb {
            next_pos: spin::Mutex::new(0),
            committed: spin::Mutex::new(alloc::vec::Vec::new()),
            discarded: spin::Mutex::new(0),
        });
        let maps_rb: [Arc<dyn BpfMapRuntime>; 1] = [mock_rb.clone()];
        let mut env_rb = BpfExecEnv::new(&maps_rb, 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_rb, &ctx, &mut env_rb), 4096);
        assert_eq!(mock_rb.committed.lock().as_slice(), &[b"LIVE".to_vec()]);
        assert_eq!(*mock_rb.discarded.lock(), 1);

        // Negative: leaked ringbuf reservation at EXIT rejected.
        let leak_rb = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_RESERVE),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert_eq!(
            verify_ebpf_program(&leak_rb, rb_meta, None).err(),
            Some(SyscallError::EACCES)
        );

        // Negative: use-after-submit / double-submit rejected.
        let double_submit = [
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 5), // 0..1
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4), // 2
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 3, 0, 0, 0), // 3
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_RESERVE), // 4
            insn(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 6, 0),   // 5: if r0 == 0 goto 12
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 6, 0, 0, 0), // 6: save ptr in r6
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 6, 0, 0), // 7
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0), // 8
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_SUBMIT), // 9: invalidates r6!
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 6, 0, 0), // 10: UAF read of r6!
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_RINGBUF_SUBMIT), // 11
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 0), // 12
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),          // 13
        ];
        assert_eq!(
            verify_ebpf_program(&double_submit, rb_meta, None).err(),
            Some(SyscallError::EACCES)
        );

        // 4. `bpf_probe_read_kernel` & `bpf_probe_read_user` with safe fault handling.
        fn mock_kern_read(dst: &mut [u8], addr: u64) -> Result<(), i64> {
            if addr == 0xffff_8880_0000_1000 && dst.len() == 4 {
                dst.copy_from_slice(&0x1234_5678u32.to_ne_bytes());
                Ok(())
            } else {
                Err(-14)
            }
        }
        fn mock_user_read(dst: &mut [u8], addr: u64) -> Result<(), i64> {
            if addr == 0x0000_7000_0000_0000 && dst.len() == 4 {
                dst.copy_from_slice(&0x0000_000au32.to_ne_bytes());
                Ok(())
            } else {
                Err(-14)
            }
        }
        let probe_prog = [
            // probe_read_kernel(r10 - 8, 4, ctx[0..8])
            insn(BPF_LDX | BPF_MEM | BPF_DW, 6, 1, 0, 0), // 0: r6 = kern_addr
            insn(BPF_LDX | BPF_MEM | BPF_DW, 7, 1, 8, 0), // 1: r7 = user_addr
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0), // 2
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, -8), // 3
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4), // 4
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 3, 6, 0, 0), // 5
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_PROBE_READ_KERNEL), // 6
            // probe_read_user(r10 - 4, 4, user_addr)
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 1, 10, 0, 0), // 7
            insn(BPF_ALU64 | BPF_ADD | BPF_K, 1, 0, 0, -4), // 8
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 4),  // 9
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 3, 7, 0, 0),  // 10
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_PROBE_READ_USER), // 11
            // Return *(u32*)(r10 - 8) + *(u32*)(r10 - 4)
            insn(BPF_LDX | BPF_MEM | BPF_W, 0, 10, -8, 0), // 12
            insn(BPF_LDX | BPF_MEM | BPF_W, 2, 10, -4, 0), // 13
            insn(BPF_ALU64 | BPF_ADD | BPF_X, 0, 2, 0, 0), // 14
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),          // 15
        ];
        // Unprivileged / non-tracing policy (`allow_probe_read = false`) MUST reject probe_read_*.
        assert_eq!(
            verify_ebpf_program(&probe_prog, no_maps, None).err(),
            Some(SyscallError::EACCES)
        );
        let v_probe = verify_ebpf_program_with_policy(&probe_prog, no_maps, None, true)
            .expect("probe_read_kernel/user must verify with tracing policy");
        let _ = jit_compile_x86_64(&v_probe).expect("probe_read JIT must compile");
        let mut ctx_p = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_p[0..8].copy_from_slice(&0xffff_8880_0000_1000u64.to_ne_bytes());
        ctx_p[8..16].copy_from_slice(&0x0000_7000_0000_0000u64.to_ne_bytes());
        let mut env_p = BpfExecEnv::new(&[], 0, 1, 0)
            .with_probe_readers(Some(mock_kern_read), Some(mock_user_read));
        assert_eq!(interpret_ebpf(&v_probe, &ctx_p, &mut env_p), 0x1234_5682);
        // Generic `BPF_FUNC_PROBE_READ` must route low user addresses to `probe_read_user_fn`
        // even when `probe_read_kernel_fn` is also installed (P2-1).
        let mut probe_dst = [0u8; 4];
        let rc_user = jit_helper_probe_read(
            probe_dst.as_mut_ptr() as usize as u64,
            4,
            0x0000_7000_0000_0000,
            0,
            0,
            &mut env_p as *mut BpfExecEnv<'_> as *mut (),
        );
        assert_eq!(rc_user, 0);
        assert_eq!(u32::from_ne_bytes(probe_dst), 0x0000_000a);
        // Invalid addresses fault safely (-EFAULT) and zero-fill destination stack slots -> 0.
        let mut env_bad = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_probe, &ctx_p, &mut env_bad), 0);
    }

    #[test]
    fn ebpf_xdp_redirect_and_redirect_map_verifier_and_runtime() {
        struct MockRedirectMap {
            map_type: u32,
            slots: [u32; 4],
        }
        impl BpfMapRuntime for MockRedirectMap {
            fn map_type(&self) -> u32 {
                self.map_type
            }
            fn key_size(&self) -> u32 {
                4
            }
            fn value_size(&self) -> u32 {
                4
            }
            fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool {
                if key.len() != 4 || out.len() < 4 {
                    return false;
                }
                let idx = u32::from_ne_bytes(key.try_into().unwrap()) as usize;
                let Some(&val) = self.slots.get(idx) else {
                    return false;
                };
                out[..4].copy_from_slice(&val.to_ne_bytes());
                true
            }
            fn update_copy(&self, _key: &[u8], _val: &[u8], _flags: u64) -> i64 {
                -22
            }
            fn delete_key(&self, _key: &[u8]) -> i64 {
                -22
            }
        }

        // 1. Direct bpf_redirect(ifindex=7, flags=0) rejected without XDP policy, accepted with it.
        let direct_prog = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 1, 0, 0, 7),
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 2, 0, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_REDIRECT),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        assert_eq!(
            verify_ebpf_program(&direct_prog, |_| Err(SyscallError::EBADF), None).err(),
            Some(SyscallError::EACCES)
        );
        let v_direct = verify_ebpf_program_with_options(
            &direct_prog,
            |_| Err(SyscallError::EBADF),
            None,
            false,
            true,
        )
        .expect("bpf_redirect verifies for XDP");
        let _ = jit_compile_x86_64(&v_direct).expect("bpf_redirect JIT compiles");
        let ctx = [0u8; BPF_STATIC_CTX_SIZE];
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_direct, &ctx, &mut env), 4);
        assert_eq!(env.xdp_redirect(), (BPF_XDP_REDIRECT_DEV, 7));

        // 2. bpf_redirect_map with DEVMAP and CPUMAP, plus fallback action on empty slot.
        let map_redirect_prog = [
            // r6 = ctx (first u32 is lookup key, second u32 is flags)
            insn(BPF_LDX | BPF_MEM | BPF_W, 6, 1, 0, 0),
            insn(BPF_LDX | BPF_MEM | BPF_W, 7, 1, 4, 0),
            insn(BPF_LD | BPF_DW | BPF_IMM, 1, BPF_PSEUDO_MAP_FD, 0, 10),
            insn(0, 0, 0, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 2, 6, 0, 0),
            insn(BPF_ALU64 | BPF_MOV | BPF_X, 3, 7, 0, 0),
            insn(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_REDIRECT_MAP),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        // Reject HASH map passed to bpf_redirect_map.
        assert_eq!(
            verify_ebpf_program_with_options(
                &map_redirect_prog,
                |_| Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_HASH,
                    key_size: 4,
                    value_size: 4,
                    can_read: true,
                    can_write: true,
                }),
                None,
                false,
                true,
            )
            .err(),
            Some(SyscallError::EACCES)
        );
        // Verify with DEVMAP.
        let v_dev = verify_ebpf_program_with_options(
            &map_redirect_prog,
            |_| {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_DEVMAP,
                    key_size: 4,
                    value_size: 4,
                    can_read: true,
                    can_write: true,
                })
            },
            None,
            false,
            true,
        )
        .expect("DEVMAP redirect_map verifies");
        let _ = jit_compile_x86_64(&v_dev).expect("DEVMAP redirect_map JIT compiles");
        let devmap: Arc<dyn BpfMapRuntime> = Arc::new(MockRedirectMap {
            map_type: BPF_MAP_TYPE_DEVMAP,
            slots: [0, 42, 0, 0],
        });
        let maps = [devmap];
        let mut ctx_hit = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_hit[0..4].copy_from_slice(&1u32.to_ne_bytes()); // key=1 -> ifindex=42
        ctx_hit[4..8].copy_from_slice(&2u32.to_ne_bytes()); // fallback=XDP_PASS
        let mut env_hit = BpfExecEnv::new(&maps, 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_dev, &ctx_hit, &mut env_hit), 4);
        assert_eq!(env_hit.xdp_redirect(), (BPF_XDP_REDIRECT_DEV, 42));

        // Empty slot returns fallback action (XDP_PASS=2) with no redirect target.
        let mut ctx_miss = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_miss[0..4].copy_from_slice(&0u32.to_ne_bytes()); // key=0 -> empty (0)
        ctx_miss[4..8].copy_from_slice(&2u32.to_ne_bytes()); // fallback=XDP_PASS
        let mut env_miss = BpfExecEnv::new(&maps, 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_dev, &ctx_miss, &mut env_miss), 2);
        assert_eq!(env_miss.xdp_redirect(), (BPF_XDP_REDIRECT_NONE, 0));

        // Verify with CPUMAP (key=2, qsize=128 -> redirect to CPU 2).
        let v_cpu = verify_ebpf_program_with_options(
            &map_redirect_prog,
            |_| {
                Ok(BpfMapMeta {
                    map_idx: 0,
                    map_type: BPF_MAP_TYPE_CPUMAP,
                    key_size: 4,
                    value_size: 4,
                    can_read: true,
                    can_write: true,
                })
            },
            None,
            false,
            true,
        )
        .expect("CPUMAP redirect_map verifies");
        let cpumap: Arc<dyn BpfMapRuntime> = Arc::new(MockRedirectMap {
            map_type: BPF_MAP_TYPE_CPUMAP,
            slots: [0, 0, 128, 0],
        });
        let cmaps = [cpumap];
        let mut ctx_cpu = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_cpu[0..4].copy_from_slice(&2u32.to_ne_bytes());
        ctx_cpu[4..8].copy_from_slice(&1u32.to_ne_bytes()); // fallback=XDP_DROP
        let mut env_cpu = BpfExecEnv::new(&cmaps, 0, 1, 0);
        assert_eq!(interpret_ebpf(&v_cpu, &ctx_cpu, &mut env_cpu), 4);
        assert_eq!(env_cpu.xdp_redirect(), (BPF_XDP_REDIRECT_CPU, 2));
    }

    #[test]
    fn cbpf_prunes_unreachable_trailing_ret_like_systemd_udev() {
        fn cbpf(code: u16, jt: u8, jf: u8, k: u32) -> [u8; 8] {
            let mut out = [0u8; 8];
            out[0..2].copy_from_slice(&code.to_ne_bytes());
            out[2] = jt;
            out[3] = jf;
            out[4..8].copy_from_slice(&k.to_ne_bytes());
            out
        }

        // Exact 8-instruction classic BPF filter installed by systemd/libudev1
        // on NETLINK_KOBJECT_UEVENT sockets, including the unreachable fallback
        // RET at index 7.
        let udev_prog = [
            cbpf(0x0020, 0, 0, 0x8),         // LD W [8] (magic)
            cbpf(0x0015, 1, 0, 0xfeed_cafe), // JEQ 0xfeedcafe -> [3], else [2]
            cbpf(0x0006, 0, 0, 0xffff_ffff), // RET 0xffffffff (pass non-libudev)
            cbpf(0x0020, 0, 0, 0x18),        // LD W [24] (subsystem hash)
            cbpf(0x0015, 0, 1, 0xc1a2_8470), // JEQ hash -> [5], else [6]
            cbpf(0x0006, 0, 0, 0xffff_ffff), // RET 0xffffffff (match)
            cbpf(0x0006, 0, 0, 0x0),         // RET 0 (drop)
            cbpf(0x0006, 0, 0, 0xffff_ffff), // Unreachable fallback RET
        ];
        let ebpf = translate_cbpf_to_ebpf(&udev_prog).expect("udev cBPF translates");
        let verified = verify_ebpf_program(ebpf.as_slice(), |_| Err(SyscallError::EBADF), None)
            .expect("pruned udev cBPF verifies cleanly");
        let _ = jit_compile_x86_64(&verified).expect("udev cBPF JIT compiles");

        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        // 1. Matching libudev header -> accept (0xffffffff).
        let mut ctx_match = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_match[0..4].copy_from_slice(&40u32.to_ne_bytes());
        ctx_match[16 + 8..16 + 12].copy_from_slice(&0xfeed_cafeu32.to_be_bytes());
        ctx_match[16 + 24..16 + 28].copy_from_slice(&0xc1a2_8470u32.to_be_bytes());
        assert_eq!(
            interpret_ebpf(&verified, &ctx_match, &mut env) as u32,
            u32::MAX
        );

        // 2. Mismatched subsystem hash -> drop (0).
        let mut ctx_drop = ctx_match;
        ctx_drop[16 + 24..16 + 28].copy_from_slice(&0x1234_5678u32.to_be_bytes());
        assert_eq!(interpret_ebpf(&verified, &ctx_drop, &mut env), 0);

        // 3. Unreachable invalid opcode is still rejected fail-closed.
        let bad_dead = [cbpf(0x0006, 0, 0, 0xffff_ffff), cbpf(0xffff, 0, 0, 0)];
        assert_eq!(
            translate_cbpf_to_ebpf(&bad_dead).err(),
            Some(SyscallError::EINVAL)
        );

        // 4. Missing RET fallthrough (even with has_abs_load) and dead DIV/MOD by 0 are rejected.
        let missing_ret = [cbpf(0x0030, 0, 0, 0), cbpf(0x0000, 0, 0, 42)];
        assert_eq!(
            translate_cbpf_to_ebpf(&missing_ret).err(),
            Some(SyscallError::EINVAL)
        );
        let dead_div_zero = [
            cbpf(0x0006, 0, 0, 1),
            cbpf(0x0034, 0, 0, 0),
            cbpf(0x0006, 0, 0, 0),
        ];
        assert_eq!(
            translate_cbpf_to_ebpf(&dead_div_zero).err(),
            Some(SyscallError::EINVAL)
        );
    }

    #[test]
    fn cbpf_diamond_verifies_in_linear_time_and_memory() {
        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        fn cbpf(code: u16, jt: u8, jf: u8, k: u32) -> [u8; 8] {
            let mut out = [0u8; 8];
            out[0..2].copy_from_slice(&code.to_ne_bytes());
            out[2] = jt;
            out[3] = jf;
            out[4..8].copy_from_slice(&k.to_ne_bytes());
            out
        }

        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let owner =
            mm::heap_admission::HeapOwner::try_new_for_uid(44101).expect("cbpf test heap owner");
        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner)));
        let _owner_guard = CurrentOwnerGuard;

        // 64-stage classic BPF diamond: 2^64 control-flow paths under naive DFS,
        // verified in O(n) time and O(n) admitted CoreProcess memory by `verify_socket_cbpf`.
        const STAGES: usize = 64;
        let mut diamond = Vec::with_capacity(1 + STAGES * 2 + 1);
        diamond.push(cbpf(0x0020, 0, 0, 0)); // LD W [0]
        for stage in 0..STAGES {
            // If A == stage: fall through to ADD K 1; else skip ADD K 1.
            diamond.push(cbpf(0x0015, 0, 1, stage as u32));
            diamond.push(cbpf(0x0004, 0, 0, 1));
        }
        diamond.push(cbpf(0x0016, 0, 0, 0)); // RET A

        let verified = verify_socket_cbpf(&diamond).expect("64-stage cBPF diamond verifies");
        // Admitted memory for the verified program must be linear in instruction count.
        let retained = owner.snapshot().used_bytes;
        assert!(
            retained > 0 && retained < 32 * 1024,
            "expected linear CoreProcess footprint for 64-stage cBPF diamond, got {retained} bytes"
        );

        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        let mut ctx_zero = [0u8; BPF_STATIC_CTX_SIZE];
        ctx_zero[0..4].copy_from_slice(&16u32.to_ne_bytes());
        ctx_zero[16..20].copy_from_slice(&0u32.to_be_bytes());
        // Starting at 0 matches every stage 0..64 in sequence -> returns 64.
        assert_eq!(
            interpret_ebpf(&verified, &ctx_zero, &mut env),
            STAGES as u64
        );

        let mut ctx_miss = ctx_zero;
        ctx_miss[16..20].copy_from_slice(&999u32.to_be_bytes());
        // Starting at 999 misses every stage -> returns 999 unchanged.
        assert_eq!(interpret_ebpf(&verified, &ctx_miss, &mut env), 999);

        drop(verified);
        assert_eq!(
            owner.snapshot().used_bytes,
            0,
            "dropping verified cBPF program must return CoreProcess charge to zero"
        );

        // Scratch memory (`BPF_ST` 0x0002) and out-of-range jumps remain rejected fail-closed.
        let scratch_store = [cbpf(0x0002, 0, 0, 0), cbpf(0x0006, 0, 0, 1)];
        assert_eq!(
            verify_socket_cbpf(&scratch_store).err(),
            Some(SyscallError::EINVAL)
        );
        let oob_jump = [cbpf(0x0015, 5, 0, 0), cbpf(0x0006, 0, 0, 1)];
        assert_eq!(
            verify_socket_cbpf(&oob_jump).err(),
            Some(SyscallError::EINVAL)
        );
    }

    #[test]
    fn ebpf_verifier_accounts_frames_and_bounds_diamond_states() {
        struct CurrentOwnerGuard;
        impl Drop for CurrentOwnerGuard {
            fn drop(&mut self) {
                mm::heap_admission::set_current_owner(None);
            }
        }

        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let owner =
            mm::heap_admission::HeapOwner::try_new_for_uid(44102).expect("ebpf test heap owner");
        mm::heap_admission::set_current_owner(Some(Arc::clone(&owner)));
        let _owner_guard = CurrentOwnerGuard;

        // 24-stage eBPF diamond where both branches leave registers identical at
        // reconvergence: PC-indexed `visits` must deduplicate linearly instead of
        // exploring 2^24 states and hitting `BPF_MAX_VERIFIER_STATES`.
        const STAGES: usize = 24;
        let mut prog = Vec::with_capacity(2 + STAGES * 2 + 1);
        prog.push(insn(BPF_LDX | BPF_MEM | BPF_W, 2, 1, 0, 0)); // r2 = *(u32*)(ctx + 0)
        prog.push(insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 7)); // r0 = 7
        for _ in 0..STAGES {
            // If r2 == 0, skip the redundant `r0 = 7`; both paths reconverge with r0 = 7.
            prog.push(insn(BPF_JMP | BPF_JEQ | BPF_K, 2, 0, 1, 0));
            prog.push(insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 7));
        }
        prog.push(insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));

        let verified = verify_ebpf_program(&prog, |_| Err(SyscallError::EBADF), None)
            .expect("24-stage eBPF diamond must deduplicate linearly");
        let mut env = BpfExecEnv::new(&[], 0, 1, 0);
        let ctx = [0u8; BPF_STATIC_CTX_SIZE];
        assert_eq!(interpret_ebpf(&verified, &ctx, &mut env), 7);
        drop(verified);
        assert_eq!(owner.snapshot().used_bytes, 0);

        // Directly verify that `VerifierState` frames are admitted under `owner`
        // (and released cleanly on drop).
        let entry_state = VerifierState::entry().expect("verifier entry state");
        let single_frame_bytes = owner.snapshot().used_bytes;
        assert!(
            single_frame_bytes >= core::mem::size_of::<CallFrame>(),
            "VerifierState::entry must charge CallFrame backing, got {single_frame_bytes} bytes"
        );
        let cloned_state = entry_state.try_clone().expect("clone verifier state");
        assert!(
            owner.snapshot().used_bytes >= single_frame_bytes.saturating_mul(2),
            "VerifierState::try_clone must charge cloned CallFrame backing"
        );
        drop((cloned_state, entry_state));
        assert_eq!(owner.snapshot().used_bytes, 0);

        // Leave calibrated headroom on `owner` that is large enough for Pass 1
        // decode (`insns` + `is_imm64_second` + `subprog_starts`) and a tiny
        // 2-instruction program to verify cleanly, but strictly smaller than
        // the Pass 2 `visits` + `CallFrame` snapshots needed for the 51-insn
        // diamond program (`prog`).
        let headroom = single_frame_bytes
            .saturating_mul(6)
            .saturating_add(prog.len().saturating_mul(64));
        let non_exec = mm::heap_admission::runtime_owner_non_exec_bytes();
        assert!(
            non_exec > headroom,
            "owner non-exec budget ({non_exec}) must exceed calibrated headroom ({headroom})"
        );
        let fill = non_exec - headroom;
        let p_part = (fill / 2).min(256 * 1024);
        let r_part = (fill - p_part) / 2;
        let c_part = fill - p_part - r_part;
        let f_pipe = mm::heap_admission::try_reserve_owned(
            mm::HeapClass::Pipe,
            p_part,
            Some(Arc::clone(&owner)),
        )
        .expect("pipe filler");
        let f_ram = mm::heap_admission::try_reserve_owned(
            mm::HeapClass::RamFs,
            r_part,
            Some(Arc::clone(&owner)),
        )
        .expect("ramfs filler");
        let f_cov = mm::heap_admission::try_reserve_owned(
            mm::HeapClass::Coverage,
            c_part,
            Some(Arc::clone(&owner)),
        )
        .expect("coverage filler");

        // 1) A tiny 2-instruction program still verifies cleanly inside `headroom`.
        let tiny_prog = [
            insn(BPF_ALU64 | BPF_MOV | BPF_K, 0, 0, 0, 7),
            insn(BPF_JMP | BPF_EXIT, 0, 0, 0, 0),
        ];
        let tiny_verified = verify_ebpf_program(&tiny_prog, |_| Err(SyscallError::EBADF), None)
            .expect("tiny program must succeed within calibrated headroom");
        drop(tiny_verified);

        // 2) A same-length program with an invalid register on its final slot
        //    completes all Pass 1 allocations (`insns`/`is_imm64_second`/`subprog_starts`)
        //    and fails with `EACCES` (not `ENOMEM`), proving Pass 1 fits in `headroom`.
        let mut bad_reg_prog = prog.clone();
        bad_reg_prog[prog.len() - 1] = insn(BPF_ALU64 | BPF_MOV | BPF_K, 15, 0, 0, 0);
        assert_eq!(
            verify_ebpf_program(&bad_reg_prog, |_| Err(SyscallError::EBADF), None).err(),
            Some(SyscallError::EACCES)
        );

        // 3) The full 51-insn diamond program now fails with `ENOMEM` specifically
        //    when Pass 2 allocates admitted verifier frames and `visits` state tables.
        assert_eq!(
            verify_ebpf_program(&prog, |_| Err(SyscallError::EBADF), None).err(),
            Some(SyscallError::ENOMEM)
        );
        drop((f_pipe, f_ram, f_cov));
        assert_eq!(owner.snapshot().used_bytes, 0);
    }
}
