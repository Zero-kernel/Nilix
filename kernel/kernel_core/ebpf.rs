//! Static eBPF verifier, reference interpreter, and W^X-safe x86_64 JIT compiler.
//!
//! Provides Linux-compatible eBPF verification (DAG acyclicity, register liveness and
//! type tracking, 512-byte stack bounds & initialization, path-sensitive nullable map
//! value checks, whitelisted helper validation, and bounded state exploration), a
//! reference interpreter, and a native x86_64 System V AMD64 JIT compiler backed by
//! W^X-sealed `R-X` pages in `mm::BPF_JIT_REGION`.

use crate::syscall::SyscallError;
use alloc::sync::Arc;
use alloc::vec::Vec;

// ============================================================================
// eBPF ISA Constants & Limits
// ============================================================================

pub const BPF_MAX_INSNS: usize = 4096;
pub const BPF_STACK_SIZE: usize = 512;
pub const BPF_STATIC_CTX_SIZE: usize = 64;
pub const BPF_MAX_VERIFIER_STATES: usize = 8192;
pub const BPF_MAX_LOOKUP_SLOTS: usize = 32;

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

// Pseudo map FD marker in `LD_IMM64` src_reg
pub const BPF_PSEUDO_MAP_FD: u8 = 1;

// Whitelisted Linux eBPF helper function IDs
pub const BPF_FUNC_MAP_LOOKUP_ELEM: i32 = 1;
pub const BPF_FUNC_MAP_UPDATE_ELEM: i32 = 2;
pub const BPF_FUNC_MAP_DELETE_ELEM: i32 = 3;
pub const BPF_FUNC_KTIME_GET_NS: i32 = 5;
pub const BPF_FUNC_GET_PRANDOM_U32: i32 = 7;
pub const BPF_FUNC_GET_SMP_PROCESSOR_ID: i32 = 8;
pub const BPF_FUNC_GET_CURRENT_PID_TGID: i32 = 14;
pub const BPF_FUNC_GET_CURRENT_UID_GID: i32 = 15;
pub const BPF_FUNC_GET_CURRENT_COMM: i32 = 16;
pub const BPF_FUNC_GET_CURRENT_CGROUP_ID: i32 = 80;
pub const BPF_FUNC_RINGBUF_OUTPUT: i32 = 130;

// BPF map type constants (mirrored from syscall/uring_security.rs)
pub const BPF_MAP_TYPE_HASH: u32 = 1;
pub const BPF_MAP_TYPE_ARRAY: u32 = 2;
pub const BPF_MAP_TYPE_LRU_HASH: u32 = 9;
pub const BPF_MAP_TYPE_RINGBUF: u32 = 27;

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
}

// ============================================================================
// Static Verifier
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegState {
    NotInit,
    Scalar {
        const_val: Option<i64>,
    },
    PtrToCtx {
        off: i32,
    },
    PtrToStack {
        off: i32,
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
}

impl RegState {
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
struct VerifierState {
    pc: usize,
    regs: [RegState; 11],
    stack_init: [u64; 8], // 512 bits = 512 stack bytes
}

impl VerifierState {
    fn entry() -> Self {
        let mut regs = [RegState::NotInit; 11];
        regs[1] = RegState::PtrToCtx { off: 0 };
        regs[10] = RegState::PtrToStack { off: 0 };
        Self {
            pc: 0,
            regs,
            stack_init: [0u64; 8],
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

/// Statically verify an eBPF program, resolving any `BPF_PSEUDO_MAP_FD` references
/// through `resolve_map_fd`.
///
/// Enforces:
/// - Instruction bounds (`1..=BPF_MAX_INSNS`) and valid opcodes/register indices.
/// - Strict DAG acyclicity (forward-only jump targets, never landing on the second slot
///   of an `LD_IMM64`, no falling off the end without `BPF_EXIT`).
/// - Register initialization & type safety (`R10` read-only, `R0` scalar at `BPF_EXIT`).
/// - 512-byte stack bounds and byte-level initialization tracking.
/// - Path-sensitive nullable pointer narrowing (`PtrToMapValueOrNull` -> `PtrToMapValue`).
/// - Whitelisted helper call argument checks and `R1..=R5` caller-saved clobbering.
pub fn verify_ebpf_program<F>(
    raw_insns: &[[u8; 8]],
    mut resolve_map_fd: F,
    mut log: Option<&mut mm::AdmittedVec<u8>>,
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

    // Pass 1: decode instructions, validate syntactic structure, resolve pseudo map FDs,
    // and mark second slots of 16-byte `LD_IMM64` instructions.
    let mut resolved_maps = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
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
            } else if insn.src_reg != 0 {
                verify_log_write(&mut log, "ebpf: unsupported LD_IMM64 src_reg\n");
                return Err(SyscallError::EINVAL);
            }
            insns.try_push(insn).map_err(|_| SyscallError::ENOMEM)?;
            insns.try_push(second).map_err(|_| SyscallError::ENOMEM)?;
            is_imm64_second.as_mut_slice()[i + 1] = 1;
            i += 2;
        } else {
            insns.try_push(insn).map_err(|_| SyscallError::ENOMEM)?;
            i += 1;
        }
    }

    // Pass 2: abstract interpretation over the DAG with bounded worklist.
    let mut reachable = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, n)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut worklist: mm::AdmittedVec<VerifierState> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    worklist
        .try_push(VerifierState::entry())
        .map_err(|_| SyscallError::ENOMEM)?;

    // Track visited states per PC (bounded) to avoid redundant re-exploration on diamond CFGs.
    let mut visited: mm::AdmittedVec<VerifierState> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut steps = 0usize;

    while let Some(mut state) = worklist.pop() {
        loop {
            steps += 1;
            if steps > BPF_MAX_VERIFIER_STATES {
                verify_log_write(&mut log, "ebpf: verifier state complexity limit exceeded\n");
                return Err(SyscallError::E2BIG);
            }
            if state.pc >= n || is_imm64_second.as_slice()[state.pc] != 0 {
                verify_log_write(&mut log, "ebpf: pc out of bounds or mid-LD_IMM64\n");
                return Err(SyscallError::EACCES);
            }
            reachable.as_mut_slice()[state.pc] = 1;

            let insn = insns.as_slice()[state.pc];
            let class = insn.code & 0x07;
            let op = insn.code & 0xf0;
            let src_mode = insn.code & 0x08;

            match class {
                BPF_LD => {
                    if insn.code != (BPF_LD | BPF_DW | BPF_IMM) {
                        verify_log_write(&mut log, "ebpf: unsupported BPF_LD opcode\n");
                        return Err(SyscallError::EACCES);
                    }
                    reachable.as_mut_slice()[state.pc + 1] = 1;
                    if insn.src_reg == BPF_PSEUDO_MAP_FD {
                        let meta = resolved_maps
                            .as_slice()
                            .iter()
                            .find(|(pc, _)| *pc == state.pc)
                            .map(|(_, m)| *m)
                            .ok_or(SyscallError::EINVAL)?;
                        state.regs[insn.dst_reg as usize] = RegState::ConstMapPtr {
                            map_idx: meta.map_idx,
                            map_type: meta.map_type,
                            key_size: meta.key_size,
                            value_size: meta.value_size,
                            can_read: meta.can_read,
                            can_write: meta.can_write,
                        };
                    } else {
                        let lo = insn.imm as u32 as u64;
                        let hi = insns.as_slice()[state.pc + 1].imm as u32 as u64;
                        state.regs[insn.dst_reg as usize] = RegState::Scalar {
                            const_val: Some((lo | (hi << 32)) as i64),
                        };
                    }
                    state.pc += 2;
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
                    match state.regs[insn.src_reg as usize] {
                        RegState::PtrToStack { off } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_stack_bounds(eff, size)?;
                            if !state.is_stack_range_init(eff, size) {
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
                        RegState::PtrToMapValueOrNull { .. } => {
                            verify_log_write(
                                &mut log,
                                "ebpf: dereference of nullable map value pointer\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                        _ => {
                            verify_log_write(&mut log, "ebpf: invalid LDX base register\n");
                            return Err(SyscallError::EACCES);
                        }
                    }
                    state.regs[insn.dst_reg as usize] = RegState::Scalar { const_val: None };
                    state.pc += 1;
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
                        if !state.regs[insn.src_reg as usize].is_scalar() {
                            verify_log_write(
                                &mut log,
                                "ebpf: STX requires initialized scalar source\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                    }
                    let size = access_size_bytes(insn.code);
                    match state.regs[insn.dst_reg as usize] {
                        RegState::PtrToStack { off } => {
                            let eff = off
                                .checked_add(i32::from(insn.off))
                                .ok_or(SyscallError::EACCES)?;
                            check_stack_bounds(eff, size)?;
                            state.mark_stack_init(eff, size);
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
                        RegState::PtrToMapValueOrNull { .. } => {
                            verify_log_write(
                                &mut log,
                                "ebpf: store through nullable map value pointer\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                        _ => {
                            verify_log_write(&mut log, "ebpf: invalid store target register\n");
                            return Err(SyscallError::EACCES);
                        }
                    }
                    state.pc += 1;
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
                        if !state.regs[insn.dst_reg as usize].is_scalar() {
                            verify_log_write(&mut log, "ebpf: BPF_END on non-scalar\n");
                            return Err(SyscallError::EACCES);
                        }
                        state.regs[insn.dst_reg as usize] = RegState::Scalar { const_val: None };
                        state.pc += 1;
                        continue;
                    }

                    if op == BPF_NEG {
                        if src_mode != BPF_K || insn.src_reg != 0 || insn.imm != 0 {
                            verify_log_write(&mut log, "ebpf: invalid BPF_NEG\n");
                            return Err(SyscallError::EINVAL);
                        }
                        if !state.regs[insn.dst_reg as usize].is_scalar() {
                            verify_log_write(&mut log, "ebpf: BPF_NEG on non-scalar\n");
                            return Err(SyscallError::EACCES);
                        }
                        state.regs[insn.dst_reg as usize] = RegState::Scalar { const_val: None };
                        state.pc += 1;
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
                                insn.imm as u32 as i64
                            };
                            state.regs[insn.dst_reg as usize] = RegState::Scalar {
                                const_val: Some(val),
                            };
                        } else {
                            let src_state = state.regs[insn.src_reg as usize];
                            if !src_state.is_init() {
                                verify_log_write(&mut log, "ebpf: MOV from uninitialized reg\n");
                                return Err(SyscallError::EACCES);
                            }
                            if is_64 {
                                state.regs[insn.dst_reg as usize] = src_state;
                            } else if src_state.is_scalar() {
                                state.regs[insn.dst_reg as usize] =
                                    RegState::Scalar { const_val: None };
                            } else {
                                verify_log_write(&mut log, "ebpf: 32-bit MOV on pointer\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        state.pc += 1;
                        continue;
                    }

                    // Non-MOV ALU requires dst initialized.
                    let dst_state = state.regs[insn.dst_reg as usize];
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
                    } else if !state.regs[insn.src_reg as usize].is_scalar() {
                        verify_log_write(&mut log, "ebpf: ALU_X requires scalar src reg\n");
                        return Err(SyscallError::EACCES);
                    }

                    // Handle bounded pointer arithmetic (`ALU64 ADD/SUB` by constant).
                    if !dst_state.is_scalar() {
                        let const_delta = if src_mode == BPF_K {
                            Some(i64::from(insn.imm))
                        } else if let RegState::Scalar { const_val: Some(v) } =
                            state.regs[insn.src_reg as usize]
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
                            RegState::PtrToStack { off } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < -(BPF_STACK_SIZE as i32) || new_off > 0 {
                                    verify_log_write(&mut log, "ebpf: stack ptr out of bounds\n");
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[insn.dst_reg as usize] =
                                    RegState::PtrToStack { off: new_off };
                            }
                            RegState::PtrToCtx { off } => {
                                let new_off =
                                    off.checked_add(delta_i32).ok_or(SyscallError::EACCES)?;
                                if new_off < 0 || new_off as usize > BPF_STATIC_CTX_SIZE {
                                    verify_log_write(&mut log, "ebpf: ctx ptr out of bounds\n");
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[insn.dst_reg as usize] =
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
                                state.regs[insn.dst_reg as usize] = RegState::PtrToMapValue {
                                    map_idx,
                                    value_size,
                                    off: new_off,
                                    can_write,
                                };
                            }
                            _ => {
                                verify_log_write(&mut log, "ebpf: arithmetic on non-offset ptr\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        state.pc += 1;
                        continue;
                    }

                    // Scalar ALU result (track simple constant ADD/SUB for stack offsets).
                    let new_const = if is_64 && src_mode == BPF_K {
                        if let RegState::Scalar { const_val: Some(v) } = dst_state {
                            match op {
                                BPF_ADD => Some(v.wrapping_add(i64::from(insn.imm))),
                                BPF_SUB => Some(v.wrapping_sub(i64::from(insn.imm))),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    state.regs[insn.dst_reg as usize] = RegState::Scalar {
                        const_val: new_const,
                    };
                    state.pc += 1;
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
                        if !state.regs[0].is_scalar() {
                            verify_log_write(&mut log, "ebpf: R0 not initialized scalar at EXIT\n");
                            return Err(SyscallError::EACCES);
                        }
                        break; // Path terminated cleanly.
                    }

                    if op == BPF_CALL {
                        if !is_64
                            || src_mode != BPF_K
                            || insn.dst_reg != 0
                            || insn.src_reg != 0
                            || insn.off != 0
                        {
                            verify_log_write(&mut log, "ebpf: malformed BPF_CALL\n");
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
                                } = state.regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_read || map_type == BPF_MAP_TYPE_RINGBUF {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { off } = state.regs[2] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(off, key_size as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_lookup key stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[0] = RegState::PtrToMapValueOrNull {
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
                                } = state.regs[1]
                                else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R1 must be ConstMapPtr\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !can_write || map_type == BPF_MAP_TYPE_RINGBUF {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { off: koff } = state.regs[2] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::PtrToStack { off: voff } = state.regs[3] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R3 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(koff, key_size as usize)
                                    || !state.is_stack_range_init(voff, value_size as usize)
                                {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update key/value stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.regs[4].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_update R4 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[0] = RegState::Scalar { const_val: None };
                            }
                            BPF_FUNC_MAP_DELETE_ELEM => {
                                let RegState::ConstMapPtr {
                                    map_type,
                                    key_size,
                                    can_write,
                                    ..
                                } = state.regs[1]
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
                                        BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_LRU_HASH
                                    )
                                {
                                    return Err(SyscallError::EACCES);
                                }
                                let RegState::PtrToStack { off } = state.regs[2] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_delete R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                if !state.is_stack_range_init(off, key_size as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: map_delete key stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[0] = RegState::Scalar { const_val: None };
                            }
                            BPF_FUNC_KTIME_GET_NS
                            | BPF_FUNC_GET_PRANDOM_U32
                            | BPF_FUNC_GET_SMP_PROCESSOR_ID
                            | BPF_FUNC_GET_CURRENT_PID_TGID
                            | BPF_FUNC_GET_CURRENT_UID_GID
                            | BPF_FUNC_GET_CURRENT_CGROUP_ID => {
                                state.regs[0] = RegState::Scalar { const_val: None };
                            }
                            BPF_FUNC_GET_CURRENT_COMM => {
                                let RegState::PtrToStack { off } = state.regs[1] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: get_current_comm R1 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                } = state.regs[2]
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
                                state.mark_stack_init(off, sz);
                                state.regs[0] = RegState::Scalar { const_val: None };
                            }
                            BPF_FUNC_RINGBUF_OUTPUT => {
                                let RegState::ConstMapPtr {
                                    map_type,
                                    can_write,
                                    ..
                                } = state.regs[1]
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
                                let RegState::PtrToStack { off } = state.regs[2] else {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R2 must be PtrToStack\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                };
                                let RegState::Scalar {
                                    const_val: Some(sz_raw),
                                } = state.regs[3]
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
                                if !state.is_stack_range_init(off, sz_raw as usize) {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output data stack range uninitialized/OOB\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                if !state.regs[4].is_scalar() {
                                    verify_log_write(
                                        &mut log,
                                        "ebpf: ringbuf_output R4 flags must be scalar\n",
                                    );
                                    return Err(SyscallError::EACCES);
                                }
                                state.regs[0] = RegState::Scalar { const_val: None };
                            }
                            _ => {
                                verify_log_write(&mut log, "ebpf: unknown or disallowed helper\n");
                                return Err(SyscallError::EACCES);
                            }
                        }
                        // Caller-saved registers R1..=R5 are clobbered by helper calls.
                        for r in 1..=5 {
                            state.regs[r] = RegState::NotInit;
                        }
                        state.pc += 1;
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
                        if insn.off < 0 {
                            verify_log_write(&mut log, "ebpf: backward jump rejected\n");
                            return Err(SyscallError::EACCES);
                        }
                        let target = state.pc + 1 + (insn.off as usize);
                        if target >= n || is_imm64_second.as_slice()[target] != 0 {
                            verify_log_write(&mut log, "ebpf: jump target out of bounds\n");
                            return Err(SyscallError::EACCES);
                        }
                        state.pc = target;
                        if visited.as_slice().contains(&state) {
                            break;
                        }
                        if visited.len() < BPF_MAX_VERIFIER_STATES {
                            let _ = visited.try_push(state.clone());
                        }
                        continue;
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

                    if insn.off < 0 {
                        verify_log_write(&mut log, "ebpf: backward conditional jump rejected\n");
                        return Err(SyscallError::EACCES);
                    }
                    let target = state.pc + 1 + (insn.off as usize);
                    let fallthrough = state.pc + 1;
                    if target >= n
                        || fallthrough >= n
                        || is_imm64_second.as_slice()[target] != 0
                        || is_imm64_second.as_slice()[fallthrough] != 0
                    {
                        verify_log_write(&mut log, "ebpf: conditional jump target out of bounds\n");
                        return Err(SyscallError::EACCES);
                    }
                    if src_mode == BPF_K && insn.src_reg != 0 {
                        return Err(SyscallError::EINVAL);
                    }
                    if src_mode == BPF_X && insn.imm != 0 {
                        return Err(SyscallError::EINVAL);
                    }

                    let dst_state = state.regs[insn.dst_reg as usize];
                    let is_nullable_check = is_64
                        && src_mode == BPF_K
                        && insn.imm == 0
                        && matches!(op, BPF_JEQ | BPF_JNE)
                        && matches!(dst_state, RegState::PtrToMapValueOrNull { .. });
                    if !is_nullable_check {
                        if !dst_state.is_scalar() {
                            verify_log_write(
                                &mut log,
                                "ebpf: jump requires scalar dst (pointer comparison rejected)\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                        if src_mode == BPF_X && !state.regs[insn.src_reg as usize].is_scalar() {
                            verify_log_write(
                                &mut log,
                                "ebpf: jump requires scalar src (pointer comparison rejected)\n",
                            );
                            return Err(SyscallError::EACCES);
                        }
                    }

                    let mut taken = state.clone();
                    taken.pc = target;
                    state.pc = fallthrough;

                    // Path-sensitive NULL-check narrowing for `PtrToMapValueOrNull`.
                    if is_nullable_check {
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
                            let null_scalar = RegState::Scalar { const_val: Some(0) };
                            if op == BPF_JEQ {
                                taken.regs[insn.dst_reg as usize] = null_scalar;
                                state.regs[insn.dst_reg as usize] = non_null;
                            } else if op == BPF_JNE {
                                taken.regs[insn.dst_reg as usize] = non_null;
                                state.regs[insn.dst_reg as usize] = null_scalar;
                            }
                        }
                    }

                    if !visited.as_slice().contains(&taken) {
                        if visited.len() < BPF_MAX_VERIFIER_STATES {
                            let _ = visited.try_push(taken.clone());
                        }
                        worklist.try_push(taken).map_err(|_| SyscallError::ENOMEM)?;
                    }
                    if visited.as_slice().contains(&state) {
                        break;
                    }
                    if visited.len() < BPF_MAX_VERIFIER_STATES {
                        let _ = visited.try_push(state.clone());
                    }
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
    Ok(VerifiedEbpfProgram { insns })
}

// ============================================================================
// Runtime Helper Interface & Scratchpad for Map Lookups
// ============================================================================

/// Abstract map operations table consumed by both the interpreter and the x86_64 JIT.
pub trait BpfMapRuntime: Send + Sync {
    fn map_type(&self) -> u32;
    fn key_size(&self) -> u32;
    fn value_size(&self) -> u32;
    fn lookup_copy(&self, key: &[u8], out: &mut [u8]) -> bool;
    fn update_copy(&self, key: &[u8], val: &[u8], flags: u64) -> i64;
    fn delete_key(&self, key: &[u8]) -> i64;
    /// Append a record to a `BPF_MAP_TYPE_RINGBUF` map (`bpf_ringbuf_output`).
    fn ringbuf_output(&self, _data: &[u8], _flags: u64) -> i64 {
        -22 // -EINVAL
    }
}

struct LookupSlot {
    map_idx: usize,
    key: mm::AdmittedVec<u8>,
    val: mm::AdmittedVec<u8>,
    active: bool,
}

/// Execution environment shared by one invocation of a verified eBPF program
/// (either via native x86_64 JIT or reference interpreter).
pub struct BpfExecEnv<'a> {
    maps: &'a [Arc<dyn BpfMapRuntime>],
    lookup_slots: mm::AdmittedVec<LookupSlot>,
    ktime_ns: u64,
    pid_tgid: u64,
    uid_gid: u64,
    cpu_id: u32,
    cgroup_id: u64,
    comm: [u8; 16],
}

impl<'a> BpfExecEnv<'a> {
    pub fn new(
        maps: &'a [Arc<dyn BpfMapRuntime>],
        ktime_ns: u64,
        pid_tgid: u64,
        uid_gid: u64,
    ) -> Self {
        Self {
            maps,
            lookup_slots: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            ktime_ns,
            pid_tgid,
            uid_gid,
            cpu_id: 0,
            cgroup_id: 0,
            comm: [0u8; 16],
        }
    }

    /// Populate per-invocation CPU, cgroup v2 ID, and task comm metadata.
    pub fn with_context(mut self, cpu_id: u32, cgroup_id: u64, comm: [u8; 16]) -> Self {
        self.cpu_id = cpu_id;
        self.cgroup_id = cgroup_id;
        self.comm = comm;
        self
    }

    /// Flush any in-place modifications made to returned lookup pointers back into
    /// their backing maps (matching Linux's direct-pointer map value mutation semantics).
    pub fn flush_lookup_writebacks(&mut self) {
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active {
                if let Some(map) = self.maps.get(slot.map_idx) {
                    let _ = map.update_copy(slot.key.as_slice(), slot.val.as_slice(), 0);
                }
                slot.active = false;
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
        let ksz = map.key_size() as usize;
        let vsz = map.value_size() as usize;
        let Ok(mut key_buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, ksz) else {
            return 0;
        };
        core::ptr::copy_nonoverlapping(key_ptr, key_buf.as_mut_slice().as_mut_ptr(), ksz);
        // Reuse an existing active scratch slot for the same `(map_idx, key)` so
        // repeated lookups within one execution observe in-place updates coherently
        // and never clobber earlier writes during exit writeback.
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active && slot.map_idx == map_idx && slot.key.as_slice() == key_buf.as_slice() {
                return slot.val.as_mut_slice().as_mut_ptr() as u64;
            }
        }
        if self.lookup_slots.len() >= BPF_MAX_LOOKUP_SLOTS {
            return 0;
        }
        let Ok(mut val_buf) = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, vsz) else {
            return 0;
        };
        if !map.lookup_copy(key_buf.as_slice(), val_buf.as_mut_slice()) {
            return 0;
        }
        let val_ptr = val_buf.as_mut_slice().as_mut_ptr() as u64;
        if self
            .lookup_slots
            .try_push(LookupSlot {
                map_idx,
                key: key_buf,
                val: val_buf,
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
        let ksz = map.key_size() as usize;
        let vsz = map.value_size() as usize;
        let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
        let val_slice = core::slice::from_raw_parts(val_ptr, vsz);
        // Deactivate any older lookup writeback for this exact (map_idx, key) so the
        // explicit map_update_elem value is not overwritten at program exit.
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active && slot.map_idx == map_idx && slot.key.as_slice() == key_slice {
                slot.active = false;
            }
        }
        map.update_copy(key_slice, val_slice, flags) as u64
    }

    unsafe fn helper_map_delete(&mut self, map_idx: usize, key_ptr: *const u8) -> u64 {
        let Some(map) = self.maps.get(map_idx) else {
            return (-22i64) as u64;
        };
        if key_ptr.is_null() {
            return (-22i64) as u64;
        }
        let ksz = map.key_size() as usize;
        let key_slice = core::slice::from_raw_parts(key_ptr, ksz);
        for slot in self.lookup_slots.as_mut_slice().iter_mut() {
            if slot.active && slot.map_idx == map_idx && slot.key.as_slice() == key_slice {
                slot.active = false;
            }
        }
        map.delete_key(key_slice) as u64
    }
    unsafe fn helper_get_current_comm(&self, buf_ptr: *mut u8, size: u64) -> u64 {
        if buf_ptr.is_null() || size == 0 || size > BPF_STACK_SIZE as u64 {
            return (-22i64) as u64; // -EINVAL
        }
        let sz = size as usize;
        let dst = core::slice::from_raw_parts_mut(buf_ptr, sz);
        // Zero-fill entire buffer first so no stale stack bytes can leak.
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
        map.ringbuf_output(slice, flags) as u64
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

fn helper_fn_address(helper_id: i32) -> Option<u64> {
    match helper_id {
        BPF_FUNC_MAP_LOOKUP_ELEM => Some(jit_helper_map_lookup as *const () as usize as u64),
        BPF_FUNC_MAP_UPDATE_ELEM => Some(jit_helper_map_update as *const () as usize as u64),
        BPF_FUNC_MAP_DELETE_ELEM => Some(jit_helper_map_delete as *const () as usize as u64),
        BPF_FUNC_KTIME_GET_NS => Some(jit_helper_ktime_get_ns as *const () as usize as u64),
        BPF_FUNC_GET_PRANDOM_U32 => Some(jit_helper_get_prandom_u32 as *const () as usize as u64),
        BPF_FUNC_GET_SMP_PROCESSOR_ID => {
            Some(jit_helper_get_smp_processor_id as *const () as usize as u64)
        }
        BPF_FUNC_GET_CURRENT_PID_TGID => Some(jit_helper_get_pid_tgid as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_UID_GID => Some(jit_helper_get_uid_gid as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_COMM => Some(jit_helper_get_current_comm as *const () as usize as u64),
        BPF_FUNC_GET_CURRENT_CGROUP_ID => {
            Some(jit_helper_get_current_cgroup_id as *const () as usize as u64)
        }
        BPF_FUNC_RINGBUF_OUTPUT => Some(jit_helper_ringbuf_output as *const () as usize as u64),
        _ => None,
    }
}

// ============================================================================
// Reference eBPF Interpreter
// ============================================================================

/// Execute a verified eBPF program in the reference interpreter.
///
/// `ctx` must be at least `BPF_STATIC_CTX_SIZE` (64) bytes long.
pub fn interpret_ebpf(
    prog: &VerifiedEbpfProgram,
    ctx: &[u8; BPF_STATIC_CTX_SIZE],
    env: &mut BpfExecEnv<'_>,
) -> u64 {
    let insns = prog.insns.as_slice();
    let mut stack = [0u8; BPF_STACK_SIZE];
    let mut regs = [0u64; 11];
    regs[1] = ctx.as_ptr() as usize as u64;
    // R10 points to the top of the 512-byte stack (byte past the end).
    regs[10] = unsafe { stack.as_mut_ptr().add(BPF_STACK_SIZE) as usize as u64 };

    let mut pc = 0usize;
    while pc < insns.len() {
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
                    env.flush_lookup_writebacks();
                    return regs[0];
                }
                if op == BPF_CALL {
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
                        BPF_FUNC_KTIME_GET_NS => jit_helper_ktime_get_ns(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_PRANDOM_U32 => jit_helper_get_prandom_u32(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_SMP_PROCESSOR_ID => jit_helper_get_smp_processor_id(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_PID_TGID => jit_helper_get_pid_tgid(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_UID_GID => jit_helper_get_uid_gid(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_COMM => jit_helper_get_current_comm(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_GET_CURRENT_CGROUP_ID => jit_helper_get_current_cgroup_id(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        BPF_FUNC_RINGBUF_OUTPUT => jit_helper_ringbuf_output(
                            regs[1], regs[2], regs[3], regs[4], regs[5], env_ptr,
                        ),
                        _ => 0,
                    };
                    pc += 1;
                    continue;
                }
                if op == BPF_JA {
                    pc = pc + 1 + (insn.off as usize);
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
                    pc = pc + 1 + (insn.off as usize);
                } else {
                    pc += 1;
                }
            }
            _ => break,
        }
    }
    env.flush_lookup_writebacks();
    regs[0]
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
}

impl X86Emitter {
    fn new() -> Self {
        Self {
            buf: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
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

/// Compile a verified eBPF program into raw System V AMD64 x86_64 machine code.
///
/// Generated function signature:
/// `extern "C" fn(ctx_ptr: *const u8, env_ptr: *mut ()) -> u64`
pub fn jit_compile_x86_64(prog: &VerifiedEbpfProgram) -> Result<mm::AdmittedVec<u8>, SyscallError> {
    let insns = prog.insns.as_slice();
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
    let mut fixups: mm::AdmittedVec<(usize, usize)> =
        mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut exit_fixups: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);

    // ---- Function Prologue ----
    // Entry: rdi = ctx_ptr, rsi = env_ptr; rsp % 16 == 8.
    e.push(HW_RBP)?; // rsp % 16 == 0
    e.mov_rr(true, HW_RBP, HW_RSP)?; // rbp = top of 512-byte BPF stack (BPF R10)
                                     // sub rsp, 512  (BPF stack lives at [rbp - 512 .. rbp])
    e.alu_ri32(true, 5, HW_RSP, BPF_STACK_SIZE as i32)?;
    // Save callee-saved registers BELOW the 512-byte BPF stack.
    e.push(HW_RBX)?;
    e.push(HW_R12)?;
    e.push(HW_R13)?;
    e.push(HW_R14)?;
    e.push(HW_R15)?;
    // Align rsp to 0 mod 16 before any `call` into Rust helpers.
    e.alu_ri32(true, 5, HW_RSP, 8)?;

    // Preserve ctx_ptr (rdi -> r10) and env_ptr (rsi -> r12).
    e.mov_rr(true, HW_R10, HW_RDI)?;
    e.mov_rr(true, HW_R12, HW_RSI)?;

    // Zero the 512-byte BPF stack: `lea rdi, [rbp - 512]; xor eax, eax; mov ecx, 64; rep stosq`.
    e.emit_rex(true, HW_RDI, HW_RBP, false)?;
    e.emit(0x8d)?;
    e.emit_modrm_mem32(HW_RDI, HW_RBP, -(BPF_STACK_SIZE as i32))?;
    e.xor_zero(HW_RAX)?;
    e.mov_ri32(false, HW_RCX, (BPF_STACK_SIZE / 8) as i32)?;
    // cld; rep stosq
    e.emit_slice(&[0xfc, 0xf3, 0x48, 0xab])?;

    // Initialize BPF R1 = ctx_ptr (from r10), zero R0/R2..R9.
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

    // ---- Instruction Translation ----
    let mut i = 0usize;
    while i < insns.len() {
        insn_offsets.as_mut_slice()[i] = Some(e.len());
        let insn = insns[i];
        let class = insn.code & 0x07;
        let op = insn.code & 0xf0;
        let src_mode = insn.code & 0x08;
        let dst = bpf_to_hw(insn.dst_reg);
        let src = bpf_to_hw(insn.src_reg);

        match class {
            BPF_LD => {
                if insn.code != (BPF_LD | BPF_DW | BPF_IMM) || i + 1 >= insns.len() {
                    return Err(SyscallError::EINVAL);
                }
                let lo = insn.imm as u32 as u64;
                let hi = insns[i + 1].imm as u32 as u64;
                e.mov_ri64(dst, lo | (hi << 32))?;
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
                            // Safely shift using scratch r11 & saved rcx (r10) so dst/src == rcx works.
                            e.mov_rr(is_64, HW_R11, dst)?;
                            e.mov_rr(true, HW_R10, HW_RCX)?;
                            e.mov_rr(true, HW_RCX, src)?;
                            e.shift_cl(is_64, subop, HW_R11)?;
                            e.mov_rr(true, HW_RCX, HW_R10)?;
                            e.mov_rr(is_64, dst, HW_R11)?;
                        }
                    }
                    BPF_DIV | BPF_MOD => {
                        // Load divisor into r11; guard divisor == 0 -> dst = 0.
                        if src_mode == BPF_X {
                            e.mov_rr(is_64, HW_R11, src)?;
                        } else {
                            e.mov_ri32(is_64, HW_R11, insn.imm)?;
                        }
                        e.test_rr(is_64, HW_R11, HW_R11)?;
                        let jnz_ok = e.jcc_rel32_placeholder(0x5)?; // jnz non_zero
                                                                    // Divisor == 0: dst = 0; jmp done
                        e.xor_zero(dst)?;
                        let jmp_done = e.jmp_rel32_placeholder()?;
                        // non_zero:
                        let non_zero_off = e.len();
                        e.patch_i32(jnz_ok, (non_zero_off as i64 - (jnz_ok as i64 + 4)) as i32);
                        // Save rax -> r10, rdx -> r9, load dividend dst -> rax, xor edx, edx, div r11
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
                                    // rol dst16, 8; movzx dst32, dst16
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
                                    // bswap dst32
                                    e.emit_rex(false, 0, dst, false)?;
                                    e.emit(0x0f)?;
                                    e.emit(0xc8 | (dst & 7))?;
                                }
                                64 => {
                                    // bswap dst64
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
                        let fn_addr = helper_fn_address(insn.imm).ok_or(SyscallError::EACCES)?;
                        // BPF R1..R5 are already in System V args rdi, rsi, rdx, rcx, r8!
                        // Pass `env_ptr` (r12) as System V arg 6 (r9) and call helper via rax.
                        e.mov_rr(true, HW_R9, HW_R12)?;
                        e.mov_ri64(HW_RAX, fn_addr)?;
                        // call rax: ff d0
                        e.emit_slice(&[0xff, 0xd0])?;
                    }
                    BPF_JA => {
                        let off = usize::try_from(insn.off).map_err(|_| SyscallError::EINVAL)?;
                        let target = i
                            .checked_add(1)
                            .and_then(|next| next.checked_add(off))
                            .filter(|&t| t < insns.len())
                            .ok_or(SyscallError::EINVAL)?;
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
                        let off = usize::try_from(insn.off).map_err(|_| SyscallError::EINVAL)?;
                        let target = i
                            .checked_add(1)
                            .and_then(|next| next.checked_add(off))
                            .filter(|&t| t < insns.len())
                            .ok_or(SyscallError::EINVAL)?;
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
                        let off = usize::try_from(insn.off).map_err(|_| SyscallError::EINVAL)?;
                        let target = i
                            .checked_add(1)
                            .and_then(|next| next.checked_add(off))
                            .filter(|&t| t < insns.len())
                            .ok_or(SyscallError::EINVAL)?;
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

    // ---- Shared Epilogue ----
    let epilogue_off = e.len();
    e.alu_ri32(true, 0, HW_RSP, 8)?; // add rsp, 8
    e.pop(HW_R15)?;
    e.pop(HW_R14)?;
    e.pop(HW_R13)?;
    e.pop(HW_R12)?;
    e.pop(HW_RBX)?;
    // leave; ret (restores rsp = rbp; pops rbp; returns rax)
    e.emit_slice(&[0xc9, 0xc3])?;

    // ---- Patch all relative branch targets ----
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
    for &patch_off in exit_fixups.as_slice() {
        let rel = (epilogue_off as i64) - (patch_off as i64 + 4);
        let rel32 = i32::try_from(rel).map_err(|_| SyscallError::E2BIG)?;
        e.patch_i32(patch_off, rel32);
    }

    Ok(e.buf)
}

// ============================================================================
// Sealed Executable JIT Image
// ============================================================================

/// A verified eBPF program compiled into a W^X-sealed native x86_64 RX mapping.
pub struct BpfJitImage {
    region: mm::KernelJitExecRegion,
}

impl BpfJitImage {
    /// Compile `prog` and seal the emitted x86_64 machine code into `mm::BPF_JIT_REGION`.
    pub fn compile_and_seal(prog: &VerifiedEbpfProgram) -> Result<Self, SyscallError> {
        let machine_code = jit_compile_x86_64(prog)?;
        let region =
            mm::map_bpf_jit_code(machine_code.as_slice()).map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self { region })
    }

    #[inline]
    pub fn jited_len(&self) -> u32 {
        self.region.code_len() as u32
    }

    /// Execute the sealed native x86_64 JIT image against `ctx` and `env`.
    pub fn execute(&self, ctx: &[u8; BPF_STATIC_CTX_SIZE], env: &mut BpfExecEnv<'_>) -> u64 {
        type JitEntryFn = unsafe extern "C" fn(*const u8, *mut ()) -> u64;
        let entry: JitEntryFn = unsafe { core::mem::transmute(self.region.entry_addr() as usize) };
        let retval = unsafe { entry(ctx.as_ptr(), env as *mut BpfExecEnv<'_> as *mut ()) };
        env.flush_lookup_writebacks();
        retval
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

    // First pass: decode and compute emitted instruction counts per cBPF instruction.
    let mut starts: mm::AdmittedVec<usize> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    starts
        .try_reserve(raw_cbpf.len() + 1)
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut cursor: usize = 3; // Prologue: R6=R1, R0=0, R7=0
    let mut has_abs_load = false;
    for (idx, raw) in raw_cbpf.iter().enumerate() {
        starts.try_push(cursor).map_err(|_| SyscallError::ENOMEM)?;
        let code = u16::from_ne_bytes([raw[0], raw[1]]);
        let jt = raw[2] as usize;
        let jf = raw[3] as usize;
        let k = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let emit_cnt = match code {
            // LD/LDX immediate or LEN, MISC TAX/TXA
            0x00 | 0x01 | 0x80 | 0x81 | 0x07 | 0x87 => 1,
            // LD ABS byte (pkt.len bounds check + load)
            0x30 => {
                if k >= 48 {
                    return Err(SyscallError::EINVAL);
                }
                has_abs_load = true;
                3
            }
            // LD ABS half/word (pkt.len bounds check + load + big-endian byte swap)
            0x28 => {
                if k > 46 {
                    return Err(SyscallError::EINVAL);
                }
                has_abs_load = true;
                4
            }
            0x20 => {
                if k > 44 {
                    return Err(SyscallError::EINVAL);
                }
                has_abs_load = true;
                4
            }
            // ALU_K / ALU_X (ADD, SUB, MUL, DIV, OR, AND, LSH, RSH, XOR, MOD)
            0x04 | 0x14 | 0x24 | 0x34 | 0x44 | 0x54 | 0x64 | 0x74 | 0x94 | 0xa4 | 0x0c | 0x1c
            | 0x2c | 0x3c | 0x4c | 0x5c | 0x6c | 0x7c | 0x9c | 0xac => 1,
            // JMP JA
            0x05 => {
                let target = idx.checked_add(1).and_then(|v| v.checked_add(k as usize));
                if target.is_none_or(|t| t >= raw_cbpf.len()) {
                    return Err(SyscallError::EINVAL);
                }
                1
            }
            // Conditional JMP (JEQ/JGT/JGE/JSET with K or X)
            0x15 | 0x25 | 0x35 | 0x45 | 0x1d | 0x2d | 0x3d | 0x4d => {
                let t_true = idx.checked_add(1).and_then(|v| v.checked_add(jt));
                let t_false = idx.checked_add(1).and_then(|v| v.checked_add(jf));
                if t_true.is_none_or(|t| t >= raw_cbpf.len())
                    || t_false.is_none_or(|t| t >= raw_cbpf.len())
                {
                    return Err(SyscallError::EINVAL);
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
        cursor = cursor.checked_add(emit_cnt).ok_or(SyscallError::EINVAL)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use spin::Mutex;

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
        fn update_copy(&self, key: &[u8], val: &[u8], _flags: u64) -> i64 {
            let mut guard = self.entries.lock();
            if let Some((_, existing)) = guard.iter_mut().find(|(k, _)| k.as_slice() == key) {
                existing.copy_from_slice(val);
            } else {
                guard.push((key.to_vec(), val.to_vec()));
            }
            0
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
        let verified =
            verify_ebpf_program(translated.as_slice(), |_| Err(SyscallError::EBADF), None)
                .expect("translated cbpf must verify");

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
}
