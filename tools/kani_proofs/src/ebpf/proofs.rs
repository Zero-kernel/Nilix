//! Rules for the eBPF verifier, checked against the reference interpreter.
//!
//! The verifier tracks a claim about every register. Accepted programs may run
//! as native code without further checks, so each claim must hold for every
//! value the program can really compute. A claim that is too narrow is the
//! classic eBPF verifier vulnerability.
use super::*;

/// Real addresses behind the pointers that the verifier only knows by offset.
struct Bases {
    stack: u64,
    ctx: u64,
    map: u64,
    ringbuf: u64,
    /// Pointers that a program may copy but not move.
    opaque: u64,
}

fn any_bases() -> Bases {
    Bases {
        stack: kani::any(),
        ctx: kani::any(),
        map: kani::any(),
        ringbuf: kani::any(),
        opaque: kani::any(),
    }
}

fn at(base: u64, off: i32) -> u64 {
    base.wrapping_add(i64::from(off) as u64)
}

/// The claim `state` is true for a register that holds `value`.
fn describes(state: RegState, value: u64, bases: &Bases) -> bool {
    match state {
        RegState::NotInit => true,
        RegState::Scalar {
            const_val,
            umin,
            umax,
        } => {
            umin <= value
                && value <= umax
                && const_val.is_none_or(|c| c as u64 == value && umin == umax)
        }
        RegState::PtrToStack { off, .. } => value == at(bases.stack, off),
        RegState::PtrToCtx { off } => value == at(bases.ctx, off),
        RegState::PtrToMapValue { off, .. } => value == at(bases.map, off),
        RegState::PtrToRingbufMem { off, .. } => value == at(bases.ringbuf, off),
        RegState::PtrToFunc { .. }
        | RegState::ConstMapPtr { .. }
        | RegState::PtrToMapValueOrNull { .. }
        | RegState::PtrToRingbufMemOrNull { .. } => value == bases.opaque,
    }
}

/// The offset stays inside the object, or one past its end.
fn in_bounds(state: RegState) -> bool {
    match state {
        RegState::PtrToStack { off, .. } => -(BPF_STACK_SIZE as i32) <= off && off <= 0,
        RegState::PtrToCtx { off } => 0 <= off && off as usize <= BPF_STATIC_CTX_SIZE,
        RegState::PtrToMapValue {
            off, value_size, ..
        } => 0 <= off && off as u32 <= value_size,
        RegState::PtrToRingbufMem { off, size, .. } => 0 <= off && off as u32 <= size,
        _ => true,
    }
}

fn any_scalar() -> RegState {
    RegState::Scalar {
        const_val: kani::any(),
        umin: kani::any(),
        umax: kani::any(),
    }
}

/// What a pointer register points to. `Opaque` pointers may only be copied.
#[derive(Clone, Copy)]
enum Pointer {
    Stack,
    Ctx,
    MapValue,
    Ringbuf,
    Opaque,
}

fn any_pointer(kind: Pointer) -> RegState {
    match kind {
        Pointer::Stack => RegState::PtrToStack {
            frame: kani::any(),
            off: kani::any(),
        },
        Pointer::Ctx => RegState::PtrToCtx { off: kani::any() },
        Pointer::MapValue => RegState::PtrToMapValue {
            map_idx: kani::any(),
            value_size: kani::any(),
            off: kani::any(),
            can_write: kani::any(),
        },
        Pointer::Ringbuf => RegState::PtrToRingbufMem {
            ref_id: kani::any(),
            map_idx: kani::any(),
            size: kani::any(),
            off: kani::any(),
        },
        Pointer::Opaque => match kani::any::<u8>() % 4 {
            0 => RegState::PtrToFunc {
                subprog_idx: kani::any(),
                entry_pc: kani::any(),
            },
            1 => RegState::ConstMapPtr {
                map_idx: kani::any(),
                map_type: kani::any(),
                key_size: kani::any(),
                value_size: kani::any(),
                can_read: kani::any(),
                can_write: kani::any(),
            },
            2 => RegState::PtrToMapValueOrNull {
                map_idx: kani::any(),
                value_size: kani::any(),
                can_write: kani::any(),
            },
            _ => RegState::PtrToRingbufMemOrNull {
                ref_id: kani::any(),
                map_idx: kani::any(),
                size: kani::any(),
            },
        },
    }
}

/// Any claim that is not a number.
fn any_non_scalar() -> RegState {
    match kani::any::<u8>() % 6 {
        0 => any_pointer(Pointer::Stack),
        1 => any_pointer(Pointer::Ctx),
        2 => any_pointer(Pointer::MapValue),
        3 => any_pointer(Pointer::Ringbuf),
        4 => any_pointer(Pointer::Opaque),
        _ => RegState::NotInit,
    }
}

/// One instruction on R0, with R0 or R1 as its source register.
///
/// The registers are fixed because the code treats R0 to R9 alike;
/// `r10_is_read_only` covers the exception.
fn alu_step(code: u8, src: usize, claims: [RegState; 2]) -> bool {
    let bases = any_bases();
    let mut frame = CallFrame::main_entry();
    let mut values = [0u64; 11];
    for i in 0..2 {
        frame.regs[i] = claims[i];
        values[i] = kani::any();
        kani::assume(describes(claims[i], values[i], &bases) && in_bounds(claims[i]));
    }
    let before = values[1];
    let insn = BpfInsn {
        code,
        dst_reg: 0,
        src_reg: src as u8,
        off: kani::any(),
        imm: kani::any(),
    };
    let mut state = Registers(frame);
    let accepted = verify_alu(&mut state, insn).is_ok();
    if accepted {
        run_alu(&mut values, insn);
        let claim = state.0.regs[0];
        assert!(claim.is_init() && describes(claim, values[0], &bases) && in_bounds(claim));
        assert!(state.0.regs[1] == claims[1] && values[1] == before);
        assert!(state.0.pc == 1);
    }
    accepted
}

/// Rule 1: after any accepted arithmetic on numbers, the verifier's range still
/// contains the number that the interpreter computes.
fn number_claims_hold(code: u8) {
    for (mode, src) in [(BPF_K, 0), (BPF_X, 1), (BPF_X, 0)] {
        alu_step(code | mode, src, [any_scalar(), any_scalar()]);
    }
}

mod number_claims_hold {
    use super::*;
    macro_rules! numbers {
        ($($wide:ident, $narrow:ident = $op:ident;)+) => {$(
            #[kani::proof]
            #[kani::unwind(4)]
            fn $wide() {
                super::number_claims_hold(BPF_ALU64 | $op);
            }
            #[kani::proof]
            #[kani::unwind(4)]
            fn $narrow() {
                super::number_claims_hold(BPF_ALU | $op);
            }
        )+};
    }
    numbers! {
        add64, add32 = BPF_ADD;
        sub64, sub32 = BPF_SUB;
        mul64, mul32 = BPF_MUL;
        div64, div32 = BPF_DIV;
        or64, or32 = BPF_OR;
        and64, and32 = BPF_AND;
        lsh64, lsh32 = BPF_LSH;
        rsh64, rsh32 = BPF_RSH;
        neg64, neg32 = BPF_NEG;
        mod64, mod32 = BPF_MOD;
        xor64, xor32 = BPF_XOR;
        mov64, mov32 = BPF_MOV;
        arsh64, arsh32 = BPF_ARSH;
        end64, end32 = BPF_END;
    }
}

/// Rule 2: a pointer moves by exactly the offset that the verifier records, and
/// never leaves its object by more than the one position past its end.
fn pointer_claims_hold(kind: Pointer) {
    for op in [BPF_ADD, BPF_SUB] {
        for mode in [BPF_K, BPF_X] {
            let claims = [any_pointer(kind), any_scalar()];
            alu_step(BPF_ALU64 | op | mode, (mode == BPF_X) as usize, claims);
        }
    }
    alu_step(
        BPF_ALU64 | BPF_MOV | BPF_X,
        1,
        [RegState::NotInit, any_pointer(kind)],
    );
}

mod pointer_claims_hold {
    use super::*;
    macro_rules! pointers {
        ($($case:ident = $kind:ident;)+) => {$(
            #[kani::proof]
            #[kani::unwind(3)]
            fn $case() {
                super::pointer_claims_hold(Pointer::$kind);
            }
        )+};
    }
    pointers! {
        stack = Stack;
        ctx = Ctx;
        map_value = MapValue;
        ringbuf = Ringbuf;
        opaque = Opaque;
    }
}

/// Rule 2, continued: every other arithmetic use of a pointer or of an
/// uninitialized register is refused.
#[kani::proof]
#[kani::unwind(3)]
fn other_pointer_arithmetic_is_refused() {
    let (dst_is_number, src_is_number): (bool, bool) = (kani::any(), kani::any());
    let mut frame = CallFrame::main_entry();
    frame.regs[0] = if dst_is_number {
        any_scalar()
    } else {
        any_non_scalar()
    };
    frame.regs[1] = if src_is_number {
        any_scalar()
    } else {
        any_non_scalar()
    };
    let (op, by_register): (u8, bool) = (kani::any::<u8>() & 0xf0, kani::any());
    let wide: bool = kani::any();
    let insn = BpfInsn {
        code: op | if wide { BPF_ALU64 } else { BPF_ALU } | if by_register { BPF_X } else { BPF_K },
        dst_reg: 0,
        src_reg: by_register as u8,
        off: kani::any(),
        imm: kani::any(),
    };
    let (dst, src) = (frame.regs[0], frame.regs[1]);
    // Every claim is true for some value: a range is never empty.
    let (bases, values): (_, [u64; 2]) = (any_bases(), kani::any());
    kani::assume(describes(dst, values[0], &bases) && describes(src, values[1], &bases));
    let accepted = verify_alu(&mut Registers(frame), insn).is_ok();
    let reads_dst = op != BPF_MOV;
    // R0 plus or minus a number is the only arithmetic a pointer may take part in.
    let moves = wide && matches!(op, BPF_ADD | BPF_SUB) && dst.is_init();
    if reads_dst && !dst.is_scalar() && !moves {
        assert!(!accepted);
    }
    if by_register && !src.is_scalar() {
        assert!(!accepted || (op == BPF_MOV && wide && src.is_init()));
    }
}

/// Rule 3: no arithmetic instruction may write the frame pointer.
#[kani::proof]
#[kani::unwind(3)]
fn r10_is_read_only() {
    let mut state = Registers(CallFrame::main_entry());
    let insn = BpfInsn {
        code: kani::any(),
        dst_reg: 10,
        src_reg: kani::any(),
        off: kani::any(),
        imm: kani::any(),
    };
    assert!(verify_alu(&mut state, insn).is_err());
}

/// Rule 4: a conditional jump never discards the path that the interpreter
/// takes, and the narrower claim on that path still holds.
fn branch_claims_hold(op: u8) {
    let bases = any_bases();
    let class = if kani::any() { BPF_JMP } else { BPF_JMP32 };
    let mut regs = [0u64; 11];
    let (lhs, value): (_, u64) = (any_scalar(), kani::any());
    kani::assume(describes(lhs, value, &bases));
    regs[0] = value;
    let imm: i32 = kani::any();
    // The verifier compares against an immediate or a register known exactly.
    let by_register: bool = kani::any();
    let rhs: i64 = if by_register {
        kani::any()
    } else {
        i64::from(imm)
    };
    regs[1] = rhs as u64;
    let insn = BpfInsn {
        code: class | op | if by_register { BPF_X } else { BPF_K },
        dst_reg: 0,
        src_reg: by_register as u8,
        off: kani::any(),
        imm,
    };
    let (taken, fallthrough) = refine_scalar_branch(op, class == BPF_JMP, lhs, rhs);
    let real = if run_jump(&regs, insn) {
        taken
    } else {
        fallthrough
    };
    assert!(real.is_some_and(|claim| describes(claim, value, &bases)));
}

mod branch_claims_hold {
    use super::*;
    macro_rules! branch {
        ($($case:ident = $op:ident;)+) => {$(
            #[kani::proof]
            #[kani::unwind(3)]
            fn $case() {
                super::branch_claims_hold($op);
            }
        )+};
    }
    branch! {
        jeq = BPF_JEQ;
        jne = BPF_JNE;
        jgt = BPF_JGT;
        jge = BPF_JGE;
        jlt = BPF_JLT;
        jle = BPF_JLE;
        jset = BPF_JSET;
        jsgt = BPF_JSGT;
        jsge = BPF_JSGE;
        jslt = BPF_JSLT;
        jsle = BPF_JSLE;
    }
}

/// Rule 5: an access that passes the bounds checks lies inside its object.
///
/// `check_stack_bounds` keeps only 32 bits of `size`, so it is exact only for
/// sizes that its callers have already limited to the stack size.
#[kani::proof]
fn checked_accesses_are_in_bounds() {
    let (off, size, limit): (i32, usize, usize) = (kani::any(), kani::any(), kani::any());
    let inside = off >= 0 && size <= limit && off as usize <= limit - size;
    assert!(check_range_bounds(off, size, limit).is_ok() == inside);
    kani::assume(size <= BPF_STACK_SIZE);
    let inside = off >= -(BPF_STACK_SIZE as i32) && off <= -(size as i32);
    assert!(check_stack_bounds(off, size).is_ok() == inside);
}

/// Rule 6: a stack byte counts as written only after a write that covers it,
/// and a read is accepted only if all of its bytes were written.
#[kani::proof]
#[kani::unwind(9)]
fn stack_reads_need_written_bytes() {
    let mut frame = CallFrame::main_entry();
    frame.stack_init = kani::any();
    let byte: usize = kani::any();
    kani::assume(byte < BPF_STACK_SIZE);
    let written = |f: &CallFrame| f.stack_init[byte / 64] >> (byte % 64) & 1 == 1;
    let covers = |off: i32, size: usize| {
        let start = (BPF_STACK_SIZE as i32 + off) as usize;
        start <= byte && byte < start + size
    };
    let before = written(&frame);
    let (off, size): (i32, usize) = (kani::any(), kani::any());
    kani::assume(size <= 8 && check_stack_bounds(off, size).is_ok());
    frame.mark_stack_init(off, size);
    assert!(written(&frame) == (before || covers(off, size)));
    let (off, size): (i32, usize) = (kani::any(), kani::any());
    kani::assume(size <= 8);
    if frame.is_stack_range_init(off, size) {
        assert!(check_stack_bounds(off, size).is_ok());
        assert!(!covers(off, size) || written(&frame));
    }
}
