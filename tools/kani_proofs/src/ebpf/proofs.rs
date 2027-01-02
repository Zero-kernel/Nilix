//! Rules for the eBPF verifier, checked against the reference interpreter.
//!
//! The verifier tracks a claim about every register. Accepted programs may run
//! as native code without further checks, so each claim must hold for every
//! value the program can really compute. A claim that is too narrow is the
//! classic eBPF verifier vulnerability.
use super::call::{program, run_call, verify_call, verify_call_with_callback, BpfExecEnv, Map};
use super::jump::verify_jump;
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
    any_number(kani::any())
}

fn any_number(const_val: Option<i64>) -> RegState {
    RegState::Scalar {
        const_val,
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
        Pointer::Opaque => any_opaque(kani::any::<u8>() % 4),
    }
}

/// The `kind`-th sort of pointer that a program may only copy.
fn any_opaque(kind: u8) -> RegState {
    match kind {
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
/// `r10_is_read_only` covers the exception. Returns the new claim about R0, or
/// `None` if the verifier refuses the instruction.
fn alu_step(code: u8, src: usize, claims: [RegState; 2]) -> Option<RegState> {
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
    verify_alu(&mut state, insn).ok()?;
    run_alu(&mut values, insn);
    let claim = state.0.regs[0];
    assert!(claim.is_init() && describes(claim, values[0], &bases) && in_bounds(claim));
    assert!(state.0.regs[1] == claims[1] && values[1] == before);
    assert!(state.0.pc == 1);
    Some(claim)
}

/// The claim about a pointer to the start of the same object. It still says
/// which object that is, how large, and whether it may be written.
fn at_start(claim: RegState) -> RegState {
    match claim {
        RegState::PtrToStack { frame, .. } => RegState::PtrToStack { frame, off: 0 },
        RegState::PtrToCtx { .. } => RegState::PtrToCtx { off: 0 },
        RegState::PtrToMapValue {
            map_idx,
            value_size,
            can_write,
            ..
        } => RegState::PtrToMapValue {
            map_idx,
            value_size,
            off: 0,
            can_write,
        },
        RegState::PtrToRingbufMem {
            ref_id,
            map_idx,
            size,
            ..
        } => RegState::PtrToRingbufMem {
            ref_id,
            map_idx,
            size,
            off: 0,
        },
        other => other,
    }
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
/// never leaves its object by more than the one position past its end. Nothing
/// else about the claim changes, and a copy has the same claim.
fn pointer_claims_hold(kind: Pointer) {
    for op in [BPF_ADD, BPF_SUB] {
        for mode in [BPF_K, BPF_X] {
            let claims = [any_pointer(kind), any_scalar()];
            let moved = alu_step(BPF_ALU64 | op | mode, (mode == BPF_X) as usize, claims);
            assert!(moved.is_none_or(|claim| at_start(claim) == at_start(claims[0])));
        }
    }
    let claims = [RegState::NotInit, any_pointer(kind)];
    let copy = alu_step(BPF_ALU64 | BPF_MOV | BPF_X, 1, claims);
    assert!(copy.is_none_or(|claim| claim == claims[1]));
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

/// Where the jump of `jump_step` is, and the subprogram that it must stay in.
const JUMP_PC: usize = 2;
const SUBPROGRAM: (usize, usize) = (1, 5);

/// A state in which both frames hold these claims about R0 and R1.
fn jump_state(claims: [RegState; 2], acquired_refs: u32) -> jump::VerifierState {
    let frame = jump::CallFrame {
        pc: JUMP_PC,
        regs: claims,
    };
    jump::VerifierState {
        frames: [frame; 2],
        acquired_refs,
    }
}

/// One conditional jump that compares R0 with R1 or an immediate. If the
/// verifier accepts it, `check` judges the verifier's state on the path that the
/// interpreter takes.
fn jump_step(
    code: u8,
    state: jump::VerifierState,
    values: [u64; 2],
    check: impl Fn(&jump::VerifierState),
) {
    let mut regs = [0u64; 11];
    regs[0] = values[0];
    regs[1] = values[1];
    let insn = BpfInsn {
        code,
        dst_reg: 0,
        src_reg: (code & BPF_X != 0) as u8,
        off: kani::any(),
        imm: kani::any(),
    };
    // Nonzero for the second half of an instruction that takes two slots.
    let second_half: [u8; 6] = kani::any();
    let Ok([taken, fallthrough]) = verify_jump(state, insn, JUMP_PC, SUBPROGRAM, second_half)
    else {
        return;
    };
    let follow = |path: &Option<jump::VerifierState>, distance: isize| {
        let pc = JUMP_PC as isize + 1 + distance;
        assert!(SUBPROGRAM.0 as isize <= pc && pc < SUBPROGRAM.1 as isize);
        assert!(second_half[pc as usize] == 0);
        let Some(state) = path else {
            panic!("the verifier discards the path that is taken");
        };
        assert!(state.frames[1].pc as isize == pc && state.frames[0].pc == JUMP_PC);
        check(state);
    };
    if run_jump(&regs, insn) {
        follow(&taken, insn.off as isize);
    } else {
        follow(&fallthrough, 0);
    }
}

/// Rule 4: a conditional jump on numbers never discards the path that the
/// interpreter takes, and the narrower claim on that path still holds. It stays
/// inside the subprogram and never lands in the middle of an instruction.
fn branch_claims_hold(class_and_mode: u8, claims: [RegState; 2]) {
    let op = kani::any::<u8>();
    kani::assume(matches!(
        op,
        BPF_JEQ
            | BPF_JNE
            | BPF_JGT
            | BPF_JGE
            | BPF_JLT
            | BPF_JLE
            | BPF_JSET
            | BPF_JSGT
            | BPF_JSGE
            | BPF_JSLT
            | BPF_JSLE
    ));
    let (bases, values): (_, [u64; 2]) = (any_bases(), kani::any());
    kani::assume(describes(claims[0], values[0], &bases));
    kani::assume(describes(claims[1], values[1], &bases));
    let state = jump_state(claims, 0);
    jump_step(class_and_mode | op, state, values, |state| {
        let regs = &state.frames[1].regs;
        assert!(describes(regs[0], values[0], &bases) && regs[1] == claims[1]);
        assert!(state.frames[0].regs == claims);
    });
}

/// Each case covers all 11 comparisons. Whether a number is known exactly
/// shares its storage with the kind of claim: if it were symbolic, each number
/// might be a pointer until the solver runs. So that gets a case of its own.
mod branch_claims_hold {
    use super::*;
    macro_rules! branch {
        ($($case:ident = $code:expr, $left:expr, $right:expr;)+) => {$(
            #[kani::proof]
            #[kani::unwind(7)]
            fn $case() {
                super::branch_claims_hold($code, [$left, $right]);
            }
        )+};
    }
    fn known() -> RegState {
        any_number(Some(kani::any()))
    }
    fn range() -> RegState {
        any_number(None)
    }
    branch! {
        known_imm = BPF_JMP | BPF_K, known(), range();
        known_known = BPF_JMP | BPF_X, known(), known();
        known_range = BPF_JMP | BPF_X, known(), range();
        range_imm = BPF_JMP | BPF_K, range(), range();
        range_known = BPF_JMP | BPF_X, range(), known();
        range_range = BPF_JMP | BPF_X, range(), range();
        known_imm32 = BPF_JMP32 | BPF_K, known(), range();
        known_known32 = BPF_JMP32 | BPF_X, known(), known();
        known_range32 = BPF_JMP32 | BPF_X, known(), range();
        range_imm32 = BPF_JMP32 | BPF_K, range(), range();
        range_known32 = BPF_JMP32 | BPF_X, range(), known();
        range_range32 = BPF_JMP32 | BPF_X, range(), range();
    }
}

/// Rule 4, continued: a null check makes a pointer usable only where it is not
/// null, at the start of its object and with the same size and permissions.
///
/// R1 holds another pointer of the same sort. For the ring buffer it may be a
/// copy of R0, which the check covers too, or belong to another reservation,
/// which it must not touch.
fn null_checks_are_exact(op: u8, ringbuf: bool) {
    let bases = any_bases();
    let base = if ringbuf { bases.ringbuf } else { bases.map };
    let sort = if ringbuf { 3 } else { 2 };
    let claims = [any_opaque(sort), any_opaque(sort)];
    let values = [if kani::any() { base } else { 0 }, kani::any()];
    kani::assume(base != 0);
    let refs: u32 = kani::any();
    let usable = |claim| match claim {
        RegState::PtrToMapValueOrNull {
            map_idx,
            value_size,
            can_write,
        } => RegState::PtrToMapValue {
            map_idx,
            value_size,
            off: 0,
            can_write,
        },
        RegState::PtrToRingbufMemOrNull {
            ref_id,
            map_idx,
            size,
        } => RegState::PtrToRingbufMem {
            ref_id,
            map_idx,
            size,
            off: 0,
        },
        _ => unreachable!(),
    };
    let ids = claims.map(|claim| match claim {
        RegState::PtrToRingbufMemOrNull { ref_id, .. } => Some(ref_id),
        _ => None,
    });
    // One reservation has one claim. The verifier hands out ids below 32.
    let is_copy = ringbuf && ids[0] == ids[1];
    kani::assume(!is_copy || claims[0] == claims[1]);
    kani::assume(ids[0].is_none_or(|id| id < 32));
    let state = jump_state(claims, refs);
    jump_step(BPF_JMP | op | BPF_K, state, values, |state| {
        let regs = &state.frames[1].regs;
        let released = if values[0] == 0 {
            assert!(regs[0].is_scalar() && describes(regs[0], 0, &bases));
            ids[0].map_or(0, |id| 1 << id)
        } else {
            assert!(regs[0] == usable(claims[0]));
            0
        };
        let other = if is_copy { regs[0] } else { claims[1] };
        assert!(regs[1] == other);
        // The caller holds copies of both.
        let first = if ringbuf { regs[0] } else { claims[0] };
        assert!(state.frames[0].regs == [first, other]);
        assert!(state.acquired_refs == refs & !released);
    });
}

mod null_checks_are_exact {
    use super::*;
    macro_rules! null_checks {
        ($($case:ident = $op:ident, $ringbuf:literal;)+) => {$(
            #[kani::proof]
            #[kani::unwind(7)]
            fn $case() {
                super::null_checks_are_exact($op, $ringbuf);
            }
        )+};
    }
    null_checks! {
        map_value_eq = BPF_JEQ, false;
        map_value_ne = BPF_JNE, false;
        ringbuf_eq = BPF_JEQ, true;
        ringbuf_ne = BPF_JNE, true;
    }
}

/// Rule 4, continued: every other comparison of a pointer or of an
/// uninitialized register is refused, so no address leaks through a branch.
fn comparison_is_refused(mode: u8, left: RegState, right: RegState) {
    let wide: bool = kani::any();
    let insn = BpfInsn {
        code: kani::any::<u8>() & 0xf0 | if wide { BPF_JMP } else { BPF_JMP32 } | mode,
        dst_reg: 0,
        src_reg: (mode == BPF_X) as u8,
        off: kani::any(),
        imm: kani::any(),
    };
    let null_check = wide
        && mode == BPF_K
        && insn.imm == 0
        && matches!(insn.code & 0xf0, BPF_JEQ | BPF_JNE)
        && matches!(
            left,
            RegState::PtrToMapValueOrNull { .. } | RegState::PtrToRingbufMemOrNull { .. }
        );
    kani::assume(!null_check);
    let state = jump_state([left, right], 0);
    assert!(verify_jump(state, insn, JUMP_PC, SUBPROGRAM, [0; 6]).is_err());
}

mod other_pointer_comparisons_are_refused {
    use super::*;
    macro_rules! refused {
        ($($case:ident = $claim:expr;)+) => {$(
            #[kani::proof]
            #[kani::unwind(7)]
            fn $case() {
                match kani::any::<u8>() {
                    0 => comparison_is_refused(BPF_K, $claim, any_number(None)),
                    1 => comparison_is_refused(BPF_X, $claim, any_number(None)),
                    2 => comparison_is_refused(BPF_X, any_number(None), $claim),
                    _ => comparison_is_refused(BPF_X, $claim, $claim),
                }
            }
        )+};
    }
    refused! {
        uninitialized = RegState::NotInit;
        stack = any_pointer(Pointer::Stack);
        ctx = any_pointer(Pointer::Ctx);
        map_value = any_pointer(Pointer::MapValue);
        ringbuf = any_pointer(Pointer::Ringbuf);
        function = any_opaque(0);
        map = any_opaque(1);
        maybe_null_map_value = any_opaque(2);
        maybe_null_ringbuf = any_opaque(3);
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

/// The object behind a pointer: its first address and its size.
struct Object {
    start: u64,
    size: u64,
}

/// The object that `pointer` refers to and the value its register holds. The
/// object may be anywhere, but does not wrap around the address space.
fn place(pointer: RegState) -> (Object, u64) {
    let (size, off) = match pointer {
        // The frame pointer is the end of the stack, and offsets are negative.
        RegState::PtrToStack { off, .. } => (BPF_STACK_SIZE as u64, off + BPF_STACK_SIZE as i32),
        RegState::PtrToCtx { off } => (BPF_STATIC_CTX_SIZE as u64, off),
        RegState::PtrToMapValue {
            off, value_size, ..
        } => (u64::from(value_size), off),
        RegState::PtrToRingbufMem { off, size, .. } => (u64::from(size), off),
        _ => unreachable!(),
    };
    let start: u64 = kani::any();
    kani::assume(start.checked_add(size).is_some());
    (Object { start, size }, at(start, off))
}

fn any_call_stack() -> VerifierState {
    let mut frames = core::array::from_fn(|_| CallFrame::main_entry());
    for frame in &mut frames {
        frame.stack_init = kani::any();
    }
    VerifierState {
        frames: Frames(frames),
        acquired_refs: kani::any(),
    }
}

fn written(frame: &CallFrame, byte: usize) -> bool {
    frame.stack_init[byte / 64] >> (byte % 64) & 1 == 1
}

/// Where the pointer of a load or store points. Naming the stack frame keeps
/// each proof small; `unsafe_accesses_are_refused` covers frames that are gone.
#[derive(Clone, Copy)]
enum Target {
    /// Frame 0, which called the current function.
    CallerStack,
    /// Frame 1, the current one.
    OwnStack,
    Other(Pointer),
}

/// Rules 7 and 8: every load and store that the verifier accepts lies inside
/// the object that its pointer refers to.
///
/// R1 holds the pointer. A load goes to R0; a store takes R0 or an immediate.
fn access_stays_inside(target: Target, class: u8, size: u8) {
    let mut state = any_call_stack();
    let (pointer, stack) = match target {
        Target::CallerStack => (stack_pointer(0), Some(0)),
        Target::OwnStack => (stack_pointer(1), Some(1)),
        Target::Other(kind) => (any_pointer(kind), None),
    };
    kani::assume(in_bounds(pointer));
    let (object, address) = place(pointer);
    let source = any_scalar();
    state.cur_mut().regs[1] = pointer;
    state.cur_mut().regs[0] = source;
    let mut values = [0u64; 11];
    values[1] = address;
    values[0] = kani::any();
    let load = class == BPF_LDX;
    let insn = BpfInsn {
        code: BPF_MEM | size | class,
        dst_reg: if load { 0 } else { 1 },
        src_reg: if load { 1 } else { 0 },
        off: kani::any(),
        imm: kani::any(),
    };
    // Any one byte of each stack frame.
    let byte: usize = kani::any();
    kani::assume(byte < BPF_STACK_SIZE);
    let before = [0, 1].map(|frame| written(&state.frames[frame], byte));

    if verify_memory(&mut state, insn).is_err() {
        return;
    }
    let mut memory = Memory::default();
    run_memory(&mut values, insn, &mut memory);
    let access = memory.0.unwrap();
    assert!(access.write != load);
    assert!(access.start >= object.start && access.size <= object.size);
    assert!(access.start - object.start <= object.size - access.size);

    for frame in 0..2 {
        let first = (access.start - object.start) as usize;
        let covered = stack == Some(frame) && first <= byte && byte < first + access.size as usize;
        let after = written(&state.frames[frame], byte);
        if load {
            // Only written stack bytes can be read, and reading writes nothing.
            assert!(!covered || before[frame]);
            assert!(after == before[frame]);
        } else {
            assert!(after == (before[frame] || covered));
        }
    }
    let result = state.cur().regs[0];
    if load {
        assert!(result.is_scalar() && describes(result, values[0], &any_bases()));
    } else {
        assert!(result == source);
        assert!(!matches!(pointer, RegState::PtrToCtx { .. }));
        assert!(!matches!(
            pointer,
            RegState::PtrToMapValue {
                can_write: false,
                ..
            }
        ));
    }
    assert!(state.cur().regs[1] == pointer);
    assert!(state.cur().pc == 1);
}

fn stack_pointer(frame: usize) -> RegState {
    RegState::PtrToStack {
        frame,
        off: kani::any(),
    }
}

/// Prove `access_stays_inside` for every target and size, for one class.
macro_rules! prove_accesses {
    ($class:ident) => {
        prove_accesses!(@ $class;
            own_stack_1, own_stack_2, own_stack_4, own_stack_8 = Target::OwnStack;
            caller_stack_1, caller_stack_2, caller_stack_4, caller_stack_8 = Target::CallerStack;
            ctx_1, ctx_2, ctx_4, ctx_8 = Target::Other(Pointer::Ctx);
            map_value_1, map_value_2, map_value_4, map_value_8 = Target::Other(Pointer::MapValue);
            ringbuf_1, ringbuf_2, ringbuf_4, ringbuf_8 = Target::Other(Pointer::Ringbuf);
        );
    };
    (@ $class:ident; $($b:ident, $h:ident, $w:ident, $dw:ident = $target:expr;)+) => {$(
        prove_accesses!(@@ $class, $target; $b = BPF_B, $h = BPF_H, $w = BPF_W, $dw = BPF_DW);
    )+};
    (@@ $class:ident, $target:expr; $($case:ident = $size:ident),+) => {$(
        #[kani::proof]
        #[kani::unwind(9)]
        fn $case() {
            super::access_stays_inside($target, $class, $size);
        }
    )+};
}

mod loads_stay_inside_the_object {
    use super::*;
    prove_accesses!(BPF_LDX);
}

mod stores_stay_inside_the_object {
    use super::*;
    prove_accesses!(BPF_ST);
}

mod register_stores_stay_inside_the_object {
    use super::*;
    prove_accesses!(BPF_STX);
}

/// Rule 9: a load or store is refused if its base is not a usable pointer, if
/// its mode is not `BPF_MEM`, if it would write the frame pointer, or if it
/// would store a pointer.
///
/// The last three do not depend on the size, so those cases use one size.
fn is_refused(state: &mut VerifierState, code: u8, base: RegState, other: RegState, into: u8) {
    let load = code & 0x07 == BPF_LDX;
    state.cur_mut().regs[1] = base;
    state.cur_mut().regs[0] = other;
    let insn = BpfInsn {
        code,
        dst_reg: if load { into } else { 1 },
        src_reg: if load { 1 } else { 0 },
        off: kani::any(),
        imm: kani::any(),
    };
    assert!(verify_memory(state, insn).is_err());
}

const CLASSES: [u8; 3] = [BPF_LDX, BPF_ST, BPF_STX];

/// No class of access accepts `base`, whatever the size.
fn base_is_refused(base: RegState) {
    let mut state = any_call_stack();
    let number = any_scalar();
    for class in CLASSES {
        for size in [BPF_B, BPF_H, BPF_W, BPF_DW] {
            is_refused(&mut state, BPF_MEM | size | class, base, number, 0);
        }
    }
}

mod unsafe_accesses_are_refused {
    use super::*;
    macro_rules! refused {
        ($($case:ident = $base:expr;)+) => {$(
            #[kani::proof]
            #[kani::unwind(9)]
            fn $case() {
                base_is_refused($base);
            }
        )+};
    }
    refused! {
        uninitialized = RegState::NotInit;
        known_number = any_number(Some(kani::any()));
        unknown_number = any_number(None);
        function = any_opaque(0);
        map = any_opaque(1);
        maybe_null_map_value = any_opaque(2);
        maybe_null_ringbuf = any_opaque(3);
        missing_frame = stack_pointer(2);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn other_modes() {
        let mut state = any_call_stack();
        let (base, number) = (any_pointer(Pointer::MapValue), any_scalar());
        for class in CLASSES {
            for mode in 0..8 {
                if mode << 5 != BPF_MEM {
                    let code = mode << 5 | BPF_DW | class;
                    is_refused(&mut state, code, base, number, 0);
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn load_into_frame_pointer() {
        let mut state = any_call_stack();
        for kind in [
            Pointer::Ctx,
            Pointer::MapValue,
            Pointer::Ringbuf,
            Pointer::Stack,
        ] {
            let code = BPF_MEM | BPF_DW | BPF_LDX;
            is_refused(&mut state, code, any_pointer(kind), any_scalar(), 10);
        }
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn store_of_a_pointer() {
        let mut state = any_call_stack();
        let base = any_pointer(Pointer::MapValue);
        let code = BPF_MEM | BPF_DW | BPF_STX;
        for kind in [
            Pointer::Ctx,
            Pointer::MapValue,
            Pointer::Ringbuf,
            Pointer::Stack,
        ] {
            is_refused(&mut state, code, base, any_pointer(kind), 0);
        }
        for kind in 0..4 {
            is_refused(&mut state, code, base, any_opaque(kind), 0);
        }
        is_refused(&mut state, code, base, RegState::NotInit, 0);
    }
}

/// The largest value of a map: `BPF_MAX_VAL_BYTES` in `uring_security.rs`.
const MAX_MAP_BYTES: u32 = 4096;
/// The largest key: `BPF_MAX_KEY_BYTES`.
const MAX_KEY_BYTES: u32 = 256;

/// Only tracing programs with the right capability may read any address.
fn is_probe_read(helper: i32) -> bool {
    matches!(
        helper,
        BPF_FUNC_PROBE_READ
            | BPF_FUNC_PROBE_READ_USER
            | BPF_FUNC_PROBE_READ_KERNEL
            | BPF_FUNC_PROBE_READ_USER_STR
            | BPF_FUNC_PROBE_READ_KERNEL_STR
    )
}

/// The types of map that a helper is for.
fn is_for_map_type(helper: i32, map_type: u32) -> bool {
    let hash = matches!(
        map_type,
        BPF_MAP_TYPE_HASH | BPF_MAP_TYPE_PERCPU_HASH | BPF_MAP_TYPE_LRU_HASH
    );
    let array = matches!(map_type, BPF_MAP_TYPE_ARRAY | BPF_MAP_TYPE_PERCPU_ARRAY);
    match helper {
        BPF_FUNC_MAP_LOOKUP_ELEM | BPF_FUNC_MAP_UPDATE_ELEM => hash || array,
        BPF_FUNC_MAP_DELETE_ELEM => hash,
        BPF_FUNC_TAIL_CALL => map_type == BPF_MAP_TYPE_PROG_ARRAY,
        BPF_FUNC_REDIRECT_MAP => matches!(map_type, BPF_MAP_TYPE_DEVMAP | BPF_MAP_TYPE_CPUMAP),
        _ => map_type == BPF_MAP_TYPE_RINGBUF,
    }
}

/// Rule 9: a helper reaches through the program's pointers only what the
/// program may use itself, and what it returns is what the verifier claims.
///
/// `args` are the claims about R1 to R5. They may refer to map 1, to both stack
/// frames and to one other object. A claim about a map is taken to be true.
fn helper_call_is_safe(helper: i32, args: [RegState; 5], irq: bool) {
    let mut state = any_call_stack();
    for frame in &mut state.frames {
        frame.is_callback = kani::any();
    }
    // Real memory: the two stack frames and the other object do not overlap.
    let stacks: [u64; 2] = kani::any();
    let (other_start, other_size): (u64, u64) = kani::any();
    let areas = [
        (stacks[0], BPF_STACK_SIZE as u64),
        (stacks[1], BPF_STACK_SIZE as u64),
        (other_start, other_size),
    ];
    for (start, size) in areas {
        kani::assume(start != 0 && start.checked_add(size).is_some());
    }
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        kani::assume(
            areas[a].0 + areas[a].1 <= areas[b].0 || areas[b].0 + areas[b].1 <= areas[a].0,
        );
    }
    let mut maps = [Map {
        map_type: kani::any(),
        key_size: kani::any(),
        value_size: kani::any(),
        can_write: kani::any(),
    }; 2];
    // The verifier looks at stack bytes one by one. More than 512 never fit.
    let in_stack = args
        .iter()
        .any(|claim| matches!(claim, RegState::PtrToStack { .. }));
    let is_covered = |size: i64| !in_stack || size <= 16 || size > BPF_STACK_SIZE as i64;
    let needs_read = matches!(
        helper,
        BPF_FUNC_MAP_LOOKUP_ELEM
            | BPF_FUNC_TAIL_CALL
            | BPF_FUNC_RINGBUF_QUERY
            | BPF_FUNC_REDIRECT_MAP
    );
    let mut map_is_right = true;
    let mut other_is_writable = true;
    let mut values = [0u64; 11];
    for i in 0..5 {
        kani::assume(in_bounds(args[i]));
        values[i + 1] = match args[i] {
            RegState::PtrToStack { frame, off } => at(stacks[frame], off + BPF_STACK_SIZE as i32),
            RegState::PtrToCtx { off } => {
                kani::assume(other_size == BPF_STATIC_CTX_SIZE as u64);
                other_is_writable = false;
                at(other_start, off)
            }
            RegState::PtrToMapValue {
                value_size,
                off,
                can_write,
                ..
            } => {
                kani::assume(other_size == u64::from(value_size));
                other_is_writable = can_write;
                at(other_start, off)
            }
            RegState::PtrToRingbufMem { size, off, .. } => {
                kani::assume(other_size == u64::from(size));
                at(other_start, off)
            }
            RegState::ConstMapPtr {
                map_idx,
                map_type,
                key_size,
                value_size,
                can_read,
                can_write,
            } => {
                map_is_right = is_for_map_type(helper, map_type) && (can_read || !needs_read);
                kani::assume(map_idx == 1);
                if helper == BPF_FUNC_REDIRECT_MAP {
                    kani::assume(key_size == 4 && value_size == 4);
                }
                // The `bpf` system call refuses to create larger maps.
                kani::assume(key_size <= MAX_MAP_BYTES && value_size <= MAX_MAP_BYTES);
                kani::assume(is_covered(key_size.into()));
                // Only an update takes a value from the stack.
                kani::assume(helper != BPF_FUNC_MAP_UPDATE_ELEM || is_covered(value_size.into()));
                maps[1] = Map {
                    map_type,
                    key_size,
                    value_size,
                    can_write,
                };
                1
            }
            claim => {
                let value = kani::any();
                kani::assume(describes(claim, value, &any_bases()));
                let is_size = matches!(
                    claim,
                    RegState::Scalar {
                        const_val: Some(_),
                        ..
                    }
                );
                kani::assume(!is_size || is_covered(value as i64));
                value
            }
        };
        state.cur_mut().regs[i + 1] = args[i];
    }
    let kept = [any_scalar(), args[0]];
    state.cur_mut().regs[6] = kept[0];
    state.cur_mut().regs[7] = kept[1];
    state.frames[0].regs[6] = kept[1];
    let refs = state.acquired_refs;
    // Any one address, and the stack byte there if there is one.
    let address: u64 = kani::any();
    let byte_of = |frame: usize| {
        let byte = address.wrapping_sub(stacks[frame]);
        (byte < BPF_STACK_SIZE as u64).then_some(byte as usize)
    };
    let bytes = [byte_of(0), byte_of(1)];
    let is_written = |state: &VerifierState, frame: usize| {
        bytes[frame].is_some_and(|byte| written(&state.frames[frame], byte))
    };
    let before = [is_written(&state, 0), is_written(&state, 1)];

    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: helper,
    };
    let may_probe = kani::any();
    let Ok(has_tail_call) = verify_call(&mut state, insn, may_probe, kani::any()) else {
        return;
    };
    assert!(map_is_right && (may_probe || !is_probe_read(helper)));
    assert!(has_tail_call == (helper == BPF_FUNC_TAIL_CALL));
    let mut env = BpfExecEnv::start(&maps, irq, helper);
    // The record that ends here was reserved by an earlier call.
    let ends_record = matches!(helper, BPF_FUNC_RINGBUF_SUBMIT | BPF_FUNC_RINGBUF_DISCARD);
    let mut position = 0;
    if ends_record {
        let record = env.hold_record(other_size as usize);
        kani::assume(other_start == record.0);
        position = record.1;
    }
    let earlier = env.earlier_lookup();
    let result = run_call(&values, insn, &mut env);
    // Witness the premise of the postcondition. Mutating the effect (e.g.
    // leaving a deleted entry active) must not erase the witness itself.
    let settled = result == 0 || result == SyscallError::ENOENT as i64 as u64;
    let read_key = program::accesses()[0].is_some();
    let exercised = match helper {
        BPF_FUNC_MAP_LOOKUP_ELEM if !irq => {
            earlier.is_some_and(|(_, key, cpu)| key && cpu && read_key)
        }
        BPF_FUNC_MAP_DELETE_ELEM if !irq => earlier.is_some_and(|(_, key, _)| key && settled),
        BPF_FUNC_MAP_UPDATE_ELEM if !irq => {
            earlier.is_some_and(|(_, key, cpu)| key && cpu && settled)
        }
        _ if is_probe_read(helper) => program::probe_failed(),
        _ => true,
    };
    kani::cover!(exercised, "accepted helper reaches the relevant case");
    if let Some((address, same_key, same_cpu)) = earlier {
        match helper {
            BPF_FUNC_MAP_LOOKUP_ELEM if same_key && same_cpu => {
                // Admission of the key buffer may fail before the read.
                // Once the key was read, reuse is mandatory.
                assert!(result == if read_key { address } else { 0 });
            }
            BPF_FUNC_MAP_DELETE_ELEM => {
                let cancel = settled && same_key;
                assert!(env.pending_writeback() == !cancel);
            }
            BPF_FUNC_MAP_UPDATE_ELEM => {
                let cancel = settled && same_key && same_cpu;
                assert!(env.pending_writeback() == !cancel);
            }
            _ => {}
        }
    }
    assert!(env.tail_call_is_allowed());
    if ends_record {
        let submitted = helper == BPF_FUNC_RINGBUF_SUBMIT;
        assert!(env.record_ended(position, other_size as usize, submitted));
    }

    let mut overwritten = false;
    let accesses = program::accesses();
    for i in 0..3 {
        let Some(access) = accesses[i] else {
            continue;
        };
        if address.wrapping_sub(access.start) < access.size {
            overwritten |= access.write;
            let on_stack = bytes[0].is_some() || bytes[1].is_some();
            let in_other = address.wrapping_sub(other_start) < other_size;
            assert!(on_stack || in_other);
            assert!(!on_stack || access.write || before[0] || before[1]);
            assert!(!in_other || !access.write || other_is_writable);
        }
        // A successful reader supplies data. A fault must scrub it again.
        if access.write && (!is_probe_read(helper) || program::probe_failed()) {
            assert!(program::is_cleared(access.size));
        }
    }
    for frame in 0..2 {
        assert!(!is_written(&state, frame) || before[frame] || overwritten);
    }
    let regs = &state.cur().regs;
    match regs[0] {
        RegState::PtrToMapValueOrNull {
            map_idx,
            value_size,
            can_write,
        } => {
            assert!(map_idx == 1 && (!can_write || maps[1].can_write));
            let is_buffer = |(start, size)| result == start && value_size as usize <= size;
            assert!(result == 0 || env.looked_up().is_some_and(is_buffer));
        }
        RegState::PtrToRingbufMemOrNull {
            ref_id,
            map_idx,
            size: claimed,
        } => {
            assert!(map_idx == 1);
            let is_buffer = |(start, size)| result == start && claimed as usize <= size;
            assert!(result == 0 || env.reserved().is_some_and(is_buffer));
            // In task context the buffer is new, and allocated with zeros.
            let is_clear = |(start, size)| start == result && size == claimed as usize;
            assert!(result == 0 || !irq || program::cleared().is_some_and(is_clear));
            assert!(ref_id < 32 && refs & (1 << ref_id) == 0);
            assert!(state.acquired_refs == refs | (1 << ref_id));
        }
        claim => assert!(claim.is_scalar() && describes(claim, result, &any_bases())),
    }
    match helper {
        BPF_FUNC_REDIRECT | BPF_FUNC_REDIRECT_MAP => assert!(result <= 4),
        BPF_FUNC_GET_SMP_PROCESSOR_ID | BPF_FUNC_GET_PRANDOM_U32 => {
            assert!(result <= u64::from(u32::MAX))
        }
        _ => {}
    }
    if helper == BPF_FUNC_TAIL_CALL {
        assert!(refs == 0 && !state.frames.iter().any(|frame| frame.is_callback));
    }
    for claim in &regs[1..=5] {
        assert!(!claim.is_init());
    }
    assert!(regs[6] == kept[0]);
    // A record that was submitted or discarded cannot be used through a copy,
    // neither here nor in the calling function.
    let copies = [regs[7], state.frames[0].regs[6]];
    if let (RegState::PtrToRingbufMem { ref_id, .. }, true) = (args[0], ends_record) {
        assert!(!copies[0].is_init() && !copies[1].is_init());
        assert!(ref_id >= 32 || state.acquired_refs == refs & !(1 << ref_id));
    } else {
        assert!(copies == [kept[1]; 2]);
    }
    assert!(state.cur().pc == 1);
}

mod helper_calls_are_safe {
    use super::*;
    const NONE: RegState = RegState::NotInit;
    macro_rules! helper_calls {
        ($($case:ident = $helper:ident($($arg:expr),+), $irq:literal;)+) => {$(
            #[kani::proof]
            #[kani::unwind(18)]
            fn $case() {
                helper_call_is_safe(super::$helper, [$($arg),+], $irq);
            }
        )+};
    }
    fn map() -> RegState {
        any_opaque(1)
    }
    fn size() -> RegState {
        any_number(Some(kani::any()))
    }
    fn number() -> RegState {
        any_number(None)
    }
    helper_calls! {
        map_lookup = BPF_FUNC_MAP_LOOKUP_ELEM(map(), stack_pointer(1), NONE, NONE, NONE), false;
        map_lookup_irq = BPF_FUNC_MAP_LOOKUP_ELEM(map(), stack_pointer(0), NONE, NONE, NONE), true;
        map_update = BPF_FUNC_MAP_UPDATE_ELEM(map(), stack_pointer(1), stack_pointer(0), number(), NONE), false;
        map_update_irq = BPF_FUNC_MAP_UPDATE_ELEM(map(), stack_pointer(0), stack_pointer(1), number(), NONE), true;
        map_delete = BPF_FUNC_MAP_DELETE_ELEM(map(), stack_pointer(1), NONE, NONE, NONE), false;
        map_delete_irq = BPF_FUNC_MAP_DELETE_ELEM(map(), stack_pointer(0), NONE, NONE, NONE), true;
        tail_call = BPF_FUNC_TAIL_CALL(any_pointer(Pointer::Ctx), map(), number(), NONE, NONE), false;
        tail_call_irq = BPF_FUNC_TAIL_CALL(any_pointer(Pointer::Ctx), map(), number(), NONE, NONE), true;
        redirect = BPF_FUNC_REDIRECT(number(), number(), NONE, NONE, NONE), false;
        redirect_map = BPF_FUNC_REDIRECT_MAP(map(), number(), number(), NONE, NONE), false;
        get_prandom_u32 = BPF_FUNC_GET_PRANDOM_U32(NONE, NONE, NONE, NONE, NONE), false;
        get_smp_processor_id = BPF_FUNC_GET_SMP_PROCESSOR_ID(NONE, NONE, NONE, NONE, NONE), false;
        get_current_comm = BPF_FUNC_GET_CURRENT_COMM(stack_pointer(1), size(), NONE, NONE, NONE), false;
        probe_read_to_stack = BPF_FUNC_PROBE_READ(stack_pointer(0), size(), number(), NONE, NONE), false;
        probe_read_to_map_value = BPF_FUNC_PROBE_READ_KERNEL(any_pointer(Pointer::MapValue), size(), number(), NONE, NONE), false;
        probe_read_to_ringbuf = BPF_FUNC_PROBE_READ_USER_STR(any_pointer(Pointer::Ringbuf), size(), number(), NONE, NONE), false;
        probe_read_user = BPF_FUNC_PROBE_READ_USER(any_pointer(Pointer::MapValue), size(), number(), NONE, NONE), false;
        probe_read_kernel_str = BPF_FUNC_PROBE_READ_KERNEL_STR(any_pointer(Pointer::MapValue), size(), number(), NONE, NONE), false;
        ringbuf_output = BPF_FUNC_RINGBUF_OUTPUT(map(), stack_pointer(1), size(), number(), NONE), false;
        ringbuf_output_irq = BPF_FUNC_RINGBUF_OUTPUT(map(), stack_pointer(0), size(), number(), NONE), true;
        ringbuf_reserve = BPF_FUNC_RINGBUF_RESERVE(map(), size(), number(), NONE, NONE), false;
        ringbuf_reserve_irq = BPF_FUNC_RINGBUF_RESERVE(map(), size(), number(), NONE, NONE), true;
        ringbuf_submit = BPF_FUNC_RINGBUF_SUBMIT(any_pointer(Pointer::Ringbuf), number(), NONE, NONE, NONE), false;
        ringbuf_discard = BPF_FUNC_RINGBUF_DISCARD(any_pointer(Pointer::Ringbuf), number(), NONE, NONE, NONE), false;
        ringbuf_submit_irq = BPF_FUNC_RINGBUF_SUBMIT(any_pointer(Pointer::Ringbuf), number(), NONE, NONE, NONE), true;
        ringbuf_discard_irq = BPF_FUNC_RINGBUF_DISCARD(any_pointer(Pointer::Ringbuf), number(), NONE, NONE, NONE), true;
        ringbuf_query = BPF_FUNC_RINGBUF_QUERY(map(), number(), NONE, NONE, NONE), false;
    }
}

/// Rule 9, continued: the map helpers stay inside their own buffers for every
/// key and value size that a map can have. This runs the helper alone, since the
/// verifier looks at the bytes of a key one by one.
fn map_sizes_are_safe(helper: i32, irq: bool) {
    let map = Map {
        map_type: kani::any(),
        key_size: kani::any(),
        value_size: kani::any(),
        can_write: true,
    };
    kani::assume(map.key_size <= MAX_KEY_BYTES && map.value_size <= MAX_MAP_BYTES);
    let maps = [map; 2];
    let mut values: [u64; 11] = kani::any();
    values[1] = 1;
    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: helper,
    };
    let mut env = BpfExecEnv::start(&maps, irq, helper);
    run_call(&values, insn, &mut env);
    kani::cover!(program::accesses()[0].is_some_and(|key| key.size > 64));
}

mod map_sizes_are_safe {
    use super::*;
    macro_rules! map_sizes {
        ($($case:ident = $helper:ident, $irq:literal;)+) => {$(
            #[kani::proof]
            #[kani::unwind(7)]
            fn $case() {
                super::map_sizes_are_safe(super::$helper, $irq);
            }
        )+};
    }
    map_sizes! {
        lookup = BPF_FUNC_MAP_LOOKUP_ELEM, false;
        update = BPF_FUNC_MAP_UPDATE_ELEM, false;
        update_irq = BPF_FUNC_MAP_UPDATE_ELEM, true;
        delete = BPF_FUNC_MAP_DELETE_ELEM, false;
        delete_irq = BPF_FUNC_MAP_DELETE_ELEM, true;
    }
}

/// An interrupt program finds no key above 64 bytes, so nothing is read.
#[kani::proof]
#[kani::unwind(7)]
fn large_keys_are_not_found_in_interrupts() {
    let map = Map {
        map_type: kani::any(),
        key_size: kani::any(),
        value_size: kani::any(),
        can_write: kani::any(),
    };
    kani::assume(map.key_size <= MAX_KEY_BYTES && map.value_size <= MAX_MAP_BYTES);
    let maps = [map; 2];
    let mut values: [u64; 11] = kani::any();
    values[1] = 1;
    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: BPF_FUNC_MAP_LOOKUP_ELEM,
    };
    let mut env = BpfExecEnv::start(&maps, true, insn.imm);
    let result = run_call(&values, insn, &mut env);
    kani::cover!(result != 0);
    if map.key_size as usize > 64 || map.value_size as usize > 256 {
        assert!(result == 0 && program::accesses()[0].is_none());
    }
}

/// The `kind`-th sort of claim. A fixed `kind` keeps the proofs small.
fn claim_of(kind: usize) -> RegState {
    match kind {
        CONSTANT => any_number(Some(kani::any())),
        RANGE => any_number(None),
        STACK => any_pointer(Pointer::Stack),
        CTX => any_pointer(Pointer::Ctx),
        MAP_VALUE => any_pointer(Pointer::MapValue),
        RINGBUF => any_pointer(Pointer::Ringbuf),
        MAP => any_opaque(1),
        FUNC => any_opaque(0),
        8 => any_opaque(2),
        9 => any_opaque(3),
        _ => RegState::NotInit,
    }
}
const CONSTANT: usize = 0;
const RANGE: usize = 1;
const STACK: usize = 2;
const CTX: usize = 3;
const MAP_VALUE: usize = 4;
const RINGBUF: usize = 5;
const MAP: usize = 6;
const FUNC: usize = 7;
const NOT_INIT: usize = 10;

/// The same sort of claim, with a fixed size and place: a right argument.
fn right_claim_of(kind: usize) -> RegState {
    match kind {
        CONSTANT => RegState::scalar_const(8),
        STACK => RegState::PtrToStack { frame: 1, off: -16 },
        MAP => RegState::ConstMapPtr {
            map_idx: 1,
            map_type: kani::any(),
            key_size: 4,
            value_size: 8,
            can_read: kani::any(),
            can_write: kani::any(),
        },
        _ => claim_of(kind),
    }
}

/// Rule 10: a helper call with an argument of the wrong sort is refused. So no
/// helper takes a number for a pointer, and no pointer leaks through a flag.
///
/// `accepted` lists the sorts that each of R1, R2, ... may have. One argument at
/// a time gets any claim of any other sort; the others are right.
fn wrong_arguments_are_refused(helper: i32, accepted: &[&[usize]]) {
    let mut state = any_call_stack();
    for i in 0..accepted.len() {
        state.cur_mut().regs[i + 1] = right_claim_of(accepted[i][0]);
    }
    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: helper,
    };
    // Alternatives, because calls in sequence carry earlier assumptions along.
    let (position, wrong): (usize, usize) = kani::any();
    if position == accepted.len() {
        // The right arguments are accepted, so it is the wrong one that is
        // refused below. Two sorts of helper also need permission.
        let (may_probe, may_redirect) = kani::any();
        let accepted = verify_call(&mut state, insn, may_probe, may_redirect).is_ok();
        kani::cover!(accepted, "the right arguments are accepted");
        assert!(!accepted || may_probe || !is_probe_read(helper));
        let redirects = matches!(helper, BPF_FUNC_REDIRECT | BPF_FUNC_REDIRECT_MAP);
        assert!(!accepted || may_redirect || !redirects);
        return;
    }
    for i in 0..accepted.len() {
        for kind in 0..=NOT_INIT {
            if !accepted[i].contains(&kind) && position == i && wrong == kind {
                state.cur_mut().regs[i + 1] = claim_of(kind);
                assert!(verify_call(&mut state, insn, true, true).is_err());
                return;
            }
        }
    }
}

mod wrong_arguments_are_refused {
    use super::*;
    const SIZE: &[usize] = &[CONSTANT];
    const NUMBER: &[usize] = &[RANGE, CONSTANT];
    /// Any claim but `NOT_INIT`.
    const ANY_INIT: &[usize] = &[
        CONSTANT, RANGE, STACK, CTX, MAP_VALUE, RINGBUF, MAP, FUNC, 8, 9,
    ];
    macro_rules! refused {
        ($($case:ident = $helper:ident($($sorts:expr),+);)+) => {$(
            #[kani::proof]
            #[kani::unwind(12)]
            fn $case() {
                super::wrong_arguments_are_refused(super::$helper, &[$($sorts),+]);
            }
        )+};
    }
    refused! {
        map_lookup = BPF_FUNC_MAP_LOOKUP_ELEM(&[MAP], &[STACK]);
        map_update = BPF_FUNC_MAP_UPDATE_ELEM(&[MAP], &[STACK], &[STACK], NUMBER);
        map_delete = BPF_FUNC_MAP_DELETE_ELEM(&[MAP], &[STACK]);
        tail_call = BPF_FUNC_TAIL_CALL(&[CTX], &[MAP], NUMBER);
        get_current_comm = BPF_FUNC_GET_CURRENT_COMM(&[STACK], SIZE);
        probe_read = BPF_FUNC_PROBE_READ(&[STACK, MAP_VALUE, RINGBUF], SIZE, ANY_INIT);
        bpf_loop = BPF_FUNC_LOOP(NUMBER, &[FUNC], &[CONSTANT, RANGE, STACK, CTX, MAP_VALUE, MAP, FUNC], NUMBER);
        redirect = BPF_FUNC_REDIRECT(NUMBER, NUMBER);
        redirect_map = BPF_FUNC_REDIRECT_MAP(&[MAP], NUMBER, NUMBER);
        ringbuf_output = BPF_FUNC_RINGBUF_OUTPUT(&[MAP], &[STACK], SIZE, NUMBER);
        ringbuf_reserve = BPF_FUNC_RINGBUF_RESERVE(&[MAP], SIZE, NUMBER);
        ringbuf_submit = BPF_FUNC_RINGBUF_SUBMIT(&[RINGBUF], NUMBER);
        ringbuf_discard = BPF_FUNC_RINGBUF_DISCARD(&[RINGBUF], NUMBER);
        ringbuf_query = BPF_FUNC_RINGBUF_QUERY(&[MAP], NUMBER);
    }
}

/// A loop schedules its callback with bounded iteration index, context
/// and a fresh frame. A callback already on the call stack must be refused.
#[kani::proof]
#[kani::unwind(12)]
fn loop_callback_is_bounded() {
    let mut state = any_call_stack();
    state.frames[1].subprog_idx = 1;
    let (nr, subprog_idx, entry_pc): (u64, usize, usize) = kani::any();
    let ctx = any_pointer(Pointer::Ctx);
    let regs = &mut state.cur_mut().regs;
    regs[1] = RegState::scalar_range(0, nr);
    regs[2] = RegState::PtrToFunc {
        subprog_idx,
        entry_pc,
    };
    regs[3] = ctx;
    regs[4] = RegState::scalar_const(0);
    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: BPF_FUNC_LOOP,
    };
    let result = verify_call_with_callback(&mut state, insn, false, false);
    let accepted = result.is_ok();
    kani::cover!(accepted, "callback scheduled");
    if let Ok((_, scheduled)) = result {
        assert!(subprog_idx > 1);
        let cb = scheduled.as_ref().unwrap();
        assert!(cb.pc == entry_pc && cb.subprog_idx == subprog_idx && cb.is_callback);
        assert!(cb.callback_entry_refs == state.acquired_refs);
        assert!(cb.regs[1] == RegState::scalar_range(0, nr.min(BPF_MAX_LOOPS).saturating_sub(1)));
        assert!(cb.regs[2] == ctx);
        assert!(cb.regs[10] == RegState::PtrToStack { frame: 2, off: 0 });
    }
}

/// Rule 10, continued: an id that is not a helper is refused.
#[kani::proof]
#[kani::unwind(12)]
fn other_ids_are_refused() {
    let id: i32 = kani::any();
    kani::assume(!is_probe_read(id));
    kani::assume(!matches!(
        id,
        BPF_FUNC_MAP_LOOKUP_ELEM
            | BPF_FUNC_MAP_UPDATE_ELEM
            | BPF_FUNC_MAP_DELETE_ELEM
            | BPF_FUNC_KTIME_GET_NS
            | BPF_FUNC_KTIME_GET_BOOT_NS
            | BPF_FUNC_KTIME_GET_COARSE_NS
            | BPF_FUNC_GET_PRANDOM_U32
            | BPF_FUNC_GET_SMP_PROCESSOR_ID
            | BPF_FUNC_TAIL_CALL
            | BPF_FUNC_GET_CURRENT_PID_TGID
            | BPF_FUNC_GET_CURRENT_UID_GID
            | BPF_FUNC_GET_CURRENT_COMM
            | BPF_FUNC_GET_CURRENT_CGROUP_ID
            | BPF_FUNC_REDIRECT
            | BPF_FUNC_REDIRECT_MAP
            | BPF_FUNC_RINGBUF_OUTPUT
            | BPF_FUNC_RINGBUF_RESERVE
            | BPF_FUNC_RINGBUF_SUBMIT
            | BPF_FUNC_RINGBUF_DISCARD
            | BPF_FUNC_RINGBUF_QUERY
            | BPF_FUNC_LOOP
    ));
    let mut state = any_call_stack();
    for i in 1..=5 {
        let kind: usize = kani::any();
        kani::assume(kind <= NOT_INIT);
        state.cur_mut().regs[i] = claim_of(kind);
    }
    let insn = BpfInsn {
        code: BPF_JMP | BPF_CALL,
        dst_reg: 0,
        src_reg: 0,
        off: 0,
        imm: id,
    };
    assert!(verify_call(&mut state, insn, true, true).is_err());
}
