//! Rules for the eBPF verifier, checked against the reference interpreter.
//!
//! The verifier tracks a claim about every register. Accepted programs may run
//! as native code without further checks, so each claim must hold for every
//! value the program can really compute. A claim that is too narrow is the
//! classic eBPF verifier vulnerability.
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
    let mut frames = [CallFrame::main_entry(), CallFrame::main_entry()];
    for frame in &mut frames {
        frame.stack_init = kani::any();
    }
    VerifierState {
        frames: Frames(frames),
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
