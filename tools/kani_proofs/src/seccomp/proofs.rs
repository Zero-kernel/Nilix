//! Rules for seccomp filters, which are programs supplied by untrusted code.
//!
//! The general rules quantify over all programs of the stated length and all
//! syscall inputs. A separate five-instruction witness exercises divisor taint.
use super::*;

/// Instructions per symbolic program.
const INSNS: usize = 4;

fn any_action() -> SeccompAction {
    match kani::any::<u8>() % 8 {
        0 => SeccompAction::Allow,
        1 => SeccompAction::Log,
        2 => SeccompAction::Trace(kani::any()),
        3 => SeccompAction::UserNotif,
        4 => SeccompAction::Errno(kani::any()),
        5 => SeccompAction::Trap(kani::any()),
        6 => SeccompAction::Kill,
        _ => SeccompAction::KillProcess,
    }
}

fn any_native() -> SeccompInsn {
    let (value, t, f) = (kani::any(), kani::any(), kani::any());
    match kani::any::<u8>() % 14 {
        0 => SeccompInsn::LdSyscallNr,
        1 => SeccompInsn::LdArg(t),
        2 => SeccompInsn::LdConst(value),
        3 => SeccompInsn::And(value),
        4 => SeccompInsn::Or(value),
        5 => SeccompInsn::Shr(t),
        6 => SeccompInsn::JmpEq(value, t, f),
        7 => SeccompInsn::JmpNe(value, t, f),
        8 => SeccompInsn::JmpLt(value, t, f),
        9 => SeccompInsn::JmpLe(value, t, f),
        10 => SeccompInsn::JmpGt(value, t, f),
        11 => SeccompInsn::JmpGe(value, t, f),
        12 => SeccompInsn::Jmp(t),
        _ => SeccompInsn::Ret(any_action()),
    }
}

/// Any 8 bytes: user space controls every bit of a Linux filter.
fn any_linux() -> LinuxSockFilter {
    LinuxSockFilter {
        code: kani::any(),
        jt: kani::any(),
        jf: kani::any(),
        k: kani::any(),
    }
}

/// Rule 1: an accepted native filter stops at one of its own `Ret`s.
///
/// Every `Ret` here allows, and every way of leaving the program does not, so
/// any other result means that execution ran past the end. The loop bound
/// proves that it stops within one step per instruction.
#[kani::proof]
#[kani::unwind(5)]
fn accepted_native_filter_ends_in_its_own_ret() {
    let prog: [SeccompInsn; INSNS] = core::array::from_fn(|_| any_native());
    for insn in &prog {
        if let SeccompInsn::Ret(action) = insn {
            kani::assume(matches!(action, SeccompAction::Allow));
        }
    }
    kani::assume(validate_program(&prog).is_ok());
    let result = interpret_program(&prog, SeccompAction::Kill, kani::any(), &kani::any());
    assert!(result == SeccompAction::Allow);
}

/// Rule 2: the same for Linux filters.
///
/// Division by a zero `X` is the one other way to stop: it kills, as in Linux.
#[kani::proof]
#[kani::unwind(5)]
fn accepted_linux_filter_ends_in_its_own_ret() {
    agreed::disable_memo();
    let prog: [LinuxSockFilter; INSNS] = core::array::from_fn(|_| any_linux());
    for insn in &prog {
        kani::assume(insn.code != CBPF_RET_A);
        kani::assume(insn.code != CBPF_RET_K || insn.k == SECCOMP_RET_ALLOW);
        kani::assume(insn.code != CBPF_ALU_DIV_X && insn.code != CBPF_ALU_MOD_X);
    }
    kani::assume(validate_linux_cbpf(&prog).is_ok());
    let result = interpret_linux_cbpf(&prog, kani::any(), &kani::any(), kani::any());
    assert!(result == SeccompAction::Allow);
}

/// RET A can decode to Kill, so an action alone cannot distinguish a valid
/// return from running past the program. Observe the production interpreter
/// at every fetch. Only DIV/MOD X may stop early (on a zero divisor).
#[kani::proof]
#[kani::unwind(5)]
fn accepted_linux_filter_with_ret_a_stays_in_bounds() {
    agreed::disable_memo();
    let prog: [LinuxSockFilter; INSNS] = core::array::from_fn(|_| any_linux());
    kani::assume(validate_linux_cbpf(&prog).is_ok());
    let mut last = None;
    let mut steps = 0;
    run_linux_cbpf(&prog, kani::any(), &kani::any(), kani::any(), |insn| {
        steps += 1;
        assert!(steps <= INSNS);
        last = Some(insn.code);
        true
    });
    kani::cover!(last == Some(CBPF_RET_A));
    assert!(matches!(
        last,
        Some(CBPF_RET_K | CBPF_RET_A | CBPF_ALU_DIV_X | CBPF_ALU_MOD_X)
    ));
}

static mut SYSCALL: u64 = 0;

/// The syscall number under proof; stands in for the loop over all 512.
pub(super) fn one_syscall() -> [u64; 1] {
    [unsafe { SYSCALL }]
}

fn any_fast_syscall() -> u64 {
    let nr = kani::any();
    kani::assume(nr < 512);
    unsafe { SYSCALL = nr }
    nr
}

/// Prove `$rule::<n>()` separately for every listed program length `n`.
///
/// The loop bound must be `n + 1`: Kani explores every iteration up to it, and
/// each costs more than the last. A bound that is too low fails the proof.
macro_rules! prove_for_lengths {
    ($rule:ident: $($case:ident = $n:literal, unwind $bound:literal);+) => {
        mod $rule {
            $(
                #[kani::proof]
                #[kani::unwind($bound)]
                fn $case() {
                    super::$rule::<$n>();
                }
            )+
        }
    };
}

/// Rule 3: the fast path never allows what the full filter would not
/// (INV-SEC-01), whatever the arguments.
///
/// Four instructions are the least that can load an argument, test it and
/// return one of two actions. Shorter programs prove almost nothing here.
fn native_fast_allow_agrees_with_the_filter<const N: usize>() {
    let prog: [SeccompInsn; N] = core::array::from_fn(|_| any_native());
    let default_action = any_action();
    kani::assume(validate_program(&prog).is_ok());
    let nr = any_fast_syscall();
    if compute_fast_allow(&prog, default_action).get(nr as usize) {
        let result = interpret_program(&prog, default_action, nr, &kani::any());
        assert!(result == SeccompAction::Allow);
    }
}
prove_for_lengths!(native_fast_allow_agrees_with_the_filter: len4 = 4, unwind 5; len5 = 5, unwind 6);

/// Rule 4: the same for Linux filters, which can also read the instruction
/// pointer. Three instructions are the least that matter: load a word, change
/// it so that zero means ALLOW, and return it.
///
/// Repeated arithmetic on the same inputs agrees across the two runs.
fn linux_fast_allow_agrees_with_the_filter<const N: usize>() {
    let prog: [LinuxSockFilter; N] = core::array::from_fn(|_| any_linux());
    kani::assume(validate_linux_cbpf(&prog).is_ok());
    let nr = any_fast_syscall();
    if compute_fast_allow_linux_cbpf(&prog).get(nr as usize) {
        let result = interpret_linux_cbpf(&prog, nr, &kani::any(), kani::any());
        assert!(result == SeccompAction::Allow);
    }
}
prove_for_lengths!(linux_fast_allow_agrees_with_the_filter: len3 = 3, unwind 4);

/// Rule 4 again, for four instructions. Too slow for CI: see `slow` in rules.json.
#[kani::proof]
#[kani::unwind(5)]
fn linux_fast_allow_agrees_for_four_instructions() {
    linux_fast_allow_agrees_with_the_filter::<4>();
}

/// The placeholder IP is zero. Adding one makes its divisor nonzero,
/// while a real IP with low word u32::MAX must kill before the final ALLOW.
#[kani::proof]
#[kani::unwind(6)]
fn linux_fast_allow_rejects_tainted_divisors() {
    let insn = |code, k| LinuxSockFilter {
        code,
        jt: 0,
        jf: 0,
        k,
    };
    let op = if kani::any() {
        CBPF_ALU_DIV_X
    } else {
        CBPF_ALU_MOD_X
    };
    let prog = [
        insn(CBPF_LD_W_ABS, 8),
        insn(CBPF_ALU_ADD_K, 1),
        insn(CBPF_MISC_TAX, 0),
        insn(op, 0),
        insn(CBPF_RET_K, SECCOMP_RET_ALLOW),
    ];
    assert!(validate_linux_cbpf(&prog).is_ok());
    let nr = any_fast_syscall();
    let result = interpret_linux_cbpf(&prog, nr, &[0; 6], u32::MAX.into());
    assert!(result == SeccompAction::Kill);
    assert!(!compute_fast_allow_linux_cbpf(&prog).get(nr as usize));
}

/// Rule 5: setting one fast-allow bit changes no other.
#[kani::proof]
fn fast_allow_bits_are_independent() {
    let mut set = FastAllowSet { bits: kani::any() };
    let (changed, other): (usize, usize) = (kani::any(), kani::any());
    let before = set.get(other);
    set.set(changed);
    let expected = before || (other == changed && other < 512);
    assert!(set.get(other) == expected);
}

/// Rule 6: a Linux return value allows only through the ALLOW action.
#[kani::proof]
fn only_the_allow_action_allows() {
    let ret: u32 = kani::any();
    let allows = decode_linux_seccomp_action(ret) == SeccompAction::Allow;
    assert!(allows == (ret & 0xffff_0000 == 0x7fff_0000));
}

/// Rule 7: a load returns the word of `struct seccomp_data` at that offset,
/// and refuses offsets outside it or between words.
#[kani::proof]
#[kani::unwind(17)]
fn data_loads_read_the_right_word() {
    let (nr, args, ip): (u64, [u64; 6], u64) = (kani::any(), kani::any(), kani::any());
    // The layout in Linux: nr, arch, instruction_pointer, args[6].
    let mut data = [0u32; 16];
    data[0] = nr as u32;
    data[1] = AUDIT_ARCH_X86_64;
    data[2] = ip as u32;
    data[3] = (ip >> 32) as u32;
    for i in 0..6 {
        data[4 + 2 * i] = args[i] as u32;
        data[5 + 2 * i] = (args[i] >> 32) as u32;
    }
    let offset: u32 = kani::any();
    let word = load_seccomp_data_word(offset, nr, &args, ip);
    if offset < 64 && offset % 4 == 0 {
        assert!(word == Some(data[offset as usize / 4]));
    } else {
        assert!(word.is_none());
    }
}
