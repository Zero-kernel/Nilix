/// Exercise the generated cBPF interpreter without the model checker. Use
/// concrete arithmetic and the same one-syscall specialization as the proofs.
mod linux_tests {
    use core::mem::size_of;

    mod proofs {
        pub fn one_syscall() -> [u64; 1] {
            [39]
        }
    }
    mod agreed {
        pub fn mul(a: u32, b: u32) -> u32 {
            a.wrapping_mul(b)
        }
        pub fn div(a: u32, b: u32) -> u32 {
            a / b
        }
        pub fn rem(a: u32, b: u32) -> u32 {
            a % b
        }
    }
    include!(concat!(env!("OUT_DIR"), "/seccomp.rs"));

    fn insn(code: u16, k: u32) -> LinuxSockFilter {
        LinuxSockFilter {
            code,
            k,
            jt: 0,
            jf: 0,
        }
    }

    #[test]
    fn tainted_divisor_may_kill_before_allow() {
        for op in [CBPF_ALU_DIV_X, CBPF_ALU_MOD_X] {
            let prog = [
                insn(CBPF_LD_W_ABS, 8),
                insn(CBPF_ALU_ADD_K, 1),
                insn(CBPF_MISC_TAX, 0),
                insn(op, 0),
                insn(CBPF_RET_K, SECCOMP_RET_ALLOW),
            ];
            assert!(validate_linux_cbpf(&prog).is_ok());
            assert_eq!(
                interpret_linux_cbpf(&prog, 39, &[0; 6], 0),
                SeccompAction::Allow
            );
            assert_eq!(
                interpret_linux_cbpf(&prog, 39, &[0; 6], u32::MAX.into()),
                SeccompAction::Kill
            );
            assert!(!compute_fast_allow_linux_cbpf(&prog).get(39));
        }
    }

    #[test]
    #[should_panic(expected = "accepted Linux filter ran past its end")]
    fn falling_off_the_program_is_distinct_from_a_kill_return() {
        // Deliberately bypass validation to exercise the proof's PC observer.
        let prog = [insn(CBPF_LD_IMM, 0)];
        interpret_linux_cbpf(&prog, 39, &[0; 6], 0);
    }

    #[test]
    fn constant_arithmetic_can_return_allow_through_a() {
        for (op, x) in [
            (CBPF_ALU_MUL_K, 1),
            (CBPF_ALU_MUL_X, 1),
            (CBPF_ALU_DIV_K, 1),
            (CBPF_ALU_DIV_X, 1),
            (CBPF_ALU_MOD_K, u32::MAX),
            (CBPF_ALU_MOD_X, u32::MAX),
        ] {
            let prog = [
                insn(CBPF_LDX_IMM, x),
                insn(CBPF_LD_IMM, SECCOMP_RET_ALLOW),
                insn(op, x),
                insn(CBPF_RET_A, 0),
            ];
            assert!(validate_linux_cbpf(&prog).is_ok());
            assert!(compute_fast_allow_linux_cbpf(&prog).get(39));
            assert_eq!(
                interpret_linux_cbpf(&prog, 39, &[0; 6], 0),
                SeccompAction::Allow
            );
        }
    }
}

mod kernel_probe {
    include!(concat!(env!("OUT_DIR"), "/probe_test.rs"));

    struct ProbeEnv {
        probe_read_kernel_fn: Option<ProbeReadFn>,
    }

    // The string helper calls once per byte. Let the first byte through,
    // then fault. A bulk reader can write a prefix and fault in one call.
    fn default_probe_read_kernel(dst: &mut [u8], addr: u64) -> Result<(), i64> {
        assert!(dst.iter().all(|&byte| byte == 0));
        dst[0] = 0x55;
        if dst.len() == 1 && addr == 1 {
            Ok(())
        } else {
            Err(-14)
        }
    }

    #[test]
    fn faulting_probe_scrubs_partial_data() {
        let env = ProbeEnv {
            probe_read_kernel_fn: None,
        };
        for string in [false, true] {
            let mut bytes = [0xaa; 8];
            // SAFETY: the destination is a live array of exactly this size.
            let rc = unsafe {
                env.helper_probe_read_kernel(bytes.as_mut_ptr(), bytes.len() as u64, 1, string)
            };
            assert_eq!(rc as i64, -14);
            assert_eq!(bytes, [0; 8]);
        }
    }
}
