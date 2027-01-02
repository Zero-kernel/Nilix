// Prove production source, not a manually maintained copy of it.
//
// The kernel files are read at build time. The only edits are the ones needed
// to compile them as a module of this crate; each must match exactly once, so
// a change to the seam stops the build instead of silently proving less.
use std::{env, fs, path::PathBuf};

fn replace_exactly(count: usize, source: &mut String, from: &str, to: &str) {
    assert_eq!(
        source.matches(from).count(),
        count,
        "production seam drift: {from}"
    );
    *source = source.replace(from, to);
}

fn replace_once(source: &mut String, from: &str, to: &str) {
    replace_exactly(1, source, from, to);
}

/// `run.py --mutations` sets these to plant one bug and check that a proof
/// fails. They change the generated copy only, never the kernel source.
fn canonical_mutation_key(input: &str) -> &str {
    input
        .strip_prefix("../../kernel/")
        .unwrap_or_else(|| panic!("unexpected production input path: {input}"))
}

fn mutate(input: &str, source: &mut String, applied: &mut usize) {
    for name in ["FILE", "FROM", "TO"] {
        println!("cargo:rerun-if-env-changed=KANI_MUTATION_{name}");
    }
    if let Ok(file) = env::var("KANI_MUTATION_FILE") {
        let normalized = file.replace('\\', "/");
        let expected = normalized.strip_prefix("kernel/").unwrap_or(&normalized);
        if canonical_mutation_key(input) == expected {
            let from = env::var("KANI_MUTATION_FROM").unwrap();
            let to = env::var("KANI_MUTATION_TO").unwrap();
            assert_ne!(from, to, "mutation replacement must change source: {input}");
            replace_once(source, &from, &to);
            *applied += 1;
            println!("cargo:warning=planted a bug in the generated copy of {input}");
        }
    }
}

fn read(input: &str, applied: &mut usize) -> String {
    println!("cargo:rerun-if-changed={input}");
    let mut source = fs::read_to_string(input).unwrap().replace("\r\n", "\n");
    mutate(input, &mut source, applied);
    source
}

/// The text from `start` up to `end`, unchanged. Both must be unique.
fn section(source: &str, start: &str, end: &str) -> String {
    for marker in [start, end] {
        assert_eq!(
            source.matches(marker).count(),
            1,
            "production seam drift: {marker}"
        );
    }
    let from = source.find(start).unwrap();
    let to = source.find(end).unwrap();
    assert!(from < to, "production seam drift: {end} precedes {start}");
    source[from..to].to_owned()
}

/// The filter language, validators and interpreters of `seccomp/types.rs`.
fn seccomp(source: &str) -> String {
    let mut parts = [
        (
            "/// Action to take when a seccomp filter matches.\n",
            "/// Result of evaluating a seccomp filter.\n",
        ),
        (
            "/// BPF-like instruction for seccomp filters.\n",
            "/// Maximum program length to prevent DoS.\n",
        ),
        (
            "/// Linux x86_64 cBPF instruction (`struct sock_filter`, 8 bytes).\n",
            "/// Internal backing program representation for a compiled",
        ),
        (
            "/// Single source of truth for seccomp BPF evaluation (no fast_allow).\n",
            "/// Domain-separated FNV-1a ID for Linux cBPF filters",
        ),
        (
            "/// Bitmap for fast syscall allow checks.\n",
            "impl Default for FastAllowSet {",
        ),
        (
            "/// Seccomp errors.\n",
            "impl fmt::Display for SeccompError {",
        ),
        (
            "/// Validate a seccomp program.\n",
            "/// Compute filter ID from program.\n",
        ),
    ]
    .map(|(start, end)| section(source, start, end));
    // The install-time loop runs the same body for each of 512 syscall numbers.
    // Prove that body for one arbitrary number, which covers them all.
    for index in [3, 6] {
        replace_once(
            &mut parts[index],
            "for nr in 0u64..512 {",
            "for nr in proofs::one_syscall() {",
        );
    }
    // RET A can legitimately decode to Kill, the same action returned by
    // the fallthrough guard. Observe the PC at that guard independently of
    // the action. Every harness admits only validated filters.
    replace_once(
        &mut parts[3],
        "\n    SeccompAction::Kill\n}\n\n/// Shadow the interpreter",
        "\n    panic!(\"accepted Linux filter ran past its end\")\n}\n\n/// Shadow the interpreter",
    );
    // See `agreed` in src/model.rs.
    for (from, to) in [
        ("a = a.wrapping_mul(insn.k);", "a = agreed::mul(a, insn.k);"),
        ("a = a.wrapping_mul(x);", "a = agreed::mul(a, x);"),
        ("a /= insn.k;", "a = agreed::div(a, insn.k);"),
        ("a /= x;", "a = agreed::div(a, x);"),
        ("a %= insn.k;", "a = agreed::rem(a, insn.k);"),
        ("a %= x;", "a = agreed::rem(a, x);"),
    ] {
        replace_once(&mut parts[3], from, to);
    }
    let limit = section(
        source,
        "pub const MAX_INSNS: usize = ",
        "/// Instruction bound for TRUSTED, kernel-generated filters\n",
    );
    format!("{limit}\n{}", parts.join("\n"))
}

/// The scalar and pointer arithmetic of the eBPF verifier and interpreter.
///
/// Both live inside very long functions, so their match arms are lifted out
/// verbatim into functions of their own, and the verifier's decision and the
/// interpreter's result can be compared for the same instruction.
fn ebpf(source: &str) -> String {
    let types = [
        (
            "pub const BPF_MAX_INSNS: usize",
            "/// Metadata for a map referenced via",
        ),
        (
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\nenum RegState {",
            "struct VerifierState {",
        ),
        ("fn access_size_bytes(", "#[inline]\nfn verify_log_write("),
        (
            "fn check_stack_bounds(",
            "/// Find the subprogram `(subprog_idx, start_pc, end_pc)`",
        ),
        (
            "/// Evaluate a constant conditional jump predicate",
            "/// Let other tasks run during a long verification",
        ),
    ]
    .map(|(start, end)| section(source, start, end))
    .join("\n");
    let mut verify_alu = section(
        source,
        "                    if insn.dst_reg == 10 {\n                        verify_log_write(&mut log, \"ebpf: ALU write to read-only R10\\n\");",
        "                }\n\n                BPF_JMP | BPF_JMP32 => {\n",
    );
    let mut run_alu = section(
        source,
        "\n            BPF_ALU64 => {\n",
        "\n            BPF_JMP | BPF_JMP32 => {\n",
    );
    let run_jump = section(
        source,
        "                let taken = if class == BPF_JMP {\n",
        "                if taken {\n                    pc = ((pc as isize) + 1 + (insn.off as isize)) as usize;\n",
    );
    // See `agreed` in src/model.rs. Each operation appears for 64 and 32 bits.
    for (code, a, b) in [(&mut verify_alu, "au", "bu"), (&mut run_alu, "lhs", "rhs")] {
        for (from, to) in [
            (format!("{a}.wrapping_mul({b})"), "mul"),
            (format!("{a} / {b}\n"), "div"),
            (format!("{a} % {b}\n"), "rem"),
        ] {
            replace_exactly(2, code, &from, &format!("agreed::{to}({a}, {b})\n"));
        }
    }
    let frames = section(
        source,
        "    #[inline]\n    fn cur_frame_idx(&self)",
        "#[inline]\nfn access_size_bytes(",
    );
    let verify_memory = section(
        source,
        "                BPF_LDX => {\n                    if (insn.code & 0xe0) != BPF_MEM || insn.imm != 0 {\n                        verify_log_write(",
        "                BPF_ALU | BPF_ALU64 => {\n                    let is_64 = class == BPF_ALU64;\n                    if insn.dst_reg == 10 {\n                        verify_log_write(",
    );
    let mut run_memory = section(
        source,
        "\n            BPF_LDX => {\n                let addr = (regs[src] as i64)",
        "\n            BPF_ALU64 => {\n",
    );
    // Record each access instead of performing it, so a rule can judge it.
    for (from, to) in [
        ("core::ptr::read_unaligned(", "memory.read("),
        ("core::ptr::write_unaligned(", "memory.write("),
    ] {
        replace_exactly(4, &mut run_memory, from, to);
    }
    // `continue` ends the instruction in both originals, hence the one-pass loops.
    format!(
        "{types}
fn verify_alu(state: &mut Registers, insn: BpfInsn) -> Result<(), SyscallError> {{
    let mut log = ();
    let class = insn.code & 0x07;
    let op = insn.code & 0xf0;
    let src_mode = insn.code & 0x08;
    let is_64 = class == BPF_ALU64;
    for _ in 0..1 {{
{verify_alu}
    }}
    Ok(())
}}
fn run_alu(regs: &mut [u64; 11], insn: BpfInsn) {{
    let class = insn.code & 0x07;
    let op = insn.code & 0xf0;
    let src_mode = insn.code & 0x08;
    let (dst, src) = (insn.dst_reg as usize, insn.src_reg as usize);
    let mut pc = 0usize;
    for _ in 0..1 {{
        match class {{{run_alu}
            _ => unreachable!(),
        }}
    }}
}}
impl VerifierState {{
{frames}
fn verify_memory(state: &mut VerifierState, insn: BpfInsn) -> Result<(), SyscallError> {{
    let mut log = ();
    let class = insn.code & 0x07;
    match class {{
{verify_memory}
        _ => unreachable!(),
    }}
    Ok(())
}}
fn run_memory(regs: &mut [u64; 11], insn: BpfInsn, memory: &mut Memory) {{
    let class = insn.code & 0x07;
    let (dst, src) = (insn.dst_reg as usize, insn.src_reg as usize);
    let mut pc = 0usize;
    match class {{{run_memory}
        _ => unreachable!(),
    }}
}}
fn run_jump(regs: &[u64; 11], insn: BpfInsn) -> bool {{
    let class = insn.code & 0x07;
    let op = insn.code & 0xf0;
    let src_mode = insn.code & 0x08;
    let (dst, src) = (insn.dst_reg as usize, insn.src_reg as usize);
{run_jump}
    taken
}}
"
    )
}

/// The verifier's conditional jump, for the small state in `ebpf::jump`.
fn ebpf_jump(source: &str) -> String {
    let current_frame = section(
        source,
        "    #[inline]\n    fn cur_frame_idx(&self)",
        "    #[inline]\n    fn is_stack_range_init(&self, frame: usize",
    );
    let references = section(
        source,
        "    fn release_ringbuf_ref(",
        "#[inline]\nfn access_size_bytes(",
    );
    let width = section(
        source,
        "                    let is_64 = class == BPF_JMP;\n                    if op == BPF_EXIT {\n",
        "                    if op == BPF_EXIT {\n",
    );
    let jump = section(
        source,
        "                    if !matches!(\n                        op,\n                        BPF_JEQ\n",
        "                    if let Some(f_st) = fall_opt.take() {\n",
    );
    // `references` includes the end of the impl.
    format!(
        "impl VerifierState {{
{current_frame}
{references}
/// The states after a jump at `cur_pc`: if it is taken, and if it is not.
pub fn verify_jump(
    mut state: VerifierState,
    insn: BpfInsn,
    cur_pc: usize,
    (sub_start, sub_end): (usize, usize),
    is_imm64_second: [u8; 6],
) -> Result<[Option<VerifierState>; 2], SyscallError> {{
    let mut log = ();
    let class = insn.code & 0x07;
    let op = insn.code & 0xf0;
    let src_mode = insn.code & 0x08;
{width}
{jump}
    Ok([taken_opt, fall_opt])
}}
"
    )
}

/// Every helper id in `ebpf.rs`. A new one stops the build: give it a case in
/// `helper_calls_are_safe` and `wrong_arguments_are_refused`, then add it here.
const HELPERS: &str = "MAP_LOOKUP_ELEM MAP_UPDATE_ELEM MAP_DELETE_ELEM PROBE_READ KTIME_GET_NS GET_PRANDOM_U32 GET_SMP_PROCESSOR_ID TAIL_CALL GET_CURRENT_PID_TGID GET_CURRENT_UID_GID GET_CURRENT_COMM REDIRECT REDIRECT_MAP GET_CURRENT_CGROUP_ID PROBE_READ_USER PROBE_READ_KERNEL PROBE_READ_USER_STR PROBE_READ_KERNEL_STR KTIME_GET_BOOT_NS RINGBUF_OUTPUT RINGBUF_RESERVE RINGBUF_SUBMIT RINGBUF_DISCARD RINGBUF_QUERY KTIME_GET_COARSE_NS LOOP";

/// Both sides of a helper call. The loop verifier schedules a callback;
/// executing callback programs is outside the single-instruction model.
fn ebpf_call(source: &str) -> String {
    let ids = source.lines().filter_map(|line| {
        let id = line.strip_prefix("pub const BPF_FUNC_")?;
        Some(id.split(':').next().unwrap())
    });
    let ids = ids.collect::<Vec<_>>().join(" ");
    assert_eq!(ids, HELPERS, "a helper was added or removed");
    let join = |parts: &[(&str, &str)]| -> String {
        let parts = parts.iter().map(|(start, end)| section(source, start, end));
        parts.collect::<Vec<_>>().join("\n")
    };
    let verify_call = section(
        source,
        "                        match insn.imm {\n                            BPF_FUNC_MAP_LOOKUP_ELEM => {\n",
        "                    if op == BPF_JA {\n                        if !is_64\n",
    );
    let slots = join(&[(
        "pub const BPF_IRQ_LOOKUP_SLOTS: usize",
        "/// Optional fault-safe memory probe callbacks",
    )]);
    let mut helpers = join(&[
        (
            "    fn is_irq_safe(&self) -> bool {",
            "    /// Populate per-invocation CPU, cgroup v2 ID",
        ),
        (
            "    unsafe fn helper_map_lookup(",
            "impl Drop for BpfExecEnv<'_> {",
        ),
        (
            "/// Lock-free xorshift64* PRNG state",
            "extern \"C\" fn jit_helper_get_current_cgroup_id(",
        ),
        (
            "extern \"C\" fn jit_helper_redirect(",
            "fn helper_fn_address(helper_id: i32)",
        ),
        (
            "extern \"C\" fn jit_helper_ringbuf_output(",
            "extern \"C\" fn jit_helper_bpf_loop(",
        ),
        (
            "extern \"C\" fn jit_helper_map_lookup(",
            "extern \"C\" fn jit_helper_ktime_get_ns(",
        ),
    ]);
    // Record each use of a program's pointer instead of performing it.
    for (count, from, to) in [
        (7, "core::slice::from_raw_parts(", "program::read("),
        (3, "core::slice::from_raw_parts_mut(", "program::write("),
        (5, "core::ptr::copy_nonoverlapping(", "program::copy("),
        // The rules judge addresses and sizes, and what is cleared.
        (7, ".fill(0)", ".forget()"),
        (1, ".copy_from_slice(", ".forget_like("),
        (2, ".clone_from_slice(", ".forget_like("),
    ] {
        replace_exactly(count, &mut helpers, from, to);
    }
    let dispatch = join(&[
        (
            "                        BPF_FUNC_MAP_LOOKUP_ELEM => jit_helper_map_lookup(\n",
            "                        BPF_FUNC_KTIME_GET_NS => jit_helper_ktime_get_ns(\n",
        ),
        (
            "                        BPF_FUNC_GET_PRANDOM_U32 => jit_helper_get_prandom_u32(\n",
            "                        BPF_FUNC_GET_CURRENT_PID_TGID => jit_helper_get_pid_tgid(\n",
        ),
        (
            "                        BPF_FUNC_GET_CURRENT_COMM => jit_helper_get_current_comm(\n",
            "                        BPF_FUNC_GET_CURRENT_CGROUP_ID => jit_helper_get_current_cgroup_id(\n",
        ),
        (
            "                        BPF_FUNC_PROBE_READ_USER => jit_helper_probe_read_user(\n",
            "                        _ => 0,\n                    };\n                    pc += 1;\n",
        ),
    ]);
    // `verify_call` ends with the brace of `if op == BPF_CALL`, and `helpers`
    // starts inside an impl.
    format!(
        "{slots}
impl BpfExecEnv<'_> {{
{helpers}
/// Returns whether the program was marked as making tail calls and any
/// callback frame scheduled by `bpf_loop`.
pub fn verify_call_with_callback(
    state: &mut VerifierState,
    insn: BpfInsn,
    allow_probe_read: bool,
    allow_xdp_redirect: bool,
) -> Result<(bool, Option<CallFrame>), SyscallError> {{
    let mut log = ();
    let mut has_tail_call = false;
    let mut dfs_stack = DfsStack(None);
    for _ in 0..1 {{
        {{
{verify_call}
    }}
    Ok((has_tail_call, dfs_stack.0))
}}
/// Returns whether the program was marked as making tail calls.
pub fn verify_call(
    state: &mut VerifierState,
    insn: BpfInsn,
    allow_probe_read: bool,
    allow_xdp_redirect: bool,
) -> Result<bool, SyscallError> {{
    verify_call_with_callback(state, insn, allow_probe_read, allow_xdp_redirect)
        .map(|(has_tail_call, _)| has_tail_call)
}}
/// The value that the interpreter puts into R0.
pub fn run_call(regs: &[u64; 11], insn: BpfInsn, env: &mut BpfExecEnv<'_>) -> u64 {{
    let env_ptr = env as *mut BpfExecEnv<'_> as *mut ();
    match insn.imm {{
{dispatch}
        _ => unreachable!(),
    }}
}}
"
    )
}

/// Native regression tests use the actual byte writes, including those made
/// before an injected read fault. Only the external memory reader is a stub.
fn probe_test_source(source: &str) -> String {
    let limit = section(
        source,
        "pub const BPF_STACK_SIZE:",
        "pub const BPF_STATIC_CTX_SIZE:",
    );
    let callback = section(
        source,
        "pub type ProbeReadFn =",
        "/// Execution environment shared by one invocation",
    );
    let read_string = section(
        source,
        "fn probe_read_str_via(",
        "/// Lock-free, `.ex_table`-protected kernel virtual memory probe reader",
    );
    let probe = section(
        source,
        "    unsafe fn helper_probe_read_kernel(",
        "    unsafe fn helper_probe_read_user(",
    );
    format!("{limit}\n{callback}\n{read_string}\nimpl ProbeEnv {{\n{probe}\n}}")
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let mut applied_mutations = 0usize;

    let mut cap = read("../../kernel/cap/lib.rs", &mut applied_mutations);
    // `mm` and `klog_always!` come from src/model.rs; `drivers` is link-only.
    replace_once(&mut cap, "\nextern crate drivers;\n", "\n");
    replace_once(&mut cap, "\n#[macro_use]\nextern crate klog;\n", "\n");
    // The allocator may refuse too; see `mm::reserve_exact`.
    replace_once(
        &mut cap,
        "    values\n        .try_reserve_exact(capacity)\n",
        "    mm::reserve_exact(&mut values, capacity)\n",
    );
    // Crate-level attributes are not allowed in an included module. Features
    // are declared by src/lib.rs instead.
    let cap: String = cap
        .lines()
        .filter(|line| !line.starts_with("#![") && !line.starts_with("//!"))
        .flat_map(|line| [line, "\n"])
        .collect();
    fs::write(out.join("cap.rs"), cap).unwrap();

    let types: String = read("../../kernel/cap/types.rs", &mut applied_mutations)
        .lines()
        .filter(|line| !line.starts_with("//!"))
        .flat_map(|line| [line, "\n"])
        .collect();
    fs::write(out.join("types.rs"), types).unwrap();

    let filter = seccomp(&read(
        "../../kernel/seccomp/types.rs",
        &mut applied_mutations,
    ));
    fs::write(out.join("seccomp.rs"), filter).unwrap();

    let source = read("../../kernel/kernel_core/ebpf.rs", &mut applied_mutations);
    fs::write(out.join("ebpf.rs"), ebpf(&source)).unwrap();
    fs::write(out.join("ebpf_jump.rs"), ebpf_jump(&source)).unwrap();
    fs::write(out.join("ebpf_call.rs"), ebpf_call(&source)).unwrap();
    fs::write(out.join("probe_test.rs"), probe_test_source(&source)).unwrap();

    if env::var("KANI_MUTATION_FILE").is_ok() {
        assert_eq!(
            applied_mutations, 1,
            "mutation must apply to exactly one production input"
        );
    }
}
