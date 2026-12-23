// Prove production source, not a manually maintained copy of it.
//
// The kernel files are read at build time. The only edits are the ones needed
// to compile them as a module of this crate; each must match exactly once, so
// a change to the seam stops the build instead of silently proving less.
use std::{env, fs, path::PathBuf};

fn replace_once(source: &mut String, from: &str, to: &str) {
    assert_eq!(
        source.matches(from).count(),
        1,
        "production seam drift: {from}"
    );
    *source = source.replacen(from, to, 1);
}

/// `run.py --mutations` sets these to plant one bug and check that a proof
/// fails. They change the generated copy only, never the kernel source.
fn mutate(input: &str, source: &mut String) {
    for name in ["FILE", "FROM", "TO"] {
        println!("cargo:rerun-if-env-changed=KANI_MUTATION_{name}");
    }
    if env::var("KANI_MUTATION_FILE").is_ok_and(|file| input.ends_with(&file)) {
        let from = env::var("KANI_MUTATION_FROM").unwrap();
        let to = env::var("KANI_MUTATION_TO").unwrap();
        replace_once(source, &from, &to);
        println!("cargo:warning=planted a bug in the generated copy of {input}");
    }
}

fn read(input: &str) -> String {
    println!("cargo:rerun-if-changed={input}");
    let mut source = fs::read_to_string(input).unwrap().replace("\r\n", "\n");
    mutate(input, &mut source);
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
    // See `arith` in src/model.rs.
    for (from, to) in [
        ("a = a.wrapping_mul(insn.k);", "a = arith::mul(a, insn.k);"),
        ("a = a.wrapping_mul(x);", "a = arith::mul(a, x);"),
        ("a /= insn.k;", "a = arith::div(a, insn.k);"),
        ("a /= x;", "a = arith::div(a, x);"),
        ("a %= insn.k;", "a = arith::rem(a, insn.k);"),
        ("a %= x;", "a = arith::rem(a, x);"),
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

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let mut cap = read("../../kernel/cap/lib.rs");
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

    let types: String = read("../../kernel/cap/types.rs")
        .lines()
        .filter(|line| !line.starts_with("//!"))
        .flat_map(|line| [line, "\n"])
        .collect();
    fs::write(out.join("types.rs"), types).unwrap();

    let filter = seccomp(&read("../../kernel/seccomp/types.rs"));
    fs::write(out.join("seccomp.rs"), filter).unwrap();
}
