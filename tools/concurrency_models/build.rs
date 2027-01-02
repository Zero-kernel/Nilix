// Instrument production methods, not a manually maintained algorithm replica.
use std::{env, fs, path::PathBuf};
fn replace_exact(source: &mut String, from: &str, to: &str, expected: usize) {
    assert_eq!(
        source.matches(from).count(),
        expected,
        "production seam drift: {from}"
    );
    *source = source.replace(from, to);
}
fn replace_once(source: &mut String, from: &str, to: &str) {
    replace_exact(source, from, to, 1);
}
fn main() {
    let input = "../../kernel/kernel_core/steal_hint.rs";
    println!("cargo:rerun-if-changed={input}");
    let source = fs::read_to_string(input).unwrap().replace("\r\n", "\n");
    let marker = "/// One record past the PID range";
    assert_eq!(source.matches(marker).count(), 1);
    let mut source = source.split_once(marker).unwrap().0.to_owned();
    // Only imports, initialization and documentation change. All production
    // atomic operations, orderings and state transitions stay verbatim.
    replace_once(
        &mut source,
        "use core::sync::atomic::",
        "use loom::sync::atomic::",
    );
    replace_once(
        &mut source,
        "impl WakeHintRing {\n    const fn new()",
        "impl WakeHintRing {\n    fn new()",
    );
    replace_once(&mut source, "    const fn new()", "    fn new()");
    replace_once(&mut source, "    pub const fn new()", "    pub fn new()");
    replace_exact(
        &mut source,
        "[const { Line(AtomicU64::new(0)) }; CPUS]",
        "core::array::from_fn(|_| Line(AtomicU64::new(0)))",
        6,
    );
    replace_exact(
        &mut source,
        "[const { Line(WakeHintRing::new()) }; CPUS]",
        "core::array::from_fn(|_| Line(WakeHintRing::new()))",
        2,
    );
    replace_exact(
        &mut source,
        "[const { Line(AtomicUsize::new(0)) }; CPUS]",
        "core::array::from_fn(|_| Line(AtomicUsize::new(0)))",
        2,
    );
    for (from, to) in [
        (
            "[const { AtomicUsize::new(0) }; WAKE_HINT_SLOTS]",
            "core::array::from_fn(|_| AtomicUsize::new(0))",
        ),
        (
            "[const { AtomicU8::new(NO_QUEUE) }; PIDS]",
            "core::array::from_fn(|_| AtomicU8::new(NO_QUEUE))",
        ),
        (
            "[const { Line(AtomicBool::new(false)) }; CPUS]",
            "core::array::from_fn(|_| Line(AtomicBool::new(false)))",
        ),
        (
            "[const { [const { AtomicU64::new(0) }; CPUS] }; CPUS]",
            "core::array::from_fn(|_| core::array::from_fn(|_| AtomicU64::new(0)))",
        ),
        (
            "[const { AtomicBool::new(false) }; CPUS]",
            "core::array::from_fn(|_| AtomicBool::new(false))",
        ),
        (
            "[const { AtomicU64::new(0) }; CPUS]",
            "core::array::from_fn(|_| AtomicU64::new(0))",
        ),
        (
            "[const { Line(ScanCounters::new()) }; CPUS]",
            "core::array::from_fn(|_| Line(ScanCounters::new()))",
        ),
    ] {
        replace_once(&mut source, from, to);
    }
    let source = source.replace("//!", "//");
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("steal_hint.rs"),
        source,
    )
    .unwrap();
}
