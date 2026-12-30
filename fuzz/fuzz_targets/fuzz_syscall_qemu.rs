#![no_main]

//! cargo fuzz run fuzz_syscall_qemu --features qemu-executor -- -timeout=1200
//! Requires `make build-syz-kcov`, QEMU, OVMF, and e2fsprogs.

use libfuzzer_sys::fuzz_target;
use nilix_fuzz::qemu_executor::{
    configured_executor, parse_fuzzer_input, ExecutionResult, QemuExecutor,
};
use std::sync::OnceLock;

static EXECUTOR: OnceLock<QemuExecutor> = OnceLock::new();

fuzz_target!(|data: &[u8]| {
    let executor = EXECUTOR.get_or_init(|| {
        configured_executor().unwrap_or_else(|error| {
            fail_boot(&format!("executor setup failed: {error:#}"));
        })
    });
    let Ok(program) = parse_fuzzer_input(data) else {
        return;
    };
    match executor.execute(&program) {
        Ok(ExecutionResult::Success(_coverage)) => {
            // Guest coverage is authenticated, but libFuzzer currently guides
            // mutations using host instrumentation, not this guest bitmap.
            // Zero coverage is valid for allowlisted syscalls that do not reach
            // a manually instrumented path; qemu_smoke still enforces nonzero
            // coverage for the seeds that prove the KCOV data path.
        }
        Ok(ExecutionResult::Crash(info)) => {
            eprintln!("{}\n{}", info.serial_log, info.qemu_stderr);
            panic!("kernel/QEMU crash: {}", info.classification);
        }
        Ok(ExecutionResult::BootFailure(info)) => {
            eprintln!("{}\n{}", info.serial_log, info.qemu_stderr);
            fail_boot(&info.classification);
        }
        Ok(ExecutionResult::Timeout) => fail_boot("timeout before guest BEGIN"),
        Ok(ExecutionResult::Hang) => panic!("guest hung after BEGIN"),
        Err(error) => panic!("QEMU execution failed: {error:#}"),
    }
});

fn fail_boot(reason: &str) -> ! {
    eprintln!("QEMU boot failure; campaign incomplete: {reason}");
    // execute() already reaped QEMU and retained its private receipt/logs.
    // libFuzzer's atexit hook turns even process::exit() into a crash artifact.
    // Bypass that hook so CI sees a nonzero exit WITHOUT a syscall candidate.
    // Do not return success: the submitted program has never executed.
    unsafe { nix::libc::_exit(2) }
}
