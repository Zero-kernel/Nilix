//! The real syz executor and the byte decoder shared by cargo-fuzz and its gate.
//!
//! Enabling `qemu-executor` uses the authenticated guest protocol. There is no
//! success-producing fallback when QEMU or its guest image is unavailable.

use anyhow::{ensure, Context, Result};
pub use nilix_syz_fuzzer::disk::Ext3Tools;
pub use nilix_syz_fuzzer::executor::{
    CrashInfo, ExecutionResult, QemuExecutor, BASELINE_QEMU_CPU, X86_64_V3_QEMU_CPU,
};
pub use nilix_syz_fuzzer::program::{Argument, Syscall, SyscallProgram};
use std::path::PathBuf;

pub const GUEST_TIMEOUT_SECS: u64 = 900;
const SHARED_X86_64_V3_CPU: &str = include_str!("../../scripts/ci/qemu-x86-64-v3.cpu");

// Same non-destructive contract validated by the shared program/guest protocol.
const SYSCALLS: &[u32] = &[
    24, 39, 102, 104, 107, 108, 110, 186, 12, 21, 4, 6, 63, 96, 97, 79, 89, 204, 228, 318,
];

pub const SMOKE_INPUTS: &[(&str, &[u8])] = &[
    ("getpid", &[2, 1, 0, 1, 0]),
    ("uname", &[1, 12, 1, 3, 0x86, 0x01]),
    // Same byte decoder as libFuzzer: ERANGE -> success -> ERANGE -> success.
    (
        "getcwd_recovery",
        &[
            4, 15, 2, 3, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 15, 2, 3, 0, 16, 0, 0, 16, 0, 0, 0, 0, 0,
            0, 15, 2, 3, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 15, 2, 3, 0, 16, 0, 0, 16, 0, 0, 0, 0, 0,
            0,
        ],
    ),
];

/// One allowlisted syscall that has no manual KCOV probe. This is the exact
/// three-byte class found by the bounded campaign at revision `0788e60`;
/// the header byte 120 maps to `sched_yield` via the target allowlist.
pub const ZERO_COVERAGE_INPUT: (&str, &[u8]) = ("sched_yield", &[1, 120, 0]);

pub fn configured_executor() -> Result<QemuExecutor> {
    let kernel = std::env::var_os("NILIX_FUZZ_KERNEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../esp-syz/kernel.elf"));
    let qemu = std::env::var_os("NILIX_FUZZ_QEMU")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("qemu-system-x86_64"));
    let ovmf = std::env::var_os("OVMF_PATH").map(PathBuf::from);
    let executor = QemuExecutor::new(
        &qemu,
        &kernel,
        ovmf.as_deref(),
        GUEST_TIMEOUT_SECS,
        128,
        Ext3Tools::default(),
    )
    .context("QEMU executor setup failed; build the guest with make build-syz-kcov")?;
    let executor = apply_cpu_profile_env(executor)?;
    Ok(
        match (
            std::env::var_os("NILIX_FUZZ_ARTIFACTS"),
            std::env::var_os("NILIX_FUZZ_FAILURE_ARTIFACTS"),
        ) {
            (Some(root), None) => executor.with_artifact_dir(PathBuf::from(root)),
            (None, Some(root)) => executor.with_failure_artifact_dir(PathBuf::from(root)),
            (None, None) => executor,
            (Some(_), Some(_)) => anyhow::bail!("choose one artifact retention mode"),
        },
    )
}

fn apply_cpu_profile_env(executor: QemuExecutor) -> Result<QemuExecutor> {
    match std::env::var("QEMU_CPU_PROFILE") {
        Ok(profile) => apply_cpu_profile(executor, Some(profile.as_str())),
        Err(std::env::VarError::NotPresent) => apply_cpu_profile(executor, None),
        Err(std::env::VarError::NotUnicode(_)) => {
            anyhow::bail!("QEMU_CPU_PROFILE must be valid UTF-8")
        }
    }
}

fn apply_cpu_profile(executor: QemuExecutor, profile: Option<&str>) -> Result<QemuExecutor> {
    match profile.unwrap_or("x86-64-v3") {
        "x86-64-v3" => executor.with_cpu_model(SHARED_X86_64_V3_CPU.trim()),
        "baseline" => executor.with_cpu_profile("baseline"),
        other => anyhow::bail!("QEMU_CPU_PROFILE must be baseline or x86-64-v3, got: {other}"),
    }
}

/// count:u8, then (syscall-index:u8, argc:u8, arguments...). Argument tags:
/// 0 = immediate:u64 LE; 1 = null; 2 = length:u8 + 1 bytes; 3 = capacity:u16 LE.
/// Reject incomplete programs before launching a guest, including partial tails.
pub fn parse_fuzzer_input(mut data: &[u8]) -> Result<SyscallProgram> {
    let count = take(&mut data, 1)?[0] as usize;
    ensure!((1..=10).contains(&count), "syscall count must be 1..=10");
    let mut program = SyscallProgram::new();
    for _ in 0..count {
        let header = take(&mut data, 2)?;
        let number = SYSCALLS[header[0] as usize % SYSCALLS.len()];
        let count = header[1] as usize;
        ensure!(count <= 6, "too many arguments");
        let mut args = Vec::with_capacity(count);
        for _ in 0..count {
            let tag = take(&mut data, 1)?[0];
            let arg = match tag {
                0 => Argument::Immediate(u64::from_le_bytes(take(&mut data, 8)?.try_into()?)),
                1 => Argument::Null,
                2 => {
                    let length = usize::from(take(&mut data, 1)?[0]) + 1;
                    Argument::Buffer(take(&mut data, length)?.to_vec())
                }
                3 => Argument::Output {
                    capacity: u32::from(u16::from_le_bytes(take(&mut data, 2)?.try_into()?)),
                },
                _ => anyhow::bail!("unknown argument tag"),
            };
            args.push(arg);
        }
        program.add_syscall(Syscall { number, args })?;
    }
    ensure!(data.is_empty(), "trailing incomplete program data");
    program.validate()?;
    Ok(program)
}

fn take<'a>(data: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    ensure!(data.len() >= count, "truncated program");
    let (head, tail) = data.split_at(count);
    *data = tail;
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_seeds_decode_to_real_guest_contracts() {
        let pid = parse_fuzzer_input(SMOKE_INPUTS[0].1).unwrap();
        assert_eq!(
            pid.syscalls[0],
            Syscall {
                number: 39,
                args: vec![]
            }
        );
        assert_eq!(pid.syscalls.len(), 2);
        assert_eq!(pid.syscalls[0], pid.syscalls[1]);
        let uname = parse_fuzzer_input(SMOKE_INPUTS[1].1).unwrap();
        assert_eq!(uname.syscalls[0].number, 63);
        assert_eq!(
            uname.syscalls[0].args,
            vec![Argument::Output { capacity: 390 }]
        );
    }

    #[test]
    fn recovery_seed_replays_bounded_output_failures() {
        let program = parse_fuzzer_input(SMOKE_INPUTS[2].1).unwrap();
        assert_eq!(program.syscalls.len(), 4);
        for (call, capacity) in program.syscalls.iter().zip([1, 4096, 1, 4096]) {
            assert_eq!(call.number, 79);
            assert_eq!(
                call.args,
                vec![
                    Argument::Output { capacity },
                    Argument::Immediate(capacity as u64)
                ]
            );
        }
    }

    #[test]
    fn zero_coverage_seed_maps_to_sched_yield() {
        let program = parse_fuzzer_input(ZERO_COVERAGE_INPUT.1).unwrap();
        assert_eq!(program.syscalls[0].number, 24);
        assert!(program.syscalls[0].args.is_empty());
        for length in 0..ZERO_COVERAGE_INPUT.1.len() {
            assert!(parse_fuzzer_input(&ZERO_COVERAGE_INPUT.1[..length]).is_err());
        }
    }

    #[test]
    fn truncation_and_invalid_output_are_rejected_before_execution() {
        for (_, seed) in SMOKE_INPUTS {
            for length in 0..seed.len() {
                assert!(parse_fuzzer_input(&seed[..length]).is_err());
            }
        }
        assert!(parse_fuzzer_input(&[1, 12, 1, 3, 1, 0]).is_err());
        assert!(parse_fuzzer_input(&[1, 1, 0, 0]).is_err());
        assert!(parse_fuzzer_input(&[2, 1, 0, 1]).is_err());
        assert!(parse_fuzzer_input(&[1, 1, 7]).is_err());
    }

    #[test]
    fn immediate_and_path_arguments_use_the_shared_validation() {
        let mut access = vec![1, 9, 2, 2, 1, b'/', 0, 0];
        access.extend_from_slice(&4u64.to_le_bytes());
        let program = parse_fuzzer_input(&access).unwrap();
        assert_eq!(program.syscalls[0].number, 21);
        access[8..].copy_from_slice(&8u64.to_le_bytes());
        assert!(parse_fuzzer_input(&access).is_err());
        for length in 0..access.len() {
            assert!(parse_fuzzer_input(&access[..length]).is_err());
        }
    }

    #[test]
    #[cfg(unix)]
    fn real_adapter_launches_configured_process_and_propagates_failure() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let source = root.join("source");
        std::fs::create_dir_all(source.join("EFI/BOOT")).unwrap();
        let kernel = source.join("kernel.elf");
        std::fs::write(&kernel, b"sentinel kernel").unwrap();
        std::fs::write(source.join("EFI/BOOT/BOOTX64.EFI"), b"sentinel bootloader").unwrap();
        std::fs::write(source.join("NvVars"), b"preserve source firmware state").unwrap();
        let firmware = root.join("OVMF.fd");
        std::fs::write(&firmware, b"sentinel firmware").unwrap();
        let sentinel = root.join("qemu-sentinel");
        std::fs::write(
            &sentinel,
            b"#!/bin/sh\nprintf 'launched\\n' > \"${0%/*}/started\"\nexit 7\n",
        )
        .unwrap();
        std::fs::set_permissions(&sentinel, std::fs::Permissions::from_mode(0o700)).unwrap();
        let executor = QemuExecutor::new(
            &sentinel,
            &kernel,
            Some(&firmware),
            1,
            16,
            Ext3Tools::default(),
        )
        .unwrap()
        .with_artifact_dir(root.join("artifacts"));
        let program = parse_fuzzer_input(SMOKE_INPUTS[0].1).unwrap();
        let result = executor.execute(&program).unwrap();
        assert_eq!(std::fs::read(root.join("started")).unwrap(), b"launched\n");
        assert!(
            matches!(result, ExecutionResult::BootFailure(info) if info.classification.contains("exit status: 7"))
        );
        let retained: Vec<_> = std::fs::read_dir(root.join("artifacts"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(retained.len(), 1);
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(retained[0].join("outcome.json")).unwrap())
                .unwrap();
        let command: Vec<String> =
            serde_json::from_slice(&std::fs::read(retained[0].join("qemu-command.json")).unwrap())
                .unwrap();
        assert!(command
            .windows(2)
            .any(|pair| pair == ["-cpu", SHARED_X86_64_V3_CPU.trim()]));
        assert_eq!(receipt["outcome"], "boot_failure");
        assert_eq!(receipt["guest_began"], false);
        assert!(receipt["classification"]
            .as_str()
            .unwrap()
            .contains("exit status: 7"));
        assert_eq!(
            std::fs::read(source.join("NvVars")).unwrap(),
            b"preserve source firmware state"
        );
        let missing = QemuExecutor::new(
            &root.join("missing-qemu"),
            &kernel,
            Some(&firmware),
            1,
            16,
            Ext3Tools::default(),
        )
        .unwrap()
        .with_failure_artifact_dir(root.join("failures"));
        assert!(missing
            .execute(&program)
            .unwrap_err()
            .to_string()
            .contains("failed to spawn"));
        let failures: Vec<_> = std::fs::read_dir(root.join("failures"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert_eq!(failures.len(), 1);
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(failures[0].join("outcome.json")).unwrap())
                .unwrap();
        assert_eq!(receipt["outcome"], "execution_error");
        assert_eq!(receipt["guest_began"], false);
        assert!(receipt["classification"]
            .as_str()
            .unwrap()
            .contains("failed to spawn"));
        assert!(failures[0].join("program.json").is_file());
        assert!(failures[0].join("syz-program.host.bin").is_file());
    }

    #[test]
    fn syz_executor_x86_64_v3_matches_shared_cpu_profile_file() {
        assert_eq!(X86_64_V3_QEMU_CPU, SHARED_X86_64_V3_CPU.trim());
        let directory = tempfile::tempdir().unwrap();
        let kernel = directory.path().join("kernel.elf");
        let firmware = directory.path().join("OVMF.fd");
        std::fs::write(&kernel, b"kernel").unwrap();
        std::fs::write(&firmware, b"ovmf").unwrap();
        let base = QemuExecutor::new(
            std::path::Path::new("qemu-system-x86_64"),
            &kernel,
            Some(&firmware),
            1,
            16,
            Ext3Tools::default(),
        )
        .unwrap();
        assert_eq!(
            apply_cpu_profile(base.clone(), None).unwrap().cpu_model(),
            SHARED_X86_64_V3_CPU.trim()
        );
        assert_eq!(
            apply_cpu_profile(base.clone(), Some("x86-64-v3"))
                .unwrap()
                .cpu_model(),
            SHARED_X86_64_V3_CPU.trim()
        );
        assert_eq!(
            apply_cpu_profile(base.clone(), Some("baseline"))
                .unwrap()
                .cpu_model(),
            BASELINE_QEMU_CPU
        );
        assert!(apply_cpu_profile(base, Some("invalid")).is_err());
    }
}
