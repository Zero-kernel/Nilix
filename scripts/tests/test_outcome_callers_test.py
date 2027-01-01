#!/usr/bin/env python3
"""Exercise shell outcome propagation with mocked VM and storage dependencies.

The stress tests execute the production profile functions and final aggregate.
They establish status handling, not guest workload or filesystem correctness.
Performance and final-status tests run their complete shell entrypoints using
the existing fake-QEMU fixture. No guest or host filesystem tool is launched.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts.tests import gate_log_test as gate_fixture
from scripts.tests.kernel_trace_policy_test import SERIAL as STRICT_SERIAL
from scripts.gates.stress import stress_protocol


BASH = shutil.which("bash")
ROOT = Path(__file__).resolve().parents[2]


def shell_path(path: Path) -> str:
    if os.name == "nt":
        converter = Path(BASH).with_name("cygpath.exe")
        return subprocess.check_output([str(converter), "-u", str(path)], text=True).strip()
    return str(path)


STRESS_DEPENDENCIES = r"""
set -uo pipefail
TEST_PASS=0
TEST_FAIL=1
TEST_QUALIFIED=3
STRESS_BOOT_TIMEOUT=0
STRESS_DURATION=0
STRESS_SHUTDOWN_GRACE=0
STRESS_MIN_HEARTBEATS=1
STRESS_BLOCK_CRASH_ATTEMPTS=1
STRESS_BLOCK_ACTIVE_WAIT_MS=0
STRESS_BLOCK_ACTIVE_POLL_US=0
STRESS_MEM=256M
BLOCK_KILL_OFFSETS=(0)
MONITOR_STATUS=0
QMP_BEFORE=before
QMP_AFTER=after
PYTHON=true
PROTOCOL=mocked
read -r -a SELECTED_PROFILES <<< "$OUTCOME_PROFILES"
profile_vcpus() { echo 2; }
profile_workers() { echo 2; }
profile_memory() { echo 256M; }
prepare_profile_disk() {
    mkdir -p "$2"
    printf 'review-run\n' > "$2/run-id"
    printf 'review-digest\n' > "$2/config-sha256"
    printf 'fixed-disk\n' > "$2/disk.img"
}
start_vm() { return 0; }
wait_marker() { return "$OUTCOME_READINESS_STATUS"; }
capture_qmp() { return 0; }
wait_soak_window() { return 0; }
stop_vm() { MONITOR_STATUS=0; }
record_run_end() { :; }
show_failure_logs() { :; }
validate_current_log() {
    case "$2" in
        normal) return "$OUTCOME_NORMAL_STATUS" ;;
        writer) return "$OUTCOME_WRITER_STATUS" ;;
        recovery) return "$OUTCOME_RECOVERY_STATUS" ;;
        *) return 1 ;;
    esac
}
"""


@unittest.skipUnless(BASH, "bash is required for shell outcome tests")
class StressOutcomeTests(unittest.TestCase):
    def test_profile_and_aggregate_statuses(self):
        source = (ROOT / "scripts" / "gates" / "stress" / "stress_test.sh").read_text(encoding="utf-8")
        # Keep the real branch logic and aggregate; only setup/VM operations are
        # replaced. A missing entrypoint is a test failure, not a skipped test.
        body = source[source.index("run_normal_profile() {"):]
        self.assertIn("run_block_profile() {", body)
        self.assertIn('for profile in "${SELECTED_PROFILES[@]}"', body)
        scenarios = (
            ("normal_pass", "cpu", {}, 0),
            ("normal_qualified", "cpu", {"NORMAL": 3}, 3),
            ("normal_failure_wins", "cpu", {"NORMAL": 3, "READINESS": 1}, 1),
            ("writer_qualified", "block", {"WRITER": 3}, 3),
            ("recovery_qualified", "block", {"RECOVERY": 3}, 3),
            ("recovery_failure_wins", "block", {"WRITER": 3, "RECOVERY": 1}, 1),
            ("mixed_qualified", "cpu block", {"NORMAL": 3}, 3),
            ("mixed_failure_wins", "cpu block", {"NORMAL": 3, "RECOVERY": 1}, 1),
        )
        with tempfile.TemporaryDirectory(prefix="outcome-stress-") as directory:
            work = Path(directory)
            runner = work / "caller.sh"
            runner.write_text(STRESS_DEPENDENCIES + body, encoding="utf-8", newline="\n")
            for name, profiles, statuses, expected in scenarios:
                with self.subTest(scenario=name):
                    scenario = work / name
                    scenario.mkdir()
                    environment = os.environ.copy()
                    environment.update({
                        "SUITE_TMP": shell_path(scenario),
                        "OUTCOME_PROFILES": profiles,
                        **{f"OUTCOME_{kind}_STATUS": str(statuses.get(kind, 0))
                           for kind in ("NORMAL", "WRITER", "RECOVERY", "READINESS")},
                    })
                    result = subprocess.run(
                        [BASH, "--noprofile", "--norc", shell_path(runner)],
                        env=environment, capture_output=True, text=True,
                        encoding="utf-8", timeout=10,
                    )
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    if expected:
                        self.assertNotIn("STRESS-TEST STABLE:", result.stdout)
                    if expected == 3:
                        self.assertIn("STRESS-TEST QUALIFIED:", result.stdout)


class StressSocketPathTests(unittest.TestCase):
    def test_qmp_socket_is_isolated_from_long_artifact_paths(self):
        source = (ROOT / "scripts" / "gates" / "stress" / "stress_test.sh").read_text(encoding="utf-8")
        self.assertIn('QMP_TMP_BASE="${STRESS_QMP_TMPDIR:-/tmp}"', source)
        self.assertIn('QMP_SOCKET="$QMP_TMP/qmp.sock"', source)
        self.assertNotIn('QMP_SOCKET="$workdir/qmp.sock"', source)
        self.assertIn('QMP_SOCKET_BYTES', source)
        self.assertIn('at most 103', source)

        # Execute the real initialization block with a deliberately long TMPDIR.
        start = source.index('TMP_BASE="${TMPDIR:-/tmp}"')
        end = source.index("\nIFS=',' read -r -a REQUESTED_PROFILES", start)
        setup = source[start:end]
        with tempfile.TemporaryDirectory(prefix="long-stress-artifacts-") as directory:
            long_tmp = Path(directory) / ("nested/" * 20)
            long_tmp.mkdir(parents=True)
            # Use the platform's short public temp root. This proves that the
            # production default keeps the socket short even when TMPDIR is long.
            script = (
                "set -euo pipefail\n"
                "blocked() { echo \"STRESS-TEST BLOCKED: $*\" >&2; exit 2; }\n"
                f"TMPDIR={shlex.quote(shell_path(long_tmp))}\n"
                "unset STRESS_QMP_TMPDIR\n"
                + setup
                + '\nprintf \"%s\\n\" \"$QMP_SOCKET\"\n'
            )
            result = subprocess.run([BASH, "--noprofile", "--norc", "-c", script],
                                    capture_output=True, text=True, encoding="utf-8", timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            socket = Path(result.stdout.strip())
            self.assertTrue(socket.parent.name.startswith("nilix-qmp-v2."))
            self.assertEqual(socket.parent.parent, Path("/tmp").resolve())
            self.assertLessEqual(len(os.fsencode(socket)), 103)
            self.assertGreater(len(os.fsencode(long_tmp / "combined/run/qmp.sock")), 103)
            shutil.rmtree(socket.parent)


class StressEvidenceTests(unittest.TestCase):
    def test_empty_runtime_suite_cannot_complete_a_stress_gate(self):
        with tempfile.TemporaryDirectory(prefix="outcome-empty-") as directory:
            serial = Path(directory) / "serial.log"
            serial.write_text("=== Test Summary: 0 passed, 0 deferred, 0 failed ===\n")
            with mock.patch.dict(os.environ, {"ZERO_OS_STRICT_TESTS": "0"}):
                with self.assertRaises(stress_protocol.StressProtocolError):
                    stress_protocol.validate_runtime_evidence(serial)


@unittest.skipUnless(BASH, "bash is required for shell outcome tests")
class OtherCallerOutcomeTests(unittest.TestCase):
    DISK_PROBES = (
        "R180-6 production JBD2 write path passed\n"
        "EXT2-MUT production truncate path passed\n"
        "EXT2-MUT production indirect path passed\n"
        "EXT2-MUT production namespace path passed\n"
        "KSA-019-BLOCK PASS sector_bytes=512 sector=126 capacity_sectors=128 restored=exact\n"
    )

    def setUp(self):
        # Composition avoids rerunning inherited gate fixture test methods.
        self.fixture = gate_fixture.ShellTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        shutil.copyfile(
            ROOT / "scripts" / "gates" / "performance" / "perf_regression_test.sh",
            self.fixture.work / "scripts" / "gates" / "performance" / "perf_regression_test.sh",
        )

    def test_performance_wrapper_delegates_and_preserves_status(self):
        # The compatibility entrypoint must invoke the dedicated benchmark,
        # including its fail-closed status, rather than parse boot-only logs.
        for status in (0, 1, 2):
            with self.subTest(status=status):
                self.fixture.write_tool("make", (
                    '#!/bin/bash\n'
                    'test "$#" -eq 1 && test "$1" = test-perf || exit 99\n'
                    f'exit {status}\n'
                ))
                result = self.fixture.run_gate("perf_regression_test.sh", "")
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)

    def test_strict_disk_gate_requires_iommu_and_journal_evidence(self):
        shutil.copyfile(
            ROOT / "scripts" / "ci" / "strict_scope.txt",
            self.fixture.work / "scripts" / "ci" / "strict_scope.txt",
        )
        disk = self.fixture.work / "attached disk.img"
        disk.write_bytes(b"synthetic disk fixture")
        base_env = {"ZERO_OS_STRICT_TESTS": "1", "KERNEL_TEST_DISK": self.fixture.shell_path(disk)}
        probe_lines = self.DISK_PROBES.splitlines(keepends=True)
        cases = [
            ("complete_valid", True, self.DISK_PROBES, {}, 0),
            ("missing_iommu", False, self.DISK_PROBES, {}, 1),
            ("missing_all_probes", True, "", {}, 1),
            (
                "malformed_jbd2_suffix",
                True,
                self.DISK_PROBES.replace("write path passed", "write path passed=false"),
                {},
                1,
            ),
            (
                "sector_out_of_bounds",
                True,
                self.DISK_PROBES.replace("sector=126", "sector=128"),
                {},
                1,
            ),
            (
                "indented_klog_probes",
                True,
                self.DISK_PROBES.replace("R180-6", "    R180-6").replace("EXT2-MUT", "    EXT2-MUT"),
                {},
                0,
            ),
            (
                "malformed_prefix_rejected",
                True,
                self.DISK_PROBES.replace("R180-6", "previous message] R180-6"),
                {},
                1,
            ),
            (
                "embedded_cr_rejected",
                True,
                self.DISK_PROBES.replace("JBD2", "JB\rD2"),
                {},
                1,
            ),
            (
                "crlf_sector_evidence",
                True,
                self.DISK_PROBES.replace("\n", "\r\n"),
                {},
                0,
            ),
            (
                "logical_4096_sector",
                True,
                self.DISK_PROBES.replace("sector_bytes=512", "sector_bytes=4096"),
                {"KERNEL_TEST_BLOCK_SIZE": "4096"},
                0,
            ),
        ]
        for idx in range(len(probe_lines)):
            omitted = "".join(line for j, line in enumerate(probe_lines) if j != idx)
            cases.append((f"missing_probe_{idx}", True, omitted, {}, 1))
        for name, iommu, probes, extra_env, expected in cases:
            with self.subTest(case=name), mock.patch.dict(os.environ, {**base_env, **extra_env}):
                serial = (gate_fixture.IOMMU if iommu else "") + STRICT_SERIAL + probes
                result = self.fixture.run_gate("kernel_test.sh", serial)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                args = (self.fixture.work / "qemu.arguments").read_text().splitlines()
                self.assertIn("q35", args)
                self.assertIn("intel-iommu,intremap=on", args)
        for name, extra_env in (
            ("incomplete_boot_preserves_rc_2", {}),
            (
                "incomplete_boot_preserves_rc_2_with_v3_and_cpu_id",
                {"KERNEL_TEST_CPU_MODEL": "x86-64-v3", "KERNEL_TEST_REQUIRE_CPU_ID": "gsbase"},
            ),
        ):
            with self.subTest(case=name), mock.patch.dict(os.environ, {**base_env, **extra_env}):
                incomplete_serial = gate_fixture.IOMMU + STRICT_SERIAL.split("Process 1", 1)[0]
                result = self.fixture.run_gate("kernel_test.sh", incomplete_serial)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_final_caller_status_disambiguates_parser_json(self):
        disk = self.fixture.work / "attached disk.img"
        disk.write_bytes(b"synthetic disk fixture; no real disk is used")
        environment = {
            "ZERO_OS_STRICT_TESTS": "0",
            "KERNEL_TEST_DISK": self.fixture.shell_path(disk),
            "KERNEL_TEST_KEEP_LOGS": "1",
        }
        for has_probe, expected in ((False, 1), (True, 0)):
            with self.subTest(has_probe=has_probe), mock.patch.dict(os.environ, environment):
                before = set((self.fixture.work / "tmp").glob("nilix-kernel-test.*/serial.log.counts.json"))
                serial = gate_fixture.CLEAN + (self.DISK_PROBES if has_probe else "")
                result = self.fixture.run_gate("kernel_test.sh", serial)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                produced = set((self.fixture.work / "tmp").glob("nilix-kernel-test.*/serial.log.counts.json")) - before
                self.assertEqual(len(produced), 1, result.stdout + result.stderr)
                counts_path = produced.pop()
                evidence = json.loads(counts_path.read_text(encoding="utf-8"))
                self.assertEqual(evidence["status"], 0)
                self.assertIn("serial-and-process-policy", evidence["scope"])
                final_path = counts_path.with_name(
                    counts_path.name.removesuffix(".counts.json") + ".gate.status"
                )
                self.assertEqual(int(final_path.read_text().strip()), expected)
                if expected:
                    self.assertNotIn("KERNEL-TEST OK:", result.stdout)

    def test_musl_requires_complete_guest_and_bounded_process_evidence(self):
        tls_cases = [
            f"MUSL-TLS-IRQ-CASE-PASS phase={phase} cpu={cpu} "
            "fs_cookie=4653544c53000001 gs_cookie=4753544c53000001 checks=100"
            for phase, cpu in ((2, 2), (3, 1), (4, 2), (5, 1))
        ]
        tls_done = "MUSL-TLS-IRQ-OK migrations=4"
        tid_clear = "MUSL-TID-CLEAR-OK exits=200 concurrent=200 reader_cpu=0 child_cpu=1"
        tid_clear_skip = "MUSL-TID-CLEAR-SKIP reason=requires-multiple-cpus"
        baseline = "MUSL-CPU baseline"
        v3 = "MUSL-CPU x86-64-v3 ymm-syscall=ok"
        markers = [
            baseline,
            "42 * 2 = 84", "MUSL-POLL-OK", "MUSL-SOCKET-ZERO-OK", "MUSL-STAT-OK",
            "MUSL-UNAME-OK", "MUSL-SHARED-MMAP-OK", "MUSL-STANDARD-FD-OK", "MUSL-OPEN-TRUNC-OK",
            "MUSL-ROBUST-USERCOPY-OK", "MUSL-WAIT-NAMESPACE-OK",
            "MUSL-BLOCKED-SIGNAL-OK", "MUSL-FCNTL-LIMIT-OK",
            *tls_cases, tls_done,
            "MUSL-PTHREAD-OK", "MUSL-PTHREAD-SIGNAL-OK",
            "MUSL-IPC-LIFETIME-OK pipes=64 futex=32 faults=128 blocked=24",
            "MUSL-SIGNAL-FRAME-OK rounds=16 forged=8",
            "MUSL-VFS-PIVOT-OK scope=transaction-fork-namespaces-descriptors-repeat",
            "MUSL-VFS-CONTEXT-OK scope=cwd-components-dac-ids-chroot",
            "musl libc test passed!",
            "MUSL-EXIT-IDLE-OK cases=6",
            tid_clear,
            *[f"KSA-013-CASE PASS case={case}" for case in ("regular", "pipe", "socket", "nofile")],
        ]
        serial = "\n".join(markers + ["Process 1 terminated with exit code 0"]) + "\n"
        scenarios = [(serial, {}, 0), (serial, {"qemu_status": 0}, 1),
                     (serial, {"timeout_stderr": gate_fixture.TERM + "timeout: sending signal KILL to command\n"}, 1),
                     (serial + "MUSL-FCNTL-LIMIT-FAIL\n", {}, 1)]
        scenarios.extend((serial.replace(marker + "\n", ""), {}, 1) for marker in markers)
        for marker in ("MUSL-IPC-LIFETIME-OK pipes=64 futex=32 faults=128 blocked=24", "MUSL-SIGNAL-FRAME-OK rounds=16 forged=8"):
            scenarios.extend((content, {}, 1) for content in (
                serial + marker + "\n",
                serial.replace(marker, marker + " malformed"),
                serial.replace(marker + "\n", "") + marker + "\n",
                serial + "MUSL-IPC-LIFETIME-FAIL stage=injected\n",
            ))
        pivot = "MUSL-VFS-PIVOT-OK scope=transaction-fork-namespaces-descriptors-repeat"
        context = "MUSL-VFS-CONTEXT-OK scope=cwd-components-dac-ids-chroot"
        for marker in (pivot, context):
            scenarios.extend((content, {}, 1) for content in (
                serial + marker + "\n",
                serial.replace(marker, marker + " malformed"),
                marker + "\n" + serial.replace(marker + "\n", ""),
                serial.replace(marker + "\n", "") + marker + "\n",
            ))
        scenarios.extend((content, {}, 1) for content in (
            serial.replace(pivot + "\n" + context, context + "\n" + pivot),
            serial.replace(pivot, "MUSL-VFS-PIVOT-DEFERRED reason=pending"),
            serial + "MUSL-VFS-PIVOT-DEFERRED reason=pending\n",
            serial + tls_cases[0] + "\n",
            serial + tls_done + "\n",
            serial.replace("cpu=2", "cpu=1"),
            serial.replace("cpu=2", "cpu=4"),
            serial.replace("fs_cookie=4653544c53000001", "fs_cookie=4653544c53000002"),
            serial.replace("gs_cookie=4753544c53000001", "gs_cookie=0"),
            serial.replace("checks=100", "checks=0"),
            serial.replace(tls_cases[0] + "\n" + tls_cases[1], tls_cases[1] + "\n" + tls_cases[0]),
            tls_done + "\n" + serial.replace(tls_done + "\n", ""),
            serial.replace(tls_done, "MUSL-TLS-IRQ-SKIP reason=requires-three-cpus"),
            serial.replace(tid_clear, tid_clear.replace("concurrent=200", "concurrent=0")),
            serial.replace(tid_clear, tid_clear.replace("concurrent=200", "concurrent=199")),
            serial.replace(tid_clear, tid_clear.replace("concurrent=200", "concurrent=201")),
            serial.replace(tid_clear, tid_clear.replace("exits=200", "exits=100")),
            serial.replace(tid_clear, tid_clear.replace(" child_cpu=1", "")),
            serial.replace(tid_clear, tid_clear.replace("child_cpu=1", "child_cpu=0")),
            serial.replace(tid_clear, tid_clear.replace("child_cpu=1", "child_cpu=4")),
            serial + tid_clear + "\n",
            serial + tid_clear.replace("concurrent=200", "concurrent=15") + "\n",
            serial.replace(tid_clear, tid_clear_skip),
            serial + tid_clear_skip + "\n",
            serial + "MUSL-TID-CLEAR-FAIL stage=torn exit=3 value=01010100\n",
        ))
        with mock.patch.dict(os.environ, {"MUSL_CHECK_CPUS": "4", "MUSL_CHECK_TIMEOUT": "1",
                                         "MUSL_CHECK_CPU_PROFILE": "x86-64-v3"}):
            v3_serial = serial.replace(baseline, v3)
            for content, expected in ((v3_serial, 0), (serial, 1), (v3_serial + v3 + "\n", 1),
                                      (v3_serial.replace(v3, "MUSL-CPU incomplete"), 1)):
                result = self.fixture.run_gate("musl_check.sh", content)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            args = (self.fixture.work / "qemu.arguments").read_text().splitlines()
            model = (ROOT / "scripts/ci/qemu-x86-64-v3.cpu").read_text().strip()
            self.assertEqual(args[args.index("-cpu") + 1], model)
        with mock.patch.dict(os.environ, {"MUSL_CHECK_CPU_PROFILE": "unknown"}):
            self.assertEqual(self.fixture.run_gate("musl_check.sh", serial).returncode, 2)
        scenarios.append((serial.replace(baseline, v3), {}, 1))
        with mock.patch.dict(os.environ, {"MUSL_CHECK_CPUS": "4", "MUSL_CHECK_TIMEOUT": "1",
                                         "MUSL_CHECK_CPU_PROFILE": "baseline"}):
            for content, parameters, expected in scenarios:
                with self.subTest(content=content, parameters=parameters):
                    result = self.fixture.run_gate("musl_check.sh", content, **parameters)
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    if expected:
                        self.assertNotIn("MUSL-CHECK OK:", result.stdout)

        up_serial = serial.replace(tls_done, "MUSL-TLS-IRQ-SKIP reason=requires-three-cpus")
        up_serial = up_serial.replace(tid_clear, tid_clear_skip)
        for case in tls_cases:
            up_serial = up_serial.replace(case + "\n", "")
        with mock.patch.dict(os.environ, {"MUSL_CHECK_CPUS": "1", "MUSL_CHECK_TIMEOUT": "1",
                                         "MUSL_CHECK_CPU_PROFILE": "baseline"}):
            for content, expected in ((up_serial, 0), (up_serial + tls_cases[0] + "\n", 1),
                                      (up_serial.replace("requires-three-cpus", "unavailable"), 1),
                                      (up_serial + "MUSL-TLS-IRQ-SKIP reason=unavailable\n", 1),
                                      (up_serial + "MUSL-TLS-IRQ-SKIP reason=requires-three-cpus\n", 1),
                                      (up_serial.replace(tid_clear_skip, tid_clear), 1),
                                      (up_serial.replace(tid_clear_skip + "\n", ""), 1),
                                      (up_serial.replace("requires-multiple-cpus", "unavailable"), 1),
                                      (up_serial + tid_clear_skip + "\n", 1),
                                      (up_serial + tid_clear + "\n", 1)):
                result = self.fixture.run_gate("musl_check.sh", content)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)


class RecordedGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="outcome-recorder-")
        self.addCleanup(self.directory.cleanup)
        self.work = Path(self.directory.name)
        (self.work / "scripts" / "ci").mkdir(parents=True)
        (self.work / "scripts" / "gates" / "qemu").mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts" / "ci" / "record_gate.py", self.work / "scripts" / "ci" / "record_gate.py")
        shutil.copyfile(ROOT / "scripts" / "gates" / "qemu" / "qemu_fuzz_smoke.py", self.work / "scripts" / "gates" / "qemu" / "qemu_fuzz_smoke.py")
        self.source = self.work / "source.txt"
        self.source.write_bytes(b"synthetic input revision\n")
        self.manifest = self.work / "inputs.sha256"
        self.manifest.write_text(
            hashlib.sha256(self.source.read_bytes()).hexdigest() + "  source.txt\n",
            encoding="utf-8",
        )
        self.kernel = self.work / "esp" / "kernel.elf"
        self.kernel.parent.mkdir()
        self.kernel.write_bytes(b"synthetic kernel image\n")
        self.artifacts = self.work / "artifacts"

    def run_recorder(self, command, *, allow_qualified=False, strict=False):
        before = set(self.artifacts.glob("run-*"))
        environment = os.environ.copy()
        # The recorder probes tool versions; make unavailable tools deterministic
        # without launching QEMU/rustup or depending on the host toolchain.
        environment["PATH"] = str(self.work / "unavailable-tools")
        environment["ZERO_OS_STRICT_TESTS"] = "1" if strict else "0"
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8",
             str(self.work / "scripts" / "ci" / "record_gate.py"),
             "--artifacts", str(self.artifacts),
             "--input-manifest", str(self.manifest),
             "--revision", "synthetic-review-revision",
             *(["--allow-qualified"] if allow_qualified else []), "--", *command],
            env=environment, capture_output=True, text=True, encoding="utf-8", timeout=10,
        )
        produced = set(self.artifacts.glob("run-*")) - before
        self.assertEqual(len(produced), 1, result.stdout + result.stderr)
        output = produced.pop()
        summary = json.loads((output / "result.json").read_text(encoding="utf-8"))
        return result, output, summary

    def test_diagnostic_ci_accepts_only_qualified_and_preserves_gate_status(self):
        for strict in (False, True):
            for status in (0, 1, 2, 3, 7):
                with self.subTest(strict=strict, status=status):
                    command = [sys.executable, "-c", f"raise SystemExit({status})"]
                    result, output, summary = self.run_recorder(
                        command, allow_qualified=True, strict=strict)
                    accepted = status == 3 and not strict
                    self.assertEqual(result.returncode, 0 if accepted else status)
                    self.assertEqual(summary["status"], status)
                    self.assertEqual(summary["command_status"], status)
                    self.assertEqual(summary["qualified_accepted"], accepted)
                    self.assertEqual((output / "gate.status").read_text().strip(), str(status))
                    if accepted:
                        self.assertIn("strict qualification remains open", result.stdout)
                    self.assert_archive(output)

    def assert_archive(self, output):
        index = json.loads((output / "artifacts.sha256.json").read_text(encoding="utf-8"))
        for name in ("command.json", "gate.status", "result.json"):
            self.assertIn(name, index)
        for name, digest in index.items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest, name)

    def test_exit_statuses_logs_inputs_and_hashes_are_retained(self):
        child = (
            "import os,sys; from pathlib import Path; "
            "Path(os.environ['TMPDIR']).joinpath('caller.gate.status').write_text(sys.argv[1]); "
            "print('synthetic stdout'); print('synthetic stderr',file=sys.stderr); "
            "sys.exit(int(sys.argv[1]))"
        )
        for status in (0, 1, 2, 3):
            with self.subTest(status=status):
                command = [sys.executable, "-B", "-c", child, str(status)]
                result, output, summary = self.run_recorder(command)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertEqual(summary["status"], status)
                self.assertIsNone(summary["error"])
                self.assertEqual((output / "gate.status").read_text().strip(), str(status))
                self.assertEqual(json.loads((output / "command.json").read_text()), command)
                log = (output / "gate.log").read_text()
                self.assertIn("synthetic stdout", log)
                self.assertIn("synthetic stderr", log)
                identity = json.loads((output / "inputs.json").read_text())
                self.assertEqual(identity["revision"], "synthetic-review-revision")
                self.assertEqual(identity["input_manifest_sha256"], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
                self.assertEqual(identity["profile_environment"]["KERNEL_TEST_KEEP_LOGS"], "1")
                after = json.loads((output / "binaries-after.json").read_text())
                self.assertEqual(after["esp/kernel.elf"], hashlib.sha256(self.kernel.read_bytes()).hexdigest())
                self.assertEqual(after, identity["binaries_before"])
                self.assertEqual((output / "logs" / "caller.gate.status").read_text(), str(status))
                self.assert_archive(output)

    def test_command_failure_output_is_retained(self):
        command = [sys.executable, "-B", "-c", "import sys; print('deliberate failure'); sys.exit(17)"]
        result, output, summary = self.run_recorder(command)
        self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
        self.assertEqual(summary["status"], 17)
        self.assertIn("deliberate failure", (output / "gate.log").read_text())
        self.assert_archive(output)

    def test_missing_command_is_incomplete_and_retained(self):
        result, output, summary = self.run_recorder([str(self.work / "absent-command")])
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(summary["status"], 2)
        self.assertTrue(summary["error"])
        self.assert_archive(output)

    def test_manifest_mismatch_prevents_command_execution(self):
        self.source.write_bytes(b"changed after the input manifest\n")
        marker = self.work / "must-not-exist"
        command = [sys.executable, "-B", "-c",
                   "import sys; from pathlib import Path; Path(sys.argv[1]).write_text('ran')",
                   str(marker)]
        result, output, summary = self.run_recorder(command)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse(marker.exists())
        self.assertIn("source manifest mismatch", summary["error"])
        self.assert_archive(output)

    def test_capture_failure_cannot_report_a_complete_gate(self):
        child = (
            "import os; from pathlib import Path; "
            "Path(os.environ['TMPDIR']).parent.joinpath('binaries-after.json').mkdir()"
        )
        result, output, summary = self.run_recorder([sys.executable, "-B", "-c", child])
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotEqual(summary["status"], 0)
        self.assertTrue(summary["error"])
        self.assert_archive(output)


if __name__ == "__main__":
    unittest.main()
