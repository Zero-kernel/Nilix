#!/usr/bin/env python3
"""Unit tests for megatest_gate.py panic detection regex."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.gates.conformance import megatest_gate


class MegatestDiskSyncTests(unittest.TestCase):
    def test_fsync_file_syncs_descriptor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "disk.img"
            p.write_bytes(b"hello world")
            with mock.patch("os.fsync", wraps=os.fsync) as mock_fsync:
                megatest_gate.fsync_file(p)
                mock_fsync.assert_called_once()

    def test_inject_files_writes_only_changed_chunks_and_fsyncs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            img = td_path / "run_disk.img"
            part_offset = 4096
            chunk_sz = 4 * 1024 * 1024
            part_len = chunk_sz * 2
            gpt_tail = 34 * 512
            orig = bytearray(part_offset + part_len + gpt_tail)
            orig[:part_offset] = b"H" * part_offset
            orig[part_offset : part_offset + chunk_sz] = b"A" * chunk_sz
            orig[part_offset + chunk_sz : part_offset + part_len] = b"B" * chunk_sz
            orig[part_offset + part_len :] = b"T" * gpt_tail
            img.write_bytes(orig)

            payload = td_path / "script.sh"
            payload.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")

            def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "debugfs" and "-R" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Inode: 12\n", stderr="")
                if cmd[0] == "debugfs" and "-w" in cmd:
                    part_path = Path(cmd[-1])
                    with open(part_path, "r+b") as pf:
                        # Mutate only the second 4 MiB chunk.
                        pf.seek(chunk_sz + 128)
                        pf.write(b"MODIFIED_CHUNK")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"unexpected subprocess command: {cmd}")

            writes: list[int] = []
            real_open = open

            class CountingFile:
                def __init__(self, inner: object) -> None:
                    self._inner = inner

                def __getattr__(self, name: str) -> object:
                    return getattr(self._inner, name)

                def write(self, data: bytes) -> int:
                    writes.append(len(data))
                    return self._inner.write(data)

                def __enter__(self) -> CountingFile:
                    self._inner.__enter__()
                    return self

                def __exit__(self, *exc: object) -> object:
                    return self._inner.__exit__(*exc)

            def wrapped_open(file: object, mode: str = "r", *a: object, **kw: object) -> object:
                f = real_open(file, mode, *a, **kw)
                if Path(str(file)) == img and mode == "r+b":
                    return CountingFile(f)
                return f

            with (
                mock.patch.object(megatest_gate, "get_part_offset_bytes", return_value=part_offset),
                mock.patch("subprocess.run", side_effect=fake_run),
                mock.patch("os.fsync", wraps=os.fsync) as mock_fsync,
                mock.patch("builtins.open", side_effect=wrapped_open),
            ):
                megatest_gate.inject_files(img, [(payload, "/etc/nilix/boot-script.sh", 0o755)])
                mock_fsync.assert_called_once()

            # Only the single modified 4 MiB chunk should have been written back.
            self.assertEqual(writes, [chunk_sz])
            updated = img.read_bytes()
            self.assertEqual(updated[: part_offset + chunk_sz], orig[: part_offset + chunk_sz])
            self.assertEqual(
                updated[part_offset + chunk_sz + 128 : part_offset + chunk_sz + 128 + 14],
                b"MODIFIED_CHUNK",
            )
            self.assertEqual(updated[part_offset + part_len :], orig[part_offset + part_len :])
            self.assertFalse(img.with_suffix(".p2.ext3").exists())
            self.assertFalse(img.with_suffix(".debugfs").exists())


class MegatestVerdictTests(unittest.TestCase):
    def test_exact_checks_and_unique_clean_summaries(self):
        for suite, count in (("regression", 27), ("storage", 8), ("kselftest", 16)):
            lines = [f"GATE_CHECK PASS check_{i}\r\n" for i in range(count)]
            summary = "" if suite == "kselftest" else f"{suite.upper()}_FAILS=0\r\n"
            good = "".join(lines)
            self.assertFalse(megatest_gate.suite_checks(suite, good + summary)[1])
            for bad in (lines[:-1], lines + [lines[0]], lines[:-1] + [lines[0]]):
                self.assertTrue(megatest_gate.suite_checks(suite, "".join(bad) + summary)[1])
            if summary:
                for bad in ("", summary * 2, summary.replace("=0", "=1"), summary.replace("=0", "=0x")):
                    self.assertTrue(megatest_gate.suite_checks(suite, good + bad)[1])

    def test_main_requires_summaries_and_positive_guest_verdicts(self):
        def run(suite, text):
            with tempfile.TemporaryDirectory() as td, (
                mock.patch.object(megatest_gate, "ensure_base_image", return_value=Path(td))
            ), mock.patch.object(megatest_gate, "run_kvm_boot", return_value={
                "done": True, "panic": False, "timeout": False, "elapsed_s": 1, "text": text,
            }), mock.patch("sys.argv", ["gate", "--suites", suite, "--work-dir", td + "/work",
                                       "--out-dir", td]), mock.patch("builtins.print"):
                return megatest_gate.main()

        metrics = "".join(f"BENCH {key}=1.0\r\n" for key in megatest_gate.BENCH_METRICS)
        bench = "GATE_CHECK PASS bench_suite_complete\r\n"
        self.assertEqual(run("bench", metrics + bench), 0)
        for bad in (metrics, metrics + metrics + bench, metrics.split("\n", 1)[1] + bench):
            self.assertNotEqual(run("bench", bad), 0)
        self.assertNotEqual(run("trinity", ""), 0)
        self.assertEqual(run("trinity", "GATE_CHECK PASS trinity_zero_panic_zero_deadlock\n"), 0)
        for extra in (" broken", "\nGATE_CHECK FAIL", "\nGATE_CHECK FAI"):
            self.assertNotEqual(run("trinity", "GATE_CHECK PASS trinity_zero_panic_zero_deadlock" + extra + "\n"), 0)
        for suite, count in (("regression", 27), ("storage", 8)):
            checks = "".join(f"GATE_CHECK PASS check_{i}\n" for i in range(count))
            self.assertNotEqual(run(suite, checks), 0)
            self.assertEqual(run(suite, checks + f"{suite.upper()}_FAILS=0\n"), 0)


@unittest.skipUnless(os.name == "posix", "guest fragment tests use /bin/sh")
class MegatestGuestTests(unittest.TestCase):
    def guest(self, script, prelude="", **env):
        with tempfile.TemporaryDirectory() as td:
            script = re.sub(r"/var/tmp/ci_(reg|d5|d6|d7)", td, script)
            return subprocess.run(["/bin/sh", "-c", prelude + "\n" + script], cwd=td, timeout=5,
                                  env={**os.environ, **env}, capture_output=True, text=True)

    def test_fio_rc_and_error_summary_are_both_required_for_every_job(self):
        script = megatest_gate.STORAGE_SCRIPT.split('echo "=== [5.2]')[0]
        for rc, log, verdict in [
            ("0", "err= 0, READ:", "PASS"),
            ("0", "seqw: (groupid=0, jobs=1): err= 0: pid=123:", "PASS"),
            ("0", "seqw: (groupid=0, jobs=1): err= 0): pid=123:", "PASS"),
            ("1", "err= 0, WRITE:", "FAIL"),
            ("0", "READ:", "FAIL"),
            ("0", "err= 5,", "FAIL"),
            ("0", "seqw: (groupid=0, jobs=1): err= 5: pid=123:", "FAIL"),
            ("0", "err= 0,\nerr= 1,", "FAIL"),
            ("0", "err= 01,", "FAIL"),
            ("0", "err= 0oops", "FAIL"),
            ("0", "err= 0.5", "FAIL"),
        ]:
            result = self.guest(script, 'fio() { echo "$FIO_LOG"; return "$FIO_RC"; }',
                                FIO_LOG=log, FIO_RC=rc)
            self.assertEqual(result.stdout.count(f"GATE_CHECK {verdict} fio_"), 5, result)

    def test_abi_compile_or_execution_failure_is_explicit(self):
        script = "if ! gcc -O2 ci_abi" + megatest_gate.REGRESSION_SCRIPT.split(
            "if ! gcc -O2 ci_abi", 1)[1].split('echo "=== [3]')[0]
        for rc in ("0", "1"):
            result = self.guest(script, 'gcc() { return "$CC_RC"; }', CC_RC=rc)
            self.assertIn("GATE_CHECK FAIL ci_abi_binary", result.stdout)

    def test_trinity_requires_progress_and_normal_exit(self):
        script = megatest_gate.make_trinity_script(100, 10)
        script = script.replace("chmod 000 /dev/watchdog", "true")
        for rc, progress, ok in [
            ("0", "Ran 10 syscalls. Successes: 9", True),
            ("0", "Ran 0 syscalls.", False), ("0", "will run 100 syscalls", False),
            ("139", "Executed 100 syscalls", False), ("1", "Ran 100 syscalls", False),
            ("137", "Ran 100 syscalls", False), ("143", "Ran 100 syscalls", False),
        ]:
            result = self.guest(script, 'trinity() { echo "$LOG"; return "$RC"; }\n'
                                'sleep() { /bin/sleep 0.03; }', RC=rc, LOG=progress)
            self.assertEqual("GATE_CHECK PASS" in result.stdout, ok, result)
            self.assertEqual(result.returncode == 0, ok, result)
        missing = re.sub(r"export PATH=.*", "export PATH=/nonexistent", script)
        self.assertIn("GATE_CHECK FAIL", self.guest(missing).stdout)
        # Early progress followed by repeated non-progress noise must fail even if SIGTERM exits 0.
        stalled = self.guest(
            script,
            'trinity() { trap "echo shutdown; exit 0" TERM; echo "Ran 10 syscalls."; '
            'while :; do echo "still stuck"; /bin/sleep 0.02 & wait $!; done; }\n'
            'sleep() { /bin/sleep 0.03; }',
        )
        self.assertIn("stalled_window", stalled.stdout)
        self.assertNotEqual(stalled.returncode, 0)
        # Failed midpoint awk read must fail closed rather than defaulting to 0.
        bad_awk = self.guest(
            script,
            'trinity() { echo "Ran 10 syscalls."; /bin/sleep 5 & wait $!; }\n'
            'awk() { return 2; }\n'
            'sleep() { /bin/sleep 0.03; }',
        )
        self.assertIn("mid_read_error", bad_awk.stdout)
        self.assertNotEqual(bad_awk.returncode, 0)
        # Process ignoring SIGTERM and requiring SIGKILL must fail.
        hung = self.guest(
            script,
            'trinity() { trap "" TERM; echo "Ran 10 syscalls."; /bin/sleep 5; }\nsleep() { /bin/sleep 0.03; }',
        )
        self.assertIn("hung_sigkill", hung.stdout)
        self.assertNotEqual(hung.returncode, 0)

    def test_bench_requires_both_hackbench_runs_and_all_metrics(self):
        metrics = "".join(f"BENCH {key}=1.1\n" for key in megatest_gate.BENCH_METRICS)
        prelude = r'''
hackbench() {
    echo 'Time: 0.02'
    case "$*" in *-T) return "$THREADED";; *) return "$HACK";; esac
}
gcc() {
    printf '#!/bin/sh\nprintf "%%s" "$METRICS"\nexit "$MICRO"\n' > bench_micro
    chmod +x bench_micro
}
'''
        for hack, threaded, micro, data, ok in [
            ("0", "0", "0", metrics, True), ("1", "0", "0", metrics, False),
            ("0", "1", "0", metrics, False), ("0", "0", "1", metrics, False),
            ("0", "0", "0", metrics.split("\n", 1)[1], False),
            ("0", "0", "0", metrics.replace("1.1", "NaN"), False),
        ]:
            result = self.guest(megatest_gate.BENCH_SCRIPT, prelude, HACK=hack,
                                THREADED=threaded, MICRO=micro, METRICS=data)
            self.assertEqual("GATE_CHECK PASS" in result.stdout, ok, result)


class ReusedEspTests(unittest.TestCase):
    def test_every_replaced_kernel_gets_exactly_one_hash(self):
        digest = "0" * 64
        cfg = "entry first\r\n  kernel /kernel.elf\r\nentry second\r\n  kernel /nilix/fallback/kernel.elf"
        updated = megatest_gate.refresh_kernel_config(cfg, digest)
        self.assertEqual(updated.count("\r\n  kernel_sha256 " + digest), 1)
        self.assertEqual(updated.count("kernel_sha256 " + digest), 2)
        self.assertEqual(megatest_gate.refresh_kernel_config(updated, digest), updated)
        for bad in ("entry other\n  kernel /other.elf", cfg + "\n  kernel_sha256 short",
                    updated + "\n  kernel_sha256 " + digest, cfg + "\n  kernel /kernel.elf"):
            with self.assertRaises(ValueError):
                megatest_gate.refresh_kernel_config(bad, digest)

    def test_gpt_geometry_must_identify_one_esp(self):
        esp = {"type": "C12A7328-F81F-11D2-BA4B-00A0C93EC93B", "start": 800}
        table = {"label": "gpt", "unit": "sectors", "sectorsize": 4096}
        for partitions in ([], [esp, esp], [{"type": "other"}, esp]):
            table["partitions"] = partitions
            with mock.patch("subprocess.check_output", return_value=json.dumps({"partitiontable": table})):
                if partitions and partitions[0] != esp:
                    self.assertEqual(megatest_gate.esp_offset_bytes(Path("disk")), 800 * 4096)
                else:
                    with self.assertRaises(ValueError):
                        megatest_gate.esp_offset_bytes(Path("disk"))

    @unittest.skipUnless(all(shutil.which(t) for t in ("sfdisk", "mformat", "mcopy", "mmd", "mtype")),
                         "needs util-linux and mtools")
    def test_refresh_real_gpt_esp_at_nondefault_offset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            image = root / "base.img"
            with image.open("wb") as handle:
                handle.truncate(32 * 1024 * 1024)
            subprocess.run(["sfdisk", str(image)], text=True, check=True, capture_output=True,
                           input="label: gpt\nstart=8192, size=32768, type=U\n")
            esp = f"{image}@@{8192 * 512}"
            subprocess.run(["mformat", "-i", esp, "-T", "32768", "::"], check=True)
            for folder in ("EFI", "EFI/BOOT", "loader", "nilix", "nilix/gen", "nilix/gen/g0001",
                           "nilix/fallback"):
                subprocess.run(["mmd", "-i", esp, "::/" + folder], check=True)
            cfg = root / "nilix.cfg"
            old = "a" * 64
            cfg.write_text("".join(f"entry test\n    kernel {path}\n    kernel_sha256 {old}\n"
                                   for path in (r"\nilix\gen\g0001\kernel.elf",
                                                r"\nilix\fallback\kernel.elf", r"\other.elf")))
            subprocess.run(["mcopy", "-i", esp, str(cfg), "::/loader/nilix.cfg"], check=True)
            kernel, loader = root / "kernel", root / "loader"
            kernel.write_bytes(b"new kernel")
            loader.write_bytes(b"new loader")
            args = argparse.Namespace(base_img=image, kernel_elf=kernel, efi_bin=loader)
            self.assertEqual(megatest_gate.ensure_base_image(args), image)
            def read(name):
                return subprocess.check_output(["mtype", "-i", esp, "::" + name])
            for path in megatest_gate.KERNEL_PATHS:
                self.assertEqual(read(path), kernel.read_bytes())
            self.assertEqual(read("/EFI/BOOT/BOOTX64.EFI"), loader.read_bytes())
            digest = hashlib.sha256(kernel.read_bytes()).hexdigest()
            self.assertEqual(read("/loader/nilix.cfg").decode(), cfg.read_text().replace(old, digest, 2))


class MegatestPanicRegexTests(unittest.TestCase):
    def test_benign_boot_and_diagnostic_lines_do_not_trigger_panic(self) -> None:
        benign_lines = (
            "  Exception handlers: 20 (double fault uses IST)",
            "      ✓ BSP/AP IST guard pages installed (double-fault + NMI)",
            "  Double Fault:     0",
            "   ✓ Double Fault (#DF)",
            "        - panic_redact_details: false",
            "DEBUG: subsystem initialized cleanly",
            "GATE_CHECK PASS trinity_zero_panic_zero_deadlock",
        )
        for line in benign_lines:
            with self.subTest(line=line):
                self.assertIsNone(megatest_gate.PANIC_RE.search(line))

    def test_real_panic_and_double_fault_markers_trigger_panic(self) -> None:
        fatal_lines = (
            "[DOUBLE FAULT] RIP=0xffffffff80001234",
            "\n[DOUBLE FAULT]\n",
            "KERNEL PANIC: Double fault - system halted",
            "!!! PANIC at kernel/src/main.rs:42",
            "DEADLOCK DETECTED on CPU 2",
            "BUG: unexpected null pointer",
            "fatal runtime error: stack overflow",
            "panicked at kernel/arch/interrupts.rs:2903:5",
        )
        for line in fatal_lines:
            with self.subTest(line=line):
                self.assertIsNotNone(megatest_gate.PANIC_RE.search(line))

    def test_scan_window_detects_split_panic_without_splitting_debug_word(self) -> None:
        # Split "[DOUBLE FAULT]" across two chunks: window must catch it.
        buf = bytearray(b"boot ok\n[DOUBLE ")
        chunk = b"FAULT] RIP=0x1234\n"
        buf.extend(chunk)
        window = megatest_gate._panic_scan_window(buf, len(chunk)).decode("utf-8")
        self.assertIsNotNone(megatest_gate.PANIC_RE.search(window))

        # Place "DEBUG: " so len(buf) - len(chunk) - 64 lands right between "DE" and "BUG: ".
        prefix = b"x" * 10 + b" DEBUG: " + b"a" * 59
        tail_chunk = b"tail"
        buf2 = bytearray(prefix + tail_chunk)
        # Verify exact boundary alignment: start before backoff points at 'B' in "DEBUG: ".
        raw_start = len(buf2) - len(tail_chunk) - 64
        self.assertTrue(bytes(buf2[raw_start:]).startswith(b"BUG: "))
        window2 = megatest_gate._panic_scan_window(buf2, len(tail_chunk)).decode("utf-8")
        self.assertIsNone(megatest_gate.PANIC_RE.search(window2))

        # Long unbroken word ending in "DE" + new chunk "BUG: ok" must still not false-trigger.
        buf3 = bytearray(b"x" * 63 + b"DE")
        chunk3 = b"BUG: initialized\n"
        buf3.extend(chunk3)
        window3 = megatest_gate._panic_scan_window(buf3, len(chunk3)).decode("utf-8")
        self.assertIsNone(megatest_gate.PANIC_RE.search(window3))

        # Long unbroken word prefix + "KERNEL" + new chunk " PANIC: halted" must still match.
        buf4 = bytearray(b"x" * 65 + b"KERNEL")
        chunk4 = b" PANIC: halted\n"
        buf4.extend(chunk4)
        window4 = megatest_gate._panic_scan_window(buf4, len(chunk4)).decode("utf-8")
        self.assertIsNotNone(megatest_gate.PANIC_RE.search(window4))


if __name__ == "__main__":
    unittest.main()
