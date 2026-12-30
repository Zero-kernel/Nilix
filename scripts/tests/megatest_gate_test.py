#!/usr/bin/env python3
"""Unit tests for megatest_gate.py panic detection regex."""

from __future__ import annotations

import os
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
