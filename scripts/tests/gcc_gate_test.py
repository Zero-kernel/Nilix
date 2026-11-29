#!/usr/bin/env python3
"""Unit tests for the unmodified host GCC + GNU Binutils userspace gate."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.gates.conformance import gcc_gate as gate


class GccGateEvalTests(unittest.TestCase):
    def test_passing_log(self) -> None:
        boot1 = "\n".join(
            [
                "PROC-SELF-EXE=/mnt/test/bin/busybox",
                "GCC-PROC-EXE-OK",
                "GCC-HELLO-DYN-OK pid=14 calc=42 exe=/mnt/test/hello_dyn",
                "GCC-HELLO-STATIC-OK",
                "GCC-MULTIFILE-OK fib10=55",
                "GCC-SCRIPTED-OK",
                "BB-SCRIPTED OK",
                "Process 1 terminated with exit code 0",
            ]
        )
        ev = gate.evaluate_gcc_log(boot1)
        self.assertTrue(ev.ok, ev.errors)

    def test_missing_marker_fails(self) -> None:
        boot1 = "GCC-PROC-EXE-OK\nProcess 1 terminated with exit code 0\n"
        ev = gate.evaluate_gcc_log(boot1)
        self.assertFalse(ev.ok)
        self.assertTrue(any("GCC-HELLO-DYN-OK" in e for e in ev.errors))
        self.assertTrue(any("GCC-MULTIFILE-OK fib10=55" in e for e in ev.errors))

    def test_panic_or_bb_error_fails(self) -> None:
        boot1 = "BB-ERROR script failed\nProcess 1 terminated with exit code 1\n"
        ev = gate.evaluate_gcc_log(boot1)
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))

    def test_missing_host_tool_raises_blocked_error(self) -> None:
        with mock.patch.object(gate.shutil, "which", side_effect=lambda t: None if t == "readelf" else f"/usr/bin/{t}"):
            with self.assertRaisesRegex(RuntimeError, "readelf not found in PATH"):
                gate.check_host_tools()

    def test_verify_guest_elf_link_modes_rejects_wrong_link_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            disk = td_path / "disk.img"
            disk.write_bytes(b"")

            def fake_debugfs(cmd, **_kwargs):
                out_path = Path(cmd[2].split()[-1])
                out_path.write_bytes(b"\x7fELF")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_debugfs):
                with mock.patch.object(
                    gate,
                    "inspect_elf_link_mode",
                    side_effect=[("/lib/ld-musl-x86_64.so.1", ["ld-musl-x86_64.so.1"]), (None, [])],
                ):
                    gate.verify_guest_elf_link_modes(disk, td_path)

                with mock.patch.object(
                    gate,
                    "inspect_elf_link_mode",
                    side_effect=[
                        ("/lib/ld-musl-x86_64.so.1", ["ld-musl-x86_64.so.1"]),
                        ("/lib/ld-musl-x86_64.so.1", ["ld-musl-x86_64.so.1"]),
                    ],
                ):
                    with self.assertRaisesRegex(RuntimeError, "static hello must have no PT_INTERP"):
                        gate.verify_guest_elf_link_modes(disk, td_path)


if __name__ == "__main__":
    unittest.main()
