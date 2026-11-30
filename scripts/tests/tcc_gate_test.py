#!/usr/bin/env python3
"""Unit tests for the TCC + musl userspace compile & run gate."""

from __future__ import annotations

from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock

from scripts.gates.conformance import tcc_gate as gate


class TccGateEvalTests(unittest.TestCase):
    def test_passing_logs(self) -> None:
        boot1 = "\n".join(
            [
                "TCC-HELLO-DYN-OK pid=4 calc=42",
                "TCC-HELLO-STATIC-OK",
                "TCC-MULTIFILE-APP-OK sum=55 thr=31",
                "TCC-SCRIPTED-OK",
                "BB-SCRIPTED OK",
                "BB-INTERACTIVE-READY",
                "TCC-INTERACTIVE-OK",
                "TCC-INTERACTIVE-DONE",
                "Process 1 terminated with exit code 0",
            ]
        )
        boot2 = "\n".join(
            [
                "TCC-HELLO-DYN-OK pid=3 calc=42",
                "TCC-MULTIFILE-APP-OK sum=55 thr=31",
                "TCC-PERSIST-OK",
                "BB-BOOT2-DONE",
                "Process 1 terminated with exit code 0",
            ]
        )
        ev = gate.evaluate_tcc_logs(boot1, boot2)
        self.assertTrue(ev.ok, ev.errors)

    def test_missing_marker_fails(self) -> None:
        boot1 = "TCC-HELLO-DYN-OK pid=4 calc=42\nProcess 1 terminated with exit code 0\n"
        boot2 = "TCC-PERSIST-OK\nBB-BOOT2-DONE\nProcess 1 terminated with exit code 0\n"
        ev = gate.evaluate_tcc_logs(boot1, boot2)
        self.assertFalse(ev.ok)
        self.assertTrue(any("TCC-HELLO-STATIC-OK" in e for e in ev.errors))

    def test_panic_marker_fails(self) -> None:
        boot1 = "KERNEL PANIC\nProcess 1 terminated with exit code 0\n"
        boot2 = "TCC-PERSIST-OK\nBB-BOOT2-DONE\nProcess 1 terminated with exit code 0\n"
        ev = gate.evaluate_tcc_logs(boot1, boot2)
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))

    def test_missing_host_tool_raises_blocked_error(self) -> None:
        with mock.patch.object(gate.shutil, "which", side_effect=lambda t: None if t == "readelf" else f"/usr/bin/{t}"):
            with self.assertRaisesRegex(RuntimeError, "readelf not found in PATH"):
                gate.check_host_tools()

    def test_verify_guest_elf_link_modes_rejects_wrong_link_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Nilix tests ") as td:
            td_path = Path(td)
            disk = td_path / "disk.img"
            disk.write_bytes(b"")

            def fake_debugfs(cmd, **_kwargs):
                # cmd = ["debugfs", "-R", 'dump "/test/..." "<host_out>"', str(disk)]
                tokens = shlex.split(cmd[2])
                self.assertEqual(len(tokens), 3)
                self.assertEqual(tokens[0], "dump")
                out_path = Path(tokens[2])
                out_path.write_bytes(b"\x7fELF")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_debugfs):
                # Valid: dynamic has ld-musl PT_INTERP + musl DT_NEEDED; static has neither.
                with mock.patch.object(
                    gate,
                    "inspect_elf_link_mode",
                    side_effect=[("/lib/ld-musl-x86_64.so.1", ["ld-musl-x86_64.so.1"]), (None, [])],
                ):
                    gate.verify_guest_elf_link_modes(disk, td_path)

                # Invalid: static binary accidentally dynamically linked.
                with mock.patch.object(
                    gate,
                    "inspect_elf_link_mode",
                    side_effect=[
                        ("/lib/ld-musl-x86_64.so.1", ["libc.so"]),
                        ("/lib/ld-musl-x86_64.so.1", ["libc.so"]),
                    ],
                ):
                    with self.assertRaisesRegex(RuntimeError, "static hello must have no PT_INTERP"):
                        gate.verify_guest_elf_link_modes(disk, td_path)

    def test_debugfs_quote_follows_libss_rules_and_roundtrips_real_debugfs(self) -> None:
        self.assertEqual(gate.debugfs_quote("/tmp/Nilix tests/a b"), '"/tmp/Nilix tests/a b"')
        self.assertEqual(gate.debugfs_quote(r"/tmp/a\b\c"), r'"/tmp/a\b\c"')
        self.assertEqual(gate.debugfs_quote('/tmp/say "hi"'), '"/tmp/say ""hi"""')
        with self.assertRaises(RuntimeError):
            gate.debugfs_quote("/tmp/bad\npath")
        with self.assertRaises(RuntimeError):
            gate.debugfs_quote("/tmp/bad\0path")

        import shutil
        import subprocess

        if shutil.which("mkfs.ext2") and shutil.which("debugfs") and shutil.which("dd"):
            with tempfile.TemporaryDirectory() as td:
                tricky_dir = Path(td) / 'dir with "quote" and \\slash'
                tricky_dir.mkdir()
                src = tricky_dir / "payload.bin"
                dst = tricky_dir / "dumped.bin"
                payload = b"\x7fELF-tcc-libss-roundtrip"
                src.write_bytes(payload)
                img = tricky_dir / "test.img"
                subprocess.run(
                    ["dd", "if=/dev/zero", f"of={img}", "bs=1M", "count=2", "status=none"],
                    check=True,
                )
                subprocess.run(
                    ["mkfs.ext2", "-q", "-F", "-b", "1024", str(img)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                cmd_file = tricky_dir / "cmds"
                cmd_file.write_text(
                    f"mkdir {gate.debugfs_quote('/test')}\n"
                    f"write {gate.debugfs_quote(src)} {gate.debugfs_quote('/test/p.bin')}\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    ["debugfs", "-w", "-f", str(cmd_file), str(img)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    [
                        "debugfs",
                        "-R",
                        f"dump {gate.debugfs_quote('/test/p.bin')} {gate.debugfs_quote(dst)}",
                        str(img),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.assertEqual(dst.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
