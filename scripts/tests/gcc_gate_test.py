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
                # `dump "/test/hello_dyn" "/tmp/.../guest_hello_dyn.elf"`
                out_token = cmd[2].split(" ", 2)[2]
                out_path = Path(out_token.strip('"').replace('""', '"'))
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

    def test_host_to_guest_stage_path_unifies_usr_lib_and_libexec_layouts(self) -> None:
        # Fedora/RHEL layout (/usr/libexec/gcc + /usr/lib/gcc)
        self.assertEqual(
            gate.host_to_guest_stage_path(Path("/usr/libexec/gcc/x86_64-redhat-linux/15/cc1")),
            "/test/usr/libexec/gcc/x86_64-redhat-linux/15/cc1",
        )
        # Debian/Ubuntu/Arch layout (/usr/lib/gcc/... must land under /test/lib/gcc/...,
        # never creating a /test/usr/lib directory that collides with symlink /test/usr/lib)
        self.assertEqual(
            gate.host_to_guest_stage_path(Path("/usr/lib/gcc/x86_64-linux-gnu/13/cc1")),
            "/test/lib/gcc/x86_64-linux-gnu/13/cc1",
        )
        self.assertEqual(
            gate.host_to_guest_stage_path(Path("/usr/lib/gcc/x86_64-linux-gnu/13/liblto_plugin.so")),
            "/test/lib/gcc/x86_64-linux-gnu/13/liblto_plugin.so",
        )
        self.assertEqual(
            gate.host_to_guest_stage_path(Path("/usr/lib64/libc.so.6")),
            "/test/lib64/libc.so.6",
        )
        self.assertEqual(
            gate.host_to_guest_stage_path(Path("/lib64/ld-linux-x86-64.so.2")),
            "/test/lib64/ld-linux-x86-64.so.2",
        )

    def test_debugfs_quote_follows_libss_rules_and_roundtrips_real_debugfs(self) -> None:
        # libss copies backslashes literally inside quotes and unescapes "" -> "
        self.assertEqual(gate.debugfs_quote('/tmp/dir with spaces'), '"/tmp/dir with spaces"')
        self.assertEqual(gate.debugfs_quote(r'/tmp/a\b\c'), r'"/tmp/a\b\c"')
        self.assertEqual(gate.debugfs_quote('/tmp/say "hi"'), '"/tmp/say ""hi"""')
        with self.assertRaises(ValueError):
            gate.debugfs_quote("/tmp/bad\nname")
        with self.assertRaises(ValueError):
            gate.debugfs_quote("/tmp/bad\0name")

        # Real e2fsprogs debugfs round-trip with space + backslash + double-quote
        import shutil
        import subprocess

        if shutil.which("mkfs.ext2") and shutil.which("debugfs") and shutil.which("dd"):
            with tempfile.TemporaryDirectory() as td:
                tricky_dir = Path(td) / 'dir with "quote" and \\slash'
                tricky_dir.mkdir()
                src = tricky_dir / "payload.bin"
                dst = tricky_dir / "dumped.bin"
                payload = b"\x7fELF-libss-roundtrip-ok"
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
