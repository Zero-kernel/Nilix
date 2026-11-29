#!/usr/bin/env python3
"""Unit tests for the unmodified host GCC + GNU Binutils userspace gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = ROOT / "scripts/gates/conformance/gcc_gate.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("gcc_gate", GATE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GccGateEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = _load_gate()

    def test_passing_log(self) -> None:
        boot1 = "\n".join(
            [
                "PROC-SELF-EXE=/mnt/test/bin/busybox",
                "GCC-PROC-EXE-OK",
                "GCC-HELLO-DYN-OK pid=14 calc=42 exe=/tmp/hello",
                "GCC-HELLO-STATIC-OK",
                "GCC-MULTIFILE-OK fib10=55",
                "GCC-SCRIPTED-OK",
                "BB-SCRIPTED OK",
                "Process 1 terminated with exit code 0",
            ]
        )
        ev = self.gate.evaluate_gcc_log(boot1)
        self.assertTrue(ev.ok, ev.errors)

    def test_missing_marker_fails(self) -> None:
        boot1 = "GCC-PROC-EXE-OK\nProcess 1 terminated with exit code 0\n"
        ev = self.gate.evaluate_gcc_log(boot1)
        self.assertFalse(ev.ok)
        self.assertTrue(any("GCC-HELLO-DYN-OK" in e for e in ev.errors))
        self.assertTrue(any("GCC-MULTIFILE-OK fib10=55" in e for e in ev.errors))

    def test_panic_or_bb_error_fails(self) -> None:
        boot1 = "BB-ERROR script failed\nProcess 1 terminated with exit code 1\n"
        ev = self.gate.evaluate_gcc_log(boot1)
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))


if __name__ == "__main__":
    unittest.main()
