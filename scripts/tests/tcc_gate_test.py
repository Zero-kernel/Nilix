#!/usr/bin/env python3
"""Unit tests for the TCC + musl userspace compile & run gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = ROOT / "scripts/gates/conformance/tcc_gate.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("tcc_gate", GATE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TccGateEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = _load_gate()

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
        ev = self.gate.evaluate_tcc_logs(boot1, boot2)
        self.assertTrue(ev.ok, ev.errors)

    def test_missing_marker_fails(self) -> None:
        boot1 = "TCC-HELLO-DYN-OK pid=4 calc=42\nProcess 1 terminated with exit code 0\n"
        boot2 = "TCC-PERSIST-OK\nBB-BOOT2-DONE\nProcess 1 terminated with exit code 0\n"
        ev = self.gate.evaluate_tcc_logs(boot1, boot2)
        self.assertFalse(ev.ok)
        self.assertTrue(any("TCC-HELLO-STATIC-OK" in e for e in ev.errors))

    def test_panic_marker_fails(self) -> None:
        boot1 = "KERNEL PANIC\nProcess 1 terminated with exit code 0\n"
        boot2 = "TCC-PERSIST-OK\nBB-BOOT2-DONE\nProcess 1 terminated with exit code 0\n"
        ev = self.gate.evaluate_tcc_logs(boot1, boot2)
        self.assertFalse(ev.ok)
        self.assertTrue(any("fatal marker" in e for e in ev.errors))


if __name__ == "__main__":
    unittest.main()
