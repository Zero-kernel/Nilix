#!/usr/bin/env python3
"""Unit tests for megatest_gate.py panic detection regex."""

from __future__ import annotations

import unittest

from scripts.gates.conformance import megatest_gate


class MegatestPanicRegexTests(unittest.TestCase):
    def test_benign_boot_and_diagnostic_lines_do_not_trigger_panic(self) -> None:
        benign_lines = (
            "  Exception handlers: 20 (double fault uses IST)",
            "      ✓ BSP/AP IST guard pages installed (double-fault + NMI)",
            "  Double Fault:     0",
            "   ✓ Double Fault (#DF)",
            "        - panic_redact_details: false",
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


if __name__ == "__main__":
    unittest.main()
