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
