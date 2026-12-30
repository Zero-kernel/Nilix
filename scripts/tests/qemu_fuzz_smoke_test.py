#!/usr/bin/env python3
"""Synthetic evidence fixtures; these tests do not execute a guest."""
import hashlib
import hmac
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.gates.qemu.qemu_fuzz_smoke import (
    EXPECTED_PROGRAMS,
    KCOV_BITMAP_SIZE,
    PROGRAM_DIGEST_END,
    PROGRAM_DIGEST_OFFSET,
    PROGRAM_DOMAIN,
    PROGRAM_HEADER_SIZE,
    PROGRAM_MAGIC,
    PROTOCOL_VERSION,
    RESULT_DOMAIN,
    RESULT_HEADER_SIZE,
    RESULT_MAGIC,
    RESULT_TAG_SIZE,
    _decode_program_payload,
    build_adapter_env,
    check_guest_evidence,
    parse_args,
    run_adapter,
    sha256,
    source_identity,
)


def _encode_program_payload(program_obj):
    payload = bytearray()
    for sc in program_obj["syscalls"]:
        start = len(payload)
        payload.extend(b"\x00" * 16)
        for arg in sc["args"]:
            if isinstance(arg, dict) and "Immediate" in arg:
                payload.extend(struct.pack("<BBHIIIQ", 0, 0, 0, 0, 0, 0, arg["Immediate"]))
            elif arg == "Null":
                payload.extend(struct.pack("<BBHIIIQ", 1, 0, 0, 0, 0, 0, 0))
            elif isinstance(arg, dict) and "Buffer" in arg:
                data = bytes(arg["Buffer"])
                payload.extend(struct.pack("<BBHIIIQ", 2, 0, 0, len(data), len(data), 0, 0))
                payload.extend(data)
            elif isinstance(arg, dict) and "Output" in arg:
                cap = arg["Output"]["capacity"]
                payload.extend(struct.pack("<BBHIIIQ", 3, 0, 0, 0, cap, 0, 0))
            elif isinstance(arg, dict) and "InOut" in arg:
                data = bytes(arg["InOut"]["data"])
                cap = arg["InOut"]["capacity"]
                payload.extend(struct.pack("<BBHIIIQ", 4, 0, 0, len(data), cap, 0, 0))
                payload.extend(data)
            else:
                raise AssertionError(f"unsupported test arg: {arg!r}")
            while len(payload) % 8 != 0:
                payload.append(0)
        record_len = len(payload) - start
        struct.pack_into("<IIHHI", payload, start, sc["number"], record_len, len(sc["args"]), 0, 0)
    return bytes(payload)


def _build_program_bin(seq_hex, run_hex, program_obj, auth_key, *, include_payload=True, trailing_bytes=b""):
    syscall_count = len(program_obj["syscalls"])
    payload = _encode_program_payload(program_obj) if include_payload else b""
    payload += trailing_bytes
    total_len = PROGRAM_HEADER_SIZE + len(payload)
    buf = bytearray(total_len)
    buf[:8] = PROGRAM_MAGIC
    struct.pack_into("<HH", buf, 8, PROTOCOL_VERSION, PROGRAM_HEADER_SIZE)
    struct.pack_into("<5I", buf, 12, total_len, 0, syscall_count, KCOV_BITMAP_SIZE, 0)
    struct.pack_into("<Q", buf, 32, int(seq_hex, 16))
    buf[40:56] = bytes.fromhex(run_hex)
    buf[56:88] = auth_key
    buf[PROGRAM_HEADER_SIZE:] = payload
    digest = hashlib.sha256(
        PROGRAM_DOMAIN + bytes(buf[:PROGRAM_DIGEST_OFFSET]) + (b"\x00" * 32) + bytes(buf[PROGRAM_DIGEST_END:])
    ).digest()
    buf[PROGRAM_DIGEST_OFFSET:PROGRAM_DIGEST_END] = digest
    return bytes(buf), digest.hex()


def _build_result_bin(seq_hex, run_hex, prog_hex, returns, slots, auth_key=None, tag_hex=None):
    syscall_count = len(returns)
    returns_offset = RESULT_HEADER_SIZE
    bitmap_offset = returns_offset + syscall_count * 8
    tag_offset = bitmap_offset + KCOV_BITMAP_SIZE
    total_len = tag_offset + RESULT_TAG_SIZE
    buf = bytearray(total_len)
    buf[:8] = RESULT_MAGIC
    struct.pack_into("<HH", buf, 8, PROTOCOL_VERSION, RESULT_HEADER_SIZE)
    struct.pack_into(
        "<11I",
        buf,
        12,
        total_len,
        0,
        0,
        syscall_count,
        syscall_count,
        KCOV_BITMAP_SIZE,
        slots,
        returns_offset,
        bitmap_offset,
        tag_offset,
        0,
    )
    struct.pack_into("<Q", buf, 56, int(seq_hex, 16))
    buf[64:80] = bytes.fromhex(run_hex)
    buf[80:112] = bytes.fromhex(prog_hex)
    struct.pack_into(f"<{syscall_count}q", buf, returns_offset, *returns)
    rem = slots
    pos = bitmap_offset
    while rem > 0:
        bits = min(8, rem)
        buf[pos] = (1 << bits) - 1
        rem -= bits
        pos += 1
    if tag_hex is None:
        assert auth_key is not None
        tag_bytes = hmac.new(auth_key, RESULT_DOMAIN + bytes(buf[:tag_offset]), hashlib.sha256).digest()
        tag_hex = tag_bytes.hex()
    else:
        tag_bytes = bytes.fromhex(tag_hex)
    buf[tag_offset:total_len] = tag_bytes
    return bytes(buf), tag_hex


class GuestEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = ""
        self.auth_keys = {}
        self.prog_ids = {}
        for index, (name, slots) in enumerate((("getpid", 1), ("uname", 1), ("getcwd_recovery", 0), ("sched_yield", 0))):
            run = self.root / f"nilix-syz-v2-{index}"
            run.mkdir()
            run_id = f"{'a' * 31}{index:x}"
            auth_key = bytes([0x10 + index]) * 32
            self.auth_keys[index] = auth_key
            returns = [42, 42] if index == 0 else ([-34, 2, -34, 2] if index == 2 else [0])
            prog_bytes, prog_id = _build_program_bin(f"{index:016x}", run_id, EXPECTED_PROGRAMS[name], auth_key)
            self.prog_ids[index] = prog_id
            result_bytes, tag_hex = _build_result_bin(
                f"{index:016x}", run_id, prog_id, returns, slots, auth_key=auth_key
            )
            identity = f"seq={index:016x} run={run_id} program={prog_id}"
            (run / "serial.log").write_text(
                f"NILIX_SYZ_V2_BEGIN {identity}\n"
                f"NILIX_SYZ_V2_PASS {identity} slots={slots} tag={tag_hex}\n"
                "CI-EXIT pid=1 code=0 stage=teardown-complete\n"
            )
            (run / "authenticated-returns.json").write_text(json.dumps({
                "sequence": f"{index:016x}", "run": run_id, "program": prog_id,
                "returns": returns,
            }))
            (run / "syz-program.host.bin").write_bytes(prog_bytes)
            (run / "syz-result.host.bin").write_bytes(result_bytes)
            (run / "program.json").write_text(json.dumps(EXPECTED_PROGRAMS[name]))
            (run / "syz-disk.img").write_bytes(b"synthetic disk fixture")
            disk_hash = sha256(run / "syz-disk.img")
            (run / "extraction-disk.sha256").write_text(f"before={disk_hash}\nafter={disk_hash}\n")
            self.output += f"NILIX_SYZ_QEMU_STARTED pid={index + 1} artifacts={run}\n"
            if name == "getcwd_recovery":
                self.output += f"QEMU-FUZZ-WORKFLOW PASS name={name} occupied={slots}\n"
            elif slots:
                self.output += f"QEMU-FUZZ-SEED PASS name={name} occupied=1\n"
            else:
                self.output += f"QEMU-FUZZ-ZERO-SMOKE PASS name={name} occupied=0\n"
        self.output += "QEMU-FUZZ-SMOKE PASS seeds=4\n"

    def _rewrite_run_evidence(self, index, *, seq_hex=None, run_id=None, prog_id=None, returns=None, slots=None, tag_hex=None):
        run = self.root / f"nilix-syz-v2-{index}"
        defaults = (
            ("getpid", 1, [42, 42]),
            ("uname", 1, [0]),
            ("getcwd_recovery", 0, [-34, 2, -34, 2]),
            ("sched_yield", 0, [0]),
        )
        name, default_slots, default_returns = defaults[index]
        seq_hex = f"{index:016x}" if seq_hex is None else seq_hex
        run_id = f"{'a' * 31}{index:x}" if run_id is None else run_id
        returns = default_returns if returns is None else returns
        slots = default_slots if slots is None else slots
        auth_key = self.auth_keys[index]
        valid_returns = isinstance(returns, list) and all(type(v) is int for v in returns)
        if prog_id is None and valid_returns:
            prog_bytes, prog_id = _build_program_bin(seq_hex, run_id, EXPECTED_PROGRAMS[name], auth_key)
            (run / "syz-program.host.bin").write_bytes(prog_bytes)
        elif prog_id is None:
            prog_id = self.prog_ids[index]
        if valid_returns:
            res_bytes, computed_tag = _build_result_bin(
                seq_hex, run_id, prog_id, returns, slots, auth_key=auth_key, tag_hex=tag_hex
            )
            (run / "syz-result.host.bin").write_bytes(res_bytes)
            tag_hex = computed_tag
        elif tag_hex is None:
            tag_hex = "c" * 64
        identity = f"seq={seq_hex} run={run_id} program={prog_id}"
        (run / "serial.log").write_text(
            f"NILIX_SYZ_V2_BEGIN {identity}\n"
            f"NILIX_SYZ_V2_PASS {identity} slots={slots} tag={tag_hex}\n"
            "CI-EXIT pid=1 code=0 stage=teardown-complete\n"
        )
        (run / "authenticated-returns.json").write_text(
            json.dumps({"sequence": seq_hex, "run": run_id, "program": prog_id, "returns": returns})
        )

    def test_coverage_success_does_not_hide_wrong_syscall_results(self):
        # Keep serial, receipt, and binary internally consistent so semantic checks are genuinely tested.
        cases = [
            (0, [42, 43], "same positive PID"),
            (0, [0, 0], "same positive PID"),
            (0, [42], "same positive PID"),
            (0, [True, True], "invalid syscall return values"),
            (1, [-14], "uname/sched_yield returned an error"),
            (3, [1], "uname/sched_yield returned an error"),
            (2, [0, 2, -34, 2], "recover twice after ERANGE"),
            (2, [-34, 2, -34, 3], "recover twice after ERANGE"),
            (2, [-34, 0, -34, 0], "recover twice after ERANGE"),
            (2, [-34, 4096, -34, 4096], "unexpected byte length 4096"),
            (2, [-34, 4097, -34, 4097], "recover twice after ERANGE"),
        ]
        for index, values, pattern in cases:
            self._rewrite_run_evidence(index, returns=values)
            try:
                with self.subTest(index=index, values=values), self.assertRaisesRegex(RuntimeError, pattern):
                    check_guest_evidence(self.root, self.output)
            finally:
                self._rewrite_run_evidence(index)

    def test_workflow_completion_and_coverage_must_match(self):
        marker = "QEMU-FUZZ-WORKFLOW PASS name=getcwd_recovery occupied=0\n"
        for output in (
            self.output.replace(marker, ""),
            self.output + marker,
            self.output.replace(marker, marker.replace("occupied=0", "occupied=1")),
            self.output + "QEMU-FUZZ-SEED PASS name=getcwd_recovery occupied=1\n",
        ):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, output)

        # Positive nonzero workflow coverage passes when adapter, serial, and authenticated result match.
        path = self.root / "nilix-syz-v2-2/serial.log"
        bin_path = self.root / "nilix-syz-v2-2/syz-result.host.bin"
        original = path.read_text()
        orig_bin = bin_path.read_bytes()
        try:
            res_bytes, new_tag = _build_result_bin(
                f"{2:016x}",
                f"{'a' * 31}2",
                self.prog_ids[2],
                [-34, 2, -34, 2],
                3,
                auth_key=self.auth_keys[2],
            )
            old_tag = orig_bin[-RESULT_TAG_SIZE:].hex()
            path.write_text(original.replace("slots=0", "slots=3").replace(f"tag={old_tag}", f"tag={new_tag}"))
            bin_path.write_bytes(res_bytes)
            positive_out = self.output.replace(marker, marker.replace("occupied=0", "occupied=3"))
            check_guest_evidence(self.root, positive_out)
        finally:
            path.write_text(original)
            bin_path.write_bytes(orig_bin)

    def test_semantic_receipt_must_match_authenticated_run(self):
        # Keep receipt and binary mutually consistent while serial differs so the
        # serial-to-receipt identity check is exercised directly (not masked by binary check).
        run = self.root / "nilix-syz-v2-0"
        orig_receipt = (run / "authenticated-returns.json").read_text()
        orig_bin = (run / "syz-result.host.bin").read_bytes()
        try:
            receipt = json.loads(orig_receipt)
            receipt["run"] = "d" * 32
            (run / "authenticated-returns.json").write_text(json.dumps(receipt))
            res_bytes, _ = _build_result_bin(
                receipt["sequence"], "d" * 32, receipt["program"], receipt["returns"], 1, auth_key=self.auth_keys[0]
            )
            (run / "syz-result.host.bin").write_bytes(res_bytes)
            with self.assertRaisesRegex(RuntimeError, "semantic receipt identity mismatch"):
                check_guest_evidence(self.root, self.output)
        finally:
            (run / "authenticated-returns.json").write_text(orig_receipt)
            (run / "syz-result.host.bin").write_bytes(orig_bin)

        # Duplicate program digest across two distinct seeds (even when each run's
        # serial, receipt, and result binary mutually agree) must fail closed.
        run0 = self.root / "nilix-syz-v2-0"
        run1 = self.root / "nilix-syz-v2-1"
        r0_receipt = json.loads((run0 / "authenticated-returns.json").read_text())
        orig_r1_serial = (run1 / "serial.log").read_text()
        orig_r1_receipt = (run1 / "authenticated-returns.json").read_text()
        orig_r1_bin = (run1 / "syz-result.host.bin").read_bytes()
        try:
            r1_receipt = json.loads(orig_r1_receipt)
            old_prog = r1_receipt["program"]
            r1_receipt["program"] = r0_receipt["program"]
            res_bytes, new_tag = _build_result_bin(
                r1_receipt["sequence"],
                r1_receipt["run"],
                r1_receipt["program"],
                r1_receipt["returns"],
                1,
                auth_key=self.auth_keys[1],
            )
            old_tag = orig_r1_bin[-RESULT_TAG_SIZE:].hex()
            (run1 / "serial.log").write_text(
                orig_r1_serial.replace(f"program={old_prog}", f"program={r0_receipt['program']}").replace(
                    f"tag={old_tag}", f"tag={new_tag}"
                )
            )
            (run1 / "authenticated-returns.json").write_text(json.dumps(r1_receipt))
            (run1 / "syz-result.host.bin").write_bytes(res_bytes)
            with self.assertRaisesRegex(RuntimeError, "duplicate program digest across runs"):
                check_guest_evidence(self.root, self.output)
        finally:
            (run1 / "serial.log").write_text(orig_r1_serial)
            (run1 / "authenticated-returns.json").write_text(orig_r1_receipt)
            (run1 / "syz-result.host.bin").write_bytes(orig_r1_bin)

        # Popcount-preserving single-bit corruption in the KCOV bitmap must fail HMAC verification.
        orig_r0_bin = (run0 / "syz-result.host.bin").read_bytes()
        try:
            corrupted = bytearray(orig_r0_bin)
            bitmap_offset = RESULT_HEADER_SIZE + 2 * 8
            self.assertEqual(corrupted[bitmap_offset], 0x01)
            corrupted[bitmap_offset] = 0x02  # same popcount=1, different slot bit!
            (run0 / "syz-result.host.bin").write_bytes(bytes(corrupted))
            with self.assertRaisesRegex(RuntimeError, "authentication tag mismatch"):
                check_guest_evidence(self.root, self.output)
        finally:
            (run0 / "syz-result.host.bin").write_bytes(orig_r0_bin)

        # Direct V2 payload decoder boundary checks: capacity 4096 passes, 4097 fails on header bound.
        max_ok_prog = {"syscalls": [{"number": 63, "args": [{"Output": {"capacity": 4096}}]}]}
        max_ok_bytes, _ = _build_program_bin(f"{1:016x}", f"{'a' * 31}1", max_ok_prog, self.auth_keys[1])
        self.assertEqual(_decode_program_payload(max_ok_bytes, 1, Path("ok.bin")), max_ok_prog)
        over_cap_prog = {"syscalls": [{"number": 63, "args": [{"Output": {"capacity": 4097}}]}]}
        over_cap_bytes, _ = _build_program_bin(f"{1:016x}", f"{'a' * 31}1", over_cap_prog, self.auth_keys[1])
        with self.assertRaisesRegex(RuntimeError, "non-canonical argument header"):
            _decode_program_payload(over_cap_bytes, 1, Path("over.bin"))

        # Header-only program binary (missing syscall records), wrong syscall arguments,
        # and trailing payload bytes must all fail even when digest & result HMAC match.
        orig_r1_prog = (run1 / "syz-program.host.bin").read_bytes()
        orig_r1_serial = (run1 / "serial.log").read_text()
        orig_r1_receipt = (run1 / "authenticated-returns.json").read_text()
        orig_r1_bin = (run1 / "syz-result.host.bin").read_bytes()
        try:
            wrong_uname = {"syscalls": [{"number": 63, "args": [{"Output": {"capacity": 391}}]}]}
            oversized_cap = {"syscalls": [{"number": 63, "args": [{"Output": {"capacity": 4097}}]}]}
            for bad_case, expected_re, bad_prog_bytes, bad_prog_id in (
                ("header_only_no_records", "truncated syscall record header", *_build_program_bin(f"{1:016x}", f"{'a' * 31}1", EXPECTED_PROGRAMS["uname"], self.auth_keys[1], include_payload=False)),
                ("wrong_syscall_arg", "program binary syscall payload mismatch", *_build_program_bin(f"{1:016x}", f"{'a' * 31}1", wrong_uname, self.auth_keys[1])),
                ("oversized_buffer_capacity_4097", "non-canonical argument header", *_build_program_bin(f"{1:016x}", f"{'a' * 31}1", oversized_cap, self.auth_keys[1])),
                ("trailing_payload_bytes", "trailing bytes after syscall records", *_build_program_bin(f"{1:016x}", f"{'a' * 31}1", EXPECTED_PROGRAMS["uname"], self.auth_keys[1], trailing_bytes=b"\x00" * 8)),
            ):
                with self.subTest(bad_program_bin=bad_case):
                    res_bytes, tag_hex = _build_result_bin(
                        f"{1:016x}", f"{'a' * 31}1", bad_prog_id, [0], 1, auth_key=self.auth_keys[1]
                    )
                    identity = f"seq={1:016x} run={'a' * 31}1 program={bad_prog_id}"
                    (run1 / "syz-program.host.bin").write_bytes(bad_prog_bytes)
                    (run1 / "syz-result.host.bin").write_bytes(res_bytes)
                    (run1 / "authenticated-returns.json").write_text(json.dumps({
                        "sequence": f"{1:016x}", "run": f"{'a' * 31}1", "program": bad_prog_id, "returns": [0],
                    }))
                    (run1 / "serial.log").write_text(
                        f"NILIX_SYZ_V2_BEGIN {identity}\n"
                        f"NILIX_SYZ_V2_PASS {identity} slots=1 tag={tag_hex}\n"
                        "CI-EXIT pid=1 code=0 stage=teardown-complete\n"
                    )
                    with self.assertRaisesRegex(RuntimeError, expected_re):
                        check_guest_evidence(self.root, self.output)
        finally:
            (run1 / "syz-program.host.bin").write_bytes(orig_r1_prog)
            (run1 / "serial.log").write_text(orig_r1_serial)
            (run1 / "authenticated-returns.json").write_text(orig_r1_receipt)
            (run1 / "syz-result.host.bin").write_bytes(orig_r1_bin)

    def test_complete_fixture(self):
        check_guest_evidence(self.root, self.output)

    def test_constant_success_without_launch_cannot_pass(self):
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, "QEMU-FUZZ-SMOKE PASS seeds=4\n")

    def test_missing_or_duplicate_completion_cannot_pass(self):
        for output in (
            self.output.replace("QEMU-FUZZ-SMOKE PASS seeds=4", ""),
            self.output + "QEMU-FUZZ-SMOKE PASS seeds=4\n",
            self.output + "QEMU-FUZZ-SMOKE PASS seeds=3\n",
            self.output.replace("QEMU-FUZZ-SMOKE PASS seeds=4", "QEMU-FUZZ-SMOKE PASS seeds=40"),
            self.output.replace("occupied=1", "occupied=0"),
        ):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, output)

    def test_per_seed_occupancy_and_swapped_slots_cannot_pass(self):
        # Swapping uname (slots=1) and sched_yield (slots=0) must fail closed.
        uname_log = self.root / "nilix-syz-v2-1/serial.log"
        yield_log = self.root / "nilix-syz-v2-3/serial.log"
        uname_orig = uname_log.read_text()
        yield_orig = yield_log.read_text()
        try:
            uname_log.write_text(uname_orig.replace("slots=1", "slots=0"))
            yield_log.write_text(yield_orig.replace("slots=0", "slots=1"))
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
        finally:
            uname_log.write_text(uname_orig)
            yield_log.write_text(yield_orig)

        # Unequal positive slot counts (adapter occupied=1 vs serial slots=2) must fail.
        getpid_log = self.root / "nilix-syz-v2-0/serial.log"
        getpid_orig = getpid_log.read_text()
        try:
            getpid_log.write_text(getpid_orig.replace("slots=1", "slots=2"))
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
        finally:
            getpid_log.write_text(getpid_orig)

    def test_run_adapter_enforces_outer_timeout_and_kills_surviving_descendants(self):
        log_path = self.root / "timeout.log"
        pid_file = self.root / "child.pid"
        pid_tmp = self.root / "child.pid.tmp"
        # Leader exits cleanly on SIGTERM while child ignores SIGTERM; process-group
        # escalation must still kill the surviving descendant before returning.
        desc_script = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"open({str(pid_tmp)!r}, 'w').write(str(os.getpid()))\n"
            f"os.replace({str(pid_tmp)!r}, {str(pid_file)!r})\n"
            "time.sleep(30)\n"
        )
        script = (
            "import os, signal, subprocess, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            f"subprocess.Popen([sys.executable, '-c', {desc_script!r}])\n"
            "deadline = time.monotonic() + 5.0\n"
            f"while not os.path.exists({str(pid_file)!r}) and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            "time.sleep(30)\n"
        )
        real_popen = subprocess.Popen

        class ReadyTimedPopen(real_popen):
            def wait(self, timeout=None):
                if timeout is not None:
                    ready_deadline = time.monotonic() + 5.0
                    while not pid_file.exists() and time.monotonic() < ready_deadline:
                        time.sleep(0.01)
                    if not pid_file.exists():
                        raise AssertionError("child did not publish PID before timeout test started")
                    return super().wait(timeout=0.1)
                return super().wait(timeout=None)

        import scripts.gates.qemu.qemu_fuzz_smoke as smoke_mod

        with patch("scripts.gates.qemu.qemu_fuzz_smoke.subprocess.Popen", ReadyTimedPopen):
            with self.assertRaises(smoke_mod.AdapterTimeoutError):
                run_adapter(
                    ["python3", "-c", script],
                    self.root,
                    None,
                    log_path,
                    timeout_seconds=10,
                    grace_seconds=0.3,
                )
        child_pid = int(pid_file.read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(child_pid, 0)

        # Unkillable/persistent process group must raise AdapterCleanupError (never AdapterTimeoutError or 0),
        # and main() must record `cleanup-failed` rather than `timeout` in adapter.status.

        real_term_pg = smoke_mod._terminate_process_group
        with patch.object(smoke_mod, "_pgrp_alive", return_value=True), patch.object(
            smoke_mod,
            "_terminate_process_group",
            side_effect=lambda proc, grace_seconds=5.0: real_term_pg(
                proc, grace_seconds=0.05, kill_grace_seconds=0.05
            ),
        ):
            with self.assertRaises(smoke_mod.AdapterCleanupError) as ctx:
                run_adapter(
                    [sys.executable, "-c", "pass"],
                    self.root,
                    None,
                    self.root / "persistent-pgrp.log",
                    timeout_seconds=5,
                    grace_seconds=0.05,
                )
            self.assertNotIsInstance(ctx.exception, smoke_mod.AdapterTimeoutError)
            self.assertIn("failed to terminate adapter process group", str(ctx.exception))

        # Verify main() writes `cleanup-failed` (not `timeout`) when run_adapter raises AdapterCleanupError.
        fake_esp = self.root / "fake-esp"
        (fake_esp / "EFI/BOOT").mkdir(parents=True)
        (fake_esp / "kernel.elf").write_bytes(b"k")
        (fake_esp / "EFI/BOOT/BOOTX64.EFI").write_bytes(b"b")
        gate_out = self.root / "gate-cleanup-test"
        with patch.object(smoke_mod, "source_identity", return_value={"revision": "deadbeef"}), patch.object(
            smoke_mod, "run_adapter", side_effect=smoke_mod.AdapterCleanupError("stuck pgrp")
        ):
            rc = smoke_mod.main(["--kernel", str(fake_esp / "kernel.elf"), "--artifacts", str(gate_out), "--timeout", "10"])
        self.assertEqual(rc, 1)
        gate_dirs = list(gate_out.glob("gate-*"))
        self.assertEqual(len(gate_dirs), 1)
        self.assertEqual((gate_dirs[0] / "adapter.status").read_text(), "cleanup-failed\n")

        # PermissionError from os.killpg during timeout cleanup must be wrapped in AdapterCleanupError
        # and recorded by main() as `cleanup-failed` in adapter.status.
        perm_gate_out = self.root / "gate-killpg-perm-test"
        short_proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        try:
            with patch.object(smoke_mod.os, "killpg", side_effect=PermissionError("EPERM")):
                with self.assertRaises(smoke_mod.AdapterCleanupError):
                    smoke_mod._terminate_process_group(
                        short_proc,
                        grace_seconds=0.05,
                        kill_grace_seconds=0.05,
                    )
        finally:
            short_proc.wait(timeout=5)
        with patch.object(smoke_mod, "source_identity", return_value={"revision": "deadbeef"}), patch.object(
            smoke_mod.os, "killpg", side_effect=PermissionError("EPERM")
        ):
            real_run_adapter = smoke_mod.run_adapter
            with patch.object(
                smoke_mod,
                "run_adapter",
                side_effect=lambda cmd, cwd, env, log_path, timeout, defer_signal=False, cancel_state=None: real_run_adapter(
                    [sys.executable, "-c", "import time; time.sleep(0.4)"],
                    self.root,
                    None,
                    log_path,
                    0.1,
                    grace_seconds=0.05,
                    defer_signal=defer_signal,
                    cancel_state=cancel_state,
                ),
            ):
                rc_perm = smoke_mod.main(
                    ["--kernel", str(fake_esp / "kernel.elf"), "--artifacts", str(perm_gate_out), "--timeout", "10"]
                )
        self.assertEqual(rc_perm, 1)
        perm_dirs = list(perm_gate_out.glob("gate-*"))
        self.assertEqual(len(perm_dirs), 1)
        self.assertEqual((perm_dirs[0] / "adapter.status").read_text(), "cleanup-failed\n")

        # Verify main() receiving SIGTERM finalizes adapter.status, status, elapsed-seconds,
        # and artifacts.sha256.json BEFORE propagating SIGTERM (exiting -15).
        main_sig_out = self.root / "gate-main-sigterm"
        main_sig_pid = self.root / "main-sig-child.pid"
        main_sig_tmp = self.root / "main-sig-child.pid.tmp"
        repo_root_early = str(Path(__file__).resolve().parents[2])
        main_sig_child = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"open({str(main_sig_tmp)!r}, 'w').write(str(os.getpid()))\n"
            f"os.replace({str(main_sig_tmp)!r}, {str(main_sig_pid)!r})\n"
            "time.sleep(30)\n"
        )
        main_sig_driver = (
            "import os, pathlib, sys\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
            "real_ra = mod.run_adapter\n"
            f"child_cmd = [sys.executable, '-c', {main_sig_child!r}]\n"
            "mod.run_adapter = lambda cmd, cwd, env, log, timeout, defer_signal=False, cancel_state=None: "
            "real_ra(child_cmd, cwd, None, log, 30, grace_seconds=0.3, defer_signal=defer_signal, cancel_state=cancel_state)\n"
            f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(main_sig_out)!r}, '--timeout', '30']))\n"
        )
        main_sig_proc = subprocess.Popen([sys.executable, "-c", main_sig_driver])
        ms_dl = time.monotonic() + 5.0
        while not main_sig_pid.exists() and time.monotonic() < ms_dl:
            time.sleep(0.02)
        self.assertTrue(main_sig_pid.exists(), "main() SIGTERM child did not start")
        main_sig_child_pid = int(main_sig_pid.read_text())
        main_sig_proc.send_signal(signal.SIGTERM)
        self.assertEqual(main_sig_proc.wait(timeout=10), -signal.SIGTERM)
        with self.assertRaises(ProcessLookupError):
            os.kill(main_sig_child_pid, 0)
        ms_dirs = list(main_sig_out.glob("gate-*"))
        self.assertEqual(len(ms_dirs), 1)
        self.assertEqual((ms_dirs[0] / "adapter.status").read_text(), f"signal-{int(signal.SIGTERM)}\n")
        self.assertEqual((ms_dirs[0] / "status").read_text(), f"{128 + int(signal.SIGTERM)}\n")
        self.assertTrue((ms_dirs[0] / "elapsed-seconds").is_file())
        self.assertTrue((ms_dirs[0] / "artifacts.sha256.json").is_file())
        manifest = json.loads((ms_dirs[0] / "artifacts.sha256.json").read_text())
        self.assertIn("adapter.status", manifest)
        self.assertIn("status", manifest)

        # Second SIGTERM delivered during main() artifact hashing must NOT interrupt finalization.
        main_sig2_out = self.root / "gate-main-sigterm-twice"
        main_sig2_pid = self.root / "main-sig2-child.pid"
        main_sig2_tmp = self.root / "main-sig2-child.pid.tmp"
        main_sig2_child = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"open({str(main_sig2_tmp)!r}, 'w').write(str(os.getpid()))\n"
            f"os.replace({str(main_sig2_tmp)!r}, {str(main_sig2_pid)!r})\n"
            "time.sleep(30)\n"
        )
        main_sig2_driver = (
            "import os, pathlib, signal, sys\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
            "real_ra = mod.run_adapter\n"
            f"child_cmd = [sys.executable, '-c', {main_sig2_child!r}]\n"
            "mod.run_adapter = lambda cmd, cwd, env, log, timeout, defer_signal=False, cancel_state=None: "
            "real_ra(child_cmd, cwd, None, log, 30, grace_seconds=0.3, defer_signal=defer_signal, cancel_state=cancel_state)\n"
            "real_sha = mod.sha256\n"
            "sent_second = [False]\n"
            "def wrapped_sha(path):\n"
            "    if not sent_second[0] and pathlib.Path(path).name == 'adapter.log':\n"
            "        sent_second[0] = True\n"
            "        signal.raise_signal(signal.SIGTERM)\n"
            "    return real_sha(path)\n"
            "mod.sha256 = wrapped_sha\n"
            f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(main_sig2_out)!r}, '--timeout', '30']))\n"
        )
        main_sig2_proc = subprocess.Popen([sys.executable, "-c", main_sig2_driver])
        ms2_dl = time.monotonic() + 5.0
        while not main_sig2_pid.exists() and time.monotonic() < ms2_dl:
            time.sleep(0.02)
        self.assertTrue(main_sig2_pid.exists(), "main() second-SIGTERM child did not start")
        main_sig2_proc.send_signal(signal.SIGTERM)
        self.assertEqual(main_sig2_proc.wait(timeout=10), -signal.SIGTERM)
        ms2_dirs = list(main_sig2_out.glob("gate-*"))
        self.assertEqual(len(ms2_dirs), 1)
        self.assertEqual((ms2_dirs[0] / "adapter.status").read_text(), f"signal-{int(signal.SIGTERM)}\n")
        self.assertEqual((ms2_dirs[0] / "status").read_text(), f"{128 + int(signal.SIGTERM)}\n")
        self.assertTrue((ms2_dirs[0] / "artifacts.sha256.json").is_file())
        manifest2 = json.loads((ms2_dirs[0] / "artifacts.sha256.json").read_text())
        self.assertIn("adapter.log", manifest2)
        self.assertIn("status", manifest2)

        # SIGTERM arriving during a failing subprocess.Popen() must still record signal-15 and propagate SIGTERM.
        spawn_sig_out = self.root / "gate-spawn-sigterm"
        spawn_sig_driver = (
            "import signal, sys\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
            "def failing_popen(*args, **kwargs):\n"
            "    signal.raise_signal(signal.SIGTERM)\n"
            "    raise OSError('spawn failure')\n"
            "mod.subprocess.Popen = failing_popen\n"
            f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(spawn_sig_out)!r}, '--timeout', '30']))\n"
        )
        spawn_sig_proc = subprocess.Popen([sys.executable, "-c", spawn_sig_driver])
        self.assertEqual(spawn_sig_proc.wait(timeout=10), -signal.SIGTERM)
        sp_dirs = list(spawn_sig_out.glob("gate-*"))
        self.assertEqual(len(sp_dirs), 1)
        self.assertEqual((sp_dirs[0] / "adapter.status").read_text(), f"signal-{int(signal.SIGTERM)}\n")
        self.assertEqual((sp_dirs[0] / "status").read_text(), f"{128 + int(signal.SIGTERM)}\n")
        self.assertTrue((sp_dirs[0] / "artifacts.sha256.json").is_file())

        # SIGTERM arriving during check_guest_evidence() must NOT publish status=0 / PASS.
        verif_sig_out = self.root / "gate-verif-sigterm"
        verif_sig_driver = (
            "import pathlib, signal, sys\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
            "mod.run_adapter = lambda cmd, cwd, env, log, timeout, **kw: (pathlib.Path(log).write_text(''), 0)[1]\n"
            "mod.linux_reference = lambda: {'version': 'test'}\n"
            "def interrupted_check(*a, **kw):\n"
            "    signal.raise_signal(signal.SIGTERM)\n"
            "mod.check_guest_evidence = interrupted_check\n"
            f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(verif_sig_out)!r}, '--timeout', '30']))\n"
        )
        verif_sig_proc = subprocess.Popen(
            [sys.executable, "-u", "-c", verif_sig_driver], stdout=subprocess.PIPE, text=True
        )
        verif_stdout, _ = verif_sig_proc.communicate(timeout=10)
        self.assertEqual(verif_sig_proc.returncode, -signal.SIGTERM)
        self.assertIn("QEMU-FUZZ-GATE FAIL:", verif_stdout)
        self.assertNotIn("QEMU-FUZZ-GATE PASS", verif_stdout)
        vs_dirs = list(verif_sig_out.glob("gate-*"))
        self.assertEqual(len(vs_dirs), 1)
        self.assertEqual((vs_dirs[0] / "status").read_text(), f"{128 + int(signal.SIGTERM)}\n")
        self.assertTrue((vs_dirs[0] / "artifacts.sha256.json").is_file())

        # SIGTERM arriving during finalization (hashing adapter.log or writing artifacts.sha256.json)
        # must NOT print PASS and must leave status=143 matching its manifest hash.
        for fin_case in ("hash_adapter_log", "write_manifest"):
            with self.subTest(finalization_sigterm=fin_case):
                fin_sig_out = self.root / f"gate-fin-{fin_case}"
                hook = (
                    "real_sha = mod.sha256\n"
                    "sent = [False]\n"
                    "def trig_sha(path):\n"
                    "    if not sent[0] and pathlib.Path(path).name == 'adapter.log':\n"
                    "        sent[0] = True\n"
                    "        signal.raise_signal(signal.SIGTERM)\n"
                    "    return real_sha(path)\n"
                    "mod.sha256 = trig_sha\n"
                    if fin_case == "hash_adapter_log"
                    else (
                        "real_write = pathlib.Path.write_text\n"
                        "sent = [False]\n"
                        "def trig_write(self_p, *a, **kw):\n"
                        "    if not sent[0] and self_p.name == 'artifacts.sha256.json':\n"
                        "        sent[0] = True\n"
                        "        signal.raise_signal(signal.SIGTERM)\n"
                        "    return real_write(self_p, *a, **kw)\n"
                        "pathlib.Path.write_text = trig_write\n"
                    )
                )
                fin_driver = (
                    "import pathlib, signal, sys\n"
                    f"sys.path.insert(0, {repo_root_early!r})\n"
                    "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
                    "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
                    "mod.run_adapter = lambda cmd, cwd, env, log, timeout, **kw: (pathlib.Path(log).write_text(''), 0)[1]\n"
                    "mod.linux_reference = lambda: {'version': 'test'}\n"
                    "mod.check_guest_evidence = lambda *a, **kw: None\n"
                    + hook
                    + f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(fin_sig_out)!r}, '--timeout', '30']))\n"
                )
                fin_proc = subprocess.Popen(
                    [sys.executable, "-u", "-c", fin_driver], stdout=subprocess.PIPE, text=True
                )
                fin_stdout, _ = fin_proc.communicate(timeout=10)
                self.assertEqual(fin_proc.returncode, -signal.SIGTERM)
                self.assertNotIn("QEMU-FUZZ-GATE PASS", fin_stdout)
                self.assertIn("QEMU-FUZZ-GATE ARTIFACTS:", fin_stdout)
                f_dirs = list(fin_sig_out.glob("gate-*"))
                self.assertEqual(len(f_dirs), 1)
                expected_status = f"{128 + int(signal.SIGTERM)}\n"
                self.assertEqual((f_dirs[0] / "status").read_text(), expected_status)
                manifest = json.loads((f_dirs[0] / "artifacts.sha256.json").read_text())
                self.assertEqual(
                    manifest["status"],
                    hashlib.sha256(expected_status.encode()).hexdigest(),
                )

        # SIGTERM arriving between post-spawn check and proc.wait() must interrupt promptly,
        # not block for the full adapter timeout.
        post_spawn_log = self.root / "post-spawn-sig.log"
        post_spawn_driver = (
            "import linecache, pathlib, signal, sys, time\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "fired = [False]\n"
            "def trace(frame, event, arg):\n"
            "    if not fired[0] and event == 'line' and frame.f_code is mod.run_adapter.__code__:\n"
            "        line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()\n"
            "        if line == 'returncode = proc.wait(timeout=timeout_seconds)':\n"
            "            fired[0] = True\n"
            "            signal.raise_signal(signal.SIGTERM)\n"
            "    return trace\n"
            "sys.settrace(trace)\n"
            "t0 = time.monotonic()\n"
            f"mod.run_adapter([sys.executable, '-c', 'import time; time.sleep(5)'], '.', None, pathlib.Path({str(post_spawn_log)!r}), 2.0, grace_seconds=0.2)\n"
        )
        t0 = time.monotonic()
        ps_proc = subprocess.run([sys.executable, "-u", "-c", post_spawn_driver], timeout=5)
        elapsed_ps = time.monotonic() - t0
        self.assertEqual(ps_proc.returncode, -signal.SIGTERM)
        self.assertLess(elapsed_ps, 1.0)

        # Finalization OSError after SIGTERM must STILL propagate SIGTERM (exit -15, not exit 1).
        finerr_sig_out = self.root / "gate-finerr-sigterm"
        finerr_sig_driver = (
            "import pathlib, signal, sys\n"
            f"sys.path.insert(0, {repo_root_early!r})\n"
            "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
            "mod.source_identity = lambda *a, **kw: {'revision': 'deadbeef'}\n"
            "def sig_popen(*args, **kwargs):\n"
            "    signal.raise_signal(signal.SIGTERM)\n"
            "    raise OSError('spawn aborted')\n"
            "mod.subprocess.Popen = sig_popen\n"
            "real_sha = mod.sha256\n"
            "def bad_sha(path):\n"
            "    if pathlib.Path(path).name == 'adapter.log':\n"
            "        raise OSError('read error')\n"
            "    return real_sha(path)\n"
            "mod.sha256 = bad_sha\n"
            f"raise SystemExit(mod.main(['--kernel', {str(fake_esp / 'kernel.elf')!r}, '--artifacts', {str(finerr_sig_out)!r}, '--timeout', '30']))\n"
        )
        finerr_sig_proc = subprocess.Popen(
            [sys.executable, "-c", finerr_sig_driver], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.assertEqual(finerr_sig_proc.wait(timeout=10), -signal.SIGTERM)
        fe_dirs = list(finerr_sig_out.glob("gate-*"))
        self.assertEqual(len(fe_dirs), 1)
        self.assertEqual((fe_dirs[0] / "status").read_text(), f"{128 + int(signal.SIGTERM)}\n")

        # Synchronized external SIGTERM regressions:
        # 1. Ordinary SIGTERM
        # 2. Repeated SIGTERM delivered explicitly during cleanup
        # 3. SIGTERM delivered explicitly during timeout cleanup (timeout armed only after child readiness)
        # 4. SIGTERM delivered during initial `finally` liveness inspection (`_pgrp_alive`)
        # 5. SIGTERM delivered during descendant cleanup after leader exits 0
        repo_root = str(Path(__file__).resolve().parents[2])
        for mode, gate_timeout, send_twice, leader_exits_ok, sig_on_inspect, sync_timeout in (
            ("single_sigterm", 30, False, False, False, False),
            ("repeated_sigterm_during_cleanup", 30, True, False, False, False),
            ("sigterm_during_timeout_cleanup", 10, False, False, False, True),
            ("sigterm_during_finally_inspection", 30, False, True, True, False),
            ("sigterm_during_successful_leader_cleanup", 30, False, True, False, False),
        ):
            with self.subTest(mode=mode):
                child_pid_file = self.root / f"{mode}-child.pid"
                child_pid_tmp = self.root / f"{mode}-child.pid.tmp"
                cleanup_marker = self.root / f"{mode}-cleanup-entered"
                inspect_marker = self.root / f"{mode}-inspect-sigterm-sent"
                if leader_exits_ok:
                    desc_code = (
                        "import os, signal, time\n"
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        f"open({str(child_pid_tmp)!r}, 'w').write(str(os.getpid()))\n"
                        f"os.replace({str(child_pid_tmp)!r}, {str(child_pid_file)!r})\n"
                        "time.sleep(30)\n"
                    )
                    child_code = (
                        "import os, subprocess, sys, time\n"
                        f"subprocess.Popen([sys.executable, '-c', {desc_code!r}])\n"
                        "deadline = time.monotonic() + 5.0\n"
                        f"while not os.path.exists({str(child_pid_file)!r}) and time.monotonic() < deadline:\n"
                        "    time.sleep(0.01)\n"
                        "sys.exit(0)\n"
                    )
                else:
                    child_code = (
                        "import os, signal, time\n"
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        f"open({str(child_pid_tmp)!r}, 'w').write(str(os.getpid()))\n"
                        f"os.replace({str(child_pid_tmp)!r}, {str(child_pid_file)!r})\n"
                        "time.sleep(30)\n"
                    )
                gate_script = (
                    "import os, pathlib, signal, subprocess, sys, time\n"
                    f"sys.path.insert(0, {repo_root!r})\n"
                    "import scripts.gates.qemu.qemu_fuzz_smoke as mod\n"
                    + (
                        "real_popen = mod.subprocess.Popen\n"
                        "class SyncedTimeoutPopen(real_popen):\n"
                        "    def wait(self, timeout=None):\n"
                        "        if timeout is not None:\n"
                        "            dl = time.monotonic() + 5.0\n"
                        f"            while not os.path.exists({str(child_pid_file)!r}) and time.monotonic() < dl:\n"
                        "                time.sleep(0.01)\n"
                        "            return super().wait(timeout=0.1)\n"
                        "        return super().wait(timeout=None)\n"
                        "mod.subprocess.Popen = SyncedTimeoutPopen\n"
                        if sync_timeout
                        else ""
                    )
                    + "real_term = mod._terminate_process_group\n"
                    "def wrapped_term(proc, grace_seconds=5.0):\n"
                    f"    pathlib.Path({str(cleanup_marker)!r}).write_text('1')\n"
                    "    return real_term(proc, grace_seconds=grace_seconds)\n"
                    "mod._terminate_process_group = wrapped_term\n"
                    + (
                        "real_alive = mod._pgrp_alive\n"
                        "sent = [False]\n"
                        "def wrapped_alive(pgid):\n"
                        "    if not sent[0]:\n"
                        "        sent[0] = True\n"
                        f"        assert not pathlib.Path({str(cleanup_marker)!r}).exists()\n"
                        f"        pathlib.Path({str(inspect_marker)!r}).write_text('1')\n"
                        "        os.kill(os.getpid(), signal.SIGTERM)\n"
                        "    return real_alive(pgid)\n"
                        "mod._pgrp_alive = wrapped_alive\n"
                        if sig_on_inspect
                        else ""
                    )
                    + f"child_cmd = [sys.executable, '-c', {child_code!r}]\n"
                    + f"mod.run_adapter(child_cmd, pathlib.Path({str(self.root)!r}), None, pathlib.Path({str(self.root / (mode + '.log'))!r}), timeout_seconds={gate_timeout!r}, grace_seconds=0.5)\n"
                )
                gate_proc = subprocess.Popen([sys.executable, "-c", gate_script])
                deadline = time.monotonic() + 5.0
                while not child_pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(child_pid_file.exists(), f"{mode}: child did not start in time")
                adapter_pid = int(child_pid_file.read_text())

                if mode == "single_sigterm":
                    self.assertIsNone(gate_proc.poll())
                    gate_proc.send_signal(signal.SIGTERM)
                elif mode == "repeated_sigterm_during_cleanup":
                    self.assertIsNone(gate_proc.poll())
                    gate_proc.send_signal(signal.SIGTERM)
                    cdl = time.monotonic() + 5.0
                    while not cleanup_marker.exists() and time.monotonic() < cdl:
                        time.sleep(0.01)
                    self.assertTrue(cleanup_marker.exists(), f"{mode}: did not enter cleanup")
                    self.assertIsNone(gate_proc.poll(), f"{mode}: gate exited before second SIGTERM")
                    gate_proc.send_signal(signal.SIGTERM)
                elif mode in ("sigterm_during_timeout_cleanup", "sigterm_during_successful_leader_cleanup"):
                    cdl = time.monotonic() + 5.0
                    while not cleanup_marker.exists() and time.monotonic() < cdl:
                        time.sleep(0.01)
                    self.assertTrue(cleanup_marker.exists(), f"{mode}: did not enter cleanup")
                    self.assertIsNone(gate_proc.poll(), f"{mode}: gate exited before SIGTERM")
                    gate_proc.send_signal(signal.SIGTERM)
                # For sigterm_during_finally_inspection, SIGTERM is self-sent inside wrapped_alive.

                began_wait = time.monotonic()
                rc = gate_proc.wait(timeout=5)
                elapsed = time.monotonic() - began_wait
                self.assertEqual(rc, -signal.SIGTERM, f"{mode}: expected -SIGTERM, got {rc}")
                if sig_on_inspect:
                    self.assertTrue(
                        inspect_marker.exists(),
                        f"{mode}: SIGTERM was not delivered during initial finally _pgrp_alive inspection",
                    )
                    self.assertTrue(
                        cleanup_marker.exists(),
                        f"{mode}: teardown did not run after inspection-time SIGTERM",
                    )
                # Fast post-SIGKILL leader reaping must not stall for the full 5s kill window.
                self.assertLess(elapsed, 3.0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(adapter_pid, 0)

    def test_rejects_malformed_markers_impossible_counts_ordering_and_receipt_shapes(self):
        # Unknown/truncated adapter markers, malformed launch records, and out-of-order streams must fail.
        output_lines = self.output.splitlines(keepends=True)
        launches_only = [l for l in output_lines if l.startswith("NILIX_SYZ_QEMU_STARTED")]
        markers_only = [l for l in output_lines if l.startswith("QEMU-FUZZ-")]
        swapped_markers = self.output.replace(
            "QEMU-FUZZ-SEED PASS name=getpid occupied=1\n", "__TMP__"
        ).replace(
            "QEMU-FUZZ-SEED PASS name=uname occupied=1\n",
            "QEMU-FUZZ-SEED PASS name=getpid occupied=1\n",
        ).replace(
            "__TMP__", "QEMU-FUZZ-SEED PASS name=uname occupied=1\n"
        )
        for bad_output in (
            self.output + "QEMU-FUZZ-UNKNOWN PASS name=foo occupied=0\n",
            self.output + "QEMU-FUZZ-WORKFLO PASS name=getcwd_recovery occupied=0\n",
            self.output + "NILIX_SYZ_QEMU_STARTED pid=bad artifacts=/tmp/x\n",
            self.output + "NILIX_SYZ_QEMU_STARTE pid=2 artifacts=/tmp/x\n",
            self.output + "NILIX_SYZ_QEMU_STARTEDX pid=2 artifacts=/tmp/x\n",
            "QEMU-FUZZ-SMOKE PASS seeds=4\n" + self.output.replace("QEMU-FUZZ-SMOKE PASS seeds=4\n", ""),
            "".join(markers_only) + "".join(launches_only),
            swapped_markers,
        ):
            with self.subTest(bad_output=bad_output[:80]), self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, bad_output)

        # Empty, truncated, wrong-magic, or tag-mismatched result binary must fail.
        bin2 = self.root / "nilix-syz-v2-2/syz-result.host.bin"
        orig_bin2 = bin2.read_bytes()
        try:
            for bad_bin in (
                b"",
                orig_bin2[:-1],
                b"BADMAGIC" + orig_bin2[8:],
                orig_bin2[:-32] + b"\x00" * 32,
            ):
                bin2.write_bytes(bad_bin)
                with self.subTest(bad_bin_len=len(bad_bin)), self.assertRaises(RuntimeError):
                    check_guest_evidence(self.root, self.output)
        finally:
            bin2.write_bytes(orig_bin2)

        # Missing or wrong retained program.json must fail closed with explicit reason.
        prog2 = self.root / "nilix-syz-v2-2/program.json"
        orig_prog2 = prog2.read_text()
        try:
            prog2.unlink()
            with self.assertRaisesRegex(RuntimeError, "missing retained syscall program artifact"):
                check_guest_evidence(self.root, self.output)
            wrong_caps = {
                "syscalls": [
                    {"number": 79, "args": [{"Output": {"capacity": cap}}, {"Immediate": cap}]}
                    for cap in (1, 2, 1, 2)
                ]
            }
            for bad_prog in (
                wrong_caps,
                {
                    "syscalls": [
                        {"number": 79, "args": [{"Output": {"capacity": True if cap == 1 else cap}}, {"Immediate": cap}]}
                        for cap in (1, 4096, 1, 4096)
                    ]
                },
                {
                    "syscalls": [
                        {"number": 79, "args": [{"Output": {"capacity": cap}}, {"Immediate": True if cap == 1 else cap}]}
                        for cap in (1, 4096, 1, 4096)
                    ]
                },
                {
                    "syscalls": [
                        {"number": 79.0, "args": [{"Output": {"capacity": cap}}, {"Immediate": cap}]}
                        for cap in (1, 4096, 1, 4096)
                    ]
                },
            ):
                prog2.write_text(json.dumps(bad_prog))
                with self.subTest(bad_prog=str(bad_prog)[:80]), self.assertRaisesRegex(
                    RuntimeError, "retained syscall program mismatch"
                ):
                    check_guest_evidence(self.root, self.output)
        finally:
            prog2.write_text(orig_prog2)

        # Duplicate cross-run identities or non-increasing sequences (with fully consistent binaries)
        # must be rejected for the exact cross-run invariant reason.
        try:
            self._rewrite_run_evidence(1, run_id=f"{'a' * 31}0")
            with self.assertRaisesRegex(RuntimeError, "duplicate run identity across runs"):
                check_guest_evidence(self.root, self.output)
            self._rewrite_run_evidence(1, seq_hex="0000000000000000")
            with self.assertRaisesRegex(RuntimeError, "non-increasing sequence number across runs"):
                check_guest_evidence(self.root, self.output)
        finally:
            self._rewrite_run_evidence(1)

        # Malformed or oversized QEMU_FUZZ_ADAPTER_TIMEOUT must not break --timeout override
        # or --help, and must fail cleanly via argparse / run_adapter bounds checks.
        with patch.dict(os.environ, {"QEMU_FUZZ_ADAPTER_TIMEOUT": "bad"}, clear=False):
            parsed = parse_args(["--timeout", "3900"])
            self.assertEqual(parsed.timeout, 3900)
            with self.assertRaises(SystemExit) as help_ctx:
                parse_args(["--timeout", "3900", "--help"])
            self.assertEqual(help_ctx.exception.code, 0)
            with self.assertRaises(SystemExit) as bad_ctx:
                parse_args([])
            self.assertEqual(bad_ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as huge_ctx:
            parse_args(["--timeout", "9" * 310])
        self.assertEqual(huge_ctx.exception.code, 2)
        with self.assertRaises(ValueError):
            run_adapter(["true"], self.root, None, self.root / "bad-timeout.log", int("9" * 310))

        # Smoke subprocess environment must strip conflicting campaign retention variable.
        env = build_adapter_env(
            Path("/tmp/k.elf"),
            Path("/tmp/guests"),
            base_env={"PATH": "/usr/bin", "NILIX_FUZZ_FAILURE_ARTIFACTS": "/tmp/campaign"},
        )
        self.assertNotIn("NILIX_FUZZ_FAILURE_ARTIFACTS", env)
        self.assertEqual(env["NILIX_FUZZ_ARTIFACTS"], "/tmp/guests")
        self.assertEqual(env["NILIX_FUZZ_KERNEL"], "/tmp/k.elf")

        # Matching occupancy > 32768 (4 KiB bitmap cap) or zero-padded decimals must fail.
        wf_marker = "QEMU-FUZZ-WORKFLOW PASS name=getcwd_recovery occupied=0\n"
        wf_log = self.root / "nilix-syz-v2-2/serial.log"
        wf_orig = wf_log.read_text()
        try:
            wf_log.write_text(wf_orig.replace("slots=0", "slots=32769"))
            with self.assertRaises(RuntimeError):
                check_guest_evidence(
                    self.root,
                    self.output.replace(wf_marker, wf_marker.replace("occupied=0", "occupied=32769")),
                )
            wf_log.write_text(wf_orig.replace("slots=0", "slots=000"))
            with self.assertRaises(RuntimeError):
                check_guest_evidence(
                    self.root,
                    self.output.replace(wf_marker, wf_marker.replace("occupied=0", "occupied=00")),
                )
        finally:
            wf_log.write_text(wf_orig)

        # Serial PASS preceding BEGIN, truncated PASS/PAS, or malformed hex run identity must fail.
        log0 = self.root / "nilix-syz-v2-0/serial.log"
        orig0 = log0.read_text()
        receipt_path = self.root / "nilix-syz-v2-0/authenticated-returns.json"
        orig_receipt = receipt_path.read_text()
        lines = orig0.splitlines(keepends=True)
        try:
            log0.write_text(lines[1] + lines[0] + lines[2])
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
            log0.write_text(orig0 + "NILIX_SYZ_V2_PASS truncated\n")
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
            log0.write_text(orig0 + "NILIX_SYZ_V2_PAS truncated\n")
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
            log0.write_text(orig0.replace(f"{'a' * 31}0", "wrong"))
            receipt_path.write_text(orig_receipt.replace(f"{'a' * 31}0", "wrong"))
            with self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
        finally:
            log0.write_text(orig0)
            receipt_path.write_text(orig_receipt)

        # Non-object, missing-field, or duplicate-key JSON receipts must raise controlled RuntimeError.
        try:
            for bad_json in (
                "[]",
                "null",
                '"scalar"',
                '{"returns": [42, 42]}',
                f'{{"sequence": "{"0" * 16}", "run": "{"a" * 31}0", "program": "{"b" * 63}0", "returns": [0, 0], "returns": [42, 42]}}',
                f'{{"sequence": "{"0" * 16}", "sequence": "{"0" * 16}", "run": "{"a" * 31}0", "program": "{"b" * 63}0", "returns": [42, 42]}}',
            ):
                receipt_path.write_text(bad_json)
                with self.subTest(bad_json=bad_json[:80]), self.assertRaises(RuntimeError):
                    check_guest_evidence(self.root, self.output)
        finally:
            receipt_path.write_text(orig_receipt)

    def test_zero_coverage_distribution_cannot_pass_when_mismatched(self):
        missing = self.output.replace(
            "QEMU-FUZZ-ZERO-SMOKE PASS name=sched_yield occupied=0\n", ""
        )
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, missing)

        path = self.root / "nilix-syz-v2-3/serial.log"
        path.write_text(path.read_text().replace("slots=0", "slots=1"))
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)

    def test_wrong_guest_identity_cannot_pass(self):
        path = self.root / "nilix-syz-v2-1/serial.log"
        path.write_text(path.read_text().replace("PASS seq=0000000000000001", "PASS seq=0000000000000002"))
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)

    def test_panic_after_pass_cannot_pass(self):
        path = self.root / "nilix-syz-v2-1/serial.log"
        path.write_text(path.read_text() + "KERNEL PANIC\n")
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)

    def test_missing_or_conflicting_ci_exit_cannot_pass(self):
        path = self.root / "nilix-syz-v2-1/serial.log"
        original = path.read_text()
        clean = "CI-EXIT pid=1 code=0 stage=teardown-complete\n"
        for label, mutated in [
            ("missing", original.replace(clean, "")),
            ("unterminated", original.replace(clean, clean.rstrip("\n"))),
            ("conflicting_unterminated_nonzero", original + "CI-EXIT pid=1 code=7 stage=teardown-complete"),
            ("conflicting_truncated", original + "CI-EXIT"),
            ("duplicate_clean", original + clean),
            ("precedes_pass", clean + original.replace(clean, "")),
        ]:
            path.write_text(mutated)
            try:
                with self.subTest(case=label), self.assertRaises(RuntimeError):
                    check_guest_evidence(self.root, self.output)
            finally:
                path.write_text(original)
        # Standalone CR at EOF (truncated CRLF) must NOT satisfy the `\r?\n` teardown terminator.
        orig_bytes = path.read_bytes()
        path.write_bytes(orig_bytes[:-1] + b"\r")
        try:
            with self.subTest(case="bare_cr_terminator"), self.assertRaises(RuntimeError):
                check_guest_evidence(self.root, self.output)
        finally:
            path.write_bytes(orig_bytes)
        # Valid CRLF adapter stream must be accepted, while bare CR in adapter stream must fail.
        check_guest_evidence(self.root, self.output.replace("\n", "\r\n"))
        with self.subTest(case="adapter_bare_cr"), self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output.replace("\n", "\r"))

    def test_missing_result_cannot_pass(self):
        (self.root / "nilix-syz-v2-1/syz-result.host.bin").unlink()
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)

    def test_changed_disk_cannot_pass(self):
        (self.root / "nilix-syz-v2-1/syz-disk.img").write_bytes(b"changed after extraction")
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)

    def test_extraction_cannot_mutate_disk(self):
        path = self.root / "nilix-syz-v2-1/extraction-disk.sha256"
        after = sha256(path.parent / "syz-disk.img")
        path.write_text(f"before={'0' * 64}\nafter={after}\n")
        with self.assertRaises(RuntimeError):
            check_guest_evidence(self.root, self.output)


@unittest.skipUnless(shutil.which("git"), "needs git")
class SourceIdentitySubmoduleTests(unittest.TestCase):
    def test_source_identity_hashes_checked_out_submodule_files(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sub = base / "sub-origin"
            parent = base / "parent"
            sub.mkdir()
            parent.mkdir()
            git_env = {"GIT_CONFIG_NOSYSTEM": "1"}
            for repo, fname, content in ((sub, "executor.rs", "v1\n"), (parent, "root.rs", "main\n")):
                subprocess.run(["git", "init", "-q", str(repo)], check=True)
                (repo / fname).write_text(content)
                subprocess.run(["git", "-C", str(repo), "add", fname], check=True)
                subprocess.run(
                    ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
                    check=True,
                )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(parent),
                    "-c",
                    "protocol.file.allow=always",
                    "submodule",
                    "add",
                    "-q",
                    str(sub),
                    "userspace",
                ],
                check=True,
                env={**git_env, "PATH": shutil.which("git").rsplit("/", 1)[0] + ":/usr/bin:/bin"},
            )
            subprocess.run(
                ["git", "-C", str(parent), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "add sub"],
                check=True,
            )

            ident1 = source_identity(parent.resolve(), None, None)
            self.assertIn("userspace/executor.rs", ident1["files"])
            (parent / "userspace/executor.rs").write_text("v2-edited\n")
            ident2 = source_identity(parent.resolve(), None, None)
            self.assertNotEqual(
                ident1["files"]["userspace/executor.rs"],
                ident2["files"]["userspace/executor.rs"],
            )

            # Directory symlinks to other git repos or self must NOT be recursed into.
            foreign = base / "foreign"
            foreign.mkdir()
            subprocess.run(["git", "init", "-q", str(foreign)], check=True)
            (foreign / "secret.txt").write_text("secret\n")
            subprocess.run(["git", "-C", str(foreign), "add", "secret.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(foreign), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
                check=True,
            )
            (parent / "link-foreign").symlink_to(foreign)
            (parent / "link-self").symlink_to(parent)
            ident3 = source_identity(parent.resolve(), None, None)
            self.assertFalse(any(k.startswith("link-foreign/") for k in ident3["files"]))
            self.assertFalse(any(k.startswith("link-self/") for k in ident3["files"]))


if __name__ == "__main__":
    unittest.main()
