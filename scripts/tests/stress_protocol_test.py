#!/usr/bin/env python3
"""Adversarial self-tests for the stress protocol gate."""

from __future__ import annotations

import argparse
import dataclasses
import os
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

# scripts/tests/<this file>: parents[2] is the repository root that holds
# the `scripts` package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.gates.stress import stress_protocol as protocol  # noqa: E402


CHECKSUM_A = "0123456789abcdef"
CHECKSUM_B = "fedcba9876543210"


def make_config(profile: str, **overrides: int) -> protocol.StressConfig:
    values = {name: 0 for name in protocol.KNOB_NAMES}
    values.update(protocol.DEFAULT_KNOBS[profile])
    values.update(overrides)
    config = protocol.StressConfig(
        profile=protocol.PROFILE_IDS[profile],
        flags=protocol.DEFAULT_FLAGS[profile],
        run_id=0x1020304050607080,
        seed=0x8877665544332211,
        knobs=protocol.StressKnobs(**values),
    )
    return protocol.StressConfig.from_bytes(config.to_bytes())


def begin(config: protocol.StressConfig) -> str:
    return (
        f"NILIX_STRESS_V2_BEGIN run={config.run_hex} profile={config.profile_name} "
        f"config_sha256={config.digest_hex} vcpus={config.knobs.vcpus} "
        f"workers={config.knobs.workers}"
    )


def ready(config: protocol.StressConfig, mode: str) -> str:
    return f"NILIX_STRESS_V2_READY run={config.run_hex} profile={config.profile_name} mode={mode}"


def summary() -> str:
    return "=== Test Summary: 42 passed, 0 deferred (hardware unavailable), 0 failed ==="


def smp_round(config: protocol.StressConfig, sequence: int, checksum: str) -> str:
    expected = config.knobs.workers * config.knobs.contention_iterations
    mask = (1 << config.knobs.workers) - 1
    return (
        f"NILIX_STRESS_V2_SMP run={config.run_hex} seq={sequence} "
        f"workers={config.knobs.workers} iterations={config.knobs.contention_iterations} "
        f"counter={expected} expected={expected} spins=7 done_mask={mask:016x} "
        f"checksum={checksum}"
    )


def common_pass(config: protocol.StressConfig, ops: int, checksum: str) -> str:
    return (
        f"NILIX_STRESS_V2_PASS run={config.run_hex} profile={config.profile_name} "
        f"cycles=1 ops={ops} checksum={checksum}"
    )


def heartbeat(
    config: protocol.StressConfig, sequence: int, ops: int, checksum: str
) -> str:
    return (
        f"NILIX_STRESS_V2_HEARTBEAT run={config.run_hex} profile={config.profile_name} "
        f"seq={sequence} cycles={sequence * config.knobs.rounds_per_heartbeat} "
        f"ops={ops} checksum={checksum}"
    )


def write_log(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join([summary(), *lines]) + "\n", encoding="utf-8")


def write_events(path: Path, lines: list[tuple[int, str]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for timestamp, line in lines:
            stream.write(json.dumps({"time_ns": timestamp, "line": line}) + "\n")


def make_ext3_image(path: Path, *, recover: bool, zero_intent: bool, start: int) -> None:
    block_size = 4096
    image = bytearray(16 * block_size)
    superblock = memoryview(image)[1024:2048]
    struct.pack_into("<H", superblock, 56, 0xEF53)
    struct.pack_into("<I", superblock, 24, 2)
    struct.pack_into("<I", superblock, 40, 128)
    struct.pack_into("<I", superblock, 76, 1)
    struct.pack_into("<H", superblock, 88, 256)
    struct.pack_into("<I", superblock, 92, protocol.EXT3_FEATURE_COMPAT_HAS_JOURNAL)
    struct.pack_into(
        "<I",
        superblock,
        96,
        protocol.EXT3_FEATURE_INCOMPAT_RECOVER if recover else 0,
    )
    superblock[104:120] = bytes.fromhex("00112233445566778899aabbccddeeff")
    struct.pack_into("<I", superblock, 224, 8)
    struct.pack_into("<H", superblock, 254, 32)
    struct.pack_into("<I", image, block_size + 8, 2)
    journal_inode_offset = 2 * block_size + 7 * 256
    struct.pack_into("<I", image, journal_inode_offset + 40, 10)
    journal_offset = 10 * block_size
    struct.pack_into(">I", image, journal_offset, protocol.JBD2_MAGIC)
    struct.pack_into(">I", image, journal_offset + 4, protocol.JBD2_SUPERBLOCK_V2)
    struct.pack_into(">I", image, journal_offset + 12, block_size)
    struct.pack_into(">I", image, journal_offset + 28, start)
    features = protocol.JBD2_FEATURE_INCOMPAT_ZERO_INTENT if zero_intent else 0
    struct.pack_into(">I", image, journal_offset + 40, features)
    path.write_bytes(image)


class ThreadAccountingTests(unittest.TestCase):
    @unittest.skipUnless(Path("/proc/self/task").is_dir(), "requires Linux task accounting")
    def test_busy_worker_does_not_credit_the_idle_observer(self) -> None:
        ready = threading.Event()
        start = threading.Event()
        finished = threading.Event()
        release = threading.Event()
        worker_id: list[int] = []

        def busy_worker() -> None:
            worker_id.append(threading.get_native_id())
            ready.set()
            if not start.wait(10):
                return
            deadline = time.thread_time() + 0.25
            while time.thread_time() < deadline:
                pass
            finished.set()
            release.wait(10)

        worker = threading.Thread(target=busy_worker, daemon=True)
        worker.start()
        try:
            self.assertTrue(ready.wait(10))
            observer_id = threading.get_native_id()
            observer_before = protocol.read_linux_thread_ticks(observer_id)
            worker_before = protocol.read_linux_thread_ticks(worker_id[0])
            start.set()
            self.assertTrue(finished.wait(10))
            worker_delta = protocol.read_linux_thread_ticks(worker_id[0]) - worker_before
            observer_delta = protocol.read_linux_thread_ticks(observer_id) - observer_before
            self.assertGreater(worker_delta, 0)
            self.assertLess(observer_delta, worker_delta)
        finally:
            start.set()
            release.set()
            worker.join(10)


class ConfigTests(unittest.TestCase):
    def test_every_profile_round_trips_to_exact_wire_size(self) -> None:
        for profile in protocol.PROFILE_IDS:
            with self.subTest(profile=profile):
                config = make_config(profile)
                encoded = config.to_bytes()
                self.assertEqual(len(encoded), 256)
                self.assertEqual(protocol.StressConfig.from_bytes(encoded).profile_name, profile)

    def test_digest_reserved_unknown_flag_and_extra_byte_fail_closed(self) -> None:
        encoded = bytearray(make_config("memory").to_bytes())
        corrupt = bytearray(encoded)
        corrupt[32] ^= 1
        with self.assertRaises(protocol.StressProtocolError):
            protocol.StressConfig.from_bytes(bytes(corrupt))

        reserved = bytearray(encoded)
        reserved[112] = 1
        reserved[216:248] = __import__("hashlib").sha256(reserved[:216]).digest()
        with self.assertRaises(protocol.StressProtocolError):
            protocol.StressConfig.from_bytes(bytes(reserved))

        flags = bytearray(encoded)
        struct.pack_into("<I", flags, 20, 1 << 31)
        flags[216:248] = __import__("hashlib").sha256(flags[:216]).digest()
        with self.assertRaises(protocol.StressProtocolError):
            protocol.StressConfig.from_bytes(bytes(flags))

        with self.assertRaises(protocol.StressProtocolError):
            protocol.StressConfig.from_bytes(bytes(encoded) + b"\0")


    def test_guest_rejects_unimplemented_controls(self):
        for profile in protocol.PROFILE_IDS:
            with self.subTest(profile=profile), self.assertRaises(protocol.StressProtocolError):
                make_config(profile, rounds_per_heartbeat=2)
        for key, value in (("memory_limit_delta", 16 << 20), ("reclaim_percent", 100),
                           ("churn_waves", 2), ("churn_fanout", 4), ("io_slots", 12)):
            with self.subTest(key=key), self.assertRaises(protocol.StressProtocolError):
                make_config("combined", **{key: value})
        with self.assertRaises(protocol.StressProtocolError):
            make_config("memory", reclaim_percent=50)
        with self.assertRaises(protocol.StressProtocolError):
            make_config("memory", workers=2)
        for profile, unsupported in (("combined", protocol.FLAG_REQUIRE_OOM),
                                     ("cpu", protocol.FLAG_PIN_WORKERS)):
            config = make_config(profile)
            with self.assertRaises(protocol.StressProtocolError):
                dataclasses.replace(config, flags=config.flags | unsupported).validate()

    def test_shell_rejects_silent_overrides_before_launch(self):
        gate = Path(protocol.__file__).with_name("stress_test.sh")
        for name, value in (("STRESS_RECLAIM_PERCENT", "90"), ("STRESS_ROUNDS_PER_HEARTBEAT", "2"),
                            ("STRESS_COMBINED_MEMORY_LIMIT_DELTA", "4096"),
                            ("STRESS_COMBINED_CHURN_WAVES", "1")):
            with self.subTest(name=name):
                result = subprocess.run(["bash", gate], text=True, capture_output=True,
                                        env={**os.environ, name: value}, timeout=5)
                self.assertEqual(result.returncode, 2)
                self.assertIn(name, result.stderr)


class ProfileEvidenceTests(unittest.TestCase):
    def test_combined_counts_are_independent_and_bound_to_heartbeat(self):
        config = make_config("combined")
        counts = dict(memory_ops=2, cpu_ops=800000, smp_ops=20000, process_ops=1, io_ops=16)

        def validate(fields, ops):
            body = " ".join(f"{k}={v}" for k, v in fields.items())
            lines = [begin(config), ready(config, "normal"),
                     f"NILIX_STRESS_V2_COMBINED run={config.run_hex} seq=1 {body} checksum={CHECKSUM_A}",
                     common_pass(config, ops, CHECKSUM_A), heartbeat(config, 1, ops, CHECKSUM_A)]
            protocol.validate_normal_markers([protocol.parse_marker(line) for line in lines], config, 1)

        total = sum(counts.values())
        validate(counts, total)
        for name in counts:
            with self.subTest(name=name), self.assertRaisesRegex(protocol.StressProtocolError, name):
                validate({**counts, name: counts[name] + 1}, total + 1)
        with self.assertRaisesRegex(protocol.StressProtocolError, "ops delta"):
            validate(counts, total + 1)

    def test_oom_evidence_is_fresh_in_every_round(self):
        config = make_config("memory")

        def validate(events=2, ops=128, peak=33554432):
            def memory(seq, count):
                return (f"NILIX_STRESS_V2_MEMORY run={config.run_hex} seq={seq} baseline=0 "
                        f"limit=33554432 peak={peak} recovered=0 oom_events={count} checksum={CHECKSUM_A}")
            lines = [begin(config), ready(config, "normal"), memory(1, 1),
                     common_pass(config, 64, CHECKSUM_A), heartbeat(config, 1, 64, CHECKSUM_A),
                     memory(2, events), heartbeat(config, 2, ops, CHECKSUM_A)]
            protocol.validate_normal_markers([protocol.parse_marker(line) for line in lines], config, 2)

        validate()
        for args in ({"events": 0}, {"events": 1}, {"ops": 65}, {"peak": 4096}):
            with self.subTest(args=args), self.assertRaises(protocol.StressProtocolError):
                validate(**args)

    def test_monitor_and_parser_agree_across_every_byte_and_prompt_split(self):
        config = make_config("memory")
        records = [begin(config), ready(config, "normal"), heartbeat(config, 1, 64, CHECKSUM_A)]
        wire = ("arbitrary " + records[0] + "\n" + "/ nilix# " + records[0] + "\r\n"
                + records[1] + "\r\n/ nilix# " + records[2] + "\r\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            serial = Path(directory) / "log"
            offset, pending, observed = 0, b"", []
            with serial.open("wb", buffering=0) as stream:
                for byte in wire:
                    stream.write(bytes((byte,)))
                    offset, pending, lines = protocol.scan_new_protocol_lines(serial, offset, pending)
                    observed.extend(lines)
                    self.assertEqual(observed, protocol.protocol_lines(serial, live=True))
            self.assertEqual((offset, pending, observed), (len(wire), b"", records))
            self.assertEqual(protocol.protocol_lines(serial), observed)
            serial.write_bytes(b"")
            with self.assertRaisesRegex(protocol.StressProtocolError, "truncated"):
                protocol.scan_new_protocol_lines(serial, offset, pending)

    def test_exact_prompt_cannot_hide_a_failure_or_invent_a_host_cut(self):
        config = make_config("memory")
        failure = (f"NILIX_STRESS_V2_FAIL run={config.run_hex} profile=memory seq=1 "
                   "stage=mmap errno=1 detail=1")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "serial"
            path.write_text("/ nilix# " + failure + "\r\n")
            args = argparse.Namespace(pid=os.getpid(), serial=path, duration=10)
            with self.assertRaisesRegex(protocol.StressProtocolError, "guest failed"):
                protocol.command_wait_window(args)
            path.write_text("/ nilix# NILIX_STRESS_V2_MEMORY run=12")
            self.assertEqual(protocol.protocol_lines(path, host_cut=True), [])
            path.write_text("/ nilix# NILIX_STRESS_V2_FAIL run=12")
            with self.assertRaises(protocol.StressProtocolError):
                protocol.parse_protocol_log(path, host_cut=True)


class BlockDurabilityTests(unittest.TestCase):
    RUN = "0123456789abcdef"

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.writer = self.root / "writer.log"
        self.recovery = self.root / "recovery.log"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def line(self, kind: str, generation: int, checksum: str = CHECKSUM_A) -> str:
        slot = generation % 12
        if kind == "BASELINE":
            return (
                f"NILIX_STRESS_V2_BLOCK_BASELINE run={self.RUN} "
                f"generation={generation} checksum={checksum}"
            )
        return (
            f"NILIX_STRESS_V2_BLOCK_COMMIT run={self.RUN} generation={generation} "
            f"slot={slot} checksum={checksum}"
        )

    def check(self, writer: str, recovered: int, checksum: str = CHECKSUM_A) -> dict:
        self.writer.write_text(writer)
        self.recovery.write_text(
            f"NILIX_STRESS_V2_BLOCK_RECOVERED run={self.RUN} generation={recovered} "
            f"valid_slots=12 invalid_slots=0 checksum={checksum}\n"
        )
        return protocol.validate_block_durability(self.writer, self.recovery)

    def test_recovery_equal_to_the_last_commit_passes(self) -> None:
        log = self.line("BASELINE", 12) + "\n" + self.line("COMMIT", 13) + "\n"
        self.assertEqual(self.check(log, 13)["committed_generation"], 13)

    def test_a_later_generation_is_allowed(self) -> None:
        log = self.line("BASELINE", 12) + "\n" + self.line("COMMIT", 13) + "\n"
        self.assertEqual(self.check(log, 14, CHECKSUM_B)["recovered_generation"], 14)

    def test_a_lost_commit_is_rejected(self) -> None:
        log = self.line("BASELINE", 12) + "\n" + self.line("COMMIT", 13) + "\n"
        with self.assertRaisesRegex(protocol.StressProtocolError, "lost an acknowledged commit"):
            self.check(log, 12)

    def test_a_different_record_at_the_same_generation_is_rejected(self) -> None:
        log = self.line("BASELINE", 12) + "\n"
        with self.assertRaisesRegex(protocol.StressProtocolError, "differs"):
            self.check(log, 12, CHECKSUM_B)

    def test_a_marker_cut_by_the_kill_is_not_an_acknowledgement(self) -> None:
        log = self.line("BASELINE", 12) + "\n" + self.line("COMMIT", 13)[:40]
        self.assertEqual(self.check(log, 12)["committed_generation"], 12)


class MarkerStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = make_config(
            "smp", vcpus=2, workers=2, heartbeat_max_ms=1000, contention_iterations=10
        )
        self.log = self.root / "serial.log"
        self.events = self.root / "events.jsonl"
        self.round1 = smp_round(self.config, 1, CHECKSUM_A)
        self.pass1 = common_pass(self.config, 20, CHECKSUM_A)
        self.hb1 = heartbeat(self.config, 1, 20, CHECKSUM_A)
        self.round2 = smp_round(self.config, 2, CHECKSUM_B)
        self.hb2 = heartbeat(self.config, 2, 40, CHECKSUM_B)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def valid_lines(self) -> list[str]:
        return [
            begin(self.config),
            ready(self.config, "normal"),
            self.round1,
            self.pass1,
            self.hb1,
            self.round2,
            self.hb2,
        ]

    def validate(self, lines: list[str], event_times: list[int] | None = None) -> None:
        write_log(self.log, lines)
        if event_times is None:
            event_times = [1_000_000_000, 1_500_000_000, 2_000_000_000]
        event_lines = [lines[1], self.hb1, self.hb2]
        write_events(self.events, list(zip(event_times, event_lines, strict=True)))
        for i, name in enumerate(("before", "after")):
            (self.root / name).write_text(json.dumps({
                "captured_ns": (1 + i) * 1_000_000_000,
                "cpus": [{"cpu_index": cpu, "thread_id": 10 + cpu, "ticks": i * 100}
                         for cpu in range(2)],
            }))
        protocol.validate_log(
            config=self.config,
            serial_path=str(self.log),
            mode="normal",
            minimum_heartbeats=2,
            events_path=str(self.events),
            end_ns=2_500_000_000,
            heartbeat_grace_ms=0,
            qmp_before_path=str(self.root / "before"),
            qmp_after_path=str(self.root / "after"),
        )

    def test_valid_normal_protocol(self) -> None:
        self.validate(self.valid_lines())

    def test_duplicate_and_out_of_order_markers_are_rejected(self) -> None:
        lines = self.valid_lines()
        with self.assertRaises(protocol.StressProtocolError):
            self.validate([lines[0], lines[0], *lines[1:]])
        with self.assertRaises(protocol.StressProtocolError):
            self.validate([lines[0], lines[1], self.hb1, self.round1, self.pass1, self.round2, self.hb2])

    def test_wrong_run_profile_and_digest_are_rejected(self) -> None:
        for original, replacement in (
            (self.config.run_hex, "ffffffffffffffff"),
            ("profile=smp", "profile=cpu"),
            (self.config.digest_hex, "0" * 64),
        ):
            with self.subTest(replacement=replacement):
                lines = self.valid_lines()
                lines[0] = lines[0].replace(original, replacement, 1)
                with self.assertRaises(protocol.StressProtocolError):
                    self.validate(lines)

    def test_gapped_and_stale_heartbeats_are_rejected(self) -> None:
        lines = self.valid_lines()
        lines[-1] = lines[-1].replace("seq=2", "seq=3").replace("cycles=2", "cycles=3")
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(lines)
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(self.valid_lines(), [1_000_000_000, 2_500_000_001, 3_000_000_000])

    def test_wrong_profile_arithmetic_and_unknown_prefix_are_rejected(self) -> None:
        lines = self.valid_lines()
        lines[2] = lines[2].replace("counter=20", "counter=19")
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(lines)
        lines = self.valid_lines()
        lines.insert(2, "NILIX_STRESS_V2_NOT_A_REAL_MARKER run=1020304050607080")
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(lines)

    def test_qmp_count_and_progress_failures(self) -> None:
        valid_before = {
            "captured_ns": 1_000_000_000,
            "cpus": [
                {"cpu_index": 0, "thread_id": 10, "ticks": 100},
                {"cpu_index": 1, "thread_id": 11, "ticks": 200},
            ]
        }
        valid_after = {
            "captured_ns": 2_000_000_000,
            "cpus": [
                {"cpu_index": 0, "thread_id": 10, "ticks": 180},
                {"cpu_index": 1, "thread_id": 11, "ticks": 280},
            ]
        }
        protocol.validate_qmp_progress(valid_before, valid_after, 2)
        with self.assertRaises(protocol.StressProtocolError):
            protocol.validate_qmp_progress(valid_before, {"cpus": valid_after["cpus"][:1]}, 2)
        stalled = json.loads(json.dumps(valid_after))
        stalled["cpus"][1]["ticks"] = 200
        with self.assertRaises(protocol.StressProtocolError):
            protocol.validate_qmp_progress(valid_before, stalled, 2)


    def test_qmp_ticks_scale_with_workload_and_elapsed_window(self):
        def sample(seconds, ticks):
            return {"captured_ns": seconds * 10**9, "cpus": [
                {"cpu_index": cpu, "thread_id": 20 + cpu, "ticks": ticks} for cpu in range(2)
            ]}
        first = sample(1, 0)
        hz = os.sysconf("SC_CLK_TCK")
        for profile, percent in (("cpu", 5), ("smp", 2), ("combined", 1)):
            with self.subTest(profile=profile):
                required = hz * percent
                protocol.validate_qmp_progress(first, sample(101, required), 2, profile=profile)
                for after in (sample(101, 1), sample(101, required - 1), sample(201, required), first):
                    with self.assertRaises(protocol.StressProtocolError):
                        protocol.validate_qmp_progress(first, after, 2, profile=profile)
                with self.assertRaises(protocol.StressProtocolError):
                    protocol.validate_qmp_progress(first, sample(2, hz), 2, profile=profile,
                                                   minimum_seconds=100)
        for key, value in (("thread_id", 20), ("cpu_index", 0), ("ticks", "500"), ("ticks", -1)):
            broken = sample(2, hz)
            broken["cpus"][1][key] = value
            with self.assertRaises(protocol.StressProtocolError):
                protocol.validate_qmp_progress(first, broken, 2)


def thread_round(
    config: protocol.StressConfig, sequence: int, checksum: str, *, counter: int | None = None,
    wave: int | None = None,
) -> str:
    knobs = config.knobs
    threads = knobs.workers
    expected = threads * knobs.contention_iterations
    wave = (sequence - 1) % knobs.churn_waves if wave is None else wave
    return (
        f"NILIX_STRESS_V2_THREAD run={config.run_hex} seq={sequence} "
        f"workers={knobs.workers} waves={knobs.churn_waves} wave={wave} "
        f"iterations={knobs.contention_iterations} created={threads} joined={threads} "
        f"counter={expected if counter is None else counter} expected={expected} "
        f"wall_ns=12345 checksum={checksum}"
    )


class ThreadProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = make_config(
            "thread", vcpus=1, workers=2, heartbeat_max_ms=1000,
            contention_iterations=5, churn_waves=3,
        )
        self.log = self.root / "serial.log"
        self.events = self.root / "events.jsonl"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def validate(self, round1: str, round2: str | None = None) -> None:
        # Each round is one wave: it joins 2 threads and counts 10 acquisitions.
        hb1 = heartbeat(self.config, 1, 12, CHECKSUM_A)
        hb2 = heartbeat(self.config, 2, 24, CHECKSUM_B)
        ready_line = ready(self.config, "normal")
        lines = [
            begin(self.config),
            ready_line,
            round1,
            common_pass(self.config, 12, CHECKSUM_A),
            hb1,
            round2 or thread_round(self.config, 2, CHECKSUM_B),
            hb2,
        ]
        write_log(self.log, lines)
        write_events(
            self.events,
            [(1_000_000_000, ready_line), (1_500_000_000, hb1), (2_000_000_000, hb2)],
        )
        protocol.validate_log(
            config=self.config,
            serial_path=str(self.log),
            mode="normal",
            minimum_heartbeats=2,
            events_path=str(self.events),
            end_ns=2_500_000_000,
            heartbeat_grace_ms=0,
            qmp_before_path=None,
            qmp_after_path=None,
        )

    def test_exact_thread_rounds_are_accepted(self) -> None:
        self.validate(thread_round(self.config, 1, CHECKSUM_A))

    def test_lost_increment_or_unjoined_thread_is_rejected(self) -> None:
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(thread_round(self.config, 1, CHECKSUM_A, counter=29))
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(thread_round(self.config, 1, CHECKSUM_A).replace("joined=2", "joined=1"))

    def test_wave_index_must_follow_the_round_sequence(self) -> None:
        # churn_waves=3: rounds 1..3 are waves 0..2 of one group, round 4 starts the next.
        for sequence, wave in ((1, 0), (3, 2), (4, 0), (7, 0)):
            self.assertIn(f"wave={wave} ", thread_round(self.config, sequence, CHECKSUM_A))
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(thread_round(self.config, 1, CHECKSUM_A, wave=1))
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(thread_round(self.config, 1, CHECKSUM_A),
                          thread_round(self.config, 2, CHECKSUM_B, wave=0))

    def test_a_whole_group_per_round_is_rejected(self) -> None:
        # The pre-C2 shape (one marker for all waves) no longer matches the knobs.
        group = thread_round(self.config, 1, CHECKSUM_A).replace("created=2 joined=2", "created=6 joined=6")
        with self.assertRaises(protocol.StressProtocolError):
            self.validate(group)

    def validate_tail(self, tail: str, *, end_ns: int | None = 2_500_000_000,
                      ledger: bool = True, host_terminated: bool = True) -> None:
        hb1 = heartbeat(self.config, 1, 12, CHECKSUM_A)
        hb2 = heartbeat(self.config, 2, 24, CHECKSUM_B)
        ready_line = ready(self.config, "normal")
        write_log(self.log, [
            begin(self.config), ready_line, thread_round(self.config, 1, CHECKSUM_A),
            common_pass(self.config, 12, CHECKSUM_A), hb1, thread_round(self.config, 2, CHECKSUM_B), hb2, tail,
        ])
        write_events(self.events, [(1_000_000_000, ready_line), (1_500_000_000, hb1),
                                   (2_000_000_000, hb2), (2_400_000_000, tail)])
        protocol.validate_log(
            config=self.config, serial_path=str(self.log), mode="normal", minimum_heartbeats=2,
            events_path=str(self.events) if ledger else None, end_ns=end_ns if ledger else None,
            heartbeat_grace_ms=0, qmp_before_path=None, qmp_after_path=None,
            host_terminated=host_terminated,
        )

    def test_host_cut_between_the_last_round_and_its_heartbeat_is_accepted(self) -> None:
        self.validate_tail(thread_round(self.config, 3, CHECKSUM_A))

    def test_host_cut_tail_needs_the_freshness_proof(self) -> None:
        with self.assertRaisesRegex(protocol.StressProtocolError, "last profile round has no HEARTBEAT"):
            self.validate_tail(thread_round(self.config, 3, CHECKSUM_A), host_terminated=False)
        with self.assertRaisesRegex(protocol.StressProtocolError, "last profile round has no HEARTBEAT"):
            self.validate_tail(thread_round(self.config, 3, CHECKSUM_A), ledger=False)
        # The stop came more than heartbeat_max_ms after the last heartbeat.
        with self.assertRaisesRegex(protocol.StressProtocolError, "stale by run end"):
            self.validate_tail(thread_round(self.config, 3, CHECKSUM_A), end_ns=3_100_000_000)

    def test_host_cut_tail_content_is_still_validated(self) -> None:
        with self.assertRaises(protocol.StressProtocolError):
            self.validate_tail(thread_round(self.config, 3, CHECKSUM_A, counter=9))
        with self.assertRaises(protocol.StressProtocolError):
            self.validate_tail(thread_round(self.config, 4, CHECKSUM_A))

    def test_an_unpaired_round_before_the_tail_is_rejected(self) -> None:
        with self.assertRaisesRegex(protocol.StressProtocolError, "another round before its heartbeat"):
            self.validate_tail(thread_round(self.config, 3, CHECKSUM_A) + "\n"
                               + thread_round(self.config, 4, CHECKSUM_B))

    def validate_cut(self, fragment: str, *, round3: bool = False, host_terminated: bool = True,
                     ledger: bool = True, end_ns: int = 2_500_000_000) -> None:
        # The host stop lands while the guest writes `fragment`, which never gets its newline.
        hb1 = heartbeat(self.config, 1, 12, CHECKSUM_A)
        hb2 = heartbeat(self.config, 2, 24, CHECKSUM_B)
        ready_line = ready(self.config, "normal")
        lines = [begin(self.config), ready_line, thread_round(self.config, 1, CHECKSUM_A),
                 common_pass(self.config, 12, CHECKSUM_A), hb1, thread_round(self.config, 2, CHECKSUM_B), hb2]
        events = [(1_000_000_000, ready_line), (1_500_000_000, hb1), (2_000_000_000, hb2)]
        if round3:
            lines.append(thread_round(self.config, 3, CHECKSUM_A))
            events.append((2_400_000_000, lines[-1]))
        write_log(self.log, lines)
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(fragment)
        write_events(self.events, events)
        protocol.validate_log(
            config=self.config, serial_path=str(self.log), mode="normal", minimum_heartbeats=2,
            events_path=str(self.events) if ledger else None, end_ns=end_ns if ledger else None,
            heartbeat_grace_ms=0, qmp_before_path=None, qmp_after_path=None,
            host_terminated=host_terminated,
        )

    def test_host_cut_mid_round_or_heartbeat_is_dropped(self) -> None:
        self.validate_cut(thread_round(self.config, 3, CHECKSUM_A)[:60])
        self.validate_cut(heartbeat(self.config, 3, 36, CHECKSUM_A)[:40], round3=True)
        # Cut after the last byte of the marker but before its newline.
        self.validate_cut(heartbeat(self.config, 3, 36, CHECKSUM_A), round3=True)

    def test_mid_line_cut_needs_the_proven_host_stop(self) -> None:
        fragment = thread_round(self.config, 3, CHECKSUM_A)[:60]
        with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
            self.validate_cut(fragment, host_terminated=False)
        with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
            self.validate_cut(fragment, ledger=False)

    def test_a_cut_terminal_or_unidentified_marker_still_fails(self) -> None:
        for fragment in (f"NILIX_STRESS_V2_FAIL run={self.config.run_hex} st",
                         f"NILIX_STRESS_V2_PASS run={self.config.run_hex}",
                         "NILIX_STRESS_V2_HEART",
                         "NILIX_STRESS_V2_THREAD"):
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
                    self.validate_cut(fragment)

    def test_a_complete_malformed_marker_still_fails_after_a_host_stop(self) -> None:
        with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
            self.validate_cut(thread_round(self.config, 3, CHECKSUM_A)[:60] + "\n")

    def test_host_cut_keeps_fail_after_another_logical_line(self) -> None:
        failure = (f"NILIX_STRESS_V2_FAIL run={self.config.run_hex} profile=thread seq=3 "
                   "stage=worker errno=1 detail=1")
        for separator in ("\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):
            for terminal, reason in ((failure, "guest FAIL"), (failure[:60], "malformed or unknown")):
                with self.subTest(separator=repr(separator), terminal=terminal):
                    with self.assertRaisesRegex(protocol.StressProtocolError, reason):
                        self.validate_cut(thread_round(self.config, 3, CHECKSUM_A) + separator + terminal)

    def test_host_cut_keeps_a_marker_terminated_by_another_line_boundary(self) -> None:
        for separator in ("\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):
            with self.subTest(separator=repr(separator)):
                with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
                    self.validate_cut(thread_round(self.config, 3, CHECKSUM_A)[:60] + separator)

    def test_host_cut_fragment_does_not_waive_a_stale_last_heartbeat(self) -> None:
        with self.assertRaisesRegex(protocol.StressProtocolError, "stale by run end"):
            self.validate_cut(thread_round(self.config, 3, CHECKSUM_A)[:60], end_ns=3_100_000_000)

    def test_host_cut_keeps_a_marker_interleaved_on_the_same_line(self) -> None:
        for separator in ("", " "):
            for terminal in ("FAIL", "PASS", "BEGIN"):
                with self.subTest(separator=separator, terminal=terminal):
                    with self.assertRaisesRegex(protocol.StressProtocolError, "malformed or unknown"):
                        self.validate_cut(thread_round(self.config, 3, CHECKSUM_A)[:60]
                                          + separator + f"NILIX_STRESS_V2_{terminal} run=")

    def test_config_requires_two_threads_and_rejects_foreign_knobs(self) -> None:
        with self.assertRaises(protocol.StressProtocolError):
            make_config("thread", workers=1)
        with self.assertRaises(protocol.StressProtocolError):
            make_config("thread", cpu_iterations=10)


class RuntimeFatalPatternTests(unittest.TestCase):
    def test_handled_fault_trace_is_not_terminal(self) -> None:
        self.assertIsNone(
            protocol.STRESS_TERMINAL_FATAL.search("    [PF ENTRY] err=0x0000000000000007")
        )

    def test_terminal_outcomes_are_fatal(self) -> None:
        for line in (
            "KERNEL PANIC: kernel/src/main.rs:1",
            "panicked at kernel/src/main.rs:1:1:",
            "[PAGE FAULT] error=0x0000000000000002",
            "[DOUBLE FAULT]",
            "[GPF] at rip",
            "[#UD] at rip",
            "triple fault",
        ):
            self.assertIsNotNone(protocol.STRESS_TERMINAL_FATAL.search(line), line)


class DiagnosticTraceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.serial = self.root / "serial.log"
        self.interrupts = self.root / "interrupts.log"
        self.stderr = self.root / "qemu.stderr"
        self.serial.write_bytes(b"")
        self.stderr.write_bytes(b"")

    def test_fault_signatures_cross_read_boundaries_and_unterminated_lines(self) -> None:
        # Cover every split of both literals, including Unicode IGNORECASE and
        # invalid UTF-8 around the marker. No newline limits the input size.
        for marker, message in (("TRİPLE FAULT", "triple fault"),
                                ("v=0e e=0011", "NX-violation")):
            for split in range(1, len(marker)):
                with self.subTest(marker=marker, split=split):
                    self.interrupts.write_bytes(
                        b"\xff" + b"x" * (1024 * 1024 - split - 1)
                        + marker.encode("utf-8") + b"\xfe"
                    )
                    with self.assertRaisesRegex(protocol.StressProtocolError, message):
                        protocol.validate_diagnostics(self.serial, self.interrupts, self.stderr)

    def test_clean_trace_and_separate_files_do_not_form_a_false_marker(self) -> None:
        self.interrupts.write_bytes(b"x" * (2 * 1024 * 1024) + b"triple ")
        self.stderr.write_bytes(b"fault\nV=0E E=0011\n")
        protocol.validate_diagnostics(self.serial, self.interrupts, self.stderr)

    def test_stderr_fault_keeps_priority_over_interrupt_nx(self) -> None:
        self.interrupts.write_bytes(b"v=0e e=0011\n")
        self.stderr.write_bytes(b"TrIpLe FaUlT")
        with self.assertRaisesRegex(protocol.StressProtocolError, "triple fault"):
            protocol.validate_diagnostics(self.serial, self.interrupts, self.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux RLIMIT_AS")
    def test_large_trace_is_scanned_to_the_end_under_a_memory_limit(self) -> None:
        with self.interrupts.open("wb") as stream:
            stream.seek(128 * 1024 * 1024)
            stream.write(b"Triple fault\n")
        probe = """
import resource
import sys
from pathlib import Path
from scripts.gates.stress import stress_protocol as protocol
# Some Python builds reserve a large allocator arena at startup. Bound the
# additional address space so the check is independent of that reservation.
baseline = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
limit = baseline + 96 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    protocol.validate_diagnostics(sys.argv[1], sys.argv[2], None)
except protocol.StressProtocolError as error:
    if str(error) != "QEMU reported a triple fault":
        raise
else:
    raise SystemExit("late fault was not detected")
"""
        result = subprocess.run(
            [sys.executable, "-c", probe, str(self.serial), str(self.interrupts)],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class LiveProtocolLineTests(unittest.TestCase):
    def test_live_poll_leaves_a_marker_caught_mid_write(self) -> None:
        config = make_config("smp")
        with tempfile.TemporaryDirectory() as tmp:
            serial = Path(tmp) / "serial.log"
            serial.write_text(begin(config) + "\n" + ready(config, "normal")[:30])
            self.assertEqual(protocol.protocol_lines(serial, live=True), [begin(config)])
            serial.write_text(begin(config) + "\n" + ready(config, "normal") + "\n")
            self.assertEqual(
                protocol.protocol_lines(serial, live=True),
                [begin(config), ready(config, "normal")],
            )

    def test_final_parse_still_sees_an_unterminated_line(self) -> None:
        config = make_config("smp")
        with tempfile.TemporaryDirectory() as tmp:
            serial = Path(tmp) / "serial.log"
            serial.write_text(begin(config) + "\n" + ready(config, "normal")[:30])
            self.assertEqual(len(protocol.protocol_lines(serial)), 2)

    def test_exact_shell_prompt_prefix_is_accepted_but_arbitrary_prefix_is_not(self) -> None:
        config = make_config("smp")
        with tempfile.TemporaryDirectory() as tmp:
            serial = Path(tmp) / "serial.log"
            serial.write_text(
                "/ nilix# " + begin(config) + "\n" + ready(config, "normal") + "\n"
                + "untrusted " + begin(config) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                protocol.protocol_lines(serial),
                [begin(config), ready(config, "normal")],
            )


class BlockRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = make_config("block", heartbeat_max_ms=1000, io_writes_per_round=2)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_writer_rejects_unexpected_pass(self) -> None:
        markers = [
            protocol.parse_marker(begin(self.config)),
            protocol.parse_marker(ready(self.config, "writer")),
            protocol.parse_marker(
                f"NILIX_STRESS_V2_BLOCK_BASELINE run={self.config.run_hex} "
                f"generation=12 checksum={CHECKSUM_A}"
            ),
            protocol.parse_marker(
                f"NILIX_STRESS_V2_BLOCK_CRASH_ARMED run={self.config.run_hex} generation=12"
            ),
        ]
        protocol.validate_header(markers, self.config, "writer")
        protocol.validate_writer_markers(markers, self.config)
        markers.append(protocol.parse_marker(common_pass(self.config, 1, CHECKSUM_A)))
        with self.assertRaises(protocol.StressProtocolError):
            protocol.validate_writer_markers(markers, self.config)

    def test_replayed_image_is_stripped_only_with_an_empty_log(self) -> None:
        replayed = self.root / "replayed.img"
        make_ext3_image(replayed, recover=True, zero_intent=True, start=0)
        protocol.strip_private_journal_bits(replayed)
        probe = protocol.probe_journal(replayed)
        self.assertFalse(probe["recover"])
        self.assertFalse(probe["zero_intent"])

        pending = self.root / "pending.img"
        make_ext3_image(pending, recover=True, zero_intent=True, start=1)
        with self.assertRaisesRegex(protocol.StressProtocolError, "pending journal"):
            protocol.strip_private_journal_bits(pending)
        self.assertTrue(protocol.probe_journal(pending)["recover"])

    def test_raw_probe_requires_all_three_active_journal_signals(self) -> None:
        active = self.root / "active.img"
        make_ext3_image(active, recover=True, zero_intent=True, start=1)
        self.assertTrue(protocol.probe_journal(active)["active"])
        for index, settings in enumerate(
            (
                {"recover": False, "zero_intent": True, "start": 1},
                {"recover": True, "zero_intent": False, "start": 1},
                {"recover": True, "zero_intent": True, "start": 0},
            )
        ):
            path = self.root / f"inactive-{index}.img"
            make_ext3_image(path, **settings)
            self.assertFalse(protocol.probe_journal(path)["active"])

    def test_different_recovery_disk_identity_is_rejected(self) -> None:
        first = self.root / "first.img"
        second = self.root / "second.img"
        identity = self.root / "identity.json"
        make_ext3_image(first, recover=True, zero_intent=True, start=1)
        shutil.copyfile(first, second)
        identity.write_text(json.dumps(protocol.probe_journal(first)), encoding="utf-8")
        with self.assertRaises(protocol.StressProtocolError):
            protocol.command_assert_identity(
                argparse.Namespace(identity=str(identity), image=str(second))
            )

    def test_recovery_allows_only_read_only_rounds_after_successor(self) -> None:
        recovered_checksum = "1111111111111111"
        lines = [
            begin(self.config),
            ready(self.config, "recovery"),
            f"NILIX_STRESS_V2_BLOCK_RECOVERED run={self.config.run_hex} generation=20 "
            f"valid_slots=12 invalid_slots=0 checksum={recovered_checksum}",
            f"NILIX_STRESS_V2_BLOCK_RECOVERY_WRITE run={self.config.run_hex} generation=21 "
            f"slot=9 checksum={CHECKSUM_A}",
            f"NILIX_STRESS_V2_BLOCK run={self.config.run_hex} seq=1 generation=21 "
            f"valid_slots=12 read_bytes=49152 write_bytes=4096 checksum={CHECKSUM_A}",
            common_pass(self.config, 12, CHECKSUM_A),
            heartbeat(self.config, 1, 12, CHECKSUM_A),
            f"NILIX_STRESS_V2_BLOCK run={self.config.run_hex} seq=2 generation=21 "
            f"valid_slots=12 read_bytes=49152 write_bytes=0 checksum={CHECKSUM_A}",
            heartbeat(self.config, 2, 24, CHECKSUM_A),
        ]
        markers = [protocol.parse_marker(line) for line in lines]
        protocol.validate_header(markers, self.config, "recovery")
        protocol.validate_normal_markers(markers, self.config, 2, recovery=True)
        bad = list(lines)
        bad[-2] = bad[-2].replace("write_bytes=0", "write_bytes=4096")
        with self.assertRaises(protocol.StressProtocolError):
            protocol.validate_normal_markers(
                [protocol.parse_marker(line) for line in bad], self.config, 2, recovery=True
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
