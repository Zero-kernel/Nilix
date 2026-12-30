"""Unit tests for scripts/tools/crypto_validation.py controls."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.tools import crypto_validation as cv


def _valid_stderr(
    sha_total, sha_hw, sha_eligible, hmac_total, hmac_hw, batch_sessions, batch_total, batch_hw
):
    lines = [
        f"SHA256 {sha_total} {sha_hw} {sha_eligible}",
        f"HMAC {hmac_total} {hmac_hw} {batch_sessions} {batch_total} {batch_hw}",
    ]
    for size in cv.REQUIRED_BENCH_SIZES:
        samples = [100 + i for i in range(cv.BENCH_SAMPLES)]
        median = samples[cv.BENCH_SAMPLES // 2]
        lines.append(f"BENCH {size} {median} " + ",".join(map(str, samples)))
    return "\n".join(lines) + "\n"


class CryptoValidationTests(unittest.TestCase):
    def test_build_and_verify_contract_roundtrip(self):
        stdin_lines, expected, meta = cv.build_cases()
        sha_n, sha_elig, hmac_n, batch_sessions, batch_n = cv.validate_serialized_stream(
            stdin_lines, meta
        )
        self.assertEqual(sha_n, 486)
        self.assertEqual(sha_elig, 140)
        self.assertEqual(hmac_n, 623)
        self.assertEqual(batch_sessions, 2)
        self.assertEqual(batch_n, 24)
        stderr = _valid_stderr(
            sha_n, sha_elig, sha_elig, hmac_n, hmac_n, batch_sessions, batch_n, batch_n
        )
        sha_ev, hmac_ev, timings = cv.parse_and_verify(
            expected, meta, "\n".join(expected) + "\n", stderr, stdin_lines=stdin_lines
        )
        self.assertEqual(sha_ev["hardware_cases"], 140)
        self.assertEqual(hmac_ev["reused_scratch_batch_sessions"], 2)
        self.assertEqual(hmac_ev["reused_scratch_batch_cases"], batch_n)
        self.assertEqual(len(timings["0"]["samples_ns_per_digest"]), 9)

    def test_empty_incomplete_singleton_zero_chunk_or_diverged_stream_rejected(self):
        stdin_lines, expected, meta = cv.build_cases()
        # Removing all HMAC cases must fail.
        with self.assertRaises(ValueError):
            cv.validate_corpus([m for m in meta if m["kind"] == "sha256"])
        # Removing reused-scratch batch HMAC cases must fail.
        with self.assertRaises(ValueError):
            cv.validate_corpus([m for m in meta if m["kind"] != "hmac_batch"])
        # Removing a required key-size class must fail.
        with self.assertRaises(ValueError):
            cv.validate_corpus(
                [m for m in meta if not (m["kind"] == "hmac" and m["key_size"] == 0)]
            )
        # Removing chunk=31 from every nonempty SHA message must fail.
        with self.assertRaises(ValueError):
            cv.validate_corpus(
                [
                    m for m in meta
                    if not (m["kind"] == "sha256" and m["chunk"] == 31 and m["size"] > 0)
                ]
            )
        # Zero chunk size must raise ValueError immediately (never hang).
        with self.assertRaises(ValueError):
            cv.streaming_hw_eligible(4645, 0)
        bad_chunk_meta = [dict(m) for m in meta]
        non_boundary_idx = next(
            i for i, m in enumerate(bad_chunk_meta)
            if m["kind"] == "sha256" and m["size"] not in cv.REQUIRED_SHA_BOUNDARIES
        )
        bad_chunk_meta[non_boundary_idx]["chunk"] = 0
        with self.assertRaises(ValueError):
            cv.validate_corpus(bad_chunk_meta)

        # Representing 24 batch cases as 24 singleton sessions must fail.
        singleton_meta = [dict(m) for m in meta]
        batch_id = 0
        for item in singleton_meta:
            if item["kind"] == "hmac_batch":
                item["batch"] = batch_id
                item["offset"] = 0
                batch_id += 1
        with self.assertRaises(ValueError):
            cv.validate_corpus(singleton_meta)

        # Modifying serialized stream (changing chunk 31 -> 64 or splitting 12+12 -> 2+22)
        # while keeping metadata and digests untouched must fail.
        mutated_chunk_lines = [
            ("64" + line[2:]) if line.startswith("31 ") else line for line in stdin_lines
        ]
        with self.assertRaises(ValueError):
            cv.validate_serialized_stream(mutated_chunk_lines, meta)

        batch_lines = [l for l in stdin_lines if l.startswith("hmac_batch ")]
        all_batch_entries = []
        for bl in batch_lines:
            all_batch_entries.extend(bl.removeprefix("hmac_batch ").split(" | "))
        skewed_lines = [l for l in stdin_lines if not l.startswith("hmac_batch ")] + [
            "hmac_batch " + " | ".join(all_batch_entries[:2]),
            "hmac_batch " + " | ".join(all_batch_entries[2:]),
        ]
        with self.assertRaises(ValueError):
            cv.validate_serialized_stream(skewed_lines, meta)

        # Expected/meta cardinality mismatch must fail before zip().
        sha_n, sha_elig, hmac_n, batch_sessions, batch_n = cv.validate_corpus(meta)
        stderr = _valid_stderr(sha_n, 0, sha_elig, hmac_n, 0, batch_sessions, batch_n, 0)
        with self.assertRaises(ValueError):
            cv.parse_and_verify(
                expected[:-1], meta, "\n".join(expected[:-1]) + "\n", stderr
            )

    def test_mismatch_identifies_algorithm_and_case(self):
        _, expected, meta = cv.build_cases()
        sha_n, sha_elig, hmac_n, batch_sessions, batch_n = cv.validate_corpus(meta)
        bad_out = list(expected)
        hmac_index = next(i for i, m in enumerate(meta) if m["kind"] == "hmac")
        bad_out[hmac_index] = "0" * 64
        stderr = _valid_stderr(sha_n, 0, sha_elig, hmac_n, 0, batch_sessions, batch_n, 0)
        with self.assertRaises(ValueError) as ctx:
            cv.parse_and_verify(expected, meta, "\n".join(bad_out) + "\n", stderr)
        self.assertIn(f"case {hmac_index}", str(ctx.exception))
        self.assertIn("'kind': 'hmac'", str(ctx.exception))

    def test_invalid_evidence_and_timings_rejected(self):
        _, expected, meta = cv.build_cases()
        sha_n, sha_elig, hmac_n, batch_sessions, batch_n = cv.validate_corpus(meta)
        stdout = "\n".join(expected) + "\n"
        good_stderr = _valid_stderr(
            sha_n, sha_elig, sha_elig, hmac_n, hmac_n, batch_sessions, batch_n, batch_n
        )

        bad_stderrs = [
            "\n".join(l for l in good_stderr.splitlines() if not l.startswith("SHA256 ")),
            _valid_stderr(sha_n, 100, 100, hmac_n, hmac_n, batch_sessions, batch_n, batch_n),
            _valid_stderr(sha_n, 1, 1, hmac_n, hmac_n, batch_sessions, batch_n, batch_n),
            _valid_stderr(sha_n, 487, 487, hmac_n, hmac_n, batch_sessions, batch_n, batch_n),
            _valid_stderr(sha_n, 0, sha_elig, hmac_n, hmac_n, batch_sessions, batch_n, batch_n),
            _valid_stderr(sha_n, sha_elig, sha_elig, hmac_n, hmac_n, 1, batch_n, batch_n),
            _valid_stderr(sha_n, sha_elig, sha_elig, hmac_n, hmac_n, batch_sessions, batch_n, 0),
            good_stderr + "BENCH 0 104 100,101,102,103,104,105,106,107,108\n",
            good_stderr.replace("BENCH 0 104 ", "BENCH 0 105 "),
            good_stderr.replace(
                "100,101,102,103,104,105,106,107,108", "108,101,102,103,104,105,106,107,100"
            ),
            good_stderr.replace("100,101,102,103,104,105,106,107,108", "100,104,108"),
            "\n".join(l for l in good_stderr.splitlines() if not l.startswith("BENCH 16384 ")),
        ]
        for bad_stderr in bad_stderrs:
            with self.subTest(bad_stderr=bad_stderr[:80]), self.assertRaises(ValueError):
                cv.parse_and_verify(expected, meta, stdout, bad_stderr)

    def test_rustc_version_and_probe_failures_retain_both_streams_in_report(self):
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "crypto.json"

            # Verify rustc -Vv enforces check=True, capture_output=True, text=True, timeout=30.
            def make_ver_fail(exc):
                def _run(cmd, **kwargs):
                    if cmd and cmd[0] == "uname":
                        return real_run(cmd, **kwargs)
                    self.assertEqual(cmd, ["rustc", "-Vv"])
                    self.assertIs(kwargs.get("check"), True)
                    self.assertIs(kwargs.get("capture_output"), True)
                    self.assertIs(kwargs.get("text"), True)
                    self.assertEqual(kwargs.get("timeout"), 30)
                    raise exc
                return _run

            ver_err = subprocess.CalledProcessError(
                1, ["rustc", "-Vv"], output="", stderr="error: rustup toolchain missing"
            )
            with patch.object(cv.subprocess, "run", side_effect=make_ver_fail(ver_err)):
                with self.assertRaises(subprocess.CalledProcessError):
                    cv.main(["--output", str(out)])
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("toolchain missing", report["stderr_tail"])

            ver_to = subprocess.TimeoutExpired(
                ["rustc", "-Vv"], 30, output=b"partial ver", stderr=b"rustc hung"
            )
            with patch.object(cv.subprocess, "run", side_effect=make_ver_fail(ver_to)):
                with self.assertRaises(subprocess.TimeoutExpired):
                    cv.main(["--output", str(out)])
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("partial ver", report["stdout_tail"])
            self.assertIn("rustc hung", report["stderr_tail"])

            # Verify all 4 subprocess steps (rustc -Vv, lib compile, probe compile, probe exec)
            # and inject probe failures specifically on invocation 4 (probe execution).
            def make_probe_fail(probe_exc):
                seen = []

                def _run(cmd, **kwargs):
                    if cmd and cmd[0] == "uname":
                        return real_run(cmd, **kwargs)
                    seen.append((list(cmd), dict(kwargs)))
                    self.assertIs(kwargs.get("check"), True)
                    self.assertIs(kwargs.get("capture_output"), True)
                    self.assertIs(kwargs.get("text"), True)
                    if cmd == ["rustc", "-Vv"]:
                        self.assertEqual(kwargs.get("timeout"), 30)
                        return subprocess.CompletedProcess(cmd, 0, "rustc mock\n", "")
                    if cmd[0] == "rustc":
                        self.assertEqual(kwargs.get("timeout"), 120)
                        return subprocess.CompletedProcess(cmd, 0, "", "")
                    # Invocation 4: actual probe execution with stdin corpus and 120s deadline.
                    self.assertEqual(len(seen), 4)
                    self.assertEqual(kwargs.get("timeout"), 120)
                    self.assertIsInstance(kwargs.get("input"), str)
                    raise probe_exc

                return _run, seen

            probe_err = subprocess.CalledProcessError(
                101, ["probe"], output="partial stdout", stderr="thread 'main' panicked at probe.rs:88"
            )
            run_err, seen_err = make_probe_fail(probe_err)
            with patch.object(cv.subprocess, "run", side_effect=run_err):
                with self.assertRaises(subprocess.CalledProcessError):
                    cv.main(["--output", str(out)])
            self.assertEqual(len(seen_err), 4)
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("panicked at probe.rs:88", report["stderr_tail"])
            self.assertIn("partial stdout", report["stdout_tail"])

            timeout_err = subprocess.TimeoutExpired(
                ["probe"], 120, output=b"partial digest output", stderr=b"stderr trace"
            )
            run_to, seen_to = make_probe_fail(timeout_err)
            with patch.object(cv.subprocess, "run", side_effect=run_to):
                with self.assertRaises(subprocess.TimeoutExpired):
                    cv.main(["--output", str(out)])
            self.assertEqual(len(seen_to), 4)
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("partial digest output", report["stdout_tail"])
            self.assertIn("stderr trace", report["stderr_tail"])

    def test_tempdir_cleanup_failure_never_writes_passed_status(self):
        _, expected, meta = cv.build_cases()
        sha_n, sha_elig, hmac_n, batch_sessions, batch_n = cv.validate_corpus(meta)
        good_stdout = "\n".join(expected) + "\n"
        good_stderr = _valid_stderr(
            sha_n, sha_elig, sha_elig, hmac_n, hmac_n, batch_sessions, batch_n, batch_n
        )
        real_tempdir = tempfile.TemporaryDirectory

        @contextmanager
        def failing_tempdir(*_args, **_kwargs):
            with real_tempdir() as real_tmp:
                yield real_tmp
            raise OSError("simulated cleanup failure")

        def fake_run(cmd, **_kwargs):
            if cmd[0] == "rustc":
                return subprocess.CompletedProcess(cmd, 0, "rustc mock\n", "")
            return subprocess.CompletedProcess(cmd, 0, good_stdout, good_stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "crypto.json"
            with patch.object(cv.subprocess, "run", side_effect=fake_run), patch.object(
                cv.tempfile, "TemporaryDirectory", side_effect=failing_tempdir
            ):
                with self.assertRaises(OSError):
                    cv.main(["--output", str(out)])
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("simulated cleanup failure", report["error"])


if __name__ == "__main__":
    unittest.main()
