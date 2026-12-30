"""Unit tests for scripts/tools/crypto_validation.py controls."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.tools import crypto_validation as cv


def _valid_stderr(sha_total, sha_hw, sha_eligible, hmac_total, hmac_hw, batch_total, batch_hw):
    lines = [
        f"SHA256 {sha_total} {sha_hw} {sha_eligible}",
        f"HMAC {hmac_total} {hmac_hw} {batch_total} {batch_hw}",
    ]
    for size in cv.REQUIRED_BENCH_SIZES:
        samples = [100 + i for i in range(cv.BENCH_SAMPLES)]
        median = samples[cv.BENCH_SAMPLES // 2]
        lines.append(f"BENCH {size} {median} " + ",".join(map(str, samples)))
    return "\n".join(lines) + "\n"


class CryptoValidationTests(unittest.TestCase):
    def test_build_and_verify_contract_roundtrip(self):
        _, expected, meta = cv.build_cases()
        sha_n, hmac_n, batch_n = cv.validate_corpus(meta)
        self.assertEqual(sha_n, 486)
        self.assertEqual(hmac_n, 623)
        self.assertEqual(batch_n, 24)
        stderr = _valid_stderr(sha_n, 100, 100, hmac_n, hmac_n, batch_n, batch_n)
        sha_ev, hmac_ev, timings = cv.parse_and_verify(
            expected, meta, "\n".join(expected) + "\n", stderr
        )
        self.assertEqual(sha_ev["hardware_cases"], 100)
        self.assertEqual(hmac_ev["reused_scratch_batch_cases"], batch_n)
        self.assertEqual(len(timings["0"]["samples_ns_per_digest"]), 9)

    def test_empty_or_incomplete_corpus_rejected(self):
        _, expected, meta = cv.build_cases()
        # Removing all HMAC cases must fail even if stdout/stderr match the reduced list.
        sha_only_meta = [m for m in meta if m["kind"] == "sha256"]
        with self.assertRaises(ValueError):
            cv.validate_corpus(sha_only_meta)
        # Removing reused-scratch batch HMAC cases must fail.
        no_batch_meta = [m for m in meta if m["kind"] != "hmac_batch"]
        with self.assertRaises(ValueError):
            cv.validate_corpus(no_batch_meta)
        # Removing a required key-size class must fail.
        no_empty_key = [m for m in meta if not (m["kind"] == "hmac" and m["key_size"] == 0)]
        with self.assertRaises(ValueError):
            cv.validate_corpus(no_empty_key)

    def test_mismatch_identifies_algorithm_and_case(self):
        _, expected, meta = cv.build_cases()
        sha_n, hmac_n, batch_n = cv.validate_corpus(meta)
        bad_out = list(expected)
        hmac_index = next(i for i, m in enumerate(meta) if m["kind"] == "hmac")
        bad_out[hmac_index] = "0" * 64
        stderr = _valid_stderr(sha_n, 0, 100, hmac_n, 0, batch_n, 0)
        with self.assertRaises(ValueError) as ctx:
            cv.parse_and_verify(expected, meta, "\n".join(bad_out) + "\n", stderr)
        self.assertIn(f"case {hmac_index}", str(ctx.exception))
        self.assertIn("'kind': 'hmac'", str(ctx.exception))

    def test_invalid_evidence_and_timings_rejected(self):
        _, expected, meta = cv.build_cases()
        sha_n, hmac_n, batch_n = cv.validate_corpus(meta)
        stdout = "\n".join(expected) + "\n"
        good_stderr = _valid_stderr(sha_n, 100, 100, hmac_n, hmac_n, batch_n, batch_n)

        bad_stderrs = [
            # Missing SHA256 evidence
            "\n".join(l for l in good_stderr.splitlines() if not l.startswith("SHA256 ")),
            # SHA-256 hardware disagrees with HMAC hardware
            _valid_stderr(sha_n, 0, 100, hmac_n, hmac_n, batch_n, batch_n),
            # Single vs batch HMAC hardware disagrees
            _valid_stderr(sha_n, 100, 100, hmac_n, hmac_n, batch_n, 0),
            # Duplicate benchmark size
            good_stderr + "BENCH 0 104 100,101,102,103,104,105,106,107,108\n",
            # Wrong median for samples
            good_stderr.replace("BENCH 0 104 ", "BENCH 0 105 "),
            # Unsorted samples
            good_stderr.replace("100,101,102,103,104,105,106,107,108", "108,101,102,103,104,105,106,107,100"),
            # Wrong sample count
            good_stderr.replace("100,101,102,103,104,105,106,107,108", "100,104,108"),
            # Missing benchmark size
            "\n".join(l for l in good_stderr.splitlines() if not l.startswith("BENCH 16384 ")),
        ]
        for bad_stderr in bad_stderrs:
            with self.subTest(bad_stderr=bad_stderr[:80]), self.assertRaises(ValueError):
                cv.parse_and_verify(expected, meta, stdout, bad_stderr)

    def test_subprocess_failure_retains_stderr_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "crypto.json"
            err = subprocess.CalledProcessError(
                101, ["probe"], output="partial", stderr="thread 'main' panicked at probe.rs:88"
            )
            with patch.object(cv.subprocess, "check_output", return_value="rustc mock"), patch.object(
                cv.subprocess, "run", side_effect=err
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    cv.main(["--output", str(out)])
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("panicked at probe.rs:88", report["stderr_tail"])

    def test_tempdir_cleanup_failure_never_writes_passed_status(self):
        _, expected, meta = cv.build_cases()
        sha_n, hmac_n, batch_n = cv.validate_corpus(meta)
        good_stdout = "\n".join(expected) + "\n"
        good_stderr = _valid_stderr(sha_n, 100, 100, hmac_n, hmac_n, batch_n, batch_n)

        real_tempdir = tempfile.TemporaryDirectory

        @contextmanager
        def failing_tempdir(*_args, **_kwargs):
            with real_tempdir() as real_tmp:
                yield real_tmp
            raise OSError("simulated cleanup failure")

        def fake_run(cmd, **_kwargs):
            if cmd[0] == "rustc":
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 0, good_stdout, good_stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "crypto.json"
            with patch.object(cv.subprocess, "check_output", return_value="rustc mock"), patch.object(
                cv.subprocess, "run", side_effect=fake_run
            ), patch.object(cv.tempfile, "TemporaryDirectory", side_effect=failing_tempdir):
                with self.assertRaises(OSError):
                    cv.main(["--output", str(out)])
            report = json.loads(out.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("simulated cleanup failure", report["error"])


if __name__ == "__main__":
    unittest.main()
