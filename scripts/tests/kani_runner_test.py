"""Fail-closed controls for proof evidence (does not substitute for real Kani)."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "kani_run", Path(__file__).resolve().parents[2] / "tools/kani_proofs/run.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def harness_block(
    name="cap::proofs::rule",
    end="SUCCESSFUL",
    failed_checks=(),
    summary=" ** 0 of 4 failed",
    cover=None,
    duration="0.1s",
    extra_lines=(),
):
    lines = [f"Checking harness {name}..."]
    if summary is not None:
        lines.append(summary)
    if cover is not None:
        lines.append(cover)
    for check in failed_checks:
        lines.append(f"Failed Checks: {check}")
    lines.extend(extra_lines)
    if end is not None:
        lines.append(f"VERIFICATION:- {end}")
    if duration is not None:
        lines.append(f"Verification Time: {duration}")
    return "\n".join(lines) + "\n"


def session_output(blocks, passed=None, failed=None, total=None, failed_for=()):
    text = "".join(blocks)
    for name in failed_for:
        text += f"Verification failed for - {name}\n"
    if passed is not None:
        text += (
            f"Complete - {passed} successfully verified harnesses, "
            f"{failed} failures, {total} total.\n"
        )
    return text


class EvidenceControls(unittest.TestCase):
    def test_positive_and_counterexample(self):
        ok_out = harness_block()
        fail_out = harness_block(
            end="FAILED",
            failed_checks=("assertion failed: rights restricted",),
            summary=" ** 1 of 4 failed",
        )
        self.assertEqual(runner.parse(ok_out)["cap::rule"], ("proven", 0.1))
        self.assertEqual(runner.parse(fail_out)["cap::rule"], ("failed", 0.1))

    def test_rejects_infra_diagnostic_and_empty_failed_checks_as_tool_error(self):
        for bad_check in (
            "",
            "unwinding assertion loop 0",
            "Unwinding assertion loop 1",
            "foo is not currently supported by Kani",
            "unsupported construct in harness",
            "Kani currently doesn't support inline asm",
            "CBMC failed with solver error",
            "CBMC timed out. You may want to rerun your proof with a larger timeout",
            "CBMC appears to have run out of memory.",
            "missing definition for helper",
            "undefined function foo",
            "error: verification aborted",
            "error[E0308]: mismatched types",
            "\x1b[1m\x1b[91merror[E0308]\x1b[0m\x1b[1m: mismatched types\x1b[0m",
            "Status: UNDETERMINED",
            "Status:  UNDETERMINED",
            "Status: UNKNOWN",
            "Status:\tUNKNOWN",
            "Status:ERROR",
            "Status:  ERROR",
            "CheckStatus::Unknown",
            "CheckStatus::Undetermined",
            "panicked at fake.rs:10",
        ):
            text = harness_block(
                end="FAILED",
                failed_checks=(bad_check,),
                summary=" ** 1 of 12 failed",
            )
            with self.subTest(bad_check=bad_check):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

        # Separate diagnostic lines alongside an ordinary failed assertion must also reject.
        for diag in (
            "CBMC failed with status 6",
            "CBMC appears to have run out of memory.",
            "internal error: unexpected state",
            "warning: ignored quantifier may produce unsound results",
            "error: verification aborted",
            "error[E0308]: mismatched types",
            "\x1b[1m\x1b[91merror[E0308]\x1b[0m\x1b[1m: mismatched types\x1b[0m",
            "    - Status: UNDETERMINED",
            "    - Status:  UNDETERMINED",
            "    - Status: UNKNOWN",
            "    - Status:\tUNKNOWN",
            "    - Status:ERROR",
            "    - Status:  ERROR",
            "CheckStatus::Unknown",
            "CheckStatus::Undetermined",
            "note: unsupported construct encountered",
            "warning: unwinding bound exceeded",
        ):
            text = harness_block(
                end="FAILED",
                failed_checks=("assertion failed",),
                summary=" ** 1 of 4 failed",
                extra_lines=(diag,),
            )
            with self.subTest(diag=diag):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

        # Legitimate Rust `Error::` enum paths in source excerpts or assertions must NOT trip diagnostic matching.
        rust_enum_ok = harness_block(
            extra_lines=("87 | Err(HeapAdmissionError::LimitExceeded)",),
        )
        self.assertEqual(runner.parse(rust_enum_ok)["cap::rule"], ("proven", 0.1))
        rust_enum_fail = harness_block(
            end="FAILED",
            failed_checks=("assertion failed: err == HeapAdmissionError::OwnerLimit",),
            summary=" ** 1 of 4 failed",
        )
        self.assertEqual(runner.parse(rust_enum_fail)["cap::rule"], ("failed", 0.1))

    def test_rejects_contradictory_counts_ordering_and_corrupt_records(self):
        cases = [
            # Truncated immediately after VERIFICATION:- (missing Verification Time)
            harness_block(duration=None),
            harness_block(
                end="FAILED",
                failed_checks=("assertion",),
                summary=" ** 1 of 4 failed",
                duration=None,
            ),
            # Missing ordinary property summary
            harness_block(summary=None),
            harness_block(end="FAILED", failed_checks=("assertion",), summary=None),
            # Reversed ordering: terminal before summary / failed checks
            (
                "Checking harness cap::proofs::rule...\n"
                "VERIFICATION:- SUCCESSFUL\n"
                " ** 0 of 4 failed\n"
                "Verification Time: 0.1s\n"
                "Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n"
            ),
            (
                "Checking harness cap::proofs::rule...\n"
                "VERIFICATION:- FAILED\n"
                " ** 1 of 2 failed\n"
                "Failed Checks: assertion failed\n"
                "Verification Time: 0.1s\n"
                "Verification failed for - cap::proofs::rule\n"
                "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
            ),
            # Omitted `Verification failed for - ...` in a complete failed session
            session_output(
                [
                    harness_block(
                        end="FAILED",
                        failed_checks=("assertion",),
                        summary=" ** 1 of 4 failed",
                    )
                ],
                passed=0,
                failed=1,
                total=1,
                failed_for=(),
            ),
            # Failed-harness identity emitted before any harness header or before harness completion
            "Verification failed for - cap::proofs::rule\n" + harness_block(),
            (
                "Checking harness cap::proofs::rule...\n"
                "Verification failed for - cap::proofs::rule\n"
                " ** 1 of 4 failed\n"
                "Failed Checks: assertion failed\n"
                "VERIFICATION:- FAILED\n"
                "Verification Time: 0.1s\n"
                "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
            ),
            # Near-protocol malformed markers beside a successful record
            harness_block() + "VERIFICATION: FAILED\n",
            "VERIFICATION :- FAILED\n" + harness_block(),
            harness_block() + "Failed Checks : unwinding assertion\n",
            harness_block() + "Verification Time : nan\n",
            "Thread bad: VERIFICATION:- FAILED\n" + harness_block(),
            # Worker-prefixed session summaries and nested thread prefixes must fail closed
            harness_block() + "Thread 2: Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n",
            (
                harness_block(
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                )
                + "Thread 2: Verification failed for - cap::proofs::rule\n"
                + "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
            ),
            (
                "Checking harness cap::proofs::rule...\n"
                " ** 1 of 4 failed\n"
                "Failed Checks: assertion failed\n"
                "Thread 0: Thread 1: VERIFICATION:- SUCCESSFUL\n"
                "VERIFICATION:- FAILED\n"
                "Verification Time: 0.1s\n"
                "Verification failed for - cap::proofs::rule\n"
                "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
            ),
            # Trailing thread prefix after Complete or during failed-harness summary phase
            session_output([harness_block()], 1, 0, 1) + "Thread 1:\n",
            (
                harness_block(
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                )
                + "Verification failed for - cap::proofs::rule\n"
                + "Thread 2:\n"
                + "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
            ),
            # Complete total count disagrees with parsed harnesses (independent of prove/mutate)
            session_output([harness_block()], 2, 0, 2),
            # Contradictory property counts and detail categories
            harness_block(end="SUCCESSFUL", summary=" ** 1 of 4 failed"),
            harness_block(
                end="FAILED",
                failed_checks=("assertion",),
                summary=" ** 0 of 4 failed",
            ),
            harness_block(
                end="FAILED",
                failed_checks=("assertion",),
                summary=" ** 2 of 4 failed",
            ),
            harness_block(
                end="FAILED",
                failed_checks=("assertion 1", "assertion 2"),
                summary=" ** 1 of 4 failed",
            ),
            harness_block(
                end="FAILED",
                failed_checks=("assertion",),
                summary=" ** 1 of 4 failed (4 unreachable)",
            ),
            harness_block(
                end="SUCCESSFUL",
                summary=" ** 0 of 4 failed (1 unreachable, 1 unreachable)",
            ),
            harness_block(end="FAILED", summary=" ** 1 of 4 failed"),
            harness_block(end="SUCCESSFUL", failed_checks=("assertion",)),
            # Duplicate harness / terminal / time / summary
            harness_block() * 2,
            harness_block(extra_lines=("VERIFICATION:- SUCCESSFUL",)),
            harness_block(extra_lines=("Verification Time: 0.2s",)),
            harness_block(extra_lines=(" ** 0 of 4 failed",)),
            # Missing terminal
            harness_block(end=None),
            # Malformed Verification Time values
            harness_block(duration="NaNs"),
            harness_block(duration="infs"),
            harness_block(duration="-15ss junk"),
            harness_block(duration="0.1"),
            # Undetermined properties
            harness_block(summary=" ** 0 of 4 failed (1 undetermined)"),
            # Orphaned / malformed / indented protocol markers
            "VERIFICATION:- SUCCESSFUL\n" + harness_block(),
            "Checking harness cap::proofs::other..\n" + harness_block(),
            harness_block() + "  VERIFICATION:- FAILED\n",
            harness_block() + " Checking harness cap::proofs::other...\n",
            harness_block() + "**0 of 1 cover properties satisfied\n",
            # Complete before harness output
            "Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n" + harness_block(),
            # Trailing contradictory line after Complete
            session_output([harness_block()], 1, 0, 1) + "Verification failed for - cap::proofs::rule\n",
            # Failed-harness summary disagreeing with proven verdict
            session_output([harness_block()], 1, 0, 1, failed_for=("cap::proofs::rule",)),
        ]
        for text in cases:
            with self.subTest(text=text[:100]):
                parsed, session = runner.parse_session(text)
                if not session["errors"] and "cap::rule" in parsed:
                    self.assertNotIn(parsed["cap::rule"][0], ("proven", "failed"))
                else:
                    self.assertTrue(
                        session["errors"] or parsed.get("cap::rule", ("missing",))[0] not in ("proven", "failed")
                    )

    def test_malformed_harness_path_without_proofs_module_rejected(self):
        text = harness_block(name="cap::rule")
        verdicts, session = runner.parse_session(text)
        self.assertEqual(verdicts, {})
        self.assertTrue(session["errors"])

    def test_vacuous_cover_rules_and_allow_unsatisfied_cover_semantics(self):
        for text in (
            harness_block(summary=" ** 0 of 0 failed"),
            harness_block(summary=" ** 0 of 2 failed (2 unreachable)"),
            harness_block(cover=" ** 0 of 1 cover properties satisfied"),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "vacuous")

        for text in (
            harness_block(cover="** 0 of 1 cover properties satisfied"),
            harness_block(cover=" ** 0 of 0 cover properties satisfied"),
            harness_block(cover=" ** 2 of 1 cover properties satisfied"),
            harness_block(cover=" ** 0 of 1 cover properties satisfied (1 undetermined)"),
            harness_block(
                cover=" ** 1 of 1 cover properties satisfied",
                extra_lines=(" ** 1 of 1 cover properties satisfied",),
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

        # Missing cover summary is rejected even when allow_unsatisfied_cover is enabled.
        fail_no_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
        )
        self.assertEqual(
            runner.parse(
                fail_no_cover,
                cover_required={"cap::rule"},
                allow_unsatisfied_cover={"cap::rule"},
            )["cap::rule"][0],
            "vacuous",
        )
        # Explicit unreachable cover detail is accepted under allow_unsatisfied_cover.
        fail_unreach_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            cover=" ** 0 of 1 cover properties satisfied (1 unreachable)",
        )
        self.assertEqual(
            runner.parse(
                fail_unreach_cover,
                cover_required={"cap::rule"},
                allow_unsatisfied_cover={"cap::rule"},
            )["cap::rule"][0],
            "failed",
        )
        # Undetermined cover detail is still rejected as tool error even with exemption.
        fail_undet_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            cover=" ** 0 of 1 cover properties satisfied (1 undetermined)",
        )
        self.assertEqual(
            runner.parse(
                fail_undet_cover,
                cover_required={"cap::rule"},
                allow_unsatisfied_cover={"cap::rule"},
            )["cap::rule"][0],
            "tool error",
        )

    def test_genuinely_interleaved_threads_and_mixed_timeout_session(self):
        interleaved = (
            "Thread 1: Checking harness cap::proofs::a...\n"
            " ** 0 of 4 failed\n"
            "Thread 2: Checking harness cap::proofs::b...\n"
            " ** 0 of 3 failed\n"
            "VERIFICATION:- SUCCESSFUL\n"
            "Verification Time: 0.2s\n"
            "Thread 1: VERIFICATION:- SUCCESSFUL\n"
            "Verification Time: 0.3s\n"
            "Complete - 2 successfully verified harnesses, 0 failures, 2 total.\n"
        )
        verdicts, session = runner.parse_session(interleaved)
        self.assertEqual(verdicts["cap::a"], ("proven", 0.3))
        self.assertEqual(verdicts["cap::b"], ("proven", 0.2))
        self.assertEqual(session["complete"], {"passed": 2, "failed": 0, "total": 2})
        self.assertEqual(session["errors"], [])

        # Mixed session: Harness A proven + Harness B timed out preserves BOTH verdicts.
        mixed = (
            harness_block(name="cap::proofs::a")
            + "Checking harness cap::proofs::b...\n"
            + "CBMC timed out\n"
            + "VERIFICATION:- FAILED\n"
            + "Verification failed for - cap::proofs::b\n"
            + "Complete - 1 successfully verified harnesses, 1 failures, 2 total.\n"
        )
        verdicts, session = runner.parse_session(mixed)
        self.assertEqual(verdicts["cap::a"], ("proven", 0.1))
        self.assertEqual(verdicts["cap::b"], ("timed out", None))
        self.assertEqual(session["errors"], [])

    def test_pre_verification_codegen_unsupported_warning_is_benign_only_before_harnesses(self):
        # Kani 0.68.0 emits `warning: Found the following unsupported constructs:` during
        # compilation before any `Checking harness` runs. Both plain and ANSI-colored forms
        # must pass when harnesses subsequently verify cleanly (and in mutation baselines).
        for label, warn_line in (
            ("plain", "warning: Found the following unsupported constructs:\n"),
            ("ansi", "\x1b[1;33mwarning\x1b[0m: Found the following unsupported constructs:\n"),
        ):
            with self.subTest(pre_verification_warning=label):
                ok_out = (
                    "   Compiling nilix-kani-proofs v0.1.0\n"
                    + warn_line
                    + "             - foreign function (1)\n"
                    + "Note: The verification will fail if any of these constructs are reachable.\n"
                    + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1)
                )
                verdicts, session = runner.parse_session(ok_out)
                self.assertEqual(verdicts["cap::a"], ("proven", 0.1))
                self.assertEqual(session["errors"], [])

        # Mutation baseline with the same pre-verification warning must succeed when the
        # baseline proves cleanly and the mutation is caught.
        mut_contract = {
            "kani": "0.68.0",
            "rules": {"cap": {"a": []}},
            "slow": [],
            "cover_rules": [],
            "mutations": [
                {
                    "bug": "sample bug",
                    "file": "cap/lib.rs",
                    "from": "old",
                    "to": "new",
                    "caught_by": "cap::a",
                }
            ],
        }
        baseline_with_warn = (
            "warning: Found the following unsupported constructs:\n"
            "             - foreign function (1)\n"
            + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1)
        )
        mut_caught = (
            "warning: Found the following unsupported constructs:\n"
            "             - foreign function (1)\n"
            + session_output(
                [
                    harness_block(
                        name="cap::proofs::a",
                        end="FAILED",
                        failed_checks=("assertion failed",),
                        summary=" ** 1 of 4 failed",
                    )
                ],
                0, 1, 1,
                failed_for=("cap::proofs::a",),
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            mut_args = argparse.Namespace(
                rule=[], slow=False, jobs=1, timeout=60, solver="minisat", target_dir=Path(tmp)
            )
            with patch.object(
                runner,
                "kani",
                side_effect=lambda _w, _a, _t, extra_env=None, exact=False: (
                    (1, mut_caught) if extra_env else (0, baseline_with_warn)
                ),
            ):
                ok_mut, payload = runner.mutate(mut_contract, mut_args)
        self.assertTrue(ok_mut)
        self.assertEqual(payload["baseline"]["status"], "passed")
        self.assertEqual(payload["mutations"]["sample bug"], "caught")

        # The SAME warning line emitted anywhere outside unprefixed pre-verification
        # compilation MUST still fail closed.
        for label, bad_out, expect_session_err in (
            (
                "thread_prefixed_before_harness",
                "Thread 1: warning: Found the following unsupported constructs:\n"
                + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1),
                True,
            ),
            (
                "after_harness_started_on_idle_thread",
                "Thread 1: Checking harness cap::proofs::a...\n"
                "Thread 2: warning: Found the following unsupported constructs:\n"
                "Thread 1:  ** 0 of 4 failed\n"
                "Thread 1: VERIFICATION:- SUCCESSFUL\n"
                "Thread 1: Verification Time: 0.1s\n"
                "Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n",
                True,
            ),
            (
                "inside_open_harness",
                session_output(
                    [
                        harness_block(
                            name="cap::proofs::a",
                            extra_lines=("warning: Found the following unsupported constructs:",),
                        )
                    ],
                    1, 0, 1,
                ),
                False,
            ),
            (
                "after_closed_harness",
                harness_block(name="cap::proofs::a")
                + "warning: Found the following unsupported constructs:\n"
                + "Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n",
                False,
            ),
            (
                "inside_failed_checks",
                session_output(
                    [
                        harness_block(
                            name="cap::proofs::a",
                            end="FAILED",
                            failed_checks=("warning: Found the following unsupported constructs:",),
                            summary=" ** 1 of 4 failed",
                        )
                    ],
                    0, 1, 1,
                    failed_for=("cap::proofs::a",),
                ),
                False,
            ),
            (
                "extra_suffix_before_harness",
                "warning: Found the following unsupported constructs: unexpected extra\n"
                + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1),
                True,
            ),
            (
                "real_compile_error_before_harness",
                "error: could not compile `nilix-kani-proofs`\n"
                + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1),
                True,
            ),
            (
                "panic_before_harness",
                "thread 'rustc' panicked at compiler/kani.rs:42\n"
                + session_output([harness_block(name="cap::proofs::a")], 1, 0, 1),
                True,
            ),
        ):
            with self.subTest(must_reject=label):
                verdicts, session = runner.parse_session(bad_out)
                if expect_session_err:
                    self.assertTrue(session["errors"], f"expected session error for {label}")
                else:
                    self.assertEqual(
                        verdicts["cap::a"][0],
                        "tool error",
                        f"expected tool error verdict for {label}",
                    )

    def test_kani_command_construction_and_cargo_lock_validation(self):
        args = argparse.Namespace(jobs=2, timeout=120, solver="minisat")
        captured = {}

        def fake_run(cmd, cwd=None, env=None, timeout=None, **_kwargs):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            captured["env"] = env
            captured["timeout"] = timeout
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "t"
            with patch.dict(
                runner.os.environ,
                {
                    "KANI_MUTATION_FILE": "stale",
                    "CARGO_TERM_COLOR": "always",
                    "RUSTUP_TOOLCHAIN": "nightly-2025-12-08",
                },
                clear=False,
            ), patch.object(runner, "_run_command_with_process_group", side_effect=fake_run):
                code, _ = runner.kani(["cap::rule"], args, target, exact=True)
            self.assertEqual(code, 0)
            self.assertNotIn("--locked", captured["cmd"])
            self.assertIn("--exact", captured["cmd"])
            self.assertIn("-j", captured["cmd"])
            self.assertIn("--harness", captured["cmd"])
            self.assertIn("cap::proofs::rule", captured["cmd"])
            self.assertNotIn("KANI_MUTATION_FILE", captured["env"])
            self.assertEqual(captured["env"].get("CARGO_TERM_COLOR"), "never")
            self.assertEqual(captured["env"].get("RUSTUP_TOOLCHAIN"), "stable")
            self.assertEqual(
                captured["timeout"],
                runner.DEFAULT_SUBPROCESS_OVERHEAD_SECONDS + 120,
            )
            self.assertEqual((target / "output.log").read_text(), "ok\n")

            # Explicit --subprocess-timeout overrides the derived default, and subprocess
            # TimeoutExpired preserves partial output (str or bytes) into output.log.
            explicit_args = argparse.Namespace(
                jobs=2, timeout=120, subprocess_timeout=45, solver="minisat"
            )
            with patch.object(runner, "_run_command_with_process_group", side_effect=fake_run):
                runner.kani(["cap::rule"], explicit_args, target, exact=True)
            self.assertEqual(captured["timeout"], 45)

            for raw_partial in (b"partial bytes\n", "partial text\n"):
                with self.subTest(partial_type=type(raw_partial).__name__):
                    timeout_exc = subprocess.TimeoutExpired(
                        ["cargo", "kani"], 45, output=raw_partial
                    )
                    with patch.object(
                        runner, "_run_command_with_process_group", side_effect=timeout_exc
                    ):
                        with self.assertRaises(runner.KaniSubprocessTimeoutError) as ctx:
                            runner.kani(["cap::rule"], explicit_args, target, exact=True)
                    self.assertEqual(ctx.exception.timeout, 45)
                    self.assertIn("timed out after 45s", str(ctx.exception))
                    expected_text = (
                        raw_partial.decode("utf-8")
                        if isinstance(raw_partial, bytes)
                        else raw_partial
                    )
                    self.assertEqual(ctx.exception.output, expected_text)
                    self.assertEqual((target / "output.log").read_text(), expected_text)

            # Log write failure after completed subprocess preserves returncode & output.
            with patch.object(
                runner, "_run_command_with_process_group", side_effect=fake_run
            ), patch.object(
                runner, "_write_text_atomic", side_effect=OSError("disk full")
            ):
                with self.assertRaises(runner.KaniLogWriteError) as log_ctx:
                    runner.kani(["cap::rule"], args, target, exact=True)
            self.assertEqual(log_ctx.exception.returncode, 0)
            self.assertEqual(log_ctx.exception.output, "ok\n")
            self.assertIn("disk full", str(log_ctx.exception))

            # Symlinked output.log pointing at an evidence file fails closed without truncating it.
            sym_log_dir = Path(tmp) / "sym_log_target"
            sym_log_dir.mkdir()
            sentinel_file = Path(tmp) / "evidence_sentinel.rs"
            sentinel_file.write_text("// untouched\n")
            (sym_log_dir / runner.OUTPUT_LOG_FILENAME).symlink_to(sentinel_file)
            with patch.object(runner, "_run_command_with_process_group", side_effect=fake_run):
                with self.assertRaises(runner.KaniLogWriteError) as sym_log_ctx:
                    runner.kani(["cap::rule"], args, sym_log_dir, exact=True)
            self.assertIn("symlink", str(sym_log_ctx.exception))
            self.assertEqual(sentinel_file.read_text(), "// untouched\n")

            # Report destination colliding with runner-managed output.log is rejected
            # (root, mutations-baseline, and per-mutation directories, including when
            # those subdirectories are symlinks redirected outside target_dir).
            for bad_log_out in (
                target / runner.OUTPUT_LOG_FILENAME,
                target / "mutations-baseline" / runner.OUTPUT_LOG_FILENAME,
                target / "mutation-0" / runner.OUTPUT_LOG_FILENAME,
            ):
                safe_log, log_reason = runner._check_output_safety(bad_log_out, target_dir=target)
                self.assertFalse(safe_log)
                self.assertIn("output log", log_reason)

            ext_base = Path(tmp) / "ext_baseline"
            ext_mut0 = Path(tmp) / "ext_mut0"
            ext_base.mkdir()
            ext_mut0.mkdir()
            sym_mut_target = Path(tmp) / "sym_mut_target"
            sym_mut_target.mkdir()
            (sym_mut_target / "mutations-baseline").symlink_to(ext_base)
            (sym_mut_target / "mutation-0").symlink_to(ext_mut0)
            for redirected_log in (
                sym_mut_target / "mutations-baseline" / runner.OUTPUT_LOG_FILENAME,
                sym_mut_target / "mutation-0" / runner.OUTPUT_LOG_FILENAME,
                ext_base / runner.OUTPUT_LOG_FILENAME,
                ext_mut0 / runner.OUTPUT_LOG_FILENAME,
            ):
                safe_redir, redir_reason = runner._check_output_safety(
                    redirected_log, target_dir=sym_mut_target
                )
                self.assertFalse(safe_redir, f"expected rejection for {redirected_log}")
                self.assertIn("output log", redir_reason)

            # Target directory enumeration failure (PermissionError on iterdir) must fail
            # closed rather than skipping redirected mutation-log collision checks.
            orig_iterdir = Path.iterdir

            def fail_target_iterdir(self_path):
                if self_path.resolve() == sym_mut_target.resolve():
                    raise PermissionError("directory not listable")
                return orig_iterdir(self_path)

            with patch.object(Path, "iterdir", fail_target_iterdir):
                safe_enum, enum_reason = runner._check_output_safety(
                    ext_mut0 / runner.OUTPUT_LOG_FILENAME, target_dir=sym_mut_target
                )
            self.assertFalse(safe_enum)
            self.assertIn("directory not listable", enum_reason)

            # Symlinked runner lock pointing at an ordinary output.log must cause
            # _write_output_log() to fail closed without changing the lock target's inode.
            lock_alias_dir = Path(tmp) / "lock_alias_log"
            lock_alias_dir.mkdir()
            target_log = lock_alias_dir / runner.OUTPUT_LOG_FILENAME
            target_log.write_text("original-lock-inode\n")
            orig_ino = target_log.stat().st_ino
            (lock_alias_dir / runner.LOCK_FILENAME).symlink_to(target_log)
            with patch.object(runner, "_run_command_with_process_group", side_effect=fake_run):
                with self.assertRaises(runner.KaniLogWriteError) as lock_log_ctx:
                    runner.kani(["cap::rule"], args, lock_alias_dir, exact=True)
            self.assertIn("lock file", str(lock_log_ctx.exception))
            self.assertEqual(target_log.stat().st_ino, orig_ino)
            self.assertEqual(target_log.read_text(), "original-lock-inode\n")

            # prove() derives multi-harness subprocess timeout from selected harness count
            # (even when prefix filters compress wanted) and preserves evidence on log/timeout errors.
            multi_contract = {
                "kani": "0.68.0",
                "rules": {"cap": {"r1": [], "r2": [], "r3": [], "r4": [], "r5": []}},
                "cover_rules": [],
            }
            multi_args = argparse.Namespace(
                rule=[], slow=False, jobs=2, timeout=100, solver="minisat", target_dir=target
            )
            seen_timeouts = []

            def capture_prove_run(cmd, timeout=None, **_kwargs):
                seen_timeouts.append(timeout)
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    session_output(
                        [
                            harness_block(
                                name=f"cap::proofs::r{i}",
                                end="SUCCESSFUL",
                                summary=" ** 0 of 1 failed",
                            )
                            for i in range(1, 6)
                        ],
                        5, 0, 5,
                    ),
                    "",
                )

            with patch.object(
                runner, "_run_command_with_process_group", side_effect=capture_prove_run
            ):
                ok_multi, _ = runner.prove(multi_contract, multi_args)
            self.assertTrue(ok_multi)
            # ceil(5 / 2) = 3 batches -> overhead + 3 * 100
            self.assertEqual(
                seen_timeouts, [runner.DEFAULT_SUBPROCESS_OVERHEAD_SECONDS + 300]
            )

            single_contract = {
                "kani": "0.68.0",
                "rules": {"cap": {"r1": []}},
                "cover_rules": [],
            }
            single_ok_out = session_output(
                [harness_block(name="cap::proofs::r1", end="SUCCESSFUL", summary=" ** 0 of 1 failed")],
                1, 0, 1,
            )
            meta_log_err = {}
            with patch.object(
                runner,
                "_run_command_with_process_group",
                return_value=subprocess.CompletedProcess(["cargo", "kani"], 0, single_ok_out, ""),
            ), patch.object(runner, "_write_text_atomic", side_effect=OSError("disk full")):
                ok_log, res_log = runner.prove(single_contract, multi_args, meta_out=meta_log_err)
            self.assertFalse(ok_log)
            self.assertEqual(res_log["cap::r1"], ("proven", 0.1))
            self.assertEqual(meta_log_err["exit_code"], 0)
            self.assertEqual(meta_log_err["executed_count"], 1)
            self.assertTrue(any("disk full" in e for e in meta_log_err["errors"]))

            # Proof harness diagnostics (e.g. solver error) must appear in meta_out["errors"]
            # even when exit code is 0 and session summary matches.
            solver_diag_out = session_output(
                [
                    harness_block(
                        name="cap::proofs::r1",
                        end="SUCCESSFUL",
                        summary=" ** 0 of 1 failed",
                        extra_lines=("solver error: sat backend aborted",),
                    )
                ],
                1, 0, 1,
            )
            meta_diag = {}
            with patch.object(
                runner,
                "_run_command_with_process_group",
                return_value=subprocess.CompletedProcess(["cargo", "kani"], 0, solver_diag_out, ""),
            ):
                ok_diag, res_diag = runner.prove(single_contract, multi_args, meta_out=meta_diag)
            self.assertFalse(ok_diag)
            self.assertEqual(res_diag["cap::r1"][0], "tool error")
            self.assertTrue(any("solver error" in e for e in meta_diag["errors"]))

            meta_timeout = {}
            with patch.object(
                runner,
                "_run_command_with_process_group",
                side_effect=subprocess.TimeoutExpired(["cargo", "kani"], 45, output=""),
            ):
                ok_to, _ = runner.prove(single_contract, multi_args, meta_out=meta_timeout)
            self.assertFalse(ok_to)
            self.assertIsNone(meta_timeout["exit_code"])
            self.assertTrue(any("timed out after" in e for e in meta_timeout["errors"]))

            # check_cargo_lock converts subprocess.TimeoutExpired into RunnerError.
            with patch.object(
                runner,
                "_run_command_with_process_group",
                side_effect=subprocess.TimeoutExpired(["cargo", "metadata"], 60),
            ):
                with self.assertRaises(runner.RunnerError) as lock_to_ctx:
                    runner.check_cargo_lock()
            self.assertIn("timed out after 60s", str(lock_to_ctx.exception))

            # Real short-lived child + grandchild process-group timeout regression:
            # on timeout, runner.kani() must terminate the entire process group so the
            # descendant never writes its completion marker, even if subprocess.run is wrapped,
            # while preserving partial output (including truncated UTF-8 bytes).
            if runner.os.name == "posix":
                import os
                import signal
                import sys
                import time

                marker = Path(tmp) / "descendant_survived.marker"
                fake_bin = Path(tmp) / "fake_bin"
                fake_bin.mkdir()
                fake_cargo = fake_bin / "cargo"
                worker_code = (
                    "import pathlib, signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "print('WORKER_STARTED', flush=True); "
                    "time.sleep(1.3); "
                    f"pathlib.Path({str(marker)!r}).write_text('survived\\n')"
                )
                fake_cargo.write_text(
                    f"#!{sys.executable}\n"
                    "import subprocess, sys, time\n"
                    "print('WRAPPER_STARTED', flush=True)\n"
                    f"subprocess.Popen([sys.executable, '-c', {worker_code!r}])\n"
                    "time.sleep(5)\n"
                )
                fake_cargo.chmod(0o755)
                pg_target = Path(tmp) / "pg_target"
                pg_args = argparse.Namespace(
                    jobs=1, timeout=10, subprocess_timeout=1, solver="minisat"
                )
                old_path = os.environ.get("PATH", "")
                with patch.object(
                    subprocess, "run", wraps=subprocess.run
                ), patch.dict(
                    runner.os.environ,
                    {"PATH": f"{fake_bin}{os.pathsep}{old_path}"},
                    clear=False,
                ):
                    with self.assertRaises(runner.KaniSubprocessTimeoutError) as pg_ctx:
                        runner.kani(["cap::rule"], pg_args, pg_target, exact=True)
                self.assertIn("WRAPPER_STARTED", pg_ctx.exception.output)
                self.assertIn("WORKER_STARTED", pg_ctx.exception.output)
                self.assertIn("WORKER_STARTED", (pg_target / "output.log").read_text())
                time.sleep(0.5)
                self.assertFalse(
                    marker.exists(),
                    "descendant process survived past subprocess timeout cleanup",
                )

                # Truncated UTF-8 output during subprocess timeout must NOT mask KaniSubprocessTimeoutError.
                utf8_cargo = fake_bin / "cargo"
                utf8_cargo.write_text(
                    f"#!{sys.executable}\n"
                    "import os, time\n"
                    "os.write(1, b'OK\\n\\xe2')\n"
                    "time.sleep(5)\n"
                )
                utf8_cargo.chmod(0o755)
                utf8_target = Path(tmp) / "utf8_target"
                with patch.dict(
                    runner.os.environ,
                    {"PATH": f"{fake_bin}{os.pathsep}{old_path}"},
                    clear=False,
                ):
                    with self.assertRaises(runner.KaniSubprocessTimeoutError) as utf8_ctx:
                        runner.kani(["cap::rule"], pg_args, utf8_target, exact=True)
                self.assertEqual(utf8_ctx.exception.output, "OK\n\ufffd")
                self.assertEqual((utf8_target / "output.log").read_text(), "OK\n\ufffd")

                # Runner SIGTERM cancellation regression: SIGTERM sent to the runner's
                # process group must terminate active isolated child/grandchild workers,
                # write a failed JSON report, release locks, and exit 143.
                term_ready = Path(tmp) / "term_ready.marker"
                term_survived = Path(tmp) / "term_survived.marker"
                term_report = Path(tmp) / "term_report.json"
                term_target = Path(tmp) / "term_target"
                term_cargo = fake_bin / "cargo"
                term_worker = (
                    "import pathlib, signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"pathlib.Path({str(term_ready)!r}).write_text('ready\\n'); "
                    "time.sleep(1.5); "
                    f"pathlib.Path({str(term_survived)!r}).write_text('survived\\n')"
                )
                term_cargo.write_text(
                    f"#!{sys.executable}\n"
                    "import subprocess, sys, time\n"
                    "if '--version' in sys.argv:\n"
                    "    print('Kani Rust Verifier 0.68.0 (cargo plugin)')\n"
                    "    sys.exit(0)\n"
                    "if 'metadata' in sys.argv:\n"
                    "    print('{}')\n"
                    "    sys.exit(0)\n"
                    f"subprocess.Popen([sys.executable, '-c', {term_worker!r}])\n"
                    "time.sleep(5)\n"
                )
                term_cargo.chmod(0o755)
                term_env = dict(os.environ)
                term_env["PATH"] = f"{fake_bin}{os.pathsep}{old_path}"
                term_proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(runner.__file__),
                        "--target-dir",
                        str(term_target),
                        "--output",
                        str(term_report),
                        "--rule",
                        "cap",
                    ],
                    env=term_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                deadline = time.monotonic() + 5.0
                while not term_ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(term_ready.exists(), "SIGTERM worker failed to start")
                os.killpg(term_proc.pid, signal.SIGTERM)
                term_proc.communicate(timeout=5.0)
                self.assertEqual(term_proc.returncode, 128 + int(signal.SIGTERM))
                self.assertTrue(term_report.exists())
                self.assertEqual(json.loads(term_report.read_text())["status"], "failed")
                time.sleep(1.7)
                self.assertFalse(
                    term_survived.exists(),
                    "descendant worker survived SIGTERM cancellation",
                )

                # Runner SIGINT cancellation during mutation execution must immediately
                # terminate worker subprocess groups instead of waiting for completion.
                int_ready = Path(tmp) / "int_ready.marker"
                int_survived = Path(tmp) / "int_survived.marker"
                int_report = Path(tmp) / "int_report.json"
                int_target = Path(tmp) / "int_target"
                int_cargo = fake_bin / "cargo"
                int_worker = (
                    "import pathlib, signal, time; "
                    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"pathlib.Path({str(int_ready)!r}).write_text('ready\\n'); "
                    "time.sleep(2.0); "
                    f"pathlib.Path({str(int_survived)!r}).write_text('survived\\n')"
                )
                int_cargo.write_text(
                    f"#!{sys.executable}\n"
                    "import os, subprocess, sys, time\n"
                    "if '--version' in sys.argv:\n"
                    "    print('Kani Rust Verifier 0.68.0 (cargo plugin)')\n"
                    "    sys.exit(0)\n"
                    "if 'metadata' in sys.argv:\n"
                    "    print('{}')\n"
                    "    sys.exit(0)\n"
                    "if 'KANI_MUTATION_FILE' not in os.environ:\n"
                    "    harnesses = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == '--harness']\n"
                    "    for h in harnesses:\n"
                    "        print(f'Checking harness {h}...')\n"
                    "        print(' ** 0 of 4 failed')\n"
                    "        print(' ** 1 of 1 cover properties satisfied')\n"
                    "        print('VERIFICATION:- SUCCESSFUL')\n"
                    "        print('Verification Time: 0.1s')\n"
                    "    print(f'Complete - {len(harnesses)} successfully verified harnesses, 0 failures, {len(harnesses)} total.')\n"
                    "    sys.exit(0)\n"
                    f"subprocess.Popen([sys.executable, '-c', {int_worker!r}])\n"
                    "time.sleep(5)\n"
                )
                int_cargo.chmod(0o755)
                int_proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(runner.__file__),
                        "--mutations",
                        "--jobs",
                        "2",
                        "--target-dir",
                        str(int_target),
                        "--output",
                        str(int_report),
                        "--rule",
                        "ebpf",
                    ],
                    env=term_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                deadline = time.monotonic() + 5.0
                while not int_ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(int_ready.exists(), "SIGINT mutation worker failed to start")
                t_sig = time.monotonic()
                os.killpg(int_proc.pid, signal.SIGINT)
                int_proc.communicate(timeout=5.0)
                elapsed_cancel = time.monotonic() - t_sig
                self.assertEqual(int_proc.returncode, 128 + int(signal.SIGINT))
                self.assertLess(
                    elapsed_cancel,
                    1.5,
                    "SIGINT waited for mutation worker instead of cancelling immediately",
                )
                self.assertTrue(int_report.exists())
                self.assertEqual(json.loads(int_report.read_text())["status"], "failed")
                time.sleep(2.1)
                self.assertFalse(
                    int_survived.exists(),
                    "mutation worker survived SIGINT cancellation",
                )

                # Deterministic startup-cancellation regression: SIGTERM delivered
                # immediately after Popen() returns (before registration) must still
                # terminate and reap the child without leaking it into _ACTIVE_PROCS.
                startup_marker = Path(tmp) / "startup_survived.marker"
                launched = []
                fired = {"done": False}
                target_code = runner._run_command_with_process_group.__code__

                def startup_trace(frame, event, _arg):
                    if (
                        event == "line"
                        and frame.f_code is target_code
                        and not fired["done"]
                        and frame.f_locals.get("proc") is not None
                    ):
                        launched.append(frame.f_locals["proc"])
                        fired["done"] = True
                        signal.raise_signal(signal.SIGTERM)
                    return startup_trace

                @contextmanager
                def _with_trace(trace_fn):
                    prev_trace = sys.gettrace()
                    sys.settrace(trace_fn)
                    try:
                        yield
                    finally:
                        sys.settrace(prev_trace)

                with runner._install_signal_handlers(), _with_trace(startup_trace):
                    with self.assertRaises(runner.RunnerInterruptedError):
                        runner._run_command_with_process_group(
                            [
                                sys.executable,
                                "-c",
                                (
                                    "import pathlib, time; time.sleep(0.6); "
                                    f"pathlib.Path({str(startup_marker)!r}).write_text('alive\\n')"
                                ),
                            ],
                            cwd=runner.HERE,
                            env=runner._subprocess_env(),
                            timeout=5,
                            merge_stderr=True,
                        )
                self.assertEqual(len(launched), 1)
                self.assertIsNotNone(launched[0].poll())
                self.assertEqual(len(runner._ACTIVE_PROCS), 0)
                time.sleep(0.8)
                self.assertFalse(
                    startup_marker.exists(),
                    "subprocess spawned before registration survived startup SIGTERM",
                )

                # Nested cancellation signal regression: SIGINT delivered inside the
                # SIGTERM handler must never deadlock and must restore any outer tracer.
                nested_fired = {"done": False}

                def outer_sentinel_trace(frame, event, _arg):
                    return outer_sentinel_trace

                def nested_trace(frame, event, _arg):
                    if (
                        event == "line"
                        and frame.f_code.co_name == "_on_sigterm"
                        and not nested_fired["done"]
                    ):
                        nested_fired["done"] = True
                        signal.raise_signal(signal.SIGINT)
                    return nested_trace

                with _with_trace(outer_sentinel_trace):
                    with runner._install_signal_handlers(), _with_trace(nested_trace):
                        with self.assertRaises((KeyboardInterrupt, runner.RunnerInterruptedError)):
                            signal.raise_signal(signal.SIGTERM)
                    self.assertIs(sys.gettrace(), outer_sentinel_trace)
                self.assertTrue(nested_fired["done"])

                # Interrupted report publication regression: SIGINT during a locked
                # write must keep all report writes inside _publication_lock, and
                # SIGINT while waiting for _publication_lock must never write unlocked.
                pub_events = []
                lock_held = {"value": False}
                orig_write_atomic = runner._write_json_atomic
                contract_pub = runner.load_json_strict((runner.HERE / "rules.json").read_text())
                runner_file = Path(runner.__file__).resolve()
                runner_key = runner_file.relative_to(runner.REPO_ROOT).as_posix()
                runner_sha = hashlib.sha256(runner_file.read_bytes()).hexdigest()
                good_ver_pub = subprocess.CompletedProcess(
                    ["cargo", "kani", "--version"],
                    0,
                    "Kani Rust Verifier 0.68.0 (cargo plugin)\n",
                    "",
                )
                pub_target = Path(tmp) / "pub_int_target"
                pub_out = Path(tmp) / "pub_int_report.json"

                @contextmanager
                def tracked_pub_lock(_td, *, on_release_error=None):
                    lock_held["value"] = True
                    try:
                        yield io.StringIO()
                    finally:
                        lock_held["value"] = False

                def interrupting_write(path, payload):
                    pub_events.append((payload["status"], lock_held["value"]))
                    if payload["status"] == "passed":
                        signal.raise_signal(signal.SIGINT)
                    orig_write_atomic(path, payload)

                with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                    runner, "_target_lock"
                ), patch.object(
                    runner,
                    "_load_locked_contract",
                    return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                ), patch.object(
                    runner,
                    "compute_evidence_sha256",
                    return_value={"a": "1", runner_key: runner_sha},
                ), patch.object(runner, "check_cargo_lock"), patch.object(
                    runner, "_run_command_with_process_group", return_value=good_ver_pub
                ), patch.object(
                    runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                ), patch.object(
                    runner, "_write_json_atomic", side_effect=interrupting_write
                ):
                    rc_pub_int = runner.main(
                        ["--target-dir", str(pub_target), "--output", str(pub_out)]
                    )
                self.assertEqual(rc_pub_int, 128 + int(signal.SIGINT))
                self.assertEqual(pub_events, [("passed", True), ("failed", True)])
                self.assertEqual(json.loads(pub_out.read_text())["status"], "failed")

                # Interruption while waiting to acquire _publication_lock must NOT write unlocked.
                unlocked_writes = []

                @contextmanager
                def interrupted_pub_lock(_td, *, on_release_error=None):
                    signal.raise_signal(signal.SIGINT)
                    yield io.StringIO()

                with patch.object(
                    runner, "_publication_lock", interrupted_pub_lock
                ), patch.object(
                    runner, "_write_json_atomic", side_effect=lambda *a: unlocked_writes.append(a)
                ):
                    rc_wait_int = runner.main(
                        ["--target-dir", str(pub_target), "--output", str(pub_out)]
                    )
                self.assertEqual(rc_wait_int, 128 + int(signal.SIGINT))
                self.assertEqual(unlocked_writes, [])

                # SIGTERM during publication-lock release after successful commit must
                # keep exit code, console status, and published JSON consistent (MAJOR 2).
                @contextmanager
                def sigterm_on_unlock(_td, *, on_release_error=None):
                    yield None
                    signal.raise_signal(signal.SIGTERM)

                unlock_stdout = io.StringIO()
                with patch.object(runner, "_publication_lock", sigterm_on_unlock), patch.object(
                    runner, "_target_lock"
                ), patch.object(
                    runner,
                    "_load_locked_contract",
                    return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                ), patch.object(
                    runner,
                    "compute_evidence_sha256",
                    return_value={"a": "1", runner_key: runner_sha},
                ), patch.object(runner, "check_cargo_lock"), patch.object(
                    runner, "_run_command_with_process_group", return_value=good_ver_pub
                ), patch.object(
                    runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                ), redirect_stdout(unlock_stdout):
                    rc_unlock_term = runner.main(
                        ["--target-dir", str(pub_target), "--output", str(pub_out)]
                    )
                self.assertEqual(rc_unlock_term, 0)
                self.assertIn("PASSED:", unlock_stdout.getvalue())
                self.assertEqual(json.loads(pub_out.read_text())["status"], "passed")
                self.assertEqual(runner._DEFER_DEPTH, 0)

                # SIGTERM injected right after _publish_under_lock returns (before unlock)
                # or during final console print must ALSO remain consistent (0 / PASSED / passed)
                # with no uncaught RunnerInterruptedError and balanced _DEFER_DEPTH.
                for post_commit_stage in ("after_publish_return", "final_print"):
                    with self.subTest(post_commit_stage=post_commit_stage):
                        pc_fired = {"done": False}
                        pc_seen_pub = {"done": False}
                        main_code = runner.main.__code__
                        pc_stdout = io.StringIO()

                        def pc_write(path, payload):
                            orig_write_atomic(path, payload)
                            pc_seen_pub["done"] = True

                        def pc_trace(frame, event, _arg):
                            if (
                                not pc_fired["done"]
                                and pc_seen_pub["done"]
                                and frame.f_code is main_code
                                and event == "line"
                            ):
                                if (
                                    post_commit_stage == "after_publish_return"
                                    and lock_held["value"]
                                ):
                                    pc_fired["done"] = True
                                    signal.raise_signal(signal.SIGTERM)
                                elif (
                                    post_commit_stage == "final_print"
                                    and not lock_held["value"]
                                ):
                                    pc_fired["done"] = True
                                    signal.raise_signal(signal.SIGTERM)
                            return pc_trace

                        with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                            runner, "_target_lock"
                        ), patch.object(
                            runner,
                            "_load_locked_contract",
                            return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                        ), patch.object(
                            runner,
                            "compute_evidence_sha256",
                            return_value={"a": "1", runner_key: runner_sha},
                        ), patch.object(runner, "check_cargo_lock"), patch.object(
                            runner, "_run_command_with_process_group", return_value=good_ver_pub
                        ), patch.object(
                            runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                        ), patch.object(
                            runner, "_write_json_atomic", side_effect=pc_write
                        ), redirect_stdout(pc_stdout), _with_trace(pc_trace):
                            rc_pc = runner.main(
                                ["--target-dir", str(pub_target), "--output", str(pub_out)]
                            )
                        self.assertTrue(pc_fired["done"])
                        self.assertEqual(rc_pc, 0)
                        self.assertIn("PASSED:", pc_stdout.getvalue())
                        self.assertEqual(json.loads(pub_out.read_text())["status"], "passed")
                        self.assertEqual(runner._DEFER_DEPTH, 0)

                # Pre-publication SIGTERM right at the entry of the publication finalizer
                # or `_publish_under_lock()` must overwrite any stale `passed` report under
                # lock rather than leaving stale `passed` on disk (MAJOR 1).
                for pre_pub_stage in ("before_publish_call", "entering_publish_fn"):
                    with self.subTest(pre_pub_stage=pre_pub_stage):
                        pub_out.write_text('{"status": "passed", "stale": true}\n')
                        pre_fired = {"done": False}
                        pre_events = []
                        pre_stdout = io.StringIO()
                        main_code = runner.main.__code__

                        def pre_write(path, payload):
                            pre_events.append((payload["status"], lock_held["value"]))
                            orig_write_atomic(path, payload)

                        def pre_trace(frame, event, _arg):
                            if not pre_fired["done"]:
                                if (
                                    pre_pub_stage == "before_publish_call"
                                    and event == "line"
                                    and frame.f_code is main_code
                                    and frame.f_locals.get("report", {}).get("status") == "passed"
                                ):
                                    pre_fired["done"] = True
                                    signal.raise_signal(signal.SIGTERM)
                                elif (
                                    pre_pub_stage == "entering_publish_fn"
                                    and event == "call"
                                    and frame.f_code.co_name == "_publish_under_lock"
                                ):
                                    pre_fired["done"] = True
                                    signal.raise_signal(signal.SIGTERM)
                            return pre_trace

                        with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                            runner, "_target_lock"
                        ), patch.object(
                            runner,
                            "_load_locked_contract",
                            return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                        ), patch.object(
                            runner,
                            "compute_evidence_sha256",
                            return_value={"a": "1", runner_key: runner_sha},
                        ), patch.object(runner, "check_cargo_lock"), patch.object(
                            runner, "_run_command_with_process_group", return_value=good_ver_pub
                        ), patch.object(
                            runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                        ), patch.object(
                            runner, "_write_json_atomic", side_effect=pre_write
                        ), redirect_stdout(pre_stdout), _with_trace(pre_trace):
                            rc_pre = runner.main(
                                ["--target-dir", str(pub_target), "--output", str(pub_out)]
                            )
                        self.assertTrue(pre_fired["done"])
                        self.assertEqual(rc_pre, 128 + int(signal.SIGTERM))
                        self.assertIn("FAILED:", pre_stdout.getvalue())
                        self.assertTrue(pre_events)
                        self.assertTrue(all(held for _status, held in pre_events))
                        final_pre = json.loads(pub_out.read_text())
                        self.assertEqual(final_pre["status"], "failed")
                        self.assertNotIn("stale", final_pre)
                        self.assertEqual(runner._DEFER_DEPTH, 0)

                # Repeated SIGTERM (first during proof execution, second both at entry to
                # `_publish_under_lock` AND at entry to `_defer_cancellation` inside it)
                # must STILL overwrite any stale `passed` report under lock rather than
                # returning with 0 writes.
                for second_point in ("publish_entry", "defer_entry"):
                    with self.subTest(repeated_sigterm=second_point):
                        pub_out.write_text('{"status": "passed", "stale": true}\n')
                        rep_events = []
                        rep_state = {"in_pub": False, "second_sent": False}

                        def prove_sigterm(_contract, _args, meta_out=None):
                            signal.raise_signal(signal.SIGTERM)
                            return True, {}

                        def rep_write(path, payload):
                            rep_events.append((payload["status"], lock_held["value"]))
                            orig_write_atomic(path, payload)

                        def rep_trace(frame, event, _arg):
                            if event == "call" and frame.f_code.co_name == "_publish_under_lock":
                                rep_state["in_pub"] = True
                                if second_point == "publish_entry" and not rep_state["second_sent"]:
                                    rep_state["second_sent"] = True
                                    signal.raise_signal(signal.SIGTERM)
                            elif (
                                second_point == "defer_entry"
                                and rep_state["in_pub"]
                                and not rep_state["second_sent"]
                                and event == "call"
                                and frame.f_code.co_name == "_defer_cancellation"
                            ):
                                rep_state["second_sent"] = True
                                signal.raise_signal(signal.SIGTERM)
                            return rep_trace

                        with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                            runner, "_target_lock"
                        ), patch.object(
                            runner,
                            "_load_locked_contract",
                            return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                        ), patch.object(
                            runner,
                            "compute_evidence_sha256",
                            return_value={"a": "1", runner_key: runner_sha},
                        ), patch.object(runner, "check_cargo_lock"), patch.object(
                            runner, "_run_command_with_process_group", return_value=good_ver_pub
                        ), patch.object(
                            runner, "prove", side_effect=prove_sigterm
                        ), patch.object(
                            runner, "_write_json_atomic", side_effect=rep_write
                        ), _with_trace(rep_trace):
                            rc_rep = runner.main(
                                ["--target-dir", str(pub_target), "--output", str(pub_out)]
                            )
                        self.assertTrue(rep_state["second_sent"])
                        self.assertEqual(rc_rep, 128 + int(signal.SIGTERM))
                        self.assertEqual(rep_events, [("failed", True)])
                        final_rep = json.loads(pub_out.read_text())
                        self.assertEqual(final_rep["status"], "failed")
                        self.assertNotIn("stale", final_rep)
                        self.assertEqual(runner._DEFER_DEPTH, 0)

                # SIGTERM injected immediately after `_publish_report()` returns inside
                # `_publish_under_lock()` AND at the `call` event to `_enter_post_commit_deferral()`
                # after the first report write must keep exit code, console, and JSON consistent.
                for pw_point in ("post_write_line", "post_commit_deferral_call"):
                    with self.subTest(post_write_point=pw_point):
                        post_write_events = []
                        post_write_state = {"fired": False}
                        post_write_stdout = io.StringIO()

                        def post_write_fn(path, payload):
                            post_write_events.append((payload["status"], lock_held["value"]))
                            orig_write_atomic(path, payload)

                        def post_write_trace(frame, event, _arg):
                            if not post_write_state["fired"] and len(post_write_events) == 1:
                                if (
                                    pw_point == "post_write_line"
                                    and event == "line"
                                    and frame.f_code.co_name == "_publish_under_lock"
                                ) or (
                                    pw_point == "post_commit_deferral_call"
                                    and event == "call"
                                    and frame.f_code.co_name == "_enter_post_commit_deferral"
                                ):
                                    post_write_state["fired"] = True
                                    signal.raise_signal(signal.SIGTERM)
                            return post_write_trace

                        with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                            runner, "_target_lock"
                        ), patch.object(
                            runner,
                            "_load_locked_contract",
                            return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                        ), patch.object(
                            runner,
                            "compute_evidence_sha256",
                            return_value={"a": "1", runner_key: runner_sha},
                        ), patch.object(runner, "check_cargo_lock"), patch.object(
                            runner, "_run_command_with_process_group", return_value=good_ver_pub
                        ), patch.object(
                            runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                        ), patch.object(
                            runner, "_write_json_atomic", side_effect=post_write_fn
                        ), redirect_stdout(post_write_stdout), _with_trace(post_write_trace):
                            rc_pw = runner.main(
                                ["--target-dir", str(pub_target), "--output", str(pub_out)]
                            )
                        self.assertTrue(post_write_state["fired"])
                        self.assertEqual(rc_pw, 128 + int(signal.SIGTERM))
                        self.assertIn("FAILED:", post_write_stdout.getvalue())
                        self.assertEqual(post_write_events, [("passed", True), ("failed", True)])
                        self.assertEqual(json.loads(pub_out.read_text())["status"], "failed")
                        self.assertEqual(runner._DEFER_DEPTH, 0)

                # Close failure AFTER unlock must NOT trigger an unlocked report rewrite (MINOR 2).
                close_events = []

                @contextmanager
                def close_fail_pub_lock(_td, *, on_release_error=None):
                    lock_held["value"] = True
                    close_events.append("lock")
                    try:
                        yield io.StringIO()
                    finally:
                        lock_held["value"] = False
                        close_events.append("unlock")
                        raise OSError("close failed")

                def close_write(path, payload):
                    close_events.append(("write", payload["status"], lock_held["value"]))
                    orig_write_atomic(path, payload)

                with patch.object(runner, "_publication_lock", close_fail_pub_lock), patch.object(
                    runner, "_target_lock"
                ), patch.object(
                    runner,
                    "_load_locked_contract",
                    return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                ), patch.object(
                    runner,
                    "compute_evidence_sha256",
                    return_value={"a": "1", runner_key: runner_sha},
                ), patch.object(runner, "check_cargo_lock"), patch.object(
                    runner, "_run_command_with_process_group", return_value=good_ver_pub
                ), patch.object(
                    runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                ), patch.object(
                    runner, "_write_json_atomic", side_effect=close_write
                ):
                    rc_close = runner.main(
                        ["--target-dir", str(pub_target), "--output", str(pub_out)]
                    )
                self.assertEqual(rc_close, 1)
                self.assertEqual(close_events, ["lock", ("write", "passed", True), "unlock"])

                # Abnormal leader exit (non-zero) with a pipe-detached descendant must
                # still terminate the descendant before returning and deregistering (MAJOR 3).
                early_ready = Path(tmp) / "early_ready.marker"
                early_survived = Path(tmp) / "early_survived.marker"
                early_worker = (
                    "import pathlib, signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"pathlib.Path({str(early_ready)!r}).write_text('ready\\n'); "
                    "time.sleep(0.8); "
                    f"pathlib.Path({str(early_survived)!r}).write_text('survived\\n')"
                )
                early_wrapper = (
                    "import pathlib, subprocess, sys, time\n"
                    f"subprocess.Popen([sys.executable, '-c', {early_worker!r}], "
                    "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                    "deadline = time.monotonic() + 3.0\n"
                    f"p = pathlib.Path({str(early_ready)!r})\n"
                    "while not p.exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.01)\n"
                    "sys.exit(1)\n"
                )
                early_res = runner._run_command_with_process_group(
                    [sys.executable, "-c", early_wrapper],
                    cwd=runner.HERE,
                    env=runner._subprocess_env(),
                    timeout=5,
                    merge_stderr=True,
                )
                self.assertEqual(early_res.returncode, 1)
                self.assertTrue(early_ready.exists())
                self.assertEqual(len(runner._ACTIVE_PROCS), 0)
                time.sleep(1.0)
                self.assertFalse(
                    early_survived.exists(),
                    "pipe-detached descendant survived abnormal leader exit",
                )

                # Exception-handler entry interruption regressions (MAJOR 1):
                # SIGINT arriving right at `except subprocess.TimeoutExpired:` OR
                # right at `except BaseException:` (after SIGTERM) must STILL kill &
                # reap the child before deregistering from _ACTIVE_PROCS.
                for window_kind in ("timeout_entry", "base_exc_entry"):
                    with self.subTest(cleanup_window=window_kind):
                        win_marker = Path(tmp) / f"win_{window_kind}.marker"
                        win_launched = []
                        win_state = {"injected": False, "first_sent": False}
                        run_fn_code = runner._run_command_with_process_group.__code__

                        def win_trace(frame, event, _arg):
                            if frame.f_code is not run_fn_code:
                                return win_trace
                            proc_obj = frame.f_locals.get("proc")
                            if proc_obj is not None and not win_launched:
                                win_launched.append(proc_obj)
                            if (
                                window_kind == "base_exc_entry"
                                and event == "line"
                                and not win_state["first_sent"]
                                and frame.f_locals.get("registered") is True
                            ):
                                win_state["first_sent"] = True
                                signal.raise_signal(signal.SIGTERM)
                            elif (
                                event == "exception"
                                and not win_state["injected"]
                                and proc_obj is not None
                            ):
                                exc_type = _arg[0]
                                want_type = (
                                    subprocess.TimeoutExpired
                                    if window_kind == "timeout_entry"
                                    else runner.RunnerInterruptedError
                                )
                                if issubclass(exc_type, want_type):
                                    win_state["injected"] = True
                                    signal.raise_signal(signal.SIGINT)
                            return win_trace

                        with runner._install_signal_handlers(), _with_trace(win_trace):
                            with self.assertRaises(KeyboardInterrupt):
                                runner._run_command_with_process_group(
                                    [
                                        sys.executable,
                                        "-c",
                                        (
                                            "import pathlib, time; time.sleep(0.6); "
                                            f"pathlib.Path({str(win_marker)!r}).write_text('alive\\n')"
                                        ),
                                    ],
                                    cwd=runner.HERE,
                                    env=runner._subprocess_env(),
                                    timeout=0.12 if window_kind == "timeout_entry" else 5,
                                    merge_stderr=True,
                                )
                        self.assertTrue(win_state["injected"])
                        self.assertEqual(len(win_launched), 1)
                        self.assertIsNotNone(win_launched[0].poll())
                        self.assertEqual(len(runner._ACTIVE_PROCS), 0)
                        time.sleep(0.8)
                        self.assertFalse(
                            win_marker.exists(),
                            f"child survived {window_kind} interruption window",
                        )

                # Late deferred cancellation on _defer_cancellation exit during
                # _publish_under_lock must NOT return exit code 0 (MINOR 1).
                late_events = []
                late_fired = {"done": False}
                defer_code = runner._defer_cancellation.__wrapped__.__code__

                def late_write(path, payload):
                    late_events.append((payload["status"], lock_held["value"]))
                    orig_write_atomic(path, payload)

                def late_trace(frame, event, _arg):
                    if (
                        event == "line"
                        and frame.f_code is defer_code
                        and not late_fired["done"]
                        and len(late_events) == 1
                        and runner._DEFER_DEPTH > 0
                    ):
                        late_fired["done"] = True
                        signal.raise_signal(signal.SIGTERM)
                    return late_trace

                with patch.object(runner, "_publication_lock", tracked_pub_lock), patch.object(
                    runner, "_target_lock"
                ), patch.object(
                    runner,
                    "_load_locked_contract",
                    return_value=(contract_pub, {"a": "1", runner_key: runner_sha}),
                ), patch.object(
                    runner,
                    "compute_evidence_sha256",
                    return_value={"a": "1", runner_key: runner_sha},
                ), patch.object(runner, "check_cargo_lock"), patch.object(
                    runner, "_run_command_with_process_group", return_value=good_ver_pub
                ), patch.object(
                    runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
                ), patch.object(
                    runner, "_write_json_atomic", side_effect=late_write
                ), _with_trace(late_trace):
                    rc_late = runner.main(
                        ["--target-dir", str(pub_target), "--output", str(pub_out)]
                    )
                self.assertTrue(late_fired["done"])
                self.assertEqual(rc_late, 128 + int(signal.SIGTERM))
                self.assertEqual(late_events, [("passed", True), ("failed", True)])
                self.assertEqual(json.loads(pub_out.read_text())["status"], "failed")

                # Pending SIGTERM during failed Popen startup (FileNotFoundError) must
                # propagate RunnerInterruptedError instead of being swallowed (MINOR 2).
                fail_start_fired = {"done": False}
                run_fn_code = runner._run_command_with_process_group.__code__

                def fail_start_trace(frame, event, _arg):
                    if (
                        event == "line"
                        and frame.f_code is run_fn_code
                        and not fail_start_fired["done"]
                        and runner._DEFER_DEPTH > 0
                    ):
                        fail_start_fired["done"] = True
                        signal.raise_signal(signal.SIGTERM)
                    return fail_start_trace

                with runner._install_signal_handlers(), _with_trace(fail_start_trace):
                    with self.assertRaises(runner.RunnerInterruptedError):
                        runner._run_command_with_process_group(
                            [str(Path(tmp) / "no_such_binary_kani")],
                            cwd=runner.HERE,
                            env=runner._subprocess_env(),
                            timeout=5,
                            merge_stderr=True,
                        )
                self.assertTrue(fail_start_fired["done"])

        # Real Cargo lockfile validation on a temporary crate without Cargo.lock must fail
        # and must not create a lockfile.
        if shutil.which("cargo"):
            with tempfile.TemporaryDirectory() as tmp:
                crate = Path(tmp)
                (crate / "src").mkdir()
                (crate / "src/lib.rs").write_text("pub fn x() {}\n")
                (crate / "Cargo.toml").write_text(
                    '[package]\nname = "lock_probe"\nversion = "0.1.0"\nedition = "2021"\n'
                )
                with self.assertRaises(runner.RunnerError):
                    runner.check_cargo_lock(cwd=crate)
                self.assertFalse((crate / "Cargo.lock").exists())

    def test_prove_rejects_unexpected_declared_harness_and_tracks_selected_count(self):
        contract = {
            "kani": "0.68.0",
            "rules": {"cap": {"a": [], "b": []}},
            "slow": [],
            "cover_rules": [],
            "mutations": [],
        }
        args = argparse.Namespace(
            rule=["cap::a"],
            slow=False,
            jobs=1,
            timeout=60,
            solver="minisat",
            target_dir=Path("/tmp/kani-prove-test"),
        )
        extra_output = session_output(
            [harness_block(name="cap::proofs::a"), harness_block(name="cap::proofs::b")],
            passed=2,
            failed=0,
            total=2,
        )
        meta = {}
        with patch.object(runner, "kani", return_value=(0, extra_output)):
            ok, results = runner.prove(contract, args, meta_out=meta)
            self.assertFalse(ok)
            self.assertEqual(results["cap::b"][0], "unexpected")
            self.assertEqual(meta["selected_count"], 1)
            self.assertTrue(meta["errors"])

        truncated = harness_block(name="cap::proofs::a")
        meta = {}
        with patch.object(runner, "kani", return_value=(0, truncated)):
            ok, _ = runner.prove(contract, args, meta_out=meta)
            self.assertFalse(ok)
            self.assertTrue(meta["errors"])

        good = session_output([harness_block(name="cap::proofs::a")], passed=1, failed=0, total=1)
        meta = {}
        with patch.object(runner, "kani", return_value=(0, good)):
            ok, results = runner.prove(contract, args, meta_out=meta)
            self.assertTrue(ok)
            self.assertEqual(results, {"cap::a": ("proven", 0.1)})
            self.assertEqual(meta["selected_count"], 1)
            self.assertEqual(meta["executed_count"], 1)

    def test_mutations_baseline_exit_codes_build_error_and_worker_exceptions(self):
        contract = {
            "kani": "0.68.0",
            "rules": {
                "ebpf": {
                    "helper_calls_are_safe": ["map_update", "map_update_irq"],
                }
            },
            "slow": [],
            "cover_rules": ["ebpf::helper_calls_are_safe"],
            "mutations": [
                {
                    "bug": "update bug",
                    "file": "kernel_core/ebpf.rs",
                    "from": "old",
                    "to": "new",
                    "caught_by": "ebpf::helper_calls_are_safe::map_update",
                }
            ],
        }
        args = argparse.Namespace(
            rule=[],
            slow=False,
            jobs=1,
            timeout=60,
            solver="minisat",
            target_dir=Path("/tmp/kani-mut-test"),
        )
        baseline_out = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
            ],
            passed=1,
            failed=0,
            total=1,
        )
        mut_out = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
            ],
            passed=0,
            failed=1,
            total=1,
            failed_for=("ebpf::proofs::helper_calls_are_safe::map_update",),
        )

        # Failed baseline prevents mutation subprocess execution.
        with patch.object(runner, "prove", return_value=(False, {})), patch.object(
            runner, "kani"
        ) as kani_mock:
            ok, payload = runner.mutate(contract, args)
            self.assertFalse(ok)
            self.assertEqual(payload["baseline"]["status"], "failed")
            kani_mock.assert_not_called()

        # Exact baseline targeting + mutation target dir + exact flag.
        calls = []

        def fake_kani(wanted, _args, target, extra_env=None, exact=False):
            calls.append((list(wanted), target.name, extra_env, exact))
            return (0, baseline_out) if extra_env is None else (1, mut_out)

        with patch.object(runner, "kani", side_effect=fake_kani):
            ok, payload = runner.mutate(contract, args)
        self.assertTrue(ok)
        self.assertEqual(payload["selected_mutations"], 1)
        self.assertEqual(payload["attempted_mutations"], 1)
        self.assertEqual(payload["executed_mutations"], 1)
        self.assertEqual(
            calls[0],
            (["ebpf::helper_calls_are_safe::map_update"], "mutations-baseline", None, True),
        )
        self.assertEqual(calls[1][1], "mutation-0")
        self.assertTrue(calls[1][3])

        # Exit codes 0/137, truncated output, surviving proof, and build error (0 executed).
        truncated_mut = harness_block(
            name="ebpf::proofs::helper_calls_are_safe::map_update",
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            cover=" ** 1 of 1 cover properties satisfied",
            duration=None,
        )
        for code, text, expected_executed in [
            (0, mut_out, 1),
            (137, mut_out, 1),
            (1, truncated_mut, 1),
            (0, baseline_out, 1),
            (101, "error: could not compile `nilix-kani-proofs`\n", 0),
        ]:
            with self.subTest(code=code, expected_executed=expected_executed):
                with patch.object(
                    runner,
                    "kani",
                    side_effect=lambda w, a, t, extra_env=None, exact=False, c=code, tx=text: (
                        (0, baseline_out) if extra_env is None else (c, tx)
                    ),
                ):
                    ok, payload = runner.mutate(contract, args)
                self.assertFalse(ok)
                self.assertEqual(payload["executed_mutations"], expected_executed)
                self.assertTrue(payload["errors"])

        # Mandatory cover enforcement in proof and mutation workflows (missing, unsatisfied, satisfied, exempt).
        no_cover_mut = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=None,
                )
            ],
            passed=0,
            failed=1,
            total=1,
            failed_for=("ebpf::proofs::helper_calls_are_safe::map_update",),
        )
        unsat_cover_mut = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 0 of 1 cover properties satisfied (1 unreachable)",
                )
            ],
            passed=0,
            failed=1,
            total=1,
            failed_for=("ebpf::proofs::helper_calls_are_safe::map_update",),
        )
        undet_cover_mut = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 0 of 1 cover properties satisfied (1 undetermined)",
                )
            ],
            passed=0,
            failed=1,
            total=1,
            failed_for=("ebpf::proofs::helper_calls_are_safe::map_update",),
        )
        for label, mtext in (
            ("missing_cover", no_cover_mut),
            ("unsatisfied_without_exemption", unsat_cover_mut),
            ("undetermined_cover", undet_cover_mut),
        ):
            with self.subTest(cover_case=label):
                with patch.object(
                    runner,
                    "kani",
                    side_effect=lambda w, a, t, extra_env=None, exact=False, tx=mtext: (
                        (0, baseline_out) if extra_env is None else (1, tx)
                    ),
                ):
                    ok, payload = runner.mutate(contract, args)
                self.assertFalse(ok)
                self.assertNotEqual(payload["mutations"]["update bug"], "caught")

        exempt_contract = json.loads(json.dumps(contract))
        exempt_contract["mutations"][0]["allow_unsatisfied_cover"] = True
        with patch.object(
            runner,
            "kani",
            side_effect=lambda w, a, t, extra_env=None, exact=False: (
                (0, baseline_out) if extra_env is None else (1, unsat_cover_mut)
            ),
        ):
            ok, payload = runner.mutate(exempt_contract, args)
        self.assertTrue(ok)
        self.assertEqual(payload["mutations"]["update bug"], "caught")
        for label, mtext in (("exempt_missing", no_cover_mut), ("exempt_undetermined", undet_cover_mut)):
            with self.subTest(cover_case=label):
                with patch.object(
                    runner,
                    "kani",
                    side_effect=lambda w, a, t, extra_env=None, exact=False, tx=mtext: (
                        (0, baseline_out) if extra_env is None else (1, tx)
                    ),
                ):
                    ok, _ = runner.mutate(exempt_contract, args)
                self.assertFalse(ok)

        # Premature failed-harness summary and infra diagnostics in mutation mode must NEVER count as caught.
        premature_mut = (
            "Checking harness ebpf::proofs::helper_calls_are_safe::map_update...\n"
            "Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
            " ** 1 of 4 failed\n"
            " ** 1 of 1 cover properties satisfied\n"
            "Failed Checks: assertion failed\n"
            "VERIFICATION:- FAILED\n"
            "Verification Time: 0.1s\n"
            "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
        )
        premature_interleaved = (
            "Thread 1: Checking harness ebpf::proofs::helper_calls_are_safe::map_update...\n"
            "Thread 2: Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
            "Thread 1:  ** 1 of 4 failed\n"
            "Thread 1:  ** 1 of 1 cover properties satisfied\n"
            "Thread 1: Failed Checks: assertion failed\n"
            "Thread 1: VERIFICATION:- FAILED\n"
            "Thread 1: Verification Time: 0.1s\n"
            "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
        )
        for bad_mut_case, bad_mut_text in (
            ("premature_failed_for", premature_mut),
            ("premature_interleaved", premature_interleaved),
            (
                "failed_check_timeout",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("CBMC timed out. You may want to rerun your proof with a larger timeout",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "failed_check_oom",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("CBMC appears to have run out of memory.",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "failed_check_rustc_code",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("error[E0308]: mismatched types",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "standalone_rustc_code",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("error[E0308]: mismatched types",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "ansi_color_rustc_standalone",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("\x1b[1m\x1b[91merror[E0308]\x1b[0m\x1b[1m: mismatched types\x1b[0m",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "ansi_color_rustc_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("\x1b[1m\x1b[91merror[E0308]\x1b[0m\x1b[1m: mismatched types\x1b[0m",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "standalone_status_undetermined",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("    - Status: UNDETERMINED",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "standalone_checkstatus_unknown",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("CheckStatus::Unknown",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "standalone_status_undetermined_multi_space",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("    - Status:  UNDETERMINED",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "failed_check_status_error_nospace",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("Status:ERROR",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "worker_prefixed_first_failed_for",
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
                + "Thread 2: Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
                + "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n",
            ),
            (
                "nested_thread_prefix_hidden_verdict",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("Thread 0: Thread 1: VERIFICATION:- SUCCESSFUL",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "thread_prefix_in_failed_for_phase",
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
                + "Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
                + "Thread 2:\n"
                + "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n",
            ),
            (
                "tab_thread_prefix_hidden_verdict",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("Thread\t1: VERIFICATION:- SUCCESSFUL",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "double_space_failed_checks",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("Failed  Checks: extra",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "double_space_checking_harness",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("Checking  harness cap::proofs::extra...",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "double_space_cbmc_failed_diagnostic",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("assertion failed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=("CBMC  failed with status 6",),
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "double_space_verification_failed_for",
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
                + "Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
                + "Verification  failed for - cap::proofs::extra\n"
                + "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n",
            ),
            (
                "spaced_error_colon_diagnostic",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("error : solver crashed",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "spaced_error_code_colon_diagnostic",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("error[E0308] : mismatched types",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "ansi_colon_sgr_error_diagnostic",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("\x1b[38:2:1:2:3merror: compiler failed\x1b[0m",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "cbmc_timeout_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("CBMC timeout",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "cbmc_colon_timed_out_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("CBMC: timed out",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "embedded_verification_marker_in_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("VERIFICATION:- SUCCESSFUL",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "embedded_time_marker_in_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("Verification Time: 0.4s",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "embedded_failed_checks_marker_in_failed_check",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("Failed Checks:",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "infra_failed_check_records_diagnostics",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("CBMC failed with status 6",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "error_followed_by_absolute_rust_path",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("error: ::foo::bar is unavailable",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
            (
                "error_code_followed_by_absolute_rust_path",
                session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="FAILED",
                            failed_checks=("error[E0308]: ::foo::T is not assignable",),
                            summary=" ** 1 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                        )
                    ],
                    0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
                ),
            ),
        ):
            with self.subTest(bad_mut_case=bad_mut_case):
                with patch.object(
                    runner,
                    "kani",
                    side_effect=lambda w, a, t, extra_env=None, exact=False, tx=bad_mut_text: (
                        (0, baseline_out) if extra_env is None else (1, tx)
                    ),
                ):
                    ok, payload = runner.mutate(contract, args)
                self.assertFalse(ok)
                self.assertNotEqual(payload["mutations"]["update bug"], "caught")
                self.assertTrue(payload["mutation_details"]["update bug"]["errors"])
                self.assertTrue(payload["errors"])

        # Harness diagnostics must be preserved even when another error (e.g. exit code 137) is also present.
        infra_mut_out = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("CBMC failed with status 6",),
                    summary=" ** 1 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
            ],
            0, 1, 1, ("ebpf::proofs::helper_calls_are_safe::map_update",),
        )
        with patch.object(
            runner,
            "kani",
            side_effect=lambda w, a, t, extra_env=None, exact=False: (
                (0, baseline_out) if extra_env is None else (137, infra_mut_out)
            ),
        ):
            ok, payload = runner.mutate(contract, args)
        self.assertFalse(ok)
        errs = payload["mutation_details"]["update bug"]["errors"]
        self.assertTrue(any("unexpected exit code 137" in e for e in errs))
        self.assertTrue(any("CBMC failed with status 6" in e for e in errs))

        # Malformed protocol lines and spaced/ANSI diagnostics fail closed during proof sessions too.
        for bad_proof_case, extra_line in (
            ("no_space_thread_prefix", "Thread1: VERIFICATION:- FAILED"),
            ("missing_colon_verification", "VERIFICATION FAILED"),
            ("missing_colon_failed_checks", "Failed Checks assertion failed"),
            ("spaced_asterisks_summary", " * * 1 of 4 failed"),
            ("spaced_error_colon", "error : solver crashed"),
            ("spaced_error_code_colon", "error[E0308] : mismatched types"),
            ("ansi_colon_sgr_error", "\x1b[38:2:1:2:3merror: compiler failed\x1b[0m"),
            ("error_abs_path", "error: ::foo::bar is unavailable"),
            ("error_code_abs_path", "error[E0308]: ::foo::T is not assignable"),
        ):
            with self.subTest(bad_proof_case=bad_proof_case):
                bad_proof_out = session_output(
                    [
                        harness_block(
                            name="ebpf::proofs::helper_calls_are_safe::map_update",
                            end="SUCCESSFUL",
                            summary=" ** 0 of 4 failed",
                            cover=" ** 1 of 1 cover properties satisfied",
                            extra_lines=(extra_line,),
                        )
                    ],
                    1, 0, 1,
                )
                verdicts, session = runner.parse_session(bad_proof_out)
                self.assertTrue(
                    session["errors"]
                    or verdicts.get("ebpf::helper_calls_are_safe::map_update", ("missing",))[0]
                    != "proven"
                )

        # Bounded numeric parsing rejects huge integers cleanly as tool error without raising.
        huge_int_out = (
            "Checking harness ebpf::proofs::helper_calls_are_safe::map_update...\n"
            f" ** {'9' * 5000} of {'9' * 5000} failed\n"
            " ** 1 of 1 cover properties satisfied\n"
            "Failed Checks: assertion failed\n"
            "VERIFICATION:- FAILED\n"
            "Verification Time: 0.1s\n"
            "Verification failed for - ebpf::proofs::helper_calls_are_safe::map_update\n"
            "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
        )
        with patch.object(
            runner,
            "kani",
            side_effect=lambda w, a, t, extra_env=None, exact=False: (
                (0, baseline_out) if extra_env is None else (1, huge_int_out)
            ),
        ):
            ok, payload = runner.mutate(contract, args)
        self.assertFalse(ok)
        self.assertEqual(payload["mutations"]["update bug"], "missed (tool error)")

        # Worker subprocess exception preserves baseline evidence.
        with patch.object(
            runner,
            "kani",
            side_effect=lambda w, a, t, extra_env=None, exact=False: (
                (0, baseline_out) if extra_env is None else (_ for _ in ()).throw(OSError("disk full"))
            ),
        ):
            ok, payload = runner.mutate(contract, args)
        self.assertFalse(ok)
        self.assertEqual(payload["baseline"]["status"], "passed")
        self.assertEqual(payload["attempted_mutations"], 1)
        self.assertEqual(payload["executed_mutations"], 0)
        self.assertIsNone(payload["mutation_details"]["update bug"]["exit_code"])

        # Genuine post-subprocess parse_session() exception with 2 workers preserves sibling, exit_code, and attempted count.
        two_contract = json.loads(json.dumps(contract))
        two_contract["mutations"].append(
            {
                "bug": "update bug 2",
                "file": "kernel_core/ebpf.rs",
                "from": "old2",
                "to": "new2",
                "caught_by": "ebpf::helper_calls_are_safe::map_update",
            }
        )
        two_args = argparse.Namespace(**vars(args))
        two_args.jobs = 2
        real_parse_session = runner.parse_session

        def flaky_parse_session(output, **kwargs):
            if "TRIGGER_PARSE_BOOM" in output:
                raise ValueError("parse")
            return real_parse_session(output, **kwargs)

        def two_kani(wanted, _args, target, extra_env=None, exact=False):
            if extra_env is None:
                return (0, baseline_out)
            if extra_env.get("KANI_MUTATION_FROM") == "old":
                return (1, "TRIGGER_PARSE_BOOM\n")
            return (1, mut_out)

        with patch.object(runner, "kani", side_effect=two_kani), patch.object(
            runner, "parse_session", side_effect=flaky_parse_session
        ):
            ok, payload = runner.mutate(two_contract, two_args)
        self.assertFalse(ok)
        self.assertEqual(payload["baseline"]["status"], "passed")
        self.assertEqual(payload["selected_mutations"], 2)
        self.assertEqual(payload["attempted_mutations"], 2)
        self.assertEqual(payload["executed_mutations"], 1)
        self.assertEqual(payload["mutations"]["update bug"], "missed (worker error)")
        self.assertEqual(payload["mutations"]["update bug 2"], "caught")
        self.assertEqual(payload["mutation_details"]["update bug"]["exit_code"], 1)
        self.assertFalse(payload["mutation_details"]["update bug"]["harness_executed"])
        self.assertIn("ValueError: parse", payload["mutation_details"]["update bug"]["errors"])

        # Log-write failure after a completed mutation subprocess must preserve exit_code,
        # harness_executed, and complete while still failing closed.
        real_write_atomic = runner._write_text_atomic

        def fail_mutation_log_write(self_path, text):
            if self_path.name == runner.OUTPUT_LOG_FILENAME and "mutation-" in str(self_path.parent):
                raise OSError("disk full")
            return real_write_atomic(self_path, text)

        def fake_subproc_for_log_err(cmd, env=None, **_kwargs):
            if env and "KANI_MUTATION_FILE" in env:
                return subprocess.CompletedProcess(cmd, 1, mut_out, "")
            return subprocess.CompletedProcess(cmd, 0, baseline_out, "")

        with tempfile.TemporaryDirectory() as tmp:
            log_args = argparse.Namespace(**vars(args))
            log_args.target_dir = Path(tmp)
            with patch.object(
                runner, "_run_command_with_process_group", side_effect=fake_subproc_for_log_err
            ), patch.object(runner, "_write_text_atomic", fail_mutation_log_write):
                ok_log, log_payload = runner.mutate(contract, log_args)
        self.assertFalse(ok_log)
        self.assertEqual(log_payload["executed_mutations"], 1)
        mut_detail = log_payload["mutation_details"]["update bug"]
        self.assertEqual(mut_detail["status"], "missed (tool error)")
        self.assertTrue(mut_detail["attempted"])
        self.assertEqual(mut_detail["exit_code"], 1)
        self.assertTrue(mut_detail["harness_executed"])
        self.assertEqual(mut_detail["complete"], {"passed": 0, "failed": 1, "total": 1})
        self.assertTrue(any("disk full" in err for err in mut_detail["errors"]))

        # Subprocess timeout during a mutation fails closed as missed (timed out) and
        # preserves parsed execution metadata when partial/complete output is present.
        for label, timeout_output, expect_executed, expect_complete in (
            ("partial_only", "partial mut\n", False, None),
            (
                "complete_before_timeout",
                mut_out.encode("utf-8"),
                True,
                {"passed": 0, "failed": 1, "total": 1},
            ),
        ):
            def fake_subproc_for_mut_timeout(cmd, env=None, _out=timeout_output, **_kwargs):
                if env and "KANI_MUTATION_FILE" in env:
                    raise subprocess.TimeoutExpired(cmd, 45, output=_out)
                return subprocess.CompletedProcess(cmd, 0, baseline_out, "")

            with self.subTest(mut_timeout=label), tempfile.TemporaryDirectory() as tmp:
                to_args = argparse.Namespace(**vars(args))
                to_args.target_dir = Path(tmp)
                to_args.subprocess_timeout = 45
                with patch.object(
                    runner,
                    "_run_command_with_process_group",
                    side_effect=fake_subproc_for_mut_timeout,
                ):
                    ok_to, to_payload = runner.mutate(contract, to_args)
                self.assertFalse(ok_to)
                self.assertEqual(to_payload["mutations"]["update bug"], "missed (timed out)")
                self.assertEqual(to_payload["executed_mutations"], 1 if expect_executed else 0)
                to_detail = to_payload["mutation_details"]["update bug"]
                self.assertEqual(to_detail["status"], "missed (timed out)")
                self.assertIsNone(to_detail["exit_code"])
                self.assertEqual(to_detail["harness_executed"], expect_executed)
                self.assertEqual(to_detail["complete"], expect_complete)
                self.assertTrue(
                    any("timed out after 45s" in err for err in to_detail["errors"])
                )

        # Exact baseline deduplication and targeted slow-harness inclusion regression:
        # 3 mutations (2 sharing a fast target, 1 targeting a slow case) must prove exactly
        # the 2 deduplicated targets with `--exact` even when `--slow` is False.
        dedup_contract = {
            "kani": "0.68.0",
            "rules": {
                "ebpf": {"helper_calls_are_safe": ["map_update"]},
                "seccomp": {"native_fast_allow": ["len5"]},
            },
            "slow": ["seccomp::native_fast_allow::len5"],
            "cover_rules": ["ebpf::helper_calls_are_safe"],
            "mutations": [
                {
                    "bug": "shared fast bug 1",
                    "file": "kernel_core/ebpf.rs",
                    "from": "old1",
                    "to": "new1",
                    "caught_by": "ebpf::helper_calls_are_safe::map_update",
                },
                {
                    "bug": "shared fast bug 2",
                    "file": "kernel_core/ebpf.rs",
                    "from": "old2",
                    "to": "new2",
                    "caught_by": "ebpf::helper_calls_are_safe::map_update",
                },
                {
                    "bug": "targeted slow bug",
                    "file": "seccomp/types.rs",
                    "from": "old3",
                    "to": "new3",
                    "caught_by": "seccomp::native_fast_allow::len5",
                },
            ],
        }
        baseline_calls = []
        dedup_baseline_out = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="SUCCESSFUL",
                    summary=" ** 0 of 4 failed",
                    cover=" ** 1 of 1 cover properties satisfied",
                ),
                harness_block(
                    name="seccomp::proofs::native_fast_allow::len5",
                    end="SUCCESSFUL",
                    summary=" ** 0 of 3 failed",
                ),
            ],
            2, 0, 2,
        )
        slow_mut_out = session_output(
            [
                harness_block(
                    name="seccomp::proofs::native_fast_allow::len5",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 3 failed",
                )
            ],
            0, 1, 1, ("seccomp::proofs::native_fast_allow::len5",),
        )

        def dedup_kani(wanted, _args, target, extra_env=None, exact=False):
            if extra_env is None:
                baseline_calls.append((list(wanted), exact))
                return (0, dedup_baseline_out)
            if wanted == ["seccomp::native_fast_allow::len5"]:
                return (1, slow_mut_out)
            return (1, mut_out)

        dedup_args = argparse.Namespace(**vars(args))
        dedup_args.slow = False
        dedup_args.jobs = 1
        with patch.object(runner, "kani", side_effect=dedup_kani):
            ok, payload = runner.mutate(dedup_contract, dedup_args)
        self.assertTrue(ok)
        self.assertEqual(
            baseline_calls,
            [
                (
                    [
                        "ebpf::helper_calls_are_safe::map_update",
                        "seccomp::native_fast_allow::len5",
                    ],
                    True,
                )
            ],
        )
        self.assertEqual(payload["selected_mutations"], 3)
        self.assertEqual(payload["executed_mutations"], 3)
        self.assertEqual(
            payload["mutations"],
            {
                "shared fast bug 1": "caught",
                "shared fast bug 2": "caught",
                "targeted slow bug": "caught",
            },
        )

        # Duplicate mutation descriptions rejected before running Kani.
        dup_contract = json.loads(json.dumps(contract))
        dup_contract["mutations"].append(dict(dup_contract["mutations"][0]))
        with patch.object(runner, "kani") as mock_kani:
            ok, payload = runner.mutate(dup_contract, args)
            self.assertFalse(ok)
            self.assertTrue(payload["errors"])
            mock_kani.assert_not_called()

    def test_undeclared_handles_comments_char_literals_macros_spacing_and_modules(self):
        # 1. Valid-Rust supported patterns (all distinct declarations, no unresolved macros).
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "cap").mkdir()
            (src / "cap/proofs.rs").write_text(
                "const QUOTE: char = '\"';\n"
                "const BQUOTE: u8 = b'\"';\n"
                "const _: &str = stringify!(#[kani::proof] fn ignored_top_stringify() {});\n"
                "const _: &str = stringify!(use other::emit as stringify;);\n"
                "const _: &str = stringify!(macro_rules! assert { () => {} });\n"
                "mod stringify {}\n"
                "const _: &str = stringify!(ordinary_mod_does_not_shadow_macro);\n"
                "fn helper_with_stringify() {\n"
                "    let _ = stringify!(#[kani::proof] fn ignored_fn_stringify() {});\n"
                "    let _ = stringify!(#[macro_use] mod ignored_macro_use;);\n"
                "}\n"
                "macro_rules! emit_with_inert_stringify { ($a:ident) => { #[kani::proof] fn $a() { let _ = stringify!(#[kani::proof] fn phantom_in_macro() {}); } }; }\n"
                "emit_with_inert_stringify!(macro_inert_stringify_rule);\n"
                "fn helper_fn(_x: u32) {}\n"
                "mod helper_only {\n"
                "    // #[kani::proof]\n"
                "    fn util() {\n"
                "        let _ = \"#[kani::proof] {\";\n"
                "        let _ = stringify!(#[kani::proof] fn ignored_mod_stringify() {});\n"
                "        assert!(true);\n"
                "    }\n"
                "}\n"
                "#[kani::proof]\n"
                "// explanation comment\n"
                "pub fn commented_rule() {}\n"
                "#[kani::proof]\n\n"
                "fn blank_line_rule() {}\n"
                "#[kani :: proof] fn spaced_inline_rule() {}\n"
                "# [kani::proof]\nfn spaced_hash_rule() {}\n"
                "macro_rules! emit_lit { () => { #[kani::proof] fn macro_lit_rule() {} } }\n"
                "emit_lit!();\n"
                "macro_rules!emit_nospace { ($name:ident) => { #[kani::proof] fn $name() {} } }\n"
                "emit_nospace!(macro_nospace_rule);\n"
                "macro_rules! emit_brace { () => { #[kani::proof] fn macro_brace_rule() {} } }\n"
                "emit_brace! {}\n"
                "macro_rules! emit_bracket { () => { #[kani::proof] fn macro_bracket_rule() {} } }\n"
                "emit_bracket![];\n"
                "macro_rules! emit_param { ($name:ident) => { #[kani::proof] fn $name() {} } }\n"
                "emit_param!(macro_param_paren);\n"
                "emit_param! { macro_param_brace }\n"
                "emit_param![macro_param_bracket];\n"
                "emit_param /* comment */ ! { macro_param_spaced_bang }\n"
                "macro_rules! emit_second { ($rule:ident, $name:ident) => { #[kani::proof] fn $name() { $rule(0); } } }\n"
                "emit_second!(helper_fn, macro_second_arg_rule);\n"
                "macro_rules! emit_with_helper_mod { ($helper:ident, $proof:ident) => { mod $helper { pub const N: u32 = 1; } #[kani::proof] fn $proof() { assert!($helper::N == 1); } } }\n"
                "emit_with_helper_mod!(helper_mod_arg, macro_helper_mod_proof);\n"
                "macro_rules! unexpanded_outer { () => { macro_rules! emit_param { ($name:ident) => { 3 } } } }\n"
                "macro_rules! unexpanded_paren ( () => ( macro_rules! emit_param { ($name:ident) => { 4 } } ) );\n"
                "macro_rules! unexpanded_bracket [ () => [ macro_rules! emit_param { ($name:ident) => { 5 } } ] ];\n"
                "emit_param!(still_active_after_nested_defs);\n"
                "macro_rules! prove_for_free_slots { ($r:ident: $($c:ident = $n:literal),+) => { mod $r { $(#[kani::proof] fn $c() {})+ } } }\n"
                "prove_for_free_slots!(macro_mod_rule: free0 = 0);\n"
                "#[kani::proof]\n"
                "fn declared_rule() {}\n"
                "mod split_rule {\n"
                "    #[kani::proof]\n"
                "    fn case_a() {}\n"
                "}\n"
            )
            (src / "newmod").mkdir()
            (src / "newmod/proofs.rs").write_text("#[kani::proof]\nfn hidden_rule() {}\n")
            contract = {"rules": {"cap": {"declared_rule": [], "split_rule": ["case_a"]}}}
            drift = runner.undeclared(contract, src_root=src)
            self.assertEqual(
                drift,
                {
                    "cap::commented_rule",
                    "cap::blank_line_rule",
                    "cap::spaced_inline_rule",
                    "cap::spaced_hash_rule",
                    "cap::macro_lit_rule",
                    "cap::macro_nospace_rule",
                    "cap::macro_brace_rule",
                    "cap::macro_bracket_rule",
                    "cap::macro_param_paren",
                    "cap::macro_param_brace",
                    "cap::macro_param_bracket",
                    "cap::macro_param_spaced_bang",
                    "cap::macro_second_arg_rule",
                    "cap::macro_helper_mod_proof",
                    "cap::still_active_after_nested_defs",
                    "cap::macro_mod_rule",
                    "cap::macro_inert_stringify_rule",
                    "newmod::hidden_rule",
                },
            )

        # 2. Isolated valid-Rust fail-closed fixtures for unsupported macro & module patterns.
        fail_closed_cases = (
            (
                "mixed_proof_mod",
                "macro_rules! emit_mixed_proof_mod { ($m:ident, $p:ident) => { mod $m { #[kani::proof] fn inner() {} } #[kani::proof] fn $p() {} } }\n"
                "emit_mixed_proof_mod!(m_a, mixed_extra);\n",
                {"cap::<unsupported_macro_invocation:emit_mixed_proof_mod>"},
            ),
            (
                "repetition_fn_macro",
                "macro_rules! emit_rep { ($($name:ident),+) => { $(#[kani::proof] fn $name() {})+ } }\n"
                "emit_rep!(rep_a, rep_b);\n",
                {"cap::<unsupported_macro_invocation:emit_rep>"},
            ),
            (
                "redefined_macro",
                "macro_rules! emit_shadow { ($a:ident, $b:ident) => { #[kani::proof] fn $a() {} } }\n"
                "emit_shadow!(shadow_first, unused_a);\n"
                "macro_rules! emit_shadow { ($a:ident, $b:ident) => { #[kani::proof] fn $b() {} } }\n"
                "emit_shadow!(unused_b, shadow_second);\n",
                {"cap::<unsupported_macro_invocation:emit_shadow>"},
            ),
            (
                "cfg_shadowed_macro",
                "macro_rules! emit_cfg { ($n:ident) => { #[kani::proof] fn $n() {} } }\n"
                "#[cfg(any())]\n"
                "macro_rules! emit_cfg { ($n:ident) => { 0 } }\n"
                "emit_cfg!(cfg_rule);\n",
                {"cap::<unsupported_macro_invocation:emit_cfg>"},
            ),
            (
                "item_forwarding_paren",
                "macro_rules! suite { ($i:item) => { $i }; }\n"
                "suite!(mod extra { #[kani::proof] fn hidden() {} });\n",
                {"cap::<unsupported_macro_invocation:suite>", "cap::<unsupported_proof_location>"},
            ),
            (
                "item_forwarding_bracket",
                "macro_rules! suite { ($i:item) => { $i }; }\n"
                "suite![#[kani::proof] fn hidden() {}];\n",
                {"cap::<unsupported_macro_invocation:suite>", "cap::<unsupported_proof_location>"},
            ),
            (
                "item_forwarding_brace",
                "macro_rules! suite { ($i:item) => { $i }; }\n"
                "suite! { #[kani::proof] fn hidden() {} }\n",
                {"cap::<unsupported_macro_invocation:suite>", "cap::<unsupported_proof_location>"},
            ),
            (
                "forwarding_wrapper_redefined_callee",
                "macro_rules! cases { ($n:ident, $m:ident) => { mod $n { #[kani::proof] fn $m() {} } }; }\n"
                "macro_rules! wrap { ($n:ident) => { cases!($n, extra); }; }\n"
                "macro_rules! cases { ($n:ident, $m:ident) => { #[kani::proof] fn $m() {} }; }\n"
                "wrap!(declared_rule);\n",
                {"cap::<unsupported_macro_invocation:wrap>"},
            ),
            (
                "imported_prove_for_alias_and_qualified_call",
                "macro_rules! emit { ($a:ident, $b:ident) => { #[kani::proof] fn $b() {} }; }\n"
                "pub(crate) use emit;\n"
                "pub(crate) use emit as prove_for_alias;\n"
                "prove_for_alias!(declared_rule, extra_alias);\n"
                "self::emit!(declared_rule, extra_qual);\n",
                {
                    "cap::<unsupported_macro_invocation:prove_for_alias>",
                    "cap::<unsupported_macro_invocation:emit>",
                },
            ),
            (
                "wrapper_before_callee_def",
                "macro_rules! wrapper_before_def { ($n:ident) => { emit_defined_later!($n); }; }\n"
                "macro_rules! emit_defined_later { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "wrapper_before_def!(hidden_after_wrapper);\n",
                {"cap::<unsupported_macro_invocation:wrapper_before_def>"},
            ),
            (
                "pair_direct_and_fwd",
                "macro_rules! emit_one { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "macro_rules! pair_direct_and_fwd { ($a:ident, $b:ident) => { #[kani::proof] fn $a() {} emit_one!($b); }; }\n"
                "pair_direct_and_fwd!(first_rule, hidden_second);\n",
                {"cap::<unsupported_macro_invocation:pair_direct_and_fwd>"},
            ),
            (
                "fwd_local_prove_for",
                "macro_rules! prove_for_local_fn { ($a:ident) => { #[kani::proof] fn $a() {} }; }\n"
                "macro_rules! fwd_local_prove_for { ($a:ident) => { prove_for_local_fn!($a); }; }\n"
                "fwd_local_prove_for!(hidden_local_fwd);\n",
                {"cap::<unsupported_macro_invocation:fwd_local_prove_for>"},
            ),
            (
                "module_local_forward_cfg_and_stringify_inert",
                "const BPF_LDX: u8 = 1;\n"
                "macro_rules! prove_accesses { ($c:ident) => { #[kani::proof] fn case_x() { let _ = $c; } }; }\n"
                "mod local_mod_forward {\n"
                "    use super::BPF_LDX;\n"
                "    macro_rules! loads { () => { prove_accesses!(BPF_LDX); }; }\n"
                "    loads!();\n"
                "}\n"
                "mod local_mod_cfg_shadow {\n"
                "    use super::BPF_LDX;\n"
                "    #[cfg(any())]\n"
                "    macro_rules! prove_accesses { ($c:ident) => {}; }\n"
                "    prove_accesses!(BPF_LDX);\n"
                "}\n"
                "mod stringify_inert_shadow {\n"
                "    use super::BPF_LDX;\n"
                "    const _: &str = stringify!(macro_rules! prove_accesses { ($c:ident) => {} });\n"
                "    prove_accesses!(BPF_LDX);\n"
                "}\n",
                {
                    "cap::local_mod_forward",
                    "cap::local_mod_cfg_shadow",
                    "cap::stringify_inert_shadow",
                },
            ),
            (
                "use_alias_impersonates_stringify_and_matches",
                "const BPF_LDX: u8 = 1;\n"
                "macro_rules! emit_hidden { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "pub(crate) use emit_hidden as stringify;\n"
                "stringify!(hidden_via_stringify_alias);\n"
                "macro_rules! prove_accesses { ($c:ident) => { #[kani::proof] fn case_m() { let _ = $c; } }; }\n"
                "pub(crate) use prove_accesses;\n"
                "mod alias_matches_mod {\n"
                "    use super::BPF_LDX;\n"
                "    use super::prove_accesses as matches;\n"
                "    matches!(BPF_LDX);\n"
                "}\n",
                {
                    "cap::<unsupported_macro_invocation:stringify>",
                    "cap::alias_matches_mod",
                },
            ),
            (
                "mixed_recognized_and_unclassified_transcriber_proofs",
                "macro_rules! pair_spaced { ($a:ident, $b:ident) => { #[kani::proof] fn $a() {} #[kani::proof] fn $ b() {} }; }\n"
                "pair_spaced!(first_a, second_b);\n",
                {"cap::<unsupported_macro_invocation:pair_spaced>"},
            ),
            (
                "raw_ident_redefinition",
                "macro_rules! emit_r { ($a:ident, $b:ident) => { #[kani::proof] fn $a() {} }; }\n"
                "macro_rules! r#emit_r { ($a:ident, $b:ident) => { #[kani::proof] fn $b() {} }; }\n"
                "emit_r!(first_r, second_r);\n",
                {"cap::<unsupported_raw_identifier>", "cap::declared_rule"},
            ),
            (
                "raw_ident_proof_attr",
                "#[kani::r#proof]\n"
                "fn hidden_raw_attr() {}\n"
                "mod hidden_raw_mod { #[r#kani::proof] fn inner() {} }\n",
                {"cap::<unsupported_raw_identifier>", "cap::declared_rule"},
            ),
            (
                "unicode_macro_identifier",
                "macro_rules! émit { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "émit!(hidden_unicode);\n",
                {"cap::<unsupported_non_ascii_source>", "cap::declared_rule"},
            ),
            (
                "unicode_decomposed_macro_identifier",
                "macro_rules! caf\u00e9 { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "cafe\u0301!(hidden_decomposed);\n",
                {"cap::<unsupported_non_ascii_source>", "cap::declared_rule"},
            ),
            (
                "cfg_attr_kani_proof",
                "#[cfg_attr(kani, kani::proof)]\n"
                "fn conditional_proof() {}\n",
                {"cap::<unsupported_proof_location>"},
            ),
            (
                "grouped_use_stringify",
                "mod shared {\n"
                "    macro_rules! emit_s { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "    pub(crate) use emit_s as stringify;\n"
                "}\n"
                "use self::shared::{stringify};\n"
                "stringify!(hidden_grouped);\n",
                {"cap::<unsupported_macro_invocation:stringify>"},
            ),
            (
                "metavar_builtin_callee",
                "macro_rules! emit_m { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "macro_rules! pair_m { ($a:ident, $assert:ident) => { #[kani::proof] fn $a() {} $assert!(hidden_mv); }; }\n"
                "pair_m!(first_m, emit_m);\n",
                {"cap::<unsupported_macro_invocation:pair_m>"},
            ),
            (
                "other_kani_cover_path",
                "mod other {\n"
                "    pub(crate) mod kani {\n"
                "        macro_rules! cover { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "        pub(crate) use cover;\n"
                "    }\n"
                "}\n"
                "mod sneaky_cover {\n"
                "    super::other::kani::cover!(hidden_cover);\n"
                "}\n",
                {"cap::sneaky_cover"},
            ),
            (
                "macro_rules_invocation",
                "macro_rules! macro_rules { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "macro_rules!(hidden_mr);\n",
                {"cap::<unsupported_macro_invocation:macro_rules>"},
            ),
            (
                "local_stringify_and_mod_local_matches_macros",
                "const BPF_LDX: u8 = 1;\n"
                "macro_rules! prove_accesses { ($c:ident) => { #[kani::proof] fn case_lm() { let _ = $c; } }; }\n"
                "macro_rules! stringify { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "stringify!(hidden_local_stringify);\n"
                "mod local_matches_mod {\n"
                "    use super::BPF_LDX;\n"
                "    macro_rules! matches { () => { prove_accesses!(BPF_LDX); }; }\n"
                "    matches!();\n"
                "}\n",
                {"cap::hidden_local_stringify", "cap::local_matches_mod"},
            ),
            (
                "metavar_qualified_kani_cover",
                "mod foo {\n"
                "    macro_rules! cover { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "    pub(crate) use cover;\n"
                "}\n"
                "macro_rules! pair_kv { ($a:ident, $kani:ident) => { #[kani::proof] fn $a() {} $kani::cover!(hidden_kv); }; }\n"
                "pair_kv!(first_kv, foo);\n",
                {"cap::<unsupported_macro_invocation:pair_kv>"},
            ),
            (
                "local_mod_kani_cover",
                "mod local_kani_cover_mod {\n"
                "    mod kani {\n"
                "        macro_rules! cover { ($n:ident) => { fn $n() {} }; }\n"
                "        pub(crate) use cover;\n"
                "    }\n"
                "    kani::cover!(hidden_lkc);\n"
                "}\n",
                {"cap::local_kani_cover_mod"},
            ),
            (
                "dynamic_metavar_proof_attr",
                "macro_rules! pair_attr { ($a:ident, $attr:ident) => { #[kani::proof] fn $a() {} #[kani::$attr] fn hidden_da() {} }; }\n"
                "pair_attr!(first_da, proof);\n"
                "macro_rules! pair_tool { ($a:ident, $tool:ident) => { #[kani::proof] fn $a() {} #[$tool::proof] fn hidden_dt() {} }; }\n"
                "pair_tool!(first_dt, kani);\n",
                {
                    "cap::<unsupported_macro_invocation:pair_attr>",
                    "cap::<unsupported_macro_invocation:pair_tool>",
                },
            ),
            (
                "dynamic_cfg_attr_proof_attr",
                "macro_rules! pair_cfg_a { ($a:ident, $attr:ident) => { #[kani::proof] fn $a() {} #[cfg_attr(kani, kani::$attr)] fn hidden_ca() {} }; }\n"
                "pair_cfg_a!(first_ca, proof);\n"
                "macro_rules! pair_cfg_t { ($a:ident, $tool:ident) => { #[kani::proof] fn $a() {} #[cfg_attr(kani, $tool::proof)] fn hidden_ct() {} }; }\n"
                "pair_cfg_t!(first_ct, kani);\n",
                {
                    "cap::<unsupported_macro_invocation:pair_cfg_a>",
                    "cap::<unsupported_macro_invocation:pair_cfg_t>",
                },
            ),
            (
                "transcriber_local_use_impersonates_matches",
                "const BPF_LDX: u8 = 1;\n"
                "macro_rules! prove_accesses { ($c:ident) => { #[kani::proof] fn case_tm() { let _ = $c; } }; }\n"
                "pub(crate) use prove_accesses;\n"
                "macro_rules! pair_imp {\n"
                "    ($name:ident) => {\n"
                "        #[kani::proof]\n"
                "        fn $name() {}\n"
                "        mod extra_tm {\n"
                "            use super::BPF_LDX;\n"
                "            use super::prove_accesses as matches;\n"
                "            matches!(BPF_LDX);\n"
                "        }\n"
                "    };\n"
                "}\n"
                "pair_imp!(first_tm);\n",
                {"cap::<unsupported_macro_invocation:pair_imp>"},
            ),
            (
                "split_hash_repetition_attr",
                "macro_rules! pair_rep_attr { ($($attr:ident)?) => { #[kani::proof] fn first_ra() {} # $([kani::$attr])? fn hidden_ra() {} }; }\n"
                "pair_rep_attr!(proof);\n",
                {"cap::<unsupported_macro_invocation:pair_rep_attr>"},
            ),
            (
                "aliased_kani_attr_import",
                "use kani as k;\n"
                "#[k::proof]\n"
                "fn hidden_k_alias() {}\n",
                {"cap::<unsupported_kani_import>"},
            ),
            (
                "aliased_kani_proof_attr_import",
                "use kani::{proof as check};\n"
                "#[check]\n"
                "fn hidden_check_alias() {}\n",
                {"cap::<unsupported_kani_import>"},
            ),
            (
                "metavar_import_impersonates_stringify_in_macro",
                "macro_rules! make_m { ($n:ident) => { #[kani::proof] fn $n() {} }; }\n"
                "pub(crate) use make_m;\n"
                "macro_rules! pair_meta_use {\n"
                "    ($a:ident, $alias:ident) => {\n"
                "        #[kani::proof] fn $a() {}\n"
                "        use self::make_m as $alias;\n"
                "        stringify!(hidden_meta_use);\n"
                "    };\n"
                "}\n"
                "pair_meta_use!(first_meta_use, stringify);\n",
                {"cap::<unsupported_macro_invocation:pair_meta_use>"},
            ),
            (
                "multi_arm_literal_proof_macro",
                "macro_rules! emit_multi_lit {\n"
                "    (a) => { #[kani::proof] fn one_lit() {} };\n"
                "    (b) => { #[kani::proof] fn two_lit() {} };\n"
                "}\n"
                "emit_multi_lit!(a);\n",
                {"cap::<unsupported_macro_invocation:emit_multi_lit>"},
            ),
            (
                "cfg_attr_macro_use_shadow_import",
                "macro_rules! emit_cu { ($a:ident, $b:ident) => { #[kani::proof] fn $a() {} }; }\n"
                "emit_cu!(first_cu, ignored_cu);\n"
                "#[cfg_attr(all(), macro_use)]\n"
                "mod imports_cu {\n"
                "    macro_rules! emit_cu { ($a:ident, $b:ident) => { #[kani::proof] fn $b() {} }; }\n"
                "}\n"
                "emit_cu!(first_cu, hidden_cu);\n",
                {"cap::first_cu", "cap::<unsupported_macro_invocation:macro_use>"},
            ),
            (
                "extern_crate_kani_alias",
                "extern crate kani as k;\n"
                "#[k::proof]\n"
                "fn hidden_ext_kani() {}\n",
                {"cap::<unsupported_kani_import>"},
            ),
            (
                "external_mod_declaration",
                "mod extra;\n",
                {"cap::<unsupported_external_mod:extra>"},
            ),
            (
                "macro_generated_spaced_metavar_external_mod",
                "macro_rules! emit_ext_sp {\n"
                "    ($n:ident) => {\n"
                "        #[kani::proof] fn first_ext_sp() {}\n"
                "        mod $ n;\n"
                "    };\n"
                "}\n"
                "emit_ext_sp!(extra);\n",
                {"cap::<unsupported_macro_invocation:emit_ext_sp>"},
            ),
            (
                "macro_generated_compact_metavar_external_mod",
                "macro_rules! emit_ext_cp {\n"
                "    ($n:ident) => {\n"
                "        #[kani::proof] fn first_ext_cp() {}\n"
                "        mod$n;\n"
                "    };\n"
                "}\n"
                "emit_ext_cp!(extra);\n",
                {"cap::<unsupported_macro_invocation:emit_ext_cp>"},
            ),
            (
                "macro_generated_keyword_metavar_mod",
                "macro_rules! emit_kw_mod {\n"
                "    ($kw:ident, $n:ident) => {\n"
                "        #[kani::proof] fn first_kw_mod() {}\n"
                "        $kw $n;\n"
                "    };\n"
                "}\n"
                "emit_kw_mod!(mod, extra);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_mod>"},
            ),
            (
                "macro_generated_keyword_metavar_use_kani",
                "macro_rules! emit_kw_use {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_use() {}\n"
                "        $kw kani as k;\n"
                "        #[k::proof] fn hidden_kw_use() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_use!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_use>"},
            ),
            (
                "macro_generated_keyword_metavar_colon_path",
                "macro_rules! emit_kw_colon {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_colon() {}\n"
                "        $kw ::kani as k;\n"
                "        #[k::proof] fn hidden_kw_colon() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_colon!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_colon>"},
            ),
            (
                "macro_generated_keyword_metavar_braced_import",
                "macro_rules! emit_kw_brace {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_brace() {}\n"
                "        $kw {kani as k};\n"
                "        #[k::proof] fn hidden_kw_brace() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_brace!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_brace>"},
            ),
            (
                "macro_generated_keyword_metavar_adjacent",
                "macro_rules! emit_kw_adj {\n"
                "    ($kw:ident, $n:ident) => {\n"
                "        #[kani::proof] fn first_kw_adj() {}\n"
                "        $kw$n;\n"
                "    };\n"
                "}\n"
                "emit_kw_adj!(mod, extra);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_adj>"},
            ),
            (
                "macro_generated_keyword_metavar_after_pub_crate",
                "macro_rules! emit_kw_pub {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_pub() {}\n"
                "        pub(crate)$kw kani as k;\n"
                "        #[k::proof] fn hidden_kw_pub() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_pub!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_pub>"},
            ),
            (
                "macro_generated_keyword_metavar_grouped_abs_import",
                "macro_rules! emit_kw_group {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_group() {}\n"
                "        $kw ::kani::{proof};\n"
                "        #[proof] fn hidden_kw_group() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_group!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_group>"},
            ),
            (
                "macro_generated_keyword_metavar_grouped_abs_multi",
                "macro_rules! emit_kw_group2 {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_group2() {}\n"
                "        $kw ::kani::{proof, unwind};\n"
                "        #[proof] fn hidden_kw_group2() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_group2!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_group2>"},
            ),
            (
                "macro_generated_keyword_metavar_grouped_abs_metavar_seg",
                "macro_rules! emit_kw_group3 {\n"
                "    ($kw:ident, $p:ident) => {\n"
                "        #[kani::proof] fn first_kw_group3() {}\n"
                "        pub(crate)$kw ::$p::{proof};\n"
                "        #[proof] fn hidden_kw_group3() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_group3!(use, alias_pkg);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_group3>"},
            ),
            (
                "macro_generated_keyword_metavar_compact_pub",
                "macro_rules! emit_kw_compact_pub {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_compact_pub() {}\n"
                "        pub$kw ::kani::{proof};\n"
                "        #[proof] fn hidden_kw_compact_pub() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_compact_pub!(use);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_compact_pub>"},
            ),
            (
                "macro_generated_keyword_metavar_compact_extern",
                "macro_rules! emit_kw_compact_extern {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_compact_extern() {}\n"
                "        extern$kw kani as k;\n"
                "        #[k::proof] fn hidden_kw_compact_extern() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_compact_extern!(crate);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_compact_extern>"},
            ),
            (
                "macro_generated_keyword_metavar_mod_is",
                "macro_rules! emit_kw_mod_is {\n"
                "    ($kw:ident) => {\n"
                "        #[kani::proof] fn first_kw_mod_is() {}\n"
                "        $kw is;\n"
                "    };\n"
                "}\n"
                "emit_kw_mod_is!(mod);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_mod_is>"},
            ),
            (
                "macro_generated_keyword_metavar_after_repetition",
                "macro_rules! emit_kw_after_rep {\n"
                "    ($rule:ident, $kw:ident, $($n:ident),*) => {\n"
                "        mod $rule {\n"
                "            #[kani::proof] fn first() {}\n"
                "        }\n"
                "        $(const $n: usize = 0;)*\n"
                "        $kw kani as k;\n"
                "        #[k::proof] fn hidden() {}\n"
                "    };\n"
                "}\n"
                "emit_kw_after_rep!(rule, use, FOO);\n",
                {"cap::<unsupported_macro_invocation:emit_kw_after_rep>"},
            ),
            (
                "macro_generic_type_and_literal_arg_shift",
                "macro_rules! prove_case {\n"
                "    ($ty:ty, $setup:ident, $name:ident, $msg:literal) => {\n"
                "        #[kani::proof]\n"
                "        fn $name() {\n"
                "            $setup();\n"
                "            let value: Option<$ty> = None;\n"
                "            assert!(value.is_some(), $msg);\n"
                "        }\n"
                "    };\n"
                "}\n"
                'prove_case!(core::result::Result<u8, u16>, declared_rule, extra_case, "missing value");\n',
                {"cap::<unsupported_macro_invocation:prove_case>"},
            ),
            *(
                (
                    f"macro_spaced_prohibited_fragment_{frag}",
                    f"macro_rules! emit_frag_{frag} {{\n"
                    f"    ($ x:{frag}) => {{\n"
                    f"        #[kani::proof] fn first_{frag}() {{}}\n"
                    f"    }};\n"
                    f"}}\n"
                    f"emit_frag_{frag}!(pub);\n",
                    {f"cap::<unsupported_macro_invocation:emit_frag_{frag}>"},
                )
                for frag in ("item", "tt", "block", "stmt", "meta", "vis")
            ),
        )
        # Direct grouped-import unit check (isolated from any explicit `as` alias in the same file).
        macro_b, _mod_b = runner._collect_bound_names("use crate::shared::{stringify};")
        self.assertIn("stringify", macro_b)
        self.assertEqual(
            runner._extract_proof_rules("use crate::shared::{stringify};\nstringify!(extra);\n"),
            {"<unsupported_macro_invocation:stringify>"},
        )
        # Sibling modules must not leak local macro bindings across one another,
        # and inert stringify! inside inline modules or proof macros must not cause false drift.
        self.assertEqual(
            runner._extract_proof_rules(
                "mod a { macro_rules! assert { () => {} } }\n"
                "mod b { fn util() { assert!(true); } }\n"
            ),
            set(),
        )
        self.assertEqual(
            runner._extract_proof_rules(
                "mod outer {\n"
                "    mod a { macro_rules! assert { () => {} } }\n"
                "    mod b { fn util() { assert!(true); } }\n"
                "}\n"
            ),
            set(),
        )
        self.assertEqual(
            runner._extract_proof_rules(
                "mod helper {\n"
                "    const _: &str = stringify!(mod extra;);\n"
                "    const __: &str = stringify!(use kani as k;);\n"
                "}\n"
            ),
            set(),
        )
        self.assertEqual(
            runner._extract_proof_rules(
                "macro_rules! emit_inert_str {\n"
                "    ($n:ident) => {\n"
                "        #[kani::proof]\n"
                "        fn $n() {\n"
                "            let _ = stringify!(mod $ n;);\n"
                "        }\n"
                "    };\n"
                "}\n"
                "emit_inert_str!(first);\n"
            ),
            {"first"},
        )
        # Ordinary `for $i in ...` loops and qualified function calls inside proof macros must NOT be misclassified.
        for label, src_text in (
            (
                "for_loop",
                "macro_rules! emit_for_loop {\n"
                "    ($i:ident) => {\n"
                "        #[kani::proof]\n"
                "        fn known() {\n"
                "            for $i in 0..2 {\n"
                "                assert!($i < 2);\n"
                "            }\n"
                "        }\n"
                "    };\n"
                "}\n"
                "emit_for_loop!(i);\n",
            ),
            (
                "qualified_call",
                "macro_rules! emit_qual_call {\n"
                "    ($m:ident) => {\n"
                "        #[kani::proof]\n"
                "        fn known() {\n"
                "            $m::check();\n"
                "        }\n"
                "    };\n"
                "}\n"
                "emit_qual_call!(helper);\n",
            ),
            (
                "crate_qualified_call",
                "macro_rules! emit_crate_call {\n"
                "    () => {\n"
                "        #[kani::proof]\n"
                "        fn known() {\n"
                "            $crate::check();\n"
                "        }\n"
                "    };\n"
                "}\n"
                "emit_crate_call!();\n",
            ),
        ):
            with self.subTest(positive_macro=label):
                self.assertEqual(runner._extract_proof_rules(src_text), {"known"})
        self.assertIn(
            "<unsupported_external_mod:extra>",
            runner._extract_proof_rules("mod helper { mod extra; }\n"),
        )
        # A declared split proof module containing BOTH a direct proof AND an unsupported
        # nested declaration (e.g. `use kani as k;`, `mod extra;`) must still report drift.
        for nested_decl, expected_sentinel in (
            ("use kani as k; #[k::proof] fn hidden() {}", "<unsupported_kani_import>"),
            ("extern crate kani as k; #[k::proof] fn hidden() {}", "<unsupported_kani_import>"),
            ("mod extra;", "<unsupported_external_mod:extra>"),
            ("#[cfg_attr(all(), macro_use)] mod inner {}", "<unsupported_macro_invocation:macro_use>"),
        ):
            with self.subTest(nested_decl=nested_decl), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)
                (src / "cap").mkdir()
                (src / "cap/proofs.rs").write_text(
                    "mod rule {\n"
                    "    #[kani::proof]\n"
                    "    fn known() {}\n"
                    "    mod nested {\n"
                    f"        {nested_decl}\n"
                    "    }\n"
                    "}\n"
                )
                contract = {"rules": {"cap": {"rule": ["known"]}}}
                self.assertEqual(
                    runner.undeclared(contract, src_root=src),
                    {f"cap::{expected_sentinel}"},
                )
        for case_name, source_text, expected_drift in fail_closed_cases:
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)
                (src / "cap").mkdir()
                (src / "cap/proofs.rs").write_text(
                    "#[kani::proof]\nfn declared_rule() {}\n" + source_text
                )
                contract = {"rules": {"cap": {"declared_rule": []}}}
                self.assertEqual(runner.undeclared(contract, src_root=src), expected_drift)

        # Standalone proof fn sharing a name with a proof-bearing module must NOT be
        # silently masked by `plain | split`, and declaration shape must match rules.json.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "ebpf").mkdir()
            (src / "ebpf/proofs.rs").write_text(
                "mod loads_stay_inside_the_object {\n"
                "    #[kani::proof]\n"
                "    fn a() {}\n"
                "}\n"
                "#[kani::proof]\n"
                "fn loads_stay_inside_the_object() {}\n"
            )
            collide_contract = {
                "rules": {"ebpf": {"loads_stay_inside_the_object": ["a"]}}
            }
            collide_drift = runner.undeclared(collide_contract, src_root=src)
            self.assertIn(
                "ebpf::<colliding_proof_and_module:loads_stay_inside_the_object>",
                collide_drift,
            )
            self.assertIn("ebpf::loads_stay_inside_the_object", collide_drift)

            # Shape mismatch: standalone proof fn declared as split rule (non-empty case list),
            # or proof module declared as standalone rule (empty case list).
            (src / "ebpf/proofs.rs").write_text(
                "#[kani::proof]\nfn solo_fn() {}\n"
                "mod split_mod { #[kani::proof] fn case1() {} }\n"
            )
            shape_contract = {
                "rules": {"ebpf": {"solo_fn": ["case1"], "split_mod": []}}
            }
            self.assertEqual(
                runner.undeclared(shape_contract, src_root=src),
                {"ebpf::solo_fn", "ebpf::split_mod"},
            )

    def test_evidence_manifest_strict_json_and_version_parsing(self):
        hashes = runner.compute_evidence_sha256()
        for key in (
            "tools/kani_proofs/Cargo.toml",
            "tools/kani_proofs/Cargo.lock",
            "tools/kani_proofs/rules.json",
            "tools/kani_proofs/build.rs",
            "tools/kani_proofs/run.py",
        ):
            self.assertIn(key, hashes)
        for key in hashes:
            self.assertNotIn("\\", key)

        with self.assertRaises(ValueError):
            runner.load_json_strict('{"mutations": [1], "mutations": [2]}')
        with self.assertRaises(ValueError):
            runner.load_json_strict('{"rules": {"cap": {"a": [], "a": []}}}')

        self.assertEqual(runner._parse_kani_version("Kani Rust Verifier 0.68.0 (cargo plugin)"), "0.68.0")
        self.assertEqual(
            runner._parse_kani_version("\x1b[1mKani Rust Verifier 0.68.0\x1b[0m (cargo plugin)"),
            "0.68.0",
        )
        ver_env = {}
        ver_timeout = {}

        def capture_ver_run(cmd, env=None, timeout=None, **_kwargs):
            ver_env.update(env or {})
            ver_timeout["value"] = timeout
            return subprocess.CompletedProcess(cmd, 0, "Kani Rust Verifier 0.68.0 (cargo plugin)\n", "")

        with patch.dict(
            runner.os.environ,
            {"CARGO_TERM_COLOR": "always", "RUSTUP_TOOLCHAIN": "nightly-2025-12-08"},
            clear=False,
        ), patch.object(runner, "_run_command_with_process_group", side_effect=capture_ver_run):
            runner._check_kani_version("0.68.0")
        self.assertEqual(ver_env.get("CARGO_TERM_COLOR"), "never")
        self.assertEqual(ver_env.get("RUSTUP_TOOLCHAIN"), "stable")
        self.assertEqual(ver_timeout.get("value"), runner.SUBPROCESS_PROBE_TIMEOUT_SECONDS)
        with patch.object(
            runner,
            "_run_command_with_process_group",
            side_effect=subprocess.TimeoutExpired(["cargo", "kani", "--version"], 60),
        ):
            with self.assertRaises(runner.RunnerError) as ver_to_ctx:
                runner._check_kani_version("0.68.0")
        self.assertIn("timed out after 60s", str(ver_to_ctx.exception))
        self.assertEqual(runner._parse_kani_version("kani 0.68.0"), "0.68.0")
        self.assertEqual(runner._parse_kani_version("Kani Rust Verifier 0.68.0-dev (cargo plugin)"), "0.68.0-dev")
        self.assertEqual(runner._parse_kani_version("Kani Rust Verifier 0.68.0.1 (cargo plugin)"), "0.68.0.1")
        self.assertEqual(
            runner._parse_kani_version("Kani Rust Verifier 0.67.0 (cargo plugin)\nCBMC 0.68.0"),
            "0.67.0",
        )

    def test_checked_in_contract_is_valid_and_has_no_drift(self):
        contract = runner.load_json_strict((runner.HERE / "rules.json").read_text())
        runner.validate_contract(contract, check_mutation_sources=True)
        self.assertEqual(runner.undeclared(contract), set())

    def test_filter_and_helper_mutations_have_registered_witnesses(self):
        contract = runner.load_json_strict((runner.HERE / "rules.json").read_text())
        cases = set(runner.harnesses(contract["rules"]))
        covers = runner.cover_required_harnesses(contract)
        mutations = {item["caught_by"] for item in contract["mutations"]}
        for case in ("redirect", "redirect_map", "get_prandom_u32", "get_smp_processor_id"):
            self.assertIn("ebpf::helper_calls_are_safe::" + case, cases & covers)
        for name in (
            "seccomp::accepted_linux_filter_with_ret_a_stays_in_bounds",
            "ebpf::loop_callback_is_bounded",
            "ebpf::helper_calls_are_safe::probe_read_to_stack",
            "ebpf::helper_calls_are_safe::map_lookup",
            "ebpf::helper_calls_are_safe::map_delete",
            "ebpf::helper_calls_are_safe::redirect",
        ):
            self.assertIn(name, mutations & cases & covers)
        self.assertIn("seccomp::linux_fast_allow_rejects_tainted_divisors", cases & mutations)
        self.assertIn("ebpf::wrong_arguments_are_refused::bpf_loop", cases & covers)

    def test_checked_in_tail_call_mutation_allows_unsatisfied_cover(self):
        contract = runner.load_json_strict((runner.HERE / "rules.json").read_text())
        tail_bug = next(
            m
            for m in contract["mutations"]
            if m["bug"] == "a program that makes tail calls is not marked"
        )
        self.assertEqual(tail_bug["caught_by"], "ebpf::helper_calls_are_safe::tail_call")
        self.assertTrue(tail_bug.get("allow_unsatisfied_cover"))

        baseline_tail = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::tail_call",
                    end="SUCCESSFUL",
                    summary=" ** 0 of 4612 failed (299 unreachable)",
                    cover=" ** 1 of 1 cover properties satisfied",
                )
            ],
            1, 0, 1,
        )
        real_cbmc_tail_mut = (
            "Checking harness ebpf::proofs::helper_calls_are_safe::tail_call...\n"
            "\n"
            "VERIFICATION RESULT:\n"
            " ** 1 of 4612 failed (299 unreachable)\n"
            "\n"
            " ** 0 of 1 cover properties satisfied (1 unreachable)\n"
            "\n"
            "Failed Checks: assertion failed: has_tail_call == (helper == BPF_FUNC_TAIL_CALL)\n"
            ' File: "src/ebpf/proofs.rs", line 1096, in ebpf::proofs::helper_call_is_safe\n'
            "\n"
            "VERIFICATION:- FAILED\n"
            "Verification Time: 19.063412s\n"
            "\n"
            "Manual Harness Summary:\n"
            "Verification failed for - ebpf::proofs::helper_calls_are_safe::tail_call\n"
            "Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n"
        )

        satisfied_tail_mut = real_cbmc_tail_mut.replace(
            " ** 0 of 1 cover properties satisfied (1 unreachable)\n",
            " ** 1 of 1 cover properties satisfied\n",
        )

        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                rule=["ebpf::helper_calls_are_safe::tail_call"],
                slow=False,
                jobs=1,
                timeout=60,
                solver="minisat",
                target_dir=Path(tmp),
            )

            def fake_tail_kani(_w, _a, _t, extra_env=None, exact=False):
                if not extra_env:
                    return 0, baseline_tail
                if extra_env.get("KANI_MUTATION_FROM") == "has_tail_call = true;":
                    return 1, real_cbmc_tail_mut
                return 1, satisfied_tail_mut

            with patch.object(runner, "kani", side_effect=fake_tail_kani):
                ok, payload = runner.mutate(contract, args)
            self.assertTrue(ok)
            self.assertEqual(
                payload["mutations"]["a program that makes tail calls is not marked"],
                "caught",
            )
            self.assertEqual(
                payload["mutations"]["a tail call may leave a reserved record behind"],
                "caught",
            )

            # When the sibling tail_call mutation (WITHOUT allow_unsatisfied_cover) emits
            # `0 of 1 cover properties satisfied (1 unreachable)`, it MUST still fail closed
            # as `missed (vacuous)` while `has_tail_call` remains `caught`.
            with patch.object(
                runner,
                "kani",
                side_effect=lambda _w, _a, _t, extra_env=None, exact=False: (
                    (1, real_cbmc_tail_mut) if extra_env else (0, baseline_tail)
                ),
            ):
                ok_sib, sib_payload = runner.mutate(contract, args)
            self.assertFalse(ok_sib)
            self.assertEqual(
                sib_payload["mutations"]["a program that makes tail calls is not marked"],
                "caught",
            )
            self.assertEqual(
                sib_payload["mutations"]["a tail call may leave a reserved record behind"],
                "missed (vacuous)",
            )

            # Even with allow_unsatisfied_cover=True, missing cover summary and
            # undetermined cover properties MUST still fail closed.
            missing_cover_mut = real_cbmc_tail_mut.replace(
                " ** 0 of 1 cover properties satisfied (1 unreachable)\n", ""
            )
            undet_cover_mut = real_cbmc_tail_mut.replace(
                "(1 unreachable)", "(1 undetermined)"
            )
            for label, bad_mut, expected_status in (
                ("missing_cover", missing_cover_mut, "missed (vacuous)"),
                ("undetermined_cover", undet_cover_mut, "missed (tool error)"),
            ):
                with self.subTest(tail_call_negative=label), patch.object(
                    runner,
                    "kani",
                    side_effect=lambda _w, _a, _t, extra_env=None, exact=False, _m=bad_mut: (
                        (0, baseline_tail)
                        if not extra_env
                        else (
                            (1, _m)
                            if extra_env.get("KANI_MUTATION_FROM") == "has_tail_call = true;"
                            else (1, satisfied_tail_mut)
                        )
                    ),
                ):
                    ok_bad, bad_payload = runner.mutate(contract, args)
                self.assertFalse(ok_bad)
                self.assertEqual(
                    bad_payload["mutations"]["a program that makes tail calls is not marked"],
                    expected_status,
                )

            # A checked-in cover-required mutation WITHOUT allow_unsatisfied_cover
            # (e.g. map_update) must still reject `0 of 1 cover properties satisfied (1 unreachable)`.
            map_update_args = argparse.Namespace(
                rule=["ebpf::helper_calls_are_safe::map_update"],
                slow=False,
                jobs=1,
                timeout=60,
                solver="minisat",
                target_dir=Path(tmp),
            )
            baseline_map = session_output(
                [
                    harness_block(
                        name="ebpf::proofs::helper_calls_are_safe::map_update",
                        end="SUCCESSFUL",
                        summary=" ** 0 of 4 failed",
                        cover=" ** 1 of 1 cover properties satisfied",
                    )
                ],
                1, 0, 1,
            )
            vacuous_map_mut = session_output(
                [
                    harness_block(
                        name="ebpf::proofs::helper_calls_are_safe::map_update",
                        end="FAILED",
                        failed_checks=("assertion failed",),
                        summary=" ** 1 of 4 failed",
                        cover=" ** 0 of 1 cover properties satisfied (1 unreachable)",
                    )
                ],
                0, 1, 1,
                failed_for=("ebpf::proofs::helper_calls_are_safe::map_update",),
            )
            with patch.object(
                runner,
                "kani",
                side_effect=lambda _w, _a, _t, extra_env=None, exact=False: (
                    (1, vacuous_map_mut) if extra_env else (0, baseline_map)
                ),
            ):
                ok_map, map_payload = runner.mutate(contract, map_update_args)
            self.assertFalse(ok_map)
            self.assertEqual(
                map_payload["mutations"]["a program may update a device map"],
                "missed (vacuous)",
            )

    def test_preflight_failure_midrun_tamper_and_lock_release_write_failed_report(self):
        for bad_args in (
            ["--jobs", "0"],
            ["--timeout", "0"],
            ["--subprocess-timeout", "0"],
            ["--watch", "--mutations"],
            ["--watch", "--output", "/tmp/out.json"],
            ["--rule", "", "--rule", "cap"],
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(SystemExit):
                runner.main(bad_args)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            other_out = Path(tmp) / "other.json"
            target_dir = Path(tmp) / "target"
            # Reject absent --output destination structurally inside tools/kani_proofs/src/**/*.rs
            # and the runner lock file (.kani-runner.lock).
            absent_proof_rs = runner.HERE / "src/cap/absent_report_target.rs"
            self.assertFalse(absent_proof_rs.exists())
            safe, reason = runner._check_output_safety(absent_proof_rs)
            self.assertFalse(safe)
            self.assertIn("proof source tree", reason)
            lock_out = target_dir / runner.LOCK_FILENAME
            safe_lock, lock_reason = runner._check_output_safety(lock_out, target_dir=target_dir)
            self.assertFalse(safe_lock)
            self.assertIn("lock file", lock_reason)
            # Symlinked .kani-runner.lock -> shared.lock must reject BOTH the symlink and its target.
            sym_target_dir = Path(tmp) / "sym_target"
            sym_target_dir.mkdir()
            shared_lock = sym_target_dir / "shared.lock"
            shared_lock.write_text("lock-sentinel\n")
            sym_lock = sym_target_dir / runner.LOCK_FILENAME
            sym_lock.symlink_to(shared_lock)
            for candidate in (sym_lock, shared_lock):
                safe_sym, sym_reason = runner._check_output_safety(candidate, target_dir=sym_target_dir)
                self.assertFalse(safe_sym)
                self.assertIn("lock file", sym_reason)
                for cli_args in (
                    ["--target-dir", str(sym_target_dir), "--output", str(candidate)],
                    ["--target-dir", str(sym_target_dir), "--output", str(candidate), "--jobs", "0"],
                ):
                    with self.subTest(lock_cli=cli_args), self.assertRaises(SystemExit) as sym_ctx:
                        runner.main(cli_args)
                    self.assertEqual(sym_ctx.exception.code, 2)
                    self.assertEqual(shared_lock.read_text(), "lock-sentinel\n")

            # Invalid CLI arguments with an unambiguous --output must overwrite any stale passed report.
            for cli_err_args in (
                ["--output", str(out_path), "--jobs", "0"],
                ["--output", str(out_path), "--rule", "", "--rule", "cap"],
            ):
                out_path.write_text('{"status": "passed"}\n')
                with self.subTest(cli_err_args=cli_err_args), self.assertRaises(SystemExit) as ctx:
                    runner.main(cli_err_args)
                self.assertEqual(ctx.exception.code, 2)
                report = json.loads(out_path.read_text())
                self.assertEqual(report["status"], "failed")
                self.assertTrue(report["errors"])

            # Abbreviations MUST be rejected on their own before preflight runs (proving allow_abbrev=False).
            with patch.object(runner, "_load_locked_contract") as mock_load:
                for abbrev_only in (
                    ["--out", str(out_path)],
                    ["--mut"],
                    ["--wat"],
                ):
                    out_path.write_text('{"status": "passed"}\n')
                    with self.subTest(abbrev_only=abbrev_only), self.assertRaises(SystemExit) as ctx:
                        runner.main(abbrev_only)
                    self.assertEqual(ctx.exception.code, 2)
                    mock_load.assert_not_called()
                    self.assertEqual(json.loads(out_path.read_text())["status"], "passed")

            # Ambiguous repeated --output must leave BOTH destinations untouched on argument error.
            out_path.write_text('{"status": "passed"}\n')
            other_out.write_text('{"status": "passed"}\n')
            with self.assertRaises(SystemExit) as ctx:
                runner.main(["--output", str(out_path), "--output", str(other_out), "--jobs", "0"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(json.loads(out_path.read_text())["status"], "passed")
            self.assertEqual(json.loads(other_out.read_text())["status"], "passed")

            # Report-write or evidence-discovery failures during argument error must NOT mask exit code 2.
            with patch.object(runner, "_write_json_atomic", side_effect=PermissionError("ro")):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main(["--output", str(out_path), "--jobs", "0"])
                self.assertEqual(ctx.exception.code, 2)
            for discovery_exc in (
                ValueError("outside repo"),
                PermissionError("denied"),
                RuntimeError("Symlink loop from report.json"),
            ):
                out_path.write_text('{"status": "passed"}\n')
                with patch.object(runner, "evidence_files", side_effect=discovery_exc):
                    for ev_err_args in (
                        ["--output", str(out_path), "--jobs", "0"],
                        ["--output", str(out_path)],
                    ):
                        with self.subTest(exc=type(discovery_exc).__name__, args=ev_err_args), self.assertRaises(
                            SystemExit
                        ) as ctx:
                            runner.main(ev_err_args)
                        self.assertEqual(ctx.exception.code, 2)
                        self.assertEqual(json.loads(out_path.read_text())["status"], "passed")

            # A looping --target-dir must fail cleanly and overwrite any stale successful JSON report.
            out_path.write_text('{"status": "passed"}\n')
            loop_target = Path(tmp) / "loop-target"
            real_resolve = Path.resolve

            def fail_on_loop_target(self_path, *r_args, **r_kwargs):
                if self_path == loop_target:
                    raise RuntimeError("Symlink loop from 'loop-target'")
                return real_resolve(self_path, *r_args, **r_kwargs)

            with patch.object(Path, "resolve", fail_on_loop_target):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main(["--target-dir", str(loop_target), "--output", str(out_path)])
            self.assertEqual(ctx.exception.code, 2)
            loop_report = json.loads(out_path.read_text())
            self.assertEqual(loop_report["status"], "failed")
            self.assertTrue(any("Symlink loop" in e for e in loop_report["errors"]))

            # Refuses --output colliding with any evidence file (directly or via symlink).
            fake_ev = Path(tmp) / "fake_rules.json"
            fake_ev.write_text('{"sentinel": true}\n')
            fake_link = Path(tmp) / "rules_link.json"
            fake_link.symlink_to(fake_ev)
            with patch.object(runner, "evidence_files", return_value=[fake_ev]):
                for target_ev in (fake_ev, fake_link):
                    for ev_args in (
                        ["--output", str(target_ev), "--jobs", "0"],
                        ["--output", str(target_ev)],
                    ):
                        with self.subTest(ev_args=ev_args), self.assertRaises(SystemExit) as ctx:
                            runner.main(ev_args)
                        self.assertEqual(ctx.exception.code, 2)
                        self.assertEqual(fake_ev.read_text(), '{"sentinel": true}\n')

            out_path.write_text('{"status": "passed"}\n')
            bad_ver = subprocess.CompletedProcess(
                ["cargo", "kani", "--version"], 0, "Kani Rust Verifier 0.68.0-dev (cargo plugin)\n", ""
            )
            with patch.object(runner, "_run_command_with_process_group", return_value=bad_ver):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["errors"])

            good_ver = subprocess.CompletedProcess(
                ["cargo", "kani", "--version"], 0, "Kani Rust Verifier 0.68.0 (cargo plugin)\n", ""
            )
            contract = runner.load_json_strict((runner.HERE / "rules.json").read_text())
            runner_path = Path(runner.__file__).resolve()
            runner_key = runner_path.relative_to(runner.REPO_ROOT).as_posix()
            runner_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()

            # Runner script changing while waiting for _target_lock must fail closed.
            disk_state = {"bytes": b"# original runner\n"}
            orig_read_bytes = Path.read_bytes

            def fake_read_bytes(self_path):
                if self_path.resolve() == runner_path:
                    return disk_state["bytes"]
                return orig_read_bytes(self_path)

            @contextmanager
            def mutating_queue_lock(_target_dir, **_kwargs):
                disk_state["bytes"] = b"# updated runner\n"
                yield

            with patch.object(runner, "_target_lock", side_effect=mutating_queue_lock), patch.object(
                runner, "evidence_files", return_value=[runner_path, runner.HERE / "rules.json"]
            ), patch.object(Path, "read_bytes", fake_read_bytes), patch.object(
                runner, "validate_contract"
            ), patch.object(
                runner, "check_cargo_lock"
            ), patch.object(
                runner, "undeclared", return_value=set()
            ), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("changed while waiting for target lock" in err for err in report["errors"]))

            with patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "2", runner_key: runner_sha}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("evidence inputs changed during verification", report["errors"])

            # Final report write failure (e.g. PermissionError) returns 1 and prints FAILED (not PASSED).
            stdout_buf = io.StringIO()
            with patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "1", runner_key: runner_sha}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ), patch.object(
                runner, "_write_json_atomic", side_effect=PermissionError("read-only report dir")
            ), redirect_stdout(stdout_buf):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            self.assertIn("FAILED:", stdout_buf.getvalue())
            self.assertNotIn("PASSED:", stdout_buf.getvalue())

            @contextmanager
            def failing_lock(_target_dir, **_kwargs):
                yield
                raise OSError("lock release failed")

            with patch.object(runner, "_target_lock", side_effect=failing_lock), patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "1", runner_key: runner_sha}
            ), patch.object(
                runner, "check_cargo_lock"
            ), patch.object(runner, "_run_command_with_process_group", return_value=good_ver), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("lock release failed" in err for err in report["errors"]))

            # Portable option-value forms must unconditionally write argument-error JSON
            # across all Python versions.
            for cli_tail in (
                ["--target-dir", "-", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir=-", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir=-1e3", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir=-1.", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir", "-1", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir", "-dir name", "--output", str(out_path), "--jobs", "0"],
                ["--target-dir", str(target_dir), "--output=-1e3", "--jobs", "0"],
            ):
                with self.subTest(portable_cli=cli_tail), patch.object(
                    runner, "_write_json_atomic"
                ) as mock_write:
                    with self.assertRaises(SystemExit) as ctx:
                        runner.main(cli_tail)
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertTrue(mock_write.called)

            # Interpreter-dependent option values (e.g. `-1e3`, `-1.` across Python 3.11-3.15)
            # must match an independent argparse instance on the running interpreter.
            def _argparse_accepts(opt_name, candidate):
                probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
                probe.add_argument(opt_name)
                try:
                    with redirect_stderr(io.StringIO()):
                        probe.parse_args([opt_name, candidate])
                    return True
                except SystemExit:
                    return False

            for candidate in ("-", "-1", "-1e3", "-1.", "-dir name", "--unknown"):
                expected = _argparse_accepts("--target-dir", candidate)
                with self.subTest(target_dir_candidate=candidate), patch.object(
                    runner, "_write_json_atomic"
                ) as mock_write:
                    with self.assertRaises(SystemExit) as ctx:
                        runner.main(["--target-dir", candidate, "--output", str(out_path), "--jobs", "0"])
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertEqual(mock_write.called, expected)

            for candidate in ("-1", "-1e3", "-1.", "--unknown"):
                expected = _argparse_accepts("--output", candidate)
                with self.subTest(output_candidate=candidate), patch.object(
                    runner, "_write_json_atomic"
                ) as mock_write:
                    with self.assertRaises(SystemExit) as ctx:
                        runner.main(["--target-dir", str(target_dir), "--output", candidate, "--jobs", "0"])
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertEqual(mock_write.called, expected)

            # Argument-report write failure inside _publication_lock must NOT trigger an
            # unlocked retry or misreport a lock-acquisition failure; lock release failure
            # after a successful write must likewise NOT rewrite outside the lock.
            events = []

            @contextmanager
            def tracking_pub_lock(_target_dir, *, fail_release=False):
                events.append("entered")
                try:
                    yield
                finally:
                    events.append("released")
                    if fail_release:
                        raise OSError("unlock failed")

            def failing_first_write(*_w_args):
                events.append("write")
                if events.count("write") == 1:
                    raise OSError("temporary write failure")

            err_buf = io.StringIO()
            with patch.object(runner, "_publication_lock", tracking_pub_lock), patch.object(
                runner, "_write_json_atomic", failing_first_write
            ), redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main(["--target-dir", str(target_dir), "--output", str(out_path), "--jobs", "0"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(events, ["entered", "write", "released"])
            self.assertIn("failed to write error report", err_buf.getvalue())
            self.assertNotIn("failed to acquire publication lock", err_buf.getvalue())

            events.clear()
            err_buf = io.StringIO()

            def recording_only_write(*_w_args):
                events.append("write")

            with patch.object(
                runner, "_publication_lock", lambda td: tracking_pub_lock(td, fail_release=True)
            ), patch.object(runner, "_write_json_atomic", recording_only_write), redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as ctx:
                    runner.main(["--target-dir", str(target_dir), "--output", str(out_path), "--jobs", "0"])
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(events, ["entered", "write", "released"])
            self.assertIn("failed to release publication lock", err_buf.getvalue())
            self.assertNotIn("failed to acquire publication lock", err_buf.getvalue())

            # Publication lock acquire and release failures must still write failed JSON.
            with patch.object(
                runner, "_publication_lock", side_effect=PermissionError("pub lock denied")
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("pub lock denied" in err for err in report["errors"]))

            @contextmanager
            def failing_pub_lock(_target_dir, *, on_release_error=None):
                yield io.StringIO()
                err = OSError("pub lock release failed")
                if on_release_error is not None:
                    on_release_error(err)
                raise err

            with patch.object(runner, "_publication_lock", side_effect=failing_pub_lock), patch.object(
                runner, "_target_lock"
            ), patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "1", runner_key: runner_sha}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("pub lock release failed" in err for err in report["errors"]))

            # Aliased target/publication lock files (symlink or hardlink) must fail closed without deadlocking.
            import os

            for alias_kind in ("symlink", "hardlink"):
                with self.subTest(lock_alias=alias_kind):
                    alias_dir = Path(tmp) / f"alias-{alias_kind}"
                    alias_dir.mkdir()
                    t_lock = alias_dir / runner.LOCK_FILENAME
                    p_lock = alias_dir / runner.PUBLICATION_LOCK_FILENAME
                    t_lock.write_text("")
                    if alias_kind == "symlink":
                        p_lock.symlink_to(t_lock)
                    else:
                        os.link(t_lock, p_lock)
                    with patch.object(
                        runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
                    ):
                        rc = runner.main(["--target-dir", str(alias_dir), "--output", str(out_path)])
                    self.assertEqual(rc, 1)
                    report = json.loads(out_path.read_text())
                    self.assertEqual(report["status"], "failed")
                    self.assertTrue(any("aliases another lock" in err for err in report["errors"]))

            # Publication lock serializes report writes across concurrent runs sharing a target dir,
            # including argument-error invocations (`--jobs 0`).
            import threading
            import time

            pub_order = []
            a_writing = threading.Event()
            release_a = threading.Event()
            orig_write = runner._write_json_atomic
            run_counter = {"n": 0}
            counter_lock = threading.Lock()

            def fake_prove_seq(_contract, _args, meta_out=None):
                with counter_lock:
                    run_counter["n"] += 1
                    idx = run_counter["n"]
                if meta_out is not None:
                    meta_out.update(
                        {
                            "selected_count": 1,
                            "executed_count": 1,
                            "exit_code": 0 if idx == 1 else 1,
                            "expected_complete": 1,
                            "actual_complete": 1,
                            "skipped_slow": [],
                            "errors": [] if idx == 1 else ["second run failed"],
                        }
                    )
                return (idx == 1), {"cap::rule": ("proven" if idx == 1 else "failed", 0.1)}

            def recording_write(path, payload):
                pub_order.append(payload["status"])
                if payload["status"] == "passed":
                    a_writing.set()
                    release_a.wait(timeout=5)
                orig_write(path, payload)

            results_rc = []
            with patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "1", runner_key: runner_sha}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(runner, "prove", side_effect=fake_prove_seq), patch.object(
                runner, "_write_json_atomic", side_effect=recording_write
            ):
                t_a = threading.Thread(
                    target=lambda: results_rc.append(
                        runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
                    )
                )
                t_b = threading.Thread(
                    target=lambda: results_rc.append(
                        runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
                    )
                )
                t_a.start()
                self.assertTrue(a_writing.wait(timeout=5))
                t_b.start()
                time.sleep(0.05)
                self.assertEqual(pub_order, ["passed"])
                release_a.set()
                t_a.join(timeout=5)
                t_b.join(timeout=5)
            self.assertEqual(pub_order, ["passed", "failed"])
            self.assertEqual(json.loads(out_path.read_text())["status"], "failed")
            self.assertEqual(sorted(results_rc), [0, 1])

            # Argument-error report (`--jobs 0`) must also wait for an in-flight publication lock.
            pub_order.clear()
            a_writing.clear()
            release_a.clear()
            arg_exit = []

            def run_bad_arg():
                try:
                    runner.main(["--target-dir", str(target_dir), "--output", str(out_path), "--jobs", "0"])
                except SystemExit as exc:
                    arg_exit.append(exc.code)

            with patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1", runner_key: runner_sha})
            ), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "1", runner_key: runner_sha}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner, "_run_command_with_process_group", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ), patch.object(
                runner, "_write_json_atomic", side_effect=recording_write
            ):
                t_a = threading.Thread(
                    target=lambda: runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
                )
                t_arg = threading.Thread(target=run_bad_arg)
                t_a.start()
                self.assertTrue(a_writing.wait(timeout=5))
                t_arg.start()
                time.sleep(0.05)
                self.assertEqual(pub_order, ["passed"])
                release_a.set()
                t_a.join(timeout=5)
                t_arg.join(timeout=5)
            self.assertEqual(arg_exit, [2])
            self.assertEqual(pub_order, ["passed", "failed"])
            self.assertEqual(json.loads(out_path.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
