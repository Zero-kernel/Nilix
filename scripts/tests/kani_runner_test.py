"""Fail-closed controls for proof evidence (does not substitute for real Kani)."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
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
            "missing definition for helper",
            "undefined function foo",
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
            "internal error: unexpected state",
            "warning: ignored quantifier may produce unsound results",
            "error: verification aborted",
        ):
            text = harness_block(
                end="FAILED",
                failed_checks=("assertion failed",),
                summary=" ** 1 of 4 failed",
                extra_lines=(diag,),
            )
            with self.subTest(diag=diag):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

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
            with self.subTest(text=text):
                parsed, session = runner.parse_session(text)
                if "cap::rule" in parsed:
                    self.assertNotIn(parsed["cap::rule"][0], ("proven", "failed"))
                else:
                    self.assertTrue(session["errors"])

    def test_malformed_harness_path_without_proofs_module_rejected(self):
        text = harness_block(name="cap::rule")
        verdicts, session = runner.parse_session(text)
        self.assertEqual(verdicts, {})
        self.assertTrue(session["errors"])

    def test_vacuous_and_cover_rules(self):
        for text in (
            harness_block(summary=" ** 0 of 0 failed"),
            harness_block(summary=" ** 0 of 2 failed (2 unreachable)"),
            harness_block(cover=" ** 0 of 1 cover properties satisfied"),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "vacuous")

        # Malformed or impossible cover summaries fail as tool error.
        for text in (
            harness_block(cover="** 0 of 1 cover properties satisfied"),
            harness_block(cover=" ** 0 of 0 cover properties satisfied"),
            harness_block(cover=" ** 2 of 1 cover properties satisfied"),
            harness_block(
                cover=" ** 1 of 1 cover properties satisfied",
                extra_lines=(" ** 1 of 1 cover properties satisfied",),
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

        # Missing cover summary is rejected for rules declared in cover_rules (proof & mutation).
        self.assertEqual(
            runner.parse(harness_block(), cover_required={"cap::rule"})["cap::rule"][0],
            "vacuous",
        )
        fail_no_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
        )
        self.assertEqual(
            runner.parse(fail_no_cover, cover_required={"cap::rule"})["cap::rule"][0],
            "vacuous",
        )
        fail_unsat_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            cover=" ** 0 of 1 cover properties satisfied",
        )
        self.assertEqual(
            runner.parse(fail_unsat_cover, cover_required={"cap::rule"})["cap::rule"][0],
            "vacuous",
        )
        fail_sat_cover = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            cover=" ** 1 of 1 cover properties satisfied",
        )
        self.assertEqual(
            runner.parse(fail_sat_cover, cover_required={"cap::rule"})["cap::rule"][0],
            "failed",
        )

    def test_genuinely_interleaved_threads_and_timeout(self):
        # Thread 1 starts harness A, Thread 2 starts and completes B, then Thread 1 finishes A.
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

        timed_out = harness_block(extra_lines=("CBMC timed out",))
        self.assertEqual(runner.parse(timed_out)["cap::rule"][0], "timed out")

    def test_kani_command_construction_omits_unsupported_locked_and_sanitizes_env(self):
        args = argparse.Namespace(jobs=2, timeout=120, solver="minisat")
        captured = {}

        def fake_run(cmd, cwd=None, env=None, **_kwargs):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            captured["env"] = env
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "t"
            with patch.dict(runner.os.environ, {"KANI_MUTATION_FILE": "stale"}, clear=False), patch.object(
                runner.subprocess, "run", side_effect=fake_run
            ):
                code, _ = runner.kani(["cap::rule"], args, target, exact=True)
            self.assertEqual(code, 0)
            self.assertNotIn("--locked", captured["cmd"])
            self.assertIn("--exact", captured["cmd"])
            self.assertIn("-j", captured["cmd"])
            self.assertIn("--harness", captured["cmd"])
            self.assertIn("cap::proofs::rule", captured["cmd"])
            self.assertNotIn("KANI_MUTATION_FILE", captured["env"])
            self.assertEqual((target / "output.log").read_text(), "ok\n")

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

        # Missing Complete summary must fail closed and populate errors.
        truncated = harness_block(name="cap::proofs::a")
        meta = {}
        with patch.object(runner, "kani", return_value=(0, truncated)):
            ok, _ = runner.prove(contract, args, meta_out=meta)
            self.assertFalse(ok)
            self.assertTrue(meta["errors"])

        # Valid complete output passes.
        good = session_output([harness_block(name="cap::proofs::a")], passed=1, failed=0, total=1)
        meta = {}
        with patch.object(runner, "kani", return_value=(0, good)):
            ok, results = runner.prove(contract, args, meta_out=meta)
            self.assertTrue(ok)
            self.assertEqual(results, {"cap::a": ("proven", 0.1)})
            self.assertEqual(meta["selected_count"], 1)
            self.assertEqual(meta["executed_count"], 1)

    def test_mutations_exact_baseline_duplicate_rejection_and_worker_exception(self):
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
        calls = []

        def fake_kani(wanted, _args, target, extra_env=None, exact=False):
            calls.append((list(wanted), target.name, extra_env, exact))
            if extra_env is None:
                return 0, baseline_out
            return 1, mut_out

        with patch.object(runner, "kani", side_effect=fake_kani):
            ok, payload = runner.mutate(contract, args)
        self.assertTrue(ok)
        self.assertEqual(payload["selected_mutations"], 1)
        self.assertEqual(payload["executed_mutations"], 1)
        self.assertEqual(payload["baseline"]["selected_harnesses"], 1)
        self.assertEqual(payload["mutations"], {"update bug": "caught"})
        self.assertEqual(
            calls[0],
            (["ebpf::helper_calls_are_safe::map_update"], "mutations-baseline", None, True),
        )

        # Missing cover summary on a cover_required mutation must fail as vacuous/missed.
        mut_no_cover = session_output(
            [
                harness_block(
                    name="ebpf::proofs::helper_calls_are_safe::map_update",
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                )
            ],
            passed=0,
            failed=1,
            total=1,
        )
        with patch.object(
            runner,
            "kani",
            side_effect=lambda w, a, t, extra_env=None, exact=False: (
                (0, baseline_out) if extra_env is None else (1, mut_no_cover)
            ),
        ):
            ok, payload = runner.mutate(contract, args)
        self.assertFalse(ok)
        self.assertEqual(payload["mutations"]["update bug"], "missed (vacuous)")

        # Worker OSError must preserve baseline evidence and record the error.
        def failing_worker(w, a, t, extra_env=None, exact=False):
            if extra_env is None:
                return 0, baseline_out
            raise OSError("disk full")

        with patch.object(runner, "kani", side_effect=failing_worker):
            ok, payload = runner.mutate(contract, args)
        self.assertFalse(ok)
        self.assertEqual(payload["baseline"]["status"], "passed")
        self.assertEqual(payload["mutations"]["update bug"], "missed (worker error)")
        self.assertTrue(any("disk full" in err for err in payload["errors"]))

        # Duplicate mutation descriptions must be rejected before running Kani.
        dup_contract = json.loads(json.dumps(contract))
        dup_contract["mutations"].append(dict(dup_contract["mutations"][0]))
        with patch.object(runner, "kani") as mock_kani:
            ok, payload = runner.mutate(dup_contract, args)
            self.assertFalse(ok)
            self.assertTrue(payload["errors"])
            mock_kani.assert_not_called()

    def test_undeclared_handles_comments_blank_lines_single_line_macros_and_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "cap").mkdir()
            (src / "cap/proofs.rs").write_text(
                "mod helper_only {\n"
                "    // #[kani::proof]\n"
                "    fn util() { let _ = \"#[kani::proof] {\"; }\n"
                "}\n"
                "#[kani::proof]\n"
                "// explanation comment\n"
                "pub fn commented_rule() {}\n"
                "#[kani::proof]\n\n"
                "fn blank_line_rule() {}\n"
                "#[kani::proof] fn inline_rule() {}\n"
                "macro_rules! emit { () => { #[kani::proof] fn macro_rule() {} } }\n"
                "emit!();\n"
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
                    "cap::inline_rule",
                    "cap::macro_rule",
                    "newmod::hidden_rule",
                },
            )

    def test_strict_json_rejects_duplicate_keys(self):
        with self.assertRaises(ValueError):
            runner.load_json_strict('{"mutations": [1], "mutations": [2]}')
        with self.assertRaises(ValueError):
            runner.load_json_strict('{"rules": {"cap": {"a": [], "a": []}}}')

    def test_exact_version_parsing(self):
        self.assertEqual(runner._parse_kani_version("Kani Rust Verifier 0.68.0 (cargo plugin)"), "0.68.0")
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

    def test_preflight_failure_midrun_tamper_and_lock_release_write_failed_report(self):
        for bad_args in (
            ["--jobs", "0"],
            ["--timeout", "0"],
            ["--watch", "--mutations"],
            ["--watch", "--output", "/tmp/out.json"],
            ["--rule", "", "--rule", "cap"],
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(SystemExit):
                runner.main(bad_args)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            target_dir = Path(tmp) / "target"
            # Seed stale passed report; preflight version failure must overwrite it with failed.
            out_path.write_text('{"status": "passed"}\n')
            bad_ver = subprocess.CompletedProcess(
                ["cargo", "kani", "--version"], 0, "Kani Rust Verifier 0.68.0-dev (cargo plugin)\n", ""
            )
            with patch.object(runner.subprocess, "run", return_value=bad_ver):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["errors"])

            # Mid-run hash tamper detection.
            good_ver = subprocess.CompletedProcess(
                ["cargo", "kani", "--version"], 0, "Kani Rust Verifier 0.68.0 (cargo plugin)\n", ""
            )
            contract = runner.load_json_strict((runner.HERE / "rules.json").read_text())
            with patch.object(runner, "_load_locked_contract", return_value=(contract, {"a": "1"})), patch.object(
                runner, "compute_evidence_sha256", return_value={"a": "2"}
            ), patch.object(runner, "check_cargo_lock"), patch.object(
                runner.subprocess, "run", return_value=good_ver
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("evidence inputs changed during verification", report["errors"])

            # Lock release error must never leave status="passed".
            @contextmanager
            def failing_lock(_target_dir):
                yield
                raise OSError("lock release failed")

            with patch.object(runner, "_target_lock", side_effect=failing_lock), patch.object(
                runner, "_load_locked_contract", return_value=(contract, {"a": "1"})
            ), patch.object(runner, "compute_evidence_sha256", return_value={"a": "1"}), patch.object(
                runner, "check_cargo_lock"
            ), patch.object(runner.subprocess, "run", return_value=good_ver), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(any("lock release failed" in err for err in report["errors"]))


if __name__ == "__main__":
    unittest.main()
