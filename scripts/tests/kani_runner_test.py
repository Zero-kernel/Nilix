"""Fail-closed controls for proof evidence (does not substitute for real Kani)."""
import argparse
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


def session_output(blocks, passed=None, failed=None, total=None):
    text = "".join(blocks)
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

    def test_rejects_infra_and_empty_failed_checks_as_tool_error(self):
        for bad_check in (
            "",
            "unwinding assertion loop 0",
            "Unwinding assertion loop 1",
            "foo is not currently supported by Kani",
            "unsupported construct in harness",
            "Kani currently doesn't support inline asm",
            "CBMC failed with solver error",
        ):
            text = harness_block(
                end="FAILED",
                failed_checks=(bad_check,),
                summary=" ** 1 of 12 failed",
            )
            with self.subTest(bad_check=bad_check):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

    def test_rejects_truncated_corrupt_missing_and_duplicate_records(self):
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
            # Inconsistent summary vs terminal status
            harness_block(end="SUCCESSFUL", summary=" ** 1 of 4 failed"),
            harness_block(
                end="FAILED",
                failed_checks=("assertion",),
                summary=" ** 0 of 4 failed",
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
            # Orphaned / malformed protocol markers
            "VERIFICATION:- SUCCESSFUL\n" + harness_block(),
            "Checking harness cap::proofs::other..\n" + harness_block(),
        ]
        for text in cases:
            with self.subTest(text=text):
                parsed = runner.parse(text)
                if "cap::rule" in parsed:
                    self.assertNotIn(parsed["cap::rule"][0], ("proven", "failed"))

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
            harness_block(cover="** 0 of 1 cover properties satisfied"),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "vacuous")

        # Impossible or malformed cover summaries fail as tool error.
        for text in (
            harness_block(cover=" ** 0 of 0 cover properties satisfied"),
            harness_block(cover=" ** 2 of 1 cover properties satisfied"),
            harness_block(
                cover=" ** 1 of 1 cover properties satisfied",
                extra_lines=(" ** 1 of 1 cover properties satisfied",),
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(runner.parse(text)["cap::rule"][0], "tool error")

        # Missing cover summary is rejected for rules declared in cover_rules.
        self.assertEqual(
            runner.parse(harness_block(), cover_required={"cap::rule"})["cap::rule"][0],
            "vacuous",
        )
        self.assertEqual(
            runner.parse(
                harness_block(cover=" ** 1 of 1 cover properties satisfied"),
                cover_required={"cap::rule"},
            )["cap::rule"][0],
            "proven",
        )

    def test_threaded_interleaved_blocks_and_timeout(self):
        # Kani 0.68.0 prefixes block start with `Thread N: `; continuation lines inherit it.
        block1 = harness_block(name="cap::proofs::a").splitlines()
        block2 = harness_block(name="cap::proofs::b").splitlines()
        interleaved = (
            f"Thread 1: {block1[0]}\n"
            + "\n".join(block1[1:])
            + f"\nThread 2: {block2[0]}\n"
            + "\n".join(block2[1:])
            + "\nComplete - 2 successfully verified harnesses, 0 failures, 2 total.\n"
        )
        verdicts, session = runner.parse_session(interleaved)
        self.assertEqual(verdicts["cap::a"], ("proven", 0.1))
        self.assertEqual(verdicts["cap::b"], ("proven", 0.1))
        self.assertEqual(session["complete"], {"passed": 2, "failed": 0, "total": 2})
        self.assertEqual(session["errors"], [])

        timed_out = harness_block(extra_lines=("CBMC timed out",))
        self.assertEqual(runner.parse(timed_out)["cap::rule"][0], "timed out")

    def test_prove_rejects_unexpected_declared_harness_and_missing_complete(self):
        contract = {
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
        # Extra declared harness `cap::b` must fail closed.
        extra_output = session_output(
            [harness_block(name="cap::proofs::a"), harness_block(name="cap::proofs::b")],
            passed=2,
            failed=0,
            total=2,
        )
        with patch.object(runner, "kani", return_value=(0, extra_output)):
            ok, results = runner.prove(contract, args)
            self.assertFalse(ok)
            self.assertEqual(results["cap::b"][0], "unexpected")

        # Missing Complete summary must fail closed.
        truncated = harness_block(name="cap::proofs::a")
        with patch.object(runner, "kani", return_value=(0, truncated)):
            ok, _ = runner.prove(contract, args)
            self.assertFalse(ok)

        # Valid complete output passes.
        good = session_output([harness_block(name="cap::proofs::a")], passed=1, failed=0, total=1)
        with patch.object(runner, "kani", return_value=(0, good)):
            ok, results = runner.prove(contract, args)
            self.assertTrue(ok)
            self.assertEqual(results, {"cap::a": ("proven", 0.1)})

    def test_mutations_exact_baseline_and_duplicate_rejection(self):
        # Prefix-collision contract: `map_update` must NOT pull in `map_update_irq`.
        contract = {
            "rules": {
                "ebpf": {
                    "helper_calls_are_safe": ["map_update", "map_update_irq"],
                }
            },
            "slow": [],
            "cover_rules": [],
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
            [harness_block(name="ebpf::proofs::helper_calls_are_safe::map_update")],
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
                )
            ],
            passed=0,
            failed=1,
            total=1,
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
        # Baseline used exact targeting and excluded `map_update_irq`.
        self.assertEqual(
            calls[0],
            (
                ["ebpf::helper_calls_are_safe::map_update"],
                "mutations-baseline",
                None,
                True,
            ),
        )
        self.assertEqual(calls[1][1], "mutation-0")
        self.assertTrue(calls[1][3])

        # Duplicate mutation descriptions must be rejected before running Kani.
        dup_contract = json.loads(json.dumps(contract))
        dup_contract["mutations"].append(dict(dup_contract["mutations"][0]))
        with patch.object(runner, "kani") as mock_kani:
            ok, payload = runner.mutate(dup_contract, args)
            self.assertFalse(ok)
            self.assertTrue(payload["errors"])
            mock_kani.assert_not_called()

    def test_mutations_require_passing_baseline_and_real_counterexample(self):
        contract = {
            "rules": {"cap": {"rule": []}},
            "slow": [],
            "cover_rules": [],
            "mutations": [
                {
                    "bug": "control",
                    "file": "cap/lib.rs",
                    "from": "a",
                    "to": "b",
                    "caught_by": "cap::rule",
                }
            ],
        }
        args = argparse.Namespace(
            rule=[],
            slow=False,
            jobs=1,
            timeout=60,
            solver="minisat",
            target_dir=Path("/tmp/kani-controls"),
        )
        with patch.object(runner, "prove", return_value=(False, {"cap::rule": ("failed", 0.1)})), patch.object(
            runner, "kani"
        ) as kani_mock:
            ok, payload = runner.mutate(contract, args)
            self.assertFalse(ok)
            self.assertEqual(payload["baseline"]["status"], "failed")
            self.assertEqual(payload["executed_mutations"], 0)
            kani_mock.assert_not_called()

        good_fail = session_output(
            [
                harness_block(
                    end="FAILED",
                    failed_checks=("assertion failed",),
                    summary=" ** 1 of 4 failed",
                )
            ],
            passed=0,
            failed=1,
            total=1,
        )
        unwind_fail = session_output(
            [
                harness_block(
                    end="FAILED",
                    failed_checks=("unwinding assertion loop 0",),
                    summary=" ** 1 of 12 failed",
                )
            ],
            passed=0,
            failed=1,
            total=1,
        )
        truncated_fail = harness_block(
            end="FAILED",
            failed_checks=("assertion failed",),
            summary=" ** 1 of 4 failed",
            duration=None,
        )
        for code, text, expected in [
            (1, good_fail, True),
            (0, good_fail, False),
            (137, good_fail, False),
            (1, unwind_fail, False),
            (1, truncated_fail, False),
            (1, session_output([harness_block(end="FAILED", summary=" ** 1 of 4 failed")], 0, 1, 1), False),
            (0, session_output([harness_block()], 1, 0, 1), False),
        ]:
            with self.subTest(code=code, expected=expected):
                with patch.object(runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})), patch.object(
                    runner, "kani", return_value=(code, text)
                ):
                    self.assertEqual(runner.mutate(contract, args)[0], expected)

    def test_undeclared_handles_pub_fn_helper_mod_and_new_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            (src / "cap").mkdir()
            (src / "cap/proofs.rs").write_text(
                "mod helper_only {\n    fn util() {}\n}\n"
                "#[kani::proof]\n"
                "pub fn visible_rule() {}\n"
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
            self.assertEqual(drift, {"cap::visible_rule", "newmod::hidden_rule"})

    def test_evidence_manifest_includes_cargo_files_and_posix_keys(self):
        hashes = runner.compute_evidence_sha256()
        self.assertIn("tools/kani_proofs/Cargo.toml", hashes)
        self.assertIn("tools/kani_proofs/Cargo.lock", hashes)
        self.assertIn("tools/kani_proofs/rules.json", hashes)
        self.assertIn("tools/kani_proofs/build.rs", hashes)
        self.assertIn("tools/kani_proofs/run.py", hashes)
        for key in hashes:
            self.assertNotIn("\\", key)

    def test_checked_in_contract_is_valid_and_has_no_drift(self):
        contract = json.loads((runner.HERE / "rules.json").read_text())
        runner.validate_contract(contract, check_mutation_sources=True)
        self.assertEqual(runner.undeclared(contract), set())

    def test_cli_validation_and_midrun_hash_tamper_detection(self):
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
            fake_ver = subprocess.CompletedProcess(["cargo", "kani", "--version"], 0, "kani 0.68.0\n", "")
            hash_calls = iter([{"a": "1"}, {"a": "2"}])
            with patch.object(runner.subprocess, "run", return_value=fake_ver), patch.object(
                runner, "compute_evidence_sha256", side_effect=lambda: next(hash_calls)
            ), patch.object(
                runner, "prove", return_value=(True, {"cap::rule": ("proven", 0.1)})
            ):
                rc = runner.main(["--target-dir", str(target_dir), "--output", str(out_path)])
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("evidence inputs changed during verification", report["errors"])


if __name__ == "__main__":
    unittest.main()
