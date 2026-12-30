#!/usr/bin/env python3
"""Fail closed on unclassified targets, campaign drift and missing semantic tests.

This is an execution contract, not a claim of percentage/branch coverage.
Legacy mock tests may run but never satisfy a required production oracle.
"""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def validate_contract(root, contract):
    if contract.get("version") != 1:
        raise ValueError("unknown coverage contract version")
    targets = contract["targets"]
    registered = {b["name"] for b in tomllib.loads((root / "fuzz/Cargo.toml").read_text())["bin"]}
    sources = {p.stem for p in (root / "fuzz/fuzz_targets").glob("*.rs")}
    if set(targets) != registered or registered != sources:
        raise ValueError("every Cargo target and target source needs a coverage classification")
    matrix = re.findall(r"^\s+target: \[([^\]]+)\]$", (root / ".github/workflows/fuzz.yml").read_text(), re.M)
    if len(matrix) != 1:
        raise ValueError("ambiguous or missing campaign matrix")
    scheduled = [name.strip() for name in matrix[0].split(",")]
    expected = {n for n, t in targets.items() if t["campaign"]}
    if len(scheduled) != len(set(scheduled)) or set(scheduled) != expected:
        raise ValueError("scheduled campaigns drifted from coverage contract")
    required = set(contract["additional_required_tests"])
    for name, entry in targets.items():
        source = root / entry["source"]
        if source != root / "fuzz/fuzz_targets" / (name + ".rs") or not source.is_file():
            raise ValueError("target source mismatch")
        if entry["level"] not in {"production-component", "production-parser", "guest-e2e", "model-only"}:
            raise ValueError("unknown coverage level")
        if entry["campaign"] and (entry["level"] == "model-only" or "MockKernelContext" in source.read_text()):
            raise ValueError("model-only target must not count as a production campaign")
        if entry["level"] == "production-component":
            raw_oracles = entry["oracle"]
            oracles = [raw_oracles] if isinstance(raw_oracles, str) else list(raw_oracles)
            source_text = source.read_text()
            if not oracles or not entry["regressions"]:
                raise ValueError("component target is disconnected from its regression oracle")
            for raw_oracle in oracles:
                if not isinstance(raw_oracle, str) or not raw_oracle.startswith("real:"):
                    raise ValueError("component target oracle must start with real:")
                oracle = raw_oracle.removeprefix("real:")
                if not oracle or f"stateful::{oracle}(" not in source_text:
                    raise ValueError("component target is disconnected from its regression oracle")
        required.update(entry["regressions"])
    if not required or any(name.startswith("mock_kernel::") for name in required):
        raise ValueError("required tests must exercise production oracles")
    return required


def verify_events(output, required):
    passed = set()
    suites = []
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "test" and event.get("event") == "ok":
            name = event["name"]
            if name in passed:
                raise ValueError(f"duplicate test result: {name}")
            passed.add(name)
        if event.get("type") == "test" and event.get("event") in {"failed", "ignored"}:
            raise ValueError(f"failed/ignored test: {event.get('name')}")
        if event.get("type") == "suite" and event.get("event") in {"ok", "failed"}:
            suites.append(event)
    if len(suites) != 1 or suites[0]["event"] != "ok" or suites[0].get("failed") != 0:
        raise ValueError("missing or failed terminal test suite")
    if not required <= passed or suites[0].get("passed") != len(passed):
        raise ValueError(f"missing/count-mismatched tests: {sorted(required - passed)}")
    return sorted(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()
    contract = json.loads((ROOT / "fuzz/coverage.json").read_text())
    report = {"status": "failed", "targets": contract["targets"]}
    status = 1
    try:
        required = validate_contract(ROOT, contract)
        manifest = "fuzz/Cargo.toml"
        if args.models:
            manifest = "tools/concurrency_models/Cargo.toml"
            required = {"tests::publication_cannot_be_hidden_by_a_stale_conclusive_scan",
                        "tests::concurrent_publications_are_not_lost"}
            report = {"status": "failed", "scope": "production StealHint; Loom preemption bound 2"}
        result = subprocess.run([
            "cargo", "+nightly-2025-12-08", "test", "--locked", "--manifest-path", manifest,
            "--target", "x86_64-unknown-linux-gnu", "--lib", "--", "--format=json", "-Z", "unstable-options",
        ], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(result.stdout, end="")
        if result.returncode:
            raise ValueError(f"cargo tests failed: {result.returncode}")
        report["passed"] = verify_events(result.stdout, required)
        report["required"] = sorted(required)
        report["status"] = "passed"
        status = 0
    except (ValueError, KeyError, OSError) as error:
        report["error"] = str(error)
        print(f"coverage contract failed: {error}", file=sys.stderr)
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
