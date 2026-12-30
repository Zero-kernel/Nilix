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


def _consume_char_literal(source, start):
    """If source[start:] begins a Rust char/byte-char literal (not a lifetime), return end index."""
    n = len(source)
    i = start
    if source[i] == "b" and i + 1 < n and source[i + 1] == "'":
        i += 1
    if i >= n or source[i] != "'":
        return None
    if i + 2 < n and source[i + 1] == "\\":
        j = i + 2
        if source[j] in ("'", '"', "\\", "n", "r", "t", "0") and j + 1 < n and source[j + 1] == "'":
            return j + 2
        if source[j] == "x" and j + 3 < n and source[j + 3] == "'":
            return j + 4
        if source[j] == "u" and j + 1 < n and source[j + 1] == "{":
            close = source.find("}'", j + 2)
            if close != -1 and close - j <= 10:
                return close + 2
        return None
    if i + 2 < n and source[i + 1] not in ("'", "\\", "\n", "\r") and source[i + 2] == "'":
        return i + 3
    return None


def strip_rust_comments_and_strings(source):
    """Strip Rust comments, string/raw-string literals, and char literals cleanly."""
    out = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        if ch == "'" or (ch == "b" and nxt == "'"):
            end = _consume_char_literal(source, i)
            if end is not None:
                out.append(" ")
                i = end
                continue
        if ch == "r" or (ch == "b" and nxt == "r"):
            start = i + (2 if ch == "b" else 1)
            j = start
            while j < n and source[j] == "#":
                j += 1
            if j < n and source[j] == '"':
                hashes = j - start
                end_seq = '"' + "#" * hashes
                end_pos = source.find(end_seq, j + 1)
                if end_pos == -1:
                    break
                out.append("\n" * source[i:end_pos + len(end_seq)].count("\n") + " ")
                i = end_pos + len(end_seq)
                continue
        if ch == '"' or (ch == "b" and nxt == '"'):
            i += 2 if ch == "b" else 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                elif source[i] == '"':
                    i += 1
                    break
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_active_fuzz_target_statements(code_text):
    """Extract executable top-level statements inside `fuzz_target!(|...| { ... })`.

    Rejects `#[cfg(...)]` attributes, nested `fn`/`mod` definitions, and macro
    invocations (like `stringify!(...)`) when checking oracle invocations.
    """
    matches = list(re.finditer(r"\bfuzz_target!\s*\(\s*\|[^|]*\|\s*\{", code_text))
    if len(matches) != 1:
        raise ValueError("fuzz target must contain exactly one fuzz_target!(|...| { ... }) block")
    start = matches[0].end()
    depth = 1
    pos = start
    while pos < len(code_text) and depth > 0:
        if code_text[pos] == "{":
            depth += 1
        elif code_text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise ValueError("unbalanced braces in fuzz_target! block")
    body = code_text[start:pos - 1]

    # Split top-level statements (at brace/paren/bracket depth 0) inside the closure.
    statements = []
    buf = []
    b_depth = p_depth = k_depth = 0
    for ch in body:
        if ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "[":
            k_depth += 1
        elif ch == "]":
            k_depth = max(0, k_depth - 1)
        if ch == ";" and b_depth == 0 and p_depth == 0 and k_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)

    executable = []
    for stmt in statements:
        # Never credit conditionally compiled statements, local fn/mod defs, or macro calls.
        if re.search(r"#\s*\[\s*cfg\b", stmt):
            continue
        if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:fn|mod)\b", stmt):
            continue
        if re.match(r"^[A-Za-z_]\w*\s*!", stmt):
            continue
        # Strip any nested macro invocations like `stringify!(...)` inside an expression.
        cleaned_stmt = re.sub(r"\b[A-Za-z_]\w*\s*!\s*\([^)]*\)", " ", stmt)
        executable.append(cleaned_stmt)
    return "\n".join(executable)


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
        code_text = strip_rust_comments_and_strings(source.read_text())
        if entry["campaign"] and (entry["level"] == "model-only" or "MockKernelContext" in code_text):
            raise ValueError("model-only target must not count as a production campaign")
        if entry["level"] == "production-component":
            raw_oracles = entry["oracle"]
            if isinstance(raw_oracles, str):
                oracles = [raw_oracles]
            elif isinstance(raw_oracles, list):
                oracles = raw_oracles
            else:
                raise ValueError("component target oracle must be a string or list of strings")
            if not oracles or not all(isinstance(item, str) for item in oracles):
                raise ValueError("component target oracle entries must be non-empty strings")
            if len(oracles) != len(set(oracles)) or not entry["regressions"]:
                raise ValueError("component target is disconnected from its regression oracle")
            active_code = _extract_active_fuzz_target_statements(code_text)
            for raw_oracle in oracles:
                if not raw_oracle.startswith("real:"):
                    raise ValueError("component target oracle must start with real:")
                oracle = raw_oracle.removeprefix("real:")
                if not re.fullmatch(r"[A-Za-z_]\w*", oracle):
                    raise ValueError(f"invalid oracle identifier: {oracle!r}")
                if not re.search(rf"\bstateful::{re.escape(oracle)}\s*\(", active_code):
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
