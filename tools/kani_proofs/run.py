#!/usr/bin/env python3
"""Run the Kani proofs and check that none is missing, failed or timed out.

    run.py                      every rule, without the cases listed as slow
    run.py --slow               the slow cases too
    run.py --rule delegation    only the rules whose name contains the text
    run.py --mutations          plant each known bug; a proof must catch it
    run.py --watch              rerun when a proven source file changes
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
KERNEL = REPO_ROOT / "kernel"
KERNEL_SOURCES = [
    KERNEL / "cap/lib.rs",
    KERNEL / "cap/types.rs",
    KERNEL / "seccomp/types.rs",
    KERNEL / "kernel_core/ebpf.rs",
]
SOURCES = [*KERNEL_SOURCES, *sorted(HERE.glob("src/**/*.rs"))]

THREAD_RE = re.compile(r"^Thread (\d{1,6}): ?(.*)$")
HARNESS_RE = re.compile(r"^Checking harness ([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)\.\.\.$")
SUMMARY_RE = re.compile(r"^ \*\* (\d{1,12}) of (\d{1,12}) failed(?: \(([^)]+)\))?$")
COVER_RE = re.compile(
    r"^ \*\* (\d{1,12}) of (\d{1,12}) cover properties satisfied(?: \(([^)]+)\))?$"
)
TIME_RE = re.compile(r"^Verification Time:\s+(\d{1,12}(?:\.\d{1,9})?)s$")
VERIF_FAILED_FOR_RE = re.compile(
    r"^Verification failed for - ([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)$"
)
COMPLETE_RE = re.compile(
    r"^Complete - (\d{1,12}) successfully verified harnesses, "
    r"(\d{1,12}) failures, (\d{1,12}) total\.$"
)
KANI_VERSION_RE = re.compile(
    r"^(?:kani(?:\s+rust\s+verifier)?)\s+([^\s()]+)", re.IGNORECASE
)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
LOCK_FILENAME = ".kani-runner.lock"
PUBLICATION_LOCK_FILENAME = ".kani-runner.publish.lock"
OUTPUT_LOG_FILENAME = "output.log"
SUBPROCESS_PROBE_TIMEOUT_SECONDS = 60
DEFAULT_SUBPROCESS_OVERHEAD_SECONDS = 600
_PROCESS_GROUP_DRAIN_GRACE_SECONDS = 5.0
# Unified infrastructure / solver / tool error patterns applied to BOTH
# `Failed Checks:` lines and standalone diagnostic lines in Kani terse output.
INFRA_AND_DIAGNOSTIC_PATTERNS = (
    "unwinding assertion",
    "unwinding",
    "is not currently supported by kani",
    "unsupported construct",
    "kani currently doesn't support",
    "cbmc failed",
    "cbmc timed out",
    "cbmc timeout",
    "verification timed out",
    "verification timeout",
    "run out of memory",
    "out of memory",
    "solver error",
    "internal error",
    "missing definition",
    "undefined function",
    "ignored quantifier",
    "unsound",
    "reached unreachable code during symbolic execution",
    "panicked at",
    "kani has detected",
)
# Match explicit property-status / CheckStatus diagnostics with any whitespace.
PROPERTY_STATUS_RE = re.compile(
    r"\b(?:status\s*:\s*|checkstatus\s*::\s*)(?:error|undetermined|unknown)\b",
    re.IGNORECASE,
)
# Match compiler/tool error diagnostics (`error:`, `error :`, `error[E0308] :`) without
# matching Rust enum/module paths like `HeapAdmissionError::LimitExceeded`.
RUSTC_OR_TOOL_ERROR_RE = re.compile(
    r"(?:^|[\s(\[])error(?:\s*\[e\d+\])?\s*:(?!:)", re.IGNORECASE
)
# Match CBMC failure/timeout/OOM diagnostics regardless of separating punctuation (`CBMC: timed out`).
CBMC_DIAGNOSTIC_RE = re.compile(
    r"\bcbmc\s*[:\-]?\s*(?:failed|timed\s+out|timeout|error|crashed|"
    r"appears\s+to\s+have\s+run\s+out\s+of\s+memory|out\s+of\s+memory)\b",
    re.IGNORECASE,
)
# Kani 0.68.0 (`kani-compiler`) emits this non-fatal codegen warning header during
# compilation before any harness runs when std/core contains constructs lowered to
# `assert(false, "... is not currently supported by Kani")` if reachable.
KANI_CODEGEN_UNSUPPORTED_WARNING_RE = re.compile(
    r"^warning:\s+Found the following unsupported constructs:\s*$"
)


class RunnerError(RuntimeError):
    """Controlled runner error captured into structured failure reports."""


class KaniLogWriteError(OSError):
    """Raised when `cargo kani` finished, so its result is preserved, but persisting output.log failed."""

    def __init__(self, message, *, returncode, output, cause):
        super().__init__(message)
        self.returncode = returncode
        self.output = output
        self.cause = cause


class KaniSubprocessTimeoutError(RunnerError):
    """Raised when a `cargo kani` subprocess exceeds its overall wall-clock deadline."""

    def __init__(self, message, *, timeout, output="", log_error=None):
        super().__init__(message)
        self.timeout = timeout
        self.output = output
        self.log_error = log_error


class RunnerInterruptedError(BaseException):
    """Raised on SIGTERM so cleanup handlers kill active process groups and write failed reports."""

    def __init__(self, signum):
        super().__init__(f"terminated by signal {signum}")
        self.signum = signum


_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS = {}
_CANCEL_SIGNAL = None
_DEFER_DEPTH = 0
_SIGNAL_HANDLERS_DEPTH = 0


def evidence_files():
    """Return every file that defines or interprets the proof run."""
    files = [
        *KERNEL_SOURCES,
        *sorted(HERE.glob("src/**/*.rs")),
        HERE / "Cargo.toml",
        HERE / "Cargo.lock",
        HERE / "rules.json",
        HERE / "build.rs",
        Path(__file__).resolve(),
    ]
    unique = {p.resolve() for p in files}
    return sorted(unique, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def compute_evidence_sha256(overrides=None):
    overrides = {Path(k).resolve(): v for k, v in (overrides or {}).items()}
    hashes = {}
    for path in evidence_files():
        raw = overrides[path] if path in overrides else path.read_bytes()
        hashes[path.relative_to(REPO_ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return hashes


def load_json_strict(text):
    """Parse JSON while rejecting duplicate keys at every object nesting level."""
    def reject_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key!r}")
            obj[key] = value
        return obj

    return json.loads(text, object_pairs_hook=reject_duplicates)


def harnesses(rules, only=()):
    names = []
    for module, group in rules.items():
        for rule, cases in group.items():
            names += [f"{module}::{rule}::{case}" for case in cases] or [f"{module}::{rule}"]
    return [name for name in names if not only or any(text in name for text in only)]


def cover_required_harnesses(contract):
    required = set()
    cover_rules = contract.get("cover_rules", ())
    if not isinstance(cover_rules, list):
        raise ValueError("rules.json 'cover_rules' must be a list")
    for rule_name in cover_rules:
        if not isinstance(rule_name, str):
            raise ValueError(f"invalid cover_rules entry: {rule_name!r}")
        parts = rule_name.split("::")
        if len(parts) != 2:
            raise ValueError(f"invalid cover_rules entry: {rule_name!r}")
        module, rule = parts
        cases = contract["rules"].get(module, {}).get(rule)
        if cases is None:
            raise ValueError(f"unknown cover_rules entry: {rule_name!r}")
        required.update(harnesses({module: {rule: cases}}))
    return required


def path_of(name):
    """`cap::rule::case` as Kani names it: the harnesses live in `cap::proofs`."""
    return name.replace("::", "::proofs::", 1)


def _normalize_kani_path(raw_path):
    parts = raw_path.split("::")
    if len(parts) < 3 or parts[1] != "proofs" or "proofs" in parts[2:]:
        return None
    return "::".join([parts[0], *parts[2:]])


def _parse_summary_details(detail_text, total):
    unreachable = 0
    undetermined = 0
    if not detail_text:
        return unreachable, undetermined, True
    seen_kinds = set()
    for part in detail_text.split(","):
        token = part.strip()
        match = re.fullmatch(r"(\d{1,12}) (unreachable|undetermined)", token)
        if not match:
            return 0, 0, False
        count = int(match.group(1))
        kind = match.group(2)
        if kind in seen_kinds:
            return 0, 0, False
        seen_kinds.add(kind)
        if kind == "unreachable":
            unreachable = count
        else:
            undetermined = count
    if unreachable > total or undetermined > total or unreachable + undetermined > total:
        return 0, 0, False
    return unreachable, undetermined, True


def _strip_ansi(text):
    return ANSI_ESCAPE_RE.sub("", text)


def _is_infra_or_diagnostic_error(text):
    plain = _strip_ansi(text)
    normalized = re.sub(r"\s+", " ", plain).strip()
    lowered = normalized.lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in INFRA_AND_DIAGNOSTIC_PATTERNS):
        return True
    if PROPERTY_STATUS_RE.search(plain):
        return True
    if CBMC_DIAGNOSTIC_RE.search(normalized):
        return True
    return bool(RUSTC_OR_TOOL_ERROR_RE.search(normalized))


def _looks_like_malformed_protocol_line(line):
    """Catch near-protocol lines with irregular spacing/punctuation (e.g. tabs, double spaces, missing colons)."""
    stripped = line.lstrip()
    if re.match(
        r"^VERIFICATION(?:\s*[:-]|\s+(?:SUCCESSFUL|FAILED|INCONCLUSIVE|UNKNOWN|ERROR|TIMED?\s*OUT)\b)",
        stripped,
        re.IGNORECASE,
    ) and not line.startswith("VERIFICATION:- "):
        return True
    if re.match(r"^Failed\s+Checks(?:\s*:|\s+\S|\s*$)", stripped) and not line.startswith("Failed Checks:"):
        return True
    if re.match(r"^Checking\s+harness\b", stripped) and not line.startswith("Checking harness "):
        return True
    if re.match(r"^Verification\s+Time(?:\s*:|\s+\d|\s*$)", stripped) and not line.startswith(
        "Verification Time:"
    ):
        return True
    if re.match(r"^Verification\s+failed\s+for\b", stripped) and not line.startswith(
        "Verification failed for - "
    ):
        return True
    if re.match(r"^Complete\s*-", stripped) and not line.startswith("Complete - "):
        return True
    if re.match(r"^CBMC\s+timed\s+out\b", stripped) and not line.startswith("CBMC timed out"):
        return True
    if re.match(r"^\*\s*\*\s*\d+\s+of\s+\d+\b", stripped) and not (
        SUMMARY_RE.match(line) or COVER_RE.match(line)
    ):
        return True
    if re.match(r"^Thread(?:\s+|\d)", stripped) and not THREAD_RE.match(line):
        return True
    return False


def _looks_like_protocol_marker(text):
    """Return True if text begins with any Kani protocol record marker (valid or malformed)."""
    stripped = _strip_ansi(text).lstrip()
    if not stripped:
        return False
    return (
        stripped.startswith("VERIFICATION:-")
        or stripped.startswith("Failed Checks:")
        or stripped.startswith("Checking harness")
        or stripped.startswith("Verification Time:")
        or stripped.startswith("Verification failed for")
        or stripped.startswith("Complete -")
        or stripped.startswith("CBMC timed out")
        or bool(THREAD_RE.match(stripped))
        or bool(SUMMARY_RE.match(text))
        or bool(COVER_RE.match(text))
        or bool(re.match(r"^\*\s*\*\s*\d+\s+of\s+\d+\b", stripped))
        or _looks_like_malformed_protocol_line(stripped)
    )


def parse_session(output, cover_required=(), allow_unsatisfied_cover=()):
    """Parse Kani terse output fail-closed, returning (verdicts, session_info).

    Enforces per-harness protocol phases:
      1. Harness started (`Checking harness <module>::proofs::...`)
      2. Property summary, optional cover summary, and `Failed Checks:` (all BEFORE terminal)
      3. Terminal verdict (`VERIFICATION:- SUCCESSFUL|FAILED|...`)
      4. Duration (`Verification Time: <n>s`) closes the harness record
      5. Optional `Verification failed for - <path>` lines (after harnesses, before `Complete`)
      6. Final `Complete - X successfully verified harnesses, Y failures, Z total.` closes session
    """
    results, current = {}, {}
    thread = "0"
    session_errors = []
    complete = None
    failed_for = []
    in_failed_for_phase = False
    cover_required = set(cover_required)
    allow_unsatisfied_cover = set(allow_unsatisfied_cover)

    def _record_complete(complete_match):
        nonlocal complete
        if not results and int(complete_match.group(3)) > 0:
            session_errors.append("session completion preceded harness output")
        passed, failed, total = map(int, complete_match.groups())
        if passed + failed != total:
            session_errors.append("inconsistent session completion counts")
        complete = {"passed": passed, "failed": failed, "total": total}

    for raw in output.splitlines():
        if complete is not None:
            if raw.strip():
                session_errors.append(f"trailing content after session completion: {raw!r}")
            continue

        clean_raw = _strip_ansi(raw)
        if in_failed_for_phase:
            if not raw.strip():
                continue
            complete_match = COMPLETE_RE.match(clean_raw)
            if complete_match:
                _record_complete(complete_match)
                continue
            failed_for_match = VERIF_FAILED_FOR_RE.match(clean_raw)
            if failed_for_match:
                norm = _normalize_kani_path(failed_for_match.group(1))
                if norm is None:
                    session_errors.append(f"malformed failed-harness summary path: {clean_raw!r}")
                else:
                    failed_for.append(norm)
                continue
            session_errors.append(
                f"unexpected record during failed-harness summary phase: {raw!r}"
            )
            continue

        # Session-level summaries (`Complete - ...`, `Verification failed for - ...`)
        # are emitted unprefixed by Kani; handle them BEFORE worker-thread prefix stripping.
        complete_match = COMPLETE_RE.match(clean_raw)
        if complete_match:
            _record_complete(complete_match)
            continue
        if clean_raw.startswith("Complete -"):
            session_errors.append(f"malformed session completion line: {clean_raw!r}")
            continue

        failed_for_match = VERIF_FAILED_FOR_RE.match(clean_raw)
        if failed_for_match:
            if not results:
                session_errors.append("failed-harness summary preceded harness output")
            elif not all(
                r["terminal"] is not None and (r["seconds"] is not None or r["timeout"])
                for r in results.values()
            ):
                session_errors.append(
                    f"failed-harness summary preceded harness completion: {clean_raw!r}"
                )
            in_failed_for_phase = True
            norm = _normalize_kani_path(failed_for_match.group(1))
            if norm is None:
                session_errors.append(f"malformed failed-harness summary path: {clean_raw!r}")
            else:
                failed_for.append(norm)
            continue
        if clean_raw.startswith("Verification failed for"):
            session_errors.append(f"malformed failed-harness summary line: {clean_raw!r}")
            continue

        if re.match(r"^Thread(?:\s+|\d)", clean_raw) and not THREAD_RE.match(clean_raw):
            session_errors.append(f"malformed thread prefix: {raw!r}")
            continue
        prefix = THREAD_RE.match(clean_raw)
        if prefix:
            thread, line = prefix.groups()
            inner_stripped = line.lstrip()
            if re.match(r"^Thread(?:\s+|\d)", inner_stripped):
                session_errors.append(f"nested thread prefix: {raw!r}")
                continue
            if re.match(r"^(?:Complete\s*-|Verification\s+failed\s+for\b)", inner_stripped):
                session_errors.append(f"worker-prefixed session summary: {raw!r}")
                continue
        else:
            line = clean_raw

        stripped = line.lstrip()

        if _looks_like_malformed_protocol_line(line):
            session_errors.append(f"malformed protocol line: {line!r}")
            continue

        # Detect indented/malformed protocol markers before normal dispatch.
        if line != stripped and (
            stripped.startswith("Checking harness")
            or stripped.startswith("VERIFICATION:-")
            or stripped.startswith("Failed Checks:")
            or stripped.startswith("Verification Time:")
            or stripped.startswith("Complete -")
            or stripped.startswith("Verification failed for")
            or stripped.startswith("CBMC timed out")
        ):
            session_errors.append(f"malformed indented protocol line: {line!r}")
            continue

        if line.startswith("Checking harness"):
            if in_failed_for_phase:
                session_errors.append(f"harness header after failed-harness summary: {line!r}")
                continue
            started = HARNESS_RE.match(line)
            if not started:
                session_errors.append(f"malformed harness header: {line!r}")
                current.pop(thread, None)
                continue
            name = _normalize_kani_path(started.group(1))
            if name is None:
                session_errors.append(f"malformed harness path: {started.group(1)!r}")
                current.pop(thread, None)
                continue
            current[thread] = name
            if name in results:
                results[name]["invalid"] = True
            else:
                results[name] = dict(
                    terminal=None,
                    failed_checks=[],
                    infra_failed_checks=0,
                    infra_failure=False,
                    infra_details=[],
                    summary=None,
                    cover=None,
                    cover_undetermined=0,
                    empty=False,
                    invalid=False,
                    timeout=False,
                    seconds=None,
                    closed=False,
                )
            continue

        is_protocol_line = (
            line.startswith("VERIFICATION:-")
            or line.startswith("Failed Checks:")
            or line.startswith("Verification Time:")
            or line.startswith("CBMC timed out")
            or stripped.startswith("**")
        )
        name = current.get(thread)
        if name is None:
            if (
                not prefix
                and not results
                and KANI_CODEGEN_UNSUPPORTED_WARNING_RE.match(line)
            ):
                continue
            if is_protocol_line or (stripped and _is_infra_or_diagnostic_error(line)):
                session_errors.append(f"orphaned verification/diagnostic record: {line!r}")
            continue

        row = results[name]
        if row["closed"] and (is_protocol_line or (stripped and _is_infra_or_diagnostic_error(line))):
            row["invalid"] = True
            continue

        if line.startswith("VERIFICATION:-"):
            if not line.startswith("VERIFICATION:- ") or row["terminal"] is not None:
                row["invalid"] = True
            else:
                row["terminal"] = line.removeprefix("VERIFICATION:- ").strip()
        elif line.startswith("Failed Checks:"):
            # Must precede terminal verdict.
            if row["terminal"] is not None:
                row["invalid"] = True
            else:
                detail = line.removeprefix("Failed Checks:").strip()
                if _looks_like_protocol_marker(detail):
                    row["invalid"] = True
                    session_errors.append(
                        f"protocol marker embedded in Failed Checks detail: {line!r}"
                    )
                elif _is_infra_or_diagnostic_error(detail):
                    row["infra_failure"] = True
                    row["infra_failed_checks"] += 1
                    row["infra_details"].append(detail)
                else:
                    row["failed_checks"].append(detail)
        elif covers := COVER_RE.match(line):
            if row["terminal"] is not None or row["cover"] is not None:
                row["invalid"] = True
            else:
                sat, total = int(covers.group(1)), int(covers.group(2))
                unreachable, undetermined, ok_detail = _parse_summary_details(
                    covers.group(3), total
                )
                if (
                    not ok_detail
                    or total == 0
                    or sat > total
                    or sat + unreachable + undetermined > total
                ):
                    row["invalid"] = True
                else:
                    row["cover"] = (sat, total, unreachable, undetermined)
                    row["cover_undetermined"] = undetermined
                    if sat != total:
                        row["empty"] = True
        elif summary := SUMMARY_RE.match(line):
            if row["terminal"] is not None or row["summary"] is not None:
                row["invalid"] = True
            else:
                failed_count, total = int(summary.group(1)), int(summary.group(2))
                unreachable, undetermined, ok_detail = _parse_summary_details(
                    summary.group(3), total
                )
                if (
                    not ok_detail
                    or failed_count + unreachable + undetermined > total
                ):
                    row["invalid"] = True
                else:
                    row["summary"] = (failed_count, total, unreachable, undetermined)
        elif stripped.startswith("**"):
            row["invalid"] = True
        elif line.startswith("CBMC timed out"):
            row["timeout"] = True
        elif line.startswith("Verification Time:"):
            time_match = TIME_RE.match(line)
            if not time_match or row["seconds"] is not None or row["terminal"] is None:
                row["invalid"] = True
            else:
                value = float(time_match.group(1))
                if not math.isfinite(value) or value < 0:
                    row["invalid"] = True
                else:
                    row["seconds"] = round(value, 1)
                    row["closed"] = True
        elif stripped and _is_infra_or_diagnostic_error(line):
            row["infra_failure"] = True
            row["infra_details"].append(stripped)

    verdicts = {}
    for name, row in results.items():
        verdict = "tool error"
        if not row["invalid"]:
            if row["timeout"]:
                verdict = "timed out"
            elif row["terminal"] is None:
                verdict = "no result"
            elif row["seconds"] is None or row["summary"] is None:
                verdict = "tool error"
            else:
                failed_count, total, unreachable, undetermined = row["summary"]
                raw_failed_lines = len(row["failed_checks"]) + row["infra_failed_checks"]
                if (
                    undetermined > 0
                    or row["cover_undetermined"] > 0
                    or row["infra_failure"]
                    or raw_failed_lines != failed_count
                ):
                    verdict = "tool error"
                elif row["terminal"] == "SUCCESSFUL":
                    if failed_count != 0 or row["failed_checks"]:
                        verdict = "tool error"
                    elif (
                        total == 0
                        or unreachable == total
                        or row["empty"]
                        or (name in cover_required and row["cover"] is None)
                    ):
                        verdict = "vacuous"
                    else:
                        verdict = "proven"
                elif row["terminal"] == "FAILED":
                    # A harness in cover_required ALWAYS requires a well-formed cover summary;
                    # allow_unsatisfied_cover relaxes only satisfaction (sat < total), never absence.
                    if name in cover_required and row["cover"] is None:
                        verdict = "vacuous"
                    elif (
                        name in cover_required
                        and row["empty"]
                        and name not in allow_unsatisfied_cover
                    ):
                        verdict = "vacuous"
                    elif failed_count > 0 and row["failed_checks"]:
                        verdict = "failed"
                    else:
                        verdict = "tool error"
        verdicts[name] = (verdict, row["seconds"])

    # Reconcile `Verification failed for - ...` and `Complete - ...` counts unconditionally
    # against parsed harness records (preserving individual verdicts like `proven` and `timed out`).
    raw_passed = {
        n for n, row in results.items()
        if row["terminal"] == "SUCCESSFUL" and not row["timeout"]
    }
    raw_failed = {
        n for n, row in results.items()
        if row["terminal"] == "FAILED" or row["timeout"]
    }
    if len(failed_for) != len(set(failed_for)):
        session_errors.append("duplicate Verification failed for entries")
    if complete is not None:
        if complete["total"] != len(results) or complete["passed"] != len(raw_passed):
            session_errors.append(
                f"session completion counts {complete} disagree with parsed harnesses "
                f"(parsed={len(results)}, raw_passed={len(raw_passed)}, raw_failed={len(raw_failed)})"
            )
        if set(failed_for) != raw_failed or len(failed_for) != complete["failed"]:
            session_errors.append(
                f"failed-harness summary {sorted(failed_for)} disagrees with "
                f"raw failed harnesses {sorted(raw_failed)} / complete.failed={complete['failed']}"
            )
    elif failed_for and set(failed_for) != raw_failed:
        session_errors.append(
            f"failed-harness summary {sorted(failed_for)} disagrees with raw failed harnesses {sorted(raw_failed)}"
        )

    harness_diagnostics = {
        name: list(row["infra_details"])
        for name, row in results.items()
        if row["infra_details"]
    }
    return verdicts, {
        "complete": complete,
        "failed_for": failed_for,
        "errors": session_errors,
        "harness_diagnostics": harness_diagnostics,
    }


def parse(output, cover_required=(), allow_unsatisfied_cover=()):
    """Block-level parser mapping each harness to (verdict, seconds); fails closed."""
    verdicts, session = parse_session(
        output,
        cover_required=cover_required,
        allow_unsatisfied_cover=allow_unsatisfied_cover,
    )
    if session["errors"]:
        return {name: ("tool error", secs) for name, (_, secs) in verdicts.items()}
    return verdicts


def filters(contract, names):
    """What to ask Kani for: a whole rule if all its cases are wanted.

    Kani then also runs a case that rules.json does not list, and `prove`
    reports it. A slow case would run too, so it must be a rule of its own.
    """
    wanted = []
    for module, group in contract["rules"].items():
        for rule, cases in group.items():
            full = harnesses({module: {rule: cases}})
            if len(full) > 1 and set(full) & set(contract["slow"]):
                raise RunnerError(f"{module}::{rule}: make the slow case a rule of its own")
            if set(full) <= set(names):
                wanted.append(f"{module}::{rule}" + ("::" if cases else ""))
            else:
                wanted += [name for name in full if name in names]
    return wanted


def _canonical_kernel_files():
    return {p.relative_to(KERNEL).as_posix(): p for p in KERNEL_SOURCES}


def validate_contract(contract, check_mutation_sources=True):
    """Validate contract schema, rules, slow list, cover rules, and mutations."""
    if not isinstance(contract, dict):
        raise ValueError("rules.json root must be a JSON object")
    for required_key, expected_type in (
        ("kani", str),
        ("rules", dict),
        ("slow", list),
        ("mutations", list),
    ):
        if required_key not in contract or not isinstance(contract[required_key], expected_type):
            raise ValueError(f"rules.json missing valid {required_key!r}")
    for module, group in contract["rules"].items():
        if not isinstance(module, str) or not isinstance(group, dict):
            raise ValueError(f"invalid rules module entry: {module!r}")
        for rule, cases in group.items():
            if not isinstance(rule, str) or not isinstance(cases, list) or not all(
                isinstance(c, str) and c for c in cases
            ):
                raise ValueError(f"invalid rule cases for {module}::{rule}")

    all_names = harnesses(contract["rules"])
    if len(all_names) != len(set(all_names)):
        raise ValueError("rules.json contains duplicate harness declarations")
    declared = set(all_names)
    unknown_slow = set(contract["slow"]) - declared
    if unknown_slow:
        raise ValueError(f"rules.json lists unknown slow cases: {sorted(unknown_slow)}")
    cover_required_harnesses(contract)

    seen_bugs = set()
    kernel_files = _canonical_kernel_files()
    for index, bug in enumerate(contract["mutations"]):
        if not isinstance(bug, dict):
            raise ValueError(f"mutation {index} must be an object")
        for field in ("bug", "file", "from", "to", "caught_by"):
            value = bug.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"mutation {index} missing non-empty {field!r}")
        if "allow_unsatisfied_cover" in bug and not isinstance(
            bug["allow_unsatisfied_cover"], bool
        ):
            raise ValueError(
                f"mutation {bug['bug']!r} allow_unsatisfied_cover must be a boolean"
            )
        if bug["bug"] in seen_bugs:
            raise ValueError(f"duplicate mutation description: {bug['bug']!r}")
        seen_bugs.add(bug["bug"])
        if bug["caught_by"] not in declared:
            raise ValueError(
                f"mutation {bug['bug']!r} targets undeclared harness {bug['caught_by']!r}"
            )
        if bug["from"] == bug["to"]:
            raise ValueError(f"mutation {bug['bug']!r} has identical from/to strings")
        normalized_file = bug["file"].replace("\\", "/").removeprefix("kernel/")
        if normalized_file not in kernel_files:
            raise ValueError(
                f"mutation {bug['bug']!r} targets unknown production source {bug['file']!r}"
            )
        if check_mutation_sources:
            source_text = kernel_files[normalized_file].read_text().replace("\r\n", "\n")
            occurrences = source_text.count(bug["from"])
            if occurrences != 1:
                raise ValueError(
                    f"mutation {bug['bug']!r} matches {occurrences} times in {normalized_file}"
                )


def _subprocess_env(extra_env=None):
    """Build deterministic subprocess environment shared across version, lockfile, and kani calls."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KANI_MUTATION_")}
    # Always enforce the stable toolchain and disable Cargo ANSI colors so an
    # inherited nightly/color environment cannot alter Kani or metadata behavior.
    env["RUSTUP_TOOLCHAIN"] = "stable"
    env["CARGO_TERM_COLOR"] = "never"
    env.update(extra_env or {})
    return env


def _kill_process_group(proc):
    """Terminate proc and all descendants in its process group (POSIX) or proc itself."""
    if os.name == "posix" and hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                proc.kill()
            except OSError:
                pass
        else:
            return
    try:
        proc.kill()
    except OSError:
        pass


def _wait_process_group_gone(pgid, timeout_seconds=0.5):
    """Wait briefly for kernel SIGKILL teardown of any process still in pgid (signal 0 only)."""
    if os.name != "posix" or not hasattr(os, "killpg"):
        return
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.01)


def _cleanup_process_group(proc, pgid):
    """Force-terminate proc's process group, close pipes, reap proc, and wait for group teardown."""
    _kill_process_group(proc)
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass
    _wait_process_group_gone(pgid)


def _raise_pending_cancel():
    """Raise the deferred cancellation exception if a cancellation signal was recorded."""
    signum = _CANCEL_SIGNAL
    if signum is None:
        return
    if hasattr(signal, "SIGINT") and signum == int(signal.SIGINT):
        raise KeyboardInterrupt(f"interrupted by signal {signum}")
    raise RunnerInterruptedError(signum)


@contextmanager
def _defer_cancellation(*, raise_on_exit=True):
    """Defer main-thread signal exceptions across atomic spawn/register, cleanup, or report publication."""
    global _DEFER_DEPTH
    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        _DEFER_DEPTH += 1
    try:
        yield
    finally:
        if is_main:
            _DEFER_DEPTH -= 1
            if raise_on_exit and _DEFER_DEPTH == 0 and _CANCEL_SIGNAL is not None:
                _raise_pending_cancel()


def _terminate_active_subprocesses(signum=None):
    """Kill every tracked subprocess group and wait for kernel teardown (deferring nested interrupts)."""
    global _CANCEL_SIGNAL
    if _CANCEL_SIGNAL is None:
        _CANCEL_SIGNAL = signum if signum is not None else int(getattr(signal, "SIGTERM", 15))
    caller_tid = threading.get_ident()
    with _defer_cancellation(raise_on_exit=False):
        with _ACTIVE_PROCS_LOCK:
            entries = list(_ACTIVE_PROCS.items())
        for proc, _owner_tid in entries:
            _kill_process_group(proc)
        for proc, owner_tid in entries:
            if owner_tid == caller_tid:
                _cleanup_process_group(proc, proc.pid)
                with _ACTIVE_PROCS_LOCK:
                    _ACTIVE_PROCS.pop(proc, None)
            else:
                _wait_process_group_gone(proc.pid)


@contextmanager
def _install_signal_handlers():
    """Install lock-free SIGTERM/SIGINT handlers on the main thread for clean process-group cancellation."""
    global _CANCEL_SIGNAL, _SIGNAL_HANDLERS_DEPTH
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_sigterm(signum, _frame):
        global _CANCEL_SIGNAL
        if _CANCEL_SIGNAL is None:
            _CANCEL_SIGNAL = signum
        if _DEFER_DEPTH > 0:
            return
        raise RunnerInterruptedError(signum)

    def _on_sigint(signum, _frame):
        global _CANCEL_SIGNAL
        if _CANCEL_SIGNAL is None:
            _CANCEL_SIGNAL = signum
        if _DEFER_DEPTH > 0:
            return
        raise KeyboardInterrupt(f"interrupted by signal {signum}")

    prev_term = None
    prev_int = None
    has_sigterm = hasattr(signal, "SIGTERM")
    has_sigint = hasattr(signal, "SIGINT")
    try:
        if has_sigterm:
            prev_term = signal.signal(signal.SIGTERM, _on_sigterm)
        if has_sigint:
            prev_int = signal.signal(signal.SIGINT, _on_sigint)
    except ValueError:
        yield
        return
    _SIGNAL_HANDLERS_DEPTH += 1
    try:
        yield
    finally:
        _SIGNAL_HANDLERS_DEPTH -= 1
        if has_sigterm and prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)
        if has_sigint and prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)
        if _SIGNAL_HANDLERS_DEPTH == 0:
            _CANCEL_SIGNAL = None


def _run_command_with_process_group(command, *, cwd, env, timeout, merge_stderr=False):
    """Run command in its own POSIX process group so timeouts/cancellation terminate all descendants."""
    if _CANCEL_SIGNAL is not None:
        if threading.current_thread() is threading.main_thread():
            _raise_pending_cancel()
        raise RunnerError("subprocess cancelled before start")
    proc = None
    pgid = None
    registered = False
    completed = False
    try:
        with _defer_cancellation(raise_on_exit=False):
            proc = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
                start_new_session=(os.name == "posix"),
            )
            pgid = proc.pid
            with _ACTIVE_PROCS_LOCK:
                if _CANCEL_SIGNAL is not None:
                    _cleanup_process_group(proc, pgid)
                    completed = True
                    if threading.current_thread() is threading.main_thread():
                        _raise_pending_cancel()
                    raise RunnerError("subprocess cancelled during start")
                _ACTIVE_PROCS[proc] = threading.get_ident()
                registered = True
        if _CANCEL_SIGNAL is not None:
            if threading.current_thread() is threading.main_thread():
                _raise_pending_cancel()
            raise RunnerError("subprocess cancelled after start")
        stdout, stderr = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            with _defer_cancellation(raise_on_exit=False):
                _kill_process_group(proc)
                _wait_process_group_gone(pgid)
        completed = True
    except subprocess.TimeoutExpired as exc:
        with _defer_cancellation(raise_on_exit=False):
            _kill_process_group(proc)
            try:
                stdout, stderr = proc.communicate(timeout=_PROCESS_GROUP_DRAIN_GRACE_SECONDS)
            except subprocess.TimeoutExpired as drain_exc:
                stdout = drain_exc.stdout if drain_exc.stdout is not None else exc.stdout
                stderr = drain_exc.stderr if drain_exc.stderr is not None else exc.stderr
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            _wait_process_group_gone(pgid)
            completed = True
        if _CANCEL_SIGNAL is not None and threading.current_thread() is threading.main_thread():
            _raise_pending_cancel()
        raise subprocess.TimeoutExpired(
            command,
            timeout,
            output=_decode_subprocess_output(stdout),
            stderr=None if merge_stderr else _decode_subprocess_output(stderr),
        ) from exc
    except BaseException as exc:
        if proc is not None and not completed:
            with _defer_cancellation(raise_on_exit=False):
                _cleanup_process_group(proc, pgid)
                completed = True
        if (
            not isinstance(exc, (RunnerInterruptedError, KeyboardInterrupt))
            and threading.current_thread() is threading.main_thread()
            and _CANCEL_SIGNAL is not None
        ):
            _raise_pending_cancel()
        raise
    finally:
        if proc is not None and not completed:
            with _defer_cancellation(raise_on_exit=False):
                _cleanup_process_group(proc, pgid)
                completed = True
        if registered and proc is not None and completed:
            with _ACTIVE_PROCS_LOCK:
                _ACTIVE_PROCS.pop(proc, None)
    return subprocess.CompletedProcess(
        command,
        proc.returncode,
        _decode_subprocess_output(stdout),
        None if merge_stderr else _decode_subprocess_output(stderr),
    )


def check_cargo_lock(cwd=None):
    """Verify full Cargo.lock dependency resolution without passing unsupported flags to cargo kani."""
    env = _subprocess_env()
    try:
        proc = _run_command_with_process_group(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd=HERE if cwd is None else cwd,
            env=env,
            timeout=SUBPROCESS_PROBE_TIMEOUT_SECONDS,
            merge_stderr=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(
            f"cargo metadata --locked timed out after {SUBPROCESS_PROBE_TIMEOUT_SECONDS}s"
        ) from exc
    if proc.returncode != 0:
        raise RunnerError(
            f"cargo metadata --locked failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[-500:]}"
        )


def _decode_subprocess_output(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _subprocess_timeout_seconds(args, harness_count=1, *, parallel=True):
    explicit = getattr(args, "subprocess_timeout", None)
    if explicit is not None:
        return int(explicit)
    count = max(1, int(harness_count))
    jobs = max(1, int(getattr(args, "jobs", 1))) if parallel else 1
    batches = math.ceil(count / jobs)
    return DEFAULT_SUBPROCESS_OVERHEAD_SECONDS + batches * int(args.timeout)


def _with_subprocess_timeout(args, harness_count, *, parallel=True):
    if getattr(args, "subprocess_timeout", None) is not None:
        return args
    derived = argparse.Namespace(**vars(args))
    derived.subprocess_timeout = _subprocess_timeout_seconds(
        args, harness_count, parallel=parallel
    )
    return derived


def kani(wanted, args, target, extra_env=None, exact=False):
    env = _subprocess_env(extra_env)
    subprocess_timeout = _subprocess_timeout_seconds(
        args, len(wanted), parallel=not extra_env
    )
    # Kani 0.68.0 does not accept `--locked`; lockfile consistency is checked
    # separately via `cargo metadata --locked` and pre/post Cargo.lock hashing.
    command = [
        "cargo", "kani", "--target-dir", str(target),
        "-Z", "unstable-options", "--harness-timeout", f"{args.timeout}s",
        "--output-format", "terse",
    ]
    if args.solver:
        command += ["--solver", args.solver]
    if extra_env or exact:
        command += ["--exact"]
    if not extra_env:
        command += ["-j", str(args.jobs)]
    for name in wanted:
        command += ["--harness", path_of(name)]
    # Follow constants through heap objects of up to this many bytes. With the
    # default of 64, a table loses its known shape and proofs explode in size.
    command += ["--cbmc-args", "--max-field-sensitivity-array-size", "1024"]
    try:
        done = _run_command_with_process_group(
            command,
            cwd=HERE,
            env=env,
            timeout=subprocess_timeout,
            merge_stderr=True,
        )
    except subprocess.TimeoutExpired as exc:
        partial = _decode_subprocess_output(
            exc.output if exc.output is not None else exc.stdout
        )
        log_error = None
        try:
            _write_output_log(target, partial)
        except OSError as err:
            log_error = (
                f"failed to write output log {target / OUTPUT_LOG_FILENAME}: "
                f"{type(err).__name__}: {err}"
            )
        msg = f"cargo kani subprocess timed out after {subprocess_timeout}s"
        if log_error:
            msg = f"{msg}; {log_error}"
        raise KaniSubprocessTimeoutError(
            msg, timeout=subprocess_timeout, output=partial, log_error=log_error
        ) from exc
    output = _decode_subprocess_output(done.stdout)
    try:
        _write_output_log(target, output)
    except OSError as err:
        raise KaniLogWriteError(
            f"failed to write output log {target / OUTPUT_LOG_FILENAME}: {type(err).__name__}: {err}",
            returncode=done.returncode,
            output=output,
            cause=err,
        ) from err
    return done.returncode, output


def prove(contract, args, exact_names=None, target_dir=None, meta_out=None):
    all_names = harnesses(contract["rules"])
    declared = set(all_names)
    unknown = set(contract.get("slow", ())) - declared
    if unknown:
        raise RunnerError(f"rules.json lists unknown slow cases: {sorted(unknown)}")
    cover_required = cover_required_harnesses(contract)
    skipped_slow = []

    if exact_names is not None:
        names = list(dict.fromkeys(exact_names))
        missing_decl = [n for n in names if n not in declared]
        if missing_decl:
            raise RunnerError(f"unknown exact harness targets: {missing_decl}")
        wanted = names
        use_exact = True
    else:
        rule_filters = list(getattr(args, "rule", ()))
        slow_set = set(contract.get("slow", ()))
        for text in rule_filters:
            matched = harnesses(contract["rules"], [text])
            if not matched:
                raise RunnerError(f"no rule matches {text!r}")
            if not getattr(args, "slow", False) and all(m in slow_set for m in matched):
                raise RunnerError(
                    f"rule filter {text!r} matches only slow case(s) {matched}; pass --slow"
                )
        names = harnesses(contract["rules"], rule_filters)
        if not getattr(args, "slow", False):
            skipped_slow = [name for name in names if name in slow_set]
            names = [name for name in names if name not in skipped_slow]
            for name in skipped_slow:
                print(f"{'skipped':>10}       -  {name} (slow; use --slow)")
        if not names:
            raise RunnerError(f"no rule matches {rule_filters!r}")
        wanted = filters(contract, names)
        use_exact = False

    run_target = target_dir or args.target_dir
    run_args = _with_subprocess_timeout(args, len(names), parallel=True)
    code = None
    extra_errors = []
    try:
        code, output = kani(wanted, run_args, run_target, exact=use_exact)
    except KaniLogWriteError as err:
        code, output = err.returncode, err.output
        extra_errors.append(str(err))
    except KaniSubprocessTimeoutError as err:
        output = err.output
        extra_errors.append(str(err))
    results, session = parse_session(output, cover_required=cover_required)
    unexpected = sorted(set(results) - set(names))
    for name in names:
        verdict, seconds = results.get(name, ("missing", None))
        print(f"{verdict:>10}  {seconds if seconds is not None else '-':>6}  {name}")
    for name in unexpected:
        label = "unlisted" if name not in declared else "unexpected"
        print(f"{label:>10}       -  {name}")

    expected_complete = {"passed": len(names), "failed": 0, "total": len(names)}
    complete = session["complete"]
    complete_ok = complete == expected_complete
    errors = [*extra_errors, *session["errors"]]
    if code is not None and code != 0:
        errors.append(f"cargo kani exited with code {code}")
    if not complete_ok:
        errors.append(
            f"session completion mismatch: expected {expected_complete}, got {complete}"
        )
    if unexpected:
        errors.append(f"unexpected harness records: {unexpected}")
    harness_diags = session.get("harness_diagnostics", {})
    for name in names:
        verdict = results.get(name, ("missing",))[0]
        if verdict != "proven":
            diag = harness_diags.get(name, ())
            if diag:
                errors.append(f"harness {name} rejected ({verdict}): {'; '.join(diag)}")
            else:
                errors.append(f"harness {name} did not prove (verdict={verdict!r})")

    bad = [n for n in names if results.get(n, ("missing",))[0] != "proven"] + unexpected
    ok = not bad and not errors
    if not ok:
        print(output[-6000:], file=sys.stderr)
    report_results = {n: results.get(n, ("missing", None)) for n in names}
    for name in unexpected:
        report_results[name] = ("unexpected", results[name][1])
    if meta_out is not None:
        meta_out.update(
            selected_count=len(names),
            executed_count=sum(1 for n in names if n in results),
            exit_code=code,
            expected_complete=expected_complete,
            actual_complete=complete,
            skipped_slow=skipped_slow,
            errors=errors,
        )
    return ok, report_results


def _consume_char_literal(source, start):
    """If source[start:] starts with a Rust char/byte-char literal (not a lifetime), return end index."""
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


def _strip_rust_comments_and_strings(source):
    """Strip Rust comments, string/raw-string literals, and char literals while preserving newlines."""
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
        # Char / byte-char literals (e.g. '"', b'"', '\'') without touching lifetimes ('a).
        if ch == "'" or (ch == "b" and nxt == "'"):
            end = _consume_char_literal(source, i)
            if end is not None:
                out.append("''")
                i = end
                continue
        # Raw strings r"...", r#"..."#, br#"..."#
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
                out.append('""' + "\n" * source[i:end_pos + len(end_seq)].count("\n"))
                i = end_pos + len(end_seq)
                continue
        if ch == '"' or (ch == "b" and nxt == '"'):
            i += 2 if ch == "b" else 1
            newlines = 0
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        newlines += 1
                    i += 2
                elif source[i] == '"':
                    i += 1
                    break
                else:
                    if source[i] == "\n":
                        newlines += 1
                    i += 1
            out.append('""' + "\n" * newlines)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _scan_delimited(source, open_pos):
    """Scan balanced (), {}, or [] starting at open_pos; return (inner_text, end_pos_exclusive)."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    open_ch = source[open_pos]
    close_ch = pairs[open_ch]
    depth = 1
    pos = open_pos + 1
    while pos < len(source) and depth > 0:
        ch = source[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        pos += 1
    if depth != 0:
        return None, pos
    return source[open_pos + 1:pos - 1], pos


def _scan_braced_body(source, open_brace_end):
    inner, end_pos = _scan_delimited(source, open_brace_end - 1)
    if inner is None:
        return source[open_brace_end:end_pos]
    return source[open_brace_end:end_pos]


KANI_PROOF_ATTR_RE = r"#\s*\[\s*kani\s*::\s*proof\s*\]"
ANY_KANI_PROOF_TOKEN_RE = r"\bkani\s*::\s*proof\b"


def _split_top_level_commas(text):
    """Split comma-separated macro arguments at balanced delimiter depth 0."""
    parts = []
    buf = []
    p_depth = b_depth = k_depth = 0
    for ch in text:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "[":
            k_depth += 1
        elif ch == "]":
            k_depth = max(0, k_depth - 1)
        if ch == "," and p_depth == 0 and b_depth == 0 and k_depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _has_top_level_angle_brackets(text):
    """Return True if text contains `<` or `>` at balanced (), {}, [] depth 0."""
    p_depth = b_depth = k_depth = 0
    for ch in text:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "[":
            k_depth += 1
        elif ch == "]":
            k_depth = max(0, k_depth - 1)
        elif ch in "<>" and p_depth == 0 and b_depth == 0 and k_depth == 0:
            return True
    return False


def _split_macro_args_strict(text):
    """Split comma-separated macro arguments strictly, allowing at most one trailing comma.

    Returns None when arguments contain ambiguous top-level angle brackets (e.g. generics
    with internal commas) or empty internal argument slots.
    """
    if _has_top_level_angle_brackets(text):
        return None
    parts = _split_top_level_commas(text)
    if parts and parts[-1] == "":
        parts = parts[:-1]
    if any(not p for p in parts):
        return None
    return parts


def _parse_macro_arms(body):
    """Extract top-level `(matcher) => {transcriber}` arms from a macro_rules! body."""
    arms = []
    pos = 0
    n = len(body)
    while pos < n:
        while pos < n and body[pos] in " \t\r\n;":
            pos += 1
        if pos >= n:
            break
        if body[pos] not in "([{":
            return None
        matcher, next_pos = _scan_delimited(body, pos)
        if matcher is None:
            return None
        pos = next_pos
        while pos < n and body[pos].isspace():
            pos += 1
        if body[pos:pos + 2] != "=>":
            return None
        pos += 2
        while pos < n and body[pos].isspace():
            pos += 1
        if pos >= n or body[pos] not in "([{":
            return None
        transcriber, next_pos = _scan_delimited(body, pos)
        if transcriber is None:
            return None
        arms.append((matcher, transcriber))
        pos = next_pos
    return arms


SAFE_EXPR_MACROS = frozenset({
    "assert",
    "assert_eq",
    "assert_ne",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
    "matches",
    "unreachable",
    "unimplemented",
    "todo",
    "panic",
    "vec",
    "format",
    "cfg",
    "stringify",
    "concat",
})

ALLOWED_SIMPLE_FRAGMENTS = frozenset({"ident", "expr", "ty", "literal", "path", "pat"})


RUST_USE_KEYWORDS = frozenset({"crate", "self", "super", "as", "pub", "use"})


def _is_qualified_macro_call(text, pos):
    """Return True if the macro identifier at `pos` is preceded by `::`."""
    return text[:pos].rstrip().endswith("::")


def _is_kani_cover_call(text, pos, callee, macro_bound=(), mod_bound=()):
    """Return True only for exact `kani::cover!` / `::kani::cover!` when `kani` is unbound."""
    if callee != "cover" or "kani" in macro_bound or "kani" in mod_bound:
        return False
    # Walk backwards over path segments (`::` + identifier) to extract the complete path.
    cursor = pos
    segments = [callee]
    leading_sep = False
    while True:
        before = text[:cursor].rstrip()
        if not before.endswith("::"):
            break
        before_sep = before[:-2].rstrip()
        seg_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", before_sep)
        if not seg_m:
            leading_sep = True
            break
        # Reject metavariable-qualified path segments like `$kani::cover!`.
        if before_sep[:seg_m.start()].rstrip().endswith("$"):
            return False
        segments.append(seg_m.group(1))
        cursor = seg_m.start()
    segments.reverse()
    return segments == ["kani", "cover"] and (not leading_sep or len(segments) == 2)


def _find_candidate_stringify_spans(text, excluded_spans=()):
    """Return balanced `(start, end)` spans for unqualified `stringify!(...)` outside `excluded_spans`."""
    spans = []
    for m in re.finditer(r"\bstringify\s*!\s*([(\[{])", text):
        if any(s <= m.start() < e for s, e in excluded_spans):
            continue
        if _is_qualified_macro_call(text, m.start()) or text[:m.start()].rstrip().endswith("$"):
            continue
        inner, end_pos = _scan_delimited(text, m.end() - 1)
        if inner is not None:
            spans.append((m.start(), end_pos))
    return spans


def _mask_spans(text, spans):
    """Replace `spans` with spaces so inert token trees never create synthetic bindings."""
    if not spans:
        return text
    out = []
    cursor = 0
    for s, e in sorted(spans):
        if s < cursor:
            continue
        out.append(text[cursor:s])
        out.append(" " * (e - s))
        cursor = e
    out.append(text[cursor:])
    return "".join(out)


def _has_macro_use_attr(text):
    """Return True if any `#![...]` or `#[...]` attribute mentions `macro_use` (including inside `cfg_attr`)."""
    for m in re.finditer(r"#\s*!?\s*\[", text):
        inner, _ = _scan_delimited(text, m.end() - 1)
        if inner is None or re.search(r"\bmacro_use\b", inner):
            return True
    return False


def _collect_bound_names(text, excluded_spans=()):
    """Collect macro/import names (`macro_rules!`, `use`, `extern crate`) separately from `mod` names."""
    scan_text = _mask_spans(text, excluded_spans)
    macro_bound = set()
    mod_bound = set()
    for m in re.finditer(r"\bmacro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)\s*[(\[{]", scan_text):
        macro_bound.add(m.group(1))
    for m in re.finditer(r"\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\b", scan_text):
        mod_bound.add(m.group(1))
    for m in re.finditer(
        r"\bextern\s+crate\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?\s*;",
        scan_text,
    ):
        bound = m.group(2) or m.group(1)
        macro_bound.add(bound)
        mod_bound.add(bound)
    for m in re.finditer(r"\buse\b([^;]+);", scan_text):
        for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m.group(1)):
            if ident not in RUST_USE_KEYWORDS:
                macro_bound.add(ident)
    return macro_bound, mod_bound


def _resolve_inert_stringify_and_bindings(
    text, excluded_spans=(), inherited_macro_bound=(), inherited_mod_bound=()
):
    """Determine genuinely inert `stringify!` spans and active (macro, mod) bindings."""
    candidates = _find_candidate_stringify_spans(text, excluded_spans)
    out_macro, out_mod = _collect_bound_names(text, list(excluded_spans) + candidates)
    macro_bound = set(inherited_macro_bound) | out_macro
    mod_bound = set(inherited_mod_bound) | out_mod
    if "stringify" in macro_bound:
        # `stringify` is shadowed/imported as a macro outside inert calls: do NOT treat `stringify!` as inert.
        full_macro, full_mod = _collect_bound_names(text, excluded_spans)
        return [], set(inherited_macro_bound) | full_macro, set(inherited_mod_bound) | full_mod
    return candidates, macro_bound, mod_bound


def _macro_invocations_in_transcriber(transcriber, macro_bound=(), mod_bound=()):
    """Return list of (callee, arg_text, is_qualified) for non-builtin macro invocations."""
    defined = set(macro_bound)
    mods = set(mod_bound)
    calls = []
    for inv in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*!\s*([(\[{])", transcriber):
        callee = inv.group(1)
        is_qual = _is_qualified_macro_call(transcriber, inv.start())
        is_metavar = transcriber[:inv.start()].rstrip().endswith("$")
        if not is_metavar and _is_kani_cover_call(transcriber, inv.start(), callee, defined, mods):
            continue
        if not is_qual and not is_metavar and callee in SAFE_EXPR_MACROS and callee not in defined:
            continue
        arg_text, _ = _scan_delimited(transcriber, inv.end() - 1)
        calls.append((callee, arg_text if arg_text is not None else "", is_qual or is_metavar))
    return calls


def _has_keyword_metavar(transcriber):
    """Reject metavariables in item/statement-keyword positions without flagging `for $i in ...` or `$m::call()`."""
    seg = r"(?:(?:r#)?[A-Za-z_][A-Za-z0-9_]*|\$\s*[A-Za-z_][A-Za-z0-9_]*)"
    rep_end = r"\)\s*(?:[^\s()A-Za-z0-9_$]{1,3}\s*)?[*+?]"
    return bool(
        re.search(
            rf"(?:\A|[;{{}}\]]|\$\s*\(|{rep_end}|\bpub\s*\([^)]*\)\s*|\b(?:pub|unsafe|async|extern|const)\b\s*)"
            r"\s*\$\s*[A-Za-z_][A-Za-z0-9_]*"
            r"(?:"
            r"\s+(?!(?:as|in|where|match|if|else|return|break|continue)\b)(?:r#)?[A-Za-z_][A-Za-z0-9_]*"
            r"|\s*(?:\$|\{)"
            rf"|\s*::(?:\s*\{{|\s*{seg}(?:\s*::\s*{seg})*\s*(?:;|::\s*\{{)|[^;()]*?(?:\bas\b|\*))"
            r")",
            transcriber,
        )
    )


def _classify_proof_macro(macro_name, body, macro_bound=(), mod_bound=()):
    """Classify a supported proof-generating macro_rules! body; fail closed on all others."""
    arms = _parse_macro_arms(body)
    if not arms:
        return {
            "literal": [],
            "generates_mod": False,
            "param_indices": [],
            "arity": None,
            "ambiguous": True,
        }

    proof_mod_vars = []
    top_literal_fns = []
    top_param_vars = []
    has_other_mod_proof = False
    has_unclassified_proof = False
    other_macro_calls = []
    self_macro_calls = []
    for matcher, raw_transcriber in arms:
        # Reject fragment specifiers capable of injecting arbitrary items or tokens
        # (including spaced forms like `$ i:item` or raw identifiers like `$r#i:item`).
        if re.search(
            r"\$\s*(?:r#)?[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?:item|tt|block|stmt|meta|vis)\b",
            matcher,
        ):
            return {
                "literal": [],
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }
        # Reject metavariable-driven `use`/`extern crate` imports outside candidate `stringify!`,
        # then resolve transcriber-local bindings and mask genuinely inert `stringify!(...)` spans.
        cand_stringify = _find_candidate_stringify_spans(raw_transcriber)
        pre_mask_transcriber = _mask_spans(raw_transcriber, cand_stringify)
        if re.search(r"\buse\b[^;]*\$", pre_mask_transcriber) or re.search(
            r"\bextern\s+crate\b[^;]*\$", pre_mask_transcriber
        ):
            return {
                "literal": [],
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }
        t_stringify_spans, t_macro_bound, t_mod_bound = _resolve_inert_stringify_and_bindings(
            raw_transcriber,
            inherited_macro_bound=macro_bound,
            inherited_mod_bound=mod_bound,
        )
        transcriber = _mask_spans(raw_transcriber, t_stringify_spans)

        # Reject any active `kani` import/alias, external `mod name;` (literal or metavariable),
        # `macro_use` attributes, or metavariables in keyword/item-introducing positions
        # (e.g. `$kw $n;`, `$kw$n;`, `$kw ::kani as k;`, `$kw {kani as k};`) after masking inert `stringify!`.
        if (
            re.search(r"\buse\b[^;]*\bkani\b", transcriber)
            or re.search(r"\bextern\s+crate\b[^;]*\bkani\b", transcriber)
            or re.search(
                r"\bmod(?:\s+[A-Za-z_][A-Za-z0-9_]*|\s*\$\s*[A-Za-z_][A-Za-z0-9_]*)\s*;",
                transcriber,
            )
            or _has_keyword_metavar(transcriber)
            or _has_macro_use_attr(transcriber)
        ):
            return {
                "literal": [],
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }

        # Reject any `#` that is not a direct `#[...]` attribute (e.g. `# $([kani::$attr])?`)
        # and any `$` inside `#[...]` attributes except literal `#[kani::unwind($var)]`
        # (blocks `#[kani::$attr]`, `#[$tool::proof]`, `#[cfg_attr(kani, kani::$attr)]`, etc.).
        for hash_m in re.finditer(r"#", transcriber):
            if not re.match(r"#\s*\[", transcriber[hash_m.start():]):
                return {
                    "literal": [],
                    "generates_mod": False,
                    "param_indices": [],
                    "arity": None,
                    "ambiguous": True,
                }
        for attr_m in re.finditer(r"#\s*\[", transcriber):
            attr_inner, _ = _scan_delimited(transcriber, attr_m.end() - 1)
            if attr_inner is None:
                return {
                    "literal": [],
                    "generates_mod": False,
                    "param_indices": [],
                    "arity": None,
                    "ambiguous": True,
                }
            if "$" in attr_inner and not re.fullmatch(
                r"\s*kani\s*::\s*unwind\s*\(\s*\$\w+\s*\)\s*", attr_inner
            ):
                return {
                    "literal": [],
                    "generates_mod": False,
                    "param_indices": [],
                    "arity": None,
                    "ambiguous": True,
                }
        mod_spans = []
        for mod_m in re.finditer(
            r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+(\$?[A-Za-z_][A-Za-z0-9_]*)\s*\{",
            transcriber,
        ):
            mod_body, end_pos = _scan_delimited(transcriber, mod_m.end() - 1)
            if mod_body is None:
                continue
            mod_spans.append((mod_m.start(), end_pos))
            if re.search(ANY_KANI_PROOF_TOKEN_RE, mod_body):
                mod_name = mod_m.group(1)
                if mod_name.startswith("$") and re.fullmatch(r"\$[A-Za-z_]\w*", mod_name):
                    proof_mod_vars.append(mod_name[1:])
                else:
                    has_other_mod_proof = True

        for callee, arg_text, is_qual in _macro_invocations_in_transcriber(
            transcriber, t_macro_bound, t_mod_bound
        ):
            if callee == macro_name and not is_qual:
                self_macro_calls.append((matcher, arg_text))
            else:
                other_macro_calls.append((callee, arg_text))

        def _in_mod(pos):
            return any(s <= pos < e for s, e in mod_spans)

        matched_attr_spans = []
        for fn_m in re.finditer(
            rf"({KANI_PROOF_ATTR_RE})(?:\s|#\s*\[[^\]]*\])*(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_]\w*)\s*\(",
            transcriber,
        ):
            if not _in_mod(fn_m.start()):
                top_literal_fns.append(fn_m.group(2))
                matched_attr_spans.append(fn_m.span(1))
        for fn_m in re.finditer(
            rf"({KANI_PROOF_ATTR_RE})(?:\s|#\s*\[[^\]]*\])*(?:pub(?:\([^)]*\))?\s+)?fn\s+\$([A-Za-z_]\w*)\s*\(",
            transcriber,
        ):
            if not _in_mod(fn_m.start()):
                top_param_vars.append(fn_m.group(2))
                matched_attr_spans.append(fn_m.span(1))

        # Every `kani::proof` token outside recognized proof modules must be accounted for 1-to-1.
        for tok in re.finditer(ANY_KANI_PROOF_TOKEN_RE, transcriber):
            if _in_mod(tok.start()):
                continue
            if not any(s <= tok.start() < e for s, e in matched_attr_spans):
                has_unclassified_proof = True

    # Reject mixed module-proof + top-level-proof, literal-named proof modules,
    # unclassified proof attributes (e.g. `fn $ b()`, `fn r#extra()`, `cfg_attr`),
    # or any transcriber calling another non-builtin macro fail-closed.
    if (
        has_other_mod_proof
        or has_unclassified_proof
        or other_macro_calls
        or (proof_mod_vars and (top_literal_fns or top_param_vars))
    ):
        return {
            "literal": [],
            "generates_mod": False,
            "param_indices": [],
            "arity": None,
            "ambiguous": True,
        }

    if proof_mod_vars:
        # Proof-bearing module-generating macros (e.g. prove_for_free_slots!($rule:ident: ...)):
        # verify the module metavariable is the leading matcher ident in every arm,
        # and any self-recursive arm forwards that same leading ident directly.
        mod_ok = len(set(proof_mod_vars)) == 1
        if mod_ok:
            target_var = proof_mod_vars[0]
            for matcher, _ in arms:
                first_bind = re.match(r"\s*\$(\w+)\s*:\s*ident\b", matcher)
                if not first_bind or first_bind.group(1) != target_var:
                    mod_ok = False
                    break
            if mod_ok:
                for _, arg_text in self_macro_calls:
                    forwarded = re.match(r"\s*\$(\w+)\b", arg_text)
                    if not forwarded or forwarded.group(1) != target_var:
                        mod_ok = False
                        break
        return {
            "literal": [],
            "generates_mod": mod_ok,
            "param_indices": [],
            "arity": None,
            "ambiguous": not mod_ok,
        }

    if self_macro_calls:
        return {
            "literal": [],
            "generates_mod": False,
            "param_indices": [],
            "arity": None,
            "ambiguous": True,
        }

    if not proof_mod_vars and any(
        re.search(r"\$\s*\(", m) or re.search(r"\$\s*\(", t) for m, t in arms
    ):
        return {
            "literal": [],
            "generates_mod": False,
            "param_indices": [],
            "arity": None,
            "ambiguous": True,
        }

    if top_param_vars:
        # Parameterized top-level fn-generating proof macro: resolve exact positional index of each $var.
        if len(arms) != 1:
            return {
                "literal": top_literal_fns,
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }
        matcher, _ = arms[0]
        if "$(" in matcher:
            return {
                "literal": top_literal_fns,
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }
        raw_params = _split_macro_args_strict(matcher)
        param_map = {}
        simple = bool(raw_params)
        for idx, token in enumerate(raw_params or ()):
            bind = re.fullmatch(r"\$(\w+)\s*:\s*([A-Za-z_]\w*)", token)
            if not bind or bind.group(2) not in ALLOWED_SIMPLE_FRAGMENTS:
                simple = False
                break
            param_map[bind.group(1)] = (idx, bind.group(2))
        indices = []
        if simple:
            for var in top_param_vars:
                if var not in param_map or param_map[var][1] != "ident":
                    simple = False
                    break
                indices.append(param_map[var][0])
        return {
            "literal": top_literal_fns,
            "generates_mod": False,
            "param_indices": indices if simple else [],
            "arity": len(raw_params) if simple else None,
            "ambiguous": not simple,
        }

    return {
        "literal": top_literal_fns,
        "generates_mod": False,
        "param_indices": [],
        "arity": None,
        "ambiguous": not top_literal_fns or len(arms) != 1,
    }


def _delimiter_depths(text):
    """Return a list mapping each character index to its combined (), {}, [] nesting depth."""
    depths = [0] * len(text)
    depth = 0
    for idx, ch in enumerate(text):
        depths[idx] = depth
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
    return depths


def _has_preceding_cfg_attr(cleaned, pos):
    """Check whether immediately preceding attributes on an item include #[cfg...] / #[cfg_attr...]."""
    prefix = cleaned[:pos].rstrip()
    while prefix.endswith("]"):
        depth = 0
        start = len(prefix) - 1
        while start >= 0:
            if prefix[start] == "]":
                depth += 1
            elif prefix[start] == "[":
                depth -= 1
                if depth == 0:
                    break
            start -= 1
        if depth != 0:
            break
        before = prefix[:start].rstrip()
        if not before.endswith("#"):
            break
        attr_body = prefix[start + 1:-1].lstrip()
        if re.match(r"^(?:cfg|cfg_attr)\b", attr_body):
            return True
        prefix = before[:-1].rstrip()
    return False


def _module_contains_proof(body, all_macro_bound, all_mod_bound, unsupported_out=None):
    """Determine conservatively whether a `mod` body generates any proof.

    Skips inert `stringify!(...)` argument token trees (unless `stringify` is
    bound via `macro_rules!` or `use` outside inert calls) and uninvoked
    `macro_rules!` definitions. Tracks lexical bindings per module so sibling
    modules never leak bindings across one another. Returns True on any
    `kani::proof` token, `macro_use` attribute, `kani` import/`extern crate`,
    external `mod name;`, or any macro invocation that is not an unqualified
    built-in expression macro or exact `kani::cover!`.
    """
    depths = _delimiter_depths(body)
    local_macro_spans = []
    local_macro_body_spans = []
    for m in re.finditer(r"\bmacro_rules\s*!\s*[A-Za-z_][A-Za-z0-9_]*\s*([(\[{])", body):
        if any(s <= m.start() < e for s, e in local_macro_spans):
            continue
        m_body, end_pos = _scan_delimited(body, m.end() - 1)
        if m_body is None:
            return True
        local_macro_spans.append((m.start(), end_pos))
        # Mask ONLY the interior of the macro body so `macro_rules! NAME {` headers remain visible.
        local_macro_body_spans.append((m.end(), end_pos - 1))

    nested_mod_spans = []
    nested_mod_body_spans = []
    nested_mod_bodies = []
    for m in re.finditer(r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{", body):
        if depths[m.start()] != 0 or any(s <= m.start() < e for s, e in local_macro_spans):
            continue
        inner_body, end_pos = _scan_delimited(body, m.end() - 1)
        if inner_body is None:
            return True
        nested_mod_spans.append((m.start(), end_pos))
        nested_mod_body_spans.append((m.end(), end_pos - 1))
        nested_mod_bodies.append(inner_body)

    inert_stringify_spans, macro_bound, mod_bound = _resolve_inert_stringify_and_bindings(
        body,
        excluded_spans=local_macro_body_spans + nested_mod_body_spans,
        inherited_macro_bound=all_macro_bound,
        inherited_mod_bound=all_mod_bound,
    )
    active_body = _mask_spans(body, local_macro_spans + nested_mod_spans + inert_stringify_spans)
    found_unsupported = False
    if _has_macro_use_attr(active_body):
        found_unsupported = True
        if unsupported_out is not None:
            unsupported_out.add("<unsupported_macro_invocation:macro_use>")
    if re.search(r"\buse\b[^;]*\bkani\b", active_body) or re.search(
        r"\bextern\s+crate\b[^;]*\bkani\b", active_body
    ):
        found_unsupported = True
        if unsupported_out is not None:
            unsupported_out.add("<unsupported_kani_import>")
    for ext_mod in re.finditer(
        r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", active_body
    ):
        found_unsupported = True
        if unsupported_out is not None:
            unsupported_out.add(f"<unsupported_external_mod:{ext_mod.group(1)}>")
    has_proof = found_unsupported

    proof_tok_re = re.compile(ANY_KANI_PROOF_TOKEN_RE)
    macro_def_re = re.compile(r"macro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)\s*([(\[{])")
    macro_inv_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*!\s*([(\[{])")
    pos = 0
    n = len(body)
    while pos < n:
        skipped_mod = next((e for s, e in nested_mod_spans if s == pos), None)
        if skipped_mod is not None:
            pos = skipped_mod
            continue
        ch = body[pos]
        if ch.isalpha() or ch == "_":
            if pos == 0 or not (body[pos - 1].isalnum() or body[pos - 1] == "_"):
                if proof_tok_re.match(body, pos):
                    has_proof = True
                m_def = macro_def_re.match(body, pos)
                if m_def:
                    m_body, end_pos = _scan_delimited(body, m_def.end() - 1)
                    if m_body is None:
                        return True
                    pos = end_pos
                    continue
                m_inv = macro_inv_re.match(body, pos)
                if m_inv:
                    callee = m_inv.group(1)
                    is_qual = _is_qualified_macro_call(body, pos)
                    if (
                        not is_qual
                        and callee == "stringify"
                        and any(s == pos for s, _ in inert_stringify_spans)
                    ):
                        _, end_pos = _scan_delimited(body, m_inv.end() - 1)
                        pos = end_pos
                        continue
                    if _is_kani_cover_call(body, pos, callee, macro_bound, mod_bound):
                        pos = m_inv.end() - 1
                        continue
                    if not is_qual and callee in SAFE_EXPR_MACROS and callee not in macro_bound:
                        pos = m_inv.end() - 1
                        continue
                    # Fail closed on every non-builtin, qualified, or bound/aliased macro call.
                    has_proof = True
            while pos < n and (body[pos].isalnum() or body[pos] == "_"):
                pos += 1
            continue
        pos += 1

    # Always recurse into nested modules even when this module already contains a proof,
    # so nested unsupported declarations (e.g. `use kani as k;`, `mod extra;`) are recorded.
    for nested_body in nested_mod_bodies:
        if _module_contains_proof(
            nested_body, macro_bound, mod_bound, unsupported_out=unsupported_out
        ):
            has_proof = True
    return has_proof


def _extract_proof_inventory(source):
    """Extract (plain_fns, split_mods, diagnostics) from a proofs.rs file.

    Restricts static discovery to pure ASCII source without raw (`r#`)
    identifiers and to single-definition, unconditional, unqualified local
    proof macros whose expansion shape is statically verified. Preserves
    standalone proof functions and proof-bearing modules separately and fails
    closed on name collisions or unsupported constructs.
    """
    cleaned = _strip_rust_comments_and_strings(source)
    if any(ord(ch) > 127 for ch in cleaned):
        return set(), set(), {"<unsupported_non_ascii_source>"}
    if re.search(r"\br#", cleaned):
        return set(), set(), {"<unsupported_raw_identifier>"}

    depths = _delimiter_depths(cleaned)

    def _in_span(pos, spans):
        return any(s <= pos < e for s, e in spans)

    # Collect depth-0 `macro_rules!` definitions (ignoring anything inside {}, (), [],
    # or nested inside another `macro_rules!` body).
    macro_spans = []
    macro_body_spans = []
    raw_top_macros = []
    for match in re.finditer(r"\bmacro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)\s*([(\[{])", cleaned):
        if _in_span(match.start(), macro_spans):
            continue
        body, end_pos = _scan_delimited(cleaned, match.end() - 1)
        if body is None:
            continue
        macro_spans.append((match.start(), end_pos))
        # Mask ONLY the interior of the macro body so `macro_rules! NAME {` headers remain visible.
        macro_body_spans.append((match.end(), end_pos - 1))
        if depths[match.start()] != 0:
            continue
        raw_top_macros.append((match.start(), match.group(1), body))

    # Identify depth-0 inline `mod NAME { ... }` interiors before resolving top-level bindings
    # so macro/import declarations inside one module never leak into sibling modules or top level.
    top_mod_entries = []
    top_mod_body_spans = []
    for match in re.finditer(r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", cleaned):
        if depths[match.start()] != 0 or _in_span(match.start(), macro_spans):
            continue
        body_inner, end_pos = _scan_delimited(cleaned, match.end() - 1)
        if body_inner is None:
            continue
        top_mod_entries.append((match.start(), end_pos, match.group(1), body_inner))
        top_mod_body_spans.append((match.end(), end_pos - 1))

    # Resolve inert `stringify!(...)` spans and active depth-0 (macro, mod) bound names
    # (excluding macro bodies and inline module interiors, while keeping `macro_rules! NAME`
    # and `mod NAME` headers visible so top-level bindings are captured accurately).
    stringify_spans, top_macro_bound, top_mod_bound = _resolve_inert_stringify_and_bindings(
        cleaned, excluded_spans=macro_body_spans + top_mod_body_spans
    )

    top_def_counts = {}
    for _, name, _ in raw_top_macros:
        top_def_counts[name] = top_def_counts.get(name, 0) + 1

    # Only a single unconditional depth-0 proof macro definition per name is supported
    # (and redefining `macro_rules` itself is always rejected fail-closed).
    top_macro_defs = {}
    for start, name, body in raw_top_macros:
        has_cfg = _has_preceding_cfg_attr(cleaned, start)
        redefined = top_def_counts[name] > 1
        direct_proof = bool(re.search(ANY_KANI_PROOF_TOKEN_RE, body))
        if direct_proof and name != "macro_rules" and not has_cfg and not redefined:
            info = _classify_proof_macro(name, body, top_macro_bound, top_mod_bound)
        else:
            info = {
                "literal": [],
                "generates_mod": False,
                "param_indices": [],
                "arity": None,
                "ambiguous": True,
            }
        top_macro_defs.setdefault(name, []).append((start, info))

    mod_spans = []
    split = set()
    plain = set()
    diagnostics = set()
    active_top = _mask_spans(cleaned, macro_spans + top_mod_body_spans + stringify_spans)
    if _has_macro_use_attr(active_top):
        diagnostics.add("<unsupported_macro_invocation:macro_use>")
    if re.search(r"\buse\b[^;]*\bkani\b", active_top) or re.search(
        r"\bextern\s+crate\b[^;]*\bkani\b", active_top
    ):
        diagnostics.add("<unsupported_kani_import>")
    for ext_mod in re.finditer(
        r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", active_top
    ):
        diagnostics.add(f"<unsupported_external_mod:{ext_mod.group(1)}>")

    for start, end_pos, name, body_inner in top_mod_entries:
        if _in_span(start, stringify_spans):
            continue
        mod_spans.append((start, end_pos))
        if _module_contains_proof(
            body_inner, top_macro_bound, top_mod_bound, unsupported_out=diagnostics
        ):
            split.add(name)

    direct_fn_attr_spans = []
    for match in re.finditer(
        rf"({KANI_PROOF_ATTR_RE})(?:\s|#\s*\[[^\]]*\])*(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        cleaned,
    ):
        if (
            depths[match.start()] == 0
            and not _in_span(match.start(), macro_spans)
            and not _in_span(match.start(), mod_spans)
            and not _in_span(match.start(), stringify_spans)
        ):
            plain.add(match.group(2))
            direct_fn_attr_spans.append(match.span(1))

    # Reject any `kani::proof` token (including `#[cfg_attr(..., kani::proof)]` or nested proofs)
    # outside matched top-level proof fns, mods, macro defs, or genuinely inert `stringify!`.
    for match in re.finditer(ANY_KANI_PROOF_TOKEN_RE, cleaned):
        if (
            not any(s <= match.start() < e for s, e in direct_fn_attr_spans)
            and not _in_span(match.start(), macro_spans)
            and not _in_span(match.start(), mod_spans)
            and not _in_span(match.start(), stringify_spans)
        ):
            diagnostics.add("<unsupported_proof_location>")

    # Every depth-0 macro invocation (including `macro_rules!(...)` invocations outside
    # `macro_spans`) must match a single unambiguous preceding local proof macro.
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*!\s*([(\[{])", cleaned):
        if (
            depths[match.start()] != 0
            or _in_span(match.start(), macro_spans)
            or _in_span(match.start(), mod_spans)
            or _in_span(match.start(), stringify_spans)
        ):
            continue
        macro = match.group(1)
        if _is_qualified_macro_call(cleaned, match.start()):
            diagnostics.add(f"<unsupported_macro_invocation:{macro}>")
            continue
        arg_text, _ = _scan_delimited(cleaned, match.end() - 1)
        defs = top_macro_defs.get(macro)
        if defs is None or len(defs) != 1 or defs[0][0] >= match.start():
            diagnostics.add(f"<unsupported_macro_invocation:{macro}>")
            continue
        _, info = defs[0]
        if arg_text is None or info["ambiguous"]:
            diagnostics.add(f"<unsupported_macro_invocation:{macro}>")
            continue
        if info["generates_mod"]:
            mod_match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\b", arg_text)
            if mod_match:
                split.add(mod_match.group(1))
            else:
                diagnostics.add(f"<unsupported_macro_invocation:{macro}>")
            continue
        plain.update(info["literal"])
        if info["param_indices"]:
            call_args = _split_macro_args_strict(arg_text)
            if call_args is None or len(call_args) != info["arity"]:
                diagnostics.add(f"<unsupported_macro_invocation:{macro}>")
                continue
            for idx in info["param_indices"]:
                candidate = call_args[idx]
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", candidate):
                    plain.add(candidate)
                else:
                    diagnostics.add(f"<unsupported_macro_invocation:{macro}>")

    for colliding in sorted(plain & split):
        diagnostics.add(f"<colliding_proof_and_module:{colliding}>")

    return plain, split, diagnostics


def _extract_proof_rules(source):
    """Return combined rule names and diagnostics discovered in a proofs.rs file."""
    plain, split, diagnostics = _extract_proof_inventory(source)
    return plain | split | diagnostics


def undeclared(contract, src_root=None):
    """Static source-drift check comparing src/*/proofs.rs against rules.json (including standalone vs split shape)."""
    src_root = HERE / "src" if src_root is None else Path(src_root)
    disk_modules = {p.parent.name: p for p in sorted(src_root.glob("*/proofs.rs"))}
    all_modules = sorted(set(contract["rules"]) | set(disk_modules))
    drift = set()
    for module in all_modules:
        group = contract["rules"].get(module, {})
        proof_file = disk_modules.get(module)
        if proof_file is None:
            drift |= {f"{module}::{rule}" for rule in group}
            continue
        source = proof_file.read_text().replace("\r\n", "\n")
        plain, split, diagnostics = _extract_proof_inventory(source)
        declared_plain = {rule for rule, cases in group.items() if not cases}
        declared_split = {rule for rule, cases in group.items() if cases}
        mismatched = (plain ^ declared_plain) | (split ^ declared_split) | diagnostics
        drift |= {f"{module}::{rule}" for rule in mismatched}
    return drift


def mutate(contract, args):
    empty_payload = {
        "selected_mutations": 0,
        "attempted_mutations": 0,
        "executed_mutations": 0,
        "baseline": None,
        "mutations": {},
        "mutation_details": {},
        "errors": [],
    }
    try:
        validate_contract(contract, check_mutation_sources=False)
    except ValueError as error:
        print(f"invalid mutation contract: {error}", file=sys.stderr)
        return False, {**empty_payload, "errors": [str(error)]}

    rule_filters = list(getattr(args, "rule", ()))
    for text in rule_filters:
        if not any(text in bug["caught_by"] for bug in contract["mutations"]):
            msg = f"no mutation matches {text!r}"
            print(msg, file=sys.stderr)
            return False, {**empty_payload, "errors": [msg]}

    chosen = [
        (i, bug)
        for i, bug in enumerate(contract["mutations"])
        if not rule_filters or any(text in bug["caught_by"] for text in rule_filters)
    ]
    if not chosen:
        msg = "no mutations selected"
        print(msg, file=sys.stderr)
        return False, {**empty_payload, "errors": [msg]}

    cover_required = cover_required_harnesses(contract)
    baseline_names = list(dict.fromkeys(bug["caught_by"] for _, bug in chosen))
    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.rule = []
    baseline_args.slow = True
    baseline_meta = {}
    baseline_ok, baseline = prove(
        contract,
        baseline_args,
        exact_names=baseline_names,
        target_dir=args.target_dir / "mutations-baseline",
        meta_out=baseline_meta,
    )
    baseline_record = {
        "status": "passed" if baseline_ok else "failed",
        "selected_harnesses": len(baseline_names),
        "executed_harnesses": baseline_meta.get("executed_count", len(baseline)),
        "exit_code": baseline_meta.get("exit_code"),
        "errors": baseline_meta.get("errors", []),
        "results": baseline,
    }
    if not baseline_ok:
        return False, {
            **empty_payload,
            "selected_mutations": len(chosen),
            "baseline": baseline_record,
            "errors": ["baseline positive control failed", *baseline_record["errors"]],
        }

    def one(item):
        index, bug = item
        env = {f"KANI_MUTATION_{k.upper()}": bug[k] for k in ("file", "from", "to")}
        detail = {
            "status": "missed (worker error)",
            "attempted": False,
            "exit_code": None,
            "harness_executed": False,
            "complete": None,
            "errors": [],
        }
        try:
            detail["attempted"] = True
            log_error = None
            timeout_error = None
            code = None
            try:
                code, output = kani(
                    [bug["caught_by"]],
                    args,
                    args.target_dir / f"mutation-{index}",
                    env,
                    exact=True,
                )
            except KaniLogWriteError as err:
                code, output = err.returncode, err.output
                log_error = str(err)
            except KaniSubprocessTimeoutError as err:
                output = err.output
                timeout_error = str(err)
            detail["exit_code"] = code
            allow_unsat = (
                {bug["caught_by"]} if bug.get("allow_unsatisfied_cover", False) else ()
            )
            parsed, session = parse_session(
                output,
                cover_required=cover_required,
                allow_unsatisfied_cover=allow_unsat,
            )
            detail["harness_executed"] = bug["caught_by"] in parsed
            verdict = parsed.get(bug["caught_by"], ("missing",))[0]
            complete = session["complete"]
            detail["complete"] = complete
            expected_complete = {"passed": 0, "failed": 1, "total": 1}
            item_errors = list(session["errors"])
            if timeout_error is not None:
                item_errors.insert(0, timeout_error)
                if output:
                    print(output[-3000:], file=sys.stderr)
                detail["status"] = "missed (timed out)"
                detail["errors"] = item_errors
                return bug["bug"], "missed (timed out)", detail
            if log_error is not None:
                item_errors.append(log_error)
            if code != 1:
                item_errors.append(f"unexpected exit code {code} (expected 1)")
            if set(parsed) != {bug["caught_by"]}:
                item_errors.append(f"parsed harnesses {sorted(parsed)} != {[bug['caught_by']]}")
            if complete != expected_complete:
                item_errors.append(
                    f"completion {complete} != {expected_complete}"
                )
            if item_errors and verdict == "failed":
                verdict = "tool error"
            if verdict != "failed":
                diag = session.get("harness_diagnostics", {}).get(bug["caught_by"], ())
                if diag:
                    item_errors.append(
                        f"harness {bug['caught_by']} rejected ({verdict}): {'; '.join(diag)}"
                    )
                elif not item_errors:
                    item_errors.append(
                        f"harness {bug['caught_by']} did not produce an assertion failure (verdict={verdict!r})"
                    )
                print(output[-3000:], file=sys.stderr)
            label = "caught" if verdict == "failed" and not item_errors else f"missed ({verdict})"
            detail["status"] = label
            detail["errors"] = item_errors
            return bug["bug"], label, detail
        except Exception as error:
            msg = f"{type(error).__name__}: {error}"
            detail["status"] = "missed (worker error)"
            detail["errors"].append(msg)
            return bug["bug"], "missed (worker error)", detail

    pool = ThreadPoolExecutor(args.jobs)
    try:
        futures = [pool.submit(one, item) for item in chosen]
        outcomes = []
        for future in futures:
            while True:
                try:
                    outcomes.append(future.result(timeout=0.05))
                    break
                except FuturesTimeoutError:
                    continue
    except BaseException as exc:
        global _CANCEL_SIGNAL
        signum = (
            exc.signum
            if isinstance(exc, RunnerInterruptedError)
            else (int(signal.SIGINT) if isinstance(exc, KeyboardInterrupt) else None)
        )
        _terminate_active_subprocesses(signum=signum)
        with _defer_cancellation(raise_on_exit=False):
            pool.shutdown(wait=True, cancel_futures=True)
        if _SIGNAL_HANDLERS_DEPTH == 0:
            _CANCEL_SIGNAL = None
        raise
    else:
        pool.shutdown(wait=True)

    results = {}
    details = {}
    errors = []
    attempted = 0
    executed = 0
    for bug_name, status_label, detail in outcomes:
        results[bug_name] = status_label
        details[bug_name] = detail
        if detail["attempted"]:
            attempted += 1
        if detail["harness_executed"]:
            executed += 1
        for err in detail["errors"]:
            errors.append(f"{bug_name}: {err}")
    for bug, verdict in results.items():
        print(f"{verdict:>10}  {bug}")
    if len(results) != len(chosen):
        errors.append("mutation result count mismatch")
    ok = (
        not errors
        and len(results) == len(chosen)
        and all(v == "caught" for v in results.values())
    )
    return ok, {
        "selected_mutations": len(chosen),
        "attempted_mutations": attempted,
        "executed_mutations": executed,
        "baseline": baseline_record,
        "mutations": results,
        "mutation_details": details,
        "errors": errors,
    }


@contextmanager
def _acquire_file_lock(target_dir, filename, *, reject_same_as=None, on_release_error=None):
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / filename
    handle = lock_path.open("a+")
    try:
        if reject_same_as is not None:
            lock_stat = os.fstat(handle.fileno())
            other_stat = os.fstat(reject_same_as.fileno())
            if (lock_stat.st_dev, lock_stat.st_ino) == (other_stat.st_dev, other_stat.st_ino):
                raise RunnerError(f"runner lock file aliases another lock: {lock_path}")
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield handle
    finally:
        with _defer_cancellation(raise_on_exit=False):
            try:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception as release_err:
                if on_release_error is not None:
                    on_release_error(release_err)
                raise
            finally:
                handle.close()


@contextmanager
def _target_lock(target_dir, *, reject_same_as=None):
    with _acquire_file_lock(target_dir, LOCK_FILENAME, reject_same_as=reject_same_as) as handle:
        yield handle


@contextmanager
def _publication_lock(target_dir, *, on_release_error=None):
    with _acquire_file_lock(
        target_dir, PUBLICATION_LOCK_FILENAME, on_release_error=on_release_error
    ) as handle:
        yield handle


def _write_text_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_json_atomic(path, payload):
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    _write_text_atomic(path, serialized)


def _write_output_log(target, text):
    """Safely and atomically write `<target>/output.log`, refusing evidence, lock, or symlink aliases."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    log_path = target / OUTPUT_LOG_FILENAME
    if log_path.is_symlink():
        raise OSError(f"refusing to write output log through symlink: {log_path}")
    lock_dirs = [target]
    if target.name == "mutations-baseline" or target.name.startswith("mutation-"):
        lock_dirs.append(target.parent)
    for lock_dir in lock_dirs:
        safe, reason = _check_output_safety(
            log_path, target_dir=lock_dir, allow_output_log=True
        )
        if not safe:
            raise OSError(reason)
    _write_text_atomic(log_path, text)


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _parse_kani_version(output):
    for line in _strip_ansi(output).splitlines():
        match = KANI_VERSION_RE.match(line.strip())
        if match:
            return match.group(1)
    return None


def _check_kani_version(required_version):
    try:
        proc = _run_command_with_process_group(
            ["cargo", "kani", "--version"],
            cwd=HERE,
            env=_subprocess_env(),
            timeout=SUBPROCESS_PROBE_TIMEOUT_SECONDS,
            merge_stderr=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(
            f"cargo kani --version timed out after {SUBPROCESS_PROBE_TIMEOUT_SECONDS}s"
        ) from exc
    observed = proc.stdout.strip()
    parsed = _parse_kani_version(observed)
    if proc.returncode != 0 or parsed != required_version:
        raise RunnerError(
            f"Kani {required_version} is required (see README.md); "
            f"found: {observed or 'none'} (parsed={parsed!r}, exit={proc.returncode})"
        )
    return observed


def _load_locked_contract():
    """Read rules.json bytes once, hash against that snapshot, and parse strictly."""
    rules_path = (HERE / "rules.json").resolve()
    rules_bytes = rules_path.read_bytes()
    hashes = compute_evidence_sha256(overrides={rules_path: rules_bytes})
    contract = load_json_strict(rules_bytes.decode("utf-8"))
    validate_contract(contract, check_mutation_sources=True)
    return contract, hashes


def _check_output_safety(output_path, target_dir=None, *, allow_output_log=False):
    """Return (safe, reason). Fails closed if output_path aliases any evidence input, lock file, log, or `src/**/*.rs`."""
    try:
        raw_out = Path(output_path)
        resolved_out = raw_out.resolve()
        if raw_out.name in (LOCK_FILENAME, PUBLICATION_LOCK_FILENAME) or resolved_out.name in (
            LOCK_FILENAME,
            PUBLICATION_LOCK_FILENAME,
        ):
            return False, f"refusing to overwrite runner lock file: {output_path}"
        if target_dir is not None:
            try:
                resolved_target = Path(target_dir).resolve()
            except (OSError, ValueError, RuntimeError):
                resolved_target = None
            if resolved_target is not None:
                if resolved_out in (
                    (resolved_target / LOCK_FILENAME).resolve(),
                    (resolved_target / PUBLICATION_LOCK_FILENAME).resolve(),
                ):
                    return False, f"refusing to overwrite runner lock file: {output_path}"
                if not allow_output_log:
                    if resolved_out == (resolved_target / OUTPUT_LOG_FILENAME).resolve() or (
                        raw_out.name == OUTPUT_LOG_FILENAME and raw_out.parent.resolve() == resolved_target
                    ):
                        return False, f"refusing to overwrite runner output log: {output_path}"
                    # Check both lexical runner-managed subdir paths (even when the subdir
                    # is a symlink pointing outside target_dir) and resolved paths.
                    if raw_out.name == OUTPUT_LOG_FILENAME and (
                        raw_out.parent.name == "mutations-baseline"
                        or raw_out.parent.name.startswith("mutation-")
                    ):
                        try:
                            if raw_out.parent.parent.resolve() == resolved_target:
                                return False, f"refusing to overwrite runner output log: {output_path}"
                        except (OSError, ValueError, RuntimeError):
                            pass
                    if resolved_out == (
                        resolved_target / "mutations-baseline" / OUTPUT_LOG_FILENAME
                    ).resolve():
                        return False, f"refusing to overwrite runner output log: {output_path}"
                    if resolved_out.name == OUTPUT_LOG_FILENAME or raw_out.name == OUTPUT_LOG_FILENAME:
                        try:
                            rel = resolved_out.relative_to(resolved_target)
                            if (
                                len(rel.parts) == 2
                                and (
                                    rel.parts[0] == "mutations-baseline"
                                    or rel.parts[0].startswith("mutation-")
                                )
                                and rel.parts[1] == OUTPUT_LOG_FILENAME
                            ):
                                return False, f"refusing to overwrite runner output log: {output_path}"
                        except ValueError:
                            pass
                    if resolved_target.is_dir():
                        for entry in resolved_target.iterdir():
                            if entry.name == "mutations-baseline" or entry.name.startswith(
                                "mutation-"
                            ):
                                if resolved_out == (entry / OUTPUT_LOG_FILENAME).resolve():
                                    return (
                                        False,
                                        f"refusing to overwrite runner output log: {output_path}",
                                    )
            elif not allow_output_log and (
                raw_out.name == OUTPUT_LOG_FILENAME or resolved_out.name == OUTPUT_LOG_FILENAME
            ):
                return False, f"refusing to overwrite runner output log: {output_path}"
        src_root = (HERE / "src").resolve()
        if resolved_out.suffix == ".rs":
            try:
                resolved_out.relative_to(src_root)
                return False, f"refusing to write report inside proof source tree: {output_path}"
            except ValueError:
                pass
        fixed_evidence = list(evidence_files()) + [
            HERE / "Cargo.toml",
            HERE / "Cargo.lock",
            HERE / "rules.json",
            HERE / "build.rs",
            HERE / "run.py",
            *KERNEL_SOURCES,
        ]
        for path in fixed_evidence:
            if resolved_out == path.resolve():
                return False, f"refusing to overwrite proof evidence input: {output_path}"
        return True, None
    except (OSError, ValueError, RuntimeError) as err:
        return False, f"could not verify output destination safety for {output_path}: {err}"


class _SilentProbeParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _extract_unambiguous_option_value(argv, option_name, *, default=None, abort_if_flag=None):
    """Best-effort extraction matching argparse option-value acceptance semantics."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    before_dd = tokens[: tokens.index("--")] if "--" in tokens else tokens
    if abort_if_flag is not None and abort_if_flag in before_dd:
        return None
    probe = _SilentProbeParser(add_help=False, allow_abbrev=False)
    probe.add_argument(option_name)
    values = []
    i = 0
    while i < len(before_dd):
        tok = before_dd[i]
        if tok == option_name:
            if i + 1 >= len(before_dd):
                return None
            cand = before_dd[i + 1]
            if cand in ("-h", "--help"):
                return None
            try:
                probe.parse_args([option_name, cand])
            except (argparse.ArgumentError, ValueError, SystemExit):
                return None
            values.append(cand)
            i += 2
            continue
        if tok.startswith(option_name + "="):
            val = tok.split("=", 1)[1]
            if not val:
                return None
            values.append(val)
        i += 1
    if not values:
        return default
    if len(values) == 1:
        return Path(values[0])
    return None


def _extract_unambiguous_output_path(argv):
    """Best-effort extraction of `--output` when unambiguous and not paired with `--watch`."""
    return _extract_unambiguous_option_value(argv, "--output", default=None, abort_if_flag="--watch")


def _extract_unambiguous_target_dir(argv):
    """Best-effort extraction of `--target-dir` (or default `HERE / 'target'`) for error-report safety."""
    return _extract_unambiguous_option_value(argv, "--target-dir", default=HERE / "target")


class _ReportingArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, output_hint=None, target_dir_hint=None, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)
        self._output_hint = output_hint
        self._target_dir_hint = target_dir_hint

    def error(self, message):
        if self._output_hint is not None:
            if self._target_dir_hint is None:
                safe, reason = (
                    False,
                    f"refusing to write argument-error report with ambiguous --target-dir: {self._output_hint}",
                )
            else:
                safe, reason = _check_output_safety(
                    self._output_hint, target_dir=self._target_dir_hint
                )
            if not safe:
                print(f"Kani runner error: {reason}", file=sys.stderr)
            else:
                payload = {
                    "status": "failed",
                    "mode": "unknown",
                    "kani_version": None,
                    "solver": None,
                    "timeout_seconds": None,
                    "subprocess_timeout_seconds": None,
                    "requested_slow": False,
                    "effective_slow": False,
                    "requested_rules": [],
                    "skipped_slow": [],
                    "selected_count": 0,
                    "executed_count": 0,
                    "exit_code": 2,
                    "expected_complete": None,
                    "actual_complete": None,
                    "evidence_sha256": {},
                    "errors": [f"argument error: {message}"],
                    "results": {},
                }
                def _write_error_report():
                    _write_json_atomic(self._output_hint, payload)

                try:
                    if Path(self._target_dir_hint).is_dir():
                        pub_cm = _publication_lock(self._target_dir_hint)
                        try:
                            pub_cm.__enter__()
                        except OSError as lock_err:
                            print(
                                f"Kani runner warning: failed to acquire publication lock for error report {self._output_hint}: {lock_err}",
                                file=sys.stderr,
                            )
                            _write_error_report()
                        else:
                            exc_info = (None, None, None)
                            try:
                                _write_error_report()
                            except OSError as write_err:
                                print(
                                    f"Kani runner warning: failed to write error report {self._output_hint}: {write_err}",
                                    file=sys.stderr,
                                )
                            except BaseException:
                                exc_info = sys.exc_info()
                                raise
                            finally:
                                try:
                                    pub_cm.__exit__(*exc_info)
                                except OSError as unlock_err:
                                    print(
                                        f"Kani runner warning: failed to release publication lock for error report {self._output_hint}: {unlock_err}",
                                        file=sys.stderr,
                                    )
                    else:
                        _write_error_report()
                except OSError as write_err:
                    print(
                        f"Kani runner warning: failed to write error report {self._output_hint}: {write_err}",
                        file=sys.stderr,
                    )
        super().error(message)


def main(argv=None):
    parser = _ReportingArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        output_hint=_extract_unambiguous_output_path(argv),
        target_dir_hint=_extract_unambiguous_target_dir(argv),
    )
    parser.add_argument("--rule", action="append", help="may be repeated; an empty value means every rule")
    parser.add_argument("--mutations", action="store_true")
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--jobs", type=_positive_int, default=4, help="proofs at once (each can use over 1 GiB)")
    parser.add_argument("--timeout", type=_positive_int, default=900, help="seconds per proof")
    parser.add_argument(
        "--subprocess-timeout",
        type=_positive_int,
        default=None,
        help="overall wall-clock timeout in seconds for a single cargo kani subprocess",
    )
    parser.add_argument("--solver", default="minisat", help="SAT solver (default: %(default)s, by far the fastest here)")
    parser.add_argument("--target-dir", type=Path, default=HERE / "target")
    parser.add_argument("--output", type=Path, help="write a JSON report")
    args = parser.parse_args(argv)
    if args.watch and (args.mutations or args.output):
        parser.error("--watch cannot be combined with --mutations or --output")
    raw_rules = args.rule or []
    if "" in raw_rules and any(text for text in raw_rules):
        parser.error("empty --rule cannot be combined with non-empty --rule filters")
    args.rule = [text for text in raw_rules if text]
    try:
        args.target_dir = args.target_dir.resolve()
    except (OSError, ValueError, RuntimeError) as err:
        parser.error(f"invalid --target-dir {args.target_dir}: {err}")
    parser._target_dir_hint = args.target_dir
    if args.output is not None:
        safe, reason = _check_output_safety(args.output, target_dir=args.target_dir)
        if not safe:
            parser.error(reason)

    runner_path = Path(__file__).resolve()
    runner_key = runner_path.relative_to(REPO_ROOT).as_posix()

    if args.watch:
        initial_runner_hash = hashlib.sha256(runner_path.read_bytes()).hexdigest()
        seen = None
        with _install_signal_handlers():
            try:
                while True:
                    if _CANCEL_SIGNAL is not None:
                        _raise_pending_cancel()
                    watched = evidence_files()
                    now = [(path, path.stat().st_mtime_ns) for path in watched]
                    if now != seen:
                        seen = now
                        print(f"\n{time.strftime('%H:%M:%S')} checking", flush=True)
                        if hashlib.sha256(runner_path.read_bytes()).hexdigest() != initial_runner_hash:
                            print("run.py changed on disk; restart --watch to use the updated runner", file=sys.stderr)
                            return 1
                        try:
                            with _target_lock(args.target_dir):
                                contract, locked_hashes = _load_locked_contract()
                                if locked_hashes.get(runner_key) != initial_runner_hash:
                                    raise RunnerError(
                                        f"runner script {runner_key} changed while waiting for target lock"
                                    )
                                _check_kani_version(contract["kani"])
                                check_cargo_lock()
                                drift = undeclared(contract)
                                if drift:
                                    raise RunnerError(
                                        f"rules.json and src/*/proofs.rs disagree about: {sorted(drift)}"
                                    )
                                prove(contract, args)
                        except Exception as error:
                            print(f"Kani watch error: {error}", file=sys.stderr)
                    if _CANCEL_SIGNAL is not None:
                        _raise_pending_cancel()
                    time.sleep(1)
            except (RunnerInterruptedError, KeyboardInterrupt) as error:
                signum = (
                    error.signum
                    if isinstance(error, RunnerInterruptedError)
                    else int(signal.SIGINT)
                )
                _terminate_active_subprocesses(signum=signum)
                return 128 + signum

    report = {
        "status": "failed",
        "mode": "mutations" if args.mutations else "proofs",
        "kani_version": None,
        "solver": args.solver,
        "timeout_seconds": args.timeout,
        "subprocess_timeout_seconds": args.subprocess_timeout,
        "requested_slow": bool(args.slow),
        "effective_slow": True if args.mutations else bool(args.slow),
        "requested_rules": list(args.rule),
        "skipped_slow": [],
        "selected_count": 0,
        "executed_count": 0,
        "exit_code": None,
        "expected_complete": None,
        "actual_complete": None,
        "evidence_sha256": {},
        "errors": [],
        "results": (
            {
                "selected_mutations": 0,
                "attempted_mutations": 0,
                "executed_mutations": 0,
                "baseline": None,
                "mutations": {},
                "mutation_details": {},
                "errors": [],
            }
            if args.mutations
            else {}
        ),
    }
    ok = False
    began = time.monotonic()
    pub_release_failed = {"done": False}

    def _publish_report():
        nonlocal ok
        if not args.output:
            return
        safe, reason = _check_output_safety(args.output, target_dir=args.target_dir)
        if not safe:
            ok = False
            report["status"] = "failed"
            report["errors"].append(reason)
            print(f"Kani runner error: {reason}", file=sys.stderr)
        else:
            try:
                _write_json_atomic(args.output, report)
            except OSError as write_err:
                ok = False
                report["status"] = "failed"
                report["errors"].append(f"{type(write_err).__name__}: {write_err}")
                print(
                    f"Kani runner error: failed to write report {args.output}: {write_err}",
                    file=sys.stderr,
                )

    def _on_pub_release_error(release_err):
        nonlocal ok
        pub_release_failed["done"] = True
        ok = False
        report["status"] = "failed"
        report["errors"].append(f"{type(release_err).__name__}: {release_err}")
        print(f"Kani runner error: {release_err}", file=sys.stderr)
        _publish_report()

    interrupted_exit = None
    post_commit_deferred = False
    published_under_lock = False

    def _record_interruption(signum, error_text):
        nonlocal ok, interrupted_exit
        ok = False
        report["status"] = "failed"
        report["errors"].append(error_text)
        print(f"Kani runner error: {error_text}", file=sys.stderr)
        interrupted_exit = 128 + signum

    def _enter_post_commit_deferral():
        global _DEFER_DEPTH
        nonlocal post_commit_deferred
        if threading.current_thread() is threading.main_thread() and not post_commit_deferred:
            _DEFER_DEPTH += 1
            post_commit_deferred = True

    def _leave_post_commit_deferral():
        global _DEFER_DEPTH
        nonlocal post_commit_deferred
        if post_commit_deferred:
            _DEFER_DEPTH -= 1
            post_commit_deferred = False

    def _publish_under_lock():
        """Publish report while holding _publication_lock; keep deferral active from commit through return."""
        nonlocal published_under_lock
        while True:
            try:
                if interrupted_exit is not None:
                    _enter_post_commit_deferral()
                with _defer_cancellation(raise_on_exit=False):
                    _publish_report()
                    published_under_lock = True
                    # Enter post-commit deferral INSIDE _defer_cancellation so there is
                    # zero unprotected interval between publishing and final commit/unlock.
                    _enter_post_commit_deferral()
                if (
                    threading.current_thread() is threading.main_thread()
                    and _CANCEL_SIGNAL is not None
                    and interrupted_exit is None
                ):
                    signum = _CANCEL_SIGNAL
                    label = (
                        f"KeyboardInterrupt: interrupted by signal {signum}"
                        if hasattr(signal, "SIGINT") and signum == int(signal.SIGINT)
                        else f"RunnerInterruptedError: terminated by signal {signum}"
                    )
                    _terminate_active_subprocesses(signum=signum)
                    _record_interruption(signum, label)
                    published_under_lock = False
                    continue
                break
            except (RunnerInterruptedError, KeyboardInterrupt) as pub_err:
                signum = (
                    pub_err.signum
                    if isinstance(pub_err, RunnerInterruptedError)
                    else int(signal.SIGINT)
                )
                _terminate_active_subprocesses(signum=signum)
                if interrupted_exit is None:
                    _record_interruption(signum, f"{type(pub_err).__name__}: {pub_err}")
                    published_under_lock = False
                _enter_post_commit_deferral()
                if not published_under_lock:
                    continue
                break

    _UNSET = object()
    try:
        with _install_signal_handlers():
            try:
                initial_runner_hash = hashlib.sha256(runner_path.read_bytes()).hexdigest()
                pub_cm = _publication_lock(args.target_dir, on_release_error=_on_pub_release_error)
                pub_handle = _UNSET
                pub_exc = (None, None, None)
                try:
                    pub_handle = pub_cm.__enter__()
                    try:
                        with _target_lock(args.target_dir, reject_same_as=pub_handle):
                            if args.output is not None:
                                safe, reason = _check_output_safety(args.output, target_dir=args.target_dir)
                                if not safe:
                                    raise RunnerError(reason)
                            contract, pre_hashes = _load_locked_contract()
                            report["evidence_sha256"] = pre_hashes
                            if pre_hashes.get(runner_key) != initial_runner_hash:
                                raise RunnerError(
                                    f"runner script {runner_key} changed while waiting for target lock"
                                )
                            report["kani_version"] = _check_kani_version(contract["kani"])
                            check_cargo_lock()
                            drift = undeclared(contract)
                            if drift:
                                raise RunnerError(
                                    f"rules.json and src/*/proofs.rs disagree about: {sorted(drift)}"
                                )
                            if args.mutations:
                                ok, results = mutate(contract, args)
                                report["results"] = results
                                report["selected_count"] = results.get("selected_mutations", 0)
                                report["executed_count"] = results.get("executed_mutations", 0)
                                report["errors"].extend(results.get("errors", []))
                            else:
                                prove_meta = {}
                                ok, results = prove(contract, args, meta_out=prove_meta)
                                report["results"] = results
                                report["selected_count"] = prove_meta.get("selected_count", 0)
                                report["executed_count"] = prove_meta.get("executed_count", 0)
                                report["exit_code"] = prove_meta.get("exit_code")
                                report["expected_complete"] = prove_meta.get("expected_complete")
                                report["actual_complete"] = prove_meta.get("actual_complete")
                                report["skipped_slow"] = prove_meta.get("skipped_slow", [])
                                report["errors"].extend(prove_meta.get("errors", []))
                            post_hashes = compute_evidence_sha256()
                            if post_hashes != pre_hashes:
                                ok = False
                                report["errors"].append("evidence inputs changed during verification")
                        # Mark passed ONLY after releasing _target_lock cleanly.
                        if ok:
                            report["status"] = "passed"
                    except (RunnerInterruptedError, KeyboardInterrupt) as error:
                        signum = (
                            error.signum
                            if isinstance(error, RunnerInterruptedError)
                            else int(signal.SIGINT)
                        )
                        _terminate_active_subprocesses(signum=signum)
                        _record_interruption(signum, f"{type(error).__name__}: {error}")
                    except Exception as error:
                        ok = False
                        report["status"] = "failed"
                        report["errors"].append(f"{type(error).__name__}: {error}")
                        print(f"Kani runner error: {error}", file=sys.stderr)
                    finally:
                        while not published_under_lock:
                            try:
                                _publish_under_lock()
                            except (RunnerInterruptedError, KeyboardInterrupt) as pub_entry_err:
                                signum = (
                                    pub_entry_err.signum
                                    if isinstance(pub_entry_err, RunnerInterruptedError)
                                    else int(signal.SIGINT)
                                )
                                _terminate_active_subprocesses(signum=signum)
                                if interrupted_exit is None:
                                    _record_interruption(
                                        signum,
                                        f"{type(pub_entry_err).__name__}: {pub_entry_err}",
                                    )
                except BaseException:
                    pub_exc = sys.exc_info()
                    raise
                finally:
                    if pub_handle is not _UNSET:
                        with _defer_cancellation(raise_on_exit=False):
                            if not published_under_lock:
                                if (
                                    threading.current_thread() is threading.main_thread()
                                    and _CANCEL_SIGNAL is not None
                                    and interrupted_exit is None
                                ):
                                    signum = _CANCEL_SIGNAL
                                    label = (
                                        f"KeyboardInterrupt: interrupted by signal {signum}"
                                        if hasattr(signal, "SIGINT") and signum == int(signal.SIGINT)
                                        else f"RunnerInterruptedError: terminated by signal {signum}"
                                    )
                                    _terminate_active_subprocesses(signum=signum)
                                    _record_interruption(signum, label)
                                elif interrupted_exit is None and report["status"] == "passed":
                                    ok = False
                                    report["status"] = "failed"
                                _enter_post_commit_deferral()
                                _publish_report()
                                published_under_lock = True
                            pub_cm.__exit__(*pub_exc)
            except (RunnerInterruptedError, KeyboardInterrupt) as error:
                # Interrupted outside _publication_lock (e.g. while waiting to acquire it):
                # terminate active subprocesses and exit cleanly WITHOUT writing an unlocked report.
                _enter_post_commit_deferral()
                signum = (
                    error.signum
                    if isinstance(error, RunnerInterruptedError)
                    else int(signal.SIGINT)
                )
                _terminate_active_subprocesses(signum=signum)
                if interrupted_exit is None:
                    _record_interruption(signum, f"{type(error).__name__}: {error}")
            except Exception as error:
                _enter_post_commit_deferral()
                ok = False
                report["status"] = "failed"
                if not pub_release_failed["done"]:
                    report["errors"].append(f"{type(error).__name__}: {error}")
                    print(f"Kani runner error: {error}", file=sys.stderr)
                    if not published_under_lock:
                        _publish_report()
            finally:
                _enter_post_commit_deferral()
                print(
                    f"{'PASSED' if ok else 'FAILED'}: {report['executed_count']}/{report['selected_count']} "
                    f"checks in {time.monotonic() - began:.0f}s"
                )
    finally:
        _leave_post_commit_deferral()
    if interrupted_exit is not None:
        return interrupted_exit
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
