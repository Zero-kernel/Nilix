#!/usr/bin/env python3
"""Run the Kani proofs and check that none is missing, failed or timed out.

    run.py                      every rule, without the cases listed as slow
    run.py --slow               the slow cases too
    run.py --rule delegation    only the rules whose name contains the text
    run.py --mutations          plant each known bug; a proof must catch it
    run.py --watch              rerun when a proven source file changes
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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

THREAD_RE = re.compile(r"^Thread (\d+): ?(.*)$")
HARNESS_RE = re.compile(r"^Checking harness ([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)\.\.\.$")
SUMMARY_RE = re.compile(r"^\s*\*\* (\d+) of (\d+) failed(?: \(([^)]+)\))?$")
COVER_RE = re.compile(r"^\s*\*\* (\d+) of (\d+) cover properties satisfied$")
TIME_RE = re.compile(r"^Verification Time:\s+(\d+(?:\.\d+)?)s$")
COMPLETE_RE = re.compile(
    r"^Complete - (\d+) successfully verified harnesses, (\d+) failures, (\d+) total\.$"
)
INFRA_FAILURE_PATTERNS = (
    "unwinding assertion",
    "is not currently supported by kani",
    "unsupported construct",
    "kani currently doesn't support",
    "cbmc failed",
    "solver error",
    "internal error",
)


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


def compute_evidence_sha256():
    return {
        p.relative_to(REPO_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in evidence_files()
    }


def harnesses(rules, only=()):
    names = []
    for module, group in rules.items():
        for rule, cases in group.items():
            names += [f"{module}::{rule}::{case}" for case in cases] or [f"{module}::{rule}"]
    return [name for name in names if not only or any(text in name for text in only)]


def cover_required_harnesses(contract):
    required = set()
    for rule_name in contract.get("cover_rules", ()):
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
    for part in detail_text.split(","):
        token = part.strip()
        match = re.fullmatch(r"(\d+) (unreachable|undetermined)", token)
        if not match:
            return 0, 0, False
        count = int(match.group(1))
        kind = match.group(2)
        if kind == "unreachable":
            unreachable += count
        else:
            undetermined += count
    if unreachable > total or undetermined > total or unreachable + undetermined > total:
        return 0, 0, False
    return unreachable, undetermined, True


def _is_infra_failure(detail):
    lowered = detail.strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in INFRA_FAILURE_PATTERNS)


def parse_session(output, cover_required=()):
    """Parse Kani terse output fail-closed, returning (verdicts, session_info)."""
    results, current = {}, {}
    thread = "0"
    session_errors = []
    complete = None
    cover_required = set(cover_required)

    for raw in output.splitlines():
        prefix = THREAD_RE.match(raw)
        if prefix:
            thread, line = prefix.groups()
        else:
            line = raw

        complete_match = COMPLETE_RE.match(line)
        if complete_match:
            if complete is not None:
                session_errors.append("duplicate session completion summary")
            else:
                passed, failed, total = map(int, complete_match.groups())
                if passed + failed != total:
                    session_errors.append("inconsistent session completion counts")
                complete = {"passed": passed, "failed": failed, "total": total}
            continue
        if line.startswith("Complete - "):
            session_errors.append(f"malformed session completion line: {line!r}")
            continue

        if line.startswith("Checking harness "):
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
                    infra_failure=False,
                    summary=None,
                    cover=None,
                    empty=False,
                    invalid=False,
                    timeout=False,
                    seconds=None,
                )
            continue

        is_protocol_line = (
            line.startswith("VERIFICATION:-")
            or line.startswith("Failed Checks:")
            or line.startswith("Verification Time:")
            or line.startswith("CBMC timed out")
            or bool(SUMMARY_RE.match(line))
            or bool(COVER_RE.match(line))
            or line.lstrip().startswith("** ")
        )
        name = current.get(thread)
        if name is None:
            if is_protocol_line:
                session_errors.append(f"orphaned verification record: {line!r}")
            continue

        row = results[name]
        if line.startswith("VERIFICATION:-"):
            if not line.startswith("VERIFICATION:- ") or row["terminal"] is not None:
                row["invalid"] = True
            else:
                row["terminal"] = line.removeprefix("VERIFICATION:- ").strip()
        elif line.startswith("Failed Checks:"):
            detail = line.removeprefix("Failed Checks:").strip()
            if _is_infra_failure(detail):
                row["infra_failure"] = True
            else:
                row["failed_checks"].append(detail)
        elif covers := COVER_RE.match(line):
            sat, total = int(covers.group(1)), int(covers.group(2))
            if row["cover"] is not None or total == 0 or sat > total:
                row["invalid"] = True
            else:
                row["cover"] = (sat, total)
                if sat != total:
                    row["empty"] = True
        elif summary := SUMMARY_RE.match(line):
            failed_count, total = int(summary.group(1)), int(summary.group(2))
            unreachable, undetermined, ok_detail = _parse_summary_details(
                summary.group(3), total
            )
            if (
                row["summary"] is not None
                or not ok_detail
                or failed_count > total
            ):
                row["invalid"] = True
            else:
                row["summary"] = (failed_count, total, unreachable, undetermined)
        elif line.lstrip().startswith("** "):
            row["invalid"] = True
        elif line.startswith("CBMC timed out"):
            row["timeout"] = True
        elif line.startswith("Verification Time:"):
            time_match = TIME_RE.match(line)
            if not time_match or row["seconds"] is not None:
                row["invalid"] = True
            else:
                value = float(time_match.group(1))
                if not math.isfinite(value) or value < 0:
                    row["invalid"] = True
                else:
                    row["seconds"] = round(value, 1)

    verdicts = {}
    for name, row in results.items():
        verdict = "tool error"
        if not row["invalid"] and not session_errors:
            if row["timeout"]:
                verdict = "timed out"
            elif row["terminal"] is None:
                verdict = "no result"
            elif row["seconds"] is None or row["summary"] is None:
                verdict = "tool error"
            else:
                failed_count, total, unreachable, undetermined = row["summary"]
                if undetermined > 0 or row["infra_failure"]:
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
                    if failed_count > 0 and row["failed_checks"]:
                        verdict = "failed"
                    else:
                        verdict = "tool error"
        verdicts[name] = (verdict, row["seconds"])

    return verdicts, {"complete": complete, "errors": session_errors}


def parse(output, cover_required=()):
    """Require one complete terminal verdict; incomplete/duplicate output fails closed."""
    verdicts, _ = parse_session(output, cover_required=cover_required)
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
                sys.exit(f"{module}::{rule}: make the slow case a rule of its own")
            if set(full) <= set(names):
                wanted.append(f"{module}::{rule}" + ("::" if cases else ""))
            else:
                wanted += [name for name in full if name in names]
    return wanted


def _canonical_kernel_files():
    return {p.relative_to(KERNEL).as_posix(): p for p in KERNEL_SOURCES}


def validate_contract(contract, check_mutation_sources=True):
    """Validate rules, slow list, cover rules, and mutation uniqueness/targets."""
    all_names = harnesses(contract["rules"])
    if len(all_names) != len(set(all_names)):
        raise ValueError("rules.json contains duplicate harness declarations")
    declared = set(all_names)
    unknown_slow = set(contract.get("slow", ())) - declared
    if unknown_slow:
        raise ValueError(f"rules.json lists unknown slow cases: {sorted(unknown_slow)}")
    cover_required_harnesses(contract)

    seen_bugs = set()
    kernel_files = _canonical_kernel_files()
    for index, bug in enumerate(contract.get("mutations", ())):
        for field in ("bug", "file", "from", "to", "caught_by"):
            value = bug.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"mutation {index} missing non-empty {field!r}")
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


def kani(wanted, args, target, extra_env=None, exact=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KANI_MUTATION_")}
    env.update(extra_env or {})
    command = [
        "cargo", "kani", "--locked", "--target-dir", str(target),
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
    # The kernel toolchain file must not override the one Kani brings.
    env.setdefault("RUSTUP_TOOLCHAIN", "stable")
    done = subprocess.run(
        command, cwd=HERE, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "output.log").write_text(done.stdout)
    return done.returncode, done.stdout


def prove(contract, args, exact_names=None, target_dir=None):
    all_names = harnesses(contract["rules"])
    declared = set(all_names)
    unknown = set(contract.get("slow", ())) - declared
    if unknown:
        sys.exit(f"rules.json lists unknown slow cases: {sorted(unknown)}")
    cover_required = cover_required_harnesses(contract)

    if exact_names is not None:
        names = list(dict.fromkeys(exact_names))
        missing_decl = [n for n in names if n not in declared]
        if missing_decl:
            raise ValueError(f"unknown exact harness targets: {missing_decl}")
        wanted = names
        use_exact = True
    else:
        for text in getattr(args, "rule", ()):
            if not harnesses(contract["rules"], [text]):
                sys.exit(f"no rule matches {text!r}")
        names = harnesses(contract["rules"], getattr(args, "rule", ()))
        if not getattr(args, "slow", False):
            skipped = [name for name in names if name in contract.get("slow", ())]
            names = [name for name in names if name not in skipped]
            for name in skipped:
                print(f"{'skipped':>10}       -  {name} (slow; use --slow)")
        if not names:
            sys.exit(f"no rule matches {getattr(args, 'rule', [])!r}")
        wanted = filters(contract, names)
        use_exact = False

    run_target = target_dir or args.target_dir
    code, output = kani(wanted, args, run_target, exact=use_exact)
    results, session = parse_session(output, cover_required=cover_required)
    unexpected = sorted(set(results) - set(names))
    for name in names:
        verdict, seconds = results.get(name, ("missing", None))
        print(f"{verdict:>10}  {seconds if seconds is not None else '-':>6}  {name}")
    for name in unexpected:
        label = "unlisted" if name not in declared else "unexpected"
        print(f"{label:>10}       -  {name}")

    complete = session["complete"]
    complete_ok = (
        complete is not None
        and complete["passed"] == len(names)
        and complete["failed"] == 0
        and complete["total"] == len(names)
    )
    bad = [n for n in names if results.get(n, ("missing",))[0] != "proven"] + unexpected
    ok = not bad and not session["errors"] and complete_ok and code == 0
    if not ok:
        print(output[-6000:], file=sys.stderr)
    report_results = {n: results.get(n, ("missing", None)) for n in names}
    for name in unexpected:
        report_results[name] = ("unexpected", results[name][1])
    return ok, report_results


def _scan_braced_body(source, open_brace_end):
    depth = 1
    pos = open_brace_end
    while pos < len(source) and depth > 0:
        ch = source[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return source[open_brace_end:pos]


def _extract_proof_rules(source):
    """Extract proof functions and proof-bearing submodules from a proofs.rs file."""
    plain = set(
        re.findall(
            r"^#\[kani::proof\]\n(?:#\[[^\n]*\n)*(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)\s*\(",
            source,
            re.M,
        )
    )
    split = set(re.findall(r"^prove_for_\w+!\(\s*(\w+)", source, re.M))
    proof_macros = set()
    for match in re.finditer(r"^\s*macro_rules!\s+(\w+)\s*\{", source, re.M):
        body = _scan_braced_body(source, match.end())
        if "#[kani::proof]" in body:
            proof_macros.add(match.group(1))
    # Only count `mod <name> { ... }` blocks that actually declare Kani proofs.
    for match in re.finditer(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*\{", source, re.M):
        name = match.group(1)
        body = _scan_braced_body(source, match.end())
        if (
            "#[kani::proof]" in body
            or re.search(r"\bprove_\w+!", body)
            or any(re.search(rf"\b{re.escape(macro)}!", body) for macro in proof_macros)
        ):
            split.add(name)
    return plain | split


def undeclared(contract, src_root=None):
    """Rules that only the source or only rules.json names. `prove` compares the cases."""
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
        discovered = _extract_proof_rules(source)
        drift |= {f"{module}::{rule}" for rule in discovered ^ set(group)}
    return drift


def mutate(contract, args):
    # Validate mutation metadata (uniqueness, declared targets, canonical files) up front.
    try:
        validate_contract(contract, check_mutation_sources=False)
    except ValueError as error:
        print(f"invalid mutation contract: {error}", file=sys.stderr)
        return False, {
            "selected_mutations": 0,
            "executed_mutations": 0,
            "baseline": None,
            "mutations": {},
            "errors": [str(error)],
        }

    rule_filters = list(getattr(args, "rule", ()))
    for text in rule_filters:
        if not any(text in bug["caught_by"] for bug in contract["mutations"]):
            msg = f"no mutation matches {text!r}"
            print(msg, file=sys.stderr)
            return False, {
                "selected_mutations": 0,
                "executed_mutations": 0,
                "baseline": None,
                "mutations": {},
                "errors": [msg],
            }

    chosen = [
        (i, bug)
        for i, bug in enumerate(contract["mutations"])
        if not rule_filters or any(text in bug["caught_by"] for text in rule_filters)
    ]
    if not chosen:
        msg = "no mutations selected"
        print(msg, file=sys.stderr)
        return False, {
            "selected_mutations": 0,
            "executed_mutations": 0,
            "baseline": None,
            "mutations": {},
            "errors": [msg],
        }

    # Exact deduplicated baseline: never widen via substring matching.
    baseline_names = list(dict.fromkeys(bug["caught_by"] for _, bug in chosen))
    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.rule = []
    baseline_args.slow = True
    baseline_ok, baseline = prove(
        contract,
        baseline_args,
        exact_names=baseline_names,
        target_dir=args.target_dir / "mutations-baseline",
    )
    baseline_record = {
        "status": "passed" if baseline_ok else "failed",
        "selected_harnesses": len(baseline_names),
        "results": baseline,
    }
    if not baseline_ok:
        return False, {
            "selected_mutations": len(chosen),
            "executed_mutations": 0,
            "baseline": baseline_record,
            "mutations": {},
            "errors": ["baseline positive control failed"],
        }

    def one(item):
        index, bug = item
        env = {f"KANI_MUTATION_{k.upper()}": bug[k] for k in ("file", "from", "to")}
        code, output = kani(
            [bug["caught_by"]],
            args,
            args.target_dir / f"mutation-{index}",
            env,
            exact=True,
        )
        parsed, session = parse_session(output)
        verdict = parsed.get(bug["caught_by"], ("missing",))[0]
        complete = session["complete"]
        complete_ok = (
            complete is not None
            and complete["passed"] == 0
            and complete["failed"] == 1
            and complete["total"] == 1
        )
        if (
            code != 1
            or set(parsed) != {bug["caught_by"]}
            or session["errors"]
            or not complete_ok
        ):
            verdict = "tool error"
        # "failed" means a valid property counterexample, never an unwind/tool error.
        if verdict != "failed":
            print(output[-3000:], file=sys.stderr)
        return bug["bug"], "caught" if verdict == "failed" else f"missed ({verdict})"

    with ThreadPoolExecutor(args.jobs) as pool:
        pairs = list(pool.map(one, chosen))
    results = dict(pairs)
    for bug, verdict in results.items():
        print(f"{verdict:>10}  {bug}")
    errors = []
    if len(results) != len(chosen):
        errors.append("mutation result count mismatch")
    ok = (
        not errors
        and len(results) == len(chosen)
        and all(v == "caught" for v in results.values())
    )
    return ok, {
        "selected_mutations": len(chosen),
        "executed_mutations": len(pairs),
        "baseline": baseline_record,
        "mutations": results,
        "errors": errors,
    }


@contextmanager
def _target_lock(target_dir):
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / ".kani-runner.lock"
    handle = lock_path.open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _check_kani_version(required_version):
    proc = subprocess.run(
        ["cargo", "kani", "--version"],
        cwd=HERE,
        text=True,
        capture_output=True,
        env={"RUSTUP_TOOLCHAIN": "stable", **os.environ},
    )
    observed = proc.stdout.strip()
    if proc.returncode != 0 or not re.search(rf"\b{re.escape(required_version)}\b", observed):
        sys.exit(
            f"Kani {required_version} is required (see README.md); "
            f"found: {observed or 'none'} (exit {proc.returncode})"
        )
    return observed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rule", action="append", help="may be repeated; an empty value means every rule")
    parser.add_argument("--mutations", action="store_true")
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--jobs", type=_positive_int, default=4, help="proofs at once (each can use over 1 GiB)")
    parser.add_argument("--timeout", type=_positive_int, default=900, help="seconds per proof")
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
    args.target_dir = args.target_dir.resolve()

    contract = json.loads((HERE / "rules.json").read_text())
    kani_version = _check_kani_version(contract["kani"])
    validate_contract(contract, check_mutation_sources=True)
    drift = undeclared(contract)
    if drift:
        sys.exit(f"rules.json and src/*/proofs.rs disagree about: {sorted(drift)}")

    if args.watch:
        seen = None
        while True:
            watched = evidence_files()
            now = [(path, path.stat().st_mtime_ns) for path in watched]
            if now != seen:
                seen = now
                print(f"\n{time.strftime('%H:%M:%S')} checking", flush=True)
                contract = json.loads((HERE / "rules.json").read_text())
                validate_contract(contract, check_mutation_sources=True)
                prove(contract, args)
            time.sleep(1)

    report = {
        "status": "failed",
        "mode": "mutations" if args.mutations else "proofs",
        "kani_version": kani_version,
        "solver": args.solver,
        "timeout_seconds": args.timeout,
        "slow": bool(args.slow),
        "selected_count": 0,
        "executed_count": 0,
        "evidence_sha256": {},
        "errors": [],
        "results": {},
    }
    ok = False
    began = time.monotonic()
    try:
        with _target_lock(args.target_dir):
            pre_hashes = compute_evidence_sha256()
            report["evidence_sha256"] = pre_hashes
            ok, results = (mutate if args.mutations else prove)(contract, args)
            report["results"] = results
            if args.mutations:
                report["selected_count"] = results.get("selected_mutations", 0)
                report["executed_count"] = results.get("executed_mutations", 0)
                report["errors"].extend(results.get("errors", []))
            else:
                report["selected_count"] = len(results)
                report["executed_count"] = sum(
                    1 for verdict, _ in results.values() if verdict != "missing"
                )
            post_hashes = compute_evidence_sha256()
            if post_hashes != pre_hashes:
                ok = False
                report["errors"].append("evidence inputs changed during verification")
            if ok:
                report["status"] = "passed"
    except Exception as error:
        ok = False
        report["errors"].append(f"{type(error).__name__}: {error}")
        print(f"Kani runner error: {error}", file=sys.stderr)
    finally:
        print(
            f"{'PASSED' if ok else 'FAILED'}: {report['executed_count']}/{report['selected_count']} "
            f"checks in {time.monotonic() - began:.0f}s"
        )
        if args.output:
            _write_json_atomic(args.output, report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
