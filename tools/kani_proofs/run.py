#!/usr/bin/env python3
"""Run the Kani proofs and check that none is missing, failed or timed out.

    run.py                      every rule, without the cases listed as slow
    run.py --slow               the slow cases too
    run.py --rule delegation    only the rules whose name contains the text
    run.py --mutations          plant each known bug; a proof must catch it
    run.py --watch              rerun when a proven source file changes
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[1] / "kernel"
SOURCES = [KERNEL / "cap/lib.rs", KERNEL / "cap/types.rs", KERNEL / "seccomp/types.rs",
           KERNEL / "kernel_core/ebpf.rs",
           *sorted(HERE.glob("src/**/*.rs"))]
RESULT = re.compile(r"^(?:Thread \d+: )?Checking harness (\S+?)\.\.\.$")


def harnesses(rules, only=()):
    names = []
    for module, group in rules.items():
        for rule, cases in group.items():
            names += [f"{module}::{rule}::{case}" for case in cases] or [f"{module}::{rule}"]
    return [name for name in names if not only or any(text in name for text in only)]


def path_of(name):
    """`cap::rule::case` as Kani names it: the harnesses live in `cap::proofs`."""
    return name.replace("::", "::proofs::", 1)


def parse(output):
    """Require one terminal verdict; incomplete/duplicate output fails closed."""
    results, current = {}, {}
    thread = "0"
    for raw in output.splitlines():
        prefix = re.match(r"^Thread (\d+): ?(.*)$", raw)
        if prefix:
            thread, line = prefix.groups()
        else:
            line = raw
        started = re.match(r"^Checking harness (\S+?)\.\.\.$", line)
        if started:
            name = started.group(1).replace("::proofs::", "::", 1)
            current[thread] = name
            if name in results:
                results[name]["invalid"] = True
            else:
                results[name] = dict(terminal=None, failed=False, empty=False,
                                     invalid=False, timeout=False, seconds=None)
            continue
        name = current.get(thread)
        if name is None:
            continue
        row = results[name]
        if line.startswith("VERIFICATION:- "):
            if row["terminal"] is not None:
                row["invalid"] = True
            row["terminal"] = line.removeprefix("VERIFICATION:- ").strip()
        elif line.startswith("Failed Checks:"):
            row["failed"] = True
        elif covers := re.match(r"^ \*\* (\d+) of (\d+) cover properties satisfied", line):
            row["empty"] |= covers.group(1) != covers.group(2)
        elif line.startswith("CBMC timed out"):
            row["timeout"] = True
        elif line.startswith("Verification Time: "):
            try:
                row["seconds"] = round(float(line.split()[2].rstrip("s")), 1)
            except (ValueError, IndexError):
                row["invalid"] = True
    verdicts = {}
    for name, row in results.items():
        verdict = "tool error"
        if not row["invalid"]:
            if row["timeout"]:
                verdict = "timed out"
            elif row["terminal"] == "SUCCESSFUL" and not row["failed"]:
                verdict = "vacuous" if row["empty"] else "proven"
            elif row["terminal"] == "FAILED" and row["failed"]:
                verdict = "failed"
            elif row["terminal"] is None:
                verdict = "no result"
        verdicts[name] = (verdict, row["seconds"])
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


def kani(wanted, args, target, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KANI_MUTATION_")}
    env.update(extra_env or {})
    command = ["cargo", "kani", "--target-dir", str(target), "-Z", "unstable-options",
               "--harness-timeout", f"{args.timeout}s", "--output-format", "terse"]
    if args.solver:
        command += ["--solver", args.solver]
    command += ["--exact"] if extra_env else ["-j", str(args.jobs)]
    for name in wanted:
        command += ["--harness", path_of(name)]
    # Follow constants through heap objects of up to this many bytes. With the
    # default of 64, a table loses its known shape and proofs explode in size.
    command += ["--cbmc-args", "--max-field-sensitivity-array-size", "1024"]
    # The kernel toolchain file must not override the one Kani brings.
    env.setdefault("RUSTUP_TOOLCHAIN", "stable")
    done = subprocess.run(command, cwd=HERE, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    target.mkdir(parents=True, exist_ok=True)
    (target / "output.log").write_text(done.stdout)
    return done.returncode, done.stdout


def prove(contract, args):
    names = harnesses(contract["rules"], args.rule)
    unknown = set(contract["slow"]) - set(harnesses(contract["rules"]))
    if unknown:
        sys.exit(f"rules.json lists unknown slow cases: {sorted(unknown)}")
    if not args.slow:
        skipped = [name for name in names if name in contract["slow"]]
        names = [name for name in names if name not in skipped]
        for name in skipped:
            print(f"{'skipped':>10}       -  {name} (slow; use --slow)")
    if not names:
        sys.exit(f"no rule matches {args.rule!r}")
    code, output = kani(filters(contract, names), args, args.target_dir)
    results = parse(output)
    unlisted = sorted(set(results) - set(harnesses(contract["rules"])))
    for name in names:
        verdict, seconds = results.get(name, ("missing", None))
        print(f"{verdict:>10}  {seconds if seconds is not None else '-':>6}  {name}")
    for name in unlisted:
        print(f"{'unlisted':>10}       -  {name} (add it to rules.json)")
    bad = [n for n in names if results.get(n, ("missing",))[0] != "proven"] + unlisted
    if bad or code:
        print(output[-6000:], file=sys.stderr)
    return not bad and code == 0, {n: results.get(n, ("missing", None)) for n in names}


def undeclared(contract):
    """Rules that only the source or only rules.json names. `prove` compares the cases."""
    drift = set()
    for module, group in contract["rules"].items():
        source = (HERE / f"src/{module}/proofs.rs").read_text()
        plain = re.findall(r"^#\[kani::proof\]\n(?:#\[[^\n]*\n)*fn (\w+)\(\)", source, re.M)
        split = re.findall(r"^(?:prove_for_\w+!\(|mod )(\w+)", source, re.M)
        drift |= {f"{module}::{rule}" for rule in {*plain, *split} ^ set(group)}
    return drift


def mutate(contract, args):
    # A mutation is meaningful only when the unchanged contract passes first.
    chosen = [(i, bug) for i, bug in enumerate(contract["mutations"])
              if not args.rule or any(text in bug["caught_by"] for text in args.rule)]
    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.rule = [bug["caught_by"] for _, bug in chosen]
    baseline_args.slow = True  # every selected mutation needs its positive control
    if not chosen:
        return False, {}
    baseline_ok, baseline = prove(contract, baseline_args)
    if not baseline_ok:
        return False, {"baseline": baseline}

    def one(item):
        index, bug = item
        env = {f"KANI_MUTATION_{k.upper()}": bug[k] for k in ("file", "from", "to")}
        code, output = kani([bug["caught_by"]], args, args.target_dir / f"mutation-{index}", env)
        parsed = parse(output)
        verdict = parsed.get(bug["caught_by"], ("missing",))[0]
        if code != 1 or set(parsed) != {bug["caught_by"]}:
            verdict = "tool error"
        # "failed" means a counterexample. A timeout or build error is not a catch.
        if verdict != "failed":
            print(output[-3000:], file=sys.stderr)
        return bug["bug"], "caught" if verdict == "failed" else f"missed ({verdict})"
    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(one, chosen))
    for bug, verdict in results.items():
        print(f"{verdict:>10}  {bug}")
    return bool(results) and all(v == "caught" for v in results.values()), results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rule", action="append", help="may be repeated; an empty value means every rule")
    parser.add_argument("--mutations", action="store_true")
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--jobs", type=int, default=4, help="proofs at once (each can use over 1 GiB)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per proof")
    parser.add_argument("--solver", default="minisat", help="SAT solver (default: %(default)s, by far the fastest here)")
    parser.add_argument("--target-dir", type=Path, default=HERE / "target")
    parser.add_argument("--output", type=Path, help="write a JSON report")
    args = parser.parse_args()
    args.target_dir = args.target_dir.resolve()
    args.rule = [text for text in args.rule or [] if text]
    contract = json.loads((HERE / "rules.json").read_text())

    version = subprocess.run(["cargo", "kani", "--version"], cwd=HERE, text=True, capture_output=True,
                             env={"RUSTUP_TOOLCHAIN": "stable", **os.environ}).stdout
    if contract["kani"] not in version:
        sys.exit(f"Kani {contract['kani']} is required (see README.md); found: {version.strip() or 'none'}")
    drift = undeclared(contract)
    if drift:
        sys.exit(f"rules.json and src/*/proofs.rs disagree about: {sorted(drift)}")
    if args.watch:
        seen = None
        while True:
            now = [path.stat().st_mtime for path in SOURCES]
            if now != seen:
                seen = now
                print(f"\n{time.strftime('%H:%M:%S')} checking", flush=True)
                prove(contract, args)
            time.sleep(1)
    began = time.monotonic()
    ok, results = (mutate if args.mutations else prove)(contract, args)
    print(f"{'PASSED' if ok else 'FAILED'}: {len(results)} checks in {time.monotonic() - began:.0f}s")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"status": "passed" if ok else "failed",
                                           "mode": "mutations" if args.mutations else "proofs",
                                           "evidence_sha256": {
                                               str(p.relative_to(HERE.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in [*SOURCES, HERE / "rules.json", HERE / "build.rs", Path(__file__)]
                                           },
                                           "results": results}, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
