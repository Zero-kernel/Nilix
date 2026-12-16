#!/usr/bin/env python3
"""Nilix #68 (N4.6) reproducible PERF-BASELINE benchmark & regression gate.

Compiles `userspace/perf_baseline.c` into a static musl ELF binary, runs it
inside Nilix (KVM or TCG), parses all 8 `PERF-METRIC` measurements, optionally
runs the identical binary on host Linux (`--compare-host`), and checks each
metric against a checked-in baseline JSON (fail-closed on regressions above
`--threshold-pct`).

Exit codes:
  0 = all 8 metrics valid; within threshold unless --measure-only
  1 = REGRESSION or guest failure
  2 = BLOCKED (missing prerequisite)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
# Optional modern x86_64 hardware-acceleration profile (`--hw-features` /
# `kvm_4vcpu_hw`): enables the kernel's already-implemented Fixed 2-PCID KPTI
# (`+pcid,+invpcid`), hardware SHA-NI audit HMAC-SHA256 (`+ssse3,+sse4.1,+sha-ni`),
# and fast string copy (`+erms,+fsrm`) while preserving 100% of KPTI/SMAP/audit
# security invariants and keeping the default `kvm_4vcpu` (`qemu64`) profile intact.
HW_EXTRA_FEATURES = ",+pcid,+invpcid,+ssse3,+sse4.1,+sha-ni,+erms,+fsrm"
HW_REQUIRED_HOST_FLAGS: tuple[str, ...] = (
    "pcid",
    "invpcid",
    "ssse3",
    "sse4_1",
    "sha_ni",
    "erms",
    "fsrm",
)

METRIC_RE = re.compile(
    r"^PERF-METRIC\s+name=([a-z0-9_]+)\s+value=([0-9]+)\s+unit=([A-Za-z0-9_/]+)\s*$",
    re.MULTILINE,
)
PID1_EXIT_RE = re.compile(
    r"Process 1 (?:exited with code|terminated with exit code) (-?[0-9]+)\s*$",
    re.MULTILINE,
)
CLEANUP_RE = re.compile(r"CI-EXIT pid=1 code=(-?[0-9]+) stage=teardown-complete\s*$")
SETTLE_SECONDS = 2.0
STOP_SECONDS = 5.0


def guest_completed(text: str, *, final: bool = False) -> bool:
    """Require ordered, complete success/exit/teardown records before collection."""
    cut = text.rfind("\n") + 1
    if final and any(token in text[cut:] for token in ("CI-EXIT", "Process 1 ", "PERF-BASELINE-GUEST-OK")):
        raise RuntimeError("unterminated completion record")
    lines = text[:cut].splitlines()
    witnesses = [(i, CLEANUP_RE.search(line)) for i, line in enumerate(lines) if "CI-EXIT" in line]
    if not witnesses:
        return False
    if len(witnesses) != 1 or witnesses[0][1] is None or sum(line.count("CI-EXIT") for line in lines) != 1:
        raise RuntimeError("malformed or duplicate exit-cleanup witness")
    position, witness = witnesses[0]
    exits = [(i, PID1_EXIT_RE.search(line)) for i, line in enumerate(lines) if PID1_EXIT_RE.search(line)]
    success = [i for i, line in enumerate(lines) if line == "PERF-BASELINE-GUEST-OK"]
    if (witness[1] != "0" or len(exits) != 1 or exits[0][1][1] != "0"
            or len(success) != 1 or not success[0] < exits[0][0] < position):
        raise RuntimeError("exit-cleanup witness lacks ordered successful benchmark/PID 1 evidence")
    replay = [i for i, line in enumerate(lines) if line.startswith("TCP-REPLAY-OK")]
    if (len(replay) != 1 or lines[replay[0]] != "TCP-REPLAY-OK rounds=12 bytes=6291456"
            or replay[0] >= success[0]):
        raise RuntimeError("missing, malformed or out-of-order TCP replay witness")
    return True


FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b|^BB-ERROR ",
    re.MULTILINE,
)

# Direction per metric: "lower" (latency) or "higher" (throughput).
METRIC_SPECS: dict[str, tuple[str, str]] = {
    "syscall_getpid_ns": ("lower", "ns"),
    "ctx_switch_pipe_ns": ("lower", "ns"),
    "page_fault_anon_ns": ("lower", "ns"),
    "mmap_alloc_ops_sec": ("higher", "ops/s"),
    "vfs_open_close_ops_sec": ("higher", "ops/s"),
    "epoll_pipe_ns": ("lower", "ns"),
    "unix_stream_mbps": ("higher", "Mbps"),
    "tcp_loopback_mbps": ("higher", "Mbps"),
    "wakeup_saturated_ns": ("lower", "ns"),
    "ext3_fdatasync_us": ("lower", "us"),
}

GUEST_RUN_SH = """#!/mnt/test/bin/busybox sh
set -eu
/mnt/test/bin/perf_baseline
"""


@dataclass(frozen=True)
class MetricComparison:
    name: str
    unit: str
    direction: str
    measured: int
    baseline: int
    regression_pct: float
    status: str  # "pass", "improved", "regression"


@dataclass(frozen=True)
class BaselineEval:
    ok: bool
    threshold_pct: float
    comparisons: tuple[MetricComparison, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "threshold_pct": self.threshold_pct,
            "comparisons": [asdict(c) for c in self.comparisons],
            "errors": list(self.errors),
        }


def parse_metrics(text: str) -> dict[str, tuple[int, str]]:
    found: dict[str, tuple[int, str]] = {}
    for line in text.splitlines():
        if "PERF-METRIC" not in line:
            continue
        m = METRIC_RE.fullmatch(line)
        if m is None:
            raise ValueError(f"malformed metric: {line}")
        name = m.group(1)
        if name not in METRIC_SPECS or name in found:
            raise ValueError(f"unknown or duplicate metric: {name}")
        found[name] = (int(m.group(2)), m.group(3))
    return found


def evaluate_metrics(
    measured: dict[str, int],
    baseline: dict[str, int],
    *,
    threshold_pct: float = 25.0,
) -> BaselineEval:
    """Compare measured metrics against baseline; fail-closed on missing or regressed metrics."""
    comparisons: list[MetricComparison] = []
    errors: list[str] = []

    if not math.isfinite(threshold_pct) or threshold_pct < 0:
        return BaselineEval(False, threshold_pct, (), ("threshold must be finite and non-negative",))

    for name, (direction, unit) in METRIC_SPECS.items():
        if name not in measured:
            errors.append(f"missing measured metric: {name}")
            continue
        val = measured[name]
        if type(val) is not int or val <= 0:
            errors.append(f"invalid positive-integer measurement for {name}: {val}")
            continue
        if name not in baseline or type(baseline[name]) is not int or baseline[name] <= 0:
            errors.append(f"missing or invalid baseline for {name}")
            continue
        base = baseline[name]
        if direction == "lower":
            # Positive regression_pct means slower (higher latency).
            reg_pct = ((val - base) / base) * 100.0
        else:
            # Positive regression_pct means slower (lower throughput).
            reg_pct = ((base - val) / base) * 100.0

        if reg_pct > threshold_pct:
            status = "regression"
            errors.append(
                f"regression on {name}: measured={val}{unit} vs baseline={base}{unit} "
                f"({reg_pct:+.1f}% > {threshold_pct:.1f}% limit)"
            )
        elif reg_pct < -threshold_pct:
            status = "improved"
        else:
            status = "pass"

        comparisons.append(
            MetricComparison(
                name=name,
                unit=unit,
                direction=direction,
                measured=val,
                baseline=base,
                regression_pct=round(reg_pct, 2),
                status=status,
            )
        )

    return BaselineEval(
        ok=len(errors) == 0,
        threshold_pct=threshold_pct,
        comparisons=tuple(comparisons),
        errors=tuple(errors),
    )


def compile_benchmark(src: Path, out_bin: Path) -> None:
    if not shutil.which("musl-gcc"):
        raise RuntimeError("musl-gcc not found in PATH")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "musl-gcc",
            "-std=c11",
            "-static",
            "-no-pie",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(out_bin),
            str(src),
        ],
        check=True,
    )


def stage_perf_disk(disk_path: Path, busybox_bin: Path, bench_bin: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="nilix-perf-stage-") as td:
        tmp = Path(td)
        tmp_img = tmp / "perf.img"
        with tmp_img.open("wb") as fp:
            fp.truncate(32 * 1024 * 1024)
        subprocess.run(
            ["mkfs.ext3", "-q", "-F", "-b", "4096", "-I", "256", "-J", "size=4", "-L", "nilix-pf", str(tmp_img)],
            check=True,
        )
        run_sh = tmp / "verify_persist.sh"
        run_sh.write_text(GUEST_RUN_SH, encoding="utf-8")
        flag = tmp / "boot2.flag"
        flag.write_text("1\n", encoding="utf-8")

        cmds = [
            "mkdir /test",
            "mkdir /test/bin",
            f"write {busybox_bin} /test/bin/busybox",
            "set_inode_field /test/bin/busybox mode 0100755",
            f"write {bench_bin} /test/bin/perf_baseline",
            "set_inode_field /test/bin/perf_baseline mode 0100755",
            f"write {run_sh} /test/verify_persist.sh",
            "set_inode_field /test/verify_persist.sh mode 0100755",
            f"write {flag} /test/boot2.flag",
            "set_inode_field /test/boot2.flag mode 0100644",
        ]
        cmd_file = tmp / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(
            ["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        shutil.move(str(tmp_img), str(disk_path))


def find_ovmf() -> Path:
    env = os.environ.get("OVMF_PATH")
    if env and Path(env).is_file():
        return Path(env)
    for cand in (
        "/usr/share/edk2/ovmf/OVMF_CODE.fd",
        "/usr/share/OVMF/OVMF_CODE.fd",
        "/usr/share/ovmf/OVMF.fd",
        "/usr/share/qemu/OVMF.fd",
    ):
        if Path(cand).is_file():
            return Path(cand)
    raise RuntimeError("OVMF firmware not found; set OVMF_PATH")


def check_host_hw_features(cpuinfo_text: str | None = None) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed check that host Linux exposes all flags required by `--hw-features`."""
    if cpuinfo_text is None:
        cpuinfo_path = Path("/proc/cpuinfo")
        if not cpuinfo_path.is_file():
            return False, HW_REQUIRED_HOST_FLAGS
        cpuinfo_text = cpuinfo_path.read_text(encoding="utf-8", errors="replace")
    host_flags: set[str] = set()
    for line in cpuinfo_text.splitlines():
        if line.startswith("flags"):
            _, _, rhs = line.partition(":")
            host_flags.update(rhs.split())
            break
    missing = tuple(f for f in HW_REQUIRED_HOST_FLAGS if f not in host_flags)
    return (len(missing) == 0), missing


def resolve_cpu_model(*, hw_features: bool) -> str:
    return (CPU_MODEL + HW_EXTRA_FEATURES) if hw_features else CPU_MODEL


def resolve_profile_key(*, accel: str, cpus: int, hw_features: bool) -> str:
    suffix = "_hw" if hw_features else ""
    return f"{accel}_{cpus}vcpu{suffix}"


def run_guest_benchmark(
    esp: Path,
    disk: Path,
    ovmf: Path,
    *,
    cpus: int,
    mem: str,
    accel: str,
    timeout: int,
    cpu_model: str = CPU_MODEL,
    serial_out: Path | None = None,
) -> str:
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    cmd = [
        qemu,
        "-bios",
        str(ovmf),
        "-drive",
        f"format=raw,file=fat:{esp},snapshot=on",
        "-drive",
        f"if=none,file={disk},format=raw,id=vdisk0,cache=writeback",
        "-device",
        "virtio-blk-pci,drive=vdisk0,logical_block_size=512,physical_block_size=512",
        "-m",
        mem,
        "-smp",
        str(cpus),
        "-vga",
        "std",
        "-no-reboot",
        "-no-shutdown",
        "-cpu",
        cpu_model,
        "-netdev",
        "user,id=net0,restrict=on,ipv6=off",
        "-device",
        "virtio-net-pci,netdev=net0,romfile=",
        "-display",
        "none",
        "-monitor",
        "none",
        "-serial",
        "stdio",
    ]
    if accel == "kvm":
        cmd.extend(["-accel", "kvm"])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    buf = ""
    deadline = time.monotonic() + timeout
    completed_at = None
    observed_tail = False
    forced_kill = False
    try:
        while time.monotonic() < deadline:
            if FATAL_RE.search(buf):
                evidence = [line for line in buf.splitlines()
                            if FATAL_RE.search(line) or "PERF-ERROR" in line]
                raise RuntimeError("fatal kernel panic or BB-ERROR observed during perf baseline: "
                                   + " | ".join(evidence[-8:]))
            if proc.poll() is not None:
                raise RuntimeError("QEMU exited before controlled collection")
            if guest_completed(buf):
                if completed_at is None:
                    completed_at = time.monotonic()
                if time.monotonic() - completed_at >= SETTLE_SECONDS:
                    observed_tail = True
                    break
            rlist, _, _ = select.select([fd], [], [], min(0.1, max(0.0, deadline - time.monotonic())))
            if rlist:
                try:
                    chunk = os.read(fd, 8192)
                    if chunk:
                        buf += chunk.decode("utf-8", errors="replace")
                except BlockingIOError:
                    pass
        else:
            raise RuntimeError(f"timed out after {timeout}s waiting for exit cleanup and tail observation")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=STOP_SECONDS)
            except subprocess.TimeoutExpired:
                forced_kill = True
                proc.kill()
                proc.wait(timeout=STOP_SECONDS)
        # Preserve buffered startup errors and the final serial tail even if
        # QEMU exits before the next select iteration.
        while True:
            try:
                chunk = os.read(fd, 8192)
            except BlockingIOError:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", errors="replace")
        proc.stdout.close()
        if proc.stdin is not None:
            proc.stdin.close()
        if serial_out is not None:
            serial_out.parent.mkdir(parents=True, exist_ok=True)
            serial_out.write_text(buf, encoding="utf-8")

    if FATAL_RE.search(buf):
        raise RuntimeError("fatal kernel panic or BB-ERROR observed")
    if (forced_kill or proc.returncode not in (0, -signal.SIGTERM)
            or not observed_tail or not guest_completed(buf, final=True)):
        raise RuntimeError("incomplete exit cleanup, tail observation or QEMU termination")
    return buf


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Nilix #68 PERF-BASELINE runner & regression gate")
    parser.add_argument("--esp", type=Path, default=root / "esp-busybox")
    parser.add_argument("--busybox", type=Path, default=root / "target/conformance/build/busybox/busybox")
    parser.add_argument("--src", type=Path, default=root / "userspace/perf_baseline.c")
    parser.add_argument("--baseline", type=Path, default=root / "scripts/gates/performance/baseline.json")
    parser.add_argument("--write-baseline", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--mem", default="512M")
    parser.add_argument("--accel", choices=("kvm", "tcg"), default="kvm")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--threshold-pct", type=float, default=35.0)
    parser.add_argument("--compare-host", action="store_true")
    parser.add_argument(
        "--measure-only", action="store_true",
        help="Validate and record measurements without comparing cross-machine baselines (shared CI)",
    )
    parser.add_argument(
        "--hw-features",
        action="store_true",
        help="Enable PCID/INVPCID KPTI, SHA-NI audit, and ERMS/FSRM (selects *_hw baseline profile)",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.threshold_pct) or args.threshold_pct < 0:
        parser.error("--threshold-pct must be finite and non-negative")

    if not args.esp.is_dir() or not (args.esp / "kernel.elf").is_file():
        print(f"PERF-BASELINE BLOCKED: missing {args.esp / 'kernel.elf'}", file=sys.stderr)
        return 2
    if not args.busybox.is_file():
        print(f"PERF-BASELINE BLOCKED: missing {args.busybox}", file=sys.stderr)
        return 2
    if args.hw_features:
        if args.accel != "kvm":
            print("PERF-BASELINE BLOCKED: --hw-features requires --accel kvm", file=sys.stderr)
            return 2
        ok, missing = check_host_hw_features()
        if not ok:
            print(
                f"PERF-BASELINE BLOCKED: host CPU missing required flags for --hw-features: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 2

    profile_key = resolve_profile_key(accel=args.accel, cpus=args.cpus, hw_features=args.hw_features)
    baseline_metrics = None
    if not args.measure_only:
        try:
            base_doc = json.loads(args.baseline.read_text(encoding="utf-8"))
            profile = base_doc["profiles"][profile_key]
            if profile["mem"] != args.mem or profile["accel"] != args.accel or profile["cpus"] != args.cpus:
                raise ValueError("baseline configuration does not match this run")
            baseline_metrics = profile["metrics"]
            if not isinstance(baseline_metrics, dict):
                raise ValueError("invalid baseline metrics")
            if not evaluate_metrics(baseline_metrics, baseline_metrics).ok:
                raise ValueError("incomplete or invalid baseline metrics")
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"PERF-BASELINE BLOCKED: {error}; use --measure-only to collect a new profile", file=sys.stderr)
            return 2

    cpu_model = resolve_cpu_model(hw_features=args.hw_features)
    ovmf = find_ovmf()

    with tempfile.TemporaryDirectory(prefix="nilix-perf-baseline-") as td:
        run_dir = Path(td)
        bench_bin = run_dir / "perf_baseline"
        disk = run_dir / "perf-disk.img"
        compile_benchmark(args.src, bench_bin)
        stage_perf_disk(disk, args.busybox, bench_bin)

        serial = run_guest_benchmark(
            args.esp,
            disk,
            ovmf,
            cpus=args.cpus,
            mem=args.mem,
            accel=args.accel,
            timeout=args.timeout,
            cpu_model=cpu_model,
            serial_out=args.out.with_suffix(".serial.log") if args.out else None,
        )
        try:
            parsed = parse_metrics(serial)
        except ValueError as error:
            print(f"PERF-BASELINE FAIL: {error}", file=sys.stderr)
            return 1
        measured = {k: v[0] for k, v in parsed.items()}

        host_measured: dict[str, int] | None = None
        if args.compare_host:
            res = subprocess.run([str(bench_bin)], capture_output=True, text=True, check=True, timeout=60)
            host_parsed = parse_metrics(res.stdout)
            host_measured = {k: v[0] for k, v in host_parsed.items()}

    receipt: dict[str, Any] = {
        "schema": "nilix.perf_baseline.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile_key,
        "accel": args.accel,
        "cpus": args.cpus,
        "mem": args.mem,
        "cpu_model": cpu_model,
        "host_arch": platform.machine(),
        "host_kernel": platform.release(),
        "host_cpu_count": os.cpu_count(),
        "mode": "measurement" if args.measure_only else "regression",
        "metrics": measured,
    }
    if host_measured is not None:
        receipt["host_linux_metrics"] = host_measured

    # Self-comparison validates completeness and positivity in measurement mode;
    # it is not recorded as a successful regression comparison.
    validation = evaluate_metrics(measured, measured)
    errors = list(validation.errors)
    for name, (_, unit) in METRIC_SPECS.items():
        if name in parsed and parsed[name][1] != unit:
            errors.append(f"invalid unit for {name}: {parsed[name][1]} (expected {unit})")
    eval_result = None
    if baseline_metrics is not None:
        eval_result = evaluate_metrics(measured, baseline_metrics, threshold_pct=args.threshold_pct)
        receipt["evaluation"] = eval_result.to_dict()
    receipt["measurement_errors"] = errors

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Human-readable summary table.
    print(f"=== Nilix PERF-BASELINE ({profile_key}) ===")
    for name, (direction, unit) in METRIC_SPECS.items():
        val = measured.get(name)
        line = f"  {name:<26s}: {val if val is not None else 'MISSING':>10} {unit:<6s}"
        if host_measured and name in host_measured:
            hval = host_measured[name]
            ratio = (hval / val) if (direction == "lower" and val) else ((val / hval) if (val and hval) else 0.0)
            line += f" | host={hval:>10} {unit:<6s} ({ratio:5.2f}x)"
        if eval_result:
            for c in eval_result.comparisons:
                if c.name == name:
                    line += f" | base={c.baseline} ({c.regression_pct:+.1f}% {c.status})"
        print(line)

    if errors:
        for error in errors:
            print(f"PERF-BASELINE FAIL: {error}", file=sys.stderr)
        return 1

    if eval_result is not None and not eval_result.ok:
        for err in eval_result.errors:
            print(f"PERF-BASELINE REGRESSION: {err}", file=sys.stderr)
        return 1

    if args.write_baseline is not None:
        doc: dict[str, Any] = {}
        if args.write_baseline.is_file():
            doc = json.loads(args.write_baseline.read_text(encoding="utf-8"))
        doc.setdefault("schema", "nilix.perf_baseline.v1")
        entry: dict[str, Any] = {
            "accel": args.accel,
            "cpus": args.cpus,
            "mem": args.mem,
            "metrics": measured,
        }
        if args.hw_features:
            entry["hw_features"] = [f.lstrip("+") for f in HW_EXTRA_FEATURES.split(",") if f]
        doc.setdefault("profiles", {})[profile_key] = entry
        args.write_baseline.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"PERF-BASELINE WROTE profile={profile_key} to {args.write_baseline}")

    verdict = "MEASURED" if args.measure_only else "OK"
    print(f"PERF-BASELINE {verdict} profile={profile_key} metrics={len(measured)}/{len(METRIC_SPECS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
