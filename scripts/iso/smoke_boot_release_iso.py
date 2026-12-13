#!/usr/bin/env python3
"""Smoke-boot a built Nilix Release ISO artifact under QEMU UEFI.

Unlike `iso_live_gate.py`, which rebuilds a temporary ISO with an injected
verification boot script and `timeout 0`, this script boots the exact unmodified
release ISO artifact (with its default 3-second UEFI menu and no boot script)
and verifies:
  1. The UEFI boot menu auto-boots the default Live entry into kernel + initramfs
  2. PID 1 (`nilix-init`) initializes services and emits `NILIX-INIT-READY`
  3. The default interactive shell (`nilix-sh`) responds on the serial console,
     `nilixctl ping` succeeds, and `nilixctl sysinfo` reports the expected release
     version from `/etc/os-release`
  4. Zero kernel panics or fatal faults occur during boot or interactive use.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import sys
import time

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"

FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b",
    re.MULTILINE,
)


def find_ovmf() -> Path:
    env = os.environ.get("OVMF_PATH")
    if env and Path(env).is_file():
        return Path(env)
    for candidate in (
        "/usr/share/OVMF/OVMF_CODE.fd",
        "/usr/share/OVMF/OVMF_CODE_4M.fd",
        "/usr/share/edk2/ovmf/OVMF_CODE.fd",
        "/usr/share/qemu/OVMF.fd",
    ):
        p = Path(candidate)
        if p.is_file():
            return p
    raise FileNotFoundError("OVMF firmware not found (set OVMF_PATH)")


def choose_accel(requested: str) -> str:
    if requested != "auto":
        return requested
    if os.path.exists("/dev/kvm") and os.access("/dev/kvm", os.R_OK | os.W_OK):
        return "kvm"
    return "tcg"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-boot an unmodified Nilix Release ISO under QEMU UEFI"
    )
    parser.add_argument("--iso", type=Path, required=True, help="Path to built release ISO")
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Expected Nilix OS release version reported by nilixctl sysinfo",
    )
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", type=str, default="512M")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if not args.iso.is_file():
        print(f"ERROR: ISO not found: {args.iso}", file=sys.stderr)
        return 2

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)
    cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if accel == "kvm" else "")

    cmd = [
        qemu,
        "-machine",
        "q35",
        "-accel",
        accel,
        "-cpu",
        cpu_arg,
        "-smp",
        str(args.cpus),
        "-m",
        args.mem,
        "-display",
        "none",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-no-reboot",
        "-drive",
        f"if=pflash,format=raw,readonly=on,file={ovmf}",
        "-cdrom",
        str(args.iso),
        "-netdev",
        "user,id=net0",
        "-device",
        "virtio-net-pci,netdev=net0",
    ]

    print(
        f"[release-iso-smoke] booting {args.iso.name} "
        f"({accel}, {args.cpus} vCPU, {args.mem}, default 3s UEFI menu)..."
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None

    chunks: list[bytes] = []
    stdout_fd = proc.stdout.fileno()
    stdin_fd = proc.stdin.fileno()
    probe_cmd = (
        b"A=RELEASE-ISO; echo ${A}-SHELL-OK && nilixctl ping && nilixctl sysinfo && echo ${A}-PROBE-DONE\n"
    )

    try:
        sel = selectors.DefaultSelector()
        sel.register(stdout_fd, selectors.EVENT_READ)
        deadline = time.monotonic() + args.timeout
        grace_deadline: float | None = None
        ready_at: float | None = None
        probes_sent = 0
        last_probe_at = 0.0
        log_buf = ""

        while True:
            now = time.monotonic()
            stop_at = min(deadline, grace_deadline) if grace_deadline is not None else deadline
            if now >= stop_at:
                break

            if ready_at is not None and grace_deadline is None:
                shell_ready = (
                    "launched interactive shell" in log_buf
                    or "nilix# " in log_buf
                    or (now - ready_at) >= 1.5
                )
                if shell_ready and probes_sent == 0:
                    try:
                        os.write(stdin_fd, probe_cmd)
                    except OSError:
                        pass
                    probes_sent = 1
                    last_probe_at = now
                elif (
                    probes_sent == 1
                    and "RELEASE-ISO-PROBE-DONE" not in log_buf
                    and (now - last_probe_at) >= 6.0
                ):
                    try:
                        os.write(stdin_fd, probe_cmd)
                    except OSError:
                        pass
                    probes_sent = 2
                    last_probe_at = now

            remaining = max(0.02, min(0.25, stop_at - now))
            events = sel.select(timeout=remaining)
            if events:
                data = os.read(stdout_fd, 4096)
                if not data:
                    break
                chunks.append(data)
                log_buf += data.decode("utf-8", errors="replace")
                if ready_at is None and "NILIX-INIT-READY" in log_buf:
                    ready_at = time.monotonic()
                if (
                    grace_deadline is None
                    and "RELEASE-ISO-SHELL-OK" in log_buf
                    and "RELEASE-ISO-PROBE-DONE" in log_buf
                ):
                    # Brief grace period to surface any late fault after command completion.
                    grace_deadline = time.monotonic() + 0.35
            elif proc.poll() is not None:
                while True:
                    rest = os.read(stdout_fd, 4096)
                    if not rest:
                        break
                    chunks.append(rest)
                break
        sel.close()
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    log = b"".join(chunks).decode("utf-8", errors="replace")
    required = [
        "Extracted initramfs",
        "NILIX-INIT-READY",
        "RELEASE-ISO-SHELL-OK",
        "PONG",
        "RELEASE-ISO-PROBE-DONE",
    ]
    if args.version:
        required.append(f"Distro: Nilix OS {args.version}")

    missing = [m for m in required if m not in log]
    fatal = FATAL_RE.search(log)

    if fatal or missing:
        print("=== [release-iso-smoke] FAILED — Serial Output ===", file=sys.stderr)
        print(log[-8000:], file=sys.stderr)
        if fatal:
            print(f"FATAL pattern matched: {fatal.group(0)!r}", file=sys.stderr)
        if missing:
            print(f"Missing markers: {missing}", file=sys.stderr)
        return 1

    print(
        f"[release-iso-smoke] PASS: {args.iso.name} auto-booted 3s UEFI menu -> "
        "NILIX-INIT-READY -> interactive nilix-sh + nilixctl verified!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
