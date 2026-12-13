#!/usr/bin/env python3
"""Nilix UEFI Live ISO End-to-End QEMU Verification Gate.

Builds a standalone UEFI-bootable Live ISO (`efiboot.img` + `\\loader\\nilix.cfg`
+ `\\kernel.elf` + `\\initramfs.cpio`) and boots QEMU using ONLY `-cdrom <iso>`
(no host FAT directory drive, no pre-formatted Ext3 hard disk).

Verifies live on Nilix Ring-3 from El Torito UEFI CD-ROM boot:
  1. UEFI bootloader opens its own boot volume via `get_image_file_system`,
     parses `\\loader\\nilix.cfg`, loads `\\kernel.elf` and `\\initramfs.cpio`
  2. Kernel unpacks `initramfs.cpio` into writable rootfs (`/`) and exports
     the real boot command line via `/proc/cmdline`
  3. PID 1 (`nilix-init`) boots directly from `/` without `/mnt`
  4. `nilixctl`, `nilix-net`, `nilix-sh`, dynamic musl C binary, and `nilix-run`
     OCI container all run cleanly inside the Live RAM environment
  5. `/boot/BOOTX64.EFI` and `/boot/kernel.elf` are staged for installation
  6. Clean teardown with PID 1 exit code 0 and zero kernel panics.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/iso"))
import build_live_iso  # noqa: E402

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"

FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b",
    re.MULTILINE,
)
PID1_EXIT_RE = re.compile(
    r"Process 1 (?:exited with code|terminated with exit code) (-?[0-9]+)\s*$",
    re.MULTILINE,
)
LO_UP_RE = re.compile(r"^lo\s+UP,RUNNING\s+addr=127\.0\.0\.1\b", re.MULTILINE)
ETH0_UP_RE = re.compile(r"^eth0\s+UP,RUNNING\s+addr=10\.0\.2\.15\b", re.MULTILINE)

LIVE_VERIFY_SCRIPT = """#!/usr/bin/nilix-sh
set -e

echo "=== [LIVE-1/5] /proc/cmdline & live rootfs check ==="
read CMDLINE_VAL < /proc/cmdline
echo "LIVE-CMDLINE: $CMDLINE_VAL"
test -f /boot/BOOTX64.EFI
test -f /boot/kernel.elf
test -f /etc/os-release
echo "LIVE-ROOTFS-OK"

echo "=== [LIVE-2/5] nilixctl AF_UNIX IPC & service supervision ==="
nilixctl ping
nilixctl list
nilixctl status heartbeat
nilixctl sysinfo
echo "LIVE-INIT-IPC-OK"

echo "=== [LIVE-3/5] nilix-net interface verification ==="
nilix-net status
echo "LIVE-NET-OK"

echo "=== [LIVE-4/5] dynamic musl C binary ==="
musl-dyn-hello live-iso
echo "LIVE-DYN-C-OK"

echo "=== [LIVE-5/5] nilix-run OCI container on live initramfs ==="
nilix-run run --bundle /opt/oci-demo live-ctr
echo "LIVE-OCI-OK"
echo "LIVE-ISO-GATE-SCRIPT-OK"
"""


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
    parser = argparse.ArgumentParser(description="Nilix UEFI Live ISO QEMU gate")
    parser.add_argument("--esp", type=Path, default=ROOT / "esp")
    parser.add_argument("--dist", type=Path, default=None)
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", type=str, default="512M")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)

    with tempfile.TemporaryDirectory(prefix="nilix-live-gate-") as td:
        td_path = Path(td)
        script_path = td_path / "live-verify.sh"
        script_path.write_text(LIVE_VERIFY_SCRIPT, encoding="utf-8")
        os.chmod(script_path, 0o755)

        iso_path = td_path / "nilix-live-gate.iso"
        dist_dir = args.dist if args.dist is not None else (ROOT / "target/userspace-dist")
        info = build_live_iso.build_live_iso(
            esp_dir=args.esp,
            out_iso=iso_path,
            dist_dir=dist_dir,
            boot_script=script_path,
            timeout_secs=0,
            extra_cmdline="nilix.live_gate=1",
            volume_id="NILIX_LIVE",
            reuse_prebuilt_dist=args.dist is not None,
        )
        print(
            f"[iso-live-gate] built ISO ({info['iso_bytes'] / (1024 * 1024):.1f} MiB, "
            f"initramfs={info['initramfs_bytes'] / (1024 * 1024):.2f} MiB)"
        )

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
            str(iso_path),
            "-netdev",
            "user,id=net0",
            "-device",
            "virtio-net-pci,netdev=net0",
        ]

        print(f"[iso-live-gate] booting QEMU ({accel}, {args.cpus} vCPU, {args.mem}) from -cdrom only...")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        chunks: list[bytes] = []
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        try:
            import selectors
            import time

            sel = selectors.DefaultSelector()
            sel.register(fd, selectors.EVENT_READ)
            deadline = time.monotonic() + args.timeout
            grace_deadline: float | None = None
            acc = b""
            while True:
                now = time.monotonic()
                stop_at = min(deadline, grace_deadline) if grace_deadline is not None else deadline
                if now >= stop_at:
                    break
                remaining = max(0.02, min(0.5, stop_at - now))
                events = sel.select(timeout=remaining)
                if events:
                    data = os.read(fd, 4096)
                    if not data:
                        break
                    chunks.append(data)
                    acc = (acc[-1024:] + data) if len(acc) > 1024 else (acc + data)
                    if grace_deadline is None and re.search(rb"CI-EXIT pid=1 [^\r\n]*\n", acc):
                        # Keep reading briefly after CI-EXIT to catch any late shutdown fault/panic.
                        grace_deadline = time.monotonic() + 0.35
                elif proc.poll() is not None:
                    while True:
                        rest = os.read(fd, 4096)
                        if not rest:
                            break
                        chunks.append(rest)
                    break
            sel.close()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

        log = b"".join(chunks).decode("utf-8", errors="replace")
        cmdline_match = re.search(r"^LIVE-CMDLINE:\s*(.+?)\r?$", log, re.MULTILINE)
        cmdline_tokens = set(cmdline_match.group(1).split()) if cmdline_match else set()
        cmdline_ok = {"root=live", "nilix.live_gate=1"}.issubset(cmdline_tokens)

        required_markers = [
            "Extracted initramfs",
            "LIVE-ROOTFS-OK",
            "state: running",
            "LIVE-INIT-IPC-OK",
            "LIVE-NET-OK",
            "MUSL-DYN-HELLO-OK tag=live-iso",
            "LIVE-DYN-C-OK",
            "MUSL-DYN-HELLO-OK tag=live-oci-container host=nilix-live-oci",
            "LIVE-OCI-OK",
            "LIVE-ISO-GATE-SCRIPT-OK",
            "CI-EXIT pid=1 code=0 stage=teardown-complete",
        ]
        missing = [m for m in required_markers if m not in log]
        if not cmdline_ok:
            missing.append("LIVE-CMDLINE tokens {root=live, nilix.live_gate=1}")
        if not LO_UP_RE.search(log):
            missing.append("lo UP,RUNNING addr=127.0.0.1")
        if not ETH0_UP_RE.search(log):
            missing.append("eth0 UP,RUNNING addr=10.0.2.15")
        fatal = FATAL_RE.search(log)
        exit_match = PID1_EXIT_RE.search(log)
        pid1_code = int(exit_match.group(1)) if exit_match else None

        if fatal or missing or pid1_code != 0:
            print("=== [iso-live-gate] FAILED — Serial Output ===", file=sys.stderr)
            print(log[-8000:], file=sys.stderr)
            if fatal:
                print(f"FATAL pattern matched: {fatal.group(0)!r}", file=sys.stderr)
            if missing:
                print(f"Missing markers: {missing}", file=sys.stderr)
            if pid1_code != 0:
                print(f"PID 1 exit code: {pid1_code!r}", file=sys.stderr)
            return 1

        print("[iso-live-gate] PASS: UEFI CD-ROM -> nilix.cfg -> kernel + initramfs -> /proc/cmdline -> nilix-init -> OCI -> exit 0")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
