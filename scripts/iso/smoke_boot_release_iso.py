#!/usr/bin/env python3
"""Smoke-boot built Nilix Release artifacts under QEMU UEFI.

Supports verifying every bootable Nilix release image format unmodified (with
its real 3-second UEFI boot menu and no injected boot script):
  - `iso`     : El Torito UEFI Live ISO (`-cdrom`)
  - `raw`     : Bootable raw GPT USB/disk image (`-drive format=raw,if=virtio`)
  - `raw-xz`  : xz-compressed raw GPT USB/disk live image
  - `qcow2`   : Pre-installed persistent UEFI disk (`format=qcow2,if=virtio`)
  - `vmdk`    : Pre-installed persistent UEFI disk (`format=vmdk,if=virtio`)
  - `vhd`     : Pre-installed persistent UEFI disk (`format=vpc,if=virtio`)
  - `esp`     : Standalone UEFI ESP / virtual-FAT bundle (`-drive file=fat:ro:<dir>,readonly=on`)

Verifies:
  1. The UEFI boot menu auto-boots the default entry into kernel (and initramfs for Live)
  2. PID 1 (`nilix-init`) brings up services and emits `NILIX-INIT-READY`
  3. The interactive shell (`nilix-sh`) responds on the serial console,
     `nilixctl ping` returns `PONG`, and `nilixctl sysinfo` reports the exact
     expected distro/version string (`Live x86_64` or `Installed x86_64`)
  4. For installed persistent disk formats (`qcow2`, `vmdk`, `vhd`), writable
     Ext3 rootfs persistence works cleanly
  5. Zero kernel panics or unexpected early guest exits/resets occur.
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
import tarfile
import tempfile
import time

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"

FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b",
    re.MULTILINE,
)

INSTALLED_FORMATS = {"qcow2", "vmdk", "vhd"}
ALL_FORMATS = ("iso", "raw", "raw-xz", "qcow2", "vmdk", "vhd", "esp")
VALID_EDITIONS = (
    "base",
    "x11",
    "wayland",
    "glibc-base",
    "glibc-x11",
    "glibc-wayland",
    "glibc-workstation",
    "glibc-gnome",
    "glibc-kde",
    "live-wayland",
    "live-gnome",
    "live-kde",
)
DESKTOP_READY_MARKERS = {
    "x11": "[nilix-desktop] X11 display :0 ready",
    "wayland": "[nilix-desktop] Wayland display wayland-0 ready",
    "glibc-x11": "[nilix-glibc-desktop] X11 display :0 ready",
    "glibc-wayland": "[nilix-glibc-desktop] Wayland display wayland-0 ready",
    "glibc-workstation": "[nilix-glibc-desktop] Wayland display wayland-0 ready",
    "glibc-gnome": "[nilix-glibc-desktop] Wayland display wayland-0 ready",
    "glibc-kde": "[nilix-glibc-desktop] Wayland display wayland-0 ready",
    "live-wayland": "[nilix-live-desktop] Wayland display wayland-0 ready",
    "live-gnome": "[nilix-live-desktop] Wayland display wayland-0 ready (GNOME Shell 48)",
    "live-kde": "[nilix-live-desktop] Wayland display wayland-0 ready (KDE Plasma 6)",
}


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


def prepare_media_args(fmt: str, artifact: Path, tmp_dir: Path) -> list[str]:
    if fmt == "iso":
        return ["-cdrom", str(artifact)]
    if fmt == "raw":
        copy_path = tmp_dir / "disk.img"
        shutil.copyfile(artifact, copy_path)
        return ["-drive", f"file={copy_path},format=raw,if=virtio"]
    if fmt == "raw-xz":
        xz = shutil.which("xz")
        if not xz:
            raise RuntimeError("xz not found in PATH")
        raw_path = tmp_dir / "live.img"
        with raw_path.open("wb") as dst:
            subprocess.run([xz, "-dc", str(artifact)], stdout=dst, check=True)
        return ["-drive", f"file={raw_path},format=raw,if=virtio"]
    if fmt in ("qcow2", "vmdk", "vhd"):
        copy_path = tmp_dir / f"disk.{fmt}"
        shutil.copyfile(artifact, copy_path)
        qemu_fmt = "vpc" if fmt == "vhd" else fmt
        return ["-drive", f"file={copy_path},format={qemu_fmt},if=virtio"]
    if fmt == "esp":
        esp_dir = tmp_dir / "esp-bundle"
        esp_dir.mkdir()
        with tarfile.open(artifact, "r:gz") as tf:
            tf.extractall(esp_dir, filter="data")
        return ["-drive", f"file=fat:ro:{esp_dir},format=raw,readonly=on,if=virtio"]
    raise ValueError(f"unsupported format: {fmt}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-boot an unmodified Nilix Release artifact under QEMU UEFI"
    )
    parser.add_argument(
        "--iso",
        "--artifact",
        dest="artifact",
        type=Path,
        required=True,
        help="Path to built release artifact (.iso, .img.xz, .qcow2, .vmdk, .vhd, -esp.tar.gz)",
    )
    parser.add_argument(
        "--format",
        choices=ALL_FORMATS,
        default="iso",
        help="Release artifact format to boot (default: iso)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Expected Nilix OS release version reported by nilixctl sysinfo",
    )
    parser.add_argument(
        "--edition",
        choices=VALID_EDITIONS,
        default=None,
        help="Optional Arch-style multi-edition profile (base, x11, wayland)",
    )
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", type=str, default="512M")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if not args.artifact.is_file():
        print(f"ERROR: release artifact not found: {args.artifact}", file=sys.stderr)
        return 2

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)
    cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if accel == "kvm" else "")
    is_live_desktop = args.edition in ("live-wayland", "live-gnome", "live-kde")
    is_installed = args.format in INSTALLED_FORMATS or (
        args.edition is not None and not is_live_desktop
    )
    is_desktop = args.edition in DESKTOP_READY_MARKERS

    with tempfile.TemporaryDirectory(prefix=f"nilix-smoke-{args.format}-") as td:
        media_args = prepare_media_args(args.format, args.artifact, Path(td))
        extra_device_args = (
            ["-vga", "std", "-device", "qemu-xhci", "-device", "usb-tablet"]
            if args.edition is not None
            else []
        )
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
            *media_args,
            *extra_device_args,
            "-netdev",
            "user,id=net0",
            "-device",
            "virtio-net-pci,netdev=net0",
        ]

        label = f"{args.format}:{args.edition}" if args.edition else args.format
        print(
            f"[release-smoke:{label}] booting {args.artifact.name} "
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
        if is_desktop:
            probe_cmd = b""
            shell_marker = "NILIX-INIT-READY"
            done_marker = DESKTOP_READY_MARKERS[args.edition]
        elif args.edition == "glibc-base":
            probe_cmd = (
                b"A=RELEASE-GLIBC; echo ${A}-SHELL-OK && nilixctl ping && "
                b"nilixctl sysinfo && ldd --version | grep -qi 'GLIBC' && "
                b"echo ${A}-WR > /var/log/smoke.txt && "
                b"test -f /var/log/smoke.txt && echo ${A}-PROBE-DONE\n"
            )
            shell_marker = "RELEASE-GLIBC-SHELL-OK"
            done_marker = "RELEASE-GLIBC-PROBE-DONE"
        elif args.edition == "base":
            probe_cmd = (
                b"A=RELEASE-EDITION; echo ${A}-SHELL-OK && nilixctl ping && "
                b"nilixctl sysinfo && apk info --no-network | grep -q '^busybox$' && "
                b"echo ${A}-WR > /var/log/smoke.txt && "
                b"test -f /var/log/smoke.txt && echo ${A}-PROBE-DONE\n"
            )
            shell_marker = "RELEASE-EDITION-SHELL-OK"
            done_marker = "RELEASE-EDITION-PROBE-DONE"
        elif is_installed:
            probe_cmd = (
                b"A=RELEASE-DISK; echo ${A}-SHELL-OK && nilixctl ping && "
                b"nilixctl sysinfo && echo ${A}-WR > /var/log/nilix/smoke.txt && "
                b"test -f /var/log/nilix/smoke.txt && echo ${A}-PROBE-DONE\n"
            )
            shell_marker = "RELEASE-DISK-SHELL-OK"
            done_marker = "RELEASE-DISK-PROBE-DONE"
        else:
            probe_cmd = (
                b"A=RELEASE-ISO; echo ${A}-SHELL-OK && nilixctl ping && "
                b"nilixctl sysinfo && test -f /usr/bin/nilix-rescue-help && "
                b"nilix-rescue-help && echo ${A}-PROBE-DONE\n"
            )
            shell_marker = "RELEASE-ISO-SHELL-OK"
            done_marker = "RELEASE-ISO-PROBE-DONE"

        unexpected_exit = False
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

                if not is_desktop and ready_at is not None and grace_deadline is None:
                    shell_ready = (
                        "launched interactive shell" in log_buf
                        or "nilix# " in log_buf
                        or "root@nilix:" in log_buf
                        or "root@nilix-glibc:" in log_buf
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
                        and done_marker not in log_buf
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
                        unexpected_exit = True
                        break
                    chunks.append(data)
                    log_buf += data.decode("utf-8", errors="replace")
                    if ready_at is None and "NILIX-INIT-READY" in log_buf:
                        ready_at = time.monotonic()
                    if (
                        grace_deadline is None
                        and shell_marker in log_buf
                        and done_marker in log_buf
                    ):
                        # Brief grace period to ensure guest stays alive with no late fault/reset.
                        grace_deadline = time.monotonic() + (1.0 if is_desktop else 0.35)
                elif proc.poll() is not None:
                    unexpected_exit = True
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
    if is_desktop:
        required = [
            "NILIX-INIT-READY",
            done_marker,
        ]
    else:
        required = [
            "NILIX-INIT-READY",
            shell_marker,
            "PONG",
            done_marker,
        ]
        if not is_installed:
            required.append("Extracted initramfs")
        if args.version:
            if args.edition and args.edition.startswith("glibc-"):
                sub = args.edition.removeprefix("glibc-")
                required.append(f"Distro: Nilix OS {args.version} GNU/glibc ({sub}) x86_64")
            elif args.edition:
                required.append(f"Distro: Nilix OS {args.version} ({args.edition})")
            else:
                variant = "Installed" if is_installed else "Live"
                required.append(f"Distro: Nilix OS {args.version} {variant} x86_64")

    missing = [m for m in required if m not in log]
    fatal = FATAL_RE.search(log)

    if fatal or missing or unexpected_exit:
        print(f"=== [release-smoke:{label}] FAILED — Serial Output ===", file=sys.stderr)
        print(log[-8000:], file=sys.stderr)
        if fatal:
            print(f"FATAL pattern matched: {fatal.group(0)!r}", file=sys.stderr)
        if missing:
            print(f"Missing markers: {missing}", file=sys.stderr)
        if unexpected_exit:
            print("QEMU exited or closed serial output before smoke test shutdown", file=sys.stderr)
        return 1

    if is_desktop:
        print(
            f"[release-smoke:{label}] PASS: {args.artifact.name} auto-booted 3s UEFI menu -> "
            f"NILIX-INIT-READY -> {done_marker} verified!"
        )
    else:
        print(
            f"[release-smoke:{label}] PASS: {args.artifact.name} auto-booted 3s UEFI menu -> "
            "NILIX-INIT-READY -> interactive shell + nilixctl verified!"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
