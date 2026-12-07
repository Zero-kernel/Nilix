#!/usr/bin/env python3
"""Nilix #69 (N5 OCI container) & #70 (N6 QEMU/software scope) end-to-end QEMU gate.

Boots the isolated Nilix BusyBox kernel (`esp-busybox`) under QEMU with real
virtio-blk and virtio-net (SLIRP `hostfwd`), stages a BusyBox OCI bundle
(`config.json` + `lower/bin/busybox` + `lower/etc/oci-release`) alongside the
static musl ring-3 probe (`userspace/oci_container_probe.c`), and verifies:

  N5 (#69):
    - OCI bundle + overlayfs mount / copy-up isolation / BusyBox exec / umount2
    - Namespaces (UTS/IPC/cgroup) unshare + /proc/self/ns transitions + setns
    - cgroup v2 mount + delegation + /proc/self/cgroup membership
    - SysV IPC (shm + sem) inside isolated IPC namespace
    - Seccomp-BPF + SECCOMP_FILTER_FLAG_TSYNC across sibling threads
    - Live TCP HTTP connectivity from host into the BusyBox OCI container

  N6 (#70, software/QEMU scope; bare-metal VT-d tracked separately in #261):
    - ptrace (PTRACE_TRACEME / PTRACE_GETREGS / PTRACE_CONT)
    - NETLINK_AUDIT, lsm_list_modules(461), tracefs kprobes/function_graph,
      eBPF BTF load (BPF_BTF_LOAD), hugetlbfs + /proc/vmstat, map_shadow_stack ABI

On success, prints `OCI-N5-N6-GATE OK` and exits 0.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"

PID1_EXIT_RE = re.compile(
    r"Process 1 (?:exited with code|terminated with exit code) (-?[0-9]+)\s*$",
    re.MULTILINE,
)
FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b|^BB-ERROR |^OCI-PROBE-ERROR ",
    re.MULTILINE,
)

OCI_CONFIG_JSON = json.dumps(
    {
        "ociVersion": "1.0.2",
        "hostname": "nilix-oci-n5",
        "process": {
            "args": ["/bin/busybox", "sh"],
            "cwd": "/",
        },
        "root": {"path": "rootfs", "readonly": False},
        "linux": {
            "namespaces": [
                {"type": "uts"},
                {"type": "ipc"},
                {"type": "cgroup"},
                {"type": "network"},
            ]
        },
    },
    indent=2,
)

GUEST_WRAPPER_SH = """#!/mnt/test/bin/busybox sh
set -eu
/mnt/test/bin/oci_container_probe
echo "OCI-GATE-GUEST-OK"
"""


@dataclass(frozen=True)
class OciGateEval:
    ok: bool
    errors: tuple[str, ...]


def evaluate_oci_gate_log(log_text: str, http_body: str) -> OciGateEval:
    """Pure verifier for the N5 (#69) + N6 (#70) QEMU gate transcript and HTTP response."""
    errors: list[str] = []
    if FATAL_RE.search(log_text):
        errors.append("fatal kernel panic, BB-ERROR, or OCI-PROBE-ERROR observed")

    exits = [int(m.group(1)) for m in PID1_EXIT_RE.finditer(log_text)]
    if exits != [0]:
        errors.append(f"expected single PID 1 exit 0, observed {exits}")

    required_markers = (
        "OCI-MOUNT-OVERLAY-OK",
        "OCI-NAMESPACES-SETNS-OK",
        "OCI-CGROUPV2-OK",
        "OCI-SYSV-IPC-OK",
        "OCI-SECCOMP-TSYNC-OK",
        "OCI-NET-READY",
        "OCI-CONTAINER-NET-OK",
        "N6-PTRACE-OK",
        "N6-AUDIT-LSM-TRACE-BPF-OK",
        "OCI-N5-N6-PROBE-DONE",
        "OCI-GATE-GUEST-OK",
    )
    for marker in required_markers:
        if marker not in log_text:
            errors.append(f"missing required guest marker {marker!r}")

    if "NILIX-OCI-N5-CONTAINER-OK host=nilix-oci-n5" not in http_body:
        errors.append(f"unexpected HTTP container response: {http_body!r}")

    return OciGateEval(ok=not errors, errors=tuple(errors))


def find_ovmf(override: str | None) -> Path:
    candidates = [
        override or "",
        os.environ.get("OVMF_PATH", ""),
        "/usr/share/qemu/OVMF.fd",
        "/usr/share/ovmf/OVMF.fd",
        "/usr/share/OVMF/OVMF_CODE.fd",
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item)
    raise RuntimeError("OVMF firmware not found (set OVMF_PATH or --ovmf)")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def compile_probe(probe_out: Path) -> None:
    src = ROOT / "userspace/oci_container_probe.c"
    musl_gcc = shutil.which("musl-gcc")
    if not musl_gcc:
        raise RuntimeError("musl-gcc not found in PATH")
    subprocess.run(
        [
            musl_gcc,
            "-std=c11",
            "-static",
            "-no-pie",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            "-o",
            str(probe_out),
            str(src),
        ],
        check=True,
    )


def stage_ext3_disk(disk_path: Path, busybox_bin: Path, probe_bin: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="nilix-oci-stage-") as td:
        tmp = Path(td)
        tmp_img = tmp / "oci.img"
        with tmp_img.open("wb") as fp:
            fp.truncate(64 * 1024 * 1024)
        subprocess.run(
            [
                "mkfs.ext3",
                "-q",
                "-F",
                "-b",
                "4096",
                "-I",
                "256",
                "-J",
                "size=4",
                "-L",
                "nilix-oci",
                str(tmp_img),
            ],
            check=True,
        )

        config_p = tmp / "config.json"
        config_p.write_text(OCI_CONFIG_JSON + "\n", encoding="utf-8")
        rel_p = tmp / "oci-release"
        rel_p.write_text("NILIX-OCI-LOWER=1\n", encoding="utf-8")
        script_p = tmp / "verify_persist.sh"
        script_p.write_text(GUEST_WRAPPER_SH, encoding="utf-8")
        flag_p = tmp / "boot2.flag"
        flag_p.write_text("1\n", encoding="utf-8")

        cmds = [
            "mkdir /test",
            "mkdir /test/bin",
            "mkdir /test/oci",
            "mkdir /test/oci/lower",
            "mkdir /test/oci/lower/bin",
            "mkdir /test/oci/lower/etc",
            f"write {busybox_bin} /test/bin/busybox",
            "set_inode_field /test/bin/busybox mode 0100755",
            f"write {busybox_bin} /test/oci/lower/bin/busybox",
            "set_inode_field /test/oci/lower/bin/busybox mode 0100755",
            f"write {probe_bin} /test/bin/oci_container_probe",
            "set_inode_field /test/bin/oci_container_probe mode 0100755",
            f"write {config_p} /test/oci/config.json",
            "set_inode_field /test/oci/config.json mode 0100644",
            f"write {rel_p} /test/oci/lower/etc/oci-release",
            "set_inode_field /test/oci/lower/etc/oci-release mode 0100644",
            f"write {script_p} /test/verify_persist.sh",
            "set_inode_field /test/verify_persist.sh mode 0100755",
            f"write {flag_p} /test/boot2.flag",
            "set_inode_field /test/boot2.flag mode 0100644",
        ]
        cmd_file = tmp / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(
            ["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.move(str(tmp_img), str(disk_path))


def run_gate(esp: Path, busybox_bin: Path, ovmf: Path, timeout: float) -> None:
    with tempfile.TemporaryDirectory(prefix="nilix-oci-gate-") as td:
        tmp = Path(td)
        probe_bin = tmp / "oci_container_probe"
        compile_probe(probe_bin)
        disk = tmp / "oci.img"
        stage_ext3_disk(disk, busybox_bin, probe_bin)

        host_port = pick_free_port()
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
            "512M",
            "-smp",
            "2",
            "-vga",
            "std",
            "-no-reboot",
            "-no-shutdown",
            "-cpu",
            CPU_MODEL,
            "-netdev",
            f"user,id=net0,restrict=on,ipv6=off,hostfwd=tcp:127.0.0.1:{host_port}-10.0.2.15:8080",
            "-device",
            "virtio-net-pci,netdev=net0,romfile=",
            "-display",
            "none",
            "-monitor",
            "none",
            "-serial",
            "stdio",
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        fd_out = proc.stdout.fileno()
        os.set_blocking(fd_out, False)

        buf = ""
        http_body = ""
        http_done = False
        deadline = time.monotonic() + timeout

        try:
            while time.monotonic() < deadline:
                rlist, _, _ = select.select([fd_out], [], [], 0.1)
                if rlist:
                    try:
                        chunk = os.read(fd_out, 8192)
                    except BlockingIOError:
                        chunk = b""
                    if chunk:
                        text = chunk.decode("utf-8", errors="replace")
                        buf += text
                        sys.stdout.write(text)
                        sys.stdout.flush()

                if not http_done and "OCI-NET-READY" in buf:
                    url = f"http://127.0.0.1:{host_port}/"
                    for _ in range(15):
                        try:
                            with urllib.request.urlopen(url, timeout=3.0) as resp:
                                http_body = resp.read().decode("utf-8", errors="replace")
                                http_done = True
                                break
                        except Exception:
                            time.sleep(0.2)
                    if not http_done:
                        raise RuntimeError("failed to reach OCI container HTTP endpoint over virtio-net")

                if FATAL_RE.search(buf):
                    break
                if PID1_EXIT_RE.search(buf):
                    time.sleep(0.2)
                    break
                if proc.poll() is not None:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        ev = evaluate_oci_gate_log(buf, http_body)
        if not ev.ok:
            raise RuntimeError("OCI N5/N6 gate failed:\n  - " + "\n  - ".join(ev.errors))
        print(f"OCI-N5-N6-GATE OK (http_body={http_body.strip()!r})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Nilix N5 (#69) & N6 (#70) QEMU gate")
    parser.add_argument("--esp", type=Path, default=ROOT / "esp-busybox")
    parser.add_argument(
        "--busybox",
        type=Path,
        default=ROOT / "target/conformance/build/busybox/busybox",
    )
    parser.add_argument("--ovmf", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    ovmf = find_ovmf(args.ovmf)
    run_gate(args.esp, args.busybox, ovmf, args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
