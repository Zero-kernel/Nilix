#!/usr/bin/env python3
"""Nilix Hybrid Userspace FHS Rootfs End-to-End QEMU Verification Gate.

Boots the standard Nilix UEFI kernel with `selftest=0 init=/mnt/sbin/nilix-init`
against a freshly built FHS Ext3 rootfs image containing:
  - Static musl Rust PID 1 (`nilix-init`)
  - Dynamic ET_DYN PIE musl Rust core tools (`nilixctl`, `nilix-net`, `nilix-sh`, `nilix-run`)
  - Dynamic musl loader (`/lib/ld-musl-x86_64.so.1`) and dynamic musl C binary (`musl-dyn-hello`)
  - OCI container bundle (`/opt/oci-demo/` with overlayfs `lower/` + `config.json`)

Verifies live on Nilix Ring-3:
  1. `nilix-init` PID 1 bootstrap, FHS symlinks, virtual mounts, service unit loading
  2. `nilixctl` control protocol over `/run/nilix/init.sock` (`ping`, `list`, `status`, `stop`, `start`, `sysinfo`)
  3. `nilix-net` interface configuration (`lo`, `eth0`) and `status`
  4. `nilix-sh` shell scripts, variables, redirections, pipelines, and dynamic musl C execution
  5. `nilix-run` OCI container execution (overlayfs + UTS/IPC/cgroup namespaces + dynamic musl binary inside container)
  6. Orderly service shutdown, `sync()`, PID 1 exit 0, and host `e2fsck -fn` zero-error check.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/gates/stress"))
import stress_protocol  # noqa: E402

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"

PID1_EXIT_RE = re.compile(
    r"Process 1 (?:exited with code|terminated with exit code) (-?[0-9]+)\s*$",
    re.MULTILINE,
)
LO_UP_RE = re.compile(r"^lo\s+UP,RUNNING\s+addr=127\.0\.0\.1\b", re.MULTILINE)
ETH0_UP_RE = re.compile(r"^eth0\s+UP,RUNNING\s+addr=10\.0\.2\.15\b", re.MULTILINE)
PERSIST_TOKEN = "NILIX-HYBRID-PERSIST-OK"
PERSIST_GUEST_PATH = "/var/log/nilix/boot-verified.txt"
TEARDOWN_MARKER = "CI-EXIT pid=1 code=0 stage=teardown-complete"
CI_EXIT_LINE_RE = re.compile(r"^CI-EXIT pid=1 [^\r\n]*\r?\n", re.MULTILINE)
OCI_HOST_CGROUP_RE = re.compile(
    r"^\[nilix-run\] cgroup_host_view=/nilix-oci-demo pid=\d+\b",
    re.MULTILINE,
)
OCI_CGROUP_RE = re.compile(
    r"^MUSL-DYN-HELLO-OK tag=oci-container host=nilix-oci-demo\b.*\bcgroup=/\s",
    re.MULTILINE,
)
HEARTBEAT_BEFORE_RE = re.compile(
    r"^--- heartbeat-before-stop ---\r?\nrunning\r?\nname: heartbeat\r?\n(?:description: [^\r\n]*\r?\n)?type: simple\r?\nstate: running\r?\npid: ([1-9]\d*)\b",
    re.MULTILINE,
)
HEARTBEAT_AFTER_STOP_RE = re.compile(
    r"^--- heartbeat-after-stop ---\r?\nstopped\r?\nname: heartbeat\r?\n(?:description: [^\r\n]*\r?\n)?type: simple\r?\nstate: stopped\r?\npid: -\s*$",
    re.MULTILINE,
)
HEARTBEAT_AFTER_START_RE = re.compile(
    r"^--- heartbeat-after-start ---\r?\nrunning\r?\nname: heartbeat\r?\n(?:description: [^\r\n]*\r?\n)?type: simple\r?\nstate: running\r?\npid: ([1-9]\d*)\b",
    re.MULTILINE,
)
FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b",
    re.MULTILINE,
)

BOOT_VERIFY_SH = """#!/usr/bin/nilix-sh
set -e

echo "=== [1/5] nilixctl AF_UNIX IPC & service supervision ==="
nilixctl ping
nilixctl list
nilixctl status network
echo "--- heartbeat-before-stop ---"
nilixctl status heartbeat
nilixctl stop heartbeat
echo "--- heartbeat-after-stop ---"
nilixctl status heartbeat
nilixctl start heartbeat
echo "--- heartbeat-after-start ---"
nilixctl status heartbeat
nilixctl sysinfo
echo "HYBRID-INIT-IPC-OK"

echo "=== [2/5] nilix-net interface verification ==="
nilix-net status
echo "HYBRID-NET-STATUS-OK"

echo "=== [3/5] nilix-sh variables, redirections, pipelines & dynamic musl C binary ==="
TAG=hybrid-rootfs
musl-dyn-hello "$TAG" > /tmp/musl_hello.out
test -s /tmp/musl_hello.out
read REDIR_LINE < /tmp/musl_hello.out
echo "REDIRECTED: $REDIR_LINE"
echo "HYBRID-DYN-C-OK"
musl-dyn-hello pipe-check | nilix-sh -c 'set -e; read PIPE_LINE; echo "PIPED: $PIPE_LINE"'
musl-dyn-hello direct

echo "=== [4/5] nilix-run OCI container (overlayfs + namespaces + dynamic musl) ==="
nilix-run run --bundle /opt/oci-demo demo-ctr
echo "HYBRID-OCI-RUN-OK"

echo "=== [5/5] Persistence write ==="
echo "NILIX-HYBRID-PERSIST-OK" > /var/log/nilix/boot-verified.txt
test -f /var/log/nilix/boot-verified.txt
echo "HYBRID-USERSPACE-GATE-SCRIPT-OK"
"""


@dataclass(frozen=True)
class GateEval:
    ok: bool
    errors: tuple[str, ...]


def evaluate_boot_log(log_text: str) -> GateEval:
    errors: list[str] = []
    m = FATAL_RE.search(log_text)
    if m:
        errors.append(f"fatal marker observed: {m.group(0)!r}")

    exits = [int(x.group(1)) for x in PID1_EXIT_RE.finditer(log_text)]
    if exits != [0]:
        errors.append(f"expected single PID 1 exit 0, observed {exits}")

    required_markers = (
        "NILIX-INIT-READY",
        "PONG",
        "network\toneshot\texited",
        "heartbeat\tsimple\trunning",
        "HYBRID-INIT-IPC-OK",
        "HYBRID-NET-STATUS-OK",
        "REDIRECTED: MUSL-DYN-HELLO-OK tag=hybrid-rootfs",
        "HYBRID-DYN-C-OK",
        "PIPED: MUSL-DYN-HELLO-OK tag=pipe-check",
        "MUSL-DYN-HELLO-OK tag=direct",
        "MUSL-DYN-HELLO-OK tag=oci-container host=nilix-oci-demo",
        "HYBRID-OCI-RUN-OK",
        "HYBRID-USERSPACE-GATE-SCRIPT-OK",
        "NILIX-INIT-SHUTDOWN-OK",
        TEARDOWN_MARKER,
    )
    for marker in required_markers:
        if marker not in log_text:
            errors.append(f"missing required guest marker {marker!r}")

    if not LO_UP_RE.search(log_text):
        errors.append("missing lo UP,RUNNING addr=127.0.0.1 status record")
    if not ETH0_UP_RE.search(log_text):
        errors.append("missing eth0 UP,RUNNING addr=10.0.2.15 status record")
    if not OCI_HOST_CGROUP_RE.search(log_text):
        errors.append("missing launcher host-view cgroup=/nilix-oci-demo record")
    if not OCI_CGROUP_RE.search(log_text):
        errors.append("missing container-view cgroup=/ namespace-root record")

    m_before = HEARTBEAT_BEFORE_RE.search(log_text)
    m_stopped = HEARTBEAT_AFTER_STOP_RE.search(log_text)
    m_after = HEARTBEAT_AFTER_START_RE.search(log_text)
    if not m_before:
        errors.append("missing initial running heartbeat status before stop")
    if not m_stopped:
        errors.append("missing stopped heartbeat status after stop")
    if not m_after:
        errors.append("missing running heartbeat status after start")
    if m_before and m_stopped and m_after:
        if not (m_before.start() < m_stopped.start() < m_after.start()):
            errors.append("heartbeat lifecycle transitions appeared out of order")
        if m_before.group(1) == m_after.group(1):
            errors.append(
                f"heartbeat restart did not spawn a replacement PID (still {m_after.group(1)})"
            )

    return GateEval(ok=not errors, errors=tuple(errors))


def read_persisted_token(image_path: Path) -> str:
    """Read the persisted guest verification file directly from the stopped Ext3 image."""
    res = subprocess.run(
        ["debugfs", "-R", f"cat {PERSIST_GUEST_PATH}", str(image_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"debugfs failed reading {PERSIST_GUEST_PATH} (rc={res.returncode}): {res.stderr.strip()}"
        )
    return res.stdout.strip()


def find_ovmf(override: str | None) -> Path:
    for item in (
        override or "",
        os.environ.get("OVMF_PATH", ""),
        "/usr/share/qemu/OVMF.fd",
        "/usr/share/ovmf/OVMF.fd",
        "/usr/share/OVMF/OVMF_CODE.fd",
        "/usr/share/edk2/ovmf/OVMF_CODE.fd",
    ):
        if item and Path(item).is_file():
            return Path(item)
    raise RuntimeError("OVMF firmware not found (set OVMF_PATH or --ovmf)")


def run_qemu_boot(
    esp_src: Path,
    disk_img: Path,
    ovmf: Path,
    timeout_s: int,
    cpus: int,
    use_kvm: bool,
) -> str:
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")

    with tempfile.TemporaryDirectory(prefix="nilix-userspace-esp-") as td:
        esp_copy = Path(td) / "esp"
        shutil.copytree(esp_src, esp_copy)
        (esp_copy / "cmdline.txt").write_text(
            "selftest=0 init=/mnt/sbin/nilix-init\n",
            encoding="utf-8",
        )

        cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if use_kvm else "")
        cmd = [
            qemu,
            "-machine",
            "q35",
            "-cpu",
            cpu_arg,
            "-smp",
            str(cpus),
            "-m",
            "1024M",
            "-bios",
            str(ovmf),
            "-drive",
            f"format=raw,file=fat:rw:{esp_copy}",
            "-drive",
            f"file={disk_img},if=none,id=rootfs0,format=raw",
            "-device",
            "virtio-blk-pci,drive=rootfs0",
            "-netdev",
            "user,id=net0",
            "-device",
            "virtio-net-pci,netdev=net0",
            "-serial",
            "stdio",
            "-display",
            "none",
            "-no-reboot",
            "-device",
            "isa-debug-exit,iobase=0xf4,iosize=0x04",
        ]
        if use_kvm:
            cmd.insert(1, "-enable-kvm")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        lines: list[str] = []
        assert proc.stdout is not None
        try:
            import select
            import time

            deadline = time.monotonic() + timeout_s
            fd = proc.stdout.fileno()
            buf = ""
            while time.monotonic() < deadline:
                remaining = max(0.05, min(0.5, deadline - time.monotonic()))
                rlist, _, _ = select.select([fd], [], [], remaining)
                if rlist:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    buf += text
                    lines.append(text)
                    if CI_EXIT_LINE_RE.search(buf):
                        # Drain any remaining buffered serial bytes, bounded by both a short
                        # window and the overall boot deadline so continuous output cannot hang.
                        drain_deadline = min(deadline, time.monotonic() + 0.5)
                        while time.monotonic() < drain_deadline:
                            wait = min(0.1, max(0.0, drain_deadline - time.monotonic()))
                            r2, _, _ = select.select([fd], [], [], wait)
                            if not r2:
                                break
                            more = os.read(fd, 4096)
                            if not more:
                                break
                            lines.append(more.decode("utf-8", errors="replace"))
                        break
                    if FATAL_RE.search(buf):
                        time.sleep(0.3)
                        break
                elif proc.poll() is not None:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

        return "".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp", type=Path, default=ROOT / "esp")
    parser.add_argument("--ovmf", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--no-kvm", action="store_true")
    parser.add_argument("--log-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if not (args.esp / "kernel.elf").is_file():
        print(f"USERSPACE-GATE ERROR: missing {args.esp / 'kernel.elf'} (run `make build` first)", file=sys.stderr)
        return 2

    ovmf = find_ovmf(args.ovmf)
    use_kvm = (not args.no_kvm) and os.path.exists("/dev/kvm") and os.access("/dev/kvm", os.R_OK | os.W_OK)

    with tempfile.TemporaryDirectory(prefix="nilix-userspace-gate-") as td:
        td_path = Path(td)
        script_path = td_path / "boot-script.sh"
        script_path.write_text(BOOT_VERIFY_SH, encoding="utf-8")
        os.chmod(script_path, 0o755)

        disk_img = td_path / "nilix-rootfs.img"
        dist_dir = td_path / "musl-dist"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "userspace/rootfs/build_rootfs.py"),
                "--out",
                str(disk_img),
                "--dist",
                str(dist_dir),
                "--boot-script",
                str(script_path),
            ],
            check=True,
        )

        log_text = run_qemu_boot(
            esp_src=args.esp,
            disk_img=disk_img,
            ovmf=ovmf,
            timeout_s=args.timeout,
            cpus=args.cpus,
            use_kvm=use_kvm,
        )
        if args.log_out is not None:
            args.log_out.parent.mkdir(parents=True, exist_ok=True)
            args.log_out.write_text(log_text, encoding="utf-8")

        ev = evaluate_boot_log(log_text)
        fsck_err: str | None = None
        probe = stress_protocol.probe_journal(disk_img)
        if probe["journal_start"] != 0:
            fsck_err = f"journal is not quiescent (journal_start={probe['journal_start']})"
        else:
            fsck_copy = td_path / "rootfs-fsck.img"
            shutil.copyfile(disk_img, fsck_copy)
            stress_protocol.strip_private_journal_bits(fsck_copy)
            fsck = subprocess.run(["e2fsck", "-fn", str(fsck_copy)], capture_output=True, text=True)
            if fsck.returncode != 0:
                fsck_err = f"e2fsck exited {fsck.returncode}:\n{fsck.stdout}\n{fsck.stderr}"
            else:
                try:
                    persisted = read_persisted_token(fsck_copy)
                    if persisted != PERSIST_TOKEN:
                        fsck_err = (
                            f"persisted token mismatch at {PERSIST_GUEST_PATH}: "
                            f"expected {PERSIST_TOKEN!r}, observed {persisted!r}"
                        )
                except RuntimeError as exc:
                    fsck_err = str(exc)

        if not ev.ok or fsck_err is not None:
            print("=== GUEST SERIAL LOG (tail) ===", file=sys.stderr)
            print(log_text[-8000:], file=sys.stderr)
            for err in ev.errors:
                print(f"USERSPACE-GATE FAIL: {err}", file=sys.stderr)
            if fsck_err is not None:
                print(f"USERSPACE-GATE FAIL: {fsck_err}", file=sys.stderr)
            return 1

    print("USERSPACE-ROOTFS-GATE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
