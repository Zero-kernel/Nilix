#!/usr/bin/env python3
"""Nilix N3.7 (#67) Dynamic BusyBox + Unmodified glibc Coreutils Boot Gate.

Proves both dynamically linked musl and unmodified host glibc programs run
end-to-end on Nilix with interactive shell job control and Ext3 persistence:

  1. Stages a disposable 64 MiB Ext3 disk image containing:
     - Pinned dynamically linked musl ET_DYN PIE BusyBox + ld-musl-x86_64.so.1
     - Unmodified host glibc ET_DYN coreutils (echo, cat, wc, sort, uniq, tr,
       env, head, tail, cut, uname, printf) + ld-linux-x86-64.so.2 + libc.so.6
       (and any host transitive shared libraries discovered via ldd).
  2. Boot 1 (SMP 2 vCPUs by default):
     - Runs dynamic musl BusyBox scripted pipelines, redirection, background
       job + wait, named FIFO, and Ext3/RamFs file ops.
     - Runs unmodified glibc coreutils: echo, uname -s (Zero-OS), printf,
       >300 KiB multi-chunk cat/wc (GNU coreutils 256 KiB IO_BUFSIZE),
       4-stage concurrent pipeline (sort | uniq | wc -l | tr -d ' '),
       head | tail, cut, and env.
     - Exercises interactive dynamic BusyBox ash serial job control
       (^Z -> Stopped, bg -> BB-BG-OK, fg + ^C -> BB-FG-CTRLC-OK, clean exit).
     - Verifies clean Ext3 journal quiescence + host `e2fsck -fn`.
  3. Boot 2:
     - Verifies files created by dynamic BusyBox and unmodified glibc coreutils
       persist intact across reboot, then verifies clean `e2fsck -fn`.

Exit codes:
  0 = DYNAMIC-GATE OK
  1 = gate failure
  2 = blocked / missing host prerequisites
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
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/gates/stress"))
import stress_protocol  # noqa: E402

CPU_MODEL_TCG = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
CPU_MODEL_KVM = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp,+xsave,+xsaveopt,+avx,+avx2"
PROMPT = "BB-PROMPT> "
PID1_EXIT_RE = re.compile(r"^Process 1 terminated with exit code (\d+)\r?$", re.MULTILINE)
FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b|^BB-ERROR ",
    re.MULTILINE,
)

HOST_COREUTILS = (
    "echo",
    "cat",
    "wc",
    "sort",
    "uniq",
    "tr",
    "env",
    "head",
    "tail",
    "cut",
    "uname",
    "printf",
)

GATE_SCRIPT_SH = """#!/mnt/test/bin/busybox sh
set -eu

# 1. Dynamic musl BusyBox pipelines, background jobs, file ops, and FIFO
printf 'cherry\\napple\\nbanana\\napple\\n' > /tmp/items.txt
grep -v banana /tmp/items.txt | sort | uniq > /tmp/sorted.txt
cnt="$(wc -l < /tmp/sorted.txt | tr -d ' ')"
test "$cnt" = "2"

(sleep 1; echo "dyn-bg-ok" > /mnt/test/bg.out) &
bg_pid=$!
wait "$bg_pid"
test "$(cat /mnt/test/bg.out)" = "dyn-bg-ok"

mkfifo /tmp/dyn.fifo
(echo "dyn-fifo-ok" > /tmp/dyn.fifo) &
fifo_val="$(cat /tmp/dyn.fifo)"
test "$fifo_val" = "dyn-fifo-ok"
echo "BB-DYN-SCRIPT-OK"

# 2. Unmodified host glibc coreutils suite (PT_INTERP ld-linux-x86-64.so.2 + libc.so.6)
G=/mnt/test/glibc/bin
test "$("$G/echo" "GLIBC-ECHO-OK")" = "GLIBC-ECHO-OK"
test "$("$G/uname" -s)" = "Zero-OS"
"$G/printf" 'delta\\nalpha\\ncharlie\\nalpha\\nbeta\\n' > /tmp/glibc_items.txt
test "$("$G/cat" /tmp/glibc_items.txt | "$G/wc" -l | "$G/tr" -d ' ')" = "5"

# 4-stage concurrent glibc pipeline (exercises dynamic linker + shared PageCache + exec peak)
gcnt="$("$G/sort" /tmp/glibc_items.txt | "$G/uniq" | "$G/wc" -l | "$G/tr" -d ' ')"
test "$gcnt" = "4"

# head | tail, cut, env
test "$("$G/head" -n 2 /tmp/glibc_items.txt | "$G/tail" -n 1)" = "alpha"
cut_out="$("$G/printf" 'k1:v1\\nk2:v2\\n' | "$G/cut" -d: -f2 | "$G/tr" '\\n' ',')"
test "$cut_out" = "v1,v2,"
env_hit="$("$G/env" | grep '^HOME=/tmp$' | "$G/wc" -l | "$G/tr" -d ' ')"
test "$env_hit" = "1"

# >300 KiB multi-chunk glibc cat/wc verification on Ext3 (GNU coreutils 256 KiB IO_BUFSIZE)
"$G/cat" /mnt/test/large_300k.dat > /mnt/test/large_copy.dat
copy_bytes="$("$G/wc" -c < /mnt/test/large_copy.dat | "$G/tr" -d ' ')"
test "$copy_bytes" = "311296"

# Persist glibc-generated output onto Ext3 for Boot 2 verification
"$G/sort" /tmp/glibc_items.txt | "$G/uniq" > /mnt/test/glibc_sorted.txt
"$G/echo" "GLIBC-PERSIST-N37" > /mnt/test/glibc_persist.txt
sync
echo "GLIBC-COREUTILS-OK"
"""

VERIFY_PERSIST_SH = """#!/mnt/test/bin/busybox sh
set -eu
G=/mnt/test/glibc/bin
test -f /mnt/test/persist.txt
test "$("$G/cat" /mnt/test/persist.txt)" = "NILIX-DYN-TOKEN-67"
test "$("$G/cat" /mnt/test/glibc_persist.txt)" = "GLIBC-PERSIST-N37"
test "$("$G/wc" -l < /mnt/test/glibc_sorted.txt | "$G/tr" -d ' ')" = "4"
test "$("$G/cat" /mnt/test/bg.out)" = "dyn-bg-ok"
echo "BB-PERSIST-OK"
"""


@dataclass(frozen=True)
class DynamicGateEval:
    ok: bool
    errors: tuple[str, ...]


def evaluate_dynamic_logs(boot1_log: str, boot2_log: str) -> DynamicGateEval:
    errors: list[str] = []
    for label, text in (("boot1", boot1_log), ("boot2", boot2_log)):
        m = FATAL_RE.search(text)
        if m:
            errors.append(f"{label}: fatal marker observed: {m.group(0)!r}")
        exits = [int(x) for x in PID1_EXIT_RE.findall(text)]
        if exits != [0]:
            errors.append(f"{label}: expected single PID 1 exit 0, observed {exits}")

    required_boot1 = (
        ("BB-DYN-SCRIPT-OK", "dynamic musl BusyBox scripted suite did not complete"),
        ("GLIBC-COREUTILS-OK", "unmodified host glibc coreutils suite did not complete"),
        ("BB-SCRIPTED OK", "init did not report BB-SCRIPTED OK"),
        ("BB-INTERACTIVE-READY", "interactive ash phase did not start"),
        ("Stopped", "interactive ^Z did not stop foreground job"),
        ("BB-BG-OK", "interactive bg command did not return to shell"),
        ("BB-FG-CTRLC-OK", "interactive fg + ^C did not return to live shell"),
        ("BB-INTERACTIVE-OK", "interactive shell did not finish cleanly"),
    )
    for marker, reason in required_boot1:
        if marker not in boot1_log:
            errors.append(f"boot1: {reason} (missing {marker!r})")

    required_boot2 = (
        ("BB-PERSIST-OK", "persisted dynamic BusyBox / glibc files missing or corrupted after reboot"),
        ("BB-BOOT2-DONE", "boot2 init did not finish cleanly"),
    )
    for marker, reason in required_boot2:
        if marker not in boot2_log:
            errors.append(f"boot2: {reason} (missing {marker!r})")

    return DynamicGateEval(ok=not errors, errors=tuple(errors))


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


def read_elf_interp(binary: Path) -> str:
    hdr = subprocess.check_output(["readelf", "-h", str(binary)], text=True)
    if not re.search(r"Type:\s+DYN\b", hdr):
        raise RuntimeError(f"{binary} is not an ET_DYN dynamic ELF")
    phdrs = subprocess.check_output(["readelf", "-l", str(binary)], text=True)
    m = re.search(r"Requesting program interpreter:\s*([^\]]+)\]", phdrs)
    if not m:
        raise RuntimeError(f"{binary} has no PT_INTERP dynamic linker")
    return m.group(1).strip()


def resolve_host_coreutils() -> tuple[dict[str, Path], dict[str, Path]]:
    """Locate unmodified host glibc coreutils and their required shared libraries."""
    coreutils: dict[str, Path] = {}
    for name in HOST_COREUTILS:
        found = shutil.which(name)
        if not found:
            raise RuntimeError(f"host coreutil {name!r} not found in PATH")
        path = Path(found).resolve()
        interp = read_elf_interp(path)
        if "ld-linux-x86-64.so.2" not in interp:
            raise RuntimeError(f"host coreutil {path} uses unexpected interpreter {interp!r} (expected glibc ld-linux-x86-64.so.2)")
        dyn = subprocess.check_output(["readelf", "-d", str(path)], text=True)
        if "libc.so.6" not in dyn:
            raise RuntimeError(f"host coreutil {path} does not dynamically link libc.so.6")
        coreutils[name] = path

    return coreutils, {}


def collect_shared_libraries(binaries: list[Path]) -> dict[str, Path]:
    """Map guest FHS library path (e.g. /lib64/libc.so.6) -> host real file path."""
    libs: dict[str, Path] = {}
    for binary in binaries:
        interp = read_elf_interp(binary)
        interp_path = Path(interp)
        if not interp_path.is_file():
            alt = Path("/usr" + interp)
            if alt.is_file():
                interp_path = alt
            else:
                raise RuntimeError(f"cannot locate host dynamic linker {interp!r} for {binary}")
        libs[interp] = interp_path.resolve()

        ldd = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
        for line in ldd.stdout.splitlines():
            m = re.search(r"=>\s*(\S+)\s*\(", line)
            if m:
                dep = Path(m.group(1))
                if dep.is_file():
                    libs[m.group(1)] = dep.resolve()
    return libs


def build_disk_image(
    busybox_bin: Path,
    coreutils: dict[str, Path],
    libs: dict[str, Path],
    disk_path: Path,
    size_mb: int = 64,
) -> None:
    for tool in ("mkfs.ext3", "debugfs", "dd", "e2fsck", "readelf", "ldd"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found in PATH")

    disk_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dyn-img-", dir=disk_path.parent) as td:
        td_path = Path(td)
        gate_script = td_path / "gate_script.sh"
        persist_script = td_path / "verify_persist.sh"
        large_file = td_path / "large_300k.dat"
        gate_script.write_text(GATE_SCRIPT_SH, encoding="utf-8")
        persist_script.write_text(VERIFY_PERSIST_SH, encoding="utf-8")
        # 311,296 bytes (304 KiB = 76 * 4096) exercises GNU coreutils 256 KiB IO_BUFSIZE.
        large_file.write_bytes((b"NILIX-N37-GLIBC-IO-BLOCK-012345\n") * 9728)
        os.chmod(gate_script, 0o755)
        os.chmod(persist_script, 0o755)

        tmp_img = td_path / "dynamic.img"
        subprocess.run(
            ["dd", "if=/dev/zero", f"of={tmp_img}", "bs=1M", f"count={size_mb}", "status=none"],
            check=True,
        )
        subprocess.run(
            ["mkfs.ext3", "-q", "-F", "-b", "4096", "-I", "256", "-J", "size=4", "-L", "nilix-dyn", str(tmp_img)],
            check=True,
        )

        dirs_created: set[str] = set()
        cmds: list[str] = []

        def ensure_dir(path_str: str) -> None:
            cur = ""
            for part in path_str.strip("/").split("/"):
                if not part:
                    continue
                cur += "/" + part
                if cur not in dirs_created:
                    cmds.append(f"mkdir {cur}")
                    dirs_created.add(cur)

        ensure_dir("/test/bin")
        ensure_dir("/test/glibc/bin")
        ensure_dir("/test/lib")
        ensure_dir("/test/lib64")

        cmds.append(f"write {busybox_bin} /test/bin/busybox")
        cmds.append("set_inode_field /test/bin/busybox mode 0100755")
        cmds.append(f"write {gate_script} /test/gate_script.sh")
        cmds.append("set_inode_field /test/gate_script.sh mode 0100755")
        cmds.append(f"write {persist_script} /test/verify_persist.sh")
        cmds.append("set_inode_field /test/verify_persist.sh mode 0100755")
        cmds.append(f"write {large_file} /test/large_300k.dat")
        cmds.append("set_inode_field /test/large_300k.dat mode 0100644")

        for name, src in sorted(coreutils.items()):
            dst = f"/test/glibc/bin/{name}"
            cmds.append(f"write {src} {dst}")
            cmds.append(f"set_inode_field {dst} mode 0100755")

        for guest_path, real_src in sorted(libs.items()):
            rel = guest_path[4:] if guest_path.startswith("/usr/") else guest_path
            dst = "/test" + rel
            ensure_dir(str(Path(dst).parent))
            cmds.append(f"write {real_src} {dst}")
            cmds.append(f"set_inode_field {dst} mode 0100755")

        cmd_file = td_path / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(
            ["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.move(str(tmp_img), str(disk_path))


def verify_ext3_clean(disk_path: Path, scratch_dir: Path, label: str) -> None:
    """Confirm quiescent journal and clean host e2fsck -fn on a scratch copy."""
    probe = stress_protocol.probe_journal(disk_path)
    if probe["journal_start"] != 0:
        raise RuntimeError(f"{label}: journal is not quiescent (journal_start={probe['journal_start']})")
    copy = scratch_dir / f"{label}-fsck.img"
    shutil.copyfile(disk_path, copy)
    try:
        stress_protocol.strip_private_journal_bits(copy)
        res = subprocess.run(
            ["e2fsck", "-fn", str(copy)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"{label}: e2fsck -fn failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    finally:
        copy.unlink(missing_ok=True)


class SerialSession:
    """Bidirectional QEMU COM1 serial session over stdin/stdout pipes."""

    def __init__(self, proc: subprocess.Popen[bytes], log_path: Path) -> None:
        self.proc = proc
        self.log_path = log_path
        self.buf = ""
        assert proc.stdout is not None and proc.stdin is not None
        self.fd_out = proc.stdout.fileno()
        self.stdin = proc.stdin
        os.set_blocking(self.fd_out, False)

    def _pump(self, timeout: float) -> None:
        rlist, _, _ = select.select([self.fd_out], [], [], max(0.0, timeout))
        if not rlist:
            return
        try:
            chunk = os.read(self.fd_out, 8192)
        except BlockingIOError:
            return
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="replace")
        self.buf += text
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(text)

    def wait_for(self, needle: str, timeout: float, start_pos: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            idx = self.buf.find(needle, start_pos)
            if idx >= 0:
                return idx + len(needle)
            if FATAL_RE.search(self.buf):
                raise RuntimeError(f"fatal marker observed while waiting for {needle!r}")
            if self.proc.poll() is not None:
                self._pump(0.05)
                idx = self.buf.find(needle, start_pos)
                if idx >= 0:
                    return idx + len(needle)
                raise RuntimeError(f"QEMU exited early while waiting for {needle!r}")
            self._pump(min(0.1, deadline - time.monotonic()))
        raise RuntimeError(f"timed out after {timeout:.1f}s waiting for {needle!r}")

    def wait_for_regex(self, pattern: re.Pattern[str], timeout: float, start_pos: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            m = pattern.search(self.buf, start_pos)
            if m:
                return m.end()
            if FATAL_RE.search(self.buf):
                raise RuntimeError(f"fatal marker observed while waiting for {pattern.pattern!r}")
            if self.proc.poll() is not None:
                self._pump(0.05)
                m = pattern.search(self.buf, start_pos)
                if m:
                    return m.end()
                raise RuntimeError(f"QEMU exited early while waiting for {pattern.pattern!r}")
            self._pump(min(0.1, deadline - time.monotonic()))
        raise RuntimeError(f"timed out after {timeout:.1f}s waiting for {pattern.pattern!r}")

    def send(self, data: bytes) -> None:
        self.stdin.write(data)
        self.stdin.flush()

    def drain(self, duration: float) -> None:
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self._pump(min(0.05, end - time.monotonic()))


def qemu_cmd(esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str) -> list[str]:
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
        cmd += ["-accel", "kvm", "-cpu", CPU_MODEL_KVM]
    else:
        cmd += ["-cpu", CPU_MODEL_TCG]
    return cmd


def stop_qemu(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_boot1(
    esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str, timeout: int, run_dir: Path
) -> str:
    log_path = run_dir / "boot1.serial.log"
    err_path = run_dir / "boot1.qemu.stderr"
    log_path.write_text("", encoding="utf-8")
    with err_path.open("wb") as errf:
        proc = subprocess.Popen(
            qemu_cmd(esp, disk, ovmf, cpus, mem, accel),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
        )
        try:
            sess = SerialSession(proc, log_path)
            pos = sess.wait_for("BB-INTERACTIVE-READY", timeout)
            pos = sess.wait_for(PROMPT, 30, start_pos=pos)

            # 1. Start a foreground job and suspend it with real Ctrl-Z (0x1A).
            sess.send(b"sleep 30\n")
            sess.drain(0.6)
            sess.send(b"\x1a")
            pos = sess.wait_for("Stopped", 15, start_pos=pos)
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)

            # 2. Resume the stopped job in the background with `bg`.
            sess.send(b"bg && echo BB-BG-OK\n")
            pos = sess.wait_for("BB-BG-OK", 15, start_pos=pos)
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)

            # 3. Bring it back to the foreground with `fg` and interrupt with Ctrl-C (0x03).
            sess.send(b"fg\n")
            sess.drain(0.5)
            sess.send(b"\x03")
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)

            # 4. Confirm the shell survived ^C, write persistence token via glibc echo, sync, exit 0.
            sess.send(
                b"echo BB-FG-CTRLC-OK && "
                b"/mnt/test/glibc/bin/echo NILIX-DYN-TOKEN-67 > /mnt/test/persist.txt && "
                b"touch /mnt/test/boot2.flag && "
                b"sync && "
                b"echo BB-INTERACTIVE-OK && "
                b"exit 0\n"
            )
            pos = sess.wait_for("BB-INTERACTIVE-OK", 20, start_pos=pos)
            sess.wait_for_regex(PID1_EXIT_RE, 20, start_pos=pos)
            sess.drain(0.3)
            return sess.buf
        finally:
            stop_qemu(proc)


def run_boot2(
    esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str, timeout: int, run_dir: Path
) -> str:
    log_path = run_dir / "boot2.serial.log"
    err_path = run_dir / "boot2.qemu.stderr"
    log_path.write_text("", encoding="utf-8")
    with err_path.open("wb") as errf:
        proc = subprocess.Popen(
            qemu_cmd(esp, disk, ovmf, cpus, mem, accel),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
        )
        try:
            sess = SerialSession(proc, log_path)
            pos = sess.wait_for("BB-BOOT2-DONE", timeout)
            sess.wait_for_regex(PID1_EXIT_RE, 20, start_pos=pos)
            sess.drain(0.3)
            return sess.buf
        finally:
            stop_qemu(proc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp", type=Path, default=ROOT / "esp-busybox")
    parser.add_argument(
        "--busybox",
        type=Path,
        default=ROOT / "target/conformance/build/busybox-dyn/busybox",
    )
    parser.add_argument("--ovmf", default=None)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", default="512M")
    parser.add_argument("--accel", choices=("tcg", "kvm"), default="tcg")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "target/conformance/artifacts")
    args = parser.parse_args()

    try:
        ovmf = find_ovmf(args.ovmf)
        if not (args.esp / "kernel.elf").is_file():
            raise RuntimeError(f"missing BusyBox gate kernel image: {args.esp / 'kernel.elf'}")
        if not args.busybox.is_file():
            raise RuntimeError(f"missing dynamic BusyBox binary: {args.busybox}")
        bb_interp = read_elf_interp(args.busybox.resolve())
        coreutils, _ = resolve_host_coreutils()
        libs = collect_shared_libraries([args.busybox.resolve(), *coreutils.values()])
    except RuntimeError as err:
        print(f"DYNAMIC-GATE BLOCKED: {err}", file=sys.stderr)
        return 2

    args.artifacts.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="dynamic-", dir=args.artifacts))
    disk_path = run_dir / "dynamic-ext3.img"

    boot1_log = ""
    boot2_log = ""
    fsck_errors: list[str] = []
    try:
        build_disk_image(args.busybox.resolve(), coreutils, libs, disk_path)
        boot1_log = run_boot1(
            args.esp.resolve(), disk_path, ovmf, args.cpus, args.mem, args.accel, args.timeout, run_dir
        )
        verify_ext3_clean(disk_path, run_dir, "boot1")
        boot2_log = run_boot2(
            args.esp.resolve(), disk_path, ovmf, args.cpus, args.mem, args.accel, args.timeout, run_dir
        )
        verify_ext3_clean(disk_path, run_dir, "boot2")
    except Exception as exc:  # noqa: BLE001 - preserve full diagnostics in artifact report
        fsck_errors.append(str(exc))
    finally:
        disk_path.unlink(missing_ok=True)

    ev = evaluate_dynamic_logs(boot1_log, boot2_log)
    all_errors = list(ev.errors) + fsck_errors
    report = {
        "ok": not all_errors,
        "busybox_interp": bb_interp,
        "coreutils": sorted(coreutils.keys()),
        "staged_libs": {k: str(v) for k, v in sorted(libs.items())},
        "cpus": args.cpus,
        "mem": args.mem,
        "accel": args.accel,
        "errors": all_errors,
        "artifacts": str(run_dir),
    }
    (run_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not all_errors:
        print(
            f"DYNAMIC-GATE OK (busybox={bb_interp}, coreutils={len(coreutils)} glibc ET_DYN, "
            f"libs={len(libs)}, cpus={args.cpus}, accel={args.accel})"
        )
        return 0

    for err in all_errors:
        print(f"DYNAMIC-GATE ERROR: {err}", file=sys.stderr)
    print(f"DYNAMIC-GATE FAIL artifacts={run_dir}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
