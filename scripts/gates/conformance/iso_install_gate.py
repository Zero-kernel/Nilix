#!/usr/bin/env python3
"""Nilix End-to-End Live ISO -> Blank Disk Install -> Cold Reboot QEMU Gate.

Phase 2 verification gate exercising the complete Linux-distro installation lifecycle:
  Boot #1: Boot QEMU from UEFI Live ISO (`-cdrom`) + blank 128 MiB VirtIO disk (`target.img`).
           Guest runs native Rust `nilix-install --auto --disk /dev/vda --hostname nilix-installed`:
             - Writes Protective MBR + Primary/Backup UEFI GPT (p1=36 MiB FAT32 ESP, p2=Ext2 Root)
             - Invokes `BLKRRPART` to expose `/dev/vda1` and `/dev/vda2` live
             - Formats `/dev/vda1` (FAT32) and `/dev/vda2` (Ext2)
             - Copies live FHS rootfs + writes `/etc/{hostname,fstab,os-release,nilix-installed}`
             - Installs `BOOTX64.EFI`, `kernel.elf`, and `\\loader\\nilix.cfg` (`root=PARTUUID=...`)
  Host Check #1: Validates GPT headers, `mdir` on FAT32 ESP, and `e2fsck -fn` on Ext2 root.
  Boot #2: Removes the ISO completely and cold-boots QEMU using ONLY `target.img`.
           OVMF boots p1 ESP -> `\\loader\\nilix.cfg` -> `\\kernel.elf` -> mounts p2 via `PARTUUID`
           -> PID 1 `/mnt/sbin/nilix-init` -> verifies hostname, `/proc/cmdline`, services,
           network, dynamic musl C, OCI container, and writes persistent file on Ext2.
  Host Check #2: Re-runs `e2fsck -fn` (0 errors) and confirms persistence file via `debugfs`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import selectors
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/iso"))
sys.path.insert(0, str(ROOT / "scripts/gates/stress"))
import build_live_iso  # noqa: E402
import stress_protocol  # noqa: E402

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
INSTALL_COMPLETE_RE = re.compile(
    r"^NILIX-INSTALL-COMPLETE\s+disk=(\S+)\s+esp=(\S+)\s+root=(\S+)\s+"
    r"esp_partuuid=([0-9a-f-]+)\s+root_partuuid=([0-9a-f-]+)\s+hostname=(\S+)\r?$",
    re.MULTILINE,
)
LO_UP_RE = re.compile(r"^lo\s+UP,RUNNING\s+addr=127\.0\.0\.1\b", re.MULTILINE)
ETH0_UP_RE = re.compile(r"^eth0\s+UP,RUNNING\s+addr=10\.0\.2\.15\b", re.MULTILINE)

LIVE_INSTALL_SCRIPT = """#!/usr/bin/nilix-sh
set -e

echo "=== [INSTALL-1/2] Discovering target disks ==="
nilix-install list

echo "=== [INSTALL-2/2] Running unattended UEFI GPT installation to /dev/vda ==="
nilix-install --auto --disk /dev/vda --esp-mb 264 --hostname nilix-installed --boot-timeout 0 --target-boot-script /etc/nilix/post-install-verify.sh
echo "LIVE-INSTALL-SCRIPT-OK"
"""

POST_INSTALL_VERIFY_SCRIPT = """#!/usr/bin/nilix-sh
set -e

echo "=== [INSTALLED-1/5] /proc/cmdline & installed metadata ==="
read INST_CMDLINE < /proc/cmdline
echo "INSTALLED-CMDLINE: $INST_CMDLINE"
test -f /etc/nilix-installed
test -f /etc/fstab
test -f /etc/os-release
echo "INSTALLED-METADATA-OK"

echo "=== [INSTALLED-2/5] nilixctl IPC, hostname & services ==="
nilixctl ping
nilixctl status heartbeat
nilixctl sysinfo
echo "INSTALLED-INIT-IPC-OK"

echo "=== [INSTALLED-3/5] nilix-net status ==="
nilix-net status
echo "INSTALLED-NET-OK"

echo "=== [INSTALLED-4/5] dynamic musl C & OCI container on installed Ext2 ==="
musl-dyn-hello installed-boot
nilix-run run --bundle /opt/oci-demo installed-ctr
echo "INSTALLED-WORKLOAD-OK"

echo "=== [INSTALLED-5/5] Persistent write to installed Ext2 ==="
echo "INSTALLED-COLD-REBOOT-PERSIST-OK" > /var/log/nilix/installed-boot-ok.txt
test -s /var/log/nilix/installed-boot-ok.txt
echo "INSTALLED-COLD-REBOOT-SCRIPT-OK"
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


def run_qemu_until_exit(cmd: list[str], timeout_secs: int) -> str:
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
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout_secs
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
    return b"".join(chunks).decode("utf-8", errors="replace")


def _verify_gpt_header_and_table(
    f,
    *,
    header_lba: int,
    expected_alt_lba: int,
    label: str,
) -> tuple[bytes, int, int]:
    f.seek(header_lba * 512)
    hdr = f.read(512)
    if len(hdr) < 92 or hdr[:8] != b"EFI PART":
        raise AssertionError(f"target disk {label} GPT missing EFI PART signature")
    header_size = struct.unpack_from("<I", hdr, 12)[0]
    if header_size < 92 or header_size > 512:
        raise AssertionError(f"target disk {label} GPT invalid header_size={header_size}")
    stored_hdr_crc = struct.unpack_from("<I", hdr, 16)[0]
    hdr_for_crc = bytearray(hdr[:header_size])
    hdr_for_crc[16:20] = b"\x00\x00\x00\x00"
    calc_hdr_crc = zlib.crc32(hdr_for_crc) & 0xFFFFFFFF
    if calc_hdr_crc != stored_hdr_crc:
        raise AssertionError(
            f"target disk {label} GPT header CRC mismatch: "
            f"calc=0x{calc_hdr_crc:08x} stored=0x{stored_hdr_crc:08x}"
        )
    my_lba, alt_lba = struct.unpack_from("<QQ", hdr, 24)
    if my_lba != header_lba or alt_lba != expected_alt_lba:
        raise AssertionError(
            f"target disk {label} GPT LBA mismatch: my_lba={my_lba} alt_lba={alt_lba}"
        )
    entries_lba = struct.unpack_from("<Q", hdr, 72)[0]
    num_entries = struct.unpack_from("<I", hdr, 80)[0]
    entry_size = struct.unpack_from("<I", hdr, 84)[0]
    stored_entries_crc = struct.unpack_from("<I", hdr, 88)[0]
    if num_entries == 0 or entry_size < 128:
        raise AssertionError(
            f"target disk {label} GPT invalid table params: num={num_entries} size={entry_size}"
        )
    f.seek(entries_lba * 512)
    table = f.read(num_entries * entry_size)
    if len(table) != num_entries * entry_size:
        raise AssertionError(f"target disk {label} GPT truncated entry array")
    calc_entries_crc = zlib.crc32(table) & 0xFFFFFFFF
    if calc_entries_crc != stored_entries_crc:
        raise AssertionError(
            f"target disk {label} GPT entries CRC mismatch: "
            f"calc=0x{calc_entries_crc:08x} stored=0x{stored_entries_crc:08x}"
        )
    return table, num_entries, entry_size


def parse_gpt_partitions(disk_path: Path) -> list[tuple[int, int, str]]:
    """Validate primary + backup GPT headers/CRCs and return (start_lba, sector_count, uuid)."""
    disk_size = disk_path.stat().st_size
    if disk_size < 68 * 512 or disk_size % 512 != 0:
        raise AssertionError(f"invalid target disk size: {disk_size}")
    last_lba = (disk_size // 512) - 1
    with disk_path.open("rb") as f:
        primary_table, num_entries, entry_size = _verify_gpt_header_and_table(
            f,
            header_lba=1,
            expected_alt_lba=last_lba,
            label="primary",
        )
        backup_table, b_num, b_size = _verify_gpt_header_and_table(
            f,
            header_lba=last_lba,
            expected_alt_lba=1,
            label="backup",
        )
        if b_num != num_entries or b_size != entry_size or backup_table != primary_table:
            raise AssertionError("target disk primary and backup GPT entry arrays diverge")
        table = primary_table

    order = [3, 2, 1, 0, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15]
    parts: list[tuple[int, int, str]] = []
    for idx in range(num_entries):
        e = table[idx * entry_size : (idx + 1) * entry_size]
        if all(b == 0 for b in e[:16]):
            continue
        raw_guid = e[16:32]
        hex_str = "".join(f"{raw_guid[i]:02x}" for i in order)
        uuid_str = f"{hex_str[0:8]}-{hex_str[8:12]}-{hex_str[12:16]}-{hex_str[16:20]}-{hex_str[20:32]}"
        start_lba, end_lba = struct.unpack_from("<QQ", e, 32)
        parts.append((start_lba, end_lba - start_lba + 1, uuid_str))
    return parts


def extract_slice(disk_path: Path, start_lba: int, sector_count: int, out_path: Path) -> None:
    with disk_path.open("rb") as src, out_path.open("wb") as dst:
        src.seek(start_lba * 512)
        rem = sector_count * 512
        while rem > 0:
            chunk = src.read(min(rem, 1024 * 1024))
            if not chunk:
                break
            dst.write(chunk)
            rem -= len(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(description="Nilix ISO-to-disk install & cold reboot gate")
    parser.add_argument("--esp", type=Path, default=ROOT / "esp")
    parser.add_argument("--dist", type=Path, default=None)
    parser.add_argument("--version", type=str, default=build_live_iso.DEFAULT_VERSION)
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", type=str, default="512M")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)
    cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if accel == "kvm" else "")

    with tempfile.TemporaryDirectory(prefix="nilix-install-gate-") as td:
        td_path = Path(td)
        live_script = td_path / "live-install.sh"
        live_script.write_text(LIVE_INSTALL_SCRIPT, encoding="utf-8")
        os.chmod(live_script, 0o755)

        post_script = td_path / "post-install-verify.sh"
        post_script.write_text(POST_INSTALL_VERIFY_SCRIPT, encoding="utf-8")
        os.chmod(post_script, 0o755)

        iso_path = td_path / "nilix-live-install.iso"
        dist_dir = args.dist if args.dist is not None else (ROOT / "target/userspace-dist")
        build_live_iso.build_live_iso(
            esp_dir=args.esp,
            out_iso=iso_path,
            dist_dir=dist_dir,
            version=args.version,
            boot_script=live_script,
            timeout_secs=0,
            extra_cmdline="nilix.install_gate=1",
            volume_id="NILIX_LIVE",
            reuse_prebuilt_dist=args.dist is not None,
            extra_rootfs_files={"etc/nilix/post-install-verify.sh": (post_script, 0o755)},
        )

        # Create completely blank 384 MiB sparse target VirtIO disk image
        # (264 MiB 4 KiB-cluster FAT32 ESP + ~118 MiB Ext3 root).
        target_disk = td_path / "target.img"
        with target_disk.open("wb") as f:
            f.truncate(384 * 1024 * 1024)

        # ---- Boot #1: Live ISO -> Blank Disk Installation ----
        boot1_cmd = [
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
            "-drive",
            f"file={target_disk},format=raw,if=virtio",
            "-netdev",
            "user,id=net0",
            "-device",
            "virtio-net-pci,netdev=net0",
        ]
        print(f"[iso-install-gate] [Boot #1/2] Installing from Live ISO to blank 384 MiB VirtIO disk ({accel})...")
        log1 = run_qemu_until_exit(boot1_cmd, args.timeout)

        fatal1 = FATAL_RE.search(log1)
        exit1 = PID1_EXIT_RE.search(log1)
        inst_match = INSTALL_COMPLETE_RE.search(log1)
        if (
            fatal1
            or not exit1
            or int(exit1.group(1)) != 0
            or not inst_match
            or "LIVE-INSTALL-SCRIPT-OK" not in log1
            or "CI-EXIT pid=1 code=0 stage=teardown-complete" not in log1
        ):
            print("=== [iso-install-gate] Boot #1 (Install) FAILED ===", file=sys.stderr)
            print(log1[-8000:], file=sys.stderr)
            return 1

        esp_uuid = inst_match.group(4)
        root_uuid = inst_match.group(5)
        print(f"[iso-install-gate] [Boot #1/2] PASS (ESP={esp_uuid}, Root={root_uuid})")

        # ---- Host Forensic Check #1: GPT + FAT32 ESP + e2fsck on Ext2 ----
        parts = parse_gpt_partitions(target_disk)
        assert len(parts) == 2, f"expected 2 GPT partitions, found {len(parts)}"
        (esp_lba, esp_secs, found_esp_uuid), (root_lba, root_secs, found_root_uuid) = parts
        assert found_esp_uuid == esp_uuid, f"ESP GUID mismatch: {found_esp_uuid} != {esp_uuid}"
        assert found_root_uuid == root_uuid, f"Root GUID mismatch: {found_root_uuid} != {root_uuid}"

        esp_slice = td_path / "p1_esp.img"
        root_slice = td_path / "p2_root.img"
        extract_slice(target_disk, esp_lba, esp_secs, esp_slice)
        extract_slice(target_disk, root_lba, root_secs, root_slice)

        mdir_out = subprocess.check_output(
            ["mdir", "-i", str(esp_slice), "::/", "::/EFI/BOOT", "::/loader"],
            text=True,
            env={**os.environ, "MTOOLS_SKIP_CHECK": "1"},
        )
        for expected_file in ("BOOTX64", "KERNEL", "NILIX"):
            if expected_file not in mdir_out.upper():
                raise AssertionError(f"ESP missing {expected_file}:\n{mdir_out}")
        probe1 = stress_protocol.probe_journal(root_slice)
        assert probe1["journal_start"] == 0, f"journal not quiescent after install: {probe1}"
        stress_protocol.strip_private_journal_bits(root_slice)
        subprocess.run(["e2fsck", "-fn", str(root_slice)], check=True)
        print("[iso-install-gate] [Host Check #1] PASS (GPT CRC + FAT32 ESP + quiescent JBD2 + e2fsck -fn clean)")

        # ---- Boot #2: Remove ISO, Cold-Boot Directly From Installed Disk ONLY ----
        boot2_cmd = [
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
            "-drive",
            f"file={target_disk},format=raw,if=virtio",
            "-netdev",
            "user,id=net0",
            "-device",
            "virtio-net-pci,netdev=net0",
        ]
        print("[iso-install-gate] [Boot #2/2] Removing ISO — cold-booting installed VirtIO disk directly...")
        log2 = run_qemu_until_exit(boot2_cmd, args.timeout)

        fatal2 = FATAL_RE.search(log2)
        exit2 = PID1_EXIT_RE.search(log2)
        cmdline_m = re.search(r"^INSTALLED-CMDLINE:\s*(.+?)\r?$", log2, re.MULTILINE)
        cmdline_tokens = set(cmdline_m.group(1).split()) if cmdline_m else set()

        required_boot2 = [
            "INSTALLED-METADATA-OK",
            "state: running",
            "host=nilix-installed",
            f"Distro: Nilix OS {args.version} Installed x86_64",
            "INSTALLED-INIT-IPC-OK",
            "INSTALLED-NET-OK",
            "MUSL-DYN-HELLO-OK tag=installed-boot host=nilix-installed",
            "INSTALLED-WORKLOAD-OK",
            "INSTALLED-COLD-REBOOT-SCRIPT-OK",
            "CI-EXIT pid=1 code=0 stage=teardown-complete",
        ]
        missing2 = [m for m in required_boot2 if m not in log2]
        if f"root=PARTUUID={root_uuid}" not in cmdline_tokens:
            missing2.append(f"INSTALLED-CMDLINE token root=PARTUUID={root_uuid}")
        if not LO_UP_RE.search(log2):
            missing2.append("lo UP,RUNNING addr=127.0.0.1")
        if not ETH0_UP_RE.search(log2):
            missing2.append("eth0 UP,RUNNING addr=10.0.2.15")

        if fatal2 or missing2 or not exit2 or int(exit2.group(1)) != 0:
            print("=== [iso-install-gate] Boot #2 (Installed Disk Cold Reboot) FAILED ===", file=sys.stderr)
            print(log2[-8000:], file=sys.stderr)
            if fatal2:
                print(f"FATAL: {fatal2.group(0)!r}", file=sys.stderr)
            if missing2:
                print(f"Missing markers: {missing2}", file=sys.stderr)
            return 1

        # ---- Host Forensic Check #2: Post-Reboot e2fsck + Persistence Verification ----
        root_slice2 = td_path / "p2_root_after.img"
        extract_slice(target_disk, root_lba, root_secs, root_slice2)
        probe2 = stress_protocol.probe_journal(root_slice2)
        assert probe2["journal_start"] == 0, f"journal not quiescent after cold reboot: {probe2}"
        stress_protocol.strip_private_journal_bits(root_slice2)
        subprocess.run(["e2fsck", "-fn", str(root_slice2)], check=True)
        persisted = subprocess.check_output(
            ["debugfs", "-R", "cat /var/log/nilix/installed-boot-ok.txt", str(root_slice2)],
            text=True,
        )
        if "INSTALLED-COLD-REBOOT-PERSIST-OK" not in persisted:
            raise AssertionError(f"missing persistence token on installed rootfs: {persisted!r}")

        print("[iso-install-gate] PASS: Live ISO -> GPT+FAT32+Ext3 install -> ISO removed -> cold reboot via PARTUUID -> e2fsck clean!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
