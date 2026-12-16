#!/usr/bin/env python3
"""Nilix P0 Bootloader Schema v2 & Fail-Safe Rollback QEMU/OVMF Verification Gate.

Verifies end-to-end inside real QEMU + OVMF firmware against real GPT + FAT32 ESP
disk images:
  1. Schema v2 with 16 entries (`default g0012` by ID) + kernel SHA-256 check
     on a 48 MiB legacy-sized ESP.
  2. Corrupt `\\loader\\nilix.cfg` fail-safe recovery via `\\loader\\nilix.cfg.bak`.
  3. Tampered `kernel_sha256` instant failover to `known_good` with
     `nilix.rollback_from=<failed_id>`.
  4. Persistent `\\loader\\boot-tries.cfg` decrement (`2 -> 1 -> 0`) and automatic
     rollback on Boot 3 across three real QEMU boots on a 256 MiB ESP.
  5. Both `nilix.cfg` and `nilix.cfg.bak` corrupt -> emergency recovery boot
     from `\\nilix\\fallback\\kernel.elf` with `nilix.mode=recovery`.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"
SECTOR_SIZE = 512
PART_START_LBA = 2048  # 1 MiB alignment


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_checked(cmd: list[str], input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout: {res.stdout.decode('utf-8', errors='replace')}\n"
            f"stderr: {res.stderr.decode('utf-8', errors='replace')}"
        )
    return res


def create_gpt_esp_image(
    disk_path: Path,
    esp_mb: int,
    efi_bin: Path,
    files: dict[str, bytes | Path],
) -> tuple[Path, int]:
    """Create a real GPT disk image with a single FAT32 ESP partition."""
    # Reserve 1 MiB before + 1 MiB after for GPT primary/backup headers.
    total_mb = esp_mb + 2
    part_offset = PART_START_LBA * SECTOR_SIZE
    part_sectors = (esp_mb * 1024 * 1024) // SECTOR_SIZE

    with disk_path.open("wb") as fh:
        fh.truncate(total_mb * 1024 * 1024)

    sfdisk_script = (
        "label: gpt\n"
        f"start={PART_START_LBA}, size={part_sectors}, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name=\"NILIX-ESP\"\n"
    ).encode("ascii")
    run_checked(["sfdisk", "--quiet", str(disk_path)], input_bytes=sfdisk_script)

    img_spec = f"{disk_path}@@{part_offset}"
    run_checked(["mformat", "-i", img_spec, "-F", "-v", "NILIXESP", "::"])

    created_dirs: set[str] = set()

    def ensure_dir(rel_dir: str) -> None:
        parts = [p for p in rel_dir.strip("/").split("/") if p]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            if cur not in created_dirs:
                run_checked(["mmd", "-i", img_spec, f"::/{cur}"])
                created_dirs.add(cur)

    ensure_dir("EFI/BOOT")
    run_checked(["mcopy", "-i", img_spec, str(efi_bin), "::/EFI/BOOT/BOOTX64.EFI"])

    with tempfile.TemporaryDirectory(prefix="nilix-esp-stage-") as stage_dir:
        stage_root = Path(stage_dir)
        for idx, (rel_path, content) in enumerate(files.items()):
            norm = rel_path.replace("\\", "/").lstrip("/")
            parent = "/".join(norm.split("/")[:-1])
            if parent:
                ensure_dir(parent)
            if isinstance(content, Path):
                src = content
            else:
                src = stage_root / f"blob_{idx}"
                src.write_bytes(content)
            run_checked(["mcopy", "-o", "-i", img_spec, str(src), f"::/{norm}"])

    return disk_path, part_offset


def read_esp_file(disk_path: Path, part_offset: int, rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/").lstrip("/")
    img_spec = f"{disk_path}@@{part_offset}"
    res = subprocess.run(
        ["mtype", "-i", img_spec, f"::/{norm}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if res.returncode != 0:
        return None
    return res.stdout.decode("utf-8", errors="replace")


def boot_once_qemu(
    qemu: str,
    ovmf: Path,
    accel: str,
    disk_path: Path,
    timeout_secs: float,
) -> str:
    cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if accel == "kvm" else "")
    cmd = [
        qemu,
        "-machine",
        f"q35,accel={accel}",
        "-cpu",
        cpu_arg,
        "-smp",
        "2",
        "-m",
        "512M",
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
        f"format=raw,file={disk_path},if=virtio",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    chunks: list[bytes] = []
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout_secs
    grace_deadline: float | None = None
    acc = b""
    try:
        while True:
            now = time.monotonic()
            stop_at = min(deadline, grace_deadline) if grace_deadline is not None else deadline
            if now >= stop_at:
                break
            events = sel.select(timeout=max(0.02, min(0.25, stop_at - now)))
            if events:
                data = os.read(fd, 4096)
                if not data:
                    break
                chunks.append(data)
                acc = (acc[-2048:] + data) if len(acc) > 2048 else (acc + data)
                # Wait for real kernel entry (after ExitBootServices + CR3 switch) or panic.
                if grace_deadline is None and (
                    b"Kernel _start entered" in acc
                    or b"BOOTLOADER PANIC" in acc
                    or b"KERNEL PANIC" in acc
                ):
                    grace_deadline = time.monotonic() + 0.5
            elif proc.poll() is not None:
                while True:
                    rest = os.read(fd, 4096)
                    if not rest:
                        break
                    chunks.append(rest)
                break
    finally:
        sel.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    return b"".join(chunks).decode("utf-8", errors="replace")


def assert_boot_ok(scenario: str, log: str, required_substrings: list[str]) -> None:
    for fatal in ("BOOTLOADER PANIC", "KERNEL PANIC", "panicked at", "triple fault"):
        if fatal in log:
            raise AssertionError(
                f"[{scenario}] unexpected fatal marker {fatal!r}!\n--- LOG ---\n{log}"
            )
    if "Kernel _start entered" not in log:
        raise AssertionError(
            f"[{scenario}] control did not reach kernel (missing 'Kernel _start entered')!\n"
            f"--- LOG ---\n{log}"
        )
    for needle in required_substrings:
        if needle not in log:
            raise AssertionError(
                f"[{scenario}] missing expected marker {needle!r}\n--- LOG ---\n{log}"
            )


def run_all_scenarios(
    qemu: str,
    ovmf: Path,
    accel: str,
    efi_bin: Path,
    kernel_elf: Path,
    timeout_secs: float,
) -> None:
    kernel_digest = sha256_file(kernel_elf)
    tampered_digest = "0" * 64
    assert tampered_digest != kernel_digest

    with tempfile.TemporaryDirectory(prefix="nilix-p0-rollback-gate-") as td:
        tmp = Path(td)

        # ------------------------------------------------------------------
        # Scenario 1: Schema v2 + 16 entries + ID default + SHA-256 (48 MiB ESP)
        # Uses timeout=1 so OVMF exercises both text & GOP 16-entry scrolling UI.
        # ------------------------------------------------------------------
        print("[1/7] Testing Schema v2 with 16 entries + scrolling menu + kernel_sha256 (48 MiB legacy ESP)...")
        cfg_lines = [
            "schema 2",
            "timeout 1",
            "default g0012",
            "known_good g0011",
            "",
        ]
        for i in range(1, 17):
            role = "known-good" if i == 11 else ("active" if i == 12 else "previous")
            kpath = f"\\nilix\\gen\\g{i:04}\\kernel.elf" if i in (11, 12) else "\\kernel.elf"
            cfg_lines.extend(
                [
                    f"entry Nilix Rolling Gen {i:02d}",
                    f"    id g{i:04}",
                    f"    role {role}",
                    f"    kernel {kpath}",
                    f"    kernel_sha256 {kernel_digest}",
                    f"    cmdline console=ttyS0 selftest=0 nilix.gen=g{i:04}",
                    "",
                ]
            )
        disk1, _ = create_gpt_esp_image(
            tmp / "s1.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": "\n".join(cfg_lines).encode("utf-8"),
                "nilix/gen/g0012/kernel.elf": kernel_elf,
            },
        )
        log1 = boot_once_qemu(qemu, ovmf, accel, disk1, timeout_secs)
        assert_boot_ok(
            "s1_16_entries_sha256",
            log1,
            [
                "Selected boot entry [12]: Nilix Rolling Gen 12",
                "Kernel SHA-256 verified for \\nilix\\gen\\g0012\\kernel.elf",
                "nilix.gen=g0012",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 2: Corrupt nilix.cfg -> fail-safe recovery via nilix.cfg.bak
        # ------------------------------------------------------------------
        print("[2/7] Testing corrupt \\loader\\nilix.cfg -> .bak fail-safe recovery...")
        bak_cfg = (
            "schema 2\n"
            "timeout 0\n"
            "default g0005\n"
            "entry Nilix Backup Gen 05\n"
            "    id g0005\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0005\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0005\n"
        ).encode("utf-8")
        disk2, _ = create_gpt_esp_image(
            tmp / "s2.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": b"CORRUPT GARBAGE %%% NO ENTRIES HERE\n",
                "loader/nilix.cfg.bak": bak_cfg,
                "nilix/gen/g0005/kernel.elf": kernel_elf,
            },
        )
        log2 = boot_once_qemu(qemu, ovmf, accel, disk2, timeout_secs)
        assert_boot_ok(
            "s2_corrupt_cfg_bak_recovery",
            log2,
            [
                "WARN: primary nilix.cfg corrupt, using .bak",
                "Selected boot entry [1]: Nilix Backup Gen 05",
                "nilix.gen=g0005",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 3: Tampered kernel_sha256 -> instant failover to known_good
        # ------------------------------------------------------------------
        print("[3/7] Testing tampered kernel_sha256 -> instant failover to known_good...")
        cfg3 = (
            "schema 2\n"
            "timeout 0\n"
            "default g0042\n"
            "known_good g0041\n\n"
            "entry Nilix Staged Tampered\n"
            "    id g0042\n"
            "    role staged\n"
            "    tries 3\n"
            "    kernel \\nilix\\gen\\g0042\\kernel.elf\n"
            f"    kernel_sha256 {tampered_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0042\n\n"
            "entry Nilix Known Good\n"
            "    id g0041\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0041\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0041\n"
        ).encode("utf-8")
        disk3, _ = create_gpt_esp_image(
            tmp / "s3.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": cfg3,
                "nilix/gen/g0042/kernel.elf": kernel_elf,
                "nilix/gen/g0041/kernel.elf": kernel_elf,
            },
        )
        log3 = boot_once_qemu(qemu, ovmf, accel, disk3, timeout_secs)
        assert_boot_ok(
            "s3_tampered_sha256_failover",
            log3,
            [
                "Kernel SHA-256 mismatch for \\nilix\\gen\\g0042\\kernel.elf",
                "P0 fail-safe rollback: attempting known_good (Nilix Known Good)",
                "Kernel SHA-256 verified for \\nilix\\gen\\g0041\\kernel.elf",
                "nilix.gen=g0041 nilix.rollback_from=g0042",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 4: Persistent boot-tries.cfg (2 -> 1 -> 0 -> auto-rollback)
        #             on a 256 MiB default ESP across 3 real QEMU boots
        # ------------------------------------------------------------------
        print("[4/7] Testing persistent boot-tries decrement (2->1->0->rollback) on 256 MiB ESP...")
        cfg4 = (
            "schema 2\n"
            "timeout 0\n"
            "default g0042\n"
            "known_good g0041\n\n"
            "entry Nilix Staged Rolling\n"
            "    id g0042\n"
            "    role staged\n"
            "    tries 2\n"
            "    kernel \\nilix\\gen\\g0042\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0042\n\n"
            "entry Nilix Known Good\n"
            "    id g0041\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0041\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0041\n"
        ).encode("utf-8")
        disk4, off4 = create_gpt_esp_image(
            tmp / "s4.img",
            esp_mb=256,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": cfg4,
                "nilix/gen/g0042/kernel.elf": kernel_elf,
                "nilix/gen/g0041/kernel.elf": kernel_elf,
            },
        )
        # Boot 1: tries 2 -> 1
        log4_b1 = boot_once_qemu(qemu, ovmf, accel, disk4, timeout_secs)
        assert_boot_ok(
            "s4_boot1",
            log4_b1,
            [
                "Boot tries updated for g0042: remaining=1",
                "nilix.gen=g0042",
                "U55-6: Boot page tables verified",
            ],
        )
        tries_after_b1 = read_esp_file(disk4, off4, "loader/boot-tries.cfg") or ""
        if not re.search(r"^g0042\s+1\s*$", tries_after_b1, re.MULTILINE):
            raise AssertionError(f"[s4_boot1] expected 'g0042 1' in boot-tries.cfg, got:\n{tries_after_b1}")

        # Boot 2: tries 1 -> 0
        log4_b2 = boot_once_qemu(qemu, ovmf, accel, disk4, timeout_secs)
        assert_boot_ok(
            "s4_boot2",
            log4_b2,
            [
                "Boot tries updated for g0042: remaining=0",
                "nilix.gen=g0042",
                "U55-6: Boot page tables verified",
            ],
        )
        tries_after_b2 = read_esp_file(disk4, off4, "loader/boot-tries.cfg") or ""
        if not re.search(r"^g0042\s+0\s*$", tries_after_b2, re.MULTILINE):
            raise AssertionError(f"[s4_boot2] expected 'g0042 0' in boot-tries.cfg, got:\n{tries_after_b2}")

        # Boot 3: tries == 0 -> automatic rollback to g0041!
        log4_b3 = boot_once_qemu(qemu, ovmf, accel, disk4, timeout_secs)
        assert_boot_ok(
            "s4_boot3_auto_rollback",
            log4_b3,
            [
                "P0 auto-rollback triggered: g0042 exhausted tries",
                "Selected boot entry [2]: Nilix Known Good",
                "nilix.gen=g0041 nilix.rollback_from=g0042",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 5: Both nilix.cfg & nilix.cfg.bak corrupt -> fallback kernel
        # ------------------------------------------------------------------
        print("[5/7] Testing dual-config corruption -> \\nilix\\fallback\\kernel.elf recovery...")
        disk5, _ = create_gpt_esp_image(
            tmp / "s5.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": b"broken primary\n",
                "loader/nilix.cfg.bak": b"broken backup\n",
                "nilix/fallback/kernel.elf": kernel_elf,
            },
        )
        log5 = boot_once_qemu(qemu, ovmf, accel, disk5, timeout_secs)
        assert_boot_ok(
            "s5_emergency_fallback",
            log5,
            [
                "synthesizing emergency recovery entry for \\nilix\\fallback\\kernel.elf",
                "Selected boot entry [1]: Nilix OS Emergency Recovery (Fallback Kernel)",
                "nilix.mode=recovery",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 6: Truncated ELF (valid header, PT_LOAD past EOF) -> failover
        # ------------------------------------------------------------------
        print("[6/7] Testing truncated ELF (PT_LOAD past EOF) -> clean failover to known_good...")
        full_kernel_bytes = kernel_elf.read_bytes()
        truncated_kernel = full_kernel_bytes[:8192]
        cfg6 = (
            "schema 2\n"
            "timeout 0\n"
            "default g0050\n"
            "known_good g0049\n\n"
            "entry Nilix Truncated Kernel\n"
            "    id g0050\n"
            "    role staged\n"
            "    tries 2\n"
            "    kernel \\nilix\\gen\\g0050\\kernel.elf\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0050\n\n"
            "entry Nilix Healthy Known Good\n"
            "    id g0049\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0049\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0049\n"
        ).encode("utf-8")
        disk6, _ = create_gpt_esp_image(
            tmp / "s6.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": cfg6,
                "nilix/gen/g0050/kernel.elf": truncated_kernel,
                "nilix/gen/g0049/kernel.elf": kernel_elf,
            },
        )
        log6 = boot_once_qemu(qemu, ovmf, accel, disk6, timeout_secs)
        assert_boot_ok(
            "s6_truncated_elf_failover",
            log6,
            [
                "ELF PT_LOAD segment extends past EOF",
                "P0 fail-safe rollback: attempting known_good (Nilix Healthy Known Good)",
                "nilix.gen=g0049 nilix.rollback_from=g0050",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")

        # ------------------------------------------------------------------
        # Scenario 7: Corrupt primary boot-tries.cfg -> recover from .bak
        # ------------------------------------------------------------------
        print("[7/7] Testing corrupt boot-tries.cfg -> recover exhausted state from .bak...")
        cfg7 = (
            "schema 2\n"
            "timeout 0\n"
            "default g0060\n"
            "known_good g0059\n\n"
            "entry Nilix Staged Exhausted In Bak\n"
            "    id g0060\n"
            "    role staged\n"
            "    tries 3\n"
            "    kernel \\nilix\\gen\\g0060\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0060\n\n"
            "entry Nilix Stable Gen 59\n"
            "    id g0059\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0059\\kernel.elf\n"
            f"    kernel_sha256 {kernel_digest}\n"
            "    cmdline console=ttyS0 selftest=0 nilix.gen=g0059\n"
        ).encode("utf-8")
        disk7, _ = create_gpt_esp_image(
            tmp / "s7.img",
            esp_mb=48,
            efi_bin=efi_bin,
            files={
                "loader/nilix.cfg": cfg7,
                "loader/boot-tries.cfg": b"CORRUPT GARBAGE\n",
                "loader/boot-tries.cfg.bak": b"# backup\ng0060 0\n",
                "nilix/gen/g0060/kernel.elf": kernel_elf,
                "nilix/gen/g0059/kernel.elf": kernel_elf,
            },
        )
        log7 = boot_once_qemu(qemu, ovmf, accel, disk7, timeout_secs)
        assert_boot_ok(
            "s7_boot_tries_bak_recovery",
            log7,
            [
                "Recovered retry counters from \\loader\\boot-tries.cfg.bak",
                "P0 auto-rollback triggered: g0060 exhausted tries",
                "nilix.gen=g0059 nilix.rollback_from=g0060",
                "U55-6: Boot page tables verified",
            ],
        )
        print("      PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description="Nilix P0 Bootloader Rollback QEMU Gate")
    parser.add_argument(
        "--efi",
        type=Path,
        default=ROOT / "bootloader-target/x86_64-unknown-uefi/release/bootloader.efi",
    )
    parser.add_argument(
        "--kernel",
        type=Path,
        default=None,
        help="Path to a valid Nilix PIE kernel.elf (defaults to esp/kernel.elf or esp-kcov/kernel.elf)",
    )
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    if not args.efi.is_file():
        raise FileNotFoundError(f"bootloader EFI binary not found: {args.efi}")

    kernel = args.kernel
    if kernel is None:
        for cand in (ROOT / "esp/kernel.elf", ROOT / "esp-kcov/kernel.elf"):
            if cand.is_file():
                kernel = cand
                break
    if kernel is None or not kernel.is_file():
        raise FileNotFoundError("kernel.elf not found (run `make build` or pass --kernel)")

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)

    print(f"=== Nilix P0 Bootloader Rollback Gate ({accel}, efi={args.efi}, kernel={kernel}) ===")
    run_all_scenarios(qemu, ovmf, accel, args.efi, kernel, args.timeout)
    print("=== ALL 7 P0 BOOTLOADER ROLLBACK SCENARIOS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
