#!/usr/bin/env python3
"""Nilix P1 Rolling Kernel Package, Ed25519 Verification & `nilixctl kernel` QEMU/OVMF Gate.

End-to-end verification combining:
  - `scripts/distro/nkpkg.py` (deterministic `.nkpkg.tar.zst`, Ed25519 signing)
  - `nilixctl kernel` (`update`, `confirm`, `rollback`, `pin`, `gc`, `status`)
  - Real 256 MiB GPT + FAT32 ESP disk images booted under QEMU + OVMF with the
    real Nilix UEFI bootloader (`BOOTX64.EFI`) and Nilix kernel (`kernel.elf`).

Scenarios:
  1. Cryptographic & anti-rollback rejections via `nilixctl kernel update`:
     wrong Ed25519 pubkey, tampered `index.json`, expired `expires_at`,
     sequence downgrade, and tampered `.nkpkg.tar.zst` SHA-256.
  2. `g0001 -> g0002` rolling update on a 256 MiB ESP -> real QEMU/OVMF boot
     with SHA-256 verification & `boot-tries.cfg` decrement -> `confirm`.
  3. Tampered staged `g0003` -> real QEMU/OVMF SHA-256 instant failover to
     `g0002` (`nilix.rollback_from=g0003`) -> `confirm` taints `g0003`.
  4. Manual `nilixctl kernel rollback --to g0001` -> real QEMU/OVMF boot of `g0001`.
  5. Capacity-aware GC (`256 MiB` keep=5 vs legacy `48 MiB` keep=2) + `pin` protection.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
NKPKG = ROOT / "scripts/distro/nkpkg.py"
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


def run_cmd(
    cmd: list[str],
    *,
    input_bytes: bytes | None = None,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout: {res.stdout.decode('utf-8', errors='replace')}\n"
            f"stderr: {res.stderr.decode('utf-8', errors='replace')}"
        )
    return res


def create_gpt_esp_from_dir(
    disk_path: Path,
    esp_mb: int,
    efi_bin: Path,
    esp_tree: Path,
) -> tuple[Path, int]:
    """Pack a host directory tree + BOOTX64.EFI into a real GPT FAT32 ESP disk."""
    total_mb = esp_mb + 2
    part_offset = PART_START_LBA * SECTOR_SIZE
    part_sectors = (esp_mb * 1024 * 1024) // SECTOR_SIZE

    with disk_path.open("wb") as fh:
        fh.truncate(total_mb * 1024 * 1024)

    sfdisk_script = (
        "label: gpt\n"
        f'start={PART_START_LBA}, size={part_sectors}, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name="NILIX-ESP"\n'
    ).encode("ascii")
    run_cmd(["sfdisk", "--quiet", str(disk_path)], input_bytes=sfdisk_script)

    img_spec = f"{disk_path}@@{part_offset}"
    run_cmd(["mformat", "-i", img_spec, "-F", "-v", "NILIXESP", "::"])

    created_dirs: set[str] = set()

    def ensure_dir(rel_dir: str) -> None:
        parts = [p for p in rel_dir.strip("/").split("/") if p]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            if cur not in created_dirs:
                run_cmd(["mmd", "-i", img_spec, f"::/{cur}"])
                created_dirs.add(cur)

    ensure_dir("EFI/BOOT")
    run_cmd(["mcopy", "-o", "-i", img_spec, str(efi_bin), "::/EFI/BOOT/BOOTX64.EFI"])

    for src in sorted(esp_tree.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(esp_tree).as_posix()
        if rel.upper() == "EFI/BOOT/BOOTX64.EFI":
            continue
        parent = "/".join(rel.split("/")[:-1])
        if parent:
            ensure_dir(parent)
        run_cmd(["mcopy", "-o", "-i", img_spec, str(src), f"::/{rel}"])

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


def run_nkpkg(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return run_cmd([sys.executable, str(NKPKG), *args])


def run_nilixctl(
    nilixctl: Path,
    common_args: list[str],
    sub_args: list[str],
    *,
    check: bool = True,
    empty_path: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    env = None
    if empty_path:
        env = {**os.environ, "PATH": ""}
    return run_cmd([str(nilixctl), "kernel", *sub_args, *common_args], check=check, env=env)


class _QuietHTTPHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def start_local_mirror_server(directory: Path) -> tuple[ThreadingHTTPServer, str]:
    handler = partial(_QuietHTTPHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def seed_initial_g0001(
    esp_dir: Path,
    state_dir: Path,
    config_path: Path,
    kernel_v1: Path,
    dev_pub: Path,
    keys_dir: Path,
) -> str:
    """Seed an installed 256 MiB system at g0001 (known-good, sequence=1)."""
    k1_sha = sha256_file(kernel_v1)
    for rel in ("loader", "nilix/gen/g0001", "nilix/fallback"):
        (esp_dir / rel).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kernel_v1, esp_dir / "nilix/gen/g0001/kernel.elf")
    shutil.copyfile(kernel_v1, esp_dir / "nilix/fallback/kernel.elf")
    shutil.copyfile(kernel_v1, esp_dir / "kernel.elf")

    keys_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dev_pub, keys_dir / "dev.pub")

    cfg = (
        "# Nilix OS Installed System Boot Configuration (Schema v2)\n"
        "schema 2\n"
        "timeout 0\n"
        "default g0001\n"
        "known_good g0001\n\n"
        "entry Nilix OS 1.5.0-rolling.1 (g0001, known-good)\n"
        "    id g0001\n"
        "    role known-good\n"
        "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
        f"    kernel_sha256 {k1_sha}\n"
        "    cmdline console=ttyS0 selftest=0 root=PARTUUID=11111111-2222-3333-4444-555555555555 init=/mnt/sbin/nilix-init nilix.gen=g0001\n\n"
        "entry Nilix OS Recovery\n"
        "    id recovery\n"
        "    role recovery\n"
        "    kernel \\nilix\\fallback\\kernel.elf\n"
        f"    kernel_sha256 {k1_sha}\n"
        "    cmdline console=ttyS0 selftest=0 root=PARTUUID=11111111-2222-3333-4444-555555555555 init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
    )
    (esp_dir / "loader/nilix.cfg").write_text(cfg, encoding="utf-8")
    (esp_dir / "loader/nilix.cfg.bak").write_text(cfg, encoding="utf-8")

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        'channel = "rolling"\nuserspace_channel = "verified"\nkeep_generations = 5\n',
        encoding="utf-8",
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    index_obj = {
        "schema_version": 1,
        "channel": "rolling",
        "userspace_channel": "verified",
        "last_sequence": 1,
        "next_gen_seq": 2,
        "root_partuuid": "11111111-2222-3333-4444-555555555555",
        "base_cmdline": "console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init",
        "timeout_secs": 0,
        "generations": [
            {
                "id": "g0001",
                "seq": 1,
                "version": "1.5.0-rolling.1",
                "channel": "rolling",
                "role": "known-good",
                "kernel_sha256": k1_sha,
                "initramfs_sha256": None,
                "bootinfo_version": 4,
                "kernel_abi_level": 14,
                "tries": 0,
                "pinned": False,
                "published_at": "2026-12-16T00:00:00Z",
            }
        ],
    }
    (state_dir / "index.json").write_text(
        json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
    )
    return k1_sha


def run_all_scenarios(
    qemu: str,
    ovmf: Path,
    accel: str,
    efi_bin: Path,
    kernel_bin: Path,
    nilixctl: Path,
    timeout_secs: float,
) -> None:
    base_kernel_bytes = kernel_bin.read_bytes()

    with tempfile.TemporaryDirectory(prefix="nilix-p1-gate-") as td:
        work = Path(td)
        key_src = work / "key-src"
        run_nkpkg(["keygen", "--out-dir", str(key_src), "--name", "dev"])
        run_nkpkg(["keygen", "--out-dir", str(key_src), "--name", "evil"])
        dev_key = key_src / "dev.key"
        dev_pub = key_src / "dev.pub"
        evil_pub = key_src / "evil.pub"

        # Produce distinct valid x86_64 ELF kernels by appending a non-overlapping
        # trailer after the ELF section headers so each generation has a unique SHA-256.
        kernels: dict[int, Path] = {}
        pkgs: dict[int, Path] = {}
        mirrors: dict[int, Path] = {}
        prev_idx: Path | None = None
        for seq in range(1, 8):
            kp = work / f"kernel-v{seq}.elf"
            kp.write_bytes(base_kernel_bytes + f"\x00NILIX_ROLLING_GEN_SEQ_{seq:04d}".encode("ascii"))
            kernels[seq] = kp

            m_dir = work / f"mirror-seq{seq}"
            m_dir.mkdir(parents=True, exist_ok=True)
            pkg = m_dir / f"nilix-kernel-1.5.0-rolling.{seq}-x86_64.nkpkg.tar.zst"
            run_nkpkg(
                [
                    "pack",
                    "--kernel",
                    str(kp),
                    "--version",
                    f"1.5.0-rolling.{seq}",
                    "--channel",
                    "rolling",
                    "--epoch",
                    str(1765843200 + seq * 60),
                    "--out",
                    str(pkg),
                ]
            )
            idx_args = [
                "index",
                "--channel",
                "rolling",
                "--sequence",
                str(seq),
                "--package",
                str(pkg),
                "--key",
                str(dev_key),
                "--ttl-days",
                "365",
                "--out-dir",
                str(m_dir),
            ]
            if prev_idx is not None:
                idx_args.extend(["--prev-index", str(prev_idx)])
            run_nkpkg(idx_args)
            pkgs[seq] = pkg
            mirrors[seq] = m_dir
            prev_idx = m_dir / "index.json"

        # Expired index (anti-freeze test).
        expired_dir = work / "mirror-expired"
        expired_dir.mkdir()
        shutil.copyfile(pkgs[2], expired_dir / pkgs[2].name)
        run_nkpkg(
            [
                "index",
                "--channel",
                "rolling",
                "--sequence",
                "99",
                "--package",
                str(expired_dir / pkgs[2].name),
                "--key",
                str(dev_key),
                "--published-at",
                "2020-01-01T00:00:00Z",
                "--ttl-days",
                "1",
                "--out-dir",
                str(expired_dir),
            ]
        )

        esp_dir = work / "esp"
        state_dir = work / "state"
        keys_dir = work / "etc/nilix/keys"
        config_path = work / "etc/nilix/kernel.toml"
        seed_initial_g0001(esp_dir, state_dir, config_path, kernels[1], dev_pub, keys_dir)

        common_256 = [
            "--esp",
            str(esp_dir),
            "--state",
            str(state_dir),
            "--keys",
            str(keys_dir),
            "--esp-mb",
            "256",
        ]

        # ---- Scenario 1: Cryptographic & Policy Rejections ----
        print("[1/5] Verifying Ed25519 signature, anti-freeze, anti-rollback & SHA-256 rejections...")
        # 1a. Wrong pubkey
        res = run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(mirrors[2] / "index.json"), "--key", str(evil_pub)],
            check=False,
        )
        err = res.stderr.decode("utf-8", errors="replace")
        assert res.returncode != 0, "update with untrusted pubkey must fail"
        assert "signature" in err.lower(), f"expected signature failure, got: {err!r}"

        # 1b. Tampered index.json
        tampered_dir = work / "mirror-tampered-idx"
        shutil.copytree(mirrors[2], tampered_dir)
        tampered_idx = tampered_dir / "index.json"
        tampered_idx.write_text(
            tampered_idx.read_text(encoding="utf-8").replace('"sequence": 2', '"sequence": 8'),
            encoding="utf-8",
        )
        res = run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(tampered_idx)],
            check=False,
        )
        err = res.stderr.decode("utf-8", errors="replace")
        assert res.returncode != 0, "update with tampered index.json must fail"
        assert "signature" in err.lower(), f"expected signature failure on tampered index, got: {err!r}"

        # 1c. Expired index (anti-freeze)
        res = run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(expired_dir / "index.json")],
            check=False,
        )
        err = res.stderr.decode("utf-8", errors="replace")
        assert res.returncode != 0, "update with expired index must fail"
        assert "expired" in err.lower(), f"expected expiry rejection, got: {err!r}"

        # 1d. Sequence downgrade (anti-rollback)
        res = run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(mirrors[1] / "index.json")],
            check=False,
        )
        err = res.stderr.decode("utf-8", errors="replace")
        assert res.returncode != 0, "update with sequence <= last_sequence must fail"
        assert "anti-rollback" in err.lower(), f"expected anti-rollback rejection, got: {err!r}"

        # 1e. Tampered .nkpkg.tar.zst payload
        bad_pkg_dir = work / "mirror-tampered-pkg"
        shutil.copytree(mirrors[2], bad_pkg_dir)
        bad_pkg = bad_pkg_dir / pkgs[2].name
        raw = bytearray(bad_pkg.read_bytes())
        raw[-1] ^= 0xFF
        bad_pkg.write_bytes(raw)
        res = run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(bad_pkg_dir / "index.json")],
            check=False,
        )
        err = res.stderr.decode("utf-8", errors="replace")
        assert res.returncode != 0, "update with tampered .nkpkg.tar.zst must fail"
        assert "sha-256" in err.lower(), f"expected SHA-256 failure, got: {err!r}"
        assert not (esp_dir / "nilix/gen/g0002").exists(), "failed update must leave ESP clean"
        print("      PASS: all 5 invalid/attack updates rejected cleanly.")

        # ---- Scenario 2: g0001 -> g0002 remote HTTP update (PATH="" -> no curl/zstd) + 256 MiB QEMU/OVMF boot + confirm ----
        print("[2/5] Staging g0002 over HTTP with PATH='' (built-in pure-Rust HTTP + zstd + relative URL), booting 256 MiB ESP in QEMU/OVMF...")
        server, base_url = start_local_mirror_server(mirrors[2])
        try:
            run_nilixctl(
                nilixctl,
                common_256,
                ["update", "--index", f"{base_url}/index.json", "--tries", "3"],
                empty_path=True,
            )
        finally:
            server.shutdown()
            server.server_close()
        assert (esp_dir / "nilix/gen/g0002/kernel.elf").is_file()
        assert sha256_file(esp_dir / "nilix/gen/g0002/kernel.elf") == sha256_file(kernels[2])
        tries_text = (esp_dir / "loader/boot-tries.cfg").read_text(encoding="utf-8")
        assert any(line.strip() == "g0002 3" for line in tries_text.splitlines()), (
            f"expected 'g0002 3' in boot-tries.cfg, got: {tries_text!r}"
        )

        disk_g2 = work / "disk-g0002-256m.img"
        _, off_g2 = create_gpt_esp_from_dir(disk_g2, 256, efi_bin, esp_dir)
        log_g2 = boot_once_qemu(qemu, ovmf, accel, disk_g2, timeout_secs)
        assert_boot_ok(
            "g0002-staged-boot",
            log_g2,
            [
                "Kernel SHA-256 verified for \\nilix\\gen\\g0002\\kernel.elf",
                "Boot tries updated for g0002: remaining=2",
                "nilix.gen=g0002",
            ],
        )
        persisted_tries = read_esp_file(disk_g2, off_g2, "loader/boot-tries.cfg")
        assert persisted_tries is not None and "g0002 2" in persisted_tries, (
            f"expected boot-tries.cfg to persist 'g0002 2', got {persisted_tries!r}"
        )

        run_nilixctl(nilixctl, common_256, ["confirm", "--gen", "g0002"])
        st = json.loads((state_dir / "index.json").read_text(encoding="utf-8"))
        roles = {g["id"]: g["role"] for g in st["generations"]}
        assert roles["g0002"] == "known-good" and roles["g0001"] == "previous", f"unexpected roles: {roles}"
        assert not (esp_dir / "loader/boot-tries.cfg").exists()
        print("      PASS: g0002 booted under QEMU/OVMF with SHA-256 check, tries 3->2, and confirmed known-good.")

        # ---- Scenario 3: Tampered staged g0003 -> QEMU/OVMF failover -> confirm taints g0003 ----
        print("[3/5] Staging g0003, corrupting ESP kernel, verifying QEMU/OVMF failover to g0002 & tainting...")
        run_nilixctl(
            nilixctl,
            common_256,
            ["update", "--index", str(mirrors[3] / "index.json"), "--tries", "1"],
        )
        g3_kernel = esp_dir / "nilix/gen/g0003/kernel.elf"
        g3_bytes = bytearray(g3_kernel.read_bytes())
        g3_bytes[4096] ^= 0x5A
        g3_kernel.write_bytes(g3_bytes)

        disk_g3 = work / "disk-g0003-corrupt-256m.img"
        create_gpt_esp_from_dir(disk_g3, 256, efi_bin, esp_dir)
        log_g3 = boot_once_qemu(qemu, ovmf, accel, disk_g3, timeout_secs)
        assert_boot_ok(
            "g0003-failover-to-g0002",
            log_g3,
            [
                "Kernel SHA-256 mismatch for \\nilix\\gen\\g0003\\kernel.elf",
                "P0 fail-safe rollback: attempting known_good",
                "Kernel SHA-256 verified for \\nilix\\gen\\g0002\\kernel.elf",
                "nilix.rollback_from=g0003",
            ],
        )

        run_nilixctl(
            nilixctl,
            common_256,
            ["confirm", "--gen", "g0002", "--rollback-from", "g0003"],
        )
        st = json.loads((state_dir / "index.json").read_text(encoding="utf-8"))
        roles = {g["id"]: g["role"] for g in st["generations"]}
        assert roles["g0003"] == "tainted" and roles["g0002"] == "known-good", f"unexpected roles: {roles}"
        assert "default g0002\n" in (esp_dir / "loader/nilix.cfg").read_text(encoding="utf-8")
        print("      PASS: corrupt g0003 failed over to g0002 in QEMU/OVMF and was marked tainted.")

        # ---- Scenario 4: Manual rollback g0002 -> g0001 + QEMU/OVMF boot ----
        print("[4/5] Running manual `nilixctl kernel rollback g0001` and verifying QEMU/OVMF boot...")
        run_nilixctl(nilixctl, common_256, ["rollback", "g0001"])
        disk_rb = work / "disk-rollback-g0001-256m.img"
        create_gpt_esp_from_dir(disk_rb, 256, efi_bin, esp_dir)
        log_rb = boot_once_qemu(qemu, ovmf, accel, disk_rb, timeout_secs)
        assert_boot_ok(
            "manual-rollback-g0001",
            log_rb,
            [
                "Kernel SHA-256 verified for \\nilix\\gen\\g0001\\kernel.elf",
                "nilix.gen=g0001",
            ],
        )
        print("      PASS: manual rollback to g0001 verified in QEMU/OVMF.")

        # ---- Scenario 5: Capacity-aware GC (256 MiB keep=5 vs 48 MiB keep=2) + pin/unpin ----
        print("[5/5] Verifying capacity-aware GC (256 MiB keep=5 vs legacy 48 MiB keep=2) and pin/unpin...")
        # Stage & confirm g0004..g0007 so we have 7 generations (g0001..g0007).
        for seq, gen_id in ((4, "g0004"), (5, "g0005"), (6, "g0006"), (7, "g0007")):
            run_nilixctl(
                nilixctl,
                common_256,
                ["update", "--index", str(mirrors[seq] / "index.json")],
            )
            run_nilixctl(nilixctl, common_256, ["confirm", "--gen", gen_id])

        # Pin g0001 so GC must protect it even under legacy 48 MiB retention.
        run_nilixctl(nilixctl, common_256, ["pin", "g0001"])

        # Policy check without --esp-mb: honor seeded `keep_generations = 5` in kernel.toml
        # AND verify GC preserves an existing decremented boot-tries.cfg!
        common_policy = [
            "--esp",
            str(esp_dir),
            "--state",
            str(state_dir),
            "--keys",
            str(keys_dir),
            "--config",
            str(config_path),
        ]
        tries_guard = esp_dir / "loader/boot-tries.cfg"
        tries_guard.write_text("# decremented by bootloader\ng0007 0\n", encoding="utf-8")
        run_nilixctl(nilixctl, common_policy, ["gc"])
        assert tries_guard.read_text(encoding="utf-8") == "# decremented by bootloader\ng0007 0\n", (
            "GC must preserve existing boot-tries.cfg without restoring tries"
        )
        tries_guard.unlink()
        st_256 = json.loads((state_dir / "index.json").read_text(encoding="utf-8"))
        ids_256 = {g["id"] for g in st_256["generations"]}
        assert "g0002" not in ids_256, f"oldest unpinned g0002 should have been GC'd: {ids_256}"
        assert ids_256 == {"g0001", "g0003", "g0004", "g0005", "g0006", "g0007"}, (
            f"kernel.toml keep_generations=5 should retain 5 newest + pinned g0001, got {ids_256}"
        )
        assert not (esp_dir / "nilix/gen/g0002").exists()

        # Legacy 48 MiB GC (keep=2): retains newest 2 (g0007, g0006) + pinned g0001; prunes g0005..g0003.
        common_48 = [
            "--esp",
            str(esp_dir),
            "--state",
            str(state_dir),
            "--keys",
            str(keys_dir),
            "--esp-mb",
            "48",
        ]
        run_nilixctl(nilixctl, common_48, ["gc"])
        st_48 = json.loads((state_dir / "index.json").read_text(encoding="utf-8"))
        ids_48 = {g["id"] for g in st_48["generations"]}
        assert ids_48 == {"g0001", "g0006", "g0007"}, (
            f"48 MiB ESP should retain newest 2 + pinned g0001, got {ids_48}"
        )
        for pruned in ("g0003", "g0004", "g0005"):
            assert not (esp_dir / f"nilix/gen/{pruned}").exists()

        # Unpin g0001 and re-run 48 MiB GC -> strictly 2 generations remain.
        run_nilixctl(nilixctl, common_48, ["unpin", "g0001"])
        run_nilixctl(nilixctl, common_48, ["gc"])
        st_48_unpinned = json.loads((state_dir / "index.json").read_text(encoding="utf-8"))
        ids_48_unpinned = {g["id"] for g in st_48_unpinned["generations"]}
        assert ids_48_unpinned == {"g0006", "g0007"}, (
            f"48 MiB ESP without pins should retain strictly 2 generations, got {ids_48_unpinned}"
        )
        assert not (esp_dir / "nilix/gen/g0001").exists()
        print("      PASS: 256 MiB (keep=5), legacy 48 MiB (keep=2), pin & unpin verified.")


def resolve_default_kernel() -> Path:
    for rel in ("esp/kernel.elf", "esp-kcov/kernel.elf"):
        p = ROOT / rel
        if p.is_file():
            return p
    return ROOT / "esp/kernel.elf"


def resolve_default_nilixctl() -> Path:
    for rel in (
        "userspace/system/target/x86_64-unknown-linux-gnu/release/nilixctl",
        "userspace/system/target/x86_64-unknown-linux-gnu/debug/nilixctl",
        "userspace/system/target/release/nilixctl",
        "userspace/system/target/debug/nilixctl",
    ):
        p = ROOT / rel
        if p.is_file():
            return p
    return ROOT / "userspace/system/target/debug/nilixctl"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Nilix P1 rolling kernel packaging, signing & QEMU/OVMF verification gate"
    )
    parser.add_argument(
        "--bootloader",
        type=Path,
        default=ROOT / "bootloader-target/x86_64-unknown-uefi/release/bootloader.efi",
    )
    parser.add_argument("--kernel", type=Path, default=resolve_default_kernel())
    parser.add_argument("--nilixctl", type=Path, default=resolve_default_nilixctl())
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--timeout", type=float, default=45.0)
    args = parser.parse_args()

    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        print("ERROR: qemu-system-x86_64 not found in PATH", file=sys.stderr)
        return 1
    for tool in ("sfdisk", "mformat", "mmd", "mcopy", "mtype", "zstd"):
        if not shutil.which(tool):
            print(f"ERROR: required host tool {tool!r} not found in PATH", file=sys.stderr)
            return 1

    ovmf = find_ovmf()
    accel = choose_accel(args.accel)
    for label, path in (
        ("bootloader EFI", args.bootloader),
        ("kernel ELF", args.kernel),
        ("nilixctl binary", args.nilixctl),
    ):
        if not path.is_file():
            print(f"ERROR: missing {label} at {path}", file=sys.stderr)
            return 1

    print("=== Nilix P1 Rolling Kernel End-to-End QEMU/OVMF Gate ===")
    print(f"  Bootloader : {args.bootloader}")
    print(f"  Kernel     : {args.kernel}")
    print(f"  nilixctl   : {args.nilixctl}")
    print(f"  OVMF       : {ovmf}")
    print(f"  Accel      : {accel}")

    run_all_scenarios(
        qemu=qemu,
        ovmf=ovmf,
        accel=accel,
        efi_bin=args.bootloader,
        kernel_bin=args.kernel,
        nilixctl=args.nilixctl,
        timeout_secs=args.timeout,
    )
    print("=== ALL 5 P1 ROLLING KERNEL GATE SCENARIOS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
