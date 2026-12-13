#!/usr/bin/env python3
"""Nilix Bootable UEFI Live ISO Builder.

Builds a standalone, reproducible UEFI-bootable Live ISO image:
  1. Stages a self-contained FHS Live rootfs (static musl `nilix-init`,
     dynamic musl loader + `nilixctl`, `nilix-net`, `nilix-sh`, `nilix-run`,
     optional `nilix-install`, dynamic C probe, OCI demo bundle, `/boot/BOOTX64.EFI`,
     `/boot/kernel.elf`) and packs it into a deterministic CPIO `newc` (`initramfs.cpio`).
  2. Formats a FAT32 UEFI El Torito boot image (`efiboot.img`) via `mtools`
     containing `\\EFI\\BOOT\\BOOTX64.EFI`, `\\kernel.elf`, `\\initramfs.cpio`,
     and `\\loader\\nilix.cfg`.
  3. Produces an ISO9660 + Rock Ridge + Joliet + UEFI El Torito image
     (`build/nilix-live-x86_64.iso`) via `xorriso` or `mkisofs`/`genisoimage`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
USERSPACE_ROOT = REPO_ROOT / "userspace"
ROOTFS_DIR = USERSPACE_ROOT / "rootfs"
SYSTEM_DIR = USERSPACE_ROOT / "system"

DEFAULT_BUILD_EPOCH = 1700000000
DEFAULT_VOLUME_ID = "NILIX_LIVE"

OCI_DEMO_CONFIG = {
    "ociVersion": "1.0.2",
    "hostname": "nilix-live-oci",
    "process": {
        "args": ["/bin/musl-dyn-hello", "live-oci-container"],
        "env": [
            "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "TERM=vt100",
        ],
        "cwd": "/",
    },
    "root": {"path": "lower", "readonly": False},
    "annotations": {"org.nilix.rootfs.overlay": "true"},
    "linux": {
        "rootfsPropagation": "private",
        "namespaces": [
            {"type": "mount"},
            {"type": "uts"},
            {"type": "ipc"},
            {"type": "cgroup"},
        ],
        "cgroupsPath": "/nilix-live-oci",
    },
}


def find_musl_loader() -> Path:
    for candidate in (
        "/lib/ld-musl-x86_64.so.1",
        "/lib64/ld-musl-x86_64.so.1",
        "/usr/lib/ld-musl-x86_64.so.1",
        "/usr/lib64/ld-musl-x86_64.so.1",
        "/usr/x86_64-linux-musl/lib64/libc.so",
    ):
        p = Path(candidate)
        if p.is_file():
            return p.resolve()
    raise RuntimeError("ld-musl-x86_64.so.1 not found on host")


def compile_dyn_c_probe(out_bin: Path) -> None:
    musl_gcc = shutil.which("musl-gcc")
    if not musl_gcc:
        raise RuntimeError("musl-gcc not found in PATH")
    src = ROOTFS_DIR / "probes/musl_dyn_hello.c"
    subprocess.run(
        [
            musl_gcc,
            "-std=c11",
            "-O2",
            "-fPIE",
            "-pie",
            "-frandom-seed=nilix-live-musl-dyn-hello",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(out_bin),
            str(src),
        ],
        check=True,
    )


def ensure_system_dist(dist_dir: Path) -> None:
    required = (
        dist_dir / "sbin/nilix-init",
        dist_dir / "sbin/nilix-net",
        dist_dir / "usr/bin/nilixctl",
        dist_dir / "usr/bin/nilix-sh",
        dist_dir / "usr/bin/nilix-run",
    )
    if all(p.is_file() for p in required):
        return
    subprocess.run(
        ["bash", str(SYSTEM_DIR / "build-musl.sh"), str(dist_dir)],
        check=True,
    )


def _copy_file_mode(src: Path, dst: Path, mode: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    shutil.copyfile(src, dst)
    os.chmod(dst, mode)


def _replace_symlink(link_path: Path, target: str) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.is_dir():
        shutil.rmtree(link_path)
    os.symlink(target, link_path)


def _align4(n: int) -> int:
    return (n + 3) & ~3


def write_cpio_newc(root_dir: Path, out_cpio: Path, mtime: int = DEFAULT_BUILD_EPOCH) -> int:
    """Create a deterministic, root-owned CPIO `newc` (`070701`) archive."""
    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root_dir)
        for d in dirnames:
            p = Path(dirpath) / d
            rel = (rel_dir / d).as_posix()
            entries.append((rel, p))
        for f in filenames:
            p = Path(dirpath) / f
            rel = (rel_dir / f).as_posix()
            entries.append((rel, p))

    entries.sort(key=lambda item: item[0])

    ino = 1
    with out_cpio.open("wb") as out:
        def emit(name: str, mode: int, data: bytes, nlink: int = 1, entry_ino: int = 0) -> None:
            name_bytes = name.encode("utf-8") + b"\x00"
            hdr = (
                f"070701"
                f"{entry_ino:08x}"
                f"{mode:08x}"
                f"{0:08x}"
                f"{0:08x}"
                f"{nlink:08x}"
                f"{mtime:08x}"
                f"{len(data):08x}"
                f"{0:08x}"
                f"{0:08x}"
                f"{0:08x}"
                f"{0:08x}"
                f"{len(name_bytes):08x}"
                f"{0:08x}"
            ).encode("ascii")
            out.write(hdr)
            out.write(name_bytes)
            pad_name = _align4(len(hdr) + len(name_bytes)) - (len(hdr) + len(name_bytes))
            if pad_name:
                out.write(b"\x00" * pad_name)
            if data:
                out.write(data)
                pad_data = _align4(len(data)) - len(data)
                if pad_data:
                    out.write(b"\x00" * pad_data)

        for rel, path in entries:
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(path).encode("utf-8")
                emit(rel, 0o120777, target, nlink=1, entry_ino=ino)
            elif stat.S_ISDIR(st.st_mode):
                perm = stat.S_IMODE(st.st_mode) or 0o755
                emit(rel, 0o040000 | perm, b"", nlink=2, entry_ino=ino)
            elif stat.S_ISREG(st.st_mode):
                perm = stat.S_IMODE(st.st_mode) or 0o644
                data = path.read_bytes()
                emit(rel, 0o100000 | perm, data, nlink=1, entry_ino=ino)
            ino += 1

        emit("TRAILER!!!", 0, b"", nlink=1, entry_ino=0)

    return len(entries)


def stage_live_rootfs(
    staging: Path,
    dist_dir: Path,
    efi_bin: Path,
    kernel_elf: Path,
    boot_script: Path | None,
) -> None:
    """Populate a self-contained FHS Live rootfs directory tree."""
    for rel in (
        "bin",
        "sbin",
        "usr/bin",
        "usr/sbin",
        "lib",
        "lib64",
        "etc/nilix/services",
        "var/log/nilix",
        "var/run",
        "run",
        "tmp",
        "root",
        "home",
        "boot",
        "dev",
        "proc",
        "sys",
        "mnt",
        "target",
        "opt/oci-demo/lower/bin",
        "opt/oci-demo/lower/lib",
        "opt/oci-demo/lower/lib64",
    ):
        (staging / rel).mkdir(parents=True, exist_ok=True)
    os.chmod(staging / "tmp", 0o1777)

    # Dynamic musl loader + libc.so
    musl_loader = find_musl_loader()
    _copy_file_mode(musl_loader, staging / "lib/ld-musl-x86_64.so.1", 0o755)
    _replace_symlink(staging / "lib/libc.so", "ld-musl-x86_64.so.1")
    _replace_symlink(staging / "lib64/ld-musl-x86_64.so.1", "../lib/ld-musl-x86_64.so.1")

    # Nilix Rust core userspace binaries
    _copy_file_mode(dist_dir / "sbin/nilix-init", staging / "sbin/nilix-init", 0o755)
    _replace_symlink(staging / "init", "sbin/nilix-init")
    _copy_file_mode(dist_dir / "sbin/nilix-net", staging / "sbin/nilix-net", 0o755)
    _copy_file_mode(dist_dir / "usr/bin/nilixctl", staging / "usr/bin/nilixctl", 0o755)
    _copy_file_mode(dist_dir / "usr/bin/nilix-sh", staging / "usr/bin/nilix-sh", 0o755)
    _copy_file_mode(dist_dir / "usr/bin/nilix-run", staging / "usr/bin/nilix-run", 0o755)
    _replace_symlink(staging / "bin/sh", "/usr/bin/nilix-sh")
    _replace_symlink(staging / "bin/nilix-sh", "/usr/bin/nilix-sh")
    _replace_symlink(staging / "usr/bin/sh", "nilix-sh")

    # Optional Phase 2 native installer binary if built in dist_dir
    installer_src = dist_dir / "sbin/nilix-install"
    if installer_src.is_file():
        _copy_file_mode(installer_src, staging / "sbin/nilix-install", 0o755)
        _replace_symlink(staging / "usr/sbin/nilix-install", "../../sbin/nilix-install")

    # Dynamic musl C verification binary + OCI demo bundle
    dyn_probe = staging / "usr/bin/musl-dyn-hello"
    compile_dyn_c_probe(dyn_probe)
    os.chmod(dyn_probe, 0o755)
    _copy_file_mode(dyn_probe, staging / "opt/oci-demo/lower/bin/musl-dyn-hello", 0o755)
    _copy_file_mode(musl_loader, staging / "opt/oci-demo/lower/lib/ld-musl-x86_64.so.1", 0o755)
    _replace_symlink(
        staging / "opt/oci-demo/lower/lib/libc.so", "ld-musl-x86_64.so.1"
    )
    _replace_symlink(
        staging / "opt/oci-demo/lower/lib64/ld-musl-x86_64.so.1",
        "../lib/ld-musl-x86_64.so.1",
    )
    (staging / "opt/oci-demo/config.json").write_text(
        json.dumps(OCI_DEMO_CONFIG, indent=2) + "\n", encoding="utf-8"
    )

    # Copy EFI bootloader & kernel into /boot so an in-guest installer can install them directly.
    _copy_file_mode(efi_bin, staging / "boot/BOOTX64.EFI", 0o644)
    _copy_file_mode(kernel_elf, staging / "boot/kernel.elf", 0o644)

    # Standard system configuration files
    (staging / "etc/os-release").write_text(
        'NAME="Nilix OS"\n'
        'ID=nilix\n'
        'VERSION="0.1.0 (Live ISO)"\n'
        'VERSION_ID="0.1.0"\n'
        'PRETTY_NAME="Nilix OS 0.1.0 Live x86_64"\n',
        encoding="utf-8",
    )
    (staging / "etc/hostname").write_text("nilix-live\n", encoding="utf-8")
    (staging / "etc/passwd").write_text(
        "root:x:0:0:root:/root:/bin/sh\n", encoding="utf-8"
    )
    (staging / "etc/group").write_text("root:x:0:\n", encoding="utf-8")
    (staging / "etc/nilix/network.conf").write_text(
        "# Nilix Live network configuration (QEMU SLIRP default)\n"
        "interface = eth0\n"
        "address = 10.0.2.15/24\n"
        "gateway = 10.0.2.2\n"
        "dns = 10.0.2.3\n"
        "hostname = nilix-live\n",
        encoding="utf-8",
    )
    (staging / "etc/nilix/services/00-network.conf").write_text(
        "name = network\n"
        "description = Bring up loopback and primary Ethernet interface via nilix-net\n"
        "type = oneshot\n"
        "exec = /sbin/nilix-net up --config /etc/nilix/network.conf\n"
        "restart = no\n"
        "enabled = true\n",
        encoding="utf-8",
    )
    (staging / "etc/nilix/services/10-heartbeat.conf").write_text(
        "name = heartbeat\n"
        "description = Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle\n"
        "type = simple\n"
        "exec = /usr/bin/musl-dyn-hello --daemon\n"
        "after = network\n"
        "restart = on-failure\n"
        "enabled = true\n",
        encoding="utf-8",
    )

    if boot_script is not None:
        _copy_file_mode(boot_script, staging / "etc/nilix/boot-script.sh", 0o755)


def build_nilix_cfg(timeout_secs: int, extra_cmdline: str) -> str:
    extra = f" {extra_cmdline.strip()}" if extra_cmdline.strip() else ""
    return (
        "# Nilix OS UEFI Bootloader Configuration\n"
        f"timeout {timeout_secs}\n"
        "default 0\n"
        "\n"
        "entry Nilix OS Live (Default)\n"
        "    kernel \\kernel.elf\n"
        "    initramfs \\initramfs.cpio\n"
        f"    cmdline console=ttyS0 selftest=0 root=live init=/sbin/nilix-init{extra}\n"
        "\n"
        "entry Nilix OS Live (Interactive Shell)\n"
        "    kernel \\kernel.elf\n"
        "    initramfs \\initramfs.cpio\n"
        f"    cmdline console=ttyS0 selftest=0 root=live init=/usr/bin/nilix-sh{extra}\n"
        "\n"
        "entry Nilix OS Live (Kernel Selftest Mode)\n"
        "    kernel \\kernel.elf\n"
        "    initramfs \\initramfs.cpio\n"
        f"    cmdline console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}\n"
    )


def build_efi_boot_image(
    efi_img: Path,
    efi_bin: Path,
    kernel_elf: Path,
    initramfs_cpio: Path,
    cfg_file: Path,
) -> None:
    for tool in ("mformat", "mmd", "mcopy"):
        if not shutil.which(tool):
            raise RuntimeError(f"required mtools utility {tool!r} not found in PATH")

    payload_bytes = (
        efi_bin.stat().st_size
        + kernel_elf.stat().st_size
        + initramfs_cpio.stat().st_size
        + cfg_file.stat().st_size
    )
    # Minimum 36 MiB guarantees a spec-compliant FAT32 cluster count (>65,525).
    size_mb = max(36, ((payload_bytes + 8 * 1024 * 1024) + (1024 * 1024 - 1)) // (1024 * 1024))
    with efi_img.open("wb") as f:
        f.truncate(size_mb * 1024 * 1024)

    env = {**os.environ, "MTOOLS_SKIP_CHECK": "1", "TZ": "UTC"}
    subprocess.run(
        ["mformat", "-i", str(efi_img), "-F", "-v", "NILIX_ESP", "::"],
        check=True,
        env=env,
    )
    for d in ("::/EFI", "::/EFI/BOOT", "::/loader"):
        subprocess.run(["mmd", "-i", str(efi_img), d], check=True, env=env)
    subprocess.run(
        ["mcopy", "-i", str(efi_img), str(efi_bin), "::/EFI/BOOT/BOOTX64.EFI"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-i", str(efi_img), str(cfg_file), "::/loader/nilix.cfg"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-i", str(efi_img), str(kernel_elf), "::/kernel.elf"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-i", str(efi_img), str(initramfs_cpio), "::/initramfs.cpio"],
        check=True,
        env=env,
    )


def build_iso_image(
    iso_root: Path,
    out_iso: Path,
    volume_id: str,
) -> None:
    out_iso.parent.mkdir(parents=True, exist_ok=True)
    xorriso = shutil.which("xorriso")
    mkisofs = shutil.which("mkisofs") or shutil.which("genisoimage")

    if xorriso:
        cmd = [
            xorriso,
            "-as",
            "mkisofs",
            "-V",
            volume_id,
            "-r",
            "-J",
            "-eltorito-platform",
            "efi",
            "-e",
            "efiboot.img",
            "-no-emul-boot",
            "-isohybrid-gpt-basdat",
            "-o",
            str(out_iso),
            str(iso_root),
        ]
    elif mkisofs:
        cmd = [
            mkisofs,
            "-V",
            volume_id,
            "-r",
            "-J",
            "-e",
            "efiboot.img",
            "-no-emul-boot",
            "-o",
            str(out_iso),
            str(iso_root),
        ]
    else:
        raise RuntimeError("neither xorriso nor mkisofs/genisoimage found in PATH")

    subprocess.run(cmd, check=True)
    _fix_eltorito_efi_sector_count(out_iso, iso_root / "efiboot.img")


def _fix_eltorito_efi_sector_count(iso_path: Path, efi_img: Path) -> None:
    """Fix genisoimage/mkisofs 16-bit El Torito sector-count truncation for EFI images >= 32 MiB.

    Per UEFI Spec §13.3.2.1 (and xorriso's behavior), setting SectorCount=0 in the
    EFI El Torito Boot Catalog entry instructs UEFI firmware to size the ESP from
    the FAT BPB / media bounds instead of a wrapped 16-bit sector count.
    """
    if efi_img.stat().st_size < 65536 * 512:
        return
    with iso_path.open("r+b") as f:
        f.seek(17 * 2048)
        brvd = f.read(2048)
        if len(brvd) < 75 or brvd[0:7] != b"\x00CD001\x01" or b"EL TORITO" not in brvd[7:32]:
            return
        cat_lba = int.from_bytes(brvd[71:75], "little")
        f.seek(cat_lba * 2048)
        cat = bytearray(f.read(2048))
        # Validate Validation Entry (entry 0: header_id=0x01, platform=0xEF EFI)
        # and Initial/Default Entry (entry 1: boot_indicator=0x88, media=0x00).
        if len(cat) >= 64 and cat[0] == 0x01 and cat[1] == 0xEF and cat[32] == 0x88:
            cat[32 + 6] = 0
            cat[32 + 7] = 0
            f.seek(cat_lba * 2048)
            f.write(cat)


def build_live_iso(
    esp_dir: Path,
    out_iso: Path,
    dist_dir: Path,
    boot_script: Path | None,
    timeout_secs: int,
    extra_cmdline: str,
    volume_id: str,
    extra_iso_dir: Path | None = None,
) -> dict[str, object]:
    efi_bin = esp_dir / "EFI/BOOT/BOOTX64.EFI"
    kernel_elf = esp_dir / "kernel.elf"
    for req in (efi_bin, kernel_elf):
        if not req.is_file():
            raise FileNotFoundError(
                f"missing required build artifact {req} (run `make build` first)"
            )

    ensure_system_dist(dist_dir)

    with tempfile.TemporaryDirectory(prefix="nilix-live-iso-") as td:
        td_path = Path(td)
        staged_kernel = td_path / "kernel.elf"
        shutil.copyfile(kernel_elf, staged_kernel)
        strip_bin = shutil.which("strip")
        if strip_bin:
            subprocess.run([strip_bin, "--strip-unneeded", str(staged_kernel)], check=True)

        rootfs_stage = td_path / "rootfs"
        rootfs_stage.mkdir()
        stage_live_rootfs(rootfs_stage, dist_dir, efi_bin, staged_kernel, boot_script)

        initramfs_cpio = td_path / "initramfs.cpio"
        entry_count = write_cpio_newc(rootfs_stage, initramfs_cpio)

        cfg_file = td_path / "nilix.cfg"
        cfg_file.write_text(
            build_nilix_cfg(timeout_secs, extra_cmdline), encoding="utf-8"
        )

        iso_root = td_path / "iso"
        iso_root.mkdir()
        (iso_root / "loader").mkdir()
        shutil.copyfile(cfg_file, iso_root / "loader/nilix.cfg")
        (iso_root / "README.txt").write_text(
            "Nilix OS x86_64 UEFI Live ISO\n"
            "Boot under UEFI firmware (OVMF / physical UEFI x86_64).\n",
            encoding="utf-8",
        )
        if extra_iso_dir is not None and extra_iso_dir.is_dir():
            shutil.copytree(extra_iso_dir, iso_root, symlinks=False, dirs_exist_ok=True)

        efi_img = iso_root / "efiboot.img"
        build_efi_boot_image(efi_img, efi_bin, staged_kernel, initramfs_cpio, cfg_file)
        build_iso_image(iso_root, out_iso, volume_id)

        sha256 = hashlib.sha256(out_iso.read_bytes()).hexdigest()
        return {
            "iso": str(out_iso),
            "iso_bytes": out_iso.stat().st_size,
            "initramfs_bytes": initramfs_cpio.stat().st_size,
            "initramfs_entries": entry_count,
            "efiboot_bytes": efi_img.stat().st_size,
            "sha256": sha256,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Nilix UEFI Live ISO")
    parser.add_argument("--esp", type=Path, default=REPO_ROOT / "esp")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "build/nilix-live-x86_64.iso"
    )
    parser.add_argument(
        "--dist", type=Path, default=REPO_ROOT / "target/userspace-dist"
    )
    parser.add_argument("--boot-script", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=3)
    parser.add_argument("--extra-cmdline", type=str, default="")
    parser.add_argument("--volume-id", type=str, default=DEFAULT_VOLUME_ID)
    parser.add_argument("--extra-iso-dir", type=Path, default=None)
    args = parser.parse_args()

    info = build_live_iso(
        esp_dir=args.esp,
        out_iso=args.output,
        dist_dir=args.dist,
        boot_script=args.boot_script,
        timeout_secs=args.timeout,
        extra_cmdline=args.extra_cmdline,
        volume_id=args.volume_id,
        extra_iso_dir=args.extra_iso_dir,
    )
    print(
        f"[nilix-iso] built {info['iso']} "
        f"({info['iso_bytes'] / (1024 * 1024):.1f} MiB, "
        f"initramfs={info['initramfs_bytes'] / (1024 * 1024):.2f} MiB / "
        f"{info['initramfs_entries']} entries, sha256={str(info['sha256'])[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
