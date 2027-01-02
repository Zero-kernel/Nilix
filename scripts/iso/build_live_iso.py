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
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
USERSPACE_ROOT = REPO_ROOT / "userspace"
ROOTFS_DIR = USERSPACE_ROOT / "rootfs"
SYSTEM_DIR = USERSPACE_ROOT / "system"

for _dir in (REPO_ROOT / "scripts/distro", REPO_ROOT / "scripts/iso"):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
import registry as distro_registry  # noqa: E402
from rootfs_paths import fresh_file, safe_dest_path  # noqa: E402

_DISTRO_REGISTRY_CACHE: distro_registry.DistroRegistry | None = None

# Must match the component IDs accepted by `nilix-install/src/payload.rs` (`--from-cmdline`).
SUPPORTED_INSTALLER_COMPONENTS: frozenset[str] = frozenset(
    {"wayland", "x11", "gcc", "rust", "python", "node", "go", "java"}
)


def validate_uefi_components(components: list[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    unsupported = sorted(
        cid for cid, _, _ in components if cid not in SUPPORTED_INSTALLER_COMPONENTS
    )
    if unsupported:
        raise ValueError(
            f"UEFI component ID(s) unsupported by nilix-install: {unsupported} "
            f"(supported: {sorted(SUPPORTED_INSTALLER_COMPONENTS)})"
        )
    return components


def _get_uefi_components() -> list[tuple[str, str, bool]]:
    global _DISTRO_REGISTRY_CACHE
    if _DISTRO_REGISTRY_CACHE is None:
        _DISTRO_REGISTRY_CACHE = distro_registry.DistroRegistry(REPO_ROOT / "distro")
    return validate_uefi_components(_DISTRO_REGISTRY_CACHE.uefi_components())

DEFAULT_BUILD_EPOCH = 1700000000
DEFAULT_VOLUME_ID = "NILIX_LIVE"
DEFAULT_VERSION = "1.6.0"
ISO_FLAVORS = (
    "standard",
    "all-in-one",
    "workstation-gnome",
    "kde-plasma",
    "server-cli",
)
LIVE_DESKTOP_FORMATS = ("auto", "squashfs", "ext2")
# Matches kernel RamFS base per-file limit on 512 MiB guests (16 MiB) and
# bootloader initramfs upper bound (128 MiB).
MAX_INITRAMFS_ENTRY_BYTES = 16 * 1024 * 1024
MAX_INITRAMFS_ARCHIVE_BYTES = 128 * 1024 * 1024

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
        "/lib/x86_64-linux-musl/libc.so",
        "/usr/lib/x86_64-linux-musl/libc.so",
        "/usr/x86_64-linux-musl/lib64/libc.so",
    ):
        p = Path(candidate)
        if p.is_file():
            return p.resolve()
    raise RuntimeError("ld-musl-x86_64.so.1 not found on host")


VERSION_RE = re.compile(r"^[A-Za-z0-9.+_-]{1,64}$")


def validate_release_version(version: str) -> str:
    clean = version.strip()
    if not VERSION_RE.fullmatch(clean):
        raise ValueError(
            f"invalid release version string {version!r}: "
            "must be 1-64 ASCII letters, digits, or . + _ -"
        )
    return clean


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


def ensure_system_dist(dist_dir: Path, reuse_prebuilt: bool = False) -> None:
    required = (
        dist_dir / "sbin/nilix-init",
        dist_dir / "sbin/nilix-net",
        dist_dir / "sbin/nilix-install",
        dist_dir / "usr/bin/nilixctl",
        dist_dir / "usr/bin/nilix-sh",
        dist_dir / "usr/bin/nilix-run",
    )
    if reuse_prebuilt:
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"explicit prebuilt --dist {dist_dir} is missing required binaries: {missing}"
            )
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
                if len(data) > MAX_INITRAMFS_ENTRY_BYTES:
                    raise ValueError(
                        f"initramfs entry {rel!r} ({len(data)} bytes) exceeds "
                        f"{MAX_INITRAMFS_ENTRY_BYTES}-byte RamFS per-file limit"
                    )
                emit(rel, 0o100000 | perm, data, nlink=1, entry_ino=ino)
            ino += 1

        emit("TRAILER!!!", 0, b"", nlink=1, entry_ino=0)

    archive_size = out_cpio.stat().st_size
    if archive_size > MAX_INITRAMFS_ARCHIVE_BYTES:
        raise ValueError(
            f"initramfs archive ({archive_size} bytes) exceeds "
            f"{MAX_INITRAMFS_ARCHIVE_BYTES}-byte bootloader limit"
        )
    return len(entries)


def stage_live_rootfs(
    staging: Path,
    dist_dir: Path,
    efi_bin: Path,
    kernel_elf: Path,
    boot_script: Path | None,
    extra_rootfs_files: dict[str, tuple[Path, int]] | None = None,
    version: str = DEFAULT_VERSION,
) -> None:
    """Populate a self-contained FHS Live rootfs directory tree."""
    for rel in (
        "bin",
        "sbin",
        "usr",
        "usr/bin",
        "usr/sbin",
        "lib",
        "lib64",
        "etc",
        "etc/nilix",
        "etc/nilix/services",
        "var",
        "var/log",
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
        "opt",
        "opt/oci-demo",
        "opt/oci-demo/lower",
        "opt/oci-demo/lower/bin",
        "opt/oci-demo/lower/lib",
        "opt/oci-demo/lower/lib64",
    ):
        d = staging / rel
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o755)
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
    def write_text_mode(path: Path, text: str, mode: int = 0o644) -> None:
        path.write_text(text, encoding="utf-8")
        os.chmod(path, mode)

    write_text_mode(
        staging / "opt/oci-demo/config.json",
        json.dumps(OCI_DEMO_CONFIG, indent=2) + "\n",
    )

    # Copy EFI bootloader & kernel into /boot so an in-guest installer can install them directly.
    _copy_file_mode(efi_bin, staging / "boot/BOOTX64.EFI", 0o644)
    _copy_file_mode(kernel_elf, staging / "boot/kernel.elf", 0o644)

    # Standard system configuration files (explicit modes independent of host umask).
    ver = validate_release_version(version)
    write_text_mode(
        staging / "etc/os-release",
        'NAME="Nilix OS"\n'
        'ID=nilix\n'
        f'VERSION="{ver} (Live ISO)"\n'
        f'VERSION_ID="{ver}"\n'
        f'PRETTY_NAME="Nilix OS {ver} Live x86_64"\n',
    )
    write_text_mode(staging / "etc/hostname", "nilix-live\n")
    write_text_mode(staging / "etc/passwd", "root:x:0:0:root:/root:/bin/sh\n")
    write_text_mode(staging / "etc/group", "root:x:0:\n")
    write_text_mode(
        staging / "etc/nilix/network.conf",
        "# Nilix Live network configuration (QEMU SLIRP default)\n"
        "interface = eth0\n"
        "address = 10.0.2.15/24\n"
        "gateway = 10.0.2.2\n"
        "dns = 10.0.2.3\n"
        "hostname = nilix-live\n",
    )
    write_text_mode(
        staging / "etc/nilix/services/00-network.conf",
        "name = network\n"
        "description = Bring up loopback and primary Ethernet interface via nilix-net\n"
        "type = oneshot\n"
        "exec = /sbin/nilix-net up --config /etc/nilix/network.conf\n"
        "restart = no\n"
        "enabled = true\n",
    )
    write_text_mode(
        staging / "etc/nilix/services/10-heartbeat.conf",
        "name = heartbeat\n"
        "description = Lightweight supervised heartbeat daemon demonstrating nilix-init lifecycle\n"
        "type = simple\n"
        "exec = /usr/bin/musl-dyn-hello --daemon\n"
        "after = network\n"
        "restart = on-failure\n"
        "enabled = true\n",
    )
    write_text_mode(
        staging / "etc/motd",
        f"Nilix OS {ver} Live & System Rescue Shell (x86_64 UEFI)\n"
        "Run 'nilix-rescue-help' for disk repair, chroot rescue, and offline install commands.\n",
    )
    write_text_mode(
        staging / "usr/bin/nilix-rescue-help",
        "#!/bin/sh\n"
        'echo "===================================================================="\n'
        f'echo "  Nilix OS {ver} - Live CLI & System Rescue Disk Quick Reference"\n'
        'echo "===================================================================="\n'
        'echo "  System & Network:"\n'
        'echo "    nilixctl sysinfo                Show kernel, distro & uptime"\n'
        'echo "    nilixctl ps / nilixctl status   Inspect processes & services"\n'
        'echo "    nilix-net up --config /etc/nilix/network.conf"\n'
        'echo ""\n'
        'echo "  Offline Installation (from ISO /cdrom/payload):"\n'
        'echo "    nilix-install --profile glibc-base --disk /dev/vda"\n'
        'echo "    nilix-install --profile glibc-wayland --disk /dev/vda"\n'
        'echo "    nilix-install --profile glibc-gnome --disk /dev/vda"\n'
        'echo "    nilix-install --profile glibc-kde --disk /dev/vda"\n'
        'echo ""\n'
        'echo "  Rescue & Repair an Existing Installed Disk:"\n'
        'echo "    ls /sys/block                   List detected block devices"\n'
        'echo "    mount -t ext3 /dev/vda2 /target Mount installed root partition"\n'
        'echo "    mount -t vfat /dev/vda1 /target/boot/efi"\n'
        'echo "    chroot /target /bin/bash -l     Enter installed system"\n'
        'echo "===================================================================="\n',
        mode=0o755,
    )

    distro_registry.stage_registry_tree(staging)
    if boot_script is not None:
        _copy_file_mode(boot_script, staging / "etc/nilix/boot-script.sh", 0o755)
    if extra_rootfs_files:
        for rel_dst, (src_path, mode) in extra_rootfs_files.items():
            _copy_file_mode(src_path, staging / rel_dst.lstrip("/"), mode)


def build_nilix_cfg(
    timeout_secs: int,
    extra_cmdline: str,
    has_live_desktop: bool = False,
    iso_flavor: str = "standard",
) -> str:
    if iso_flavor not in ISO_FLAVORS:
        raise ValueError(f"unsupported iso_flavor {iso_flavor!r} (expected one of {ISO_FLAVORS})")
    extra = f" {extra_cmdline.strip()}" if extra_cmdline.strip() else ""
    components = _get_uefi_components()
    if iso_flavor == "all-in-one":
        entries = [
            (
                "Try or Install Nilix OS (Live Desktop + All Editions + Rescue)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.live_desktop=1 nilix.install=glibc-wayland{extra}",
            ),
            (
                "Install Nilix OS - GNOME Shell 48 Workstation (Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-gnome{extra}",
            ),
            (
                "Install Nilix OS - KDE Plasma 6 Desktop (Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-kde{extra}",
            ),
            (
                "Install Nilix OS - Lightweight Wayland Desktop (Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-wayland{extra}",
            ),
            (
                "Install Nilix OS - Server & Minimal CLI (Offline)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Rescue & Repair Shell (Live CLI / Chroot / Fsck)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    elif iso_flavor == "workstation-gnome":
        entries = [
            (
                "Try or Install Nilix OS Workstation (Live GNOME 48 + Rescue)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.live_desktop=1 nilix.desktop=gnome nilix.install=glibc-gnome{extra}",
            ),
            (
                "Install Nilix OS - GNOME Shell 48 Workstation (Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-gnome{extra}",
            ),
            (
                "Install Nilix OS - Server & Minimal CLI (Offline)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Rescue & Repair Shell (Live CLI / Chroot / Fsck)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    elif iso_flavor == "kde-plasma":
        entries = [
            (
                "Try or Install Nilix OS KDE Plasma 6 (Live KDE + Rescue)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.live_desktop=1 nilix.desktop=kde nilix.install=glibc-kde{extra}",
            ),
            (
                "Install Nilix OS - KDE Plasma 6 Desktop (Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-kde{extra}",
            ),
            (
                "Install Nilix OS - Server & Minimal CLI (Offline)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Rescue & Repair Shell (Live CLI / Chroot / Fsck)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    elif iso_flavor == "server-cli":
        entries = [
            (
                "Nilix OS Server & Rescue Live CLI (Default Shell + Tools)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init{extra}",
            ),
            (
                "Install Nilix OS - Server & Minimal CLI (Offline)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Rescue & Repair Shell (Recovery Mode)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    elif has_live_desktop:
        entries = [
            (
                "Try or Install Nilix OS (Live Wayland Desktop + GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.live_desktop=1 nilix.install=glibc-wayland{extra}",
            ),
            (
                "Install Nilix OS (Wayland Desktop - Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-wayland{extra}",
            ),
            (
                "Install Nilix OS (X11 Desktop - Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-x11{extra}",
            ),
            (
                "Install Nilix OS (Wayland Workstation - Quick FB GUI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-workstation{extra}",
            ),
            (
                "Install Nilix OS (Minimal Base CLI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Live (Interactive Shell)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    else:
        entries = [
            (
                "Nilix OS Live (Default)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init{extra}",
            ),
            (
                "Install Nilix OS (GNU/glibc 2.41 Wayland Workstation)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-workstation{extra}",
            ),
            (
                "Install Nilix OS (GNU/glibc 2.41 Wayland Desktop)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-wayland{extra}",
            ),
            (
                "Install Nilix OS (GNU/glibc 2.41 X11 Desktop)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-x11{extra}",
            ),
            (
                "Install Nilix OS (GNU/glibc 2.41 Minimal Base CLI)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.install=glibc-base{extra}",
            ),
            (
                "Nilix OS Live (Interactive Shell)",
                f"console=ttyS0 selftest=0 root=live init=/sbin/nilix-init nilix.mode=recovery{extra}",
            ),
            (
                "Nilix OS Live (Kernel Selftest Mode)",
                f"console=ttyS0 selftest=1 root=live init=/sbin/nilix-init{extra}",
            ),
        ]
    max_pkgs_len = len(
        (" nilix.pkgs=" + ",".join(cid for cid, _, _ in components)).encode("utf-8")
    )
    for title, cmdline in entries:
        total_len = len(cmdline.encode("utf-8")) + max_pkgs_len
        if total_len > 256:
            raise ValueError(
                f"boot entry {title!r} cmdline + all selectable components exceeds "
                f"256-byte BootInfo limit ({total_len} bytes)"
            )
    lines = [
        "# Nilix OS UEFI Bootloader Configuration (Debian/Fedora-style GNU/glibc selector)",
        f"timeout {timeout_secs}",
        "default 0",
        "",
        "# Selectable GNU/glibc 2.41 install components (press 'c' in UEFI menu)",
    ]
    for cid, label, default_on in components:
        suffix = " [default]" if default_on else ""
        lines.append(f"component {cid} {label}{suffix}")
    lines.append("")
    for title, cmdline in entries:
        lines.extend([
            f"entry {title}",
            "    kernel \\kernel.elf",
            "    initramfs \\initramfs.cpio",
            f"    cmdline {cmdline}",
            "",
        ])
    return "\n".join(lines)


def _set_tree_mtime(root: Path, epoch: int) -> None:
    """Normalize timestamps across a staging tree for deterministic image builds."""
    directories = [root]
    while directories:
        directory = directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    directories.append(Path(entry.path))
                else:
                    os.utime(entry.path, (epoch, epoch), follow_symlinks=False)
        os.utime(directory, (epoch, epoch), follow_symlinks=False)


def _normalize_fat32_dir_timestamps(efi_img: Path, epoch: int) -> None:
    """Clamp FAT directory timestamps (created by mmd/mformat) to `epoch` UTC."""
    import time

    tm = time.gmtime(epoch)
    dos_time = ((tm.tm_hour & 0x1F) << 11) | ((tm.tm_min & 0x3F) << 5) | ((tm.tm_sec // 2) & 0x1F)
    dos_date = (((max(tm.tm_year, 1980) - 1980) & 0x7F) << 9) | ((tm.tm_mon & 0x0F) << 5) | (tm.tm_mday & 0x1F)
    t_bytes = dos_time.to_bytes(2, "little")
    d_bytes = dos_date.to_bytes(2, "little")

    data = bytearray(efi_img.read_bytes())
    bps = int.from_bytes(data[11:13], "little")
    spc = data[13]
    reserved = int.from_bytes(data[14:16], "little")
    num_fats = data[16]
    fat_sz = int.from_bytes(data[36:40], "little")
    root_cluster = int.from_bytes(data[44:48], "little")
    fat_start = reserved * bps
    data_start = (reserved + num_fats * fat_sz) * bps
    cluster_bytes = bps * spc

    def cluster_chain(start: int) -> list[int]:
        chain: list[int] = []
        seen: set[int] = set()
        cur = start
        while 2 <= cur < 0x0FFF_FFF8 and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            off = fat_start + cur * 4
            if off + 4 > len(data):
                break
            cur = int.from_bytes(data[off : off + 4], "little") & 0x0FFF_FFFF
        return chain

    visited_dirs: set[int] = set()
    queue: list[int] = [root_cluster]
    while queue:
        dir_cl = queue.pop(0)
        if dir_cl in visited_dirs:
            continue
        visited_dirs.add(dir_cl)
        for cl in cluster_chain(dir_cl):
            base = data_start + (cl - 2) * cluster_bytes
            for off in range(base, base + cluster_bytes, 32):
                first = data[off]
                if first == 0x00:
                    break
                if first == 0xE5:
                    continue
                attr = data[off + 11]
                if attr == 0x0F:
                    continue
                # Creation time tenths, creation time/date, last access date, write time/date.
                data[off + 13] = 0
                data[off + 14 : off + 16] = t_bytes
                data[off + 16 : off + 18] = d_bytes
                data[off + 18 : off + 20] = d_bytes
                data[off + 22 : off + 24] = t_bytes
                data[off + 24 : off + 26] = d_bytes
                if (attr & 0x10) and data[off : off + 11] not in (b".          ", b"..         "):
                    hi = int.from_bytes(data[off + 20 : off + 22], "little")
                    lo = int.from_bytes(data[off + 26 : off + 28], "little")
                    child_cl = (hi << 16) | lo
                    if child_cl >= 2:
                        queue.append(child_cl)

    efi_img.write_bytes(data)


def _normalize_iso9660_timestamps(iso_path: Path, epoch: int) -> None:
    """Normalize ISO9660 PVD/SVD, directory records, and Rock Ridge TF timestamps."""
    import time

    tm = time.gmtime(epoch)
    iso_dt = (
        f"{tm.tm_year:04d}{tm.tm_mon:02d}{tm.tm_mday:02d}"
        f"{tm.tm_hour:02d}{tm.tm_min:02d}{tm.tm_sec:02d}00"
    ).encode("ascii") + b"\x00"
    rec_dt = bytes([
        max(0, tm.tm_year - 1900),
        tm.tm_mon,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        0,
    ])

    iso_size = iso_path.stat().st_size

    with iso_path.open("r+b") as f:
        def normalize_dir_tree(root_extent: int, root_size: int) -> None:
            visited: set[int] = set()
            queue: list[tuple[int, int]] = [(root_extent, root_size)]
            while queue:
                ext, size = queue.pop(0)
                if ext in visited or ext == 0 or size == 0:
                    continue
                visited.add(ext)
                base = ext * 2048
                if base >= iso_size:
                    continue
                read_len = min(size, iso_size - base)
                f.seek(base)
                buf = bytearray(f.read(read_len))
                pos = 0
                end = len(buf)
                while pos < end:
                    rec_len = buf[pos]
                    if rec_len == 0:
                        pos = ((pos // 2048) + 1) * 2048
                        continue
                    if pos + rec_len > end or rec_len < 34:
                        break
                    # 7-byte Recording Date and Time at offset 18..25
                    buf[pos + 18 : pos + 25] = rec_dt
                    flags = buf[pos + 25]
                    name_len = buf[pos + 32]
                    file_id = buf[pos + 33 : pos + 33 + name_len]
                    # System Use (Rock Ridge) area starts after File Identifier + optional pad byte
                    su_off = pos + 33 + name_len + (1 if (name_len % 2 == 0) else 0)
                    su_end = pos + rec_len
                    while su_off + 4 <= su_end:
                        sig = bytes(buf[su_off : su_off + 2])
                        su_len = buf[su_off + 2]
                        if su_len < 4 or su_off + su_len > su_end:
                            break
                        if sig == b"TF" and su_len >= 5:
                            tf_flags = buf[su_off + 4]
                            long_form = bool(tf_flags & 0x80)
                            ts_size = 17 if long_form else 7
                            ts_bytes = iso_dt if long_form else rec_dt
                            t_off = su_off + 5
                            while t_off + ts_size <= su_off + su_len:
                                buf[t_off : t_off + ts_size] = ts_bytes
                                t_off += ts_size
                        su_off += su_len
                    if (flags & 0x02) and file_id not in (b"\x00", b"\x01"):
                        child_ext = int.from_bytes(buf[pos + 2 : pos + 6], "little")
                        child_size = int.from_bytes(buf[pos + 10 : pos + 14], "little")
                        queue.append((child_ext, child_size))
                    pos += rec_len
                f.seek(base)
                f.write(buf)

        for sector in range(16, 24):
            base = sector * 2048
            if base + 2048 > iso_size:
                break
            f.seek(base)
            vd = bytearray(f.read(2048))
            if len(vd) < 2048 or vd[1:6] != b"CD001":
                break
            vd_type = vd[0]
            if vd_type == 0xFF:
                break
            if vd_type in (1, 2):
                # Root Directory Record recording timestamp at offset 156 + 18..25
                vd[156 + 18 : 156 + 25] = rec_dt
                # Volume Creation (813..830), Modification (830..847), Effective (864..881)
                vd[813:830] = iso_dt
                vd[830:847] = iso_dt
                vd[864:881] = iso_dt
                f.seek(base)
                f.write(vd)
                root_ext = int.from_bytes(vd[156 + 2 : 156 + 6], "little")
                root_size = int.from_bytes(vd[156 + 10 : 156 + 14], "little")
                normalize_dir_tree(root_ext, root_size)


def build_efi_boot_image(
    efi_img: Path,
    efi_bin: Path,
    kernel_elf: Path,
    initramfs_cpio: Path,
    cfg_file: Path,
    build_epoch: int,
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

    for src in (efi_bin, cfg_file, kernel_elf, initramfs_cpio):
        os.utime(src, (build_epoch, build_epoch))

    env = {
        **os.environ,
        "MTOOLS_SKIP_CHECK": "1",
        "SOURCE_DATE_EPOCH": str(build_epoch),
        "TZ": "UTC",
    }
    subprocess.run(
        ["mformat", "-i", str(efi_img), "-F", "-N", "4e696c78", "-v", "NILIX_ESP", "::"],
        check=True,
        env=env,
    )
    for d in ("::/EFI", "::/EFI/BOOT", "::/loader"):
        subprocess.run(["mmd", "-i", str(efi_img), d], check=True, env=env)
    subprocess.run(
        ["mcopy", "-m", "-i", str(efi_img), str(efi_bin), "::/EFI/BOOT/BOOTX64.EFI"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-m", "-i", str(efi_img), str(cfg_file), "::/loader/nilix.cfg"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-m", "-i", str(efi_img), str(kernel_elf), "::/kernel.elf"],
        check=True,
        env=env,
    )
    subprocess.run(
        ["mcopy", "-m", "-i", str(efi_img), str(initramfs_cpio), "::/initramfs.cpio"],
        check=True,
        env=env,
    )
    _normalize_fat32_dir_timestamps(efi_img, build_epoch)
    os.utime(efi_img, (build_epoch, build_epoch))


def build_iso_image(
    iso_root: Path,
    out_iso: Path,
    volume_id: str,
    build_epoch: int,
) -> None:
    out_iso.parent.mkdir(parents=True, exist_ok=True)
    _set_tree_mtime(iso_root, build_epoch)
    xorriso = shutil.which("xorriso")
    mkisofs = shutil.which("mkisofs") or shutil.which("genisoimage")
    env = {**os.environ, "SOURCE_DATE_EPOCH": str(build_epoch), "TZ": "UTC"}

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

    subprocess.run(cmd, check=True, env=env)
    _fix_eltorito_efi_sector_count(out_iso, iso_root / "efiboot.img")
    _normalize_iso9660_timestamps(out_iso, build_epoch)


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


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _live_tar_path(name: str) -> str:
    path = Path(name)
    if not name or "\0" in name or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe tar entry in live desktop rootfs: {name!r}")
    return path.as_posix()


def _extract_live_rootfs(tarball_path: Path, stage: Path) -> int:
    """Extract regular files and links without ever delegating path lookup to tar."""
    total_bytes = 0
    hardlinks: dict[str, str] = {}
    symlinks: set[str] = set()
    with tarfile.open(tarball_path, "r:gz") as tf:
        for member in tf:
            rel = _live_tar_path(member.name)
            if member.isdev() or (rel == "." and member.isdir()):
                continue
            hardlinks.pop(rel, None)
            mode = stat.S_IMODE(member.mode) & ~0o6000
            if member.isdir():
                dest = safe_dest_path(stage, rel, follow_leaf=True)
                dest.mkdir(exist_ok=True)
                os.chmod(dest, mode | 0o700)
            elif member.isreg():
                dest = fresh_file(stage, rel)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"missing tar data for {rel!r}")
                with src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, length=128 * 1024)
                os.chmod(dest, mode)
                total_bytes += member.size
            elif member.issym():
                if not member.linkname or "\0" in member.linkname:
                    raise ValueError(f"invalid symlink target for {rel!r}")
                os.symlink(member.linkname, fresh_file(stage, rel))
                symlinks.add(rel)
            elif member.islnk():
                hardlinks[rel] = _live_tar_path(member.linkname)
            else:
                raise ValueError(f"unsupported tar entry in live desktop rootfs: {rel!r}")

    # Check even unused links, including forward references and dangling links.
    for rel in symlinks:
        safe_dest_path(stage, rel, follow_leaf=True, create_parents=False)

    # Hardlink names refer to the archive root. Resolve both paths again after
    # extraction, since later entries may have changed their parent directories.
    while hardlinks:
        rel, target_rel = hardlinks.popitem()
        chain = [rel]
        while target_rel in hardlinks:
            chain.append(target_rel)
            target_rel = hardlinks.pop(target_rel)
        if target_rel in chain:
            raise ValueError(f"hardlink cycle in live desktop rootfs: {target_rel!r}")
        target = safe_dest_path(stage, target_rel, create_parents=False)
        if not os.path.lexists(target) or not stat.S_ISREG(target.lstat().st_mode):
            raise ValueError(f"invalid hardlink {rel!r} to {target_rel!r}")
        for name in reversed(chain):
            dest = safe_dest_path(stage, name)
            if dest == target:
                raise ValueError(f"hardlink to itself: {name!r}")
            dest.unlink(missing_ok=True)
            os.link(target, dest, follow_symlinks=False)
    return total_bytes


def build_live_desktop_image(
    tarball_path: Path,
    live_dir: Path,
    build_epoch: int,
    fmt: str = "auto",
) -> tuple[str, Path]:
    """Pack a GNU/glibc Wayland/GNOME/KDE rootfs tarball into a read-only Live
    image for Fedora-style Live Desktop ISO boot (ISO9660 -> loop0 ->
    SquashFS/Ext2 RO + tmpfs OverlayFS -> Desktop + Welcome/Installer/Rescue Hub).

    When `fmt == "auto"`, uses gzip-compressed SquashFS v4.0 (`/live/desktop.sqfs`)
    if `mksquashfs` is available on PATH (keeping multi-edition ISOs well below
    GitHub Releases' 2.0 GiB asset limit), falling back to `/live/desktop.ext2`.
    """
    if fmt not in LIVE_DESKTOP_FORMATS:
        raise ValueError(f"unsupported live desktop format {fmt!r}")

    mksquashfs = shutil.which("mksquashfs")
    use_squashfs = fmt == "squashfs" or (fmt == "auto" and mksquashfs is not None)
    if use_squashfs and not mksquashfs:
        raise FileNotFoundError("mksquashfs (squashfs-tools) is required for --live-desktop-format squashfs")

    mke2fs = shutil.which("mke2fs") or "/sbin/mke2fs"
    if not use_squashfs and not Path(mke2fs).exists():
        raise FileNotFoundError("mke2fs is required to build /live/desktop.ext2")

    with tempfile.TemporaryDirectory(prefix="nilix-live-desktop-stage-") as td:
        stage = Path(td) / "root"
        stage.mkdir()
        total_bytes = _extract_live_rootfs(tarball_path, stage)

        def has_file(rel: str) -> bool:
            return safe_dest_path(stage, rel, follow_leaf=True, create_parents=False).is_file()

        # Strip installed-disk sentinel from Live Desktop image so tools recognize Live mode
        safe_dest_path(stage, "etc/nilix-installed", create_parents=False).unlink(missing_ok=True)

        # Ensure mountpoints exist inside the read-only lower layer
        for rel in ("dev", "dev/pts", "dev/shm", "proc", "sys", "boot", "run", "run/live-iso", "tmp", "var/log"):
            d = safe_dest_path(stage, rel, follow_leaf=True)
            d.mkdir(exist_ok=True)
            os.chmod(d, 0o1777 if rel in ("tmp", "dev/shm") else 0o755)

        # Ensure Fedora-style wallpaper, icons, GTK3 dark theme, and Welcome/Installer/Rescue hub
        assets_dir = Path(__file__).resolve().parent / "assets"
        if assets_dir.is_dir():
            sys.path.insert(0, str(assets_dir))
            import generate_desktop_assets  # noqa: E402

            generate_desktop_assets.generate_aurora_wallpaper(
                fresh_file(stage, "usr/share/backgrounds/nilix-aurora.png")
            )
            # Generate in an empty directory so each destination leaf can be
            # replaced safely, even when the archive supplied individual links.
            icons = Path(td) / "icons"
            generate_desktop_assets.generate_panel_icons(icons)
            for icon in sorted(icons.iterdir()):
                shutil.copyfile(icon, fresh_file(stage, f"usr/share/nilix/icons/{icon.name}"))
            hub_src = assets_dir / "nilix_desktop_hub.py"
            if hub_src.is_file():
                hub_dst = fresh_file(stage, "usr/bin/nilix-desktop-hub")
                shutil.copyfile(hub_src, hub_dst)
                os.chmod(hub_dst, 0o755)

        gtk_ini = fresh_file(stage, "etc/gtk-3.0/settings.ini")
        gtk_ini.write_text(
            "[Settings]\n"
            "gtk-theme-name=Adwaita-dark\n"
            "gtk-application-prefer-dark-theme=1\n"
            "gtk-icon-theme-name=hicolor\n"
            "gtk-font-name=DejaVu Sans 10\n"
            "gtk-cursor-theme-size=24\n",
            encoding="utf-8",
        )

        # Build polished GNOME-style top-bar weston.ini with Install, Rescue, and Preinstalled Apps
        weston_ini = fresh_file(stage, "etc/xdg/weston/weston.ini")
        has_gtk_hub = has_file("usr/bin/python3") and has_file("usr/bin/nilix-desktop-hub")
        install_cmd = "/usr/bin/nilix-desktop-hub --install" if has_gtk_hub else "/sbin/nilix-install --wayland"
        rescue_cmd = "/usr/bin/nilix-desktop-hub --rescue" if has_gtk_hub else "/usr/bin/foot"
        launchers = [
            ("/usr/share/nilix/icons/install.png", install_cmd),
            ("/usr/share/nilix/icons/rescue.png", rescue_cmd),
        ]
        if has_file("usr/bin/pcmanfm"):
            launchers.append(("/usr/share/nilix/icons/files.png", "/usr/bin/pcmanfm"))
        if has_file("usr/bin/firefox-nilix"):
            launchers.append(("/usr/share/nilix/icons/browser.png", "/usr/bin/firefox-nilix"))
        if has_file("usr/bin/mousepad"):
            launchers.append(("/usr/share/nilix/icons/editor.png", "/usr/bin/mousepad"))
        if has_file("usr/bin/lxtask"):
            launchers.append(("/usr/share/nilix/icons/monitor.png", "/usr/bin/lxtask"))
        launchers.append(("/usr/share/nilix/icons/terminal.png", "/usr/bin/foot"))
        wlines = [
            "[core]",
            "backend=drm-backend.so",
            "renderer=pixman",
            "idle-time=0",
            "require-input=false",
            "",
            "[shell]",
            "background-image=/usr/share/backgrounds/nilix-aurora.png",
            "background-type=scale-crop",
            "background-color=0xff0f172a",
            "panel-color=0xee0f172a",
            "panel-position=bottom",
            "clock-format=minutes-24h",
            "locking=false",
            "",
        ]
        for icon_p, cmd_p in launchers:
            wlines.extend(["[launcher]", f"icon={icon_p}", f"path={cmd_p}", ""])
        wlines.extend([
            "[terminal]",
            "font=DejaVu Sans Mono",
            "font-size=13",
            "term=xterm-256color",
            "",
        ])
        weston_ini.write_text("\n".join(wlines), encoding="utf-8")

        # Write Live Desktop launcher script executed inside chroot(/run/live-root)
        launcher = fresh_file(stage, "usr/bin/start-live-desktop")
        launcher.write_text(
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/tmp/xdg-runtime\n"
            "export SEATD_SOCK=/run/seatd.sock\n"
            "export LIBSEAT_BACKEND=seatd\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "export GDK_BACKEND=wayland\n"
            "export GTK_THEME=Adwaita:dark\n"
            "export XKB_CONFIG_ROOT=/usr/share/X11/xkb\n"
            "export XKB_DEFAULT_RULES=evdev\n"
            "export XKB_DEFAULT_MODEL=pc105\n"
            "export XKB_DEFAULT_LAYOUT=us\n"
            "export MOZ_ENABLE_WAYLAND=1\n"
            "export NO_AT_BRIDGE=1\n"
            "export PYTHONDONTWRITEBYTECODE=1\n"
            "mount -n -t tmpfs -o size=512M tmpfs /tmp 2>/dev/null || true\n"
            "mount -n -t tmpfs -o size=512M tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /tmp /dev/shm 2>/dev/null || true\n"
            'mkdir -p "$XDG_RUNTIME_DIR" /var/log /run/udev/data /var/cache/fontconfig /tmp/.X11-unix /root/.config /root/.local/share /root/.cache\n'
            'chmod 0700 "$XDG_RUNTIME_DIR" && chmod 1777 /tmp/.X11-unix\n'
            "if [ -x /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/gdk-pixbuf-query-loaders ]; then\n"
            "    /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/gdk-pixbuf-query-loaders --update-cache >/dev/null 2>&1 || true\n"
            "fi\n"
            "if [ ! -f /usr/share/mime/mime.cache ] && [ -x /usr/bin/update-mime-database ]; then\n"
            "    /usr/bin/update-mime-database /usr/share/mime >/dev/null 2>&1 || true\n"
            "fi\n"
            "printf 'I:1\\nE:ID_INPUT=1\\nE:ID_INPUT_KEYBOARD=1\\nE:ID_SEAT=seat0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c13:64\n"
            "printf 'I:2\\nE:ID_INPUT=1\\nE:ID_INPUT_MOUSE=1\\nE:ID_SEAT=seat0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c13:65\n"
            "printf 'I:3\\nE:ID_SEAT=seat0\\nE:ID_PATH=platform-simple-framebuffer.0\\nE:ID_FOR_SEAT=drm-platform-simple_framebuffer_0\\nG:seat\\nG:master-of-seat\\nQ:seat\\nQ:master-of-seat\\n' > /run/udev/data/c226:0\n"
            "printf 'I:4\\nE:ID_SEAT=seat0\\nE:ID_PATH=platform-simple-framebuffer.0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c226:128\n"
            "mkdir -p /run/udev/tags/seat /run/udev/tags/master-of-seat /run/dbus\n"
            "touch /run/udev/tags/seat/c13:64 /run/udev/tags/seat/c13:65 /run/udev/tags/seat/c226:0 /run/udev/tags/seat/c226:128 /run/udev/tags/master-of-seat/c226:0\n"
            "DESKTOP_CHOICE=\"auto\"\n"
            "for tok in $(cat /proc/cmdline 2>/dev/null); do\n"
            "    case \"$tok\" in nilix.desktop=*) DESKTOP_CHOICE=\"${tok#nilix.desktop=}\" ;; esac\n"
            "done\n"
            "if [ \"$DESKTOP_CHOICE\" = \"auto\" ]; then\n"
            "    if [ -x /usr/bin/gnome-shell ] && [ -x /usr/sbin/nilix-logind ]; then DESKTOP_CHOICE=\"gnome\"\n"
            "    elif [ -x /usr/bin/kwin_wayland ] && [ -x /usr/sbin/nilix-logind ]; then DESKTOP_CHOICE=\"kde\"\n"
            "    else DESKTOP_CHOICE=\"weston\"; fi\n"
            "fi\n"
            "if [ \"$DESKTOP_CHOICE\" = \"gnome\" ] && [ -x /usr/bin/gnome-shell ]; then\n"
            "    export XDG_RUNTIME_DIR=/run/user/0 XDG_SESSION_TYPE=wayland XDG_SESSION_ID=1 XDG_SEAT=seat0 XDG_VTNR=1 XDG_CURRENT_DESKTOP=GNOME GSETTINGS_BACKEND=memory\n"
            "    unset LIBGL_ALWAYS_SOFTWARE GALLIUM_DRIVER\n"
            "    mkdir -p \"$XDG_RUNTIME_DIR\" && chmod 0700 \"$XDG_RUNTIME_DIR\"\n"
            "    rm -f /run/dbus/pid /run/dbus/system_bus_socket\n"
            "    dbus-daemon --system --fork\n"
            "    /usr/sbin/nilix-logind >/var/log/nilix-logind.log 2>&1 &\n"
            "    LPID=$!\n"
            "    i=0; while [ \"$i\" -lt 100 ] && ! grep -q 'acquired org.freedesktop.login1' /var/log/nilix-logind.log 2>/dev/null; do sleep 0.2; i=$((i + 1)); done\n"
            "    dbus-run-session -- gnome-shell --wayland --display-server --no-x11 >/var/log/gnome-shell.log 2>&1 &\n"
            "    WPID=$!\n"
            "    i=0; while [ ! -S \"$XDG_RUNTIME_DIR/wayland-0\" ] && [ \"$i\" -lt 360 ]; do sleep 0.25; i=$((i + 1)); done\n"
            "    if [ -S \"$XDG_RUNTIME_DIR/wayland-0\" ]; then\n"
            "        echo \"[nilix-live-desktop] Wayland display wayland-0 ready (GNOME Shell 48)\"\n"
            "        sleep 2.0\n"
            "        [ -x /usr/bin/nilix-desktop-hub ] && WAYLAND_DISPLAY=wayland-0 /usr/bin/python3 -B /usr/bin/nilix-desktop-hub --welcome >/var/log/nilix-desktop-hub.log 2>&1 &\n"
            "    fi\n"
            "    wait \"$WPID\"\n"
            "    kill \"$LPID\" 2>/dev/null || true\n"
            "    exit 0\n"
            "elif [ \"$DESKTOP_CHOICE\" = \"kde\" ] && [ -x /usr/bin/kwin_wayland ]; then\n"
            "    export XDG_RUNTIME_DIR=/run/user/0 XDG_SESSION_TYPE=wayland XDG_SESSION_ID=1 XDG_SEAT=seat0 XDG_VTNR=1 XDG_CURRENT_DESKTOP=KDE KDE_SESSION_VERSION=6 QT_QPA_PLATFORM=wayland QT_QUICK_BACKEND=software KWIN_COMPOSE=Q\n"
            "    rm -f /usr/share/dbus-1/system-services/org.freedesktop.UDisks2.service /usr/share/dbus-1/system-services/org.freedesktop.UPower.service 2>/dev/null || true\n"
            "    mkdir -p \"$XDG_RUNTIME_DIR\" && chmod 0700 \"$XDG_RUNTIME_DIR\"\n"
            "    rm -f /run/dbus/pid /run/dbus/system_bus_socket\n"
            "    dbus-daemon --system --fork\n"
            "    /usr/sbin/nilix-logind >/var/log/nilix-logind.log 2>&1 &\n"
            "    LPID=$!\n"
            "    i=0; while [ \"$i\" -lt 100 ] && ! grep -q 'acquired org.freedesktop.login1' /var/log/nilix-logind.log 2>/dev/null; do sleep 0.2; i=$((i + 1)); done\n"
            "    dbus-run-session -- sh -c '\n"
            "        kwin_wayland --drm --no-lockscreen --socket=wayland-0 >/var/log/kwin.log 2>&1 &\n"
            "        KWP=$!\n"
            "        i=0; while [ ! -S /run/user/0/wayland-0 ] && [ \"$i\" -lt 360 ]; do sleep 0.25; i=$((i + 1)); done\n"
            "        if [ -S /run/user/0/wayland-0 ]; then\n"
            "            echo \"[nilix-live-desktop] Wayland display wayland-0 ready (KDE Plasma 6)\"\n"
            "            WAYLAND_DISPLAY=wayland-0 plasmashell --no-respawn >/var/log/plasmashell.log 2>&1 &\n"
            "            PSP=$!\n"
            "            sleep 4\n"
            "            [ -x /usr/bin/nilix-desktop-hub ] && WAYLAND_DISPLAY=wayland-0 /usr/bin/python3 -B /usr/bin/nilix-desktop-hub --welcome >/var/log/nilix-desktop-hub.log 2>&1 &\n"
            "            wait \"$KWP\"\n"
            "            kill \"$PSP\" 2>/dev/null || true\n"
            "        fi\n"
            "    '\n"
            "    kill \"$LPID\" 2>/dev/null || true\n"
            "    exit 0\n"
            "fi\n"
            "rm -f /run/seatd.sock\n"
            "seatd -u root -g root >/var/log/seatd.log 2>&1 &\n"
            "SEATPID=$!\n"
            "sleep 0.3\n"
            "/usr/bin/weston --backend=drm --renderer=pixman --socket=wayland-0 --config=/etc/xdg/weston/weston.ini --log=/var/log/weston.log >/var/log/weston-stdout.log 2>&1 &\n"
            "WPID=$!\n"
            "i=0\n"
            'while [ ! -S "$XDG_RUNTIME_DIR/wayland-0" ] && [ "$i" -lt 60 ]; do sleep 0.2; i=$((i + 1)); done\n'
            'if [ -S "$XDG_RUNTIME_DIR/wayland-0" ]; then\n'
            '    echo "[nilix-live-desktop] Wayland display wayland-0 ready"\n'
            "    sleep 1.0\n"
            '    if [ -x /usr/bin/nilix-desktop-hub ] && [ -x /usr/bin/python3 ]; then\n'
            "        WAYLAND_DISPLAY=wayland-0 /usr/bin/python3 -B /usr/bin/nilix-desktop-hub --welcome >/var/log/nilix-desktop-hub.log 2>&1 &\n"
            "    else\n"
            "        WAYLAND_DISPLAY=wayland-0 /sbin/nilix-install --from-cmdline --wayland >/var/log/nilix-install-gui.log 2>&1 &\n"
            "    fi\n"
            "else\n"
            "    cat /var/log/weston.log /var/log/weston-stdout.log /var/log/seatd.log 2>/dev/null || true\n"
            '    kill "$WPID" "$SEATPID" 2>/dev/null || true\n'
            "    exit 1\n"
            "fi\n"
            'wait "$WPID"\n'
            'kill "$SEATPID" 2>/dev/null || true\n',
            encoding="utf-8",
        )
        os.chmod(launcher, 0o755)
        _set_tree_mtime(stage, build_epoch)

        live_dir.mkdir(parents=True, exist_ok=True)
        if use_squashfs:
            assert mksquashfs is not None
            out_sqfs = fresh_file(live_dir, "desktop.sqfs")
            env = {
                **os.environ,
                "SOURCE_DATE_EPOCH": str(build_epoch),
                "TZ": "UTC",
            }
            subprocess.run(
                [
                    mksquashfs,
                    str(stage),
                    str(out_sqfs),
                    "-comp",
                    "gzip",
                    "-b",
                    "131072",
                    "-no-xattrs",
                    "-all-root",
                    "-noappend",
                    "-quiet",
                ],
                check=True,
                env=env,
            )
            os.chmod(out_sqfs, 0o644)
            os.utime(out_sqfs, (build_epoch, build_epoch))
            return ("squashfs", out_sqfs)

        # Fallback: size Ext2 image conservatively (content + 160 MiB metadata/slack, 4 MiB aligned)
        out_ext2 = fresh_file(live_dir, "desktop.ext2")
        size_mib = max(256, ((total_bytes // (1024 * 1024)) + 160 + 3) & ~3)
        with out_ext2.open("wb") as f:
            f.truncate(size_mib * 1024 * 1024)
        env = os.environ.copy()
        env["E2FSPROGS_FAKE_TIME"] = str(build_epoch)
        subprocess.run(
            [
                mke2fs,
                "-q",
                "-t", "ext2",
                "-b", "4096",
                "-L", "NILIX_LIVE",
                "-U", "4e696c69-784c-4956-8500-000000000001",
                "-O", "^has_journal",
                "-E", "root_owner=0:0,hash_seed=4e696c69-784c-4956-8500-000000000002",
                "-d", str(stage),
                "-F",
                str(out_ext2),
            ],
            check=True,
            env=env,
        )
        os.chmod(out_ext2, 0o644)
        os.utime(out_ext2, (build_epoch, build_epoch))
        return ("ext2", out_ext2)


def build_live_iso(
    esp_dir: Path,
    out_iso: Path,
    dist_dir: Path,
    boot_script: Path | None,
    timeout_secs: int,
    extra_cmdline: str,
    volume_id: str,
    extra_iso_dir: Path | None = None,
    payload_dir: Path | None = None,
    live_desktop_rootfs: Path | None = None,
    live_desktop_format: str = "auto",
    iso_flavor: str = "standard",
    reuse_prebuilt_dist: bool = False,
    extra_rootfs_files: dict[str, tuple[Path, int]] | None = None,
    version: str = DEFAULT_VERSION,
) -> dict[str, object]:
    ver = validate_release_version(version)
    if iso_flavor not in ISO_FLAVORS:
        raise ValueError(f"unsupported iso_flavor {iso_flavor!r} (expected one of {ISO_FLAVORS})")
    if live_desktop_format not in LIVE_DESKTOP_FORMATS:
        raise ValueError(
            f"unsupported live_desktop_format {live_desktop_format!r} "
            f"(expected one of {LIVE_DESKTOP_FORMATS})"
        )
    if iso_flavor in ("all-in-one", "workstation-gnome", "kde-plasma") and live_desktop_rootfs is None:
        raise ValueError(f"--iso-flavor {iso_flavor} requires --live-desktop-rootfs")
    efi_bin = esp_dir / "EFI/BOOT/BOOTX64.EFI"
    kernel_elf = esp_dir / "kernel.elf"
    for req in (efi_bin, kernel_elf):
        if not req.is_file():
            raise FileNotFoundError(
                f"missing required build artifact {req} (run `make build` first)"
            )

    build_epoch = int(os.environ.get("SOURCE_DATE_EPOCH", str(DEFAULT_BUILD_EPOCH)))
    ensure_system_dist(dist_dir, reuse_prebuilt=reuse_prebuilt_dist)

    with tempfile.TemporaryDirectory(prefix="nilix-live-iso-") as td:
        td_path = Path(td)
        staged_efi = td_path / "BOOTX64.EFI"
        shutil.copyfile(efi_bin, staged_efi)
        staged_kernel = td_path / "kernel.elf"
        shutil.copyfile(kernel_elf, staged_kernel)
        strip_bin = shutil.which("strip")
        if strip_bin:
            subprocess.run([strip_bin, "--strip-unneeded", str(staged_kernel)], check=True)

        rootfs_stage = td_path / "rootfs"
        rootfs_stage.mkdir()
        stage_live_rootfs(
            rootfs_stage,
            dist_dir,
            staged_efi,
            staged_kernel,
            boot_script,
            extra_rootfs_files=extra_rootfs_files,
            version=ver,
        )

        initramfs_cpio = td_path / "initramfs.cpio"
        entry_count = write_cpio_newc(rootfs_stage, initramfs_cpio, mtime=build_epoch)

        cfg_file = td_path / "nilix.cfg"
        cfg_file.write_text(
            build_nilix_cfg(
                timeout_secs,
                extra_cmdline,
                has_live_desktop=(live_desktop_rootfs is not None),
                iso_flavor=iso_flavor,
            ),
            encoding="utf-8",
        )

        iso_root = td_path / "iso"
        iso_root.mkdir()
        (iso_root / "loader").mkdir()
        shutil.copyfile(cfg_file, iso_root / "loader/nilix.cfg")
        (iso_root / "README.txt").write_text(
            f"Nilix OS {ver} x86_64 UEFI Live ISO ({iso_flavor})\n"
            "Boot under UEFI firmware (OVMF / physical UEFI x86_64).\n"
            "Includes built-in System Rescue & Repair tools and Live CLI Shell.\n",
            encoding="utf-8",
        )
        if extra_iso_dir is not None and extra_iso_dir.is_dir():
            reserved_efi = extra_iso_dir / "efiboot.img"
            if reserved_efi.exists() or reserved_efi.is_symlink():
                raise ValueError(
                    "extra_iso_dir must not contain reserved top-level entry 'efiboot.img'"
                )
            shutil.copytree(extra_iso_dir, iso_root, symlinks=True, dirs_exist_ok=True)

        if payload_dir is not None:
            if not payload_dir.is_dir() or payload_dir.is_symlink():
                raise FileNotFoundError(
                    f"payload_dir must be a real directory: {payload_dir}"
                )
            dst_payload = iso_root / "payload"
            if dst_payload.is_symlink():
                raise ValueError("extra_iso_dir must not contain a symlink at 'payload'")
            dst_payload.mkdir(parents=True, exist_ok=True)
            copied_tarballs = 0
            for entry in sorted(payload_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink():
                    raise ValueError(
                        f"payload_dir entry must not be a symlink: {entry}"
                    )
                if entry.is_file() and (
                    entry.name.endswith(".tar.gz") or entry.name == "SHA256SUMS.txt"
                ):
                    dst = dst_payload / entry.name
                    if dst.is_symlink():
                        raise ValueError(f"refusing overwrite of symlink {dst}")
                    shutil.copyfile(entry, dst)
                    os.chmod(dst, 0o644)
                    os.utime(dst, (build_epoch, build_epoch))
                    if entry.name.endswith(".tar.gz"):
                        copied_tarballs += 1
                elif entry.is_dir() and entry.name == "pkgs":
                    dst_pkgs = dst_payload / "pkgs"
                    if dst_pkgs.is_symlink():
                        raise ValueError("refusing symlink at payload/pkgs")
                    dst_pkgs.mkdir(exist_ok=True)
                    for pkg_entry in sorted(entry.iterdir(), key=lambda p: p.name):
                        if pkg_entry.is_symlink():
                            raise ValueError(
                                f"payload_dir pkgs entry must not be a symlink: {pkg_entry}"
                            )
                        if pkg_entry.is_file() and pkg_entry.name.endswith(".tar.gz"):
                            dst = dst_pkgs / pkg_entry.name
                            if dst.is_symlink():
                                raise ValueError(f"refusing overwrite of symlink {dst}")
                            shutil.copyfile(pkg_entry, dst)
                            os.chmod(dst, 0o644)
                            os.utime(dst, (build_epoch, build_epoch))
                            copied_tarballs += 1
            if copied_tarballs == 0:
                raise ValueError(
                    f"payload_dir {payload_dir} contains no *.tar.gz rootfs artifacts"
                )

        actual_live_fmt: str | None = None
        if live_desktop_rootfs is not None:
            if not live_desktop_rootfs.is_file():
                raise FileNotFoundError(
                    f"live_desktop_rootfs does not exist: {live_desktop_rootfs}"
                )
            actual_live_fmt, _live_img_path = build_live_desktop_image(
                live_desktop_rootfs,
                iso_root / "live",
                build_epoch,
                fmt=live_desktop_format,
            )

        efi_img = iso_root / "efiboot.img"
        build_efi_boot_image(
            efi_img, staged_efi, staged_kernel, initramfs_cpio, cfg_file, build_epoch
        )
        build_iso_image(iso_root, out_iso, volume_id, build_epoch)

        sha256 = _sha256_file_stream(out_iso)
        return {
            "version": ver,
            "iso_flavor": iso_flavor,
            "live_desktop_format": actual_live_fmt,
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
        "--dist",
        type=Path,
        default=None,
        help="Explicit prebuilt userspace dist directory (reused if populated); defaults to incremental build in target/userspace-dist",
    )
    parser.add_argument("--boot-script", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=3)
    parser.add_argument("--extra-cmdline", type=str, default="")
    parser.add_argument("--volume-id", type=str, default=DEFAULT_VOLUME_ID)
    parser.add_argument(
        "--version",
        type=str,
        default=os.environ.get("NILIX_VERSION", DEFAULT_VERSION),
        help="Release version string embedded in /etc/os-release and README.txt",
    )
    parser.add_argument("--extra-iso-dir", type=Path, default=None)
    parser.add_argument(
        "--payload-dir",
        type=Path,
        default=None,
        help="Optional directory of GNU/glibc *-rootfs.tar.gz + SHA256SUMS.txt to embed under ISO9660 /payload/ for offline installation",
    )
    parser.add_argument(
        "--live-desktop-rootfs",
        type=Path,
        default=None,
        help="Optional GNU/glibc desktop *-rootfs.tar.gz to pack into ISO9660 /live/desktop.{sqfs,ext2} for Fedora-style Live Desktop + Installer + Rescue boot",
    )
    parser.add_argument(
        "--live-desktop-format",
        choices=LIVE_DESKTOP_FORMATS,
        default="auto",
        help="Live desktop container format (auto prefers gzip SquashFS /live/desktop.sqfs when mksquashfs is available, else /live/desktop.ext2)",
    )
    parser.add_argument(
        "--iso-flavor",
        choices=ISO_FLAVORS,
        default="standard",
        help="Fedora-style ISO boot menu flavor (standard, all-in-one, workstation-gnome, kde-plasma, server-cli)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to write JSON build metadata manifest",
    )
    args = parser.parse_args()

    dist_dir = args.dist if args.dist is not None else (REPO_ROOT / "target/userspace-dist")
    info = build_live_iso(
        esp_dir=args.esp,
        out_iso=args.output,
        dist_dir=dist_dir,
        boot_script=args.boot_script,
        timeout_secs=args.timeout,
        extra_cmdline=args.extra_cmdline,
        volume_id=args.volume_id,
        extra_iso_dir=args.extra_iso_dir,
        payload_dir=args.payload_dir,
        live_desktop_rootfs=args.live_desktop_rootfs,
        live_desktop_format=args.live_desktop_format,
        iso_flavor=args.iso_flavor,
        reuse_prebuilt_dist=args.dist is not None,
        version=args.version,
    )
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(
        f"[nilix-iso] built {info['iso']} v{info['version']} "
        f"({info['iso_bytes'] / (1024 * 1024):.1f} MiB, "
        f"initramfs={info['initramfs_bytes'] / (1024 * 1024):.2f} MiB / "
        f"{info['initramfs_entries']} entries, sha256={str(info['sha256'])[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
