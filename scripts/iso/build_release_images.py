#!/usr/bin/env python3
"""Build all deterministic Nilix OS x86_64 UEFI release distribution artifacts.

Produces a complete, byte-for-byte reproducible release set under `--out-dir`:
  1. `nilix-<ver>-x86_64.iso`           — UEFI Live & Installer ISO (El Torito CD-ROM + ISO9660/Rock Ridge/Joliet)
  2. `nilix-<ver>-x86_64-live.img.xz`   — Bootable Raw GPT USB / Disk Live Image (`dd` to USB or bare metal)
  3. `nilix-<ver>-x86_64.qcow2`         — Pre-installed Persistent UEFI Disk (GPT + FAT32 ESP + Ext3 JBD2, QEMU/KVM)
  4. `nilix-<ver>-x86_64.vmdk`          — Pre-installed Persistent UEFI Disk (`monolithicSparse` VMDK, VMware/VirtualBox)
  5. `nilix-<ver>-x86_64.vhd`           — Pre-installed Persistent UEFI Disk (dynamic VPC/VHD, tested with QEMU/KVM VirtIO)
  6. `nilix-<ver>-x86_64-esp.tar.gz`    — Standalone UEFI ESP / Virtual-FAT Boot Bundle (extract to FAT32 ESP or QEMU `fat:ro:`)
  7. `nilix-<ver>-x86_64-rootfs.tar.gz` — Standalone FHS Hybrid-Musl Rootfs Tarball (Container / OCI / Chroot)
  8. `SHA256SUMS.txt`                   — Sorted SHA-256 checksums for all artifacts
  9. `RELEASE_MANIFEST.json`            — Structured release manifest (version, commit, artifacts, layout)

All timestamps, UUIDs, partition layouts, FAT32/Ext3 metadata (including inode
ownership and ctime/crtime across e2fsprogs 1.47.0+), VMDK CID, VHD footer
metadata, gzip headers, and xz streams are deterministic under
`SOURCE_DATE_EPOCH`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import uuid
import zlib

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import build_live_iso  # noqa: E402

SECTOR_SIZE = 512
GPT_ALIGN_SECTORS = 2048  # 1 MiB alignment
GPT_ENTRY_COUNT = 128
GPT_ENTRY_SIZE = 128
GPT_ARRAY_SECTORS = (GPT_ENTRY_COUNT * GPT_ENTRY_SIZE) // SECTOR_SIZE  # 32

GPT_TYPE_ESP = uuid.UUID("C12A7328-F81F-11D2-BA4B-00A0C93EC93B")
GPT_TYPE_LINUX_FS = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4")

# Pre-installed persistent disk geometry (P1 rolling kernel architecture):
#   256 MiB FAT32 ESP (default retention: 5 generations) + 256 MiB Ext3 JBD2 rootfs.
#   Legacy 48 MiB ESP layout remains supported via automatic capacity degradation (keep=2).
#   FAT32 requires >= 65,525 data clusters (36 MiB minimum at 512-byte sectors).
MIN_ESP_MB = 36
LEGACY_ESP_MB = 48
INSTALLED_ESP_MB = 256
INSTALLED_ROOT_MB = 256
DEFAULT_KERNEL_CHANNEL = "rolling"
DEFAULT_USERSPACE_CHANNEL = "verified"
DEV_PUBKEY_PATH = REPO_ROOT / "distro/keys/dev.pub"


def keep_generations_for_esp_mb(esp_mb: int) -> int:
    """Match nilixctl's ESP capacity retention policy."""
    if esp_mb >= 256:
        return 5
    if esp_mb >= 128:
        return 3
    return 2

# VHD epoch is 2000-01-01 00:00:00 UTC.
VHD_EPOCH_UNIX = 946684800


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deterministic_uuid(name: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_DNS, name)


def build_protective_mbr(total_sectors: int) -> bytes:
    mbr = bytearray(SECTOR_SIZE)
    size_lba = min(max(total_sectors - 1, 1), 0xFFFFFFFF)
    # Partition entry 0 at offset 446: protective GPT partition (type 0xEE)
    entry = struct.pack(
        "<BBBBBBBBII",
        0x00,        # boot indicator
        0x00, 0x02, 0x00,  # start CHS (0, 0, 2)
        0xEE,        # partition type: GPT protective
        0xFF, 0xFF, 0xFF,  # end CHS
        1,           # start LBA
        size_lba,    # sector count
    )
    mbr[446 : 446 + 16] = entry
    mbr[510] = 0x55
    mbr[511] = 0xAA
    return bytes(mbr)


def encode_gpt_entry(
    type_guid: uuid.UUID,
    part_guid: uuid.UUID,
    first_lba: int,
    last_lba: int,
    name: str,
) -> bytes:
    name_utf16 = name.encode("utf-16le")[:72].ljust(72, b"\x00")
    return struct.pack(
        "<16s16sQQQ72s",
        type_guid.bytes_le,
        part_guid.bytes_le,
        first_lba,
        last_lba,
        0,
        name_utf16,
    )


def build_gpt_header(
    my_lba: int,
    backup_lba: int,
    first_usable_lba: int,
    last_usable_lba: int,
    disk_guid: uuid.UUID,
    entries_lba: int,
    entries_crc32: int,
) -> bytes:
    header_wo_crc = struct.pack(
        "<8sIIIIQQQQ16sQIII",
        b"EFI PART",
        0x00010000,
        92,
        0,
        0,
        my_lba,
        backup_lba,
        first_usable_lba,
        last_usable_lba,
        disk_guid.bytes_le,
        entries_lba,
        GPT_ENTRY_COUNT,
        GPT_ENTRY_SIZE,
        entries_crc32,
    )
    hdr_crc = zlib.crc32(header_wo_crc) & 0xFFFFFFFF
    header = header_wo_crc[:16] + struct.pack("<I", hdr_crc) + header_wo_crc[20:]
    return header.ljust(SECTOR_SIZE, b"\x00")


def assemble_gpt_disk(
    out_img: Path,
    disk_guid: uuid.UUID,
    partitions: list[tuple[uuid.UUID, uuid.UUID, str, Path]],
) -> dict[str, object]:
    """Assemble a raw GPT disk image from one or more aligned partition images."""
    cur_lba = GPT_ALIGN_SECTORS
    layout: list[tuple[uuid.UUID, uuid.UUID, str, int, int, Path]] = []
    for type_guid, part_guid, name, part_img in partitions:
        size = part_img.stat().st_size
        if size == 0 or size % SECTOR_SIZE != 0:
            raise ValueError(f"partition image {part_img} size {size} is not sector-aligned")
        sectors = size // SECTOR_SIZE
        first_lba = cur_lba
        last_lba = first_lba + sectors - 1
        layout.append((type_guid, part_guid, name, first_lba, last_lba, part_img))
        cur_lba = last_lba + 1
        # Keep subsequent partitions 1 MiB aligned as well.
        rem = cur_lba % GPT_ALIGN_SECTORS
        if rem:
            cur_lba += GPT_ALIGN_SECTORS - rem

    # Reserve trailing space for backup entry array (32 sectors) + backup header (1 sector),
    # rounded up to a 1 MiB boundary for clean cloud/hypervisor geometry.
    min_total = cur_lba + GPT_ARRAY_SECTORS + 1
    rem = min_total % GPT_ALIGN_SECTORS
    total_sectors = min_total + (GPT_ALIGN_SECTORS - rem if rem else 0)
    first_usable_lba = 2 + GPT_ARRAY_SECTORS  # 34
    last_usable_lba = total_sectors - GPT_ARRAY_SECTORS - 2

    entries_buf = bytearray(GPT_ENTRY_COUNT * GPT_ENTRY_SIZE)
    for idx, (type_guid, part_guid, name, first_lba, last_lba, _img) in enumerate(layout):
        raw_entry = encode_gpt_entry(type_guid, part_guid, first_lba, last_lba, name)
        entries_buf[idx * GPT_ENTRY_SIZE : (idx + 1) * GPT_ENTRY_SIZE] = raw_entry
    entries_bytes = bytes(entries_buf)
    entries_crc = zlib.crc32(entries_bytes) & 0xFFFFFFFF

    primary_hdr = build_gpt_header(
        my_lba=1,
        backup_lba=total_sectors - 1,
        first_usable_lba=first_usable_lba,
        last_usable_lba=last_usable_lba,
        disk_guid=disk_guid,
        entries_lba=2,
        entries_crc32=entries_crc,
    )
    backup_entries_lba = total_sectors - 1 - GPT_ARRAY_SECTORS
    backup_hdr = build_gpt_header(
        my_lba=total_sectors - 1,
        backup_lba=1,
        first_usable_lba=first_usable_lba,
        last_usable_lba=last_usable_lba,
        disk_guid=disk_guid,
        entries_lba=backup_entries_lba,
        entries_crc32=entries_crc,
    )

    out_img.parent.mkdir(parents=True, exist_ok=True)
    with out_img.open("wb") as dst:
        dst.truncate(total_sectors * SECTOR_SIZE)
        dst.seek(0)
        dst.write(build_protective_mbr(total_sectors))
        dst.write(primary_hdr)
        dst.write(entries_bytes)

        for _tg, _pg, _name, first_lba, _last_lba, part_img in layout:
            dst.seek(first_lba * SECTOR_SIZE)
            with part_img.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)

        dst.seek(backup_entries_lba * SECTOR_SIZE)
        dst.write(entries_bytes)
        dst.seek((total_sectors - 1) * SECTOR_SIZE)
        dst.write(backup_hdr)

    return {
        "total_sectors": total_sectors,
        "total_bytes": total_sectors * SECTOR_SIZE,
        "disk_guid": str(disk_guid),
        "partitions": [
            {
                "name": name,
                "partuuid": str(part_guid),
                "first_lba": first_lba,
                "last_lba": last_lba,
            }
            for _tg, part_guid, name, first_lba, last_lba, _img in layout
        ],
    }


def build_installed_esp_image(
    esp_img: Path,
    efi_bin: Path,
    kernel_elf: Path,
    nilix_cfg: Path,
    size_mb: int,
    build_epoch: int,
) -> None:
    """Create a deterministic FAT32 ESP image for a pre-installed UEFI disk."""
    if size_mb < MIN_ESP_MB:
        raise ValueError(f"ESP size must be >= {MIN_ESP_MB} MiB for compliant FAT32, got {size_mb}")
    mformat = shutil.which("mformat")
    mmd = shutil.which("mmd")
    mcopy = shutil.which("mcopy")
    if not (mformat and mmd and mcopy):
        raise RuntimeError("mtools (mformat, mmd, mcopy) not found in PATH")

    size_bytes = size_mb * 1024 * 1024
    with esp_img.open("wb") as f:
        f.truncate(size_bytes)

    env = {
        **os.environ,
        "MTOOLS_SKIP_CHECK": "1",
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": str(build_epoch),
    }
    subprocess.run(
        [mformat, "-i", str(esp_img), "-F", "-v", "NILIX_ESP", "-N", "4E494C58", "::"],
        check=True,
        env=env,
    )
    for d in (
        "::/EFI",
        "::/EFI/BOOT",
        "::/loader",
        "::/nilix",
        "::/nilix/gen",
        "::/nilix/gen/g0001",
        "::/nilix/fallback",
    ):
        subprocess.run([mmd, "-i", str(esp_img), d], check=True, env=env)
    for src, dst in (
        (efi_bin, "::/EFI/BOOT/BOOTX64.EFI"),
        (nilix_cfg, "::/loader/nilix.cfg"),
        (nilix_cfg, "::/loader/nilix.cfg.bak"),
        (kernel_elf, "::/nilix/gen/g0001/kernel.elf"),
        (kernel_elf, "::/nilix/fallback/kernel.elf"),
        (kernel_elf, "::/kernel.elf"),
    ):
        os.utime(src, (build_epoch, build_epoch))
        subprocess.run([mcopy, "-m", "-i", str(esp_img), str(src), dst], check=True, env=env)
    build_live_iso._normalize_fat32_dir_timestamps(esp_img, build_epoch)
    os.utime(esp_img, (build_epoch, build_epoch))


def _validate_ed25519_pubkey_file(pubkey_path: Path) -> None:
    if not pubkey_path.is_file():
        raise FileNotFoundError(f"missing Ed25519 public key: {pubkey_path}")
    for raw_line in pubkey_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if re.fullmatch(r"nilix-ed25519-pub-v1:[0-9a-fA-F]{64}", line):
            return
    raise ValueError(f"invalid Ed25519 public key format in {pubkey_path}")


def seed_rolling_kernel_policy(
    installed_rootfs: Path,
    *,
    esp_mb: int | None = None,
    channel: str = DEFAULT_KERNEL_CHANNEL,
    userspace_channel: str = DEFAULT_USERSPACE_CHANNEL,
    auto_rollback: bool = True,
    boot_tries: int = 3,
    confirm_mode: str = "auto",
    gui_confirm_grace_secs: int | None = None,
    release_pubkey: Path | None = None,
) -> None:
    """Seed `/etc/nilix/kernel.toml`, `dev.pub`, and optional `release.pub`.

    When `esp_mb` is `None` (portable installer rootfs tarballs), `keep_generations`
    is intentionally omitted so `nilixctl` derives retention dynamically from the
    installed ESP partition capacity (48 MiB -> 2, 128 MiB -> 3, 256 MiB -> 5).
    """
    if isinstance(boot_tries, bool) or not isinstance(boot_tries, int) or not (1 <= boot_tries <= 9):
        raise ValueError(f"boot_tries must be integer 1..=9, got {boot_tries!r}")
    if confirm_mode not in ("auto", "manual"):
        raise ValueError(f"confirm_mode must be 'auto' or 'manual', got {confirm_mode!r}")
    if not isinstance(auto_rollback, bool):
        raise ValueError(f"auto_rollback must be bool, got {auto_rollback!r}")
    if gui_confirm_grace_secs is not None and (
        isinstance(gui_confirm_grace_secs, bool)
        or not isinstance(gui_confirm_grace_secs, int)
        or not (0 <= gui_confirm_grace_secs <= 60)
    ):
        raise ValueError(
            f"gui_confirm_grace_secs must be integer 0..=60, got {gui_confirm_grace_secs!r}"
        )

    _validate_ed25519_pubkey_file(DEV_PUBKEY_PATH)
    if release_pubkey is not None:
        _validate_ed25519_pubkey_file(release_pubkey)

    keys_dir = installed_rootfs / "etc/nilix/keys"
    for d in (installed_rootfs / "etc/nilix", keys_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o755)

    dev_pub_dst = keys_dir / "dev.pub"
    shutil.copyfile(DEV_PUBKEY_PATH, dev_pub_dst)
    os.chmod(dev_pub_dst, 0o644)

    if release_pubkey is not None:
        rel_pub_dst = keys_dir / "release.pub"
        shutil.copyfile(release_pubkey, rel_pub_dst)
        os.chmod(rel_pub_dst, 0o644)

    keep_line = (
        f"keep_generations = {keep_generations_for_esp_mb(esp_mb)}\n"
        if esp_mb is not None
        else "# keep_generations is derived dynamically from the installed ESP capacity\n"
    )
    grace_line = (
        f"gui_confirm_grace_secs = {gui_confirm_grace_secs}\n"
        if gui_confirm_grace_secs is not None
        else ""
    )
    kernel_toml = (
        "# Nilix OS Rolling Kernel Policy (P1)\n"
        f'channel = "{channel}"\n'
        f'userspace_channel = "{userspace_channel}"\n'
        f"{keep_line}"
        f"auto_rollback = {'true' if auto_rollback else 'false'}\n"
        f"boot_tries = {boot_tries}\n"
        f'confirm_mode = "{confirm_mode}"\n'
        f"{grace_line}"
    )
    toml_dst = installed_rootfs / "etc/nilix/kernel.toml"
    toml_dst.write_text(kernel_toml, encoding="utf-8")
    os.chmod(toml_dst, 0o644)


def seed_rolling_kernel_generation_index(
    installed_rootfs: Path,
    version: str,
    root_uuid: uuid.UUID,
    kernel_sha256: str,
    base_cmdline: str,
    build_epoch: int,
    *,
    timeout_secs: int = 3,
    channel: str = DEFAULT_KERNEL_CHANNEL,
    userspace_channel: str = DEFAULT_USERSPACE_CHANNEL,
) -> None:
    """Seed disk-specific `/var/lib/nilix/generations/index.json` for a matched GPT disk."""
    state_dir = installed_rootfs / "var/lib/nilix/generations"
    for d in (installed_rootfs / "var/lib/nilix", state_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o755)

    published_at = datetime.fromtimestamp(build_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_obj = {
        "schema_version": 1,
        "channel": channel,
        "userspace_channel": userspace_channel,
        "last_sequence": 0,
        "next_gen_seq": 2,
        "root_partuuid": str(root_uuid),
        "base_cmdline": base_cmdline,
        "timeout_secs": timeout_secs,
        "generations": [
            {
                "id": "g0001",
                "seq": 1,
                "version": version,
                "channel": channel,
                "role": "known-good",
                "kernel_sha256": kernel_sha256.lower(),
                "initramfs_sha256": None,
                "bootinfo_version": 4,
                "kernel_abi_level": 14,
                "tries": 0,
                "pinned": False,
                "published_at": published_at,
            }
        ],
    }
    index_dst = state_dir / "index.json"
    index_dst.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    os.chmod(index_dst, 0o644)


def seed_rolling_kernel_rootfs(
    installed_rootfs: Path,
    version: str,
    root_uuid: uuid.UUID,
    kernel_sha256: str,
    base_cmdline: str,
    build_epoch: int,
    *,
    timeout_secs: int = 3,
    esp_mb: int = INSTALLED_ESP_MB,
    channel: str = DEFAULT_KERNEL_CHANNEL,
    userspace_channel: str = DEFAULT_USERSPACE_CHANNEL,
    auto_rollback: bool = True,
    boot_tries: int = 3,
    confirm_mode: str = "auto",
    gui_confirm_grace_secs: int | None = None,
) -> None:
    """Seed `/etc/nilix/kernel.toml`, `dev.pub`, and `g0001` generation state for a matched disk."""
    seed_rolling_kernel_policy(
        installed_rootfs,
        esp_mb=esp_mb,
        channel=channel,
        userspace_channel=userspace_channel,
        auto_rollback=auto_rollback,
        boot_tries=boot_tries,
        confirm_mode=confirm_mode,
        gui_confirm_grace_secs=gui_confirm_grace_secs,
    )
    seed_rolling_kernel_generation_index(
        installed_rootfs,
        version=version,
        root_uuid=root_uuid,
        kernel_sha256=kernel_sha256,
        base_cmdline=base_cmdline,
        build_epoch=build_epoch,
        timeout_secs=timeout_secs,
        channel=channel,
        userspace_channel=userspace_channel,
    )


def stage_installed_rootfs(
    live_rootfs: Path,
    installed_rootfs: Path,
    ver: str,
    esp_uuid: uuid.UUID,
    root_uuid: uuid.UUID,
    build_epoch: int,
    hostname: str = "nilix",
    kernel_sha256: str | None = None,
    esp_mb: int = INSTALLED_ESP_MB,
    timeout_secs: int = 3,
) -> None:
    """Create the pre-installed rootfs tree matching `nilix-install`."""
    shutil.copytree(live_rootfs, installed_rootfs, symlinks=True)

    # Remove live-only boot script if any and ensure installed runtime dirs exist.
    boot_script = installed_rootfs / "etc/nilix/boot-script.sh"
    if boot_script.exists() or boot_script.is_symlink():
        boot_script.unlink()
    for rel in ("boot/efi", "var/log/nilix", "var/tmp", "tmp", "mnt", "proc", "sys", "dev", "run"):
        d = installed_rootfs / rel
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o1777 if rel == "tmp" else 0o755)
    os.chmod(installed_rootfs / "boot", 0o755)
    os.chmod(installed_rootfs / "var/log", 0o755)

    for rel_path, content in (
        ("etc/hostname", f"{hostname}\n"),
        (
            "etc/nilix/network.conf",
            "# Nilix OS Installed Network Configuration\n"
            "interface = eth0\n"
            "address = 10.0.2.15/24\n"
            "gateway = 10.0.2.2\n"
            "dns = 10.0.2.3\n"
            f"hostname = {hostname}\n",
        ),
        (
            "etc/os-release",
            'NAME="Nilix OS"\n'
            "ID=nilix\n"
            f'VERSION="{ver} (Installed)"\n'
            f'VERSION_ID="{ver}"\n'
            f'PRETTY_NAME="Nilix OS {ver} Installed x86_64"\n',
        ),
        (
            "etc/fstab",
            "# /etc/fstab — generated by Nilix OS image builder\n"
            f"PARTUUID={root_uuid}  /          ext3  rw,relatime  0 1\n"
            f"PARTUUID={esp_uuid}  /boot/efi  vfat  rw,umask=0077  0 2\n",
        ),
        (
            "etc/nilix-installed",
            "disk=preinstalled\n"
            f"esp_partuuid={esp_uuid}\n"
            f"root_partuuid={root_uuid}\n"
            f"hostname={hostname}\n",
        ),
    ):
        dst = installed_rootfs / rel_path
        dst.write_text(content, encoding="utf-8")
        os.chmod(dst, 0o644)

    eff_kernel_sha256 = kernel_sha256
    if eff_kernel_sha256 is None:
        staged_boot_kernel = installed_rootfs / "boot/kernel.elf"
        if staged_boot_kernel.is_file():
            eff_kernel_sha256 = sha256_file(staged_boot_kernel)
    if eff_kernel_sha256 is not None:
        seed_rolling_kernel_rootfs(
            installed_rootfs,
            version=ver,
            root_uuid=root_uuid,
            kernel_sha256=eff_kernel_sha256,
            base_cmdline="console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init",
            build_epoch=build_epoch,
            timeout_secs=timeout_secs,
            esp_mb=esp_mb,
        )
    build_live_iso._set_tree_mtime(installed_rootfs, build_epoch)


def normalize_ext3_inodes(root_img: Path, build_epoch: int) -> None:
    """Normalize all allocated Ext3 inodes to uid=0, gid=0, and deterministic timestamps.

    e2fsprogs 1.47.0 (Ubuntu 24.04) copies host `st_ctime`, `st_uid`, and `st_gid`
    when populating an image via `mke2fs -d`, ignoring `E2FSPROGS_FAKE_TIME` for
    ctime and applying `root_owner=0:0` only to inode 2. Normalizing the Ext3
    inode tables directly guarantees root ownership and byte-for-byte
    reproducibility across builder accounts and e2fsprogs versions.
    """
    EXT4_FEATURE_RO_COMPAT_METADATA_CSUM = 0x0400
    with root_img.open("r+b") as f:
        f.seek(1024)
        sb = bytearray(f.read(1024))
        magic = struct.unpack_from("<H", sb, 56)[0]
        if magic != 0xEF53:
            raise RuntimeError(f"invalid ext3 superblock magic {magic:#x} in {root_img}")
        ro_compat = struct.unpack_from("<I", sb, 100)[0]
        if ro_compat & EXT4_FEATURE_RO_COMPAT_METADATA_CSUM:
            raise RuntimeError("normalize_ext3_inodes does not support metadata_csum images")

        inodes_count = struct.unpack_from("<I", sb, 0)[0]
        blocks_count = struct.unpack_from("<I", sb, 4)[0]
        first_data_block = struct.unpack_from("<I", sb, 20)[0]
        log_block_size = struct.unpack_from("<I", sb, 24)[0]
        blocks_per_group = struct.unpack_from("<I", sb, 32)[0]
        inodes_per_group = struct.unpack_from("<I", sb, 40)[0]
        inode_size = struct.unpack_from("<H", sb, 88)[0]
        block_size = 1024 << log_block_size
        if inode_size < 128 or blocks_per_group == 0 or inodes_per_group == 0:
            raise RuntimeError("invalid ext3 geometry in superblock")

        # Clamp superblock timestamps deterministically as well.
        epoch_u32 = build_epoch & 0xFFFFFFFF
        for off in (44, 48, 64, 264):
            if struct.unpack_from("<I", sb, off)[0] != 0:
                struct.pack_into("<I", sb, off, epoch_u32)
        f.seek(1024)
        f.write(sb)

        num_groups = (blocks_count - first_data_block + blocks_per_group - 1) // blocks_per_group
        gdt_offset = (first_data_block + 1) * block_size
        f.seek(gdt_offset)
        gdt = f.read(num_groups * 32)

        for g in range(num_groups):
            gd_off = g * 32
            inode_bitmap_blk = struct.unpack_from("<I", gdt, gd_off + 4)[0]
            inode_table_blk = struct.unpack_from("<I", gdt, gd_off + 8)[0]

            f.seek(inode_bitmap_blk * block_size)
            bitmap = f.read((inodes_per_group + 7) // 8)

            group_inodes = min(inodes_per_group, inodes_count - g * inodes_per_group)
            table_bytes = group_inodes * inode_size
            table_offset = inode_table_blk * block_size
            f.seek(table_offset)
            itable = bytearray(f.read(table_bytes))

            for idx in range(group_inodes):
                if (bitmap[idx >> 3] & (1 << (idx & 7))) == 0:
                    continue
                off = idx * inode_size
                # uid=0, gid=0 (low + high 16-bit halves)
                struct.pack_into("<H", itable, off + 2, 0)
                struct.pack_into("<H", itable, off + 24, 0)
                struct.pack_into("<H", itable, off + 120, 0)
                struct.pack_into("<H", itable, off + 122, 0)
                # atime, ctime, mtime = build_epoch; dtime = 0
                struct.pack_into("<IIII", itable, off + 8, epoch_u32, epoch_u32, epoch_u32, 0)
                if inode_size >= 160:
                    # Clear sub-second / high-bit extras and clamp crtime
                    struct.pack_into("<IIIII", itable, off + 132, 0, 0, 0, epoch_u32, 0)

            f.seek(table_offset)
            f.write(itable)


def build_installed_ext3_image(
    root_img: Path,
    installed_rootfs: Path,
    size_mb: int,
    fs_uuid: uuid.UUID,
    hash_seed: uuid.UUID,
    build_epoch: int,
) -> None:
    """Create a deterministic Ext3 (4 KiB blocks, 4 MiB JBD2 journal) rootfs image."""
    mke2fs = shutil.which("mke2fs")
    e2fsck = shutil.which("e2fsck")
    if not mke2fs:
        raise RuntimeError("mke2fs not found in PATH")

    size_bytes = size_mb * 1024 * 1024
    with root_img.open("wb") as f:
        f.truncate(size_bytes)

    # e2fsprogs 1.47.0 treats E2FSPROGS_FAKE_TIME=0 as unset and falls back to
    # wall clock for backup superblocks; use 1 internally when epoch == 0.
    e2fs_fake_time = build_epoch if build_epoch > 0 else 1
    env = {
        **os.environ,
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": str(build_epoch),
        "E2FSPROGS_FAKE_TIME": str(e2fs_fake_time),
    }
    subprocess.run(
        [
            mke2fs,
            "-q",
            "-t",
            "ext3",
            "-F",
            "-b",
            "4096",
            "-I",
            "256",
            "-J",
            "size=4",
            "-U",
            str(fs_uuid),
            "-E",
            f"hash_seed={hash_seed},root_owner=0:0",
            "-L",
            "NILIX_ROOT",
            "-d",
            str(installed_rootfs),
            str(root_img),
        ],
        check=True,
        env=env,
    )
    normalize_ext3_inodes(root_img, build_epoch)
    if e2fsck:
        subprocess.run([e2fsck, "-fn", str(root_img)], check=True)


def build_installed_nilix_cfg(
    root_uuid: uuid.UUID,
    timeout_secs: int = 3,
    *,
    kernel_sha256: str | None = None,
    version: str = build_live_iso.DEFAULT_VERSION,
) -> str:
    sha_line = f"    kernel_sha256 {kernel_sha256.lower()}\n" if kernel_sha256 else ""
    return (
        "# Nilix OS Installed System Boot Configuration (Schema v2)\n"
        "schema 2\n"
        f"timeout {timeout_secs}\n"
        "default g0001\n"
        "known_good g0001\n"
        "\n"
        f"entry Nilix OS {version} (g0001, known-good)\n"
        "    id g0001\n"
        "    role known-good\n"
        "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.gen=g0001\n"
        "\n"
        "entry Nilix OS (Recovery Shell)\n"
        "    id recovery\n"
        "    role recovery\n"
        "    kernel \\nilix\\fallback\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
    )


def normalize_vmdk_deterministic(vmdk_path: Path, ver: str) -> None:
    """Normalize the random CID in a streamOptimized VMDK embedded descriptor."""
    cid_hex = hashlib.sha256(f"nilix-vmdk-cid-{ver}".encode("utf-8")).hexdigest()[:8]
    with vmdk_path.open("r+b") as f:
        hdr = f.read(512)
        if len(hdr) != 512 or hdr[0:4] != b"KDMV":
            raise RuntimeError(f"invalid VMDK sparse header in {vmdk_path}")
        desc_offset_sectors, desc_size_sectors = struct.unpack_from("<QQ", hdr, 28)
        desc_offset = desc_offset_sectors * SECTOR_SIZE
        desc_len = desc_size_sectors * SECTOR_SIZE
        f.seek(desc_offset)
        raw_desc = f.read(desc_len)
        # Truncate at the first NUL so any leftover trailing bytes from an
        # in-place shorter-CID rewrite by qemu-img are discarded cleanly.
        text = raw_desc.partition(b"\x00")[0]
        new_text, count = re.subn(
            rb"(?m)^CID=[0-9a-fA-F]{1,8}$",
            f"CID={cid_hex}".encode("ascii"),
            text,
            count=1,
        )
        if count != 1 or len(new_text) > desc_len:
            raise RuntimeError(f"failed to normalize VMDK CID in {vmdk_path}")
        f.seek(desc_offset)
        f.write(new_text.ljust(desc_len, b"\x00"))


def _patch_vhd_footer(buf: bytearray, build_epoch: int, unique_id: uuid.UUID) -> None:
    if len(buf) != 512 or buf[0:8] != b"conectix":
        raise RuntimeError("invalid VHD conectix header/footer")
    vhd_ts = max(0, build_epoch - VHD_EPOCH_UNIX)
    struct.pack_into(">I", buf, 24, vhd_ts)
    buf[68:84] = unique_id.bytes
    buf[64:68] = b"\x00\x00\x00\x00"
    checksum = (~sum(buf)) & 0xFFFFFFFF
    struct.pack_into(">I", buf, 64, checksum)


def normalize_vhd_deterministic(vhd_path: Path, ver: str, build_epoch: int) -> None:
    """Normalize dynamic VHD (vpc) header/footer timestamps and UUIDs with valid checksums."""
    unique_id = deterministic_uuid(f"nilix.os/vhd/{ver}")
    size = vhd_path.stat().st_size
    if size < 1024:
        raise RuntimeError(f"unexpected small VHD image {vhd_path} ({size} bytes)")
    with vhd_path.open("r+b") as f:
        f.seek(0)
        hdr = bytearray(f.read(512))
        _patch_vhd_footer(hdr, build_epoch, unique_id)
        f.seek(0)
        f.write(hdr)

        f.seek(size - 512)
        ftr = bytearray(f.read(512))
        _patch_vhd_footer(ftr, build_epoch, unique_id)
        f.seek(size - 512)
        f.write(ftr)


def write_deterministic_tar_gz(src_dir: Path, out_tgz: Path, build_epoch: int) -> None:
    """Create a bit-for-bit reproducible .tar.gz from `src_dir`."""
    out_tgz.parent.mkdir(parents=True, exist_ok=True)
    with out_tgz.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
                entries: list[Path] = []
                for root, dirs, files in os.walk(src_dir, followlinks=False):
                    dirs.sort()
                    files.sort()
                    root_p = Path(root)
                    if root_p != src_dir:
                        entries.append(root_p)
                    for name in dirs:
                        dp = root_p / name
                        if dp.is_symlink():
                            entries.append(dp)
                    for name in files:
                        entries.append(root_p / name)
                entries.sort(key=lambda p: p.relative_to(src_dir).as_posix())
                for path in entries:
                    arcname = path.relative_to(src_dir).as_posix()
                    ti = tf.gettarinfo(str(path), arcname=arcname)
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    ti.mtime = build_epoch
                    if ti.isfile():
                        with path.open("rb") as f:
                            tf.addfile(ti, f)
                    else:
                        tf.addfile(ti)


def compress_xz_deterministic(
    src_file: Path,
    out_xz: Path,
    *,
    level: int = 6,
    block_size: str | None = None,
    threads: int = 1,
) -> None:
    xz = shutil.which("xz")
    if not xz:
        raise RuntimeError("xz not found in PATH")
    out_xz.parent.mkdir(parents=True, exist_ok=True)
    cmd = [xz, f"-T{threads}"]
    if block_size is not None:
        cmd.append(f"--block-size={block_size}")
    cmd.extend([f"-{level}", "-c", str(src_file)])
    with out_xz.open("wb") as dst:
        subprocess.run(cmd, stdout=dst, check=True)


def build_all_release_images(
    esp_dir: Path,
    dist_dir: Path,
    out_dir: Path,
    version: str,
    volume_id: str,
    timeout_secs: int = 3,
    extra_cmdline: str = "",
    commit: str | None = None,
    reuse_prebuilt_dist: bool = False,
    esp_mb: int = INSTALLED_ESP_MB,
) -> dict[str, object]:
    if esp_mb < MIN_ESP_MB:
        raise ValueError(f"--esp-mb must be >= {MIN_ESP_MB} for compliant FAT32, got {esp_mb}")
    ver = build_live_iso.validate_release_version(version)
    efi_bin = esp_dir / "EFI/BOOT/BOOTX64.EFI"
    kernel_elf = esp_dir / "kernel.elf"
    for req in (efi_bin, kernel_elf):
        if not req.is_file():
            raise FileNotFoundError(
                f"missing required build artifact {req} (run `make build` first)"
            )

    qemu_img = shutil.which("qemu-img")
    if not qemu_img:
        raise RuntimeError("qemu-img not found in PATH (install qemu-utils)")

    build_epoch = int(
        os.environ.get("SOURCE_DATE_EPOCH", str(build_live_iso.DEFAULT_BUILD_EPOCH))
    )
    build_live_iso.ensure_system_dist(dist_dir, reuse_prebuilt=reuse_prebuilt_dist)
    out_dir.mkdir(parents=True, exist_ok=True)

    iso_name = f"nilix-{ver}-x86_64.iso"
    live_img_xz_name = f"nilix-{ver}-x86_64-live.img.xz"
    qcow2_name = f"nilix-{ver}-x86_64.qcow2"
    vmdk_name = f"nilix-{ver}-x86_64.vmdk"
    vhd_name = f"nilix-{ver}-x86_64.vhd"
    esp_bundle_name = f"nilix-{ver}-x86_64-esp.tar.gz"
    rootfs_name = f"nilix-{ver}-x86_64-rootfs.tar.gz"

    with tempfile.TemporaryDirectory(prefix="nilix-release-images-") as td:
        td_path = Path(td)
        staged_efi = td_path / "BOOTX64.EFI"
        shutil.copyfile(efi_bin, staged_efi)
        staged_kernel = td_path / "kernel.elf"
        shutil.copyfile(kernel_elf, staged_kernel)
        strip_bin = shutil.which("strip")
        if strip_bin:
            subprocess.run([strip_bin, "--strip-unneeded", str(staged_kernel)], check=True)

        # ---- Shared Live Rootfs & Initramfs ----
        live_rootfs = td_path / "live-rootfs"
        live_rootfs.mkdir()
        build_live_iso.stage_live_rootfs(
            live_rootfs,
            dist_dir,
            staged_efi,
            staged_kernel,
            boot_script=None,
            extra_rootfs_files=None,
            version=ver,
        )
        build_live_iso._set_tree_mtime(live_rootfs, build_epoch)

        initramfs_cpio = td_path / "initramfs.cpio"
        initramfs_entries = build_live_iso.write_cpio_newc(
            live_rootfs, initramfs_cpio, mtime=build_epoch
        )
        live_cfg = td_path / "live-nilix.cfg"
        live_cfg.write_text(
            build_live_iso.build_nilix_cfg(timeout_secs, extra_cmdline), encoding="utf-8"
        )

        # ---- 1. UEFI Live & Installer ISO (.iso) ----
        iso_root = td_path / "iso-root"
        iso_root.mkdir()
        (iso_root / "loader").mkdir()
        shutil.copyfile(live_cfg, iso_root / "loader/nilix.cfg")
        (iso_root / "README.txt").write_text(
            f"Nilix OS {ver} x86_64 UEFI Live & Installer ISO\n"
            "Boot under UEFI firmware (OVMF / physical UEFI x86_64).\n",
            encoding="utf-8",
        )
        efiboot_img = iso_root / "efiboot.img"
        build_live_iso.build_efi_boot_image(
            efiboot_img, staged_efi, staged_kernel, initramfs_cpio, live_cfg, build_epoch
        )
        iso_path = out_dir / iso_name
        build_live_iso.build_iso_image(iso_root, iso_path, volume_id, build_epoch)

        # ---- 2. Raw GPT Bootable USB / Disk Live Image (-live.img.xz) ----
        live_raw = td_path / f"nilix-{ver}-x86_64-live.img"
        live_disk_guid = deterministic_uuid(f"nilix.os/live-usb/{ver}/disk")
        live_esp_guid = deterministic_uuid(f"nilix.os/live-usb/{ver}/esp")
        assemble_gpt_disk(
            live_raw,
            live_disk_guid,
            [(GPT_TYPE_ESP, live_esp_guid, "NILIX_LIVE_ESP", efiboot_img)],
        )
        live_img_xz_path = out_dir / live_img_xz_name
        compress_xz_deterministic(live_raw, live_img_xz_path)

        # ---- 3-5. Pre-installed Persistent UEFI Disk (.qcow2, .vmdk, .vhd) ----
        disk_guid = deterministic_uuid(f"nilix.os/installed-disk/{ver}/disk")
        esp_uuid = deterministic_uuid(f"nilix.os/installed-disk/{ver}/esp")
        root_uuid = deterministic_uuid(f"nilix.os/installed-disk/{ver}/root")
        root_fs_uuid = deterministic_uuid(f"nilix.os/installed-disk/{ver}/ext3-fs")
        root_hash_seed = deterministic_uuid(f"nilix.os/installed-disk/{ver}/ext3-hash")

        staged_kernel_sha256 = sha256_file(staged_kernel)
        installed_rootfs = td_path / "installed-rootfs"
        stage_installed_rootfs(
            live_rootfs,
            installed_rootfs,
            ver=ver,
            esp_uuid=esp_uuid,
            root_uuid=root_uuid,
            build_epoch=build_epoch,
            kernel_sha256=staged_kernel_sha256,
            esp_mb=esp_mb,
            timeout_secs=timeout_secs,
        )
        installed_cfg = td_path / "installed-nilix.cfg"
        installed_cfg.write_text(
            build_installed_nilix_cfg(
                root_uuid,
                timeout_secs=timeout_secs,
                kernel_sha256=staged_kernel_sha256,
                version=ver,
            ),
            encoding="utf-8",
        )
        installed_esp_img = td_path / "installed-esp.img"
        build_installed_esp_image(
            installed_esp_img,
            staged_efi,
            staged_kernel,
            installed_cfg,
            size_mb=esp_mb,
            build_epoch=build_epoch,
        )
        installed_root_img = td_path / "installed-root.img"
        build_installed_ext3_image(
            installed_root_img,
            installed_rootfs,
            size_mb=INSTALLED_ROOT_MB,
            fs_uuid=root_fs_uuid,
            hash_seed=root_hash_seed,
            build_epoch=build_epoch,
        )
        installed_raw = td_path / f"nilix-{ver}-x86_64-disk.img"
        disk_layout = assemble_gpt_disk(
            installed_raw,
            disk_guid,
            [
                (GPT_TYPE_ESP, esp_uuid, "NILIX_ESP", installed_esp_img),
                (GPT_TYPE_LINUX_FS, root_uuid, "NILIX_ROOT", installed_root_img),
            ],
        )

        qcow2_path = out_dir / qcow2_name
        subprocess.run(
            [
                qemu_img,
                "convert",
                "-m",
                "1",
                "-f",
                "raw",
                "-O",
                "qcow2",
                "-c",
                str(installed_raw),
                str(qcow2_path),
            ],
            check=True,
        )
        subprocess.run([qemu_img, "check", "-q", str(qcow2_path)], check=True)

        vmdk_path = out_dir / vmdk_name
        subprocess.run(
            [
                qemu_img,
                "convert",
                "-m",
                "1",
                "-f",
                "raw",
                "-O",
                "vmdk",
                "-o",
                "subformat=monolithicSparse",
                str(installed_raw),
                str(vmdk_path),
            ],
            check=True,
        )
        normalize_vmdk_deterministic(vmdk_path, ver)
        subprocess.run([qemu_img, "check", "-q", str(vmdk_path)], check=True)

        vhd_path = out_dir / vhd_name
        subprocess.run(
            [
                qemu_img,
                "convert",
                "-m",
                "1",
                "-f",
                "raw",
                "-O",
                "vpc",
                "-o",
                "force_size=on",
                str(installed_raw),
                str(vhd_path),
            ],
            check=True,
        )
        normalize_vhd_deterministic(vhd_path, ver, build_epoch)
        vhd_info = json.loads(
            subprocess.check_output(
                [qemu_img, "info", "-f", "vpc", "--output=json", str(vhd_path)],
                text=True,
            )
        )
        if vhd_info.get("virtual-size") != disk_layout["total_bytes"]:
            raise RuntimeError(
                f"VHD virtual-size {vhd_info.get('virtual-size')} != GPT raw disk bytes {disk_layout['total_bytes']}"
            )

        # ---- 6. Standalone UEFI ESP / Virtual-FAT Boot Bundle (-esp.tar.gz) ----
        esp_bundle_dir = td_path / "esp-bundle"
        (esp_bundle_dir / "EFI/BOOT").mkdir(parents=True)
        (esp_bundle_dir / "loader").mkdir(parents=True)
        for d in (esp_bundle_dir / "EFI", esp_bundle_dir / "EFI/BOOT", esp_bundle_dir / "loader"):
            os.chmod(d, 0o755)
        for src, dst in (
            (staged_efi, esp_bundle_dir / "EFI/BOOT/BOOTX64.EFI"),
            (live_cfg, esp_bundle_dir / "loader/nilix.cfg"),
            (staged_kernel, esp_bundle_dir / "kernel.elf"),
            (initramfs_cpio, esp_bundle_dir / "initramfs.cpio"),
        ):
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)
        readme_esp = esp_bundle_dir / "README-ESP.txt"
        readme_esp.write_text(
            f"Nilix OS {ver} x86_64 Standalone UEFI ESP / Virtual-FAT Bundle\n"
            "\n"
            "Contents (extract onto any FAT32 UEFI System Partition or boot via QEMU VVFAT):\n"
            "  EFI/BOOT/BOOTX64.EFI  UEFI x86_64 bootloader\n"
            "  loader/nilix.cfg      Boot menu configuration\n"
            "  kernel.elf            Zero-OS/Nilix x86_64 kernel (PIE)\n"
            "  initramfs.cpio        Live FHS hybrid musl initramfs\n"
            "\n"
            "Quick Boot (QEMU Virtual-FAT ESP):\n"
            "  mkdir -p esp-live && tar -xzf nilix-*-esp.tar.gz -C esp-live\n"
            "  OVMF=$(ls /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/ovmf/OVMF_CODE.fd 2>/dev/null | head -n1)\n"
            "  qemu-system-x86_64 -machine q35 -cpu qemu64,+smep,+smap,+umip,+rdrand,+rdtscp \\\n"
            "    -smp 2 -m 512M -nographic -no-reboot \\\n"
            "    -drive if=pflash,format=raw,readonly=on,file=\"$OVMF\" \\\n"
            "    -drive file=fat:ro:esp-live,format=raw,readonly=on,if=virtio \\\n"
            "    -netdev user,id=net0 -device virtio-net-pci,netdev=net0\n",
            encoding="utf-8",
        )
        os.chmod(readme_esp, 0o644)
        esp_bundle_path = out_dir / esp_bundle_name
        write_deterministic_tar_gz(esp_bundle_dir, esp_bundle_path, build_epoch)

        # ---- 7. Standalone FHS Rootfs Tarball (-rootfs.tar.gz) ----
        rootfs_path = out_dir / rootfs_name
        write_deterministic_tar_gz(live_rootfs, rootfs_path, build_epoch)

        artifact_specs = [
            (iso_path, "iso", "uefi-live-installer", "UEFI Live & Installer ISO (El Torito optical media; use -live.img.xz for USB/disk dd)"),
            (live_img_xz_path, "raw-xz", "uefi-live-usb", "Bootable Raw GPT UEFI USB / Disk Live Image (xz-compressed)"),
            (qcow2_path, "qcow2", "uefi-vm-disk", "Pre-installed Persistent UEFI Disk (GPT + FAT32 ESP + Ext3 JBD2, QEMU/KVM/Proxmox/OpenStack)"),
            (vmdk_path, "vmdk", "uefi-vm-disk", "Pre-installed Persistent UEFI Disk (monolithicSparse VMDK, VMware/VirtualBox/QEMU)"),
            (vhd_path, "vhd", "uefi-vm-disk", "Pre-installed Persistent UEFI Disk (dynamic VPC/VHD with exact GPT size, tested with QEMU/KVM VirtIO)"),
            (esp_bundle_path, "tar.gz", "uefi-esp-bundle", "Standalone UEFI ESP / Virtual-FAT Boot Bundle (extract to FAT32 ESP or boot via QEMU fat:ro:)"),
            (rootfs_path, "tar.gz", "rootfs", "Standalone FHS Hybrid-Musl Rootfs Tarball (Container / OCI / Chroot)"),
        ]

        artifacts_meta: list[dict[str, object]] = []
        checksum_lines: list[str] = []
        for path, fmt, role, desc in sorted(artifact_specs, key=lambda item: item[0].name):
            digest = sha256_file(path)
            size = path.stat().st_size
            artifacts_meta.append(
                {
                    "name": path.name,
                    "format": fmt,
                    "role": role,
                    "description": desc,
                    "bytes": size,
                    "sha256": digest,
                }
            )
            checksum_lines.append(f"{digest}  {path.name}\n")

        (out_dir / "SHA256SUMS.txt").write_text("".join(checksum_lines), encoding="utf-8")

        iso_meta = next(a for a in artifacts_meta if a["name"] == iso_name)
        manifest: dict[str, object] = {
            "version": ver,
            "build_epoch": build_epoch,
            "iso": iso_name,
            "iso_bytes": iso_meta["bytes"],
            "sha256": iso_meta["sha256"],
            "initramfs_bytes": initramfs_cpio.stat().st_size,
            "initramfs_entries": initramfs_entries,
            "efiboot_bytes": efiboot_img.stat().st_size,
            "installed_disk_layout": {
                "disk_guid": disk_layout["disk_guid"],
                "esp_partuuid": str(esp_uuid),
                "root_partuuid": str(root_uuid),
                "esp_mb": esp_mb,
                "root_mb": INSTALLED_ROOT_MB,
                "kernel_channel": DEFAULT_KERNEL_CHANNEL,
                "userspace_channel": DEFAULT_USERSPACE_CHANNEL,
                "total_bytes": disk_layout["total_bytes"],
            },
            "artifacts": artifacts_meta,
        }
        if commit:
            manifest["commit"] = commit

        (out_dir / "RELEASE_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build all deterministic Nilix OS x86_64 UEFI release images"
    )
    parser.add_argument("--esp", type=Path, default=REPO_ROOT / "esp")
    parser.add_argument(
        "--dist",
        type=Path,
        default=None,
        help="Optional prebuilt userspace dist directory (reused if populated)",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument(
        "--version",
        type=str,
        default=os.environ.get("NILIX_VERSION", build_live_iso.DEFAULT_VERSION),
    )
    parser.add_argument("--volume-id", type=str, default=build_live_iso.DEFAULT_VOLUME_ID)
    parser.add_argument("--timeout", type=int, default=3)
    parser.add_argument("--extra-cmdline", type=str, default="")
    parser.add_argument("--commit", type=str, default=None)
    parser.add_argument(
        "--esp-mb",
        type=int,
        default=INSTALLED_ESP_MB,
        help=f"Installed FAT32 ESP size in MiB (default: {INSTALLED_ESP_MB}; legacy: {LEGACY_ESP_MB})",
    )
    args = parser.parse_args()

    dist_dir = args.dist if args.dist is not None else (REPO_ROOT / "target/userspace-dist")
    manifest = build_all_release_images(
        esp_dir=args.esp,
        dist_dir=dist_dir,
        out_dir=args.out_dir,
        version=args.version,
        volume_id=args.volume_id,
        timeout_secs=args.timeout,
        extra_cmdline=args.extra_cmdline,
        commit=args.commit,
        reuse_prebuilt_dist=args.dist is not None,
        esp_mb=args.esp_mb,
    )
    print(f"[nilix-release] Built Nilix OS v{manifest['version']} multi-format release set in {args.out_dir}:")
    for item in manifest["artifacts"]:  # type: ignore[index]
        mib = item["bytes"] / (1024 * 1024)
        print(f"  - {item['name']:<38s} {mib:6.2f} MiB  sha256={item['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
