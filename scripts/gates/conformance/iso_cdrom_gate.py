#!/usr/bin/env python3
"""Nilix Phase 3 CD-ROM AHCI ATAPI -> ISO9660 -> SquashFS + OverlayFS QEMU Gate.

Builds a UEFI-bootable Live ISO containing extra ISO9660 Rock Ridge files and a
ZLIB-compressed SquashFS v4.0 live rootfs image (`live/rootfs.sqsh`) placed
directly on the ISO9660 volume (outside `efiboot.img`), then boots QEMU q35
from `-cdrom <iso>` (ICH9 AHCI ATAPI port -> `/dev/sr0`).

Verifies live in Nilix Ring-3:
  1. AHCI ATAPI optical driver exposes `/dev/sr0` (block major 11, 2048-byte
     logical sectors, `/sys/block/sr0/ro == 1`, `/sys/block/sr0/queue/logical_block_size == 2048`).
  2. `mount("/dev/sr0", "/media/cdrom", "iso9660", MS_RDONLY, NULL)` mounts the
     optical disc directly, reporting `ISOFS_SUPER_MAGIC` (`0x9660`).
  3. ISO9660 Rock Ridge (`NM`/`PX`/`SL`) serves long mixed-case filenames and
     symlinks directly from `/dev/sr0`, and enforces `EROFS` on write attempts.
  4. Attaching `/media/cdrom/live/rootfs.sqsh` to `/dev/loop0` (`LOOP_CTL_GET_FREE`
     + `LOOP_SET_FD`) and mounting `"squashfs"` mounts the ZLIB-compressed
     SquashFS v4.0 image (`0x73717368`).
  5. Mounting writable `"overlay"` over `/media/sqsh` reads multi-block ZLIB +
     fragment files and symlinks, writes new files and copy-up edits without
     mutating the read-only SquashFS lower layer, and cleanly unmounts/detaches
     all layers before PID 1 exits with code 0 and zero kernel panics.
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
import build_live_iso  # noqa: E402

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

ROCK_RIDGE_FILENAME = "nilix-rock-ridge-long-filename.txt"
ROCK_RIDGE_SYMLINK = "latest-release.txt"
ROCK_RIDGE_CONTENT = b"NILIX-ISO9660-ROCK-RIDGE-VERIFIED\n"
SQUASHFS_RELEASE_CONTENT = b"NILIX_CDROM_SQUASHFS=phase3-ok\n"
SQUASHFS_PAYLOAD_LEN = 5000  # 4096B ZLIB data block + 904B fragment tail

GUEST_VERIFY_C = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define LOOP_SET_FD       0x4C00
#define LOOP_CLR_FD       0x4C01
#define LOOP_CTL_GET_FREE 0x4C82

#define ISOFS_SUPER_MAGIC    0x9660
#define SQUASHFS_SUPER_MAGIC 0x73717368

static void die(const char *step) {
    fprintf(stderr, "ISO-CDROM-GATE-FAIL at %s: errno=%d (%s)\n", step, errno, strerror(errno));
    exit(1);
}

static size_t read_all_file(const char *path, uint8_t *buf, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die(path);
    size_t total = 0;
    while (total < cap) {
        ssize_t n = read(fd, buf + total, cap - total);
        if (n < 0) die("read");
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    return total;
}

static void check_payload_bytes(const uint8_t *buf, size_t len, const char *label) {
    if (len != 5000) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL %s len=%zu expected=5000\n", label, len);
        exit(1);
    }
    for (size_t i = 0; i < 5000; i++) {
        uint8_t expect = (uint8_t)((i * 13 + 37) & 0xFF);
        if (buf[i] != expect) {
            fprintf(stderr, "ISO-CDROM-GATE-FAIL %s byte[%zu]=0x%02x expected=0x%02x\n",
                    label, i, buf[i], expect);
            exit(1);
        }
    }
}

int main(void) {
    struct stat st;
    if (stat("/dev/sr0", &st) != 0) die("stat(/dev/sr0)");
    if (!S_ISBLK(st.st_mode) || major(st.st_rdev) != 11 || minor(st.st_rdev) != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL /dev/sr0 mode=0%o major=%u minor=%u\n",
                st.st_mode, major(st.st_rdev), minor(st.st_rdev));
        return 1;
    }

    uint8_t sysbuf[64];
    size_t n = read_all_file("/sys/block/sr0/ro", sysbuf, sizeof(sysbuf) - 1);
    sysbuf[n] = '\0';
    if (sysbuf[0] != '1') {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL /sys/block/sr0/ro=%s\n", (char *)sysbuf);
        return 1;
    }

    n = read_all_file("/sys/block/sr0/queue/logical_block_size", sysbuf, sizeof(sysbuf) - 1);
    sysbuf[n] = '\0';
    if (strncmp((char *)sysbuf, "2048", 4) != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL /sys/block/sr0/queue/logical_block_size=%s\n",
                (char *)sysbuf);
        return 1;
    }
    printf("CDROM-SR0-DEV-OK major=%u bs=2048 ro=1\n", major(st.st_rdev));

    /* Verify raw block write to read-only optical device fails closed. */
    int sr_ro_fd = open("/dev/sr0", O_RDWR);
    if (sr_ro_fd >= 0) {
        uint8_t z[2048];
        memset(z, 0, sizeof(z));
        ssize_t w = write(sr_ro_fd, z, sizeof(z));
        close(sr_ro_fd);
        if (w >= 0) {
            fprintf(stderr, "ISO-CDROM-GATE-FAIL write to /dev/sr0 unexpectedly succeeded\n");
            return 1;
        }
    }

    mkdir("/media", 0755);
    mkdir("/media/cdrom", 0755);
    mkdir("/media/sqsh", 0755);
    mkdir("/media/live", 0755);
    mkdir("/tmp/ov_up", 0755);
    mkdir("/tmp/ov_wk", 0755);

    if (mount("/dev/sr0", "/media/cdrom", "iso9660", MS_RDONLY, NULL) != 0) {
        die("mount(iso9660)");
    }

    struct statfs sfs;
    if (statfs("/media/cdrom", &sfs) != 0) die("statfs(/media/cdrom)");
    if ((uint64_t)sfs.f_type != ISOFS_SUPER_MAGIC) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL iso9660 f_type=0x%llx\n",
                (unsigned long long)sfs.f_type);
        return 1;
    }

    uint8_t rr_buf[128];
    n = read_all_file("/media/cdrom/live/nilix-rock-ridge-long-filename.txt",
                      rr_buf, sizeof(rr_buf) - 1);
    rr_buf[n] = '\0';
    if (strcmp((char *)rr_buf, "NILIX-ISO9660-ROCK-RIDGE-VERIFIED\n") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL rock ridge content mismatch: %s\n", (char *)rr_buf);
        return 1;
    }

    char rr_link[128];
    ssize_t ln = readlink("/media/cdrom/live/latest-release.txt", rr_link, sizeof(rr_link) - 1);
    if (ln < 0) die("readlink(iso9660 rock ridge)");
    rr_link[ln] = '\0';
    if (strcmp(rr_link, "nilix-rock-ridge-long-filename.txt") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL rock ridge symlink mismatch: %s\n", rr_link);
        return 1;
    }

    int ro_fd = open("/media/cdrom/ro-test", O_CREAT | O_WRONLY, 0644);
    if (ro_fd >= 0 || errno != EROFS) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL iso9660 write expected EROFS, got fd=%d errno=%d\n",
                ro_fd, errno);
        if (ro_fd >= 0) close(ro_fd);
        return 1;
    }
    printf("CDROM-ISO9660-MOUNT-OK magic=0x%llx rr_link=%s\n",
           (unsigned long long)sfs.f_type, rr_link);

    int ctl = open("/dev/loop-control", O_RDWR);
    if (ctl < 0) die("open(/dev/loop-control)");
    int loop_nr = ioctl(ctl, LOOP_CTL_GET_FREE, 0);
    close(ctl);
    if (loop_nr < 0) die("LOOP_CTL_GET_FREE");

    char loop_path[64];
    snprintf(loop_path, sizeof(loop_path), "/dev/loop%d", loop_nr);
    int sqsh_fd = open("/media/cdrom/live/rootfs.sqsh", O_RDONLY);
    if (sqsh_fd < 0) die("open(rootfs.sqsh)");
    int loop_fd = open(loop_path, O_RDONLY);
    if (loop_fd < 0) die("open(/dev/loopN)");
    if (ioctl(loop_fd, LOOP_SET_FD, sqsh_fd) != 0) die("LOOP_SET_FD");

    if (mount(loop_path, "/media/sqsh", "squashfs", MS_RDONLY, NULL) != 0) {
        die("mount(squashfs)");
    }
    if (statfs("/media/sqsh", &sfs) != 0) die("statfs(/media/sqsh)");
    if ((uint64_t)sfs.f_type != SQUASHFS_SUPER_MAGIC) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL squashfs f_type=0x%llx\n",
                (unsigned long long)sfs.f_type);
        return 1;
    }

    uint8_t rel_buf[128];
    n = read_all_file("/media/sqsh/etc/cdrom-live-release", rel_buf, sizeof(rel_buf) - 1);
    rel_buf[n] = '\0';
    if (strcmp((char *)rel_buf, "NILIX_CDROM_SQUASHFS=phase3-ok\n") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL squashfs release mismatch: %s\n", (char *)rel_buf);
        return 1;
    }
    printf("CDROM-SQUASHFS-MOUNT-OK loop=%s magic=0x%llx\n",
           loop_path, (unsigned long long)sfs.f_type);

    if (mount("overlay", "/media/live", "overlay", 0,
              "lowerdir=/media/sqsh,upperdir=/tmp/ov_up,workdir=/tmp/ov_wk") != 0) {
        die("mount(overlay)");
    }

    static uint8_t payload_buf[5120];
    n = read_all_file("/media/live/usr/share/nilix/payload.txt", payload_buf, sizeof(payload_buf));
    check_payload_bytes(payload_buf, n, "overlay/payload.txt");

    char sq_link[64];
    ln = readlink("/media/live/usr/share/nilix/payload-link", sq_link, sizeof(sq_link) - 1);
    if (ln < 0) die("readlink(overlay payload-link)");
    sq_link[ln] = '\0';
    if (strcmp(sq_link, "payload.txt") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL overlay symlink mismatch: %s\n", sq_link);
        return 1;
    }
    n = read_all_file("/media/live/usr/share/nilix/payload-link", payload_buf, sizeof(payload_buf));
    check_payload_bytes(payload_buf, n, "overlay/payload-link");

    /* Write new file and copy-up lower file on OverlayFS. */
    int mk_fd = open("/media/live/etc/overlay-marker", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (mk_fd < 0) die("create(/media/live/etc/overlay-marker)");
    const char *marker = "OVERLAY-RW-OK\n";
    if (write(mk_fd, marker, strlen(marker)) != (ssize_t)strlen(marker)) die("write(marker)");
    close(mk_fd);

    int cu_fd = open("/media/live/etc/cdrom-live-release", O_WRONLY | O_APPEND);
    if (cu_fd < 0) die("copyup(cdrom-live-release)");
    const char *extra = "OVERLAY_COPYUP=1\n";
    if (write(cu_fd, extra, strlen(extra)) != (ssize_t)strlen(extra)) die("write(copyup)");
    close(cu_fd);

    n = read_all_file("/media/live/etc/overlay-marker", rel_buf, sizeof(rel_buf) - 1);
    rel_buf[n] = '\0';
    if (strcmp((char *)rel_buf, marker) != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL overlay marker mismatch: %s\n", (char *)rel_buf);
        return 1;
    }

    n = read_all_file("/media/live/etc/cdrom-live-release", rel_buf, sizeof(rel_buf) - 1);
    rel_buf[n] = '\0';
    if (strcmp((char *)rel_buf, "NILIX_CDROM_SQUASHFS=phase3-ok\nOVERLAY_COPYUP=1\n") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL overlay copyup mismatch: %s\n", (char *)rel_buf);
        return 1;
    }

    /* Lower SquashFS layer must remain untouched. */
    n = read_all_file("/media/sqsh/etc/cdrom-live-release", rel_buf, sizeof(rel_buf) - 1);
    rel_buf[n] = '\0';
    if (strcmp((char *)rel_buf, "NILIX_CDROM_SQUASHFS=phase3-ok\n") != 0) {
        fprintf(stderr, "ISO-CDROM-GATE-FAIL lower squashfs mutated: %s\n", (char *)rel_buf);
        return 1;
    }
    printf("CDROM-OVERLAY-RW-OK payload=5000 copyup=verified\n");

    if (umount2("/media/live", 0) != 0) die("umount2(/media/live)");
    if (umount2("/media/sqsh", 0) != 0) die("umount2(/media/sqsh)");
    if (ioctl(loop_fd, LOOP_CLR_FD, 0) != 0) die("LOOP_CLR_FD");
    close(loop_fd);
    close(sqsh_fd);
    if (umount2("/media/cdrom", 0) != 0) die("umount2(/media/cdrom)");

    printf("ISO-CDROM-GATE-PASS\n");
    return 0;
}
"""

CDROM_BOOT_SCRIPT = """#!/usr/bin/nilix-sh
set -e
echo "=== [CDROM-GATE] verifying /dev/sr0 -> ISO9660 -> SquashFS -> OverlayFS ==="
/usr/bin/nilix-cdrom-verify
echo "CDROM-GATE-SCRIPT-OK"
"""


def build_squashfs_v4_image() -> bytes:
    """Build a valid, deterministic SquashFS v4.0 ZLIB image in pure Python.

    Layout:
      /etc/cdrom-live-release        (fragment 0, 31 bytes)
      /usr/share/nilix/payload.txt   (4096B ZLIB block + 904B fragment 0 tail = 5000 bytes)
      /usr/share/nilix/payload-link  (symlink -> "payload.txt")
    """
    SQUASHFS_MAGIC = 0x73717368
    SQUASHFS_SUPER_LEN = 96
    SQUASHFS_DIR_TYPE = 1
    SQUASHFS_REG_TYPE = 2
    SQUASHFS_SYMLINK_TYPE = 3
    SQUASHFS_COMP_GZIP = 1
    SQUASHFS_INVALID_BLK = 0xFFFFFFFFFFFFFFFF
    BLOCK_SIZE = 4096
    MTIME = 1700000000

    img = bytearray(SQUASHFS_SUPER_LEN)

    def emit_meta_block(raw: bytes, compress: bool) -> int:
        start = len(img)
        if compress:
            comp = zlib.compress(raw)
            img.extend(struct.pack("<H", len(comp)))
            img.extend(comp)
        else:
            img.extend(struct.pack("<H", len(raw) | 0x8000))
            img.extend(raw)
        return start

    # 1. Data block 0 for `/usr/share/nilix/payload.txt` (4096B ZLIB-compressed).
    payload = bytes(((i * 13 + 37) & 0xFF) for i in range(SQUASHFS_PAYLOAD_LEN))
    blk0_comp = zlib.compress(payload[:BLOCK_SIZE])
    payload_blocks_start = len(img)
    img.extend(blk0_comp)
    blk0_size_word = len(blk0_comp)  # compressed bit (1<<24) = 0

    # 2. Fragment block 0 containing payload tail (904B) + cdrom-live-release (31B).
    frag0_plain = bytearray()
    payload_tail_off = len(frag0_plain)
    frag0_plain.extend(payload[BLOCK_SIZE:])
    release_frag_off = len(frag0_plain)
    frag0_plain.extend(SQUASHFS_RELEASE_CONTENT)
    frag0_comp = zlib.compress(bytes(frag0_plain))
    frag0_disk_start = len(img)
    img.extend(frag0_comp)
    frag0_size_word = len(frag0_comp)

    # 3. Inode & Directory streams (all inside single metadata blocks).
    inode_stream = bytearray()
    dir_stream = bytearray()

    def push_inode_hdr(ty: int, perm: int, ino: int) -> int:
        off = len(inode_stream)
        inode_stream.extend(struct.pack("<HHHHII", ty, perm, 0, 0, MTIME, ino))
        return off

    def emit_dir_entries(entries: list[tuple[str, int, int, int]]) -> tuple[int, int]:
        """Emit sorted directory entries `(name, inode_off, ino, sq_type)`."""
        entries = sorted(entries, key=lambda e: e[0].encode("utf-8"))
        dir_off = len(dir_stream)
        ino_base = entries[0][2]
        dir_stream.extend(struct.pack("<III", len(entries) - 1, 0, ino_base))
        for name, ino_off, ino, sq_type in entries:
            nb = name.encode("utf-8")
            dir_stream.extend(struct.pack("<HhHH", ino_off, ino - ino_base, sq_type, len(nb) - 1))
            dir_stream.extend(nb)
        return dir_off, len(dir_stream) - dir_off

    # Leaf inodes first:
    # ino 3: /etc/cdrom-live-release
    ino3_off = push_inode_hdr(SQUASHFS_REG_TYPE, 0o644, 3)
    inode_stream.extend(
        struct.pack("<IIII", 0, 0, release_frag_off, len(SQUASHFS_RELEASE_CONTENT))
    )

    # ino 7: /usr/share/nilix/payload.txt
    ino7_off = push_inode_hdr(SQUASHFS_REG_TYPE, 0o644, 7)
    inode_stream.extend(
        struct.pack(
            "<IIIII",
            payload_blocks_start,
            0,
            payload_tail_off,
            SQUASHFS_PAYLOAD_LEN,
            blk0_size_word,
        )
    )

    # ino 8: /usr/share/nilix/payload-link -> "payload.txt"
    target = b"payload.txt"
    ino8_off = push_inode_hdr(SQUASHFS_SYMLINK_TYPE, 0o777, 8)
    inode_stream.extend(struct.pack("<II", 1, len(target)))
    inode_stream.extend(target)

    # Directories bottom-up:
    # ino 2: /etc (parent 1)
    etc_dir_off, etc_dir_bytes = emit_dir_entries([
        ("cdrom-live-release", ino3_off, 3, SQUASHFS_REG_TYPE),
    ])
    ino2_off = push_inode_hdr(SQUASHFS_DIR_TYPE, 0o755, 2)
    inode_stream.extend(struct.pack("<IIHHI", 0, 2, etc_dir_bytes + 3, etc_dir_off, 1))

    # ino 6: /usr/share/nilix (parent 5)
    nilix_dir_off, nilix_dir_bytes = emit_dir_entries([
        ("payload-link", ino8_off, 8, SQUASHFS_SYMLINK_TYPE),
        ("payload.txt", ino7_off, 7, SQUASHFS_REG_TYPE),
    ])
    ino6_off = push_inode_hdr(SQUASHFS_DIR_TYPE, 0o755, 6)
    inode_stream.extend(struct.pack("<IIHHI", 0, 2, nilix_dir_bytes + 3, nilix_dir_off, 5))

    # ino 5: /usr/share (parent 4)
    share_dir_off, share_dir_bytes = emit_dir_entries([
        ("nilix", ino6_off, 6, SQUASHFS_DIR_TYPE),
    ])
    ino5_off = push_inode_hdr(SQUASHFS_DIR_TYPE, 0o755, 5)
    inode_stream.extend(struct.pack("<IIHHI", 0, 3, share_dir_bytes + 3, share_dir_off, 4))

    # ino 4: /usr (parent 1)
    usr_dir_off, usr_dir_bytes = emit_dir_entries([
        ("share", ino5_off, 5, SQUASHFS_DIR_TYPE),
    ])
    ino4_off = push_inode_hdr(SQUASHFS_DIR_TYPE, 0o755, 4)
    inode_stream.extend(struct.pack("<IIHHI", 0, 3, usr_dir_bytes + 3, usr_dir_off, 1))

    # ino 1: / (root, parent 1)
    root_dir_off, root_dir_bytes = emit_dir_entries([
        ("etc", ino2_off, 2, SQUASHFS_DIR_TYPE),
        ("usr", ino4_off, 4, SQUASHFS_DIR_TYPE),
    ])
    ino1_off = push_inode_hdr(SQUASHFS_DIR_TYPE, 0o755, 1)
    inode_stream.extend(struct.pack("<IIHHI", 0, 4, root_dir_bytes + 3, root_dir_off, 1))

    # 4. Emit tables.
    inode_table_start = emit_meta_block(bytes(inode_stream), compress=True)
    directory_table_start = emit_meta_block(bytes(dir_stream), compress=False)

    frag_meta = struct.pack("<QII", frag0_disk_start, frag0_size_word, 0)
    frag_meta_off = emit_meta_block(frag_meta, compress=True)
    fragment_table_start = len(img)
    img.extend(struct.pack("<Q", frag_meta_off))

    id_meta = struct.pack("<I", 0)
    id_meta_off = emit_meta_block(id_meta, compress=False)
    id_table_start = len(img)
    img.extend(struct.pack("<Q", id_meta_off))

    bytes_used = len(img)

    # 5. Write 96-byte superblock.
    struct.pack_into(
        "<IIIIIHHHHHHQQQQQQQQ",
        img,
        0,
        SQUASHFS_MAGIC,
        8,  # inodes
        MTIME,
        BLOCK_SIZE,
        1,  # fragments
        SQUASHFS_COMP_GZIP,
        12,  # log2(4096)
        0,  # flags
        1,  # no_ids
        4,  # major
        0,  # minor
        ino1_off,  # root_inode_ref (metadata block 0, offset ino1_off)
        bytes_used,
        id_table_start,
        SQUASHFS_INVALID_BLK,
        inode_table_start,
        directory_table_start,
        fragment_table_start,
        SQUASHFS_INVALID_BLK,
    )

    # Pad to 4096-byte boundary for clean loop-device sector alignment.
    pad = (-len(img)) % 4096
    if pad:
        img.extend(b"\x00" * pad)
    return bytes(img)


def compile_guest_verifier(out_bin: Path, tmp_dir: Path) -> None:
    musl_gcc = shutil.which("musl-gcc")
    if not musl_gcc:
        raise RuntimeError("musl-gcc not found in PATH")
    src = tmp_dir / "nilix_cdrom_verify.c"
    src.write_text(GUEST_VERIFY_C, encoding="utf-8")
    subprocess.run(
        [
            musl_gcc,
            "-std=c11",
            "-O2",
            "-fPIE",
            "-pie",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(out_bin),
            str(src),
        ],
        check=True,
    )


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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Nilix CD-ROM AHCI ATAPI -> ISO9660 -> SquashFS + OverlayFS QEMU gate"
    )
    parser.add_argument("--esp", type=Path, default=ROOT / "esp")
    parser.add_argument("--dist", type=Path, default=None)
    parser.add_argument("--accel", choices=("auto", "kvm", "tcg"), default="auto")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", type=str, default="512M")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    ovmf = find_ovmf()
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    accel = choose_accel(args.accel)

    with tempfile.TemporaryDirectory(prefix="nilix-cdrom-gate-") as td:
        td_path = Path(td)

        # 1. Compile Ring-3 guest verifier binary.
        verify_bin = td_path / "nilix-cdrom-verify"
        compile_guest_verifier(verify_bin, td_path)

        # 2. Prepare extra ISO9660 volume directory (`live/` with Rock Ridge long
        #    name, Rock Ridge symlink, and ZLIB SquashFS v4.0 rootfs image).
        extra_iso = td_path / "extra-iso"
        live_dir = extra_iso / "live"
        live_dir.mkdir(parents=True)
        (live_dir / ROCK_RIDGE_FILENAME).write_bytes(ROCK_RIDGE_CONTENT)
        os.symlink(ROCK_RIDGE_FILENAME, live_dir / ROCK_RIDGE_SYMLINK)
        sqsh_bytes = build_squashfs_v4_image()
        (live_dir / "rootfs.sqsh").write_bytes(sqsh_bytes)

        script_path = td_path / "cdrom-verify.sh"
        script_path.write_text(CDROM_BOOT_SCRIPT, encoding="utf-8")
        os.chmod(script_path, 0o755)

        iso_path = td_path / "nilix-cdrom-gate.iso"
        dist_dir = args.dist if args.dist is not None else (ROOT / "target/userspace-dist")
        info = build_live_iso.build_live_iso(
            esp_dir=args.esp,
            out_iso=iso_path,
            dist_dir=dist_dir,
            boot_script=script_path,
            timeout_secs=0,
            extra_cmdline="nilix.cdrom_gate=1",
            volume_id="NILIX_CDROM",
            extra_iso_dir=extra_iso,
            reuse_prebuilt_dist=args.dist is not None,
            extra_rootfs_files={"usr/bin/nilix-cdrom-verify": (verify_bin, 0o755)},
        )
        print(
            f"[iso-cdrom-gate] built ISO ({info['iso_bytes'] / (1024 * 1024):.1f} MiB, "
            f"rootfs.sqsh={len(sqsh_bytes)} bytes)"
        )

        cpu_arg = CPU_MODEL + (KVM_EXTRA_FEATURES if accel == "kvm" else "")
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
            "-cdrom",
            str(iso_path),
        ]

        print(
            f"[iso-cdrom-gate] booting QEMU q35 ({accel}, {args.cpus} vCPU, {args.mem}) "
            f"with ICH9 AHCI -cdrom..."
        )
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
            deadline = time.monotonic() + args.timeout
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

        log = b"".join(chunks).decode("utf-8", errors="replace")
        required_markers = [
            "AHCI-ATAPI",
            "Registered /dev/sr0 in devfs",
            "CDROM-SR0-DEV-OK major=11 bs=2048 ro=1",
            "CDROM-ISO9660-MOUNT-OK magic=0x9660 rr_link=nilix-rock-ridge-long-filename.txt",
            "CDROM-SQUASHFS-MOUNT-OK",
            "CDROM-OVERLAY-RW-OK payload=5000 copyup=verified",
            "ISO-CDROM-GATE-PASS",
            "CDROM-GATE-SCRIPT-OK",
            "CI-EXIT pid=1 code=0 stage=teardown-complete",
        ]
        missing = [m for m in required_markers if m not in log]
        fatal = FATAL_RE.search(log)
        pid1_exit = PID1_EXIT_RE.search(log)
        pid1_code = int(pid1_exit.group(1)) if pid1_exit else None

        if fatal or missing or pid1_code != 0:
            print("=== [iso-cdrom-gate] SERIAL LOG ===", file=sys.stderr)
            print(log, file=sys.stderr)
            if fatal:
                print(f"[iso-cdrom-gate] FAIL: fatal kernel marker: {fatal.group(0)}", file=sys.stderr)
            if missing:
                print(f"[iso-cdrom-gate] FAIL: missing markers: {missing}", file=sys.stderr)
            if pid1_code != 0:
                print(f"[iso-cdrom-gate] FAIL: PID 1 exit code = {pid1_code}", file=sys.stderr)
            return 1

        print(
            "[iso-cdrom-gate] PASS: AHCI ATAPI /dev/sr0 -> ISO9660 (Rock Ridge) -> "
            "Loop SquashFS (ZLIB) -> OverlayFS (copy-up RW) verified cleanly."
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
