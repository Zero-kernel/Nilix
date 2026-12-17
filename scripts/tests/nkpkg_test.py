#!/usr/bin/env python3
"""Unit tests for P1 rolling kernel packaging (`nkpkg.py`) and 256 MiB ESP / Schema v2 image seeding."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/distro"))
sys.path.insert(0, str(REPO_ROOT / "scripts/iso"))

import nkpkg  # noqa: E402
import build_release_images  # noqa: E402
import build_desktop_image  # noqa: E402
import build_glibc_image  # noqa: E402


def make_fake_x86_64_elf(tag: bytes = b"v1") -> bytes:
    """Build a minimal 64-bit little-endian x86_64 ET_DYN ELF header + payload."""
    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 2  # ELFCLASS64
    hdr[5] = 1  # ELFDATA2LSB
    hdr[6] = 1  # EV_CURRENT
    hdr[16:18] = (3).to_bytes(2, "little")  # ET_DYN
    hdr[18:20] = (62).to_bytes(2, "little")  # EM_X86_64
    hdr[20:24] = (1).to_bytes(4, "little")  # EV_CURRENT
    return bytes(hdr) + b"\x90" * 128 + tag


class NkpkgTests(unittest.TestCase):
    def test_repo_dev_pub_is_valid_ed25519_key(self) -> None:
        dev_pub = REPO_ROOT / "distro/keys/dev.pub"
        self.assertTrue(dev_pub.is_file())
        raw_pub = nkpkg.parse_pubkey_text(dev_pub.read_text(encoding="utf-8"))
        self.assertEqual(len(raw_pub), 32)
        self.assertTrue(nkpkg.format_pubkey(raw_pub).startswith(nkpkg.PUBKEY_PREFIX))

    def test_openssl_fallback_backend_interoperates(self) -> None:
        if not shutil.which("openssl"):
            self.skipTest("openssl not found in PATH")
        with tempfile.TemporaryDirectory(prefix="nilix-openssl-ed25519-") as td:
            td_p = Path(td)
            pem, raw_pub = nkpkg.ed25519_generate_keypair(force_openssl=True)
            key_p = td_p / "dev.key"
            key_p.write_bytes(pem)
            msg = b"nilix rolling kernel index payload"
            sig = nkpkg.ed25519_sign(key_p, msg, force_openssl=True)
            nkpkg.ed25519_verify(raw_pub, sig, msg, force_openssl=True)
            nkpkg.ed25519_verify(raw_pub, sig, msg, force_openssl=False)
            with self.assertRaises(ValueError):
                nkpkg.ed25519_verify(raw_pub, sig, msg + b"!", force_openssl=True)

    def test_keygen_pack_deterministic_index_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nilix-nkpkg-test-") as td:
            td_p = Path(td)
            keys_dir = td_p / "keys"
            self.assertEqual(nkpkg.main(["keygen", "--out-dir", str(keys_dir), "--name", "dev"]), 0)
            key_path = keys_dir / "dev.key"
            pub_path = keys_dir / "dev.pub"
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(pub_path.stat().st_mode), 0o644)
            # Refuses overwrite without --force.
            self.assertNotEqual(nkpkg.main(["keygen", "--out-dir", str(keys_dir), "--name", "dev"]), 0)

            k1 = td_p / "kernel1.elf"
            k1.write_bytes(make_fake_x86_64_elf(b"kernel-gen-1"))
            pkg1_a = td_p / "pkg1-a.nkpkg.tar.zst"
            pkg1_b = td_p / "pkg1-b.nkpkg.tar.zst"

            for out in (pkg1_a, pkg1_b):
                rc = nkpkg.main(
                    [
                        "pack",
                        "--kernel",
                        str(k1),
                        "--version",
                        "1.5.0-rolling.20261216.1",
                        "--channel",
                        "rolling",
                        "--epoch",
                        "1765843200",
                        "--out",
                        str(out),
                    ]
                )
                self.assertEqual(rc, 0)

            self.assertEqual(
                nkpkg.sha256_file(pkg1_a),
                nkpkg.sha256_file(pkg1_b),
                "nkpkg pack must be byte-for-byte deterministic for the same epoch",
            )
            self.assertTrue(Path(str(pkg1_a) + ".sha256").is_file())

            # Build signed index seq=1.
            mirror_dir = td_p / "mirror"
            rc = nkpkg.main(
                [
                    "index",
                    "--channel",
                    "rolling",
                    "--sequence",
                    "1",
                    "--package",
                    str(pkg1_a),
                    "--key",
                    str(key_path),
                    "--ttl-days",
                    "365",
                    "--out-dir",
                    str(mirror_dir),
                ]
            )
            self.assertEqual(rc, 0)
            idx_path = mirror_dir / "index.json"
            sig_path = mirror_dir / "index.json.sig"
            self.assertTrue(idx_path.is_file())
            self.assertTrue(sig_path.is_file())

            # Valid verification passes.
            self.assertEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(idx_path),
                        "--pubkey",
                        str(pub_path),
                        "--package",
                        str(pkg1_a),
                        "--channel",
                        "rolling",
                        "--min-sequence",
                        "0",
                    ]
                ),
                0,
            )

            # Sequence downgrade check fails.
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(idx_path),
                        "--pubkey",
                        str(pub_path),
                        "--min-sequence",
                        "1",
                    ]
                ),
                0,
            )

            # Wrong channel check fails.
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(idx_path),
                        "--pubkey",
                        str(pub_path),
                        "--channel",
                        "stable",
                    ]
                ),
                0,
            )

            # Wrong public key fails.
            self.assertEqual(nkpkg.main(["keygen", "--out-dir", str(keys_dir), "--name", "other"]), 0)
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(idx_path),
                        "--pubkey",
                        str(keys_dir / "other.pub"),
                    ]
                ),
                0,
            )

            # Chain seq=2 onto seq=1 via --prev-index and verify history tracking.
            k2 = td_p / "kernel2.elf"
            k2.write_bytes(make_fake_x86_64_elf(b"kernel-gen-2"))
            pkg2 = td_p / "pkg2.nkpkg.tar.zst"
            self.assertEqual(
                nkpkg.main(
                    [
                        "pack",
                        "--kernel",
                        str(k2),
                        "--version",
                        "1.5.0-rolling.20261216.2",
                        "--channel",
                        "rolling",
                        "--out",
                        str(pkg2),
                    ]
                ),
                0,
            )
            mirror2 = td_p / "mirror2"
            # Non-increasing sequence rejected.
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "index",
                        "--channel",
                        "rolling",
                        "--sequence",
                        "1",
                        "--package",
                        str(pkg2),
                        "--key",
                        str(key_path),
                        "--prev-index",
                        str(idx_path),
                        "--out-dir",
                        str(mirror2),
                    ]
                ),
                0,
            )
            self.assertEqual(
                nkpkg.main(
                    [
                        "index",
                        "--channel",
                        "rolling",
                        "--sequence",
                        "2",
                        "--package",
                        str(pkg2),
                        "--key",
                        str(key_path),
                        "--prev-index",
                        str(idx_path),
                        "--ttl-days",
                        "365",
                        "--out-dir",
                        str(mirror2),
                    ]
                ),
                0,
            )
            idx2 = json.loads((mirror2 / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx2["sequence"], 2)
            self.assertEqual(len(idx2["history"]), 1)
            self.assertEqual(idx2["history"][0]["version"], "1.5.0-rolling.20261216.1")

            # Tampered index.json fails Ed25519 signature check.
            tampered_idx = td_p / "tampered-index.json"
            tampered_sig = td_p / "tampered-index.json.sig"
            shutil.copyfile(mirror2 / "index.json", tampered_idx)
            shutil.copyfile(mirror2 / "index.json.sig", tampered_sig)
            tampered_idx.write_text(
                tampered_idx.read_text(encoding="utf-8").replace('"sequence": 2', '"sequence": 9'),
                encoding="utf-8",
            )
            self.assertNotEqual(
                nkpkg.main(["verify", "--index", str(tampered_idx), "--pubkey", str(pub_path)]),
                0,
            )

            # Tampered package bytes fail SHA-256 verification.
            tampered_pkg = td_p / "tampered.nkpkg.tar.zst"
            raw_pkg = bytearray(pkg2.read_bytes())
            raw_pkg[-1] ^= 0xFF
            tampered_pkg.write_bytes(raw_pkg)
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(mirror2 / "index.json"),
                        "--pubkey",
                        str(pub_path),
                        "--package",
                        str(tampered_pkg),
                    ]
                ),
                0,
            )

            # Expired index fails anti-freeze check unless --ignore-expiry is set.
            expired_dir = td_p / "expired"
            self.assertEqual(
                nkpkg.main(
                    [
                        "index",
                        "--channel",
                        "rolling",
                        "--sequence",
                        "3",
                        "--package",
                        str(pkg2),
                        "--key",
                        str(key_path),
                        "--published-at",
                        "2020-01-01T00:00:00Z",
                        "--ttl-days",
                        "1",
                        "--out-dir",
                        str(expired_dir),
                    ]
                ),
                0,
            )
            self.assertNotEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(expired_dir / "index.json"),
                        "--pubkey",
                        str(pub_path),
                    ]
                ),
                0,
            )
            self.assertEqual(
                nkpkg.main(
                    [
                        "verify",
                        "--index",
                        str(expired_dir / "index.json"),
                        "--pubkey",
                        str(pub_path),
                        "--ignore-expiry",
                    ]
                ),
                0,
            )

    def test_extract_rejects_path_traversal_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nilix-nkpkg-sec-") as td:
            td_p = Path(td)
            bad_tar = td_p / "traversal.tar"
            with tarfile.open(bad_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                info = tarfile.TarInfo(name="../evil")
                payload = b"pwn"
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                nkpkg.extract_verified_nkpkg(bad_tar)

            sym_tar = td_p / "symlink.tar"
            with tarfile.open(sym_tar, "w", format=tarfile.USTAR_FORMAT) as tf:
                info = tarfile.TarInfo(name="boot/kernel.elf")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            with self.assertRaises(ValueError):
                nkpkg.extract_verified_nkpkg(sym_tar)

    def test_pack_enforces_member_and_total_size_limits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nilix-nkpkg-limit-") as td:
            td_p = Path(td)
            k = td_p / "kernel.elf"
            k.write_bytes(make_fake_x86_64_elf(b"x" * 2048))
            initrd = td_p / "initramfs.cpio"
            initrd.write_bytes(b"y" * 2048)
            out = td_p / "too-big.nkpkg.tar.zst"

            orig_file_lim = nkpkg.MAX_FILE_BYTES
            orig_total_lim = nkpkg.MAX_TOTAL_BYTES
            try:
                nkpkg.MAX_FILE_BYTES = 1024
                rc = nkpkg.main(
                    [
                        "pack",
                        "--kernel",
                        str(k),
                        "--version",
                        "1.5.0-limit.1",
                        "--out",
                        str(out),
                    ]
                )
                self.assertNotEqual(rc, 0)
                self.assertFalse(out.exists())

                nkpkg.MAX_FILE_BYTES = 8192
                nkpkg.MAX_TOTAL_BYTES = 4096
                rc = nkpkg.main(
                    [
                        "pack",
                        "--kernel",
                        str(k),
                        "--initramfs",
                        str(initrd),
                        "--version",
                        "1.5.0-limit.2",
                        "--out",
                        str(out),
                    ]
                )
                self.assertNotEqual(rc, 0)
                self.assertFalse(out.exists())
            finally:
                nkpkg.MAX_FILE_BYTES = orig_file_lim
                nkpkg.MAX_TOTAL_BYTES = orig_total_lim

    def test_pack_core_suite_binaries_and_pubkey_derivation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nilix-nkpkg-core-") as td:
            td_p = Path(td)
            k = td_p / "kernel.elf"
            k.write_bytes(make_fake_x86_64_elf(b"core-suite-kernel"))
            core_dir = td_p / "core-dir"
            core_dir.mkdir()
            (core_dir / "nilix-init").write_bytes(b"\x7fELF-init-bin")
            core_dir2 = td_p / "core-dir-2"
            core_dir2.mkdir()
            (core_dir2 / "nilix-net").write_bytes(b"\x7fELF-net-bin")
            extra_bin = td_p / "nilixctl"
            extra_bin.write_bytes(b"\x7fELF-nilixctl-bin")

            out1 = td_p / "pkg-a.nkpkg.tar.zst"
            out2 = td_p / "pkg-b.nkpkg.tar.zst"
            for out in (out1, out2):
                rc = nkpkg.main(
                    [
                        "pack",
                        "--kernel",
                        str(k),
                        "--core-dir",
                        str(core_dir),
                        "--core-dir",
                        str(core_dir2),
                        "--core-bin",
                        str(extra_bin),
                        "--version",
                        "1.6.0-rolling.1",
                        "--epoch",
                        "1700000000",
                        "--out",
                        str(out),
                    ]
                )
                self.assertEqual(rc, 0)
            self.assertEqual(nkpkg.sha256_file(out1), nkpkg.sha256_file(out2))

            manifest, members = nkpkg.extract_verified_nkpkg(out1)
            self.assertIn("core/nilix-init", manifest["files"])
            self.assertIn("core/nilix-net", manifest["files"])
            self.assertIn("core/nilixctl", manifest["files"])
            self.assertEqual(members["core/nilix-init"], b"\x7fELF-init-bin")
            self.assertEqual(members["core/nilix-net"], b"\x7fELF-net-bin")
            self.assertEqual(members["core/nilixctl"], b"\x7fELF-nilixctl-bin")

            # Duplicate core binary name must be rejected.
            dup_rc = nkpkg.main(
                [
                    "pack",
                    "--kernel",
                    str(k),
                    "--core-dir",
                    str(core_dir),
                    "--core-bin",
                    str(core_dir / "nilix-init"),
                    "--version",
                    "1.6.0-rolling.2",
                    "--out",
                    str(td_p / "dup.nkpkg.tar.zst"),
                ]
            )
            self.assertNotEqual(dup_rc, 0)

            # Pubkey derivation matches keygen output on both cryptography and OpenSSL backends.
            keys_dir = td_p / "keys"
            self.assertEqual(
                nkpkg.main(["keygen", "--out-dir", str(keys_dir), "--name", "rel"]),
                0,
            )
            derived_pub = td_p / "derived.pub"
            self.assertEqual(
                nkpkg.main(
                    [
                        "pubkey",
                        "--key",
                        str(keys_dir / "rel.key"),
                        "--name",
                        "rel",
                        "--out",
                        str(derived_pub),
                    ]
                ),
                0,
            )
            self.assertEqual(
                nkpkg.parse_pubkey_text(derived_pub.read_text(encoding="utf-8")),
                nkpkg.parse_pubkey_text((keys_dir / "rel.pub").read_text(encoding="utf-8")),
            )
            if shutil.which("openssl"):
                raw_ossl = nkpkg.ed25519_pubkey_from_pem(
                    (keys_dir / "rel.key").read_bytes(), force_openssl=True
                )
                self.assertEqual(
                    raw_ossl,
                    nkpkg.parse_pubkey_text((keys_dir / "rel.pub").read_text(encoding="utf-8")),
                )


class RollingImageBuilderTests(unittest.TestCase):
    def test_esp_defaults_and_retention_policy(self) -> None:
        self.assertEqual(build_release_images.MIN_ESP_MB, 36)
        self.assertEqual(build_release_images.INSTALLED_ESP_MB, 256)
        self.assertEqual(build_release_images.LEGACY_ESP_MB, 48)
        with tempfile.TemporaryDirectory(prefix="nilix-esp-min-") as td:
            td_p = Path(td)
            dummy = td_p / "dummy"
            dummy.write_bytes(b"x")
            with self.assertRaises(ValueError):
                build_release_images.build_installed_esp_image(
                    td_p / "tiny.img", dummy, dummy, dummy, size_mb=32, build_epoch=1765843200
                )
        self.assertEqual(build_release_images.keep_generations_for_esp_mb(48), 2)
        self.assertEqual(build_release_images.keep_generations_for_esp_mb(127), 2)
        self.assertEqual(build_release_images.keep_generations_for_esp_mb(128), 3)
        self.assertEqual(build_release_images.keep_generations_for_esp_mb(255), 3)
        self.assertEqual(build_release_images.keep_generations_for_esp_mb(256), 5)

    def _assert_schema_v2_cfg(self, cfg: str, digest: str) -> None:
        self.assertIn("schema 2\n", cfg)
        self.assertIn("default g0001\n", cfg)
        self.assertIn("known_good g0001\n", cfg)
        self.assertIn("    id g0001\n", cfg)
        self.assertIn("    role known-good\n", cfg)
        self.assertIn("    kernel \\nilix\\gen\\g0001\\kernel.elf\n", cfg)
        self.assertIn(f"    kernel_sha256 {digest}\n", cfg)
        self.assertIn("    role recovery\n", cfg)
        self.assertIn("    kernel \\nilix\\fallback\\kernel.elf\n", cfg)
        for line in cfg.splitlines():
            stripped = line.strip()
            if stripped.startswith("cmdline "):
                cmdline = stripped[len("cmdline ") :]
                self.assertLessEqual(
                    len(cmdline.encode("utf-8")),
                    256,
                    f"cmdline exceeds BootInfo 256-byte limit: {cmdline}",
                )

    def test_schema_v2_configs_across_all_image_builders(self) -> None:
        root_uuid = uuid.UUID("11111111-2222-3333-4444-555555555555")
        digest = "a" * 64

        self._assert_schema_v2_cfg(
            build_release_images.build_installed_nilix_cfg(
                root_uuid, kernel_sha256=digest, version="1.5.0"
            ),
            digest,
        )
        for edition in ("base", "x11", "wayland"):
            self._assert_schema_v2_cfg(
                build_desktop_image.build_edition_nilix_cfg(
                    edition, "1.5.0", root_uuid, kernel_sha256=digest
                ),
                digest,
            )
        for edition in ("base", "x11", "wayland", "workstation", "gnome", "kde"):
            self._assert_schema_v2_cfg(
                build_glibc_image.build_glibc_nilix_cfg(
                    edition, "1.5.0", root_uuid, kernel_sha256=digest
                ),
                digest,
            )

    def test_seed_rolling_kernel_rootfs_and_esp_layout(self) -> None:
        root_uuid = uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        digest = "b" * 64
        with tempfile.TemporaryDirectory(prefix="nilix-seed-test-") as td:
            td_p = Path(td)
            # Portable policy helper must NOT create disk-specific generation index.json
            # OR hardcode keep_generations (so nilix-install ESP sizing applies dynamically).
            portable_rootfs = td_p / "portable-rootfs"
            portable_rootfs.mkdir()
            build_release_images.seed_rolling_kernel_policy(portable_rootfs, esp_mb=None)
            self.assertTrue((portable_rootfs / "etc/nilix/keys/dev.pub").is_file())
            portable_toml = (portable_rootfs / "etc/nilix/kernel.toml").read_text(encoding="utf-8")
            self.assertIn('channel = "rolling"', portable_toml)
            self.assertNotIn("keep_generations =", portable_toml)
            self.assertFalse((portable_rootfs / "var/lib/nilix/generations/index.json").exists())

            rootfs = td_p / "rootfs"
            rootfs.mkdir()
            build_release_images.seed_rolling_kernel_rootfs(
                rootfs,
                version="1.5.0",
                root_uuid=root_uuid,
                kernel_sha256=digest,
                base_cmdline="console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init",
                build_epoch=1765843200,
                esp_mb=256,
            )
            self.assertTrue((rootfs / "etc/nilix/keys/dev.pub").is_file())
            toml_text = (rootfs / "etc/nilix/kernel.toml").read_text(encoding="utf-8")
            self.assertIn('channel = "rolling"', toml_text)
            self.assertIn('userspace_channel = "verified"', toml_text)
            self.assertIn("keep_generations = 5", toml_text)

            idx = json.loads(
                (rootfs / "var/lib/nilix/generations/index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(idx["channel"], "rolling")
            self.assertEqual(idx["userspace_channel"], "verified")
            self.assertEqual(idx["next_gen_seq"], 2)
            self.assertEqual(idx["root_partuuid"], str(root_uuid))
            self.assertEqual(len(idx["generations"]), 1)
            self.assertEqual(idx["generations"][0]["id"], "g0001")
            self.assertEqual(idx["generations"][0]["role"], "known-good")
            self.assertEqual(idx["generations"][0]["kernel_sha256"], digest)

            # Legacy 48 MiB policy degrades keep_generations to 2.
            rootfs_legacy = td_p / "rootfs-legacy"
            rootfs_legacy.mkdir()
            build_release_images.seed_rolling_kernel_rootfs(
                rootfs_legacy,
                version="1.5.0",
                root_uuid=root_uuid,
                kernel_sha256=digest,
                base_cmdline="console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init",
                build_epoch=1765843200,
                esp_mb=48,
            )
            self.assertIn(
                "keep_generations = 2",
                (rootfs_legacy / "etc/nilix/kernel.toml").read_text(encoding="utf-8"),
            )
            self.assertIn(
                'confirm_mode = "auto"',
                (rootfs_legacy / "etc/nilix/kernel.toml").read_text(encoding="utf-8"),
            )

            # Optional release_pubkey must be validated and installed into etc/nilix/keys/release.pub.
            rel_pub = td_p / "release.pub"
            rel_pub.write_text(
                "# Release key\nnilix-ed25519-pub-v1:" + ("ab" * 32) + "\n",
                encoding="utf-8",
            )
            build_release_images.seed_rolling_kernel_policy(
                rootfs_legacy,
                esp_mb=256,
                release_pubkey=rel_pub,
            )
            self.assertEqual(
                (rootfs_legacy / "etc/nilix/keys/release.pub").read_text(encoding="utf-8"),
                rel_pub.read_text(encoding="utf-8"),
            )
            bad_pub = td_p / "bad.pub"
            bad_pub.write_text("not-a-valid-key\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_release_images.seed_rolling_kernel_policy(
                    rootfs_legacy,
                    esp_mb=256,
                    release_pubkey=bad_pub,
                )

            # Verify FAT32 ESP layout when mtools is available.
            if shutil.which("mformat") and shutil.which("mdir"):
                efi = td_p / "BOOTX64.EFI"
                efi.write_bytes(b"MZ" + b"\x00" * 64)
                kernel = td_p / "kernel.elf"
                kernel.write_bytes(make_fake_x86_64_elf(b"esp-kernel"))
                cfg = td_p / "nilix.cfg"
                cfg.write_text(
                    build_release_images.build_installed_nilix_cfg(
                        root_uuid, kernel_sha256=build_release_images.sha256_file(kernel)
                    ),
                    encoding="utf-8",
                )
                esp_img = td_p / "esp.img"
                build_release_images.build_installed_esp_image(
                    esp_img,
                    efi,
                    kernel,
                    cfg,
                    size_mb=build_release_images.LEGACY_ESP_MB,
                    build_epoch=1765843200,
                )
                env = {**os.environ, "MTOOLS_SKIP_CHECK": "1"}
                for expected_path in (
                    "::/EFI/BOOT/BOOTX64.EFI",
                    "::/loader/nilix.cfg",
                    "::/loader/nilix.cfg.bak",
                    "::/nilix/gen/g0001/kernel.elf",
                    "::/nilix/fallback/kernel.elf",
                    "::/kernel.elf",
                ):
                    res = subprocess.run(
                        ["mdir", "-i", str(esp_img), expected_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode,
                        0,
                        f"expected {expected_path} inside FAT32 ESP: {res.stderr.decode()}",
                    )


if __name__ == "__main__":
    unittest.main()
