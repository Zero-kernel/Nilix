#!/usr/bin/env python3
"""Unit and parity tests for the Nilix P2 Declarative Block Registry & Lockfile Engine."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT / "scripts" / "distro",
    REPO_ROOT / "scripts" / "iso",
    REPO_ROOT / "userspace" / "rootfs",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_desktop_image  # noqa: E402
import build_glibc_image  # noqa: E402
import build_live_iso  # noqa: E402
import build_release_images  # noqa: E402
import fetch_alpine_sysroot  # noqa: E402
import registry as distro_registry  # noqa: E402
import uuid  # noqa: E402


class DistroRegistryRealRepoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = distro_registry.DistroRegistry(REPO_ROOT / "distro")

    def test_validate_all_real_registry_presets_and_counts(self) -> None:
        resolved = self.reg.validate_all()
        self.assertEqual(
            sorted(self.reg.substrates),
            ["glibc-debian-trixie", "musl-alpine-3.22", "nilix-minimal-live"],
        )
        self.assertGreaterEqual(len(self.reg.blocks), 14)
        self.assertEqual(
            sorted(resolved),
            [
                "glibc-base",
                "glibc-gnome",
                "glibc-kde",
                "glibc-wayland",
                "glibc-workstation",
                "glibc-x11",
                "musl-base",
                "musl-wayland",
                "musl-x11",
            ],
        )
        for pname, prof in resolved.items():
            self.assertIn("core.base", prof.resolved_blocks, pname)
            self.assertIn("core.nilix-suite", prof.resolved_blocks, pname)
            self.assertEqual(prof.enabled_services, ("network", "firewall"), pname)
            self.assertGreaterEqual(prof.esp_size_mb, 256, pname)
            self.assertGreater(len(prof.packages), 0, pname)

    def test_glibc_workstation_inherits_wayland_and_dev_blocks(self) -> None:
        wayland = self.reg.resolve_preset("glibc-wayland")
        ws = self.reg.resolve_preset("glibc-workstation")
        for blk in wayland.resolved_blocks:
            self.assertIn(blk, ws.resolved_blocks)
        for dev_blk in ("dev.gcc", "dev.rust", "dev.python", "dev.node", "dev.go", "dev.java"):
            self.assertIn(dev_blk, ws.resolved_blocks)
        self.assertEqual(ws.root_size_mb, 3200)
        self.assertIn("nilix.gui=1", ws.cmdline_append)

    def test_musl_presets_match_fetch_alpine_sysroot_profiles(self) -> None:
        for ed in ("base", "x11", "wayland"):
            prof = self.reg.resolve_preset(f"musl-{ed}")
            self.assertEqual(prof.packages, fetch_alpine_sysroot.PROFILES[ed])
            self.assertEqual(build_desktop_image.ROOT_SIZE_MB[ed], prof.root_size_mb)
        self.assertEqual(
            build_desktop_image.TRIM_GLOBS,
            self.reg.substrates["musl-alpine-3.22"].trim_globs,
        )
        self.assertIn('Driver "fbdev"', build_desktop_image.XORG_CONF)
        # Verify musl-wayland and glibc-wayland each hash their own installed weston.ini.
        musl_wl = self.reg.resolve_preset("musl-wayland")
        glibc_wl = self.reg.resolve_preset("glibc-wayland")
        musl_weston = {mf.target: mf for mf in musl_wl.managed_files}["/etc/xdg/weston/weston.ini"]
        glibc_weston = {mf.target: mf for mf in glibc_wl.managed_files}["/etc/xdg/weston/weston.ini"]
        self.assertEqual(
            musl_weston.sha256,
            hashlib.sha256(build_desktop_image.WESTON_INI.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(
            glibc_weston.sha256,
            hashlib.sha256(build_glibc_image.POLISHED_WESTON_INI.encode("utf-8")).hexdigest(),
        )
        self.assertNotEqual(musl_weston.sha256, glibc_weston.sha256)

    def test_glibc_record_stanza_preserves_architecture_and_size(self) -> None:
        pkgs: dict[str, dict[str, str]] = {}
        provs: dict[str, list[str]] = {}
        build_glibc_image._record_stanza(
            {
                "Package": "ca-certificates",
                "Version": "20240203",
                "Architecture": "all",
                "Size": "159232",
                "Filename": "pool/main/c/ca-certificates/ca-certificates_20240203_all.deb",
                "SHA256": "A" * 64,
            },
            pkgs,
            provs,
        )
        self.assertEqual(pkgs["ca-certificates"]["Architecture"], "all")
        self.assertEqual(pkgs["ca-certificates"]["Size"], "159232")

    def test_install_managed_files_boot_cfg_cmdline_and_kernel_policy(self) -> None:
        prof_wl = self.reg.resolve_preset("glibc-wayland")
        with tempfile.TemporaryDirectory(prefix="nilix-managed-files-") as td:
            rootfs = Path(td) / "rootfs"
            rootfs.mkdir()
            distro_registry.install_managed_files(rootfs, prof_wl)
            ff = rootfs / "usr/bin/firefox-nilix"
            self.assertTrue(ff.is_file())
            self.assertEqual(ff.stat().st_mode & 0o777, 0o755)
            self.assertEqual(ff.read_text(encoding="utf-8"), build_glibc_image.FIREFOX_NILIX_WRAPPER)

            # Seed kernel policy honoring custom confirm_mode/boot_tries/auto_rollback.
            build_release_images.seed_rolling_kernel_policy(
                rootfs,
                esp_mb=256,
                channel="stable",
                userspace_channel="bleeding",
                auto_rollback=False,
                boot_tries=2,
                confirm_mode="manual",
            )
            ktoml = (rootfs / "etc/nilix/kernel.toml").read_text(encoding="utf-8")
            self.assertIn('channel = "stable"', ktoml)
            self.assertIn('userspace_channel = "bleeding"', ktoml)
            self.assertIn("auto_rollback = false", ktoml)
            self.assertIn("boot_tries = 2", ktoml)
            self.assertIn('confirm_mode = "manual"', ktoml)

        # Boot menus must derive default entry tokens from `profile.cmdline_append`.
        root_uuid = uuid.UUID("11111111-2222-3333-4444-555555555555")
        headless_wl = distro_registry.ResolvedProfile(
            **{**prof_wl.__dict__, "cmdline_append": ()}
        )
        cfg_glibc = build_glibc_image.build_glibc_nilix_cfg(
            "wayland", "1.5.0", root_uuid, kernel_sha256="a" * 64, profile=headless_wl
        )
        self.assertNotIn("nilix.gui=1", cfg_glibc)
        self.assertIn("nilix.mode=recovery", cfg_glibc)

        prof_musl_wl = self.reg.resolve_preset("musl-wayland")
        headless_musl = distro_registry.ResolvedProfile(
            **{**prof_musl_wl.__dict__, "cmdline_append": ()}
        )
        cfg_musl = build_desktop_image.build_edition_nilix_cfg(
            "wayland", "1.5.0", root_uuid, kernel_sha256="a" * 64, profile=headless_musl
        )
        self.assertNotIn("nilix.gui=1", cfg_musl)
        self.assertIn("nilix.mode=recovery", cfg_musl)

        # `resolve_packages` honors per-profile exclusions; `build_glibc_edition` rejects mismatched suite.
        fake_pkgs = {
            "bash": {"Package": "bash", "Version": "5.2", "Depends": "nano", "Pre-Depends": "", "Provides": ""},
            "nano": {"Package": "nano", "Version": "7.2", "Depends": "", "Pre-Depends": "", "Provides": ""},
        }
        resolved = build_glibc_image.resolve_packages(
            ["bash", "nano"], fake_pkgs, {}, skip_packages=frozenset({"nano"})
        )
        self.assertEqual([p["Package"] for p in resolved], ["bash"])

        with tempfile.TemporaryDirectory(prefix="nilix-bad-suite-") as td:
            td_p = Path(td)
            efi = td_p / "BOOTX64.EFI"
            kern = td_p / "kernel.elf"
            efi.write_bytes(b"EFI")
            kern.write_bytes(b"ELF")
            with self.assertRaisesRegex(ValueError, "unsupported suite/arch override"):
                build_glibc_image.build_glibc_edition(
                    edition="base",
                    version="1.5.0",
                    out_dir=td_p / "out",
                    efi_bin=efi,
                    kernel_elf=kern,
                    userspace_dir=None,
                    build_epoch=1765843200,
                    mirror=build_glibc_image.DEFAULT_MIRROR,
                    suite="bookworm",
                    arch="amd64",
                    cache_dir=td_p / "cache",
                    rootfs_only=True,
                )

    def test_glibc_builder_uses_registry_truth(self) -> None:
        for ed in build_glibc_image.VALID_EDITIONS:
            prof = self.reg.resolve_preset(f"glibc-{ed}")
            self.assertEqual(build_glibc_image.PROFILES[ed], prof.packages)
            self.assertEqual(build_glibc_image.ROOT_SIZE_MB[ed], prof.root_size_mb)
            if ed == "base":
                self.assertEqual(prof.cmdline_append, ())
            else:
                self.assertEqual(prof.cmdline_append, ("nilix.gui=1",))
        self.assertEqual(
            build_glibc_image.SKIP_PACKAGES,
            self.reg.substrates["glibc-debian-trixie"].exclude_packages,
        )
        self.assertEqual(
            build_glibc_image.TRIM_DIRS,
            self.reg.substrates["glibc-debian-trixie"].trim_globs,
        )
        self.assertIn("backend=drm-backend.so", build_glibc_image.POLISHED_WESTON_INI)
        self.assertIn("Adwaita-dark", build_glibc_image.GTK3_DARK_SETTINGS_INI)
        self.assertIn("gfx.webrender.software", build_glibc_image.FIREFOX_NILIX_PREFS_JS)
        self.assertIn("MOZ_ENABLE_WAYLAND=1", build_glibc_image.FIREFOX_NILIX_WRAPPER)

    def test_uefi_components_match_live_iso_builder(self) -> None:
        comps = self.reg.uefi_components()
        self.assertLessEqual(len(comps), distro_registry.MAX_BOOT_COMPONENTS)
        self.assertEqual(
            comps,
            [
                ("wayland", "Wayland Desktop (Weston 14 + Foot)", True),
                ("x11", "X11 Desktop (Xorg 21 + Openbox + Tint2)", False),
                ("gcc", "C/C++ Toolchain (GCC 14 + make + git)", True),
                ("rust", "Rust Toolchain (rustc + cargo)", True),
                ("python", "Python 3 Runtime", True),
                ("node", "Node.js 20 Runtime", False),
                ("go", "Go 1.24 Toolchain", False),
                ("java", "Java 21 (OpenJDK)", False),
            ],
        )
        for flavor in build_live_iso.ISO_FLAVORS:
            cfg = build_live_iso.build_nilix_cfg(5, "", has_live_desktop=True, iso_flavor=flavor)
            for cid, summary, default_on in comps:
                expected_line = f"component {cid} {summary}" + (" [default]" if default_on else "")
                self.assertIn(expected_line, cfg, f"missing component in flavor={flavor}")

    def test_render_system_toml_roundtrip_and_seed_declarative_profile(self) -> None:
        base_prof = self.reg.resolve_preset("glibc-workstation")
        prof = base_prof.with_extra_install(("ripgrep", "systemd"))
        # Excluded substrate package `systemd` must stay filtered out of `packages`.
        self.assertIn("ripgrep", prof.packages)
        self.assertEqual(prof.package_requesters["ripgrep"], ("system.extra",))
        self.assertNotIn("systemd", prof.packages)

        with tempfile.TemporaryDirectory(prefix="nilix-reg-seed-") as td:
            td_p = Path(td)
            rootfs = td_p / "rootfs"
            rootfs.mkdir()

            lock_doc = distro_registry.seed_declarative_profile(
                rootfs,
                prof,
                build_epoch=1765843200,
                kernel_version="1.5.0-test",
                kernel_sha256="a" * 64,
                keep_generations=5,
            )

            sys_toml_path = rootfs / "etc/nilix/system.toml"
            sys_toml_text = sys_toml_path.read_text(encoding="utf-8")
            self.assertNotIn("[image]", sys_toml_text)
            self.assertIn("keep_generations = 5", sys_toml_text)
            self.assertIn('"ripgrep"', sys_toml_text)

            # Rendered `/etc/nilix/system.toml` must round-trip cleanly through `resolve_config`.
            reparsed = self.reg.resolve_config(sys_toml_path)
            self.assertEqual(reparsed.name, prof.name)
            self.assertEqual(reparsed.substrate.id, prof.substrate.id)
            self.assertEqual(reparsed.resolved_blocks, prof.resolved_blocks)
            self.assertEqual(reparsed.packages, prof.packages)
            self.assertEqual(reparsed.extra_install, prof.extra_install)
            self.assertEqual(reparsed.keep_generations, 5)

            # Lockfile SHA-256 matches exact `/etc/nilix/system.toml` bytes and `current` symlink.
            expected_sha = hashlib.sha256(sys_toml_text.encode("utf-8")).hexdigest()
            self.assertEqual(lock_doc["source_config_sha256"], expected_sha)
            self.assertEqual(lock_doc["profile_id"], "p0001")
            self.assertEqual(lock_doc["created_at"], "2025-12-16T00:00:00Z")
            self.assertTrue(lock_doc["userspace"]["snapshot"].startswith("unpinned:"))
            self.assertEqual(lock_doc["userspace"]["resolved_blocks"], list(prof.resolved_blocks))

            lock_path = rootfs / "var/lib/nilix/profiles/p0001/system.lock.json"
            self.assertTrue(lock_path.is_file())
            self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8")), lock_doc)
            snap_toml = rootfs / "var/lib/nilix/profiles/p0001/system.toml"
            self.assertTrue(snap_toml.is_file())
            self.assertEqual(snap_toml.read_text(encoding="utf-8"), sys_toml_text)
            cur_link = rootfs / "var/lib/nilix/profiles/current"
            self.assertTrue(cur_link.is_symlink())
            self.assertEqual(os.readlink(cur_link), "p0001")

            # `stage_registry_tree` installs a valid self-contained copy into `/usr/share/nilix/registry`.
            distro_registry.stage_registry_tree(rootfs)
            staged_reg = distro_registry.DistroRegistry(rootfs / "usr/share/nilix/registry")
            self.assertEqual(len(staged_reg.validate_all()), 9)

            # CLI `lock` on the installed `/etc/nilix/system.toml` hashes its exact bytes
            # (preserving `keep_generations = 5` and reflecting any edit to it).
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = distro_registry.main(
                    [
                        "lock",
                        str(sys_toml_path),
                        "--epoch",
                        "1765843200",
                        "--kernel-version",
                        "1.5.0-test",
                        "--kernel-sha256",
                        "a" * 64,
                    ]
                )
            self.assertEqual(rc, 0)
            cli_lock = json.loads(buf.getvalue())
            self.assertEqual(cli_lock["source_config_sha256"], expected_sha)

            edited_path = td_p / "edited-system.toml"
            edited_text = sys_toml_text.replace("keep_generations = 5", "keep_generations = 3")
            edited_path.write_text(edited_text, encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = distro_registry.main(["lock", str(edited_path), "--epoch", "1765843200"])
            self.assertEqual(rc2, 0)
            cli_lock_edited = json.loads(buf2.getvalue())
            self.assertEqual(
                cli_lock_edited["source_config_sha256"],
                hashlib.sha256(edited_text.encode("utf-8")).hexdigest(),
            )
            self.assertNotEqual(cli_lock_edited["source_config_sha256"], expected_sha)

    def test_portable_render_omits_keep_generations(self) -> None:
        prof = self.reg.resolve_preset("glibc-base")
        text = distro_registry.render_system_toml(prof, keep_generations=None)
        self.assertNotIn("keep_generations =", text)
        self.assertNotIn("[image]", text)

    def test_cli_subcommands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = distro_registry.main(["validate"])
        self.assertEqual(rc, 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(len(summary["presets"]), 9)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = distro_registry.main(["resolve", "musl-wayland"])
        self.assertEqual(rc, 0)
        resolved = json.loads(buf.getvalue())
        self.assertEqual(resolved["substrate"], "musl-alpine-3.22")
        self.assertEqual(resolved["cmdline_append"], ["nilix.gui=1"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = distro_registry.main(["lock", "glibc-base", "--epoch", "1765843200"])
        self.assertEqual(rc, 0)
        lock = json.loads(buf.getvalue())
        self.assertEqual(lock["profile_id"], "p0001")
        self.assertEqual(lock["userspace"]["substrate"], "glibc-debian-trixie")


class DistroRegistrySandboxTests(unittest.TestCase):
    """Tests operating on an isolated temporary copy of `distro/`."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="nilix-distro-sandbox-")
        self.distro_dir = Path(self._td.name) / "distro"
        shutil.copytree(REPO_ROOT / "distro", self.distro_dir)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write(self, rel: str, content: str) -> Path:
        p = self.distro_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_extends_deep_merge_reenable_exclude_and_auto_sizing(self) -> None:
        self._write(
            "presets/custom-parent.toml",
            """schema_version = 1
[meta]
name = "custom-parent"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["core.base", "core.nilix-suite", "toolkit.rescue"]
disable = ["toolkit.rescue"]
[packages]
extra_install = ["jq"]
exclude = ["nano"]
[system]
hostname = "parent-host"
[system.network]
mode = "dhcp"
dns = ["1.1.1.1"]
""",
        )
        child_path = self._write(
            "presets/custom-child.toml",
            """schema_version = 1
[meta]
name = "custom-child"
extends = "presets/custom-parent.toml"
[blocks]
enable = ["toolkit.rescue"]
[image]
root_size_mb = "auto"
[system.network]
interface = "eth0"
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        prof = reg.resolve_config(child_path)
        self.assertIn("toolkit.rescue", prof.resolved_blocks)
        self.assertIn("jq", prof.packages)
        self.assertNotIn("nano", prof.packages)
        self.assertIn("nano", prof.profile_exclude)
        self.assertEqual(prof.system_section["hostname"], "parent-host")
        self.assertEqual(prof.system_section["network"]["mode"], "dhcp")
        self.assertEqual(prof.system_section["network"]["interface"], "eth0")
        self.assertGreaterEqual(prof.root_size_mb, distro_registry.MIN_ROOT_MB)

        # Round-trip rendered TOML preserves [packages].exclude and nested [system.network].
        rendered = distro_registry.render_system_toml(prof, keep_generations=4)
        rt_path = self._write("presets/roundtrip.toml", rendered)
        rt = reg.resolve_config(rt_path)
        self.assertEqual(rt.packages, prof.packages)
        self.assertEqual(rt.profile_exclude, prof.profile_exclude)
        self.assertEqual(rt.system_section, prof.system_section)

    def test_recommends_skips_conflicting_or_incompatible_recommendations(self) -> None:
        self._write(
            "blocks/app.alpha.toml",
            """schema_version = 1
[block]
id = "app.alpha"
category = "app"
summary = "Alpha app"
[compatibility]
substrates = ["glibc-debian-trixie"]
min_kernel_abi = 14
requires = ["core.base"]
recommends = ["desktop.kde", "app.future", "toolkit.rescue"]
conflicts = []
""",
        )
        self._write(
            "blocks/app.future.toml",
            """schema_version = 1
[block]
id = "app.future"
category = "app"
summary = "Future ABI app"
[compatibility]
substrates = ["glibc-debian-trixie"]
min_kernel_abi = 99
requires = ["core.base"]
""",
        )
        cfg = self._write(
            "presets/rec-test.toml",
            """schema_version = 1
[meta]
name = "rec-test"
[userspace]
substrate = "glibc-debian-trixie"
recommends = true
[blocks]
enable = ["desktop.gnome", "app.alpha"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        prof = reg.resolve_config(cfg, kernel_abi_level=14)
        self.assertIn("desktop.gnome", prof.resolved_blocks)
        self.assertIn("toolkit.rescue", prof.resolved_blocks)
        # desktop.kde conflicts with explicit desktop.gnome; app.future exceeds ABI 14.
        self.assertNotIn("desktop.kde", prof.resolved_blocks)
        self.assertNotIn("app.future", prof.resolved_blocks)

        # Explicit disable of a recommended block must survive render_system_toml round-trip.
        cfg_dis = self._write(
            "presets/rec-disable.toml",
            """schema_version = 1
[meta]
name = "rec-disable"
[userspace]
substrate = "glibc-debian-trixie"
recommends = true
[blocks]
enable = ["app.alpha"]
disable = ["toolkit.rescue"]
""",
        )
        prof_dis = reg.resolve_config(cfg_dis, kernel_abi_level=14)
        self.assertNotIn("toolkit.rescue", prof_dis.resolved_blocks)
        self.assertEqual(prof_dis.disabled_blocks, ("toolkit.rescue",))
        prof_dis_extra = prof_dis.with_extra_install(("jq",))
        self.assertEqual(prof_dis_extra.disabled_blocks, ("toolkit.rescue",))
        rendered_dis = distro_registry.render_system_toml(prof_dis_extra, keep_generations=5)
        rt_dis_path = self._write("presets/rec-disable-rt.toml", rendered_dis)
        rt_dis = reg.resolve_config(rt_dis_path, kernel_abi_level=14)
        self.assertNotIn("toolkit.rescue", rt_dis.resolved_blocks)
        self.assertEqual(rt_dis.disabled_blocks, ("toolkit.rescue",))

    def test_rejects_conflicting_blocks(self) -> None:
        cfg = self._write(
            "presets/bad-conflict.toml",
            """schema_version = 1
[meta]
name = "bad-conflict"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["desktop.gnome", "desktop.kde"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "conflicting blocks"):
            reg.resolve_config(cfg)

    def test_rejects_substrate_mismatch(self) -> None:
        cfg = self._write(
            "presets/bad-sub.toml",
            """schema_version = 1
[meta]
name = "bad-sub"
[userspace]
substrate = "musl-alpine-3.22"
[blocks]
enable = ["core.base", "desktop.gnome"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "does not support substrate"):
            reg.resolve_config(cfg)

    def test_rejects_min_kernel_abi_violation(self) -> None:
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "min_kernel_abi"):
            reg.resolve_preset("glibc-gnome", kernel_abi_level=10)

    def test_rejects_disabling_required_block(self) -> None:
        cfg = self._write(
            "presets/bad-disable.toml",
            """schema_version = 1
[meta]
name = "bad-disable"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["display.wayland"]
disable = ["core.base"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "disabled but required"):
            reg.resolve_config(cfg)

    def test_rejects_cyclic_requires(self) -> None:
        self._write(
            "blocks/app.cyca.toml",
            """schema_version = 1
[block]
id = "app.cyca"
category = "app"
summary = "Cycle A"
[compatibility]
substrates = ["glibc-debian-trixie"]
requires = ["app.cycb"]
""",
        )
        self._write(
            "blocks/app.cycb.toml",
            """schema_version = 1
[block]
id = "app.cycb"
category = "app"
summary = "Cycle B"
[compatibility]
substrates = ["glibc-debian-trixie"]
requires = ["app.cyca"]
""",
        )
        with self.assertRaisesRegex(ValueError, "cyclic block requires"):
            distro_registry.DistroRegistry(self.distro_dir)

    def test_rejects_cyclic_and_escaping_extends(self) -> None:
        a = self._write(
            "presets/cyc-a.toml",
            """schema_version = 1
[meta]
name = "cyc-a"
extends = "presets/cyc-b.toml"
""",
        )
        self._write(
            "presets/cyc-b.toml",
            """schema_version = 1
[meta]
name = "cyc-b"
extends = "presets/cyc-a.toml"
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "cyclic extends"):
            reg.resolve_config(a)

        esc = self._write(
            "presets/esc.toml",
            """schema_version = 1
[meta]
name = "esc"
extends = "../outside.toml"
""",
        )
        with self.assertRaisesRegex(ValueError, "escapes distro dir"):
            reg.resolve_config(esc)

    def test_rejects_overlay_traversal_and_symlink_escape(self) -> None:
        outside = Path(self._td.name) / "secret.txt"
        outside.write_text("secret", encoding="utf-8")
        sym = self.distro_dir / "overlays" / "escape-link.txt"
        os.symlink(outside, sym)

        self._write(
            "blocks/app.badoverlay.toml",
            """schema_version = 1
[block]
id = "app.badoverlay"
category = "app"
summary = "Bad overlay"
[compatibility]
substrates = ["glibc-debian-trixie"]
[[files]]
source = "overlays/escape-link.txt"
target = "/etc/secret"
mode = "0644"
""",
        )
        with self.assertRaisesRegex(ValueError, "escapes overlays"):
            distro_registry.DistroRegistry(self.distro_dir)

    def test_rejects_duplicate_managed_file_target_across_blocks(self) -> None:
        self._write("overlays/app.dup/a.conf", "a\n")
        self._write(
            "blocks/app.dup.toml",
            """schema_version = 1
[block]
id = "app.dup"
category = "app"
summary = "Duplicate target"
[compatibility]
substrates = ["glibc-debian-trixie"]
[[files]]
source = "overlays/app.dup/a.conf"
target = "/etc/X11/xorg.conf"
mode = "0644"
""",
        )
        cfg = self._write(
            "presets/dup-target.toml",
            """schema_version = 1
[meta]
name = "dup-target"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["display.x11", "app.dup"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "conflicting managed file target"):
            reg.resolve_config(cfg)

    def test_rejects_uefi_component_overflow_and_duplicates(self) -> None:
        # Real registry has 8 components; adding 5 more exceeds MAX_BOOT_COMPONENTS=12.
        for i in range(5):
            self._write(
                f"blocks/app.extra{i}.toml",
                f"""schema_version = 1
[block]
id = "app.extra{i}"
category = "app"
summary = "Extra {i}"
uefi_component_id = "extra{i}"
[compatibility]
substrates = ["glibc-debian-trixie"]
""",
            )
        with self.assertRaisesRegex(ValueError, "MAX_BOOT_COMPONENTS"):
            distro_registry.DistroRegistry(self.distro_dir)

    def test_rejects_cmdline_budget_overflow_and_pin_conflict(self) -> None:
        self._write(
            "blocks/app.longcmd.toml",
            f"""schema_version = 1
[block]
id = "app.longcmd"
category = "app"
summary = "Long cmdline"
[compatibility]
substrates = ["glibc-debian-trixie"]
[boot]
cmdline_append = ["{'x' * 120}"]
""",
        )
        cfg = self._write(
            "presets/longcmd.toml",
            """schema_version = 1
[meta]
name = "longcmd"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["core.base", "app.longcmd"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "256-byte BootInfo budget"):
            reg.resolve_config(cfg)

        self._write(
            "blocks/app.pina.toml",
            """schema_version = 1
[block]
id = "app.pina"
category = "app"
summary = "Pin A"
[compatibility]
substrates = ["glibc-debian-trixie"]
[packages."glibc-debian-trixie"]
install = ["curl"]
pin = { curl = "8.0.0" }
""",
        )
        self._write(
            "blocks/app.pinb.toml",
            """schema_version = 1
[block]
id = "app.pinb"
category = "app"
summary = "Pin B"
[compatibility]
substrates = ["glibc-debian-trixie"]
[packages."glibc-debian-trixie"]
install = ["curl"]
pin = { curl = "8.1.0" }
""",
        )
        pin_cfg = self._write(
            "presets/pin-conflict.toml",
            """schema_version = 1
[meta]
name = "pin-conflict"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["app.pina", "app.pinb"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "conflicting version pins"):
            reg.resolve_config(pin_cfg)

        # Single pinned block: `build_lockfile` must enforce pin version against resolved_packages.
        pin_ok_cfg = self._write(
            "presets/pin-single.toml",
            """schema_version = 1
[meta]
name = "pin-single"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["app.pina"]
""",
        )
        pin_prof = reg.resolve_config(pin_ok_cfg)
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            distro_registry.build_lockfile(
                pin_prof,
                resolved_packages=[{"name": "curl", "version": "8.1.0", "arch": "amd64"}],
            )
        with self.assertRaisesRegex(ValueError, "missing from resolved packages"):
            distro_registry.build_lockfile(
                pin_prof,
                resolved_packages=[{"name": "bash", "version": "5.2", "arch": "amd64"}],
            )
        good_lock = distro_registry.build_lockfile(
            pin_prof,
            resolved_packages=[{"name": "curl", "version": "8.0.0", "arch": "amd64"}],
        )
        self.assertEqual(good_lock["userspace"]["packages"][0]["version"], "8.0.0")

    def test_rejects_bool_as_int_bad_profile_id_and_unsafe_trim_globs(self) -> None:
        bad_bool = self._write(
            "presets/bad-bool.toml",
            """schema_version = true
[meta]
name = "bad-bool"
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        with self.assertRaisesRegex(ValueError, "schema_version"):
            reg.resolve_config(bad_bool)

        bad_tries = self._write(
            "presets/bad-tries.toml",
            """schema_version = 1
[meta]
name = "bad-tries"
[kernel]
boot_tries = true
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["core.base"]
""",
        )
        with self.assertRaisesRegex(ValueError, "boot_tries"):
            reg.resolve_config(bad_tries)

        bad_section = self._write(
            "presets/bad-section.toml",
            """schema_version = 1
kernel = "rolling"
[meta]
name = "bad-section"
""",
        )
        with self.assertRaisesRegex(ValueError, "must be a TOML table"):
            reg.resolve_config(bad_section)

        prof = reg.resolve_preset("glibc-base")
        with self.assertRaisesRegex(ValueError, "invalid profile_id"):
            distro_registry.build_lockfile(prof, profile_id="../escape")
        with self.assertRaisesRegex(ValueError, "keep_generations"):
            distro_registry.render_system_toml(prof, keep_generations=True)  # type: ignore[arg-type]

        # Unsafe trim_globs rejected during substrate load.
        sub_path = self.distro_dir / "substrates" / "musl-alpine-3.22.toml"
        sub_path.write_text(
            sub_path.read_text(encoding="utf-8").replace(
                '"usr/share/doc"', '"../etc/passwd"'
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "trim_globs"):
            distro_registry.DistroRegistry(self.distro_dir)

    def test_create_only_preserves_existing_file_and_musl_exclusion_guards(self) -> None:
        self._write("overlays/app.co/hostname", "default-host\n")
        self._write(
            "blocks/app.co.toml",
            """schema_version = 1
[block]
id = "app.co"
category = "app"
summary = "Create-only test"
[compatibility]
substrates = ["musl-alpine-3.22"]
[[files]]
source = "overlays/app.co/hostname"
target = "/etc/hostname"
mode = "0644"
strategy = "create-only"
""",
        )
        cfg = self._write(
            "presets/co-test.toml",
            """schema_version = 1
[meta]
name = "co-test"
[userspace]
substrate = "musl-alpine-3.22"
[blocks]
enable = ["core.base", "app.co"]
[packages]
exclude = ["apk-tools"]
""",
        )
        reg = distro_registry.DistroRegistry(self.distro_dir)
        prof = reg.resolve_config(cfg)
        with tempfile.TemporaryDirectory(prefix="nilix-co-test-") as td:
            rootfs = Path(td) / "rootfs"
            (rootfs / "etc").mkdir(parents=True)
            (rootfs / "etc/hostname").write_text("custom-host\n", encoding="utf-8")
            distro_registry.install_managed_files(rootfs, prof)
            self.assertEqual((rootfs / "etc/hostname").read_text(encoding="utf-8"), "custom-host\n")

            # Missing file IS created by create-only.
            (rootfs / "etc/hostname").unlink()
            distro_registry.install_managed_files(rootfs, prof)
            self.assertEqual((rootfs / "etc/hostname").read_text(encoding="utf-8"), "default-host\n")

        # Mandatory musl bootstrap package exclusion rejected.
        with self.assertRaisesRegex(ValueError, "mandatory musl bootstrap"):
            build_desktop_image.validate_musl_exclusions(prof)

        # Transitive excluded dependency rejected.
        cfg_trans = self._write(
            "presets/trans-excl.toml",
            """schema_version = 1
[meta]
name = "trans-excl"
[userspace]
substrate = "musl-alpine-3.22"
[blocks]
enable = ["core.base"]
[packages]
exclude = ["libssl3"]
""",
        )
        prof_trans = reg.resolve_config(cfg_trans)
        with self.assertRaisesRegex(ValueError, "pulled in as Alpine dependencies"):
            build_desktop_image.validate_musl_exclusions(
                prof_trans, [{"P": "libssl3", "V": "3.5.0"}]
            )

        # APKINDEX snapshot reads `APKINDEX-{repo}.tar.gz` directly under cache_dir.
        with tempfile.TemporaryDirectory(prefix="nilix-apk-idx-") as td:
            cache_dir = Path(td)
            (cache_dir / "APKINDEX-main.tar.gz").write_bytes(b"main-idx")
            (cache_dir / "APKINDEX-community.tar.gz").write_bytes(b"comm-idx")
            snap = build_desktop_image._compute_apk_index_snapshot(cache_dir)
            self.assertTrue(snap.startswith("unpinned:sha256:"), snap)
            self.assertEqual(len(snap.split(":")[-1]), 64)

        # Unsupported UEFI installer component IDs are rejected by build_live_iso.
        with self.assertRaisesRegex(ValueError, "unsupported by nilix-install"):
            build_live_iso.validate_uefi_components([("rescue", "Rescue Toolkit", False)])

        # Disabling `desktop.apps` on glibc-workstation selects minimal weston.ini without Firefox launcher.
        ws_no_apps = self._write(
            "presets/ws-no-apps.toml",
            """schema_version = 1
[meta]
name = "ws-no-apps"
extends = "presets/glibc-workstation.toml"
[blocks]
disable = ["desktop.apps"]
""",
        )
        prof_no_apps = reg.resolve_config(ws_no_apps)
        weston_mf = {mf.target: mf for mf in prof_no_apps.managed_files}["/etc/xdg/weston/weston.ini"]
        self.assertTrue(weston_mf.source.endswith("weston-minimal.ini"))
        weston_text = weston_mf.source_abs.read_text(encoding="utf-8")
        self.assertIn("/usr/bin/foot", weston_text)
        self.assertNotIn("/usr/bin/firefox-nilix", weston_text)
        self.assertNotIn("/usr/bin/pcmanfm", weston_text)
        lock_no_apps = distro_registry.build_lockfile(prof_no_apps)
        lock_weston = {
            f["target"]: f for f in lock_no_apps["userspace"]["managed_files"]
        }["/etc/xdg/weston/weston.ini"]
        self.assertEqual(lock_weston["sha256"], weston_mf.sha256)

    def test_glibc_dpkg_database_and_block_aware_boot_scripts(self) -> None:
        import gzip
        import io
        import tarfile
        import uuid

        iso_dir = str(REPO_ROOT / "scripts/iso")
        if iso_dir not in sys.path:
            sys.path.insert(0, iso_dir)
        import build_desktop_image
        import build_glibc_image

        # 1. Verify core.base includes apt/dpkg/keyring/perl-base/debconf for glibc so
        #    `nilixctl block add` has a complete Debian package configuration backend.
        glibc_base = build_glibc_image.DISTRO_REGISTRY.resolve_preset("glibc-base")
        for req_pkg in ("apt", "dpkg", "debian-archive-keyring", "gpgv", "perl-base", "debconf"):
            self.assertIn(req_pkg, glibc_base.packages)
        self.assertNotIn("debconf", glibc_base.excluded_packages)
        self.assertNotIn("perl-base", glibc_base.excluded_packages)

        # 2. Build a synthetic `.deb` ar archive with `control.tar.gz` and `data.tar.gz`,
        #    extract it, initialize `/var/lib/dpkg` and `/etc/apt`, and verify status/lists.
        def _ar_entry(name: str, data: bytes) -> bytes:
            hdr = (
                f"{name:<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}{len(data):<10}`\n"
            ).encode("ascii")
            return hdr + data + (b"\n" if len(data) % 2 == 1 else b"")

        with tempfile.TemporaryDirectory(prefix="nilix-dpkg-init-") as td_s:
            td = Path(td_s)
            rootfs = td / "rootfs"
            (rootfs / "usr/bin").mkdir(parents=True)
            (rootfs / "usr/lib").mkdir(parents=True)
            os.symlink("usr/bin", rootfs / "bin")
            os.symlink("usr/lib", rootfs / "lib")

            ctrl_buf = io.BytesIO()
            with tarfile.open(fileobj=ctrl_buf, mode="w:gz") as ctf:
                ctrl_bytes = (
                    b"Package: sample-tool\n"
                    b"Version: 1.2.3-1\n"
                    b"Architecture: amd64\n"
                    b"Depends: libc6 (>= 2.38), adduser, debconf (>= 0.5) | debconf-2.0, systemd | udev (>= 149)\n"
                    b"Maintainer: Test <test@nilix.local>\n"
                    b"Description: Sample tool\n"
                    b" Multi-line description.\n"
                )
                ti = tarfile.TarInfo("./control")
                ti.size = len(ctrl_bytes)
                ctf.addfile(ti, io.BytesIO(ctrl_bytes))
                cf_bytes = b"/etc/sample.conf\n"
                ci = tarfile.TarInfo("./conffiles")
                ci.size = len(cf_bytes)
                ctf.addfile(ci, io.BytesIO(cf_bytes))

            data_buf = io.BytesIO()
            with tarfile.open(fileobj=data_buf, mode="w:gz") as dtf:
                bin_bytes = b"#!/bin/sh\necho hi\n"
                bi = tarfile.TarInfo("./usr/bin/sample-tool")
                bi.size = len(bin_bytes)
                bi.mode = 0o755
                dtf.addfile(bi, io.BytesIO(bin_bytes))
                etc_bytes = b"key=value\n"
                ei = tarfile.TarInfo("./etc/sample.conf")
                ei.size = len(etc_bytes)
                ei.mode = 0o644
                dtf.addfile(ei, io.BytesIO(etc_bytes))

            deb_path = td / "sample-tool_1.2.3-1_amd64.deb"
            deb_path.write_bytes(
                b"!<arch>\n"
                + _ar_entry("debian-binary", b"2.0\n")
                + _ar_entry("control.tar.gz", ctrl_buf.getvalue())
                + _ar_entry("data.tar.gz", data_buf.getvalue())
            )
            rec = build_glibc_image.extract_deb_into_rootfs(deb_path, rootfs)
            libc_rec = {
                "meta": {"Package": "libc6", "Version": "2.41-1", "Architecture": "amd64"},
                "control": "",
                "conffiles": "",
                "md5sums": "",
                "files": ["/."],
            }
            count = build_glibc_image.initialize_dpkg_database(
                rootfs,
                [rec, libc_rec],
                mirror="https://deb.debian.org/debian",
                suite="trixie",
                arch="amd64",
                skip_packages=glibc_base.excluded_packages,
                root_packages=frozenset({"libc6"}),
            )
            # 2 extracted packages + 1 held `nilix-init-compat` provider.
            self.assertEqual(count, 3)
            status_txt = (rootfs / "var/lib/dpkg/status").read_text(encoding="utf-8")
            self.assertIn("Package: sample-tool\nStatus: install ok installed", status_txt)
            self.assertIn("Depends: libc6 (>= 2.38)\n", status_txt)
            self.assertNotIn("debconf-2.0", status_txt)
            self.assertNotIn("debconf", status_txt)
            self.assertNotIn("adduser", status_txt)
            self.assertIn("Package: nilix-init-compat\nStatus: hold ok installed", status_txt)
            self.assertIn("udev (= 257.99-nilix1)", status_txt)
            self.assertIn("Conffiles:\n /etc/sample.conf ", status_txt)
            compat_list = (
                rootfs / "var/lib/dpkg/info/nilix-init-compat.list"
            ).read_text(encoding="utf-8")
            for helper in (
                "usr/sbin/policy-rc.d",
                "usr/sbin/update-rc.d",
                "usr/sbin/invoke-rc.d",
                "usr/sbin/service",
                "usr/bin/deb-systemd-helper",
                "usr/bin/deb-systemd-invoke",
            ):
                hp = rootfs / helper
                self.assertTrue(hp.is_file(), helper)
                self.assertEqual(hp.stat().st_mode & 0o777, 0o755, helper)
                self.assertIn("/" + helper, compat_list)

            # Verify `gui_confirm_grace_secs` propagates through kernel policy seeding.
            import build_release_images

            build_release_images.seed_rolling_kernel_policy(
                rootfs,
                esp_mb=256,
                gui_confirm_grace_secs=45,
            )
            ktoml_txt = (rootfs / "etc/nilix/kernel.toml").read_text(encoding="utf-8")
            self.assertIn("gui_confirm_grace_secs = 45", ktoml_txt)
            ext_txt = (rootfs / "var/lib/apt/extended_states").read_text(encoding="utf-8")
            self.assertIn("Package: sample-tool\nArchitecture: amd64\nAuto-Installed: 1", ext_txt)
            list_txt = (rootfs / "var/lib/dpkg/info/sample-tool.list").read_text(encoding="utf-8")
            self.assertIn("/usr/bin/sample-tool", list_txt)
            sources_txt = (rootfs / "etc/apt/sources.list").read_text(encoding="utf-8")
            self.assertIn("https://deb.debian.org/debian trixie main", sources_txt)
            self.assertTrue((rootfs / "etc/apt/apt.conf.d/99-nilix.conf").is_file())
            self.assertTrue((rootfs / "etc/apt/preferences.d/99-nilix-init.pref").is_file())

            # 3. Verify BOTH `glibc-base` and `musl-base` ship block-aware `boot-script.sh`
            #    that dispatches via `/etc/nilix/display-launcher` when `nilix.gui=1` is enabled.
            build_glibc_image._configure_glibc_rootfs(
                rootfs,
                "base",
                "1.6.0-test",
                "trixie",
                uuid.UUID("11111111-2222-3333-4444-555555555555"),
                uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
                [],
                skip_glib_schemas=True,
                profile=glibc_base,
            )
            glibc_boot = (rootfs / "etc/nilix/boot-script.sh").read_text(encoding="utf-8")
            self.assertIn("nilix.gui=1", glibc_boot)
            self.assertIn("/etc/nilix/display-launcher", glibc_boot)
            self.assertEqual((rootfs / "etc/nilix/display-launcher").read_text(encoding="utf-8"), "")
            self.assertIn("_apt:", (rootfs / "etc/passwd").read_text(encoding="utf-8"))

            musl_root = td / "musl-rootfs"
            musl_dist = td / "dist"
            (musl_dist / "sbin").mkdir(parents=True)
            (musl_dist / "usr/bin").mkdir(parents=True)
            for rel in (
                "sbin/nilix-init",
                "sbin/nilix-net",
                "sbin/nilix-install",
                "usr/bin/nilixctl",
                "usr/bin/nilix-sh",
                "usr/bin/nilix-run",
            ):
                (musl_dist / rel).write_bytes(b"#!/bin/sh\n")
            fake_efi = td / "BOOTX64.EFI"
            fake_kern = td / "kernel.elf"
            fake_efi.write_bytes(b"efi")
            fake_kern.write_bytes(b"kern")
            musl_base = build_desktop_image.DISTRO_REGISTRY.resolve_preset("musl-base")
            build_desktop_image.configure_edition_rootfs(
                musl_root,
                "base",
                "1.6.0-test",
                musl_dist,
                fake_efi,
                fake_kern,
                uuid.UUID("11111111-2222-3333-4444-555555555555"),
                uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
                profile=musl_base,
            )
            musl_boot = (musl_root / "etc/nilix/boot-script.sh").read_text(encoding="utf-8")
            self.assertIn("nilix.gui=1", musl_boot)
            self.assertIn("/etc/nilix/display-launcher", musl_boot)
            self.assertEqual((musl_root / "etc/nilix/display-launcher").read_text(encoding="utf-8"), "")

        # 4. Verify display blocks ship their launcher scripts in managed_files for both substrates.
        for preset_name, launcher in (
            ("musl-wayland", "/usr/bin/start-weston-nilix"),
            ("glibc-wayland", "/usr/bin/start-weston-nilix"),
            ("musl-x11", "/usr/bin/startx-nilix"),
            ("glibc-x11", "/usr/bin/startx-nilix"),
            ("glibc-gnome", "/usr/bin/start-gnome-nilix"),
            ("glibc-kde", "/usr/bin/start-kde-nilix"),
        ):
            prof = build_glibc_image.DISTRO_REGISTRY.resolve_preset(preset_name)
            targets = {mf.target: mf for mf in prof.managed_files}
            self.assertIn(launcher, targets, f"{preset_name} missing launcher {launcher}")
            self.assertEqual(targets[launcher].mode, "0755")

    def test_profile_packages_pin_extends_lock_and_roundtrip(self) -> None:
        reg = distro_registry.DistroRegistry()
        with tempfile.TemporaryDirectory(prefix="nilix-pin-roundtrip-") as td_str:
            td = Path(td_str)
            parent_cfg = td / "parent.toml"
            parent_cfg.write_text(
                """schema_version = 1
[meta]
name = "glibc-pinned"
[userspace]
substrate = "glibc-debian-trixie"
[blocks]
enable = ["core.base", "core.nilix-suite", "toolkit.rescue"]
disable = []
[packages]
extra_install = ["jq"]
exclude = []
[packages.pin]
curl = "8.0.0"
jq = "1.7-1"
[system]
hostname = "pinned-host"
""",
                encoding="utf-8",
            )
            prof = reg.resolve_config(parent_cfg)
            self.assertEqual(prof.profile_pins, {"curl": "8.0.0", "jq": "1.7-1"})
            self.assertEqual(prof.package_pins["curl"], "8.0.0")
            self.assertEqual(prof.package_pins["jq"], "1.7-1")

            # Offline lockfile records pinned versions & pinned_version field.
            lock_doc = distro_registry.build_lockfile(prof, source_config_bytes=parent_cfg.read_bytes())
            by_name = {p["name"]: p for p in lock_doc["userspace"]["packages"]}
            self.assertEqual(by_name["curl"]["version"], "8.0.0")
            self.assertEqual(by_name["curl"]["pinned_version"], "8.0.0")
            self.assertEqual(by_name["jq"]["version"], "1.7-1")

            # `with_extra_install` & `render_system_toml` preserve `[packages.pin]`.
            prof2 = prof.with_extra_install(["htop"])
            self.assertEqual(prof2.profile_pins, {"curl": "8.0.0", "jq": "1.7-1"})
            rendered = distro_registry.render_system_toml(prof2)
            self.assertIn("[packages.pin]", rendered)
            self.assertIn('curl = "8.0.0"', rendered)
            self.assertIn('jq = "1.7-1"', rendered)
            rt_cfg = td / "roundtrip.toml"
            rt_cfg.write_text(rendered, encoding="utf-8")
            prof_rt = reg.resolve_config(rt_cfg)
            self.assertEqual(prof_rt.profile_pins, {"curl": "8.0.0", "jq": "1.7-1"})
            self.assertEqual(prof_rt.package_pins["curl"], "8.0.0")

            # APK world seeding writes `name=version` for pinned roots and bare names for unpinned roots.
            self.assertEqual(
                build_desktop_image.format_apk_world_entries(
                    ["busybox", "apk-tools", "musl"],
                    {"busybox": "1.37.0-r19"},
                ),
                ["apk-tools", "busybox=1.37.0-r19", "musl"],
            )

    def test_configure_pam_common_renders_debian_templates_and_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as td_raw:
            rootfs = Path(td_raw)
            (rootfs / "usr/share/pam").mkdir(parents=True)
            (rootfs / "usr/share/pam-configs").mkdir(parents=True)
            (rootfs / "etc/pam.d").mkdir(parents=True)

            templates = {
                "common-auth": (
                    "# common-auth\n"
                    "$auth_primary\n"
                    "auth\trequisite\t\t\tpam_deny.so\n"
                    "auth\trequired\t\t\tpam_permit.so\n"
                    "$auth_additional\n"
                ),
                "common-account": (
                    "# common-account\n"
                    "$account_primary\n"
                    "account\trequisite\t\t\tpam_deny.so\n"
                    "account\trequired\t\t\tpam_permit.so\n"
                    "$account_additional\n"
                ),
                "common-password": (
                    "# common-password\n"
                    "$password_primary\n"
                    "password\trequisite\t\t\tpam_deny.so\n"
                    "password\trequired\t\t\tpam_permit.so\n"
                    "$password_additional\n"
                ),
                "common-session": (
                    "# common-session\n"
                    "$session_primary\n"
                    "session\trequisite\t\t\tpam_deny.so\n"
                    "session\trequired\t\t\tpam_permit.so\n"
                    "$session_additional\n"
                ),
                "common-session-noninteractive": (
                    "# common-session-noninteractive\n"
                    "$session_nonint_primary\n"
                    "session\trequisite\t\t\tpam_deny.so\n"
                    "session\trequired\t\t\tpam_permit.so\n"
                    "$session_nonint_additional\n"
                ),
            }
            for name, content in templates.items():
                (rootfs / "usr/share/pam" / name).write_text(content, encoding="utf-8")

            (rootfs / "usr/share/pam-configs/unix").write_text(
                "Name: Unix authentication\n"
                "Default: yes\n"
                "Priority: 256\n"
                "Auth-Type: Primary\n"
                "Auth:\n"
                "\t[success=end default=ignore]\tpam_unix.so nullok try_first_pass\n"
                "Auth-Initial:\n"
                "\t[success=end default=ignore]\tpam_unix.so nullok\n"
                "Account-Type: Primary\n"
                "Account:\n"
                "\t[success=end new_authtok_reqd=done default=ignore]\tpam_unix.so\n"
                "Account-Initial:\n"
                "\t[success=end new_authtok_reqd=done default=ignore]\tpam_unix.so\n"
                "Session-Type: Additional\n"
                "Session:\n"
                "\trequired\tpam_unix.so\n"
                "Password-Type: Primary\n"
                "Password:\n"
                "\t[success=end default=ignore]\tpam_unix.so obscure use_authtok try_first_pass yescrypt\n"
                "Password-Initial:\n"
                "\t[success=end default=ignore]\tpam_unix.so obscure yescrypt\n",
                encoding="utf-8",
            )
            (rootfs / "usr/share/pam-configs/systemd").write_text(
                "Name: Register user sessions in systemd\n"
                "Default: yes\n"
                "Priority: 0\n"
                "Session-Interactive-Only: yes\n"
                "Session-Type: Additional\n"
                "Session:\n"
                "\toptional\tpam_systemd.so\n",
                encoding="utf-8",
            )
            (rootfs / "usr/share/pam-configs/mkhomedir").write_text(
                "Name: Create home directory on login\n"
                "Default: no\n"
                "Priority: 0\n"
                "Session-Interactive-Only: yes\n"
                "Session-Type: Additional\n"
                "Session:\n"
                "\toptional\tpam_mkhomedir.so umask=0027\n",
                encoding="utf-8",
            )
            (rootfs / "usr/share/pam-configs/capability").write_text(
                "Name: Inheritable Capabilities Management\n"
                "Default: yes\n"
                "Priority: 0\n"
                "Auth-Type: Additional\n"
                "Auth-Final:\n"
                "\toptional\tpam_cap.so\n",
                encoding="utf-8",
            )

            build_glibc_image._configure_pam_common(rootfs)

            for name in templates:
                out_path = rootfs / "etc/pam.d" / name
                self.assertTrue(out_path.is_file(), name)
                self.assertEqual(out_path.stat().st_mode & 0o777, 0o644, name)
                body = out_path.read_text(encoding="utf-8")
                self.assertNotIn("$", body, f"unexpanded placeholder in {name}")
                self.assertNotIn("=end", body, f"unexpanded =end jump in {name}")

            auth_txt = (rootfs / "etc/pam.d/common-auth").read_text(encoding="utf-8")
            self.assertIn("auth\t[success=1 default=ignore]\tpam_unix.so nullok", auth_txt)
            self.assertIn("auth\toptional\tpam_cap.so", auth_txt)

            acct_txt = (rootfs / "etc/pam.d/common-account").read_text(encoding="utf-8")
            self.assertIn(
                "account\t[success=1 new_authtok_reqd=done default=ignore]\tpam_unix.so",
                acct_txt,
            )

            pwd_txt = (rootfs / "etc/pam.d/common-password").read_text(encoding="utf-8")
            self.assertIn("password\t[success=1 default=ignore]\tpam_unix.so obscure yescrypt", pwd_txt)

            sess_txt = (rootfs / "etc/pam.d/common-session").read_text(encoding="utf-8")
            self.assertIn("session\t[default=1]\t\t\tpam_permit.so", sess_txt)
            self.assertIn("session\trequired\tpam_unix.so", sess_txt)
            self.assertIn("session\toptional\tpam_systemd.so", sess_txt)
            self.assertNotIn("pam_mkhomedir.so", sess_txt)

            nonint_txt = (rootfs / "etc/pam.d/common-session-noninteractive").read_text(
                encoding="utf-8"
            )
            self.assertIn("session\t[default=1]\t\t\tpam_permit.so", nonint_txt)
            self.assertIn("session\trequired\tpam_unix.so", nonint_txt)
            self.assertNotIn("pam_systemd.so", nonint_txt)

            # Pre-existing custom `/etc/pam.d/common-auth` is preserved on re-run.
            (rootfs / "etc/pam.d/common-auth").write_text("# custom\n", encoding="utf-8")
            build_glibc_image._configure_pam_common(rootfs)
            self.assertEqual(
                (rootfs / "etc/pam.d/common-auth").read_text(encoding="utf-8"),
                "# custom\n",
            )

            # If auth has no available Primary module, common-auth must fail
            # closed (no [default=1] pam_permit.so jump ahead of pam_deny.so).
            (rootfs / "etc/pam.d/common-auth").unlink()
            sec_dir = rootfs / "usr/lib/x86_64-linux-gnu/security"
            sec_dir.mkdir(parents=True)
            (sec_dir / "pam_deny.so").write_bytes(b"")
            (sec_dir / "pam_permit.so").write_bytes(b"")
            build_glibc_image._configure_pam_common(rootfs)
            closed_auth = (rootfs / "etc/pam.d/common-auth").read_text(encoding="utf-8")
            self.assertNotIn("[default=1]", closed_auth)
            self.assertIn("auth\trequisite\t\t\tpam_deny.so", closed_auth)

            # If profiles exist under `/usr/share/pam-configs` but all have
            # `Default: no`, do NOT silently reinstate `_DEFAULT_UNIX_PAM_PROFILE`.
            (sec_dir / "pam_unix.so").write_bytes(b"")
            for p in (rootfs / "usr/share/pam-configs").iterdir():
                p.write_text(
                    p.read_text(encoding="utf-8").replace("Default: yes", "Default: no"),
                    encoding="utf-8",
                )
            for name in ("common-auth", "common-account", "common-password"):
                (rootfs / "etc/pam.d" / name).unlink()
            build_glibc_image._configure_pam_common(rootfs)
            for name in ("common-auth", "common-account", "common-password"):
                body = (rootfs / "etc/pam.d" / name).read_text(encoding="utf-8")
                self.assertNotIn("pam_unix.so", body, name)
                self.assertNotIn("[default=1]", body, name)
                self.assertIn("pam_deny.so", body, name)


if __name__ == "__main__":
    unittest.main()
