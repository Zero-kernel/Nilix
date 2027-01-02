"""Regression tests for live desktop staging and registry destinations."""

import io
import os
import stat
import sys
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/iso"))

import build_live_iso as live  # noqa: E402
import registry  # noqa: E402


def archive(path, *entries):
    with tarfile.open(path, mode="w:gz") as tf:
        for name, kind, data in entries:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.mode = 0o6751
            if kind == tarfile.REGTYPE:
                member.size = len(data)
                tf.addfile(member, io.BytesIO(data))
            else:
                member.linkname = data
                tf.addfile(member)


class LiveRootfsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.stage = self.base / "root"
        self.stage.mkdir()
        self.tarball = self.base / "desktop.tar.gz"
        self.outside = self.base / "outside"
        self.outside.mkdir()

    def test_absolute_and_relative_links_forward_hardlinks_and_modes(self):
        archive(
            self.tarball,
            (".", tarfile.DIRTYPE, ""),
            ("./bin", tarfile.SYMTYPE, "/usr/bin"),
            ("opt/bin", tarfile.SYMTYPE, "../bin"),
            ("alias", tarfile.LNKTYPE, "lib/tool"),
            ("lib/tool", tarfile.LNKTYPE, "./opt/bin/tool"),
            ("lib", tarfile.SYMTYPE, "/usr/lib"),
            ("usr/bin", tarfile.DIRTYPE, ""),
            ("bin/tool", tarfile.REGTYPE, b"tool"),
            ("opt/bin/other", tarfile.REGTYPE, b"other"),
            ("dev/pipe", tarfile.FIFOTYPE, ""),
        )
        self.assertEqual(live._extract_live_rootfs(self.tarball, self.stage), 9)
        self.assertEqual(os.readlink(self.stage / "bin"), "/usr/bin")
        tool = self.stage / "usr/bin/tool"
        self.assertEqual(tool.read_bytes(), b"tool")
        self.assertEqual((self.stage / "usr/bin/other").read_bytes(), b"other")
        self.assertTrue(tool.samefile(self.stage / "alias"))
        self.assertTrue(tool.samefile(self.stage / "usr/lib/tool"))
        for path in (tool, tool.parent):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o751)
        self.assertFalse((self.stage / "dev/pipe").exists())

    def test_rejects_unsafe_members_targets_and_cycles(self):
        cases = (
            (("../outside/file", tarfile.REGTYPE, b"x"),),
            ((str(self.outside / "file"), tarfile.REGTYPE, b"x"),),
            (("dir/../../outside", tarfile.DIRTYPE, ""),),
            (("bad", tarfile.SYMTYPE, "../outside"),),
            (("bad", tarfile.SYMTYPE, "/../outside"),),
            (("bad", tarfile.SYMTYPE, ""),),
            (("bad", tarfile.SYMTYPE, "bad"), ("bad/file", tarfile.REGTYPE, b"x")),
            (("a", tarfile.SYMTYPE, "b/../outside"), ("b", tarfile.SYMTYPE, "/")),
            (("bad", tarfile.LNKTYPE, "../outside/file"),),
            (("bad", tarfile.LNKTYPE, "/etc/passwd"),),
            (("bad", tarfile.LNKTYPE, "missing"),),
            (("bad", tarfile.LNKTYPE, "dir"), ("dir", tarfile.DIRTYPE, "")),
            (("bad", tarfile.LNKTYPE, "link"), ("link", tarfile.SYMTYPE, "/file")),
            (("a", tarfile.LNKTYPE, "b"), ("b", tarfile.LNKTYPE, "a")),
        )
        for i, entries in enumerate(cases):
            with self.subTest(entries=entries):
                stage = self.stage / str(i)
                stage.mkdir()
                archive(self.tarball, *entries)
                with self.assertRaises((ValueError, RuntimeError)):
                    live._extract_live_rootfs(self.tarball, stage)
                self.assertEqual(list(self.outside.iterdir()), [])

    def test_file_replaces_existing_link_without_changing_its_target(self):
        archive(
            self.tarball,
            ("link", tarfile.SYMTYPE, str(self.outside / "file")),
            ("link", tarfile.REGTYPE, b"safe"),
        )
        live._extract_live_rootfs(self.tarball, self.stage)
        self.assertEqual((self.stage / "link").read_bytes(), b"safe")
        self.assertEqual(list(self.outside.iterdir()), [])

    def test_all_post_extraction_writes_are_confined(self):
        victim = self.outside / "original"
        victim.write_text("unchanged")
        victim.chmod(0o600)
        sentinel = self.outside / "nilix-installed"
        sentinel.touch()
        archive(
            self.tarball,
            ("etc", tarfile.SYMTYPE, str(self.outside)),
            ("etc/nilix-installed", tarfile.REGTYPE, b"installed"),
            ("tmp", tarfile.SYMTYPE, str(self.outside)),
            ("usr", tarfile.SYMTYPE, "/opt/usr"),
            ("usr/bin/python3", tarfile.SYMTYPE, "/opt/python"),
            ("opt/python", tarfile.REGTYPE, b"python"),
            ("usr/bin/pcmanfm", tarfile.SYMTYPE, str(victim)),
            ("usr/bin/start-live-desktop", tarfile.LNKTYPE, "opt/python"),
            *[
                (name, tarfile.SYMTYPE, str(victim))
                for name in (
                    "usr/share/nilix/icons/install.png",
                    "usr/share/backgrounds/nilix-aurora.png",
                    "usr/bin/nilix-desktop-hub",
                    "etc/gtk-3.0/settings.ini",
                    "etc/xdg/weston/weston.ini",
                )
            ],
        )

        def check_stage(cmd, **kwargs):
            stage = Path(cmd[1])
            etc = stage / self.outside.relative_to("/")
            self.assertFalse((etc / "nilix-installed").exists())
            self.assertEqual(stat.S_IMODE(etc.stat().st_mode), 0o1777)
            self.assertIn("Adwaita", (etc / "gtk-3.0/settings.ini").read_text())
            weston = (etc / "xdg/weston/weston.ini").read_text()
            self.assertIn("nilix-desktop-hub --install", weston)
            self.assertNotIn("/usr/bin/pcmanfm", weston)
            usr = stage / "opt/usr"
            for png in ("share/backgrounds/nilix-aurora.png", "share/nilix/icons/install.png"):
                self.assertTrue((usr / png).read_bytes().startswith(b"\x89PNG"))
            for program in ("start-live-desktop", "nilix-desktop-hub"):
                dest = usr / "bin" / program
                self.assertFalse(dest.is_symlink())
                self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o755)
            self.assertEqual((stage / "opt/python").read_bytes(), b"python")
            Path(cmd[2]).touch()

        before = self.outside.stat()
        with (
            mock.patch.object(live.shutil, "which", return_value="mksquashfs"),
            mock.patch.object(live.subprocess, "run", side_effect=check_stage) as pack,
        ):
            live.build_live_desktop_image(self.tarball, self.base / "live", 1700000000, "squashfs")
            pack.assert_called_once()
        self.assertEqual(victim.read_text(), "unchanged")
        self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o600)
        self.assertEqual(self.outside.stat().st_mode, before.st_mode)
        self.assertEqual(set(self.outside.iterdir()), {victim, sentinel})


class RegistryConfinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = registry.DistroRegistry(ROOT / "distro").resolve_preset("glibc-wayland")

    def test_rejects_escaping_ancestor_before_mkdir(self):
        managed = replace(self.profile.managed_files[0], target="/etc/not-created/config")
        profile = replace(self.profile, managed_files=(managed,))
        for write in (registry.write_display_launcher_state, registry.install_managed_files):
            for target in ("../outside", "../outside/missing"):
                with self.subTest(write=write, target=target), tempfile.TemporaryDirectory() as td:
                    root = Path(td) / "root"
                    outside = Path(td) / "outside"
                    root.mkdir()
                    outside.mkdir()
                    (root / "etc").symlink_to("alias")
                    (root / "alias").symlink_to(target)
                    with self.assertRaisesRegex(ValueError, "unsafe symlink"):
                        write(root, profile)
                    self.assertEqual(list(outside.iterdir()), [])

    def test_accepts_internal_parent_and_replaces_leaf_link(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            (root / "config/nilix").mkdir(parents=True)
            (root / "etc").symlink_to("config")
            other = Path(td) / "other"
            other.write_text("keep")
            launcher = root / "config/nilix/display-launcher"
            launcher.symlink_to(other)
            registry.write_display_launcher_state(root, self.profile)
            self.assertEqual(other.read_text(), "keep")
            self.assertEqual(launcher.read_text(), "/usr/bin/start-weston-nilix\n")


if __name__ == "__main__":
    unittest.main()
