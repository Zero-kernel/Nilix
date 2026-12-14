#!/usr/bin/env python3
"""Unit tests for Arch-style multi-edition workstation & desktop image configuration."""

from __future__ import annotations

import stat
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ISO_DIR = REPO_ROOT / "scripts" / "iso"
if str(ISO_DIR) not in sys.path:
    sys.path.insert(0, str(ISO_DIR))

import build_desktop_image as bdi  # noqa: E402


class BuildDesktopImageTests(unittest.TestCase):
    def test_openbox_menu_includes_browsers_only_when_installed(self) -> None:
        minimal = bdi.render_openbox_menu_xml(has_firefox=False, has_netsurf=False)
        self.assertIn("Terminal (XTerm)", minimal)
        self.assertNotIn("Firefox Browser", minimal)
        self.assertNotIn("NetSurf Browser", minimal)

        workstation = bdi.render_openbox_menu_xml(has_firefox=True, has_netsurf=True)
        self.assertIn("Firefox Browser", workstation)
        self.assertIn("/usr/bin/nilix-firefox", workstation)
        self.assertIn("NetSurf Browser", workstation)

    def test_configure_x11_rootfs_without_firefox_opens_firewall_and_dev_shm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rootfs = td_p / "rootfs"
            dist_dir = td_p / "dist"
            dist_dir.mkdir()
            efi = td_p / "BOOTX64.EFI"
            kernel = td_p / "kernel.elf"
            efi.write_bytes(b"EFI")
            kernel.write_bytes(b"ELF")

            esp_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, "esp-test")
            root_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, "root-test")

            bdi.configure_edition_rootfs(
                rootfs=rootfs,
                edition="x11",
                version="1.1.0-test",
                dist_dir=dist_dir,
                staged_efi=efi,
                staged_kernel=kernel,
                esp_uuid=esp_uuid,
                root_uuid=root_uuid,
            )

            # Machine ID must be deterministic and shared with D-Bus.
            self.assertEqual((rootfs / "etc/machine-id").read_text().strip(), root_uuid.hex)
            self.assertEqual((rootfs / "var/lib/dbus/machine-id").read_text().strip(), root_uuid.hex)

            # /dev/shm must be declared in fstab and mounted in boot-script.sh.
            fstab = (rootfs / "etc/fstab").read_text()
            self.assertIn("tmpfs /dev/shm tmpfs defaults 0 0", fstab)
            boot_script = (rootfs / "etc/nilix/boot-script.sh").read_text()
            self.assertIn("mount -t tmpfs tmpfs /dev/shm", boot_script)

            # Outbound client firewall service must be configured and executable.
            fw_svc = (rootfs / "etc/nilix/services/01-firewall.conf").read_text()
            self.assertIn("exec = /usr/sbin/nilix-firewall-client", fw_svc)
            fw_script_path = rootfs / "usr/sbin/nilix-firewall-client"
            fw_script = fw_script_path.read_text()
            self.assertTrue(bool(fw_script_path.stat().st_mode & stat.S_IXUSR))
            for rule in (
                "allow udp dport 53",
                "allow tcp dport 53",
                "allow tcp dport 80",
                "allow tcp dport 443",
                "allow udp dport 443",
                "allow icmp",
            ):
                self.assertIn(rule, fw_script)

            # Without Firefox binary present, wrapper and menu item must be omitted.
            self.assertFalse((rootfs / "usr/bin/nilix-firefox").exists())
            menu = (rootfs / "root/.config/openbox/menu.xml").read_text()
            self.assertNotIn("Firefox Browser", menu)

    def test_configure_x11_rootfs_with_firefox_installs_wrapper_prefs_and_welcome(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rootfs = td_p / "rootfs"
            (rootfs / "usr/bin").mkdir(parents=True)
            (rootfs / "usr/bin/firefox").write_text("#!/bin/sh\n")
            (rootfs / "usr/bin/netsurf").write_text("#!/bin/sh\n")
            dist_dir = td_p / "dist"
            dist_dir.mkdir()
            efi = td_p / "BOOTX64.EFI"
            kernel = td_p / "kernel.elf"
            efi.write_bytes(b"EFI")
            kernel.write_bytes(b"ELF")

            bdi.configure_edition_rootfs(
                rootfs=rootfs,
                edition="x11",
                version="1.1.0-test",
                dist_dir=dist_dir,
                staged_efi=efi,
                staged_kernel=kernel,
                esp_uuid=uuid.uuid5(uuid.NAMESPACE_DNS, "esp-ff"),
                root_uuid=uuid.uuid5(uuid.NAMESPACE_DNS, "root-ff"),
            )

            wrapper = rootfs / "usr/bin/nilix-firefox"
            self.assertTrue(wrapper.is_file())
            self.assertTrue(bool(wrapper.stat().st_mode & stat.S_IXUSR))
            wrapper_txt = wrapper.read_text()
            self.assertIn("mount -t tmpfs tmpfs /dev/shm", wrapper_txt)
            self.assertIn("dbus-run-session", wrapper_txt)
            self.assertIn("file:///usr/share/nilix/welcome.html", wrapper_txt)

            prefs = (rootfs / "usr/lib/firefox/defaults/pref/nilix.js").read_text()
            self.assertIn('pref("gfx.webrender.software", true);', prefs)
            self.assertIn('pref("dom.ipc.forkserver.enable", false);', prefs)
            self.assertTrue((rootfs / "usr/share/nilix/welcome.html").is_file())

            menu = (rootfs / "root/.config/openbox/menu.xml").read_text()
            self.assertIn("Firefox Browser", menu)
            self.assertIn("NetSurf Browser", menu)


if __name__ == "__main__":
    unittest.main()
