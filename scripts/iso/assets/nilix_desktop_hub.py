#!/usr/bin/python3
"""Nilix OS Fedora-style Live Desktop Welcome, Graphical Installer Wizard,
and System Rescue Center (GTK3 + Adwaita Dark on Wayland).

Modes:
  --welcome  : Show Fedora Workstation-style Welcome hub (Try / Install / Rescue)
  --install  : Jump directly to the multi-step Graphical Installer Wizard
  --rescue   : Jump directly to the System Rescue & Disk Repair Center
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk  # noqa: E402


CSS = b"""
window {
    background-color: #0f172a;
    color: #f8fafc;
}
headerbar {
    background-color: #111827;
    background-image: none;
    border-bottom: 1px solid #334155;
    color: #f8fafc;
    min-height: 44px;
}
headerbar .title {
    font-weight: bold;
    font-size: 14px;
    color: #f8fafc;
}
headerbar .subtitle {
    font-size: 11px;
    color: #94a3b8;
}
.hero-box {
    background-color: #131f38;
    border: 1px solid #263b5e;
    border-radius: 12px;
    padding: 20px 24px;
}
.hero-title {
    font-size: 24px;
    font-weight: bold;
    color: #f8fafc;
}
.hero-sub {
    font-size: 13px;
    color: #94a3b8;
}
.card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px;
}
.card-highlight {
    background-color: #152c4a;
    border: 2px solid #38bdf8;
    border-radius: 10px;
    padding: 16px;
}
.card-title {
    font-size: 15px;
    font-weight: bold;
    color: #f8fafc;
}
.card-desc {
    font-size: 12px;
    color: #94a3b8;
}
.sidebar {
    background-color: #111827;
    border-right: 1px solid #334155;
    padding: 16px 12px;
}
.step-active {
    background-color: #152c4a;
    border-left: 3px solid #38bdf8;
    border-radius: 6px;
    padding: 10px 12px;
    color: #f8fafc;
    font-weight: bold;
}
.step-done {
    padding: 10px 12px;
    color: #4ade80;
}
.step-idle {
    padding: 10px 12px;
    color: #94a3b8;
}
.badge-ok {
    background-color: #15803d;
    color: #ffffff;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: bold;
}
.badge-warn {
    background-color: #b45309;
    color: #ffffff;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: bold;
}
checkbutton check, radiobutton radio {
    background-image: none;
    min-width: 16px;
    min-height: 16px;
    border: 1px solid #64748b;
    background-color: #0f172a;
    border-radius: 4px;
}
checkbutton check:checked, radiobutton radio:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
}
.card-badge {
    border-radius: 10px;
    padding: 6px 12px;
    font-weight: bold;
    font-size: 12px;
    color: #f8fafc;
}
.card-badge-live {
    background-color: #1e3a5f;
    border: 1px solid #38bdf8;
}
.card-badge-install {
    background-color: #0369a1;
    border: 1px solid #7dd3fc;
}
.card-badge-rescue {
    background-color: #166534;
    border: 1px solid #4ade80;
}
.btn-primary {
    background-color: #0284c7;
    background-image: none;
    color: #ffffff;
    border: 1px solid #38bdf8;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: bold;
}
.btn-primary:hover {
    background-color: #0ea5e9;
}
.btn-success {
    background-color: #16a34a;
    background-image: none;
    color: #ffffff;
    border: 1px solid #4ade80;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: bold;
}
.btn-success:hover {
    background-color: #22c55e;
}
.btn-danger {
    background-color: #dc2626;
    background-image: none;
    color: #ffffff;
    border: 1px solid #f87171;
    border-radius: 8px;
    padding: 8px 18px;
    font-weight: bold;
}
.btn-danger:hover {
    background-color: #ef4444;
}
.btn-subtle {
    background-color: #1e293b;
    background-image: none;
    color: #e2e8f0;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 7px 14px;
}
.btn-subtle:hover {
    background-color: #334155;
}
.log-view, .log-view text {
    background-color: #090f1d;
    color: #cbd5e1;
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
entry {
    background-color: #0b1324;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 10px;
}
entry:focus {
    border-color: #38bdf8;
}
progressbar trough {
    background-color: #0b1324;
    border: 1px solid #334155;
    border-radius: 8px;
    min-height: 22px;
}
progressbar progress {
    background-color: #0ea5e9;
    background-image: none;
    border-radius: 7px;
    min-height: 20px;
}
"""

EDITIONS = [
    (
        "glibc-wayland",
        "Wayland Desktop (Weston 14 — Fast & Lightweight)",
        "Polished Wayland desktop + Firefox ESR, Files, Editor, System Monitor & Rescue tools",
        1150,
    ),
    (
        "glibc-gnome",
        "GNOME Shell 48 Workstation (Upstream GNOME + Mutter)",
        "Full upstream GNOME Shell 48 + Mutter 48.7 + OpenGL ES 3.2 + D-Bus + nilix-logind",
        2450,
    ),
    (
        "glibc-kde",
        "KDE Plasma 6 Desktop (Upstream KWin + Plasma)",
        "Full upstream KDE Plasma 6 + KWin Wayland + Breeze + Konsole + OpenGL ES 3.2",
        2850,
    ),
    (
        "glibc-x11",
        "X11 Desktop (Classic)",
        "Xorg 21 + Openbox window manager + Tint2 panel + GTK3 runtime",
        650,
    ),
    (
        "glibc-workstation",
        "Wayland Workstation (Full Developer)",
        "Wayland Desktop + GCC/C++, Rust, Python 3, Node.js, Go, OpenJDK Java",
        2400,
    ),
    (
        "glibc-base",
        "Minimal Base CLI (Server)",
        "GNU/glibc 2.41 Bash, Coreutils, networking & system administration tools",
        160,
    ),
]

TOOLCHAINS = [
    ("gcc", "GCC / G++ / Make"),
    ("rust", "Rust / Cargo"),
    ("python", "Python 3"),
    ("nodejs", "Node.js 20"),
    ("go", "Go Toolchain"),
    ("java", "Java 21 (OpenJDK)"),
]


def read_os_version() -> str:
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("VERSION_ID="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return "1.4.0"


def find_offline_payload(edition: str) -> str | None:
    for pdir in ("/run/live-iso/payload", "/cdrom/payload"):
        d = Path(pdir)
        if not d.is_dir():
            continue
        suffix = f"-{edition}-x86_64-rootfs.tar.gz"
        for f in sorted(d.iterdir()):
            if f.is_file() and f.name.startswith("nilix-") and f.name.endswith(suffix):
                return str(f)
    return None


def is_live_environment() -> bool:
    """Return True when running from Live ISO media rather than an installed disk."""
    if os.path.islink("/etc"):
        return False
    try:
        if "root=live" in Path("/proc/cmdline").read_text(encoding="utf-8").split():
            return True
    except OSError:
        pass
    return Path("/run/live-iso/payload").is_dir() or Path("/cdrom/payload").is_dir()


def detect_default_edition() -> str:
    valid_ids = {ed[0] for ed in EDITIONS}
    try:
        for tok in Path("/proc/cmdline").read_text(encoding="utf-8").split():
            if tok.startswith("nilix.install="):
                cand = tok.split("=", 1)[1].strip()
                if cand in valid_ids:
                    return cand
    except OSError:
        pass
    for ed_id, *_ in EDITIONS:
        if find_offline_payload(ed_id) is not None:
            return ed_id
    return "glibc-wayland"


def discover_disks() -> list[dict[str, object]]:
    disks: list[dict[str, object]] = []
    sys_block = Path("/sys/block")
    if not sys_block.is_dir():
        return disks
    for entry in sorted(sys_block.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name.startswith(("loop", "ram", "sr", "fd", "dm-")):
            continue
        try:
            sectors = int((entry / "size").read_text().strip())
        except Exception:
            continue
        size_bytes = sectors * 512
        if size_bytes < 64 * 1024 * 1024:
            continue
        dev_path = f"/dev/{name}"
        if not Path(dev_path).exists():
            continue
        parts: list[str] = []
        for sub in sorted(entry.iterdir(), key=lambda p: p.name):
            if sub.name.startswith(name) and (sub / "partition").exists():
                try:
                    psec = int((sub / "size").read_text().strip())
                    parts.append(f"/dev/{sub.name} ({psec * 512 // (1024 * 1024)} MiB)")
                except Exception:
                    parts.append(f"/dev/{sub.name}")
        disks.append(
            {
                "name": name,
                "path": dev_path,
                "size_bytes": size_bytes,
                "size_mib": size_bytes // (1024 * 1024),
                "parts": parts,
            }
        )
    return disks


def discover_partitions() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for d in discover_disks():
        name = str(d["name"])
        for sub in sorted(Path(f"/sys/block/{name}").iterdir(), key=lambda p: p.name):
            if sub.name.startswith(name) and (sub / "partition").exists():
                dev = f"/dev/{sub.name}"
                try:
                    mib = int((sub / "size").read_text().strip()) * 512 // (1024 * 1024)
                except Exception:
                    mib = 0
                out.append((dev, f"{dev}  ({mib} MiB)"))
    return out


def trigger_system_reboot() -> None:
    try:
        os.sync()
    except Exception:
        pass
    try:
        libc = ctypes.CDLL("libc.so.6")
        # LINUX_REBOOT_CMD_RESTART = 0x01234567
        libc.reboot(0x01234567)
    except Exception:
        subprocess.Popen(["/sbin/reboot"])


def spawn_detached(cmd: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("GDK_BACKEND", "wayland")
    env.setdefault("MOZ_ENABLE_WAYLAND", "1")
    try:
        subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        pass


class NilixDesktopHub(Gtk.Window):
    def __init__(self, initial_mode: str = "welcome") -> None:
        super().__init__(title="Nilix OS Live & Installer")
        self.version = read_os_version()
        self.set_default_size(1020, 660)
        self.set_position(Gtk.WindowPosition.CENTER)

        # Load CSS
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(),
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

        # GNOME Adwaita-Dark HeaderBar (explicit close button avoids slow IconTheme scans)
        self.header = Gtk.HeaderBar()
        self.header.set_show_close_button(False)
        self.header.set_title(f"Nilix OS {self.version} Live Workstation")
        self.header.set_subtitle("GNU/glibc 2.41  •  Wayland Desktop, Installer & Rescue Media")
        self.set_titlebar(self.header)

        close_btn = Gtk.Button(label="✕")
        close_btn.get_style_context().add_class("btn-subtle")
        close_btn.connect("clicked", lambda *_: Gtk.main_quit())
        self.header.pack_end(close_btn)

        self.home_btn = Gtk.Button(label="Welcome")
        self.home_btn.get_style_context().add_class("btn-subtle")
        self.home_btn.connect("clicked", lambda *_: self.show_page("welcome"))
        self.header.pack_start(self.home_btn)

        # Installer state
        self.selected_edition = detect_default_edition()
        self.disks = discover_disks()
        self.selected_disk = str(self.disks[0]["path"]) if self.disks else ""
        self.hostname_val = "nilix"
        self.mirror_val = ""
        self.toolchain_checks: dict[str, Gtk.CheckButton] = {}
        self.installing = False

        # Root stack: welcome | installer | rescue
        self.root_stack = Gtk.Stack()
        self.root_stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self.root_stack.set_transition_duration(150)
        self.add(self.root_stack)

        self.root_stack.add_named(self._build_welcome_page(), "welcome")
        self.root_stack.add_named(self._build_installer_page(), "installer")
        self.root_stack.add_named(self._build_rescue_page(), "rescue")

        self.connect("destroy", Gtk.main_quit)
        self.show_all()
        self.show_page(initial_mode)

    def show_page(self, name: str) -> None:
        self.root_stack.set_visible_child_name(name)
        self.home_btn.set_visible(name != "welcome" and not self.installing)
        if name == "welcome":
            self.header.set_title(f"Welcome to Nilix OS {self.version}")
        elif name == "installer":
            self.header.set_title(f"Install Nilix OS {self.version} to Hard Drive")
        elif name == "rescue":
            self.header.set_title(f"Nilix OS {self.version} System Rescue & Repair")
            self._refresh_rescue_parts()

    # ------------------------------------------------------------------
    # Page 1: Fedora Workstation-style Welcome Hub
    # ------------------------------------------------------------------
    def _build_welcome_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
        outer.set_border_width(24)

        hero = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        hero.get_style_context().add_class("hero-box")
        t = Gtk.Label(label=f"Welcome to Nilix OS {self.version} Live")
        t.set_xalign(0)
        t.get_style_context().add_class("hero-title")
        s = Gtk.Label(
            label="You are running a live GNU/glibc 2.41 Wayland desktop straight from RAM & ISO. "
            "Try the desktop apps, repair an existing installation, or install Nilix OS to disk."
        )
        s.set_xalign(0)
        s.set_line_wrap(True)
        s.get_style_context().add_class("hero-sub")
        hero.pack_start(t, False, False, 0)
        hero.pack_start(s, False, False, 0)
        outer.pack_start(hero, False, False, 0)

        cards = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        cards.set_homogeneous(True)

        cards.pack_start(
            self._make_welcome_card(
                "/usr/share/nilix/icons/browser.png",
                "LIVE SESSION",
                "card-badge-live",
                "Try Nilix OS Live",
                "Close this dialog and explore the full Wayland desktop with Firefox ESR, Files, "
                "Editor, System Monitor, and Terminal without touching your hard drive.",
                "Continue to Desktop",
                "btn-subtle",
                lambda *_: Gtk.main_quit(),
                highlight=False,
            ),
            True,
            True,
            0,
        )
        install_card = self._make_welcome_card(
            "/usr/share/nilix/icons/install.png",
            "UEFI INSTALLER" if is_live_environment() else "INSTALLED SYSTEM",
            "card-badge-install",
            "Install to Hard Drive",
            (
                "Launch the graphical UEFI installer to partition GPT + FAT32 ESP + Ext3 JBD2, "
                "install GNU/glibc 2.41 Desktop or Workstation, and boot straight into GUI."
                if is_live_environment()
                else "You are currently booted from an installed Nilix OS disk. "
                "To install onto a new drive, boot from a Nilix OS Live ISO."
            ),
            "Install Nilix OS..." if is_live_environment() else "Boot Live ISO to Install",
            "btn-primary" if is_live_environment() else "btn-subtle",
            lambda *_: self.show_page("installer"),
            highlight=is_live_environment(),
            enabled=is_live_environment(),
        )
        cards.pack_start(install_card, True, True, 0)
        cards.pack_start(
            self._make_welcome_card(
                "/usr/share/nilix/icons/rescue.png",
                "RESCUE DISK",
                "card-badge-rescue",
                "System Rescue Disk",
                "Inspect disks & GPT partitions, run e2fsck / fsck.vfat repair, mount and chroot "
                "into an existing Nilix OS disk, or reinstall the UEFI bootloader.",
                "Open Rescue Center",
                "btn-subtle",
                lambda *_: self.show_page("rescue"),
                highlight=False,
            ),
            True,
            True,
            0,
        )
        outer.pack_start(cards, True, True, 0)

        # Quick preinstalled app launcher bar
        apps_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        apps_box.get_style_context().add_class("card")
        albl = Gtk.Label(label="Preinstalled Live Desktop & Rescue Applications")
        albl.set_xalign(0)
        albl.get_style_context().add_class("card-desc")
        apps_box.pack_start(albl, False, False, 0)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        quick_apps = [
            ("Firefox Browser", ["/usr/bin/firefox-nilix"]),
            ("Files (PCManFM)", ["/usr/bin/pcmanfm", "/"]),
            ("Text Editor", ["/usr/bin/mousepad"]),
            ("System Monitor", ["/usr/bin/lxtask"]),
            ("Terminal (Konsole)", ["/usr/bin/konsole"]),
            ("Terminal (Foot)", ["/usr/bin/foot"]),
        ]
        for label, cmd in quick_apps:
            if Path(cmd[0]).exists():
                b = Gtk.Button(label=label)
                b.get_style_context().add_class("btn-subtle")
                b.connect("clicked", lambda _w, c=cmd: spawn_detached(c))
                btn_row.pack_start(b, False, False, 0)
        apps_box.pack_start(btn_row, False, False, 0)
        outer.pack_start(apps_box, False, False, 0)
        return outer

    def _make_welcome_card(
        self,
        icon_path: str,
        badge_text: str,
        badge_class: str,
        title: str,
        desc: str,
        btn_label: str,
        btn_class: str,
        callback,
        highlight: bool = False,
        enabled: bool = True,
    ) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.get_style_context().add_class("card-highlight" if highlight else "card")

        top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        if os.path.isfile(icon_path):
            try:
                pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(icon_path, 36, 36, True)
                icon = Gtk.Image.new_from_pixbuf(pb)
                top_row.pack_start(icon, False, False, 0)
            except Exception:
                pass
        badge = Gtk.Label(label=badge_text)
        badge.get_style_context().add_class("card-badge")
        badge.get_style_context().add_class(badge_class)
        badge.set_valign(Gtk.Align.CENTER)
        top_row.pack_start(badge, False, False, 0)
        box.pack_start(top_row, False, False, 0)

        tl = Gtk.Label(label=title)
        tl.set_xalign(0)
        tl.get_style_context().add_class("card-title")
        box.pack_start(tl, False, False, 0)

        dl = Gtk.Label(label=desc)
        dl.set_xalign(0)
        dl.set_line_wrap(True)
        dl.get_style_context().add_class("card-desc")
        box.pack_start(dl, True, True, 0)

        btn = Gtk.Button(label=btn_label)
        btn.get_style_context().add_class(btn_class)
        btn.set_sensitive(enabled)
        btn.connect("clicked", callback)
        box.pack_end(btn, False, False, 0)
        return box

    # ------------------------------------------------------------------
    # Page 2: Multi-Step Fedora Anaconda-style Graphical Installer
    # ------------------------------------------------------------------
    def _build_installer_page(self) -> Gtk.Widget:
        hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)

        # Left step sidebar
        sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        sidebar.set_size_request(220, -1)
        sidebar.get_style_context().add_class("sidebar")

        self.step_labels: list[Gtk.Label] = []
        for title in (
            "1. Edition & Apps",
            "2. Disk & System",
            "3. Summary & Confirm",
            "4. Installing Nilix OS",
            "5. Complete",
        ):
            lbl = Gtk.Label(label=title)
            lbl.set_xalign(0)
            sidebar.pack_start(lbl, False, False, 0)
            self.step_labels.append(lbl)

        hbox.pack_start(sidebar, False, False, 0)

        # Right wizard stack
        self.wiz_stack = Gtk.Stack()
        self.wiz_stack.set_transition_type(Gtk.StackTransitionType.SLIDE_LEFT_RIGHT)
        self.wiz_stack.set_transition_duration(150)

        self.wiz_stack.add_named(self._build_wiz_step1(), "step1")
        self.wiz_stack.add_named(self._build_wiz_step2(), "step2")
        self.wiz_stack.add_named(self._build_wiz_step3(), "step3")
        self.wiz_stack.add_named(self._build_wiz_step4(), "step4")
        self.wiz_stack.add_named(self._build_wiz_step5(), "step5")

        hbox.pack_start(self.wiz_stack, True, True, 0)
        self._set_wiz_step(0)
        return hbox

    def _set_wiz_step(self, idx: int) -> None:
        names = ("step1", "step2", "step3", "step4", "step5")
        self.wiz_stack.set_visible_child_name(names[idx])
        for i, lbl in enumerate(self.step_labels):
            ctx = lbl.get_style_context()
            ctx.remove_class("step-active")
            ctx.remove_class("step-done")
            ctx.remove_class("step-idle")
            if i < idx:
                ctx.add_class("step-done")
            elif i == idx:
                ctx.add_class("step-active")
            else:
                ctx.add_class("step-idle")

    def _build_wiz_step1(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        box.set_border_width(22)

        hdr = Gtk.Label(label="Select Edition & Preinstalled Software")
        hdr.set_xalign(0)
        hdr.get_style_context().add_class("card-title")
        box.pack_start(hdr, False, False, 0)

        ed_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        first_radio = None
        for prof, title, desc, est_mib in EDITIONS:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            row.get_style_context().add_class("card")

            rb = Gtk.RadioButton.new_from_widget(first_radio)
            if first_radio is None:
                first_radio = rb
            rb.set_active(prof == self.selected_edition)
            rb.connect("toggled", self._on_edition_toggled, prof)
            row.pack_start(rb, False, False, 0)

            text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            tl = Gtk.Label(label=f"{title}  (~{est_mib} MiB)")
            tl.set_xalign(0)
            tl.get_style_context().add_class("card-title")
            dl = Gtk.Label(label=desc)
            dl.set_xalign(0)
            dl.set_line_wrap(True)
            dl.get_style_context().add_class("card-desc")
            text_box.pack_start(tl, False, False, 0)
            text_box.pack_start(dl, False, False, 0)
            row.pack_start(text_box, True, True, 0)

            has_off = find_offline_payload(prof) is not None
            badge = Gtk.Label(label="OFFLINE READY" if has_off else "NETINST HTTP")
            badge.set_valign(Gtk.Align.CENTER)
            badge.get_style_context().add_class("badge-ok" if has_off else "badge-warn")
            row.pack_end(badge, False, False, 0)
            ed_box.pack_start(row, False, False, 0)

        box.pack_start(ed_box, False, False, 0)

        # Optional developer toolchains
        tc_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        tc_card.get_style_context().add_class("card")
        tl = Gtk.Label(label="Optional Developer Toolchains (applied when supported by profile/mirror)")
        tl.set_xalign(0)
        tl.get_style_context().add_class("card-desc")
        tc_card.pack_start(tl, False, False, 0)

        grid = Gtk.Grid(column_spacing=18, row_spacing=6)
        for i, (cid, label) in enumerate(TOOLCHAINS):
            cb = Gtk.CheckButton(label=label)
            self.toolchain_checks[cid] = cb
            grid.attach(cb, i % 3, i // 3, 1, 1)
        tc_card.pack_start(grid, False, False, 0)
        box.pack_start(tc_card, False, False, 0)

        nav = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        nxt = Gtk.Button(label="Next: Disk & System →")
        nxt.get_style_context().add_class("btn-primary")
        nxt.connect("clicked", lambda *_: self._goto_step2())
        nav.pack_end(nxt, False, False, 0)
        box.pack_end(nav, False, False, 0)
        return box

    def _on_edition_toggled(self, rb: Gtk.RadioButton, prof: str) -> None:
        if rb.get_active():
            self.selected_edition = prof
            if prof == "glibc-workstation":
                for cb in self.toolchain_checks.values():
                    cb.set_active(True)

    def _goto_step2(self) -> None:
        self._refresh_step2_source()
        self._set_wiz_step(1)

    def _build_wiz_step2(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        box.set_border_width(22)

        hdr = Gtk.Label(label="Installation Destination, Hostname & Payload Source")
        hdr.set_xalign(0)
        hdr.get_style_context().add_class("card-title")
        box.pack_start(hdr, False, False, 0)

        # Disk card
        dcard = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        dcard.get_style_context().add_class("card")
        dl = Gtk.Label(label="Target Hard Drive (GPT + 528 MiB FAT32 UEFI ESP + Ext3 JBD2 Root)")
        dl.set_xalign(0)
        dl.get_style_context().add_class("card-desc")
        dcard.pack_start(dl, False, False, 0)

        self.disk_combo = Gtk.ComboBoxText()
        if not self.disks:
            self.disk_combo.append_text("(No eligible disk >= 64 MiB detected)")
            self.disk_combo.set_active(0)
        else:
            for d in self.disks:
                parts_str = ", ".join(d["parts"]) if d["parts"] else "empty / unpartitioned"
                self.disk_combo.append(
                    str(d["path"]),
                    f"{d['path']}  —  {d['size_mib']} MiB  [{parts_str}]",
                )
            self.disk_combo.set_active(0)
        dcard.pack_start(self.disk_combo, False, False, 0)
        box.pack_start(dcard, False, False, 0)

        # Hostname card
        hcard = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        hcard.get_style_context().add_class("card")
        hl = Gtk.Label(label="System Hostname")
        hl.set_xalign(0)
        hl.get_style_context().add_class("card-desc")
        hcard.pack_start(hl, False, False, 0)
        self.host_entry = Gtk.Entry()
        self.host_entry.set_text("nilix")
        hcard.pack_start(self.host_entry, False, False, 0)
        box.pack_start(hcard, False, False, 0)

        # Source card
        scard = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scard.get_style_context().add_class("card")
        sl = Gtk.Label(label="Installation Payload Source")
        sl.set_xalign(0)
        sl.get_style_context().add_class("card-desc")
        scard.pack_start(sl, False, False, 0)

        self.source_status_lbl = Gtk.Label(label="")
        self.source_status_lbl.set_xalign(0)
        self.source_status_lbl.set_line_wrap(True)
        scard.pack_start(self.source_status_lbl, False, False, 0)

        self.mirror_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.mirror_entry = Gtk.Entry()
        self.mirror_entry.set_placeholder_text("http://10.0.2.2:18080")
        self.mirror_row.pack_start(self.mirror_entry, True, True, 0)
        preset_btn = Gtk.Button(label="Use Local Mirror (10.0.2.2:18080)")
        preset_btn.get_style_context().add_class("btn-subtle")
        preset_btn.connect("clicked", lambda *_: self.mirror_entry.set_text("http://10.0.2.2:18080"))
        self.mirror_row.pack_end(preset_btn, False, False, 0)
        scard.pack_start(self.mirror_row, False, False, 0)
        box.pack_start(scard, False, False, 0)

        self.step2_err = Gtk.Label(label="")
        self.step2_err.set_xalign(0)
        box.pack_start(self.step2_err, False, False, 0)

        nav = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        back = Gtk.Button(label="← Back")
        back.get_style_context().add_class("btn-subtle")
        back.connect("clicked", lambda *_: self._set_wiz_step(0))
        nav.pack_start(back, False, False, 0)

        nxt = Gtk.Button(label="Next: Review & Confirm →")
        nxt.get_style_context().add_class("btn-primary")
        nxt.connect("clicked", lambda *_: self._goto_step3())
        nav.pack_end(nxt, False, False, 0)
        box.pack_end(nav, False, False, 0)
        return box

    def _refresh_step2_source(self) -> None:
        off = find_offline_payload(self.selected_edition)
        if off:
            self.source_status_lbl.set_markup(
                f"<span foreground='#4ade80'><b>Offline ISO Ready:</b> {GLib.markup_escape_text(off)}</span>"
            )
            self.mirror_row.set_visible(False)
        else:
            self.source_status_lbl.set_markup(
                f"<span foreground='#fbbf24'><b>Online Netinst Required:</b> No offline tarball for "
                f"'{self.selected_edition}' on this ISO. Enter an HTTP mirror URL below:</span>"
            )
            self.mirror_row.set_visible(True)
        self.step2_err.set_text("")

    def _goto_step3(self) -> None:
        disk_id = self.disk_combo.get_active_id()
        if not disk_id:
            self.step2_err.set_markup("<span foreground='#f87171'>No valid target disk detected.</span>")
            return
        host = self.host_entry.get_text().strip() or "nilix"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,62}", host):
            self.step2_err.set_markup("<span foreground='#f87171'>Invalid hostname.</span>")
            return
        off = find_offline_payload(self.selected_edition)
        mirror = self.mirror_entry.get_text().strip().rstrip("/")
        if off is None and not mirror.startswith("http://"):
            self.step2_err.set_markup(
                "<span foreground='#f87171'>Please enter an http:// mirror URL (or click Use Local Mirror).</span>"
            )
            return
        self.selected_disk = disk_id
        self.hostname_val = host
        self.mirror_val = "" if off is not None else mirror
        boot_mode = (
            "Graphical Desktop (nilix.gui=1)"
            if self.selected_edition in (
                "glibc-wayland",
                "glibc-gnome",
                "glibc-kde",
                "glibc-x11",
                "glibc-workstation",
            )
            else "Console CLI"
        )
        src_desc = off if off else self.mirror_val
        self.summary_lbl.set_markup(
            f"<b>Edition:</b>  {self.selected_edition}\n"
            f"<b>Target Disk:</b>  {self.selected_disk}  (all existing data will be erased)\n"
            f"<b>Partitioning:</b>  UEFI GPT  •  528 MiB FAT32 ESP + Ext3 JBD2 Root\n"
            f"<b>Hostname:</b>  {GLib.markup_escape_text(self.hostname_val)}\n"
            f"<b>Default Boot:</b>  {boot_mode}\n"
            f"<b>Payload Source:</b>  {GLib.markup_escape_text(src_desc)}"
        )
        self._set_wiz_step(2)

    def _build_wiz_step3(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        box.set_border_width(22)

        hdr = Gtk.Label(label="Installation Summary & Confirmation")
        hdr.set_xalign(0)
        hdr.get_style_context().add_class("card-title")
        box.pack_start(hdr, False, False, 0)

        scard = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        scard.get_style_context().add_class("card")
        self.summary_lbl = Gtk.Label(label="")
        self.summary_lbl.set_xalign(0)
        self.summary_lbl.set_line_wrap(True)
        scard.pack_start(self.summary_lbl, False, False, 0)
        box.pack_start(scard, False, False, 0)

        wcard = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        wcard.get_style_context().add_class("card")
        wl = Gtk.Label()
        wl.set_xalign(0)
        wl.set_line_wrap(True)
        wl.set_markup(
            "<span foreground='#fbbf24'><b>Warning:</b> Clicking <b>Begin Installation</b> will "
            "write a fresh UEFI GPT partition table and format the selected target disk.</span>"
        )
        wcard.pack_start(wl, False, False, 0)
        box.pack_start(wcard, False, False, 0)

        nav = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        back = Gtk.Button(label="← Back")
        back.get_style_context().add_class("btn-subtle")
        back.connect("clicked", lambda *_: self._set_wiz_step(1))
        nav.pack_start(back, False, False, 0)

        go = Gtk.Button(label="Begin Installation")
        go.get_style_context().add_class("btn-danger")
        go.connect("clicked", lambda *_: self._start_installation())
        nav.pack_end(go, False, False, 0)
        box.pack_end(nav, False, False, 0)
        return box

    def _build_wiz_step4(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_border_width(22)

        self.prog_title = Gtk.Label(label="Installing Nilix OS...")
        self.prog_title.set_xalign(0)
        self.prog_title.get_style_context().add_class("card-title")
        box.pack_start(self.prog_title, False, False, 0)

        self.prog_stage = Gtk.Label(label="Preparing installation...")
        self.prog_stage.set_xalign(0)
        self.prog_stage.get_style_context().add_class("card-desc")
        box.pack_start(self.prog_stage, False, False, 0)

        self.prog_bar = Gtk.ProgressBar()
        self.prog_bar.set_show_text(True)
        self.prog_bar.set_fraction(0.02)
        box.pack_start(self.prog_bar, False, False, 0)

        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        self.log_view = Gtk.TextView()
        self.log_view.set_editable(False)
        self.log_view.set_cursor_visible(False)
        self.log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.log_view.get_style_context().add_class("log-view")
        self.log_buf = self.log_view.get_buffer()
        sw.add(self.log_view)
        box.pack_start(sw, True, True, 0)

        self.prog_back_btn = Gtk.Button(label="← Back to Setup")
        self.prog_back_btn.get_style_context().add_class("btn-subtle")
        self.prog_back_btn.connect("clicked", lambda *_: self._set_wiz_step(1))
        self.prog_back_btn.set_no_show_all(True)
        box.pack_end(self.prog_back_btn, False, False, 0)
        return box

    def _build_wiz_step5(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
        box.set_border_width(32)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.get_style_context().add_class("hero-box")
        ok = Gtk.Label()
        ok.set_xalign(0)
        ok.set_markup("<span foreground='#4ade80' size='x-large'><b>Nilix OS Installation Complete!</b></span>")
        card.pack_start(ok, False, False, 0)

        self.done_lbl = Gtk.Label(label="")
        self.done_lbl.set_xalign(0)
        self.done_lbl.set_line_wrap(True)
        card.pack_start(self.done_lbl, False, False, 0)
        box.pack_start(card, False, False, 0)

        btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        rb = Gtk.Button(label="Reboot into Nilix OS")
        rb.get_style_context().add_class("btn-success")
        rb.connect("clicked", lambda *_: trigger_system_reboot())
        btns.pack_start(rb, False, False, 0)

        stay = Gtk.Button(label="Continue Using Live Desktop")
        stay.get_style_context().add_class("btn-subtle")
        stay.connect("clicked", lambda *_: Gtk.main_quit())
        btns.pack_start(stay, False, False, 0)
        box.pack_start(btns, False, False, 0)
        return box

    def _append_log(self, line: str) -> None:
        end = self.log_buf.get_end_iter()
        self.log_buf.insert(end, line)
        mark = self.log_buf.create_mark(None, self.log_buf.get_end_iter(), False)
        self.log_view.scroll_to_mark(mark, 0.0, False, 0.0, 0.0)

    def _start_installation(self) -> None:
        self.installing = True
        self.home_btn.set_visible(False)
        self.prog_back_btn.set_visible(False)
        self.log_buf.set_text("")
        self.prog_bar.set_fraction(0.03)
        self.prog_bar.set_text("3%")
        self.prog_stage.set_text("Starting native UEFI installer engine...")
        self._set_wiz_step(3)

        cmd = [
            "/sbin/nilix-install",
            "--auto",
            "--disk",
            self.selected_disk,
            "--profile",
            self.selected_edition,
            "--hostname",
            self.hostname_val,
        ]
        if self.mirror_val:
            cmd.extend(["--mirror", self.mirror_val])

        est_mib = 1150
        for prof, _t, _d, em in EDITIONS:
            if prof == self.selected_edition:
                est_mib = em
                break

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    frac = None
                    stage_txt = None
                    if "[1/6]" in line:
                        frac, stage_txt = 0.08, "Step 1/6: Writing UEFI GPT partition table..."
                    elif "[2/6]" in line:
                        frac, stage_txt = 0.12, "Step 2/6: Formatting FAT32 UEFI ESP..."
                    elif "[3/6]" in line:
                        frac, stage_txt = 0.16, "Step 3/6: Formatting Ext3 JBD2 root partition..."
                    elif "[4/6]" in line:
                        frac, stage_txt = 0.18, "Step 4/6: Extracting & verifying GNU/glibc 2.41 rootfs..."
                    elif "extracted " in line:
                        m = re.search(r"extracted (\d+) entries \((\d+) MiB\)", line)
                        if m:
                            entries, mib = int(m.group(1)), int(m.group(2))
                            frac = min(0.88, 0.18 + 0.70 * (mib / max(1, est_mib)))
                            stage_txt = f"Step 4/6: Extracted {entries:,} files ({mib} MiB written & SHA-256 verified)..."
                    elif "[5/6]" in line:
                        frac, stage_txt = 0.90, "Step 5/6: Writing system configuration & fstab..."
                    elif "[6/6]" in line:
                        frac, stage_txt = 0.95, "Step 6/6: Installing UEFI bootloader & kernel..."
                    elif "NILIX-INSTALL-COMPLETE" in line:
                        frac, stage_txt = 1.0, "Installation complete!"

                    def ui_upd(l=line, f=frac, st=stage_txt) -> bool:
                        self._append_log(l)
                        if f is not None:
                            cur = self.prog_bar.get_fraction()
                            nf = max(cur, f)
                            self.prog_bar.set_fraction(nf)
                            self.prog_bar.set_text(f"{int(nf * 100)}%")
                        if st is not None:
                            self.prog_stage.set_text(st)
                        return False

                    GLib.idle_add(ui_upd)

                rc = proc.wait()

                def on_done() -> bool:
                    self.installing = False
                    self.home_btn.set_visible(True)
                    if rc == 0:
                        self.done_lbl.set_text(
                            f"Nilix OS ({self.selected_edition}) has been installed to {self.selected_disk} "
                            f"with hostname '{self.hostname_val}'. Click 'Reboot into Nilix OS' to boot "
                            f"straight into your installed desktop."
                        )
                        self._set_wiz_step(4)
                    else:
                        self.prog_stage.set_markup(
                            f"<span foreground='#f87171'><b>Installation failed (exit code {rc}). Review log above.</b></span>"
                        )
                        self.prog_back_btn.set_visible(True)
                    return False

                GLib.idle_add(on_done)
            except Exception as exc:
                def on_exc() -> bool:
                    self.installing = False
                    self.home_btn.set_visible(True)
                    self._append_log(f"ERROR: {exc}\n")
                    self.prog_back_btn.set_visible(True)
                    return False

                GLib.idle_add(on_exc)

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Page 3: System Rescue & Disk Repair Center (抢救盘)
    # ------------------------------------------------------------------
    def _build_rescue_page(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        outer.set_border_width(20)

        top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        lbl = Gtk.Label(label="Select Partition:")
        top.pack_start(lbl, False, False, 0)

        self.rescue_part_combo = Gtk.ComboBoxText()
        top.pack_start(self.rescue_part_combo, True, True, 0)

        ref_btn = Gtk.Button(label="Rescan Disks")
        ref_btn.get_style_context().add_class("btn-subtle")
        ref_btn.connect("clicked", lambda *_: self._refresh_rescue_parts())
        top.pack_end(ref_btn, False, False, 0)
        outer.pack_start(top, False, False, 0)

        # Action toolbar
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        for label, cls, fn in (
            ("Inspect Disks & GPT", "btn-subtle", self._rescue_inspect),
            ("Check & Repair FS (fsck)", "btn-primary", self._rescue_fsck),
            ("Mount & Chroot Shell", "btn-success", self._rescue_mount_chroot),
            ("Repair UEFI Bootloader", "btn-subtle", self._rescue_repair_esp),
            ("Open Rescue Terminal", "btn-subtle", lambda *_: spawn_detached(["/usr/bin/foot"])),
        ):
            b = Gtk.Button(label=label)
            b.get_style_context().add_class(cls)
            b.connect("clicked", fn)
            actions.pack_start(b, False, False, 0)
        outer.pack_start(actions, False, False, 0)

        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        self.rescue_view = Gtk.TextView()
        self.rescue_view.set_editable(False)
        self.rescue_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.rescue_view.get_style_context().add_class("log-view")
        self.rescue_buf = self.rescue_view.get_buffer()
        sw.add(self.rescue_view)
        outer.pack_start(sw, True, True, 0)
        return outer

    def _rescue_log(self, text: str) -> None:
        end = self.rescue_buf.get_end_iter()
        self.rescue_buf.insert(end, text)
        mark = self.rescue_buf.create_mark(None, self.rescue_buf.get_end_iter(), False)
        self.rescue_view.scroll_to_mark(mark, 0.0, False, 0.0, 0.0)

    def _run_rescue_cmd(self, title: str, cmd: list[str]) -> None:
        self._rescue_log(f"\n=== {title} ===\n$ {' '.join(cmd)}\n")

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    GLib.idle_add(lambda l=line: (self._rescue_log(l), False)[1])
                rc = proc.wait()
                GLib.idle_add(lambda: (self._rescue_log(f"[exit={rc}]\n"), False)[1])
            except Exception as exc:
                GLib.idle_add(lambda: (self._rescue_log(f"ERROR: {exc}\n"), False)[1])

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_rescue_parts(self) -> None:
        self.rescue_part_combo.remove_all()
        parts = discover_partitions()
        if not parts:
            self.rescue_part_combo.append_text("(No partitions detected — click Inspect Disks)")
            self.rescue_part_combo.set_active(0)
        else:
            for dev, label in parts:
                self.rescue_part_combo.append(dev, label)
            self.rescue_part_combo.set_active(0)

    def _rescue_inspect(self, *_args) -> None:
        self._run_rescue_cmd(
            "Disk & Partition Overview",
            ["/bin/sh", "-c", "lsblk -f 2>/dev/null || true; echo; blkid 2>/dev/null || true; echo; /sbin/nilix-install list"],
        )

    def _rescue_fsck(self, *_args) -> None:
        part = self.rescue_part_combo.get_active_id()
        if not part:
            self._rescue_log("\nNo partition selected.\n")
            return
        self._run_rescue_cmd(
            f"Filesystem Check & Repair ({part})",
            [
                "/bin/sh",
                "-c",
                f'if blkid "{part}" 2>/dev/null | grep -qi vfat; then fsck.vfat -av "{part}"; '
                f'else e2fsck -fy "{part}"; fi',
            ],
        )

    def _rescue_mount_chroot(self, *_args) -> None:
        part = self.rescue_part_combo.get_active_id()
        if not part:
            self._rescue_log("\nNo root partition selected.\n")
            return
        script = (
            f'mkdir -p /mnt/rescue && mount "{part}" /mnt/rescue && '
            "for d in dev proc sys; do mkdir -p /mnt/rescue/$d && mount --bind /$d /mnt/rescue/$d 2>/dev/null || true; done; "
            'echo "[nilix-rescue] Mounted ' + part + ' on /mnt/rescue — launching chroot shell..."; '
            "exec /usr/bin/foot -e /bin/sh -c 'chroot /mnt/rescue /bin/bash -l || chroot /mnt/rescue /bin/sh'"
        )
        self._rescue_log(f"\n=== Mounting {part} on /mnt/rescue & opening chroot terminal ===\n")
        spawn_detached(["/bin/sh", "-c", script])

    def _rescue_repair_esp(self, *_args) -> None:
        part = self.rescue_part_combo.get_active_id()
        if not part:
            self._rescue_log("\nSelect the FAT32 ESP partition (e.g. /dev/vda1) first.\n")
            return
        script = (
            f'mkdir -p /mnt/rescue-esp && mount -t vfat "{part}" /mnt/rescue-esp && '
            "mkdir -p /mnt/rescue-esp/EFI/BOOT /mnt/rescue-esp/loader && "
            "cp /boot/BOOTX64.EFI /mnt/rescue-esp/EFI/BOOT/BOOTX64.EFI && "
            "cp /boot/kernel.elf /mnt/rescue-esp/kernel.elf && "
            "sync && umount /mnt/rescue-esp && "
            'echo "[nilix-rescue] Reinstalled BOOTX64.EFI & kernel.elf to ' + part + ' successfully!"'
        )
        self._run_rescue_cmd(f"Repair UEFI Bootloader on {part}", ["/bin/sh", "-c", script])


def main() -> int:
    parser = argparse.ArgumentParser(description="Nilix OS Live Welcome, Installer & Rescue Hub")
    parser.add_argument("--welcome", action="store_true")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--rescue", action="store_true")
    args = parser.parse_args()

    mode = "welcome"
    if args.install:
        mode = "installer"
    elif args.rescue:
        mode = "rescue"

    NilixDesktopHub(initial_mode=mode)
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
