#!/usr/bin/env python3
"""Nilix OS Arch-Style Multi-Edition UEFI Image Builder.

Builds deterministic, UEFI-bootable GPT + FAT32 ESP + Ext3 JBD2 images for
Nilix OS editions backed by real upstream musl userspace packages (Alpine v3.22
`x86_64-linux-musl` + Nilix system suite):

  - `base`    : Arch-style Minimal/Base CLI (BusyBox + apk-tools + nilix-init/install)
  - `x11`     : Full upstream X11 Desktop (X.Org 21 fbdev/evdev + Openbox Onyx + Tint2 + XTerm)
  - `wayland` : Full upstream Wayland Desktop (seatd + Weston 14 DRM/Pixman + weston-terminal + foot)

Outputs under `--out-dir`:
  - `nilix-<ver>-<edition>-x86_64.img`           (bootable UEFI GPT raw disk)
  - `nilix-<ver>-<edition>-x86_64.qcow2`         (compressed QEMU/KVM image, if qemu-img present)
  - `nilix-<ver>-<edition>-x86_64-rootfs.tar.gz` (deterministic rootfs tarball)
  - `SHA256SUMS.txt` & `MANIFEST.json`
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts/distro"))
sys.path.insert(0, str(REPO_ROOT / "userspace/rootfs"))
import build_live_iso  # noqa: E402
import build_release_images  # noqa: E402
import fetch_alpine_sysroot  # noqa: E402
import registry as distro_registry  # noqa: E402

DISTRO_REGISTRY = distro_registry.DistroRegistry(REPO_ROOT / "distro")
_MUSL_SUBSTRATE = DISTRO_REGISTRY.substrates["musl-alpine-3.22"]
VALID_EDITIONS = ("base", "x11", "wayland")
_MUSL_PRESETS: dict[str, distro_registry.ResolvedProfile] = {
    ed: DISTRO_REGISTRY.resolve_preset(f"musl-{ed}") for ed in VALID_EDITIONS
}
ROOT_SIZE_MB: dict[str, int] = {ed: _MUSL_PRESETS[ed].root_size_mb for ed in VALID_EDITIONS}

# Trim only documentation/manpages so every installed package's runtime shared
# libraries match `/lib/apk/db/installed` and its declared `so:` provides.
TRIM_GLOBS: tuple[str, ...] = _MUSL_SUBSTRATE.trim_globs

def _block_overlay_text(block_id: str, target: str) -> str:
    blk = DISTRO_REGISTRY.blocks[block_id]
    for mf in blk.files:
        if mf.target == target and (not mf.substrates or _MUSL_SUBSTRATE.id in mf.substrates):
            return mf.source_abs.read_text(encoding="utf-8")
    raise KeyError(f"missing overlay {target!r} in block {block_id!r} for {_MUSL_SUBSTRATE.id}")


XORG_CONF = _block_overlay_text("display.x11", "/etc/X11/xorg.conf")
WESTON_INI = _block_overlay_text("display.wayland", "/etc/xdg/weston/weston.ini")

XRESOURCES = """XTerm*faceName: DejaVu Sans Mono
XTerm*faceSize: 11
XTerm*renderFont: true
XTerm*utf8: 1
XTerm*saveLines: 2048
XTerm*scrollBar: false
XTerm*background: #0d1117
XTerm*foreground: #e6edf3
XTerm*cursorColor: #58a6ff
XTerm*color0: #161b22
XTerm*color1: #f85149
XTerm*color2: #3fb950
XTerm*color3: #d29922
XTerm*color4: #58a6ff
XTerm*color5: #bc8cff
XTerm*color6: #39c5cf
XTerm*color7: #b1bac4
XTerm*color8: #6e7681
XTerm*color9: #ff7b72
XTerm*color10: #56d364
XTerm*color11: #e3b341
XTerm*color12: #79c0ff
XTerm*color13: #d2a8ff
XTerm*color14: #56d4dd
XTerm*color15: #ffffff
"""

def render_openbox_menu_xml(has_firefox: bool, has_netsurf: bool) -> str:
    browser_items = ""
    if has_firefox:
        browser_items += (
            '  <item label="Firefox Browser">\n'
            '    <action name="Execute"><command>/usr/bin/nilix-firefox</command></action>\n'
            "  </item>\n"
        )
    if has_netsurf:
        browser_items += (
            '  <item label="NetSurf Browser">\n'
            '    <action name="Execute"><command>netsurf</command></action>\n'
            "  </item>\n"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<openbox_menu xmlns="http://openbox.org/3.4/menu">\n'
        '<menu id="root-menu" label="Nilix OS">\n'
        '  <item label="Terminal (XTerm)">\n'
        '    <action name="Execute"><command>xterm -title "Nilix Terminal" -e /bin/sh -l</command></action>\n'
        "  </item>\n"
        f"{browser_items}"
        '  <item label="System Monitor (top)">\n'
        '    <action name="Execute"><command>xterm -title "Nilix Top" -e top</command></action>\n'
        "  </item>\n"
        '  <item label="System Info">\n'
        '    <action name="Execute"><command>xterm -title "Nilix System Info" -e /bin/sh -c "/usr/bin/nilix-fetch; exec /bin/sh -l"</command></action>\n'
        "  </item>\n"
        "  <separator />\n"
        '  <item label="Reconfigure Openbox">\n'
        '    <action name="Reconfigure" />\n'
        "  </item>\n"
        '  <item label="Exit X11 Session">\n'
        '    <action name="Exit"><prompt>no</prompt></action>\n'
        "  </item>\n"
        "</menu>\n"
        "</openbox_menu>\n"
    )

TINT2RC = """# Nilix OS Arch-style Dark Panel
rounded = 0
border_width = 0
background_color = #161b22 96
border_color = #30363d 100

rounded = 4
border_width = 1
background_color = #21262d 100
border_color = #30363d 100

rounded = 4
border_width = 1
background_color = #1f6feb 100
border_color = #58a6ff 100

panel_items = T S C
panel_size = 100% 34
panel_margin = 0 0
panel_padding = 8 4 8
panel_background_id = 1
panel_position = bottom center horizontal
panel_layer = top
panel_window_name = tint2
strut_policy = follow_size

taskbar_mode = single_desktop
taskbar_padding = 4 2 6
taskbar_background_id = 0
task_maximum_size = 240 28
task_padding = 10 4 6
task_font = DejaVu Sans 10
task_font_color = #c9d1d9 100
task_active_font_color = #ffffff 100
task_background_id = 2
task_active_background_id = 3
mouse_left = toggle_iconify
mouse_middle = close

time1_format = %H:%M  %Y-%m-%d
time1_font = DejaVu Sans Bold 10
clock_font_color = #e6edf3 100
clock_padding = 10 4
clock_background_id = 2
"""

FOOT_INI = """[main]
font=DejaVu Sans Mono:size=11
title=Nilix OS — Wayland Terminal
shell=/bin/sh -l
pad=10x8

[colors]
background=0d1117
foreground=c9d1d9
regular0=161b22
regular1=ff7b72
regular2=3fb950
regular3=d29922
regular4=58a6ff
regular5=bc8cff
regular6=39c5cf
regular7=b1bac4

[tweak]
max-shm-pool-size-mb=0
"""


def _write_text(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, mode)


def trim_sysroot(root: Path) -> None:
    for pattern in TRIM_GLOBS:
        for match in sorted(root.glob(pattern)):
            if match.is_symlink() or match.is_file():
                match.unlink()
            elif match.is_dir():
                shutil.rmtree(match)


def configure_edition_rootfs(
    rootfs: Path,
    edition: str,
    version: str,
    dist_dir: Path,
    staged_efi: Path,
    staged_kernel: Path,
    esp_uuid: uuid.UUID,
    root_uuid: uuid.UUID,
    profile: distro_registry.ResolvedProfile | None = None,
) -> None:
    active_profile = profile if profile is not None else _MUSL_PRESETS[edition]
    # Ensure core FHS directories exist.
    for d in (
        "bin",
        "sbin",
        "usr/bin",
        "usr/sbin",
        "etc/nilix/services",
        "boot",
        "dev",
        "proc",
        "sys",
        "run",
        "tmp",
        "mnt",
        "root",
        "var/log",
        "var/tmp",
    ):
        (rootfs / d).mkdir(parents=True, exist_ok=True)
    os.chmod(rootfs / "tmp", 0o1777)
    os.chmod(rootfs / "var/tmp", 0o1777)

    # Install Nilix native system suite + boot payloads (for nilix-install).
    for rel, mode in (
        ("sbin/nilix-init", 0o755),
        ("sbin/nilix-net", 0o755),
        ("sbin/nilix-install", 0o755),
        ("usr/bin/nilixctl", 0o755),
        ("usr/bin/nilix-sh", 0o755),
        ("usr/bin/nilix-run", 0o755),
    ):
        src = dist_dir / rel
        if src.is_file():
            build_live_iso._copy_file_mode(src, rootfs / rel, mode)
    build_live_iso._copy_file_mode(staged_efi, rootfs / "boot/BOOTX64.EFI", 0o644)
    build_live_iso._copy_file_mode(staged_kernel, rootfs / "boot/kernel.elf", 0o644)

    hostname = f"nilix-{edition}"
    _write_text(
        rootfs / "etc/os-release",
        f'NAME="Nilix OS"\n'
        f'PRETTY_NAME="Nilix OS {version} ({edition})"\n'
        f"ID=nilix\n"
        f'VERSION_ID="{version}"\n'
        f"EDITION={edition}\n",
    )
    _write_text(rootfs / "etc/hostname", f"{hostname}\n")
    _write_text(rootfs / "etc/hosts", f"127.0.0.1 localhost {hostname}\n::1 localhost\n")
    machine_id = root_uuid.hex
    _write_text(rootfs / "etc/machine-id", f"{machine_id}\n")
    _write_text(rootfs / "var/lib/dbus/machine-id", f"{machine_id}\n")
    _write_text(
        rootfs / "etc/fstab",
        f"PARTUUID={root_uuid} / ext3 defaults,rw 0 1\n"
        f"PARTUUID={esp_uuid} /boot/efi vfat defaults,ro 0 2\n"
        "proc /proc proc defaults 0 0\n"
        "sysfs /sys sysfs defaults 0 0\n"
        "tmpfs /tmp tmpfs defaults 0 0\n"
        "tmpfs /run tmpfs defaults 0 0\n"
        "tmpfs /dev/shm tmpfs defaults 0 0\n",
    )
    _write_text(
        rootfs / "etc/nilix/network.conf",
        "# Nilix network configuration (QEMU SLIRP default)\n"
        "interface = eth0\n"
        "address = 10.0.2.15/24\n"
        "gateway = 10.0.2.2\n"
        "dns = 10.0.2.3\n"
        f"hostname = {hostname}\n",
    )
    _write_text(
        rootfs / "etc/nilix/services/00-network.conf",
        "name = network\n"
        "description = Bring up loopback and primary Ethernet interface via nilix-net\n"
        "type = oneshot\n"
        "exec = /sbin/nilix-net up --config /etc/nilix/network.conf\n"
        "restart = no\n"
        "enabled = true\n",
    )
    _write_text(
        rootfs / "usr/sbin/nilix-firewall-client",
        "#!/bin/sh\n"
        "set -e\n"
        "[ -w /proc/net/firewall ] || exit 0\n"
        "printf 'allow udp dport 53\\n' > /proc/net/firewall\n"
        "printf 'allow tcp dport 53\\n' > /proc/net/firewall\n"
        "printf 'allow tcp dport 80\\n' > /proc/net/firewall\n"
        "printf 'allow tcp dport 443\\n' > /proc/net/firewall\n"
        "printf 'allow udp dport 443\\n' > /proc/net/firewall\n"
        "printf 'allow icmp\\n' > /proc/net/firewall\n",
        0o755,
    )
    _write_text(
        rootfs / "etc/nilix/services/01-firewall.conf",
        "name = firewall\n"
        "description = Open standard client outbound ports (DNS, HTTP, HTTPS, ICMP)\n"
        "type = oneshot\n"
        "exec = /usr/sbin/nilix-firewall-client\n"
        "restart = no\n"
        "enabled = true\n",
    )
    if not (rootfs / "etc/passwd").is_file():
        _write_text(rootfs / "etc/passwd", "root:x:0:0:root:/root:/bin/sh\n")
    if not (rootfs / "etc/group").is_file():
        _write_text(rootfs / "etc/group", "root:x:0:\nvideo:x:27:root\ninput:x:28:root\n")
    if not (rootfs / "etc/nsswitch.conf").is_file():
        _write_text(rootfs / "etc/nsswitch.conf", "hosts: files dns\n")
    usr_bin_env = rootfs / "usr/bin/env"
    if not usr_bin_env.exists() and not usr_bin_env.is_symlink():
        if (rootfs / "bin/env").exists() or (rootfs / "bin/env").is_symlink():
            usr_bin_env.parent.mkdir(parents=True, exist_ok=True)
            os.symlink("/bin/env", usr_bin_env)

    display_desc = {
        "base": "Console / CLI (BusyBox + apk-tools)",
        "x11": "X.Org X Server 21 (fbdev + evdev) + Openbox Onyx + Tint2 + XTerm",
        "wayland": "Weston 14 (DRM/KMS + Pixman + seatd) + weston-terminal + Foot",
    }[edition]

    _write_text(
        rootfs / "usr/bin/nilix-fetch",
        "#!/bin/sh\n"
        "printf '\\033[1;36m'\n"
        "cat << 'ART'\n"
        "        _   _ _ _ _        ___  ____\n"
        "       | \\ | (_) (_)_  __ / _ \\/ ___|\n"
        "       |  \\| | | | \\ \\/ /| | | \\___ \\\n"
        "       | |\\  | | | |>  < | |_| |___) |\n"
        "       |_| \\_|_|_|_/_/\\_\\ \\___/|____/\n"
        "ART\n"
        "printf '\\033[0m\\n'\n"
        f"printf '  \\033[1;34mOS:\\033[0m       Nilix OS {version} (x86_64 musl, edition={edition})\\n'\n"
        "printf '  \\033[1;34mKernel:\\033[0m   %s\\n' \"$(uname -sr)\"\n"
        f"printf '  \\033[1;34mDesktop:\\033[0m  {display_desc}\\n'\n"
        "printf '  \\033[1;34mPackages:\\033[0m BusyBox + apk-tools + Alpine v3.22 musl ecosystem\\n\\n'\n",
        0o755,
    )
    _write_text(
        rootfs / "etc/profile",
        "export HOME=/root\n"
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
        "export TERM=xterm-256color\n"
        "export PS1='\\[\\033[1;36m\\]root@nilix\\[\\033[0m\\]:\\[\\033[1;34m\\]\\w\\[\\033[0m\\]# '\n"
        "[ -x /usr/bin/nilix-fetch ] && /usr/bin/nilix-fetch\n",
    )

    if (rootfs / "usr/bin/firefox").exists() or (rootfs / "usr/lib/firefox/firefox").exists():
        _write_text(
            rootfs / "usr/share/nilix/welcome.html",
            "<!doctype html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            "  <meta charset=\"utf-8\">\n"
            "  <title>Welcome to Nilix OS</title>\n"
            "  <style>\n"
            "    body { margin: 0; font-family: 'DejaVu Sans', sans-serif; background: #0d1117; color: #e6edf3; }\n"
            "    .wrap { max-width: 820px; margin: 48px auto; padding: 32px; background: #161b22; border: 1px solid #30363d; border-radius: 12px; }\n"
            "    h1 { margin-top: 0; color: #58a6ff; }\n"
            "    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; background: #1f6feb; color: #fff; font-size: 13px; margin-right: 8px; }\n"
            "    ul { line-height: 1.8; }\n"
            "    code { background: #0d1117; padding: 2px 6px; border-radius: 4px; color: #79c0ff; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <div class=\"wrap\">\n"
            "    <h1>Nilix OS Workstation + Firefox 142</h1>\n"
            "    <p><span class=\"badge\">x86_64 Rust Kernel</span><span class=\"badge\">X.Org 21 + Openbox</span><span class=\"badge\">Multi-Process Firefox 142</span></p>\n"
            "    <p>Firefox 142 (WebRender Software) is running natively on Nilix OS with full multi-process IPC (<code>Socket Process</code>, <code>Web Content</code>, <code>WebExtensions</code>).</p>\n"
            "    <ul>\n"
            "      <li>Toolchains pre-installed: <code>gcc</code>, <code>g++</code>, <code>rustc</code>, <code>cargo</code>, <code>python3</code>, <code>git</code>, <code>make</code>, <code>vim</code>, <code>curl</code></li>\n"
            "      <li>Try typing any URL in the address bar above (e.g. <code>https://example.com</code>).</li>\n"
            "    </ul>\n"
            "  </div>\n"
            "</body>\n"
            "</html>\n",
        )
        _write_text(
            rootfs / "usr/lib/firefox/defaults/pref/nilix.js",
            'pref("gfx.webrender.software", true);\n'
            'pref("layers.acceleration.disabled", true);\n'
            'pref("browser.shell.checkDefaultBrowser", false);\n'
            'pref("browser.startup.homepage_override.mstone", "ignore");\n'
            'pref("datareporting.policy.dataSubmissionEnabled", false);\n'
            'pref("toolkit.telemetry.reportingpolicy.firstRun", false);\n'
            'pref("toolkit.telemetry.enabled", false);\n'
            'pref("browser.aboutwelcome.enabled", false);\n'
            'pref("security.sandbox.content.level", 0);\n'
            'pref("security.sandbox.socket.process.level", 0);\n'
            'pref("security.sandbox.rdd.process.level", 0);\n'
            'pref("media.rdd-process.enabled", false);\n'
            'pref("dom.ipc.forkserver.enable", false);\n'
            'pref("dom.ipc.processPrelaunch.enabled", false);\n'
            'pref("dom.ipc.processCount", 2);\n'
            'pref("dom.ipc.processCount.webIsolated", 1);\n'
            'pref("network.dns.disableIPv6", true);\n'
            'pref("network.captive-portal-service.enabled", false);\n'
            'pref("network.connectivity-service.enabled", false);\n'
            'pref("app.update.auto", false);\n'
            'pref("app.normandy.enabled", false);\n'
            'pref("extensions.update.enabled", false);\n'
            'pref("extensions.getAddons.cache.enabled", false);\n'
            'pref("media.gmp-gmpopenh264.enabled", false);\n'
            'pref("media.gmp-manager.updateEnabled", false);\n'
            'pref("browser.safebrowsing.malware.enabled", false);\n'
            'pref("browser.safebrowsing.phishing.enabled", false);\n'
            'pref("browser.safebrowsing.downloads.enabled", false);\n',
        )
        _write_text(
            rootfs / "usr/bin/nilix-firefox",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            "export NO_AT_BRIDGE=1\n"
            "export MOZ_DISABLE_CONTENT_SANDBOX=1\n"
            "export MOZ_DISABLE_RDD_SANDBOX=1\n"
            "export MOZ_DISABLE_GMP_SANDBOX=1\n"
            "export MOZ_DISABLE_SOCKET_PROCESS_SANDBOX=1\n"
            "export MOZ_DISABLE_UTILITY_SANDBOX=1\n"
            "export MOZ_ENABLE_WAYLAND=0\n"
            "export LIBGL_ALWAYS_SOFTWARE=1\n"
            "mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "mkdir -p /run/user/0 /root/.mozilla/nilix-profile /var/cache/fontconfig\n"
            "chmod 0700 /run/user/0\n"
            "if [ ! -f /root/.mozilla/nilix-profile/user.js ]; then\n"
            "    cp /usr/lib/firefox/defaults/pref/nilix.js /root/.mozilla/nilix-profile/user.js 2>/dev/null || true\n"
            "    sed -i 's/^pref(/user_pref(/' /root/.mozilla/nilix-profile/user.js 2>/dev/null || true\n"
            "fi\n"
            "if [ -x /usr/bin/glib-compile-schemas ] && [ -d /usr/share/glib-2.0/schemas ] && [ ! -f /usr/share/glib-2.0/schemas/gschemas.compiled ]; then\n"
            "    /usr/bin/glib-compile-schemas /usr/share/glib-2.0/schemas >/dev/null 2>&1 || true\n"
            "fi\n"
            "if [ -x /usr/bin/gdk-pixbuf-query-loaders ] && [ ! -f /usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache ]; then\n"
            "    /usr/bin/gdk-pixbuf-query-loaders --update-cache >/dev/null 2>&1 || true\n"
            "fi\n"
            'if [ "$#" -eq 0 ]; then\n'
            '    set -- file:///usr/share/nilix/welcome.html\n'
            "fi\n"
            "if [ -x /usr/bin/dbus-run-session ]; then\n"
            '    exec /usr/bin/dbus-run-session -- /usr/bin/firefox --no-remote --profile /root/.mozilla/nilix-profile "$@"\n'
            "fi\n"
            'exec /usr/bin/firefox --no-remote --profile /root/.mozilla/nilix-profile "$@"\n',
            0o755,
        )

    if edition == "x11":
        has_firefox = (rootfs / "usr/bin/firefox").exists() or (
            rootfs / "usr/lib/firefox/firefox"
        ).exists()
        has_netsurf = (rootfs / "usr/bin/netsurf").exists() or (
            rootfs / "usr/bin/netsurf-gtk3"
        ).exists()
        _write_text(rootfs / "root/.Xresources", XRESOURCES)
        _write_text(
            rootfs / "root/.config/openbox/menu.xml",
            render_openbox_menu_xml(has_firefox=has_firefox, has_netsurf=has_netsurf),
        )
        ob_sys_rc = rootfs / "etc/xdg/openbox/rc.xml"
        if ob_sys_rc.is_file():
            rc_txt = ob_sys_rc.read_text(encoding="utf-8")
            rc_txt = rc_txt.replace("<name>Clearlooks</name>", "<name>Onyx</name>")
            rc_txt = rc_txt.replace("<name>sans</name>", "<name>DejaVu Sans</name>")
            rc_txt = rc_txt.replace("<size>8</size>", "<size>10</size>")
            rc_txt = rc_txt.replace("<size>9</size>", "<size>10</size>")
            _write_text(rootfs / "root/.config/openbox/rc.xml", rc_txt)
        _write_text(rootfs / "root/.config/tint2/tint2rc", TINT2RC)
        _write_text(
            rootfs / "root/.xinitrc",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export DISPLAY=:0\n"
            "[ -f /root/.Xresources ] && xrdb -merge /root/.Xresources\n"
            'xsetroot -solid "#0d1117" -cursor_name left_ptr\n'
            "openbox --config-file /root/.config/openbox/rc.xml >/var/log/openbox.log 2>&1 &\n"
            "OBPID=$!\n"
            "sleep 0.4\n"
            "tint2 -c /root/.config/tint2/tint2rc >/var/log/tint2.log 2>&1 &\n"
            'xterm -title "Nilix OS — Terminal" -geometry 96x28+140+80 -e /bin/sh -l >/var/log/xterm.log 2>&1 &\n'
            'wait "$OBPID"\n',
            0o755,
        )
        _write_text(
            rootfs / "usr/bin/startx-nilix",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export DISPLAY=:0\n"
            "export XDG_RUNTIME_DIR=/run\n"
            "mkdir -p /tmp/.X11-unix /var/log /var/cache/fontconfig\n"
            "chmod 1777 /tmp /tmp/.X11-unix\n"
            "rm -f /tmp/.X0-lock /tmp/.X11-unix/X0\n"
            "/usr/libexec/Xorg :0 -config /etc/X11/xorg.conf -nolisten tcp -noreset -logfile /var/log/Xorg.0.log vt1 >/var/log/xorg-stdout.log 2>&1 &\n"
            "XPID=$!\n"
            "# Warm fontconfig and GLib schema caches once while Xorg initializes so\n"
            "# openbox, tint2, xterm, and Firefox do not race scanning fonts cold.\n"
            "if [ -x /usr/bin/fc-cache ] && [ -z \"$(ls -A /var/cache/fontconfig 2>/dev/null)\" ]; then\n"
            "    /usr/bin/fc-cache >/dev/null 2>&1 || true\n"
            "fi\n"
            "if [ -x /usr/bin/glib-compile-schemas ] && [ -d /usr/share/glib-2.0/schemas ] && [ ! -f /usr/share/glib-2.0/schemas/gschemas.compiled ]; then\n"
            "    /usr/bin/glib-compile-schemas /usr/share/glib-2.0/schemas >/dev/null 2>&1 || true\n"
            "fi\n"
            "if [ -x /usr/bin/gdk-pixbuf-query-loaders ] && [ ! -f /usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache ]; then\n"
            "    /usr/bin/gdk-pixbuf-query-loaders --update-cache >/dev/null 2>&1 || true\n"
            "fi\n"
            "i=0\n"
            'while [ ! -S /tmp/.X11-unix/X0 ] && [ "$i" -lt 60 ]; do sleep 0.2; i=$((i + 1)); done\n'
            "if [ ! -S /tmp/.X11-unix/X0 ]; then\n"
            "    cat /var/log/Xorg.0.log 2>/dev/null || true\n"
            '    kill "$XPID" 2>/dev/null || true; exit 1\n'
            "fi\n"
            'echo "[nilix-desktop] X11 display :0 ready"\n'
            "/root/.xinitrc\n"
            'kill "$XPID" 2>/dev/null || true\n',
            0o755,
        )
        _write_text(
            rootfs / "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "if grep -q 'nilix.gui=1' /proc/cmdline 2>/dev/null; then\n"
            "    /usr/bin/startx-nilix\n"
            "fi\n"
            "exec /bin/sh -l\n",
            0o755,
        )
    elif edition == "wayland":
        _write_text(rootfs / "etc/xdg/foot/foot.ini", FOOT_INI)
        _write_text(
            rootfs / "usr/bin/start-weston-nilix",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            "export SEATD_SOCK=/run/seatd.sock\n"
            "export LIBSEAT_BACKEND=seatd\n"
            'mkdir -p "$XDG_RUNTIME_DIR" /var/log /run/udev/data /var/cache/fontconfig\n'
            'chmod 0700 "$XDG_RUNTIME_DIR"\n'
            "printf 'I:1\\nE:ID_INPUT=1\\nE:ID_INPUT_KEYBOARD=1\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c13:64\n"
            "printf 'I:2\\nE:ID_INPUT=1\\nE:ID_INPUT_MOUSE=1\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c13:65\n"
            "printf 'I:3\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c226:0\n"
            'if [ -z "$(ls -A /var/cache/fontconfig 2>/dev/null)" ]; then\n'
            "    fc-cache -f >/dev/null 2>&1 || true\n"
            "fi\n"
            "rm -f /run/seatd.sock\n"
            "/usr/bin/seatd -u root -g root >/var/log/seatd.log 2>&1 &\n"
            "SEATPID=$!\n"
            "sleep 0.3\n"
            "/usr/bin/weston --backend=drm --renderer=pixman --socket=wayland-0 --config=/etc/xdg/weston/weston.ini --log=/var/log/weston.log >/var/log/weston-stdout.log 2>&1 &\n"
            "WPID=$!\n"
            "i=0\n"
            'while [ ! -S "$XDG_RUNTIME_DIR/wayland-0" ] && [ "$i" -lt 40 ]; do sleep 0.2; i=$((i + 1)); done\n'
            'if [ -S "$XDG_RUNTIME_DIR/wayland-0" ]; then\n'
            '    echo "[nilix-desktop] Wayland display wayland-0 ready"\n'
            "    sleep 1.2\n"
            "    WAYLAND_DISPLAY=wayland-0 /usr/bin/foot >/var/log/foot.log 2>&1 &\n"
            "else\n"
            "    cat /var/log/weston.log /var/log/seatd.log 2>/dev/null || true\n"
            '    kill "$WPID" "$SEATPID" 2>/dev/null || true; exit 1\n'
            "fi\n"
            'wait "$WPID"\n'
            'kill "$SEATPID" 2>/dev/null || true\n',
            0o755,
        )
        _write_text(
            rootfs / "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "if grep -q 'nilix.gui=1' /proc/cmdline 2>/dev/null; then\n"
            "    /usr/bin/start-weston-nilix\n"
            "fi\n"
            "exec /bin/sh -l\n",
            0o755,
        )
    else:
        _write_text(
            rootfs / "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "exec /bin/sh -l\n",
            0o755,
        )
    distro_registry.install_managed_files(rootfs, active_profile)


def build_edition_nilix_cfg(
    edition: str,
    version: str,
    root_uuid: uuid.UUID,
    timeout_secs: int = 3,
    *,
    kernel_sha256: str | None = None,
    profile: distro_registry.ResolvedProfile | None = None,
) -> str:
    active_profile = profile if profile is not None else _MUSL_PRESETS[edition]
    sha_line = f"    kernel_sha256 {kernel_sha256.lower()}\n" if kernel_sha256 else ""
    extra_tokens = f" {' '.join(active_profile.cmdline_append)}" if active_profile.cmdline_append else ""
    if edition in ("x11", "wayland"):
        label = "X11 (Xorg 21 + Openbox + Tint2)" if edition == "x11" else "Wayland (Weston 14 + seatd)"
        return (
            f"# Nilix OS {version} ({edition}) UEFI Boot Configuration (Schema v2)\n"
            "schema 2\n"
            f"timeout {timeout_secs}\n"
            "default g0001\n"
            "known_good g0001\n\n"
            f"entry Nilix OS {version} Desktop - {label} (g0001)\n"
            "    id g0001\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init{extra_tokens} nilix.gen=g0001\n\n"
            f"entry Nilix OS {version} Console Shell (BusyBox + apk)\n"
            "    id g0001-cli\n"
            "    role console\n"
            "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.gen=g0001\n\n"
            f"entry Nilix OS {version} Recovery Shell\n"
            "    id recovery\n"
            "    role recovery\n"
            "    kernel \\nilix\\fallback\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
        )
    return (
        f"# Nilix OS {version} Minimal/Base UEFI Boot Configuration (Schema v2)\n"
        "schema 2\n"
        f"timeout {timeout_secs}\n"
        "default g0001\n"
        "known_good g0001\n\n"
        f"entry Nilix OS {version} Base (BusyBox + apk, g0001)\n"
        "    id g0001\n"
        "    role known-good\n"
        "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init{extra_tokens} nilix.gen=g0001\n\n"
        f"entry Nilix OS {version} Recovery Shell\n"
        "    id recovery\n"
        "    role recovery\n"
        "    kernel \\nilix\\fallback\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
    )


APK_EXTRA_PKGS = ("alpine-keys", "ca-certificates-bundle")
APK_INDEX_FIELD_ORDER = ("C", "P", "V", "A", "S", "I", "T", "U", "L", "o", "m", "t", "c", "D", "p", "i", "k")


def _apk_sha1_token(data: bytes) -> str:
    return "Q1" + base64.b64encode(hashlib.sha1(data).digest()).decode("ascii")


APK_CONTROL_SCRIPTS = (
    ".pre-install",
    ".post-install",
    ".pre-deinstall",
    ".post-deinstall",
    ".pre-upgrade",
    ".post-upgrade",
    ".trigger",
)


def validate_musl_exclusions(
    profile: distro_registry.ResolvedProfile,
    resolved_apk: list[dict[str, str]] | None = None,
) -> None:
    """Reject exclusions that conflict with mandatory Alpine bootstrap or resolved deps."""
    bootstrap_pkgs = set(fetch_alpine_sysroot.PROFILES["base"])
    bootstrap_overlap = sorted(bootstrap_pkgs & set(profile.excluded_packages))
    if bootstrap_overlap:
        raise ValueError(
            f"cannot exclude mandatory musl bootstrap packages: {bootstrap_overlap}"
        )
    if resolved_apk is not None:
        pulled_excluded = sorted(
            {meta["P"] for meta in resolved_apk} & set(profile.excluded_packages)
        )
        if pulled_excluded:
            raise ValueError(
                f"excluded packages were pulled in as Alpine dependencies: {pulled_excluded}"
            )


def _compute_apk_index_snapshot(cache_dir: Path) -> str:
    h = hashlib.sha256()
    for repo in _MUSL_SUBSTRATE.components:
        idx_path = cache_dir / repo / "APKINDEX.tar.gz"
        if not idx_path.is_file():
            return f"unpinned:{_MUSL_SUBSTRATE.suite}/{_MUSL_SUBSTRATE.arch}"
        h.update(f"{repo}\0".encode("utf-8"))
        h.update(idx_path.read_bytes())
    digest = h.hexdigest()
    if _MUSL_SUBSTRATE.index_sha256 is not None and digest == _MUSL_SUBSTRATE.index_sha256:
        return _MUSL_SUBSTRATE.verified_snapshot
    return f"unpinned:sha256:{digest}"


def initialize_apk_database(
    rootfs: Path,
    edition: str,
    build_epoch: int,
    extra_pkgs: tuple[str, ...] = (),
    profile: distro_registry.ResolvedProfile | None = None,
) -> list[dict[str, str]]:
    """Initialize `/etc/apk` and `/lib/apk/db/{installed,triggers,scripts.tar}` for staged Alpine packages."""
    cache_dir = fetch_alpine_sysroot.DEFAULT_CACHE_DIR
    mirror = _MUSL_SUBSTRATE.mirror
    branch = _MUSL_SUBSTRATE.suite
    arch = _MUSL_SUBSTRATE.arch

    active_profile = (
        profile
        if profile is not None
        else _MUSL_PRESETS[edition].with_extra_install((*APK_EXTRA_PKGS, *extra_pkgs))
    )
    validate_musl_exclusions(active_profile)
    pkgs, provides = fetch_alpine_sysroot.load_apk_indexes(mirror, branch, arch, cache_dir)
    roots = list(active_profile.packages)
    resolved = fetch_alpine_sysroot.resolve_packages(roots, pkgs, provides)
    validate_musl_exclusions(active_profile, resolved)

    (rootfs / "etc/apk/protected_paths.d").mkdir(parents=True, exist_ok=True)
    (rootfs / "var/cache/apk").mkdir(parents=True, exist_ok=True)
    db_dir = rootfs / "lib/apk/db"
    db_dir.mkdir(parents=True, exist_ok=True)

    _write_text(rootfs / "etc/apk/arch", f"{arch}\n")
    _write_text(
        rootfs / "etc/apk/repositories",
        f"{mirror}/{branch}/main\n{mirror}/{branch}/community\n",
    )
    _write_text(rootfs / "etc/apk/world", "\n".join(sorted(set(roots))) + "\n")
    (db_dir / "lock").write_bytes(b"")

    stanzas: list[str] = []
    trigger_lines: list[str] = []
    script_entries: list[tuple[str, int, bytes]] = []
    for meta in resolved:
        lines: list[str] = []
        for field in APK_INDEX_FIELD_ORDER:
            val = meta.get(field)
            if val:
                lines.append(f"{field}:{val}")

        apk_path = cache_dir / meta["_repo"] / f"{meta['P']}-{meta['V']}.apk"
        dir_entries: dict[str, list[tuple[str, int, str | None]]] = {}
        dir_modes: dict[str, int] = {}
        if apk_path.is_file():
            streams = fetch_alpine_sysroot.iter_gzip_streams(apk_path.read_bytes())
            # Earlier gzip members hold .SIGN.* and the control tarball (.PKGINFO + scripts/triggers);
            # the final gzip member is the payload filesystem tarball.
            control_streams = streams[:-1] if len(streams) >= 2 else []
            for cstream in control_streams:
                with tarfile.open(fileobj=io.BytesIO(cstream), mode="r:") as ctf:
                    for cm in ctf.getmembers():
                        cname = cm.name
                        while cname.startswith("./"):
                            cname = cname[2:]
                        cname = cname.lstrip("/")
                        if cname == ".PKGINFO" and cm.isfile():
                            fobj = ctf.extractfile(cm)
                            if fobj is not None:
                                pkginfo = fobj.read().decode("utf-8", errors="replace")
                                pkg_triggers: list[str] = []
                                for pline in pkginfo.splitlines():
                                    if pline.startswith("triggers ="):
                                        rhs = pline.split("=", 1)[1].strip()
                                        if rhs:
                                            pkg_triggers.extend(rhs.split())
                                if pkg_triggers and meta.get("C"):
                                    trigger_lines.append(
                                        f"{meta['C']} {' '.join(pkg_triggers)}\n"
                                    )
                        elif cname in APK_CONTROL_SCRIPTS and cm.isfile() and meta.get("C"):
                            fobj = ctf.extractfile(cm)
                            if fobj is not None:
                                entry_name = f"{meta['P']}-{meta['V']}.{meta['C']}{cname}"
                                script_entries.append(
                                    (entry_name, (cm.mode & 0o7777) or 0o755, fobj.read())
                                )

            data_streams = [streams[-1]] if streams else []
            for stream in data_streams:
                with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as tf:
                    for member in tf.getmembers():
                        raw_name = member.name
                        while raw_name.startswith("./"):
                            raw_name = raw_name[2:]
                        raw_name = raw_name.lstrip("/")
                        if not raw_name or any(
                            raw_name == p or raw_name.startswith(p)
                            for p in fetch_alpine_sysroot.APK_META_PREFIXES
                        ):
                            continue
                        rel = Path(raw_name)
                        if rel.is_absolute() or ".." in rel.parts:
                            continue
                        target = rootfs / rel
                        if not target.exists() and not target.is_symlink():
                            continue
                        rel_posix = rel.as_posix()
                        if member.isdir():
                            dir_entries.setdefault(rel_posix, [])
                            dir_modes[rel_posix] = member.mode & 0o7777
                        elif member.isfile() or member.issym():
                            parent = rel.parent.as_posix()
                            if parent == ".":
                                parent = ""
                            dir_entries.setdefault(parent, [])
                            if member.issym():
                                checksum = _apk_sha1_token(member.linkname.encode("utf-8"))
                            else:
                                extracted = tf.extractfile(member)
                                checksum = (
                                    _apk_sha1_token(extracted.read())
                                    if extracted is not None
                                    else None
                                )
                            dir_entries[parent].append((rel.name, member.mode & 0o7777, checksum))

        for dir_path in sorted(dir_entries):
            lines.append(f"F:{dir_path}")
            dmode = dir_modes.get(dir_path, 0o755)
            if dir_path and dmode != 0o755:
                lines.append(f"M:0:0:{dmode:o}")
            for fname, fmode, checksum in sorted(dir_entries[dir_path]):
                lines.append(f"R:{fname}")
                if fmode != 0o644:
                    lines.append(f"a:0:0:{fmode:o}")
                if checksum:
                    lines.append(f"Z:{checksum}")
        stanzas.append("\n".join(lines))

    _write_text(db_dir / "installed", "\n\n".join(stanzas) + "\n\n")
    _write_text(db_dir / "triggers", "".join(sorted(trigger_lines)))
    scripts_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=scripts_tar_buf, mode="w:", format=tarfile.USTAR_FORMAT) as stf:
        for entry_name, mode, payload in sorted(script_entries, key=lambda item: item[0]):
            ti = tarfile.TarInfo(name=entry_name)
            ti.size = len(payload)
            ti.mode = mode
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            ti.mtime = build_epoch
            stf.addfile(ti, io.BytesIO(payload))
    (db_dir / "scripts.tar").write_bytes(scripts_tar_buf.getvalue())
    return resolved


def build_edition_images(
    edition: str,
    version: str,
    esp_dir: Path,
    out_dir: Path,
    dist_dir: Path,
    reuse_prebuilt_dist: bool = False,
    compress_raw_xz: bool = False,
    keep_raw: bool = True,
    extra_pkgs: tuple[str, ...] = (),
    root_size_mb: int | None = None,
    build_qcow2: bool = True,
    build_tarball: bool = True,
) -> dict[str, object]:
    if not keep_raw and not compress_raw_xz:
        raise ValueError("keep_raw=False requires compress_raw_xz=True")
    ver = build_live_iso.validate_release_version(version)
    efi_bin = esp_dir / "EFI/BOOT/BOOTX64.EFI"
    kernel_elf = esp_dir / "kernel.elf"
    for req in (efi_bin, kernel_elf):
        if not req.is_file():
            raise FileNotFoundError(f"missing {req} (run `make build` first)")

    build_epoch = int(os.environ.get("SOURCE_DATE_EPOCH", str(build_live_iso.DEFAULT_BUILD_EPOCH)))
    build_live_iso.ensure_system_dist(dist_dir, reuse_prebuilt=reuse_prebuilt_dist)
    out_dir.mkdir(parents=True, exist_ok=True)

    disk_guid = build_release_images.deterministic_uuid(f"nilix.os/disk/{edition}/{ver}")
    esp_uuid = build_release_images.deterministic_uuid(f"nilix.os/esp/{edition}/{ver}")
    root_uuid = build_release_images.deterministic_uuid(f"nilix.os/root/{edition}/{ver}")
    fs_uuid = build_release_images.deterministic_uuid(f"nilix.os/ext3/{edition}/{ver}")
    hash_seed = build_release_images.deterministic_uuid(f"nilix.os/ext3-seed/{edition}/{ver}")

    with tempfile.TemporaryDirectory(prefix=f"nilix-{edition}-") as td:
        td_p = Path(td)
        staged_efi = td_p / "BOOTX64.EFI"
        staged_kernel = td_p / "kernel.elf"
        shutil.copyfile(efi_bin, staged_efi)
        shutil.copyfile(kernel_elf, staged_kernel)
        strip_bin = shutil.which("strip")
        if strip_bin:
            subprocess.run([strip_bin, "--strip-unneeded", str(staged_kernel)], check=True)

        rootfs = td_p / "rootfs"
        preset_profile = _MUSL_PRESETS[edition].with_extra_install(
            (*APK_EXTRA_PKGS, *extra_pkgs)
        )
        validate_musl_exclusions(preset_profile)
        base_bootstrap_pkgs = set(fetch_alpine_sysroot.PROFILES["base"])
        fetch_extra_pkgs = list(
            dict.fromkeys(
                pkg
                for pkg in preset_profile.packages
                if pkg not in base_bootstrap_pkgs
            )
        )
        fetch_cmd = [
            sys.executable,
            str(REPO_ROOT / "userspace/rootfs/fetch_alpine_sysroot.py"),
            "--profile",
            "base",
            "--mirror",
            _MUSL_SUBSTRATE.mirror,
            "--branch",
            _MUSL_SUBSTRATE.suite,
            "--out",
            str(rootfs),
        ]
        for extra in fetch_extra_pkgs:
            fetch_cmd.extend(["--extra-pkg", extra])
        subprocess.run(fetch_cmd, check=True)
        trim_sysroot(rootfs)
        staged_kernel_sha256 = build_release_images.sha256_file(staged_kernel)
        configure_edition_rootfs(
            rootfs,
            edition,
            ver,
            dist_dir,
            staged_efi,
            staged_kernel,
            esp_uuid,
            root_uuid,
            profile=preset_profile,
        )
        edition_base_cmdline = " ".join(
            ["console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init", *preset_profile.cmdline_append]
        )
        build_release_images.seed_rolling_kernel_rootfs(
            rootfs,
            version=ver,
            root_uuid=root_uuid,
            kernel_sha256=staged_kernel_sha256,
            base_cmdline=edition_base_cmdline,
            build_epoch=build_epoch,
            esp_mb=build_release_images.INSTALLED_ESP_MB,
            channel=preset_profile.kernel_channel,
            userspace_channel=preset_profile.userspace_channel,
            auto_rollback=preset_profile.auto_rollback,
            boot_tries=preset_profile.boot_tries,
            confirm_mode=preset_profile.confirm_mode,
        )
        resolved_apk = initialize_apk_database(
            rootfs, edition, build_epoch, extra_pkgs=extra_pkgs, profile=preset_profile
        )
        lock_snapshot = _compute_apk_index_snapshot(fetch_alpine_sysroot.DEFAULT_CACHE_DIR)
        lock_pkgs = [
            {
                "name": meta["P"],
                "version": meta.get("V", ""),
                "arch": meta.get("A", _MUSL_SUBSTRATE.arch),
                "checksum": meta.get("C", ""),
                "size_bytes": int(meta.get("S", "0") or "0"),
                "requested_by": list(
                    preset_profile.package_requesters.get(meta["P"], ("dependency",))
                ),
            }
            for meta in resolved_apk
        ]
        lock_doc = distro_registry.seed_declarative_profile(
            rootfs,
            preset_profile,
            build_epoch=build_epoch,
            kernel_version=ver,
            kernel_sha256=staged_kernel_sha256,
            resolved_packages=lock_pkgs,
            keep_generations=build_release_images.keep_generations_for_esp_mb(
                build_release_images.INSTALLED_ESP_MB
            ),
            snapshot=lock_snapshot,
        )
        build_live_iso._set_tree_mtime(rootfs, build_epoch)

        # Build FAT32 ESP partition (256 MiB default for rolling kernel generations)
        esp_img = td_p / "esp.img"
        cfg_file = td_p / "nilix.cfg"
        cfg_file.write_text(
            build_edition_nilix_cfg(
                edition,
                ver,
                root_uuid,
                kernel_sha256=staged_kernel_sha256,
                profile=preset_profile,
            ),
            encoding="utf-8",
        )
        build_release_images.build_installed_esp_image(
            esp_img,
            staged_efi,
            staged_kernel,
            cfg_file,
            build_release_images.INSTALLED_ESP_MB,
            build_epoch,
        )

        # Build deterministic Ext3 JBD2 rootfs partition
        root_img = td_p / "root.img"
        eff_root_mb = root_size_mb if root_size_mb is not None else ROOT_SIZE_MB[edition]
        build_release_images.build_installed_ext3_image(
            root_img,
            rootfs,
            eff_root_mb,
            fs_uuid,
            hash_seed,
            build_epoch,
        )

        prefix = f"nilix-{ver}-{edition}-x86_64"
        raw_path = out_dir / f"{prefix}.img"
        layout = build_release_images.assemble_gpt_disk(
            raw_path,
            disk_guid,
            [
                (build_release_images.GPT_TYPE_ESP, esp_uuid, "NILIX_ESP", esp_img),
                (build_release_images.GPT_TYPE_LINUX_FS, root_uuid, "NILIX_ROOT", root_img),
            ],
        )

        artifacts: list[Path] = []
        if compress_raw_xz:
            raw_xz_path = out_dir / f"{prefix}.img.xz"
            build_release_images.compress_xz_deterministic(raw_path, raw_xz_path)
            artifacts.append(raw_xz_path)

        qemu_img = shutil.which("qemu-img")
        if build_qcow2 and qemu_img:
            qcow2_path = out_dir / f"{prefix}.qcow2"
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
                    str(raw_path),
                    str(qcow2_path),
                ],
                check=True,
            )
            subprocess.run([qemu_img, "check", "-q", str(qcow2_path)], check=True)
            artifacts.append(qcow2_path)

        if keep_raw:
            artifacts.append(raw_path)
        else:
            raw_path.unlink()

        if build_tarball:
            tgz_path = out_dir / f"{prefix}-rootfs.tar.gz"
            build_release_images.write_deterministic_tar_gz(rootfs, tgz_path, build_epoch)
            artifacts.append(tgz_path)

        sums_lines = []
        artifact_meta = []
        for art in sorted(artifacts, key=lambda p: p.name):
            digest = build_release_images.sha256_file(art)
            sums_lines.append(f"{digest}  {art.name}\n")
            artifact_meta.append(
                {"file": art.name, "bytes": art.stat().st_size, "sha256": digest}
            )
        (out_dir / "SHA256SUMS.txt").write_text("".join(sums_lines), encoding="utf-8")
        manifest = {
            "version": ver,
            "edition": edition,
            "declarative_preset": preset_profile.name,
            "resolved_blocks": list(preset_profile.resolved_blocks),
            "system_lock_sha256": hashlib.sha256(
                (json.dumps(lock_doc, indent=2) + "\n").encode("utf-8")
            ).hexdigest(),
            "disk_layout": layout,
            "artifacts": artifact_meta,
        }
        (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Nilix Arch-style Multi-Edition UEFI Images")
    parser.add_argument("--edition", choices=VALID_EDITIONS, required=True)
    parser.add_argument("--version", default=os.environ.get("NILIX_VERSION", build_live_iso.DEFAULT_VERSION))
    parser.add_argument("--esp", type=Path, default=REPO_ROOT / "esp")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dist", type=Path, default=None)
    parser.add_argument(
        "--compress-raw-xz",
        action="store_true",
        help="Also emit deterministic xz-compressed raw GPT disk image (.img.xz)",
    )
    parser.add_argument(
        "--drop-raw",
        action="store_true",
        help="Remove uncompressed raw .img after creating .img.xz and .qcow2 (requires --compress-raw-xz)",
    )
    parser.add_argument(
        "--extra-pkg",
        action="append",
        default=[],
        help="Extra Alpine package to pre-install into the edition image (repeatable)",
    )
    parser.add_argument(
        "--root-size-mb",
        type=int,
        default=None,
        help="Override Ext3 rootfs partition size in MiB (useful with large --extra-pkg sets)",
    )
    parser.add_argument("--no-qcow2", action="store_true", help="Skip QCOW2 conversion")
    parser.add_argument("--no-tarball", action="store_true", help="Skip rootfs .tar.gz creation")
    args = parser.parse_args()
    if args.drop_raw and not args.compress_raw_xz:
        parser.error("--drop-raw requires --compress-raw-xz")
    if args.root_size_mb is not None and args.root_size_mb <= 0:
        parser.error("--root-size-mb must be a positive integer")

    out_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / f"build/edition-{args.edition}")
    dist_dir = args.dist if args.dist is not None else (REPO_ROOT / "target/userspace-dist")
    manifest = build_edition_images(
        edition=args.edition,
        version=args.version,
        esp_dir=args.esp,
        out_dir=out_dir,
        dist_dir=dist_dir,
        reuse_prebuilt_dist=args.dist is not None,
        compress_raw_xz=args.compress_raw_xz,
        keep_raw=not args.drop_raw,
        extra_pkgs=tuple(args.extra_pkg),
        root_size_mb=args.root_size_mb,
        build_qcow2=not args.no_qcow2,
        build_tarball=not args.no_tarball,
    )
    print(f"[nilix-edition] built edition={args.edition} v{manifest['version']} in {out_dir}")
    for item in manifest["artifacts"]:
        print(f"  - {item['file']} ({item['bytes'] / (1024 * 1024):.1f} MiB) sha256={item['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
