#!/usr/bin/env python3
"""Nilix OS Deterministic glibc Edition UEFI Image Builder.

Builds deterministic, rootless, UEFI-bootable GPT + FAT32 ESP + Ext3 JBD2
images backed by upstream Debian 13 (Trixie, `amd64`, glibc 2.41) packages
plus the Nilix native init/network/firewall system suite:

  - `base`    : Minimal GNU/glibc CLI (`libc6`, `bash`, `coreutils`, `util-linux`,
                `mount`, `procps`, `iproute2`, `curl`, `ca-certificates`, `libstdc++6`)
  - `x11`     : Full GNU/glibc X11 Desktop (`Xorg` fbdev/evdev, `openbox`, `tint2`,
                `xterm`, GTK3/NSS/GBM/ALSA/X11 runtime libraries)
  - `wayland` : Full GNU/glibc Wayland Desktop (`weston`, `seatd`, `foot`,
                GTK3/NSS/GBM/ALSA/Wayland runtime libraries ready for upstream
                Electron / VSCodium / VS Code / Chromium / Firefox)

All `.deb` downloads are SHA-256 verified against the Debian `Packages.xz`
index, extracted rootlessly in pure Python (with `zstd` for `data.tar.zst`),
and normalized to UID/GID 0 with `SOURCE_DATE_EPOCH`.

Outputs under `--out-dir`:
  - `nilix-<ver>-glibc-<edition>-x86_64.img`           (bootable UEFI GPT raw disk)
  - `nilix-<ver>-glibc-<edition>-x86_64.qcow2`         (compressed QEMU/KVM image, if qemu-img present)
  - `nilix-<ver>-glibc-<edition>-x86_64-rootfs.tar.gz` (deterministic rootfs tarball)
  - `SHA256SUMS.txt` & `MANIFEST.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import build_desktop_image  # noqa: E402
import build_live_iso  # noqa: E402
import build_release_images  # noqa: E402

DEFAULT_MIRROR = "https://deb.debian.org/debian"
DEFAULT_SUITE = "trixie"
DEFAULT_ARCH = "amd64"
DEFAULT_CACHE_DIR = REPO_ROOT / "build" / ".cache" / f"debian-{DEFAULT_SUITE}"

VALID_EDITIONS = ("base", "x11", "wayland", "workstation", "gnome", "kde")
ROOT_SIZE_MB = {
    "base": 448,
    "x11": 896,
    "wayland": 1600,
    "workstation": 3200,
    "gnome": 2800,
    "kde": 3200,
}

# Shared Live Rescue Disk (抢救盘) & system repair CLI toolkit included in ALL editions
# (including `base` / Server CLI) so every Nilix OS ISO and installed system works as
# a self-contained rescue & repair environment out of the box.
RESCUE_CLI_PACKAGES: tuple[str, ...] = (
    "e2fsprogs",
    "dosfstools",
    "parted",
    "fdisk",
    "htop",
    "lsof",
    "strace",
    "openssh-client",
    "rsync",
    "zstd",
    "unzip",
    "vim-tiny",
    "netcat-openbsd",
)

# Shared Fedora-style GTK3 desktop apps + Rescue Disk (抢救盘) toolkit bundled into
# `wayland`, `workstation`, `gnome`, and `kde` editions so both the Live Desktop ISOs
# and installed systems include polished Adwaita-Dark GUI apps, Firefox ESR, and repair tools.
DESKTOP_APPS_AND_RESCUE_PACKAGES: tuple[str, ...] = (
    # GTK3 + Python GI runtime + Adwaita Dark theme & icons
    "python3",
    "python3-gi",
    "gir1.2-gtk-3.0",
    "gir1.2-gdkpixbuf-2.0",
    "gir1.2-pango-1.0",
    "adwaita-icon-theme",
    "gnome-themes-extra",
    # Preinstalled desktop GUI apps
    "firefox-esr",
    "pcmanfm",
    "mousepad",
    "lxtask",
    *RESCUE_CLI_PACKAGES,
)

POLISHED_WESTON_INI = """[core]
backend=drm-backend.so
renderer=pixman
idle-time=0
require-input=false

[shell]
background-image=/usr/share/backgrounds/nilix-aurora.png
background-type=scale-crop
background-color=0xff0f172a
panel-color=0xee0f172a
panel-position=bottom
clock-format=minutes-24h
locking=false

[launcher]
icon=/usr/share/nilix/icons/files.png
path=/usr/bin/pcmanfm

[launcher]
icon=/usr/share/nilix/icons/browser.png
path=/usr/bin/firefox-nilix

[launcher]
icon=/usr/share/nilix/icons/editor.png
path=/usr/bin/mousepad

[launcher]
icon=/usr/share/nilix/icons/monitor.png
path=/usr/bin/lxtask

[launcher]
icon=/usr/share/nilix/icons/terminal.png
path=/usr/bin/foot

[terminal]
font=DejaVu Sans Mono
font-size=13
term=xterm-256color
"""

GTK3_DARK_SETTINGS_INI = """[Settings]
gtk-theme-name=Adwaita-dark
gtk-application-prefer-dark-theme=1
gtk-icon-theme-name=hicolor
gtk-font-name=DejaVu Sans 10
gtk-cursor-theme-size=24
"""

FIREFOX_NILIX_PREFS_JS = """// Nilix OS Wayland software-rendering compatibility defaults for Firefox ESR
pref("gfx.webrender.software", true);
pref("layers.acceleration.disabled", true);
pref("widget.dmabuf.force-enabled", false);
pref("widget.dmabuf.webgl.enabled", false);
pref("webgl.disabled", true);
pref("media.hardware-video-decoding.enabled", false);
pref("network.dns.disableIPv6", true);
pref("browser.shell.checkDefaultBrowser", false);
"""

FIREFOX_NILIX_WRAPPER = (
    "#!/bin/sh\n"
    "export HOME=/root\n"
    "export MOZ_ENABLE_WAYLAND=1\n"
    "export GDK_BACKEND=wayland\n"
    "export MOZ_DISABLE_WAYLAND_PROXY=1\n"
    "export MOZ_DISABLE_DMABUF=1\n"
    "export LIBGL_ALWAYS_SOFTWARE=1\n"
    "export NO_AT_BRIDGE=1\n"
    "PROFILE=/root/.mozilla/nilix-profile\n"
    "mkdir -p \"$PROFILE\"\n"
    "if [ -f /etc/firefox-esr/nilix.js ]; then\n"
    "    sed 's/^pref(/user_pref(/' /etc/firefox-esr/nilix.js > \"$PROFILE/user.js\" 2>/dev/null || true\n"
    "fi\n"
    "# Prevent repeated Dock clicks during cold startup from spawning duplicate 70-thread instances.\n"
    "if [ -f \"$PROFILE/.startup-incomplete\" ] && pgrep -f '/usr/lib/firefox-esr/firefox-esr' >/dev/null 2>&1; then\n"
    "    exit 0\n"
    "fi\n"
    'exec /usr/bin/firefox-esr --profile "$PROFILE" "$@"\n'
)

# Top-level Debian usrmerge directories.
USRMERGE_DIRS = ("bin", "sbin", "lib", "lib64")

# Documentation / lintian paths trimmed for compact, deterministic images.
TRIM_DIRS = (
    "usr/share/doc",
    "usr/share/man",
    "usr/share/info",
    "usr/share/lintian",
)

# Packages intentionally omitted when computing a minimal Nilix-init closure
# (Nilix provides its own init, networking, and device nodes rather than systemd).
SKIP_PACKAGES = frozenset(
    {
        "systemd",
        "systemd-sysv",
        "systemd-timesyncd",
        "systemd-resolved",
        "udev",
        "init",
        "init-system-helpers",
        "sysvinit-utils",
        "debconf",
        "debconf-i18n",
        "cdebconf",
        "perl-base",
        "perl",
        "passwd",
        "adduser",
        "login",
        "tzdata",
    }
)

PROFILES: dict[str, tuple[str, ...]] = {
    "base": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        *RESCUE_CLI_PACKAGES,
    ),
    "x11": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        "xserver-xorg-core",
        "xserver-xorg-video-fbdev",
        "xserver-xorg-input-evdev",
        "x11-xkb-utils",
        "xkb-data",
        "xinit",
        "x11-xserver-utils",
        "xauth",
        "openbox",
        "tint2",
        "xterm",
        "fonts-dejavu-core",
        "fontconfig",
        "fontconfig-config",
        "libgtk-3-0t64",
        "libnss3",
        "libnspr4",
        "libgbm1",
        "libasound2t64",
        "libatk1.0-0t64",
        "libatk-bridge2.0-0t64",
        "libcups2t64",
        "libdrm2",
        "libxkbfile1",
        "libxshmfence1",
        "libxss1",
        "libxtst6",
        "libsecret-1-0",
        "libdbus-1-3",
        "libexpat1",
        "libgl1",
        "libegl1",
        "libvulkan1",
        "shared-mime-info",
        "gsettings-desktop-schemas",
    ),
    "wayland": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        "weston",
        "seatd",
        "foot",
        "xkb-data",
        "fonts-dejavu-core",
        "fontconfig",
        "fontconfig-config",
        "libgtk-3-0t64",
        "libwayland-client0",
        "libwayland-cursor0",
        "libwayland-egl1",
        "libxkbcommon0",
        "libnss3",
        "libnspr4",
        "libgbm1",
        "libasound2t64",
        "libatk1.0-0t64",
        "libatk-bridge2.0-0t64",
        "libcups2t64",
        "libdrm2",
        "libxkbfile1",
        "libxshmfence1",
        "libxss1",
        "libxtst6",
        "libsecret-1-0",
        "libdbus-1-3",
        "libexpat1",
        "libgl1",
        "libegl1",
        "libvulkan1",
        "shared-mime-info",
        "gsettings-desktop-schemas",
    ) + DESKTOP_APPS_AND_RESCUE_PACKAGES,
    "workstation": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        "weston",
        "seatd",
        "foot",
        "xkb-data",
        "fonts-dejavu-core",
        "fontconfig",
        "fontconfig-config",
        "libgtk-3-0t64",
        "libwayland-client0",
        "libwayland-cursor0",
        "libwayland-egl1",
        "libxkbcommon0",
        "libnss3",
        "libnspr4",
        "libgbm1",
        "libasound2t64",
        "libatk1.0-0t64",
        "libatk-bridge2.0-0t64",
        "libcups2t64",
        "libdrm2",
        "libxkbfile1",
        "libxshmfence1",
        "libxss1",
        "libxtst6",
        "libsecret-1-0",
        "libdbus-1-3",
        "libexpat1",
        "libgl1",
        "libegl1",
        "libvulkan1",
        "shared-mime-info",
        "gsettings-desktop-schemas",
        *DESKTOP_APPS_AND_RESCUE_PACKAGES,
        # Polyglot Developer Workstation toolchains (C/C++, Rust, Python, Node.js, Go, Java)
        "gcc",
        "g++",
        "libc6-dev",
        "make",
        "git",
        "pkg-config",
        "rustc",
        "cargo",
        "python3",
        "nodejs",
        "golang-go",
        "default-jdk-headless",
    ),
    "gnome": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        # OpenGL ES 3.2 / EGL 1.5 / GBM / Mesa llvmpipe + DRM
        "libgl1-mesa-dri",
        "libegl-mesa0",
        "libgles2",
        "libgbm1",
        "libdrm2",
        "libwayland-egl1",
        "xkb-data",
        # D-Bus + org.freedesktop.login1 / libseat session stack
        "dbus-daemon",
        "dbus-bin",
        "dbus-session-bus-common",
        "dbus-system-bus-common",
        "libseat1",
        "seatd",
        "elogind",
        "libelogind0",
        "gir1.2-glib-2.0",
        # Upstream GNOME Shell 48 + Mutter 48.7 + GJS + dconf + SVG icons + fonts
        "gnome-shell",
        "mutter",
        "gnome-session-bin",
        "gjs",
        "dconf-service",
        "dconf-cli",
        "gsettings-desktop-schemas",
        "shared-mime-info",
        "librsvg2-common",
        "fonts-cantarell",
        "fonts-dejavu-core",
        "fontconfig",
        "fontconfig-config",
        "xwayland",
        "foot",
        "gnome-shell-extension-dashtodock",
        *DESKTOP_APPS_AND_RESCUE_PACKAGES,
    ),
    "kde": (
        "base-files",
        "libc6",
        "libc-bin",
        "libstdc++6",
        "libgcc-s1",
        "bash",
        "dash",
        "coreutils",
        "findutils",
        "grep",
        "sed",
        "gawk",
        "diffutils",
        "gzip",
        "tar",
        "xz-utils",
        "util-linux",
        "mount",
        "procps",
        "iproute2",
        "iputils-ping",
        "curl",
        "ca-certificates",
        "netbase",
        "ncurses-bin",
        "less",
        "nano",
        # OpenGL ES 3.2 / EGL 1.5 / GBM / Mesa llvmpipe + DRM
        "libgl1-mesa-dri",
        "libegl-mesa0",
        "libgles2",
        "libgbm1",
        "libdrm2",
        "libwayland-egl1",
        "xkb-data",
        # D-Bus + org.freedesktop.login1 / libseat session stack
        "dbus-daemon",
        "dbus-bin",
        "dbus-session-bus-common",
        "dbus-system-bus-common",
        "libseat1",
        "seatd",
        "elogind",
        "libelogind0",
        "gir1.2-glib-2.0",
        # Upstream KDE Plasma 6 (kwin_wayland + plasmashell + Konsole + Breeze)
        "kwin-wayland",
        "plasma-desktop",
        "plasma-workspace",
        "konsole",
        "breeze",
        "breeze-icon-theme",
        "shared-mime-info",
        "librsvg2-common",
        "fonts-dejavu-core",
        "fontconfig",
        "fontconfig-config",
        "xwayland",
        *DESKTOP_APPS_AND_RESCUE_PACKAGES,
    ),
}

_DEP_TOKEN_RE = re.compile(r"^\s*([a-z0-9][a-z0-9+.-]*)(?::[a-z0-9-]+)?")


def _download_atomic(url: str, dst: Path, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nilix-glibc-builder/1.0"})
    last_err: Exception | None = None
    for attempt in range(4):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
        tmp = Path(tmp_name)
        try:
            h = hashlib.sha256()
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(req, timeout=60) as resp:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
            os.chmod(tmp, 0o644)
            if expected_sha256 is not None:
                actual = h.hexdigest()
                if actual != expected_sha256.lower():
                    raise RuntimeError(
                        f"SHA-256 mismatch downloading {url}: expected {expected_sha256.lower()}, got {actual}"
                    )
            os.replace(tmp, dst)
            return
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
            if attempt < 3:
                import time

                time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_debian_index(
    mirror: str,
    suite: str,
    arch: str,
    cache_dir: Path,
    packages_sha256: str | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Download/cache and parse Debian `Packages.xz` index."""
    idx_path = cache_dir / f"Packages-{suite}-{arch}.xz"
    need_download = True
    if idx_path.exists():
        if packages_sha256 is None:
            need_download = False
        else:
            try:
                if _sha256_file(idx_path) == packages_sha256.lower():
                    need_download = False
            except FileNotFoundError:
                need_download = True
    if need_download:
        url = f"{mirror.rstrip('/')}/dists/{suite}/main/binary-{arch}/Packages.xz"
        print(f"Downloading {url} ...")
        _download_atomic(url, idx_path, expected_sha256=packages_sha256)

    packages: dict[str, dict[str, str]] = {}
    provides: dict[str, list[str]] = {}

    with lzma.open(idx_path, "rt", encoding="utf-8", errors="replace") as f:
        stanza: dict[str, str] = {}
        last_key: str | None = None
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line:
                if stanza:
                    _record_stanza(stanza, packages, provides)
                    stanza = {}
                    last_key = None
                continue
            if line[0] in (" ", "\t"):
                if last_key is not None:
                    stanza[last_key] = stanza[last_key] + "\n" + line.strip()
                continue
            if ":" in line:
                key, val = line.split(":", 1)
                stanza[key] = val.strip()
                last_key = key
        if stanza:
            _record_stanza(stanza, packages, provides)

    for prov_list in provides.values():
        prov_list.sort()
    return packages, provides


def _record_stanza(
    stanza: dict[str, str],
    packages: dict[str, dict[str, str]],
    provides: dict[str, list[str]],
) -> None:
    name = stanza.get("Package")
    if not name or "Filename" not in stanza or "SHA256" not in stanza:
        return
    packages[name] = {
        "Package": name,
        "Version": stanza.get("Version", ""),
        "Filename": stanza["Filename"],
        "SHA256": stanza["SHA256"].lower(),
        "Pre-Depends": stanza.get("Pre-Depends", ""),
        "Depends": stanza.get("Depends", ""),
        "Provides": stanza.get("Provides", ""),
    }
    prov_str = stanza.get("Provides", "")
    if prov_str:
        for item in prov_str.split(","):
            m = _DEP_TOKEN_RE.match(item)
            if m:
                virt = m.group(1)
                provides.setdefault(virt, []).append(name)


def _parse_dep_groups(field: str) -> list[list[str]]:
    groups: list[list[str]] = []
    if not field:
        return groups
    for clause in field.split(","):
        alts: list[str] = []
        for alt in clause.split("|"):
            m = _DEP_TOKEN_RE.match(alt)
            if m:
                alts.append(m.group(1))
        if alts:
            groups.append(alts)
    return groups


def resolve_packages(
    roots: list[str],
    packages: dict[str, dict[str, str]],
    provides: dict[str, list[str]],
) -> list[dict[str, str]]:
    """Resolve `Pre-Depends` and `Depends` closure deterministically."""
    selected: dict[str, dict[str, str]] = {}
    queue: list[str] = []

    def enqueue(pkg_name: str) -> None:
        if pkg_name in selected or pkg_name in SKIP_PACKAGES:
            return
        meta = packages.get(pkg_name)
        if meta is None:
            providers = [p for p in provides.get(pkg_name, ()) if p not in SKIP_PACKAGES]
            if not providers:
                raise RuntimeError(f"Debian package not found in index: {pkg_name}")
            pkg_name = providers[0]
            if pkg_name in selected:
                return
            meta = packages[pkg_name]
        selected[pkg_name] = meta
        queue.append(pkg_name)

    for root in roots:
        enqueue(root)

    idx = 0
    while idx < len(queue):
        cur = selected[queue[idx]]
        idx += 1
        for field in ("Pre-Depends", "Depends"):
            for alts in _parse_dep_groups(cur.get(field, "")):
                if any(a in selected for a in alts):
                    continue
                if all(a in SKIP_PACKAGES for a in alts):
                    continue
                chosen: str | None = None
                for a in alts:
                    if a in SKIP_PACKAGES:
                        continue
                    if a in packages:
                        chosen = a
                        break
                if chosen is None:
                    for a in alts:
                        if a in SKIP_PACKAGES:
                            continue
                        provs = [p for p in provides.get(a, ()) if p not in SKIP_PACKAGES]
                        if provs:
                            chosen = provs[0]
                            break
                if chosen is not None:
                    enqueue(chosen)

    return [selected[k] for k in sorted(selected)]


def fetch_deb(meta: dict[str, str], mirror: str, cache_dir: Path) -> Path:
    """Fetch a `.deb` package and verify its SHA-256 against the index."""
    rel = meta["Filename"].lstrip("/")
    expected_sha = meta["SHA256"].lower()
    dst = cache_dir / "pool" / Path(rel).name
    if dst.exists():
        try:
            if _sha256_file(dst) == expected_sha:
                return dst
        except FileNotFoundError:
            pass
    url = f"{mirror.rstrip('/')}/{rel}"
    _download_atomic(url, dst, expected_sha256=expected_sha)
    return dst


def _read_deb_data_tar(deb_path: Path) -> tuple[str, bytes]:
    """Parse a `.deb` (`ar` archive) in pure Python and return `(member_name, payload)`."""
    raw = deb_path.read_bytes()
    if not raw.startswith(b"!<arch>\n"):
        raise RuntimeError(f"invalid .deb ar magic in {deb_path}")
    pos = 8
    length = len(raw)
    while pos + 60 <= length:
        hdr = raw[pos : pos + 60]
        if hdr[58:60] != b"`\n":
            raise RuntimeError(f"corrupt ar member header at {pos} in {deb_path}")
        name = hdr[0:16].decode("ascii", errors="replace").strip().rstrip("/")
        size = int(hdr[48:58].decode("ascii").strip())
        pos += 60
        if size < 0 or pos + size > length:
            raise RuntimeError(f"invalid or truncated ar member {name} (size={size}) in {deb_path}")
        payload = raw[pos : pos + size]
        pos += size
        if size % 2 == 1:
            pos += 1
        if name.startswith("data.tar"):
            return name, payload
    raise RuntimeError(f"no data.tar.* member found in {deb_path}")


def _decompress_data_tar(member_name: str, payload: bytes) -> io.BytesIO:
    if member_name == "data.tar":
        return io.BytesIO(payload)
    if member_name.endswith(".xz"):
        return io.BytesIO(lzma.decompress(payload))
    if member_name.endswith(".gz"):
        return io.BytesIO(gzip.decompress(payload))
    if member_name.endswith(".zst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise RuntimeError("zstd not found in PATH (required to extract data.tar.zst)")
        proc = subprocess.run([zstd, "-dc"], input=payload, capture_output=True, check=True)
        return io.BytesIO(proc.stdout)
    raise RuntimeError(f"unsupported Debian data archive format: {member_name}")


def _normalize_member_relpath(raw_name: str) -> str | None:
    """Normalize a tar path for usrmerged Debian rootfs, rejecting traversal."""
    if "\x00" in raw_name:
        raise RuntimeError(f"invalid NUL byte in tar path: {raw_name!r}")
    parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", "/", ".")]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        raise RuntimeError(f"path traversal rejected in tar member: {raw_name!r}")
    if parts[0] in USRMERGE_DIRS:
        if len(parts) == 1:
            return None
        parts = ["usr", *parts]
    return "/".join(parts)


def _safe_dest_path(rootfs: Path, rel: str) -> Path:
    """Walk parent components confined strictly to `rootfs`, resolving symlinks as chroot."""
    root_resolved = rootfs.resolve()
    parts = rel.split("/")
    cur_parts: list[str] = []
    pending: list[str] = list(parts[:-1])
    symlink_hops = 0

    while pending:
        comp = pending.pop(0)
        if comp in ("", "."):
            continue
        if comp == "..":
            if not cur_parts:
                raise RuntimeError(f"symlink escape detected during extraction: {rel}")
            cur_parts.pop()
            continue
        nxt = root_resolved.joinpath(*cur_parts, comp)
        if nxt.is_symlink():
            symlink_hops += 1
            if symlink_hops > 40:
                raise RuntimeError(f"symlink loop detected during extraction: {rel}")
            target = os.readlink(nxt)
            if "\x00" in target:
                raise RuntimeError(f"invalid NUL byte in symlink target for {rel}")
            target_parts = [p for p in target.split("/") if p not in ("", ".")]
            if target.startswith("/"):
                cur_parts = []
            pending = target_parts + pending
            continue
        if os.path.lexists(nxt):
            if not nxt.is_dir():
                raise RuntimeError(f"non-directory parent component during extraction: {rel}")
        else:
            nxt.mkdir(mode=0o755)
            os.chmod(nxt, 0o755)
        cur_parts.append(comp)

    dest_dir = root_resolved.joinpath(*cur_parts) if cur_parts else root_resolved
    dest = dest_dir / parts[-1]
    if dest.parent != root_resolved and root_resolved not in dest.parent.parents:
        raise RuntimeError(f"destination escapes rootfs: {rel}")
    return dest


def extract_deb_into_rootfs(deb_path: Path, rootfs: Path) -> None:
    """Extract a `.deb` data archive safely and rootlessly into a usrmerged rootfs."""
    member_name, payload = _read_deb_data_tar(deb_path)
    tar_bytes = _decompress_data_tar(member_name, payload)
    hardlinks: list[tuple[str, str]] = []

    with tarfile.open(fileobj=tar_bytes, mode="r:") as tf:
        for member in tf.getmembers():
            rel = _normalize_member_relpath(member.name)
            if rel is None:
                continue
            dest = _safe_dest_path(rootfs, rel)
            mode = stat.S_IMODE(member.mode) & ~0o6000  # Strip setuid/setgid bits

            if member.isdir():
                if dest.is_symlink():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                os.chmod(dest, (mode or 0o755) | 0o700)
            elif member.isreg():
                if os.path.lexists(dest):
                    if dest.is_dir() and not dest.is_symlink():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                src = tf.extractfile(member)
                if src is None:
                    dest.write_bytes(b"")
                else:
                    with dest.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 128)
                os.chmod(dest, (mode or 0o644) | 0o400)
            elif member.issym():
                if os.path.lexists(dest):
                    if dest.is_dir() and not dest.is_symlink():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                os.symlink(member.linkname, dest)
            elif member.islnk():
                link_rel = _normalize_member_relpath(member.linkname)
                if link_rel is not None:
                    hardlinks.append((rel, link_rel))

    for rel, target_rel in hardlinks:
        dest = _safe_dest_path(rootfs, rel)
        target = _safe_dest_path(rootfs, target_rel)
        if not os.path.lexists(target) or dest == target:
            continue
        st = os.lstat(target)
        if stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"hardlink target is a directory: {target_rel}")
        if os.path.lexists(dest):
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        os.link(target, dest, follow_symlinks=False)


def _unlink_or_rmtree(path: Path) -> None:
    if os.path.lexists(path):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def _ensure_dir(rootfs: Path, rel: str, mode: int = 0o755) -> Path:
    dest = _safe_dest_path(rootfs, rel)
    if os.path.lexists(dest) and (dest.is_symlink() or not dest.is_dir()):
        dest.unlink()
    dest.mkdir(exist_ok=True)
    os.chmod(dest, mode)
    return dest


def _write_text(rootfs: Path, rel: str, content: str, mode: int = 0o644) -> None:
    dest = _safe_dest_path(rootfs, rel)
    _unlink_or_rmtree(dest)
    dest.write_text(content, encoding="utf-8")
    os.chmod(dest, mode)


def _ensure_symlink(rootfs: Path, rel: str, target: str) -> None:
    dest = _safe_dest_path(rootfs, rel)
    _unlink_or_rmtree(dest)
    os.symlink(target, dest)


def _safe_copy_file(src: Path, rootfs: Path, rel: str, mode: int) -> None:
    dest = _safe_dest_path(rootfs, rel)
    _unlink_or_rmtree(dest)
    shutil.copy2(src, dest)
    os.chmod(dest, mode)


def _build_ca_bundle(rootfs: Path) -> None:
    """Deterministically build `/etc/ssl/certs/ca-certificates.crt` from Debian CA files."""
    ca_src_dir = _safe_dest_path(rootfs, "usr/share/ca-certificates")
    certs: list[str] = []
    if ca_src_dir.is_dir() and not ca_src_dir.is_symlink():
        crt_paths: list[Path] = []
        for walk_root, dirs, files in os.walk(ca_src_dir, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not (Path(walk_root) / d).is_symlink())
            for name in sorted(files):
                if name.endswith(".crt"):
                    p = Path(walk_root) / name
                    if not p.is_symlink() and p.is_file():
                        crt_paths.append(p)
        crt_paths.sort(key=lambda p: p.relative_to(ca_src_dir).as_posix())
        for crt in crt_paths:
            certs.append(crt.read_text(encoding="utf-8", errors="ignore").strip())
    if certs:
        bundle = "\n".join(certs) + "\n"
        _write_text(rootfs, "etc/ssl/certs/ca-certificates.crt", bundle, 0o644)
        _ensure_symlink(rootfs, "etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt")


def _compile_glib_schemas(rootfs: Path, skip_glib_schemas: bool) -> None:
    """Compile GLib GSettings schemas, MIME database, and GTK icon caches deterministically."""
    schemas_dir = _safe_dest_path(rootfs, "usr/share/glib-2.0/schemas")
    if (schemas_dir.is_dir() and not schemas_dir.is_symlink()) and not skip_glib_schemas:
        glib_compile = shutil.which("glib-compile-schemas")
        if not glib_compile:
            raise RuntimeError(
                "glib-compile-schemas not found in PATH (install libglib2.0-bin or pass --skip-glib-schemas)"
            )
        subprocess.run([glib_compile, str(schemas_dir)], check=True)
        compiled = schemas_dir / "gschemas.compiled"
        if compiled.is_file() and not compiled.is_symlink():
            os.chmod(compiled, 0o644)

    # Compile freedesktop.org shared-mime-info database (`mime.cache`, `globs2`, `magic`).
    # Without this, GIO/GdkPixbuf/GNOME Shell fail to recognize SVG icons and PNG wallpapers!
    mime_dir = _safe_dest_path(rootfs, "usr/share/mime")
    mime_pkgs = mime_dir / "packages"
    if mime_pkgs.is_dir() and not mime_pkgs.is_symlink():
        update_mime = shutil.which("update-mime-database")
        if update_mime:
            subprocess.run(
                [update_mime, str(mime_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    # Pre-generate icon-theme.cache for installed GTK/GNOME/KDE icon themes.
    icon_cache_tool = shutil.which("gtk-update-icon-cache") or shutil.which("gtk4-update-icon-cache")
    icons_root = _safe_dest_path(rootfs, "usr/share/icons")
    if icon_cache_tool and icons_root.is_dir() and not icons_root.is_symlink():
        for theme in ("Adwaita", "hicolor", "breeze", "breeze-dark"):
            tdir = icons_root / theme
            if tdir.is_dir() and not tdir.is_symlink() and (tdir / "index.theme").is_file():
                subprocess.run(
                    [icon_cache_tool, "-f", "-q", str(tdir)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


def _configure_glibc_rootfs(
    rootfs: Path,
    edition: str,
    version: str,
    suite: str,
    esp_uuid: uuid.UUID,
    root_uuid: uuid.UUID,
    resolved: list[dict[str, str]],
    skip_glib_schemas: bool = False,
) -> None:
    # Ensure standard FHS runtime directories exist (confined inside `rootfs`).
    for rel in (
        "dev",
        "dev/pts",
        "dev/shm",
        "proc",
        "sys",
        "run",
        "run/nilix",
        "run/dbus",
        "tmp",
        "mnt",
        "root",
        "home",
        "boot/efi",
        "var/tmp",
        "var/log/nilix",
        "var/cache/fontconfig",
        "var/lib/dpkg",
        "etc/nilix/services",
        "etc/ld.so.conf.d",
        "etc/ssl/certs",
        "var/lib/dbus",
        "usr/local/bin",
        "usr/local/sbin",
        "usr/local/lib",
    ):
        _ensure_dir(rootfs, rel, 0o1777 if rel in ("tmp", "var/tmp", "dev/shm") else 0o755)

    # Debian postinst alternatives that are not run during rootless extraction.
    if os.path.lexists(_safe_dest_path(rootfs, "usr/bin/dash")):
        _ensure_symlink(rootfs, "usr/bin/sh", "dash")
    elif os.path.lexists(_safe_dest_path(rootfs, "usr/bin/bash")):
        _ensure_symlink(rootfs, "usr/bin/sh", "bash")
    if os.path.lexists(_safe_dest_path(rootfs, "usr/bin/gawk")) and not os.path.lexists(
        _safe_dest_path(rootfs, "usr/bin/awk")
    ):
        _ensure_symlink(rootfs, "usr/bin/awk", "gawk")
    if os.path.lexists(_safe_dest_path(rootfs, "usr/bin/nano")) and not os.path.lexists(
        _safe_dest_path(rootfs, "usr/bin/editor")
    ):
        _ensure_symlink(rootfs, "usr/bin/editor", "nano")
    if os.path.lexists(_safe_dest_path(rootfs, "usr/bin/gcc")) and not os.path.lexists(
        _safe_dest_path(rootfs, "usr/bin/cc")
    ):
        _ensure_symlink(rootfs, "usr/bin/cc", "gcc")
    if os.path.lexists(_safe_dest_path(rootfs, "usr/bin/g++")) and not os.path.lexists(
        _safe_dest_path(rootfs, "usr/bin/c++")
    ):
        _ensure_symlink(rootfs, "usr/bin/c++", "g++")
    # OpenJDK alternatives (Debian `update-alternatives` is not run during rootless extraction).
    jvm_dir = rootfs / "usr/lib/jvm"
    has_default_java = (
        jvm_dir.is_dir()
        and not jvm_dir.is_symlink()
        and os.path.lexists(jvm_dir / "default-java")
    )
    if has_default_java:
        jvm_bin = _safe_dest_path(rootfs, "usr/lib/jvm/default-java/bin")
        if jvm_bin.is_dir() and not jvm_bin.is_symlink():
            for tool in ("java", "javac", "jar", "javadoc", "javap"):
                tool_src = jvm_bin / tool
                if os.path.lexists(tool_src) and not os.path.lexists(
                    _safe_dest_path(rootfs, f"usr/bin/{tool}")
                ):
                    _ensure_symlink(
                        rootfs, f"usr/bin/{tool}", f"/usr/lib/jvm/default-java/bin/{tool}"
                    )

    # Ensure dynamic linker is reachable at `/lib64/ld-linux-x86-64.so.2`.
    ld_multiarch = _safe_dest_path(rootfs, "usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
    ld_lib64 = _safe_dest_path(rootfs, "usr/lib64/ld-linux-x86-64.so.2")
    if os.path.lexists(ld_multiarch) and not os.path.lexists(ld_lib64):
        _ensure_symlink(rootfs, "usr/lib64/ld-linux-x86-64.so.2", "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")

    # Deterministic CA certificate bundle for curl/TLS/Electron/Rust.
    _build_ca_bundle(rootfs)

    # Core libc / resolver / user / mount configuration.
    _write_text(
        rootfs,
        "etc/ld.so.conf",
        "include /etc/ld.so.conf.d/*.conf\n",
    )
    _write_text(
        rootfs,
        "etc/ld.so.conf.d/x86_64-linux-gnu.conf",
        "/usr/local/lib\n/lib/x86_64-linux-gnu\n/usr/lib/x86_64-linux-gnu\n",
    )
    _write_text(
        rootfs,
        "etc/nsswitch.conf",
        "passwd:         files\n"
        "group:          files\n"
        "shadow:         files\n"
        "hosts:          files dns\n"
        "networks:       files\n"
        "protocols:      files\n"
        "services:       files\n",
    )
    _write_text(
        rootfs,
        "etc/passwd",
        "root:x:0:0:root:/root:/bin/bash\n"
        "messagebus:x:100:100:D-Bus System Message Bus:/nonexistent:/usr/sbin/nologin\n"
        "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n",
    )
    _write_text(
        rootfs,
        "etc/group",
        "root:x:0:\n"
        "tty:x:5:\n"
        "video:x:44:root\n"
        "input:x:104:root\n"
        "render:x:105:root\n"
        "messagebus:x:100:\n"
        "nogroup:x:65534:\n",
    )
    _write_text(rootfs, "etc/hostname", "nilix-glibc\n")
    _write_text(
        rootfs,
        "etc/hosts",
        "127.0.0.1 localhost nilix nilix-glibc\n"
        "::1       localhost ip6-localhost ip6-loopback\n",
    )
    machine_id = root_uuid.hex
    _write_text(rootfs, "etc/machine-id", f"{machine_id}\n")
    _write_text(rootfs, "var/lib/dbus/machine-id", f"{machine_id}\n")
    logind_src = SCRIPT_DIR / "assets/nilix-logind.py"
    if logind_src.is_file():
        _safe_copy_file(logind_src, rootfs, "usr/sbin/nilix-logind", 0o755)
    _write_text(
        rootfs,
        "etc/dbus-1/system.d/org.freedesktop.login1.conf",
        '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-BUS Bus Configuration 1.0//EN"\n'
        ' "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">\n'
        "<busconfig>\n"
        '  <policy user="root">\n'
        '    <allow own="org.freedesktop.login1"/>\n'
        '    <allow send_destination="org.freedesktop.login1"/>\n'
        '    <allow receive_sender="org.freedesktop.login1"/>\n'
        "  </policy>\n"
        '  <policy context="default">\n'
        '    <allow send_destination="org.freedesktop.login1"/>\n'
        '    <allow receive_sender="org.freedesktop.login1"/>\n'
        "  </policy>\n"
        "</busconfig>\n",
    )
    _write_text(rootfs, "etc/resolv.conf", "nameserver 10.0.2.3\n")
    _write_text(
        rootfs,
        "etc/os-release",
        'NAME="Nilix OS"\n'
        "ID=nilix\n"
        f'VERSION="{version} (glibc-{edition})"\n'
        f'VERSION_ID="{version}"\n'
        f'VARIANT="{edition}"\n'
        f'VARIANT_ID="glibc-{edition}"\n'
        f'PRETTY_NAME="Nilix OS {version} GNU/glibc ({edition}) x86_64"\n',
    )
    _write_text(
        rootfs,
        "etc/fstab",
        "# /etc/fstab — generated by Nilix OS glibc image builder\n"
        f"PARTUUID={root_uuid}  /          ext3  rw,relatime  0 1\n"
        f"PARTUUID={esp_uuid}  /boot/efi  vfat  rw,umask=0077  0 2\n",
    )
    _write_text(
        rootfs,
        "etc/nilix-installed",
        f"disk=glibc-{edition}\n"
        f"libc=glibc-debian-{suite}\n"
        f"esp_partuuid={esp_uuid}\n"
        f"root_partuuid={root_uuid}\n"
        "hostname=nilix-glibc\n",
    )
    _write_text(
        rootfs,
        "etc/nilix-glibc-packages.txt",
        "\n".join(f"{m['Package']} {m['Version']} {m['SHA256']}" for m in resolved) + "\n",
    )
    _write_text(
        rootfs,
        "etc/nilix/network.conf",
        "# Nilix OS glibc Edition Network Configuration\n"
        "interface = eth0\n"
        "address = 10.0.2.15/24\n"
        "gateway = 10.0.2.2\n"
        "dns = 10.0.2.3\n"
        "hostname = nilix-glibc\n",
    )
    _write_text(
        rootfs,
        "etc/nilix/services/00-network.conf",
        "name = network\n"
        "description = Bring up loopback and primary Ethernet interface via nilix-net\n"
        "type = oneshot\n"
        "exec = /sbin/nilix-net up --config /etc/nilix/network.conf\n"
        "restart = no\n"
        "enabled = true\n",
    )
    _write_text(
        rootfs,
        "usr/sbin/nilix-firewall-client",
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
        rootfs,
        "etc/nilix/services/01-firewall.conf",
        "name = firewall\n"
        "description = Open standard client outbound ports (DNS, HTTP, HTTPS, ICMP)\n"
        "type = oneshot\n"
        "exec = /usr/sbin/nilix-firewall-client\n"
        "restart = no\n"
        "enabled = true\n",
    )
    _write_text(
        rootfs,
        "usr/bin/nilix-fetch",
        "#!/bin/sh\n"
        f"printf '  OS:       Nilix OS {version} (x86_64 GNU/glibc, edition={edition})\\n'\n"
        "printf '  Kernel:   %s\\n' \"$(uname -sr)\"\n"
        "printf '  Libc:     %s\\n' \"$(ldd --version 2>/dev/null | head -n 1)\"\n",
        0o755,
    )
    java_env = "export JAVA_HOME=/usr/lib/jvm/default-java\n" if has_default_java else ""
    _write_text(
        rootfs,
        "etc/profile",
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
        "export HOME=/root\n"
        "export TERM=xterm-256color\n"
        "export LANG=C.UTF-8\n"
        "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
        "export LIBMOUNT_FORCE_MOUNT2=always\n"
        f"{java_env}"
        'export PS1="root@nilix-glibc:\\w# "\n',
    )
    _write_text(
        rootfs,
        "root/.bashrc",
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
        "export TERM=xterm-256color\n"
        "export LANG=C.UTF-8\n"
        "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
        "export LIBMOUNT_FORCE_MOUNT2=always\n"
        f"{java_env}"
        'export PS1="root@nilix-glibc:\\w# "\n',
    )

    if edition == "x11":
        _write_text(rootfs, "etc/X11/xorg.conf", build_desktop_image.XORG_CONF)
        _write_text(rootfs, "root/.Xresources", build_desktop_image.XRESOURCES)
        _write_text(
            rootfs,
            "etc/xdg/openbox/menu.xml",
            build_desktop_image.render_openbox_menu_xml(False, False),
        )
        _write_text(rootfs, "etc/xdg/tint2/tint2rc", build_desktop_image.TINT2RC)
        _write_text(
            rootfs,
            "root/.xinitrc",
            "#!/bin/sh\n"
            "export DISPLAY=:0\n"
            "export HOME=/root\n"
            "export XDG_CONFIG_HOME=/etc/xdg\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            'mkdir -p "$XDG_RUNTIME_DIR"\n'
            'chmod 0700 "$XDG_RUNTIME_DIR"\n'
            "xrdb -merge /root/.Xresources 2>/dev/null || true\n"
            "xsetroot -solid '#0d1117' 2>/dev/null || true\n"
            "openbox >/var/log/openbox.log 2>&1 &\n"
            "OB_PID=$!\n"
            "sleep 0.3\n"
            "tint2 -c /etc/xdg/tint2/tint2rc >/var/log/tint2.log 2>&1 &\n"
            "xterm -geometry 96x28+80+64 -title 'Nilix GNU/glibc Terminal' -e /bin/bash -l >/var/log/xterm.log 2>&1 &\n"
            'wait "$OB_PID"\n',
            0o755,
        )
        _write_text(
            rootfs,
            "usr/bin/startx-nilix",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export DISPLAY=:0\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            'mkdir -p /tmp/.X11-unix /var/log /var/cache/fontconfig "$XDG_RUNTIME_DIR"\n'
            'chmod 1777 /tmp/.X11-unix && chmod 0700 "$XDG_RUNTIME_DIR"\n'
            "rm -f /tmp/.X0-lock /tmp/.X11-unix/X0\n"
            "/usr/lib/xorg/Xorg :0 -config /etc/X11/xorg.conf -noreset -nolisten tcp -logfile /var/log/Xorg.0.log >/var/log/xorg-stdout.log 2>&1 &\n"
            "XPID=$!\n"
            "i=0\n"
            'while [ ! -S /tmp/.X11-unix/X0 ] && [ "$i" -lt 40 ]; do sleep 0.2; i=$((i + 1)); done\n'
            "if [ ! -S /tmp/.X11-unix/X0 ]; then\n"
            "    cat /var/log/Xorg.0.log 2>/dev/null || true\n"
            '    kill "$XPID" 2>/dev/null || true; exit 1\n'
            "fi\n"
            'echo "[nilix-glibc-desktop] X11 display :0 ready"\n'
            "/root/.xinitrc\n"
            'kill "$XPID" 2>/dev/null || true\n',
            0o755,
        )
        # Compile GLib GSettings schemas so GTK3 apps have consistent schema metadata.
        _compile_glib_schemas(rootfs, skip_glib_schemas)

        _write_text(
            rootfs,
            "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "mount -n -t tmpfs -o size=512M tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "if grep -q 'nilix.gui=1' /proc/cmdline 2>/dev/null; then\n"
            "    /usr/bin/startx-nilix\n"
            "fi\n"
            "exec /bin/bash -l\n",
            0o755,
        )
    elif edition in ("wayland", "workstation"):
        sys.path.insert(0, str(SCRIPT_DIR / "assets"))
        import generate_desktop_assets  # noqa: E402

        generate_desktop_assets.generate_aurora_wallpaper(
            rootfs / "usr/share/backgrounds/nilix-aurora.png"
        )
        generate_desktop_assets.generate_panel_icons(rootfs / "usr/share/nilix/icons")
        _write_text(rootfs, "etc/xdg/weston/weston.ini", POLISHED_WESTON_INI)
        _write_text(rootfs, "etc/xdg/foot/foot.ini", build_desktop_image.FOOT_INI)
        _write_text(rootfs, "etc/gtk-3.0/settings.ini", GTK3_DARK_SETTINGS_INI)
        _write_text(rootfs, "etc/firefox-esr/nilix.js", FIREFOX_NILIX_PREFS_JS)
        if _safe_dest_path(rootfs, "usr/lib/firefox-esr/browser/defaults/preferences").is_dir():
            _write_text(
                rootfs,
                "usr/lib/firefox-esr/browser/defaults/preferences/nilix.js",
                FIREFOX_NILIX_PREFS_JS,
            )
        _write_text(rootfs, "usr/bin/firefox-nilix", FIREFOX_NILIX_WRAPPER, 0o755)
        hub_src = SCRIPT_DIR / "assets/nilix_desktop_hub.py"
        if hub_src.is_file():
            _safe_copy_file(hub_src, rootfs, "usr/bin/nilix-desktop-hub", 0o755)
        _write_text(
            rootfs,
            "usr/bin/start-weston-nilix",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            "export SEATD_SOCK=/run/seatd.sock\n"
            "export LIBSEAT_BACKEND=seatd\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "export GDK_BACKEND=wayland\n"
            "export GTK_THEME=Adwaita:dark\n"
            "export MOZ_ENABLE_WAYLAND=1\n"
            'mkdir -p "$XDG_RUNTIME_DIR" /var/log /run/udev/data /var/cache/fontconfig\n'
            'chmod 0700 "$XDG_RUNTIME_DIR"\n'
            "printf 'I:1\\nE:ID_INPUT=1\\nE:ID_INPUT_KEYBOARD=1\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c13:64\n"
            "printf 'I:2\\nE:ID_INPUT=1\\nE:ID_INPUT_MOUSE=1\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c13:65\n"
            "printf 'I:3\\nE:ID_SEAT=seat0\\nG:seat\\n' > /run/udev/data/c226:0\n"
            'if [ -z "$(ls -A /var/cache/fontconfig 2>/dev/null)" ] && [ -x /usr/bin/fc-cache ]; then\n'
            "    /usr/bin/fc-cache -f >/dev/null 2>&1 || true\n"
            "fi\n"
            "rm -f /run/seatd.sock\n"
            "seatd -u root -g root >/var/log/seatd.log 2>&1 &\n"
            "SEATPID=$!\n"
            "sleep 0.3\n"
            "/usr/bin/weston --backend=drm --renderer=pixman --socket=wayland-0 --config=/etc/xdg/weston/weston.ini --log=/var/log/weston.log >/var/log/weston-stdout.log 2>&1 &\n"
            "WPID=$!\n"
            "i=0\n"
            'while [ ! -S "$XDG_RUNTIME_DIR/wayland-0" ] && [ "$i" -lt 40 ]; do sleep 0.2; i=$((i + 1)); done\n'
            'if [ -S "$XDG_RUNTIME_DIR/wayland-0" ]; then\n'
            '    echo "[nilix-glibc-desktop] Wayland display wayland-0 ready"\n'
            "    sleep 1.0\n"
            "    WAYLAND_DISPLAY=wayland-0 /usr/bin/foot >/var/log/foot.log 2>&1 &\n"
            "else\n"
            "    cat /var/log/weston.log /var/log/seatd.log 2>/dev/null || true\n"
            '    kill "$WPID" "$SEATPID" 2>/dev/null || true; exit 1\n'
            "fi\n"
            'wait "$WPID"\n'
            'kill "$SEATPID" 2>/dev/null || true\n',
            0o755,
        )
        _compile_glib_schemas(rootfs, skip_glib_schemas)

        _write_text(
            rootfs,
            "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "mount -n -t tmpfs -o size=512M tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "if grep -q 'nilix.gui=1' /proc/cmdline 2>/dev/null; then\n"
            "    /usr/bin/start-weston-nilix\n"
            "fi\n"
            "exec /bin/bash -l\n",
            0o755,
        )
    elif edition in ("gnome", "kde"):
        sys.path.insert(0, str(SCRIPT_DIR / "assets"))
        import generate_desktop_assets  # noqa: E402

        generate_desktop_assets.generate_aurora_wallpaper(
            rootfs / "usr/share/backgrounds/nilix-aurora.png"
        )
        generate_desktop_assets.generate_panel_icons(rootfs / "usr/share/nilix/icons")
        _write_text(rootfs, "etc/xdg/foot/foot.ini", build_desktop_image.FOOT_INI)
        _write_text(rootfs, "etc/gtk-3.0/settings.ini", GTK3_DARK_SETTINGS_INI)
        _write_text(rootfs, "etc/firefox-esr/nilix.js", FIREFOX_NILIX_PREFS_JS)
        if _safe_dest_path(rootfs, "usr/lib/firefox-esr/browser/defaults/preferences").is_dir():
            _write_text(
                rootfs,
                "usr/lib/firefox-esr/browser/defaults/preferences/nilix.js",
                FIREFOX_NILIX_PREFS_JS,
            )
        _write_text(rootfs, "usr/bin/firefox-nilix", FIREFOX_NILIX_WRAPPER, 0o755)
        hub_src = SCRIPT_DIR / "assets/nilix_desktop_hub.py"
        if hub_src.is_file():
            _safe_copy_file(hub_src, rootfs, "usr/bin/nilix-desktop-hub", 0o755)

        # Register first-class desktop launchers so GNOME Dash/Overview and KDE Plasma
        # expose Nilix Welcome/Installer, System Rescue Center, and Wayland-tuned Firefox.
        _write_text(
            rootfs,
            "usr/share/applications/nilix-desktop-hub.desktop",
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Nilix Welcome & Installer\n"
            "Comment=Install Nilix OS to Hard Drive or open Live Welcome Hub\n"
            "Exec=/usr/bin/python3 -B /usr/bin/nilix-desktop-hub --welcome\n"
            "Icon=/usr/share/nilix/icons/install.png\n"
            "Terminal=false\n"
            "Categories=System;Settings;\n",
        )
        _write_text(
            rootfs,
            "usr/share/applications/nilix-rescue.desktop",
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Nilix System Rescue Center\n"
            "Comment=Disk inspection, e2fsck/fsck.vfat repair, chroot & bootloader recovery\n"
            "Exec=/usr/bin/python3 -B /usr/bin/nilix-desktop-hub --rescue\n"
            "Icon=/usr/share/nilix/icons/rescue.png\n"
            "Terminal=false\n"
            "Categories=System;Utility;\n",
        )
        _write_text(
            rootfs,
            "usr/share/applications/nilix-firefox.desktop",
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Firefox Browser\n"
            "Comment=Browse the World Wide Web (Wayland-tuned)\n"
            "Exec=/usr/bin/firefox-nilix %u\n"
            "Icon=firefox-esr\n"
            "StartupWMClass=firefox-esr\n"
            "Terminal=false\n"
            "Categories=Network;WebBrowser;\n",
        )
        # Hide duplicate upstream firefox-esr.desktop so GNOME/KDE menus launch firefox-nilix
        ff_upstream = _safe_dest_path(rootfs, "usr/share/applications/firefox-esr.desktop")
        if ff_upstream.is_file():
            ff_text = ff_upstream.read_text(encoding="utf-8", errors="ignore")
            if "NoDisplay=true" not in ff_text:
                _write_text(
                    rootfs,
                    "usr/share/applications/firefox-esr.desktop",
                    ff_text.rstrip("\n") + "\nNoDisplay=true\n",
                )
        # Patch lxtask.desktop icon (utilities-system-monitor is absent from Adwaita)
        lxtask_desktop = _safe_dest_path(rootfs, "usr/share/applications/lxtask.desktop")
        if lxtask_desktop.is_file():
            lx_text = lxtask_desktop.read_text(encoding="utf-8", errors="ignore")
            if "Icon=utilities-system-monitor" in lx_text:
                _write_text(
                    rootfs,
                    "usr/share/applications/lxtask.desktop",
                    lx_text.replace(
                        "Icon=utilities-system-monitor",
                        "Icon=/usr/share/nilix/icons/monitor.png",
                    ),
                )

        if edition == "gnome":
            _write_text(
                rootfs,
                "usr/share/glib-2.0/schemas/99-nilix-gnome.gschema.override",
                "[org.gnome.desktop.background]\n"
                "picture-uri='file:///usr/share/backgrounds/nilix-aurora.png'\n"
                "picture-uri-dark='file:///usr/share/backgrounds/nilix-aurora.png'\n"
                "picture-options='zoom'\n"
                "primary-color='#0f172a'\n"
                "secondary-color='#1e3a5f'\n"
                "\n"
                "[org.gnome.desktop.interface]\n"
                "color-scheme='prefer-dark'\n"
                "gtk-theme='Adwaita-dark'\n"
                "icon-theme='Adwaita'\n"
                "clock-show-date=true\n"
                "clock-show-weekday=true\n"
                "\n"
                "[org.gnome.shell]\n"
                "disable-user-extensions=false\n"
                "enabled-extensions=['dash-to-dock@micxgx.gmail.com']\n"
                "favorite-apps=['nilix-desktop-hub.desktop', 'nilix-firefox.desktop', 'pcmanfm.desktop', 'foot.desktop', 'org.xfce.mousepad.desktop', 'nilix-rescue.desktop', 'org.gnome.Settings.desktop']\n"
                "welcome-dialog-last-shown-version='99.0'\n"
                "\n"
                "[org.gnome.shell.extensions.dash-to-dock]\n"
                "dock-position='BOTTOM'\n"
                "dock-fixed=false\n"
                "autohide=true\n"
                "intellihide=true\n"
                "extend-height=false\n"
                "dash-max-icon-size=44\n"
                "show-apps-at-top=false\n"
                "show-trash=false\n"
                "show-mounts=false\n"
                "transparency-mode='FIXED'\n"
                "background-opacity=0.82\n"
                "\n"
                "[org.gnome.desktop.wm.preferences]\n"
                "button-layout='appmenu:minimize,maximize,close'\n"
                "\n"
                "[org.gnome.desktop.session]\n"
                "idle-delay=uint32 0\n"
                "\n"
                "[org.gnome.desktop.screensaver]\n"
                "lock-enabled=false\n",
            )
        else:
            _ensure_dir(rootfs, "root/.config")
            _ensure_dir(rootfs, "root/Desktop")
            _write_text(
                rootfs,
                "root/.config/kdeglobals",
                "[General]\n"
                "ColorScheme=BreezeDark\n"
                "Name=Breeze Dark\n"
                "\n"
                "[Icons]\n"
                "Theme=breeze-dark\n",
            )
            _write_text(
                rootfs,
                "root/.config/plasma-org.kde.plasma.desktop-appletsrc",
                "[Containments][1]\n"
                "activityId=\n"
                "formfactor=0\n"
                "immutability=1\n"
                "lastScreen=0\n"
                "location=0\n"
                "plugin=org.kde.plasma.folder\n"
                "wallpaperplugin=org.kde.image\n"
                "\n"
                "[Containments][1][Wallpaper][org.kde.image][General]\n"
                "Image=file:///usr/share/backgrounds/nilix-aurora.png\n",
            )
            for shortcut in (
                "nilix-desktop-hub.desktop",
                "nilix-firefox.desktop",
                "nilix-rescue.desktop",
            ):
                _safe_copy_file(
                    _safe_dest_path(rootfs, f"usr/share/applications/{shortcut}"),
                    rootfs,
                    f"root/Desktop/{shortcut}",
                    0o755,
                )

        udev_and_dbus_prelude = (
            "export HOME=/root\n"
            "export USER=root\n"
            "export LOGNAME=root\n"
            "export SHELL=/bin/bash\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export XDG_RUNTIME_DIR=/run/user/0\n"
            "export XDG_SESSION_TYPE=wayland\n"
            "export XDG_SESSION_ID=1\n"
            "export XDG_SEAT=seat0\n"
            "export XDG_VTNR=1\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "export PYTHONDONTWRITEBYTECODE=1\n"
            "export TZ=\"${TZ:-UTC}\"\n"
            'mkdir -p "$XDG_RUNTIME_DIR" /run/dbus /run/udev/data /run/udev/tags/seat /run/udev/tags/master-of-seat /tmp/.X11-unix /var/log /var/cache/fontconfig /root/.config /root/.local/share /root/.cache\n'
            'chmod 0700 "$XDG_RUNTIME_DIR" && chmod 1777 /tmp /tmp/.X11-unix\n'
            "printf 'I:1\\nE:ID_INPUT=1\\nE:ID_INPUT_KEYBOARD=1\\nE:ID_SEAT=seat0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c13:64\n"
            "printf 'I:2\\nE:ID_INPUT=1\\nE:ID_INPUT_MOUSE=1\\nE:ID_SEAT=seat0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c13:65\n"
            "printf 'I:3\\nE:ID_SEAT=seat0\\nE:ID_PATH=platform-simple-framebuffer.0\\nE:ID_FOR_SEAT=drm-platform-simple_framebuffer_0\\nG:seat\\nG:master-of-seat\\nQ:seat\\nQ:master-of-seat\\n' > /run/udev/data/c226:0\n"
            "printf 'I:4\\nE:ID_SEAT=seat0\\nE:ID_PATH=platform-simple-framebuffer.0\\nG:seat\\nQ:seat\\n' > /run/udev/data/c226:128\n"
            "touch /run/udev/tags/seat/c13:64 /run/udev/tags/seat/c13:65 /run/udev/tags/seat/c226:0 /run/udev/tags/seat/c226:128 /run/udev/tags/master-of-seat/c226:0\n"
            "if [ -x /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/gdk-pixbuf-query-loaders ]; then\n"
            "    /usr/lib/x86_64-linux-gnu/gdk-pixbuf-2.0/gdk-pixbuf-query-loaders --update-cache >/dev/null 2>&1 || true\n"
            "fi\n"
            "if [ ! -f /usr/share/mime/mime.cache ] && [ -x /usr/bin/update-mime-database ]; then\n"
            "    /usr/bin/update-mime-database /usr/share/mime >/dev/null 2>&1 || true\n"
            "fi\n"
            "rm -f /run/dbus/pid /run/dbus/system_bus_socket\n"
            "dbus-daemon --system --fork\n"
            "/usr/sbin/nilix-logind >/var/log/nilix-logind.log 2>&1 &\n"
            "LPID=$!\n"
            "i=0\n"
            "while [ \"$i\" -lt 100 ]; do\n"
            "    grep -q 'acquired org.freedesktop.login1' /var/log/nilix-logind.log 2>/dev/null && break\n"
            "    sleep 0.2; i=$((i + 1))\n"
            "done\n"
        )
        if edition == "gnome":
            _write_text(
                rootfs,
                "usr/bin/start-gnome-nilix",
                "#!/bin/sh\n"
                + udev_and_dbus_prelude
                + "export XDG_CURRENT_DESKTOP=GNOME\n"
                "export GSETTINGS_BACKEND=memory\n"
                "unset LIBGL_ALWAYS_SOFTWARE GALLIUM_DRIVER\n"
                'echo "[nilix-glibc-desktop] Launching GNOME Shell 48 (Mutter + Atomic KMS + OpenGL ES 3.2)"\n'
                "dbus-run-session -- gnome-shell --wayland --display-server --no-x11 >/var/log/gnome-shell.log 2>&1 &\n"
                "GPID=$!\n"
                "i=0\n"
                'while [ ! -S "$XDG_RUNTIME_DIR/wayland-0" ] && [ "$i" -lt 80 ]; do sleep 0.25; i=$((i + 1)); done\n'
                'if [ -S "$XDG_RUNTIME_DIR/wayland-0" ]; then\n'
                '    echo "[nilix-glibc-desktop] Wayland display wayland-0 ready"\n'
                "fi\n"
                'wait "$GPID"\n'
                'kill "$LPID" 2>/dev/null || true\n',
                0o755,
            )
            desktop_launcher = "/usr/bin/start-gnome-nilix"
        else:
            _write_text(
                rootfs,
                "usr/bin/start-kde-nilix",
                "#!/bin/sh\n"
                + udev_and_dbus_prelude
                + "export XDG_CURRENT_DESKTOP=KDE\n"
                "export DESKTOP_SESSION=plasma\n"
                "export KDE_SESSION_VERSION=6\n"
                "export QT_QPA_PLATFORM=wayland\n"
                "export QT_QUICK_BACKEND=software\n"
                "export KWIN_COMPOSE=Q\n"
                "rm -f /usr/share/dbus-1/system-services/org.freedesktop.UDisks2.service /usr/share/dbus-1/system-services/org.freedesktop.UPower.service 2>/dev/null || true\n"
                'echo "[nilix-glibc-desktop] Launching KDE Plasma 6 (kwin_wayland + plasmashell)"\n'
                "dbus-run-session -- sh -c '\n"
                "    kwin_wayland --drm --no-lockscreen --socket=wayland-0 >/var/log/kwin.log 2>&1 &\n"
                "    KWPID=$!\n"
                "    i=0\n"
                "    while [ ! -S /run/user/0/wayland-0 ] && [ \"$i\" -lt 50 ]; do sleep 0.2; i=$((i + 1)); done\n"
                "    if [ -S /run/user/0/wayland-0 ]; then\n"
                "        echo \"[nilix-glibc-desktop] Wayland display wayland-0 ready\"\n"
                "        WAYLAND_DISPLAY=wayland-0 plasmashell --no-respawn >/var/log/plasmashell.log 2>&1 &\n"
                "        PSPID=$!\n"
                "        sleep 3\n"
                "        WAYLAND_DISPLAY=wayland-0 konsole -e /bin/bash >/var/log/konsole.log 2>&1 &\n"
                "        wait \"$KWPID\"\n"
                "        kill \"$PSPID\" 2>/dev/null || true\n"
                "    fi\n"
                "'\n"
                'kill "$LPID" 2>/dev/null || true\n',
                0o755,
            )
            desktop_launcher = "/usr/bin/start-kde-nilix"
        _compile_glib_schemas(rootfs, skip_glib_schemas)
        _write_text(
            rootfs,
            "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "mount -n -t tmpfs -o size=512M tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "if grep -q 'nilix.gui=1' /proc/cmdline 2>/dev/null; then\n"
            f"    {desktop_launcher}\n"
            "fi\n"
            "exec /bin/bash -l\n",
            0o755,
        )
    else:
        _compile_glib_schemas(rootfs, skip_glib_schemas)
        _write_text(
            rootfs,
            "etc/nilix/boot-script.sh",
            "#!/bin/sh\n"
            "export HOME=/root\n"
            "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
            "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n"
            "export LIBMOUNT_FORCE_MOUNT2=always\n"
            "mount -n -t tmpfs -o size=512M tmpfs /dev/shm 2>/dev/null || true\n"
            "chmod 1777 /dev/shm 2>/dev/null || true\n"
            "exec /bin/bash -l\n",
            0o755,
        )


def _install_nilix_binaries(
    rootfs: Path, userspace_dir: Path, efi_bin: Path, kernel_elf: Path
) -> None:
    """Install Nilix native system suite + musl loader + boot payloads into the glibc rootfs."""
    # `nilix-init` is static; `nilix-net`, `nilix-install`, `nilixctl`, `nilix-sh`, `nilix-run`
    # are musl PIE binaries that coexist cleanly alongside glibc when `/lib/ld-musl-x86_64.so.1`
    # is present.
    musl_loader = build_live_iso.find_musl_loader()
    _safe_copy_file(musl_loader, rootfs, "usr/lib/ld-musl-x86_64.so.1", 0o755)

    for src_rel, dst_rel in (
        ("sbin/nilix-init", "usr/sbin/nilix-init"),
        ("sbin/nilix-net", "usr/sbin/nilix-net"),
        ("sbin/nilix-install", "usr/sbin/nilix-install"),
        ("usr/bin/nilixctl", "usr/bin/nilixctl"),
        ("usr/bin/nilix-sh", "usr/bin/nilix-sh"),
        ("usr/bin/nilix-run", "usr/bin/nilix-run"),
    ):
        src = userspace_dir / src_rel
        if not src.is_file():
            raise FileNotFoundError(f"missing Nilix userspace binary: {src}")
        _safe_copy_file(src, rootfs, dst_rel, 0o755)

    for src, dst_rel in ((efi_bin, "boot/BOOTX64.EFI"), (kernel_elf, "boot/kernel.elf")):
        _safe_copy_file(src, rootfs, dst_rel, 0o644)


def build_glibc_nilix_cfg(
    edition: str,
    version: str,
    root_uuid: uuid.UUID,
    timeout_secs: int = 3,
    *,
    kernel_sha256: str | None = None,
) -> str:
    sha_line = f"    kernel_sha256 {kernel_sha256.lower()}\n" if kernel_sha256 else ""
    if edition in ("x11", "wayland", "workstation", "gnome", "kde"):
        if edition == "x11":
            label = "X11 + Openbox + GTK3"
        elif edition == "workstation":
            label = "Wayland Workstation (Weston 14 + GCC/Rust/Python/Node/Go/Java)"
        elif edition == "gnome":
            label = "GNOME Shell 48 Workstation (Mutter + OpenGL ES 3.2 + D-Bus)"
        elif edition == "kde":
            label = "KDE Plasma 6 Desktop (KWin Wayland + Plasma + Konsole)"
        else:
            label = "Wayland (Weston 14 + seatd + Foot)"
        return (
            f"# Nilix OS {version} GNU/glibc {edition} UEFI Boot Configuration (Schema v2)\n"
            "schema 2\n"
            f"timeout {timeout_secs}\n"
            "default g0001\n"
            "known_good g0001\n\n"
            f"entry Nilix OS {version} GNU/glibc ({label}, g0001)\n"
            "    id g0001\n"
            "    role known-good\n"
            "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.gui=1 nilix.gen=g0001\n\n"
            f"entry Nilix OS {version} GNU/glibc Console Shell (bash + coreutils)\n"
            "    id g0001-cli\n"
            "    role console\n"
            "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.gen=g0001\n\n"
            f"entry Nilix OS {version} GNU/glibc Recovery Shell\n"
            "    id recovery\n"
            "    role recovery\n"
            "    kernel \\nilix\\fallback\\kernel.elf\n"
            f"{sha_line}"
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
        )
    return (
        f"# Nilix OS {version} GNU/glibc Base UEFI Boot Configuration (Schema v2)\n"
        "schema 2\n"
        f"timeout {timeout_secs}\n"
        "default g0001\n"
        "known_good g0001\n\n"
        f"entry Nilix OS {version} GNU/glibc Base (bash + coreutils, g0001)\n"
        "    id g0001\n"
        "    role known-good\n"
        "    kernel \\nilix\\gen\\g0001\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.gen=g0001\n\n"
        f"entry Nilix OS {version} GNU/glibc Recovery Shell\n"
        "    id recovery\n"
        "    role recovery\n"
        "    kernel \\nilix\\fallback\\kernel.elf\n"
        f"{sha_line}"
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init nilix.mode=recovery\n"
    )


def build_glibc_edition(
    edition: str,
    version: str,
    out_dir: Path,
    efi_bin: Path,
    kernel_elf: Path,
    userspace_dir: Path | None,
    build_epoch: int,
    mirror: str,
    suite: str,
    arch: str,
    cache_dir: Path,
    extra_pkgs: tuple[str, ...] = (),
    root_size_mb: int | None = None,
    with_qcow2: bool = True,
    packages_sha256: str | None = None,
    skip_glib_schemas: bool = False,
    compress_raw_xz: bool = False,
    drop_raw: bool = False,
    rootfs_only: bool = False,
    release_pubkey: Path | None = None,
) -> dict[str, object]:
    if edition not in VALID_EDITIONS:
        raise ValueError(f"unsupported glibc edition: {edition!r} (expected one of {VALID_EDITIONS})")
    version = build_live_iso.validate_release_version(version)
    for req in (efi_bin, kernel_elf):
        if not req.is_file():
            raise FileNotFoundError(
                f"missing required boot artifact {req} (run `make build` first)"
            )

    qemu_img: str | None = None
    if not rootfs_only and with_qcow2:
        qemu_img = shutil.which("qemu-img")
        if not qemu_img:
            raise RuntimeError(
                "qemu-img not found in PATH (install qemu-utils or pass --no-qcow2)"
            )
    if not rootfs_only and compress_raw_xz and not shutil.which("xz"):
        raise RuntimeError("xz not found in PATH (install xz-utils or omit --compress-raw-xz)")
    if edition in ("x11", "wayland", "workstation", "gnome", "kde") and not skip_glib_schemas:
        if not shutil.which("glib-compile-schemas"):
            raise RuntimeError(
                "glib-compile-schemas not found in PATH (install libglib2.0-bin or pass --skip-glib-schemas)"
            )

    old_umask = os.umask(0o022)
    try:
        if userspace_dir is None:
            userspace_dir = REPO_ROOT / "target" / "userspace-dist"
            build_live_iso.ensure_system_dist(userspace_dir, reuse_prebuilt=False)
        else:
            build_live_iso.ensure_system_dist(userspace_dir, reuse_prebuilt=True)

        packages, provides = load_debian_index(
            mirror, suite, arch, cache_dir, packages_sha256=packages_sha256
        )
        roots = list(PROFILES[edition]) + list(extra_pkgs)
        resolved = resolve_packages(roots, packages, provides)
        print(f"Resolved {len(resolved)} Debian {suite}/{arch} packages for glibc-{edition}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            deb_paths = list(pool.map(lambda m: fetch_deb(m, mirror, cache_dir), resolved))

        disk_guid = build_release_images.deterministic_uuid(f"nilix-glibc-{edition}-disk-{version}")
        esp_uuid = build_release_images.deterministic_uuid(f"nilix-glibc-{edition}-esp-{version}")
        root_uuid = build_release_images.deterministic_uuid(f"nilix-glibc-{edition}-root-{version}")
        fs_uuid = build_release_images.deterministic_uuid(f"nilix-glibc-{edition}-ext3-{version}")
        hash_seed = build_release_images.deterministic_uuid(f"nilix-glibc-{edition}-seed-{version}")

        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"nilix-{version}-glibc-{edition}-x86_64"
        raw_img = out_dir / f"{prefix}.img"
        qcow2_img = out_dir / f"{prefix}.qcow2"
        rootfs_tar = out_dir / f"{prefix}-rootfs.tar.gz"

        with tempfile.TemporaryDirectory(prefix=f"nilix-glibc-{edition}-") as tmp_s:
            tmp = Path(tmp_s)
            staged_efi = tmp / "BOOTX64.EFI"
            staged_kernel = tmp / "kernel.elf"
            shutil.copy2(efi_bin, staged_efi)
            shutil.copy2(kernel_elf, staged_kernel)
            os.chmod(staged_efi, 0o644)
            os.chmod(staged_kernel, 0o644)

            rootfs = tmp / "rootfs"
            rootfs.mkdir(mode=0o755)
            os.chmod(rootfs, 0o755)
            for rel in (
                "usr",
                "usr/bin",
                "usr/sbin",
                "usr/lib",
                "usr/lib64",
                "usr/lib/x86_64-linux-gnu",
            ):
                d = rootfs / rel
                d.mkdir(parents=True, exist_ok=True)
                os.chmod(d, 0o755)
            for link in USRMERGE_DIRS:
                os.symlink(f"usr/{link}", rootfs / link)

            for deb in deb_paths:
                extract_deb_into_rootfs(deb, rootfs)

            for rel in TRIM_DIRS:
                p = _safe_dest_path(rootfs, rel)
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)

            staged_kernel_sha256 = build_release_images.sha256_file(staged_kernel)
            _install_nilix_binaries(rootfs, userspace_dir, staged_efi, staged_kernel)
            _configure_glibc_rootfs(
                rootfs,
                edition,
                version,
                suite,
                esp_uuid,
                root_uuid,
                resolved,
                skip_glib_schemas=skip_glib_schemas,
            )
            glibc_base_cmdline = (
                "console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init nilix.gui=1"
                if edition in ("x11", "wayland", "workstation", "gnome", "kde")
                else "console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init"
            )
            # Keep the portable rootfs tarball free of disk-specific generation state
            # (`root_partuuid` / `g0001`) and hardcoded `keep_generations`; leave retention
            # unset so `nilix-install` targets (48/128/256 MiB ESP) derive it dynamically.
            build_release_images.seed_rolling_kernel_policy(
                rootfs,
                esp_mb=None,
                release_pubkey=release_pubkey,
            )
            build_live_iso._set_tree_mtime(rootfs, build_epoch)

            # 1. Deterministic rootfs tarball
            build_release_images.write_deterministic_tar_gz(rootfs, rootfs_tar, build_epoch)

            layout: dict[str, object] | None = None
            if not rootfs_only:
                # Seed matched-disk retention count and generation index for this 256 MiB GPT disk.
                build_release_images.seed_rolling_kernel_policy(
                    rootfs,
                    esp_mb=build_release_images.INSTALLED_ESP_MB,
                    release_pubkey=release_pubkey,
                )
                build_release_images.seed_rolling_kernel_generation_index(
                    rootfs,
                    version=version,
                    root_uuid=root_uuid,
                    kernel_sha256=staged_kernel_sha256,
                    base_cmdline=glibc_base_cmdline,
                    build_epoch=build_epoch,
                )
                build_live_iso._set_tree_mtime(rootfs, build_epoch)

                # 2. Deterministic FAT32 ESP (256 MiB default for rolling kernel generations)
                nilix_cfg = tmp / "nilix.cfg"
                nilix_cfg.write_text(
                    build_glibc_nilix_cfg(
                        edition, version, root_uuid, kernel_sha256=staged_kernel_sha256
                    ),
                    encoding="utf-8",
                )
                esp_img = tmp / "esp.img"
                build_release_images.build_installed_esp_image(
                    esp_img=esp_img,
                    efi_bin=staged_efi,
                    kernel_elf=staged_kernel,
                    nilix_cfg=nilix_cfg,
                    size_mb=build_release_images.INSTALLED_ESP_MB,
                    build_epoch=build_epoch,
                )

                # 3. Deterministic Ext3 JBD2 rootfs partition
                eff_root_mb = root_size_mb if root_size_mb is not None else ROOT_SIZE_MB[edition]
                root_img = tmp / "root.img"
                build_release_images.build_installed_ext3_image(
                    root_img=root_img,
                    installed_rootfs=rootfs,
                    size_mb=eff_root_mb,
                    fs_uuid=fs_uuid,
                    hash_seed=hash_seed,
                    build_epoch=build_epoch,
                )
                # Reclaim unpacked rootfs staging before assembling the full raw GPT disk
                # so peak disk usage stays bounded on CI runners.
                shutil.rmtree(rootfs)

                # 4. Assemble UEFI GPT raw disk
                layout = build_release_images.assemble_gpt_disk(
                    out_img=raw_img,
                    disk_guid=disk_guid,
                    partitions=[
                        (build_release_images.GPT_TYPE_ESP, esp_uuid, "NILIX_ESP", esp_img),
                        (build_release_images.GPT_TYPE_LINUX_FS, root_uuid, "NILIX_ROOT", root_img),
                    ],
                )
                root_img.unlink(missing_ok=True)
                esp_img.unlink(missing_ok=True)

        artifacts: list[Path] = [rootfs_tar]
        raw_mib = 0
        if not rootfs_only:
            if with_qcow2:
                assert qemu_img is not None
                subprocess.run(
                    [
                        qemu_img,
                        "convert",
                        "-f",
                        "raw",
                        "-O",
                        "qcow2",
                        "-c",
                        "-m",
                        "1",
                        str(raw_img),
                        str(qcow2_img),
                    ],
                    check=True,
                )
                subprocess.run([qemu_img, "check", "-q", str(qcow2_img)], check=True)
                artifacts.append(qcow2_img)
            if compress_raw_xz:
                raw_xz = out_dir / f"{prefix}.img.xz"
                # Fixed --block-size with >=2 threads uses xz's deterministic
                # multi-threaded block encoder (identical SHA-256 across 2..8 cores)
                # while cutting multi-GiB workstation compression from ~20m to ~1-2m.
                xz_threads = max(2, min(os.cpu_count() or 2, 8))
                build_release_images.compress_xz_deterministic(
                    raw_img,
                    raw_xz,
                    level=3,
                    block_size="16MiB",
                    threads=xz_threads,
                )
                artifacts.append(raw_xz)
            raw_mib = raw_img.stat().st_size // (1024 * 1024)
            if drop_raw:
                raw_img.unlink()
            else:
                artifacts.append(raw_img)

        checksum_lines: list[str] = []
        artifact_meta: list[dict[str, object]] = []
        for path in sorted(artifacts, key=lambda p: p.name):
            digest = _sha256_file(path)
            size = path.stat().st_size
            checksum_lines.append(f"{digest}  {path.name}")
            artifact_meta.append({"name": path.name, "size": size, "sha256": digest})

        (out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        manifest = {
            "name": "Nilix OS",
            "version": version,
            "edition": f"glibc-{edition}",
            "libc": f"glibc (Debian {suite} {arch})",
            "build_epoch": build_epoch,
            "package_count": len(resolved),
            "disk_layout": layout,
            "artifacts": artifact_meta,
        }
        (out_dir / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if rootfs_only:
            tar_mib = rootfs_tar.stat().st_size / (1024 * 1024)
            print(f"Built glibc-{edition} rootfs tarball: {rootfs_tar.name} ({tar_mib:.1f} MiB)")
        else:
            print(f"Built glibc-{edition} image: {prefix} ({raw_mib} MiB raw)")
        return manifest
    finally:
        os.umask(old_umask)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edition", choices=VALID_EDITIONS, default="base")
    ap.add_argument("--version", default="1.2.0-dev")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--efi-bin", type=Path, default=REPO_ROOT / "esp/EFI/BOOT/BOOTX64.EFI")
    ap.add_argument("--kernel-elf", type=Path, default=REPO_ROOT / "esp/kernel.elf")
    ap.add_argument("--userspace-dir", type=Path, default=None)
    ap.add_argument(
        "--build-epoch",
        type=int,
        default=int(os.environ.get("SOURCE_DATE_EPOCH", str(build_live_iso.DEFAULT_BUILD_EPOCH))),
    )
    ap.add_argument("--mirror", default=DEFAULT_MIRROR)
    ap.add_argument("--suite", default=DEFAULT_SUITE)
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--packages-sha256", default=None)
    ap.add_argument("--extra-pkg", action="append", default=[])
    ap.add_argument("--root-size-mb", type=int, default=None)
    ap.add_argument("--no-qcow2", action="store_true")
    ap.add_argument("--skip-glib-schemas", action="store_true")
    ap.add_argument("--compress-raw-xz", action="store_true")
    ap.add_argument("--drop-raw", action="store_true")
    ap.add_argument(
        "--rootfs-only",
        action="store_true",
        help="Build only the deterministic -rootfs.tar.gz payload + SHA256SUMS.txt + MANIFEST.json (skip GPT/Ext3/QCOW2 disk creation)",
    )
    ap.add_argument(
        "--release-pubkey",
        type=Path,
        default=None,
        help="Optional Ed25519 release public key installed to /etc/nilix/keys/release.pub",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_glibc_edition(
        edition=args.edition,
        version=args.version,
        out_dir=args.out_dir,
        efi_bin=args.efi_bin,
        kernel_elf=args.kernel_elf,
        userspace_dir=args.userspace_dir,
        build_epoch=args.build_epoch,
        mirror=args.mirror,
        suite=args.suite,
        arch=args.arch,
        cache_dir=args.cache_dir,
        extra_pkgs=tuple(args.extra_pkg),
        root_size_mb=args.root_size_mb,
        with_qcow2=not args.no_qcow2,
        packages_sha256=args.packages_sha256,
        skip_glib_schemas=args.skip_glib_schemas,
        compress_raw_xz=args.compress_raw_xz,
        drop_raw=args.drop_raw,
        rootfs_only=args.rootfs_only,
        release_pubkey=args.release_pubkey,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
