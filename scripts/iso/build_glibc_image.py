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

All `.deb` downloads are SHA-256 verified against a Debian `Packages.xz`
index authenticated by gpgv or an explicit SHA-256 pin. Packages are
extracted rootlessly in pure Python (with `zstd` for `data.tar.zst`),
and normalized to UID/GID 0 with `SOURCE_DATE_EPOCH`.

Outputs under `--out-dir`:
  - `nilix-<ver>-glibc-<edition>-x86_64.img`           (bootable UEFI GPT raw disk)
  - `nilix-<ver>-glibc-<edition>-x86_64.qcow2`         (compressed QEMU/KVM image, if qemu-img present)
  - `nilix-<ver>-glibc-<edition>-x86_64-rootfs.tar.gz` (deterministic rootfs tarball)
  - `SHA256SUMS.txt` & `MANIFEST.json`
"""
from __future__ import annotations

import argparse
from collections import deque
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
sys.path.insert(0, str(REPO_ROOT / "scripts/distro"))
import build_desktop_image  # noqa: E402
import build_live_iso  # noqa: E402
import build_release_images  # noqa: E402
import registry as distro_registry  # noqa: E402
from package_indexes import debian_packages_digest  # noqa: E402
from rootfs_paths import safe_dest_path as _safe_dest_path  # noqa: E402

DISTRO_REGISTRY = distro_registry.DistroRegistry(REPO_ROOT / "distro")
_GLIBC_SUBSTRATE = DISTRO_REGISTRY.substrates["glibc-debian-trixie"]

DEFAULT_MIRROR = _GLIBC_SUBSTRATE.mirror
DEFAULT_SUITE = _GLIBC_SUBSTRATE.suite
DEFAULT_ARCH = _GLIBC_SUBSTRATE.arch
DEFAULT_CACHE_DIR = REPO_ROOT / "build" / ".cache" / f"debian-{DEFAULT_SUITE}"

VALID_EDITIONS = ("base", "x11", "wayland", "workstation", "gnome", "kde")
_GLIBC_PRESETS: dict[str, distro_registry.ResolvedProfile] = {
    ed: DISTRO_REGISTRY.resolve_preset(f"glibc-{ed}") for ed in VALID_EDITIONS
}
ROOT_SIZE_MB: dict[str, int] = {ed: _GLIBC_PRESETS[ed].root_size_mb for ed in VALID_EDITIONS}

RESCUE_CLI_PACKAGES: tuple[str, ...] = (
    DISTRO_REGISTRY.blocks["toolkit.rescue"].packages["glibc-debian-trixie"].install
)
DESKTOP_APPS_AND_RESCUE_PACKAGES: tuple[str, ...] = (
    DISTRO_REGISTRY.blocks["desktop.apps"].packages["glibc-debian-trixie"].install
    + RESCUE_CLI_PACKAGES
)

def _block_overlay_text(
    block_id: str, target: str, *, require_when_block: str | None = None
) -> str:
    blk = DISTRO_REGISTRY.blocks[block_id]
    for mf in blk.files:
        if mf.target != target:
            continue
        if mf.substrates and _GLIBC_SUBSTRATE.id not in mf.substrates:
            continue
        if require_when_block is not None and require_when_block not in mf.when_blocks:
            continue
        return mf.source_abs.read_text(encoding="utf-8")
    raise KeyError(f"missing overlay {target!r} in block {block_id!r} for {_GLIBC_SUBSTRATE.id}")


POLISHED_WESTON_INI = _block_overlay_text(
    "display.wayland", "/etc/xdg/weston/weston.ini", require_when_block="desktop.apps"
)
GTK3_DARK_SETTINGS_INI = _block_overlay_text("desktop.apps", "/etc/gtk-3.0/settings.ini")
FIREFOX_NILIX_PREFS_JS = _block_overlay_text("desktop.apps", "/etc/firefox-esr/nilix.js")
FIREFOX_NILIX_WRAPPER = _block_overlay_text("desktop.apps", "/usr/bin/firefox-nilix")

# Top-level Debian usrmerge directories.
USRMERGE_DIRS = ("bin", "sbin", "lib", "lib64")

# Documentation / lintian paths trimmed for compact, deterministic images.
TRIM_DIRS: tuple[str, ...] = _GLIBC_SUBSTRATE.trim_globs

# Packages intentionally omitted when computing a minimal Nilix-init closure.
SKIP_PACKAGES: frozenset[str] = _GLIBC_SUBSTRATE.exclude_packages

PROFILES: dict[str, tuple[str, ...]] = {
    ed: _GLIBC_PRESETS[ed].packages for ed in VALID_EDITIONS
}

_DEP_TOKEN_RE = re.compile(
    r"\s*(?P<name>[a-z0-9][a-z0-9+.-]*)(?::(?P<arch>[a-z0-9-]+))?"
    r"(?:\s*\(\s*(?P<op>=|>=|<=|>>|<<)\s*(?P<version>[a-zA-Z0-9.+:~-]+)\s*\))?\s*\Z"
)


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
    *,
    package_pins: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Authenticate both cached and newly downloaded indexes before parsing."""
    packages, provides, _ = _load_debian_index_with_snapshot(
        mirror, suite, arch, cache_dir, packages_sha256, package_pins=package_pins
    )
    return packages, provides


def _load_debian_index_with_snapshot(
    mirror: str,
    suite: str,
    arch: str,
    cache_dir: Path,
    packages_sha256: str | None,
    *,
    package_pins: dict[str, str] | None,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]], str]:
    """Bind the lockfile snapshot to the exact bytes verified and parsed here."""
    expected = _GLIBC_SUBSTRATE.index_sha256
    expected_size = None
    if packages_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", packages_sha256):
            raise ValueError("invalid Packages.xz SHA-256 pin")
        if expected is not None and expected != packages_sha256.lower():
            raise ValueError("Packages.xz SHA-256 conflicts with substrate pin")
        expected = packages_sha256.lower()
    base = f"{mirror.rstrip('/')}/dists/{suite}"
    if expected is None:
        signed = cache_dir / f"InRelease-{suite}"
        if signed.exists():
            expected, expected_size = debian_packages_digest(
                signed.read_bytes(), _GLIBC_SUBSTRATE, suite, arch
            )
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".InRelease-{suite}.", suffix=".tmp", dir=cache_dir
            )
            os.close(fd)
            tmp_signed = Path(tmp_name)
            try:
                _download_atomic(f"{base}/InRelease", tmp_signed)
                expected, expected_size = debian_packages_digest(
                    tmp_signed.read_bytes(), _GLIBC_SUBSTRATE, suite, arch
                )
                os.replace(tmp_signed, signed)
            finally:
                tmp_signed.unlink(missing_ok=True)
    idx_path = cache_dir / f"Packages-{suite}-{arch}.xz"
    if not idx_path.exists():
        url = f"{base}/main/binary-{arch}/Packages.xz"
        print(f"Downloading {url} ...")
        _download_atomic(url, idx_path, expected_sha256=expected)
    compressed = idx_path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != expected:
        raise RuntimeError(f"SHA-256 mismatch for Debian index {idx_path}")
    if expected_size is not None and len(compressed) != expected_size:
        raise RuntimeError(f"size mismatch for Debian index {idx_path}")

    packages: dict[str, dict[str, str]] = {}
    provides: dict[str, list[str]] = {}

    with lzma.open(io.BytesIO(compressed), "rt", encoding="utf-8", errors="replace") as f:
        stanza: dict[str, str] = {}
        last_key: str | None = None
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line:
                if stanza:
                    _record_stanza(stanza, packages, provides, package_pins)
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
            _record_stanza(stanza, packages, provides, package_pins)

    for name, version in (package_pins or {}).items():
        if name not in packages:
            raise RuntimeError(f"pinned Debian package {name}={version} not found in index")
    for prov_list in provides.values():
        prov_list.sort()
    snapshot = (
        _GLIBC_SUBSTRATE.verified_snapshot
        if _GLIBC_SUBSTRATE.index_sha256 is not None
        else f"unpinned:sha256:{expected}"
    )
    return packages, provides, snapshot


def _compare_version_part(left: str, right: str) -> int:
    """Compare alternating non-digit and numeric runs (Debian Policy §5.6.12)."""
    def order(char: str) -> int:
        if char == "~":
            return -1
        if not char or char.isdigit():
            return 0
        return ord(char) if char.isalpha() else ord(char) + 256

    i = j = 0
    while i < len(left) or j < len(right):
        while (i < len(left) and not left[i].isdigit()) or (
            j < len(right) and not right[j].isdigit()
        ):
            a, b = order(left[i:i + 1]), order(right[j:j + 1])
            if a != b:
                return 1 if a > b else -1
            i += 1
            j += 1

        # Compare significant lengths first, without a limit on integer size.
        start_i, start_j = i, j
        while i < len(left) and left[i].isdigit():
            i += 1
        while j < len(right) and right[j].isdigit():
            j += 1
        x, y = left[start_i:i].lstrip("0"), right[start_j:j].lstrip("0")
        if x != y:
            return 1 if (len(x), x) > (len(y), y) else -1
    return 0


def compare_debian_versions(left: str, right: str) -> int:
    """Return -1, 0 or 1 in dpkg version order."""
    def split(version: str) -> tuple[int, str, str]:
        epoch, sep, rest = version.partition(":")
        if not sep:
            epoch, rest = "0", version
        upstream, sep, revision = rest.rpartition("-")
        if not sep:
            upstream, revision = rest, "0"
        if not epoch.isdigit() or not upstream or not revision:
            raise ValueError(f"invalid Debian version: {version!r}")
        return int(epoch), upstream, revision

    e1, u1, r1 = split(left)
    e2, u2, r2 = split(right)
    if e1 != e2:
        return 1 if e1 > e2 else -1
    return _compare_version_part(u1, u2) or _compare_version_part(r1, r2)


def _provided_versions(meta: dict[str, str]) -> dict[str, str | None]:
    provided = {}
    for item in meta.get("Provides", "").split(","):
        match = _DEP_TOKEN_RE.fullmatch(item)
        if match and match["op"] in (None, "="):
            provided[match["name"]] = match["version"]
    return provided


def _record_stanza(
    stanza: dict[str, str],
    packages: dict[str, dict[str, str]],
    provides: dict[str, list[str]],
    package_pins: dict[str, str] | None = None,
) -> None:
    name = stanza.get("Package")
    version = stanza.get("Version")
    if not name or not version or "Filename" not in stanza or "SHA256" not in stanza:
        return
    pin = (package_pins or {}).get(name)
    if pin is not None and version != pin:
        return
    previous = packages.get(name)
    if previous is not None:
        if pin is None and compare_debian_versions(version, previous["Version"]) <= 0:
            return
        # An older stanza's virtual packages must not outlive that version.
        for virtual in _provided_versions(previous):
            provides[virtual].remove(name)
            if not provides[virtual]:
                del provides[virtual]
    packages[name] = {
        "Package": name,
        "Version": version,
        "Architecture": stanza.get("Architecture", ""),
        "Size": stanza.get("Size", "0"),
        "Filename": stanza["Filename"],
        "SHA256": stanza["SHA256"].lower(),
        "Pre-Depends": stanza.get("Pre-Depends", ""),
        "Depends": stanza.get("Depends", ""),
        "Provides": stanza.get("Provides", ""),
    }
    for virtual in _provided_versions(stanza):
        provides.setdefault(virtual, []).append(name)


def _satisfies_version(dep: re.Match[str], version: str | None) -> bool:
    if not dep["op"]:
        return True
    if not version:
        return False
    cmp = compare_debian_versions(version, dep["version"])
    return {
        "=": cmp == 0, ">=": cmp >= 0, "<=": cmp <= 0,
        ">>": cmp > 0, "<<": cmp < 0,
    }[dep["op"]]


def resolve_packages(
    roots: list[str],
    packages: dict[str, dict[str, str]],
    provides: dict[str, list[str]],
    *,
    skip_packages: frozenset[str] = SKIP_PACKAGES,
) -> list[dict[str, str]]:
    """Resolve versioned Pre-Depends and Depends, including virtual packages."""
    selected: dict[str, dict[str, str]] = {}
    queue: deque[str] = deque()

    def enqueue(name: str) -> None:
        if name not in selected:
            selected[name] = packages[name]
            queue.append(name)

    def require(clause: str, context: str) -> None:
        concrete: list[str] = []
        virtual: list[str] = []
        required = False
        for alt in clause.split("|"):
            dep = _DEP_TOKEN_RE.fullmatch(alt)
            if dep is None:
                raise RuntimeError(f"{context}: invalid Debian dependency {alt!r}")
            name = dep["name"]
            if name in skip_packages:
                continue
            required = True
            for candidate in (name, *provides.get(name, ())):
                meta = packages.get(candidate)
                if not meta or candidate in skip_packages:
                    continue
                arch = meta.get("Architecture") or DEFAULT_ARCH
                if dep["arch"] not in (None, "native", "any", DEFAULT_ARCH if arch == "all" else arch):
                    continue
                if candidate == name:
                    version = meta.get("Version")
                else:
                    # A versioned dependency needs a versioned Provides. The
                    # provider's own package version has no bearing on it.
                    version = _provided_versions(meta).get(name)
                if _satisfies_version(dep, version):
                    if candidate in selected:
                        return
                    (concrete if candidate == name else virtual).append(candidate)
        if not required:
            return
        if not concrete and not virtual:
            raise RuntimeError(f"{context}: unsatisfied Debian dependency {clause.strip()!r}")
        enqueue((concrete or virtual)[0])

    for root in roots:
        if root in skip_packages:
            continue
        # An explicitly requested concrete package must be installed even
        # when another root already provides the same name virtually.
        if root in packages:
            enqueue(root)
        else:
            require(root, "Debian root package")
    while queue:
        name = queue.popleft()
        for field in ("Pre-Depends", "Depends"):
            value = selected[name].get(field, "")
            if value.strip():
                for clause in value.split(","):
                    require(clause, f"{name} {field}")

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


def _read_deb_ar_members(deb_path: Path) -> tuple[tuple[str, bytes], tuple[str, bytes] | None]:
    """Parse a `.deb` (`ar` archive) in pure Python and return `(data_member, control_member)`."""
    raw = deb_path.read_bytes()
    if not raw.startswith(b"!<arch>\n"):
        raise RuntimeError(f"invalid .deb ar magic in {deb_path}")
    pos = 8
    length = len(raw)
    data_member: tuple[str, bytes] | None = None
    control_member: tuple[str, bytes] | None = None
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
            data_member = (name, payload)
        elif name.startswith("control.tar"):
            control_member = (name, payload)
    if data_member is None:
        raise RuntimeError(f"no data.tar.* member found in {deb_path}")
    return data_member, control_member


def _read_deb_data_tar(deb_path: Path) -> tuple[str, bytes]:
    """Parse a `.deb` (`ar` archive) in pure Python and return `(member_name, payload)`."""
    data_member, _ = _read_deb_ar_members(deb_path)
    return data_member


def _decompress_tar_member(member_name: str, payload: bytes) -> io.BytesIO:
    if member_name in ("data.tar", "control.tar"):
        return io.BytesIO(payload)
    if member_name.endswith(".xz"):
        return io.BytesIO(lzma.decompress(payload))
    if member_name.endswith(".gz"):
        return io.BytesIO(gzip.decompress(payload))
    if member_name.endswith(".zst"):
        zstd = shutil.which("zstd")
        if not zstd:
            raise RuntimeError(f"zstd not found in PATH (required to extract {member_name})")
        proc = subprocess.run([zstd, "-dc"], input=payload, capture_output=True, check=True)
        return io.BytesIO(proc.stdout)
    raise RuntimeError(f"unsupported Debian archive format: {member_name}")


_decompress_data_tar = _decompress_tar_member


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


def extract_deb_into_rootfs(
    deb_path: Path, rootfs: Path, *, meta: dict[str, str] | None = None
) -> dict[str, object]:
    """Extract a `.deb` data archive safely and rootlessly into a usrmerged rootfs.

    Returns extracted dpkg control metadata and normalized installed paths so
    `initialize_dpkg_database` can register every pre-installed package cleanly.
    """
    (member_name, payload), control_member = _read_deb_ar_members(deb_path)
    tar_bytes = _decompress_tar_member(member_name, payload)
    hardlinks: list[tuple[str, str]] = []
    installed_paths: set[str] = {"/."}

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

            # Record installed path and its parent directories for dpkg `.list`.
            parts = rel.split("/")
            for depth in range(1, len(parts) + 1):
                installed_paths.add("/" + "/".join(parts[:depth]))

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

    control_text = ""
    conffiles_text = ""
    md5sums_text = ""
    if control_member is not None:
        c_name, c_payload = control_member
        c_bytes = _decompress_tar_member(c_name, c_payload)
        with tarfile.open(fileobj=c_bytes, mode="r:") as ctf:
            for cm in ctf.getmembers():
                if not cm.isreg():
                    continue
                base = PurePosixPath(cm.name).name
                src = ctf.extractfile(cm)
                if src is None:
                    continue
                decoded = src.read().decode("utf-8", errors="replace")
                if base == "control":
                    control_text = decoded
                elif base == "conffiles":
                    conffiles_text = decoded
                elif base == "md5sums":
                    md5sums_text = decoded

    return {
        "meta": dict(meta) if meta is not None else {},
        "control": control_text,
        "conffiles": conffiles_text,
        "md5sums": md5sums_text,
        "files": sorted(installed_paths),
    }


_NILIX_COMPAT_PROVIDES: tuple[tuple[str, str], ...] = (
    ("udev", "257.99-nilix1"),
    ("init", "1.99-nilix1"),
    ("init-system-helpers", "1.99-nilix1"),
    ("systemd-sysv", "257.99-nilix1"),
    ("sysvinit-utils", "3.99-nilix1"),
)


def _filter_dep_field(
    field_val: str,
    skip_packages: frozenset[str],
    available_providers: frozenset[str] | None = None,
) -> str:
    """Remove only explicitly skipped alternatives.

    Accept the legacy available_providers argument without using the current
    inventory to weaken the package's declared dependencies.
    """
    if not field_val.strip():
        return ""
    kept_clauses: list[str] = []
    for raw_clause in field_val.split(","):
        kept_alts: list[str] = []
        for raw_alt in raw_clause.split("|"):
            alt = raw_alt.strip()
            if not alt:
                continue
            m = _DEP_TOKEN_RE.fullmatch(alt)
            if m and m["name"] in skip_packages:
                continue
            kept_alts.append(alt)
        if kept_alts:
            kept_clauses.append(" | ".join(kept_alts))
    return ", ".join(kept_clauses)


def _format_dpkg_status_stanza(
    record: dict[str, object],
    rootfs: Path,
    default_arch: str,
    skip_packages: frozenset[str],
) -> tuple[str, str, str]:
    """Return `(pkg_name, info_stem, status_stanza)` for an extracted `.deb`."""
    control_raw = str(record.get("control") or "")
    meta = record.get("meta")
    meta_dict = meta if isinstance(meta, dict) else {}

    # Parse RFC822 control stanza preserving order & multiline fields.
    fields: list[tuple[str, str]] = []
    if control_raw.strip():
        for raw_line in control_raw.splitlines():
            if not raw_line.strip():
                if fields:
                    break
                continue
            if raw_line[0] in (" ", "\t"):
                if fields:
                    k, v = fields[-1]
                    fields[-1] = (k, v + "\n" + raw_line)
                continue
            if ":" in raw_line:
                k, v = raw_line.split(":", 1)
                fields.append((k.strip(), v.strip()))
    else:
        pkg_fallback = str(meta_dict.get("Package") or "")
        if pkg_fallback:
            fields.append(("Package", pkg_fallback))
            if meta_dict.get("Architecture"):
                fields.append(("Architecture", str(meta_dict["Architecture"])))
            if meta_dict.get("Version"):
                fields.append(("Version", str(meta_dict["Version"])))
            if meta_dict.get("Pre-Depends"):
                fields.append(("Pre-Depends", str(meta_dict["Pre-Depends"])))
            if meta_dict.get("Depends"):
                fields.append(("Depends", str(meta_dict["Depends"])))
            if meta_dict.get("Provides"):
                fields.append(("Provides", str(meta_dict["Provides"])))
            fields.append(("Maintainer", "Nilix OS <distro@nilix.local>"))
            fields.append(("Description", f"Pre-installed package {pkg_fallback}"))

    field_map = {k: v for k, v in fields}
    pkg_name = field_map.get("Package") or str(meta_dict.get("Package") or "")
    if not pkg_name:
        return "", "", ""
    pkg_arch = field_map.get("Architecture") or str(meta_dict.get("Architecture") or default_arch)
    multi_arch = field_map.get("Multi-Arch", "").strip().lower()
    info_stem = f"{pkg_name}:{pkg_arch}" if multi_arch == "same" else pkg_name

    out_lines: list[str] = []
    inserted_status = False
    has_description = False
    for k, v in fields:
        if k in ("Status", "Conffiles", "Filename", "Size", "MD5sum", "SHA1", "SHA256"):
            continue
        if k in ("Pre-Depends", "Depends"):
            filtered = _filter_dep_field(v, skip_packages)
            if not filtered:
                continue
            v = filtered
        if k == "Description":
            has_description = True
        out_lines.append(f"{k}: {v}")
        if k == "Package" and not inserted_status:
            out_lines.append("Status: install ok installed")
            inserted_status = True
    if not inserted_status:
        out_lines.insert(0, "Status: install ok installed")

    conffiles_raw = str(record.get("conffiles") or "")
    conffile_entries: list[str] = []
    for cf_line in conffiles_raw.splitlines():
        cf_path = cf_line.strip()
        if not cf_path.startswith("/"):
            continue
        rel = cf_path.lstrip("/")
        try:
            full = _safe_dest_path(rootfs, rel)
        except RuntimeError:
            continue
        if full.is_file() and not full.is_symlink():
            md5 = hashlib.md5(full.read_bytes()).hexdigest()
            conffile_entries.append(f" {cf_path} {md5}")
    if conffile_entries:
        # Insert Conffiles before Description (standard dpkg status ordering).
        insert_idx = len(out_lines)
        for i, line in enumerate(out_lines):
            if line.startswith("Description:"):
                insert_idx = i
                break
        out_lines.insert(insert_idx, "Conffiles:\n" + "\n".join(conffile_entries))
    if not has_description:
        out_lines.append(f"Description: Nilix pre-installed Debian package {pkg_name}")

    return pkg_name, info_stem, "\n".join(out_lines) + "\n"


def initialize_dpkg_database(
    rootfs: Path,
    deb_records: list[dict[str, object]],
    *,
    mirror: str,
    suite: str,
    arch: str,
    skip_packages: frozenset[str] = SKIP_PACKAGES,
    root_packages: frozenset[str] | None = None,
) -> int:
    """Populate `/var/lib/dpkg` and `/etc/apt` so `apt-get` works out-of-the-box.

    Registers every pre-extracted Debian package into `/var/lib/dpkg/status` and
    `/var/lib/dpkg/info/<pkg>.list`, seeds a held `nilix-init-compat` virtual
    provider so packages depending on `udev (>= 149)` (such as `xserver-xorg-core`)
    install cleanly under Nilix's native init policy, marks transitive dependencies
    auto-installed in `/var/lib/apt/extended_states`, configures `/etc/apt/sources.list`,
    and pins init-conflicting host packages (`systemd`, `init`, `udev`) out of APT.
    """
    for rel in (
        "var/lib/dpkg",
        "var/lib/dpkg/info",
        "var/lib/dpkg/updates",
        "var/lib/dpkg/triggers",
        "var/lib/dpkg/alternatives",
        "var/lib/apt/lists/partial",
        "var/cache/apt/archives/partial",
        "etc/apt/sources.list.d",
        "etc/apt/apt.conf.d",
        "etc/apt/preferences.d",
    ):
        _ensure_dir(rootfs, rel, 0o755)

    trimmed_prefixes = tuple("/" + t.strip("/") for t in TRIM_DIRS if t.strip("/"))
    stanzas: list[tuple[str, str]] = []
    pkg_arches: dict[str, str] = {}
    for rec in deb_records:
        pkg_name, info_stem, stanza = _format_dpkg_status_stanza(
            rec, rootfs, arch, skip_packages
        )
        if not pkg_name:
            continue
        stanzas.append((pkg_name, stanza))
        pkg_arch_val = arch
        for sline in stanza.splitlines():
            if sline.startswith("Architecture:"):
                pkg_arch_val = sline.split(":", 1)[1].strip() or arch
                break
        pkg_arches[pkg_name] = pkg_arch_val

        files_obj = rec.get("files")
        raw_files = files_obj if isinstance(files_obj, list) else ["/. "]
        kept_files = [
            f
            for f in raw_files
            if isinstance(f, str)
            and not any(f == tp or f.startswith(tp + "/") for tp in trimmed_prefixes)
        ]
        if "/." not in kept_files:
            kept_files.insert(0, "/.")
        _write_text(
            rootfs,
            f"var/lib/dpkg/info/{info_stem}.list",
            "\n".join(kept_files) + "\n",
            0o644,
        )
        conffiles_text = str(rec.get("conffiles") or "")
        if conffiles_text.strip():
            _write_text(
                rootfs,
                f"var/lib/dpkg/info/{info_stem}.conffiles",
                conffiles_text.rstrip("\n") + "\n",
                0o644,
            )
        md5sums_text = str(rec.get("md5sums") or "")
        if md5sums_text.strip():
            _write_text(
                rootfs,
                f"var/lib/dpkg/info/{info_stem}.md5sums",
                md5sums_text.rstrip("\n") + "\n",
                0o644,
            )

    # Seed a held compatibility provider (`nilix-init-compat`) ONLY for the init/udev
    # packages pinned out by `99-nilix-init.pref`, along with executable POSIX sh
    # service-policy helpers (`policy-rc.d`, `update-rc.d`, `invoke-rc.d`, `service`,
    # `deb-systemd-helper`, `deb-systemd-invoke`) so Debian postinst scripts (such as
    # `seatd`) configure cleanly without SysV/systemd while real `debconf` + `perl-base`
    # handle interactive/noninteractive package configuration.
    compat_helpers: tuple[tuple[str, str], ...] = (
        (
            "usr/sbin/policy-rc.d",
            "#!/bin/sh\n# Debian Policy 9.3.3.2: Nilix manages daemons via /etc/nilix/services\nexit 101\n",
        ),
        (
            "usr/sbin/update-rc.d",
            "#!/bin/sh\n# Nilix init-system-helpers shim (services are managed by nilix-init)\nexit 0\n",
        ),
        (
            "usr/sbin/invoke-rc.d",
            "#!/bin/sh\n"
            "if [ -x /usr/sbin/policy-rc.d ]; then\n"
            '    /usr/sbin/policy-rc.d "$@"\n'
            "    rc=$?\n"
            '    [ "$rc" -eq 101 ] && exit 0\n'
            "fi\n"
            "exit 0\n",
        ),
        (
            "usr/sbin/service",
            "#!/bin/sh\n# Nilix init-system-helpers shim (services are managed by nilix-init)\nexit 0\n",
        ),
        (
            "usr/bin/deb-systemd-helper",
            "#!/bin/sh\n# Nilix debhelper systemd shim (nilix-init is authoritative)\nexit 0\n",
        ),
        (
            "usr/bin/deb-systemd-invoke",
            "#!/bin/sh\n# Nilix debhelper systemd shim (nilix-init is authoritative)\nexit 0\n",
        ),
    )
    compat_list_paths: set[str] = {"/.", "/usr", "/usr/bin", "/usr/sbin"}
    for helper_rel, helper_body in compat_helpers:
        helper_dst = _safe_dest_path(rootfs, helper_rel)
        if not os.path.lexists(helper_dst):
            _write_text(rootfs, helper_rel, helper_body, 0o755)
        compat_list_paths.add("/" + helper_rel)

    compat_stanza = (
        "Package: nilix-init-compat\n"
        "Status: hold ok installed\n"
        "Priority: required\n"
        "Section: admin\n"
        "Installed-Size: 8\n"
        "Maintainer: Nilix OS <distro@nilix.local>\n"
        "Architecture: all\n"
        "Multi-Arch: foreign\n"
        "Version: 1:1.0-nilix1\n"
        "Provides: udev (= 257.99-nilix1), init (= 1.99-nilix1), "
        "init-system-helpers (= 1.99-nilix1), systemd-sysv (= 257.99-nilix1), "
        "sysvinit-utils (= 3.99-nilix1)\n"
        "Description: Nilix OS native init/udev compatibility provider\n"
        " Supplies policy-rc.d, update-rc.d, invoke-rc.d, service, and deb-systemd\n"
        " helpers while keeping Nilix native nilix-init and nilix-logind authoritative.\n"
    )
    stanzas.append(("nilix-init-compat", compat_stanza))
    _write_text(
        rootfs,
        "var/lib/dpkg/info/nilix-init-compat.list",
        "\n".join(sorted(compat_list_paths)) + "\n",
        0o644,
    )

    stanzas.sort(key=lambda item: item[0])
    status_body = "\n".join(s for _, s in stanzas)
    _write_text(rootfs, "var/lib/dpkg/status", status_body, 0o644)
    _write_text(rootfs, "var/lib/dpkg/available", "", 0o644)
    _write_text(rootfs, "var/lib/dpkg/arch", f"{arch}\n", 0o644)

    # Record transitive dependencies as Auto-Installed in APT's `extended_states`
    # so `nilixctl` removal via `apt-mark auto` + `apt-get autoremove` protects
    # dependencies shared with remaining enabled blocks while pruning unused libs.
    if root_packages is not None:
        ext_stanzas: list[str] = []
        for pname in sorted(pkg_arches):
            if pname in root_packages:
                continue
            parch = pkg_arches[pname]
            ext_stanzas.append(
                f"Package: {pname}\nArchitecture: {parch}\nAuto-Installed: 1\n"
            )
        _write_text(
            rootfs,
            "var/lib/apt/extended_states",
            "\n".join(ext_stanzas),
            0o644,
        )

    keyring = "/usr/share/keyrings/debian-archive-keyring.gpg"
    sources_line = (
        f"deb [signed-by={keyring}] {mirror.rstrip('/')} {suite} main\n"
    )
    _write_text(
        rootfs,
        "etc/apt/sources.list",
        f"# Nilix OS GNU/glibc ({suite}/{arch}) APT repository\n{sources_line}",
        0o644,
    )
    _write_text(
        rootfs,
        "etc/apt/apt.conf.d/99-nilix.conf",
        'APT::Install-Recommends "false";\n'
        'APT::Install-Suggests "false";\n'
        'Dpkg::Options {\n'
        '  "--force-confdef";\n'
        '  "--force-confold";\n'
        '};\n',
        0o644,
    )
    _write_text(
        rootfs,
        "etc/apt/preferences.d/99-nilix-init.pref",
        "# Keep Nilix native nilix-init authoritative; prevent APT from pulling systemd/init.\n"
        "Package: systemd systemd-sysv systemd-timesyncd systemd-resolved init udev\n"
        "Pin: release *\n"
        "Pin-Priority: -1\n",
        0o644,
    )
    return len(stanzas)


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


_PAM_COMMON_FILES: tuple[tuple[str, str, str, str, bool], ...] = (
    ("common-auth", "auth", "$auth_primary", "$auth_additional", False),
    ("common-account", "account", "$account_primary", "$account_additional", False),
    ("common-password", "password", "$password_primary", "$password_additional", False),
    ("common-session", "session", "$session_primary", "$session_additional", False),
    (
        "common-session-noninteractive",
        "session",
        "$session_nonint_primary",
        "$session_nonint_additional",
        True,
    ),
)

_DEFAULT_UNIX_PAM_PROFILE: dict[str, list[str]] = {
    "name": ["Unix authentication"],
    "default": ["yes"],
    "priority": ["256"],
    "auth-type": ["Primary"],
    "auth": ["[success=end default=ignore]\tpam_unix.so nullok try_first_pass"],
    "auth-initial": ["[success=end default=ignore]\tpam_unix.so nullok"],
    "account-type": ["Primary"],
    "account": ["[success=end new_authtok_reqd=done default=ignore]\tpam_unix.so"],
    "account-initial": ["[success=end new_authtok_reqd=done default=ignore]\tpam_unix.so"],
    "password-type": ["Primary"],
    "password": ["[success=end default=ignore]\tpam_unix.so obscure use_authtok try_first_pass yescrypt"],
    "password-initial": ["[success=end default=ignore]\tpam_unix.so obscure yescrypt"],
    "session-type": ["Additional"],
    "session": ["required\tpam_unix.so"],
    "session-initial": ["required\tpam_unix.so"],
}


def _parse_pam_config_profile(path: Path) -> dict[str, list[str]]:
    """Parse a Debian `/usr/share/pam-configs/*` Deb822 profile stanza."""
    fields: dict[str, list[str]] = {}
    current_key: str | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line[0] in (" ", "\t"):
            if current_key is not None:
                fields.setdefault(current_key, []).append(raw_line.strip())
            continue
        if ":" not in raw_line:
            current_key = None
            continue
        key, val = raw_line.split(":", 1)
        current_key = key.strip().lower()
        val_stripped = val.strip()
        fields.setdefault(current_key, [])
        if val_stripped:
            fields[current_key].append(val_stripped)
    return fields


def _configure_pam_common(rootfs: Path) -> None:
    """Seed `/etc/pam.d/common-{auth,account,password,session,session-noninteractive}`.

    Debian's `libpam-runtime` postinst normally generates these files via
    `pam-auth-update(8)` from `/usr/share/pam/common-*` templates and
    `/usr/share/pam-configs/*` profiles. Because rootless `.deb` extraction does
    not execute maintainer scripts, omitting them leaves every `@include common-*`
    service (including `/etc/pam.d/other`) broken with `PAM_ABORT` (error 26).
    """
    pam_share_dir = _safe_dest_path(rootfs, "usr/share/pam")
    if not pam_share_dir.is_dir() or pam_share_dir.is_symlink():
        return

    template_paths = {
        name: _safe_dest_path(rootfs, f"usr/share/pam/{name}")
        for name, _, _, _, _ in _PAM_COMMON_FILES
    }
    if not any(p.is_file() and not p.is_symlink() for p in template_paths.values()):
        return

    # Collect installed PAM module filenames when a security directory is populated
    # so optional profiles referencing an unextracted `.so` cannot break PAM stacks.
    installed_modules: set[str] = set()
    for sec_rel in ("usr/lib/x86_64-linux-gnu/security", "lib/x86_64-linux-gnu/security"):
        sec_dir = _safe_dest_path(rootfs, sec_rel)
        if sec_dir.is_dir() and not sec_dir.is_symlink():
            for entry in sec_dir.iterdir():
                if entry.name.endswith(".so"):
                    installed_modules.add(entry.name)

    def _module_available(rule: str) -> bool:
        if not installed_modules:
            return True
        match = re.search(r"\b(pam_[A-Za-z0-9_.-]+\.so)\b", rule)
        return match is None or match.group(1) in installed_modules

    # Parse enabled (`Default: yes`) profiles from `/usr/share/pam-configs/*`.
    profiles: list[tuple[int, str, dict[str, list[str]]]] = []
    saw_profile_file = False
    configs_dir = _safe_dest_path(rootfs, "usr/share/pam-configs")
    if configs_dir.is_dir() and not configs_dir.is_symlink():
        for entry in sorted(configs_dir.iterdir(), key=lambda p: p.name):
            if (
                entry.name.startswith(".")
                or ".dpkg-" in entry.name
                or entry.is_symlink()
                or not entry.is_file()
            ):
                continue
            saw_profile_file = True
            parsed = _parse_pam_config_profile(entry)
            default_vals = parsed.get("default", [])
            if not default_vals or default_vals[0].lower() != "yes":
                continue
            try:
                priority = int(parsed.get("priority", ["0"])[0])
            except ValueError:
                priority = 0
            profiles.append((-priority, entry.name, parsed))
    profiles.sort(key=lambda item: (item[0], item[1]))

    enabled_profiles = [p[2] for p in profiles]
    if not saw_profile_file:
        enabled_profiles = [_DEFAULT_UNIX_PAM_PROFILE]

    _ensure_dir(rootfs, "etc/pam.d", 0o755)
    for filename, stack, primary_var, additional_var, noninteractive in _PAM_COMMON_FILES:
        tpl_path = template_paths[filename]
        if not tpl_path.is_file() or tpl_path.is_symlink():
            continue
        dest = _safe_dest_path(rootfs, f"etc/pam.d/{filename}")
        if os.path.lexists(dest):
            continue

        primary_rules: list[str] = []
        additional_mid: list[str] = []
        additional_final: list[str] = []
        for prof in enabled_profiles:
            if noninteractive and stack == "session":
                interactive_only = prof.get("session-interactive-only", [""])[0].lower()
                if interactive_only == "yes":
                    continue
            type_field = " ".join(prof.get(f"{stack}-type", []))
            stack_types = {
                tok.strip().lower()
                for tok in re.split(r"[\s,]+", type_field)
                if tok.strip()
            }
            if "primary" in stack_types:
                if not primary_rules:
                    raw_lines = prof.get(f"{stack}-initial") or prof.get(stack) or []
                else:
                    raw_lines = prof.get(stack) or prof.get(f"{stack}-initial") or []
                for rule in raw_lines:
                    if _module_available(rule):
                        primary_rules.append(f"{stack}\t{rule}")
            if "additional" in stack_types:
                if "primary" not in stack_types:
                    raw_mid = prof.get(stack) or prof.get(f"{stack}-initial") or []
                    for rule in raw_mid:
                        if _module_available(rule):
                            additional_mid.append(f"{stack}\t{rule}")
                for rule in prof.get(f"{stack}-final") or []:
                    if _module_available(rule):
                        additional_final.append(f"{stack}\t{rule}")

        if primary_rules:
            total_primary = len(primary_rules)
            rendered_primary = [
                re.sub(r"=end\b", f"={total_primary - idx}", line)
                for idx, line in enumerate(primary_rules)
            ]
        elif stack == "session":
            # Mirror pam-auth-update: when no Primary module is configured for
            # `session` / `session-noninteractive`, jump past
            # `requisite pam_deny.so` to `required pam_permit.so` so Additional
            # session modules run cleanly.
            rendered_primary = [f"{stack}\t[default=1]\t\t\tpam_permit.so"]
        else:
            # Fail closed for auth/account/password stacks: fall directly into
            # `requisite pam_deny.so` if no Primary module is available.
            rendered_primary = []

        rendered_additional = additional_mid + additional_final

        out_lines: list[str] = []
        for raw_line in tpl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw_line.strip()
            if stripped == primary_var:
                out_lines.extend(rendered_primary)
            elif stripped == additional_var:
                out_lines.extend(rendered_additional)
            else:
                out_lines.append(raw_line)
        _write_text(rootfs, f"etc/pam.d/{filename}", "\n".join(out_lines) + "\n", 0o644)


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
    profile: distro_registry.ResolvedProfile | None = None,
) -> None:
    active_profile = profile if profile is not None else _GLIBC_PRESETS[edition]
    managed_by_target = {mf.target: mf for mf in active_profile.managed_files}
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

    # Seed Debian PAM `common-*` includes (replaces `libpam-runtime` postinst `pam-auth-update`).
    _configure_pam_common(rootfs)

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
        "_apt:x:101:65534:APT Sandbox:/nonexistent:/usr/sbin/nologin\n"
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
        # Display launcher & X11 configs are installed via `display.x11` managed overlays.
        _compile_glib_schemas(rootfs, skip_glib_schemas)
    elif edition in ("wayland", "workstation"):
        sys.path.insert(0, str(SCRIPT_DIR / "assets"))
        import generate_desktop_assets  # noqa: E402

        generate_desktop_assets.generate_aurora_wallpaper(
            rootfs / "usr/share/backgrounds/nilix-aurora.png"
        )
        generate_desktop_assets.generate_panel_icons(rootfs / "usr/share/nilix/icons")
        hub_src = SCRIPT_DIR / "assets/nilix_desktop_hub.py"
        if hub_src.is_file():
            _safe_copy_file(hub_src, rootfs, "usr/bin/nilix-desktop-hub", 0o755)
        _compile_glib_schemas(rootfs, skip_glib_schemas)
    elif edition in ("gnome", "kde"):
        sys.path.insert(0, str(SCRIPT_DIR / "assets"))
        import generate_desktop_assets  # noqa: E402

        generate_desktop_assets.generate_aurora_wallpaper(
            rootfs / "usr/share/backgrounds/nilix-aurora.png"
        )
        generate_desktop_assets.generate_panel_icons(rootfs / "usr/share/nilix/icons")
        _write_text(rootfs, "etc/xdg/foot/foot.ini", build_desktop_image.FOOT_INI)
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
        _compile_glib_schemas(rootfs, skip_glib_schemas)
    else:
        _compile_glib_schemas(rootfs, skip_glib_schemas)

    # Block-aware boot script shared across ALL glibc editions (including `base`),
    # dispatching strictly via `/etc/nilix/display-launcher` (updated at image build
    # and by `nilixctl apply`/`rollback`) so stale customized launchers are never run.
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
        '    LAUNCHER=""\n'
        "    if [ -r /etc/nilix/display-launcher ]; then\n"
        "        LAUNCHER=\"$(head -n 1 /etc/nilix/display-launcher | tr -d '\\r\\n')\"\n"
        "    fi\n"
        '    if [ -n "$LAUNCHER" ] && [ -x "$LAUNCHER" ]; then\n'
        '        "$LAUNCHER"\n'
        "    elif [ ! -e /etc/nilix/display-launcher ]; then\n"
        "        for cand in /usr/bin/start-gnome-nilix /usr/bin/start-kde-nilix /usr/bin/start-weston-nilix /usr/bin/startx-nilix; do\n"
        '            if [ -x "$cand" ]; then\n'
        '                "$cand"\n'
        "                break\n"
        "            fi\n"
        "        done\n"
        "    fi\n"
        "fi\n"
        "exec /bin/bash -l\n",
        0o755,
    )


    distro_registry.install_managed_files(rootfs, active_profile)
    ff_prefs_mf = managed_by_target.get("/etc/firefox-esr/nilix.js")
    if (
        ff_prefs_mf is not None
        and _safe_dest_path(rootfs, "usr/lib/firefox-esr/browser/defaults/preferences").is_dir()
    ):
        _write_text(
            rootfs,
            "usr/lib/firefox-esr/browser/defaults/preferences/nilix.js",
            ff_prefs_mf.source_abs.read_text(encoding="utf-8"),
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
    profile: distro_registry.ResolvedProfile | None = None,
) -> str:
    active_profile = profile if profile is not None else _GLIBC_PRESETS[edition]
    sha_line = f"    kernel_sha256 {kernel_sha256.lower()}\n" if kernel_sha256 else ""
    extra_tokens = f" {' '.join(active_profile.cmdline_append)}" if active_profile.cmdline_append else ""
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
            f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init{extra_tokens} nilix.gen=g0001\n\n"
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
        f"    cmdline console=ttyS0 selftest=0 root=PARTUUID={root_uuid} init=/mnt/sbin/nilix-init{extra_tokens} nilix.gen=g0001\n\n"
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

    if suite != _GLIBC_SUBSTRATE.suite or arch != _GLIBC_SUBSTRATE.arch:
        raise ValueError(
            f"unsupported suite/arch override {suite!r}/{arch!r} for substrate "
            f"{_GLIBC_SUBSTRATE.id!r} (expected {_GLIBC_SUBSTRATE.suite!r}/{_GLIBC_SUBSTRATE.arch!r})"
        )
    old_umask = os.umask(0o022)
    try:
        if userspace_dir is None:
            userspace_dir = REPO_ROOT / "target" / "userspace-dist"
            build_live_iso.ensure_system_dist(userspace_dir, reuse_prebuilt=False)
        else:
            build_live_iso.ensure_system_dist(userspace_dir, reuse_prebuilt=True)

        preset_profile = _GLIBC_PRESETS[edition].with_extra_install(extra_pkgs)
        packages, provides, lock_snapshot = _load_debian_index_with_snapshot(
            mirror, suite, arch, cache_dir, packages_sha256=packages_sha256,
            package_pins={
                name: version for name, version in preset_profile.package_pins.items()
                if name not in preset_profile.excluded_packages
            },
        )
        roots = list(preset_profile.packages)
        resolved = resolve_packages(
            roots, packages, provides, skip_packages=preset_profile.excluded_packages
        )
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
            shutil.copyfile(kernel_elf, staged_kernel)
            strip_bin = shutil.which("strip")
            if strip_bin:
                subprocess.run([strip_bin, "--strip-unneeded", str(staged_kernel)], check=True)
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

            deb_records = [
                extract_deb_into_rootfs(deb, rootfs, meta=meta)
                for deb, meta in zip(deb_paths, resolved)
            ]

            for rel in TRIM_DIRS:
                p = _safe_dest_path(rootfs, rel)
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)

            initialize_dpkg_database(
                rootfs,
                deb_records,
                mirror=mirror,
                suite=suite,
                arch=arch,
                skip_packages=preset_profile.excluded_packages,
                root_packages=frozenset(preset_profile.packages),
            )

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
                profile=preset_profile,
            )
            glibc_base_cmdline = " ".join(
                ["console=ttyS0 selftest=0 init=/mnt/sbin/nilix-init", *preset_profile.cmdline_append]
            )
            lock_pkgs = [
                {
                    "name": p["Package"],
                    "version": p.get("Version", ""),
                    "arch": p.get("Architecture") or arch,
                    "sha256": p.get("SHA256", ""),
                    "size_bytes": int(p.get("Size", "0") or "0"),
                    "requested_by": list(preset_profile.package_requesters.get(p["Package"], ("dependency",))),
                }
                for p in resolved
            ]
            # Keep the portable rootfs tarball free of disk-specific generation state
            # (`root_partuuid` / `g0001`) and hardcoded `keep_generations`; leave retention
            # unset so `nilix-install` targets (48/128/256 MiB ESP) derive it dynamically.
            build_release_images.seed_rolling_kernel_policy(
                rootfs,
                esp_mb=None,
                channel=preset_profile.kernel_channel,
                userspace_channel=preset_profile.userspace_channel,
                auto_rollback=preset_profile.auto_rollback,
                boot_tries=preset_profile.boot_tries,
                confirm_mode=preset_profile.confirm_mode,
                gui_confirm_grace_secs=preset_profile.gui_confirm_grace_secs,
                release_pubkey=release_pubkey,
            )
            distro_registry.stage_registry_tree(rootfs)
            portable_lock_doc = distro_registry.seed_declarative_profile(
                rootfs,
                preset_profile,
                build_epoch=build_epoch,
                kernel_version=version,
                kernel_sha256=staged_kernel_sha256,
                resolved_packages=lock_pkgs,
                keep_generations=None,
                snapshot=lock_snapshot,
            )
            portable_lock_sha256 = hashlib.sha256(
                (json.dumps(portable_lock_doc, indent=2) + "\n").encode("utf-8")
            ).hexdigest()
            disk_lock_sha256: str | None = None
            build_live_iso._set_tree_mtime(rootfs, build_epoch)

            # 1. Deterministic rootfs tarball
            build_release_images.write_deterministic_tar_gz(rootfs, rootfs_tar, build_epoch)

            layout: dict[str, object] | None = None
            if not rootfs_only:
                # Seed matched-disk retention count and generation index using the resolved ESP size.
                esp_mb = preset_profile.esp_size_mb
                matched_keep = build_release_images.keep_generations_for_esp_mb(esp_mb)
                build_release_images.seed_rolling_kernel_policy(
                    rootfs,
                    esp_mb=esp_mb,
                    channel=preset_profile.kernel_channel,
                    userspace_channel=preset_profile.userspace_channel,
                    auto_rollback=preset_profile.auto_rollback,
                    boot_tries=preset_profile.boot_tries,
                    confirm_mode=preset_profile.confirm_mode,
                    gui_confirm_grace_secs=preset_profile.gui_confirm_grace_secs,
                    release_pubkey=release_pubkey,
                )
                disk_lock_doc = distro_registry.seed_declarative_profile(
                    rootfs,
                    preset_profile,
                    build_epoch=build_epoch,
                    kernel_version=version,
                    kernel_sha256=staged_kernel_sha256,
                    resolved_packages=lock_pkgs,
                    keep_generations=matched_keep,
                    snapshot=lock_snapshot,
                )
                disk_lock_sha256 = hashlib.sha256(
                    (json.dumps(disk_lock_doc, indent=2) + "\n").encode("utf-8")
                ).hexdigest()
                build_release_images.seed_rolling_kernel_generation_index(
                    rootfs,
                    version=version,
                    root_uuid=root_uuid,
                    kernel_sha256=staged_kernel_sha256,
                    base_cmdline=glibc_base_cmdline,
                    build_epoch=build_epoch,
                    channel=preset_profile.kernel_channel,
                    userspace_channel=preset_profile.userspace_channel,
                )
                build_live_iso._set_tree_mtime(rootfs, build_epoch)

                # 2. Deterministic FAT32 ESP using resolved preset ESP capacity
                nilix_cfg = tmp / "nilix.cfg"
                nilix_cfg.write_text(
                    build_glibc_nilix_cfg(
                        edition,
                        version,
                        root_uuid,
                        kernel_sha256=staged_kernel_sha256,
                        profile=preset_profile,
                    ),
                    encoding="utf-8",
                )
                esp_img = tmp / "esp.img"
                build_release_images.build_installed_esp_image(
                    esp_img=esp_img,
                    efi_bin=staged_efi,
                    kernel_elf=staged_kernel,
                    nilix_cfg=nilix_cfg,
                    size_mb=esp_mb,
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
            art_lock_sha = (
                portable_lock_sha256
                if path == rootfs_tar
                else (disk_lock_sha256 or portable_lock_sha256)
            )
            artifact_meta.append(
                {
                    "name": path.name,
                    "size": size,
                    "sha256": digest,
                    "system_lock_sha256": art_lock_sha,
                }
            )

        (out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        manifest: dict[str, object] = {
            "name": "Nilix OS",
            "version": version,
            "edition": f"glibc-{edition}",
            "declarative_preset": preset_profile.name,
            "resolved_blocks": list(preset_profile.resolved_blocks),
            "portable_system_lock_sha256": portable_lock_sha256,
            "libc": f"glibc (Debian {suite} {arch})",
            "build_epoch": build_epoch,
            "package_count": len(resolved),
            "disk_layout": layout,
            "artifacts": artifact_meta,
        }
        if disk_lock_sha256 is not None:
            manifest["disk_system_lock_sha256"] = disk_lock_sha256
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
