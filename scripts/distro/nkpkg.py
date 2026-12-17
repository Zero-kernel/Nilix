#!/usr/bin/env python3
"""Nilix Rolling Kernel Package (`.nkpkg.tar.zst`) & Signed Channel Index Tool (P1).

Subcommands:
  keygen  Generate an Ed25519 signing keypair (`<name>.key` + `<name>.pub`).
  pack    Deterministically package `kernel.elf` (+ optional bootloader/initramfs)
          and `manifest.json` into `<out>.nkpkg.tar.zst`.
  index   Build/update a rolling channel `index.json` and detached Ed25519
          signature `index.json.sig` with monotonic `sequence` enforcement.
  verify  Verify `index.json` + `index.json.sig` against an Ed25519 pubkey
          (`dev.pub` / `release.pub`) and optionally verify the `.nkpkg.tar.zst`
          outer & inner SHA-256 digests and ABI metadata.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    _HAS_CRYPTOGRAPHY = True
except ImportError:  # pragma: no cover - exercised on minimal CI Python
    _HAS_CRYPTOGRAPHY = False

ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
ED25519_PKCS8_PREFIX = bytes.fromhex("302e020100300506032b657004220420")

PUBKEY_PREFIX = "nilix-ed25519-pub-v1:"
SIG_PREFIX = "nilix-ed25519-sig-v1:"
VALID_CHANNELS = ("stable", "rolling", "nightly")
DEFAULT_BOOTINFO_VERSION = 4
DEFAULT_KERNEL_ABI_LEVEL = 14
DEFAULT_MIN_USERSPACE_ABI = 12
MAX_HISTORY_ENTRIES = 16
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def format_pubkey(raw_pub: bytes) -> str:
    if len(raw_pub) != 32:
        raise ValueError("raw Ed25519 public key must be 32 bytes")
    return f"{PUBKEY_PREFIX}{raw_pub.hex()}\n"


def parse_pubkey_text(text: str) -> bytes:
    """Parse `dev.pub` / `release.pub` into a 32-byte raw Ed25519 public key."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(PUBKEY_PREFIX):
            hex_part = line[len(PUBKEY_PREFIX) :].strip()
        else:
            hex_part = line
        if len(hex_part) != 64:
            raise ValueError("Ed25519 public key hex must be exactly 64 hex chars")
        return bytes.fromhex(hex_part)
    raise ValueError("no Ed25519 public key found in file")


def parse_sig_text(text: str) -> bytes:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(SIG_PREFIX):
            hex_part = line[len(SIG_PREFIX) :].strip()
        else:
            hex_part = line
        if len(hex_part) != 128:
            raise ValueError("Ed25519 signature hex must be exactly 128 hex chars")
        return bytes.fromhex(hex_part)
    raise ValueError("no Ed25519 signature found in file")


def _require_openssl() -> str:
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError(
            "neither Python 'cryptography' nor 'openssl' CLI is available for Ed25519"
        )
    return openssl


CORE_BIN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_core_binary_name(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or "\\" in name or not CORE_BIN_NAME_RE.match(name):
        raise ValueError(f"invalid core binary name: {name!r}")
    return name


def ed25519_pubkey_from_pem(priv_pem: bytes, *, force_openssl: bool = False) -> bytes:
    """Derive 32-byte raw Ed25519 public key from a PKCS#8 PEM private key."""
    if _HAS_CRYPTOGRAPHY and not force_openssl:
        priv = serialization.load_pem_private_key(priv_pem, password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise ValueError("private key is not Ed25519")
        return priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    openssl = _require_openssl()
    with tempfile.TemporaryDirectory(prefix="nilix-ed25519-pub-") as td:
        key_file = Path(td) / "k.pem"
        key_file.write_bytes(priv_pem)
        os.chmod(key_file, 0o600)
        spki = subprocess.run(
            [openssl, "pkey", "-in", str(key_file), "-pubout", "-outform", "DER"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        ).stdout
        if len(spki) != 44 or not spki.startswith(ED25519_SPKI_PREFIX):
            raise ValueError("private key is not Ed25519")
        return spki[12:]


def ed25519_generate_keypair(*, force_openssl: bool = False) -> tuple[bytes, bytes]:
    """Return `(pkcs8_pem_bytes, raw_pubkey_32_bytes)`."""
    if _HAS_CRYPTOGRAPHY and not force_openssl:
        priv = Ed25519PrivateKey.generate()
        pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        raw_pub = priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return pem, raw_pub

    openssl = _require_openssl()
    with tempfile.TemporaryDirectory(prefix="nilix-ed25519-gen-") as td:
        key_p = Path(td) / "key.pem"
        subprocess.run(
            [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        pem = key_p.read_bytes()
        spki = subprocess.run(
            [openssl, "pkey", "-in", str(key_p), "-pubout", "-outform", "DER"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        ).stdout
        if len(spki) != 44 or not spki.startswith(ED25519_SPKI_PREFIX):
            raise RuntimeError("unexpected Ed25519 SPKI DER from openssl")
        return pem, spki[12:]


def ed25519_sign(key_path: Path, message: bytes, *, force_openssl: bool = False) -> bytes:
    """Sign `message` with an Ed25519 PKCS#8 PEM (or 64-hex raw seed) key."""
    raw = key_path.read_bytes()
    if _HAS_CRYPTOGRAPHY and not force_openssl:
        if b"BEGIN PRIVATE KEY" in raw:
            key = serialization.load_pem_private_key(raw, password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise ValueError(f"{key_path} is not an Ed25519 private key")
        else:
            text = raw.decode("utf-8").strip()
            if len(text) != 64:
                raise ValueError(f"unsupported private key format in {key_path}")
            key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(text))
        return key.sign(message)

    openssl = _require_openssl()
    with tempfile.TemporaryDirectory(prefix="nilix-ed25519-sign-") as td:
        td_p = Path(td)
        msg_p = td_p / "msg.bin"
        sig_p = td_p / "sig.bin"
        msg_p.write_bytes(message)
        if b"BEGIN PRIVATE KEY" in raw:
            key_arg = str(key_path)
            keyform_args: list[str] = []
        else:
            text = raw.decode("utf-8").strip()
            if len(text) != 64:
                raise ValueError(f"unsupported private key format in {key_path}")
            der_p = td_p / "key.der"
            der_p.write_bytes(ED25519_PKCS8_PREFIX + bytes.fromhex(text))
            os.chmod(der_p, 0o600)
            key_arg = str(der_p)
            keyform_args = ["-keyform", "DER"]
        res = subprocess.run(
            [
                openssl,
                "pkeyutl",
                "-sign",
                "-inkey",
                key_arg,
                *keyform_args,
                "-rawin",
                "-in",
                str(msg_p),
                "-out",
                str(sig_p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"openssl Ed25519 sign failed: {res.stderr.decode('utf-8', errors='replace')}"
            )
        sig = sig_p.read_bytes()
        if len(sig) != 64:
            raise RuntimeError(f"unexpected Ed25519 signature length {len(sig)}")
        return sig


def ed25519_verify(
    raw_pub: bytes, signature: bytes, message: bytes, *, force_openssl: bool = False
) -> None:
    """Verify a 64-byte Ed25519 signature over `message`, raising `ValueError` on failure."""
    if len(raw_pub) != 32 or len(signature) != 64:
        raise ValueError("Ed25519 signature verification FAILED")

    if _HAS_CRYPTOGRAPHY and not force_openssl:
        try:
            Ed25519PublicKey.from_public_bytes(raw_pub).verify(signature, message)
            return
        except InvalidSignature as exc:
            raise ValueError("Ed25519 signature verification FAILED") from exc

    openssl = _require_openssl()
    with tempfile.TemporaryDirectory(prefix="nilix-ed25519-verify-") as td:
        td_p = Path(td)
        pub_p = td_p / "pub.der"
        msg_p = td_p / "msg.bin"
        sig_p = td_p / "sig.bin"
        pub_p.write_bytes(ED25519_SPKI_PREFIX + raw_pub)
        msg_p.write_bytes(message)
        sig_p.write_bytes(signature)
        res = subprocess.run(
            [
                openssl,
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(pub_p),
                "-keyform",
                "DER",
                "-rawin",
                "-in",
                str(msg_p),
                "-sigfile",
                str(sig_p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if res.returncode != 0:
            raise ValueError("Ed25519 signature verification FAILED")


def validate_kernel_elf(data: bytes) -> None:
    if (
        len(data) < 64
        or data[0:4] != b"\x7fELF"
        or data[4] != 2  # ELFCLASS64
        or data[5] != 1  # ELFDATA2LSB
        or int.from_bytes(data[16:18], "little") not in (2, 3)  # ET_EXEC / ET_DYN
        or data[18:20] != b"\x3e\x00"  # EM_X86_64
    ):
        raise ValueError("kernel image is not a valid 64-bit x86_64 ELF")


def _tar_add_bytes(
    tf: tarfile.TarFile, arcname: str, payload: bytes, mode: int, epoch: int
) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = epoch
    tf.addfile(info, io.BytesIO(payload))


def _compress_zstd_deterministic(tar_bytes: bytes, out_path: Path, level: int = 9) -> None:
    zstd = shutil.which("zstd")
    if not zstd:
        raise RuntimeError("zstd binary not found in PATH")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        res = subprocess.run(
            [zstd, "-q", "-f", f"-{level}", "-T1", "-o", str(tmp_path), "-"],
            input=tar_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"zstd compression failed ({res.returncode}): {res.stderr.decode('utf-8', errors='replace')}"
            )
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _decompress_nkpkg_tar(pkg_path: Path) -> bytes:
    with pkg_path.open("rb") as fh:
        magic = fh.read(4)
    if len(magic) == 4 and magic == b"\x28\xb5\x2f\xfd":
        zstd = shutil.which("zstd")
        if not zstd:
            raise RuntimeError("zstd binary not found in PATH")
        proc = subprocess.Popen(
            [zstd, "-dc", "--", str(pkg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        chunks: list[bytes] = []
        total = 0
        try:
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_TOTAL_BYTES:
                    proc.kill()
                    proc.wait()
                    raise ValueError("decompressed nkpkg exceeds 128 MiB limit")
                chunks.append(chunk)
            stderr_bytes = proc.stderr.read()
            rc = proc.wait()
        finally:
            proc.stdout.close()
            proc.stderr.close()
        if rc != 0:
            raise RuntimeError(
                f"zstd decompression failed: {stderr_bytes.decode('utf-8', errors='replace')}"
            )
        return b"".join(chunks)
    size = pkg_path.stat().st_size
    if size > MAX_TOTAL_BYTES:
        raise ValueError("nkpkg exceeds 128 MiB limit")
    return pkg_path.read_bytes()


def extract_verified_nkpkg(pkg_path: Path) -> tuple[dict[str, object], dict[str, bytes]]:
    """Safely inspect and verify an `.nkpkg.tar.zst` archive and its `manifest.json`."""
    tar_bytes = _decompress_nkpkg_tar(pkg_path)
    members: dict[str, bytes] = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for m in tf.getmembers():
            norm = m.name
            while norm.startswith("./"):
                norm = norm[2:]
            if not norm or norm.startswith("/") or "\\" in norm or ".." in norm.split("/"):
                raise ValueError(f"unsafe tar member path: {m.name!r}")
            if m.isdir():
                continue
            if not m.isreg():
                raise ValueError(f"disallowed non-regular tar member: {m.name!r}")
            if m.size > MAX_FILE_BYTES:
                raise ValueError(f"tar member exceeds 64 MiB: {norm!r}")
            total += m.size
            if total > MAX_TOTAL_BYTES:
                raise ValueError("total unpacked nkpkg exceeds 128 MiB limit")
            if norm in members:
                raise ValueError(f"duplicate tar member: {norm!r}")
            fh = tf.extractfile(m)
            if fh is None:
                raise ValueError(f"unable to extract tar member: {norm!r}")
            members[norm] = fh.read()

    if "manifest.json" not in members:
        raise ValueError("nkpkg missing manifest.json")
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    files_map = manifest.get("files")
    if not isinstance(files_map, dict) or "boot/kernel.elf" not in files_map:
        raise ValueError("manifest.json missing files['boot/kernel.elf']")

    for rel, expected_hex in files_map.items():
        if rel not in members:
            raise ValueError(f"manifest declares missing archive member {rel!r}")
        actual_hex = sha256_bytes(members[rel])
        if actual_hex != str(expected_hex).lower():
            raise ValueError(
                f"inner SHA-256 mismatch for {rel}: expected {expected_hex}, got {actual_hex}"
            )
    for rel in members:
        if rel != "manifest.json" and rel not in files_map:
            raise ValueError(f"archive contains undeclared file {rel!r}")
        if rel.startswith("core/"):
            validate_core_binary_name(rel[len("core/"):])

    validate_kernel_elf(members["boot/kernel.elf"])
    return manifest, members


def cmd_pubkey(args: argparse.Namespace) -> int:
    key_path = Path(args.key)
    raw_pub = ed25519_pubkey_from_pem(key_path.read_bytes())
    pub_text = (
        f"# Nilix Ed25519 public key ({args.name})\n"
        f"{format_pubkey(raw_pub)}"
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(pub_text, encoding="utf-8")
        os.chmod(out_path, 0o644)
    else:
        sys.stdout.write(pub_text)
    return 0


def cmd_keygen(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pem, raw_pub = ed25519_generate_keypair()

    key_path = out_dir / f"{args.name}.key"
    pub_path = out_dir / f"{args.name}.pub"
    if not args.force and (key_path.exists() or pub_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing keypair in {out_dir} (pass --force)")

    key_path.write_bytes(pem)
    os.chmod(key_path, 0o600)

    pub_text = (
        f"# Nilix Ed25519 public key ({args.name})\n"
        f"{format_pubkey(raw_pub)}"
    )
    pub_path.write_text(pub_text, encoding="utf-8")
    os.chmod(pub_path, 0o644)

    print(
        json.dumps(
            {
                "private_key": str(key_path),
                "public_key": str(pub_path),
                "pubkey_line": format_pubkey(raw_pub).strip(),
            },
            indent=2,
        )
    )
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    if not args.version or any(ch.isspace() or ord(ch) < 0x20 for ch in args.version):
        raise ValueError(f"invalid package version: {args.version!r}")
    kernel_path = Path(args.kernel)
    kernel_bytes = kernel_path.read_bytes()
    validate_kernel_elf(kernel_bytes)

    payloads: dict[str, tuple[bytes, int]] = {
        "boot/kernel.elf": (kernel_bytes, 0o644),
    }
    if args.bootloader:
        efi_bytes = Path(args.bootloader).read_bytes()
        if not efi_bytes:
            raise ValueError("bootloader EFI binary is empty")
        payloads["boot/BOOTX64.EFI"] = (efi_bytes, 0o644)
    if args.initramfs:
        initrd_bytes = Path(args.initramfs).read_bytes()
        if not initrd_bytes:
            raise ValueError("initramfs archive is empty")
        payloads["boot/initramfs.cpio"] = (initrd_bytes, 0o644)

    core_sources: list[Path] = []
    for raw_cdir in getattr(args, "core_dir", None) or []:
        cdir = Path(raw_cdir)
        if not cdir.is_dir():
            raise FileNotFoundError(f"core-dir not found: {cdir}")
        for entry in sorted(cdir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file() or entry.name.startswith("."):
                continue
            core_sources.append(entry)
    for raw_bin in getattr(args, "core_bin", None) or []:
        bp = Path(raw_bin)
        if bp.is_symlink() or not bp.is_file():
            raise FileNotFoundError(f"core binary not found or not a regular file: {bp}")
        core_sources.append(bp)

    core_names: list[str] = []
    for bp in core_sources:
        cname = validate_core_binary_name(bp.name)
        rel = f"core/{cname}"
        if rel in payloads:
            raise ValueError(f"duplicate core binary member: {rel}")
        cdata = bp.read_bytes()
        if not cdata:
            raise ValueError(f"core binary {bp} is empty")
        payloads[rel] = (cdata, 0o755)
        core_names.append(cname)

    for rel_path, (data, _) in payloads.items():
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(
                f"package member {rel_path!r} ({len(data)} bytes) exceeds {MAX_FILE_BYTES}-byte limit"
            )

    files_map = {k: sha256_bytes(v[0]) for k, v in sorted(payloads.items())}
    manifest = {
        "schema_version": 1,
        "version": args.version,
        "channel": args.channel,
        "arch": "x86_64",
        "git_commit": args.git_commit,
        "bootinfo_version": args.bootinfo_version,
        "kernel_abi_level": args.kernel_abi,
        "min_userspace_abi": args.min_userspace_abi,
        "min_bootloader_version": args.min_bootloader_version,
        "files": files_map,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        _tar_add_bytes(tf, "manifest.json", manifest_bytes, 0o644, args.epoch)
        for rel_path in sorted(payloads.keys()):
            data, mode = payloads[rel_path]
            _tar_add_bytes(tf, rel_path, data, mode, args.epoch)

    tar_bytes = tar_buf.getvalue()
    if len(tar_bytes) > MAX_TOTAL_BYTES:
        raise ValueError(
            f"uncompressed nkpkg tar ({len(tar_bytes)} bytes) exceeds {MAX_TOTAL_BYTES}-byte limit"
        )

    out_path = Path(args.out)
    _compress_zstd_deterministic(tar_bytes, out_path, level=args.zstd_level)
    os.utime(out_path, (args.epoch, args.epoch))

    outer_sha = sha256_file(out_path)
    sha_sidecar = out_path.with_name(out_path.name + ".sha256")
    sha_sidecar.write_text(f"{outer_sha}  {out_path.name}\n", encoding="utf-8")

    summary = {
        "package": str(out_path),
        "sha256": outer_sha,
        "size_bytes": out_path.stat().st_size,
        "version": args.version,
        "channel": args.channel,
        "kernel_sha256": files_map["boot/kernel.elf"],
    }
    if core_names:
        summary["core_files"] = sorted(core_names)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    if args.sequence < 1:
        raise ValueError(f"sequence must be >= 1, got {args.sequence}")
    if args.ttl_days < 0:
        raise ValueError(f"ttl-days must be >= 0, got {args.ttl_days}")
    pkg_path = Path(args.package)
    manifest, _ = extract_verified_nkpkg(pkg_path)
    if manifest["channel"] != args.channel:
        raise ValueError(
            f"package channel {manifest['channel']!r} != index channel {args.channel!r}"
        )

    history: list[dict[str, object]] = []
    if args.prev_index:
        prev = json.loads(Path(args.prev_index).read_text(encoding="utf-8"))
        prev_channel = prev.get("channel")
        if prev_channel != args.channel:
            raise ValueError(
                f"previous index channel {prev_channel!r} != target channel {args.channel!r}"
            )
        prev_seq = int(prev.get("sequence", 0))
        if args.sequence <= prev_seq:
            raise ValueError(
                f"new sequence {args.sequence} must be strictly greater than previous {prev_seq}"
            )
        prev_latest = prev.get("latest")
        if isinstance(prev_latest, dict):
            history.append(
                {
                    "version": prev_latest["version"],
                    "sha256": prev_latest["sha256"],
                    "bootinfo_version": prev_latest["bootinfo_version"],
                    "kernel_abi_level": prev_latest["kernel_abi_level"],
                }
            )
        prev_hist = prev.get("history")
        if isinstance(prev_hist, list):
            for entry in prev_hist:
                if len(history) >= MAX_HISTORY_ENTRIES:
                    break
                if isinstance(entry, dict):
                    history.append(entry)

    if args.published_at:
        pub_dt = datetime.strptime(args.published_at, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    else:
        pub_dt = datetime.now(timezone.utc).replace(microsecond=0)
    exp_dt = pub_dt + timedelta(days=args.ttl_days)

    pkg_sha = sha256_file(pkg_path)
    pkg_url = args.url if args.url else pkg_path.name

    index_obj = {
        "schema_version": 1,
        "channel": args.channel,
        "sequence": args.sequence,
        "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arch": "x86_64",
        "latest": {
            "version": manifest["version"],
            "git_commit": manifest.get("git_commit", ""),
            "url": pkg_url,
            "sha256": pkg_sha,
            "size_bytes": pkg_path.stat().st_size,
            "bootinfo_version": manifest["bootinfo_version"],
            "min_bootloader_version": manifest.get("min_bootloader_version", "1.5.0"),
            "kernel_abi_level": manifest["kernel_abi_level"],
            "min_userspace_abi": manifest.get("min_userspace_abi", DEFAULT_MIN_USERSPACE_ABI),
        },
        "history": history,
    }

    index_bytes = (json.dumps(index_obj, indent=2) + "\n").encode("utf-8")
    sig_bytes = ed25519_sign(Path(args.key), index_bytes)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    sig_path = out_dir / "index.json.sig"

    index_tmp = out_dir / "index.json.tmp"
    sig_tmp = out_dir / "index.json.sig.tmp"
    index_tmp.write_bytes(index_bytes)
    sig_tmp.write_text(
        f"# Nilix Ed25519 detached signature for index.json (channel={args.channel}, seq={args.sequence})\n"
        f"{SIG_PREFIX}{sig_bytes.hex()}\n",
        encoding="utf-8",
    )
    os.replace(index_tmp, index_path)
    os.replace(sig_tmp, sig_path)

    print(
        json.dumps(
            {
                "index": str(index_path),
                "signature": str(sig_path),
                "channel": args.channel,
                "sequence": args.sequence,
                "version": manifest["version"],
                "package_sha256": pkg_sha,
            },
            indent=2,
        )
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    index_path = Path(args.index)
    sig_path = Path(args.sig) if args.sig else Path(str(index_path) + ".sig")
    pub_path = Path(args.pubkey)

    index_bytes = index_path.read_bytes()
    raw_pub = parse_pubkey_text(pub_path.read_text(encoding="utf-8"))
    sig = parse_sig_text(sig_path.read_text(encoding="utf-8"))
    ed25519_verify(raw_pub, sig, index_bytes)

    index_obj = json.loads(index_bytes.decode("utf-8"))
    if index_obj.get("schema_version") != 1:
        raise ValueError(f"unsupported index schema_version: {index_obj.get('schema_version')}")
    if index_obj.get("arch") != "x86_64":
        raise ValueError(f"unsupported arch: {index_obj.get('arch')}")
    if args.channel and index_obj.get("channel") != args.channel:
        raise ValueError(
            f"channel mismatch: index is {index_obj.get('channel')!r}, expected {args.channel!r}"
        )
    seq = int(index_obj["sequence"])
    if seq <= args.min_sequence:
        raise ValueError(f"anti-rollback violation: sequence {seq} <= min_sequence {args.min_sequence}")

    exp_str = index_obj.get("expires_at")
    if not args.ignore_expiry:
        if not isinstance(exp_str, str) or not exp_str:
            raise ValueError("channel index missing expires_at timestamp")
        exp_dt = datetime.strptime(exp_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        now_dt = datetime.now(timezone.utc)
        if now_dt > exp_dt:
            raise ValueError(f"channel index expired at {exp_str}")

    latest = index_obj["latest"]
    if args.package:
        pkg_path = Path(args.package)
        actual_sha = sha256_file(pkg_path)
        if actual_sha != str(latest["sha256"]).lower():
            raise ValueError(
                f"package SHA-256 mismatch: expected {latest['sha256']}, got {actual_sha}"
            )
        manifest, _ = extract_verified_nkpkg(pkg_path)
        if manifest["version"] != latest["version"]:
            raise ValueError("manifest version does not match signed index")
        if manifest["channel"] != index_obj["channel"]:
            raise ValueError("manifest channel does not match signed index")
        if manifest.get("bootinfo_version") != latest.get("bootinfo_version"):
            raise ValueError("manifest bootinfo_version does not match signed index")
        if manifest.get("kernel_abi_level") != latest.get("kernel_abi_level"):
            raise ValueError("manifest kernel_abi_level does not match signed index")

    print(
        f"OK: verified {index_obj['channel']} seq={seq} version={latest['version']} "
        f"(sha256={latest['sha256'][:16]}...)"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Nilix .nkpkg.tar.zst & Ed25519 channel index tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    kg = sub.add_parser("keygen", help="Generate Ed25519 signing keypair")
    kg.add_argument("--out-dir", required=True)
    kg.add_argument("--name", default="dev")
    kg.add_argument("--force", action="store_true")
    kg.set_defaults(func=cmd_keygen)

    pkpub = sub.add_parser("pubkey", help="Derive Nilix Ed25519 .pub file from a PEM private key")
    pkpub.add_argument("--key", required=True)
    pkpub.add_argument("--out", default=None)
    pkpub.add_argument("--name", default="release")
    pkpub.set_defaults(func=cmd_pubkey)

    pk = sub.add_parser("pack", help="Build deterministic .nkpkg.tar.zst kernel package")
    pk.add_argument("--kernel", required=True)
    pk.add_argument("--version", required=True)
    pk.add_argument("--channel", choices=VALID_CHANNELS, default="rolling")
    pk.add_argument("--out", required=True)
    pk.add_argument("--bootloader", default=None)
    pk.add_argument("--initramfs", default=None)
    pk.add_argument("--core-bin", action="append", default=None, help="Repeatable path to native binary placed under core/")
    pk.add_argument("--core-dir", action="append", default=None, help="Repeatable directory of native binaries placed under core/")
    pk.add_argument("--git-commit", default="unknown")
    pk.add_argument("--bootinfo-version", type=int, default=DEFAULT_BOOTINFO_VERSION)
    pk.add_argument("--kernel-abi", type=int, default=DEFAULT_KERNEL_ABI_LEVEL)
    pk.add_argument("--min-userspace-abi", type=int, default=DEFAULT_MIN_USERSPACE_ABI)
    pk.add_argument("--min-bootloader-version", default="1.5.0")
    pk.add_argument("--epoch", type=int, default=1765843200)
    pk.add_argument("--zstd-level", type=int, default=9)
    pk.set_defaults(func=cmd_pack)

    ix = sub.add_parser("index", help="Create & sign channel index.json + index.json.sig")
    ix.add_argument("--channel", choices=VALID_CHANNELS, required=True)
    ix.add_argument("--sequence", type=int, required=True)
    ix.add_argument("--package", required=True)
    ix.add_argument("--key", required=True)
    ix.add_argument("--out-dir", required=True)
    ix.add_argument("--url", default=None)
    ix.add_argument("--ttl-days", type=int, default=30)
    ix.add_argument("--prev-index", default=None)
    ix.add_argument("--published-at", default=None)
    ix.set_defaults(func=cmd_index)

    vf = sub.add_parser("verify", help="Verify signed channel index and optional .nkpkg.tar.zst")
    vf.add_argument("--index", required=True)
    vf.add_argument("--sig", default=None)
    vf.add_argument("--pubkey", required=True)
    vf.add_argument("--package", default=None)
    vf.add_argument("--channel", choices=VALID_CHANNELS, default=None)
    vf.add_argument("--min-sequence", type=int, default=0)
    vf.add_argument("--ignore-expiry", action="store_true")
    vf.set_defaults(func=cmd_verify)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"nkpkg error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
