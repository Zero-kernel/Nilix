"""Authenticate package indexes before parsing data from a mirror or cache."""

import base64
import hashlib
import io
import re
import subprocess
import tarfile
import tempfile
import zlib
from email.parser import BytesParser
from pathlib import Path

from registry import SubstrateSpec


def debian_packages_digest(signed: bytes, substrate: SubstrateSpec, suite: str, arch: str) -> tuple[str, int]:
    """Return the SHA-256 and size from gpgv's verified cleartext only."""
    if not signed.startswith(b"-----BEGIN PGP SIGNED MESSAGE-----"):
        raise RuntimeError("missing Debian InRelease signature")
    if not signed.rstrip().endswith(b"-----END PGP SIGNATURE-----"):
        raise RuntimeError("invalid Debian InRelease signature envelope")
    with tempfile.TemporaryDirectory(prefix="nilix-inrelease-") as td:
        keyring = Path(td).resolve() / "archive.gpg"
        keyring.write_bytes(substrate.read_index_key())
        release = keyring.with_name("Release")
        try:
            result = subprocess.run(
                [
                    "gpgv",
                    "--homedir",
                    td,
                    "--keyring",
                    str(keyring),
                    "--status-fd=1",
                    "--output",
                    str(release),
                    "-",
                ],
                input=signed,
                capture_output=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("gpgv is required to verify Debian InRelease") from exc
        # Debian co-signs stable releases. Require the configured primary key
        # even when the signature itself was made by its signing subkey.
        signers = {
            line.split()[-1].decode("ascii")
            for line in result.stdout.splitlines()
            if line.startswith(b"[GNUPG:] VALIDSIG ")
        }
        if result.returncode or substrate.index_signer not in signers:
            raise RuntimeError("Debian InRelease signature verification failed")
        manifest = BytesParser().parsebytes(release.read_bytes())

    if manifest.get_all("Codename") != [suite]:
        raise RuntimeError(f"Debian InRelease codename does not match {suite!r}")
    sections = manifest.get_all("SHA256", [])
    path = f"main/binary-{arch}/Packages.xz"
    if len(sections) != 1:
        raise RuntimeError("expected one SHA256 section in Debian InRelease")
    entries = [parts for line in sections[0].splitlines() if (parts := line.split()) and parts[-1] == path]
    if len(entries) != 1 or len(entries[0]) != 3:
        raise RuntimeError(f"expected one SHA256 entry for {path} in Debian InRelease")
    digest, size, _ = entries[0]
    if not re.fullmatch(r"[a-fA-F0-9]{64}", digest) or not re.fullmatch(r"[0-9]+", size):
        raise RuntimeError(f"invalid SHA256 entry for {path} in Debian InRelease")
    return digest.lower(), int(size)


def _split_gzip(raw: bytes, limit: int) -> tuple[bytes, bytes]:
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    header = stream.decompress(raw, limit)
    if not stream.eof or not stream.unused_data:
        raise ValueError("invalid or missing APK v2 gzip member")
    return header, stream.unused_data


def alpine_index_payload(raw: bytes, substrate: SubstrateSpec) -> bytes:
    """Verify APK v2's signature tar and return only the signed gzip member."""
    try:
        from Cryptodome.Hash import SHA1
        from Cryptodome.PublicKey import RSA
        from Cryptodome.Signature import pkcs1_15
    except ImportError as exc:
        raise RuntimeError("Alpine index verification requires pycryptodomex (requirements-ci.txt)") from exc

    try:
        key = RSA.import_key(substrate.read_index_key())
        # Bound the untrusted signature header. The signed message is the
        # remaining compressed bytes, not the decompressed APKINDEX text.
        header, payload = _split_gzip(raw, 64 * 1024)
        with tarfile.open(fileobj=io.BytesIO(header), mode="r:") as tf:
            member = tf.next()
            if (
                member is None
                or not member.isfile()
                or member.name != f".SIGN.RSA.{substrate.index_key}"
                or member.size != key.size_in_bytes()
                or tf.next() is not None
            ):
                raise ValueError("unexpected signature member")
            signature = tf.extractfile(member)
            if signature is None:
                raise ValueError("empty signature member")
            # The v2 .SIGN.RSA format specifies RSA PKCS#1 v1.5 with SHA-1.
            pkcs1_15.new(key).verify(SHA1.new(payload), signature.read())
    except (zlib.error, tarfile.TarError, ValueError, TypeError) as exc:
        raise RuntimeError("Alpine APKINDEX signature verification failed") from exc
    return payload


def verified_apk_payload(raw: bytes, meta: dict[str, str]) -> bytes:
    """Bind APK v2 control and data members to the authenticated index.

    The Q1 checksum covers the compressed control member. Its .PKGINFO
    authenticates the compressed data member. Omit the untrusted signature
    envelope because the sysroot extractor unpacks every gzip member.
    """
    try:
        if len(raw) != int(meta["S"]):
            raise ValueError("size mismatch")
        _, package = _split_gzip(raw, 64 * 1024)
        control, payload = _split_gzip(package, 4 * 1024 * 1024)
        checksum = hashlib.sha1(package[: -len(payload)]).digest()
        if meta["C"] != "Q1" + base64.b64encode(checksum).decode("ascii"):
            raise ValueError("control checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(control), mode="r:") as tf:
            info = tf.extractfile(".PKGINFO")
            if info is None:
                raise ValueError("missing .PKGINFO")
            hashes = re.findall(rb"^datahash = ([a-f0-9]{64})$", info.read(), re.MULTILINE)
            if hashes != [hashlib.sha256(payload).hexdigest().encode("ascii")]:
                raise ValueError("payload SHA-256 mismatch")
    except (KeyError, ValueError, tarfile.TarError, zlib.error) as exc:
        raise RuntimeError(f"APK verification failed for {meta['P']}: {exc}") from exc
    return package
