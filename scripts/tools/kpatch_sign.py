#!/usr/bin/env python3
"""
Nilix Production Livepatch Offline Keygen & Signing Tool (ECDSA P-256 + SHA-256)

Generates offline NIST P-256 (prime256v1) trust root keypairs, packs and signs
ZLP2 / ZLP3 livepatch images with canonical low-S IEEE P1363 (r||s) signatures,
and verifies signed patch images.

Zero third-party Python dependencies: uses stdlib + system `openssl` CLI.

Usage:
    python3 scripts/tools/kpatch_sign.py keygen --priv root.key.pem --pub root.pub.pem [--hex root.pub.hex]
    python3 scripts/tools/kpatch_sign.py pack-sign --priv root.key.pem --out fix.zlp \\
        --target-offset 0x1234 --handler-bin handler.bin --build-id <64hex> --epoch 1 --advance-epoch
    python3 scripts/tools/kpatch_sign.py verify --pub root.pub.pem --in fix.zlp
    python3 scripts/tools/kpatch_sign.py --self-test
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_HALF_ORDER = P256_ORDER >> 1
P256_SPKI_PREFIX = bytes.fromhex(
    "3059301306072a8648ce3d020106082a8648ce3d030107034200"
)

PATCH_MAGIC_V2 = b"ZLP2"
PATCH_MAGIC_V3 = b"ZLP3"
PATCH_VERSION = 1
PATCH_HEADER_LEN_V2 = 72
PATCH_HEADER_LEN_V3 = 120
PATCH_SIG_LEN = 64
MAX_PATCH_BYTES = 64 * 1024

PATCH_FLAG_HAS_DEPS = 1 << 0
PATCH_FLAG_REL_TARGET = 1 << 1
PATCH_FLAG_REL_HANDLER = 1 << 2
PATCH_FLAG_ADVANCE_EPOCH = 1 << 3
PATCH_KNOWN_FLAGS_V2 = (
    PATCH_FLAG_HAS_DEPS | PATCH_FLAG_REL_TARGET | PATCH_FLAG_REL_HANDLER
)
PATCH_KNOWN_FLAGS_V3 = PATCH_KNOWN_FLAGS_V2 | PATCH_FLAG_ADVANCE_EPOCH
MAX_PATCH_DEPS = 4

KERNEL_HIGH_HALF_MIN = 0xFFFF800000000000
U64_MAX = 0xFFFFFFFFFFFFFFFF


def is_kernel_canonical_u64(addr: int) -> bool:
    return KERNEL_HIGH_HALF_MIN <= addr <= U64_MAX


def validate_patch_addresses(
    target_val: int, rel_target: bool, handler_val: int, rel_handler: bool
) -> None:
    if not (0 <= target_val <= U64_MAX) or not (0 <= handler_val <= U64_MAX):
        raise ValueError("target/handler value out of u64 range")
    if not rel_target and not is_kernel_canonical_u64(target_val):
        raise ValueError(
            f"absolute --target-addr 0x{target_val:x} must be a canonical high-half kernel VA"
        )
    if handler_val == 0:
        if rel_handler:
            raise ValueError("PATCH_FLAG_REL_HANDLER cannot be set when handler_addr == 0")
    else:
        if not rel_handler and not is_kernel_canonical_u64(handler_val):
            raise ValueError(
                f"absolute --handler-addr 0x{handler_val:x} must be a canonical high-half kernel VA"
            )
        if rel_target == rel_handler and target_val == handler_val:
            raise ValueError("handler must not resolve to the target address itself")


def run_openssl(args: list[str], stdin_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["openssl", *args],
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"openssl {' '.join(args)} failed (rc={proc.returncode}): "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return proc.stdout


def parse_asn1_der_ecdsa_sig(der: bytes) -> tuple[int, int]:
    idx = 0
    if len(der) < 8 or der[idx] != 0x30:
        raise ValueError("invalid DER ECDSA signature: missing SEQUENCE")
    seq_len = der[idx + 1]
    idx += 2
    if seq_len & 0x80:
        raise ValueError("unexpected long-form DER length in P-256 signature")
    if idx + seq_len != len(der):
        raise ValueError("trailing bytes in DER ECDSA signature")

    def read_int(pos: int) -> tuple[int, int]:
        if pos + 2 > len(der) or der[pos] != 0x02:
            raise ValueError("invalid DER ECDSA signature: missing INTEGER")
        ilen = der[pos + 1]
        pos += 2
        if pos + ilen > len(der) or ilen == 0:
            raise ValueError("invalid DER INTEGER length")
        val = int.from_bytes(der[pos : pos + ilen], "big")
        return val, pos + ilen

    r, idx = read_int(idx)
    s, idx = read_int(idx)
    if idx != len(der):
        raise ValueError("trailing bytes after (r, s) in DER signature")
    if not (1 <= r < P256_ORDER and 1 <= s < P256_ORDER):
        raise ValueError("ECDSA signature scalar out of range")
    return r, s


def encode_asn1_der_ecdsa_sig(r: int, s: int) -> bytes:
    def enc_int(v: int) -> bytes:
        raw = v.to_bytes((v.bit_length() + 7) // 8 or 1, "big")
        if raw[0] & 0x80:
            raw = b"\x00" + raw
        return bytes([0x02, len(raw)]) + raw

    body = enc_int(r) + enc_int(s)
    return bytes([0x30, len(body)]) + body


def normalize_low_s(r: int, s: int) -> bytes:
    if s > P256_HALF_ORDER:
        s = P256_ORDER - s
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def validate_spki_p256_der(der: bytes) -> bytes:
    if len(der) != len(P256_SPKI_PREFIX) + 65 or not der.startswith(P256_SPKI_PREFIX):
        raise ValueError("key is not an uncompressed NIST P-256 (prime256v1) SPKI public key")
    pt = der[len(P256_SPKI_PREFIX) :]
    if pt[0] != 0x04:
        raise ValueError("expected uncompressed SEC1 P-256 point (0x04 prefix)")
    return pt


def validate_spki_p256_pem(pem_bytes: bytes) -> bytes:
    lines = [
        ln.strip()
        for ln in pem_bytes.decode("ascii").splitlines()
        if ln.strip() and not ln.strip().startswith("-----")
    ]
    der = base64.b64decode("".join(lines), validate=True)
    return validate_spki_p256_der(der)


def validate_private_key_is_p256(priv_pem_path: Path) -> bytes:
    der = run_openssl(["pkey", "-in", str(priv_pem_path), "-pubout", "-outform", "DER"])
    validate_spki_p256_der(der)
    b64 = base64.encodebytes(der).decode("ascii").strip()
    return f"-----BEGIN PUBLIC KEY-----\n{b64}\n-----END PUBLIC KEY-----\n".encode("ascii")


def parse_pubkey_file_to_spki_pems(path: Path) -> list[bytes]:
    text = path.read_text(encoding="utf-8")
    pems: list[bytes] = []
    in_pem = False
    buf: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if in_pem:
            buf.append(line)
            if line == "-----END PUBLIC KEY-----":
                pem_bytes = ("\n".join(buf) + "\n").encode("ascii")
                validate_spki_p256_pem(pem_bytes)
                pems.append(pem_bytes)
                buf = []
                in_pem = False
            continue
        if not line or line.startswith("#"):
            continue
        if line == "-----BEGIN PUBLIC KEY-----":
            in_pem = True
            buf = [line]
            continue
        clean = line[2:] if line.lower().startswith("0x") else line
        raw_pt = bytes.fromhex(clean)
        if len(raw_pt) != 65 or raw_pt[0] != 0x04:
            raise ValueError(f"invalid uncompressed SEC1 P-256 hex key in {path}")
        der = P256_SPKI_PREFIX + raw_pt
        b64 = base64.encodebytes(der).decode("ascii").strip()
        pems.append(f"-----BEGIN PUBLIC KEY-----\n{b64}\n-----END PUBLIC KEY-----\n".encode("ascii"))
    if in_pem:
        raise ValueError(f"unterminated PEM block in {path}")
    if not pems:
        raise ValueError(f"no public keys found in {path}")
    return pems


def extract_uncompressed_pubkey_hex(pub_pem_path: Path) -> str:
    der = run_openssl(["pkey", "-pubin", "-in", str(pub_pem_path), "-outform", "DER"])
    return validate_spki_p256_der(der).hex()


def sign_digest_low_s(priv_pem_path: Path, message: bytes) -> bytes:
    validate_private_key_is_p256(priv_pem_path)
    with tempfile.NamedTemporaryFile(delete=False) as msg_f:
        msg_f.write(message)
        msg_path = Path(msg_f.name)
    try:
        der_sig = run_openssl(["dgst", "-sha256", "-sign", str(priv_pem_path), str(msg_path)])
    finally:
        msg_path.unlink(missing_ok=True)
    r, s = parse_asn1_der_ecdsa_sig(der_sig)
    return normalize_low_s(r, s)


def verify_signature_openssl(pub_pem: bytes, message: bytes, sig_rs: bytes) -> bool:
    if len(sig_rs) != 64:
        return False
    r = int.from_bytes(sig_rs[:32], "big")
    s = int.from_bytes(sig_rs[32:], "big")
    if not (1 <= r < P256_ORDER and 1 <= s <= P256_HALF_ORDER):
        return False
    der_sig = encode_asn1_der_ecdsa_sig(r, s)
    with tempfile.NamedTemporaryFile(delete=False) as pub_f, tempfile.NamedTemporaryFile(
        delete=False
    ) as sig_f, tempfile.NamedTemporaryFile(delete=False) as msg_f:
        pub_f.write(pub_pem)
        sig_f.write(der_sig)
        msg_f.write(message)
        pub_p, sig_p, msg_p = Path(pub_f.name), Path(sig_f.name), Path(msg_f.name)
    try:
        proc = subprocess.run(
            [
                "openssl",
                "dgst",
                "-sha256",
                "-verify",
                str(pub_p),
                "-signature",
                str(sig_p),
                str(msg_p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return proc.returncode == 0
    finally:
        pub_p.unlink(missing_ok=True)
        sig_p.unlink(missing_ok=True)
        msg_p.unlink(missing_ok=True)


def build_patch_image(
    *,
    fmt: str,
    target_val: int,
    rel_target: bool,
    handler_val: int,
    rel_handler: bool,
    handler_bytes: bytes,
    deps: list[bytes],
    build_id: bytes,
    epoch: int,
    advance_epoch: bool,
    priv_pem_path: Path,
) -> bytes:
    if len(build_id) != 32:
        raise ValueError("build_id must be 32 bytes")
    if epoch < 0 or epoch >= (1 << 64):
        raise ValueError("epoch must fit in u64")
    if len(deps) > MAX_PATCH_DEPS:
        raise ValueError(f"at most {MAX_PATCH_DEPS} dependencies are supported")
    if fmt == "zlp2":
        if epoch != 0:
            raise ValueError("--epoch requires --format zlp3")
        if advance_epoch:
            raise ValueError("--advance-epoch requires --format zlp3")
        if any(build_id):
            raise ValueError("--build-id requires --format zlp3")
    elif fmt == "zlp3":
        if not any(build_id):
            raise ValueError("ZLP3 requires a non-zero 32-byte --build-id")

    flags = 0
    patch_data = bytearray()
    if deps:
        flags |= PATCH_FLAG_HAS_DEPS
        patch_data.append(len(deps))
        for d in deps:
            if len(d) != 32:
                raise ValueError("each dep UID must be 32 bytes")
            patch_data.extend(d)
    if handler_val == 0:
        if not handler_bytes:
            raise ValueError("handler_bytes must be non-empty when handler_addr == 0")
        if rel_handler:
            raise ValueError("--handler-offset cannot be combined with inline handler binary")
        patch_data.extend(handler_bytes)
    else:
        if rel_handler:
            flags |= PATCH_FLAG_REL_HANDLER
    validate_patch_addresses(target_val, rel_target, handler_val, rel_handler)
    if rel_target:
        flags |= PATCH_FLAG_REL_TARGET
    if advance_epoch:
        flags |= PATCH_FLAG_ADVANCE_EPOCH

    patch_data_bytes = bytes(patch_data)
    hdr_len = PATCH_HEADER_LEN_V2 if fmt == "zlp2" else PATCH_HEADER_LEN_V3 if fmt == "zlp3" else 0
    if hdr_len == 0:
        raise ValueError(f"unsupported format '{fmt}'")
    total_size = hdr_len + PATCH_SIG_LEN + len(patch_data_bytes)
    if total_size > MAX_PATCH_BYTES:
        raise ValueError(
            f"complete patch image size {total_size} exceeds kernel MAX_PATCH_BYTES ({MAX_PATCH_BYTES})"
        )
    data_sha = hashlib.sha256(patch_data_bytes).digest()

    if fmt == "zlp2":
        header = (
            struct.pack(
                "<4sHHIIQQII",
                PATCH_MAGIC_V2,
                PATCH_VERSION,
                PATCH_HEADER_LEN_V2,
                flags,
                0,
                target_val,
                handler_val,
                len(patch_data_bytes),
                0,
            )
            + data_sha
        )
        assert len(header) == PATCH_HEADER_LEN_V2
    else:
        header = (
            struct.pack(
                "<4sHHIIQQII",
                PATCH_MAGIC_V3,
                PATCH_VERSION,
                PATCH_HEADER_LEN_V3,
                flags,
                0,
                target_val,
                handler_val,
                len(patch_data_bytes),
                0,
            )
            + data_sha
            + build_id
            + struct.pack("<QQ", epoch, 0)
        )
        assert len(header) == PATCH_HEADER_LEN_V3

    sig_rs = sign_digest_low_s(priv_pem_path, header + patch_data_bytes)
    assert len(sig_rs) == PATCH_SIG_LEN
    return header + sig_rs + patch_data_bytes


def verify_patch_image(
    image: bytes,
    pub_pems: list[bytes],
    expected_build_id: bytes | None = None,
    min_epoch: int = 0,
) -> dict[str, object]:
    if len(image) > MAX_PATCH_BYTES:
        raise ValueError(
            f"image size {len(image)} exceeds kernel MAX_PATCH_BYTES ({MAX_PATCH_BYTES})"
        )
    if len(image) < PATCH_HEADER_LEN_V2 + PATCH_SIG_LEN:
        raise ValueError("image too short")
    magic = image[:4]
    if magic == PATCH_MAGIC_V2:
        hdr_len = PATCH_HEADER_LEN_V2
        is_v3 = False
        allowed_flags = PATCH_KNOWN_FLAGS_V2
    elif magic == PATCH_MAGIC_V3:
        hdr_len = PATCH_HEADER_LEN_V3
        is_v3 = True
        allowed_flags = PATCH_KNOWN_FLAGS_V3
    else:
        raise ValueError(f"bad magic {magic!r}")
    if len(image) < hdr_len + PATCH_SIG_LEN:
        raise ValueError("truncated header/signature")

    header = image[:hdr_len]
    _, version, decl_hdr_len, flags, res0, target, handler, data_len, res1 = struct.unpack(
        "<4sHHIIQQII", header[:40]
    )
    if version != PATCH_VERSION or decl_hdr_len != hdr_len:
        raise ValueError("invalid version or header_len")
    if (flags & ~allowed_flags) != 0:
        raise ValueError(
            f"unsupported header flags 0x{flags:x} for {'ZLP3' if is_v3 else 'ZLP2'}"
        )
    if res0 != 0 or res1 != 0:
        raise ValueError("non-zero reserved header field")
    validate_patch_addresses(
        target,
        bool(flags & PATCH_FLAG_REL_TARGET),
        handler,
        bool(flags & PATCH_FLAG_REL_HANDLER),
    )

    data_sha = header[40:72]
    if is_v3:
        build_id = header[72:104]
        epoch, res2 = struct.unpack("<QQ", header[104:120])
        if res2 != 0:
            raise ValueError("non-zero ZLP3 reserved2")
    else:
        build_id = b"\x00" * 32
        epoch = 0

    if len(image) != hdr_len + PATCH_SIG_LEN + data_len:
        raise ValueError("image length mismatch")

    sig_rs = image[hdr_len : hdr_len + PATCH_SIG_LEN]
    patch_data = image[hdr_len + PATCH_SIG_LEN :]
    if hashlib.sha256(patch_data).digest() != data_sha:
        raise ValueError("patch_data SHA-256 mismatch")

    signed_msg = header + patch_data
    patch_uid_bytes = hashlib.sha256(signed_msg).digest() if is_v3 else data_sha

    # Match kernel `extract_patch_meta` and `load_patch_from_bytes` payload checks.
    if flags & PATCH_FLAG_HAS_DEPS:
        if not patch_data:
            raise ValueError("PATCH_FLAG_HAS_DEPS set with empty patch_data")
        dep_count = patch_data[0]
        if dep_count == 0 or dep_count > MAX_PATCH_DEPS:
            raise ValueError(
                f"invalid dependency count {dep_count} (expected 1..={MAX_PATCH_DEPS})"
            )
        table_len = 1 + dep_count * 32
        if len(patch_data) < table_len:
            raise ValueError(
                f"truncated dependency table: need {table_len} bytes, got {len(patch_data)}"
            )
        for i in range(dep_count):
            dep_uid = patch_data[1 + i * 32 : 1 + (i + 1) * 32]
            if dep_uid == patch_uid_bytes:
                raise ValueError("patch must not declare itself as a dependency")
        handler_offset = table_len
    else:
        handler_offset = 0

    if handler == 0 and len(patch_data) <= handler_offset:
        raise ValueError(
            "inline handler requires non-empty handler bytes after any dependency table"
        )

    if is_v3 and not any(build_id):
        raise ValueError("ZLP3 image has all-zero kernel_build_id")

    if expected_build_id is not None:
        if len(expected_build_id) != 32:
            raise ValueError("expected_build_id must be 32 bytes (64 hex chars)")
        if not any(expected_build_id):
            raise ValueError("expected_build_id must be non-zero")
        if not is_v3 or build_id != expected_build_id:
            raise ValueError("kernel_build_id mismatch")
    if epoch < min_epoch:
        raise ValueError(f"patch epoch {epoch} < min_epoch {min_epoch}")

    r_val = int.from_bytes(sig_rs[:32], "big")
    s_val = int.from_bytes(sig_rs[32:], "big")
    if r_val == 0 or r_val >= P256_ORDER:
        raise ValueError("invalid ECDSA signature r component")
    if s_val == 0 or s_val > P256_HALF_ORDER:
        raise ValueError("non-canonical high-S ECDSA signature")

    for pub in pub_pems:
        validate_spki_p256_pem(pub)
    if not any(verify_signature_openssl(pub, signed_msg, sig_rs) for pub in pub_pems):
        raise ValueError("ECDSA P-256 signature verification failed")

    patch_uid = patch_uid_bytes.hex()
    return {
        "format": "ZLP3" if is_v3 else "ZLP2",
        "flags": flags,
        "target": target,
        "handler": handler,
        "data_len": data_len,
        "build_id": build_id.hex(),
        "epoch": epoch,
        "patch_uid": patch_uid,
    }


def cmd_keygen(args: argparse.Namespace) -> int:
    priv_path = Path(args.priv)
    pub_path = Path(args.pub)
    hex_path = Path(args.hex) if args.hex else None

    targets: list[tuple[Path, int]] = [(priv_path, 0o600), (pub_path, 0o644)]
    if hex_path is not None:
        targets.append((hex_path, 0o644))

    # Reject aliased/duplicate output paths up front before touching the filesystem.
    resolved_seen: set[Path] = set()
    for p, _ in targets:
        rp = p.resolve()
        if rp in resolved_seen:
            raise ValueError(f"keygen output paths must be distinct: {p}")
        resolved_seen.add(rp)

    # Atomically reserve every output file with O_CREAT | O_EXCL so pre-existing
    # keys can never be truncated or overwritten accidentally.
    reserved: list[tuple[Path, int]] = []
    created_paths: list[Path] = []
    try:
        for p, mode in targets:
            p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            reserved.append((p, fd))
            created_paths.append(p)

        # Generate key material inside a private temporary directory before writing
        # into the reserved descriptors so failures never leave partial key files.
        with tempfile.TemporaryDirectory(prefix="nilix-kpatch-keygen-") as td:
            os.chmod(td, 0o700)
            tmp_priv = Path(td) / "priv.pem"
            tmp_pub = Path(td) / "pub.pem"
            run_openssl(
                ["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(tmp_priv)]
            )
            os.chmod(tmp_priv, 0o600)
            run_openssl(["pkey", "-in", str(tmp_priv), "-pubout", "-out", str(tmp_pub)])
            priv_bytes = tmp_priv.read_bytes()
            pub_bytes = tmp_pub.read_bytes()
            pub_hex = extract_uncompressed_pubkey_hex(tmp_pub)

        payloads: list[bytes] = [priv_bytes, pub_bytes]
        if hex_path is not None:
            payloads.append((pub_hex + "\n").encode("ascii"))

        while reserved:
            _, fd = reserved.pop(0)
            data = payloads.pop(0)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
    except Exception:
        for _, fd in reserved:
            try:
                os.close(fd)
            except OSError:
                pass
        for p in created_paths:
            p.unlink(missing_ok=True)
        raise

    print(f"Generated P-256 keypair: priv={priv_path} pub={pub_path} sec1={pub_hex[:18]}...")
    return 0


def paths_alias(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def parse_build_id_hex(raw: str) -> bytes:
    clean = raw[2:] if raw.lower().startswith("0x") else raw
    if len(clean) != 64:
        raise ValueError(f"build-id must be 64 hex chars (32 bytes), got {len(clean)}")
    return bytes.fromhex(clean)


def cmd_pack_sign(args: argparse.Namespace) -> int:
    if (args.target_addr is None) == (args.target_offset is None):
        raise ValueError("specify exactly one of --target-addr or --target-offset")
    rel_target = args.target_offset is not None
    target_val = int(args.target_offset if rel_target else args.target_addr, 0)

    handler_modes = sum(
        x is not None for x in (args.handler_addr, args.handler_offset, args.handler_bin)
    )
    if handler_modes != 1:
        raise ValueError("specify exactly one of --handler-addr, --handler-offset, or --handler-bin")
    priv_path = Path(args.priv)
    out_path = Path(args.out)
    if paths_alias(out_path, priv_path):
        raise ValueError(f"refusing to write patch over signing private key: {out_path}")

    rel_handler = args.handler_offset is not None
    handler_val = 0
    handler_bytes = b""
    handler_bin_path = Path(args.handler_bin) if args.handler_bin is not None else None
    if handler_bin_path is not None:
        if paths_alias(handler_bin_path, priv_path):
            raise ValueError(
                f"refusing to embed signing private key as handler binary: {handler_bin_path}"
            )
        if paths_alias(out_path, handler_bin_path):
            raise ValueError(f"refusing to write patch over handler input binary: {out_path}")
        handler_bytes = handler_bin_path.read_bytes()
    else:
        handler_val = int(args.handler_offset if rel_handler else args.handler_addr, 0)

    if args.format == "zlp3":
        if args.build_id is None:
            raise ValueError("--build-id is required for ZLP3 images and must be non-zero")
        build_id = parse_build_id_hex(args.build_id)
        if not any(build_id):
            raise ValueError("--build-id must be non-zero for ZLP3 images")
    else:
        build_id = parse_build_id_hex(args.build_id) if args.build_id is not None else b"\x00" * 32
    deps = [bytes.fromhex(d) for d in (args.dep or [])]

    img = build_patch_image(
        fmt=args.format,
        target_val=target_val,
        rel_target=rel_target,
        handler_val=handler_val,
        rel_handler=rel_handler,
        handler_bytes=handler_bytes,
        deps=deps,
        build_id=build_id,
        epoch=args.epoch,
        advance_epoch=args.advance_epoch,
        priv_pem_path=priv_path,
    )

    # Self-verify immediately against validated P-256 public key before writing output.
    pub_pem = validate_private_key_is_p256(priv_path)
    expected_bid = build_id if args.build_id is not None else None
    info = verify_patch_image(
        img, [pub_pem], expected_build_id=expected_bid, min_epoch=args.epoch
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Re-check immediately before write in case a link appeared, and write via temp+replace.
    if paths_alias(out_path, priv_path):
        raise ValueError(f"refusing to write patch over signing private key: {out_path}")
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".kpatch-out-", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(img)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    print(f"Signed {info['format']} patch -> {out_path} ({len(img)} bytes, uid={info['patch_uid']})")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    pub_pems = parse_pubkey_file_to_spki_pems(Path(args.pub))
    img = Path(args.image).read_bytes()
    expected_bid = parse_build_id_hex(args.build_id) if args.build_id is not None else None
    info = verify_patch_image(img, pub_pems, expected_build_id=expected_bid, min_epoch=args.min_epoch)
    print(
        f"OK: verified {info['format']} patch (uid={info['patch_uid']}, "
        f"epoch={info['epoch']}, bytes={len(img)})"
    )
    return 0


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="nilix-kpatch-selftest-") as td:
        root = Path(td)
        priv1 = root / "k1.priv.pem"
        pub1 = root / "k1.pub.pem"
        hex1 = root / "k1.pub.hex"
        priv2 = root / "k2.priv.pem"
        pub2 = root / "k2.pub.pem"
        cmd_keygen(argparse.Namespace(priv=str(priv1), pub=str(pub1), hex=str(hex1)))
        cmd_keygen(argparse.Namespace(priv=str(priv2), pub=str(pub2), hex=None))

        # Rotation bundle containing both PEM and hex keys.
        bundle = root / "bundle.keys"
        bundle.write_text(
            "# rotation bundle\n"
            + pub1.read_text(encoding="utf-8")
            + "\n"
            + extract_uncompressed_pubkey_hex(pub2)
            + "\n",
            encoding="utf-8",
        )
        pems = parse_pubkey_file_to_spki_pems(bundle)
        assert len(pems) == 2

        build_id = hashlib.sha256(b"nilix-selftest-build").digest()
        dep_uid = hashlib.sha256(b"dep-0").digest()
        img = build_patch_image(
            fmt="zlp3",
            target_val=0x120,
            rel_target=True,
            handler_val=0,
            rel_handler=False,
            handler_bytes=b"\x90\xc3",
            deps=[dep_uid],
            build_id=build_id,
            epoch=7,
            advance_epoch=True,
            priv_pem_path=priv2,
        )
        info = verify_patch_image(img, pems, expected_build_id=build_id, min_epoch=7)
        assert info["format"] == "ZLP3" and info["epoch"] == 7

        # Tampered payload must fail.
        bad_payload = bytearray(img)
        bad_payload[-1] ^= 0x01
        try:
            verify_patch_image(bytes(bad_payload), pems)
            raise AssertionError("tampered payload unexpectedly verified")
        except ValueError:
            pass

        # Tampered header must fail.
        bad_hdr = bytearray(img)
        bad_hdr[0x68] ^= 0x01
        try:
            verify_patch_image(bytes(bad_hdr), pems)
            raise AssertionError("tampered header unexpectedly verified")
        except ValueError:
            pass

        # High-S malleable signature must fail.
        high_s_img = bytearray(img)
        s_off = PATCH_HEADER_LEN_V3 + 32
        s_low = int.from_bytes(high_s_img[s_off : s_off + 32], "big")
        high_s_img[s_off : s_off + 32] = (P256_ORDER - s_low).to_bytes(32, "big")
        try:
            verify_patch_image(bytes(high_s_img), pems)
            raise AssertionError("high-S signature unexpectedly verified")
        except ValueError:
            pass

        # Existing key files and aliased output paths must be rejected without truncation.
        orig_priv1 = priv1.read_bytes()
        try:
            cmd_keygen(argparse.Namespace(priv=str(priv1), pub=str(root / "new.pub.pem"), hex=None))
            raise AssertionError("keygen unexpectedly overwrote existing private key")
        except FileExistsError:
            pass
        assert priv1.read_bytes() == orig_priv1
        assert not (root / "new.pub.pem").exists()
        try:
            cmd_keygen(argparse.Namespace(priv=str(root / "dup.pem"), pub=str(root / "dup.pem"), hex=None))
            raise AssertionError("keygen unexpectedly accepted duplicate paths")
        except ValueError:
            pass

        # Oversized handler (complete image > MAX_PATCH_BYTES) must fail before signing and on verify.
        try:
            build_patch_image(
                fmt="zlp3",
                target_val=0x120,
                rel_target=True,
                handler_val=0,
                rel_handler=False,
                handler_bytes=b"\x90" * MAX_PATCH_BYTES,
                deps=[],
                build_id=build_id,
                epoch=8,
                advance_epoch=False,
                priv_pem_path=priv2,
            )
            raise AssertionError("oversized patch unexpectedly signed")
        except ValueError:
            pass
        try:
            verify_patch_image(b"\x00" * (MAX_PATCH_BYTES + 1), pems)
            raise AssertionError("oversized patch unexpectedly verified")
        except ValueError:
            pass

        # Explicit all-zero build_id and malformed build_id lengths must fail closed,
        # and signing or verifying a ZLP3 image with an all-zero build_id must fail.
        try:
            verify_patch_image(img, pems, expected_build_id=b"\x00" * 32, min_epoch=7)
            raise AssertionError("all-zero expected_build_id skipped comparison")
        except ValueError:
            pass
        try:
            verify_patch_image(img, pems, expected_build_id=b"\x00" * 16)
            raise AssertionError("short expected_build_id unexpectedly accepted")
        except ValueError:
            pass
        try:
            build_patch_image(
                fmt="zlp3",
                target_val=0x120,
                rel_target=True,
                handler_val=0,
                rel_handler=False,
                handler_bytes=b"\x90\xc3",
                deps=[],
                build_id=b"\x00" * 32,
                epoch=0,
                advance_epoch=False,
                priv_pem_path=priv2,
            )
            raise AssertionError("zlp3 unexpectedly signed an all-zero build_id")
        except ValueError:
            pass
        # Manually craft a validly signed ZLP3 image with an all-zero build_id and
        # confirm verify_patch_image rejects it even when expected_build_id is omitted.
        raw_zero_payload = b"\x90\xc3"
        raw_zero_hdr = (
            struct.pack(
                "<4sHHIIQQII",
                PATCH_MAGIC_V3,
                PATCH_VERSION,
                PATCH_HEADER_LEN_V3,
                PATCH_FLAG_REL_TARGET,
                0,
                0x120,
                0,
                len(raw_zero_payload),
                0,
            )
            + hashlib.sha256(raw_zero_payload).digest()
            + (b"\x00" * 32)
            + struct.pack("<QQ", 0, 0)
        )
        raw_zero_img = raw_zero_hdr + sign_digest_low_s(priv2, raw_zero_hdr + raw_zero_payload) + raw_zero_payload
        try:
            verify_patch_image(raw_zero_img, pems)
            raise AssertionError("verify_patch_image accepted a ZLP3 image with all-zero build_id")
        except ValueError:
            pass

        # CLI pack-sign must refuse omitting --build-id or passing all-zero --build-id for ZLP3.
        handler_file_bid = root / "handler_bid.bin"
        handler_file_bid.write_bytes(b"\x90\xc3")
        for bad_bid in (None, "00" * 32):
            try:
                cmd_pack_sign(
                    argparse.Namespace(
                        priv=str(priv1),
                        out=str(root / "no_bid.zlp"),
                        format="zlp3",
                        target_addr=None,
                        target_offset="0x120",
                        handler_addr=None,
                        handler_offset=None,
                        handler_bin=str(handler_file_bid),
                        build_id=bad_bid,
                        epoch=0,
                        advance_epoch=False,
                        dep=None,
                    )
                )
                raise AssertionError(f"pack-sign unexpectedly accepted build_id={bad_bid!r}")
            except ValueError:
                pass

        # ZLP2 must reject non-zero epoch and non-zero build_id before signing.
        try:
            build_patch_image(
                fmt="zlp2",
                target_val=0x120,
                rel_target=True,
                handler_val=0,
                rel_handler=False,
                handler_bytes=b"\x90\xc3",
                deps=[],
                build_id=b"\x00" * 32,
                epoch=7,
                advance_epoch=False,
                priv_pem_path=priv2,
            )
            raise AssertionError("zlp2 unexpectedly accepted non-zero epoch")
        except ValueError:
            pass
        try:
            build_patch_image(
                fmt="zlp2",
                target_val=0x120,
                rel_target=True,
                handler_val=0,
                rel_handler=False,
                handler_bytes=b"\x90\xc3",
                deps=[],
                build_id=build_id,
                epoch=0,
                advance_epoch=False,
                priv_pem_path=priv2,
            )
            raise AssertionError("zlp2 unexpectedly accepted non-zero build_id")
        except ValueError:
            pass

        # pack-sign must refuse writing over --priv (directly, via symlink, or via hardlink).
        handler_file = root / "handler.bin"
        handler_file.write_bytes(b"\x90\xc3")
        priv_symlink = root / "priv.sym"
        priv_symlink.symlink_to(priv1)
        priv_hardlink = root / "priv.hard"
        os.link(priv1, priv_hardlink)
        for bad_out in (priv1, priv_symlink, priv_hardlink):
            try:
                cmd_pack_sign(
                    argparse.Namespace(
                        priv=str(priv1),
                        out=str(bad_out),
                        format="zlp3",
                        target_addr=None,
                        target_offset="0x120",
                        handler_addr=None,
                        handler_offset=None,
                        handler_bin=str(handler_file),
                        build_id=None,
                        epoch=0,
                        advance_epoch=False,
                        dep=None,
                    )
                )
                raise AssertionError(f"pack-sign unexpectedly overwrote {bad_out}")
            except ValueError:
                pass
        assert priv1.read_bytes() == orig_priv1

        # pack-sign must refuse embedding --priv as --handler-bin (directly, via symlink, or via hardlink).
        leak_out = root / "leak.zlp"
        for bad_handler in (priv1, priv_symlink, priv_hardlink):
            try:
                cmd_pack_sign(
                    argparse.Namespace(
                        priv=str(priv1),
                        out=str(leak_out),
                        format="zlp3",
                        target_addr=None,
                        target_offset="0x120",
                        handler_addr=None,
                        handler_offset=None,
                        handler_bin=str(bad_handler),
                        build_id=None,
                        epoch=0,
                        advance_epoch=False,
                        dep=None,
                    )
                )
                raise AssertionError(
                    f"pack-sign unexpectedly embedded private key from {bad_handler}"
                )
            except ValueError:
                pass
        assert not leak_out.exists()

        # Explicit-handler ZLP3 patches with empty patch_data must have distinct UIDs,
        # and matching target/handler offsets must be rejected.
        exp_a = build_patch_image(
            fmt="zlp3",
            target_val=0x100,
            rel_target=True,
            handler_val=0x200,
            rel_handler=True,
            handler_bytes=b"",
            deps=[],
            build_id=build_id,
            epoch=1,
            advance_epoch=False,
            priv_pem_path=priv2,
        )
        exp_b = build_patch_image(
            fmt="zlp3",
            target_val=0x300,
            rel_target=True,
            handler_val=0x200,
            rel_handler=True,
            handler_bytes=b"",
            deps=[],
            build_id=build_id,
            epoch=1,
            advance_epoch=False,
            priv_pem_path=priv2,
        )
        uid_a = verify_patch_image(exp_a, pems, expected_build_id=build_id)["patch_uid"]
        uid_b = verify_patch_image(exp_b, pems, expected_build_id=build_id)["patch_uid"]
        assert uid_a != uid_b
        try:
            build_patch_image(
                fmt="zlp3",
                target_val=0x200,
                rel_target=True,
                handler_val=0x200,
                rel_handler=True,
                handler_bytes=b"",
                deps=[],
                build_id=build_id,
                epoch=1,
                advance_epoch=False,
                priv_pem_path=priv2,
            )
            raise AssertionError("identical target and handler offset unexpectedly accepted")
        except ValueError:
            pass

        # Non-P-256 keys (e.g., P-224 / secp224r1) must be rejected on both sign and verify.
        p224_priv = root / "p224.priv.pem"
        p224_pub = root / "p224.pub.pem"
        run_openssl(["ecparam", "-name", "secp224r1", "-genkey", "-noout", "-out", str(p224_priv)])
        run_openssl(["pkey", "-in", str(p224_priv), "-pubout", "-out", str(p224_pub)])
        try:
            build_patch_image(
                fmt="zlp3",
                target_val=0x120,
                rel_target=True,
                handler_val=0,
                rel_handler=False,
                handler_bytes=b"\x90\xc3",
                deps=[],
                build_id=build_id,
                epoch=1,
                advance_epoch=False,
                priv_pem_path=p224_priv,
            )
            raise AssertionError("P-224 private key unexpectedly signed patch")
        except ValueError:
            pass
        try:
            parse_pubkey_file_to_spki_pems(p224_pub)
            raise AssertionError("P-224 public key unexpectedly accepted")
        except ValueError:
            pass

        # Low-half absolute target/handler addresses must be rejected on sign and verify,
        # while canonical high-half kernel addresses are accepted.
        for bad_target, bad_handler, hbytes in (
            (0x1234, 0, b"\x90\xc3"),
            (0xFFFFFFFF80100000, 0x5678, b""),
        ):
            try:
                build_patch_image(
                    fmt="zlp3",
                    target_val=bad_target,
                    rel_target=False,
                    handler_val=bad_handler,
                    rel_handler=False,
                    handler_bytes=hbytes,
                    deps=[],
                    build_id=build_id,
                    epoch=1,
                    advance_epoch=False,
                    priv_pem_path=priv2,
                )
                raise AssertionError(
                    f"low-half absolute address ({bad_target:#x}, {bad_handler:#x}) accepted"
                )
            except ValueError:
                pass
        abs_ok = build_patch_image(
            fmt="zlp3",
            target_val=0xFFFFFFFF80100000,
            rel_target=False,
            handler_val=0xFFFFFFFF80101000,
            rel_handler=False,
            handler_bytes=b"",
            deps=[],
            build_id=build_id,
            epoch=1,
            advance_epoch=False,
            priv_pem_path=priv2,
        )
        verify_patch_image(abs_ok, pems, expected_build_id=build_id)
        # Craft low-half absolute target directly in header bytes to test verify_patch_image.
        bad_abs_img = bytearray(abs_ok)
        bad_abs_img[0x10:0x18] = struct.pack("<Q", 0x1234)
        try:
            verify_patch_image(bytes(bad_abs_img), pems, expected_build_id=build_id)
            raise AssertionError("verify_patch_image unexpectedly accepted low-half target_addr")
        except ValueError:
            pass

        # Helper to craft validly signed raw images to verify kernel-parity checks.
        def sign_raw_image(
            magic: bytes,
            flags_raw: int,
            target_raw: int,
            handler_raw: int,
            payload: bytes,
            bid: bytes = b"\x00" * 32,
            ep: int = 0,
        ) -> bytes:
            hlen = PATCH_HEADER_LEN_V3 if magic == PATCH_MAGIC_V3 else PATCH_HEADER_LEN_V2
            dsha = hashlib.sha256(payload).digest()
            hdr = (
                struct.pack(
                    "<4sHHIIQQII",
                    magic,
                    PATCH_VERSION,
                    hlen,
                    flags_raw,
                    0,
                    target_raw,
                    handler_raw,
                    len(payload),
                    0,
                )
                + dsha
            )
            if magic == PATCH_MAGIC_V3:
                hdr += bid + struct.pack("<QQ", ep, 0)
            sig = sign_digest_low_s(priv2, hdr + payload)
            return hdr + sig + payload

        # 1) Signed ZLP2 with ADVANCE_EPOCH must be rejected.
        bad_v2_adv = sign_raw_image(
            PATCH_MAGIC_V2,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_ADVANCE_EPOCH,
            0x120,
            0,
            b"\x90\xc3",
        )
        # 2) Signed ZLP3 with unknown flag bit (1 << 4) must be rejected.
        bad_v3_flag = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | (1 << 4),
            0x120,
            0,
            b"\x90\xc3",
            bid=build_id,
            ep=1,
        )
        # 3) Signed ZLP3 with HAS_DEPS and dep_count=0, dep_count=5, or truncated dep table.
        bad_dep_zero = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_HAS_DEPS,
            0x120,
            0,
            b"\x00\x90\xc3",
            bid=build_id,
            ep=1,
        )
        bad_dep_over = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_HAS_DEPS,
            0x120,
            0,
            bytes([MAX_PATCH_DEPS + 1]) + b"\x11" * (32 * (MAX_PATCH_DEPS + 1)) + b"\x90",
            bid=build_id,
            ep=1,
        )
        bad_dep_trunc = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_HAS_DEPS,
            0x120,
            0,
            b"\x01" + b"\x22" * 16,
            bid=build_id,
            ep=1,
        )
        # 4) Signed ZLP3 with handler==0 and empty inline handler (with or without deps).
        bad_empty_inline = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET,
            0x120,
            0,
            b"",
            bid=build_id,
            ep=1,
        )
        bad_dep_only_inline = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_HAS_DEPS,
            0x120,
            0,
            b"\x01" + b"\x33" * 32,
            bid=build_id,
            ep=1,
        )
        for label, bad_img in (
            ("zlp2+ADVANCE_EPOCH", bad_v2_adv),
            ("zlp3+unknown_flag", bad_v3_flag),
            ("dep_count=0", bad_dep_zero),
            ("dep_count>MAX", bad_dep_over),
            ("truncated_dep_table", bad_dep_trunc),
            ("empty_inline_handler", bad_empty_inline),
            ("deps_only_inline_handler", bad_dep_only_inline),
        ):
            try:
                verify_patch_image(bad_img, pems)
                raise AssertionError(f"verify_patch_image unexpectedly accepted {label}")
            except ValueError:
                pass

        # Signed ZLP3 with explicit handler + valid dep table and no inline code must succeed.
        ok_explicit_with_dep = sign_raw_image(
            PATCH_MAGIC_V3,
            PATCH_FLAG_REL_TARGET | PATCH_FLAG_REL_HANDLER | PATCH_FLAG_HAS_DEPS,
            0x120,
            0x240,
            b"\x01" + b"\x44" * 32,
            bid=build_id,
            ep=1,
        )
        verify_patch_image(ok_explicit_with_dep, pems, expected_build_id=build_id, min_epoch=1)

    print("kpatch_sign.py self-test: PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Nilix Livepatch P-256 keygen/sign/verify tool")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_kg = sub.add_parser("keygen", help="Generate offline NIST P-256 keypair")
    p_kg.add_argument("--priv", required=True, help="Output private key PEM path")
    p_kg.add_argument("--pub", required=True, help="Output public key SPKI PEM path")
    p_kg.add_argument("--hex", help="Optional 65-byte uncompressed SEC1 hex output path")

    p_ps = sub.add_parser("pack-sign", help="Pack and sign a ZLP2/ZLP3 livepatch image")
    p_ps.add_argument("--priv", required=True, help="Signing P-256 private key PEM path")
    p_ps.add_argument("--out", required=True, help="Output signed patch path")
    p_ps.add_argument("--format", choices=["zlp2", "zlp3"], default="zlp3")
    p_ps.add_argument("--target-addr", help="Absolute kernel .text VA (hex/int)")
    p_ps.add_argument("--target-offset", help="KASLR-safe offset from text_start (hex/int)")
    p_ps.add_argument("--handler-addr", help="Absolute kernel .text handler VA (hex/int)")
    p_ps.add_argument("--handler-offset", help="KASLR-safe handler offset from text_start")
    p_ps.add_argument("--handler-bin", help="Raw machine-code handler binary file")
    p_ps.add_argument("--build-id", help="64-hex-char kernel build ID (ZLP3)")
    p_ps.add_argument("--epoch", type=int, default=0, help="Anti-rollback patch epoch (ZLP3)")
    p_ps.add_argument("--advance-epoch", action="store_true", help="Advance floor on enable")
    p_ps.add_argument("--dep", action="append", help="Dependency patch UID (64-hex-char SHA-256)")

    p_vf = sub.add_parser("verify", help="Verify a signed ZLP2/ZLP3 patch image")
    p_vf.add_argument("--pub", required=True, help="Trusted public key file (PEM or SEC1 hex)")
    p_vf.add_argument("--in", dest="image", required=True, help="Input patch image path")
    p_vf.add_argument("--build-id", help="Expected 64-hex-char kernel build ID")
    p_vf.add_argument("--min-epoch", type=int, default=0, help="Minimum required patch epoch")

    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "keygen":
        return cmd_keygen(args)
    if args.cmd == "pack-sign":
        return cmd_pack_sign(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
