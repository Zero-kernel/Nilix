#!/usr/bin/env python3
"""Host-side decryptor for Nilix OS v=2 encrypted kernel crash dumps (ZOS-KDUMP).

Protocol (RFC 7748 X25519 + RFC 5869 HKDF-SHA256 + RFC 8439 ChaCha20-Poly1305):
  - Input block:
      --BEGIN ZOS-KDUMP--
      v=2 enc=x25519-chacha20poly1305 epk=<64-hex> nonce=<24-hex> tag=<32-hex> len=<dec>
      <base64 ciphertext>
      --END ZOS-KDUMP--
  - Key derivation:
      recipient_pub = x25519(recipient_priv, 9)
      shared        = x25519(recipient_priv, epk)
      prk           = HMAC-SHA256(b"nilix-kdump-v2-salt", shared)
      aead_key      = HMAC-SHA256(prk, b"nilix-kdump-v2-aead" || epk || recipient_pub || b"\x01")
  - AAD:
      "v=2 enc=x25519-chacha20poly1305 epk=<64-hex> nonce=<24-hex> len=<dec>"

Pure Python 3 standard library implementation (no external packages required).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import struct
import sys

P = (1 << 255) - 19
A24 = 121665
KDUMP_HKDF_SALT = b"nilix-kdump-v2-salt"
KDUMP_HKDF_INFO_PREFIX = b"nilix-kdump-v2-aead"


def _cswap(swap: int, x2: int, x3: int) -> tuple[int, int]:
    dummy = -swap & (x2 ^ x3)
    return x2 ^ dummy, x3 ^ dummy


def x25519(scalar_bytes: bytes, u_bytes: bytes) -> bytes:
    if len(scalar_bytes) != 32 or len(u_bytes) != 32:
        raise ValueError("X25519 inputs must be 32 bytes")
    k_arr = bytearray(scalar_bytes)
    k_arr[0] &= 248
    k_arr[31] &= 127
    k_arr[31] |= 64
    k = int.from_bytes(k_arr, "little")

    u_arr = bytearray(u_bytes)
    u_arr[31] &= 127
    u = int.from_bytes(u_arr, "little") % P

    x1 = u
    x2, z2 = 1, 0
    x3, z3 = u, 1
    swap = 0
    for t in range(254, -1, -1):
        kt = (k >> t) & 1
        swap ^= kt
        x2, x3 = _cswap(swap, x2, x3)
        z2, z3 = _cswap(swap, z2, z3)
        swap = kt

        a = (x2 + z2) % P
        aa = (a * a) % P
        b = (x2 - z2) % P
        bb = (b * b) % P
        e = (aa - bb) % P
        c = (x3 + z3) % P
        d = (x3 - z3) % P
        da = (d * a) % P
        cb = (c * b) % P
        x3 = pow(da + cb, 2, P)
        z3 = (x1 * pow(da - cb, 2, P)) % P
        x2 = (aa * bb) % P
        z2 = (e * (aa + A24 * e)) % P

    x2, x3 = _cswap(swap, x2, x3)
    z2, z3 = _cswap(swap, z2, z3)
    res = (x2 * pow(z2, P - 2, P)) % P
    return res.to_bytes(32, "little")


def x25519_basepoint(scalar_bytes: bytes) -> bytes:
    return x25519(scalar_bytes, b"\x09" + b"\x00" * 31)


def _rotl32(v: int, c: int) -> int:
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    state = list(
        struct.unpack("<4I", b"expand 32-byte k")
        + struct.unpack("<8I", key)
        + (counter & 0xFFFFFFFF,)
        + struct.unpack("<3I", nonce)
    )
    w = state[:]

    def qr(a: int, b: int, c: int, d: int) -> None:
        w[a] = (w[a] + w[b]) & 0xFFFFFFFF
        w[d] = _rotl32(w[d] ^ w[a], 16)
        w[c] = (w[c] + w[d]) & 0xFFFFFFFF
        w[b] = _rotl32(w[b] ^ w[c], 12)
        w[a] = (w[a] + w[b]) & 0xFFFFFFFF
        w[d] = _rotl32(w[d] ^ w[a], 8)
        w[c] = (w[c] + w[d]) & 0xFFFFFFFF
        w[b] = _rotl32(w[b] ^ w[c], 7)

    for _ in range(10):
        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)

    return struct.pack("<16I", *(((w[i] + state[i]) & 0xFFFFFFFF) for i in range(16)))


def chacha20_xor(key: bytes, counter: int, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    off = 0
    blk = counter
    while off < len(data):
        ks = _chacha20_block(key, blk, nonce)
        chunk = min(64, len(data) - off)
        for i in range(chunk):
            out[off + i] = data[off + i] ^ ks[i]
        off += chunk
        blk = (blk + 1) & 0xFFFFFFFF
    return bytes(out)


def poly1305_mac(otk: bytes, msg: bytes) -> bytes:
    r = int.from_bytes(otk[:16], "little")
    r &= 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(otk[16:32], "little")
    p = (1 << 130) - 5
    acc = 0
    for i in range(0, len(msg), 16):
        block = msg[i : i + 16]
        n = int.from_bytes(block + b"\x01", "little")
        acc = ((acc + n) * r) % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _aead_mac_data(aad: bytes, ciphertext: bytes) -> bytes:
    pad_aad = b"\x00" * ((16 - (len(aad) % 16)) % 16)
    pad_ct = b"\x00" * ((16 - (len(ciphertext) % 16)) % 16)
    return aad + pad_aad + ciphertext + pad_ct + struct.pack("<QQ", len(aad), len(ciphertext))


def chacha20_poly1305_seal(key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> tuple[bytes, bytes]:
    otk = _chacha20_block(key, 0, nonce)[:32]
    ct = chacha20_xor(key, 1, nonce, plaintext)
    tag = poly1305_mac(otk, _aead_mac_data(aad, ct))
    return ct, tag


def chacha20_poly1305_open(key: bytes, nonce: bytes, aad: bytes, ciphertext: bytes, tag: bytes) -> bytes:
    otk = _chacha20_block(key, 0, nonce)[:32]
    expected = poly1305_mac(otk, _aead_mac_data(aad, ciphertext))
    if not hmac.compare_digest(expected, tag):
        raise ValueError("Poly1305 authentication failed (dump corrupted or wrong key)")
    return chacha20_xor(key, 1, nonce, ciphertext)


def derive_kdump_aead_key(shared: bytes, epk: bytes, recipient_pub: bytes) -> bytes:
    prk = hmac.new(KDUMP_HKDF_SALT, shared, hashlib.sha256).digest()
    info = KDUMP_HKDF_INFO_PREFIX + epk + recipient_pub + b"\x01"
    return hmac.new(prk, info, hashlib.sha256).digest()


def decrypt_kdump_block(text: str, recipient_priv: bytes) -> bytes:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    try:
        start = lines.index("--BEGIN ZOS-KDUMP--")
        end = lines.index("--END ZOS-KDUMP--", start + 1)
    except ValueError as exc:
        raise ValueError("missing --BEGIN ZOS-KDUMP-- / --END ZOS-KDUMP-- markers") from exc

    if end <= start + 2:
        raise ValueError("truncated ZOS-KDUMP block")

    fields: dict[str, str] = {}
    for tok in lines[start + 1].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            fields[k] = v

    if fields.get("v") != "2" or fields.get("enc") != "x25519-chacha20poly1305":
        raise ValueError(f"unsupported kdump header: {lines[start + 1]}")

    epk_hex = fields["epk"]
    nonce_hex = fields["nonce"]
    tag_hex = fields["tag"]
    declared_len = int(fields["len"])

    epk = bytes.fromhex(epk_hex)
    nonce = bytes.fromhex(nonce_hex)
    tag = bytes.fromhex(tag_hex)
    if len(epk) != 32 or len(nonce) != 12 or len(tag) != 16:
        raise ValueError("invalid epk/nonce/tag length in kdump header")

    ciphertext = base64.b64decode("".join(lines[start + 2 : end]), validate=True)
    if len(ciphertext) != declared_len:
        raise ValueError(f"ciphertext length {len(ciphertext)} != header len {declared_len}")

    recipient_pub = x25519_basepoint(recipient_priv)
    shared = x25519(recipient_priv, epk)
    if shared == b"\x00" * 32:
        raise ValueError("rejected all-zero X25519 shared secret")

    aead_key = derive_kdump_aead_key(shared, epk, recipient_pub)
    aad = f"v=2 enc=x25519-chacha20poly1305 epk={epk_hex} nonce={nonce_hex} len={declared_len}".encode("ascii")
    return chacha20_poly1305_open(aead_key, nonce, aad, ciphertext, tag)


def format_zkd1(raw: bytes) -> str:
    if len(raw) < 16 + 152 or raw[:4] != b"ZKD1":
        raise ValueError("decrypted payload does not start with ZKD1 magic")
    version, flags, tsc = struct.unpack_from("<HHQ", raw, 4)
    off = 16
    reg_names = [
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
        "rip", "rsp", "rflags", "cr3",
    ]
    regs = struct.unpack_from("<19Q", raw, off)
    off += 19 * 8

    (file_len,) = struct.unpack_from("<H", raw, off)
    off += 2
    panic_file = raw[off : off + file_len].decode("utf-8", errors="replace")
    off += file_len
    panic_line, panic_col = struct.unpack_from("<II", raw, off)
    off += 8

    (msg_len,) = struct.unpack_from("<H", raw, off)
    off += 2
    panic_msg = raw[off : off + msg_len].decode("utf-8", errors="replace")
    off += msg_len

    stack_addr, stack_len = struct.unpack_from("<QH", raw, off)
    off += 10
    stack_bytes = raw[off : off + stack_len]

    out = [
        f"ZKD1 version={version} flags=0x{flags:04x} tsc={tsc}",
        f"Panic location: {panic_file}:{panic_line}:{panic_col}",
        f"Panic message : {panic_msg}",
        "Registers:",
    ]
    for name, val in zip(reg_names, regs):
        out.append(f"  {name:6s} = 0x{val:016x}")
    out.append(f"Stack: addr=0x{stack_addr:016x} len={stack_len} bytes (captured={len(stack_bytes)})")
    return "\n".join(out)


def _self_test() -> None:
    # 1. RFC 7748 Section 6.1 X25519 vector.
    alice_priv = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    bob_priv = bytes.fromhex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
    alice_pub = x25519_basepoint(alice_priv)
    bob_pub = x25519_basepoint(bob_priv)
    assert alice_pub.hex() == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
    assert bob_pub.hex() == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
    assert x25519(alice_priv, bob_pub).hex() == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"

    # 2. RFC 8439 Section 2.8.2 AEAD vector.
    key = bytes.fromhex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
    nonce = bytes.fromhex("070000004041424344454647")
    aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
    pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."
    ct, tag = chacha20_poly1305_seal(key, nonce, aad, pt)
    assert tag.hex() == "1ae10b594f09e26a7e902ecbd0600691"
    assert chacha20_poly1305_open(key, nonce, aad, ct, tag) == pt

    # 3. Full ZOS-KDUMP v=2 roundtrip + 1-byte tamper rejection.
    shared = x25519(alice_priv, bob_pub)
    aead_key = derive_kdump_aead_key(shared, alice_pub, bob_pub)
    payload = b"ZKD1" + struct.pack("<HHQ", 1, 0x08, 999) + b"\x00" * 152
    payload += struct.pack("<H", 6) + b"foo.rs" + struct.pack("<II", 10, 2)
    payload += struct.pack("<H", 4) + b"boom" + struct.pack("<QH", 0, 0)
    aad_v2 = f"v=2 enc=x25519-chacha20poly1305 epk={alice_pub.hex()} nonce={nonce.hex()} len={len(payload)}".encode()
    ct2, tag2 = chacha20_poly1305_seal(aead_key, nonce, aad_v2, payload)
    b64 = base64.b64encode(ct2).decode("ascii")
    block = (
        "--BEGIN ZOS-KDUMP--\n"
        f"v=2 enc=x25519-chacha20poly1305 epk={alice_pub.hex()} nonce={nonce.hex()} tag={tag2.hex()} len={len(payload)}\n"
        f"{b64}\n"
        "--END ZOS-KDUMP--\n"
    )
    recovered = decrypt_kdump_block(block, bob_priv)
    assert recovered == payload
    assert "Panic message : boom" in format_zkd1(recovered)

    # Flip one bit in ciphertext and require authentication failure.
    bad_ct = bytearray(ct2)
    bad_ct[0] ^= 0x01
    bad_block = block.replace(b64, base64.b64encode(bytes(bad_ct)).decode("ascii"))
    try:
        decrypt_kdump_block(bad_block, bob_priv)
    except ValueError:
        pass
    else:
        raise AssertionError("tampered kdump unexpectedly decrypted")

    print("kdump_decrypt self-test: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description="Decrypt Nilix OS v=2 ZOS-KDUMP blocks.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in RFC 7748/8439 and roundtrip tests")
    parser.add_argument("--privkey", help="Recipient X25519 private key (64 hex chars or file path)")
    parser.add_argument("--input", help="Path to serial log containing ZOS-KDUMP block (default: stdin)")
    parser.add_argument("--raw", action="store_true", help="Write raw decrypted ZKD1 binary to stdout")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return 0

    if not args.privkey:
        parser.error("--privkey is required unless --self-test is passed")

    key_text = args.privkey.strip()
    if len(key_text) != 64 or any(c not in "0123456789abcdefABCDEF" for c in key_text):
        with open(key_text, "r", encoding="utf-8") as fh:
            key_text = fh.read().strip()
    recipient_priv = bytes.fromhex(key_text)

    if args.input:
        with open(args.input, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    else:
        text = sys.stdin.read()

    raw = decrypt_kdump_block(text, recipient_priv)
    if args.raw:
        sys.stdout.buffer.write(raw)
    else:
        print(format_zkd1(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
