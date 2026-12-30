#!/usr/bin/env python3
"""Independent SHA-256/HMAC-SHA256 oracle and same-build hosted timing evidence.

No network dependencies, no cross-runner regression threshold, no claim of
constant-time proof or guest SIMD/interrupt coverage.
"""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_SHA_BOUNDARIES = (
    0, 1, 16, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 4095, 4096, 4097, 16384,
)
REQUIRED_CHUNK_SIZES = (1, 31, 64, 127, 4096, 32768)
REQUIRED_HMAC_KEY_SIZES = (0, 1, 32, 63, 64, 65, 128)
REQUIRED_HMAC_BOUNDARIES = (
    *REQUIRED_SHA_BOUNDARIES, 175, 176, 183, 184, 247, 248, 255, 256,
)
REQUIRED_BENCH_SIZES = (0, 16, 55, 56, 64, 128, 1024, 16384)
BENCH_SAMPLES = 9
BENCH_ITERATIONS = 1000
MIN_SHA256_CASES = 486
MIN_HMAC_SINGLE_CASES = 623
MIN_HMAC_BATCH_SESSIONS = 2
MIN_HMAC_BATCH_ITEMS_PER_SESSION = 12
MIN_HMAC_BATCH_CASES = 24


def streaming_hw_eligible(total_len, chunk):
    """Independently compute whether Sha256::update_report_hw hits the 128B SHA-NI path."""
    if not isinstance(total_len, int) or isinstance(total_len, bool) or total_len < 0:
        raise ValueError(f"invalid SHA-256 total_len: {total_len!r}")
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk <= 0:
        raise ValueError(f"invalid SHA-256 chunk size: {chunk!r}")
    remaining = total_len
    buf_len = 0
    while remaining > 0:
        part = min(remaining, chunk)
        remaining -= part
        if buf_len != 0:
            take = min(64 - buf_len, part)
            buf_len += take
            part -= take
            if buf_len == 64:
                buf_len = 0
        full_len = part & ~63
        if full_len >= 128:
            return True
        buf_len += part - full_len
    return False


def build_cases():
    """Build deterministic SHA-256, single-HMAC, and reused-scratch batch-HMAC cases."""
    rng = random.Random(0x5eed)
    lengths = list(REQUIRED_SHA_BOUNDARIES) + [rng.randrange(16385) for _ in range(64)]

    stdin_lines = []
    expected = []
    meta = []

    for size in lengths:
        data = bytes(rng.randrange(256) for _ in range(size))
        digest = hashlib.sha256(data).hexdigest()
        for chunk in REQUIRED_CHUNK_SIZES:
            stdin_lines.append(f"{chunk} {data.hex()}")
            expected.append(digest)
            meta.append({"kind": "sha256", "size": size, "chunk": chunk})

    for key_size in REQUIRED_HMAC_KEY_SIZES:
        key = bytes(rng.randrange(256) for _ in range(key_size))
        for size in lengths + [175, 176, 183, 184, 247, 248, 255, 256]:
            data = bytes(rng.randrange(256) for _ in range(size))
            stdin_lines.append(f"hmac {key.hex() or '-'} {data.hex() or '-'}")
            expected.append(hmac.new(key, data, hashlib.sha256).hexdigest())
            meta.append({"kind": "hmac", "key_size": key_size, "size": size})

    # Reused-scratch batch sessions across varying key lengths and fast-path cutoffs.
    batch_specs = [
        (0, 0), (1, 1), (32, 55), (32, 56), (63, 64), (64, 128),
        (65, 175), (65, 176), (128, 183), (128, 184), (32, 247), (32, 248),
        (64, 255), (64, 256), (128, 512), (0, 4096),
    ]
    for batch_idx in range(2):
        entries = []
        slice_specs = batch_specs[:12] if batch_idx == 0 else batch_specs[4:]
        for offset, (key_size, size) in enumerate(slice_specs):
            key = bytes(rng.randrange(256) for _ in range(key_size))
            data = bytes(rng.randrange(256) for _ in range(size))
            entries.append(f"{key.hex() or '-'} {data.hex() or '-'}")
            expected.append(hmac.new(key, data, hashlib.sha256).hexdigest())
            meta.append({
                "kind": "hmac_batch",
                "batch": batch_idx,
                "offset": offset,
                "key_size": key_size,
                "size": size,
            })
        stdin_lines.append("hmac_batch " + " | ".join(entries))

    return stdin_lines, expected, meta


def _decoded_hex_len(token):
    if token == "-":
        return 0
    if len(token) % 2 != 0:
        raise ValueError(f"odd-length hex payload: {len(token)}")
    bytes.fromhex(token)
    return len(token) // 2


def validate_serialized_stream(stdin_lines, meta):
    """Verify the actual serialized probe input matches meta 1-to-1 before execution."""
    reconstructed = []
    batch_idx = 0
    for line_no, line in enumerate(stdin_lines):
        fields = line.split()
        if not fields:
            raise ValueError(f"empty serialized probe input at line {line_no}")
        first = fields[0]
        if first == "hmac":
            if len(fields) != 3:
                raise ValueError(f"malformed hmac line {line_no}")
            reconstructed.append({
                "kind": "hmac",
                "key_size": _decoded_hex_len(fields[1]),
                "size": _decoded_hex_len(fields[2]),
            })
        elif first == "hmac_batch":
            rest = line.removeprefix("hmac_batch ")
            entries = rest.split("|")
            if len(entries) < MIN_HMAC_BATCH_ITEMS_PER_SESSION:
                raise ValueError(
                    f"serialized hmac_batch line {line_no} has {len(entries)} < {MIN_HMAC_BATCH_ITEMS_PER_SESSION} entries"
                )
            for offset, entry in enumerate(entries):
                parts = entry.split()
                if len(parts) != 2:
                    raise ValueError(f"malformed hmac_batch entry at line {line_no} offset {offset}")
                reconstructed.append({
                    "kind": "hmac_batch",
                    "batch": batch_idx,
                    "offset": offset,
                    "key_size": _decoded_hex_len(parts[0]),
                    "size": _decoded_hex_len(parts[1]),
                })
            batch_idx += 1
        else:
            if len(fields) not in (1, 2):
                raise ValueError(f"malformed sha256 line {line_no}")
            chunk = int(first)
            if chunk <= 0:
                raise ValueError(f"nonpositive serialized chunk size at line {line_no}: {chunk}")
            hex_data = fields[1] if len(fields) == 2 else ""
            size = _decoded_hex_len("-" if not hex_data else hex_data)
            reconstructed.append({"kind": "sha256", "size": size, "chunk": chunk})

    if reconstructed != meta:
        raise ValueError(
            f"serialized probe input diverges from corpus metadata "
            f"(stream={len(reconstructed)}, meta={len(meta)})"
        )
    return validate_corpus(reconstructed)


def validate_corpus(meta):
    """Enforce the independent corpus coverage contract (counts, pairs, and multi-message batches)."""
    sha = [m for m in meta if m["kind"] == "sha256"]
    single_hmac = [m for m in meta if m["kind"] == "hmac"]
    batch_hmac = [m for m in meta if m["kind"] == "hmac_batch"]

    if len(sha) + len(single_hmac) + len(batch_hmac) != len(meta):
        raise ValueError("unknown case kind in crypto corpus")
    for item in sha:
        if not isinstance(item.get("size"), int) or item["size"] < 0:
            raise ValueError(f"invalid SHA-256 size in corpus: {item!r}")
        if not isinstance(item.get("chunk"), int) or item["chunk"] <= 0:
            raise ValueError(f"invalid SHA-256 chunk size in corpus: {item!r}")
    for item in single_hmac + batch_hmac:
        if not isinstance(item.get("key_size"), int) or item["key_size"] < 0:
            raise ValueError(f"invalid HMAC key_size in corpus: {item!r}")
        if not isinstance(item.get("size"), int) or item["size"] < 0:
            raise ValueError(f"invalid HMAC size in corpus: {item!r}")
    if len(sha) < MIN_SHA256_CASES:
        raise ValueError(f"insufficient SHA-256 corpus: {len(sha)} < {MIN_SHA256_CASES}")
    if len(single_hmac) < MIN_HMAC_SINGLE_CASES:
        raise ValueError(
            f"insufficient HMAC corpus: {len(single_hmac)} < {MIN_HMAC_SINGLE_CASES}"
        )
    if len(batch_hmac) < MIN_HMAC_BATCH_CASES:
        raise ValueError(
            f"insufficient reused-scratch HMAC batch corpus: {len(batch_hmac)} < {MIN_HMAC_BATCH_CASES}"
        )

    # Require every (message_boundary, chunk_size) combination for streaming SHA-256.
    sha_pairs = {(m["size"], m["chunk"]) for m in sha}
    missing_sha_pairs = [
        (size, chunk)
        for size in REQUIRED_SHA_BOUNDARIES
        for chunk in REQUIRED_CHUNK_SIZES
        if (size, chunk) not in sha_pairs
    ]
    if missing_sha_pairs:
        raise ValueError(f"missing required SHA-256 (size, chunk) pairs: {missing_sha_pairs[:5]}")

    # Require every (key_size, message_boundary) combination for single HMAC.
    hmac_pairs = {(m["key_size"], m["size"]) for m in single_hmac}
    missing_hmac_pairs = [
        (key_size, size)
        for key_size in REQUIRED_HMAC_KEY_SIZES
        for size in REQUIRED_HMAC_BOUNDARIES
        if (key_size, size) not in hmac_pairs
    ]
    if missing_hmac_pairs:
        raise ValueError(f"missing required HMAC (key_size, size) pairs: {missing_hmac_pairs[:5]}")

    # Require multiple genuine multi-message batch sessions with contiguous offsets
    # and distinct key/message classes (reject singleton batches).
    batches = {}
    for item in batch_hmac:
        batches.setdefault(item["batch"], []).append(item)
    if len(batches) < MIN_HMAC_BATCH_SESSIONS:
        raise ValueError(
            f"insufficient HMAC batch sessions: {len(batches)} < {MIN_HMAC_BATCH_SESSIONS}"
        )
    for batch_id, items in batches.items():
        if len(items) < MIN_HMAC_BATCH_ITEMS_PER_SESSION:
            raise ValueError(
                f"HMAC batch session {batch_id} has too few messages ({len(items)} < {MIN_HMAC_BATCH_ITEMS_PER_SESSION})"
            )
        offsets = [item["offset"] for item in items]
        if offsets != list(range(len(items))):
            raise ValueError(f"HMAC batch session {batch_id} offsets are not contiguous 0..n-1")
        if len({item["key_size"] for item in items}) < 2 or len({item["size"] for item in items}) < 2:
            raise ValueError(f"HMAC batch session {batch_id} lacks distinct key/message sizes")
    batch_sizes = {item["size"] for item in batch_hmac}
    if not {247, 248} <= batch_sizes:
        raise ValueError("HMAC batch sessions must cover the 247/248-byte fast-path cutoff")

    expected_sha_eligible = sum(
        1 for m in sha if streaming_hw_eligible(m["size"], m["chunk"])
    )
    if expected_sha_eligible <= 0 or expected_sha_eligible > len(sha):
        raise ValueError(f"invalid derived SHA-256 hardware eligibility: {expected_sha_eligible}")
    return len(sha), expected_sha_eligible, len(single_hmac), len(batches), len(batch_hmac)


def parse_and_verify(expected, meta, stdout, stderr, stdin_lines=None):
    """Compare probe digests and validate SHA-256, HMAC, and timing evidence."""
    if stdin_lines is not None:
        (
            sha_expected,
            sha_eligible_expected,
            hmac_expected,
            batch_sessions_expected,
            batch_expected,
        ) = validate_serialized_stream(stdin_lines, meta)
    else:
        (
            sha_expected,
            sha_eligible_expected,
            hmac_expected,
            batch_sessions_expected,
            batch_expected,
        ) = validate_corpus(meta)
    if len(expected) != len(meta):
        raise ValueError(
            f"expected/meta cardinality mismatch: expected={len(expected)}, meta={len(meta)}"
        )
    observed = stdout.splitlines()
    if len(observed) != len(expected):
        raise ValueError(
            f"digest count mismatch: expected {len(expected)}, got {len(observed)}"
        )
    for index, (got, want, info) in enumerate(zip(observed, expected, meta)):
        if got != want:
            raise ValueError(
                f"oracle mismatch at case {index} ({info}): expected {want}, got {got}"
            )

    sha_evidence = None
    hmac_evidence = None
    timings = {}

    for line in stderr.splitlines():
        if line.startswith("SHA256 "):
            parts = line.split()
            if len(parts) != 4 or sha_evidence is not None:
                raise ValueError(f"invalid SHA256 execution evidence: {line!r}")
            total, hw, eligible = map(int, parts[1:])
            if (
                total != sha_expected
                or eligible != sha_eligible_expected
                or not 0 <= hw <= eligible <= total
                or hw not in (0, eligible)
            ):
                raise ValueError(f"inconsistent SHA256 execution evidence: {line!r}")
            sha_evidence = {
                "cases": total,
                "hardware_eligible_cases": eligible,
                "hardware_cases": hw,
            }
        elif line.startswith("HMAC "):
            parts = line.split()
            if len(parts) != 6 or hmac_evidence is not None:
                raise ValueError(f"invalid HMAC execution evidence: {line!r}")
            total, hw, sessions, batch_total, batch_hw = map(int, parts[1:])
            if (
                total != hmac_expected
                or sessions != batch_sessions_expected
                or batch_total != batch_expected
            ):
                raise ValueError(f"HMAC case/session count mismatch: {line!r}")
            if hw not in (0, total) or batch_hw not in (0, batch_total):
                raise ValueError(f"inconsistent HMAC hardware execution: {line!r}")
            if (hw > 0) != (batch_hw > 0):
                raise ValueError(f"single vs batch HMAC hardware mismatch: {line!r}")
            hmac_evidence = {
                "cases": total,
                "software_fallback_cases": total,
                "hardware_batch_cases": hw,
                "reused_scratch_batch_sessions": sessions,
                "reused_scratch_batch_cases": batch_total,
                "reused_scratch_hardware_cases": batch_hw,
            }
        elif line.startswith("BENCH "):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"malformed timing evidence: {line!r}")
            _, size, median_str, samples_str = parts
            median = int(median_str)
            samples = [int(item) for item in samples_str.split(",")]
            if (
                size in timings
                or median <= 0
                or len(samples) != BENCH_SAMPLES
                or any(s <= 0 for s in samples)
                or samples != sorted(samples)
                or samples[BENCH_SAMPLES // 2] != median
            ):
                raise ValueError(f"invalid timing evidence: {line!r}")
            timings[size] = {
                "median_ns_per_digest": median,
                "samples_ns_per_digest": samples,
                "samples": BENCH_SAMPLES,
                "iterations": BENCH_ITERATIONS,
            }

    if sha_evidence is None:
        raise ValueError("missing SHA256 execution evidence")
    if hmac_evidence is None:
        raise ValueError("missing HMAC execution evidence")
    if (sha_evidence["hardware_cases"] > 0) != (hmac_evidence["hardware_batch_cases"] > 0):
        raise ValueError("SHA-256 and HMAC hardware execution indicators disagree")
    if set(timings) != set(map(str, REQUIRED_BENCH_SIZES)):
        raise ValueError("missing timing evidence")
    return sha_evidence, hmac_evidence, timings


def _tail(stream, limit=2000):
    if not stream:
        return ""
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")[-limit:]
    return stream[-limit:]


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "failed",
        "algorithm": "SHA-256/HMAC-SHA256",
        "compiler_flags": ["--edition=2021", "-O"],
        "host": platform.platform(),
        "oracle": "Python hashlib.sha256 and hmac",
        "cases": 0,
        "scope": "hosted correctness and timings; no constant-time or guest SIMD claim",
    }
    try:
        report["source_sha256"] = {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in [
                "kernel/crypto/lib.rs",
                "tools/crypto_validation/probe.rs",
                "scripts/tools/crypto_validation.py",
            ]
        }
        rustc_ver = subprocess.run(
            ["rustc", "-Vv"], check=True, capture_output=True, text=True, timeout=30
        )
        report["rustc"] = rustc_ver.stdout
        cpu = Path("/proc/cpuinfo")
        report["cpuinfo"] = (
            cpu.read_text().split("\n\n")[0] if cpu.exists() else platform.processor()
        )
        stdin_lines, expected, meta = build_cases()
        validate_serialized_stream(stdin_lines, meta)

        with tempfile.TemporaryDirectory(prefix="nilix-crypto-") as tmp_dir:
            tmp = Path(tmp_dir)
            lib = tmp / "libcrypto.rlib"
            binary = tmp / "probe"
            for command in [
                [
                    "rustc", "--edition=2021", "-O", "--crate-name", "crypto",
                    "--crate-type", "rlib", str(ROOT / "kernel/crypto/lib.rs"),
                    "-o", str(lib),
                ],
                [
                    "rustc", "--edition=2021", "-O",
                    str(ROOT / "tools/crypto_validation/probe.rs"),
                    "--extern", f"crypto={lib}", "-o", str(binary),
                ],
            ]:
                subprocess.run(
                    command, check=True, timeout=120, text=True, capture_output=True
                )
            result = subprocess.run(
                [str(binary)],
                input="\n".join(stdin_lines) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=120,
                env={**os.environ, "NILIX_CRYPTO_BENCH": "1"},
            )
            sha_evidence, hmac_evidence, timings = parse_and_verify(
                expected, meta, result.stdout, result.stderr, stdin_lines=stdin_lines
            )

        # Mark passed only after the TemporaryDirectory context exits cleanly.
        report.update(
            status="passed",
            cases=len(expected),
            sha256_cases=sha_evidence["cases"],
            sha256=sha_evidence,
            hmac=hmac_evidence,
            timings=timings,
        )
    except subprocess.CalledProcessError as error:
        stderr_tail = _tail(error.stderr)
        stdout_tail = _tail(error.stdout)
        report["error"] = f"subprocess failed (exit {error.returncode}): {error.cmd}"
        if stderr_tail:
            report["stderr_tail"] = stderr_tail
            print(stderr_tail, file=sys.stderr)
        if stdout_tail:
            report["stdout_tail"] = stdout_tail
        raise
    except subprocess.TimeoutExpired as error:
        stderr_tail = _tail(error.stderr)
        stdout_tail = _tail(error.stdout)
        report["error"] = f"subprocess timed out after {error.timeout}s: {error.cmd}"
        if stderr_tail:
            report["stderr_tail"] = stderr_tail
            print(stderr_tail, file=sys.stderr)
        if stdout_tail:
            report["stdout_tail"] = stdout_tail
        raise
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _write_json_atomic(args.output, report)


if __name__ == "__main__":
    main()
