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
MIN_HMAC_BATCH_CASES = 24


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
        for offset, (key_size, size) in enumerate(batch_specs[:12] if batch_idx == 0 else batch_specs[4:]):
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


def validate_corpus(meta):
    """Enforce the independent corpus coverage contract before/during validation."""
    sha = [m for m in meta if m["kind"] == "sha256"]
    single_hmac = [m for m in meta if m["kind"] == "hmac"]
    batch_hmac = [m for m in meta if m["kind"] == "hmac_batch"]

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

    sha_sizes = {m["size"] for m in sha}
    missing_sha = set(REQUIRED_SHA_BOUNDARIES) - sha_sizes
    if missing_sha:
        raise ValueError(f"missing required SHA-256 message boundaries: {sorted(missing_sha)}")

    sha_chunks = {m["chunk"] for m in sha}
    missing_chunks = set(REQUIRED_CHUNK_SIZES) - sha_chunks
    if missing_chunks:
        raise ValueError(f"missing required SHA-256 chunk sizes: {sorted(missing_chunks)}")

    hmac_keys = {m["key_size"] for m in single_hmac}
    missing_keys = set(REQUIRED_HMAC_KEY_SIZES) - hmac_keys
    if missing_keys:
        raise ValueError(f"missing required HMAC key sizes: {sorted(missing_keys)}")

    hmac_sizes = {m["size"] for m in single_hmac}
    missing_hmac = set(REQUIRED_HMAC_BOUNDARIES) - hmac_sizes
    if missing_hmac:
        raise ValueError(f"missing required HMAC message boundaries: {sorted(missing_hmac)}")

    return len(sha), len(single_hmac), len(batch_hmac)


def parse_and_verify(expected, meta, stdout, stderr):
    """Compare probe digests and validate SHA-256, HMAC, and timing evidence."""
    sha_expected, hmac_expected, batch_expected = validate_corpus(meta)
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
            if total != sha_expected or eligible <= 0 or hw not in (0, eligible):
                raise ValueError(f"inconsistent SHA256 execution evidence: {line!r}")
            sha_evidence = {
                "cases": total,
                "hardware_eligible_cases": eligible,
                "hardware_cases": hw,
            }
        elif line.startswith("HMAC "):
            parts = line.split()
            if len(parts) != 5 or hmac_evidence is not None:
                raise ValueError(f"invalid HMAC execution evidence: {line!r}")
            total, hw, batch_total, batch_hw = map(int, parts[1:])
            if total != hmac_expected or batch_total != batch_expected:
                raise ValueError(f"HMAC case count mismatch: {line!r}")
            if hw not in (0, total) or batch_hw not in (0, batch_total):
                raise ValueError(f"inconsistent HMAC hardware execution: {line!r}")
            if (hw > 0) != (batch_hw > 0):
                raise ValueError(f"single vs batch HMAC hardware mismatch: {line!r}")
            hmac_evidence = {
                "cases": total,
                "software_fallback_cases": total,
                "hardware_batch_cases": hw,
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
        report["rustc"] = subprocess.check_output(["rustc", "-Vv"], text=True)
        cpu = Path("/proc/cpuinfo")
        report["cpuinfo"] = (
            cpu.read_text().split("\n\n")[0] if cpu.exists() else platform.processor()
        )
        stdin_lines, expected, meta = build_cases()
        validate_corpus(meta)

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
                expected, meta, result.stdout, result.stderr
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
        stderr_tail = (error.stderr or "")[-2000:]
        stdout_tail = (error.stdout or "")[-2000:]
        report["error"] = f"subprocess failed (exit {error.returncode}): {error.cmd}"
        if stderr_tail:
            report["stderr_tail"] = stderr_tail
            print(stderr_tail, file=sys.stderr)
        if stdout_tail:
            report["stdout_tail"] = stdout_tail
        raise
    except subprocess.TimeoutExpired as error:
        report["error"] = f"subprocess timed out after {error.timeout}s: {error.cmd}"
        if error.stderr:
            stderr_tail = (
                error.stderr.decode(errors="replace")
                if isinstance(error.stderr, bytes)
                else error.stderr
            )[-2000:]
            report["stderr_tail"] = stderr_tail
            print(stderr_tail, file=sys.stderr)
        raise
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _write_json_atomic(args.output, report)


if __name__ == "__main__":
    main()
