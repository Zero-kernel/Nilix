#!/usr/bin/env python3
"""Require real process/guest evidence from the cargo-fuzz QEMU adapter."""

import argparse
import ctypes
import errno
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import tempfile
import threading
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gitlink_paths(root):
    stage = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).decode()
    links = set()
    for entry in stage.split("\0"):
        if not entry or "\t" not in entry:
            continue
        meta, path = entry.split("\t", 1)
        if meta.startswith("160000 "):
            links.add(path)
    return links


def list_source_files(root, include_untracked=True):
    gitlinks = gitlink_paths(root)
    cmd = ["git", "ls-files", "-z"]
    if include_untracked:
        cmd.extend(["--cached", "--others", "--exclude-standard"])
    paths = subprocess.check_output(cmd, cwd=root).decode().split("\0")
    files = []
    for name in paths:
        if not name:
            continue
        candidate = root / name
        if name in gitlinks:
            if not candidate.is_symlink() and candidate.is_dir() and (candidate / ".git").exists():
                for sub in list_source_files(candidate, include_untracked=include_untracked):
                    files.append(f"{name}/{sub}")
        elif not candidate.is_symlink() and candidate.is_file():
            files.append(name)
    return files


def source_identity(root, manifest, revision):
    if manifest:
        entries = manifest.read_text().splitlines()
        for entry in entries:
            digest, name = entry.split("  ", 1)
            path = (root / name).resolve()
            if not path.is_relative_to(root) or sha256(path) != digest:
                raise RuntimeError(f"source manifest mismatch: {name}")
        return {"revision": revision, "input_manifest_sha256": sha256(manifest)}
    top = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=root, text=True
    ).strip()
    if Path(top).resolve() != root:
        raise RuntimeError("snapshot requires --input-manifest and --revision")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    paths = list_source_files(root, include_untracked=True)
    return {
        "revision": revision,
        "files": {name: sha256(root / name) for name in paths},
    }


def linux_reference():
    """Run the same small semantic contract on the Linux host.

    PIDs differ between kernels; compare stability/success, not numeric identity.
    uname field contents and general syscall behavior are outside this contract.
    """
    uname = os.uname()
    if uname.sysname != "Linux" or not uname.release:
        raise RuntimeError("syscall reference requires a Linux host")
    first, second = os.getpid(), os.getpid()
    if first <= 0 or first != second:
        raise RuntimeError("Linux getpid reference failed")
    # Run uname in the same position as the guest sequence and verify non-empty release.
    uname_check = os.uname()
    if uname_check.sysname != "Linux" or not uname_check.release:
        raise RuntimeError("Linux uname reference failed")
    # libc getcwd wraps the host syscall; record ERANGE and returned byte length.
    # Host and guest CWD differ, so validate exact host CWD length on Linux and
    # retain raw lengths alongside the normalized recovery contract.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getcwd.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.getcwd.restype = ctypes.c_void_p
    expected_host_len = len(os.fsencode(os.getcwd())) + 1
    values = []
    for capacity in (1, 4096, 1, 4096):
        buf = ctypes.create_string_buffer(capacity)
        ctypes.set_errno(0)
        result = libc.getcwd(buf, capacity)
        values.append(len(buf.value) + 1 if result else -ctypes.get_errno())
    recovery = normalize_getcwd(values, expected_len=expected_host_len)
    os.sched_yield()  # raises on failure
    return {
        "getpid": [1, 1],
        "uname": [0],
        "getcwd_recovery": recovery,
        "getcwd_recovery_raw": values,
        "sched_yield": [0],
    }


def normalize_getcwd(values, expected_len=None):
    if (len(values) != 4 or values[0] != -errno.ERANGE or values[2] != -errno.ERANGE
            or not 2 <= values[1] <= 4096 or values[1] != values[3]):
        raise RuntimeError("getcwd must recover twice after ERANGE with stable bounded length")
    if expected_len is not None and values[1] != expected_len:
        raise RuntimeError(
            f"getcwd returned unexpected byte length {values[1]} (expected {expected_len})"
        )
    return [-errno.ERANGE, 1, -errno.ERANGE, 1]


EXPECTED_SEEDS = (
    ("getpid", "SEED"),
    ("uname", "SEED"),
    ("getcwd_recovery", "WORKFLOW"),
    ("sched_yield", "ZERO-SMOKE"),
)

EXPECTED_PROGRAMS = {
    "getpid": {
        "syscalls": [
            {"number": 39, "args": []},
            {"number": 39, "args": []},
        ]
    },
    "uname": {
        "syscalls": [
            {"number": 63, "args": [{"Output": {"capacity": 390}}]},
        ]
    },
    "getcwd_recovery": {
        "syscalls": [
            {
                "number": 79,
                "args": [{"Output": {"capacity": cap}}, {"Immediate": cap}],
            }
            for cap in (1, 4096, 1, 4096)
        ]
    },
    "sched_yield": {
        "syscalls": [
            {"number": 24, "args": []},
        ]
    },
}


MAX_KCOV_SLOTS = 4096 * 8  # 4 KiB KCOV bitmap = 32,768 distinct slot bits
MAX_ADAPTER_TIMEOUT = 86400  # 24 hours practical upper bound
PROGRAM_MAGIC = b"NLSYZPG\x00"
RESULT_MAGIC = b"NLSYZRS\x00"
PROTOCOL_VERSION = 2
PROGRAM_HEADER_SIZE = 128
RESULT_HEADER_SIZE = 128
CALL_HEADER_SIZE = 16
ARG_HEADER_SIZE = 24
MAX_PROGRAM_SIZE = 256 * 1024
MAX_PROGRAM_SYSCALLS = 100
MAX_SYSCALL_ARGS = 6
MAX_BUFFER_CAPACITY = 4096
KCOV_BITMAP_SIZE = 4096
RESULT_TAG_SIZE = 32
PROGRAM_DIGEST_OFFSET = 88
PROGRAM_DIGEST_END = 120
PROGRAM_DOMAIN = b"NILIX-SYZ-PROGRAM-V2"
RESULT_DOMAIN = b"NILIX-SYZ-RESULT-V2"
CANONICAL_UINT = r"(?:0|[1-9][0-9]*)"
IDENTITY_RE = r"seq=[0-9a-f]{16} run=[0-9a-f]{32} program=[0-9a-f]{64}"


def _strict_json_equal(left, right):
    """Recursive JSON equality that rejects bool/int and float/int cross-type matches."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(_strict_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_strict_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def load_json_strict(text):
    """Parse JSON while rejecting duplicate keys at every object level."""
    def reject_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise RuntimeError(f"duplicate JSON key in receipt: {key!r}")
            obj[key] = value
        return obj

    return json.loads(text, object_pairs_hook=reject_duplicates)


def parse_adapter_stream(output):
    """Parse launches, per-seed markers, and final completion as one ordered event stream.

    The sequential executor must emit each seed's `NILIX_SYZ_QEMU_STARTED`
    immediately before its corresponding `QEMU-FUZZ-{SEED,WORKFLOW,ZERO-SMOKE}`
    marker in EXPECTED_SEEDS order, followed by a single `QEMU-FUZZ-SMOKE PASS`.
    """
    normalized = output.replace("\r\n", "\n")
    if "\r" in normalized:
        raise RuntimeError("adapter output contains bare CR character")
    stream_re = re.compile(r"^(?:NILIX_SYZ_QEMU_\S*.*|QEMU-FUZZ-\S*.*)$", re.M)
    launched = []
    adapter_occupancy = {}
    pair_index = 0
    awaiting_marker = False
    smoke_seen = False

    for match in stream_re.finditer(normalized):
        line = match.group(0)
        if smoke_seen:
            raise RuntimeError(f"unexpected adapter event after completion: {line}")

        if line.startswith("NILIX_SYZ_QEMU_"):
            launch_match = re.fullmatch(r"NILIX_SYZ_QEMU_STARTED pid=([1-9][0-9]*) artifacts=(.+)", line)
            if not launch_match:
                raise RuntimeError(f"malformed QEMU launch record: {line}")
            if awaiting_marker or pair_index >= len(EXPECTED_SEEDS):
                raise RuntimeError(f"unexpected or out-of-order QEMU launch record: {line}")
            launched.append(launch_match.groups())
            awaiting_marker = True
            continue

        if line.startswith("QEMU-FUZZ-SMOKE"):
            if line != f"QEMU-FUZZ-SMOKE PASS seeds={len(EXPECTED_SEEDS)}":
                raise RuntimeError(f"malformed or conflicting adapter completion: {line}")
            if awaiting_marker or pair_index != len(EXPECTED_SEEDS):
                raise RuntimeError("adapter completion preceded seed launches or markers")
            smoke_seen = True
            continue

        parsed_match = re.fullmatch(
            rf"QEMU-FUZZ-(SEED|WORKFLOW|ZERO-SMOKE) PASS name=([A-Za-z0-9_]+) occupied=({CANONICAL_UINT})",
            line,
        )
        if not parsed_match:
            raise RuntimeError(f"malformed or unknown adapter marker: {line}")
        if not awaiting_marker or pair_index >= len(EXPECTED_SEEDS):
            raise RuntimeError(f"seed marker without preceding launch: {line}")
        kind, name, occupied_text = parsed_match.groups()
        expected_name, expected_kind = EXPECTED_SEEDS[pair_index]
        if name != expected_name or kind != expected_kind:
            raise RuntimeError(
                f"out-of-order or mismatched adapter marker: got {kind}/{name}, "
                f"expected {expected_kind}/{expected_name}"
            )
        occupied = int(occupied_text)
        if occupied > MAX_KCOV_SLOTS:
            raise RuntimeError(
                f"adapter occupancy {occupied} exceeds KCOV bitmap capacity {MAX_KCOV_SLOTS} for {name}"
            )
        if expected_kind == "SEED" and occupied <= 0:
            raise RuntimeError(f"missing nonempty authenticated coverage for {name}")
        if expected_kind == "ZERO-SMOKE" and occupied != 0:
            raise RuntimeError(f"expected zero authenticated coverage for {name}")
        adapter_occupancy[name] = occupied
        awaiting_marker = False
        pair_index += 1

    if not smoke_seen or awaiting_marker or pair_index != len(EXPECTED_SEEDS):
        raise RuntimeError("missing or incomplete sequential adapter launch/marker/completion stream")
    return launched, adapter_occupancy


def _decode_program_payload(raw, syscall_count, path):
    """Decode canonical V2 syscall records from `syz-program.host.bin` into JSON-equivalent shape."""
    cursor = PROGRAM_HEADER_SIZE
    syscalls = []
    for _ in range(syscall_count):
        if cursor + CALL_HEADER_SIZE > len(raw):
            raise RuntimeError(f"truncated syscall record header in program binary: {path}")
        number, record_len, arg_count, flags, reserved = struct.unpack_from("<IIHHI", raw, cursor)
        if (
            record_len < CALL_HEADER_SIZE
            or record_len % 8 != 0
            or arg_count > MAX_SYSCALL_ARGS
            or flags != 0
            or reserved != 0
            or cursor + record_len > len(raw)
        ):
            raise RuntimeError(f"non-canonical syscall record header in program binary: {path}")
        record_end = cursor + record_len
        local = cursor + CALL_HEADER_SIZE
        args = []
        for _ in range(arg_count):
            if local + ARG_HEADER_SIZE > record_end:
                raise RuntimeError(f"truncated argument header in program binary: {path}")
            kind, r_u8, r_u16, data_len, capacity, r_u32, value = struct.unpack_from(
                "<BBHIIIQ", raw, local
            )
            if r_u8 != 0 or r_u16 != 0 or r_u32 != 0 or capacity > MAX_BUFFER_CAPACITY:
                raise RuntimeError(f"non-canonical argument header in program binary: {path}")
            data_start = local + ARG_HEADER_SIZE
            data_end = data_start + data_len
            if data_end > record_end:
                raise RuntimeError(f"truncated argument data in program binary: {path}")
            data = raw[data_start:data_end]
            if kind == 0 and data_len == 0 and capacity == 0:
                arg = {"Immediate": value}
            elif kind == 1 and data_len == 0 and capacity == 0 and value == 0:
                arg = "Null"
            elif kind == 2 and data_len > 0 and data_len == capacity and value == 0:
                arg = {"Buffer": list(data)}
            elif kind == 3 and data_len == 0 and capacity > 0 and value == 0:
                arg = {"Output": {"capacity": capacity}}
            elif kind == 4 and 0 < data_len <= capacity and value == 0:
                arg = {"InOut": {"data": list(data), "capacity": capacity}}
            else:
                raise RuntimeError(f"non-canonical argument encoding in program binary: {path}")
            aligned_end = (data_end + 7) & ~7
            if aligned_end > record_end or raw[data_end:aligned_end] != b"\x00" * (aligned_end - data_end):
                raise RuntimeError(f"non-canonical argument padding in program binary: {path}")
            args.append(arg)
            local = aligned_end
        if local != record_end:
            raise RuntimeError(f"trailing bytes inside syscall record in program binary: {path}")
        syscalls.append({"number": number, "args": args})
        cursor = record_end
    if cursor != len(raw):
        raise RuntimeError(f"trailing bytes after syscall records in program binary: {path}")
    return {"syscalls": syscalls}


def _validate_program_binary(path, receipt, expected_program):
    """Validate retained V2 program binary, payload syscalls, and SHA-256 digest; return 32-byte auth key."""
    if not path.is_file():
        raise RuntimeError(f"missing retained program binary artifact: {path.parent}")
    raw = path.read_bytes()
    syscall_count = len(expected_program["syscalls"])
    if len(raw) < PROGRAM_HEADER_SIZE or len(raw) > MAX_PROGRAM_SIZE:
        raise RuntimeError(
            f"program binary length {len(raw)} outside {PROGRAM_HEADER_SIZE}..={MAX_PROGRAM_SIZE}: {path}"
        )
    if raw[:8] != PROGRAM_MAGIC:
        raise RuntimeError(f"invalid program binary magic: {path}")
    version, header_len = struct.unpack_from("<HH", raw, 8)
    total_len, flags, bin_syscalls, kcov_len, reserved0 = struct.unpack_from("<5I", raw, 12)
    if (
        version != PROTOCOL_VERSION
        or header_len != PROGRAM_HEADER_SIZE
        or total_len != len(raw)
        or flags != 0
        or reserved0 != 0
        or raw[120:128] != b"\x00" * 8
        or not (1 <= bin_syscalls <= MAX_PROGRAM_SYSCALLS)
        or bin_syscalls != syscall_count
        or kcov_len != KCOV_BITMAP_SIZE
    ):
        raise RuntimeError(f"non-canonical program binary header: {path}")
    bin_seq = struct.unpack_from("<Q", raw, 32)[0]
    expected_digest = hashlib.sha256(
        PROGRAM_DOMAIN + raw[:PROGRAM_DIGEST_OFFSET] + (b"\x00" * 32) + raw[PROGRAM_DIGEST_END:]
    ).digest()
    if (
        bin_seq != int(receipt["sequence"], 16)
        or raw[40:56] != bytes.fromhex(receipt["run"])
        or raw[PROGRAM_DIGEST_OFFSET:PROGRAM_DIGEST_END] != expected_digest
        or not hmac.compare_digest(expected_digest, bytes.fromhex(receipt["program"]))
    ):
        raise RuntimeError(f"program binary identity or digest mismatch: {path}")
    decoded_program = _decode_program_payload(raw, syscall_count, path)
    if not _strict_json_equal(decoded_program, expected_program):
        raise RuntimeError(f"program binary syscall payload mismatch: {path}")
    return raw[56:88]


def _validate_result_binary(path, receipt, values, serial_slots, serial_tag_hex, auth_key):
    if not path.is_file():
        raise RuntimeError(f"missing authenticated result artifact: {path.parent}")
    raw = path.read_bytes()
    syscall_count = len(values)
    expected_bitmap_offset = RESULT_HEADER_SIZE + syscall_count * 8
    expected_tag_offset = expected_bitmap_offset + KCOV_BITMAP_SIZE
    expected_total = expected_tag_offset + RESULT_TAG_SIZE
    if len(raw) != expected_total:
        raise RuntimeError(
            f"result binary length {len(raw)} != canonical {expected_total}: {path}"
        )
    if raw[:8] != RESULT_MAGIC:
        raise RuntimeError(f"invalid result binary magic: {path}")
    version, header_len = struct.unpack_from("<HH", raw, 8)
    (
        total_len,
        flags,
        status,
        bin_syscalls,
        bin_executed,
        kcov_len,
        occupied_slots,
        returns_offset,
        bitmap_offset,
        tag_offset,
        reserved0,
    ) = struct.unpack_from("<11I", raw, 12)
    if (
        version != PROTOCOL_VERSION
        or header_len != RESULT_HEADER_SIZE
        or total_len != expected_total
        or flags != 0
        or status != 0
        or reserved0 != 0
        or raw[112:128] != b"\x00" * 16
        or bin_syscalls != syscall_count
        or bin_executed != syscall_count
        or kcov_len != KCOV_BITMAP_SIZE
        or occupied_slots != serial_slots
        or returns_offset != RESULT_HEADER_SIZE
        or bitmap_offset != expected_bitmap_offset
        or tag_offset != expected_tag_offset
    ):
        raise RuntimeError(f"non-canonical result binary header: {path}")
    bin_seq = struct.unpack_from("<Q", raw, 56)[0]
    expected_tag = hmac.new(auth_key, RESULT_DOMAIN + raw[:tag_offset], hashlib.sha256).digest()
    if (
        bin_seq != int(receipt["sequence"], 16)
        or raw[64:80] != bytes.fromhex(receipt["run"])
        or raw[80:112] != bytes.fromhex(receipt["program"])
        or not hmac.compare_digest(raw[tag_offset:expected_total], bytes.fromhex(serial_tag_hex))
        or not hmac.compare_digest(raw[tag_offset:expected_total], expected_tag)
    ):
        raise RuntimeError(f"result binary identity or authentication tag mismatch: {path}")
    bin_returns = list(struct.unpack_from(f"<{syscall_count}q", raw, returns_offset))
    if bin_returns != values:
        raise RuntimeError(f"result binary returns disagree with semantic receipt: {path}")
    bitmap = raw[bitmap_offset:tag_offset]
    popcount = sum(byte.bit_count() for byte in bitmap)
    if popcount != serial_slots:
        raise RuntimeError(
            f"result binary bitmap popcount {popcount} != serial slots {serial_slots}: {path}"
        )


def check_guest_evidence(artifact_root, output, reference=None):
    reference = linux_reference() if reference is None else reference
    runs = sorted(artifact_root.glob("nilix-syz-v2-*"))
    launched, adapter_occupancy = parse_adapter_stream(output)
    if len(runs) != 4 or len(launched) != 4:
        raise RuntimeError("expected exactly four real QEMU launches and retained runs")
    if {Path(path).resolve() for _, path in launched} != {run.resolve() for run in runs}:
        raise RuntimeError("process launch records do not match the retained runs")
    # The adapter launches getpid, uname, getcwd_recovery, then sched_yield.
    # Do not associate semantic expectations with lexicographic tempdir order.
    seen_runs = set()
    seen_programs = set()
    prev_seq = None
    for index, (_, run_path) in enumerate(launched):
        run = Path(run_path)
        name, expected_kind = EXPECTED_SEEDS[index]
        # Preserve raw newline bytes (no universal-newline translation) so standalone CR cannot satisfy `\r?\n`.
        serial = (run / "serial.log").read_bytes().decode("utf-8", errors="replace")
        # Validate every reserved NILIX_SYZ_V2_* line so truncated markers cannot hide.
        v2_lines = re.findall(r"^NILIX_SYZ_V2_\S*.*$", serial, re.M)
        if len(v2_lines) != 2:
            raise RuntimeError(f"unexpected or truncated NILIX_SYZ_V2_* records: {run}")
        begin_matches = list(re.finditer(
            rf"^NILIX_SYZ_V2_BEGIN ({IDENTITY_RE})\r?\n",
            serial,
            re.M,
        ))
        pass_matches = list(re.finditer(
            rf"^NILIX_SYZ_V2_PASS ({IDENTITY_RE}) slots=({CANONICAL_UINT}) tag=([0-9a-f]{{64}})\r?\n",
            serial,
            re.M,
        ))
        if (
            serial.count("NILIX_SYZ_V2_BEGIN") != 1
            or serial.count("NILIX_SYZ_V2_PASS") != 1
            or len(begin_matches) != 1
            or len(pass_matches) != 1
            or pass_matches[0].group(1) != begin_matches[0].group(1)
        ):
            raise RuntimeError(f"missing/mismatched/truncated guest completion: {run}")
        if pass_matches[0].start() < begin_matches[0].end():
            raise RuntimeError(f"guest PASS preceded BEGIN: {run}")
        clean_ci_exits = list(re.finditer(
            r"^CI-EXIT pid=1 code=0 stage=teardown-complete\r?\n",
            serial,
            re.M,
        ))
        if serial.count("CI-EXIT") != 1 or len(clean_ci_exits) != 1:
            raise RuntimeError(f"missing, conflicting, or truncated PID 1 CI-EXIT teardown: {run}")
        if clean_ci_exits[0].start() < pass_matches[0].end():
            raise RuntimeError(f"PID 1 CI-EXIT teardown preceded PASS: {run}")
        receipt = load_json_strict((run / "authenticated-returns.json").read_text())
        if not isinstance(receipt, dict):
            raise RuntimeError(f"semantic receipt must be a JSON object: {run}")
        for field, hex_len in (("sequence", 16), ("run", 32), ("program", 64)):
            val = receipt.get(field)
            if not isinstance(val, str) or not re.fullmatch(rf"[0-9a-f]{{{hex_len}}}", val):
                raise RuntimeError(f"semantic receipt invalid {field}: {run}")
        seq_val = int(receipt["sequence"], 16)
        if prev_seq is not None and seq_val <= prev_seq:
            raise RuntimeError(f"non-increasing sequence number across runs: {receipt['sequence']}")
        prev_seq = seq_val
        if receipt["run"] in seen_runs:
            raise RuntimeError(f"duplicate run identity across runs: {receipt['run']}")
        seen_runs.add(receipt["run"])
        if receipt["program"] in seen_programs:
            raise RuntimeError(f"duplicate program digest across runs: {receipt['program']}")
        seen_programs.add(receipt["program"])
        identity = f"seq={receipt['sequence']} run={receipt['run']} program={receipt['program']}"
        if identity != begin_matches[0].group(1):
            raise RuntimeError(f"semantic receipt identity mismatch: {run}")
        values = receipt.get("returns")
        if not isinstance(values, list) or any(type(v) is not int for v in values):
            raise RuntimeError(f"invalid syscall return values: {run}")
        if index == 0:
            if len(values) != 2 or not 0 < values[0] <= 0x7fffffff or values[0] != values[1]:
                raise RuntimeError("getpid must return the same positive PID twice")
            normalized = [1, 1]
        elif index == 2:
            # Embedded guest starts in `/` and recovery never changes CWD, so length is 2 ("/\0").
            normalized = normalize_getcwd(values, expected_len=2)
        else:
            if values != [0]:
                raise RuntimeError("uname/sched_yield returned an error despite valid coverage")
            normalized = values
        if normalized != reference[name]:
            raise RuntimeError(f"Nilix/Linux semantic mismatch: {name}")
        serial_slots = int(pass_matches[0].group(2))
        if serial_slots > MAX_KCOV_SLOTS:
            raise RuntimeError(
                f"{name} serial slots={serial_slots} exceeds KCOV bitmap capacity {MAX_KCOV_SLOTS}"
            )
        expected_slots = adapter_occupancy[name]
        if serial_slots != expected_slots:
            raise RuntimeError(
                f"{name} coverage mismatch: serial slots={serial_slots}, adapter occupied={expected_slots}"
            )
        if expected_kind == "SEED" and serial_slots <= 0:
            raise RuntimeError(f"{name} reported zero authenticated slots")
        if expected_kind == "ZERO-SMOKE" and serial_slots != 0:
            raise RuntimeError(f"{name} reported nonzero authenticated slots")
        if "KERNEL PANIC" in serial or "NILIX_SYZ_V2_FAIL" in serial:
            raise RuntimeError(f"guest failure: {run}")
        program_path = run / "program.json"
        if not program_path.is_file():
            raise RuntimeError(f"missing retained syscall program artifact: {run}")
        submitted_program = load_json_strict(program_path.read_text())
        if not _strict_json_equal(submitted_program, EXPECTED_PROGRAMS[name]):
            raise RuntimeError(
                f"retained syscall program mismatch for {name}: {run}"
            )
        auth_key = _validate_program_binary(
            run / "syz-program.host.bin",
            receipt,
            EXPECTED_PROGRAMS[name],
        )
        _validate_result_binary(
            run / "syz-result.host.bin",
            receipt,
            values,
            serial_slots,
            pass_matches[0].group(3),
            auth_key,
        )
        disk_evidence = (run / "extraction-disk.sha256").read_text()
        hashes = re.fullmatch(r"before=([0-9a-f]{64})\nafter=([0-9a-f]{64})\n", disk_evidence)
        if not hashes or hashes[1] != hashes[2] or hashes[2] != sha256(run / "syz-disk.img"):
            raise RuntimeError(f"guest disk changed during or after extraction: {run}")


def _pgrp_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class AdapterTimeoutError(RuntimeError):
    """Raised when the outer adapter deadline expires."""


class AdapterCleanupError(RuntimeError):
    """Raised when adapter process-group termination cannot be confirmed."""


class AdapterSignalError(RuntimeError):
    """Raised after adapter cleanup when the gate receives a termination signal."""

    def __init__(self, signum, prev_handler=None, cleanup_error=None, cause=None):
        detail = f"adapter terminated by signal {signum}"
        if cause is not None:
            detail += f" (during: {cause})"
        if cleanup_error is not None:
            detail += f" (cleanup failed: {cleanup_error})"
        super().__init__(detail)
        self.signum = signum
        self.prev_handler = prev_handler
        self.cleanup_error = cleanup_error
        self.cause = cause


def _terminate_process_group(proc, grace_seconds=5.0, kill_grace_seconds=5.0):
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError as err:
        raise AdapterCleanupError(
            f"failed to send SIGTERM to adapter process group {pgid}: {err}"
        ) from err
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _pgrp_alive(pgid):
            break
        time.sleep(0.05)
    if _pgrp_alive(pgid) or proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as err:
            raise AdapterCleanupError(
                f"failed to send SIGKILL to adapter process group {pgid}: {err}"
            ) from err
        kill_deadline = time.monotonic() + kill_grace_seconds
        while time.monotonic() < kill_deadline:
            if proc.poll() is not None and not _pgrp_alive(pgid):
                break
            time.sleep(0.05)
    try:
        proc.wait(timeout=kill_grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    if proc.poll() is None or _pgrp_alive(pgid):
        raise AdapterCleanupError(
            f"failed to terminate adapter process group {pgid} after SIGKILL"
        )


class _AdapterTerminated(BaseException):
    """Internal control-flow signal raised by scoped SIGTERM cleanup handler."""


def run_adapter(
    command,
    cwd,
    env,
    log_path,
    timeout_seconds,
    grace_seconds=5.0,
    defer_signal=False,
    cancel_state=None,
):
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not (0 < timeout_seconds <= MAX_ADAPTER_TIMEOUT)
    ):
        raise ValueError(
            f"adapter timeout must be between 1 and {MAX_ADAPTER_TIMEOUT}s, got {timeout_seconds!r}"
        )
    prev_sigterm = None
    terminated_by_signal = False
    in_critical = True
    timed_out = False
    cleanup_error = None
    proc = None
    if threading.current_thread() is threading.main_thread():
        def _on_sigterm(_signum, _frame):
            nonlocal terminated_by_signal
            terminated_by_signal = True
            if cancel_state is not None:
                cancel_state["sigterm"] = True
            # Never interrupt Popen construction, process-group teardown, or handler restoration.
            if not in_critical:
                raise _AdapterTerminated()

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    returncode = None
    run_error = None
    try:
        if terminated_by_signal or (cancel_state is not None and cancel_state["sigterm"]):
            terminated_by_signal = True
            raise _AdapterTerminated()
        with log_path.open("w") as log:
            in_critical = True
            proc = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            in_critical = False
            if terminated_by_signal or (cancel_state is not None and cancel_state["sigterm"]):
                terminated_by_signal = True
                raise _AdapterTerminated()
            returncode = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
    except _AdapterTerminated:
        pass
    except Exception as err:
        run_error = err
    finally:
        in_critical = True
        try:
            if proc is not None and (proc.poll() is None or _pgrp_alive(proc.pid)):
                _terminate_process_group(proc, grace_seconds=grace_seconds)
        except AdapterCleanupError as err:
            cleanup_error = err
        except Exception as err:
            cleanup_error = AdapterCleanupError(
                f"adapter process-group cleanup failed: {err}"
            )
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            in_critical = False

    if terminated_by_signal or (cancel_state is not None and cancel_state["sigterm"]):
        if cancel_state is not None:
            cancel_state["sigterm"] = True
        if defer_signal:
            raise AdapterSignalError(
                signal.SIGTERM,
                prev_handler=prev_sigterm,
                cleanup_error=cleanup_error,
                cause=run_error,
            )
        if prev_sigterm == signal.SIG_DFL:
            os.kill(os.getpid(), signal.SIGTERM)
        elif callable(prev_sigterm):
            prev_sigterm(signal.SIGTERM, None)
        raise SystemExit(128 + signal.SIGTERM)
    if cleanup_error is not None:
        raise cleanup_error
    if run_error is not None:
        raise run_error
    if timed_out:
        raise AdapterTimeoutError(f"adapter timed out after {timeout_seconds}s")
    return returncode


def _positive_timeout(value):
    try:
        parsed = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid positive integer timeout: {value!r}") from err
    if parsed <= 0 or parsed > MAX_ADAPTER_TIMEOUT:
        raise argparse.ArgumentTypeError(
            f"--timeout must be between 1 and {MAX_ADAPTER_TIMEOUT}"
        )
    return parsed


def build_adapter_env(kernel, artifacts_dir, base_env=None):
    """Build subprocess environment for smoke execution without conflicting campaign settings."""
    env = dict(os.environ if base_env is None else base_env)
    env.pop("NILIX_FUZZ_FAILURE_ARTIFACTS", None)
    env["NILIX_FUZZ_KERNEL"] = str(kernel)
    env["NILIX_FUZZ_ARTIFACTS"] = str(artifacts_dir)
    return env


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--revision")
    parser.add_argument(
        "--timeout",
        type=_positive_timeout,
        default=None,
        help="outer adapter deadline in seconds across all four guests",
    )
    args = parser.parse_args(argv)
    if args.timeout is None:
        raw_env = os.environ.get("QEMU_FUZZ_ADAPTER_TIMEOUT", "3900")
        try:
            args.timeout = _positive_timeout(raw_env)
        except argparse.ArgumentTypeError as err:
            parser.error(f"invalid QEMU_FUZZ_ADAPTER_TIMEOUT: {err}")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    artifact_root = (args.artifacts or root / "target/qemu-fuzz-smoke").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix="gate-", dir=artifact_root))
    status = 1
    cancel_state = {"sigterm": False}
    prev_main_sigterm = None
    if threading.current_thread() is threading.main_thread():
        def _on_main_sigterm(_signum, _frame):
            cancel_state["sigterm"] = True

        prev_main_sigterm = signal.signal(signal.SIGTERM, _on_main_sigterm)

    start = time.monotonic()
    try:
        try:
            if args.input_manifest and not args.revision:
                raise RuntimeError("--input-manifest requires its source --revision")
            identity = source_identity(root, args.input_manifest, args.revision)
            kernel = (args.kernel or root / "esp-syz/kernel.elf").resolve()
            bootloader = kernel.parent / "EFI/BOOT/BOOTX64.EFI"
            identity["kernel_sha256"] = sha256(kernel)
            identity["bootloader_sha256"] = sha256(bootloader)
            (run_root / "inputs.json").write_text(json.dumps(identity, indent=2) + "\n")
            env = build_adapter_env(kernel, run_root / "guests")
            command = ["cargo", "+nightly-2025-12-08", "run", "--manifest-path", str(root / "fuzz/Cargo.toml"),
                       "--target", "x86_64-unknown-linux-gnu", "--locked", "--features", "qemu-executor", "--example", "qemu_smoke"]
            if args.timeout <= 0:
                raise RuntimeError("--timeout must be positive")
            (run_root / "command.json").write_text(json.dumps(command) + "\n")
            if cancel_state["sigterm"]:
                status = 128 + int(signal.SIGTERM)
                (run_root / "adapter.status").write_text(f"signal-{int(signal.SIGTERM)}\n")
                raise RuntimeError(f"gate terminated by signal {int(signal.SIGTERM)} before adapter launch")
            try:
                returncode = run_adapter(
                    command,
                    root,
                    env,
                    run_root / "adapter.log",
                    args.timeout,
                    defer_signal=True,
                    cancel_state=cancel_state,
                )
            except AdapterTimeoutError:
                (run_root / "adapter.status").write_text("timeout\n")
                raise
            except AdapterCleanupError:
                (run_root / "adapter.status").write_text("cleanup-failed\n")
                raise
            except AdapterSignalError as sig_err:
                cancel_state["sigterm"] = True
                status = 128 + sig_err.signum
                (run_root / "adapter.status").write_text(
                    "cleanup-failed\n" if sig_err.cleanup_error else f"signal-{sig_err.signum}\n"
                )
                raise
            (run_root / "adapter.status").write_text(f"{returncode}\n")
            if returncode != 0:
                raise RuntimeError(f"adapter exited {returncode}; see adapter.log")
            output = (run_root / "adapter.log").read_bytes().decode("utf-8", errors="replace")
            reference = linux_reference()
            (run_root / "linux-reference.json").write_text(json.dumps(reference, indent=2) + "\n")
            check_guest_evidence(run_root / "guests", output, reference)
            for run in (run_root / "guests").glob("nilix-syz-v2-*"):
                if sha256(run / "esp/kernel.elf") != identity["kernel_sha256"]:
                    raise RuntimeError("executed kernel identity changed")
                if sha256(run / "esp/EFI/BOOT/BOOTX64.EFI") != identity["bootloader_sha256"]:
                    raise RuntimeError("executed bootloader identity changed")
            if cancel_state["sigterm"]:
                status = 128 + int(signal.SIGTERM)
                raise RuntimeError(
                    f"gate terminated by signal {int(signal.SIGTERM)} during verification"
                )
            status = 0
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"QEMU-FUZZ-GATE FAIL: {error}")
        finally:
            if cancel_state["sigterm"]:
                status = 128 + int(signal.SIGTERM)
            (run_root / "status").write_text(f"{status}\n")
            (run_root / "elapsed-seconds").write_text(f"{time.monotonic() - start:.3f}\n")
            hashes = {str(path.relative_to(run_root)): sha256(path)
                      for path in sorted(run_root.rglob("*")) if path.is_file()}
            if cancel_state["sigterm"] and status != 128 + int(signal.SIGTERM):
                status = 128 + int(signal.SIGTERM)
                (run_root / "status").write_text(f"{status}\n")
                hashes["status"] = sha256(run_root / "status")
            (run_root / "artifacts.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
            if cancel_state["sigterm"] and status != 128 + int(signal.SIGTERM):
                status = 128 + int(signal.SIGTERM)
                (run_root / "status").write_text(f"{status}\n")
                hashes["status"] = sha256(run_root / "status")
                (run_root / "artifacts.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
            if status == 0 and not cancel_state["sigterm"]:
                print("QEMU-FUZZ-GATE PASS: 4 process launches, 4 authenticated guest completions")
            print(f"QEMU-FUZZ-GATE ARTIFACTS: {run_root}")
    finally:
        if prev_main_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_main_sigterm)
        if cancel_state["sigterm"]:
            if prev_main_sigterm == signal.SIG_DFL:
                os.kill(os.getpid(), signal.SIGTERM)
            elif callable(prev_main_sigterm):
                prev_main_sigterm(signal.SIGTERM, None)
    if cancel_state["sigterm"]:
        return 128 + int(signal.SIGTERM)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
