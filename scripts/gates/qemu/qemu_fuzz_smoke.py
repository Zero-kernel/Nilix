#!/usr/bin/env python3
"""Require real process/guest evidence from the cargo-fuzz QEMU adapter."""

import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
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
    if os.uname().sysname != "Linux":
        raise RuntimeError("syscall reference requires a Linux host")
    first, second = os.getpid(), os.getpid()
    if first <= 0 or first != second:
        raise RuntimeError("Linux getpid reference failed")
    os.sched_yield()  # raises on failure
    # libc getcwd wraps the host syscall; record ERANGE and returned byte length.
    # Host and guest CWD differ, so compare errno, successful bounds and stability.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getcwd.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.getcwd.restype = ctypes.c_void_p
    values = []
    for capacity in (1, 4096, 1, 4096):
        buf = ctypes.create_string_buffer(capacity)
        ctypes.set_errno(0)
        result = libc.getcwd(buf, capacity)
        values.append(len(buf.value) + 1 if result else -ctypes.get_errno())
    recovery = normalize_getcwd(values)
    return {"getpid": [1, 1], "uname": [0], "getcwd_recovery": recovery, "sched_yield": [0]}


def normalize_getcwd(values):
    if (len(values) != 4 or values[0] != -errno.ERANGE or values[2] != -errno.ERANGE
            or not 2 <= values[1] <= 4096 or values[1] != values[3]):
        raise RuntimeError("getcwd must recover twice after ERANGE with stable bounded length")
    return [-errno.ERANGE, 1, -errno.ERANGE, 1]


def check_guest_evidence(artifact_root, output, reference=None):
    reference = linux_reference() if reference is None else reference
    runs = sorted(artifact_root.glob("nilix-syz-v2-*"))
    launched = re.findall(r"^NILIX_SYZ_QEMU_STARTED pid=([1-9][0-9]*) artifacts=(.+)$", output, re.M)
    if len(runs) != 4 or len(launched) != 4:
        raise RuntimeError("expected exactly four real QEMU launches and retained runs")
    if {Path(path).resolve() for _, path in launched} != {run.resolve() for run in runs}:
        raise RuntimeError("process launch records do not match the retained runs")
    if output.count("QEMU-FUZZ-SMOKE PASS seeds=4") != 1:
        raise RuntimeError("missing or ambiguous adapter completion")
    for seed in ("getpid", "uname"):
        if len(re.findall(rf"^QEMU-FUZZ-SEED PASS name={seed} occupied=[1-9][0-9]*$", output, re.M)) != 1:
            raise RuntimeError(f"missing nonempty authenticated coverage for {seed}")
    if len(re.findall(r"^QEMU-FUZZ-ZERO-SMOKE PASS name=sched_yield occupied=0$", output, re.M)) != 1:
        raise RuntimeError("missing zero authenticated coverage for sched_yield")
    workflow = re.findall(r"^QEMU-FUZZ-WORKFLOW PASS name=getcwd_recovery occupied=([0-9]+)$", output, re.M)
    if len(workflow) != 1:
        raise RuntimeError("missing or duplicate authenticated getcwd workflow completion")
    zero_slot_runs = 0
    nonzero_slot_runs = 0
    # The adapter launches getpid, uname, getcwd_recovery, then sched_yield.
    # Do not associate semantic expectations with lexicographic tempdir order.
    for index, (_, run_path) in enumerate(launched):
        run = Path(run_path)
        serial = (run / "serial.log").read_text(errors="replace")
        begins = re.findall(r"^NILIX_SYZ_V2_BEGIN (seq=\w+ run=\w+ program=\w+)\r?$", serial, re.M)
        pass_matches = list(re.finditer(
            r"^NILIX_SYZ_V2_PASS (seq=\w+ run=\w+ program=\w+) slots=([0-9]+) tag=[0-9a-f]{64}\r?\n",
            serial,
            re.M,
        ))
        passes = [match.groups() for match in pass_matches]
        if len(begins) != 1 or len(passes) != 1 or passes[0][0] != begins[0]:
            raise RuntimeError(f"missing/mismatched guest completion: {run}")
        clean_ci_exits = list(re.finditer(
            r"^CI-EXIT pid=1 code=0 stage=teardown-complete\r?\n",
            serial,
            re.M,
        ))
        if serial.count("CI-EXIT") != 1 or len(clean_ci_exits) != 1:
            raise RuntimeError(f"missing, conflicting, or truncated PID 1 CI-EXIT teardown: {run}")
        if clean_ci_exits[0].start() < pass_matches[0].end():
            raise RuntimeError(f"PID 1 CI-EXIT teardown preceded PASS: {run}")
        receipt = json.loads((run / "authenticated-returns.json").read_text())
        identity = f"seq={receipt.get('sequence')} run={receipt.get('run')} program={receipt.get('program')}"
        if identity != begins[0]:
            raise RuntimeError(f"semantic receipt identity mismatch: {run}")
        values = receipt.get("returns")
        if not isinstance(values, list) or any(type(v) is not int for v in values):
            raise RuntimeError(f"invalid syscall return values: {run}")
        if index == 0:
            if len(values) != 2 or not 0 < values[0] <= 0x7fffffff or values[0] != values[1]:
                raise RuntimeError("getpid must return the same positive PID twice")
        elif index == 2:
            normalize_getcwd(values)
        elif values != [0]:
            raise RuntimeError("uname/sched_yield returned an error despite valid coverage")
        name = ("getpid", "uname", "getcwd_recovery", "sched_yield")[index]
        normalized = [1, 1] if index == 0 else values
        if index == 2:
            normalized = normalize_getcwd(values)
        if normalized != reference[name]:
            raise RuntimeError(f"Nilix/Linux semantic mismatch: {name}")
        if index == 2:
            if int(passes[0][1]) != int(workflow[0]):
                raise RuntimeError("getcwd workflow coverage disagrees with authenticated result")
        elif int(passes[0][1]) == 0:
            zero_slot_runs += 1
        else:
            nonzero_slot_runs += 1
        if "KERNEL PANIC" in serial or "NILIX_SYZ_V2_FAIL" in serial:
            raise RuntimeError(f"guest failure: {run}")
        if not (run / "syz-result.host.bin").is_file():
            raise RuntimeError(f"missing authenticated result artifact: {run}")
        disk_evidence = (run / "extraction-disk.sha256").read_text()
        hashes = re.fullmatch(r"before=([0-9a-f]{64})\nafter=([0-9a-f]{64})\n", disk_evidence)
        if not hashes or hashes[1] != hashes[2] or hashes[2] != sha256(run / "syz-disk.img"):
            raise RuntimeError(f"guest disk changed during or after extraction: {run}")
    if zero_slot_runs != 1 or nonzero_slot_runs != 2:
        raise RuntimeError("unexpected zero/nonzero guest coverage distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    artifact_root = (args.artifacts or root / "target/qemu-fuzz-smoke").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix="gate-", dir=artifact_root))
    status = 1
    start = time.monotonic()
    try:
        if args.input_manifest and not args.revision:
            raise RuntimeError("--input-manifest requires its source --revision")
        identity = source_identity(root, args.input_manifest, args.revision)
        kernel = (args.kernel or root / "esp-syz/kernel.elf").resolve()
        bootloader = kernel.parent / "EFI/BOOT/BOOTX64.EFI"
        identity["kernel_sha256"] = sha256(kernel)
        identity["bootloader_sha256"] = sha256(bootloader)
        (run_root / "inputs.json").write_text(json.dumps(identity, indent=2) + "\n")
        env = os.environ.copy()
        env["NILIX_FUZZ_KERNEL"] = str(kernel)
        env["NILIX_FUZZ_ARTIFACTS"] = str(run_root / "guests")
        command = ["cargo", "+nightly-2025-12-08", "run", "--manifest-path", str(root / "fuzz/Cargo.toml"),
                   "--target", "x86_64-unknown-linux-gnu", "--locked", "--features", "qemu-executor", "--example", "qemu_smoke"]
        (run_root / "command.json").write_text(json.dumps(command) + "\n")
        with (run_root / "adapter.log").open("w") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        (run_root / "adapter.status").write_text(f"{result.returncode}\n")
        if result.returncode != 0:
            raise RuntimeError(f"adapter exited {result.returncode}; see adapter.log")
        output = (run_root / "adapter.log").read_text(errors="replace")
        reference = linux_reference()
        (run_root / "linux-reference.json").write_text(json.dumps(reference, indent=2) + "\n")
        check_guest_evidence(run_root / "guests", output, reference)
        for run in (run_root / "guests").glob("nilix-syz-v2-*"):
            if sha256(run / "esp/kernel.elf") != identity["kernel_sha256"]:
                raise RuntimeError("executed kernel identity changed")
            if sha256(run / "esp/EFI/BOOT/BOOTX64.EFI") != identity["bootloader_sha256"]:
                raise RuntimeError("executed bootloader identity changed")
        status = 0
        print("QEMU-FUZZ-GATE PASS: 4 process launches, 4 authenticated guest completions")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"QEMU-FUZZ-GATE FAIL: {error}")
    finally:
        (run_root / "status").write_text(f"{status}\n")
        (run_root / "elapsed-seconds").write_text(f"{time.monotonic() - start:.3f}\n")
        hashes = {str(path.relative_to(run_root)): sha256(path)
                  for path in sorted(run_root.rglob("*")) if path.is_file()}
        (run_root / "artifacts.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
        print(f"QEMU-FUZZ-GATE ARTIFACTS: {run_root}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
