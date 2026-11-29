#!/usr/bin/env python3
"""Nilix TCC + musl Userspace Self-Compile & Run Boot Gate Prototype.

Proves a real C compiler (TinyCC dynamically linked against musl) runs inside
Nilix Ring-3 userspace to compile, link, execute, and persist C programs:

  1. Stages a disposable 64 MiB Ext3 disk image containing:
     - Pinned dynamically linked musl ET_DYN PIE BusyBox (/mnt/test/bin/busybox)
     - Pinned dynamically linked musl ET_DYN PIE TinyCC (/mnt/test/bin/tcc)
     - TinyCC runtime library & headers (/mnt/test/lib/tcc/{libtcc1.a,include/*})
     - Host musl headers (/mnt/test/include/**) and musl runtime/CRT/static libs
       (/mnt/test/lib/{ld-musl-x86_64.so.1,libc.so,crt*.o,Scrt1.o,libc.a,...})
  2. Boot 1 (SMP 2 vCPUs by default):
     - Runs scripted `tcc /tmp/hello.c -o /tmp/hello && /tmp/hello` (dynamic musl ELF).
     - Runs scripted `tcc -static /tmp/hello.c -o /tmp/hello_static && /tmp/hello_static`.
     - Compiles a multi-file C program (`helper.c` + `main.c` -> `.o` -> linked binary)
       exercising malloc/qsort, file I/O, fork/waitpid, and pthreads, then persists
       compiled executables onto Ext3 (`/mnt/test/hello_persist`, `/mnt/test/app_persist`).
     - Runs an interactive BusyBox `sh` session over COM1 that compiles and runs a
       fresh C file interactively (`tcc /tmp/interactive.c -o /tmp/interactive && /tmp/interactive`).
     - Verifies clean Ext3 journal quiescence + host `e2fsck -fn`.
  3. Boot 2:
     - Reboots Nilix with the same Ext3 image and executes the previously Nilix-compiled
       binaries (`/mnt/test/hello_persist`, `/mnt/test/app_persist`), proving on-disk
       persistence across reboot, then verifies clean `e2fsck -fn`.

Exit codes:
  0 = TCC-GATE OK
  1 = gate failure
  2 = blocked / missing host prerequisites
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/gates/stress"))
import stress_protocol  # noqa: E402

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"
KVM_EXTRA_FEATURES = ",+xsave,+xsaveopt,+avx,+avx2"
PROMPT = "BB-PROMPT> "
PID1_EXIT_RE = re.compile(r"^Process 1 terminated with exit code (\d+)\r?$", re.MULTILINE)
FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b|^BB-ERROR ",
    re.MULTILINE,
)

GATE_SCRIPT_SH = r"""#!/mnt/test/bin/busybox sh
set -eu

echo "=== [1/4] TinyCC version ==="
tcc -v

echo "=== [2/4] Compile & run dynamic hello.c ==="
cat <<'EOF' > /tmp/hello.c
#include <stdio.h>
#include <unistd.h>

int main(void) {
    printf("TCC-HELLO-DYN-OK pid=%d calc=%d\n", (int)getpid(), 6 * 7);
    return 0;
}
EOF

tcc /tmp/hello.c -o /tmp/hello
out_dyn="$(/tmp/hello)"
echo "$out_dyn"
echo "$out_dyn" | grep -q '^TCC-HELLO-DYN-OK pid=[0-9][0-9]* calc=42$'

# Persist a compiled dynamic binary onto Ext3 for Boot 2 verification.
tcc /tmp/hello.c -o /mnt/test/hello_persist

echo "=== [3/4] Compile & run static hello.c ==="
tcc -static /tmp/hello.c -o /mnt/test/hello_static_persist
out_static="$(/mnt/test/hello_static_persist)"
echo "$out_static"
echo "$out_static" | grep -q '^TCC-HELLO-DYN-OK pid=[0-9][0-9]* calc=42$'
echo "TCC-HELLO-STATIC-OK"

echo "=== [4/4] Multi-file compile/link (malloc, qsort, file I/O, fork, pthreads) ==="
cat <<'EOF' > /tmp/helper.h
#ifndef HELPER_H
#define HELPER_H
int sum_sorted_array(int *vals, int n);
#endif
EOF

cat <<'EOF' > /tmp/helper.c
#include <stdlib.h>
#include "helper.h"

static int cmp_int(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

int sum_sorted_array(int *vals, int n) {
    qsort(vals, (size_t)n, sizeof(int), cmp_int);
    int weighted = 0;
    for (int i = 0; i < n; i++) {
        weighted += vals[i] * (i + 1);
    }
    return weighted;
}
EOF

cat <<'EOF' > /tmp/app_main.c
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "helper.h"

static void *worker_fn(void *arg) {
    int *p = (int *)arg;
    *p = (*p) * 3 + 1;
    return NULL;
}

int main(void) {
    int n = 5;
    int *arr = (int *)malloc(sizeof(int) * (size_t)n);
    if (!arr) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }
    arr[0] = 5; arr[1] = 1; arr[2] = 4; arr[3] = 2; arr[4] = 3;
    /* Sorted: 1,2,3,4,5 -> 1*1 + 2*2 + 3*3 + 4*4 + 5*5 = 55 */
    int weighted = sum_sorted_array(arr, n);
    free(arr);
    if (weighted != 55) {
        fprintf(stderr, "unexpected weighted sum: %d\n", weighted);
        return 2;
    }

    int thread_val = 10;
    pthread_t th;
    if (pthread_create(&th, NULL, worker_fn, &thread_val) != 0) {
        fprintf(stderr, "pthread_create failed\n");
        return 3;
    }
    if (pthread_join(th, NULL) != 0 || thread_val != 31) {
        fprintf(stderr, "pthread_join failed val=%d\n", thread_val);
        return 4;
    }

    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "fork failed\n");
        return 5;
    }
    if (pid == 0) {
        _exit(17);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 17) {
        fprintf(stderr, "waitpid failed status=0x%x\n", status);
        return 6;
    }

    FILE *fp = fopen("/tmp/app_io.txt", "w");
    if (!fp) {
        fprintf(stderr, "fopen write failed\n");
        return 7;
    }
    fprintf(fp, "sum=%d thr=%d", weighted, thread_val);
    fclose(fp);

    char buf[64];
    memset(buf, 0, sizeof(buf));
    fp = fopen("/tmp/app_io.txt", "r");
    if (!fp || !fgets(buf, sizeof(buf), fp)) {
        fprintf(stderr, "fopen/fgets read failed\n");
        return 8;
    }
    fclose(fp);

    if (strcmp(buf, "sum=55 thr=31") != 0) {
        fprintf(stderr, "unexpected file content: %s\n", buf);
        return 9;
    }

    printf("TCC-MULTIFILE-APP-OK %s\n", buf);
    return 0;
}
EOF

tcc -c /tmp/helper.c -o /tmp/helper.o
tcc -c /tmp/app_main.c -o /tmp/app_main.o
tcc /tmp/helper.o /tmp/app_main.o -o /mnt/test/app_persist
app_out="$(/mnt/test/app_persist)"
echo "$app_out"
test "$app_out" = "TCC-MULTIFILE-APP-OK sum=55 thr=31"

sync
echo "TCC-SCRIPTED-OK"
"""

VERIFY_PERSIST_SH = r"""#!/mnt/test/bin/busybox sh
set -eu

test -x /mnt/test/hello_persist
test -x /mnt/test/app_persist

out_h="$(/mnt/test/hello_persist)"
echo "$out_h"
echo "$out_h" | grep -q '^TCC-HELLO-DYN-OK pid=[0-9][0-9]* calc=42$'

out_a="$(/mnt/test/app_persist)"
echo "$out_a"
test "$out_a" = "TCC-MULTIFILE-APP-OK sum=55 thr=31"

echo "TCC-PERSIST-OK"
"""


@dataclass(frozen=True)
class TccGateEval:
    ok: bool
    errors: tuple[str, ...]


def evaluate_tcc_logs(boot1_log: str, boot2_log: str) -> TccGateEval:
    errors: list[str] = []
    for label, text in (("boot1", boot1_log), ("boot2", boot2_log)):
        m = FATAL_RE.search(text)
        if m:
            errors.append(f"{label}: fatal marker observed: {m.group(0)!r}")
        exits = [int(x) for x in PID1_EXIT_RE.findall(text)]
        if exits != [0]:
            errors.append(f"{label}: expected single PID 1 exit 0, observed {exits}")

    required_boot1 = (
        ("TCC-HELLO-DYN-OK", "dynamic tcc hello.c compile & run did not succeed"),
        ("TCC-HELLO-STATIC-OK", "static tcc -static hello.c compile & run did not succeed"),
        ("TCC-MULTIFILE-APP-OK sum=55 thr=31", "multi-file C compile/link/run did not succeed"),
        ("TCC-SCRIPTED-OK", "scripted TCC gate phase did not complete"),
        ("BB-SCRIPTED OK", "init did not report BB-SCRIPTED OK"),
        ("BB-INTERACTIVE-READY", "interactive ash phase did not start"),
        ("TCC-INTERACTIVE-OK", "interactive tcc compile & run did not succeed"),
        ("TCC-INTERACTIVE-DONE", "interactive shell did not finish cleanly"),
    )
    for marker, reason in required_boot1:
        if marker not in boot1_log:
            errors.append(f"boot1: {reason} (missing {marker!r})")

    required_boot2 = (
        ("TCC-PERSIST-OK", "persisted Nilix-compiled binaries did not run after reboot"),
        ("BB-BOOT2-DONE", "boot2 init did not finish cleanly"),
    )
    for marker, reason in required_boot2:
        if marker not in boot2_log:
            errors.append(f"boot2: {reason} (missing {marker!r})")

    return TccGateEval(ok=not errors, errors=tuple(errors))


def find_ovmf(override: str | None) -> Path:
    candidates = [
        override or "",
        os.environ.get("OVMF_PATH", ""),
        "/usr/share/qemu/OVMF.fd",
        "/usr/share/ovmf/OVMF.fd",
        "/usr/share/OVMF/OVMF_CODE.fd",
        "/usr/share/edk2/ovmf/OVMF_CODE.fd",
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item)
    raise RuntimeError("OVMF firmware not found (set OVMF_PATH or --ovmf)")


REQUIRED_HOST_TOOLS = ("readelf", "mkfs.ext3", "debugfs", "dd", "e2fsck", "qemu-system-x86_64")


def check_host_tools(tools: tuple[str, ...] = REQUIRED_HOST_TOOLS) -> None:
    for tool in tools:
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found in PATH")


def read_elf_interp(binary: Path) -> str:
    hdr = subprocess.check_output(["readelf", "-h", str(binary)], text=True)
    if not re.search(r"Type:\s+DYN\b", hdr):
        raise RuntimeError(f"{binary} is not an ET_DYN dynamic ELF")
    phdrs = subprocess.check_output(["readelf", "-l", str(binary)], text=True)
    m = re.search(r"Requesting program interpreter:\s*([^\]]+)\]", phdrs)
    if not m:
        raise RuntimeError(f"{binary} has no PT_INTERP dynamic linker")
    return m.group(1).strip()


def inspect_elf_link_mode(binary: Path) -> tuple[str | None, list[str]]:
    phdrs = subprocess.check_output(["readelf", "-l", str(binary)], text=True)
    m = re.search(r"Requesting program interpreter:\s*([^\]]+)\]", phdrs)
    interp = m.group(1).strip() if m else None
    dyn = subprocess.check_output(["readelf", "-d", str(binary)], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s*\[([^\]]+)\]", dyn)
    return interp, needed


def debugfs_quote(value: str | Path) -> str:
    """Quote a single token for e2fsprogs debugfs/libss (lib/ss/parse.c).

    Inside double quotes, libss copies backslashes literally (never as an
    escape character) and decodes doubled double-quotes ("") to a single ".
    """
    text = str(value)
    if "\n" in text or "\r" in text or "\0" in text:
        raise RuntimeError(f"unsupported control character in debugfs path: {text!r}")
    escaped = text.replace('"', '""')
    return f'"{escaped}"'


def verify_guest_elf_link_modes(disk_path: Path, scratch_dir: Path) -> None:
    dyn_out = scratch_dir / "guest_hello_persist.elf"
    static_out = scratch_dir / "guest_hello_static_persist.elf"
    try:
        for img_path, host_out in (
            ("/test/hello_persist", dyn_out),
            ("/test/hello_static_persist", static_out),
        ):
            res = subprocess.run(
                [
                    "debugfs",
                    "-R",
                    f"dump {debugfs_quote(img_path)} {debugfs_quote(host_out)}",
                    str(disk_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not host_out.is_file() or host_out.stat().st_size == 0:
                raise RuntimeError(f"failed to extract {img_path} from Ext3 image: {res.stderr.strip()}")

        dyn_interp, dyn_needed = inspect_elf_link_mode(dyn_out)
        if not dyn_interp or "ld-musl" not in dyn_interp:
            raise RuntimeError(
                f"guest dynamic hello expected musl PT_INTERP, observed {dyn_interp!r}"
            )
        if not any("libc" in lib or "ld-musl" in lib for lib in dyn_needed):
            raise RuntimeError(
                f"guest dynamic hello expected DT_NEEDED for libc/ld-musl, observed {dyn_needed!r}"
            )

        static_interp, static_needed = inspect_elf_link_mode(static_out)
        if static_interp is not None or static_needed:
            raise RuntimeError(
                f"guest static hello must have no PT_INTERP/DT_NEEDED, observed "
                f"interp={static_interp!r} needed={static_needed!r}"
            )
    finally:
        dyn_out.unlink(missing_ok=True)
        static_out.unlink(missing_ok=True)


def resolve_musl_sysroot() -> tuple[Path, Path, Path]:
    """Locate host musl include dir, lib dir, and ld-musl-x86_64.so.1."""
    inc_candidates: list[Path] = []
    lib_candidates: list[Path] = []

    musl_gcc = shutil.which("musl-gcc")
    if musl_gcc:
        wrapper = Path(musl_gcc).read_text(encoding="utf-8", errors="replace")
        m_specs = re.search(r'-specs\s+"?([^"\s]+musl-gcc\.specs)"?', wrapper)
        if m_specs:
            specs_path = Path(m_specs.group(1))
            if specs_path.is_file():
                specs = specs_path.read_text(encoding="utf-8", errors="replace")
                m_inc = re.search(r"-isystem\s+(/\S+)", specs)
                if m_inc:
                    inc_candidates.append(Path(m_inc.group(1)))
                m_lib = re.search(r"-L(/\S+)", specs)
                if m_lib:
                    lib_candidates.append(Path(m_lib.group(1)))

    inc_candidates += [
        Path("/usr/x86_64-linux-musl/include"),
        Path("/usr/include/x86_64-linux-musl"),
    ]
    lib_candidates += [
        Path("/usr/x86_64-linux-musl/lib64"),
        Path("/usr/x86_64-linux-musl/lib"),
        Path("/usr/lib/x86_64-linux-musl"),
    ]

    inc_dir = next((p for p in inc_candidates if (p / "stdio.h").is_file()), None)
    lib_dir = next((p for p in lib_candidates if (p / "crt1.o").is_file() and (p / "libc.a").is_file()), None)
    if not inc_dir:
        raise RuntimeError("musl include directory not found (install musl-devel / musl-dev)")
    if not lib_dir:
        raise RuntimeError("musl lib directory (crt1.o + libc.a) not found (install musl-devel / musl-dev)")

    ld_candidates = [
        lib_dir / "ld-musl-x86_64.so.1",
        Path("/lib/ld-musl-x86_64.so.1"),
        Path("/usr/lib/ld-musl-x86_64.so.1"),
        Path("/usr/lib64/ld-musl-x86_64.so.1"),
    ]
    ld_musl = next((p.resolve() for p in ld_candidates if p.is_file()), None)
    if not ld_musl:
        raise RuntimeError("ld-musl-x86_64.so.1 not found on host")

    return inc_dir, lib_dir, ld_musl


def build_disk_image(
    busybox_bin: Path,
    tcc_bin: Path,
    libtcc1_a: Path,
    tcc_include_dir: Path,
    musl_include_dir: Path,
    musl_lib_dir: Path,
    ld_musl: Path,
    disk_path: Path,
    size_mb: int = 64,
) -> dict[str, int]:
    for tool in ("mkfs.ext3", "debugfs", "dd", "e2fsck", "readelf"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found in PATH")

    disk_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tcc-img-", dir=disk_path.parent) as td:
        td_path = Path(td)
        gate_script = td_path / "gate_script.sh"
        persist_script = td_path / "verify_persist.sh"
        gate_script.write_text(GATE_SCRIPT_SH, encoding="utf-8")
        persist_script.write_text(VERIFY_PERSIST_SH, encoding="utf-8")
        os.chmod(gate_script, 0o755)
        os.chmod(persist_script, 0o755)

        tmp_img = td_path / "tcc.img"
        subprocess.run(
            ["dd", "if=/dev/zero", f"of={tmp_img}", "bs=1M", f"count={size_mb}", "status=none"],
            check=True,
        )
        subprocess.run(
            ["mkfs.ext3", "-q", "-F", "-b", "4096", "-I", "256", "-J", "size=4", "-L", "nilix-tcc", str(tmp_img)],
            check=True,
        )

        dirs_created: set[str] = set()
        cmds: list[str] = []

        def ensure_dir(path_str: str) -> None:
            cur = ""
            for part in path_str.strip("/").split("/"):
                if not part:
                    continue
                cur += "/" + part
                if cur not in dirs_created:
                    cmds.append(f"mkdir {debugfs_quote(cur)}")
                    dirs_created.add(cur)

        ensure_dir("/test/bin")
        ensure_dir("/test/lib/tcc/include")
        ensure_dir("/test/include")

        cmds.append(f"write {debugfs_quote(busybox_bin)} /test/bin/busybox")
        cmds.append("set_inode_field /test/bin/busybox mode 0100755")
        cmds.append(f"write {debugfs_quote(tcc_bin)} /test/bin/tcc")
        cmds.append("set_inode_field /test/bin/tcc mode 0100755")
        cmds.append(f"write {debugfs_quote(gate_script)} /test/gate_script.sh")
        cmds.append("set_inode_field /test/gate_script.sh mode 0100755")
        cmds.append(f"write {debugfs_quote(persist_script)} /test/verify_persist.sh")
        cmds.append("set_inode_field /test/verify_persist.sh mode 0100755")

        # musl dynamic linker + libc.so + CRT + static archives
        cmds.append(f"write {debugfs_quote(ld_musl)} /test/lib/ld-musl-x86_64.so.1")
        cmds.append("set_inode_field /test/lib/ld-musl-x86_64.so.1 mode 0100755")
        cmds.append("symlink /test/lib/libc.so ld-musl-x86_64.so.1")

        musl_lib_files = (
            "crt1.o",
            "crti.o",
            "crtn.o",
            "Scrt1.o",
            "rcrt1.o",
            "libc.a",
            "libm.a",
            "libpthread.a",
            "libdl.a",
            "librt.a",
            "libcrypt.a",
            "libresolv.a",
            "libutil.a",
            "libxnet.a",
        )
        staged_libs = 1  # ld-musl-x86_64.so.1
        for fname in musl_lib_files:
            src = musl_lib_dir / fname
            if src.is_file():
                dst = f"/test/lib/{fname}"
                cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")
                staged_libs += 1

        # TinyCC runtime lib & internal headers
        cmds.append(f"write {debugfs_quote(libtcc1_a)} /test/lib/libtcc1.a")
        cmds.append("set_inode_field /test/lib/libtcc1.a mode 0100644")
        cmds.append(f"write {debugfs_quote(libtcc1_a)} /test/lib/tcc/libtcc1.a")
        cmds.append("set_inode_field /test/lib/tcc/libtcc1.a mode 0100644")

        tcc_headers = 0
        for src in sorted(tcc_include_dir.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(tcc_include_dir).as_posix()
            dst = f"/test/lib/tcc/include/{rel}"
            ensure_dir(str(Path(dst).parent))
            cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
            cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")
            tcc_headers += 1

        # musl system headers
        musl_headers = 0
        for src in sorted(musl_include_dir.rglob("*")):
            if src.is_symlink():
                rel = src.relative_to(musl_include_dir).as_posix()
                dst = f"/test/include/{rel}"
                ensure_dir(str(Path(dst).parent))
                cmds.append(f"symlink {debugfs_quote(dst)} {debugfs_quote(os.readlink(src))}")
                musl_headers += 1
            elif src.is_file():
                rel = src.relative_to(musl_include_dir).as_posix()
                dst = f"/test/include/{rel}"
                ensure_dir(str(Path(dst).parent))
                cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")
                musl_headers += 1

        cmd_file = td_path / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(
            ["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.move(str(tmp_img), str(disk_path))
        return {
            "staged_libs": staged_libs,
            "tcc_headers": tcc_headers,
            "musl_headers": musl_headers,
        }


def verify_ext3_clean(disk_path: Path, scratch_dir: Path, label: str) -> None:
    """Confirm quiescent journal and clean host e2fsck -fn on a scratch copy."""
    probe = stress_protocol.probe_journal(disk_path)
    if probe["journal_start"] != 0:
        raise RuntimeError(f"{label}: journal is not quiescent (journal_start={probe['journal_start']})")
    copy = scratch_dir / f"{label}-fsck.img"
    shutil.copyfile(disk_path, copy)
    try:
        stress_protocol.strip_private_journal_bits(copy)
        res = subprocess.run(
            ["e2fsck", "-fn", str(copy)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"{label}: e2fsck -fn failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    finally:
        copy.unlink(missing_ok=True)


class SerialSession:
    """Bidirectional QEMU COM1 serial session over stdin/stdout pipes."""

    def __init__(self, proc: subprocess.Popen[bytes], log_path: Path) -> None:
        self.proc = proc
        self.log_path = log_path
        self.buf = ""
        assert proc.stdout is not None and proc.stdin is not None
        self.fd_out = proc.stdout.fileno()
        self.stdin = proc.stdin
        os.set_blocking(self.fd_out, False)

    def _pump(self, timeout: float) -> None:
        rlist, _, _ = select.select([self.fd_out], [], [], max(0.0, timeout))
        if not rlist:
            return
        try:
            chunk = os.read(self.fd_out, 8192)
        except BlockingIOError:
            return
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="replace")
        self.buf += text
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(text)

    def wait_for(self, needle: str, timeout: float, start_pos: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            idx = self.buf.find(needle, start_pos)
            if idx >= 0:
                return idx + len(needle)
            if FATAL_RE.search(self.buf):
                raise RuntimeError(f"fatal marker observed while waiting for {needle!r}")
            if self.proc.poll() is not None:
                self._pump(0.05)
                idx = self.buf.find(needle, start_pos)
                if idx >= 0:
                    return idx + len(needle)
                raise RuntimeError(f"QEMU exited early while waiting for {needle!r}")
            self._pump(min(0.1, deadline - time.monotonic()))
        raise RuntimeError(f"timed out after {timeout:.1f}s waiting for {needle!r}")

    def wait_for_regex(self, pattern: re.Pattern[str], timeout: float, start_pos: int = 0) -> int:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            m = pattern.search(self.buf, start_pos)
            if m:
                return m.end()
            if FATAL_RE.search(self.buf):
                raise RuntimeError(f"fatal marker observed while waiting for {pattern.pattern!r}")
            if self.proc.poll() is not None:
                self._pump(0.05)
                m = pattern.search(self.buf, start_pos)
                if m:
                    return m.end()
                raise RuntimeError(f"QEMU exited early while waiting for {pattern.pattern!r}")
            self._pump(min(0.1, deadline - time.monotonic()))
        raise RuntimeError(f"timed out after {timeout:.1f}s waiting for {pattern.pattern!r}")

    def send(self, data: bytes) -> None:
        self.stdin.write(data)
        self.stdin.flush()

    def drain(self, duration: float) -> None:
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self._pump(min(0.05, end - time.monotonic()))


def qemu_cmd(esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str) -> list[str]:
    qemu = shutil.which("qemu-system-x86_64")
    if not qemu:
        raise RuntimeError("qemu-system-x86_64 not found in PATH")
    cmd = [
        qemu,
        "-bios",
        str(ovmf),
        "-drive",
        f"format=raw,file=fat:{esp},snapshot=on",
        "-drive",
        f"if=none,file={disk},format=raw,id=vdisk0,cache=writeback",
        "-device",
        "virtio-blk-pci,drive=vdisk0,logical_block_size=512,physical_block_size=512",
        "-m",
        mem,
        "-smp",
        str(cpus),
        "-vga",
        "std",
        "-no-reboot",
        "-no-shutdown",
        "-netdev",
        "user,id=net0,restrict=on,ipv6=off",
        "-device",
        "virtio-net-pci,netdev=net0,romfile=",
        "-display",
        "none",
        "-monitor",
        "none",
        "-serial",
        "stdio",
    ]
    if accel == "kvm":
        cmd += ["-accel", "kvm", "-cpu", CPU_MODEL + KVM_EXTRA_FEATURES]
    else:
        cmd += ["-cpu", CPU_MODEL]
    return cmd


def stop_qemu(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_boot1(
    esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str, timeout: int, run_dir: Path
) -> str:
    log_path = run_dir / "boot1.serial.log"
    err_path = run_dir / "boot1.qemu.stderr"
    log_path.write_text("", encoding="utf-8")
    with err_path.open("wb") as errf:
        proc = subprocess.Popen(
            qemu_cmd(esp, disk, ovmf, cpus, mem, accel),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
        )
        try:
            sess = SerialSession(proc, log_path)
            pos = sess.wait_for("BB-INTERACTIVE-READY", timeout)
            pos = sess.wait_for(PROMPT, 30, start_pos=pos)

            # Interactive compile-and-run over the live serial shell (short lines
            # so we never overrun the 16-byte 16550A UART RX FIFO).
            sess.send(b"echo '#include <stdio.h>' > /tmp/i.c\n")
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)
            sess.send(b"echo 'int main(){puts(\"TCC-INTERACTIVE-OK\");}' >> /tmp/i.c\n")
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)
            sess.send(b"tcc /tmp/i.c -o /tmp/i && /tmp/i || exit $?\n")
            pos = sess.wait_for("TCC-INTERACTIVE-OK", 20, start_pos=pos)
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)
            sess.send(b"touch /mnt/test/boot2.flag && sync || exit $?\n")
            pos = sess.wait_for(PROMPT, 15, start_pos=pos)
            sess.send(b"echo TCC-INTERACTIVE-DONE && exit 0\n")
            pos = sess.wait_for("TCC-INTERACTIVE-DONE", 15, start_pos=pos)
            sess.wait_for_regex(PID1_EXIT_RE, 20, start_pos=pos)
            sess.drain(0.3)
            return sess.buf
        finally:
            stop_qemu(proc)


def run_boot2(
    esp: Path, disk: Path, ovmf: Path, cpus: int, mem: str, accel: str, timeout: int, run_dir: Path
) -> str:
    log_path = run_dir / "boot2.serial.log"
    err_path = run_dir / "boot2.qemu.stderr"
    log_path.write_text("", encoding="utf-8")
    with err_path.open("wb") as errf:
        proc = subprocess.Popen(
            qemu_cmd(esp, disk, ovmf, cpus, mem, accel),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
        )
        try:
            sess = SerialSession(proc, log_path)
            pos = sess.wait_for("BB-BOOT2-DONE", timeout)
            sess.wait_for_regex(PID1_EXIT_RE, 20, start_pos=pos)
            sess.drain(0.3)
            return sess.buf
        finally:
            stop_qemu(proc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp", type=Path, default=ROOT / "esp-busybox")
    parser.add_argument(
        "--busybox",
        type=Path,
        default=ROOT / "target/conformance/build/busybox-dyn/busybox",
    )
    parser.add_argument(
        "--tcc-dir",
        type=Path,
        default=ROOT / "target/conformance/build/tcc",
    )
    parser.add_argument("--ovmf", default=None)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", default="512M")
    parser.add_argument("--accel", choices=("tcg", "kvm"), default="tcg")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "target/conformance/artifacts")
    args = parser.parse_args()

    try:
        check_host_tools()
        ovmf = find_ovmf(args.ovmf)
        if not (args.esp / "kernel.elf").is_file():
            raise RuntimeError(f"missing BusyBox gate kernel image: {args.esp / 'kernel.elf'}")
        if not args.busybox.is_file():
            raise RuntimeError(f"missing dynamic BusyBox binary: {args.busybox}")
        tcc_bin = args.tcc_dir / "tcc"
        libtcc1_a = args.tcc_dir / "libtcc1.a"
        tcc_include_dir = args.tcc_dir / "include"
        for required in (tcc_bin, libtcc1_a, tcc_include_dir):
            if not required.exists():
                raise RuntimeError(f"missing TCC build output: {required}")
        bb_interp = read_elf_interp(args.busybox.resolve())
        tcc_interp = read_elf_interp(tcc_bin.resolve())
        musl_include_dir, musl_lib_dir, ld_musl = resolve_musl_sysroot()
    except RuntimeError as err:
        print(f"TCC-GATE BLOCKED: {err}", file=sys.stderr)
        return 2

    args.artifacts.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="tcc-", dir=args.artifacts))
    disk_path = run_dir / "tcc-ext3.img"

    boot1_log = ""
    boot2_log = ""
    fsck_errors: list[str] = []
    stage_stats: dict[str, int] = {}
    try:
        stage_stats = build_disk_image(
            args.busybox.resolve(),
            tcc_bin.resolve(),
            libtcc1_a.resolve(),
            tcc_include_dir.resolve(),
            musl_include_dir.resolve(),
            musl_lib_dir.resolve(),
            ld_musl,
            disk_path,
        )
        boot1_log = run_boot1(
            args.esp.resolve(), disk_path, ovmf, args.cpus, args.mem, args.accel, args.timeout, run_dir
        )
        verify_ext3_clean(disk_path, run_dir, "boot1")
        verify_guest_elf_link_modes(disk_path, run_dir)
        boot2_log = run_boot2(
            args.esp.resolve(), disk_path, ovmf, args.cpus, args.mem, args.accel, args.timeout, run_dir
        )
        verify_ext3_clean(disk_path, run_dir, "boot2")
    except Exception as exc:  # noqa: BLE001 - preserve full diagnostics in artifact report
        fsck_errors.append(str(exc))
    finally:
        disk_path.unlink(missing_ok=True)

    ev = evaluate_tcc_logs(boot1_log, boot2_log)
    all_errors = list(ev.errors) + fsck_errors
    report = {
        "ok": not all_errors,
        "busybox_interp": bb_interp,
        "tcc_interp": tcc_interp,
        "musl_include_dir": str(musl_include_dir),
        "musl_lib_dir": str(musl_lib_dir),
        "ld_musl": str(ld_musl),
        "stage_stats": stage_stats,
        "cpus": args.cpus,
        "mem": args.mem,
        "accel": args.accel,
        "errors": all_errors,
        "artifacts": str(run_dir),
    }
    (run_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not all_errors:
        print(
            f"TCC-GATE OK (tcc={tcc_interp}, busybox={bb_interp}, "
            f"headers={stage_stats.get('musl_headers', 0)}+{stage_stats.get('tcc_headers', 0)}, "
            f"libs={stage_stats.get('staged_libs', 0)}, cpus={args.cpus}, accel={args.accel})"
        )
        return 0

    for err in all_errors:
        print(f"TCC-GATE ERROR: {err}", file=sys.stderr)
    print(f"TCC-GATE FAIL artifacts={run_dir}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
