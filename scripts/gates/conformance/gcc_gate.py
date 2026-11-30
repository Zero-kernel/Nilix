#!/usr/bin/env python3
"""Nilix Unmodified Host GCC + GNU Binutils (cc1/as/ld) Boot Gate Prototype.

Proves an unmodified host GCC toolchain (glibc-linked `gcc`, 41+ MiB `cc1`,
`collect2`, GNU `as`, GNU `ld`) runs end-to-end inside Nilix Ring-3 userspace
to compile, optimize (-O2), assemble, link, and execute C programs:

  1. Exercises `/proc/self/exe` (`readlink`), `mmap(MAP_STACK | MAP_NORESERVE)`,
     `clone(CLONE_VM | CLONE_VFORK | SIGCHLD)` (glibc `posix_spawn`),
     >16 MiB ELF execution (`cc1` ~42 MiB with >26 MiB `.text`), and 8 MiB stack.
  2. Stages a disposable 160 MiB Ext3 disk image containing:
     - Dynamic musl BusyBox (/mnt/test/bin/busybox)
     - Unmodified host `gcc`, `cc1`, `collect2`, `as`, `ld` + GCC CRT/libgcc/headers
     - Transitive host glibc shared libraries discovered via `ldd`
     - Host musl target headers & libs + guest `musl-gcc.specs`
  3. Boot 1 (2 vCPUs, 1024 MiB RAM):
     - Verifies `readlink /proc/self/exe` returns the canonical executable path.
     - Runs `gcc -v -specs /mnt/test/musl/musl-gcc.specs -O2 /tmp/hello.c -o /tmp/hello && /tmp/hello`.
     - Runs `-static` GCC compile & execution.
     - Compiles and links a multi-file C program with `-O2` (pthreads + fork + malloc/qsort).
     - Verifies clean Ext3 journal quiescence + host `e2fsck -fn`.

Exit codes:
  0 = GCC-GATE OK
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

MUSL_SPECS_TEMPLATE = """%rename cpp_options old_cpp_options

*cpp_options:
-nostdinc -isystem /mnt/test/musl/include -isystem include%s %(old_cpp_options)

*cc1:
%(cc1_cpu) -nostdinc -isystem /mnt/test/musl/include -isystem include%s

*link_libgcc:
-L/mnt/test/musl/lib -L .%s

*libgcc:
libgcc.a%s %:if-exists(libgcc_eh.a%s)

*lib:
-lc

*link_gcc_c_sequence:
%{static|static-pie:--start-group} %G %{!nolibc:%L} %{static|static-pie:--end-group}%{!static:%{!static-pie:%G}}

*startfile:
%{shared:;static:/mnt/test/musl/lib/crt1.o%s; static-pie:/mnt/test/musl/lib/rcrt1.o%s; pie:/mnt/test/musl/lib/Scrt1.o%s; :/mnt/test/musl/lib/crt1.o%s} /mnt/test/musl/lib/crti.o%s %{static:crtbeginT.o%s; shared|static-pie|pie:crtbeginS.o%s; :crtbegin.o%s}

*endfile:
%{static:crtend.o%s; shared|static-pie|pie:crtendS.o%s; :crtend.o%s} /mnt/test/musl/lib/crtn.o%s

*link:
%{!r:--build-id} --no-add-needed %{!static|static-pie:--eh-frame-hdr} --hash-style=gnu %{shared:-shared} %{!shared:%{!static:%{!static-pie:%{rdynamic:-export-dynamic} -dynamic-linker /lib/ld-musl-x86_64.so.1}} %{static:-static} %{static-pie:-static -pie --no-dynamic-linker -z text}}
"""

GATE_SCRIPT_SH = r"""#!/mnt/test/bin/busybox sh
set -eu

# Expose host-style /usr paths pointing into the staged Ext3 tree so unmodified
# host gcc/cc1/collect2/as/ld resolve their compiled-in paths seamlessly.
# (/usr and /usr/lib -> /mnt/test/lib are already created by busybox_init.c.)
ln -sf /mnt/test/usr/bin /usr/bin
ln -sf /mnt/test/usr/libexec /usr/libexec
export PATH="/usr/bin:/bin:/mnt/test/bin"

echo "=== [1/4] Verify /proc/self/exe ==="
self_exe="$(readlink /proc/self/exe)"
echo "PROC-SELF-EXE=$self_exe"
test "$self_exe" = "/mnt/test/bin/busybox"
echo "GCC-PROC-EXE-OK"

echo "=== [2/4] GCC version ==="
gcc --version | head -n 1

echo "=== [3/4] Compile & run dynamic hello.c with gcc -O2 ==="
cat <<'EOF' > /tmp/hello.c
#include <stdio.h>
#include <unistd.h>

int main(void) {
    char exe[256];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
    } else {
        exe[0] = '\0';
    }
    printf("GCC-HELLO-DYN-OK pid=%d calc=%d exe=%s\n", (int)getpid(), 6 * 7, exe);
    return 0;
}
EOF

gcc -v -specs /mnt/test/musl/musl-gcc.specs -O2 /tmp/hello.c -o /mnt/test/hello_dyn
out_dyn="$(/mnt/test/hello_dyn)"
echo "$out_dyn"
echo "$out_dyn" | grep -q '^GCC-HELLO-DYN-OK pid=[0-9][0-9]* calc=42 exe=/mnt/test/hello_dyn$'

echo "=== [4/4] Compile & run static + multi-file C app with gcc -O2 ==="
gcc -specs /mnt/test/musl/musl-gcc.specs -static -O2 /tmp/hello.c -o /mnt/test/hello_static
out_st="$(/mnt/test/hello_static)"
echo "$out_st"
echo "$out_st" | grep -q '^GCC-HELLO-DYN-OK pid=[0-9][0-9]* calc=42 exe=/mnt/test/hello_static$'
echo "GCC-HELLO-STATIC-OK"

cat <<'EOF' > /tmp/math_helper.c
int fib(int n) {
    if (n <= 1) return n;
    int a = 0, b = 1;
    for (int i = 2; i <= n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return b;
}
EOF

cat <<'EOF' > /tmp/app.c
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

extern int fib(int n);

static void *worker(void *arg) {
    int *p = (int *)arg;
    *p = fib(*p);
    return NULL;
}

static int vfork_exit_child(void *arg) {
    (void)arg;
    _exit(0);
}

int main(void) {
    int val = 10;
    pthread_t th;
    if (pthread_create(&th, NULL, worker, &val) != 0) return 1;
    if (pthread_join(th, NULL) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (pid == 0) _exit(val);
    int st = 0;
    if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) return 4;
    /* Verify exiting CLONE_VFORK|CLONE_VM child detaches shared VM before parent execve while unreaped. */
    pid_t holder = fork();
    if (holder < 0) return 5;
    if (holder == 0) {
        static char vstack[16384] __attribute__((aligned(16)));
        pid_t vc = clone(vfork_exit_child, vstack + sizeof(vstack), CLONE_VM | CLONE_VFORK | SIGCHLD, NULL);
        if (vc < 0) _exit(10);
        char *const argv_true[] = { "true", NULL };
        char *const envp_empty[] = { NULL };
        execve("/mnt/test/bin/busybox", argv_true, envp_empty);
        _exit(11);
    }
    int hst = 0;
    if (waitpid(holder, &hst, 0) != holder || !WIFEXITED(hst) || WEXITSTATUS(hst) != 0) return 6;
    printf("GCC-MULTIFILE-OK fib10=%d\n", WEXITSTATUS(st));
    return 0;
}
EOF

gcc -specs /mnt/test/musl/musl-gcc.specs -O2 -c /tmp/math_helper.c -o /tmp/math_helper.o
gcc -specs /mnt/test/musl/musl-gcc.specs -O2 -c /tmp/app.c -o /tmp/app.o
gcc -specs /mnt/test/musl/musl-gcc.specs -O2 /tmp/math_helper.o /tmp/app.o -o /mnt/test/gcc_app
app_out="$(/mnt/test/gcc_app)"
echo "$app_out"
test "$app_out" = "GCC-MULTIFILE-OK fib10=55"

sync
echo "GCC-SCRIPTED-OK"
"""


@dataclass(frozen=True)
class GccGateEval:
    ok: bool
    errors: tuple[str, ...]


def evaluate_gcc_log(boot1_log: str) -> GccGateEval:
    errors: list[str] = []
    m = FATAL_RE.search(boot1_log)
    if m:
        errors.append(f"boot1: fatal marker observed: {m.group(0)!r}")
    exits = [int(x) for x in PID1_EXIT_RE.findall(boot1_log)]
    if exits != [0]:
        errors.append(f"boot1: expected single PID 1 exit 0, observed {exits}")

    required = (
        ("GCC-PROC-EXE-OK", "/proc/self/exe check did not succeed"),
        ("GCC-HELLO-DYN-OK", "dynamic gcc -O2 hello.c compile & run did not succeed"),
        ("GCC-HELLO-STATIC-OK", "static gcc -O2 hello.c compile & run did not succeed"),
        ("GCC-MULTIFILE-OK fib10=55", "multi-file gcc -O2 compile/link/run did not succeed"),
        ("GCC-SCRIPTED-OK", "scripted GCC gate phase did not complete"),
        ("BB-SCRIPTED OK", "init did not report BB-SCRIPTED OK"),
    )
    for marker, reason in required:
        if marker not in boot1_log:
            errors.append(f"boot1: {reason} (missing {marker!r})")
    return GccGateEval(ok=not errors, errors=tuple(errors))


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


REQUIRED_HOST_TOOLS = ("readelf", "ldd", "mkfs.ext3", "debugfs", "dd", "e2fsck", "qemu-system-x86_64")


def check_host_tools(tools: tuple[str, ...] = REQUIRED_HOST_TOOLS) -> None:
    for tool in tools:
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found in PATH")


def read_elf_interp(binary: Path) -> str:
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


def debugfs_quote(arg: str | Path) -> str:
    """Quote a single token for e2fsprogs debugfs/libss (lib/ss/parse.c).

    Inside double quotes, libss copies backslashes literally (never as an
    escape character) and decodes doubled double-quotes ("") to a single ".
    """
    text = str(arg)
    if any(ch in text for ch in ("\n", "\r", "\0")):
        raise ValueError(f"debugfs argument contains control character: {text!r}")
    return '"' + text.replace('"', '""') + '"'


def host_to_guest_stage_path(host_path: Path | str) -> str:
    """Map a host filesystem path into the staged Ext3 `/test` tree.

    Unifies `/usr/lib/...` -> `/test/lib/...` and `/usr/lib64/...` -> `/test/lib64/...`
    so distros that place GCC helpers (`cc1`, `collect2`, `liblto_plugin.so`) under
    `/usr/lib/gcc/...` never create a real `/test/usr/lib` directory that collides
    with the `/test/usr/lib -> /mnt/test/lib` symlink.
    """
    posix = host_path.as_posix() if isinstance(host_path, Path) else str(host_path)
    if posix == "/usr/lib" or posix.startswith("/usr/lib/"):
        return "/test/lib" + posix[len("/usr/lib") :]
    if posix == "/usr/lib64" or posix.startswith("/usr/lib64/"):
        return "/test/lib64" + posix[len("/usr/lib64") :]
    return "/test" + posix


def verify_guest_elf_link_modes(disk_path: Path, scratch_dir: Path) -> None:
    dyn_out = scratch_dir / "guest_hello_dyn.elf"
    static_out = scratch_dir / "guest_hello_static.elf"
    try:
        for img_path, host_out in (
            ("/test/hello_dyn", dyn_out),
            ("/test/hello_static", static_out),
        ):
            res = subprocess.run(
                ["debugfs", "-R", f"dump {debugfs_quote(img_path)} {debugfs_quote(host_out)}", str(disk_path)],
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
    inc_candidates += [Path("/usr/x86_64-linux-musl/include"), Path("/usr/include/x86_64-linux-musl")]
    lib_candidates += [Path("/usr/x86_64-linux-musl/lib64"), Path("/usr/x86_64-linux-musl/lib"), Path("/usr/lib/x86_64-linux-musl")]
    inc_dir = next((p for p in inc_candidates if (p / "stdio.h").is_file()), None)
    lib_dir = next((p for p in lib_candidates if (p / "crt1.o").is_file() and (p / "libc.a").is_file()), None)
    if not inc_dir or not lib_dir:
        raise RuntimeError("musl include/lib sysroot not found")
    ld_musl = next(
        (p.resolve() for p in (lib_dir / "ld-musl-x86_64.so.1", Path("/lib/ld-musl-x86_64.so.1"), Path("/usr/lib/ld-musl-x86_64.so.1")) if p.is_file()),
        None,
    )
    if not ld_musl:
        raise RuntimeError("ld-musl-x86_64.so.1 not found")
    return inc_dir, lib_dir, ld_musl


def resolve_host_gcc() -> dict[str, Path]:
    gcc_bin = shutil.which("gcc")
    as_bin = shutil.which("as")
    ld_bin = shutil.which("ld")
    if not gcc_bin or not as_bin or not ld_bin:
        raise RuntimeError("host gcc, as, or ld not found in PATH")
    cc1 = Path(subprocess.check_output([gcc_bin, "-print-prog-name=cc1"], text=True).strip())
    collect2 = Path(subprocess.check_output([gcc_bin, "-print-prog-name=collect2"], text=True).strip())
    libgcc = Path(subprocess.check_output([gcc_bin, "-print-libgcc-file-name"], text=True).strip())
    for p in (cc1, collect2, libgcc):
        if not p.is_file():
            raise RuntimeError(f"missing GCC component: {p}")
    return {
        "gcc": Path(gcc_bin),
        "as": Path(as_bin),
        "ld": Path(ld_bin),
        "cc1": cc1,
        "collect2": collect2,
        "gcc_libdir": libgcc.parent,
    }


def collect_shared_libraries(binaries: list[Path]) -> dict[str, Path]:
    libs: dict[str, Path] = {}
    for binary in binaries:
        real = binary.resolve()
        interp = read_elf_interp(real)
        interp_path = Path(interp)
        if not interp_path.is_file():
            alt = Path("/usr" + interp)
            if alt.is_file():
                interp_path = alt
            else:
                raise RuntimeError(f"cannot locate dynamic linker {interp!r} for {real}")
        libs[interp] = interp_path.resolve()
        ldd = subprocess.run(["ldd", str(real)], capture_output=True, text=True, check=False)
        for line in ldd.stdout.splitlines():
            m = re.search(r"=>\s*(\S+)\s*\(", line)
            if m:
                dep = Path(m.group(1))
                if dep.is_file():
                    libs[m.group(1)] = dep.resolve()
    return libs


def build_disk_image(
    busybox_bin: Path,
    gcc_info: dict[str, Path],
    libs: dict[str, Path],
    musl_include_dir: Path,
    musl_lib_dir: Path,
    ld_musl: Path,
    disk_path: Path,
    size_mb: int = 160,
) -> None:
    for tool in ("mkfs.ext3", "debugfs", "dd", "e2fsck", "readelf", "ldd"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found in PATH")

    disk_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gcc-img-", dir=disk_path.parent) as td:
        td_path = Path(td)
        gate_script = td_path / "gate_script.sh"
        specs_file = td_path / "musl-gcc.specs"
        gate_script.write_text(GATE_SCRIPT_SH, encoding="utf-8")
        specs_file.write_text(MUSL_SPECS_TEMPLATE, encoding="utf-8")
        os.chmod(gate_script, 0o755)

        tmp_img = td_path / "gcc.img"
        subprocess.run(["dd", "if=/dev/zero", f"of={tmp_img}", "bs=1M", f"count={size_mb}", "status=none"], check=True)
        subprocess.run(["mkfs.ext3", "-q", "-F", "-b", "4096", "-I", "256", "-J", "size=4", "-L", "nilix-gcc", str(tmp_img)], check=True)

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
        ensure_dir("/test/lib")
        ensure_dir("/test/lib64")
        ensure_dir("/test/usr/bin")
        ensure_dir("/test/usr/libexec")
        ensure_dir("/test/musl/include")
        ensure_dir("/test/musl/lib")

        cmds.append(f"write {debugfs_quote(busybox_bin)} {debugfs_quote('/test/bin/busybox')}")
        cmds.append(f"set_inode_field {debugfs_quote('/test/bin/busybox')} mode 0100755")
        cmds.append(f"write {debugfs_quote(gate_script)} {debugfs_quote('/test/gate_script.sh')}")
        cmds.append(f"set_inode_field {debugfs_quote('/test/gate_script.sh')} mode 0100755")
        cmds.append(f"write {debugfs_quote(specs_file)} {debugfs_quote('/test/musl/musl-gcc.specs')}")
        cmds.append(f"set_inode_field {debugfs_quote('/test/musl/musl-gcc.specs')} mode 0100644")

        # Stage host gcc, as, ld, cc1, collect2 via unified host->guest staging paths
        for key in ("gcc", "as", "ld"):
            src = gcc_info[key].resolve()
            dst = f"/test/usr/bin/{key}"
            cmds.append(f"write {debugfs_quote(src)} {debugfs_quote(dst)}")
            cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100755")

        for key in ("cc1", "collect2"):
            orig = gcc_info[key]
            dst = host_to_guest_stage_path(orig)
            ensure_dir(str(Path(dst).parent))
            cmds.append(f"write {debugfs_quote(orig.resolve())} {debugfs_quote(dst)}")
            cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100755")

        lto_plugin = gcc_info["cc1"].parent / "liblto_plugin.so"
        if lto_plugin.is_file():
            dst = host_to_guest_stage_path(lto_plugin)
            ensure_dir(str(Path(dst).parent))
            cmds.append(f"write {debugfs_quote(lto_plugin.resolve())} {debugfs_quote(dst)}")
            cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100755")

        # Expose /mnt/test/usr/lib -> /mnt/test/lib so gcc's relative
        # /proc/self/exe-derived `-iprefix ../lib/gcc/...` resolves libgcc/CRT
        # and Debian/Ubuntu `/usr/lib/gcc/...` helpers without directory collision.
        cmds.append(f"symlink {debugfs_quote('/test/usr/lib')} {debugfs_quote('/mnt/test/lib')}")

        # Stage GCC CRT objects, libgcc, and compiler-internal include headers
        # under /test/lib/... so /usr/lib -> /mnt/test/lib exposes /usr/lib/gcc/...
        gcc_libdir = gcc_info["gcc_libdir"]
        dst_gcc_libdir = host_to_guest_stage_path(gcc_libdir)
        ensure_dir(dst_gcc_libdir)
        for fname in ("crtbegin.o", "crtbeginS.o", "crtbeginT.o", "crtend.o", "crtendS.o", "libgcc.a", "libgcc_eh.a"):
            src = gcc_libdir / fname
            if src.is_file():
                dst = f"{dst_gcc_libdir}/{fname}"
                cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")
        gcc_inc = gcc_libdir / "include"
        if gcc_inc.is_dir():
            for src in sorted(gcc_inc.rglob("*")):
                if src.is_file():
                    rel = src.relative_to(gcc_inc).as_posix()
                    dst = f"{dst_gcc_libdir}/include/{rel}"
                    ensure_dir(str(Path(dst).parent))
                    cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                    cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")

        # Stage transitive shared libraries (glibc + musl ld.so)
        for guest_path, real_src in sorted(libs.items()):
            dst = host_to_guest_stage_path(guest_path)
            ensure_dir(str(Path(dst).parent))
            cmds.append(f"write {debugfs_quote(real_src)} {debugfs_quote(dst)}")
            cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100755")

        # Stage musl target libs & headers
        cmds.append(f"write {debugfs_quote(ld_musl)} {debugfs_quote('/test/musl/lib/ld-musl-x86_64.so.1')}")
        cmds.append(f"set_inode_field {debugfs_quote('/test/musl/lib/ld-musl-x86_64.so.1')} mode 0100755")
        cmds.append(f"symlink {debugfs_quote('/test/musl/lib/libc.so')} {debugfs_quote('ld-musl-x86_64.so.1')}")
        for fname in ("crt1.o", "crti.o", "crtn.o", "Scrt1.o", "rcrt1.o", "libc.a", "libm.a", "libpthread.a", "libdl.a", "librt.a"):
            src = musl_lib_dir / fname
            if src.is_file():
                dst = f"/test/musl/lib/{fname}"
                cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")
        for src in sorted(musl_include_dir.rglob("*")):
            if src.is_symlink():
                rel = src.relative_to(musl_include_dir).as_posix()
                dst = f"/test/musl/include/{rel}"
                ensure_dir(str(Path(dst).parent))
                cmds.append(f"symlink {debugfs_quote(dst)} {debugfs_quote(os.readlink(src))}")
            elif src.is_file():
                rel = src.relative_to(musl_include_dir).as_posix()
                dst = f"/test/musl/include/{rel}"
                ensure_dir(str(Path(dst).parent))
                cmds.append(f"write {debugfs_quote(src.resolve())} {debugfs_quote(dst)}")
                cmds.append(f"set_inode_field {debugfs_quote(dst)} mode 0100644")

        cmd_file = td_path / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.move(str(tmp_img), str(disk_path))


def verify_ext3_clean(disk_path: Path, scratch_dir: Path, label: str) -> None:
    probe = stress_protocol.probe_journal(disk_path)
    if probe["journal_start"] != 0:
        raise RuntimeError(f"{label}: journal is not quiescent (journal_start={probe['journal_start']})")
    copy = scratch_dir / f"{label}-fsck.img"
    shutil.copyfile(disk_path, copy)
    try:
        stress_protocol.strip_private_journal_bits(copy)
        res = subprocess.run(["e2fsck", "-fn", str(copy)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"{label}: e2fsck -fn failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    finally:
        copy.unlink(missing_ok=True)


class SerialSession:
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


def run_boot(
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
            sess.send(b"exit 0\n")
            sess.wait_for_regex(PID1_EXIT_RE, 20, start_pos=pos)
            sess.drain(0.3)
            return sess.buf
        finally:
            stop_qemu(proc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esp", type=Path, default=ROOT / "esp-busybox")
    parser.add_argument("--busybox", type=Path, default=ROOT / "target/conformance/build/busybox-dyn/busybox")
    parser.add_argument("--ovmf", default=None)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", default="1024M")
    parser.add_argument("--accel", choices=("tcg", "kvm"), default="tcg")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "target/conformance/artifacts")
    args = parser.parse_args()

    try:
        check_host_tools()
        ovmf = find_ovmf(args.ovmf)
        if not (args.esp / "kernel.elf").is_file():
            raise RuntimeError(f"missing BusyBox gate kernel image: {args.esp / 'kernel.elf'}")
        if not args.busybox.is_file():
            raise RuntimeError(f"missing dynamic BusyBox binary: {args.busybox}")
        gcc_info = resolve_host_gcc()
        musl_include_dir, musl_lib_dir, ld_musl = resolve_musl_sysroot()
        bins = [args.busybox.resolve(), gcc_info["gcc"], gcc_info["cc1"], gcc_info["collect2"], gcc_info["as"], gcc_info["ld"]]
        libs = collect_shared_libraries(bins)
    except RuntimeError as err:
        print(f"GCC-GATE BLOCKED: {err}", file=sys.stderr)
        return 2

    args.artifacts.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="gcc-", dir=args.artifacts))
    disk_path = run_dir / "gcc-ext3.img"

    boot1_log = ""
    extra_errors: list[str] = []
    try:
        build_disk_image(args.busybox.resolve(), gcc_info, libs, musl_include_dir, musl_lib_dir, ld_musl, disk_path)
        boot1_log = run_boot(args.esp.resolve(), disk_path, ovmf, args.cpus, args.mem, args.accel, args.timeout, run_dir)
        verify_ext3_clean(disk_path, run_dir, "boot1")
        verify_guest_elf_link_modes(disk_path, run_dir)
    except Exception as exc:  # noqa: BLE001
        extra_errors.append(str(exc))
        log_file = run_dir / "boot1.serial.log"
        if not boot1_log and log_file.is_file():
            boot1_log = log_file.read_text(encoding="utf-8", errors="replace")
    finally:
        disk_path.unlink(missing_ok=True)

    ev = evaluate_gcc_log(boot1_log)
    all_errors = list(ev.errors) + extra_errors
    report = {
        "ok": not all_errors,
        "cc1_bytes": gcc_info["cc1"].resolve().stat().st_size,
        "staged_libs": len(libs),
        "cpus": args.cpus,
        "mem": args.mem,
        "accel": args.accel,
        "errors": all_errors,
        "artifacts": str(run_dir),
    }
    (run_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not all_errors:
        print(
            f"GCC-GATE OK (cc1={gcc_info['cc1'].resolve().stat().st_size}B, "
            f"libs={len(libs)}, cpus={args.cpus}, mem={args.mem}, accel={args.accel})"
        )
        return 0

    for err in all_errors:
        print(f"GCC-GATE ERROR: {err}", file=sys.stderr)
    print(f"GCC-GATE FAIL artifacts={run_dir}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
