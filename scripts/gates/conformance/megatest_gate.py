#!/usr/bin/env python3
"""Nilix OS automated KVM megatest & regression CI gate (Dimensions 1-7).

Builds or reuses a deterministic Debian 13 (glibc 2.41) test image containing
the current kernel/bootloader (`esp/`), injects self-contained verification
suites into its Ext3 root partition, and executes fail-closed KVM runs:

  - regression : P0/P1/P2 kernel regressions (quotactl_fd /proc deadlock,
                 #UD/#DE/#GP/SIGSEGV signal delivery & siglongjmp, stress-ng,
                 iperf3 TCP/UDP, TCP_MAXSEG, TCP/UDP MSG_PEEK, epoll O_PATH,
                 memfd F_SEAL_EXEC W^X & MFD_NOEXEC_SEAL, namespaces, 8-thread
                 hot-mutex futex stability, SquashFS+OverlayFS MAP_SHARED).
  - headless   : UEFI `-vga none` serial-only boot without GOP.
  - storage    : fio Ext3 matrix, fsx 5000-op byte-for-byte torture (incl. mmap),
                 4-worker fsstress, and OverlayFS copy-up/whiteout/opaque/rename.
  - powercut   : 2-round consecutive untouched-disk SIGKILL instant power-cut
                 Ext3 crash recovery (100/100 fsynced SHA-256 verification).
  - bench      : hackbench, schbench-style wakeup latency, lmbench micro-suite.
  - trinity    : Multi-worker Trinity syscall fuzzing (0 panics / 0 deadlocks).
  - kselftest  : Upstream Linux 6.12 kselftest regression subset (optional/full).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD_GLIBC_SCRIPT = ROOT / "scripts/iso/build_glibc_image.py"

OVMF_CODE_CANDIDATES = [
    "/usr/share/edk2/ovmf/OVMF_CODE.fd",
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
    "/usr/share/OVMF/OVMF_CODE.fd",
    "/usr/share/qemu/OVMF.fd",
]
OVMF_VARS_CANDIDATES = [
    "/usr/share/edk2/ovmf/OVMF_VARS.fd",
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
    "/usr/share/OVMF/OVMF_VARS.fd",
]

EXTRA_PKGS = [
    "stress-ng",
    "fio",
    "rt-tests",
    "iperf3",
    "trinity",
    "e2fsprogs",
    "psmisc",
    "python3",
    "gcc",
    "libc6-dev",
    "make",
    "libcap-dev",
    "squashfs-tools",
]

PANIC_RE = re.compile(
    r"(KERNEL PANIC|!!! PANIC|\[DOUBLE FAULT\]|DEADLOCK DETECTED|\bBUG: |fatal runtime error|panicked at )",
    re.IGNORECASE | re.ASCII,
)


def _is_ascii_word_byte(b: int) -> bool:
    return (
        (0x30 <= b <= 0x39)
        or (0x41 <= b <= 0x5A)
        or (0x61 <= b <= 0x7A)
        or b == 0x5F
    )


def _panic_scan_window(buf: bytearray, chunk_len: int) -> bytes:
    """Return a bounded tail slice preserving word-boundary context at its left edge."""
    start = max(0, len(buf) - chunk_len - 64)
    tail = bytes(buf[start:])
    if start > 0 and _is_ascii_word_byte(buf[start - 1]):
        return b"x" + tail
    return tail


def find_first(paths: list[str]) -> str | None:
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def get_part_offset_bytes(img: Path, part_num: int = 2) -> int:
    out = subprocess.check_output(["sfdisk", "-J", str(img)], text=True)
    data = json.loads(out)
    parts = data["partitiontable"]["partitions"]
    return int(parts[part_num - 1]["start"]) * 512


def fsync_file(path: Path) -> None:
    """Flush dirty host page cache for a disk image before QEMU opens it."""
    with open(path, "r+b") as f:
        f.flush()
        os.fsync(f.fileno())


def inject_files(img: Path, injections: list[tuple[Path, str, int]]) -> None:
    """Inject (host_path, guest_path, mode_octal) into Ext3 partition 2 via debugfs."""
    if not injections:
        return
    offset = get_part_offset_bytes(img, 2)
    part_img = img.with_suffix(".p2.ext3")
    part_size = ((img.stat().st_size - offset - 34 * 512) // 4096) * 4096
    with open(img, "rb") as src, open(part_img, "wb") as dst:
        src.seek(offset)
        remaining = part_size
        buf_sz = 4 * 1024 * 1024
        while remaining > 0:
            chunk = src.read(min(buf_sz, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)

    cmds: list[str] = []
    checked_dirs: set[str] = set()
    for _, guest_path, _ in injections:
        parts = guest_path.strip("/").split("/")[:-1]
        cur = ""
        for p in parts:
            cur += "/" + p
            if cur not in checked_dirs:
                checked_dirs.add(cur)
                res = subprocess.run(
                    ["debugfs", "-R", f"stat {cur}", str(part_img)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0 or "Inode:" not in res.stdout:
                    cmds.append(f"mkdir {cur}")

    for host_path, guest_path, mode in injections:
        cmds.append(f"rm {guest_path}")
        cmds.append(f"write {host_path} {guest_path}")
        cmds.append(f"sif {guest_path} mode 0{0o100000 | mode:o}")

    cmd_file = img.with_suffix(".debugfs")
    cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
    subprocess.run(
        ["debugfs", "-w", "-f", str(cmd_file), str(part_img)],
        check=True,
        capture_output=True,
    )
    cmd_file.unlink(missing_ok=True)

    with open(part_img, "rb") as src, open(img, "r+b") as dst:
        buf_sz = 4 * 1024 * 1024
        pos = 0
        while True:
            src_chunk = src.read(buf_sz)
            if not src_chunk:
                break
            dst.seek(offset + pos)
            dst_chunk = dst.read(len(src_chunk))
            if dst_chunk != src_chunk:
                dst.seek(offset + pos)
                dst.write(src_chunk)
            pos += len(src_chunk)
        dst.flush()
        os.fsync(dst.fileno())
    part_img.unlink(missing_ok=True)


def run_kvm_boot(
    *,
    base_img: Path,
    work_dir: Path,
    log_path: Path,
    script_path: Path | None = None,
    injections: list[tuple[Path, str, int]] | None = None,
    reuse_disk: Path | None = None,
    smp: int = 4,
    mem: int = 2048,
    vga: str = "std",
    cpu: str = "Skylake-Client",
    timeout: int = 240,
    done_marker: str = "MEGATEST_SUITE_DONE",
    powercut_marker: str | None = None,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    disk = reuse_disk if reuse_disk is not None else (work_dir / "run_disk.img")
    if reuse_disk is None:
        shutil.copyfile(base_img, disk)

    all_inj: list[tuple[Path, str, int]] = []
    if script_path is not None:
        all_inj.append((script_path.resolve(), "/etc/nilix/boot-script.sh", 0o755))
    if injections:
        all_inj.extend(injections)
    if all_inj:
        inject_files(disk, all_inj)
    elif reuse_disk is None:
        fsync_file(disk)

    ovmf_code = find_first(OVMF_CODE_CANDIDATES)
    ovmf_vars_src = find_first(OVMF_VARS_CANDIDATES)
    if not ovmf_code:
        raise RuntimeError("OVMF_CODE.fd not found")
    ovmf_vars = work_dir / "OVMF_VARS.fd"
    if ovmf_vars_src:
        shutil.copyfile(ovmf_vars_src, ovmf_vars)

    has_kvm = os.path.exists("/dev/kvm") and os.access("/dev/kvm", os.R_OK | os.W_OK)
    accel = "kvm:tcg" if has_kvm else "tcg"
    eff_cpu = cpu if has_kvm else "Skylake-Client"

    qemu_cmd = [
        "qemu-system-x86_64",
        "-machine", f"q35,accel={accel}",
        "-cpu", eff_cpu,
        "-smp", str(smp),
        "-m", str(mem),
        "-nographic",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-drive", f"if=pflash,format=raw,readonly=on,file={ovmf_code}",
    ]
    if ovmf_vars_src:
        qemu_cmd += ["-drive", f"if=pflash,format=raw,file={ovmf_vars}"]
    qemu_cmd += [
        "-vga", vga,
        "-drive", f"id=rootdisk,file={disk},format=raw,if=none",
        "-device", "virtio-blk-pci,drive=rootdisk,bootindex=1",
        "-netdev", "user,id=net0",
        "-device", "virtio-net-pci,netdev=net0",
    ]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(
        f"[megatest] KVM boot accel={accel} cpu={eff_cpu} smp={smp} mem={mem}M "
        f"vga={vga} timeout={timeout}s -> {log_path.name}",
        flush=True,
    )

    proc = subprocess.Popen(
        qemu_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    deadline = time.monotonic() + timeout
    buf = bytearray()
    done_b = done_marker.encode()
    pcut_b = powercut_marker.encode() if powercut_marker else None
    saw_done = False
    saw_powercut = False
    saw_panic = False
    timed_out = False

    with open(log_path, "wb") as lf:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            r, _, _ = select.select([fd], [], [], min(0.5, deadline - now))
            if r:
                chunk = os.read(fd, 8192)
                if not chunk:
                    break
                lf.write(chunk)
                lf.flush()
                buf.extend(chunk)
                tail = buf[-16384:]
                if pcut_b and pcut_b in tail:
                    saw_powercut = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    break
                if done_b in tail:
                    saw_done = True
                    # Drain any trailing panic/diagnostic lines emitted right after done_marker.
                    drain_until = time.monotonic() + 0.3
                    while True:
                        rem = drain_until - time.monotonic()
                        if rem <= 0:
                            break
                        dr, _, _ = select.select([fd], [], [], rem)
                        if not dr:
                            break
                        extra = os.read(fd, 8192)
                        if not extra:
                            break
                        lf.write(extra)
                        lf.flush()
                        buf.extend(extra)
                    break
                if not saw_panic:
                    window = _panic_scan_window(buf, len(chunk))
                    if PANIC_RE.search(window.decode("utf-8", errors="replace")):
                        saw_panic = True
                        deadline = min(deadline, time.monotonic() + 2.0)
            elif proc.poll() is not None:
                break

    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()

    if reuse_disk is None:
        disk.unlink(missing_ok=True)

    elapsed = round(time.monotonic() - t0, 2)
    text = buf.decode("utf-8", errors="replace")
    # The final read may contain both the completion marker and a panic.
    saw_panic = saw_panic or bool(PANIC_RE.search(text))
    print(
        f"[megatest] Boot finished in {elapsed}s: done={saw_done} "
        f"powercut={saw_powercut} panic={saw_panic} timeout={timed_out}",
        flush=True,
    )
    return {
        "done": saw_done,
        "powercut": saw_powercut,
        "panic": saw_panic,
        "timeout": timed_out,
        "elapsed_s": elapsed,
        "text": text,
    }


# ---------------------------------------------------------------------------
# Guest test scripts
# ---------------------------------------------------------------------------

REGRESSION_SCRIPT = r"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
export LIBMOUNT_FORCE_MOUNT2=always
mkdir -p /var/tmp/ci_reg && cd /var/tmp/ci_reg

FAILS=0
record_check() {
    name="$1"
    ok="$2"
    if [ "$ok" = "0" ]; then
        echo "GATE_CHECK PASS $name"
    else
        echo "GATE_CHECK FAIL $name"
        FAILS=$((FAILS + 1))
    fi
}

echo "=== [1] /proc/cpuinfo multi-CPU & flags ==="
NCPU_PROC=$(grep -c "^processor" /proc/cpuinfo)
HAS_SSE2=$(grep -c "sse2" /proc/cpuinfo)
HAS_AVX512=$(grep -c "avx512" /proc/cpuinfo)
echo "cpuinfo: cpus=$NCPU_PROC sse2=$HAS_SSE2 avx512=$HAS_AVX512"
if [ "$NCPU_PROC" -ge 2 ] && [ "$HAS_SSE2" -ge 1 ] && [ "$HAS_AVX512" -eq 0 ]; then
    record_check cpuinfo_flags 0
else
    record_check cpuinfo_flags 1
fi

echo "=== [2] P0/P1/P2 C Kernel ABI Regression Suite ==="
cat <<'EOF' > ci_abi.c
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef __NR_quotactl_fd
#define __NR_quotactl_fd 443
#endif
#ifndef MFD_NOEXEC_SEAL
#define MFD_NOEXEC_SEAL 0x0008U
#endif
#ifndef MFD_EXEC
#define MFD_EXEC 0x0010U
#endif
#ifndef F_SEAL_EXEC
#define F_SEAL_EXEC 0x0020
#endif

static sigjmp_buf g_jmp;
static volatile int g_sig = 0, g_code = 0, g_hits = 0;
static volatile void *g_addr = NULL;
static volatile void *g_segv_page = NULL;

static void trap_handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    g_sig = sig;
    g_code = si ? si->si_code : -1;
    g_addr = si ? si->si_addr : NULL;
    siglongjmp(g_jmp, 1);
}

static void segv_mprotect_handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    g_sig = sig;
    g_code = si ? si->si_code : -1;
    g_addr = si ? si->si_addr : NULL;
    g_hits++;
    if (g_segv_page && g_hits == 1) {
        mprotect((void *)g_segv_page, 4096, PROT_READ | PROT_WRITE);
    } else {
        _exit(99);
    }
}

static pthread_mutex_t hot_mu = PTHREAD_MUTEX_INITIALIZER;
static volatile int hot_stop = 0;
static uint64_t hot_last_ns = 0;
static volatile int hot_bad_time = 0;

static void *hot_worker(void *arg) {
    (void)arg;
    while (!hot_stop) {
        pthread_mutex_lock(&hot_mu);
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
        if (ns < hot_last_ns) hot_bad_time = 1;
        hot_last_ns = ns;
        pthread_mutex_unlock(&hot_mu);
    }
    return NULL;
}

static int check(const char *name, int cond) {
    printf("GATE_CHECK %s %s\n", cond ? "PASS" : "FAIL", name);
    fflush(stdout);
    return cond ? 0 : 1;
}

int main(void) {
    int fails = 0;

    /* 1. P0: quotactl_fd on /proc/self/cmdline must not deadlock PROCESS_TABLE */
    int pfd = open("/proc/self/cmdline", O_RDONLY);
    int q_ok = (pfd >= 0);
    for (int i = 0; i < 64 && q_ok; i++) {
        long r = syscall(__NR_quotactl_fd, pfd, 0x800001, 0, NULL);
        if (r == 0) q_ok = 0;
    }
    if (pfd >= 0) close(pfd);
    fails += check("p0_quotactl_fd_proc_no_deadlock", q_ok);

    /* 2. P1: #UD (SIGILL), #DE (SIGFPE), #GP (SIGSEGV SI_KERNEL) + siglongjmp */
    struct sigaction sa = {0};
    sa.sa_sigaction = trap_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);

    int ill_ok = 1;
    for (int i = 0; i < 3; i++) {
        g_sig = 0;
        if (sigsetjmp(g_jmp, 1) == 0) __asm__ volatile("ud2");
        if (g_sig != SIGILL) ill_ok = 0;
    }
    fails += check("p1_sigill_siglongjmp", ill_ok);

    int fpe_ok = 1;
    for (int i = 0; i < 3; i++) {
        g_sig = 0;
        if (sigsetjmp(g_jmp, 1) == 0) {
            volatile int a = 42, b = 0;
            volatile int c = a / b;
            (void)c;
        }
        if (g_sig != SIGFPE) fpe_ok = 0;
    }
    fails += check("p1_sigfpe_siglongjmp", fpe_ok);

    g_sig = 0; g_code = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {
        volatile char *bad = (volatile char *)0x5555555555555555ULL;
        (void)*bad;
    }
    int gp_ok = (g_sig == SIGSEGV && g_code == 0x80);
    g_sig = 0; g_code = 0;
    if (sigsetjmp(g_jmp, 1) == 0) __asm__ volatile("hlt");
    gp_ok = gp_ok && (g_sig == SIGSEGV && g_code == 0x80);
    fails += check("p1_gp_sigsegv_si_kernel", gp_ok);

    /* 3. P1: SIGSEGV mprotect recovery with exact si_addr */
    sa.sa_sigaction = segv_mprotect_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    volatile unsigned char *p = mmap(NULL, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g_segv_page = (void *)p;
    g_sig = 0; g_code = 0; g_addr = NULL; g_hits = 0;
    __asm__ volatile("" ::: "memory");
    p[123] = 0xAB;
    __asm__ volatile("" ::: "memory");
    fails += check("p1_sigsegv_mprotect_recovery",
                   g_hits == 1 && g_sig == SIGSEGV && g_addr == (void *)(p + 123) && p[123] == 0xAB);
    munmap((void *)p, 4096);

    /* 4. P1: TCP_MAXSEG + TCP >64KiB stream partial send + TCP/UDP MSG_PEEK */
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(15601);
    bind(srv, (struct sockaddr *)&a, sizeof(a));
    listen(srv, 4);
    int cli = socket(AF_INET, SOCK_STREAM, 0);
    connect(cli, (struct sockaddr *)&a, sizeof(a));
    int acc = accept(srv, NULL, NULL);
    int mss = -1; socklen_t sl = sizeof(mss);
    int gr = getsockopt(cli, IPPROTO_TCP, TCP_MAXSEG, &mss, &sl);
    fails += check("p1_tcp_maxseg", gr == 0 && mss >= 88);

    char b1[16] = {0}, b2[16] = {0};
    send(cli, "HELLO_PEEK", 10, 0);
    ssize_t n1 = recv(acc, b1, 10, MSG_PEEK);
    ssize_t n2 = recv(acc, b2, 10, 0);
    fails += check("p1_tcp_msg_peek",
                   n1 == 10 && n2 == 10 && memcmp(b1, "HELLO_PEEK", 10) == 0 && memcmp(b2, "HELLO_PEEK", 10) == 0);

    /* > 64 KiB stream send must return partial bytes, never EMSGSIZE */
    size_t big_sz = 131072;
    char *big = malloc(big_sz);
    memset(big, 0x42, big_sz);
    ssize_t big_sent = send(cli, big, big_sz, MSG_DONTWAIT);
    fails += check("p1_tcp_large_stream_partial_send", big_sent > 0 && big_sent <= (ssize_t)big_sz);
    free(big);
    close(acc); close(cli); close(srv);

    int u1 = socket(AF_INET, SOCK_DGRAM, 0);
    int u2 = socket(AF_INET, SOCK_DGRAM, 0);
    a.sin_port = htons(15602);
    bind(u1, (struct sockaddr *)&a, sizeof(a));
    sendto(u2, "UDPPEEK", 7, 0, (struct sockaddr *)&a, sizeof(a));
    memset(b1, 0, sizeof(b1)); memset(b2, 0, sizeof(b2));
    n1 = recvfrom(u1, b1, 16, MSG_PEEK, NULL, NULL);
    n2 = recvfrom(u1, b2, 16, 0, NULL, NULL);
    fails += check("p1_udp_msg_peek",
                   n1 == 7 && n2 == 7 && memcmp(b1, "UDPPEEK", 7) == 0 && memcmp(b2, "UDPPEEK", 7) == 0);
    close(u1); close(u2);

    /* 5. P2: epoll_ctl(O_PATH) -> EBADF */
    int ep = epoll_create1(0);
    int opfd = open("/etc/passwd", O_PATH);
    struct epoll_event ev = { .events = EPOLLIN, .data.fd = opfd };
    errno = 0;
    int er = epoll_ctl(ep, EPOLL_CTL_ADD, opfd, &ev);
    fails += check("p2_epoll_opath_ebadf", er == -1 && errno == EBADF);
    close(opfd); close(ep);

    /* 6. P2: memfd F_SEAL_EXEC W^X (62) + MFD_NOEXEC_SEAL default (32) */
    int m1 = memfd_create("ci_mfd_noexec", MFD_CLOEXEC | MFD_NOEXEC_SEAL);
    int s1 = (m1 >= 0) ? fcntl(m1, F_GET_SEALS) : -1;
    if (m1 >= 0) close(m1);
    int m2 = memfd_create("ci_mfd_exec", MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_EXEC);
    int s2 = -1;
    if (m2 >= 0) {
        fchmod(m2, 0700);
        fcntl(m2, F_ADD_SEALS, F_SEAL_EXEC);
        s2 = fcntl(m2, F_GET_SEALS);
        close(m2);
    }
    fails += check("p2_memfd_seal_exec_wx", s1 == F_SEAL_EXEC && s2 == 0x3e);

    /* 7. P1: 8-thread hot-mutex futex contention (timers/threadtest pattern) */
    pthread_t th[8];
    hot_stop = 0; hot_last_ns = 0; hot_bad_time = 0;
    for (int i = 0; i < 8; i++) pthread_create(&th[i], NULL, hot_worker, NULL);
    sleep(2);
    hot_stop = 1;
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    fails += check("p1_futex_8thread_hot_mutex", hot_bad_time == 0);

    /* 8. Namespaces isolation + setns */
    int ns_ok = 1;
    pid_t np = fork();
    if (np < 0) {
        ns_ok = 0;
    } else if (np == 0) {
        if (unshare(CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWNS | CLONE_NEWNET | CLONE_NEWPID) < 0) _exit(2);
        if (sethostname("nilix-ci-ns", 11) < 0) _exit(3);
        pid_t c = fork();
        if (c < 0) _exit(6);
        if (c == 0) _exit(getpid() == 1 ? 0 : 4);
        int st = 0;
        if (waitpid(c, &st, 0) != c) _exit(7);
        _exit((WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : 5);
    } else {
        int nst = 0;
        if (waitpid(np, &nst, 0) != np || !WIFEXITED(nst) || WEXITSTATUS(nst) != 0) ns_ok = 0;
    }
    int nsfd = open("/proc/self/ns/uts", O_RDONLY);
    if (nsfd < 0 || setns(nsfd, CLONE_NEWUTS) != 0) ns_ok = 0;
    if (nsfd >= 0) close(nsfd);
    fails += check("dim4_namespaces_and_setns", ns_ok);

    return fails ? 1 : 0;
}
EOF
if ! gcc -O2 ci_abi.c -lpthread -o ci_abi || ! ./ci_abi; then
    echo "GATE_CHECK FAIL ci_abi_binary"
    FAILS=$((FAILS + 1))
fi

echo "=== [3] P1 SquashFS + OverlayFS Read-Only MAP_SHARED (v1.5.0 Weston XKB Guard) ==="
mkdir -p /var/tmp/ci_reg/sq_src/xkb/rules /var/tmp/ci_reg/sq_low /var/tmp/ci_reg/sq_tmp /var/tmp/ci_reg/sq_mrg
printf "evdev_rule_payload_for_xkb_mmap_shared_test\n" > /var/tmp/ci_reg/sq_src/xkb/rules/evdev
if ! command -v mksquashfs >/dev/null 2>&1; then
    echo "GATE_CHECK FAIL p1_squashfs_overlay_mmap_shared_mksquashfs_missing"
    FAILS=$((FAILS + 1))
else
    mksquashfs /var/tmp/ci_reg/sq_src /var/tmp/ci_reg/test.sqfs -comp gzip -noappend >/var/tmp/ci_reg/mksquashfs.log 2>&1
    mk_rc=$?
    if [ "$mk_rc" != "0" ]; then
        echo "mksquashfs failed (rc=$mk_rc):"
        cat /var/tmp/ci_reg/mksquashfs.log
        echo "GATE_CHECK FAIL p1_squashfs_overlay_mmap_shared_mksquashfs_exec"
        FAILS=$((FAILS + 1))
    else
    cat <<'EOF' > test_sqfs_mmap.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef LOOP_SET_FD
#define LOOP_SET_FD 0x4C00
#define LOOP_CLR_FD 0x4C01
#endif
int main(void) {
    int img = open("/var/tmp/ci_reg/test.sqfs", O_RDONLY);
    int loop = open("/dev/loop0", O_RDONLY);
    if (img < 0 || loop < 0) { printf("FAIL loop/img open errno=%d\n", errno); return 1; }
    if (ioctl(loop, LOOP_SET_FD, img) < 0) { printf("FAIL LOOP_SET_FD errno=%d\n", errno); return 1; }
    if (mount("/dev/loop0", "/var/tmp/ci_reg/sq_low", "squashfs", MS_RDONLY, NULL) < 0) {
        printf("FAIL mount squashfs errno=%d\n", errno);
        ioctl(loop, LOOP_CLR_FD, 0);
        return 2;
    }
    mount("tmpfs", "/var/tmp/ci_reg/sq_tmp", "tmpfs", 0, "size=16M");
    mkdir("/var/tmp/ci_reg/sq_tmp/u", 0755);
    mkdir("/var/tmp/ci_reg/sq_tmp/w", 0755);
    if (mount("overlay", "/var/tmp/ci_reg/sq_mrg", "overlay", 0,
              "lowerdir=/var/tmp/ci_reg/sq_low,upperdir=/var/tmp/ci_reg/sq_tmp/u,workdir=/var/tmp/ci_reg/sq_tmp/w") < 0) {
        printf("FAIL mount overlay errno=%d\n", errno);
        return 3;
    }
    int fd = open("/var/tmp/ci_reg/sq_mrg/xkb/rules/evdev", O_RDONLY);
    if (fd < 0) { printf("FAIL open merged evdev errno=%d\n", errno); return 4; }
    struct stat st;
    fstat(fd, &st);
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    int ok = (m != MAP_FAILED && memcmp(m, "evdev_rule_payload", 18) == 0);
    if (m != MAP_FAILED) munmap(m, (size_t)st.st_size);
    close(fd);
    umount("/var/tmp/ci_reg/sq_mrg");
    umount("/var/tmp/ci_reg/sq_tmp");
    umount("/var/tmp/ci_reg/sq_low");
    ioctl(loop, LOOP_CLR_FD, 0);
    close(loop); close(img);
    printf("SQFS_OVERLAY_MAP_SHARED: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 5;
}
EOF
    gcc -O2 test_sqfs_mmap.c -o test_sqfs_mmap && ./test_sqfs_mmap
    record_check p1_squashfs_overlay_mmap_shared $?
    fi
fi

echo "=== [4] stress-ng P1 Regression Stressors ==="
for s in sigsegv mprotect fcntl cpu matrix vm hdd; do
    stress-ng --"$s" 2 --timeout 2s --metrics-brief --temp-path /var/tmp/ci_reg
    record_check "stress_ng_$s" $?
done
stress-ng --pthread 1 --pthread-max 128 --timeout 2s --metrics-brief --temp-path /var/tmp/ci_reg
record_check stress_ng_pthread128 $?

echo "=== [5] iperf3 TCP 1/4-stream & UDP 1/2-stream ==="
iperf3 -s -D -B 127.0.0.1 -p 5201
sleep 1
iperf3 -c 127.0.0.1 -p 5201 -t 3 > /var/tmp/ci_reg/ip_tcp1.log 2>&1
rc1=$?
cat /var/tmp/ci_reg/ip_tcp1.log
grep -qE "Gbits/sec|Mbits/sec" /var/tmp/ci_reg/ip_tcp1.log && [ "$rc1" = "0" ]
record_check iperf3_tcp1 $?

sleep 1
iperf3 -c 127.0.0.1 -p 5201 -P 4 -t 3 > /var/tmp/ci_reg/ip_tcp4.log 2>&1
rc4=$?
cat /var/tmp/ci_reg/ip_tcp4.log
grep -qE "Gbits/sec|Mbits/sec" /var/tmp/ci_reg/ip_tcp4.log && [ "$rc4" = "0" ]
record_check iperf3_tcp4 $?

sleep 1
iperf3 -c 127.0.0.1 -p 5201 -u -b 200M -t 2 > /var/tmp/ci_reg/ip_udp1.log 2>&1
rcu1=$?
cat /var/tmp/ci_reg/ip_udp1.log
grep -qE "Mbits/sec|Gbits/sec" /var/tmp/ci_reg/ip_udp1.log && [ "$rcu1" = "0" ]
record_check iperf3_udp1 $?

sleep 1
iperf3 -c 127.0.0.1 -p 5201 -u -P 2 -b 100M -t 2 > /var/tmp/ci_reg/ip_udp2.log 2>&1
rcu2=$?
cat /var/tmp/ci_reg/ip_udp2.log
grep -qE "Mbits/sec|Gbits/sec" /var/tmp/ci_reg/ip_udp2.log && [ "$rcu2" = "0" ]
record_check iperf3_udp2 $?
pkill iperf3 2>/dev/null || true

echo "REGRESSION_FAILS=$FAILS"
echo "MEGATEST_SUITE_DONE"
"""

HEADLESS_SCRIPT = r"""#!/bin/sh
echo "HEADLESS_BOOT_OK"
uname -a
echo "MEGATEST_SUITE_DONE"
"""

STORAGE_SCRIPT = r"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
export LIBMOUNT_FORCE_MOUNT2=always
mkdir -p /var/tmp/ci_d5 && cd /var/tmp/ci_d5

FAILS=0
record_check() {
    if [ "$2" = "0" ]; then echo "GATE_CHECK PASS $1"; else echo "GATE_CHECK FAIL $1"; FAILS=$((FAILS + 1)); fi
}

run_fio() {
    check_name=$1
    shift
    log="$check_name.log"
    fio "$@" >"$log" 2>&1
    rc=$?
    grep -E 'READ:|WRITE:|99\.00th|err=' "$log"
    # A summary must be present, and every reported job must be clean.
    if [ "$rc" -eq 0 ] && awk '
        /err=/ {
            seen = 1
            if (!gsub(/err=[[:space:]]*0([,:;)]|[[:space:]]|$)/, "") || /err=/) bad = 1
        }
        END { exit (!seen || bad) }
    ' "$log"; then
        record_check "$check_name" 0
    else
        record_check "$check_name" 1
    fi
}

echo "=== [5.1] fio Ext3 Matrix ==="
run_fio fio_seqw --name=seqw_1m --directory=/var/tmp/ci_d5 --filename=fio_seq.dat --rw=write --bs=1M --size=32M --ioengine=psync --group_reporting
run_fio fio_seqr --name=seqr_1m --directory=/var/tmp/ci_d5 --filename=fio_seq.dat --rw=read --bs=1M --size=32M --ioengine=psync --group_reporting
rm -f /var/tmp/ci_d5/fio_seq.dat
run_fio fio_randrw4k --name=randrw_4k --directory=/var/tmp/ci_d5 --rw=randrw --rwmixread=70 --bs=4k --size=4M --numjobs=4 --ioengine=psync --group_reporting
rm -f /var/tmp/ci_d5/randrw*
run_fio fio_fsync --name=randw_fsync --directory=/var/tmp/ci_d5 --rw=randwrite --bs=4k --size=1M --fsync=1 --ioengine=psync --group_reporting
run_fio fio_mmap --name=mmap_randrw --directory=/var/tmp/ci_d5 --rw=randrw --bs=4k --size=8M --ioengine=mmap --group_reporting
rm -f /var/tmp/ci_d5/randw_* /var/tmp/ci_d5/mmap_*

echo "=== [5.2] fsx 5000-op byte-for-byte Ext3 torture ==="
cat <<'EOF' > fsx_ci.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static inline uint32_t rnd32(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
int main(void) {
    const size_t MAX_SZ = 256 * 1024;
    const int OPS = 5000;
    uint8_t *ref = calloc(1, MAX_SZ), *buf = malloc(MAX_SZ);
    size_t cur_sz = 0;
    int fd = open("/var/tmp/ci_d5/fsx.bin", O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return 1;
    for (int op = 0; op < OPS; op++) {
        uint32_t k = rnd32() % 100;
        if (k < 40) {
            size_t off = rnd32() % (MAX_SZ - 4096), len = 1 + (rnd32() % 4096);
            if (off + len > MAX_SZ) len = MAX_SZ - off;
            uint8_t s = (uint8_t)(op ^ (rnd32() & 0xff));
            for (size_t i = 0; i < len; i++) buf[i] = (uint8_t)(s + i * 13);
            if (pwrite(fd, buf, len, (off_t)off) != (ssize_t)len) return 2;
            if (off > cur_sz) memset(ref + cur_sz, 0, off - cur_sz);
            memcpy(ref + off, buf, len);
            if (off + len > cur_sz) cur_sz = off + len;
        } else if (k < 70 && cur_sz > 0) {
            size_t off = rnd32() % cur_sz, len = 1 + (rnd32() % 4096);
            if (off + len > cur_sz) len = cur_sz - off;
            if (pread(fd, buf, len, (off_t)off) != (ssize_t)len) return 3;
            if (memcmp(buf, ref + off, len) != 0) return 4;
        } else if (k < 85) {
            size_t nsz = rnd32() % MAX_SZ;
            if (ftruncate(fd, (off_t)nsz) < 0) return 5;
            if (nsz > cur_sz) memset(ref + cur_sz, 0, nsz - cur_sz);
            cur_sz = nsz;
        } else if (k < 95 && cur_sz >= 4096) {
            size_t msz = (cur_sz / 4096) * 4096;
            uint8_t *m = mmap(NULL, msz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (m != MAP_FAILED) {
                size_t off = rnd32() % msz, len = 1 + (rnd32() % 512);
                if (off + len > msz) len = msz - off;
                if (memcmp(m + off, ref + off, len) != 0) return 6;
                for (size_t i = 0; i < len; i++) { uint8_t v = (uint8_t)((op + i * 7) & 0xff); m[off + i] = v; ref[off + i] = v; }
                munmap(m, msz);
            }
        } else {
            if (fsync(fd) < 0) return 7;
        }
    }
    struct stat st;
    if (fstat(fd, &st) < 0 || (size_t)st.st_size != cur_sz) return 8;
    if (cur_sz > 0 && (pread(fd, buf, cur_sz, 0) != (ssize_t)cur_sz || memcmp(buf, ref, cur_sz) != 0)) return 9;
    close(fd); unlink("/var/tmp/ci_d5/fsx.bin");
    printf("PASS fsx_ci %d ops final_sz=%zu 0 corruptions\n", OPS, cur_sz);
    return 0;
}
EOF
gcc -O2 fsx_ci.c -o fsx_ci && ./fsx_ci
record_check ext3_fsx_5000 $?

echo "=== [5.3] fsstress 4-worker 4000-op directory torture ==="
cat <<'EOF' > fsstress_ci.c
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
static void worker(int id) {
    char p1[128], p2[128], buf[1024];
    uint64_t rng = 0x123456789abcdef0ULL ^ ((uint64_t)id << 32);
    for (int i = 0; i < 1000; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int k = (int)(rng % 10), slot = (int)((rng >> 8) % 24);
        snprintf(p1, sizeof(p1), "/var/tmp/ci_d5/fsst/w%d_f%d", id, slot);
        snprintf(p2, sizeof(p2), "/var/tmp/ci_d5/fsst/w%d_f%d", id, (slot + 1) % 24);
        if (k <= 2) { int fd = open(p1, O_CREAT | O_RDWR | O_TRUNC, 0644); if (fd >= 0) { memset(buf, (char)i, sizeof(buf)); (void)write(fd, buf, sizeof(buf)); close(fd); } }
        else if (k == 3) (void)rename(p1, p2);
        else if (k == 4) (void)unlink(p1);
        else if (k == 5) { snprintf(p2, sizeof(p2), "/var/tmp/ci_d5/fsst/w%d_l%d", id, slot); (void)link(p1, p2); }
        else if (k == 6) { snprintf(p2, sizeof(p2), "/var/tmp/ci_d5/fsst/w%d_s%d", id, slot); (void)symlink(p1, p2); }
        else if (k == 7) { struct stat st; (void)lstat(p1, &st); }
        else if (k == 8) { snprintf(p2, sizeof(p2), "/var/tmp/ci_d5/fsst/w%d_d%d", id, slot % 6); if (mkdir(p2, 0755) != 0) (void)rmdir(p2); }
        else { DIR *d = opendir("/var/tmp/ci_d5/fsst"); if (d) { while (readdir(d)) {} closedir(d); } }
    }
    _exit(0);
}
int main(void) {
    mkdir("/var/tmp/ci_d5/fsst", 0755);
    pid_t pids[4];
    int bad = 0;
    for (int i = 0; i < 4; i++) {
        pids[i] = fork();
        if (pids[i] == 0) worker(i);
        if (pids[i] < 0) bad++;
    }
    for (int i = 0; i < 4; i++) {
        if (pids[i] < 0) continue;
        int st = 0;
        if (waitpid(pids[i], &st, 0) != pids[i] || !WIFEXITED(st) || WEXITSTATUS(st) != 0) bad++;
    }
    return bad ? 1 : 0;
}
EOF
gcc -O2 fsstress_ci.c -o fsstress_ci && ./fsstress_ci
record_check ext3_fsstress_4w $?
rm -rf /var/tmp/ci_d5/fsst

echo "=== [5.4] OverlayFS torture ==="
mkdir -p /var/tmp/ci_d5/ovl/lower/sub /var/tmp/ci_d5/ovl/up /var/tmp/ci_d5/ovl/mrg
echo "lower-orig" > /var/tmp/ci_d5/ovl/lower/a.txt
echo "lower-del" > /var/tmp/ci_d5/ovl/lower/b.txt
echo "sub-c" > /var/tmp/ci_d5/ovl/lower/sub/c.txt
mount -t tmpfs tmpfs /var/tmp/ci_d5/ovl/up
mkdir -p /var/tmp/ci_d5/ovl/up/u /var/tmp/ci_d5/ovl/up/w
mount -t overlay overlay -o lowerdir=/var/tmp/ci_d5/ovl/lower,upperdir=/var/tmp/ci_d5/ovl/up/u,workdir=/var/tmp/ci_d5/ovl/up/w /var/tmp/ci_d5/ovl/mrg
ovl_ok=$?
if [ "$ovl_ok" = "0" ]; then
    echo "upper-mod" >> /var/tmp/ci_d5/ovl/mrg/a.txt
    grep -q "upper-mod" /var/tmp/ci_d5/ovl/mrg/a.txt && ! grep -q "upper-mod" /var/tmp/ci_d5/ovl/lower/a.txt || ovl_ok=1
    rm /var/tmp/ci_d5/ovl/mrg/b.txt
    [ ! -e /var/tmp/ci_d5/ovl/mrg/b.txt ] && [ -f /var/tmp/ci_d5/ovl/lower/b.txt ] || ovl_ok=1
    rm -rf /var/tmp/ci_d5/ovl/mrg/sub && mkdir /var/tmp/ci_d5/ovl/mrg/sub && echo "new" > /var/tmp/ci_d5/ovl/mrg/sub/d.txt
    [ ! -e /var/tmp/ci_d5/ovl/mrg/sub/c.txt ] && [ -f /var/tmp/ci_d5/ovl/mrg/sub/d.txt ] || ovl_ok=1
    mv /var/tmp/ci_d5/ovl/mrg/a.txt /var/tmp/ci_d5/ovl/mrg/a2.txt
    [ -f /var/tmp/ci_d5/ovl/mrg/a2.txt ] && [ ! -e /var/tmp/ci_d5/ovl/mrg/a.txt ] || ovl_ok=1
    umount /var/tmp/ci_d5/ovl/mrg
fi
umount /var/tmp/ci_d5/ovl/up 2>/dev/null || true
record_check overlayfs_torture $ovl_ok

echo "STORAGE_FAILS=$FAILS"
echo "MEGATEST_SUITE_DONE"
"""

POWERCUT_STATEFUL_SCRIPT = r"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
mkdir -p /var/tmp/pcut && cd /var/tmp/pcut

if [ -f /var/tmp/pcut/manifest_r2.txt ]; then
    python3 - <<'PY'
import hashlib, sys
ok = 0
with open("/var/tmp/pcut/manifest_r2.txt") as f:
    lines = [l.strip().split() for l in f if l.strip()]
for want, name in lines:
    got = hashlib.sha256(open(f"/var/tmp/pcut/durable/{name}", "rb").read()).hexdigest()
    if got != want:
        print(f"GATE_CHECK FAIL powercut_r2_corrupt_{name}", flush=True)
        sys.exit(2)
    ok += 1
print(f"ROUND2_FINAL_SURVIVED={ok}/{len(lines)}", flush=True)
print("GATE_CHECK PASS ext3_powercut_2round_100pct", flush=True)
PY
    echo "MEGATEST_SUITE_DONE"
    exit 0
fi

if [ -f /var/tmp/pcut/manifest_r1.txt ]; then
    python3 - <<'PY'
import hashlib, os, sys
manifest = {}
with open("/var/tmp/pcut/manifest_r1.txt") as f:
    lines = [l.strip().split() for l in f if l.strip()]
for want, name in lines:
    got = hashlib.sha256(open(f"/var/tmp/pcut/durable/{name}", "rb").read()).hexdigest()
    if got != want:
        print(f"GATE_CHECK FAIL powercut_r1_corrupt_{name}", flush=True)
        sys.exit(2)
    manifest[name] = want
print(f"ROUND1_SURVIVED={len(manifest)}/{len(lines)}", flush=True)
for i in range(20):
    name = f"f{i:03d}.dat"
    data = (f"R2-ATOMIC-{i:03d}-" * 256).encode()
    tmp, dst = f"/var/tmp/pcut/durable/{name}.tmp", f"/var/tmp/pcut/durable/{name}"
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, dst)
    manifest[name] = hashlib.sha256(data).hexdigest()
for i in range(50, 100):
    name = f"f{i:03d}.dat"
    data = (f"R2-NEW-{i:03d}-" * 200).encode()
    with open(f"/var/tmp/pcut/durable/{name}", "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    manifest[name] = hashlib.sha256(data).hexdigest()
with open("/var/tmp/pcut/manifest_r2.txt", "w") as f:
    for name in sorted(manifest):
        f.write(f"{manifest[name]}  {name}\n")
    f.flush(); os.fsync(f.fileno())
for d in ("/var/tmp/pcut/durable", "/var/tmp/pcut"):
    dfd = os.open(d, os.O_RDONLY); os.fsync(dfd); os.close(dfd)
for i in range(40):
    with open(f"/var/tmp/pcut/churn/u2_{i}.dat", "wb") as f:
        f.write(b"UNCOMMITTED2" * 80)
PY
    echo "POWERCUT_NOW"
    while true; do :; done
fi

python3 - <<'PY'
import hashlib, os
os.makedirs("/var/tmp/pcut/durable", exist_ok=True)
os.makedirs("/var/tmp/pcut/churn", exist_ok=True)
manifest = []
for i in range(50):
    data = (f"R1-FILE-{i:03d}-" * 256).encode()
    with open(f"/var/tmp/pcut/durable/f{i:03d}.dat", "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    manifest.append(f"{hashlib.sha256(data).hexdigest()}  f{i:03d}.dat\n")
with open("/var/tmp/pcut/manifest_r1.txt", "w") as f:
    f.writelines(manifest); f.flush(); os.fsync(f.fileno())
for d in ("/var/tmp/pcut/durable", "/var/tmp/pcut"):
    dfd = os.open(d, os.O_RDONLY); os.fsync(dfd); os.close(dfd)
for i in range(40):
    with open(f"/var/tmp/pcut/churn/u1_{i}.dat", "wb") as f:
        f.write(b"UNCOMMITTED1" * 80)
PY
echo "POWERCUT_NOW"
while true; do :; done
"""

BENCH_METRICS = (
    "lat_syscall_getpid_us", "lat_pipe_oneway_us", "lat_pagefault_anon_us",
    "lat_proc_fork_exit_us", "schbench_p50_us", "schbench_p99_us", "bw_tcp_loopback_gbps",
)

BENCH_SCRIPT = r"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
bench_failed() {
    echo "GATE_CHECK FAIL bench_suite_complete ($1)"
    echo "MEGATEST_SUITE_DONE"
    exit 1
}
mkdir -p /var/tmp/ci_d6 && cd /var/tmp/ci_d6 || bench_failed setup
run_hackbench() {
    hackbench -g 4 -l 200 --pipe "$@" > hackbench.log 2>&1 || bench_failed hackbench
    grep -E '^Time:[[:space:]]+[0-9]+(\.[0-9]+)?[[:space:]]*$' hackbench.log || bench_failed timing
}
run_hackbench
run_hackbench -T

cat <<'EOF' > bench_micro.c
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
typedef struct {
    pthread_mutex_t mu; pthread_cond_t cv;
    uint64_t send_ts; int pending, stop;
    uint64_t *lats; size_t count, cap;
} w_t;
static void *w_fn(void *arg) {
    w_t *w = (w_t *)arg;
    while (1) {
        pthread_mutex_lock(&w->mu);
        while (!w->pending && !w->stop) pthread_cond_wait(&w->cv, &w->mu);
        if (w->stop) { pthread_mutex_unlock(&w->mu); break; }
        uint64_t lat = now_ns() - w->send_ts;
        w->pending = 0;
        pthread_mutex_unlock(&w->mu);
        if (w->count < w->cap) w->lats[w->count++] = lat;
        uint64_t end = now_ns() + 80000;
        volatile uint64_t x = 0; while (now_ns() < end) x++;
    }
    return NULL;
}
int main(void) {
    /* lat_syscall_getpid */
    const int N = 100000;
    uint64_t t0 = now_ns();
    for (int i = 0; i < N; i++) (void)getpid();
    printf("BENCH lat_syscall_getpid_us=%.3f\n", (double)(now_ns() - t0) / N / 1000.0);

    /* lat_pipe one-way */
    int p1[2], p2[2];
    if (pipe(p1) != 0 || pipe(p2) != 0) return 10;
    pid_t pid = fork();
    if (pid < 0) return 11;
    if (pid == 0) {
        char c; for (int i = 0; i < 10000; i++) { if (read(p1[0], &c, 1) != 1 || write(p2[1], &c, 1) != 1) _exit(1); }
        _exit(0);
    }
    char c = 'a'; t0 = now_ns();
    for (int i = 0; i < 10000; i++) {
        if (write(p1[1], &c, 1) != 1 || read(p2[0], &c, 1) != 1) return 12;
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return 13;
    printf("BENCH lat_pipe_oneway_us=%.3f\n", (double)(now_ns() - t0) / 20000.0 / 1000.0);
    close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);

    /* lat_pagefault_anon */
    const size_t PAGES = 4096;
    volatile char *m = mmap(NULL, PAGES * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 14;
    t0 = now_ns();
    for (size_t i = 0; i < PAGES; i++) m[i * 4096] = (char)i;
    printf("BENCH lat_pagefault_anon_us=%.3f\n", (double)(now_ns() - t0) / PAGES / 1000.0);
    munmap((void *)m, PAGES * 4096);

    /* lat_proc_fork_exit */
    t0 = now_ns();
    for (int i = 0; i < 200; i++) {
        pid_t p = fork();
        if (p < 0) return 15;
        if (p == 0) _exit(0);
        int fst = 0;
        if (waitpid(p, &fst, 0) != p || !WIFEXITED(fst) || WEXITSTATUS(fst) != 0) return 16;
    }
    printf("BENCH lat_proc_fork_exit_us=%.1f\n", (double)(now_ns() - t0) / 200.0 / 1000.0);

    /* schbench-style wakeup p99 (8 workers, 3s) */
    int nw = 8; w_t *ws = calloc((size_t)nw, sizeof(w_t)); pthread_t tids[8];
    if (!ws) return 17;
    for (int i = 0; i < nw; i++) {
        pthread_mutex_init(&ws[i].mu, NULL); pthread_cond_init(&ws[i].cv, NULL);
        ws[i].cap = 100000; ws[i].lats = malloc(ws[i].cap * sizeof(uint64_t));
        if (!ws[i].lats) return 18;
        if (pthread_create(&tids[i], NULL, w_fn, &ws[i]) != 0) return 19;
    }
    uint64_t end = now_ns() + 3000000000ULL;
    while (now_ns() < end) {
        for (int i = 0; i < nw; i++) {
            pthread_mutex_lock(&ws[i].mu);
            if (!ws[i].pending) { ws[i].send_ts = now_ns(); ws[i].pending = 1; pthread_cond_signal(&ws[i].cv); }
            pthread_mutex_unlock(&ws[i].mu);
        }
        struct timespec ts = { 0, 200000 }; nanosleep(&ts, NULL);
    }
    size_t tot = 0;
    for (int i = 0; i < nw; i++) {
        pthread_mutex_lock(&ws[i].mu); ws[i].stop = 1; pthread_cond_signal(&ws[i].cv); pthread_mutex_unlock(&ws[i].mu);
        pthread_join(tids[i], NULL); tot += ws[i].count;
    }
    if (tot == 0) return 20;
    uint64_t *all = malloc(tot * sizeof(uint64_t));
    if (!all) return 21;
    size_t pos = 0;
    for (int i = 0; i < nw; i++) { memcpy(all + pos, ws[i].lats, ws[i].count * sizeof(uint64_t)); pos += ws[i].count; }
    qsort(all, tot, sizeof(uint64_t), cmp_u64);
    printf("BENCH schbench_p50_us=%.1f\n", all[(size_t)(tot * 0.50)] / 1000.0);
    printf("BENCH schbench_p99_us=%.1f\n", all[(size_t)(tot * 0.99)] / 1000.0);

    /* bw_tcp_loopback 64 MiB */
    const size_t TOTAL = 64 * 1024 * 1024, CHUNK = 65536;
    char *buf = malloc(CHUNK);
    if (!buf) return 22;
    memset(buf, 0x55, CHUNK);
    int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    if (srv < 0) return 23;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(15609);
    if (bind(srv, (struct sockaddr *)&a, sizeof(a)) != 0 || listen(srv, 4) != 0) return 24;
    pid = fork();
    if (pid < 0) return 25;
    if (pid == 0) {
        int acc = accept(srv, NULL, NULL);
        if (acc < 0) _exit(2);
        size_t got = 0;
        while (got < TOTAL) {
            size_t want = TOTAL - got;
            if (want > CHUNK) want = CHUNK;
            ssize_t r = recv(acc, buf, want, 0);
            if (r <= 0) break;
            got += (size_t)r;
        }
        close(acc);
        _exit(got == TOTAL ? 0 : 3);
    }
    int cli = socket(AF_INET, SOCK_STREAM, 0);
    if (cli < 0 || connect(cli, (struct sockaddr *)&a, sizeof(a)) != 0) return 26;
    t0 = now_ns();
    size_t sent = 0;
    while (sent < TOTAL) {
        size_t want = TOTAL - sent;
        if (want > CHUNK) want = CHUNK;
        ssize_t w = send(cli, buf, want, 0);
        if (w <= 0) break;
        sent += (size_t)w;
    }
    uint64_t dt_ns = now_ns() - t0;
    close(cli);
    int tst = 0;
    if (waitpid(pid, &tst, 0) != pid || !WIFEXITED(tst) || WEXITSTATUS(tst) != 0) return 27;
    close(srv);
    if (sent != TOTAL || dt_ns == 0) return 28;
    printf("BENCH bw_tcp_loopback_gbps=%.2f\n", ((double)TOTAL * 8.0 / 1e9) / ((double)dt_ns / 1e9));
    return 0;
}
EOF
gcc -O2 bench_micro.c -lpthread -o bench_micro || bench_failed compile
./bench_micro > bench_micro.log 2>&1 || bench_failed bench_micro
cat bench_micro.log || bench_failed output
for metric in @BENCH_METRICS@; do
    [ "$(grep -Ec "^BENCH $metric=[0-9]+([.][0-9]+)?$" bench_micro.log)" = 1 ] || bench_failed "$metric"
done
echo "GATE_CHECK PASS bench_suite_complete"
echo "MEGATEST_SUITE_DONE"
""".replace("@BENCH_METRICS@", " ".join(BENCH_METRICS))


def make_trinity_script(ops: int, max_wait_s: int) -> str:
    loops = max(3, max_wait_s // 10)
    return f"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
trinity_failed() {{
    if [ -n "${{TPID:-}}" ]; then
        kill -KILL "$TPID" 2>/dev/null || true
        wait "$TPID" 2>/dev/null || true
    fi
    echo "GATE_CHECK FAIL trinity_zero_panic_zero_deadlock ($1)"
    echo "MEGATEST_SUITE_DONE"
    exit 1
}}
command -v trinity >/dev/null 2>&1 || trinity_failed missing
mkdir -p /var/tmp/ci_d7 && chmod 1777 /var/tmp/ci_d7 && cd /var/tmp/ci_d7 || trinity_failed setup
chmod 000 /dev/watchdog 2>/dev/null || true

trinity_syscalls() {{
    [ -r trinity.log ] || return 1
    awk '
        BEGIN {{ max = 0 }}
        {{
            line = tolower($0)
            if (match(line, /(ran|executed|completed)[[:space:]]+[0-9,]+[[:space:]]+syscalls?/)) {{
                s = substr(line, RSTART, RLENGTH)
                gsub(/[^0-9]/, "", s)
                if (s + 0 > max) max = s + 0
            }}
            if (match(line, /syscalls[[:space:]]+(executed|completed|done):[[:space:]]*[0-9,]+/)) {{
                s = substr(line, RSTART, RLENGTH)
                gsub(/[^0-9]/, "", s)
                if (s + 0 > max) max = s + 0
            }}
        }}
        END {{ print max }}
    ' trinity.log
}}

trinity --dangerous --dropprivs -C 4 -N {ops} -x reboot -x kexec_load -x kexec_file_load -l off >trinity.log 2>&1 &
TPID=$!
mid_syscalls=0
mid_ok=0
mid_step=$(( ({loops} + 1) / 2 ))
for i in $(seq 1 {loops}); do
    sleep 10
    if ! kill -0 "$TPID" 2>/dev/null; then
        echo "TRINITY_DONE at ${{i}}0s"
        break
    fi
    if [ "$i" -eq "$mid_step" ]; then
        mid_syscalls=$(trinity_syscalls) || trinity_failed mid_read_error
        mid_ok=1
    fi
    echo "TRINITY_ALIVE t=${{i}}0s uptime=$(cat /proc/uptime 2>/dev/null)"
done
term=0
killed=0
pre_term_syscalls=0
if kill -0 "$TPID" 2>/dev/null; then
    pre_term_syscalls=$(trinity_syscalls) || trinity_failed pre_term_read_error
    kill -TERM "$TPID" 2>/dev/null && term=1
    sleep 2
    if kill -0 "$TPID" 2>/dev/null; then
        kill -KILL "$TPID" 2>/dev/null && killed=1
    fi
fi
wait "$TPID" 2>/dev/null
rc=$?
tail -n 20 trinity.log
if [ "$killed" = 1 ]; then
    trinity_failed hung_sigkill
fi
case "$rc" in
    0) ;;
    143) [ "$term" = 1 ] || trinity_failed unexpected_TERM ;;
    *) trinity_failed "exit=$rc" ;;
esac
if [ "$term" = 1 ] && {{ [ "$mid_ok" != 1 ] || [ "$pre_term_syscalls" -le "$mid_syscalls" ]; }}; then
    trinity_failed stalled_window
fi
# Require a positive executed count, never the configured limit or just uptime.
final_syscalls=$(trinity_syscalls) || trinity_failed log_read_error
[ "$final_syscalls" -gt 0 ] || trinity_failed no_progress
uname -a
echo "GATE_CHECK PASS trinity_zero_panic_zero_deadlock"
echo "MEGATEST_SUITE_DONE"
"""


KSELFTEST_SCRIPT = r"""#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
mkdir -p /var/tmp/ci_ks /var/tmp/ci_ks_src && cd /var/tmp/ci_ks
tar -xzf /opt/ks.tar.gz -C /var/tmp/ci_ks_src || { echo "GATE_CHECK FAIL ks_untar"; echo "MEGATEST_SUITE_DONE"; exit 1; }
KS=/var/tmp/ci_ks_src/tools/testing/selftests
INC="-I$KS -D_GNU_SOURCE"

run_ks() {
    name="$1"; tmo="$2"; shift 2
    if gcc -O2 $INC "$@" -o "/var/tmp/ci_ks/b_$name" 2>/var/tmp/ci_ks/e_"$name".log; then
        timeout -s KILL "$tmo" "/var/tmp/ci_ks/b_$name" > "/var/tmp/ci_ks/o_$name".log 2>&1
        rc=$?
        if [ "$rc" = "0" ]; then
            echo "GATE_CHECK PASS ks_$name"
        else
            echo "GATE_CHECK FAIL ks_$name (rc=$rc)"
            tail -n 10 "/var/tmp/ci_ks/o_$name".log
        fi
    else
        echo "GATE_CHECK FAIL ks_${name}_compile"
        head -n 8 "/var/tmp/ci_ks/e_$name".log
    fi
}

FUTEX_INC="-I$KS/futex/include"
for t in futex_wait_timeout futex_wait_wouldblock futex_requeue futex_requeue_pi futex_requeue_pi_mismatched_ops futex_wait futex_wait_uninitialized_heap futex_waitv; do
    run_ks "$t" 15 $FUTEX_INC "$KS/futex/functional/$t.c" -lpthread -lrt
done
run_ks clone3_clear_sighand 15 "$KS/clone3/clone3_clear_sighand.c" -lpthread
run_ks pidfd_open_test 15 "$KS/pidfd/pidfd_open_test.c" -lpthread
run_ks pidfd_poll_test 15 "$KS/pidfd/pidfd_poll_test.c" -lpthread
run_ks map_populate 15 -I"$KS/mm" "$KS/mm/map_populate.c" "$KS/mm/vm_util.c" -lpthread -lrt
run_ks map_fixed_noreplace 15 -I"$KS/mm" "$KS/mm/map_fixed_noreplace.c" "$KS/mm/vm_util.c" -lpthread -lrt
run_ks sigaltstack_sas 10 "$KS/sigaltstack/sas.c"
# threadtest defaults to 30s; run with -t 3 explicitly
gcc -O2 $INC "$KS/timers/threadtest.c" -lpthread -lrt -o /var/tmp/ci_ks/b_threadtest3 && timeout -s KILL 12 /var/tmp/ci_ks/b_threadtest3 -t 3
if [ "$?" = "0" ]; then echo "GATE_CHECK PASS ks_timers_threadtest_3s"; else echo "GATE_CHECK FAIL ks_timers_threadtest_3s"; fi

# seccomp_bpf regression floor (>= 35 TAP ok subtests pass)
if gcc -O2 $INC "$KS/seccomp/seccomp_bpf.c" -lcap -lpthread -o /var/tmp/ci_ks/b_seccomp_bpf; then
    timeout -s KILL 45 /var/tmp/ci_ks/b_seccomp_bpf > /var/tmp/ci_ks/o_seccomp_bpf.log 2>&1
    tail -n 5 /var/tmp/ci_ks/o_seccomp_bpf.log
    SPASS=$(grep -c '^ok ' /var/tmp/ci_ks/o_seccomp_bpf.log || true)
    echo "SECCOMP_BPF_PASS=${SPASS:-0}"
    if [ "${SPASS:-0}" -ge 35 ]; then
        echo "GATE_CHECK PASS ks_seccomp_bpf_floor"
    else
        echo "GATE_CHECK FAIL ks_seccomp_bpf_floor (pass=${SPASS:-0})"
    fi
else
    echo "GATE_CHECK FAIL ks_seccomp_bpf_compile"
fi

echo "MEGATEST_SUITE_DONE"
"""


def parse_gate_checks(text: str) -> tuple[list[str], list[str]]:
    passed, failed = [], []
    for line in text.splitlines():
        if not line.startswith("GATE_CHECK"):
            continue
        if match := re.fullmatch(r"GATE_CHECK PASS (\S+)", line):
            passed.append(match[1])
        elif match := re.match(r"GATE_CHECK FAIL (\S+)", line):
            failed.append(match[1])
        else:
            failed.append("malformed_gate_check")
    return passed, failed


EXPECTED_CHECKS = {"regression": 27, "storage": 8, "kselftest": 16}


def suite_checks(suite: str, text: str) -> tuple[list[str], list[str]]:
    passed, failed = parse_gate_checks(text)
    expected = EXPECTED_CHECKS[suite]
    if len(passed) != expected or len(set(passed)) != expected:
        failed.append(f"expected_{expected}_distinct_checks")
    if suite in ("regression", "storage"):
        marker = f"{suite.upper()}_FAILS="
        summaries = [line for line in text.splitlines() if line.startswith(marker)]
        if summaries != [marker + "0"]:
            failed.append(f"{suite}_failure_summary")
    return passed, failed


def esp_offset_bytes(img: Path) -> int:
    table = json.loads(subprocess.check_output(["sfdisk", "-J", str(img)], text=True))["partitiontable"]
    esp_type = "c12a7328-f81f-11d2-ba4b-00a0c93ec93b"
    esps = [p for p in table["partitions"] if p["type"].lower() == esp_type]
    if table.get("label") != "gpt" or table.get("unit") != "sectors" or len(esps) != 1:
        raise ValueError("base image must have exactly one GPT EFI system partition")
    start, sector = int(esps[0]["start"]), int(table["sectorsize"])
    if start <= 0 or sector not in (512, 4096):
        raise ValueError("invalid GPT ESP geometry")
    return start * sector


KERNEL_PATHS = ("/nilix/gen/g0001/kernel.elf", "/nilix/fallback/kernel.elf", "/kernel.elf")


def refresh_kernel_config(text: str, digest: str) -> str:
    """Update only entries whose kernel we replace, preserving other generations."""
    entries = re.split(r"(?m)(?=^[ \t]*entry[ \t])", text)
    updated = 0
    for i, entry in enumerate(entries):
        kernels = list(re.finditer(r"(?m)^([ \t]*)kernel[ \t]+(\S+)[ \t]*(\r?\n|$)", entry))
        if not any(m[2].replace("\\", "/") in KERNEL_PATHS for m in kernels):
            continue
        hashes = re.findall(r"(?m)^[ \t]*kernel_sha256\b", entry)
        if len(kernels) != 1 or len(hashes) > 1:
            raise ValueError("ambiguous kernel entry in nilix.cfg")
        if hashes:
            entries[i], count = re.subn(
                r"(?m)^([ \t]*kernel_sha256[ \t]+)[0-9a-fA-F]{64}([ \t]*\r?)$",
                rf"\g<1>{digest}\g<2>", entry,
            )
            if not count:
                raise ValueError("invalid kernel_sha256 in nilix.cfg")
        else:
            # The image builder allows entries without a pinned digest.
            kernel = kernels[0]
            newline = kernel[3] or "\n"
            offset = kernel.end() - len(kernel[3])
            entries[i] = (entry[:offset] + newline + kernel[1] + "kernel_sha256 "
                          + digest + entry[offset:])
        updated += 1
    if not updated:
        raise ValueError("no matching kernel path in nilix.cfg")
    return "".join(entries)


def ensure_base_image(args: argparse.Namespace) -> Path:
    if args.base_img:
        img = Path(args.base_img)
        if not img.is_file():
            raise FileNotFoundError(img)
        esp = f"{img}@@{esp_offset_bytes(img)}"
        kernel = Path(args.kernel_elf)
        digest = hashlib.sha256(kernel.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "nilix.cfg"
            mcopy = ["mcopy", "-o", "-i", esp]
            subprocess.run([*mcopy, "::/loader/nilix.cfg", str(cfg)], check=True)
            updated = refresh_kernel_config(cfg.read_bytes().decode("utf-8"), digest)
            cfg.write_bytes(updated.encode("utf-8"))
            for path in KERNEL_PATHS:
                subprocess.run([*mcopy, str(kernel), "::" + path], check=True)
            subprocess.run([*mcopy, str(args.efi_bin), "::/EFI/BOOT/BOOTX64.EFI"], check=True)
            subprocess.run([*mcopy, str(cfg), "::/loader/nilix.cfg"], check=True)
        fsync_file(img)
        return img

    img_dir = Path(args.work_dir) / "base_image"
    img_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = img_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(BUILD_GLIBC_SCRIPT),
        "--edition", "base",
        "--version", "ci-megatest",
        "--out-dir", str(img_dir),
        "--cache-dir", str(args.cache_dir),
        "--efi-bin", str(args.efi_bin),
        "--kernel-elf", str(args.kernel_elf),
        "--userspace-dir", str(args.userspace_dir),
        "--root-size-mb", "1536",
        "--no-qcow2",
        "--skip-glib-schemas",
    ]
    for pkg in EXTRA_PKGS:
        cmd += ["--extra-pkg", pkg]
    env = {**os.environ, "TMPDIR": str(tmp_dir)}
    print("[megatest] Building Debian 13 (glibc 2.41) CI megatest image...", flush=True)
    subprocess.run(cmd, env=env, check=True)
    out_img = img_dir / "nilix-ci-megatest-glibc-base-x86_64.img"
    fsync_file(out_img)
    return out_img


def prepare_kselftest_tarball(work_dir: Path) -> Path:
    tar_path = work_dir / "kselftest_v6.12.tar.gz"
    if tar_path.is_file():
        return tar_path
    repo = work_dir / "linux-kselftest"
    if not repo.is_dir():
        subprocess.run(
            [
                "git", "clone", "--depth=1", "--filter=blob:none", "--sparse",
                "-b", "v6.12", "https://github.com/torvalds/linux.git", str(repo),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git", "-C", str(repo), "sparse-checkout", "set",
                "tools/testing/selftests/seccomp",
                "tools/testing/selftests/futex",
                "tools/testing/selftests/clone3",
                "tools/testing/selftests/pidfd",
                "tools/testing/selftests/memfd",
                "tools/testing/selftests/timers",
                "tools/testing/selftests/mm",
                "tools/testing/selftests/sigaltstack",
            ],
            check=True,
        )
    subprocess.run(["tar", "-czf", str(tar_path), "-C", str(repo), "tools"], check=True)
    return tar_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Nilix OS KVM megatest CI gate")
    ap.add_argument(
        "--suites",
        default="regression,headless,storage,powercut,bench,trinity",
        help="Comma-separated suites: regression,headless,storage,powercut,bench,trinity,kselftest",
    )
    ap.add_argument("--efi-bin", default=str(ROOT / "esp/EFI/BOOT/BOOTX64.EFI"))
    ap.add_argument("--kernel-elf", default=str(ROOT / "esp/kernel.elf"))
    ap.add_argument("--userspace-dir", default=str(ROOT / "target/userspace-dist"))
    ap.add_argument("--cache-dir", default=str(ROOT / "build/.cache/debian-trixie"))
    ap.add_argument("--base-img", default=None, help="Reuse existing Debian 13 raw image")
    ap.add_argument("--work-dir", default=str(ROOT / "target/ci/megatest-work"))
    ap.add_argument("--out-dir", default=str(ROOT / "target/ci/megatest"))
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--mem", type=int, default=2048)
    ap.add_argument("--trinity-ops", type=int, default=40000)
    ap.add_argument("--trinity-timeout", type=int, default=180)
    ap.add_argument("--keep-work-dir", action="store_true")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    base_img = ensure_base_image(args)
    results: dict[str, dict] = {}
    bench_metrics: dict[str, str] = {}
    overall_ok = True

    try:
        for suite in suites:
            sdir = work_dir / f"suite_{suite}"
            sdir.mkdir(parents=True, exist_ok=True)
            log = out_dir / f"{suite}.log"

            if suite == "regression":
                script = sdir / "regression.sh"
                script.write_text(REGRESSION_SCRIPT, encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script, smp=args.smp, mem=args.mem, timeout=240,
                )
                passed, failed = suite_checks(suite, res["text"])
                ok = res["done"] and not res["panic"] and not failed
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": len(passed), "failed": failed, "panic": res["panic"],
                }

            elif suite == "headless":
                script = sdir / "headless.sh"
                script.write_text(HEADLESS_SCRIPT, encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script, smp=2, mem=1024, vga="none", timeout=60,
                    done_marker="HEADLESS_BOOT_OK",
                )
                ok = res["done"] and not res["panic"]
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": 1 if ok else 0, "failed": [] if ok else ["headless_vga_none"],
                    "panic": res["panic"],
                }

            elif suite == "storage":
                script = sdir / "storage.sh"
                script.write_text(STORAGE_SCRIPT, encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script, smp=args.smp, mem=args.mem, timeout=240,
                )
                passed, failed = suite_checks(suite, res["text"])
                ok = res["done"] and not res["panic"] and not failed
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": len(passed), "failed": failed, "panic": res["panic"],
                }

            elif suite == "powercut":
                pcut_disk = sdir / "pcut.img"
                shutil.copyfile(base_img, pcut_disk)
                script = sdir / "powercut.sh"
                script.write_text(POWERCUT_STATEFUL_SCRIPT, encoding="utf-8")
                r1 = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, reuse_disk=pcut_disk,
                    log_path=out_dir / "powercut_boot1.log", script_path=script,
                    smp=args.smp, mem=args.mem, timeout=90, powercut_marker="POWERCUT_NOW",
                )
                r2 = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, reuse_disk=pcut_disk,
                    log_path=out_dir / "powercut_boot2.log",
                    smp=args.smp, mem=args.mem, timeout=90, powercut_marker="POWERCUT_NOW",
                )
                r3 = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, reuse_disk=pcut_disk,
                    log_path=out_dir / "powercut_boot3.log",
                    smp=args.smp, mem=args.mem, timeout=90,
                )
                pcut_disk.unlink(missing_ok=True)
                passed, failed = parse_gate_checks(r3["text"])
                ok = (
                    r1["powercut"] and r2["powercut"] and r3["done"]
                    and not (r1["panic"] or r2["panic"] or r3["panic"])
                    and "ROUND2_FINAL_SURVIVED=100/100" in r3["text"]
                    and len(failed) == 0
                )
                results[suite] = {
                    "ok": ok,
                    "elapsed_s": round(r1["elapsed_s"] + r2["elapsed_s"] + r3["elapsed_s"], 2),
                    "passed": len(passed),
                    "failed": failed if failed else ([] if ok else ["powercut_survival"]),
                    "panic": r1["panic"] or r2["panic"] or r3["panic"],
                }

            elif suite == "bench":
                script = sdir / "bench.sh"
                script.write_text(BENCH_SCRIPT, encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script, smp=args.smp, mem=args.mem, timeout=180,
                )
                metrics = re.findall(r"^BENCH ([a-z0-9_]+)=([0-9]+(?:\.[0-9]+)?)\r?$", res["text"], re.M)
                bench_metrics = dict(metrics)
                passed, failed = parse_gate_checks(res["text"])
                if len(metrics) != len(BENCH_METRICS) or set(bench_metrics) != set(BENCH_METRICS):
                    failed.append("incomplete_bench_metrics")
                ok = res["done"] and not res["panic"] and passed == ["bench_suite_complete"] and not failed
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": len(passed), "failed": failed, "panic": res["panic"],
                    "metrics": bench_metrics,
                }

            elif suite == "trinity":
                script = sdir / "trinity.sh"
                script.write_text(make_trinity_script(args.trinity_ops, args.trinity_timeout), encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script, smp=args.smp, mem=args.mem,
                    timeout=args.trinity_timeout + 90,
                )
                passed, failed = parse_gate_checks(res["text"])
                ok = (res["done"] and not res["panic"] and not res["timeout"]
                      and passed == ["trinity_zero_panic_zero_deadlock"] and not failed)
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": len(passed), "failed": failed if failed else ([] if ok else ["trinity_run"]),
                    "panic": res["panic"],
                }

            elif suite == "kselftest":
                ks_tar = prepare_kselftest_tarball(work_dir)
                script = sdir / "kselftest.sh"
                script.write_text(KSELFTEST_SCRIPT, encoding="utf-8")
                res = run_kvm_boot(
                    base_img=base_img, work_dir=sdir, log_path=log,
                    script_path=script,
                    injections=[(ks_tar, "/opt/ks.tar.gz", 0o644)],
                    smp=args.smp, mem=args.mem, timeout=300,
                )
                passed, failed = suite_checks(suite, res["text"])
                ok = res["done"] and not res["panic"] and not failed
                results[suite] = {
                    "ok": ok, "elapsed_s": res["elapsed_s"],
                    "passed": len(passed), "failed": failed, "panic": res["panic"],
                }
            else:
                raise ValueError(f"Unknown suite: {suite}")

            if not results[suite]["ok"]:
                overall_ok = False
    finally:
        if not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    summary = {
        "overall_ok": overall_ok,
        "suites": results,
        "bench_metrics": bench_metrics,
    }
    (out_dir / "megatest-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "### Nilix OS Megatest & Regression Gate Summary",
        "",
        "| Suite | Result | Checks Passed | Failed | Kernel Panic | Duration |",
        "| :--- | :--- | ---: | :--- | :--- | ---: |",
    ]
    for sname, sres in results.items():
        badge = "PASS" if sres["ok"] else "FAIL"
        fstr = ", ".join(sres["failed"]) if sres["failed"] else "—"
        md_lines.append(
            f"| `{sname}` | **{badge}** | {sres['passed']} | {fstr} | {sres['panic']} | {sres['elapsed_s']}s |"
        )
    if bench_metrics:
        md_lines.extend(["", "#### Micro-Benchmark Telemetry (Shared Runner)", ""])
        for k, v in sorted(bench_metrics.items()):
            md_lines.append(f"- `{k}`: **{v}**")
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "megatest-summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
