#!/usr/bin/env python3
"""Nilix #68 (N4.6) unmodified nginx + host curl + independent PCAP wire oracle gate.

Exercises an unmodified static musl nginx binary running inside Nilix over real
virtio-net + QEMU SLIRP (`hostfwd`) with real host `curl` as client, then audits
the external QEMU `filter-dump` PCAP independently via `pcap_wire_oracle.py`.

Workload:
  1. Guest boots and verifies R94-12 default-deny on /proc/net/firewall.
  2. Guest opens only TCP dport 8080 via /proc/net/firewall (port 8081 stays
     default-deny DROP) and launches unmodified nginx 1.26.3 (`use epoll;`).
  3. Host runs real `curl` requests over virtio-net:
       - GET /           -> HTTP/1.1 200 OK, Server: nginx/1.26.3, exact body
       - GET /bulk.txt   -> 16 KiB multi-MSS response, exact SHA-256 verification
       - GET /a.txt + /b.txt over HTTP/1.1 keep-alive connection reuse
       - GET /missing    -> HTTP/1.1 404 Not Found
       - Negative check on firewalled port 8081 -> blocked by default-deny
  4. Guest cleanly stops nginx (SIGTERM), resets /proc/net/firewall, exits 0.
  5. Host audits the raw QEMU filter-dump PCAP with pcap_wire_oracle.audit_pcap():
       - Zero bad IPv4 / TCP checksums on guest TX
       - Valid gateway MAC (52:55:0a:00:02:02), zero self-MAC egress
       - >= 3 completed TCP 3-way handshakes, >= 16 KiB guest TCP payload,
         >= 3 HTTP/1.1 200 responses on wire, clean FIN teardown, zero RSTs
       - Zero SYN|ACK from firewalled port 8081

On success, prints `NGINX-GATE OK` and exits 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gates.qemu import pcap_wire_oracle

CPU_MODEL = "qemu64,+smep,+smap,+umip,+rdrand,+rdtscp"

PID1_EXIT_RE = re.compile(
    r"Process 1 (?:exited with code|terminated with exit code) (-?[0-9]+)\s*$",
    re.MULTILINE,
)
FATAL_RE = re.compile(
    r"\bKERNEL PANIC\b|\bpanicked at\b|\bPANIC:|\btriple fault\b|^BB-ERROR |^NGINX-ERROR ",
    re.MULTILINE,
)

INDEX_BODY = b"NILIX-NGINX-HELLO-68\n"
A_BODY = b"NILIX-KEEPALIVE-A-68\n"
B_BODY = b"NILIX-KEEPALIVE-B-68\n"
DONE_BODY = b"NILIX-NGINX-DONE-68\n"
# 16 KiB deterministic multi-MSS payload (11+ Ethernet TCP segments).
BULK_BODY = (b"0123456789abcdefNILIX-NET-QUAL-68-BULK-LINE-DATA-0123456789abcde\n" * 256)

NGINX_CONF = """worker_processes 1;
master_process on;
daemon off;
user root root;
pid /tmp/nginx/nginx.pid;
error_log /tmp/nginx/error.log info;

events {
    use epoll;
    worker_connections 64;
}

http {
    access_log /tmp/nginx/access.log;
    sendfile off;
    tcp_nopush off;
    tcp_nodelay on;
    keepalive_timeout 5;
    client_body_temp_path /tmp/nginx/body;

    server {
        listen 0.0.0.0:8080;
        server_name localhost;
        root /mnt/test/www;

        location / {
            index index.html;
        }
    }
}
"""

GATE_SCRIPT_SH = """#!/mnt/test/bin/busybox sh
set -eu

mkdir /etc 2>/dev/null || true
mkdir /tmp/nginx 2>/dev/null || true
mkdir /tmp/nginx/body 2>/dev/null || true
mkdir /tmp/nginx/logs 2>/dev/null || true
echo "root:x:0:0:root:/:/bin/sh" > /etc/passwd
echo "root:x:0:" > /etc/group

# 1. Verify R94-12 default-deny firewall on boot and open only TCP dport 8080.
fw_before="$(cat /proc/net/firewall)"
echo "$fw_before" | grep -q "^policy=drop$"
printf 'allow tcp dport 8080\\n' > /proc/net/firewall
fw_after="$(cat /proc/net/firewall)"
echo "$fw_after" | grep -q "action=accept proto=tcp dport=8080"

# 2. Launch unmodified nginx 1.26.3 in background.
/mnt/test/bin/nginx -p /tmp/nginx -c /mnt/test/nginx.conf >/tmp/nginx/stdout.log 2>/tmp/nginx/stderr.log &
NGINX_PID=$!

# Wait for pidfile (bounded).
i=0
while [ "$i" -lt 50 ]; do
    if [ -s /tmp/nginx/nginx.pid ]; then
        break
    fi
    if ! kill -0 "$NGINX_PID" 2>/dev/null; then
        echo "NGINX-ERROR nginx exited before ready"
        cat /tmp/nginx/stderr.log || true
        cat /tmp/nginx/error.log || true
        exit 1
    fi
    sleep 1
    i=$((i + 1))
done

if ! kill -0 "$NGINX_PID" 2>/dev/null; then
    echo "NGINX-ERROR nginx not alive"
    cat /tmp/nginx/stderr.log || true
    cat /tmp/nginx/error.log || true
    exit 1
fi

echo "NGINX-READY pid=$NGINX_PID"

# Wait for host curl suite to complete and fetch /done.txt.
ticks=0
while [ "$ticks" -lt 120 ]; do
    if grep -q 'GET /done.txt ' /tmp/nginx/access.log 2>/dev/null; then
        break
    fi
    sleep 1
    ticks=$((ticks + 1))
done

kill -TERM "$NGINX_PID" 2>/dev/null || true
wait "$NGINX_PID" || true

# Restore default-deny firewall and verify.
printf 'reset\\n' > /proc/net/firewall
if cat /proc/net/firewall | grep -q "dport=8080"; then
    echo "NGINX-ERROR firewall reset failed"
    exit 1
fi

echo "--- nginx access.log ---"
cat /tmp/nginx/access.log || true
echo "--- nginx error.log ---"
cat /tmp/nginx/error.log || true
echo "NGINX-GATE-GUEST-OK"
"""


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def stage_ext3_disk(disk_path: Path, busybox_bin: Path, nginx_bin: Path) -> None:
    """Create a disposable 64 MiB Ext3 disk mounted at /mnt with /test/{bin,www,...}."""
    with tempfile.TemporaryDirectory(prefix="nilix-nginx-stage-") as td:
        tmp = Path(td)
        tmp_img = tmp / "nginx.img"
        with tmp_img.open("wb") as fp:
            fp.truncate(64 * 1024 * 1024)
        subprocess.run(
            ["mkfs.ext3", "-q", "-F", "-b", "4096", "-I", "256", "-J", "size=4", "-L", "nilix-ng", str(tmp_img)],
            check=True,
        )

        files = {
            "nginx.conf": NGINX_CONF.encode("utf-8"),
            "verify_persist.sh": GATE_SCRIPT_SH.encode("utf-8"),
            "boot2.flag": b"1\n",
            "index.html": INDEX_BODY,
            "a.txt": A_BODY,
            "b.txt": B_BODY,
            "bulk.txt": BULK_BODY,
            "done.txt": DONE_BODY,
        }
        staged: dict[str, Path] = {}
        for name, data in files.items():
            p = tmp / name
            p.write_bytes(data)
            staged[name] = p

        cmds = [
            "mkdir /test",
            "mkdir /test/bin",
            "mkdir /test/www",
            f"write {busybox_bin} /test/bin/busybox",
            "set_inode_field /test/bin/busybox mode 0100755",
            f"write {nginx_bin} /test/bin/nginx",
            "set_inode_field /test/bin/nginx mode 0100755",
            f"write {staged['nginx.conf']} /test/nginx.conf",
            "set_inode_field /test/nginx.conf mode 0100644",
            f"write {staged['verify_persist.sh']} /test/verify_persist.sh",
            "set_inode_field /test/verify_persist.sh mode 0100755",
            f"write {staged['boot2.flag']} /test/boot2.flag",
            "set_inode_field /test/boot2.flag mode 0100644",
            f"write {staged['index.html']} /test/www/index.html",
            "set_inode_field /test/www/index.html mode 0100644",
            f"write {staged['a.txt']} /test/www/a.txt",
            "set_inode_field /test/www/a.txt mode 0100644",
            f"write {staged['b.txt']} /test/www/b.txt",
            "set_inode_field /test/www/b.txt mode 0100644",
            f"write {staged['bulk.txt']} /test/www/bulk.txt",
            "set_inode_field /test/www/bulk.txt mode 0100644",
            f"write {staged['done.txt']} /test/www/done.txt",
            "set_inode_field /test/www/done.txt mode 0100644",
        ]
        cmd_file = tmp / "debugfs.cmds"
        cmd_file.write_text("\n".join(cmds) + "\n", encoding="utf-8")
        subprocess.run(
            ["debugfs", "-w", "-f", str(cmd_file), str(tmp_img)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.move(str(tmp_img), str(disk_path))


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

    def send(self, payload: bytes) -> None:
        self.stdin.write(payload)
        self.stdin.flush()

    def pump_brief(self) -> None:
        self._pump(0.05)


def qemu_cmd(
    esp: Path,
    disk: Path,
    ovmf: Path,
    pcap_path: Path,
    host_open_port: int,
    host_closed_port: int,
    cpus: int,
    mem: str,
    accel: str,
) -> list[str]:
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
        "-cpu",
        CPU_MODEL,
        "-netdev",
        (
            f"user,id=net0,restrict=on,ipv6=off,"
            f"hostfwd=tcp:127.0.0.1:{host_open_port}-10.0.2.15:8080,"
            f"hostfwd=tcp:127.0.0.1:{host_closed_port}-10.0.2.15:8081"
        ),
        "-device",
        "virtio-net-pci,netdev=net0,romfile=",
        "-object",
        f"filter-dump,id=f0,netdev=net0,file={pcap_path}",
        "-display",
        "none",
        "-monitor",
        "none",
        "-serial",
        "stdio",
    ]
    if accel == "kvm":
        cmd.extend(["-accel", "kvm"])
    return cmd


def run_curl(args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["curl", *args],
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def drive_curl_workload(
    sess: SerialSession,
    host_open_port: int,
    host_closed_port: int,
) -> dict[str, object]:
    """Run real host curl requests against nginx inside Nilix."""
    base = f"http://127.0.0.1:{host_open_port}"

    # Poll briefly until nginx has bound its listen socket (after pidfile creation).
    last_err = ""
    for _ in range(25):
        sess.pump_brief()
        r = run_curl(["-fsS", "--max-time", "3", "-i", f"{base}/"], timeout=5.0)
        if r.returncode == 0 and INDEX_BODY in r.stdout:
            header_blob = r.stdout.split(b"\r\n\r\n", 1)[0].decode("latin1", errors="replace")
            if "HTTP/1.1 200 OK" not in header_blob:
                raise RuntimeError(f"GET / missing 200 OK status line: {header_blob!r}")
            if "Server: nginx/1.26.3" not in header_blob:
                raise RuntimeError(f"GET / missing unmodified nginx Server header: {header_blob!r}")
            body = r.stdout.split(b"\r\n\r\n", 1)[1]
            if body != INDEX_BODY:
                raise RuntimeError(f"GET / body mismatch: {body!r} != {INDEX_BODY!r}")
            break
        last_err = f"rc={r.returncode} stderr={r.stderr.decode('utf-8', errors='replace').strip()}"
        time.sleep(0.4)
    else:
        raise RuntimeError(f"GET / never succeeded: {last_err}")

    # 2. Bulk 16 KiB multi-MSS transfer with exact SHA-256 verification.
    r_bulk = run_curl(["-fsS", "--max-time", "10", f"{base}/bulk.txt"], timeout=12.0)
    if r_bulk.returncode != 0:
        raise RuntimeError(
            f"GET /bulk.txt failed rc={r_bulk.returncode} "
            f"stderr={r_bulk.stderr.decode('utf-8', errors='replace')}"
        )
    if r_bulk.stdout != BULK_BODY:
        raise RuntimeError(
            f"GET /bulk.txt payload mismatch: got {len(r_bulk.stdout)}B "
            f"(sha256={hashlib.sha256(r_bulk.stdout).hexdigest()}), "
            f"expected {len(BULK_BODY)}B (sha256={hashlib.sha256(BULK_BODY).hexdigest()})"
        )

    # 3. HTTP/1.1 keep-alive connection reuse across two requests in one curl invocation.
    r_ka = run_curl(
        ["-fsS", "--http1.1", "--max-time", "10", f"{base}/a.txt", f"{base}/b.txt"],
        timeout=12.0,
    )
    if r_ka.returncode != 0 or r_ka.stdout != (A_BODY + B_BODY):
        raise RuntimeError(
            f"keep-alive GET /a.txt + /b.txt failed rc={r_ka.returncode} "
            f"stdout={r_ka.stdout!r} stderr={r_ka.stderr.decode('utf-8', errors='replace')}"
        )

    # 4. 404 Not Found check.
    r_404 = run_curl(
        ["-sS", "--max-time", "10", "-o", "/dev/null", "-w", "%{http_code}", f"{base}/missing-404"],
        timeout=12.0,
    )
    if r_404.returncode != 0 or r_404.stdout.strip() != b"404":
        raise RuntimeError(
            f"GET /missing-404 expected 404, got rc={r_404.returncode} code={r_404.stdout!r}"
        )

    # 5. Negative check: firewalled port 8081 MUST NOT answer HTTP (default-deny).
    r_closed = run_curl(
        ["-sS", "--max-time", "2", f"http://127.0.0.1:{host_closed_port}/"],
        timeout=5.0,
    )
    if r_closed.returncode == 0:
        raise RuntimeError(
            f"security violation: firewalled port 8081 answered HTTP: {r_closed.stdout!r}"
        )

    # 6. Trigger clean guest shutdown via /done.txt.
    r_done = run_curl(["-fsS", "--max-time", "10", f"{base}/done.txt"], timeout=12.0)
    if r_done.returncode != 0 or r_done.stdout != DONE_BODY:
        raise RuntimeError(
            f"GET /done.txt failed rc={r_done.returncode} stdout={r_done.stdout!r}"
        )

    return {
        "index_ok": True,
        "bulk_bytes": len(r_bulk.stdout),
        "bulk_sha256": hashlib.sha256(r_bulk.stdout).hexdigest(),
        "keepalive_ok": True,
        "not_found_404_ok": True,
        "closed_port_blocked": True,
        "done_ok": True,
    }


def stop_qemu(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def find_ovmf() -> Path:
    env = os.environ.get("OVMF_PATH")
    if env and Path(env).is_file():
        return Path(env)
    for cand in (
        "/usr/share/edk2/ovmf/OVMF_CODE.fd",
        "/usr/share/OVMF/OVMF_CODE.fd",
        "/usr/share/ovmf/OVMF.fd",
        "/usr/share/qemu/OVMF.fd",
    ):
        if Path(cand).is_file():
            return Path(cand)
    raise RuntimeError("OVMF firmware not found; set OVMF_PATH")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Nilix #68 unmodified nginx + curl + PCAP wire oracle gate")
    parser.add_argument("--esp", type=Path, required=True)
    parser.add_argument("--busybox", type=Path, required=True)
    parser.add_argument("--nginx", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--mem", default="512M")
    parser.add_argument("--accel", choices=("tcg", "kvm"), default="tcg")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--keep-artifacts", type=Path, default=None)
    args = parser.parse_args(argv)

    ovmf = find_ovmf()
    host_open_port = pick_free_port()
    host_closed_port = pick_free_port()

    if args.keep_artifacts is not None:
        args.keep_artifacts.mkdir(parents=True, exist_ok=True)
        run_dir = args.keep_artifacts
        cleanup_ctx = None
    else:
        cleanup_ctx = tempfile.TemporaryDirectory(prefix="nilix-nginx-gate-")
        run_dir = Path(cleanup_ctx.name)

    try:
        disk_path = run_dir / "nginx-disk.img"
        pcap_path = run_dir / "wire.pcap"
        serial_log = run_dir / "serial.log"
        qemu_err = run_dir / "qemu.stderr"
        serial_log.write_text("", encoding="utf-8")

        stage_ext3_disk(disk_path, args.busybox, args.nginx)
        cmd = qemu_cmd(
            args.esp,
            disk_path,
            ovmf,
            pcap_path,
            host_open_port,
            host_closed_port,
            args.cpus,
            args.mem,
            args.accel,
        )

        with qemu_err.open("wb") as errf:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errf,
            )
            try:
                sess = SerialSession(proc, serial_log)
                sess.wait_for("NGINX-READY", timeout=args.timeout)
                curl_summary = drive_curl_workload(sess, host_open_port, host_closed_port)
                sess.wait_for("NGINX-GATE-GUEST-OK", timeout=30)
                # Let PID 1 exit cleanly, then terminate QEMU so filter-dump flushes PCAP.
                try:
                    sess.wait_for("CI-EXIT pid=1 code=0", timeout=15)
                except RuntimeError:
                    pass
            finally:
                stop_qemu(proc)

        log_text = serial_log.read_text(encoding="utf-8", errors="replace")
        if FATAL_RE.search(log_text):
            print("NGINX-GATE FAIL: fatal kernel panic or error marker observed", file=sys.stderr)
            print(log_text[-4000:], file=sys.stderr)
            return 1
        exits = [int(m.group(1)) for m in PID1_EXIT_RE.finditer(log_text)]
        if exits != [0]:
            print(f"NGINX-GATE FAIL: expected PID 1 exit [0], observed {exits}", file=sys.stderr)
            print(log_text[-4000:], file=sys.stderr)
            return 1

        wire_report = pcap_wire_oracle.audit_pcap(
            pcap_path,
            guest_ip="10.0.2.15",
            server_port=8080,
            min_handshakes=3,
            min_guest_payload_bytes=len(BULK_BODY),
            min_http_200=3,
            require_clean_fin=True,
            closed_port=8081,
        )
        receipt = {
            "curl": curl_summary,
            "wire": wire_report.to_dict(),
        }
        (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        if not wire_report.ok:
            print("NGINX-GATE FAIL: independent PCAP wire oracle rejected capture", file=sys.stderr)
            for err in wire_report.errors:
                print(f"  WIRE ERROR: {err}", file=sys.stderr)
            print(json.dumps(receipt, indent=2), file=sys.stderr)
            return 1

        print(
            f"NGINX-GATE OK handshakes={wire_report.completed_handshakes} "
            f"fin_flows={wire_report.clean_fin_flows} http200={wire_report.http_200_responses_on_wire} "
            f"guest_tx_frames={wire_report.guest_tx_frames} payload_bytes={wire_report.guest_tx_payload_bytes} "
            f"bad_ip_csum={wire_report.bad_ipv4_checksums} bad_tcp_csum={wire_report.bad_tcp_checksums} "
            f"self_mac={wire_report.self_mac_egress} rsts={wire_report.unexpected_rsts} "
            f"closed_synacks={wire_report.closed_port_synacks}"
        )
        return 0
    except Exception as exc:
        print(f"NGINX-GATE FAIL: {exc}", file=sys.stderr)
        sl = run_dir / "serial.log"
        if sl.is_file():
            tail = sl.read_text(encoding="utf-8", errors="replace")[-4000:]
            if tail:
                print("=== serial tail ===", file=sys.stderr)
                print(tail, file=sys.stderr)
        return 1
    finally:
        if cleanup_ctx is not None:
            cleanup_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
