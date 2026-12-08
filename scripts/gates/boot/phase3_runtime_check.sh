#!/bin/bash
# ============================================================================
# Nilix Phase 3 (Python/Go/runc runtime) + Phase 4 (Demand-Paged ELF) QEMU gate
# ============================================================================
# Compiles userspace/phase3_runtime_probe.c with musl-gcc (-static, > 128 KiB),
# packages it into a temporary ext2 disk image, boots the standard Nilix kernel
# (`esp/kernel.elf`) with `selftest=0 init=/mnt/phase3_runtime_probe`, and
# verifies every Phase 3 runtime marker plus Phase 4 demand-paged file-backed
# ELF loading (ext2 + tmpfs, Ring-3 + Ring-0 usercopy + mprotect + fork).
#
# Usage:   bash scripts/gates/boot/phase3_runtime_check.sh [esp_dir]
# Env:     OVMF_PATH (autodetect fallback if unset)
#          PHASE3_CHECK_TIMEOUT seconds (default 120)
# ============================================================================
set -euo pipefail

ROOT="$(dirname "$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")")"
ESP_SRC="${1:-$ROOT/esp}"
case "$ESP_SRC" in /*) ;; *) ESP_SRC="$ROOT/$ESP_SRC" ;; esac

TO="${PHASE3_CHECK_TIMEOUT:-120}"
CPUS="${PHASE3_CHECK_CPUS:-2}"
QEMU="${QEMU:-qemu-system-x86_64}"

if [ ! -f "$ESP_SRC/kernel.elf" ] || [ ! -f "$ESP_SRC/EFI/BOOT/BOOTX64.EFI" ]; then
    echo "PHASE3-CHECK FAIL: $ESP_SRC/kernel.elf or BOOTX64.EFI missing — run 'make build' first"
    exit 2
fi

if ! command -v musl-gcc >/dev/null 2>&1; then
    echo "PHASE3-CHECK BLOCKED: musl-gcc not found"
    exit 2
fi
if ! command -v mke2fs >/dev/null 2>&1; then
    echo "PHASE3-CHECK BLOCKED: mke2fs not found"
    exit 2
fi

if [ -n "${OVMF_PATH:-}" ] && [ -f "${OVMF_PATH:-}" ]; then
    OVMF="$OVMF_PATH"
elif [ -f /usr/share/qemu/OVMF.fd ]; then
    OVMF=/usr/share/qemu/OVMF.fd
elif [ -f /usr/share/ovmf/OVMF.fd ]; then
    OVMF=/usr/share/ovmf/OVMF.fd
elif [ -f /usr/share/OVMF/OVMF_CODE.fd ]; then
    OVMF=/usr/share/OVMF/OVMF_CODE.fd
else
    OVMF="$(find /usr/share/OVMF/ -type f -name 'OVMF_CODE*.fd' 2>/dev/null | head -n 1 || true)"
    if [ -z "$OVMF" ]; then
        echo "PHASE3-CHECK BLOCKED: OVMF firmware not found (set OVMF_PATH)"
        exit 2
    fi
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/nilix-phase3-gate.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/esp/EFI/BOOT" "$WORK/ext2_root"
cp "$ESP_SRC/EFI/BOOT/BOOTX64.EFI" "$WORK/esp/EFI/BOOT/BOOTX64.EFI"
cp "$ESP_SRC/kernel.elf" "$WORK/esp/kernel.elf"
printf 'selftest=0 init=/mnt/phase3_runtime_probe\n' > "$WORK/esp/cmdline.txt"

echo "=== Compiling userspace/phase3_runtime_probe.c (musl-gcc -Os -s -static) ==="
musl-gcc -Os -s -Wall -Wextra -Werror -static \
    "$ROOT/userspace/phase3_runtime_probe.c" \
    -o "$WORK/ext2_root/phase3_runtime_probe"
chmod 0755 "$WORK/ext2_root/phase3_runtime_probe"
BIN_SIZE="$(stat -c %s "$WORK/ext2_root/phase3_runtime_probe")"
echo "Built phase3_runtime_probe: ${BIN_SIZE} bytes"

echo "=== Building ext3 root image ==="
dd if=/dev/zero of="$WORK/ext2.img" bs=1M count=16 status=none
mke2fs -q -t ext3 -F -b 4096 -I 256 -J size=4 -d "$WORK/ext2_root" -L nilix-p3 "$WORK/ext2.img"

SERIAL_LOG="$WORK/serial.log"
: > "$SERIAL_LOG"

echo "=== Booting Nilix in QEMU (${CPUS} vCPU, timeout ${TO}s) ==="
timeout --signal=KILL "$TO" "$QEMU" \
    -bios "$OVMF" \
    -drive "format=raw,file=fat:rw:$WORK/esp" \
    -drive "id=disk0,if=none,format=raw,file=$WORK/ext2.img" \
    -device "virtio-blk-pci,drive=disk0" \
    -device "isa-debug-exit,iobase=0xf4,iosize=0x04" \
    -m 512M \
    -smp "$CPUS" \
    -cpu qemu64,+smep,+smap,+umip,+rdrand,+rdtscp \
    -serial "file:$SERIAL_LOG" \
    -display none \
    -no-reboot \
    </dev/null >/dev/null 2>&1 &
QEMU_PID=$!

# Poll for completion marker or panic, then terminate QEMU promptly.
DEADLINE=$((SECONDS + TO))
while kill -0 "$QEMU_PID" 2>/dev/null; do
    if grep -qF "PHASE3-RUNTIME-ALL-PASSED" "$SERIAL_LOG" 2>/dev/null && \
       grep -Eq '^Process 1 (exited with code|terminated with exit code) 0$' "$SERIAL_LOG" 2>/dev/null; then
        sleep 0.2
        kill -TERM "$QEMU_PID" 2>/dev/null || true
        break
    fi
    if grep -qF "KERNEL PANIC" "$SERIAL_LOG" 2>/dev/null || \
       grep -qF "PHASE3-FAIL" "$SERIAL_LOG" 2>/dev/null; then
        sleep 0.2
        kill -TERM "$QEMU_PID" 2>/dev/null || true
        break
    fi
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
        kill -KILL "$QEMU_PID" 2>/dev/null || true
        break
    fi
    sleep 0.2
done
wait "$QEMU_PID" 2>/dev/null || true

FAIL=0
check_marker() {
    local marker="$1"
    if grep -qF "$marker" "$SERIAL_LOG"; then
        echo "  [OK] $marker"
    else
        echo "  [MISS] $marker"
        FAIL=1
    fi
}

echo "=== Verifying Phase 3 + Phase 4 serial markers ==="
check_marker "PHASE3-PROBE-START"
check_marker "PHASE3-UNAME-OK"
check_marker "PHASE3-GO-RT-OK"
check_marker "PHASE3-PROC-PRCTL-OK"
check_marker "PHASE3-MOUNT-MKNOD-OK"
check_marker "PHASE3-GLIBC-FORK-OK"
check_marker "PHASE4-DEMAND-CHILD-OK:ext2 rss_delta_kb="
check_marker "PHASE4-DEMAND-CHILD-OK:tmpfs rss_delta_kb="
check_marker "PHASE4-DEMAND-ELF-OK"
check_marker "PHASE3-RUNTIME-ALL-PASSED"

if grep -Eq '^Process 1 (exited with code|terminated with exit code) 0$' "$SERIAL_LOG"; then
    echo "  [OK] Process 1 exited with code 0"
else
    echo "  [MISS] Process 1 clean exit 0"
    FAIL=1
fi

if grep -qF "KERNEL PANIC" "$SERIAL_LOG"; then
    echo "  [FAIL] KERNEL PANIC detected"
    FAIL=1
fi

if grep -qF "PHASE3-FAIL" "$SERIAL_LOG"; then
    echo "  [FAIL] Probe failure reported:"
    grep -F "PHASE3-FAIL" "$SERIAL_LOG"
    FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
    echo "=== Serial log tail (last 80 lines) ==="
    tail -n 80 "$SERIAL_LOG"
    echo "PHASE3-CHECK FAIL"
    exit 1
fi

echo "PHASE3-CHECK OK"
exit 0
