#!/bin/bash
# Runtime suite gate. Exit 0=complete, 1=failed, 2=incomplete, 3=qualified.
# ZERO_OS_STRICT_TESTS=1 rejects warnings, deferrals and skips.
# KERNEL_TEST_DISK requires the production JBD2 write probe.
# KERNEL_TEST_KEEP_LOGS=1 retains serial, process diagnostics and JSON counts.
# KERNEL_TEST_CPUS=2|4|8|16 boots that many vCPUs (default: QEMU's single CPU).
# KERNEL_TEST_MEM is the guest RAM as a QEMU size (default 256M; e.g. 3G for the
# large-memory ring3-mm lane).
# KERNEL_TEST_TIMEOUT may be raised to 2700 for the 16-vCPU 200-round final-owner
# gate; the default remains 900.
# KERNEL_TEST_TRACE_DEFAULT=full|phased is the caller's interrupt-trace default
# (full; the serial-only Ring-3 oracle selects phased). NILIX_QEMU_TRACE
# overrides it; a phased run of this gate's own verdict is diagnostic only.
# KERNEL_TEST_CPU_MODEL accepts baseline (default), x86-64-v3, or an explicit
# qemu64 model with +feature or -feature terms for CPU identity tests.
# KERNEL_TEST_REQUIRE_CPU_ID=gsbase|rdpid|rdtscp|lapic requires the boot to print
# `CPU identity lookup: <method>` exactly once (C3 repair 2, #90; Issue #109 §2.1):
# QEMU only warns when it drops a CPU feature, so the line shows which path ran.
set -u

# Resolve the repo root from this script's own location so it runs from any
# working directory (CI, the remote build host, a fresh clone) without a `cd`.
ROOT="$(dirname "$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")")"

QEMU=qemu-system-x86_64
# shellcheck source=scripts/ci/qemu_run.sh
source "$ROOT/scripts/ci/qemu_run.sh"
# ESP defaults to <repo>/esp; a relative override is resolved against the repo root
# (so `bash scripts/gates/boot/boot_check.sh esp` works the same from anywhere), absolute kept.
ESP="${1:-$ROOT/esp}"
case "$ESP" in /*) ;; *) ESP="$ROOT/$ESP" ;; esac
TO="${KERNEL_TEST_TIMEOUT:-900}"
if [[ ! "$TO" =~ ^[1-9][0-9]{0,3}$ ]] || (( TO > 2700 )); then
    echo "KERNEL-TEST BLOCKED: KERNEL_TEST_TIMEOUT must be an integer from 1 to 2700"
    exit 2
fi
MEM="${KERNEL_TEST_MEM:-256M}"
if [[ ! "$MEM" =~ ^[1-9][0-9]{0,4}[MG]$ ]]; then
    echo "KERNEL-TEST BLOCKED: KERNEL_TEST_MEM must be a QEMU size such as 256M or 3G"
    exit 2
fi
CPUS="${KERNEL_TEST_CPUS:-1}"
if [[ ! "$CPUS" =~ ^(1|2|4|8|16)$ ]]; then
    echo "KERNEL-TEST BLOCKED: KERNEL_TEST_CPUS must be 1, 2, 4, 8 or 16"
    exit 2
fi
smp_args=()
[ "$CPUS" = 1 ] || smp_args=(-smp "$CPUS")
TRACE_DEFAULT="${KERNEL_TEST_TRACE_DEFAULT:-full}"
if [[ ! "$TRACE_DEFAULT" =~ ^(full|phased)$ ]]; then
    echo "KERNEL-TEST BLOCKED: KERNEL_TEST_TRACE_DEFAULT must be full or phased"
    exit 2
fi
QEMU_TRACE_POLICY="$(qemu_trace_policy "$TRACE_DEFAULT")" || exit 2
CPU_MODEL="${KERNEL_TEST_CPU_MODEL:-baseline}"
if [[ "$CPU_MODEL" == x86-64-v3 ]]; then
    IFS= read -r CPU_MODEL < "$ROOT/scripts/ci/qemu-x86-64-v3.cpu" || exit 2
elif [[ "$CPU_MODEL" == baseline ]]; then
    CPU_MODEL=qemu64,+smep,+smap,+umip,+rdrand,+rdtscp
elif [[ ! "$CPU_MODEL" =~ ^qemu64(,[+-][a-z0-9_.]+(-[a-z0-9_.]+)*)*$ ]]; then
    echo "KERNEL-TEST BLOCKED: expected baseline, x86-64-v3 or qemu64 with feature terms"
    exit 2
fi
REQUIRE_CPU_ID="${KERNEL_TEST_REQUIRE_CPU_ID:-}"
if [[ -n "$REQUIRE_CPU_ID" && ! "$REQUIRE_CPU_ID" =~ ^(gsbase|rdpid|rdtscp|lapic)$ ]]; then
    echo "KERNEL-TEST BLOCKED: KERNEL_TEST_REQUIRE_CPU_ID must be gsbase, rdpid, rdtscp or lapic"
    exit 2
fi
for tool in "$QEMU" timeout python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "KERNEL-TEST BLOCKED: $tool not found in PATH"
        exit 2
    fi
done

# OVMF firmware autodetect (mirrors the Makefile OVMF_PATH logic).
if [ -n "${OVMF_PATH:-}" ] && [ -f "${OVMF_PATH:-}" ]; then
    OVMF="$OVMF_PATH"
elif [ -f /usr/share/qemu/OVMF.fd ]; then
    OVMF=/usr/share/qemu/OVMF.fd
elif [ -f /usr/share/ovmf/OVMF.fd ]; then
    OVMF=/usr/share/ovmf/OVMF.fd
elif [ -f /usr/share/OVMF/OVMF_CODE.fd ]; then
    OVMF=/usr/share/OVMF/OVMF_CODE.fd
else
    echo "KERNEL-TEST FAIL: OVMF firmware not found (set OVMF_PATH)"
    exit 2
fi

if [ ! -f "$ESP/kernel.elf" ]; then
    echo "KERNEL-TEST FAIL: $ESP/kernel.elf missing — run 'make build' first"
    exit 2
fi

ser="$(mktemp)" || exit 2
intlog="$(mktemp)" || exit 2
qemuerr="$(mktemp)" || exit 2
timeoutlog="$(mktemp)" || exit 2
QEMU_TRACE_INTLOG="$intlog"
QEMU_TRACE_CPUS="$CPUS"
cleanup() {
    if [ "${KERNEL_TEST_KEEP_LOGS:-0}" = 1 ]; then
        echo "KERNEL-TEST ARTIFACTS: serial=$ser intlog=$intlog qemuerr=$qemuerr timeoutlog=$timeoutlog counts=$ser.counts.json gate_status=$ser.gate.status termination=$ser.run.json qemu_status=$ser.qemu.status trace=$ser.trace.json"
    else
        rm -rf -- "$ser.inputs"
        rm -f "$ser" "$intlog" "$qemuerr" "$timeoutlog" "$ser.counts.json" "$ser.gate.status" "$ser.run.json" "$ser.qemu.status" "$ser.trace.json"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 131' QUIT
trap 'exit 143' TERM

disk_args=()
disk_checks=()
selftest=runtime
if [[ -n "${KERNEL_TEST_DISK:-}" ]]; then
    logical_block_size="${KERNEL_TEST_BLOCK_SIZE:-512}"
    if [[ "$logical_block_size" != 512 && "$logical_block_size" != 4096 ]]; then
        echo "KERNEL-TEST BLOCKED: KERNEL_TEST_BLOCK_SIZE must be 512 or 4096"
        exit 2
    fi
    case "$KERNEL_TEST_DISK" in /*) ;; *) KERNEL_TEST_DISK="$ROOT/$KERNEL_TEST_DISK" ;; esac
    if [[ ! -f "$KERNEL_TEST_DISK" ]]; then
        echo "KERNEL-TEST BLOCKED: journaled test disk not found: $KERNEL_TEST_DISK"
        exit 2
    fi
    # KERNEL_TEST_DISK is a disposable whole-disk fixture, attached as vda.
    selftest=vda
    disk_args=(-drive "if=none,file=$KERNEL_TEST_DISK,format=raw,id=vdisk0,cache=writeback,discard=unmap"
               -device "virtio-blk-pci,drive=vdisk0,logical_block_size=$logical_block_size,physical_block_size=$logical_block_size")
    # The legacy machine has no IOMMU. A real disk then emits a DMA warning,
    # which the strict suite must reject. Use the tested Q35 topology and
    # require the guest's activation evidence in addition to the disk probes.
    if [[ "${ZERO_OS_STRICT_TESTS:-0}" == 1 ]]; then
        disk_args+=(-machine q35 -device intel-iommu,intremap=on)
        disk_checks+=(--require-iommu)
    fi
fi

python3 "$ROOT/scripts/ci/gate_inputs.py" prepare --selftest "$selftest" --source "$ESP" --output "$ser.inputs" \
    --firmware "$OVMF" --qemu "$(command -v "$QEMU")" || exit 2
"$QEMU" --version > "$ser.inputs/qemu.version" 2>&1 || exit 2

run_gate_qemu "$TO" "${KERNEL_TEST_COMPLETION_PROFILE:-runtime}" "$QEMU" -bios "$OVMF" \
    -drive format=raw,file=fat:"$ser.inputs/esp",snapshot=on \
    "${disk_args[@]}" \
    -netdev user,id=net0,restrict=on,ipv6=off \
    -device virtio-net-pci,netdev=net0,romfile= \
    -m "$MEM" "${smp_args[@]}" -vga std -no-reboot -no-shutdown \
    -cpu "$CPU_MODEL" \
    -display none -serial "file:$ser" \
    -d int,cpu_reset -D "$intlog"
qemu_status=$?
printf '%s\n' "$qemu_status" > "$ser.qemu.status"

python3 "$ROOT/scripts/ci/gate_log.py" --serial "$ser" --intlog "$intlog" \
    --qemu-stderr "$qemuerr" --timeout-stderr "$timeoutlog" --qemu-status "$qemu_status" --termination-mode "${QEMU_GATE_MODE:-completion}" --termination-receipt "$ser.run.json" --json-output "$ser.counts.json" \
    --trace-policy "$QEMU_TRACE_POLICY" --trace-default full --trace-receipt "$ser.trace.json" "${disk_checks[@]}"
rc=$?
python3 "$ROOT/scripts/ci/gate_inputs.py" verify --output "$ser.inputs" || rc=1
if [[ "${KERNEL_TEST_CPU_MODEL:-}" == x86-64-v3 ]] &&
   ! grep -Eq 'FPU/SIMD support enabled \(XSAVE(OPT)?/XRSTOR ready, XCR0=0x7\)' "$ser"; then
    echo "KERNEL-TEST FAIL: x86-64-v3 requires XCR0=0x7 in the guest"
    rc=1
fi
if [[ -n "${KERNEL_TEST_DISK:-}" && "$rc" -ne 2 ]]; then
    ser_clean="$(tr -d '\r' < "$ser")"
    if ! printf '%s\n' "$ser_clean" | grep -Eq '(^|\] )R180-6 production JBD2 write path passed$'; then
        echo "KERNEL-TEST FAIL: missing production JBD2 write probe"
        rc=1
    fi
    if ! printf '%s\n' "$ser_clean" | grep -Eq '(^|\] )EXT2-MUT production truncate path passed$'; then
        echo "KERNEL-TEST FAIL: missing production truncate probe"
        rc=1
    fi
    if ! printf '%s\n' "$ser_clean" | grep -Eq '(^|\] )EXT2-MUT production indirect path passed$'; then
        echo "KERNEL-TEST FAIL: missing production indirect probe"
        rc=1
    fi
    if ! printf '%s\n' "$ser_clean" | grep -Eq '(^|\] )EXT2-MUT production namespace path passed$'; then
        echo "KERNEL-TEST FAIL: missing Ext2 namespace/cache lifecycle evidence"
        rc=1
    fi
    if ! printf '%s\n' "$ser_clean" | awk -v expected_bytes="$logical_block_size" '
        match($0, /^KSA-019-BLOCK PASS sector_bytes=([0-9]+) sector=([0-9]+) capacity_sectors=([0-9]+) restored=exact$/, m) {
            if (m[1] + 0 == expected_bytes + 0 && m[3] + 0 > 0 && m[2] + 0 < m[3] + 0) {
                found = 1
            }
        }
        END { exit(found ? 0 : 1) }
    '; then
        echo "KERNEL-TEST FAIL: missing actual logical-sector round-trip/restoration evidence"
        rc=1
    fi
fi
if [[ -n "$REQUIRE_CPU_ID" ]]; then
    identity_lines="$(tr -d '\r' < "$ser" | grep -E '^CPU identity lookup: ' || true)"
    if [[ "$identity_lines" != "CPU identity lookup: $REQUIRE_CPU_ID" ]]; then
        echo "KERNEL-TEST FAIL: expected exactly one line 'CPU identity lookup: $REQUIRE_CPU_ID', found: ${identity_lines:-none}"
        rc=1
    fi
fi
if [ "$rc" -ne 0 ]; then
    echo "KERNEL-TEST NOT-PASSED: gate status=$rc (1=failure, 2=incomplete, 3=qualified)"
    echo "--- serial tail ---"
    tail -25 "$ser" 2>/dev/null | sed 's/^/    /'
    echo "--- timeout / QEMU stderr ---"
    tail -20 "$timeoutlog" "$qemuerr" 2>/dev/null | sed 's/^/    /'
fi

if [ "$rc" -eq 0 ]; then
    echo "KERNEL-TEST OK: runtime summary + PID 1 completion, no fatal markers or qualifications"
fi
printf '%s\n' "$rc" > "$ser.gate.status"
exit "$rc"
