#!/bin/bash
# Focused PR86-1 gate. Uses the same markers as the full ring3-mm oracle.
# Build with NILIX_ST_K2_FINAL_OWNER_FOCUSED=1; negative control additionally
# sets NILIX_ST_K2_FINAL_OWNER_NEGATIVE=1 and must fail this unchanged gate.
set -u
ROOT="$(dirname "$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")")")"
ESP="${1:-$ROOT/kernel-target/syscall-focused/esp}"
# Only the outer caller decides whether to retain this run. Nested inputs
# and receipts are all under a directory we own, including on early exits.
artifact_dir=$(mktemp -d "${TMPDIR:-/tmp}/nilix-syscall-focused.XXXXXXXX") || exit 2
[[ -n "$artifact_dir" && -d "$artifact_dir" ]] || exit 2
keep_logs="${KEEP_LOGS:-${KERNEL_TEST_KEEP_LOGS:-0}}"
cleanup() {
    if [[ "$keep_logs" == 1 ]]; then
        echo "FINAL-OWNER ARTIFACTS: $artifact_dir"
    else
        rm -rf -- "$artifact_dir"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
BOOT_LOG="$artifact_dir/boot.log"
export TMPDIR="$artifact_dir"
# Always collect at completion: the Extended lane exports window mode for its
# stability gates, but this focused release-window probe must not idle to the
# deadline after it has already reached its verdict. Export it so the later
# verify_gate_termination check uses the same completion contract.
export QEMU_GATE_MODE=completion
KERNEL_TEST_COMPLETION_PROFILE=ring3 KERNEL_TEST_KEEP_LOGS=1 \
    bash "$ROOT/scripts/gates/boot/kernel_test.sh" "$ESP" > "$BOOT_LOG" 2>&1
boot_status=$?
grep -E 'GATE-LOG|KERNEL-TEST' "$BOOT_LOG"
ser="$(sed -n 's/^KERNEL-TEST ARTIFACTS: serial=\(.*\) intlog=.*/\1/p' "$BOOT_LOG" | tail -1)"
if [[ "$ser" != "$artifact_dir/"* || ! -s "$ser" ]]; then
    echo 'FINAL-OWNER BLOCKED: missing serial artifact'
    exit 2
fi
source "$ROOT/scripts/ci/qemu_run.sh"
timeoutlog="$(sed -n 's/.* timeoutlog=\(.*\) counts=.*/\1/p' "$BOOT_LOG" | tail -1)"
qemu_status="$(cat "$ser.qemu.status" 2>/dev/null || echo 125)"
fail=0
# This focused guest has no deliberate fatal faults. Preserve all underlying
# input-integrity, runtime and terminal-fault checks. Status 3 retains the
# runtime suite's explicitly reported qualifications; it is not a strict pass.
if [ "$boot_status" -ne 0 ] && [ "$boot_status" -ne 3 ]; then
    fail=1
fi
verify_gate_termination || fail=1
python3 "$ROOT/scripts/gates/boot/shared_final_owner_oracle.py" "$ser" \
    --cpus "${KERNEL_TEST_CPUS:-1}" --iterations "${NILIX_ST_K2_FINAL_OWNER_ITERS:-200}" || fail=1
if grep -Eq 'KERNEL PANIC|panicked at|PANIC:|\[(PAGE FAULT|DOUBLE FAULT|GPF|#UD|FATAL|FAIL)\]|triple fault' "$ser" \
    || ! grep -Fxq '  Results: 1 passed, 0 failed' "$ser" \
    || ! grep -Fxq 'Process 1 terminated with exit code 0' "$ser"; then
    fail=1
fi
if [ "$fail" -ne 0 ]; then
    echo 'FINAL-OWNER FAIL: focused guest did not satisfy release/accounting oracle'
    exit 1
fi
if [ "$boot_status" -eq 3 ]; then
    echo 'FINAL-OWNER QUALIFIED: release/accounting passed with runtime qualifications'
    exit 3
fi
echo 'FINAL-OWNER PASS: focused guest release/accounting oracle'
