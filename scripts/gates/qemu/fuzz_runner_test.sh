#!/usr/bin/env bash
# Real-QEMU deterministic KCOV guest executor integration test.

set -euo pipefail

ROOT="$(dirname "$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")")"
QEMU="${QEMU:-qemu-system-x86_64}"
ESP="${1:-$ROOT/esp-kcov}"
case "$ESP" in /*) ;; *) ESP="$ROOT/$ESP" ;; esac
TEST_TIMEOUT="${KERNEL_TEST_TIMEOUT:-900}"

if ! [[ "$TEST_TIMEOUT" =~ ^[1-9][0-9]{0,2}$ ]] ||
   [ "$TEST_TIMEOUT" -lt 5 ] || [ "$TEST_TIMEOUT" -gt 900 ]; then
    echo "KCOV-E2E BLOCKED: KERNEL_TEST_TIMEOUT must be an integer from 5 to 900"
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
        echo "KCOV-E2E BLOCKED: OVMF firmware not found"
        exit 2
    fi
fi

if [ ! -f "$ESP/kernel.elf" ]; then
    echo "KCOV-E2E BLOCKED: $ESP/kernel.elf missing"
    exit 2
fi

if ! command -v "$QEMU" >/dev/null 2>&1; then
    echo "KCOV-E2E BLOCKED: $QEMU not found in PATH"
    exit 2
fi

temp_dir="$(mktemp -d)" || exit 2
[[ -n "$temp_dir" && -d "$temp_dir" ]] || exit 2
serial_log="$temp_dir/serial.log"
normalized_log="$temp_dir/serial.normalized.log"
interrupt_log="$temp_dir/qemu-interrupt.log"
qemu_stderr="$temp_dir/qemu.stderr.log"
qemu_pid=""
qemu_exit_code=""

stop_qemu() {
    if [ -z "${qemu_pid:-}" ]; then
        return 0
    fi

    if kill -0 "$qemu_pid" 2>/dev/null; then
        kill "$qemu_pid" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$qemu_pid" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 "$qemu_pid" 2>/dev/null; then
            kill -KILL "$qemu_pid" 2>/dev/null || true
        fi
    fi

    set +e
    wait "$qemu_pid" 2>/dev/null
    qemu_exit_code=$?
    set -e
    qemu_pid=""
}

cleanup() {
    local status=$?
    set +e
    stop_qemu
    if [ "${KCOV_KEEP_LOGS:-0}" = 1 ]; then
        printf '%s\n' "$status" > "$temp_dir/gate.status"
        printf '%s\n' "${qemu_exit_code:-not-started}" > "$temp_dir/qemu.status"
        echo "KCOV-E2E ARTIFACTS: $temp_dir"
        return "$status"
    fi
    rm -rf -- "$temp_dir" 2>/dev/null || true
    return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

failure_log() {
    local message="$1"
    echo "KCOV-E2E FAIL: $message"
    echo "--- serial output (last 80 lines) ---"
    if [ -f "$normalized_log" ]; then
        tail -n 80 "$normalized_log" 2>/dev/null || true
    else
        tail -n 80 "$serial_log" 2>/dev/null || true
    fi
    if [ -s "$qemu_stderr" ]; then
        echo "--- QEMU stderr (last 20 lines) ---"
        tail -n 20 "$qemu_stderr" 2>/dev/null || true
    fi
    exit 1
}

# grep -c emits zero *and exits 1* for no matches. Do not turn a read
# error, empty output or out-of-range number into a successful comparison.
checked_count() {
    local status=0
    GREP_COUNT=$(grep -ac "$@" "$normalized_log") || status=$?
    if (( status > 1 )) || [[ ! "$GREP_COUNT" =~ ^(0|[1-9][0-9]{0,8})$ ]] ||
       (( (status == 1) != (GREP_COUNT == 0) )); then
        failure_log "invalid grep count or unreadable serial log (status $status)"
    fi
}

# The live scan is advisory for timing, but a broken reader is a gate failure.
# A final scan after shutdown checks the complete trace and serial log.
live_match() {
    local status=0
    grep -aq "$@" || status=$?
    case "$status" in
        0) return 0 ;;
        1) return 1 ;;
        *) failure_log "cannot scan live log (grep status $status)" ;;
    esac
}

reject_matches() {
    local description="$1" status=0
    shift
    grep -a "$@" >/dev/null || status=$?
    case "$status" in
        0) failure_log "$description" ;;
        1) ;;
        *) failure_log "cannot scan diagnostic log (grep status $status)" ;;
    esac
}

require_one_regex() {
    checked_count -E "$1"
    if [[ "$GREP_COUNT" != 1 ]]; then
        failure_log "$2 marker count was $GREP_COUNT, expected 1"
    fi
}

require_one_fixed() {
    checked_count -Fx "$1"
    if [[ "$GREP_COUNT" != 1 ]]; then
        failure_log "$2 marker count was $GREP_COUNT, expected 1"
    fi
}

PARSED_COUNT=""
PARSED_POPCOUNT=""
PARSED_HASH=""
parse_sequence() {
    local name="$1"
    local iteration="$2"
    local line
    local pattern

    pattern="^NILIX_KCOV_E2E_SEQ name=${name} iteration=${iteration} ops=2 count=[1-9][0-9]{0,8} popcount=[1-9][0-9]{0,8} hash=[0-9a-f]{16}$"
    require_one_regex "$pattern" "sequence ${name}/${iteration}"
    line=$(grep -aE "$pattern" "$normalized_log") || failure_log "cannot read sequence marker"

    if [[ "$line" =~ count=([1-9][0-9]{0,8})[[:space:]]popcount=([1-9][0-9]{0,8})[[:space:]]hash=([0-9a-f]{16})$ ]]; then
        PARSED_COUNT="${BASH_REMATCH[1]}"
        PARSED_POPCOUNT="${BASH_REMATCH[2]}"
        PARSED_HASH="${BASH_REMATCH[3]}"
    else
        failure_log "sequence ${name}/${iteration} marker was malformed"
    fi

    if [ "$PARSED_COUNT" -ne "$PARSED_POPCOUNT" ]; then
        failure_log "sequence ${name}/${iteration} count did not equal bitmap popcount"
    fi
}

echo "=== Nilix KCOV Guest Executor E2E ==="
echo "Kernel:  $ESP/kernel.elf"
echo "OVMF:    $OVMF"
echo "Timeout: ${TEST_TIMEOUT}s"

: > "$serial_log"
: > "$interrupt_log"
: > "$qemu_stderr"
"$QEMU" -bios "$OVMF" \
    -drive format=raw,file=fat:"$ESP",snapshot=on \
    -accel tcg -smp 1 -m 512M \
    -vga std -no-reboot -no-shutdown \
    -cpu qemu64,+smep,+smap,+umip,+rdrand,+rdtscp \
    -display none -monitor none -serial "file:$serial_log" \
    -d int,cpu_reset -D "$interrupt_log" \
    >/dev/null 2>"$qemu_stderr" &
qemu_pid=$!

deadline=$((SECONDS + TEST_TIMEOUT))
run_state=""
while true; do
    if live_match -E 'NILIX_KCOV_E2E_FAIL |KERNEL PANIC|kernel panicked|panicked at' "$serial_log"; then
        run_state="guest-failure"
        break
    fi
    if live_match -Ei 'triple[ -]?fault' "$interrupt_log" "$qemu_stderr"; then
        run_state="triple-fault"
        break
    fi
    if live_match -F 'NILIX_KCOV_E2E_PASS' "$serial_log"; then
        run_state="complete"
        break
    fi
    if ! kill -0 "$qemu_pid" 2>/dev/null; then
        run_state="early-exit"
        break
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
        run_state="timeout"
        break
    fi
    sleep 0.2
done

stop_qemu
case "$run_state" in
    complete) ;;
    guest-failure)
        failure_log "guest emitted a failure or panic marker"
        ;;
    triple-fault)
        failure_log "QEMU reported a triple fault"
        ;;
    early-exit)
        failure_log "QEMU exited before PASS (exit ${qemu_exit_code:-unknown})"
        ;;
    timeout)
        failure_log "QEMU exceeded the ${TEST_TIMEOUT}s hard timeout"
        ;;
    *)
        failure_log "internal runner state was invalid"
        ;;
esac

if [[ "$qemu_exit_code" != 0 && "$qemu_exit_code" != 143 ]]; then
    failure_log "abnormal QEMU exit after guest verdict (status $qemu_exit_code)"
fi
if [[ ! -s "$serial_log" || ! -r "$serial_log" || ! -f "$interrupt_log" ||
      ! -s "$interrupt_log" || ! -r "$interrupt_log" || ! -r "$qemu_stderr" ]]; then
    failure_log "missing, empty or unreadable guest evidence"
fi
sed -e 's/\r$//' -e 's|^/ nilix# \(NILIX_KCOV_E2E_\)|\1|' "$serial_log" > "$normalized_log" ||
    failure_log "cannot normalize serial log"
reject_matches "guest failure marker detected" -F 'NILIX_KCOV_E2E_FAIL ' "$normalized_log"
reject_matches "QEMU triple fault or kernel panic" -Ei 'triple[ -]?fault|kernel panicked|KERNEL PANIC|panicked at' \
    "$interrupt_log" "$qemu_stderr" "$normalized_log"
if ! python3 - "$ROOT/scripts/ci" "$interrupt_log" "$qemu_stderr" "$normalized_log" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from gate_log import INTERRUPT_FATAL, SERIAL_FATAL, check_kcov_interrupt_trace

try:
    check_kcov_interrupt_trace(Path(sys.argv[2]))
    stderr, serial = (Path(p).read_text(errors="replace") for p in sys.argv[3:])
    if (INTERRUPT_FATAL.search(stderr) or "cpu reset" in stderr.lower()
            or SERIAL_FATAL.search(stderr) or SERIAL_FATAL.search(serial)):
        raise ValueError("fatal serial/QEMU marker")
except (OSError, ValueError) as error:
    sys.exit(str(error))
PY
then
    failure_log "invalid interrupt trace or fatal diagnostic"
fi

if ! grep -Fq '[KCOV] Coverage infrastructure initialized' "$normalized_log"; then
    failure_log "kernel KCOV initialization marker missing"
fi

checked_count '^NILIX_KCOV_E2E_'
if [[ "$GREP_COUNT" != 10 ]]; then
    failure_log "guest emitted $GREP_COUNT E2E markers, expected exactly 10"
fi

require_one_fixed 'NILIX_KCOV_E2E_BEGIN version=1' 'begin'
parse_sequence A 1
a1_count="$PARSED_COUNT"
a1_popcount="$PARSED_POPCOUNT"
a1_hash="$PARSED_HASH"

disabled_pattern='^NILIX_KCOV_E2E_DISABLED count=([1-9][0-9]{0,8}) popcount=([1-9][0-9]{0,8}) hash=([0-9a-f]{16}) stable=1$'
require_one_regex "$disabled_pattern" 'disabled-coverage'
disabled_line=$(grep -aE "$disabled_pattern" "$normalized_log") || failure_log "cannot read disabled marker"
if [[ "$disabled_line" =~ $disabled_pattern ]]; then
    disabled_count="${BASH_REMATCH[1]}"
    disabled_popcount="${BASH_REMATCH[2]}"
    disabled_hash="${BASH_REMATCH[3]}"
else
    failure_log "disabled-coverage marker was malformed"
fi
if [ "$disabled_count" -ne "$a1_count" ] ||
   [ "$disabled_popcount" -ne "$a1_popcount" ] ||
   [ "$disabled_hash" != "$a1_hash" ]; then
    failure_log "coverage changed while KCOV was disabled"
fi

require_one_fixed 'NILIX_KCOV_E2E_RESET count=0 popcount=0' 'reset'
parse_sequence B 1
b_count="$PARSED_COUNT"
b_hash="$PARSED_HASH"
if [ "$b_hash" = "$a1_hash" ]; then
    failure_log "programs A and B reported identical coverage hashes"
fi
require_one_fixed 'NILIX_KCOV_E2E_DIFF value=1' 'coverage-difference'

parse_sequence A 2
a2_count="$PARSED_COUNT"
a2_hash="$PARSED_HASH"
if [ "$a2_count" -ne "$a1_count" ] || [ "$a2_hash" != "$a1_hash" ]; then
    failure_log "repeated program A coverage was unstable"
fi
require_one_fixed 'NILIX_KCOV_E2E_REPEAT name=A stable=1' 'repeatability'
require_one_fixed 'NILIX_KCOV_E2E_FINAL_RESET count=0 popcount=0' 'final-reset'
require_one_fixed 'NILIX_KCOV_E2E_PASS' 'pass'

echo "KCOV-E2E PASS: QEMU executed two distinct deterministic syscall programs"
echo "  A: $a1_count edges, stable across repetition"
echo "  B: $b_count edges, distinct bitmap"
echo "  reset: zero coverage; disabled execution: unchanged coverage"
