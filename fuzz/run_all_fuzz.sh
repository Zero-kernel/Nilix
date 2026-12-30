#!/bin/bash
# Run all fuzz targets in parallel
# Usage: ./run_all_fuzz.sh [timeout_seconds] [jobs]

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TIMEOUT=${1:-300}  # Default 5 minutes per target
JOBS=${2:-4}       # Default 4 parallel jobs

MAX_INT32=2147483647
if [[ ! "${TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || [ "${#TIMEOUT}" -gt 10 ] || [ "${TIMEOUT}" -gt "${MAX_INT32}" ]; then
    echo "Error: timeout_seconds must be an integer between 1 and ${MAX_INT32}, got '${TIMEOUT}'" >&2
    exit 2
fi
if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]] || [ "${#JOBS}" -gt 10 ] || [ "${JOBS}" -gt "${MAX_INT32}" ]; then
    echo "Error: jobs must be an integer between 1 and ${MAX_INT32}, got '${JOBS}'" >&2
    exit 2
fi

TARGETS=(
    fuzz_syscall
    fuzz_vfs_path
    fuzz_signal_delivery
    fuzz_memory_ops
    fuzz_ipc_message
    fuzz_scheduler
    fuzz_network_packet
    fuzz_cgroup_ops
    fuzz_elf_loader
    fuzz_futex_ops
)

echo "Running ${#TARGETS[@]} fuzz targets with ${JOBS} parallel jobs"
echo "Timeout: ${TIMEOUT}s per target"
echo "=========================================="

# Create invocation-scoped artifacts directory so concurrent/historical runs stay isolated
mkdir -p artifacts
RUN_DIR=$(mktemp -d "artifacts/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")

# Function to run a single fuzz target
run_fuzz() {
    set -euo pipefail
    local target=$1
    local crash_dir="${RUN_DIR}/crashes/${target}"
    mkdir -p "${crash_dir}"
    echo "[$(date +%H:%M:%S)] Starting ${target}..."

    local rc=0
    if cargo +nightly fuzz run "${target}" -- \
        -artifact_prefix="${crash_dir}/" \
        -max_total_time="${TIMEOUT}" \
        -rss_limit_mb=4096 \
        -print_final_stats=1 \
        > "${RUN_DIR}/${target}.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi

    printf '%s\n' "${rc}" > "${RUN_DIR}/${target}.status.tmp"
    mv "${RUN_DIR}/${target}.status.tmp" "${RUN_DIR}/${target}.status"
    touch "${RUN_DIR}/${target}.done"

    if [ "${rc}" -eq 0 ]; then
        echo "[$(date +%H:%M:%S)] ✓ ${target} completed"
        return 0
    else
        echo "[$(date +%H:%M:%S)] ✗ ${target} failed (exit ${rc}; check ${RUN_DIR}/${target}.log)"
        # Return 1 (never 255) so GNU xargs does not abort scheduling remaining targets.
        return 1
    fi
}

export -f run_fuzz
export TIMEOUT
export RUN_DIR

# Run targets in parallel using xargs (do not mask worker failures)
XARGS_STATUS=0
printf '%s\n' "${TARGETS[@]}" | xargs -P "${JOBS}" -I {} bash -c 'run_fuzz "$@"' _ {} || XARGS_STATUS=$?

echo "=========================================="
echo "Run artifacts: fuzz/${RUN_DIR}"
echo "Logs: fuzz/${RUN_DIR}/*.log"
echo "Crashes: fuzz/${RUN_DIR}/crashes/*/crash-*"

# Check completion, valid numeric status, and crashes created inside this invocation's private dirs
FAILED_TARGETS=0
MISSING_TARGETS=0
NEW_CRASH_COUNT=0
INVENTORY_ERRORS=0
for target in "${TARGETS[@]}"; do
    if [ ! -f "${RUN_DIR}/${target}.done" ] || [ ! -f "${RUN_DIR}/${target}.status" ]; then
        echo "✗ ${target}: did not complete"
        MISSING_TARGETS=$((MISSING_TARGETS + 1))
    else
        rc=""
        if ! rc=$(cat "${RUN_DIR}/${target}.status"); then
            echo "✗ ${target}: failed to read status file"
            FAILED_TARGETS=$((FAILED_TARGETS + 1))
        elif [[ ! "${rc}" =~ ^(0|[1-9][0-9]?|1[0-9]{2}|2[0-4][0-9]|25[0-5])$ ]]; then
            echo "✗ ${target}: malformed exit status (${rc:-empty})"
            FAILED_TARGETS=$((FAILED_TARGETS + 1))
        elif [ "${rc}" != "0" ]; then
            echo "✗ ${target}: exited with status ${rc}"
            FAILED_TARGETS=$((FAILED_TARGETS + 1))
        fi
    fi

    crash_dir="${RUN_DIR}/crashes/${target}"
    if [ ! -d "${crash_dir}" ]; then
        echo "✗ ${target}: missing private crash directory ${crash_dir}"
        INVENTORY_ERRORS=$((INVENTORY_ERRORS + 1))
    else
        crash_list=""
        if ! crash_list=$(find "${crash_dir}" -type f -name 'crash-*'); then
            echo "✗ ${target}: failed to scan ${crash_dir}"
            INVENTORY_ERRORS=$((INVENTORY_ERRORS + 1))
        elif [ -n "${crash_list}" ]; then
            new_crashes=$(printf '%s\n' "${crash_list}" | wc -l)
            echo "⚠️  ${target}: ${new_crashes} crash(es) found in ${crash_dir}"
            NEW_CRASH_COUNT=$((NEW_CRASH_COUNT + new_crashes))
        fi
    fi
done

if [ "$FAILED_TARGETS" -gt 0 ] || [ "$MISSING_TARGETS" -gt 0 ] || [ "$INVENTORY_ERRORS" -gt 0 ] || [ "$NEW_CRASH_COUNT" -gt 0 ] || [ "$XARGS_STATUS" -ne 0 ]; then
    echo ""
    echo "❌ Fuzz campaign failed (failed: ${FAILED_TARGETS}, incomplete: ${MISSING_TARGETS}, inventory_errors: ${INVENTORY_ERRORS}, new crashes: ${NEW_CRASH_COUNT}, xargs: ${XARGS_STATUS})"
    echo "Inspect ${RUN_DIR}/*.log or run 'cargo +nightly fuzz run <target> <crash-file>' to reproduce"
    exit 1
else
    echo ""
    echo "✅ All ${#TARGETS[@]} targets completed with no crashes"
    exit 0
fi
