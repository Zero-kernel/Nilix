#!/bin/bash
# Run all fuzz targets in parallel
# Usage: ./run_all_fuzz.sh [timeout_seconds] [jobs]

set -e

TIMEOUT=${1:-300}  # Default 5 minutes per target
JOBS=${2:-4}       # Default 4 parallel jobs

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

# Create invocation-scoped artifacts directory and snapshot pre-existing crashes
mkdir -p artifacts
RUN_DIR=$(mktemp -d "artifacts/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")
PRE_CRASHES="${RUN_DIR}/preexisting-crashes.txt"
: > "${PRE_CRASHES}"
for target in "${TARGETS[@]}"; do
    if [ -d "artifacts/${target}" ]; then
        find "artifacts/${target}" -type f -name 'crash-*' 2>/dev/null | LC_ALL=C sort >> "${PRE_CRASHES}"
    fi
done
LC_ALL=C sort -u -o "${PRE_CRASHES}" "${PRE_CRASHES}"

# Function to run a single fuzz target
run_fuzz() {
    local target=$1
    echo "[$(date +%H:%M:%S)] Starting ${target}..."

    if cargo +nightly fuzz run "${target}" -- \
        -max_total_time="${TIMEOUT}" \
        -rss_limit_mb=4096 \
        -print_final_stats=1 \
        > "${RUN_DIR}/${target}.log" 2>&1; then
        echo "0" > "${RUN_DIR}/${target}.status"
        touch "${RUN_DIR}/${target}.done"
        echo "[$(date +%H:%M:%S)] ✓ ${target} completed"
        return 0
    else
        local rc=$?
        echo "${rc}" > "${RUN_DIR}/${target}.status"
        touch "${RUN_DIR}/${target}.done"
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
echo "Crashes: fuzz/artifacts/*/crash-*"

# Check completion, per-target exit status, and newly created crashes for this invocation
FAILED_TARGETS=0
MISSING_TARGETS=0
NEW_CRASH_COUNT=0
for target in "${TARGETS[@]}"; do
    if [ ! -f "${RUN_DIR}/${target}.done" ] || [ ! -f "${RUN_DIR}/${target}.status" ]; then
        echo "✗ ${target}: did not complete"
        MISSING_TARGETS=$((MISSING_TARGETS + 1))
    else
        rc=$(cat "${RUN_DIR}/${target}.status")
        if [ "${rc}" -ne 0 ]; then
            echo "✗ ${target}: exited with status ${rc}"
            FAILED_TARGETS=$((FAILED_TARGETS + 1))
        fi
    fi
    if [ -d "artifacts/${target}" ]; then
        new_crashes=$(find "artifacts/${target}" -type f -name 'crash-*' 2>/dev/null | LC_ALL=C sort | comm -23 - "${PRE_CRASHES}" | wc -l || echo 0)
        if [ "$new_crashes" -gt 0 ]; then
            echo "⚠️  ${target}: ${new_crashes} new crash(es) found"
            NEW_CRASH_COUNT=$((NEW_CRASH_COUNT + new_crashes))
        fi
    fi
done

if [ "$FAILED_TARGETS" -gt 0 ] || [ "$MISSING_TARGETS" -gt 0 ] || [ "$NEW_CRASH_COUNT" -gt 0 ] || [ "$XARGS_STATUS" -ne 0 ]; then
    echo ""
    echo "❌ Fuzz campaign failed (failed: ${FAILED_TARGETS}, incomplete: ${MISSING_TARGETS}, new crashes: ${NEW_CRASH_COUNT}, xargs: ${XARGS_STATUS})"
    echo "Inspect ${RUN_DIR}/*.log or run 'cargo +nightly fuzz run <target> <crash-file>' to reproduce"
    exit 1
else
    echo ""
    echo "✅ All ${#TARGETS[@]} targets completed with no new crashes"
    exit 0
fi
