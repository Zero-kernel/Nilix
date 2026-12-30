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

# Create artifacts directory and clear stale failure markers
mkdir -p artifacts
rm -f artifacts/*.failed

# Function to run a single fuzz target
run_fuzz() {
    local target=$1
    echo "[$(date +%H:%M:%S)] Starting ${target}..."

    if cargo +nightly fuzz run "${target}" -- \
        -max_total_time="${TIMEOUT}" \
        -rss_limit_mb=4096 \
        -print_final_stats=1 \
        > "artifacts/${target}.log" 2>&1; then
        echo "[$(date +%H:%M:%S)] ✓ ${target} completed"
    else
        local rc=$?
        echo "${rc}" > "artifacts/${target}.failed"
        echo "[$(date +%H:%M:%S)] ✗ ${target} failed (exit ${rc}; check artifacts/${target}.log)"
        return "${rc}"
    fi
}

export -f run_fuzz
export TIMEOUT

# Run targets in parallel using xargs (do not mask worker failures)
XARGS_STATUS=0
printf '%s\n' "${TARGETS[@]}" | xargs -P "${JOBS}" -I {} bash -c 'run_fuzz "$@"' _ {} || XARGS_STATUS=$?

echo "=========================================="
echo "All fuzz targets finished"
echo "Logs: fuzz/artifacts/*.log"
echo "Crashes: fuzz/artifacts/*/crash-*"

# Check for failed targets and crashes
FAILED_TARGETS=0
CRASH_COUNT=0
for target in "${TARGETS[@]}"; do
    if [ -f "artifacts/${target}.failed" ]; then
        echo "✗ ${target}: exited with status $(cat "artifacts/${target}.failed")"
        FAILED_TARGETS=$((FAILED_TARGETS + 1))
    fi
    crashes=$(find "artifacts/${target}" -name 'crash-*' 2>/dev/null | wc -l || echo 0)
    if [ "$crashes" -gt 0 ]; then
        echo "⚠️  ${target}: ${crashes} crashes found"
        CRASH_COUNT=$((CRASH_COUNT + crashes))
    fi
done

if [ "$FAILED_TARGETS" -gt 0 ] || [ "$CRASH_COUNT" -gt 0 ] || [ "$XARGS_STATUS" -ne 0 ]; then
    echo ""
    echo "❌ Fuzz campaign failed (failed targets: ${FAILED_TARGETS}, crashes: ${CRASH_COUNT}, xargs: ${XARGS_STATUS})"
    echo "Inspect artifacts/*.log or run 'cargo +nightly fuzz run <target> <crash-file>' to reproduce"
    exit 1
else
    echo ""
    echo "✅ All ${#TARGETS[@]} targets completed with no crashes"
    exit 0
fi
