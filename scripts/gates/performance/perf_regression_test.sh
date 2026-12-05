#!/usr/bin/env bash
# Compatibility entrypoint: build the dedicated guest and measure real workloads.
# The old optional ESP argument is intentionally not used: a normal kernel ESP
# does not contain the BusyBox init required by the performance workload.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if (( $# > 1 )); then
    echo "usage: $0 [legacy-esp]" >&2
    exit 2
fi
if (( $# == 1 )); then
    echo "Using the dedicated performance ESP instead of legacy ESP: $1"
fi
exec make test-perf
