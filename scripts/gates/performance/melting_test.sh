#!/usr/bin/env bash
# No monitors or workloads may start until this gate has measurable hardware
# success criteria and can account for all child processes on every exit.
set -eu
case "$*" in
    ""|--non-interactive) ;;
    -h|--help)
        echo "Usage: melting_test.sh [--non-interactive] (currently unsupported)"
        exit 0 ;;
    *)
        echo "Usage: melting_test.sh [--non-interactive]" >&2
        exit 2 ;;
esac
echo "BLOCKED: melting test requires an instrumented hardware workload, which is not implemented" >&2
exit 2
