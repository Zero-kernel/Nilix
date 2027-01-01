#!/usr/bin/env bash
# Hosted kernel sub-crate CI gate.
#
# This is intentionally an allowlist, not `cargo test --workspace`: most kernel
# crates are no_std and some test modules execute privileged instructions or
# require the boot allocator. Every suite listed here has an explicit hosted
# contract and an exact identity oracle: enumerate and run the same test binary,
# then compare the selected names to the target revision inventory in CI.

set -euo pipefail

# The devbox's non-interactive SSH environment does not load rustup's Cargo
# export.  Keep this gate self-contained so `make test-hosted-subcrates` is
# reproducible without an out-of-band wrapper; the branch is inert on the
# Windows mirror and other hosts that do not have the rustup env file.
if [[ -f /home/dev/.cargo/env ]]; then
    # shellcheck disable=SC1091
    . /home/dev/.cargo/env
fi
export PATH="/home/dev/.cargo/bin:/home/dev/.local/bin:${PATH:-}"

if [[ -n "${RUST_TEST_THREADS:-}" ]]; then
    echo "ERROR: RUST_TEST_THREADS is set; hosted CI must exercise Rust's default-parallel scheduler." >&2
    exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
target_root="${HOSTED_SUBCRATE_TARGET_DIR:-${CARGO_TARGET_DIR:-${repo_root}/hosted-subcrate-target}}"
if [[ "${target_root}" != /* ]]; then
    target_root="${repo_root}/${target_root}"
fi
state_root="$(mktemp -d "${TMPDIR:-/tmp}/zero-os-hosted-state.XXXXXX")"
if [[ -n "${HOSTED_TEST_LOG_DIR:-}" ]]; then
    mkdir -p "$HOSTED_TEST_LOG_DIR"
    log_root="$(cd "$HOSTED_TEST_LOG_DIR" && pwd)"
    trap 'rm -rf -- "${state_root}"' EXIT
else
    log_root="$(mktemp -d "${TMPDIR:-/tmp}/zero-os-hosted-tests.XXXXXX")"
    trap 'rm -rf -- "${log_root}" "${state_root}"' EXIT
fi
profile_flags=()
case "${HOSTED_TEST_PROFILE:-debug}" in
    debug) ;;
    release) profile_flags=(--release) ;;
    *) echo "Unknown HOSTED_TEST_PROFILE" >&2; exit 2 ;;
esac
rm -f -- "$log_root/hosted-baseline.json" "$log_root/hosted-baseline-status.json" \
    "$log_root/hosted-inventory.json"
: > "$log_root/hosted-summary.tsv"

mkdir -p "${target_root}"
cd "${repo_root}"

inventory() {
    python3 scripts/tools/hosted_test_inventory.py "$1" \
        --root "$repo_root" --target "$target_root" --logs "$log_root" \
        --state "$state_root" \
        --profile "${HOSTED_TEST_PROFILE:-debug}" "${@:2}"
}

# A broken target revision must not prevent gathering candidate evidence.
# Never convert a discovery failure into a passing gate, even if finish
# unexpectedly returns success (e.g. the status artifact could not be written).
baseline_rc=0
inventory baseline || baseline_rc=$?
if (( baseline_rc != 0 )); then
    echo "ERROR: baseline discovery failed; continuing candidate validation (strict gate remains blocked)." >&2
fi
run_suite() {
    local name="$1"
    shift
    inventory suite --kind run_suite --name "$name" -- "$@"
}

run_check() {
    local name="$1"
    shift

    local suite_target="${target_root}/${name}"
    echo "=== hosted test-code compile check: ${name} ==="
    if ! CARGO_TARGET_DIR="${suite_target}" \
        cargo +nightly-2025-12-08 check "${profile_flags[@]}" "$@" 2>&1 | tee "$log_root/$name.log"; then
        echo "ERROR: hosted test-code compile check '${name}' failed." >&2
        return 1
    fi
    echo "OK: ${name} hosted test code compiled."
}

run_standalone_rust_suite() {
    local name="$1"
    shift
    inventory suite --kind run_standalone_rust_suite --name "$name" -- "$@"
}

run_suite audit \
    --manifest-path kernel/audit/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --lib --locked

# Keyboard ring generation protocol and the serial
# control-character sanitizer are pure logic over the drivers crate.
# Serial chunking, lock, line state and panic claim (the port
# and IRQ masking are compiled out under cfg(test)).
# C3 (#90): which display backend console output is mirrored to, and that
# none is touched when the firmware's framebuffer was rejected, by the
# memory-map check or by the driver for its geometry.
run_suite drivers \
    --manifest-path kernel/drivers/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features cpu_local/host_harness \
    --lib --locked

run_suite klog \
    --manifest-path kernel/klog/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --lib --locked

# The syscall_test-only guest-oracle policy and missing-subject probe.
run_suite lsm-syscall-test \
    --manifest-path kernel/lsm/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features lsm,syscall_test \
    --lib --locked

# Includes the C3 CPU-identity decoding and Issue #109 §2.1 GS-base method selection.
run_suite cpu-local \
    --manifest-path kernel/cpu_local/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --lib --locked

# Includes the compile-fail oracle preventing a borrowed local slot from escaping.
CARGO_TARGET_DIR="${target_root}/cpu-local" cargo +nightly-2025-12-08 test "${profile_flags[@]}" \
    --manifest-path kernel/cpu_local/Cargo.toml \
    --target x86_64-unknown-linux-gnu --features host_harness --doc --locked

run_suite livepatch \
    --manifest-path kernel/livepatch/Cargo.toml \
    --target x86_64-unknown-linux-gnu --lib --locked

run_suite mm \
    --manifest-path kernel/mm/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --lib --locked

# Shared split-ring and PCI transport tests are not run by their dependents.
run_suite virtio \
    --manifest-path kernel/virtio/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --lib --locked

run_suite block \
    --manifest-path kernel/block/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked

run_suite compliance \
    --manifest-path kernel/compliance/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --lib --locked

run_suite trace \
    --manifest-path kernel/trace/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --lib --locked

run_suite seccomp \
    --manifest-path kernel/seccomp/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked

# The complete cap test binary still contains an older privileged-interrupt
# test that is invalid in a hosted process. Keep the security-relevant RF186
# allocator lifecycle tests executable and identity-checked until that legacy test
# receives an explicit host-harness conversion.
run_suite cap-backing \
    --manifest-path kernel/cap/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked -- cap_backing_ capability_growth_rejection_is_transaction_neutral

run_suite cap-cloexec \
    --manifest-path kernel/cap/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked -- cap_cloexec_

# Includes the C3 port-uncharge drain's sequence gate, N2.8 loopback/firewall, N4.5 route/IPv6, and N4.6 firewall/TCP tests.
run_suite net \
    --manifest-path kernel/net/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked

# Robust-list and futex decision tests only: the remaining ipc tests reach
# wakes or other privileged paths (one pipe admission test crashes a hosted
# process at HEAD too). Futex parity/PI tests defer every wake.
run_suite ipc-robust-futex \
    --manifest-path kernel/ipc/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked -- robust_ futex_parity_ futex_pi_ pipe_close_ pipe_fionread_ pipe_lseek_ pipe_resize_ rwsem_ endpoint_ waitq_close_

run_suite crypto \
    --manifest-path kernel/crypto/Cargo.toml \
    --target x86_64-unknown-linux-gnu --lib --locked -- --nocapture

run_suite vfs \
    --manifest-path kernel/vfs/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --lib --locked

# Owns the current-process table so it must run in a separate integration binary.
run_suite cgroup-access \
    --manifest-path kernel/vfs/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --test cgroup_access --locked

# Includes the C3 aligned TID store and concurrent word tests, the C3
# work-stealing hint with its model, and P2 wake-affine / placement / voluntary-yield policy tests.
run_suite kernel-core \
    --manifest-path kernel/kernel_core/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --lib --locked

# Owns the global audit ring and UID admission buckets so it must run in a separate integration binary.
run_suite kernel-core-audit-dispatch \
    --manifest-path kernel/kernel_core/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --test audit_dispatch_boundary --locked

# Includes SMP AP trampoline GDT/CR4/CR3/page-separation invariants, x2APIC helpers, syscall frame layout, hardirq stack layout, and CMOS RTC tests.
run_suite arch \
    --manifest-path kernel/arch/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked

# Hosted boot fixtures must restore the live registries and counters even
# on early returns. Exercise the actual kernel RuntimeTest implementations.
run_suite kernel-runtime-fixtures \
    --manifest-path kernel/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --bin kernel --locked -- runtime_tests::

# The KCOV CI job runs the enabled integration test. Also pin its no-op form.
run_suite coverage-macro-disabled \
    --manifest-path kernel/coverage/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --test macro_expansion --locked

# Compile the source scanner independently of the kernel binary. Compare
# all RuntimeTest implementations with kernel/build.rs and reject stale
# P0/P1 placeholders or scanner drift.
run_standalone_rust_suite kernel-coverage kernel tests/test_coverage.rs
# Every LSM hook has a production caller or a feature-absent entry.
run_standalone_rust_suite lsm-hook-census kernel tests/lsm_hook_census.rs
run_standalone_rust_suite iommu-register-window kernel/iommu register_window.rs
run_standalone_rust_suite iommu-init-state kernel/iommu init_state.rs
run_standalone_rust_suite virtio-inflight kernel/src virtio_inflight.rs
run_standalone_rust_suite ac97-dma-ring kernel/src ac97_dma_ring.rs
run_standalone_rust_suite pci-caps kernel/src pci_caps.rs
run_standalone_rust_suite bootloader-config bootloader/src boot_config_host_test.rs

# Legacy VT-d encodings, QI completion/error handling and fault ownership are
# pure hosted tests. The MM host harness supplies the hosted allocator contract.
run_suite iommu \
    --manifest-path kernel/iommu/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --lib --locked

run_suite mitigation-status \
    --manifest-path kernel/security/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness,cpu_local/host_harness \
    --lib --locked -- spectre::status_tests

run_suite security-wxorx \
    --manifest-path kernel/security/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness,cpu_local/host_harness \
    --lib --locked -- wxorx::tests

run_suite security-hardening \
    --manifest-path kernel/security/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness,cpu_local/host_harness \
    --lib --locked -- kptr::tests rng::tests memory_hardening::tests tests::boot_qualification

run_suite mitigation-mappings \
    --manifest-path kernel/kernel_core/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness,mitigation_probe \
    --lib --locked -- mitigation_probe::tests

run_check ipc-tests \
    --manifest-path kernel/ipc/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features mm/host_harness \
    --tests --locked

run_check kernel-core-tests \
    --manifest-path kernel/kernel_core/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --tests --locked

run_check kernel-tests \
    --manifest-path kernel/Cargo.toml \
    --target x86_64-unknown-linux-gnu \
    --features host_harness \
    --tests --locked

inventory finish
if (( baseline_rc != 0 )); then
    echo "ERROR: candidate validation completed, but baseline discovery failed (exit ${baseline_rc}); review required." >&2
    exit "$baseline_rc"
fi
passed_unit_tests="$(awk -F '\t' '{ total += $2 } END { print total + 0 }' "$log_root/hosted-summary.tsv")"

echo "OK: hosted kernel sub-crate CI gate passed (${passed_unit_tests} unit tests; CpuLocal doctests; 3 test-code compile checks; default parallelism)."
