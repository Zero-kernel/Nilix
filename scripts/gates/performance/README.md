# Performance measurements

`make test-perf` and the legacy `perf_regression_test.sh` entrypoint now run
`perf_baseline.py` with the dedicated BusyBox guest. The eight workloads must
all produce positive integer measurements with the expected units. Duplicate,
unknown or malformed metric records are rejected; thresholds must be finite and
non-negative. Invalid inputs never overwrite a baseline. Boot-only logs or
missing measurements cannot qualify as a successful performance run.

Collection requires an ordered benchmark success marker, PID 1 exit 0, and
`CI-EXIT pid=1 code=0 stage=teardown-complete`. QEMU remains alive for a further
2-second observation window within the overall timeout. Missing/duplicate or
out-of-order completion records, late panics, premature QEMU exits and forced
kills fail the run. Startup errors and the final serial tail are retained.

For shared CI runners:

```sh
make test-perf PERF_BASELINE_ARGS=--measure-only
```

The `Performance measurements` workflow runs this command on relevant PRs and
can also be dispatched manually. It requires KVM and archives the JSON receipt,
serial output, command log, commit, CPU, Rust and QEMU information under
`target/ci/performance/`. A `MEASURED` result validates the run; it is not a
regression verdict or evidence of a speedup. Shared runner CPU/load differences
make comparisons against an unrelated machine's baseline unreliable.

For a stable, controlled runner, omit `--measure-only` to retain the regression
gate. The selected baseline must exist, contain all positive metrics, and match
the accelerator, vCPU count and memory. The caller must also keep physical CPU,
compiler, QEMU and load comparable; these are not enforced by the profile key.
A new reference can be collected explicitly:

```sh
make test-perf PERF_BASELINE_ARGS='--measure-only --write-baseline /tmp/reference.json'
make test-perf PERF_BASELINE_ARGS='--baseline /tmp/reference.json'
```

`PERF_BASELINE_OUT` changes the receipt location. With no KVM, use
`PERF_BASELINE_ACCEL=tcg` and an explicit measurement mode; TCG timings are not
hardware performance results. The existing `perf-baseline-hw` entrypoint remains
available for hosts supporting all of its required CPU features.

The VFS path renderer accumulates reversed UTF-8 bytes in one fallibly grown
buffer, then reverses once. This removes repeated suffix copying when walking
ancestors; parent lookup and filesystem locking costs remain. `render_entry`
reuses that buffer for the final component. Root confinement, traversal bounds,
the 4096-byte limit and allocation errors remain enforced. No end-to-end speedup
is asserted without measurements of representative path depths and workloads.
