# Bounded production-source concurrency models

`build.rs` reads `kernel/kernel_core/steal_hint.rs` at build time. It preserves
all state transitions and memory orderings, replaces the atomic imports with
Loom, and adapts const initialization to runtime array construction. Each
adapter rewrite must match exactly once; source drift stops the build. Kernel
globals and kernel-dependent unit tests are excluded. No production method is
reimplemented in the model crate.

CI checks JSON test events for two required races, publication vs a stale
conclusive scan and concurrent publication increments. Each uses two worker
threads and a preemption bound of 2. The scanner inspects readiness under the
queue lock, releases it as `steal_from` does, then passes the original sequence
to `scan_end` as `steal_pass` does. A third, single-threaded test replays a
publisher in that gap. It must acquire the queue immediately, and the next
ordinary scan must see the new sequence. The model covers successful queue
inspection and abstracts away the scheduler's lock-contention path. Its bounds
limit coverage of interleavings and Rust memory-model behaviors.

An attempted concurrent membership-store/removal-CAS model exposed a tool
limitation. It also fails after reducing the case to a single atomic initialized
to 1: one thread stores 2, another CASes 1 to 0, then both are joined. Atomic
modification order permits either CAS-before-store (final 2) or store-before-CAS
(failed CAS, final 2); the tested Loom version nevertheless reports final 0.
This is consistent with upstream RMW/store history reports:
https://github.com/tokio-rs/loom/issues/254 and
https://github.com/tokio-rs/loom/issues/389.

The minimal reproducer is retained separately:

```
cargo test --locked --manifest-path tools/concurrency_models/Cargo.toml --lib
cargo run --locked --manifest-path tools/concurrency_models/Cargo.toml --example loom_rmw_store_limitation
```

The second command intentionally reproduces the tool failure; it is not a
passing production test and does not count toward CI coverage. No kernel
ordering was strengthened and no production assertion was relaxed to hide it.
Concurrent membership removal remains an explicit model-checking gap pending
an independently verified backend/fix. Ordinary hosted tests still cover its
sequential stale-PID behavior.
