# Bounded production-source concurrency models

`build.rs` reads `kernel/kernel_core/steal_hint.rs` at build time. It preserves
all state transitions and memory orderings, replaces the atomic imports with
Loom, and adapts const initialization to runtime array construction. Each
adapter rewrite must match exactly once; source drift stops the build. Kernel
globals and kernel-dependent unit tests are excluded. No production method is
reimplemented in the model crate.

CI runs two named tests, checks actual JSON test events and retains the result:
publication vs a stale conclusive scan, and concurrent publication increments.
Exploration uses two threads and a preemption bound of 2. This is bounded model
checking, not a proof of all interleavings, the entire scheduler, or all Rust
memory-model behaviors. The queue lock in the first test represents the lock
under which ready-state inspection/publication must occur.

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
