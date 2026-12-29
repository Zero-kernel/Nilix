# QEMU completion and stability scopes

Functional gates default to `QEMU_GATE_MODE=completion`. Boot/runtime,
SMP, musl, Ring-3 and IOMMU activation use the same owned QEMU supervisor. Their
existing timeout (normally 900 seconds, up to 2700 for the 16-vCPU final-owner
gate) is a maximum deadline, not a mandatory sleep. The regular CI workflow
selects this mode by default. Its manual dispatch input `qemu_gate_mode=window`
runs the former full scope, including musl.

Regular CI has an independent 32-vCPU SMP lane that reuses the normal build
image. Its default and maximum guest timeout is 3600 seconds; the 8/16-vCPU
suite retains 900 seconds per topology. It requires all 32 CPUs online and exactly one 31/31 AP acknowledgement;
a partial topology fails even when the general runtime result is QUALIFIED.
Both the 8/16-vCPU suite and the 32-vCPU gate run once, without an automatic
retry after a failure or stall. The 8/16-vCPU suite's two 900-second windows
plus the 16-vCPU 200-round final-owner gate (2700-second completion ceiling)
leave the rest of its 120-minute Extended job for build, analysis and upload;
retrying those windows would consume that entire budget before this overhead.
This single-attempt policy also applies in the combined local `extended` group.
Extended has a separate 32-vCPU lane on each Ubuntu image with the full
3600-second window. Regular and Extended 32-vCPU jobs allow 90 and 120 minutes,
respectively, leaving time for setup/build, final log analysis and upload.
These are QEMU guest vCPUs sharing the runner's host CPUs, so the results cover
functional correctness, not physical 32-core throughput. The original 8/16-vCPU
suite and its qualification rules are unchanged.

The supervisor waits for the runtime summary, the appropriate fixture's final
result, PID 1's exit record, and exactly one matching
`CI-EXIT pid=1 code=N stage=teardown-complete` record. The kernel emits that
record only after synchronous PID 1 teardown, parent notification and local
guard/Arc drops. The earlier `exited` and `terminated` messages are insufficient.
The new record does not claim that scheduler retirement, every deferred callback
or the entire machine is quiescent. It changes logging only, not lifecycle state.

After that witness, the supervisor observes two additional seconds within the
deadline, sends QMP `quit`, waits for QEMU to exit and closes diagnostics. Every
gate then applies its complete existing workload checks to the final logs,
including fatal output after the completion witness. Input hashes are still
verified. The collection trigger is not a passing verdict: failed assertions,
missing markers and qualifications retain their final gate classification.

`<serial>.run.json` records the completion profile, observed completion/stop
times, deadline, actual QEMU status, stop method, cancellation, forced kill and
a SHA-256 of the UTF-8/replacement-decoded, newline-normalized serial text.
Verification binds this receipt to the final serial stream. A spontaneous QEMU
exit, missing/malformed witness, deadline, cancellation, failed QMP shutdown or
forced kill cannot produce a successful completion receipt. QMP EOF after a
sent quit is allowed; a returned QMP error is rejected. Failure cleanup signals
only the supervisor's own live child process group and reaps that child.

`QEMU_GATE_MODE=window` retains the GNU `timeout` contract: full configured
observation, status 124, one TERM and no KILL. The Extended workflow explicitly
selects this mode, preserving its SMP/ext3/IOMMU stability coverage. The stress
profiles keep their own complete 900-second window after READY in either mode.
The Extended stress matrix retains all seven profiles with `CI_STRESS_CPUS=4`
and adds CPU, SMP, thread and combined lanes with `CI_STRESS_CPUS=16` on both
Ubuntu images. Memory/process always use one guest vCPU and block uses two, so
their existing lanes cover those fixed topologies. Every 16-vCPU stress lane
is required by the aggregate, runs once without retry, retains its artifact,
and uses the existing workload and heartbeat bounds. These are guest vCPUs
sharing the Actions runner's host CPUs, not a physical-core throughput benchmark.
The local `extended` and single-profile `extended-stress` groups accept
`CI_STRESS_CPUS=4` (default) or `16`; invalid settings fail before a build starts.
Completion-mode results do **not** claim the old 900-second post-completion
observation coverage. Old images without the cleanup witness must use window
mode; they cannot silently qualify completion mode.

The `strict` group runs boot, runtime at 1 and 4 vCPUs and SMP-4 with
`ZERO_OS_STRICT_TESTS=1`, where any warning, deferred test or skip fails the
gate (STRICT-Q, #64). It never accepts exit 3 and never retries.

Declared strict scope. A runtime or security test can declare a `TestScope`:
- `NeedsCpus(n)` reports `not_applicable` below `n` online CPUs.
- `OutOfScope { milestone, .. }` reports `out_of_scope`, and `CoveredBy { gate, .. }`
  reports `covered`. Both apply only when the body defers; a pass or failure stands.

Case records carry a matching `scope=` token, and the suite counts add
`not_applicable=`, `out_of_scope=` and `covered=`. Outside strict mode these
results are QUALIFIED. In strict mode, `gate_log.py` accepts one only when its
`suite name status scope` tuple is listed in `scripts/ci/strict_scope.txt`, and
fails the gate otherwise. `scripts/tests/strict_scope_test.py` requires that list
to equal the kernel's declarations. The source check accepts literal declarations
in its registered modules and rejects unrecognized explicit scope methods or new
declaration locations; it is a conservative inventory check, not a Rust macro
expander. CPU requirements must be positive u8 values (1–255), and milestone/gate
tokens must have a nonempty suffix. Whitespace-prefixed structured records are
malformed and cannot silently disappear from either gate or stress validation.

The remaining deferrals still fail the strict gates, so Extended runs them as a
separate diagnostic job in completion mode: the job is not a lane, the aggregate
result does not depend on it, and its failure does not fail the run.
`make test-strict` and `make test-strict-smp4` run the strict runtime gate locally.

Examples:

```sh
# Default finite functional check; collect when the fixture has finished.
bash scripts/gates/boot/boot_check.sh esp

# Explicit stability observation with the same final assertions.
QEMU_GATE_MODE=window bash scripts/gates/boot/boot_check.sh esp

# Ring-3 uses its own fault-tolerant assertions and completion profile.
QEMU_GATE_MODE=completion make test-ring3-mm

# Build and run only the 32-vCPU SMP functional check.
make test-smp-32core

# Use an existing normal image; defaults remain the 8/16-vCPU suite.
EXTENDED_SMP_CPUS=32 bash scripts/gates/boot/extended_smp_test.sh esp
```

`record_gate.py` retains logs during execution and hashes evidence after the gate
returns. Actions' existing `if: always()` upload steps collect it after either
success or failure, provided the runner is still available. A lost/forcibly
stopped runner cannot guarantee an upload.

## Interrupt trace policy

Stress profiles and the Ring-3 oracle default to phased tracing: QEMU starts
with `int,cpu_reset` and switches to `cpu_reset` only after the expected AP
acknowledgement marker. Boot interrupt evidence and triple-fault logging remain
available. All `gate_log.py` verdicts require full tracing for acceptance; their
phased runs are diagnostic (QUALIFIED, or FAIL in strict mode). The Ring-3
oracle uses its own serial verdict, even when its shared runtime harness reports
a diagnostic result. `NILIX_QEMU_TRACE=full` restores full tracing for diagnosis.

The trace receipt binds the switch to the final serial prefix. Missing receipts
block acceptance and mismatches fail. A connection/negotiation failure before
the command, or a confirmed QEMU rejection, retains full scope. If command
delivery was attempted but its reply is lost, malformed or late, the receipt
records `switch-unknown` and every phased consumer fails: a timeout does not
prove QEMU kept tracing interrupts. QMP waits are bounded by the completion
deadline and do not count toward the post-witness observation interval.

`trace_phase_probe.py` checks fault evidence in bounded log blocks and retains
only a bounded interrupt-log tail. Its test-only kernel feature is disabled in
normal images. The probe changes no workload, heartbeat bound or gate verdict.

The extended SMP gates (8, 16 and 32 vCPUs) keep the full trace but store it
compressed (`QEMU_TRACE_COMPRESS=zstd`, #63): QEMU logs into a FIFO, and one
`zstd -1` stream at the `-D` path holds the complete content. A full 3600-second
32-vCPU window previously filled the runner disk. `gate_log.py` recognizes the
zstd magic and decompresses as it scans. A `.zst` path always requires valid
zstd data, including a complete header; damaged magic cannot fall back to raw
text. The wrapper requires exactly one `-D` option matching the retained trace,
so a later log destination cannot divert evidence away from the compressor.
A truncated or corrupt stream, or a
compressor that failed (its output is kept as `*.partial`), leaves the gate
unable to read its trace, so it reports INCOMPLETE rather than passing. Read a
retained trace with `zstd -dc tmp.XXXXXX.zst`.

## Hosted test inventory

`make test-hosted-subcrates` keeps the existing hosted-safe allowlists and
default libtest parallelism. Each suite compiles a native test executable
once, lists its full and selected test identities, and requires the actual
JSON start/pass events and final passed/failed/ignored/measured/filtered
counts to agree exactly. No hand-maintained libtest count is needed.
The separate RuntimeTest source-discovery oracle and doctest/compile checks
remain independent.

Hosted Debug and Release on PRs compare with the exact event base SHA; pushes
compare with the previous revision. The base is checked out in a temporary
worktree, and its own suite definitions are used to compile/list tests without
running them. This works with the legacy count-pinned script during migration.
The baseline requires additional compilation but reuses common dependency
artifacts across its suites in one private Cargo target directory, discarded
before any candidate build. Candidate suites remain isolated. The final gate
also requires the declared, executed and reported suite sets to agree exactly. The existing workflow uploads the per-suite lists, JSON verdicts,
`hosted-inventory.json`, `hosted-baseline.json`,
`hosted-baseline-status.json` and the unchanged `hosted-summary.tsv` with its
other Hosted artifacts.

When the exact baseline cannot be compiled, resolved or listed (for example,
a test on main calls a removed API), discovery records the requested ref,
profile and failure in `hosted-baseline-status.json`. The gate still runs
candidate suites, doctests and compile checks under the same policy. If they
all succeed, `hosted-inventory.json` is retained as candidate-only evidence.
The final job **remains failed**: no exact baseline comparison occurred.
Missing, incomplete or inconsistent baseline evidence cannot be silently
accepted, and there is no automatic fallback to an older revision.

For recovery, a maintainer should inspect the exact baseline logs, verify
that the repair preserves test identities and scope, and check candidate
Debug and Release receipts plus all other required jobs. If helpful, an
explicit local `HOSTED_TEST_BASE_REF=<last-known-good-SHA>` comparison can
provide supplementary evidence; it is not an exact-base CI pass.
Any exceptional merge is a separate maintainer decision. The repair push
may still fail against its broken predecessor; do not rerun that unchanged
event expecting a different baseline. Verify a subsequent normal CI run
whose exact base is the repaired revision. No retirement or automatic
approval should be created merely because the baseline cannot compile.

New tests are accepted automatically. Deleting a previously discovered test
or filtering out a previously selected test fails the gate with the exact
suite and test identity. For an intentional removal or rename, a reviewed PR
can add a new key `suite::fully::qualified::test` (or profile-scoped
`debug::suite::fully::qualified::test` / `release::suite::fully::qualified::test`
for a test compiled only under one profile) and a nonempty reason to
`scripts/tools/hosted_test_retirements.json` (a JSON object). A key only applies
on the transition where it is newly introduced and actually missing; existing
keys cannot waive future regressions. A newly added unnecessary waiver fails.
There is no global "allow fewer tests" switch.

Local runs and manual workflow dispatch still validate actual execution
against discovery; set `HOSTED_TEST_BASE_REF=origin/main` (or an exact local
commit SHA) to additionally compare a base. CI PR/push events with missing or
invalid baseline information fail closed.
