# Nilix Kernel Fuzz Testing Framework

Production-component fuzzing and bounded regression probes for the Nilix kernel.
The scope of each target is explicit below; this is not whole-kernel coverage.

## Overview

This fuzzing framework uses `cargo-fuzz` (libFuzzer) to test kernel components for:
- Memory safety violations
- Logic errors
- Race conditions
- Input validation bugs
- Edge cases missed by unit tests

## Fuzz Targets

### 1. `fuzz_syscall`
Production user-pointer arithmetic (overflow and user-space ceiling); syscall execution is in fuzz_syscall_qemu.

### 1b. `fuzz_syscall_qemu` - QEMU syscall execution

**Verification status (2026-09-22):** the real adapter and authenticated result path
run against the KCOV guest. `make fuzz-qemu-smoke` launches four real guests:
nonzero coverage for the instrumented `getpid`/`uname` seeds, authenticated
return-value recovery for `getcwd_recovery`, and zero coverage for `sched_yield`;
full campaign acceptance remains verification pending. See the
[handoff](https://github.com/Zero-kernel/Nilix-docs-private/blob/main/fixes/ksa-2026-09-06-handoff-2026-09-10.md) for historical context.

Uses the production `nilix-syz-fuzzer` executor and its 20-syscall allowlist, including
process identity, read-only filesystem queries, time and bounded output buffers.
Each accepted input boots `esp-syz/kernel.elf` with 512 MiB guest RAM, a fresh ESP
and a private 128 MiB Ext3 transport. Authenticated BEGIN/PASS and result data bind
coverage to the submitted input. Missing prerequisites, process errors, crashes,
timeouts and hangs fail the invocation. Invalid byte encodings are rejected before
execution. Guest KCOV is returned; libFuzzer mutation guidance still uses host
instrumentation. Zero coverage is a valid authenticated result for allowlisted
syscalls without manual probes; the fuzzer accepts it, while the smoke gate keeps
nonzero coverage checks for the seeds that prove the KCOV data path. There is no
measured executions-per-second claim.

Build with `make build-syz-kcov` and enable `qemu-executor`. Guest startup has a
900-second bound; keep libFuzzer's per-input timeout above that bound (the private
campaign runner passes `-timeout=1200` for this target). Optional
`NILIX_FUZZ_KERNEL`, `NILIX_FUZZ_QEMU`, `OVMF_PATH` and `NILIX_FUZZ_ARTIFACTS`
override the image, emulator, firmware and retained-evidence directory. Artifact
retention is intended for finite validation runs because it keeps each guest disk.

For campaigns, use `NILIX_FUZZ_FAILURE_ARTIFACTS` instead. It retains only failed
executions, including execution/protocol errors, and removes successful guest
disks. Each retained directory includes the submitted program, private guest
image, disk, serial output, QEMU stderr and `outcome.json`. The receipt distinguishes
crashes (with their observed classification), boot failure, boot timeout, guest
hang and execution errors; an execution error alone does not establish a kernel
defect. Do not set both artifact-retention variables.

A panic or QEMU exit before a matching `NILIX_SYZ_V2_BEGIN` is a `boot_failure`,
with the original cause (for example, `kernel_panic`) preserved in `classification`.
The executor classifies it only after stopping QEMU and validating the final serial
log. Malformed or foreign markers remain protocol errors. Post-BEGIN panics and
hangs retain their existing crash behavior, including failures during shutdown.

Boot failure and boot timeout stop cargo-fuzz with a nonzero exit without creating
a `crash-*` input: the program never ran. CI marks the campaign incomplete, skips
candidate creation and corpus caching, and still seals/uploads the private guest
evidence. There is no automatic retry or successful coverage credit; maintainers
must investigate boot reliability separately and rerun the campaign. This also
bypasses libFuzzer's exit callback, which would otherwise manufacture a crash
artifact even for an ordinary `process::exit()`.

### Private campaign evidence

The scheduled workflow requires the repository variable `FUZZ_EVIDENCE_RECIPIENTS`
to contain one or more native age public keys, one per line. Generate and retain
the corresponding private identities on a maintainer-controlled machine. Never
put those private identities in CI or in this repository. The workflow verifies
the public recipients before running a fuzzer.

`scripts/fuzz/private_evidence.py run` records the exact command, source revision
and hashes, source changes, guest-image hashes, tool versions, exit status and raw
libFuzzer output in a private directory. Findings use a fresh private artifact
prefix. QEMU failures also retain their per-execution evidence. The triage tool's
`--private-index` maps public candidate IDs to the inputs inside that directory;
the public candidate format remains two fields and contains no reproducer.

After the campaign, `private_evidence.py seal` streams a tar/gzip archive directly
into age. Only `campaign.tar.gz.age` is uploaded, under `fuzz-evidence-<index>`.
Raw files are never uploaded or cached. Encryption or upload failure makes the
campaign incomplete and prevents automatic issue creation. The plaintext archive
size is bounded to 1 GiB; successful execution disks are cleaned up. Archives are
retained for 90 days, so maintainers should copy relevant ciphertext before expiry.

Decrypt on a trusted machine with `age -d -i /path/to/identity.agekey -o evidence.tar.gz
campaign.tar.gz.age`. Keep the decrypted evidence private under `SECURITY.md`.
Inspect `run.json`, `candidate-index.json` and `guests/*/outcome.json` before replay.
The index's `input` paths are relative to `finding-input/`; the copy preserves the
exact libFuzzer input bytes. Candidate IDs deduplicate inputs, not root causes:
different IDs can still refer to the same defect. Historical ID-only reports cannot
recover their lost inputs.

### 2. `fuzz_vfs_path` - VFS Path Normalization and Splitting
Exercises the pure host-callable path helpers (`vfs::normalize_path` / `vfs::split_path`):
- **Path traversal / root confinement** (`..`, redundant/repeated slashes)
- **Normalization idempotence** and parent/basename splitting
- **Special path strings** (`/proc`, `/sys`, `/dev`)

This target does **not** execute inode/mount mutations (`rename`, `unlink`, `rmdir`) or filesystem race conditions.

### 3. `fuzz_signal_delivery`
Production PendingSignals state transitions against an independent boolean-set reference.

### 4. `fuzz_memory_ops` - Physical range admission
Calls the production physical-range validator with `(start, length, address_bits)`.
An independent u128 half-open reference checks zero length, overflow, valid
and invalid CPU address widths, and the last legal byte. No simulated page
mapping or syscall implementation is involved. The old mmap/mprotect/brk
parameter-only stubs were removed; this target does **not** claim VM syscall,
TLB, cgroup accounting or page-table mutation coverage. Use the QEMU executor
for runtime operations. Old corpus bytes remain valid fuzz data but now decode
as a different input schema; regenerate useful semantic seeds.

### 5. `fuzz_ipc_message`
Production pipe FIFO and read transaction commit/abort against a VecDeque reference,
plus production owned-heap reserve/resize/refusal/commit/absorb/abort/close conservation.

### 6. `fuzz_scheduler`
Production StealHint sequence publication and stale-scan invalidation.

### 7. `fuzz_network_packet` - Network Stack
Tests packet handling:
- Malformed TCP/UDP/ICMP packets
- Protocol violations
- Buffer overflows

### 8. `fuzz_cgroup_ops`
Production pids admission/limit/release (starting from 0 and running up to 512 operations in scheduled campaigns; the hosted `cgroup_state_machine` regression additionally seeds near-`u64::MAX` starting counters to test overflow boundaries).

### 9. `fuzz_elf_loader` - ELF Loading
Tests ELF file parsing:
- **Crafted program headers** - R172-02 (OOB-slice panic DoS)
- Overlapping segments
- Invalid offsets

### 10. `fuzz_futex_ops`
Production FUTEX_WAKE_OP decoding/arithmetic against independent signed operand calculations.

### Run a specific fuzz target

```bash
cd fuzz

# Run syscall fuzzer (host-based, fast)
cargo +nightly fuzz run fuzz_syscall

# Run QEMU-based syscall fuzzer (real kernel execution; keep timeout above 900s guest bound)
cargo +nightly fuzz run fuzz_syscall_qemu --features qemu-executor -- -timeout=1200

# Run with specific timeout and iterations
cargo +nightly fuzz run fuzz_syscall -- -max_total_time=300 -runs=1000000

# Run with an optional user-supplied libFuzzer dictionary
cargo +nightly fuzz run fuzz_syscall -- -dict=/path/to/custom.dict
```

### QEMU Fuzzer Quick Start (from the repository root)

```bash
# Run from the repository root:
# Prerequisites: Build KCOV kernel and executor
make build-fuzz-qemu-deps

# Finite smoke: four guest launches (getpid, uname, getcwd_recovery, sched_yield)
make fuzz-qemu-smoke

# Campaign run (1 hour)
make fuzz-qemu-campaign

# Overnight soak (8 hours)
make fuzz-qemu-overnight
```

### Run the ten hosted fuzz targets (parallel, from `fuzz/`)

```bash
cd fuzz
./run_all_fuzz.sh
# or: bash run_all_fuzz.sh
```

### Check coverage (from `fuzz/`)

```bash
cd fuzz

# Collect coverage profile data for a target
cargo +nightly fuzz coverage fuzz_syscall

# Render an HTML report using llvm-cov from the generated profdata and instrumented binary
TARGET_TRIPLE=$(rustc -vV | awk '/^host:/ {print $2}')
llvm-cov show \
  "target/${TARGET_TRIPLE}/coverage/${TARGET_TRIPLE}/release/fuzz_syscall" \
  --instr-profile=coverage/fuzz_syscall/coverage.profdata \
  --format=html --output-dir=coverage/fuzz_syscall/html
```

### Minimize corpus

```bash
# Minimize test cases that trigger bugs
cargo +nightly fuzz cmin fuzz_syscall
```

### Triage crashes (from `fuzz/`)

```bash
cd fuzz

# Reproduce a crash from a single-target run (default libFuzzer artifact path)
cargo +nightly fuzz run fuzz_syscall artifacts/fuzz_syscall/crash-<hash>

# Reproduce a crash from `./run_all_fuzz.sh` (invocation-scoped private crash path)
cargo +nightly fuzz run fuzz_syscall artifacts/run-<timestamp>-<id>/crashes/fuzz_syscall/crash-<hash>

# Get stack trace
RUST_BACKTRACE=1 cargo +nightly fuzz run fuzz_syscall artifacts/fuzz_syscall/crash-<hash>
```

## Continuous Fuzzing

### Local continuous fuzzing

```bash
# Run indefinitely until crash found
cargo +nightly fuzz run fuzz_syscall -- -max_total_time=0
```

### Integration with CI

The checked-in [Fuzzing workflow](../.github/workflows/fuzz.yml) runs the 11
targets on its daily schedule or through `workflow_dispatch`. The dispatch input
sets a validated per-target timeout (1–1200 seconds). Required tool, feature and
QEMU smoke checks run in the main `CI` workflow; this scheduled workflow owns
only the longer private campaigns and fail-closed result manifests.

**Coverage contract:** [coverage.json](coverage.json) classifies every registered
fuzz target. The `tools` PR gate checks that the campaign matrix agrees with
this inventory, runs the actual hosted tests, and records a JSON execution
report. Missing, ignored, duplicated or zero-test success cannot satisfy the
thirteen named production regression oracles. The four historical mock tests may
still execute, but never count toward this required set.

All 11 scheduled targets now call production code or the real guest. Names
are historical and do not imply whole-subsystem coverage:

| Target | Actual production surface | Not covered by this host target |
|---|---|---|
| syscall | UserAddr overflow/user-space arithmetic | syscall dispatch and effects |
| signal_delivery | PendingSignals state machine, order, coalescing | signal frames, SROP, cross-CPU delivery |
| ipc_message | PipeInner ring FIFO, peek, read commit/abort; owned-heap reserve/resize/commit/absorb/abort/close accounting | blocking/wakeup, descriptor lifetime |
| scheduler | StealHint generations, conclusive/stale scans | context switches, memory-order exploration |
| cgroup_ops | pids admission/release (<=512 ops from 0 in campaign; near-overflow boundaries in hosted regression; threaded limit test in PR) | hierarchy, migration, memory accounting |
| futex_ops | FUTEX_WAKE_OP signed decode, operation, comparison | wait queues, requeue and PI |
| memory_ops | physical-range admission against u128 reference | mmap, page-table mutation, TLB |
| vfs_path | normalization, root confinement, split, idempotence | inode/mount operations |
| elf_loader / network_packet | real parsers | executing ELF / packet transport |
| syscall_qemu | authenticated guest execution and coverage | exhaustive syscall semantics |

Buddy/page-table harnesses remain **model-only**, excluded from the campaign
matrix. They cannot be enabled as production campaigns without changing their
classification and replacing the simplified implementation.

Deterministic host regressions share the same assertions as nightly fuzzing.
There are four-seed state-machine runs for signal/pipe/scheduler/cgroup,
boundary and random differential cases for futex/address arithmetic, and an
8-thread production pids admission/release test. Input operation counts are
bounded to prevent one generated case from becoming an unbounded soak test.
Existing hosted scheduler model tests and QEMU SMP/stress gates cover additional
layers; sequential host state machines do not prove concurrent linearizability.

The QEMU smoke gate launches four real guests and verifies authenticated syscall
returns and per-seed coverage: two `getpid` calls must return the same positive
PID with nonzero coverage, `uname` must succeed with nonzero coverage,
`getcwd_recovery` must return `[-ERANGE, 2, -ERANGE, 2]` (matching root CWD `/`
recovery twice) with occupancy matching serial slots, and `sched_yield` must
succeed with zero coverage. The gate executes the corresponding host reference
calls on Linux (`getpid` twice, `uname`, four `getcwd` calls validating the
actual host CWD byte length, and `sched_yield`), retains raw and normalized
values in `linux-reference.json`, and enforces an outer adapter deadline with
process-group termination. It does not compare kernel-specific uname strings or
claim general syscall compatibility. The host receipt is emitted only after authenticated decoding and serial/binary
identity matching. Negative fixture tests ensure coverage cannot hide an errno,
unstable PID, wrong length, swapped per-seed slots, malformed completion marker,
or mismatched receipt. Scheduled `fuzz_syscall_qemu` campaigns also install these
seeds via `make fuzz-qemu-seeds` after corpus restoration; deterministic smoke
validation remains separate from scheduled mutation campaigns.

Hosted crypto tests run in debug/release with known answers, random streaming
and SHA-NI/scalar comparison. Hardware-capable hosts must use SHA-NI;
`NILIX_REQUIRE_SHA_NI=1` makes hardware mandatory. This does not establish
bare-metal IRQ/FPU preservation.

Input schemas changed when model stubs were replaced: regenerate semantic
corpus seeds. Historical corpus bytes are still fuzz inputs, but their old
operation meanings no longer apply.

Additional PR layers now include a real three-level cgroup FILES-accounting
rollback test: leaf rejection, ancestor rejection through a sibling, exact-limit
acceptance, root/parent/leaf conservation, repeated release and deletion.

The musl lane runs the same IPC/signal C probe first on Linux, then inside Nilix
with 1 and 4 CPUs. It covers 64 descriptor/pipe lifecycle rounds and 32 futex
wait/wake/timeout rounds. A wake count of one proves real waiter enrollment;
subsequent zero wake counts check queue cleanup. Sixteen signal-frame rounds
check pending/blocking, SA_ONSTACK delivery, handler masking, sigreturn mask and
stack restoration, and alternate-stack teardown. Exact ordered markers are
required before guest completion. This is not general futex PI or signal-frame
fuzzing; the host and guest also use different libc implementations.

The tools lane additionally runs two bounded Loom checks on instrumented
production StealHint methods and verifies their named test events. See
[concurrency model scope and limitations](../tools/concurrency_models/README.md).
The RMW/store backend reproducer is diagnostic, not passing production evidence.

Remaining gaps include blocked-pipe wake timing, futex PI/requeue/cancellation,
concurrent hierarchical migration/rollback, malicious signal-frame restoration,
and wider weak-memory models. The current layers cover specific contracts;
they do not establish full-kernel correctness.

## Best Practices

1. **Start with quick runs** (1-5 minutes) to catch obvious bugs
2. **Increase timeout** for deeper fuzzing (hours to days)
3. **Use corpus seeds** from unit tests to guide fuzzing
4. **Merge corpora** from multiple runs to improve coverage
5. **Regularly minimize corpus** to reduce redundancy
6. **Monitor RSS usage** to prevent OOM

## Target-Specific Notes

### fuzz_syscall
- Focuses on R173/R174 audit fixes
- Tests argument validation and error paths
- High-priority for regression prevention

### fuzz_vfs_path
- Tests path normalization, root confinement, and parent/basename splitting
- Critical for security (path traversal attacks); does not exercise inode/mount mutations or filesystem races

### fuzz_signal_delivery
- PendingSignals ordering/coalescing/removal only (see coverage limits above)

### fuzz_memory_ops
- Production physical range validation against an independent arithmetic oracle
- See scope limits above; no claim of cgroup/stack/TLB coverage

### fuzz_elf_loader
- Tests R172-02 OOB-slice panic fix
- Critical for preventing DoS via crafted binaries

## Performance Tips

- Use `-jobs=N` for parallel fuzzing (N = CPU cores)
- Set `-rss_limit_mb=` to prevent memory exhaustion
- Use `-max_len=` to limit input size
- Enable AddressSanitizer: `RUSTFLAGS="-Zsanitizer=address"`

## Debugging

```bash
# Enable debug output
RUST_LOG=debug cargo +nightly fuzz run fuzz_syscall

# Run with ASan for better crash reports
RUSTFLAGS="-Zsanitizer=address" cargo +nightly fuzz run fuzz_syscall

# Generate flamegraph
cargo +nightly fuzz run fuzz_syscall -- -print_pcs=1 -print_funcs=1
```

## Contributing

When adding new fuzz targets:
1. Add target to `Cargo.toml` `[[bin]]` section
2. Create `fuzz_targets/fuzz_<name>.rs`
3. Document what the target tests in this README
4. Add example usage to `run_all_fuzz.sh`

## References

- [libFuzzer Documentation](https://llvm.org/docs/LibFuzzer.html)
- [cargo-fuzz Book](https://rust-fuzz.github.io/book/cargo-fuzz.html)
- [Rust Fuzz Project](https://github.com/rust-fuzz)

## Layered regression contract

`python3 scripts/tools/fuzz_coverage.py --output /tmp/fuzz-coverage.json`
runs and checks named production regressions. It is an execution inventory, not
kernel branch coverage. `--models` selects the separate bounded Loom suite.

The shared `userspace/ipc_lifetime_probe.c` runs unchanged on Linux (glibc in CI)
and Nilix musl at 1/4 vCPUs. Both must satisfy the exact ordered receipts:

- 64 seeded pipe/FD lifecycle rounds; each round injects a real PROT_NONE
  copyin and copyout fault, requiring EFAULT, no published write, and intact
  unread data. The fixed xorshift seed is `0x4e494c49`; replay uses the same binary.
- 24 blocked pipe cases: `/proc/<pid>/stat` must report sleeping after a child
  handshake before last-writer EOF, last-reader EPIPE, or SIGUSR1 EINTR. Child
  alarms bound missed wakes, and every child must be reaped successfully.
- 32 futex enrollment/wake/timeout/cleanup rounds (positive wake count proves
  queue enrollment); no stale waiter may remain.
- 16 alternate-stack/mask restoration rounds, followed by eight real signal
  returns with invalid RIP/RSP, from both leaders and non-leader pthreads. A handler receipt and SIGSEGV/SIGBUS termination
  are required; the two memory-fault signals are the only normalized difference.

Hosted extensions check 16,384 reproducible context inputs, 1,024 failed heap
reservation growth/abort/commit cycles with owner-ledger conservation, concurrent
FD-charge transfers and 256 successful membership migrations through the real
cgroup registry. Outbound and return migration phases run in independently joined
worker scopes and assert intermediate destination counts and task membership
between phases (so no-op `Ok(())` migrations fail immediately) before verifying
final conservation, avoiding false failures from observing separate atomics
mid-transaction. These are cgroup membership/accounting tests, not process
scheduler migration tests.

Replay the shared probe on Linux with:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pthread \
  -DNILIX_IPC_PROBE_STANDALONE userspace/ipc_lifetime_probe.c -o /tmp/ipc-probe
python3 scripts/gates/conformance/ipc_reference.py /tmp/ipc-probe
```

The same cases are mandatory in `bash scripts/ci/entrypoint.sh musl`; missing,
duplicate, malformed or out-of-order receipts fail the gate. Stage names and
case numbers in failure logs identify deterministic replay cases. Campaign
minimization and guest evidence retention remain the existing separate mechanism.

Existing Ext3 tests already inject torn writes and crash boundaries (including
`ordered_data_crash_boundaries` and
`namespace_create_rename_and_orphan_crash_boundaries`); this PR does not count
those established checks as newly added coverage.

Remaining scope: cross-subsystem allocator/I/O fault schedules, nested invalid signal
frames, cross-subsystem resource ownership during process migration, and a
coverage-guided guest mutator are not established by these bounded probes.

The `getcwd_recovery` corpus seed executes four syscalls in one real guest:
1-byte output (ERANGE), 4096-byte output (success), then the same pair again.
Authenticated return values must preserve errno, bounds and successful length.
This workflow may legitimately have zero KCOV coverage; its oracle checks
returns independently and does not claim getcwd instrumentation.
The Linux oracle performs the same sequence with libc; CWD contents are outside
this return-value contract. This does not claim descriptor lifecycle coverage.

`kernel/mm/heap_workflow_test_support.rs` is shared by `fuzz_ipc_message`, hosted
regressions and the guest runtime `heap_owner_workflow` test. It checks exact
owner-local accounting after each reserve/resize/refusal/commit/abort/absorb/drop,
and empty teardown, including 64 seeded replay sequences in the guest. The
existing runtime CI runs it at 1 and 4 vCPUs; it is not itself a simultaneous
multi-CPU race test, nor does it replace stack/SMP/long-soak gates.
