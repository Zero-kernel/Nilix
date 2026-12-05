# Nilix Kernel Fuzz Testing Framework

Comprehensive fuzzing suite for the Nilix kernel covering all major subsystems.

## Overview

This fuzzing framework uses `cargo-fuzz` (libFuzzer) to test kernel components for:
- Memory safety violations
- Logic errors
- Race conditions
- Input validation bugs
- Edge cases missed by unit tests

## Fuzz Targets

### 1. `fuzz_syscall` - System Call Fuzzing
Tests syscall entry points with focus on R173/R174 fixes:
- **CLOEXEC operations** (fcntl, pipe2) - R173-05/06
- **Positioned I/O** (pread64, pwrite64) - R173-07
- **Signal operations** (rt_sigaction, rt_sigprocmask) - R174
- **Clone operations** - R174-A2
- **Futex operations** - R172-08

### 1b. `fuzz_syscall_qemu` - QEMU syscall execution

**Verification status (2026-09-22):** the real adapter and authenticated result path
run against the KCOV guest. `make fuzz-qemu-smoke` covers nonzero coverage for the
instrumented `getpid`/`uname` seeds and zero coverage for `sched_yield`; full
campaign acceptance remains verification pending. See the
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

### 2. `fuzz_vfs_path` - VFS Path Operations
Tests filesystem operations:
- **Path traversal** attacks (../, multiple slashes)
- **Rename operations** - R172-14/15 (self-deadlock, ancestor TOCTOU)
- **rmdir/unlink type gates** - R172 FOLLOW-ON
- **Special paths** (/proc, /sys, /dev)

### 3. `fuzz_signal_delivery` - Signal Handling
Tests signal delivery mechanisms:
- **IRQ-safe delivery** - R173-01
- **Signal frame construction** and SROP defense
- **Concurrent signal delivery**
- **Signal during syscall** (EINTR) - M0-5

### 4. `fuzz_memory_ops` - Physical range admission
Calls the production physical-range validator with `(start, length, address_bits)`.
An independent u128 half-open reference checks zero length, overflow, valid
and invalid CPU address widths, and the last legal byte. No simulated page
mapping or syscall implementation is involved. The old mmap/mprotect/brk
parameter-only stubs were removed; this target does **not** claim VM syscall,
TLB, cgroup accounting or page-table mutation coverage. Use the QEMU executor
for runtime operations. Old corpus bytes remain valid fuzz data but now decode
as a different input schema; regenerate useful semantic seeds.

### 5. `fuzz_ipc_message` - IPC Operations
Tests inter-process communication:
- Message size limits
- Concurrent send/receive
- EINTR precision - M0-5 SLICE 1b-1b

### 6. `fuzz_scheduler` - Scheduler Operations
Tests scheduling:
- Priority operations
- CPU affinity
- Context switch - R172-03 (steal-before-save)
- sched_yield reproducer - R172-01

### 7. `fuzz_network_packet` - Network Stack
Tests packet handling:
- Malformed TCP/UDP/ICMP packets
- Protocol violations
- Buffer overflows

### 8. `fuzz_cgroup_ops` - Control Groups
Tests cgroup operations:
- Memory limits and accounting - R171/R174
- Process attachment - R149-4
- Delete operations (mem_pinned gate)

### 9. `fuzz_elf_loader` - ELF Loading
Tests ELF file parsing:
- **Crafted program headers** - R172-02 (OOB-slice panic DoS)
- Overlapping segments
- Invalid offsets

### 10. `fuzz_futex_ops` - Futex Operations
Tests futex synchronization:
- WAIT/WAKE operations
- Priority inheritance (PI) locks - R172-18
- Bucket TOCTOU - R172-08
- EINTR precision - M0-5 SLICE 1b-1b

## Installation

```bash
# Install cargo-fuzz
cargo install cargo-fuzz

# Ensure nightly toolchain (already pinned in rust-toolchain.toml)
rustup install nightly
```

## Usage

### Run a specific fuzz target

```bash
cd fuzz

# Run syscall fuzzer (host-based, fast)
cargo +nightly fuzz run fuzz_syscall

# Run QEMU-based syscall fuzzer (real kernel execution)
cargo +nightly fuzz run fuzz_syscall_qemu --features qemu-executor -- -timeout=120

# Run with specific timeout and iterations
cargo +nightly fuzz run fuzz_syscall -- -max_total_time=300 -runs=1000000

# Run with custom dictionary
cargo +nightly fuzz run fuzz_syscall -- -dict=dictionaries/syscall.dict
```

### QEMU Fuzzer Quick Start

```bash
# Prerequisites: Build KCOV kernel and executor
make build-fuzz-qemu-deps

# Finite smoke: two valid seeds, real launch/guest evidence, retained artifacts
make fuzz-qemu-smoke

# Campaign run (1 hour)
make fuzz-qemu-campaign

# Overnight soak (8 hours)
make fuzz-qemu-overnight
```

### Run all fuzz targets (parallel)

```bash
./run_all_fuzz.sh
```

### Check coverage

```bash
# Generate coverage report
cargo +nightly fuzz coverage fuzz_syscall

# View coverage in HTML
cargo +nightly fuzz cov fuzz_syscall -- --html

# Open coverage report
open fuzz/coverage/fuzz_syscall/index.html
```

### Minimize corpus

```bash
# Minimize test cases that trigger bugs
cargo +nightly fuzz cmin fuzz_syscall
```

### Triage crashes

```bash
# Reproduce a crash
cargo +nightly fuzz run fuzz_syscall fuzz/artifacts/fuzz_syscall/crash-<hash>

# Get stack trace
RUST_BACKTRACE=1 cargo +nightly fuzz run fuzz_syscall fuzz/artifacts/fuzz_syscall/crash-<hash>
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

**What actually runs kernel code:** `fuzz_elf_loader`, `fuzz_network_packet`,
`fuzz_vfs_path`, and `fuzz_memory_ops` call production host-safe helpers.
`fuzz_syscall_qemu` drives the actual guest. The other six scheduled targets
still contain local models/input validation; passing them is not proof that
the corresponding runtime subsystem is correct. Buddy/page-table harnesses are
also models, and are not in the scheduled matrix.

The `tools` PR gate runs `properties::tests`: 16,384 generated path cases plus
fixed regressions, and physical-range boundary/random cases. These use the same
semantic oracles as libFuzzer. Paths check an independent rewrite reference,
normalization idempotence, root escape rejection and split/rejoin consistency.
The hosted VFS suite also compares the production reverse-byte renderer with
an independent prepend implementation, including Unicode and atomic rejection
at the 4096-byte limit. Fixed seeds make failures reproducible; libFuzzer adds
ongoing exploration and crash minimization.

Hosted crypto tests run in both configured hosted profiles, checking published
SHA-256 known answers, random streaming/chunk boundaries and SHA-NI/scalar
agreement. Logs state whether hardware ran; a hardware-capable host must use
it, and `NILIX_REQUIRE_SHA_NI=1` fails instead of accepting fallback when a
hardware-only lane is required. Unsupported hosts still test scalar correctness.
This does not establish real IRQ/FPU preservation on bare metal.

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
- Tests path normalization and race conditions
- Critical for security (path traversal attacks)

### fuzz_signal_delivery
- Tests IRQ-safe signal delivery (R173-01 fix)
- SROP defense validation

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
- Enable UndefinedBehaviorSanitizer: `RUSTFLAGS="-Zsanitizer=undefined"`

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
