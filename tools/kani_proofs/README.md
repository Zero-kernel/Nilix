# Kani proofs over production source

These proofs run [Kani](https://model-checking.github.io/kani/), a model checker
for Rust, on the kernel's real source, which `build.rs` reads at build time:

- `kernel/cap/lib.rs` and `types.rs`, without crate-level attributes and two
  `extern crate` lines. The one direct allocator call goes through
  `src/model.rs`, so that it can fail.
- From `kernel/seccomp/types.rs`, the filter language, validators, interpreters
  and fast-allow code. Multiplication, division and remainder return arbitrary
  values memoized by operation, width and operands. The loop over 512 syscall
  numbers runs for one arbitrary number. A failed assertion at the interpreter's
  fallthrough guard distinguishes an out-of-bounds PC from a valid Kill action.
- From `kernel/kernel_core/ebpf.rs`, the verifier's arithmetic, branch, load and
  store checks, and the interpreter's code for the same instructions. The match
  arms are lifted into functions of their own, with two edits: multiplication,
  division and remainder use the same memoized values so verifier and
  interpreter see the same value for the same operands; and loads and stores
  record the access instead of performing it. The helpers that take a pointer
  are used whole, with the environment in `src/ebpf/call.rs`. They too record
  each access, and leave buffers unfilled.

Each edit must match a fixed number of times, so most changes to these seams stop
the build. So does a new eBPF helper, which needs cases of its own.

```
cargo install --locked kani-verifier --version 0.68.0 && cargo kani setup
make kani                                  # every rule CI runs
python3 tools/kani_proofs/run.py --slow    # also the cases too slow for CI
make kani-watch KANI_RULE=delegation       # rerun matching rules on every save
make kani-mutations                        # plant known bugs; each must be caught
```

## What is proven

Rules are in `src/*/proofs.rs`; `rules.json` lists every rule and case that
must run. The runner's static source check fails if a supported proof
declaration is missing, unlisted, or uses an unsupported macro form, and
execution fails if any selected harness fails or times out (see *Evidence
controls* below).

### Capability table (`cap`)

| Rule | Statement |
| --- | --- |
| `a_new_table_is_valid`, `a_new_charged_table_is_valid` | A new table satisfies the table invariant |
| `revoke_kills_the_id` | A revoked capability never resolves again |
| `allocate_never_revives_an_old_id` | Reusing a slot does not bring an old id back |
| `delegation_only_restricts` | Delegation never adds rights, drops a flag or reaches another object, and refuses `NOXFER` and namespace capabilities |
| `reservation_is_invisible` | A reserved id is new and does not resolve before install |
| `a_vector_is_ready_or_refused` | New backing memory has the room asked for, or the caller learns that the ledger or the allocator refused |
| `growth_is_all_or_nothing` | If memory is refused at any point while the table grows, nothing changes |
| `install_publishes_only_the_reservation` | Install publishes exactly the reserved id and entry |
| `cancel_publishes_nothing` | Cancel returns the slot and publishes nothing |
| `increment_needs_a_live_id` | A new reference needs a live capability; zero is final |
| `last_close_revokes` | Close revokes on the last reference, and only then |
| `ambient_check_is_exact` | The cached `has_rights` answer equals a full table scan |
| `exec_step_removes_only_cloexec` | Each `exec` step removes one CLOEXEC slot and leaves none behind it |
| `reclaim_needs_an_unused_table` | Backing memory is reclaimed only when nothing is live or reserved |
| `fork_copies_a_slot_verbatim` | `fork` copies generation, object, rights, flags and count unchanged |
| `only_clofork_stops_inheritance`, `fork_inherits_exactly` | A child inherits every capability without CLOFORK, under the same id, and nothing else; its cached rights are right or marked stale; if memory is refused it inherits nothing |
| `fork_counts_the_childs_files` | A file-backed capability gets the number of files the child has open for it, and is revoked if there are none; others are left alone |
| `recycling_clears_the_table` | A table kept for reuse holds nothing of the process that exited |

Most of these are inductive: they start from **any** table that satisfies the
invariant, run one operation, and prove the invariant still holds. They
therefore cover operation sequences of any length. They also compare what an
arbitrary other id stands for (object, rights, flags and count) before and
after, so an operation cannot affect an unrelated capability.

### Seccomp filters (`seccomp`)

The general rules cover every program of the stated length and every syscall
input. The five-instruction divisor rule checks a specific pair of programs.

| Rule | Statement |
| --- | --- |
| `accepted_native_filter_ends_in_its_own_ret`, `accepted_linux_filter_ends_in_its_own_ret` | An accepted filter always stops, never runs past its end, and returns through one of its own `RET`s (4 instructions) |
| `native_fast_allow_agrees_with_the_filter`, `linux_fast_allow_agrees_with_the_filter`, `linux_fast_allow_agrees_for_four_instructions` | The fast path allows a syscall only if the full filter allows it for all arguments (native: 4 and 5 instructions; Linux: 3, and 4 in the slow run) |
| `accepted_linux_filter_with_ret_a_stays_in_bounds` | Observe fetches through RET A, RET K or a zero-divisor stop within four instructions |
| `linux_fast_allow_rejects_tainted_divisors` | An unknown X can kill at DIV or MOD before an unconditional ALLOW (five instructions) |
| `fast_allow_bits_are_independent` | Setting one fast-allow bit changes no other |
| `only_the_allow_action_allows` | A Linux return value allows only through `SECCOMP_RET_ALLOW` |
| `data_loads_read_the_right_word` | Each load returns the word Linux defines at that offset, and refuses bad offsets |

### eBPF verifier (`ebpf`)

The verifier keeps a claim about each register: a range for a number, an offset
for a pointer. Accepted programs run without further checks, so a claim that is
too narrow lets a program reach kernel memory. These rules hold for all register
values, immediates and offsets.

| Rule | Statement |
| --- | --- |
| `number_claims_hold` | After each accepted instruction on numbers (14 operations, 64 and 32 bits), the claimed range contains the value the interpreter computes |
| `pointer_claims_hold` | A pointer moves by exactly the recorded offset and stays inside its object, or one past its end; its object, size and permissions do not change |
| `other_pointer_arithmetic_is_refused` | Any other arithmetic on a pointer or an uninitialized register is refused |
| `r10_is_read_only` | No arithmetic instruction can write the frame pointer |
| `branch_claims_hold` | A conditional jump never discards the path the interpreter takes, the narrowed range on that path is still true, and the jump stays inside the subprogram (11 comparisons, 64 and 32 bits) |
| `null_checks_are_exact` | A null check makes a pointer usable only on the path where it is not null, with the same object, size and permissions |
| `other_pointer_comparisons_are_refused` | Any other comparison of a pointer or an uninitialized register is refused |
| `checked_accesses_are_in_bounds` | The bounds checks accept exactly the accesses that lie inside the object |
| `stack_reads_need_written_bytes` | A stack read is accepted only if every byte was written before |
| `loads_stay_inside_the_object`, `stores_stay_inside_the_object`, `register_stores_stay_inside_the_object` | Each accepted load or store touches only the object its pointer refers to, for every offset and object address; loads read only written stack bytes, and stores never reach the context or a read-only map |
| `unsafe_accesses_are_refused` | A base that is a number, may be null, or is not a data pointer is refused; so is loading into the frame pointer or storing a pointer |
| `helper_calls_are_safe` | Through the program's pointers, a helper reads only written stack bytes and the program's own objects, and never writes to the context or a read-only map. The exception is the source of `probe_read`, which may be any address and needs permission. What a helper returns is what the verifier claims; a submitted or discarded record is ended once and cannot be used again |
| `loop_callback_is_bounded` | The verifier schedules a nonrecursive callback with the right context, fresh stack and bounded index |
| `map_sizes_are_safe`, `large_keys_are_not_found_in_interrupts` | The map helpers stay inside their own buffers for keys of up to 256 and values of up to 4096 bytes |
| `wrong_arguments_are_refused` | A helper call with a pointer, number or uninitialized register in the wrong place is refused |
| `other_ids_are_refused` | A call with an id that is not a helper is refused |

## What is not proven

A green run means these rules hold within these limits. It does not mean that
the capability, seccomp or eBPF code, or Nilix, is secure.

- **Table size.** Tables have 3 slots, or 2 for `ambient_check_is_exact` and the
  rules for `fork` and recycling. The growth path is covered from 3 slots only,
  with and without spare capacity. The other rules start without spare capacity,
  except that `fork` also reuses a table. Larger tables are not covered.
- **Filter length.** Filters have 3 to 5 instructions. Longer filters are not
  covered, and neither are filter stacking, pledge, installation or user
  notification.
- **Filter instructions.** `accepted_linux_filter_ends_in_its_own_ret` leaves out
  RET A, DIV X and MOD X. Its companion observes termination for those programs.
  Arithmetic agreement uses an arbitrary deterministic function, so it checks
  consistency across runs without proving the arithmetic implementation.
- **The limit of 65535 slots.** Growth just below it takes a path that no rule
  reaches.
- **eBPF.** The rules cover one instruction at a time. Not covered: how
  long a map value stays valid, subprogram execution, loop execution,
  whether the verifier visits every path, and the native code compiler. The
  interpreter is the reference, so a difference between it and the compiled code
  is not found. Loads and stores are proven with a call stack of two frames.
- **eBPF helper calls.** Each proof makes one call. A task may already hold
  one lookup for the same map. Equal and unequal keys and CPUs exercise reuse
  and pending writeback cancellation. IRQ lookups start empty. Stack ranges
  have up to 16 bytes, or more than 512, which must be refused. Maps are
  stand-ins and match verifier claims. The redirect, PRNG and CPU ID return
  ranges are checked. Redirect side effects, time and other identity helpers
  are outside the model. For a wrong argument, the right ones next to it
  have fixed sizes and places.
- **Other eBPF instructions.** Loading a map or a constant (`LD_IMM64`), `EXIT`
  and the unconditional jump are not covered.
- **eBPF jumps.** They are checked with two registers in each of two call frames,
  because the code treats all registers alike. Refusing a program because
  memory runs out is not modelled.
- **eBPF stack sizes.** `check_stack_bounds` keeps 32 bits of the size. Its rule
  assumes at most 512 bytes, which its callers check first.
- **Concurrency.** Kani treats atomics and locks as sequential. Races are out
  of scope; see `tools/concurrency_models`.
- **Object kinds.** Symbolic entries are endpoints, sockets or namespaces
  (endpoints only for `ambient_check_is_exact`, `growth_is_all_or_nothing` and
  `recycling_clears_the_table`).
  Object destructors are not examined.
- **Fork.** The rules cover the capability table's side. That `fork.rs` counts
  the child's files correctly is not proven.
- **Exec.** The loop step and the reclaim are proven separately. That
  `apply_cloexec` combines them correctly is argued by reading, not proven.
- **Assumptions.** `src/model.rs` replaces the heap ledger. Requests may be
  refused at any time; committing an admitted reservation always succeeds.
  The compiler, Kani and CBMC are trusted.
- **New code.** A new function has no proof until someone writes a rule for it.

## Changing a rule

Weakening a rule can turn a real failure green. Review changes to `proofs.rs`,
`model.rs` and `rules.json` as carefully as the kernel code. For each new rule,
add a mutation to `rules.json` that breaks the kernel logic it protects. A rule
can pass because its programs or tables are too small to show the bug; only the
mutation reveals that.

## Evidence controls

The runner acquires an advisory lock on `--target-dir`, reads `rules.json` once
with duplicate-key rejection, hashes the exact contract bytes alongside all
evidence inputs, verifies the exact pinned Kani version token and full
dependency lock resolution via `cargo metadata --locked --format-version 1`
(since Kani 0.68.0's `cargo kani` CLI does not accept `--locked` directly), and
runs the `undeclared()` static source pre-check before invoking `cargo kani`.
`parse_session()` enforces per-harness protocol phases on Kani terse output:
every harness must emit a valid `module::proofs::...` header, a complete
ordinary property summary (` ** X of Y failed`, requiring
`failed + unreachable + undetermined <= total`, rejecting duplicate detail
categories, zero-check, wholly unreachable, and undetermined summaries, and
reconciling `Failed Checks:` line counts against `failed`) and any cover/check
lines strictly BEFORE a single terminal `VERIFICATION:-` status, followed by a
finite non-negative `Verification Time` that closes the harness record,
followed by `Verification failed for - ...` entries (only after all started
harnesses have completed their terminal protocol, and disallowing any subsequent
harness records or nonblank thread records during the summary phase) reconciled
unconditionally against raw failed/timed-out harnesses (without erasing
unrelated valid per-harness verdicts), and an end-of-session `Complete - ...`
summary reconciled against parsed harness counts as well as expected counts.
Subprocesses run with `CARGO_TERM_COLOR=never` and ANSI escape sequences are
stripped before protocol and diagnostic classification. Indented or malformed
near-protocol markers (including whitespace variants like `VERIFICATION :- FAILED`),
trailing content after session completion (checked before stripping `Thread N:`
prefixes), duplicate records, unexpected harnesses (even if declared), timeouts,
and infrastructure/diagnostic errors (`unwinding`, `unsupported construct`,
`CBMC failed`, `CBMC timed out`, `out of memory`, `internal error`,
`solver error`, `missing definition`, `undefined function`, `ignored quantifier`,
`unsound`, `panicked at`, `Status: ERROR` / `UNDETERMINED` / `UNKNOWN`,
`CheckStatus::Error` / `Unknown` / `Undetermined`, `error:` / `error[E...]:`
without matching Rust `::` paths) fail closed as `tool error` (or `timed out`
for ordinary standalone timeouts) whether they appear inside `Failed Checks:` or
as standalone diagnostic lines. Rules listed in
`cover_rules` in `rules.json` (the Linux RET A rule and eBPF rules with
explicit `kani::cover!` witnesses) require a well-formed cover summary (parsing
optional `unreachable`/`undetermined` suffixes and rejecting `undetermined > 0`)
and full cover satisfaction in both proof and mutation runs (a per-mutation
`allow_unsatisfied_cover: true` relaxes only satisfaction, never missing or
undetermined cover evidence); other harnesses use ordinary property checks.

Mutation mode validates mutation metadata (unique `bug` names, declared
`caught_by` targets, canonical production source paths, unequal replacements,
and single-site `build.rs` application), proves the exact deduplicated baseline
harness set (`--exact`, including slow cases when targeted) in
`mutations-baseline`, and then runs each mutation individually, catching any
subprocess or parser exception per worker so baseline, sibling results, and
per-mutation exit/completion diagnostics are preserved. A planted bug counts as
`caught` only with exit code `1`, exact harness equality, a matching
`Complete - 0 ... 1 failures, 1 total.` summary, matching `Verification failed
for - ...` identity, valid required cover evidence, and reconciled property
`Failed Checks:` without infrastructure diagnostics. Limitations of terse text
parsing: terse output cannot prove which specific assertion expression failed
within a multi-assertion harness, nor can it observe a hypothetical
`CheckStatus::Error` or `CheckStatus::Unknown` (undetermined) property that
emits no diagnostic or undetermined count in terse output; likewise
`undeclared()` is a static Rust source pre-check rather than a compiled harness
inventory. `scripts/tests/kani_runner_test.py` tests this
parser, command construction, lockfile validation, contract validation, and
control flow; in CI, the `tools` job (selected on kernel, CI, or `tools/`
changes) runs the default non-slow proof set and all mutations, while `--slow`
covers the excluded slow seccomp case.

JSON reports (`allow_nan=False`, with `allow_abbrev=False` CLI parsing, written
atomically on argument-validation errors when `--output` is unambiguous and not
combined with `--watch`, refusing `--output` destinations that alias any proof
evidence input, and marked `passed` only after the target lock releases cleanly)
record `status`, `mode`, `kani_version`, `solver`, `timeout_seconds`,
`requested_slow`, `effective_slow`, `requested_rules`, `skipped_slow`,
`selected_count`, `executed_count`, `exit_code`, `expected_complete`,
`actual_complete`, `errors`, `evidence_sha256` (POSIX-relative SHA-256 hashes
of the four production inputs, `src/**/*.rs`, `Cargo.toml`, `Cargo.lock`,
`rules.json`, `build.rs`, and `run.py`, verified unchanged before and after the
run), and `results` (in mutation mode: `{selected_mutations,
attempted_mutations, executed_mutations, baseline, mutations, mutation_details,
errors}`). These hashes identify the inputs behind a run; they are not an
approval of changed assumptions or a proof of runtime stack, allocator,
interrupt or SMP behavior. The hosted `heap_owner_state_machine` regression
complements the allocation-failure proofs with production ledger
reserve/resize/refusal/commit/absorb/abort/close transitions, including teardown
conservation. It remains a component test, not a guest syscall test.
