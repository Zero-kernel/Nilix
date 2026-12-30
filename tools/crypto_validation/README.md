# Hosted crypto validation

Run `python3 scripts/tools/crypto_validation.py --output target/ci/crypto.json`
with the repository Rust toolchain available. The tools CI group requires this
check. It compiles the production `kernel/crypto/lib.rs`, compares 486 streaming
results to Python's independent SHA-256 implementation (fixed seed, padding,
block and 4 KiB boundaries), witnesses streaming SHA-NI hardware execution via
`Sha256::update_report_hw()` for eligible multi-block inputs, and rejects
missing or mismatched output against an independent corpus coverage contract.

The report records CPU, compiler, flags, all nine sorted timing samples per
message size (`samples_ns_per_digest`), and their median (`median_ns_per_digest`).
Median nanoseconds per digest are evidence, not a cross-host regression
threshold. SHA-NI dispatch remains the production dispatch; on `x86_64` hosts
with SHA-NI/SSSE3/SSE4.1 both streaming SHA-256 and HMAC batches must execute
hardware acceleration (and the existing crypto unit test with
`NILIX_REQUIRE_SHA_NI=1` remains the unit-test witness). Non-x86 hosts compile
cleanly and execute the software fallback paths, reported as zero hardware
cases. This probe does not establish constant time, bare-metal SIMD state
preservation or end-to-end application speedup. A pinned performance runner is
needed before enforcing percentage regression limits.

HMAC adds 623 independent single-message `hmac.new(..., hashlib.sha256)` cases,
including empty/short/64-byte/over-block keys and the 247/248-byte fast-path
cutoff, plus 24 multi-message reused-scratch batch cases that share one
`SwHmacBatchScratch` and one `ShaNiScratch` across distinct keys and message
lengths before scrubbing. Each case compares production dispatch, explicitly
selected software batch fallback, and the detected hardware batch against the
external oracle. The timing section currently measures SHA-256 only, not HMAC
or end-to-end kernel performance. These checks change neither crypto algorithms
nor security parameters and do not replace constant-time review or guest
register tests.
