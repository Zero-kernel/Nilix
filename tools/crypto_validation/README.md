# Hosted crypto validation

Run `python3 scripts/tools/crypto_validation.py --output target/ci/crypto.json`
with the repository Rust toolchain available. The tools CI group requires this
check. It compiles the production `kernel/crypto/lib.rs`, compares 486 streaming
results to Python's independent SHA-256 implementation (fixed seed, padding,
block and 4 KiB boundaries), and rejects missing or mismatched output.

The report records CPU, compiler, flags and nine timing batches per message
size. Median nanoseconds per digest are evidence, not a cross-host regression
threshold. SHA-NI dispatch remains the production dispatch; the existing crypto
unit test with `NILIX_REQUIRE_SHA_NI=1` is the hardware-execution witness.
This probe does not establish constant time, bare-metal SIMD
state preservation or end-to-end application speedup. A pinned performance
runner is needed before enforcing percentage regression limits.

HMAC adds 623 independent `hmac.new(..., hashlib.sha256)` cases, including
empty/short/64-byte/over-block keys and the 247/248-byte fast-path cutoff.
Each case compares production dispatch, explicitly selected software batch
fallback, and the detected hardware batch against the external oracle. The
report records how many cases actually used SHA-NI; capable x86-64 hosts must
execute it. Software-only hosts remain valid and are reported as such.
The timing section currently measures SHA-256 only, not HMAC or end-to-end
kernel performance. These checks change neither crypto algorithms nor security
parameters and do not replace constant-time review or guest register tests.
