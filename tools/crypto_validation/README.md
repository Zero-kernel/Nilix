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
This probe does not establish constant time, HMAC correctness, bare-metal SIMD
state preservation or end-to-end application speedup. A pinned performance
runner is needed before enforcing percentage regression limits.
