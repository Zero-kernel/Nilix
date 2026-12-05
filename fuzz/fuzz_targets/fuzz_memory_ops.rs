#![no_main]

use libfuzzer_sys::fuzz_target;

// Real physical-range admission, NOT an mmap/mprotect emulator. Runtime VM
// operations remain the responsibility of the QEMU syscall executor.
fuzz_target!(|input: (u64, u64, u8)| {
    let (start, len, bits) = input;
    nilix_fuzz::properties::check_physical_range(start, len, bits);
});
