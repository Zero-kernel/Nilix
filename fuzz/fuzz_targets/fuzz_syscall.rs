#![no_main]
use libfuzzer_sys::fuzz_target;
fuzz_target!(|input: (u64, u64)| {
    nilix_fuzz::stateful::syscall_address(input.0, input.1);
});
