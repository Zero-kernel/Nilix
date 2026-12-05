#![no_main]
use libfuzzer_sys::fuzz_target;
fuzz_target!(|input: (u32, u32)| {
    nilix_fuzz::stateful::futex_word(input.0, input.1);
});
