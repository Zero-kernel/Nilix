#![no_main]
use libfuzzer_sys::fuzz_target;
fuzz_target!(|data: &[u8]| {
    nilix_fuzz::stateful::scheduler_sequence(data);
});
