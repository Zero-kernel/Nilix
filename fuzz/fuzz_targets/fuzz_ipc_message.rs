#![no_main]
use libfuzzer_sys::fuzz_target;
fuzz_target!(|data: &[u8]| {
    nilix_fuzz::stateful::heap_owner_sequence(data);
    nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), data);
});
