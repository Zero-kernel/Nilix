#![no_main]
use libfuzzer_sys::fuzz_target;
fuzz_target!(|data: &[u8]| {
    nilix_fuzz::stateful::cgroup_sequence(0, data.first().copied().unwrap_or(0) as u64, data);
});
