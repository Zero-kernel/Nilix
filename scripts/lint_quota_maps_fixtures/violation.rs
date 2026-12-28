// Planted violation fixture for `make lint-quota-maps-selftest`.
// Must trigger EXACTLY 7 hits across all four violation categories.

struct BadTable {
    uid_counts: AdmittedMap<u32, usize>,
    by_uid: BTreeMap<u32, u64>,
    ns_counts: AdmittedMap<u64, usize>,
}

struct UidCounterTable {
    counts: AdmittedMap<u32, u16>,
}

fn resolve_process_host_euid() -> u32 {
    0
}

fn current_caller_host_uid() -> u32 {
    0
}
