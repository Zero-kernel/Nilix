// Clean pass fixture for `make lint-quota-maps-selftest`.
// Must produce EXACTLY 0 hits.

use mm::resource_ledger::{QuotaPolicy, ResourceClass, ResourceLedger};

static GOOD_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::EpollInstance, HeapClass::SocketObject);

// Comments mentioning uid_counts: AdmittedMap<u32, usize> must be ignored.
// fn resolve_process_host_euid() in comments must be ignored.

struct NonQuotaIndex {
    // lint-quota-maps: allow (maps device minor ID to port index, not a resource quota)
    minor_to_port: AdmittedMap<u32, usize>,
}

struct GoodQuotaTable {
    entries: AdmittedMap<u64, Arc<Obj>>,
    ledger: &'static ResourceLedger,
}
