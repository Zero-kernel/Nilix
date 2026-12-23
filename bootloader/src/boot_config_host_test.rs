//! Standalone host test harness for pure-Rust UEFI bootloader modules
//! (`boot_config` + `sha256`). Executed by `scripts/tools/hosted_subcrate_tests.sh`.

extern crate alloc;

#[allow(dead_code)]
mod boot_config;
#[allow(dead_code)]
mod sha256;
