#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;

/// Fuzz input for the VFS path helpers.
#[derive(Arbitrary, Debug)]
struct VfsPathFuzzInput {
    /// Primary path string fed to the real normalizer/splitter.
    path: String,
    /// A second path (e.g. a rename destination) for extra coverage.
    second: String,
}

// Shared semantic oracle also runs deterministically on every relevant PR.
fuzz_target!(|input: VfsPathFuzzInput| {
    nilix_fuzz::properties::check_path(&input.path);
    nilix_fuzz::properties::check_path(&input.second);
});
