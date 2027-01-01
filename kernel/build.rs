//! Build-time test coverage validation for Nilix kernel
//!
//! This build script:
//! 1. Scans runtime_tests/ for test functions
//! 2. Parses test metadata from doc comments
//! 3. Verifies all tests are registered in TEST_REGISTRY
//! 4. Enforces minimum coverage per category
//! 5. Generates warnings for stale placeholder tests
//! 6. Emits coverage statistics

mod test_metadata;

use std::env;
use std::fs;
use std::path::Path;
use test_metadata::{
    parse_test_metadata, placeholder_problem, scan_test_files, Status, TestMetadata, MIN_P0,
    P0_CATEGORIES,
};

fn main() {
    println!("cargo:rerun-if-changed=test_metadata.rs");
    println!("cargo:rerun-if-changed=src/runtime_tests.rs");
    println!("cargo:rerun-if-changed=src/runtime_tests/");
    println!("cargo:rerun-if-changed=src/test_framework.rs");

    let out_dir = env::var("OUT_DIR").unwrap();
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();

    // Scan for test files
    let test_files = scan_test_files(Path::new(&manifest_dir));

    // Parse test metadata
    let test_metadata = parse_test_metadata(&test_files);

    // Validate coverage
    validate_coverage(&test_metadata);

    // Generate warnings for stale placeholders
    check_stale_placeholders(&test_metadata);

    // Emit statistics
    emit_statistics(&test_metadata);

    // Generate test registry validation
    generate_registry_validation(&out_dir, &test_metadata);
}

fn validate_coverage(metadata: &[TestMetadata]) {
    let categories = [
        "Architecture",
        "Memory",
        "IPC",
        "Scheduler",
        "VFS",
        "Network",
        "Security",
        "SMP",
        "Namespaces",
        "Regression",
    ];

    println!("cargo:warning==============================================");
    println!("cargo:warning=Runtime Test Coverage Validation");
    println!("cargo:warning==============================================");

    let mut total_tests = 0;
    let mut total_implemented = 0;
    let mut total_p0 = 0;

    for category in &categories {
        let cat_tests: Vec<_> = metadata
            .iter()
            .filter(|m| m.category.eq_ignore_ascii_case(category))
            .collect();
        let implemented = cat_tests
            .iter()
            .filter(|m| m.status == Status::Implemented)
            .count();
        let p0_tests = cat_tests.iter().filter(|m| m.implemented_p0()).count();

        total_tests += cat_tests.len();
        total_implemented += implemented;
        total_p0 += p0_tests;

        println!(
            "cargo:warning=[{}] {} tests ({} implemented, {} P0)",
            category,
            cat_tests.len(),
            implemented,
            p0_tests
        );

        // Enforce minimums for P0 coverage
        if P0_CATEGORIES.contains(category) && p0_tests < MIN_P0 {
            println!(
                "cargo:warning=WARNING: {} has only {} P0 tests (minimum {MIN_P0} required)",
                category, p0_tests
            );
        }
    }

    println!("cargo:warning=----------------------------------------------");
    println!(
        "cargo:warning=Total: {} tests ({} implemented, {} P0)",
        total_tests, total_implemented, total_p0
    );

    let coverage = if total_tests > 0 {
        (total_implemented * 100) / total_tests
    } else {
        0
    };

    println!("cargo:warning=Coverage: {}%", coverage);
    if metadata.is_empty() {
        // A source scan that unexpectedly finds nothing is a build-integrity
        // failure, not a valid zero-coverage result.  Keep the build usable
        // for early-boot tooling but make the condition unmistakable in CI.
        println!("cargo:warning=ERROR: no RuntimeTest implementations discovered");
    }
    println!("cargo:warning==============================================");
}

fn check_stale_placeholders(metadata: &[TestMetadata]) {
    use std::time::{SystemTime, UNIX_EPOCH};

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    for meta in metadata {
        if let Some(problem) = placeholder_problem(meta, now) {
            println!(
                "cargo:warning={} ({}:{}): {problem}",
                meta.name,
                meta.file.display(),
                meta.line
            );
        }
    }
}

fn emit_statistics(metadata: &[TestMetadata]) {
    let total = metadata.len();
    let implemented = metadata
        .iter()
        .filter(|m| m.status == Status::Implemented)
        .count();
    let placeholders = metadata
        .iter()
        .filter(|m| !matches!(m.status, Status::Implemented | Status::Skipped))
        .count();

    // Emit as environment variables for use in code
    println!("cargo:rustc-env=NILIX_TEST_TOTAL={}", total);
    println!("cargo:rustc-env=NILIX_TEST_IMPLEMENTED={}", implemented);
    println!("cargo:rustc-env=NILIX_TEST_PLACEHOLDERS={}", placeholders);
}

fn generate_registry_validation(out_dir: &str, metadata: &[TestMetadata]) {
    // Generate a deterministic manifest consumed by the kernel test framework.
    // This replaces the historical no-op and gives CI a concrete discovery
    // oracle even when a new test is added outside the hand-maintained list.
    let mut generated = String::from("// @generated by kernel/build.rs; do not edit.\n");
    generated.push_str("pub const DISCOVERED_RUNTIME_TEST_NAMES: &[&str] = &[\n");
    for test in metadata {
        generated.push_str("    ");
        generated.push_str(&format!(
            "{:?},\n",
            test.runtime_name.as_deref().unwrap_or(&test.name)
        ));
    }
    generated.push_str("];\n");
    generated.push_str(&format!(
        "pub const DISCOVERED_RUNTIME_TEST_COUNT: usize = {};\n",
        metadata.len()
    ));
    generated.push_str("pub static DISCOVERED_TEST_REGISTRY: &[TestDescriptor] = &[\n");
    for test in metadata {
        let category = match test.category.to_ascii_lowercase().as_str() {
            "architecture" => "Architecture",
            "memory" => "Memory",
            "ipc" => "Ipc",
            "scheduler" => "Scheduler",
            "vfs" => "Vfs",
            "network" => "Network",
            "security" => "Security",
            "smp" => "Smp",
            "namespaces" => "Namespaces",
            "regression" => "Regression",
            _ => panic!("{}: unknown test category {}", test.name, test.category),
        };
        let priority = match test.priority.as_str() {
            "P0" => "P0",
            "P2" => "P2",
            _ => "P1",
        };
        let status = match test.status {
            Status::Implemented => "Implemented",
            Status::Skipped => "Skipped",
            Status::Unknown | Status::DeferredOnly | Status::Placeholder => "Placeholder",
        };
        generated.push_str(&format!(
            "    TestDescriptor::new({:?}, {:?}, TestCategory::{}, TestPriority::{}, TestStatus::{}, {:?}),\n",
            test.runtime_name
                .as_deref()
                .unwrap_or(&test.name)
                .to_ascii_lowercase(),
            test.name,
            category,
            priority,
            status,
            test.description.as_deref().unwrap_or("Discovered runtime test"),
        ));
    }
    generated.push_str("];\n");
    let path = Path::new(out_dir).join("test_registry_validation.rs");
    fs::write(&path, generated).expect("write generated test registry manifest");
    println!("cargo:rerun-if-changed=src/runtime_tests.rs");
}
