//! Compile-time test coverage enforcement
//!
//! These tests run during `cargo test` to enforce minimum test coverage
//! and detect stale placeholder tests.

#[path = "../test_metadata.rs"]
mod test_metadata;

#[cfg(test)]
mod test_coverage_tests {
    use super::test_metadata::*;
    use std::path::Path;

    /// Enforce minimum P0 coverage per category
    #[test]
    fn enforce_minimum_p0_coverage() {
        let test_files = scan_test_files(Path::new("."));
        let metadata = parse_test_metadata(&test_files);

        // Keep this integration oracle tied to the same source-discovery
        // count emitted by kernel/build.rs.  A path/configuration regression
        // that makes the scanner see zero (or only a subset) must fail rather
        // than silently passing the category minimums.
        let discovered = metadata.len();
        assert!(discovered > 0, "no RuntimeTest implementations discovered");
        if let Some(expected) = option_env!("NILIX_TEST_TOTAL") {
            let expected = expected
                .parse::<usize>()
                .expect("kernel build script emitted an invalid test count");
            assert_eq!(
                discovered, expected,
                "host coverage scanner disagrees with build-time RuntimeTest discovery"
            );
        }

        if let Some(expected) = option_env!("NILIX_TEST_IMPLEMENTED") {
            assert_eq!(
                metadata
                    .iter()
                    .filter(|m| m.status == Status::Implemented)
                    .count()
                    .to_string(),
                expected
            );
        }
        if let Some(expected) = option_env!("NILIX_TEST_PLACEHOLDERS") {
            assert_eq!(
                metadata
                    .iter()
                    .filter(|m| !matches!(m.status, Status::Implemented | Status::Skipped))
                    .count()
                    .to_string(),
                expected
            );
        }

        // A surplus of other P0 tests must not hide a stub, even when
        // running this gate alone with a test-name filter.
        let mut failures = Vec::new();
        for m in &metadata {
            if matches!(m.status, Status::Unknown | Status::DeferredOnly) {
                failures.push(format!(
                    "{} at {}:{} is {:?}",
                    m.name,
                    m.file.display(),
                    m.line,
                    m.status
                ));
            }
        }
        for category in P0_CATEGORIES {
            let p0_count = metadata
                .iter()
                .filter(|m| m.category.eq_ignore_ascii_case(category) && m.implemented_p0())
                .count();
            if p0_count < MIN_P0 {
                failures.push(format!("{category} has only {p0_count} implemented P0 tests (minimum {MIN_P0} required)"));
            }
        }

        if !failures.is_empty() {
            panic!("P0 coverage below minimum:\n{}", failures.join("\n"));
        }
    }

    /// Detect stale placeholder tests (>8 weeks without implementation)
    #[test]
    fn detect_stale_placeholders() {
        let test_files = scan_test_files(Path::new("."));
        let metadata = parse_test_metadata(&test_files);

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let mut failures = Vec::new();
        for meta in metadata {
            let Some(problem) = placeholder_problem(&meta, now) else {
                continue;
            };
            let message = format!(
                "{} ({}:{}): {problem}",
                meta.name,
                meta.file.display(),
                meta.line
            );
            if meta.status != Status::Placeholder
                || matches!(meta.priority.as_str(), "P0" | "P1")
                || meta
                    .placeholder_date
                    .as_deref()
                    .and_then(parse_date)
                    .is_none()
            {
                failures.push(message);
            } else {
                eprintln!("Warning: {message}");
            }
        }
        assert!(
            failures.is_empty(),
            "Invalid runtime tests or stale P0/P1 placeholders:\n{}",
            failures.join("\n")
        );
    }

    /// Verify test naming convention: test_{round}_{id}_{description}
    #[test]
    fn verify_test_naming_convention() {
        let test_files = scan_test_files(Path::new("."));
        let metadata = parse_test_metadata(&test_files);

        let mut violations = Vec::new();

        for meta in metadata {
            let name = &meta.name;

            // Check for regression tests (r172_01_...) format
            if name.starts_with('r') && name.len() > 4 {
                let parts: Vec<&str> = name.split('_').collect();
                if parts.len() < 3 {
                    violations.push(format!(
                        "{} doesn't follow convention: r###_##_description",
                        name
                    ));
                }
            }
        }

        if !violations.is_empty() {
            println!(
                "Warning: {} naming convention violations:",
                violations.len()
            );
            for v in &violations {
                println!("  - {}", v);
            }
            // Don't fail the build for naming violations
        }
    }

    fn parse_one(source: &str) -> TestMetadata {
        let mut tests = parse_source(Path::new("regression_tests.rs"), source);
        assert_eq!(tests.len(), 1);
        tests.pop().unwrap()
    }

    #[test]
    fn missing_status_never_counts_as_implemented() {
        let meta = parse_one(
            r#"
            /// Status: Implemented
            struct Unrelated;
            struct Subject;
            impl RuntimeTest for Subject {
                fn run(&self) -> TestResult { TestResult::Pass }
            }
        "#,
        );
        assert_eq!(meta.status, Status::Unknown);
        assert!(!meta.implemented_p0());
        assert!(placeholder_problem(&meta, 0).is_some());
    }

    #[test]
    fn associates_struct_docs_across_attributes_and_prefers_impl_fields() {
        let meta = parse_one(
            r#"
            /// Saved registers
            /// Category: Architecture
            /// Status: Implemented
            /// Priority: P1
            #[derive(
                Debug,
            )]

            pub(crate) struct Subject;
            struct Other;

            /// Priority: P0
            #[allow(dead_code)]
            impl RuntimeTest for Subject {
                fn name(&self) -> &'static str { "saved_registers" }
                fn run(&self) -> TestResult {
                    match probe() { Ok(()) => TestResult::Pass, Err(e) => TestResult::Fail(e) }
                }
            }
        "#,
        );
        assert_eq!(meta.runtime_name.as_deref(), Some("saved_registers"));
        assert_eq!(meta.description.as_deref(), Some("Saved registers"));
        assert_eq!(meta.category, "Architecture");
        assert!(meta.implemented_p0());
    }

    #[test]
    fn struct_docs_are_local_to_the_declaring_module() {
        let source = r#"mod one {
            /** Status: Implemented */
            struct Subject;
            impl crate::runtime_tests::RuntimeTest for Subject {
                fn run(&self) -> TestResult { TestResult::Pass }
            }
        }
        mod two {
            struct Subject;
            impl RuntimeTest for Subject {
                fn run(&self) -> TestResult { TestResult::Pass }
            }
        }"#;
        let tests = parse_source(Path::new("regression_tests.rs"), source);
        assert_eq!(tests.len(), 2);
        assert_eq!(tests[0].line, 4);
        assert!(tests[0].implemented_p0());
        assert_eq!(tests[1].line, 10);
        assert_eq!(tests[1].status, Status::Unknown);
    }

    #[test]
    fn deferred_only_ignores_literals_comments_and_other_methods() {
        let meta = parse_one(
            r###"
            /// Status: Implemented
            struct Stub;
            impl RuntimeTest for Stub {
                fn run(&self) -> TestResult {
                    // return TestResult::Pass;
                    /* nested /* } */ TestResult::Pass */
                    let _ = r##"} TestResult::Pass impl RuntimeTest for Fake {"##;
                    if invalid() { return TestResult::Fail("TestResult::Pass".into()); }
                    TestResult::Deferred("still pending".into())
                }
                fn other() -> TestResult { TestResult::Pass }
            }
        "###,
        );
        assert_eq!(meta.status, Status::DeferredOnly);
        assert!(!meta.implemented_p0());
        assert!(placeholder_problem(&meta, 0).is_some());
    }

    #[test]
    fn unreachable_and_discarded_passes_do_not_count() {
        for body in [
            "return TestResult::Deferred(msg); TestResult::Pass",
            "if false { return TestResult::Pass; } TestResult::Deferred(msg)",
            "if (!true) { TestResult::Pass } else { TestResult::Deferred(msg) }",
            "if false && ready() { return TestResult::Pass; } TestResult::Deferred(msg)",
            "if ready() || true { return TestResult::Deferred(msg); } TestResult::Pass",
            "match false { true => TestResult::Pass, _ => TestResult::Deferred(msg) }",
            "match ready { _ if (false) => TestResult::Pass, _ => TestResult::Deferred(msg) }",
            "match ready { _ => TestResult::Deferred(msg), true => TestResult::Pass }",
            "while true { return TestResult::Deferred(msg); } TestResult::Pass",
            "loop { return TestResult::Deferred(msg); } TestResult::Pass",
            "return TestResult::Deferred(msg); /* return */ { TestResult::Pass }",
            "let _ = (TestResult::Pass, '}'); TestResult::Deferred(msg)",
            "let _ = TestResult::Pass; TestResult::Deferred(msg)",
            "let _ = || TestResult::Pass; TestResult::Deferred(msg)",
            "fn other() -> TestResult { TestResult::Pass } TestResult::Deferred(msg)",
            "if ready { return TestResult::Deferred(msg); } else { return TestResult::Fail(msg); } TestResult::Pass",
        ] {
            let meta = parse_one(&format!("/// Status: Implemented\nimpl RuntimeTest for Stub {{ fn run(&self) -> TestResult {{ {body} }} }}"));
            assert_eq!(meta.status, Status::DeferredOnly, "{body}");
        }
    }

    #[test]
    fn impl_status_overrides_struct_and_does_not_bleed_between_tests() {
        let source = r#"
            /** Status: Implemented */
            #[derive(Debug)]
            struct First;
            /// Status: Placeholder
            #[allow(dead_code)]
            impl RuntimeTest for First {
                fn run(&self) -> TestResult { TestResult::Pass }
            }

            /// Category: Memory
            struct Second;
            impl RuntimeTest for Second {
                fn run(&self) -> TestResult { TestResult::Pass }
            }

            /// Status: Implemented
            impl RuntimeTest for Third {
                fn run(&self) -> TestResult { return (TestResult::Pass); }
            }
        "#;
        let tests = parse_source(Path::new("regression_tests.rs"), source);
        assert_eq!(tests.len(), 3);
        assert_eq!(tests[0].status, Status::Placeholder);
        assert_eq!(tests[1].status, Status::Unknown);
        assert_eq!(tests[2].status, Status::Implemented);
    }

    #[test]
    fn conditional_pass_and_dated_placeholder_are_distinct() {
        let source = r#"
            /// TODO: 2025-01-01
            /// Status: Placeholder
            struct Conditional;
            impl RuntimeTest for Conditional {
                fn run(&self) -> TestResult {
                    if ready { return TestResult::Pass; }
                    TestResult::Deferred(msg)
                }
            }
        "#;
        let meta = parse_one(source);
        assert_eq!(meta.status, Status::Placeholder);
        assert!(placeholder_problem(&meta, parse_date("2025-03-01").unwrap()).is_some());
        let implemented = parse_one(&source.replace("Placeholder", "Implemented"));
        assert!(implemented.implemented_p0());
    }
}
