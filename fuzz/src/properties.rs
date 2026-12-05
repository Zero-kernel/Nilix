//! Semantic oracles shared by PR regression tests and nightly libFuzzer.
//! These call production helpers, not mock_kernel or mm::test_harness.

pub fn check_path(path: &str) {
    // split_path preserves raw components; it does not normalize dot segments.
    let trimmed = path.trim_end_matches('/');
    let expected_split = if trimmed.is_empty() {
        Err(vfs::FsError::Invalid)
    } else {
        let mut parts = trimmed.rsplitn(2, '/');
        let name = parts.next().unwrap();
        let parent = parts.next().filter(|p| !p.is_empty()).unwrap_or("/");
        Ok((parent.to_owned(), name))
    };
    assert_eq!(vfs::split_path(path), expected_split, "split {path:?}");
    // Independent prefix-rewrite reference: do not call the production helper.
    let mut expected = String::from("/");
    let mut escaped = false;
    for part in path.split('/') {
        match part {
            "" | "." => (),
            ".." => {
                if expected == "/" {
                    escaped = true;
                    break;
                }
                expected.truncate(expected.rfind('/').unwrap().max(1));
            }
            name => {
                if expected != "/" {
                    expected.push('/');
                }
                expected.push_str(name);
            }
        }
    }
    let actual = vfs::normalize_path(path);
    if escaped {
        assert_eq!(actual, Err(vfs::FsError::PermDenied), "{path:?}");
        return;
    }
    let normalized = actual.expect("bounded host input must normalize");
    assert_eq!(normalized, expected, "{path:?}");
    assert_eq!(vfs::normalize_path(&normalized).unwrap(), normalized);
    if normalized == "/" {
        assert_eq!(vfs::split_path(&normalized), Err(vfs::FsError::Invalid));
    } else {
        let (parent, name) = vfs::split_path(&normalized).unwrap();
        assert!(!name.is_empty() && !name.contains('/'));
        let joined = format!("{}/{name}", parent.trim_end_matches('/'));
        assert_eq!(joined, normalized);
    }
}

pub fn check_physical_range(start: u64, len: u64, bits: u8) {
    // u128 half-open arithmetic is independent of production's checked u64
    // inclusive-end implementation. Include invalid widths and overflow inputs.
    let expected =
        if (1..=52).contains(&bits) && len != 0 && (start as u128 + len as u128) <= (1u128 << bits)
        {
            Some(start)
        } else {
            None
        };
    assert_eq!(
        mm::page_table::validate_physical_range_for_test(start, len, bits),
        expected,
        "start={start:#x} len={len:#x} bits={bits}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }
    #[test]
    fn path_properties_regression() {
        for seed in [1, 7, 0x5eed, 0xdeadbeef] {
            let mut rng = seed;
            for _ in 0..4096 {
                let mut path = String::new();
                for _ in 0..(next(&mut rng) % 64) {
                    let parts = ["", ".", "..", "文件", "café", "a", "🦀", "...", "a\0b"];
                    path.push_str(parts[next(&mut rng) as usize % parts.len()]);
                    path.push('/');
                }
                check_path(&path);
            }
        }
        for path in ["", "a", "../a", "a/../../b", "/文件/../café", "/a//./b/"] {
            check_path(path);
        }
    }
    #[test]
    fn physical_range_properties_regression() {
        for bits in 0..=64 {
            let limit = 1u64.checked_shl(bits as u32).unwrap_or(0);
            for start in [0, 1, limit.saturating_sub(1), limit, u64::MAX] {
                for len in [0, 1, 4096, limit, u64::MAX] {
                    check_physical_range(start, len, bits);
                }
            }
        }
        let mut rng = 0x5eed;
        for _ in 0..20_000 {
            let start = next(&mut rng);
            let len = next(&mut rng);
            let bits = (next(&mut rng) % 65) as u8;
            check_physical_range(start, len, bits);
            check_physical_range(start & 0xfffff, len & 0xfff, bits);
        }
    }
}
