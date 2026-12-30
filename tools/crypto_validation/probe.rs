use crypto::sha256::{with_sha_ni_batch_irqs_disabled, Sha256, ShaNiScratch, SwHmacBatchScratch};
use std::io::{self, BufRead};
use std::time::Instant;

fn expected_sha_ni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn unhex(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn prepare_hmac_inputs(key: &[u8], data: &[u8]) -> ([u32; 8], [u32; 8], Vec<u8>) {
    // RFC 2104 key normalization and padding. Python hmac supplies the oracle.
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = block;
    let mut opad = block;
    for byte in &mut ipad {
        *byte ^= 0x36;
    }
    for byte in &mut opad {
        *byte ^= 0x5c;
    }
    let mut inner = [0u32; 8];
    let mut outer = [0u32; 8];
    Sha256::compute_block_midstate(&ipad, &mut inner);
    Sha256::compute_block_midstate(&opad, &mut outer);
    let len = (data.len() + 9 + 63) & !63;
    let mut padded = vec![0u8; len];
    padded[..data.len()].copy_from_slice(data);
    padded[data.len()] = 0x80;
    padded[len - 8..].copy_from_slice(&(((64 + data.len()) as u64) * 8).to_be_bytes());
    (inner, outer, padded)
}

fn check_hmac(key: &[u8], data: &[u8]) -> ([u8; 32], bool) {
    let (inner, outer, padded) = prepare_hmac_inputs(key, data);
    let expected = Sha256::hmac_from_midstates(&inner, &outer, data);
    let mut scratch = ShaNiScratch::uninit();
    let mut sw = SwHmacBatchScratch::new();
    let (fallback, used) = Sha256::hmac_from_midstates_padded_with_session_sw_batch(
        &inner,
        &outer,
        &padded,
        None,
        &mut scratch,
        &mut sw,
    );
    assert!(!used);
    assert_eq!(expected, fallback);
    // SAFETY: Hosted callback only invokes in-memory HMAC, matching the production
    // crypto unit-test contract. No interrupt/scheduler/CR0 operations occur here.
    let (batched, used) = unsafe {
        with_sha_ni_batch_irqs_disabled(|token| {
            Sha256::hmac_from_midstates_padded_with_session_sw_batch(
                &inner,
                &outer,
                &padded,
                token,
                &mut scratch,
                &mut sw,
            )
        })
    };
    if used {
        ShaNiScratch::scrub(&mut scratch);
    }
    assert_eq!(expected, batched);
    assert_eq!(used, expected_sha_ni());
    (expected, used)
}

fn check_hmac_batch(items: &[(Vec<u8>, Vec<u8>)]) -> (Vec<[u8; 32]>, usize) {
    assert!(
        items.len() >= 12,
        "hmac_batch requires at least twelve messages to exercise scratch reuse"
    );
    let prepared: Vec<_> = items
        .iter()
        .map(|(k, d)| {
            let (inner, outer, padded) = prepare_hmac_inputs(k, d);
            let expected = Sha256::hmac_from_midstates(&inner, &outer, d);
            (inner, outer, padded, expected)
        })
        .collect();

    // Reuse one SwHmacBatchScratch across all distinct messages/keys in the batch.
    let mut scratch = ShaNiScratch::uninit();
    let mut sw = SwHmacBatchScratch::new();
    for (inner, outer, padded, expected) in &prepared {
        let (fallback, used) = Sha256::hmac_from_midstates_padded_with_session_sw_batch(
            inner,
            outer,
            padded,
            None,
            &mut scratch,
            &mut sw,
        );
        assert!(!used);
        assert_eq!(fallback, *expected);
    }

    // Preallocate outputs and evaluate CPU feature expectations before entering
    // the nonblocking unsafe batch scope so no heap allocation occurs inside it.
    let expect_hw = expected_sha_ni();
    let mut outputs = vec![[0u8; 32]; prepared.len()];
    let mut used_flags = vec![false; prepared.len()];
    let mut scratch = ShaNiScratch::uninit();
    let mut sw = SwHmacBatchScratch::new();
    // SAFETY: Hosted callback performs only prepared in-memory HMAC operations
    // and bounded writes into preallocated slices (no allocation/blocking/CR0 ops).
    unsafe {
        with_sha_ni_batch_irqs_disabled(|token| {
            for (index, (inner, outer, padded, _)) in prepared.iter().enumerate() {
                let (digest, used) = Sha256::hmac_from_midstates_padded_with_session_sw_batch(
                    inner,
                    outer,
                    padded,
                    token,
                    &mut scratch,
                    &mut sw,
                );
                outputs[index] = digest;
                used_flags[index] = used;
            }
        });
    }
    let hw_count: usize = used_flags.iter().map(|&u| usize::from(u)).sum();
    if hw_count > 0 {
        ShaNiScratch::scrub(&mut scratch);
    }
    for (index, (_, _, _, expected)) in prepared.iter().enumerate() {
        assert_eq!(used_flags[index], expect_hw);
        assert_eq!(outputs[index], *expected);
    }
    (outputs, hw_count)
}

fn streaming_hw_eligible(total_len: usize, chunk: usize) -> bool {
    let mut remaining = total_len;
    let mut buf_len = 0usize;
    while remaining > 0 {
        let mut part = remaining.min(chunk);
        remaining -= part;
        if buf_len != 0 {
            let take = (64 - buf_len).min(part);
            buf_len += take;
            part -= take;
            if buf_len == 64 {
                buf_len = 0;
            }
        }
        let full_len = part & !63;
        if full_len >= 128 {
            return true;
        }
        buf_len += part - full_len;
    }
    false
}

fn print_digest(digest: [u8; 32]) {
    for byte in digest {
        print!("{byte:02x}");
    }
    println!();
}

fn main() {
    let mut sha_cases = 0usize;
    let mut sha_hw_cases = 0usize;
    let mut sha_hw_eligible_cases = 0usize;
    let mut hmac_cases = 0usize;
    let mut hmac_hw_cases = 0usize;
    let mut batch_sessions = 0usize;
    let mut batch_hmac_cases = 0usize;
    let mut batch_hmac_hw_cases = 0usize;

    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let first = fields.next().unwrap();
        if first == "hmac" {
            let key = unhex(fields.next().unwrap());
            let data = unhex(fields.next().unwrap());
            assert!(fields.next().is_none());
            let (digest, used) = check_hmac(&key, &data);
            hmac_cases += 1;
            hmac_hw_cases += usize::from(used);
            print_digest(digest);
            continue;
        }
        if first == "hmac_batch" {
            let rest = line.strip_prefix("hmac_batch ").unwrap();
            let items: Vec<(Vec<u8>, Vec<u8>)> = rest
                .split('|')
                .map(|entry| {
                    let mut parts = entry.split_whitespace();
                    let key = unhex(parts.next().unwrap());
                    let data = unhex(parts.next().unwrap());
                    assert!(parts.next().is_none());
                    (key, data)
                })
                .collect();
            let (digests, hw) = check_hmac_batch(&items);
            batch_sessions += 1;
            batch_hmac_cases += digests.len();
            batch_hmac_hw_cases += hw;
            for digest in digests {
                print_digest(digest);
            }
            continue;
        }
        let chunk: usize = first.parse().unwrap();
        let hex = fields.next().unwrap_or("");
        assert!(fields.next().is_none());
        assert!(chunk > 0 && hex.len() % 2 == 0);
        let bytes = unhex(if hex.is_empty() { "-" } else { hex });
        let mut h = Sha256::new();
        let mut case_used_hw = false;
        for part in bytes.chunks(chunk) {
            if h.update_report_hw(part) {
                case_used_hw = true;
            }
        }
        let eligible = streaming_hw_eligible(bytes.len(), chunk);
        assert_eq!(case_used_hw, expected_sha_ni() && eligible);
        sha_cases += 1;
        sha_hw_eligible_cases += usize::from(eligible);
        sha_hw_cases += usize::from(case_used_hw);
        print_digest(h.finalize());
    }
    eprintln!("SHA256 {sha_cases} {sha_hw_cases} {sha_hw_eligible_cases}");
    eprintln!(
        "HMAC {hmac_cases} {hmac_hw_cases} {batch_sessions} {batch_hmac_cases} {batch_hmac_hw_cases}"
    );
    if std::env::var_os("NILIX_CRYPTO_BENCH").is_some() {
        for size in [0, 16, 55, 56, 64, 128, 1024, 16384] {
            let data = vec![0x5a; size];
            let count = 1000;
            let mut samples = Vec::new();
            for _ in 0..9 {
                let start = Instant::now();
                for _ in 0..count {
                    std::hint::black_box(Sha256::digest(std::hint::black_box(&data)));
                }
                samples.push(start.elapsed().as_nanos() / count);
            }
            samples.sort();
            let joined = samples
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(",");
            eprintln!("BENCH {size} {} {joined}", samples[4]);
        }
    }
}
