use crypto::sha256::{with_sha_ni_batch_irqs_disabled, Sha256, ShaNiScratch, SwHmacBatchScratch};
use std::io::{self, BufRead};
use std::time::Instant;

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

fn check_hmac(key: &[u8], data: &[u8]) -> ([u8; 32], bool) {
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
    let expected = Sha256::hmac_from_midstates(&inner, &outer, data);
    let len = (data.len() + 9 + 63) & !63;
    let mut padded = vec![0u8; len];
    padded[..data.len()].copy_from_slice(data);
    padded[data.len()] = 0x80;
    padded[len - 8..].copy_from_slice(&(((64 + data.len()) as u64) * 8).to_be_bytes());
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
    assert_eq!(
        used,
        std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse4.1")
    );
    (expected, used)
}

fn main() {
    let mut hmac_cases = 0;
    let mut hardware_cases = 0;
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
            hardware_cases += usize::from(used);
            for byte in digest {
                print!("{byte:02x}");
            }
            println!();
            continue;
        }
        let chunk: usize = first.parse().unwrap();
        let hex = fields.next().unwrap_or("");
        assert!(chunk > 0 && hex.len() % 2 == 0);
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let mut h = Sha256::new();
        for part in bytes.chunks(chunk) {
            h.update(part);
        }
        for byte in h.finalize() {
            print!("{byte:02x}");
        }
        println!();
    }
    eprintln!("HMAC {hmac_cases} {hardware_cases}");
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
            eprintln!("BENCH {size} {}", samples[4]);
        }
    }
}
