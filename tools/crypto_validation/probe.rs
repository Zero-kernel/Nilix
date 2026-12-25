use crypto::sha256::Sha256;
use std::io::{self, BufRead};
use std::time::Instant;

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let chunk: usize = fields.next().unwrap().parse().unwrap();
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
