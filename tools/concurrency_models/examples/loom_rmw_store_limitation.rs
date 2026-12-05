//! Diagnostic, intentionally outside the passing production model suite.
//! Reproduces an impossible final value with only standard atomic operations;
//! see README and upstream tokio-rs/loom#254 and #389 before interpreting it
//! as a production kernel defect. Do not "fix" kernel orderings to silence it.
use loom::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
fn main() {
    loom::model(|| {
        let cell = Arc::new(AtomicU8::new(1));
        let c = cell.clone();
        let a = loom::thread::spawn(move || c.store(2, Ordering::Release));
        let c = cell.clone();
        let b = loom::thread::spawn(move || {
            let _ = c.compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire);
        });
        a.join().unwrap();
        b.join().unwrap();
        assert_eq!(cell.load(Ordering::Acquire), 2);
    });
}
