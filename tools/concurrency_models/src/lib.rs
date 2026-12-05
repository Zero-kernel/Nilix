//! Bounded Loom exploration of instrumented production StealHint methods.
#[cfg(test)]
#[allow(dead_code)]
mod production {
    include!(concat!(env!("OUT_DIR"), "/steal_hint.rs"));
}

#[cfg(test)]
mod tests {
    use super::production::{ScanOutcome, StealHint};
    use loom::sync::{Arc, Mutex};
    use loom::thread;

    fn explore(f: impl Fn() + Send + Sync + 'static) {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(2);
        model.check(f);
    }

    #[test]
    fn publication_cannot_be_hidden_by_a_stale_conclusive_scan() {
        explore(|| {
            let hint = Arc::new(StealHint::<2, 2>::new());
            let ready = Arc::new(Mutex::new(false));
            let h = hint.clone();
            let r = ready.clone();
            let publisher = thread::spawn(move || {
                let mut ready = r.lock().unwrap();
                *ready = true;
                h.publish_cpu(0);
            });
            let h = hint.clone();
            let r = ready.clone();
            let scanner = thread::spawn(move || {
                let seq = h.scan_begin(1, 0, false).unwrap();
                let ready = r.lock().unwrap();
                if !*ready {
                    h.scan_end(1, 0, seq, ScanOutcome::Conclusive);
                }
            });
            publisher.join().unwrap();
            scanner.join().unwrap();
            assert!(*ready.lock().unwrap());
            assert!(!hint.would_skip(1, 0), "published ready queue was hidden");
        });
    }

    #[test]
    fn concurrent_publications_are_not_lost() {
        explore(|| {
            let hint = Arc::new(StealHint::<2, 2>::new());
            let h = hint.clone();
            let a = thread::spawn(move || h.publish_cpu(0));
            let h = hint.clone();
            let b = thread::spawn(move || h.publish_cpu(0));
            a.join().unwrap();
            b.join().unwrap();
            assert_eq!(hint.wake_seq(0), 2);
            assert!(!hint.would_skip(1, 0));
        });
    }
}
