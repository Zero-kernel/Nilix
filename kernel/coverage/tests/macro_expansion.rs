#![deny(unexpected_cfgs)]

use std::sync::Mutex;

static EDGES: Mutex<Vec<u32>> = Mutex::new(Vec::new());

#[test]
fn exported_record_edge_uses_the_call_site_and_coverage_feature() {
    // Any unqualified location macro in the expansion would resolve here.
    #[allow(unused_macros)]
    macro_rules! file {
        () => {
            compile_error!("shadowed file!")
        };
    }
    #[allow(unused_macros)]
    macro_rules! line {
        () => {
            compile_error!("shadowed line!")
        };
    }
    #[allow(unused_macros)]
    macro_rules! column {
        () => {
            compile_error!("shadowed column!")
        };
    }

    coverage::init_coverage(|edge| EDGES.lock().unwrap().push(edge));
    // Keep both calls on one line to pin column differentiation.
    let ((), ()) = (coverage::record_edge!(), coverage::record_edge!());

    let edges = EDGES.lock().unwrap();
    if cfg!(feature = "kcov") {
        assert_eq!(edges.len(), 2);
        assert_ne!(edges[0], edges[1]);
    } else {
        assert!(edges.is_empty());
    }
}
