//! Shared production resource-accounting workflow for hosted fuzz and guest boot.
//! Owner-local exact accounting avoids unrelated CPU allocations masking leaks.

pub fn heap_owner_sequence(data: &[u8]) -> usize {
    let mut applied = 0;
    use mm::heap_admission::{
        try_reserve_owned, HeapCharge, HeapClass, HeapOwner, HeapReservation,
    };
    // Dedicated replay UID, using the same constructor on host and guest.
    let owner = HeapOwner::try_new_for_uid(0xffff_ff00).unwrap();
    let mut pending: Option<HeapReservation> = None;
    let mut live: Option<HeapCharge> = None;
    let (mut reserved, mut committed) = (0usize, 0usize);
    for op in data.chunks_exact(2).take(256) {
        let size = op[1] as usize;
        match op[0] % 6 {
            0 if pending.is_none() => {
                if let Ok(value) =
                    try_reserve_owned(HeapClass::SocketPayload, size, Some(owner.clone()))
                {
                    applied += 1;
                    pending = Some(value);
                    reserved = size;
                }
            }
            1 => {
                if let Some(value) = pending.as_mut() {
                    // Exercise guaranteed refusal as well as bounded growth/shrink.
                    let requested = if op[1] == 255 { usize::MAX } else { size };
                    applied += 1;
                    let before = owner.snapshot().used_bytes;
                    if value.resize(requested).is_ok() {
                        assert_ne!(requested, usize::MAX);
                        reserved = requested;
                    } else {
                        assert_eq!(owner.snapshot().used_bytes, before);
                    }
                    assert_eq!(value.bytes(), reserved);
                }
            }
            2 if live.is_none() => {
                if let Some(value) = pending.take() {
                    applied += 1;
                    live = Some(value.commit().unwrap());
                    committed = reserved;
                    reserved = 0;
                }
            }
            3 => {
                applied += usize::from(pending.is_some());
                pending = None;
                reserved = 0;
            }
            4 => {
                applied += usize::from(live.is_some());
                live = None;
                committed = 0;
            }
            _ => {
                if let Some(value) = live.as_mut() {
                    if let Some(growth) = pending.take() {
                        applied += 1;
                        value.absorb(growth).unwrap();
                        committed += reserved;
                        reserved = 0;
                    }
                }
            }
        }
        assert_eq!(owner.snapshot().used_bytes, reserved + committed);
        assert_eq!(live.as_ref().map_or(0, |v| v.bytes()), committed);
    }
    drop(pending);
    drop(live);
    assert!(
        owner.is_empty(),
        "workflow teardown must release all retained bytes"
    );
    applied
}

/// Bounded, deterministic replay used by the real guest runtime suite too.
#[allow(dead_code)] // Guest runtime and hosted tests; the libFuzzer build only calls the decoder.
pub fn run_regressions() {
    // Each transition must actually execute; refusals cannot make this vacuous.
    assert_eq!(
        heap_owner_sequence(&[0, 64, 1, 255, 2, 0, 0, 32, 5, 0, 4, 0]),
        6
    );
    assert_eq!(heap_owner_sequence(&[0, 128, 1, 0, 3, 0, 0, 16, 3, 0]), 5);
    for seed in [1u64, 7, 0x5eed, 0xdeadbeef] {
        let mut rng = seed;
        for _ in 0..16 {
            let mut data = [0u8; 512];
            for byte in &mut data {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *byte = rng as u8;
            }
            heap_owner_sequence(&data);
        }
    }
}
