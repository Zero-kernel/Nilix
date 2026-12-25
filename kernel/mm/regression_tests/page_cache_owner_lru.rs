//! Regression tests for per-owner page-cache LRU tracking, reparenting
//! atomicity, 64-bit owner ID preservation, and bounded Bloom fallback.

use super::*;
use core::sync::atomic::{AtomicU64, Ordering};

static LAST_UNCHARGED_OWNER: AtomicU64 = AtomicU64::new(0);
static LAST_UNCHARGED_BYTES: AtomicU64 = AtomicU64::new(0);

fn noop_uncharge(_owner: u64, _bytes: u64) {}

fn record_last_uncharge(owner: u64, bytes: u64) {
    LAST_UNCHARGED_OWNER.store(owner, Ordering::Release);
    LAST_UNCHARGED_BYTES.fetch_add(bytes, Ordering::AcqRel);
}

#[test]
fn high_bit_64bit_owner_ids_preserve_exact_identity_and_uncharge() {
    const LOW_OWNER: u64 = 7;
    const HIGH_BIT_62_OWNER: u64 = (1u64 << 62) | 7;
    const HIGH_BIT_63_OWNER: u64 = (1u64 << 63) | 7;

    let cache = GlobalPageCache::new_with_explicit_cap(256);
    LAST_UNCHARGED_OWNER.store(0, Ordering::Release);
    LAST_UNCHARGED_BYTES.store(0, Ordering::Release);

    let p_low = find_or_create_page_in(
        &cache,
        0xE100,
        0,
        LOW_OWNER,
        |_, _| true,
        noop_uncharge,
        || Some(0x10_0001),
    )
    .expect("insert low owner");
    assert_eq!(p_low.owner_cgroup_id(), LOW_OWNER);
    p_low.set_state(PageState::Uptodate);
    drop(p_low);

    let p62 = find_or_create_page_in(
        &cache,
        0xE100,
        1,
        HIGH_BIT_62_OWNER,
        |_, _| true,
        noop_uncharge,
        || Some(0x10_0002),
    )
    .expect("insert bit-62 owner");
    assert_eq!(p62.owner_cgroup_id(), HIGH_BIT_62_OWNER);
    p62.set_state(PageState::Uptodate);
    drop(p62);

    let p63 = find_or_create_page_in(
        &cache,
        0xE100,
        2,
        HIGH_BIT_63_OWNER,
        |_, _| true,
        record_last_uncharge,
        || Some(0x10_0003),
    )
    .expect("insert bit-63 owner");
    assert_eq!(p63.owner_cgroup_id(), HIGH_BIT_63_OWNER);
    p63.set_state(PageState::Uptodate);
    drop(p63);

    // Distinct 64-bit IDs must never alias in resident counts.
    assert_eq!(cache.owner_resident_pages(LOW_OWNER), Some(1));
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_62_OWNER), Some(1));
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_63_OWNER), Some(1));

    // Evicting bit-63 owner must uncharge the exact full 64-bit owner ID.
    assert_eq!(cache.shrink_owner(HIGH_BIT_63_OWNER, 1), 1);
    assert_eq!(
        LAST_UNCHARGED_OWNER.load(Ordering::Acquire),
        HIGH_BIT_63_OWNER
    );
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_63_OWNER), Some(0));
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_62_OWNER), Some(1));
    assert_eq!(cache.owner_resident_pages(LOW_OWNER), Some(1));

    // Reparenting bit-62 owner -> bit-63 owner preserves full 64-bit IDs.
    let moved = cache.reparent_cgroup(HIGH_BIT_62_OWNER, HIGH_BIT_63_OWNER, |from, to, _| {
        assert_eq!(from, HIGH_BIT_62_OWNER);
        assert_eq!(to, HIGH_BIT_63_OWNER);
    });
    assert_eq!(moved, PAGE_CACHE_CGROUP_CHARGE_BYTES);
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_62_OWNER), Some(0));
    assert_eq!(cache.owner_resident_pages(HIGH_BIT_63_OWNER), Some(1));
}

#[test]
fn reparent_cgroup_transfers_counts_atomically_across_inline_and_overflow() {
    const OWNER_A: u64 = 12;
    const OWNER_B: u64 = 10_001;
    const OWNER_C: u64 = 10_002;

    let cache = GlobalPageCache::new_with_explicit_cap(256);
    for idx in 0..8u64 {
        let p = find_or_create_page_in(
            &cache,
            0xE200,
            idx,
            OWNER_A,
            |_, _| true,
            noop_uncharge,
            || Some(0x20_0000 + idx),
        )
        .expect("insert A page");
        p.set_state(PageState::Uptodate);
        drop(p);
    }
    assert_eq!(cache.owner_resident_pages(OWNER_A), Some(8));
    assert_eq!(cache.owner_resident_pages(OWNER_B), Some(0));

    let moved_ab = cache.reparent_cgroup(OWNER_A, OWNER_B, |_, _, _| {});
    assert_eq!(moved_ab, 8 * PAGE_CACHE_CGROUP_CHARGE_BYTES);
    assert_eq!(cache.owner_resident_pages(OWNER_A), Some(0));
    assert_eq!(cache.owner_resident_pages(OWNER_B), Some(8));

    let moved_bc = cache.reparent_cgroup(OWNER_B, OWNER_C, |_, _, _| {});
    assert_eq!(moved_bc, 8 * PAGE_CACHE_CGROUP_CHARGE_BYTES);
    assert_eq!(cache.owner_resident_pages(OWNER_B), Some(0));
    assert_eq!(cache.owner_resident_pages(OWNER_C), Some(8));
    assert_eq!(cache.shrink_owner(OWNER_C, 8), 8);
    assert_eq!(cache.owner_resident_pages(OWNER_C), Some(0));
}

#[test]
fn bloom_positive_zero_resident_owner_respects_per_call_scan_budget() {
    // Use a cache larger than OWNER_SHRINK_SCAN_BUDGET (1024) filled with
    // foreign pages so any unbounded fallback sweep would exceed 1,024 scans.
    let cache = GlobalPageCache::new_with_explicit_cap(2500);
    for idx in 0..2000u64 {
        let p = find_or_create_page_in(
            &cache,
            0xE300,
            idx,
            1,
            |_, _| true,
            noop_uncharge,
            || Some(0x30_0000 + idx),
        )
        .expect("insert foreign page");
        p.set_state(PageState::Uptodate);
        drop(p);
    }

    // Spill enough distinct overflow owners to activate the Bloom filter, then
    // pick a Bloom-matching owner with zero resident pages (or force its probes).
    let mut spilled = alloc::vec::Vec::new();
    let total_to_spill = cache.owner_lru.max_single_overflow_entries + 96;
    for i in 0..total_to_spill {
        let owner = 20_000 + i as u64;
        let kind = cache.owner_lru.record_spilled_overflow_owner(owner);
        spilled.push((owner, kind));
    }
    assert!(
        cache
            .owner_lru
            .overflow_untracked_bloom_pages
            .load(Ordering::Acquire)
            > 0,
        "expected Bloom filter to activate after exceeding exact spill slots"
    );

    // Query a Bloom-tracked owner that holds zero pages in `cache.lru`:
    // `shrink_owner_with_outcome` must stay strictly within OWNER_SHRINK_SCAN_BUDGET.
    let bloom_owner = spilled
        .iter()
        .rev()
        .find(|(_, k)| *k == OwnerTrackKind::UntrackedBloom)
        .map(|(o, _)| *o)
        .expect("at least one Bloom-spilled owner");
    assert_eq!(cache.owner_resident_pages(bloom_owner), None);
    let out = cache.shrink_owner_with_outcome(bloom_owner, 1);
    assert_eq!(out.reclaimed, 0);
    assert!(
        out.scanned <= OWNER_SHRINK_SCAN_BUDGET,
        "Bloom fallback scan must stay within OWNER_SHRINK_SCAN_BUDGET ({}), scanned {}",
        OWNER_SHRINK_SCAN_BUDGET,
        out.scanned
    );

    // Directly exercise the admission helper (`shrink_owner_for_admission_pass`)
    // across bounded passes until exhaustion and assert EVERY pass obeys the
    // 1,024-node scan budget and reports Bloom fallback membership.
    let mut local_cursors = OwnerLruCursors::reset();
    let mut passes = 0usize;
    loop {
        let (pass_out, used_bloom) =
            cache.shrink_owner_for_admission_pass(bloom_owner, 1, &mut local_cursors);
        assert!(
            used_bloom,
            "Bloom-spilled owner must report used_bloom=true"
        );
        assert_eq!(pass_out.reclaimed, 0);
        assert!(
            pass_out.scanned <= OWNER_SHRINK_SCAN_BUDGET,
            "admission Bloom pass {passes} exceeded OWNER_SHRINK_SCAN_BUDGET ({}), scanned {}",
            OWNER_SHRINK_SCAN_BUDGET,
            pass_out.scanned
        );
        passes += 1;
        if pass_out.exhausted {
            break;
        }
        assert!(passes < 16, "local-cursor Bloom sweep must converge");
    }
    assert!(
        passes >= 2,
        "2,000-page cache must take >= 2 bounded passes of {OWNER_SHRINK_SCAN_BUDGET}, saw {passes}"
    );

    // Admission reclaim (`charge_owner_or_reclaim`) on a Bloom-positive owner
    // with zero resident pages must terminate cleanly via bounded passes without
    // evicting any foreign page.
    let denied = find_or_create_page_in(
        &cache,
        0xE301,
        0,
        bloom_owner,
        |_, _| false,
        noop_uncharge,
        || Some(0x31_0000),
    );
    assert!(denied.is_none());
    assert_eq!(cache.owner_resident_pages(1), Some(2000));

    for (owner, kind) in spilled {
        cache.owner_lru.on_remove(owner, kind);
    }
}
