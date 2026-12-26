// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for per-CPU LRU pagevec linearizability, coalescing,
//! nonblocking remote conflict resolution, and shard scan budgeting (PR #648 / #455).

extern crate std;

use super::tests::GLOBAL_LRU_TEST_LOCK;
use super::*;
use core::sync::atomic::{AtomicBool, Ordering};

#[test]
fn remove_then_add_coalescing_resets_stale_active_and_preserves_mru_order() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS_A: u64 = 0x60_0000_0000;
    const PHYS_B: u64 = 0x60_0000_1000;

    // Track `PHYS_A` and promote it to Active + referenced in the committed shard.
    lru_anon_account_add_sync(PHYS_A, false, false, 1);
    assert!(lru_mark_accessed_sync(PHYS_A));
    assert!(lru_mark_accessed_sync(PHYS_A));
    assert!(lru_mark_accessed_sync(PHYS_A));
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS_A, 1), (1, 0));

    // On the same CPU: queue Remove(A), then Add(B), then recycle A as cold.
    // Coalescing Remove(A) -> Add(A) must reset A's stale Active/referenced
    // state AND place recycled A AFTER B in MRU order (so older B is scanned
    // before newly recycled A).
    lru_anon_account_remove_sync(PHYS_A, 1);
    lru_anon_account_add_sync(PHYS_B, false, false, 1);
    lru_anon_account_add_sync(PHYS_A, false, false, 1);
    drain_all_pagevecs();

    assert_eq!(lru_anon_pages_in_range(PHYS_A, 2), (0, 2));
    let mut cands = [0u64; 64];
    let mut seen_order = alloc::vec::Vec::new();
    let (_, inactive_total) = active_inactive_tracked_node_counts();
    let max_rounds = (inactive_total / 64).saturating_add(32);
    for _ in 0..max_rounds {
        let scan = lru_scan_inactive_anon_candidates(64, &mut cands);
        for &p in &cands[..scan.candidates] {
            if (p == PHYS_A || p == PHYS_B) && !seen_order.contains(&p) {
                seen_order.push(p);
            }
        }
        if seen_order.len() == 2 || scan.exhausted {
            break;
        }
        if scan.scanned == 0 {
            std::thread::yield_now();
        }
    }
    assert_eq!(
        seen_order,
        alloc::vec![PHYS_B, PHYS_A],
        "older B must be scanned as cold candidate before newly recycled A"
    );
    assert_eq!(lru_anon_pages_in_range(PHYS_A, 2), (0, 2));

    lru_anon_account_remove_sync(PHYS_A, 1);
    lru_anon_account_remove_sync(PHYS_B, 1);
    drain_all_pagevecs();
}

#[test]
fn pending_upsert_access_promotes_already_referenced_committed_inactive_node() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x60_1000_0000;

    // Commit `PHYS` on Inactive with `referenced = true` (1st access).
    lru_anon_account_add_sync(PHYS, false, false, 1);
    assert!(lru_mark_accessed_sync(PHYS));
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 1));

    // Queue a pending Upsert (duplicate mapping) and record a 2nd access while
    // the Upsert is still buffered in the pagevec. Flushing must compose the
    // pending access onto the committed `referenced = true` bit and promote to Active.
    lru_anon_account_add_sync(PHYS, false, false, 0);
    assert!(lru_mark_accessed_sync(PHYS));
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (1, 0),
        "2nd access on pending Upsert must promote already-referenced committed node to Active"
    );

    lru_anon_account_remove_sync(PHYS, 1);
    drain_all_pagevecs();
}

#[test]
fn remote_cpu_mark_accessed_updates_pending_pagevec() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x61_0000_0000;
    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Queue a pending cold Insert on a remote CPU without flushing to shard.
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: PHYS,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );

    // Nonblocking `lru_mark_accessed` from `local_cpu` must locate and promote
    // the remote CPU's pending entry (1st hit sets referenced, 2nd promotes to Active).
    for _ in 0..2 {
        let mut hit = false;
        for _ in 0..64 {
            if lru_mark_accessed(PHYS) {
                hit = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(hit);
    }
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (1, 0));

    assert!(lru_untrack_page(PHYS));
    drain_all_pagevecs();
}

#[test]
fn nonblocking_lru_track_page_resolves_remote_pending_remove_and_drains_full_pagevec() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x62_0000_0000;
    const FILL_BASE: u64 = 0x62_1000_0000;
    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Track old owner via `lru_track_page` (no `TOTAL_RESIDENT_ANON` delta) and
    // queue an unflushed Remove on remote CPU.
    for _ in 0..64 {
        lru_track_page(PHYS, LruPageKind::Anon);
        drain_all_pagevecs();
        if lru_anon_pages_in_range(PHYS, 1) == (0, 1) {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 1));
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Remove {
            phys_aligned: PHYS,
            anon_delta: 0,
        },
    );

    // Top up `local_cpu`'s pagevec to `LRU_PAGEVEC_CAP` without clobbering any
    // entries concurrently queued by unrelated parallel host tests on CPU 0.
    let filled = with_cpu_pagevec(local_cpu, |pv, slot| {
        let start = pv.len;
        let mut added = 0usize;
        for _ in start..LRU_PAGEVEC_CAP {
            let p = FILL_BASE + (added as u64) * 4096;
            let op = PagevecOp::Insert {
                phys_aligned: p,
                kind: LruPageKind::Anon,
                is_huge_2m: false,
                active_hint: false,
                pre_access: 0,
                post_access: 0,
                reset_existing: false,
                anon_delta: 0,
            };
            pv.push(op);
            mark_slot_pending_locked(local_cpu, slot, pv, op);
            added += 1;
        }
        added
    });

    for _ in 0..64 {
        lru_track_page(PHYS, LruPageKind::Anon);
        let remote_cleared = with_cpu_pagevec(remote_cpu, |pv, _| pv.find_idx(PHYS).is_none());
        let local_queued = with_cpu_pagevec(local_cpu, |pv, _| pv.find_idx(PHYS).is_some());
        let shard_present = with_lru_shard(shard_for_phys(PHYS), |shard, sn, sb| {
            shard.hash_find(sn, sb, PHYS).is_some()
        });
        if remote_cleared && (local_queued || shard_present) {
            break;
        }
        std::thread::yield_now();
    }

    // Flushing remote CPU must NOT delete the newly tracked `PHYS`, and all
    // previously buffered entries from the full pagevec must also be committed.
    drain_cpu_pagevec(remote_cpu);
    drain_cpu_pagevec(local_cpu);
    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (0, 1),
        "older remote pending Remove must not delete recycled page tracked via lru_track_page"
    );
    assert_eq!(
        lru_anon_pages_in_range(FILL_BASE, filled),
        (0, filled),
        "nonblocking full-pagevec drain must commit all buffered entries"
    );

    // Clean up all synthetic frames without perturbing `TOTAL_RESIDENT_ANON`.
    assert!(lru_untrack_page(PHYS));
    for i in 0..filled {
        let _ = lru_untrack_page(FILL_BASE + (i as u64) * 4096);
    }
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 0));
    assert_eq!(lru_anon_pages_in_range(FILL_BASE, filled), (0, 0));
}

#[test]
fn inflight_drain_linearizes_against_concurrent_untrack() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x63_0000_0000;
    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;
    let slot = &PER_CPU_PAGEVECS[remote_cpu];
    let cpu_bit = 1u64 << remote_cpu;
    let bbit = pagevec_bloom_bit(PHYS);

    // Simulate `remote_cpu` mid-flush: `flush_lock` held and `inflight_add_bloom`
    // + `INFLIGHT_ADD_CPUS` published, while `PHYS` has not yet committed to shard.
    let flush_guard = slot.flush_lock.lock();
    slot.inflight_add_bloom.store(bbit, Ordering::Release);
    INFLIGHT_ADD_CPUS.fetch_or(cpu_bit, Ordering::Release);

    let untrack_done = alloc::sync::Arc::new(AtomicBool::new(false));
    let untrack_flag = alloc::sync::Arc::clone(&untrack_done);
    let handle = std::thread::spawn(move || {
        let removed = lru_untrack_page(PHYS);
        untrack_flag.store(true, Ordering::Release);
        removed
    });

    // Give the worker a moment to hit `flush_lock` before committing the in-flight Add.
    for _ in 0..1000 {
        std::thread::yield_now();
    }
    assert!(
        !untrack_done.load(Ordering::Acquire),
        "lru_untrack_page must wait for in-flight pagevec commit before removing from shard"
    );

    // Commit `PHYS` to the shard and complete the simulated flush.
    let _ = flush_ops_for_shard(
        shard_for_phys(PHYS),
        &[PagevecOp::Insert {
            phys_aligned: PHYS,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        }],
    );
    slot.inflight_add_bloom.store(0, Ordering::Release);
    INFLIGHT_ADD_CPUS.fetch_and(!cpu_bit, Ordering::Release);
    drop(flush_guard);

    let removed = handle.join().expect("untrack thread");
    assert!(
        removed,
        "lru_untrack_page must observe and remove the just-committed frame"
    );
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 0));
}

#[test]
fn dynamic_shard_scan_counts_file_steps_and_exact_exhausted_with_promotions() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();
    let mut shard = DynamicLruShard::new();
    let mut static_nodes = [LruNode::zeroed(); 32];
    let mut static_buckets = [0u32; 32];
    shard.ensure_init(&mut static_nodes, &mut static_buckets);

    // Insert 4 File nodes followed by 4 referenced Anon nodes and 2 cold Anon nodes.
    // Remember: `list_push_front` puts earlier inserts at the tail (scanned first).
    for i in 0..4u64 {
        assert!(shard.try_insert_or_update(
            &mut static_nodes,
            &mut static_buckets,
            0x70_0000_0000 + i * 4096,
            LruPageKind::File,
            false,
            false,
            0,
            0,
            true,
        ));
    }
    for i in 0..4u64 {
        assert!(shard.try_insert_or_update(
            &mut static_nodes,
            &mut static_buckets,
            0x70_0010_0000 + i * 4096,
            LruPageKind::Anon,
            false,
            false,
            1,
            0,
            true,
        ));
    }
    for i in 0..2u64 {
        assert!(shard.try_insert_or_update(
            &mut static_nodes,
            &mut static_buckets,
            0x70_0020_0000 + i * 4096,
            LruPageKind::Anon,
            false,
            false,
            0,
            0,
            true,
        ));
    }

    // Scanning with budget 8 visits 4 File + 4 referenced Anon (promoted ->
    // `inactive_nodes` drops from 10 to 6, yet 2 cold Anon nodes remain unscanned!).
    // `steps_taken` MUST be 8 (counting File nodes) and `exhausted` MUST be `false`
    // (8 < initial_inactive 10, even though 8 >= post-promotion inactive_nodes 6).
    let mut out = [0u64; 16];
    let (scan1, steps1) = shard.scan_inactive_anon_candidates(&mut static_nodes, 8, &mut out);
    assert_eq!(steps1, 8);
    assert_eq!(scan1.scanned, 4);
    assert_eq!(scan1.promoted, 4);
    assert_eq!(scan1.candidates, 0);
    assert!(
        !scan1.exhausted,
        "promotions shrinking inactive_nodes must not falsely mark scan exhausted"
    );

    // Next scan with exact remaining inactive count (6) reaches both cold Anon
    // nodes and reports `exhausted == true`.
    let (scan2, steps2) = shard.scan_inactive_anon_candidates(&mut static_nodes, 6, &mut out);
    assert_eq!(steps2, 6);
    assert_eq!(scan2.candidates, 2);
    assert!(scan2.exhausted);
}

#[test]
fn local_subpage_remove_does_not_shadow_remote_2m_huge_head_access() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const HUGE_HEAD: u64 = 0x64_0020_0000; // 2 MiB-aligned
    const SUBPAGE: u64 = HUGE_HEAD + 0x3000;
    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Queue a pending 4 KiB Remove for `SUBPAGE` on `local_cpu`, and a newer
    // 2 MiB huge-page Insert covering `SUBPAGE` on `remote_cpu`.
    enqueue_pagevec_op(
        local_cpu,
        PagevecOp::Remove {
            phys_aligned: SUBPAGE,
            anon_delta: 0,
        },
    );
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: HUGE_HEAD,
            kind: LruPageKind::Anon,
            is_huge_2m: true,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );

    // Synchronous access on `SUBPAGE` from `local_cpu` must NOT be shadowed by
    // the stale 4 KiB Remove; two accesses must promote the 2 MiB huge head to Active.
    assert!(lru_mark_accessed_sync(SUBPAGE));
    assert!(lru_mark_accessed_sync(SUBPAGE));
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(HUGE_HEAD, 1),
        (HUGE_2M_BASE_PAGES, 0)
    );

    assert!(lru_untrack_page(HUGE_HEAD));
    drain_all_pagevecs();
}

#[test]
fn huge_2m_bucket_collision_does_not_suppress_neighbor_4k_access() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const BASE_4K: u64 = 0x65_0020_0000; // 2 MiB-aligned 4 KiB page
    const NEIGHBOR_4K: u64 = BASE_4K + 0x1000;
    let target_bucket = huge_2m_bucket_idx(BASE_4K);
    let mut colliding_huge = BASE_4K + 0x20_0000;
    while huge_2m_bucket_idx(colliding_huge) != target_bucket {
        colliding_huge += 0x20_0000;
    }

    // Track an unrelated live 2 MiB huge page that hashes into the same
    // `LIVE_HUGE_2M_BUCKETS` slot as `BASE_4K`, plus two ordinary 4 KiB pages.
    lru_anon_account_add_sync(colliding_huge, true, false, HUGE_2M_BASE_PAGES);
    lru_anon_account_add_sync(BASE_4K, false, false, 1);
    lru_anon_account_add_sync(NEIGHBOR_4K, false, false, 1);
    drain_all_pagevecs();

    // Queue a pending 4 KiB Remove for `BASE_4K` on the local CPU.
    let local_cpu = current_lru_cpu_id();
    enqueue_pagevec_op(
        local_cpu,
        PagevecOp::Remove {
            phys_aligned: BASE_4K,
            anon_delta: 0,
        },
    );

    // Neither nonblocking `lru_mark_accessed` nor `lru_mark_accessed_sync` on
    // `NEIGHBOR_4K` may be suppressed by the colliding 2 MiB bucket entry.
    // Retry boundedly in case an unrelated parallel host test momentarily holds
    // the shared CPU-0 pagevec or shard lock during `try_lock`.
    let mut nonblocking_hit = false;
    for _ in 0..64 {
        if lru_mark_accessed(NEIGHBOR_4K) {
            nonblocking_hit = true;
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        nonblocking_hit,
        "nonblocking mark_accessed on neighbor 4 KiB page must not be suppressed by colliding huge-page bucket"
    );
    assert!(
        lru_mark_accessed_sync(NEIGHBOR_4K),
        "sync mark_accessed on neighbor 4 KiB page must not be suppressed by colliding huge-page bucket"
    );
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(NEIGHBOR_4K, 1), (1, 0));

    lru_anon_account_remove_sync(colliding_huge, HUGE_2M_BASE_PAGES);
    lru_anon_account_remove_sync(BASE_4K, 1);
    lru_anon_account_remove_sync(NEIGHBOR_4K, 1);
    drain_all_pagevecs();
}

#[test]
fn concurrent_lru_track_page_on_two_cpus_preserves_subsequent_promotion() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x66_0001_0000;
    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Simulate two concurrent `lru_track_page` calls for `PHYS` that both
    // passed the remote pre-check before publishing: local via `lru_track_page`
    // and remote with an identical non-resetting Insert queued before draining.
    // Retry boundedly in case an unrelated parallel host test momentarily holds
    // the shared CPU-0 pagevec during `try_lock`.
    for _ in 0..64 {
        lru_track_page(PHYS, LruPageKind::Anon);
        let queued = with_cpu_pagevec(local_cpu, |pv, _| pv.find_idx(PHYS).is_some());
        if queued || lru_anon_pages_in_range(PHYS, 1) != (0, 0) {
            break;
        }
        std::thread::yield_now();
    }
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: PHYS,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );

    // Promote `PHYS` on `local_cpu` and flush `local_cpu` first.
    assert!(lru_mark_accessed_sync(PHYS));
    assert!(lru_mark_accessed_sync(PHYS));
    drain_cpu_pagevec(local_cpu);
    // Draining `remote_cpu` afterward must NOT reset `PHYS` back to cold Inactive.
    drain_cpu_pagevec(remote_cpu);

    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (1, 0),
        "draining concurrent lru_track_page insert must preserve Active promotion"
    );

    assert!(lru_untrack_page(PHYS));
    drain_all_pagevecs();
}

#[test]
fn incremental_rehash_preserves_lookup_and_removal_across_both_tables() {
    let mut shard = DynamicLruShard::new();
    let mut static_nodes = [LruNode::zeroed(); 64];
    let mut static_buckets = [0u32; 16];
    shard.ensure_init(&mut static_nodes, &mut static_buckets);

    const BASE: u64 = 0x67_0000_0000;
    for i in 0..32u64 {
        assert!(shard.try_insert_or_update(
            &mut static_nodes,
            &mut static_buckets,
            BASE + i * 4096,
            LruPageKind::Anon,
            false,
            false,
            0,
            0,
            false,
        ));
    }

    // Install a 32-bucket dynamic table in O(1); all 32 entries still reside
    // in `static_buckets` until `rehash_step` migrates them.
    let new_buckets = try_alloc_lru_buckets(32).expect("alloc 32 buckets");
    assert!(shard
        .install_buckets(&static_buckets, new_buckets)
        .is_none());
    assert!(shard.is_rehashing());

    // Advance only 2 buckets (partial rehash), insert a new entry into the new
    // table, and verify lookups/marks/removals work across BOTH tables mid-rehash.
    assert!(shard
        .rehash_step(&mut static_nodes, &mut static_buckets, 2, 4)
        .is_none());
    assert!(shard.is_rehashing());
    assert!(shard.try_insert_or_update(
        &mut static_nodes,
        &mut static_buckets,
        BASE + 40 * 4096,
        LruPageKind::Anon,
        false,
        false,
        0,
        0,
        false,
    ));
    for i in 0..32u64 {
        assert!(
            shard
                .hash_find(&static_nodes, &static_buckets, BASE + i * 4096)
                .is_some(),
            "entry {i} must remain findable mid-rehash"
        );
    }
    assert!(shard.remove_page(&mut static_nodes, &mut static_buckets, BASE + 31 * 4096));
    assert!(shard
        .hash_find(&static_nodes, &static_buckets, BASE + 31 * 4096)
        .is_none());

    // Finish migrating from static buckets, then install a 64-bucket table and
    // verify the retired 32-bucket Box is returned when incremental migration ends.
    while shard.is_rehashing() {
        let _ = shard.rehash_step(&mut static_nodes, &mut static_buckets, 4, 8);
    }
    assert!(!shard.is_rehashing());

    let bigger_buckets = try_alloc_lru_buckets(64).expect("alloc 64 buckets");
    assert!(shard
        .install_buckets(&static_buckets, bigger_buckets)
        .is_none());
    assert!(shard.is_rehashing());
    let mut retired = None;
    while shard.is_rehashing() {
        if let Some(old) = shard.rehash_step(&mut static_nodes, &mut static_buckets, 4, 8) {
            retired = Some(old);
        }
    }
    assert_eq!(retired.expect("retired 32-bucket table").len(), 32);
    for i in 0..31u64 {
        assert!(shard
            .hash_find(&static_nodes, &static_buckets, BASE + i * 4096)
            .is_some());
    }
    assert!(shard
        .hash_find(&static_nodes, &static_buckets, BASE + 40 * 4096)
        .is_some());
}

#[test]
fn lru_track_page_dekker_rollback_preserves_coalesced_local_remove() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const LOCAL_PHYS: u64 = 0x68_0020_0000;
    let target_bbit = pagevec_bloom_bit(LOCAL_PHYS);
    let mut colliding_remote = LOCAL_PHYS + 4096;
    while pagevec_bloom_bit(colliding_remote) != target_bbit {
        colliding_remote += 4096;
    }

    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Commit `LOCAL_PHYS` as Anon in the shard.
    lru_anon_account_add_sync(LOCAL_PHYS, false, false, 1);
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(LOCAL_PHYS, 1), (0, 1));

    // 1. Unrelated remote Remove sharing the same Bloom bit must NOT falsely
    //    discard a valid `lru_track_page` request (exact-address check passes).
    lru_anon_account_remove_sync(LOCAL_PHYS, 1);
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Remove {
            phys_aligned: colliding_remote,
            anon_delta: 0,
        },
    );
    for _ in 0..64 {
        lru_track_page(LOCAL_PHYS, LruPageKind::File);
        let replaced = with_cpu_pagevec(local_cpu, |pv, _| {
            pv.find_idx(LOCAL_PHYS)
                .is_some_and(|i| !pv.entries[i].is_remove())
        });
        if replaced {
            break;
        }
        std::thread::yield_now();
    }
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(LOCAL_PHYS, 1), (0, 0));
    assert!(
        lru_mark_accessed_sync(LOCAL_PHYS),
        "unrelated remote Bloom collision must not suppress valid lru_track_page(File)"
    );
    assert!(lru_untrack_page(LOCAL_PHYS));
    drain_all_pagevecs();

    // 2. Inject a concurrent remote in-flight Remove AFTER `lru_track_page`
    //    passes its pre-check and coalesces with the local Remove, exercising
    //    the Dekker post-publish rollback path directly. Rollback MUST restore
    //    the coalesced local Remove (including its `-1` anon delta) in place.
    lru_anon_account_add_sync(LOCAL_PHYS, false, false, 1);
    drain_all_pagevecs();
    lru_anon_account_remove_sync(LOCAL_PHYS, 1);
    let slot = &PER_CPU_PAGEVECS[remote_cpu];
    let remote_bit = 1u64 << remote_cpu;
    let mut hook_fired = false;

    for _ in 0..64 {
        lru_track_page_with_hook(LOCAL_PHYS, LruPageKind::File, || {
            hook_fired = true;
            slot.inflight_remove_bloom
                .store(target_bbit, Ordering::Release);
            INFLIGHT_REMOVE_CPUS.fetch_or(remote_bit, Ordering::Release);
        });
        if hook_fired {
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        hook_fired,
        "post-publish hook must run so Dekker rollback path is genuinely exercised"
    );

    // Clear the injected remote in-flight flag and verify the local Remove was
    // restored in place (or already drained and applied, never left as Insert).
    slot.inflight_remove_bloom.store(0, Ordering::Release);
    INFLIGHT_REMOVE_CPUS.fetch_and(!remote_bit, Ordering::AcqRel);
    let restored = with_cpu_pagevec(local_cpu, |pv, _| {
        pv.find_idx(LOCAL_PHYS).map(|i| pv.entries[i])
    });
    if let Some(entry) = restored {
        assert_eq!(
            entry,
            PagevecOp::Remove {
                phys_aligned: LOCAL_PHYS,
                anon_delta: -1,
            },
            "Dekker rollback must restore coalesced local Remove and its anon_delta in place"
        );
    }

    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(LOCAL_PHYS, 1),
        (0, 0),
        "restored local Remove must evict the old Anon node on flush"
    );
    assert!(!lru_mark_accessed_sync(LOCAL_PHYS));
}

#[test]
fn lru_track_page_does_not_downgrade_live_2m_huge_head() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const HUGE_HEAD: u64 = 0x69_0020_0000;

    // 1. Pending (unflushed) 2 MiB anon Insert coalesced on the same CPU with
    //    `lru_track_page(HUGE_HEAD, Anon)` must keep `is_huge_2m = true`.
    lru_anon_account_add_sync(HUGE_HEAD, true, false, HUGE_2M_BASE_PAGES);
    for _ in 0..64 {
        lru_track_page(HUGE_HEAD, LruPageKind::Anon);
        let present = with_cpu_pagevec(current_lru_cpu_id(), |pv, _| {
            pv.find_idx(HUGE_HEAD).is_some()
        });
        if present || lru_anon_pages_in_range(HUGE_HEAD, 1) != (0, 0) {
            break;
        }
        std::thread::yield_now();
    }
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(HUGE_HEAD, 1),
        (0, HUGE_2M_BASE_PAGES),
        "coalescing pending 2 MiB huge head with lru_track_page must preserve huge-page weight"
    );

    // 2. Already-committed 2 MiB anon huge head retracked via `lru_track_page`
    //    must also preserve its 2 MiB huge-page weight.
    for _ in 0..64 {
        lru_track_page(HUGE_HEAD, LruPageKind::Anon);
        let queued = with_cpu_pagevec(current_lru_cpu_id(), |pv, _| {
            pv.find_idx(HUGE_HEAD).is_some()
        });
        if queued {
            break;
        }
        std::thread::yield_now();
    }
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(HUGE_HEAD, 1),
        (0, HUGE_2M_BASE_PAGES),
        "retracking an existing 2 MiB huge head must preserve its huge-page weight"
    );

    lru_anon_account_remove_sync(HUGE_HEAD, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
}

#[test]
fn coalesced_huge_head_remove_to_4k_insert_invalidates_subpage_access() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const HUGE_HEAD: u64 = 0x6A_0020_0000;
    const SUBPAGE: u64 = HUGE_HEAD + 0x2000;

    // Commit a 2 MiB anonymous huge page at `HUGE_HEAD`.
    lru_anon_account_add_sync(HUGE_HEAD, true, false, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(HUGE_HEAD, 1),
        (0, HUGE_2M_BASE_PAGES)
    );

    // On the same CPU: queue Remove(HUGE_HEAD) followed by a recycled 4 KiB
    // Insert(HUGE_HEAD), coalescing into `Insert { is_huge_2m: false, reset_existing: true }`.
    lru_anon_account_remove_sync(HUGE_HEAD, HUGE_2M_BASE_PAGES);
    lru_anon_account_add_sync(HUGE_HEAD, false, false, 1);

    // Accessing interior `SUBPAGE` before flushing must NOT mark the obsolete
    // committed 2 MiB huge page as accessed.
    assert!(
        !lru_mark_accessed_sync(SUBPAGE),
        "interior subpage access must not hit obsolete committed 2 MiB huge page after coalesced Remove->4K Insert"
    );
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(HUGE_HEAD, 1), (0, 1));

    lru_anon_account_remove_sync(HUGE_HEAD, 1);
    drain_all_pagevecs();
}

#[test]
fn pending_2m_huge_head_survives_later_same_cpu_interior_subpage_remove() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const HUGE_HEAD: u64 = 0x6B_0020_0000;
    const SUBPAGE: u64 = HUGE_HEAD + 0x2000;

    // Queue a pending 2 MiB huge-page Insert at `HUGE_HEAD` (index `hi`), then
    // queue a later interior 4 KiB Remove at `SUBPAGE` (index `ri > hi`) on the
    // same CPU. An interior 4 KiB Remove never removes a covering 2 MiB huge
    // page, so `lru_mark_accessed(SUBPAGE)` must still hit and promote the
    // pending 2 MiB huge page in the local pagevec.
    lru_anon_account_add_sync(HUGE_HEAD, true, false, HUGE_2M_BASE_PAGES);
    lru_anon_account_remove_sync(SUBPAGE, 0);

    assert!(
        lru_mark_accessed(SUBPAGE),
        "first interior subpage access must hit pending local 2 MiB huge head even when hi < ri"
    );
    assert!(
        lru_mark_accessed(SUBPAGE),
        "second interior subpage access must promote pending local 2 MiB huge head to Active"
    );
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(HUGE_HEAD, 1),
        (HUGE_2M_BASE_PAGES, 0),
        "pending 2 MiB huge page must flush onto Active after two interior subpage accesses"
    );

    lru_anon_account_remove_sync(HUGE_HEAD, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
}

#[test]
fn bloom_colliding_disjoint_pfns_across_cpus_do_not_trigger_remote_drains() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Populate 30 disjoint pages on `remote_cpu` (below `LRU_PAGEVEC_CAP = 31`
    // so none have drained yet).
    const REMOTE_BASE: u64 = 0x6C_0000_0000;
    const LOCAL_BASE: u64 = 0x6D_0000_0000;
    let mut local_addrs = [0u64; 29];
    for i in 0..30usize {
        let rphys = REMOTE_BASE + (i as u64) * 4096;
        enqueue_pagevec_op(
            remote_cpu,
            PagevecOp::Insert {
                phys_aligned: rphys,
                kind: LruPageKind::Anon,
                is_huge_2m: false,
                active_hint: false,
                pre_access: 0,
                post_access: 0,
                reset_existing: false,
                anon_delta: 1,
            },
        );
    }

    // Choose 29 disjoint local-CPU addresses whose 64-bit Bloom bits ALL collide
    // with the remote CPU's pending addresses, plus one colliding disjoint
    // address for `lru_anon_account_remove_sync`.
    let mut candidate = LOCAL_BASE;
    for (i, slot) in local_addrs.iter_mut().enumerate() {
        let target_bit = pagevec_bloom_bit(REMOTE_BASE + (i as u64) * 4096);
        while pagevec_bloom_bit(candidate) != target_bit {
            candidate += 4096;
        }
        *slot = candidate;
        candidate += 4096;
    }
    let rem_target_bit = pagevec_bloom_bit(REMOTE_BASE + 29 * 4096);
    while pagevec_bloom_bit(candidate) != rem_target_bit {
        candidate += 4096;
    }
    let rem_addr = candidate;

    for &addr in &local_addrs {
        lru_anon_account_add_sync(addr, false, false, 1);
    }
    lru_anon_account_remove_sync(rem_addr, 0);

    // Neither the 29 Bloom-colliding local adds nor the Bloom-colliding local
    // remove may prematurely drain `remote_cpu`'s pending pagevec or force a
    // direct fallback drain of `local_cpu`.
    let remote_len = with_cpu_pagevec(remote_cpu, |pv, _| pv.len);
    let local_len = with_cpu_pagevec(local_cpu, |pv, _| pv.len);
    assert_eq!(
        remote_len, 30,
        "Bloom-colliding disjoint PFNs on local CPU must not drain remote CPU's pagevec"
    );
    assert_eq!(
        local_len, 30,
        "Bloom-colliding disjoint PFNs must stay batched in local CPU's pagevec"
    );

    drain_all_pagevecs();
    for i in 0..30usize {
        lru_anon_account_remove_sync(REMOTE_BASE + (i as u64) * 4096, 1);
    }
    for &addr in &local_addrs {
        lru_anon_account_remove_sync(addr, 1);
    }
    drain_all_pagevecs();
}

#[test]
fn atomic_snapshot_fallback_folds_pending_cross_cpu_adds_and_removes() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;
    const COMMITTED_A: u64 = 0x6E_0000_0000;
    const PENDING_B: u64 = 0x6E_0000_1000;

    // Commit `COMMITTED_A` as an Inactive Anon page and record baseline totals.
    lru_anon_account_add_sync(COMMITTED_A, false, false, 1);
    drain_all_pagevecs();
    let base = snapshot_all_lru_shard_counts_exact();

    // Queue a pending Active-promoted Anon addition on `remote_cpu` AND a
    // pending removal of `COMMITTED_A` on `local_cpu` without draining either.
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: PENDING_B,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 2,
            post_access: 0,
            reset_existing: false,
            anon_delta: 1,
        },
    );
    lru_anon_account_remove_sync(COMMITTED_A, 1);

    let snap = snapshot_all_lru_shard_counts_exact();
    assert_eq!(
        snap,
        (
            base.0 + 1, // active_anon: +1 (PENDING_B with pre_access=2)
            base.1 - 1, // inactive_anon: -1 (COMMITTED_A removed)
            base.2 + 1, // active_nodes: +1
            base.3 - 1, // inactive_nodes: -1
            base.4,     // resident_anon: +1 - 1 = unchanged
        ),
        "exact snapshot fallback must atomically fold pending cross-CPU adds and removes"
    );

    // Draining must match the exact snapshot verbatim.
    drain_all_pagevecs();
    let after_drain = snapshot_all_lru_shard_counts_consistent();
    assert_eq!(after_drain, snap);

    // Also verify cross-CPU duplicate-address folding (two CPUs with one access
    // each promote to Active) AND preserving an active 2 MiB Anon huge head's
    // kind when re-tracked as non-resetting 4 KiB File.
    const DUP_PAGE: u64 = 0x6E_0000_2000;
    const HUGE_HEAD: u64 = 0x6F_0020_0000;
    lru_anon_account_add_sync(HUGE_HEAD, true, true, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
    let base2 = snapshot_all_lru_shard_counts_exact();

    enqueue_pagevec_op(
        local_cpu,
        PagevecOp::Insert {
            phys_aligned: DUP_PAGE,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 1,
            post_access: 0,
            reset_existing: false,
            anon_delta: 1,
        },
    );
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: DUP_PAGE,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 1,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );
    enqueue_pagevec_op(
        remote_cpu,
        PagevecOp::Insert {
            phys_aligned: HUGE_HEAD,
            kind: LruPageKind::File,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );

    let snap2 = snapshot_all_lru_shard_counts_exact();
    assert_eq!(
        snap2,
        (
            base2.0 + 1, // DUP_PAGE promoted across 2 CPUs; HUGE_HEAD keeps 512 active Anon
            base2.1,
            base2.2 + 1,
            base2.3,
            base2.4 + 1,
        ),
        "exact snapshot must fold cross-CPU ops on the same phys_addr and preserve huge-head kind"
    );
    drain_all_pagevecs();
    assert_eq!(snapshot_all_lru_shard_counts_consistent(), snap2);

    lru_anon_account_remove_sync(PENDING_B, 1);
    lru_anon_account_remove_sync(DUP_PAGE, 1);
    lru_anon_account_remove_sync(HUGE_HEAD, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
}

#[test]
fn remote_pending_insert_updates_kind_on_lru_track_page() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    let local_cpu = current_lru_cpu_id();
    let remote_cpu1 = (local_cpu + 1) % cpu_local::MAX_CPUS;
    let remote_cpu2 = (local_cpu + 2) % cpu_local::MAX_CPUS;
    const PHYS: u64 = 0x70_0000_0000;

    // Queue duplicate pending 4 KiB Anon Inserts across two remote CPUs, then
    // re-track the same frame as `File` via `lru_track_page` from `local_cpu`.
    for remote_cpu in [remote_cpu1, remote_cpu2] {
        enqueue_pagevec_op(
            remote_cpu,
            PagevecOp::Insert {
                phys_aligned: PHYS,
                kind: LruPageKind::Anon,
                is_huge_2m: false,
                active_hint: false,
                pre_access: 0,
                post_access: 0,
                reset_existing: false,
                anon_delta: 0,
            },
        );
    }
    lru_track_page(PHYS, LruPageKind::File);
    drain_all_pagevecs();

    // The flushed entry must be tracked as `File`, not `Anon`.
    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (0, 0),
        "remote pending 4 KiB Anon insert must transition to File on lru_track_page(File)"
    );
    assert!(
        lru_mark_accessed_sync(PHYS),
        "page must remain tracked in the LRU as File"
    );
    assert!(lru_untrack_page(PHYS));
    drain_all_pagevecs();
}

#[test]
fn sync_mark_accessed_preserves_mru_order_relative_to_local_pending_promotions() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PAGE_A: u64 = 0x71_0000_0000;
    const PAGE_B: u64 = 0x71_0000_1000;

    // Commit PAGE_B as Inactive first.
    lru_anon_account_add_sync(PAGE_B, false, false, 1);
    drain_all_pagevecs();

    // Queue PAGE_A locally and promote it to Active while still pending, then
    // synchronously promote committed PAGE_B AFTER PAGE_A on the same CPU.
    lru_anon_account_add_sync(PAGE_A, false, false, 1);
    assert!(lru_mark_accessed_sync(PAGE_A));
    assert!(lru_mark_accessed_sync(PAGE_A));
    assert!(lru_mark_accessed_sync(PAGE_B));
    assert!(lru_mark_accessed_sync(PAGE_B));
    drain_all_pagevecs();

    // Both are Active; PAGE_B was promoted MORE RECENTLY than PAGE_A, so aging
    // 1 node must demote the older PAGE_A (or keep PAGE_B ahead of PAGE_A).
    let (aa_before, ia_before) = lru_anon_pages_in_range(PAGE_A, 2);
    assert_eq!((aa_before, ia_before), (2, 0));

    // Drain any unrelated active entries by checking that PAGE_A is closer to
    // the active tail than PAGE_B inside shard 0.
    let shard_a = shard_for_phys(PAGE_A);
    let shard_b = shard_for_phys(PAGE_B);
    if shard_a == shard_b {
        let a_older_than_b = with_lru_shard(shard_a, |shard, static_nodes, _| {
            let mut cur = shard.active_tail;
            let mut saw_a = false;
            while cur != LRU_NONE {
                let n = *shard.node(static_nodes, cur);
                if n.phys_addr == PAGE_A {
                    saw_a = true;
                } else if n.phys_addr == PAGE_B {
                    return saw_a;
                }
                cur = n.prev;
            }
            false
        });
        assert!(
            a_older_than_b,
            "older pending promotion PAGE_A must sit closer to active_tail than newer PAGE_B"
        );
    }

    lru_anon_account_remove_sync(PAGE_A, 1);
    lru_anon_account_remove_sync(PAGE_B, 1);
    drain_all_pagevecs();

    // Repeat the same MRU order check using nonblocking `lru_mark_accessed`.
    lru_anon_account_add_sync(PAGE_B, false, false, 1);
    drain_all_pagevecs();
    lru_anon_account_add_sync(PAGE_A, false, false, 1);
    assert!(lru_mark_accessed(PAGE_A));
    assert!(lru_mark_accessed(PAGE_A));
    assert!(lru_mark_accessed(PAGE_B));
    assert!(lru_mark_accessed(PAGE_B));
    drain_all_pagevecs();
    if shard_a == shard_b {
        let a_older_than_b = with_lru_shard(shard_a, |shard, static_nodes, _| {
            let mut cur = shard.active_tail;
            let mut saw_a = false;
            while cur != LRU_NONE {
                let n = *shard.node(static_nodes, cur);
                if n.phys_addr == PAGE_A {
                    saw_a = true;
                } else if n.phys_addr == PAGE_B {
                    return saw_a;
                }
                cur = n.prev;
            }
            false
        });
        assert!(
            a_older_than_b,
            "nonblocking lru_mark_accessed must keep older pending PAGE_A closer to active_tail than newer PAGE_B"
        );
    }

    lru_anon_account_remove_sync(PAGE_A, 1);
    lru_anon_account_remove_sync(PAGE_B, 1);
    drain_all_pagevecs();
}

#[test]
fn cross_cpu_pending_promotions_drain_in_global_mru_order() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    let cpu0 = current_lru_cpu_id();
    let cpu1 = (cpu0 + 1) % cpu_local::MAX_CPUS;
    const PAGE_A: u64 = 0x72_0000_0000;
    const PAGE_B: u64 = 0x72_0000_1000;
    const PAGE_C: u64 = 0x72_0000_2000;

    // Interleave pending Active promotions across CPU 1 and CPU 0:
    // t=1: PAGE_A on CPU 1 (higher CPU index)
    // t=2: PAGE_B on CPU 0 (lower CPU index)
    // t=3: PAGE_C on CPU 1 (higher CPU index)
    enqueue_pagevec_op(
        cpu1,
        PagevecOp::Insert {
            phys_aligned: PAGE_A,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: true,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 1,
        },
    );
    enqueue_pagevec_op(
        cpu0,
        PagevecOp::Insert {
            phys_aligned: PAGE_B,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: true,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 1,
        },
    );
    enqueue_pagevec_op(
        cpu1,
        PagevecOp::Insert {
            phys_aligned: PAGE_C,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: true,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 1,
        },
    );

    // Nonblocking drain (used by `lru_age_active`) must commit in exact global
    // chronological order: A oldest (closest to active_tail), then B, then C newest.
    assert_eq!(try_drain_all_pagevecs().all_blocked(), 0);
    let shard_a = shard_for_phys(PAGE_A);
    if shard_a == shard_for_phys(PAGE_B) && shard_a == shard_for_phys(PAGE_C) {
        let order_ok = with_lru_shard(shard_a, |shard, static_nodes, _| {
            let mut cur = shard.active_tail;
            let mut stage = 0u8;
            while cur != LRU_NONE {
                let n = *shard.node(static_nodes, cur);
                if n.phys_addr == PAGE_A && stage == 0 {
                    stage = 1;
                } else if n.phys_addr == PAGE_B && stage == 1 {
                    stage = 2;
                } else if n.phys_addr == PAGE_C && stage == 2 {
                    return true;
                }
                cur = n.prev;
            }
            false
        });
        assert!(
            order_ok,
            "interleaved cross-CPU pending promotions must commit in global MRU order (A oldest -> B -> C newest)"
        );
    }

    lru_anon_account_remove_sync(PAGE_A, 1);
    lru_anon_account_remove_sync(PAGE_B, 1);
    lru_anon_account_remove_sync(PAGE_C, 1);
    drain_all_pagevecs();
}

#[test]
fn lru_untrack_page_blocks_concurrent_track_resurrection() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();
    const PHYS: u64 = 0x2680_0000;

    // 1. Seed `PHYS` into the LRU shard, then invoke `lru_track_page` in the
    //    window between `drain_conflicting_pagevecs` and `shard.remove_page`.
    //    `BatchRemoveGuard` must prevent `lru_track_page` from resurrecting
    //    the untracked frame on the subsequent flush.
    lru_track_page(PHYS, LruPageKind::File);
    drain_all_pagevecs();
    let mut raced_track = false;
    assert!(lru_untrack_page_with_hook(PHYS, || {
        raced_track = true;
        lru_track_page(PHYS, LruPageKind::File);
    }));
    assert!(raced_track);
    drain_all_pagevecs();
    assert!(
        !lru_untrack_page(PHYS),
        "freed frame must not be resurrected by a concurrent lru_track_page during lru_untrack_page"
    );

    // 2. Also verify the Dekker post-publish rollback when `BatchRemoveGuard`
    //    becomes active after `lru_track_page` passes its pre-check.
    let mut hook_fired = false;
    {
        let mut active_guard: Option<BatchRemoveGuard> = None;
        lru_track_page_with_hook(PHYS, LruPageKind::File, || {
            hook_fired = true;
            active_guard = Some(BatchRemoveGuard::enter());
        });
        assert!(hook_fired);
    }
    drain_all_pagevecs();
    assert!(
        !lru_untrack_page(PHYS),
        "post-publish Dekker rollback must drop insert when BatchRemoveGuard activates"
    );
}

#[test]
fn sparse_numa_domains_are_included_in_residency_aging_and_reclaim() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    struct NumaRestoreGuard;
    impl Drop for NumaRestoreGuard {
        fn drop(&mut self) {
            drain_all_pagevecs();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _restore = NumaRestoreGuard;

    // Install a sparse SRAT topology with online domains {0, 2}:
    // `online_node_count() == 2`, yet physical memory on domain 2 maps to shard 2.
    let mut topo = crate::numa::NumaTopology::single_node_default();
    topo.online_nodes_mask = (1u64 << 0) | (1u64 << 2);
    topo.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo.mem_range_count = 2;
    crate::numa::install_numa_topology(topo);

    const NODE2_PHYS: u64 = 0x2_0010_0000;
    assert_eq!(shard_for_phys(NODE2_PHYS), 2);
    assert_eq!(active_lru_shard_count(), 3);

    let (base_active, base_inactive, _, _, base_res) = snapshot_all_lru_shard_counts_consistent();
    lru_anon_account_add_sync(NODE2_PHYS, false, true, 1);

    // 1a. Exact snapshot before draining must fold pending node-2 pagevec add.
    let (exact_active, exact_inactive, _, _, exact_res) = snapshot_all_lru_shard_counts_exact();
    assert_eq!(exact_active, base_active + 1);
    assert_eq!(exact_inactive, base_inactive);
    assert_eq!(exact_res, base_res + 1);

    drain_all_pagevecs();

    // 1b. Committed residency snapshot must include sparse shard 2.
    let (after_active, after_inactive, _, _, after_res) =
        snapshot_all_lru_shard_counts_consistent();
    assert_eq!(after_active, base_active + 1);
    assert_eq!(after_inactive, base_inactive);
    assert_eq!(after_res, base_res + 1);

    // 2. Active aging must visit sparse shard 2 and demote NODE2_PHYS to Inactive.
    let mut demoted_node2 = false;
    for _ in 0..8 {
        let _ = lru_age_active_counted(64);
        if lru_anon_pages_in_range(NODE2_PHYS, 1) == (0, 1) {
            demoted_node2 = true;
            break;
        }
    }
    assert!(
        demoted_node2,
        "lru_age_active_counted must visit sparse NUMA shard 2"
    );

    // 3. Inactive candidate scan must visit sparse shard 2 and return NODE2_PHYS.
    let mut out = [0u64; 32];
    let mut found_node2 = false;
    for _ in 0..8 {
        let scan = lru_scan_inactive_anon_candidates(64, &mut out);
        if out[..scan.candidates].contains(&NODE2_PHYS) {
            found_node2 = true;
            break;
        }
    }
    assert!(
        found_node2,
        "lru_scan_inactive_anon_candidates must visit sparse NUMA shard 2"
    );

    lru_anon_account_remove_sync(NODE2_PHYS, 1);
    drain_all_pagevecs();
}

#[test]
fn cross_srat_boundary_huge_page_access_marks_head_shard() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    struct NumaRestoreGuard;
    impl Drop for NumaRestoreGuard {
        fn drop(&mut self) {
            drain_all_pagevecs();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _restore = NumaRestoreGuard;

    // Split a single 2 MiB region [0x2_0000_0000, 0x2_0020_0000) across SRAT
    // domains 0 (head) and 2 (interior subpage at +0x10_0000).
    let mut topo = crate::numa::NumaTopology::single_node_default();
    topo.online_nodes_mask = (1u64 << 0) | (1u64 << 2);
    topo.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x2_0010_0000,
        node: 0,
        hotpluggable: false,
    });
    topo.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x2_0010_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo.mem_range_count = 2;
    crate::numa::install_numa_topology(topo);

    const HUGE_HEAD: u64 = 0x2_0000_0000;
    const INTERIOR_NODE2: u64 = 0x2_0010_0000;
    assert_eq!(shard_for_phys(HUGE_HEAD), 0);
    assert_eq!(shard_for_phys(INTERIOR_NODE2), 2);

    // Track the 2 MiB huge page on Inactive in shard 0.
    lru_anon_account_add_sync(HUGE_HEAD, true, false, 512);
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(HUGE_HEAD, 1), (0, 512));

    // Accessing the interior subpage on shard 2 via BOTH nonblocking and sync
    // paths must locate and promote the 2 MiB head in shard 0.
    assert!(lru_mark_accessed(INTERIOR_NODE2));
    assert!(lru_mark_accessed_sync(INTERIOR_NODE2));
    assert_eq!(lru_anon_pages_in_range(HUGE_HEAD, 1), (512, 0));

    lru_anon_account_remove_sync(HUGE_HEAD, 512);
    drain_all_pagevecs();
}

#[test]
fn sparse_numa_domains_receive_equal_round_robin_reclaim_budget() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    struct NumaRestoreGuard;
    impl Drop for NumaRestoreGuard {
        fn drop(&mut self) {
            drain_all_pagevecs();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _restore = NumaRestoreGuard;

    // Sparse domains {0, 15}: online_count == 2, while shard index span is 16.
    let mut topo = crate::numa::NumaTopology::single_node_default();
    topo.online_nodes_mask = (1u64 << 0) | (1u64 << 15);
    topo.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0xF_0000_0000,
        end: 0x10_0000_0000,
        node: 15,
        hotpluggable: false,
    });
    topo.mem_range_count = 2;
    crate::numa::install_numa_topology(topo);

    const N0_BASE: u64 = 0x0_8000_0000;
    const N15_BASE: u64 = 0xF_8000_0000;
    assert_eq!(shard_for_phys(N0_BASE), 0);
    assert_eq!(shard_for_phys(N15_BASE), 15);

    const PER_SHARD: usize = 8;
    for i in 0..PER_SHARD {
        let p0 = N0_BASE + (i as u64) * 0x1000;
        let p15 = N15_BASE + (i as u64) * 0x1000;
        lru_anon_account_add_sync(p0, false, true, 1);
        lru_anon_account_add_sync(p15, false, true, 1);
    }
    drain_all_pagevecs();

    // 8 budget-1 aging calls must split strictly 4/4 between shard 0 and shard 15
    // rather than 1/7 skewed by the gap between 0 and 15.
    for _ in 0..8 {
        let (sc, dm) = lru_age_active_counted(1);
        assert_eq!((sc, dm), (1, 1));
    }
    assert_eq!(
        lru_anon_pages_in_range(N0_BASE, PER_SHARD),
        (4, 4),
        "shard 0 must receive half of budget-1 aging rounds across sparse {{0, 15}}"
    );
    assert_eq!(
        lru_anon_pages_in_range(N15_BASE, PER_SHARD),
        (4, 4),
        "shard 15 must receive half of budget-1 aging rounds across sparse {{0, 15}}"
    );

    // 8 budget-1 inactive candidate scans must likewise pick 4 from shard 0 and
    // 4 from shard 15.
    let mut hits0 = 0usize;
    let mut hits15 = 0usize;
    let mut out = [0u64; 1];
    for _ in 0..8 {
        let scan = lru_scan_inactive_anon_candidates(1, &mut out);
        assert_eq!(scan.candidates, 1);
        if out[0] >= N0_BASE && out[0] < N0_BASE + (PER_SHARD as u64) * 0x1000 {
            hits0 += 1;
        } else if out[0] >= N15_BASE && out[0] < N15_BASE + (PER_SHARD as u64) * 0x1000 {
            hits15 += 1;
        } else {
            panic!("unexpected candidate phys {:#x}", out[0]);
        }
    }
    assert_eq!(
        (hits0, hits15),
        (4, 4),
        "inactive scans must distribute budget equally across sparse {{0, 15}}"
    );

    for i in 0..PER_SHARD {
        lru_anon_account_remove_sync(N0_BASE + (i as u64) * 0x1000, 1);
        lru_anon_account_remove_sync(N15_BASE + (i as u64) * 0x1000, 1);
    }
    drain_all_pagevecs();
}

#[test]
fn nonzero_only_srat_domains_ignore_empty_fallback_shard0_for_round_robin() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    struct NumaRestoreGuard;
    impl Drop for NumaRestoreGuard {
        fn drop(&mut self) {
            drain_all_pagevecs();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _restore = NumaRestoreGuard;

    // Nonzero-only SRAT domains {2, 15}: fallback shard 0 is empty and must not
    // skew budget-1 aging/scanning toward shard 2.
    let mut topo = crate::numa::NumaTopology::single_node_default();
    topo.online_nodes_mask = (1u64 << 2) | (1u64 << 15);
    topo.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0xF_0000_0000,
        end: 0x10_0000_0000,
        node: 15,
        hotpluggable: false,
    });
    topo.mem_range_count = 2;
    crate::numa::install_numa_topology(topo);

    const N2_BASE: u64 = 0x2_8000_0000;
    const N15_BASE: u64 = 0xF_8000_0000;
    const FALLBACK0_PHYS: u64 = 0x0_9000_0000;
    assert_eq!(shard_for_phys(N2_BASE), 2);
    assert_eq!(shard_for_phys(N15_BASE), 15);
    assert_eq!(shard_for_phys(FALLBACK0_PHYS), 0);

    const PER_SHARD: usize = 8;
    for i in 0..PER_SHARD {
        lru_anon_account_add_sync(N2_BASE + (i as u64) * 0x1000, false, true, 1);
        lru_anon_account_add_sync(N15_BASE + (i as u64) * 0x1000, false, true, 1);
    }
    drain_all_pagevecs();

    // 8 budget-1 aging calls must split strictly 4/4 between shard 2 and shard 15.
    for _ in 0..8 {
        let (sc, dm) = lru_age_active_counted(1);
        assert_eq!((sc, dm), (1, 1));
    }
    assert_eq!(lru_anon_pages_in_range(N2_BASE, PER_SHARD), (4, 4));
    assert_eq!(lru_anon_pages_in_range(N15_BASE, PER_SHARD), (4, 4));

    // 8 budget-1 inactive scans must likewise split 4/4 between shard 2 and shard 15.
    let mut hits2 = 0usize;
    let mut hits15 = 0usize;
    let mut out = [0u64; 1];
    for _ in 0..8 {
        let scan = lru_scan_inactive_anon_candidates(1, &mut out);
        assert_eq!(scan.candidates, 1);
        if out[0] >= N2_BASE && out[0] < N2_BASE + (PER_SHARD as u64) * 0x1000 {
            hits2 += 1;
        } else if out[0] >= N15_BASE && out[0] < N15_BASE + (PER_SHARD as u64) * 0x1000 {
            hits15 += 1;
        } else {
            panic!("unexpected candidate phys {:#x}", out[0]);
        }
    }
    assert_eq!((hits2, hits15), (4, 4));

    // Once an out-of-range page actually lands in fallback shard 0, round-robin
    // aging and scanning must automatically include shard 0 too.
    lru_anon_account_add_sync(FALLBACK0_PHYS, false, true, 1);
    drain_all_pagevecs();
    let mut aged_fb0 = false;
    for _ in 0..6 {
        let _ = lru_age_active_counted(1);
        if lru_anon_pages_in_range(FALLBACK0_PHYS, 1) == (0, 1) {
            aged_fb0 = true;
            break;
        }
    }
    assert!(
        aged_fb0,
        "non-empty fallback shard 0 must be aged on nonzero-only SRAT topologies"
    );

    lru_anon_account_remove_sync(FALLBACK0_PHYS, 1);
    for i in 0..PER_SHARD {
        lru_anon_account_remove_sync(N2_BASE + (i as u64) * 0x1000, 1);
        lru_anon_account_remove_sync(N15_BASE + (i as u64) * 0x1000, 1);
    }
    drain_all_pagevecs();

    // Cross-shard batch insert into empty fallback shard 0 + shard 2 must also
    // refresh `LRU_SHARDS_NONEMPTY_MASK` so fallback shard 0 is immediately
    // reachable by aging and reclaim scanning.
    let batch_adds = [FALLBACK0_PHYS, N2_BASE];
    lru_anon_account_batch_sync(&batch_adds, &[], true);
    let mut aged_batch_fb0 = false;
    for _ in 0..6 {
        let _ = lru_age_active_counted(1);
        if lru_anon_pages_in_range(FALLBACK0_PHYS, 1) == (0, 1) {
            aged_batch_fb0 = true;
            break;
        }
    }
    assert!(
        aged_batch_fb0,
        "cross-shard batch insert into fallback shard 0 must be reachable by aging"
    );
    let mut scanned_batch_fb0 = false;
    for _ in 0..6 {
        let scan = lru_scan_inactive_anon_candidates(1, &mut out);
        if scan.candidates == 1 && out[0] == FALLBACK0_PHYS {
            scanned_batch_fb0 = true;
            break;
        }
    }
    assert!(
        scanned_batch_fb0,
        "cross-shard batch insert into fallback shard 0 must be reachable by inactive scans"
    );
    lru_anon_account_batch_sync(&[], &batch_adds, false);
    drain_all_pagevecs();
}

/// Regression test for the `BatchRemoveGuard` ABA window: if `lru_track_page`
/// passes its entry guard check while `BATCH_REMOVE_ACTIVE == 0`, then a full
/// `lru_untrack_page` enters, drains, removes, and drops `BatchRemoveGuard`
/// (returning `BATCH_REMOVE_ACTIVE` to 0) before `lru_track_page` publishes to
/// its per-CPU pagevec, `lru_track_page` must detect the `BATCH_REMOVE_EPOCH`
/// advance, roll back its stale insert, and never resurrect the untracked frame.
#[test]
fn lru_track_page_rolls_back_when_untrack_completes_before_publish() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    drain_all_pagevecs();

    const PHYS: u64 = 0x9100_0000;
    lru_anon_account_add_sync(PHYS, false, false, 1);
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 1));

    let mut untrack_ran = false;
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::Anon,
        || {
            // Simulate a complete `lru_untrack_page` cycle occurring after the
            // tracker passed its initial `BATCH_REMOVE_ACTIVE == 0` check and
            // before the tracker acquires `pv` to publish its insert.
            assert!(lru_untrack_page(PHYS));
            untrack_ran = true;
        },
        || {},
    );
    assert!(untrack_ran);

    // Flushing all pagevecs must NOT resurrect `PHYS`.
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (0, 0),
        "stale lru_track_page must roll back via BATCH_REMOVE_EPOCH and never resurrect an untracked frame"
    );
    // Rebalance anonymous residency accounting from the initial add above.
    lru_anon_account_remove_sync(PHYS, 1);
    drain_all_pagevecs();
}

/// Regression test for coalesced `Remove -> Insert(Anon)` (`reset_existing: true`)
/// followed by a newer `lru_track_page(..., File)`:
/// 1. Same-CPU and cross-CPU older `reset_existing` ops (`op_seq < start_seq`)
///    must NOT abort the newer `File` kind transition.
/// 2. A concurrent `Remove -> Insert(File)` queued AFTER a stale
///    `lru_track_page(..., Anon)` started (`op_seq >= start_seq`) MUST abort
///    the stale tracker so `File` is never clobbered back to `Anon`.
#[test]
fn coalesced_reset_existing_followed_by_kind_change_preserves_new_kind() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    let local_cpu = current_lru_cpu_id();
    let remote_cpu = (local_cpu + 1) % cpu_local::MAX_CPUS;

    // Case 1: same-CPU coalesced Remove -> Insert(Anon), then newer File track.
    const PHYS_LOCAL: u64 = 0x9200_0000;
    lru_anon_account_add_sync(PHYS_LOCAL, false, false, 1);
    drain_all_pagevecs();
    lru_anon_account_remove_sync(PHYS_LOCAL, 1);
    lru_track_page(PHYS_LOCAL, LruPageKind::Anon);
    lru_track_page(PHYS_LOCAL, LruPageKind::File);
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS_LOCAL, 1),
        (0, 0),
        "same-CPU newer File track after coalesced Remove->Insert(Anon) must classify frame as File"
    );
    assert!(lru_untrack_page(PHYS_LOCAL));

    // Case 2: cross-CPU coalesced Remove -> Insert(Anon) on remote_cpu, then newer File track on local_cpu.
    const PHYS_REMOTE: u64 = 0x9200_1000;
    lru_anon_account_add_sync(PHYS_REMOTE, false, false, 1);
    drain_all_pagevecs();
    with_cpu_pagevec(remote_cpu, |pv, slot| {
        let op = PagevecOp::Insert {
            phys_aligned: PHYS_REMOTE,
            kind: LruPageKind::Anon,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: true,
            anon_delta: 0,
        };
        pv.push(op);
        mark_slot_pending_locked(remote_cpu, slot, pv, op);
    });
    lru_track_page(PHYS_REMOTE, LruPageKind::File);
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS_REMOTE, 1),
        (0, 0),
        "cross-CPU newer File track after coalesced Remove->Insert(Anon) must classify frame as File"
    );
    assert!(lru_untrack_page(PHYS_REMOTE));
    lru_anon_account_remove_sync(PHYS_REMOTE, 1);
    drain_all_pagevecs();

    // Case 3: stale Anon track started BEFORE a concurrent Remove -> Insert(File)
    // on remote_cpu must observe the concurrent reset_existing epoch/seq and NOT
    // overwrite File back to Anon.
    const PHYS_CONCURRENT: u64 = 0x9200_2000;
    lru_anon_account_add_sync(PHYS_CONCURRENT, false, false, 1);
    drain_all_pagevecs();
    lru_track_page_with_hooks(
        PHYS_CONCURRENT,
        LruPageKind::Anon,
        || {
            with_cpu_pagevec(remote_cpu, |pv, slot| {
                let op = PagevecOp::Insert {
                    phys_aligned: PHYS_CONCURRENT,
                    kind: LruPageKind::File,
                    is_huge_2m: false,
                    active_hint: false,
                    pre_access: 0,
                    post_access: 0,
                    reset_existing: true,
                    anon_delta: 0,
                };
                pv.push(op);
                mark_slot_pending_locked(remote_cpu, slot, pv, op);
            });
            drain_all_pagevecs();
        },
        || {},
    );
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS_CONCURRENT, 1),
        (0, 0),
        "stale Anon track must not overwrite a concurrent Remove->Insert(File) recycle"
    );
    assert!(lru_untrack_page(PHYS_CONCURRENT));
    lru_anon_account_remove_sync(PHYS_CONCURRENT, 1);
    drain_all_pagevecs();
}
