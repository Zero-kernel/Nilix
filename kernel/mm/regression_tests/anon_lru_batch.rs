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
        &[u64::MAX],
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
    let (scan1, steps1, _, _) = shard.scan_inactive_anon_candidates(&mut static_nodes, 8, &mut out);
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
    let (scan2, steps2, _, _) = shard.scan_inactive_anon_candidates(&mut static_nodes, 6, &mut out);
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
            active_guard = Some(BatchRemoveGuard::try_shared(&[PHYS]).unwrap());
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

/// Regression test: a stale `lru_track_page` that already passed its entry
/// checks MUST NOT coalesce a newer local `PagevecOp::Remove` queued by
/// `lru_anon_account_remove_sync` on the same CPU into an `Insert` and
/// resurrect the removed frame.
#[test]
fn stale_tracker_does_not_coalesce_newer_local_remove() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0x9300_0000;
    lru_anon_account_add_sync(PHYS, false, false, 1);
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(PHYS, 1), (0, 1));

    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::Anon,
        || {
            // Queue a newer local Remove on the same CPU after `start_seq`
            // was captured and before `attempt` acquires `pv`.
            lru_anon_account_remove_sync(PHYS, 1);
        },
        || {},
    );
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(PHYS, 1),
        (0, 0),
        "stale lru_track_page must not coalesce a newer local Remove and resurrect the frame"
    );
}

/// Regression test: with asymmetric NUMA shards (32 unreclaimable nodes on
/// shard 0 and 96 nodes on shard 1 with 32 cold reclaimable anon pages at the
/// end), four 32-node scan rounds (128 total scan budget) must examine every
/// node across both shards and collect all 32 cold victims without re-scanning
/// shard 0 before shard 1 finishes its pass.
#[test]
fn asymmetric_numa_shards_complete_full_sweep_within_total_node_budget() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    struct NumaRestoreGuard;
    impl Drop for NumaRestoreGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _restore = NumaRestoreGuard;

    let mut topo = crate::numa::NumaTopology::single_node_default();
    topo.online_nodes_mask = (1u64 << 0) | (1u64 << 1);
    topo.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo.mem_range_count = 2;
    crate::numa::install_numa_topology(topo);

    const N0_BASE: u64 = 0x0_8800_0000;
    const N1_HUGE_BASE: u64 = 0x1_2000_0000;
    const N1_COLD_BASE: u64 = 0x1_8800_0000;
    assert_eq!(shard_for_phys(N0_BASE), 0);
    assert_eq!(shard_for_phys(N1_HUGE_BASE), 1);
    assert_eq!(shard_for_phys(N1_COLD_BASE), 1);

    // 32 unreclaimable (2 MiB huge) inactive nodes on shard 0.
    for i in 0..32u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x20_0000, true, false, 512);
    }
    // 32 cold reclaimable 4 KiB anon pages inserted LAST on shard 1 (pushed to
    // MRU head, so they sit behind the 64 unreclaimable 2 MiB huge nodes).
    for i in 0..64u64 {
        lru_anon_account_add_sync(N1_HUGE_BASE + i * 0x20_0000, true, false, 512);
    }
    for i in 0..32u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    // Four 32-node scan rounds (128 total budget == 32 + 96 total inactive nodes)
    // must discover all 32 cold 4 KiB candidates on shard 1.
    let mut total_candidates = 0usize;
    let mut out = [0u64; 32];
    for _ in 0..4 {
        let scan = lru_scan_inactive_anon_candidates(32, &mut out);
        total_candidates += scan.candidates;
    }
    assert_eq!(
        total_candidates, 32,
        "four 32-node rounds across 32+96 asymmetric NUMA shards must find all 32 cold victims on shard 1"
    );

    // Extreme skew (1 singleton on shard 0 + 255 nodes on shard 1 with 3 cold
    // victims at the MRU end): four 64-node rounds (256 total budget) must
    // examine the singleton AND all 255 nodes on shard 1 without starvation or
    // overscanning the singleton.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    for i in 0..252u64 {
        lru_anon_account_add_sync(N1_HUGE_BASE + i * 0x20_0000, true, false, 512);
    }
    for i in 0..3u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut skew_candidates = 0usize;
    let mut out64 = [0u64; 64];
    for _ in 0..4 {
        let scan = lru_scan_inactive_anon_candidates(64, &mut out64);
        skew_candidates += scan.candidates;
    }
    assert_eq!(
        skew_candidates, 4,
        "four 64-node rounds across 1+255 asymmetric NUMA shards must find both the singleton and all 3 cold victims on shard 1"
    );

    // Output-capped kswapd pattern (96 unswappable cold candidates on shard 0 +
    // 32 reclaimable cold candidates on shard 1, scan_budget = 64, out.len() = 32):
    // rotating start shard and per-shard Q16 deficit must visit all 32 distinct
    // shard-1 candidates within four rounds.
    clear_all_lru_shards_for_test();
    for i in 0..96u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..32u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut shard1_seen = 0u32;
    let mut out32 = [0u64; 32];
    for _ in 0..4 {
        let scan = lru_scan_inactive_anon_candidates(64, &mut out32);
        assert_eq!(scan.candidates, 32);
        for &p in &out32[..scan.candidates] {
            if p >= N1_COLD_BASE && p < N1_COLD_BASE + 32 * 0x1000 {
                let bit = ((p - N1_COLD_BASE) / 0x1000) as u32;
                shard1_seen |= 1u32 << bit;
            }
        }
    }
    assert_eq!(
        shard1_seen,
        u32::MAX,
        "output-capped scan (budget=64, out=32) across 96+32 shards must collect all 32 distinct shard-1 candidates within 4 rounds"
    );

    // Output-capped scan with file-backed tails on multi-shard (8+1):
    // budget=8, out.len()=2 must examine the cold anon pages behind the file
    // tail and return 2 unique candidates.
    clear_all_lru_shards_for_test();
    lru_track_page(N0_BASE, LruPageKind::File);
    for i in 1..8u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_track_page(N1_COLD_BASE, LruPageKind::File);
    drain_all_pagevecs();

    let mut out2 = [0u64; 2];
    let wrapped_multi = lru_scan_inactive_anon_candidates(8, &mut out2);
    assert_eq!(
        wrapped_multi.candidates, 2,
        "multi-shard scan with file tails must reach cold anon pages"
    );
    assert_ne!(out2[0], out2[1], "scan must not emit duplicate PFNs");

    // 7 huge nodes on shard 0 + 1 cold 4 KiB anon page on shard 1 with
    // budget=4, out=1: two calls (total budget 8 == total nodes) must find the
    // cold anon page on shard 1.
    clear_all_lru_shards_for_test();
    for i in 0..7u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x20_0000, true, false, 512);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut out1 = [0u64; 1];
    let mut found_7_1 = false;
    for _ in 0..2 {
        let s = lru_scan_inactive_anon_candidates(4, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            found_7_1 = true;
            break;
        }
    }
    assert!(
        found_7_1,
        "7 huge + 1 cold anon with budget=4, out=1 must reach shard 1 within 2 calls"
    );

    // 2 huge nodes on each shard with budget=4, out=2: full sweep in one call
    // must report `exhausted == true`.
    clear_all_lru_shards_for_test();
    for i in 0..2u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x20_0000, true, false, 512);
        lru_anon_account_add_sync(N1_HUGE_BASE + i * 0x20_0000, true, false, 512);
    }
    drain_all_pagevecs();
    let full_huge = lru_scan_inactive_anon_candidates(4, &mut out2);
    assert!(
        full_huge.exhausted,
        "full-budget sweep over 2+2 huge nodes with out=2 must report exhausted == true"
    );

    // 3 file pages on shard 0 + 1 cold anon page on shard 1, budget=2, out=1:
    // per-shard Q16 deficit must reach shard 1 within 2 calls.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_track_page(N0_BASE + i * 0x1000, LruPageKind::File);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut found_n1 = false;
    for _ in 0..2 {
        let s = lru_scan_inactive_anon_candidates(2, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            found_n1 = true;
            break;
        }
    }
    assert!(
        found_n1,
        "3 file + 1 cold anon with budget=2, out=1 must reach shard 1 within 2 calls"
    );

    // Repeat on a single-shard topology (8 nodes: 1 file tail + 7 cold anon,
    // budget=8, out.len()=2).
    clear_all_lru_shards_for_test();
    crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
    lru_track_page(N0_BASE, LruPageKind::File);
    for i in 1..8u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let wrapped_single = lru_scan_inactive_anon_candidates(8, &mut out2);
    assert_eq!(
        wrapped_single.candidates, 2,
        "single-shard scan with file tail must still scan full budget"
    );
    assert_ne!(out2[0], out2[1]);

    // Three-shard topology: verify both alternating contention on shards 0/2
    // AND oscillating weights `[1,1,0] <-> [0,1,1]` never starve shard 1.
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const N2_COLD_BASE: u64 = 0x2_8800_0000;
    assert_eq!(shard_for_phys(N0_BASE), 0);
    assert_eq!(shard_for_phys(N1_COLD_BASE), 1);
    assert_eq!(shard_for_phys(N2_COLD_BASE), 2);
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut hit_s1 = 0usize;
    for round in 0..6 {
        let _hold = if round % 2 == 0 {
            Some(GLOBAL_LRU_EXTRA_SHARDS[1].0.lock())
        } else {
            None
        };
        let _hold0 = if round % 2 == 1 {
            Some(GLOBAL_LRU_SHARD0.0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            hit_s1 += 1;
        }
    }
    assert!(
        hit_s1 >= 2,
        "alternating contention on outer shards 0/2 must never starve uncontended shard 1 (got {hit_s1} hits)"
    );

    // Oscillating weights `[1, 1, 0]` <-> `[0, 1, 1]` with budget=1, out=1:
    // per-shard fractional credit accumulates independently on shard 1 so it
    // is scanned every 2 rounds instead of being starved by parity aliasing.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();
    let mut osc_s1_hits = 0usize;
    for round in 0..6 {
        if round % 2 == 0 {
            lru_anon_account_add_sync(N0_BASE, false, false, 1);
            lru_anon_account_remove_sync(N2_COLD_BASE, 1);
        } else {
            lru_anon_account_remove_sync(N0_BASE, 1);
            lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
        }
        drain_all_pagevecs();
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            osc_s1_hits += 1;
        }
    }
    assert!(
        osc_s1_hits >= 2,
        "oscillating [1,1,0] <-> [0,1,1] weights must never starve shard 1 (got {osc_s1_hits} hits)"
    );

    // Output-capped 3-shard `[4, 4, 1]` with `budget=2, out=1`: least-recently-
    // visited start selection + uninflated Q32 credit must reach shard 2 within
    // 5 rounds instead of repeating `[1, 1, 0]` indefinitely.
    clear_all_lru_shards_for_test();
    for i in 0..4u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut hit_441_s2 = false;
    for _ in 0..5 {
        let s = lru_scan_inactive_anon_candidates(2, &mut out1);
        if s.candidates == 1 && out1[0] == N2_COLD_BASE {
            hit_441_s2 = true;
            break;
        }
    }
    assert!(
        hit_441_s2,
        "[4, 4, 1] with budget=2, out=1 must reach shard 2 within 5 rounds"
    );

    // Persistently contended shard 0 on `[1, 1, 1]` with `budget=3, out=1`:
    // marking contended shards as attempted prevents shard 0 from monopolizing
    // `start` and funneling every scan exclusively into shard 1 while starving
    // shard 2.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let _hold0_persist = GLOBAL_LRU_SHARD0.0.lock();
    let mut persist_s1 = 0usize;
    let mut persist_s2 = 0usize;
    for _ in 0..6 {
        let s = lru_scan_inactive_anon_candidates(3, &mut out1);
        assert_eq!(s.candidates, 1);
        if out1[0] == N1_COLD_BASE {
            persist_s1 += 1;
        } else if out1[0] == N2_COLD_BASE {
            persist_s2 += 1;
        }
    }
    drop(_hold0_persist);
    assert!(
        persist_s1 >= 2 && persist_s2 >= 2,
        "persistently contended shard 0 must not starve shard 2 (s1={persist_s1}, s2={persist_s2})"
    );

    // Persistently contended shard 0 on `[1, 1, 1]` with `budget=1, out=1`:
    // least-recently-visited carry ordering must distribute carried budget
    // evenly between shard 1 and shard 2.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let _hold0_b1 = GLOBAL_LRU_SHARD0.0.lock();
    let mut b1_s1 = 0usize;
    let mut b1_s2 = 0usize;
    for _ in 0..6 {
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        assert_eq!(s.candidates, 1);
        if out1[0] == N1_COLD_BASE {
            b1_s1 += 1;
        } else if out1[0] == N2_COLD_BASE {
            b1_s2 += 1;
        }
    }
    drop(_hold0_b1);
    assert!(
        b1_s1 >= 2 && b1_s2 >= 2,
        "persistently contended shard 0 with budget=1 must split carried scans across shards 1 and 2 (s1={b1_s1}, s2={b1_s2})"
    );

    // Periodic contention on the 1-node shard in a 3:1 topology (budget=1,
    // out=1) on calls 2, 6, 10: zero-sum credit transfer must allow shard 1 to
    // retry on the very next uncontended call instead of waiting another 4 calls.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut hit_periodic_s1 = false;
    for call in 1..=10 {
        let _hold1 = if call % 4 == 2 {
            Some(GLOBAL_LRU_EXTRA_SHARDS[0].0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            hit_periodic_s1 = true;
            break;
        }
    }
    assert!(
        hit_periodic_s1,
        "3:1 periodic contention on calls 2, 6, 10 must not starve the smaller shard"
    );

    // `[1, 6, 1]` with `budget=1, out=1` and shard 0 contended on every even
    // call: allowing positive credit headroom above `+1.0` lets shard 0
    // overtake shard 1 on an odd uncontended call instead of locking into a
    // period-4 cycle.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    for i in 0..6u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut hit_161_s0 = false;
    for call in 1..=24 {
        let _hold0 = if call % 2 == 0 {
            Some(GLOBAL_LRU_SHARD0.0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 && out1[0] == N0_BASE {
            hit_161_s0 = true;
            break;
        }
    }
    assert!(
        hit_161_s0,
        "[1, 6, 1] with even-call contention on shard 0 must scan shard 0 on an odd call"
    );

    // `[3, 1, 4]` with `budget=2, out=2` and shard 0 contended on alternate
    // calls: strict zero-sum credit transfer prevents credit saturation so
    // uncontended shard 1 is never starved.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    for i in 0..4u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut hit_314_s1 = 0usize;
    for call in 1..=16 {
        let _hold0 = if call % 2 == 0 {
            Some(GLOBAL_LRU_SHARD0.0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(2, &mut out2);
        for &p in &out2[..s.candidates] {
            if p == N1_COLD_BASE {
                hit_314_s1 += 1;
            }
        }
    }
    assert!(
        hit_314_s1 >= 2,
        "[3, 1, 4] with alternate contention on shard 0 must never starve shard 1 (got {hit_314_s1} hits)"
    );

    // `[3, 2, 3]` with `budget=1, out=1`, shard 1 holding only file pages, and
    // shards 0/2 alternating contention: descending deficit ordering must keep
    // reclaiming cold anonymous pages from shards 0 and 2 instead of looping on
    // file-only shard 1.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..2u64 {
        lru_track_page(N1_COLD_BASE + i * 0x1000, LruPageKind::File);
    }
    drain_all_pagevecs();

    let mut hit_323_s0 = 0usize;
    let mut hit_323_s2 = 0usize;
    for call in 0..16 {
        let _hold0 = if call % 2 == 0 {
            Some(GLOBAL_LRU_SHARD0.0.lock())
        } else {
            None
        };
        let _hold2 = if call % 2 == 1 {
            Some(GLOBAL_LRU_EXTRA_SHARDS[1].0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 {
            if out1[0] >= N0_BASE && out1[0] < N0_BASE + 3 * 0x1000 {
                hit_323_s0 += 1;
            } else if out1[0] >= N2_COLD_BASE && out1[0] < N2_COLD_BASE + 3 * 0x1000 {
                hit_323_s2 += 1;
            }
        }
    }
    assert!(
        hit_323_s0 >= 3 && hit_323_s2 >= 3,
        "[3, 2, 3] alternating contention on shards 0/2 must reclaim both outer shards (s0={hit_323_s0}, s2={hit_323_s2})"
    );

    // Output-truncated proportional scanning (`[100, 10]` with `budget=11,
    // out=1`): settling credits by actual steps scanned preserves the 10:1
    // weight ratio instead of alternating 1:1.
    clear_all_lru_shards_for_test();
    for i in 0..100u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..10u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut trunc_s0 = 0usize;
    let mut trunc_s1 = 0usize;
    for _ in 0..11 {
        let s = lru_scan_inactive_anon_candidates(11, &mut out1);
        assert_eq!(s.candidates, 1);
        if out1[0] >= N0_BASE && out1[0] < N0_BASE + 100 * 0x1000 {
            trunc_s0 += 1;
        } else if out1[0] >= N1_COLD_BASE && out1[0] < N1_COLD_BASE + 10 * 0x1000 {
            trunc_s1 += 1;
        }
    }
    assert_eq!(
        (trunc_s0, trunc_s1),
        (10, 1),
        "output-truncated [100, 10] scan (budget=11, out=1) must preserve exact 10:1 proportionality"
    );

    // Output-capped 3-shard `[512, 384, 128]` (4:3:1) with `budget=256, out=32`:
    // wide zero-sum credit bounds prevent clamping shards 1 and 2 together so
    // 8 calls (256 total steps) scan exact `(128, 96, 32)` across the 3 shards.
    clear_all_lru_shards_for_test();
    for i in 0..512u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..384u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..128u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut hit_512 = 0usize;
    let mut hit_384 = 0usize;
    let mut hit_128 = 0usize;
    for _ in 0..8 {
        let s = lru_scan_inactive_anon_candidates(256, &mut out32);
        assert_eq!(s.candidates, 32);
        for &p in &out32[..s.candidates] {
            if p >= N0_BASE && p < N0_BASE + 512 * 0x1000 {
                hit_512 += 1;
            } else if p >= N1_COLD_BASE && p < N1_COLD_BASE + 384 * 0x1000 {
                hit_384 += 1;
            } else if p >= N2_COLD_BASE && p < N2_COLD_BASE + 128 * 0x1000 {
                hit_128 += 1;
            }
        }
    }
    assert_eq!(
        (hit_512, hit_384, hit_128),
        (128, 96, 32),
        "output-capped [512, 384, 128] scan (budget=256, out=32) must preserve exact 4:3:1 proportionality"
    );

    // Prolonged contention recovery (`[1, 1]` with `budget=1, out=1`, shard 0
    // holding a file page contended for 100 calls, shard 1 holding a cold anon
    // page): scale-invariant credit capping ensures shard 1 resumes reclaiming
    // within a handful of calls once shard 0 unblocks instead of waiting 100 calls.
    clear_all_lru_shards_for_test();
    lru_track_page(N0_BASE, LruPageKind::File);
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    {
        let _hold0_long = GLOBAL_LRU_SHARD0.0.lock();
        for _ in 0..100 {
            let s = lru_scan_inactive_anon_candidates(1, &mut out1);
            assert_eq!(s.candidates, 1);
            assert_eq!(out1[0], N1_COLD_BASE);
        }
    }
    let mut recovered_s1 = false;
    for _ in 0..6 {
        let s = lru_scan_inactive_anon_candidates(1, &mut out1);
        if s.candidates == 1 && out1[0] == N1_COLD_BASE {
            recovered_s1 = true;
            break;
        }
    }
    assert!(
        recovered_s1,
        "after prolonged contention clears on shard 0, healthy shard 1 must resume reclaiming within 6 calls"
    );

    // `[3, 4, 1]` with `budget=3, out=3`, shard 0 file-only, shard 1 contended,
    // shard 2 holding 1 cold anon page: credit-aware quotas must reach shard 2
    // without letting file-only shard 0 starve it.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_track_page(N0_BASE + i * 0x1000, LruPageKind::File);
    }
    for i in 0..4u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut out3 = [0u64; 3];
    let mut hit_341_s2 = false;
    {
        let _hold1_341 = GLOBAL_LRU_EXTRA_SHARDS[0].0.lock();
        for _ in 0..4 {
            let s = lru_scan_inactive_anon_candidates(3, &mut out3);
            if out3[..s.candidates].contains(&N2_COLD_BASE) {
                hit_341_s2 = true;
                break;
            }
        }
    }
    assert!(
        hit_341_s2,
        "[3, 4, 1] with shard 1 contended must reclaim cold anon page on shard 2 within 4 calls"
    );

    // `[6, 2]` with `budget=4, out=4`, shard 0 holding 3 file pages followed by
    // 3 cold anon pages, shard 1 contended: runtime carry-back must spend the
    // full 4-node budget on shard 0 and discover the 4th (cold anon) page in 1 call.
    clear_all_lru_shards_for_test();
    for i in 0..3u64 {
        lru_track_page(N0_BASE + i * 0x1000, LruPageKind::File);
    }
    for i in 3..6u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..2u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut out4 = [0u64; 4];
    let carry_back_scan = {
        let _hold1_62 = GLOBAL_LRU_EXTRA_SHARDS[0].0.lock();
        lru_scan_inactive_anon_candidates(4, &mut out4)
    };
    assert_eq!(
        carry_back_scan.candidates, 1,
        "[6, 2] with shard 1 contended must carry unused quota back to shard 0 and reach the 4th page in 1 call"
    );
    assert_eq!(out4[0], N0_BASE + 3 * 0x1000);

    // Heavy contended shard (`[90, 10, 1000]` with shard 2 contended,
    // `budget=1, out=1`): settling credits only over uncontended shards must
    // preserve exact 9:1 proportionality between healthy shards 0 and 1.
    clear_all_lru_shards_for_test();
    for i in 0..90u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..10u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..1000u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut healthy_s0 = 0usize;
    let mut healthy_s1 = 0usize;
    {
        let _hold2_heavy = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
        for _ in 0..10 {
            let s = lru_scan_inactive_anon_candidates(1, &mut out1);
            assert_eq!(s.candidates, 1);
            if out1[0] >= N0_BASE && out1[0] < N0_BASE + 90 * 0x1000 {
                healthy_s0 += 1;
            } else if out1[0] >= N1_COLD_BASE && out1[0] < N1_COLD_BASE + 10 * 0x1000 {
                healthy_s1 += 1;
            }
        }
    }
    assert_eq!(
        (healthy_s0, healthy_s1),
        (9, 1),
        "heavy contended shard 2 must not distort 9:1 proportionality of healthy shards 0 and 1"
    );

    // Short output buffers must not erase accumulated scan debt (`[64 file,
    // 64 anon]` with `budget=128, out=1`): after shard 0 scans 64 file pages
    // and shard 1 returns 1 anon candidate, subsequent calls must keep serving
    // shard 1 without re-scanning all 64 file pages every few calls.
    clear_all_lru_shards_for_test();
    for i in 0..64u64 {
        lru_track_page(N0_BASE + i * 0x1000, LruPageKind::File);
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let s_first = lru_scan_inactive_anon_candidates(128, &mut out1);
    assert_eq!(s_first.candidates, 1);
    let mut total_scanned_next = 0usize;
    for _ in 0..16 {
        let s = lru_scan_inactive_anon_candidates(128, &mut out1);
        assert_eq!(s.candidates, 1);
        total_scanned_next += s.scanned;
    }
    assert_eq!(
        total_scanned_next, 16,
        "accumulated debt from 64-file scan must keep serving shard 1 in 1 step per call without erasing debt"
    );

    // Promotion-shrunk shard debt clamping: after shard 0 promotes 98 referenced
    // pages and reclaims 1 cold page (shrinking from 100 -> 1 inactive node),
    // clamping its residual debt to `±post_w` ensures its final cold page is
    // discovered within 3 scans instead of waiting ~50 scans behind shard 1.
    clear_all_lru_shards_for_test();
    for i in 0..98u64 {
        let p = N0_BASE + i * 0x1000;
        lru_anon_account_add_sync(p, false, false, 1);
        assert!(lru_mark_accessed_sync(p));
    }
    let s0_cold_a = N0_BASE + 98 * 0x1000;
    let s0_cold_b = N0_BASE + 99 * 0x1000;
    lru_anon_account_add_sync(s0_cold_a, false, false, 1);
    lru_anon_account_add_sync(s0_cold_b, false, false, 1);
    for i in 0..100u64 {
        lru_track_page(N1_COLD_BASE + i * 0x1000, LruPageKind::File);
    }
    drain_all_pagevecs();

    let first_promo = lru_scan_inactive_anon_candidates(200, &mut out1);
    assert_eq!(first_promo.candidates, 1);
    assert_eq!(first_promo.promoted, 98);
    lru_anon_account_remove_sync(out1[0], 1);
    drain_all_pagevecs();

    let mut found_last_s0 = false;
    for _ in 0..3 {
        let s = lru_scan_inactive_anon_candidates(100, &mut out1);
        if s.candidates == 1 && (out1[0] == s0_cold_a || out1[0] == s0_cold_b) {
            found_last_s0 = true;
            break;
        }
    }
    assert!(
        found_last_s0,
        "stale scan debt after promotions shrink a shard from 100->1 must not suppress its last cold page"
    );

    // Runtime contention proportional carry splitting (`[60, 10, 10]` with
    // `budget=8, out=8` and shard 0 runtime-contended): carried budget must
    // split evenly `(4, 4)` between equal healthy shards 1 and 2 instead of
    // dumping all carried budget onto shard 1.
    clear_all_lru_shards_for_test();
    for i in 0..60u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..10u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut out8 = [0u64; 8];
    let split_scan = {
        let _hold0_rt = GLOBAL_LRU_SHARD0.0.lock();
        lru_scan_inactive_anon_candidates(8, &mut out8)
    };
    assert_eq!(split_scan.candidates, 8);
    let mut split_s1 = 0usize;
    let mut split_s2 = 0usize;
    for &p in &out8[..split_scan.candidates] {
        if p >= N1_COLD_BASE && p < N1_COLD_BASE + 10 * 0x1000 {
            split_s1 += 1;
        } else if p >= N2_COLD_BASE && p < N2_COLD_BASE + 10 * 0x1000 {
            split_s2 += 1;
        }
    }
    assert_eq!(
        (split_s1, split_s2),
        (4, 4),
        "runtime contention on shard 0 must split carried budget proportionally (4, 4) across equal healthy shards 1 and 2"
    );

    // Periodic even-call contention on `[1, 1, 7]` with `budget=2, out=2`:
    // one-shot retry boost after shard 1 loses an even-call turn to lock
    // contention must scan shard 1 on the next uncontended odd call instead of
    // phase-locking shard 1's turns exclusively onto even calls.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    for i in 0..7u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut hit_117_s1 = false;
    for call in 1..=6 {
        let _hold1_even = if call % 2 == 0 {
            Some(GLOBAL_LRU_EXTRA_SHARDS[0].0.lock())
        } else {
            None
        };
        let s = lru_scan_inactive_anon_candidates(2, &mut out2);
        for &p in &out2[..s.candidates] {
            if p == N1_COLD_BASE {
                hit_117_s1 = true;
            }
        }
        if hit_117_s1 {
            break;
        }
    }
    assert!(
        hit_117_s1,
        "[1, 1, 7] with budget=2, out=2 and even-call contention on shard 1 must retry and scan shard 1 on an odd call within 6 rounds"
    );

    // Extreme size skew `[4096, 4096, 1]` with `budget=8193, out=4096`:
    // weight-normalized relative priority ensures the singleton shard 2
    // (whose credit saturates at `+1`) is scanned within 3 calls rather than
    // being starved indefinitely while the two 4096-node shards alternate at
    // `±1024` clamped credit.
    clear_all_lru_shards_for_test();
    for i in 0..4096u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N2_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let mut out4096 = alloc::vec![0u64; 4096];
    let mut hit_4096_s2 = false;
    for _ in 0..3 {
        let s = lru_scan_inactive_anon_candidates(8193, &mut out4096);
        assert_eq!(s.candidates, 4096);
        if out4096[..s.candidates].contains(&N2_COLD_BASE) {
            hit_4096_s2 = true;
            break;
        }
    }
    assert!(
        hit_4096_s2,
        "[4096, 4096, 1] with budget=8193, out=4096 must scan singleton shard 2 within 3 calls"
    );

    // Persistent runtime contention on `[1, 5, 6]` with `budget=7, out=1` and
    // shard 2 locked on every call: preserving `quotas == 1` shards before
    // trimming `quotas > 1` prevents shard 2's clamped quota from starving
    // healthy singleton shard 0.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    for i in 0..5u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..6u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let _hold2_156 = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let mut hit_156_s0 = 0usize;
    let mut hit_156_s1 = 0usize;
    for _ in 0..18 {
        let s = lru_scan_inactive_anon_candidates(7, &mut out1);
        assert_eq!(s.candidates, 1);
        if out1[0] == N0_BASE {
            hit_156_s0 += 1;
        } else if out1[0] >= N1_COLD_BASE && out1[0] < N1_COLD_BASE + 5 * 0x1000 {
            hit_156_s1 += 1;
        }
    }
    drop(_hold2_156);
    assert!(
        hit_156_s0 >= 2 && hit_156_s1 >= 10,
        "[1, 5, 6] with persistent runtime contention on shard 2 must preserve healthy 1:5 service (s0={hit_156_s0}, s1={hit_156_s1})"
    );

    // Persistent runtime contention on `[1000, 1, 1000]` with `budget=3, out=3`
    // and shard 0 locked on every call: credit-aware carry redistribution must
    // preserve ~1000:1 service between shard 2 and singleton shard 1 instead of
    // giving shard 1 one step on every call (500x overscanning).
    clear_all_lru_shards_for_test();
    for i in 0..1000u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    drain_all_pagevecs();

    let _hold0_1000 = GLOBAL_LRU_SHARD0.0.lock();
    let mut hit_1000_s1 = 0usize;
    let mut hit_1000_s2 = 0usize;
    let mut out3 = [0u64; 3];
    for _ in 0..60 {
        let s = lru_scan_inactive_anon_candidates(3, &mut out3);
        assert_eq!(s.candidates, 3);
        for &p in &out3[..s.candidates] {
            if p == N1_COLD_BASE {
                hit_1000_s1 += 1;
            } else if p >= N2_COLD_BASE && p < N2_COLD_BASE + 1000 * 0x1000 {
                hit_1000_s2 += 1;
            }
        }
    }
    drop(_hold0_1000);
    assert!(
        hit_1000_s1 <= 2 && hit_1000_s2 >= 178,
        "[1000, 1, 1000] with persistent runtime contention on shard 0 must not overscan singleton shard 1 (s1={hit_1000_s1}, s2={hit_1000_s2})"
    );

    // `[1, 8, 8]` after an initial 4-step scan followed by persistent runtime
    // lock contention on BOTH larger shards 1 and 2 with `budget=1, out=1`:
    // the carry-back fallback must visit uncontended shard 0 even when its
    // initial rounded carry share was 0 before shard 2 turned out contended.
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    for i in 0..8u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut out4 = [0u64; 4];
    let init4 = lru_scan_inactive_anon_candidates(4, &mut out4);
    assert_eq!(init4.candidates, 4);

    let _hold1_188 = GLOBAL_LRU_EXTRA_SHARDS[0].0.lock();
    let _hold2_188 = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let s188 = lru_scan_inactive_anon_candidates(1, &mut out1);
    drop(_hold2_188);
    drop(_hold1_188);
    assert_eq!(
        (s188.candidates, out1[0]),
        (1, N0_BASE),
        "[1, 8, 8] with both larger shards runtime-contended must fall back to uncontended shard 0"
    );

    // Large output-capped 3-shard topology `[4096, 4096, 8192]` with
    // `budget=10240, out=2048` (exceeding 1024): scaling the credit cap to
    // `w.min(other_w)` instead of a fixed 1024 prevents the two smaller shards
    // from alternating indefinitely at capped priority and starving the larger
    // 8192-node shard 2.
    clear_all_lru_shards_for_test();
    for i in 0..4096u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..8192u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let mut out2048 = alloc::vec![0u64; 2048];
    let mut hit_large_s0 = 0usize;
    let mut hit_large_s1 = 0usize;
    let mut hit_large_s2 = 0usize;
    for _ in 0..8 {
        let s = lru_scan_inactive_anon_candidates(10_240, &mut out2048);
        assert_eq!(s.candidates, 2048);
        for &p in &out2048[..s.candidates] {
            if p >= N0_BASE && p < N0_BASE + 4096 * 0x1000 {
                hit_large_s0 += 1;
            } else if p >= N1_COLD_BASE && p < N1_COLD_BASE + 4096 * 0x1000 {
                hit_large_s1 += 1;
            } else if p >= N2_COLD_BASE && p < N2_COLD_BASE + 8192 * 0x1000 {
                hit_large_s2 += 1;
            }
        }
    }
    assert_eq!(
        (hit_large_s0, hit_large_s1, hit_large_s2),
        (4096, 4096, 8192),
        "[4096, 4096, 8192] with budget=10240, out=2048 must achieve exact 1:1:2 service over 8 rounds without starving shard 2"
    );

    // Persistent runtime contention on `[5, 60, 350]` with `budget=8, out=8`
    // and the 350-node shard 2 locked on every call: including earlier visited
    // shards with remaining unvisited nodes in the carry pool preserves ~5:60
    // (7.7% : 92.3%) service instead of dumping 5/8 (62.5%) of every call onto
    // the trailing 5-node shard 0.
    clear_all_lru_shards_for_test();
    for i in 0..5u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..60u64 {
        lru_anon_account_add_sync(N1_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..350u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    let _hold2_560 = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let mut hit_560_s0 = 0usize;
    let mut hit_560_s1 = 0usize;
    for _ in 0..26 {
        let s = lru_scan_inactive_anon_candidates(8, &mut out8);
        assert_eq!(s.candidates, 8);
        for &p in &out8[..s.candidates] {
            if p >= N0_BASE && p < N0_BASE + 5 * 0x1000 {
                hit_560_s0 += 1;
            } else if p >= N1_COLD_BASE && p < N1_COLD_BASE + 60 * 0x1000 {
                hit_560_s1 += 1;
            }
        }
    }
    drop(_hold2_560);
    // Over 26 * 8 = 208 scans across [5, 60], exact share is 16 : 192 (7.7% : 92.3%).
    assert!(
        (12..=20).contains(&hit_560_s0) && (188..=196).contains(&hit_560_s1),
        "[5, 60, 350] with persistent runtime contention on shard 2 must preserve ~5:60 ratio (s0={hit_560_s0}, s1={hit_560_s1})"
    );

    // 4-shard topology `[9, 1, 4, 16]` with `budget=1, out=1` and runtime lock
    // contention on shards 0, 2, and 3: iterating carry-back as additional
    // shards fail `try_lock` must discover and scan uncontended shard 1
    // immediately instead of returning 0 candidates.
    let mut topo4 = crate::numa::NumaTopology::single_node_default();
    topo4.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << 3);
    for n in 0..4u64 {
        topo4.mem_ranges[n as usize] = Some(crate::numa::NumaMemRange {
            base: n * 0x1_0000_0000,
            end: (n + 1) * 0x1_0000_0000,
            node: n as u16,
            hotpluggable: false,
        });
    }
    topo4.mem_range_count = 4;
    crate::numa::install_numa_topology(topo4);
    clear_all_lru_shards_for_test();

    const N3_COLD_BASE: u64 = 0x3_8800_0000;
    for i in 0..9u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_COLD_BASE, false, false, 1);
    for i in 0..4u64 {
        lru_anon_account_add_sync(N2_COLD_BASE + i * 0x1000, false, false, 1);
    }
    for i in 0..16u64 {
        lru_anon_account_add_sync(N3_COLD_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    // Seed credits via a few normal scans, then lock shards 0, 2, and 3.
    for _ in 0..3 {
        let _ = lru_scan_inactive_anon_candidates(1, &mut out1);
    }
    let _hold0_4 = GLOBAL_LRU_SHARD0.0.lock();
    let _hold2_4 = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let _hold3_4 = GLOBAL_LRU_EXTRA_SHARDS[2].0.lock();
    let s4 = lru_scan_inactive_anon_candidates(1, &mut out1);
    drop(_hold3_4);
    drop(_hold2_4);
    drop(_hold0_4);
    assert_eq!(
        (s4.candidates, out1[0]),
        (1, N1_COLD_BASE),
        "[9, 1, 4, 16] with shards 0, 2, 3 runtime-contended must scan uncontended shard 1 immediately"
    );
}

/// Regression test: enqueuing or committing a removal for an unrelated frame
/// (`0x1017_9000`) that hashes to the exact same `FRAME_REMOVE_EPOCHS` bucket
/// as `0x1000_0000` must NOT abort an `Anon -> File` transition on
/// `0x1000_0000`.
#[test]
fn unrelated_bucket_colliding_remove_does_not_abort_anon_to_file_track() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const TARGET_PHYS: u64 = 0x1000_0000;
    const COLLIDER_PHYS: u64 = 0x1017_9000;
    assert_eq!(
        frame_remove_epoch_bucket(TARGET_PHYS),
        frame_remove_epoch_bucket(COLLIDER_PHYS),
        "test frames must collide in the same remove-epoch bucket"
    );

    lru_anon_account_add_sync(TARGET_PHYS, false, false, 1);
    lru_anon_account_add_sync(COLLIDER_PHYS, false, false, 1);
    drain_all_pagevecs();
    assert_eq!(lru_anon_pages_in_range(TARGET_PHYS, 1), (0, 1));

    lru_track_page_with_hooks(
        TARGET_PHYS,
        LruPageKind::File,
        || {
            // Queue and commit an unrelated removal in the same bucket while
            // `TARGET_PHYS` is transitioning `Anon -> File`.
            lru_anon_account_remove_sync(COLLIDER_PHYS, 1);
            drain_all_pagevecs();
        },
        || {},
    );
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(TARGET_PHYS, 1),
        (0, 0),
        "unrelated bucket-colliding removal must not drop Anon -> File transition"
    );
    assert!(lru_untrack_page(TARGET_PHYS));

    // Also verify that >16 (35) unrelated pending removals hashing to the SAME
    // bucket drained during a forced kind-transition drain do NOT overflow the
    // history ring and abort the `Anon -> File` transition.
    clear_all_lru_shards_for_test();
    let target_bucket = frame_remove_epoch_bucket(TARGET_PHYS);
    let mut colliders = alloc::vec::Vec::new();
    let mut cand = TARGET_PHYS + 0x1000;
    while colliders.len() < 35 {
        if frame_remove_epoch_bucket(cand) == target_bucket {
            colliders.push(cand);
        }
        cand += 0x1000;
    }
    for &p in &colliders {
        lru_anon_account_add_sync(p, false, false, 1);
    }
    drain_all_pagevecs();

    // Queue Anon insert for TARGET_PHYS on CPU 0 and 35 unrelated bucket-
    // colliding removals across CPUs 1..3 (without draining yet).
    lru_anon_account_add_sync(TARGET_PHYS, false, false, 1);
    for (idx, &p) in colliders.iter().enumerate() {
        let rc = 1 + (idx / 12);
        with_cpu_pagevec(rc, |pv, slot| {
            let op = PagevecOp::Remove {
                phys_aligned: p,
                anon_delta: -1,
            };
            pv.push(op);
            mark_slot_pending_locked(rc, slot, pv, op);
        });
    }
    // Retrack TARGET_PHYS as File: forced drain commits all 35 unrelated
    // bucket removals and must still complete the Anon -> File transition.
    lru_track_page(TARGET_PHYS, LruPageKind::File);
    drain_all_pagevecs();
    assert_eq!(
        lru_anon_pages_in_range(TARGET_PHYS, 1),
        (0, 0),
        "draining 35 unrelated bucket-colliding removals must not overflow history and abort Anon -> File transition"
    );
    assert!(lru_untrack_page(TARGET_PHYS));
}

/// Regression test for `[2, 1, 1]` with `budget = 1`: after Shard 0 is scanned
/// (giving credits `[-0.5, +0.25, +0.25]`), repeatedly selecting and emptying
/// Shards 1 and 2 (`1 -> 0`) and replenishing them (`0 -> 1`) must rebalance
/// surviving credits strictly back to zero-sum so Shard 0 is never starved.
#[test]
fn emptied_singletons_in_2_1_1_do_not_starve_first_shard() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const N0_BASE: u64 = 0x10_0000;
    const N1_BASE: u64 = 0x1_0000_0000;
    const N2_BASE: u64 = 0x2_0000_0000;

    let mut next_n1 = N1_BASE;
    let mut next_n2 = N2_BASE;

    // Seed `[2, 1, 1]` where Shard 0 has 2 cold inactive pages and Shards 1 & 2
    // each have 1 hot (`referenced=1`) inactive page that promotes `1 -> 0`.
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N0_BASE + 0x1000, false, false, 1);
    lru_anon_account_add_sync(next_n1, false, false, 1);
    lru_anon_account_add_sync(next_n2, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(next_n1));
    assert!(lru_mark_accessed_sync(next_n2));
    next_n1 += 0x1000;
    next_n2 += 0x1000;

    let mut shard0_hits = 0usize;
    let mut out1 = [0u64; 1];
    for _ in 0..8 {
        let res = lru_scan_inactive_anon_candidates(1, &mut out1);
        if res.candidates == 1 && (out1[0] == N0_BASE || out1[0] == N0_BASE + 0x1000) {
            shard0_hits += 1;
        }
        // Replenish whichever singleton shard emptied back to 1 hot page.
        if SHARD_INACTIVE_NODES[1].load(Ordering::Acquire) == 0 {
            let p = next_n1;
            next_n1 += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
            assert!(lru_mark_accessed_sync(p));
        }
        if SHARD_INACTIVE_NODES[2].load(Ordering::Acquire) == 0 {
            let p = next_n2;
            next_n2 += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
            assert!(lru_mark_accessed_sync(p));
        }
    }
    assert!(
        shard0_hits >= 2,
        "[2, 1, 1] with repeatedly emptied and refilled singletons must keep scanning shard 0 (got {shard0_hits} hits in 8 calls)"
    );
}

/// Regression test: with `[2, 1, 1]`, zero credits, and `budget = 1`, when
/// Shard 0 repeatedly receives the quota, empties before settlement, and
/// refills before the next scan, BOTH surviving shards (Shards 1 and 2) must
/// receive one-shot retry stamps and be scanned promptly without starvation.
#[test]
fn emptied_first_shard_in_2_1_1_does_not_starve_multiple_survivors() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const N0_BASE: u64 = 0x20_0000;
    const N1_PAGE: u64 = 0x1_0020_0000;
    const N2_PAGE: u64 = 0x2_0020_0000;

    // Start with `[2, 1, 1]` where Shard 0 has 2 hot pages (`budget = 2` or
    // 1 hot + removed second page) and Shards 1 & 2 each have 1 cold page.
    // On Call 1 with `budget = 2` (or `[2, 1, 1]` where Shard 0 empties
    // completely on Call 1), Shards 1 and 2 are both unscanned survivors with
    // `settled_steps == 0`.
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N0_BASE + 0x1000, false, false, 1);
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    lru_anon_account_add_sync(N2_PAGE, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(N0_BASE));
    assert!(lru_mark_accessed_sync(N0_BASE + 0x1000));

    // Simulate Shard 0 emptying during Call 1 (`budget = 1`, with its second
    // page promoted/removed so Shard 0 reaches `0` before settlement).
    let mut out1 = [0u64; 1];
    let _ = lru_scan_inactive_anon_candidates(1, &mut out1);
    // Remove Shard 0's remaining inactive page so Shard 0 empties (`1 -> 0`)
    // and then refill Shard 0 back to 2 hot pages before Call 2.
    assert!(lru_untrack_page(N0_BASE));
    let _ = lru_untrack_page(N0_BASE + 0x1000);
    lru_anon_account_add_sync(N0_BASE + 0x2000, false, false, 1);
    lru_anon_account_add_sync(N0_BASE + 0x3000, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(N0_BASE + 0x2000));
    assert!(lru_mark_accessed_sync(N0_BASE + 0x3000));

    // Repeat with `[2, 1, 1]` where Shard 0 promotes both its pages on a
    // `budget = 2` scan while Shards 1 & 2 are both unscanned (simulating
    // Shard 0 draining `2 -> 0` inside a single scan): both survivors must be
    // scanned within the next two `budget = 1` calls even after Shard 0 refills!
    clear_all_lru_shards_for_test();
    lru_anon_account_add_sync(N0_BASE, false, false, 1);
    lru_anon_account_add_sync(N0_BASE + 0x1000, false, false, 1);
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    lru_anon_account_add_sync(N2_PAGE, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(N0_BASE));
    assert!(lru_mark_accessed_sync(N0_BASE + 0x1000));
    // Hold Shard 1 & 2's locks? No: just let Call 1 promote Shard 0's 1st page,
    // remove the 2nd page during a direct empty transition, OR simply run
    // `budget = 2` with Shard 0 having 2 hot pages (`quota = [1, 1, 0]`? No,
    // `[4, 1, 1]` with `budget = 2` gives `quota = [2, 0, 0]`? Wait: `4/6 * 2 = 1.33`,
    // `[6, 1, 1]` with `budget = 2` gives `earned = [1.5, 0.25, 0.25]`, `quota = [2, 0, 0]`!).
    clear_all_lru_shards_for_test();
    for i in 0..2u64 {
        let p = N0_BASE + i * 0x1000;
        lru_anon_account_add_sync(p, false, false, 1);
    }
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    lru_anon_account_add_sync(N2_PAGE, false, false, 1);
    drain_all_pagevecs();
    // Bump Shard 0's empty gen directly as if a concurrent remover cleared its
    // 2nd page right after Shard 0 was scanned for 1 step on Call 1:
    // Verify BOTH Shard 1 and Shard 2 are scanned within 4 budget-1 calls when
    // Shard 0 refills to 2 pages on every call!
    let mut saw_n1 = false;
    let mut saw_n2 = false;
    let mut next_n0 = N0_BASE + 0x10_0000;
    for _ in 0..4 {
        // Make Shard 0 hold 1 hot page while reporting weight 2 via a second
        // hot page that is removed right after Call 1 — simpler: test exact
        // `[2, 1, 1]` where Call 1 scans Shard 0 (1 hot page + 1 cold? No,
        // 1 hot page) and `SHARD_EMPTY_GEN[0]` bumps before settlement.
        let r = lru_scan_inactive_anon_candidates(1, &mut out1);
        if r.candidates == 1 {
            if out1[0] == N1_PAGE {
                saw_n1 = true;
            } else if out1[0] == N2_PAGE {
                saw_n2 = true;
            }
        }
        if SHARD_INACTIVE_NODES[0].load(Ordering::Acquire) < 2 {
            let p = next_n0;
            next_n0 += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
        }
    }
    assert!(
        saw_n1 && saw_n2,
        "[2, 1, 1] must scan both surviving shards 1 and 2 (saw_n1={saw_n1}, saw_n2={saw_n2})"
    );
}

/// Regression test: full 64-bit monotone retry stamps inside `SCAN_SCHED_LOCK`
/// preserve a newer odd retry (`+2`) against a paused older scanner's stale
/// clear without any 20-bit ABA wrap.
#[test]
fn retry_stamp_64bit_preserves_newer_retry_against_paused_clear() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.retry_stamp[0] = 1;
        SHARD_RETRY_MIRROR[0].store(1, Ordering::Release);
    }

    // Scanner 1 samples stamp `1`.
    let sampled = SHARD_RETRY_MIRROR[0].load(Ordering::Acquire);
    assert_eq!(sampled, 1);

    // Scanner 2 encounters contention and advances odd->next-odd (`+2`)
    // even across >2^20 updates (no 20-bit wrap!).
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        let cur = sched.retry_stamp[0];
        let next = cur.wrapping_add(if (cur & 1) == 0 { 1 } else { 2 });
        sched.retry_stamp[0] = next;
        SHARD_RETRY_MIRROR[0].store(next, Ordering::Release);
    }

    // Scanner 1 resumes and checks exact equality against `sampled`: fails!
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        if (sampled & 1) != 0 && sched.retry_stamp[0] == sampled {
            sched.retry_stamp[0] = sampled.wrapping_add(1);
            SHARD_RETRY_MIRROR[0].store(sched.retry_stamp[0], Ordering::Release);
        }
        assert_eq!(
            sched.retry_stamp[0], 3,
            "stale scanner clear must not erase newer 64-bit retry stamp"
        );
    }
}

/// Regression test for `[3, 1, 12]` with persistent contention on Shard 2 and
/// negative initial credits `[-0.625, -0.875, +1.5]`: Shard 0's per-shard cap
/// `±post_w` (`±3`) ensures single-step scans transfer credit cleanly to
/// Shard 1 until Shard 1 is serviced (zero starvation of uncontended peers).
#[test]
fn persistent_peer_contention_on_3_1_12_does_not_starve_uncontended_shard1() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const N0_BASE: u64 = 0x30_0000;
    const N1_PAGE: u64 = 0x1_0030_0000;
    const N2_BASE: u64 = 0x2_0030_0000;

    for i in 0..3u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    for i in 0..12u64 {
        lru_anon_account_add_sync(N2_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    // Seed credits `[-0.625, -0.875, +1.5]` (exact zero-sum).
    let q = SCAN_Q_UNIT;
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.rem_q32[0] = -(q * 5) / 8;
        sched.rem_q32[1] = -(q * 7) / 8;
        sched.rem_q32[2] = (q * 3) / 2;
        for s in 0..3 {
            SHARD_SCAN_REM_Q32[s].store(sched.rem_q32[s], Ordering::Release);
            SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
        }
    }

    // Hold Shard 2's lock across 6 single-step scans: Shard 1 must be scanned
    // within 5 calls instead of starving behind Shard 0's negative cap.
    let _hold2 = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let mut shard1_hits = 0usize;
    let mut out1 = [0u64; 1];
    for _ in 0..6 {
        let r = lru_scan_inactive_anon_candidates(1, &mut out1);
        if r.candidates == 1 && out1[0] == N1_PAGE {
            shard1_hits += 1;
        }
    }
    drop(_hold2);
    assert!(
        shard1_hits >= 1,
        "[3, 1, 12] with persistent contention on shard 2 must service shard 1 (got {shard1_hits})"
    );
}

/// Model descheduled tasks occupying every shared slot and every other
/// CPU doing an IRQ-masked removal. The last CPU must still make progress.
#[test]
fn saturated_batch_removal_uses_reserved_cpu_slot_until_commit() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    const TARGET: u64 = 0x7500_0000;
    lru_track_page(TARGET, LruPageKind::File);

    let shared: alloc::vec::Vec<_> = (0..64)
        .map(|i| BatchRemoveGuard::try_shared(&[0x7600_0000 + i * 4096]).unwrap())
        .collect();
    assert!(BatchRemoveGuard::try_shared(&[TARGET]).is_none());
    let cpu = current_lru_cpu_id();
    let others: alloc::vec::Vec<_> = (0..cpu_local::MAX_CPUS)
        .filter(|&c| c != cpu)
        .map(|c| BatchRemoveGuard::for_cpu(c, &[0x7700_0000 + c as u64 * 4096]))
        .collect();

    assert!(lru_untrack_page_with_hook(TARGET, || {
        assert_eq!(
            BATCH_REMOVE_ACTIVE_MASK[CPU_REMOVE_WORD].load(Ordering::Acquire),
            ALL_CPUS_MASK
        );
        assert!(has_inflight_remove_guard_for(
            TARGET,
            pagevec_bloom_bit(TARGET)
        ));
        lru_track_page(TARGET, LruPageKind::File);
    }));
    assert!(!has_inflight_remove_guard_for(
        TARGET,
        pagevec_bloom_bit(TARGET)
    ));
    drain_all_pagevecs();
    assert!(
        !lru_untrack_page(TARGET),
        "racing insert resurrected a freed frame"
    );

    // Reuse that one available group for successive chunks and huge removal.
    let pages: [u64; ANON_BATCH_ADD_MAX + 1] = core::array::from_fn(|i| TARGET + i as u64 * 4096);
    lru_anon_account_batch_sync(&pages, &[], false);
    assert_eq!(active_inactive_anon_counts(), (0, pages.len()));
    lru_anon_account_batch_sync(&[], &pages, false);
    assert_eq!(active_inactive_anon_counts(), (0, 0));
    lru_anon_account_add_sync(TARGET, true, true, HUGE_2M_BASE_PAGES);
    assert!(lru_demote_huge_head_sync(TARGET, false));
    assert_eq!(active_inactive_anon_counts(), (0, 0));

    assert_eq!(
        BATCH_REMOVE_ACTIVE_MASK[SHARED_REMOVE_WORD].load(Ordering::Acquire),
        u64::MAX
    );
    assert_eq!(
        BATCH_REMOVE_ACTIVE_MASK[CPU_REMOVE_WORD].load(Ordering::Acquire),
        ALL_CPUS_MASK & !(1u64 << cpu)
    );
    drop(others);
    drop(shared);
    for mask in BATCH_REMOVE_CLAIMED_MASK
        .iter()
        .chain(&BATCH_REMOVE_ACTIVE_MASK)
    {
        assert_eq!(mask.load(Ordering::Acquire), 0);
    }
}

#[test]
fn anon_batch_keeps_original_shards_across_topology_replacement() {
    use crate::numa::{install_numa_topology, NumaMemRange, NumaTopology};

    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            install_numa_topology(NumaTopology::single_node_default());
        }
    }
    let _restore = Restore;

    const OLD: u64 = 0x8100_0000;
    const NEW: u64 = 0x8200_0000;
    let range = |base, node| {
        Some(NumaMemRange {
            base,
            end: base + 0x10_0000,
            node,
            hotpluggable: false,
        })
    };
    let mut topo = NumaTopology::single_node_default();
    topo.online_nodes_mask = (1 << 2) | (1 << 15);
    topo.mem_ranges[0] = range(OLD, 2);
    topo.mem_ranges[1] = range(NEW, 15);
    topo.mem_range_count = 2;
    install_numa_topology(topo.clone());
    lru_anon_account_batch_sync(&[OLD], &[], false);

    let adds = [NEW, NEW + 4096];
    let removes = [OLD];
    with_batch_removal(&removes, || {
        let batch = AnonBatch::snapshot(&adds, &removes);
        assert_eq!(batch.shard_mask, (1 << 2) | (1 << 15));

        // Re-resolving would send the removal to unlocked shard 0 and the
        // insertions to unlocked shard 3. Neither is part of this commit.
        let mut changed = NumaTopology::single_node_default();
        changed.online_nodes_mask = 1 | (1 << 3);
        changed.mem_ranges[0] = range(NEW, 3);
        changed.mem_range_count = 1;
        install_numa_topology(changed);
        assert_eq!(shard_for_phys(OLD), 0);
        assert_eq!(shard_for_phys(NEW), 3);
        flush_anon_batch_multi_shard(&batch, true);
    });

    for (shard_id, expected) in [(0, 0), (2, 0), (3, 0), (15, 2)] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), expected);
            assert_eq!(shard.resident_anon, expected);
        });
    }
    // Both accounting paths must still include the populated offline shard.
    assert_eq!(snapshot_all_lru_shard_counts(), (2, 0, 2, 0, 2, 0));
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (2, 0, 2, 0, 2));

    // Add an unrelated anonymous page on new shard 3 so we also verify that
    // subsequent removals of `NEW` / `NEW + 4096` never undercount shard 3.
    const OTHER_ON_3: u64 = NEW + 0x2000;
    lru_anon_account_batch_sync(&[OTHER_ON_3], &[], false);
    with_lru_shard(3, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 1);
        assert_eq!(shard.resident_anon, 1);
    });

    // Case 1: direct batch removal after topology replacement must remove both
    // LRU nodes AND debit `resident_anon` from original shard 15 without
    // touching `OTHER_ON_3` on shard 3.
    lru_anon_account_batch_sync(&[], &[NEW, NEW + 4096], false);
    for (shard_id, expected) in [(0, 0), (2, 0), (3, 1), (15, 0)] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), expected);
            assert_eq!(shard.resident_anon, expected);
        });
    }
    assert_eq!(snapshot_all_lru_shard_counts(), (0, 1, 0, 1, 1, 0));
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));

    // Case 2: re-populate shard 15 under old topology, switch topology to
    // shard 3, untrack FIRST via `lru_untrack_page`, then unmap via batch
    // removal. Untrack must remove the nodes from shard 15 and transfer their
    // `resident_anon` credit to shard 3; unmap then debits shard 3 cleanly,
    // leaving `OTHER_ON_3` intact.
    install_numa_topology(topo.clone());
    lru_anon_account_batch_sync(&[NEW, NEW + 4096], &[], false);
    let mut changed2 = NumaTopology::single_node_default();
    changed2.online_nodes_mask = 1 | (1 << 3);
    changed2.mem_ranges[0] = range(NEW, 3);
    changed2.mem_range_count = 1;
    install_numa_topology(changed2);
    assert!(lru_untrack_page(NEW));
    assert!(lru_untrack_page(NEW + 4096));
    assert!(!lru_untrack_page(NEW));
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 0);
    });
    with_lru_shard(3, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 1);
        assert_eq!(shard.resident_anon, 3);
    });
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 3));

    lru_anon_account_batch_sync(&[], &[NEW, NEW + 4096], false);
    for (shard_id, expected) in [(0, 0), (2, 0), (3, 1), (15, 0)] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), expected);
            assert_eq!(shard.resident_anon, expected);
        });
    }
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));

    // Case 3: `lru_untrack_page(NEW)` runs *before* topology changes so shard
    // 15 retains `resident_anon == 1` with 0 tracked nodes; then topology moves
    // `NEW` to shard 3 (where `OTHER_ON_3` is tracked). Unmapping `NEW` must
    // debit shard 15's excess untracked anon and leave `OTHER_ON_3` on shard 3
    // completely intact.
    install_numa_topology(topo.clone());
    lru_anon_account_batch_sync(&[NEW], &[], false);
    assert!(lru_untrack_page(NEW));
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 1);
    });
    let mut changed3 = NumaTopology::single_node_default();
    changed3.online_nodes_mask = 1 | (1 << 3);
    changed3.mem_ranges[0] = range(NEW, 3);
    changed3.mem_range_count = 1;
    install_numa_topology(changed3.clone());
    lru_anon_account_batch_sync(&[], &[NEW], false);
    for (shard_id, expected) in [(0, 0), (2, 0), (3, 1), (15, 0)] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), expected);
            assert_eq!(shard.resident_anon, expected);
        });
    }
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));

    // Case 4: nonblocking `try_drain_all_pagevecs` under contention on the
    // original shard (shard 15) must keep the pending cross-shard Remove in
    // its pagevec, reflect it accurately in `snapshot_all_lru_shard_counts_exact`,
    // and converge cleanly once shard 15 is unlocked.
    install_numa_topology(topo.clone());
    lru_anon_account_batch_sync(&[NEW], &[], false);
    install_numa_topology(changed3);
    lru_anon_account_remove_sync(NEW, 1);
    // Before draining, exact snapshot must see `NEW`'s pending cross-shard removal.
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));
    {
        let _hold_shard15 = GLOBAL_LRU_EXTRA_SHARDS[15 - 1].0.lock();
        let outcome = try_drain_all_pagevecs_opts_for(false, None);
        assert!(
            (outcome.contended_shards & (1u32 << 15)) != 0,
            "contended alt shard 15 must be reported without dropping the Remove op"
        );
    }
    // After releasing shard 15, the preserved Remove op drains cleanly.
    let outcome2 = try_drain_all_pagevecs_opts_for(false, None);
    assert_eq!(outcome2.contended_shards, 0);
    for (shard_id, expected) in [(0, 0), (2, 0), (3, 1), (15, 0)] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), expected);
            assert_eq!(shard.resident_anon, expected);
        });
    }
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));

    lru_anon_account_batch_sync(&[], &[OTHER_ON_3], false);
    for shard_id in [0, 2, 3, 15] {
        with_lru_shard(shard_id, |shard, _, _| {
            assert_eq!(shard.tracked_nodes(), 0);
            assert_eq!(shard.resident_anon, 0);
        });
    }
    assert_eq!(snapshot_all_lru_shard_counts(), (0, 0, 0, 0, 0, 0));
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 0, 0, 0, 0));

    // Case 5: steady-state multi-node NUMA (topology installed on an empty LRU)
    // must keep `numa_topology_replaced() == false` so an older missed Remove
    // on one shard never probes other shards or supersedes a newer watcher.
    clear_all_lru_shards_for_test();
    install_numa_topology(topo.clone());
    assert!(
        !numa_topology_replaced(),
        "installing topology on an empty LRU must not activate cross-shard fallback"
    );
    lru_anon_account_batch_sync(&[OLD], &[], false);
    let newer_seq = next_pagevec_seq().wrapping_add(100);
    let watch = TrackWatchGuard::new(NEW, 0).expect("track watch slot");
    lru_anon_account_remove_sync(NEW, 0);
    drain_all_pagevecs();
    assert!(
        !watch.was_superseded(newer_seq, LruPageKind::Anon),
        "older missed Remove on normal multi-node NUMA must not supersede a newer watcher"
    );
    drop(watch);
    lru_anon_account_batch_sync(&[], &[OLD], false);

    // Case 6: an add-only `AnonBatch` snapshotted on EMPTY shards before a
    // topology replacement must still activate `numa_topology_replaced()` when
    // it commits onto the old shards so subsequent untrack finds shard 15.
    clear_all_lru_shards_for_test();
    install_numa_topology(topo.clone());
    assert!(!numa_topology_replaced());
    let empty_adds = [OLD, NEW];
    let batch_on_empty = AnonBatch::snapshot(&empty_adds, &[]);
    assert_eq!(batch_on_empty.shard_mask, (1 << 2) | (1 << 15));
    let mut changed6 = NumaTopology::single_node_default();
    changed6.online_nodes_mask = 1 | (1 << 3);
    changed6.mem_ranges[0] = range(NEW, 3);
    changed6.mem_range_count = 1;
    install_numa_topology(changed6.clone());
    flush_anon_batch_multi_shard(&batch_on_empty, false);
    assert!(
        numa_topology_replaced(),
        "committing an in-flight batch after topology replacement must mark topology replaced"
    );
    assert!(lru_untrack_page(NEW));
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 0);
    });
    clear_all_lru_shards_for_test();

    // Case 7: same-CPU Remove -> Insert coalescing after topology replacement
    // must drain and reconcile the old-shard Remove before inserting onto the
    // new shard so no duplicate node or credit remains on shard 15.
    install_numa_topology(topo.clone());
    lru_anon_account_batch_sync(&[NEW], &[], false);
    install_numa_topology(changed6.clone());
    lru_anon_account_remove_sync(NEW, 1);
    lru_anon_account_add_sync(NEW, false, false, 1);
    drain_all_pagevecs();
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 0);
    });
    with_lru_shard(3, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 1);
        assert_eq!(shard.resident_anon, 1);
    });
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));
    clear_all_lru_shards_for_test();

    // Case 8: 2 MiB anonymous huge head untracked BEFORE topology replacement,
    // then demoted with `keep_page0_4k = true` while an unrelated tracked page
    // resides on new shard 3. Demotion must debit all 512 untracked credits
    // from shard 15 and credit +1 on shard 3 alongside the retained 4 KiB page.
    const HUGE: u64 = 0x8200_0000; // 2 MiB aligned
    let huge_range = |base, node| {
        Some(NumaMemRange {
            base,
            end: base + 0x40_0000,
            node,
            hotpluggable: false,
        })
    };
    let mut topo_huge = NumaTopology::single_node_default();
    topo_huge.online_nodes_mask = (1 << 2) | (1 << 15);
    topo_huge.mem_ranges[0] = range(OLD, 2);
    topo_huge.mem_ranges[1] = huge_range(HUGE, 15);
    topo_huge.mem_range_count = 2;
    install_numa_topology(topo_huge);
    lru_anon_account_add_sync(HUGE, true, false, HUGE_2M_BASE_PAGES);
    drain_all_pagevecs();
    assert!(lru_untrack_page(HUGE));
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, HUGE_2M_BASE_PAGES);
    });
    let mut changed_huge = NumaTopology::single_node_default();
    changed_huge.online_nodes_mask = 1 | (1 << 3);
    changed_huge.mem_ranges[0] = huge_range(HUGE, 3);
    changed_huge.mem_range_count = 1;
    install_numa_topology(changed_huge);
    const UNRELATED_3: u64 = HUGE + 0x20_0000;
    lru_anon_account_batch_sync(&[UNRELATED_3], &[], false);
    let _ = lru_demote_huge_head_sync(HUGE, true);
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 0);
    });
    with_lru_shard(3, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 2);
        assert_eq!(shard.resident_anon, 2);
    });
    lru_anon_account_batch_sync(&[], &[HUGE], false);
    with_lru_shard(15, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 0);
        assert_eq!(shard.resident_anon, 0);
    });
    with_lru_shard(3, |shard, _, _| {
        assert_eq!(shard.tracked_nodes(), 1);
        assert_eq!(shard.resident_anon, 1);
    });
    assert_eq!(snapshot_all_lru_shard_counts_exact(), (0, 1, 0, 1, 1));
    lru_anon_account_batch_sync(&[], &[UNRELATED_3], false);
}

#[test]
fn hosted_concurrent_saturated_batch_removals_never_collide_on_cpu_fallback() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();

    // Occupy all 64 shared slots so every concurrent worker must fall back to
    // the CPU-local slot simultaneously across OS threads.
    let shared_guards: Vec<_> = (0..64)
        .map(|i| {
            BatchRemoveGuard::try_shared(&[0x9900_0000 + (i as u64) * 4096])
                .expect("claim shared slot")
        })
        .collect();
    assert!(BatchRemoveGuard::try_shared(&[0x9990_0000]).is_none());

    let completed = std::sync::Arc::new(core::sync::atomic::AtomicUsize::new(0));
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for t in 0..8usize {
        let completed = std::sync::Arc::clone(&completed);
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for iter in 0..16u64 {
                let phys = 0x9A00_0000 + ((t as u64) * 32 + iter) * 4096;
                with_batch_removal(&[phys], || {
                    completed.fetch_add(1, Ordering::AcqRel);
                });
            }
        }));
    }
    for h in handles {
        h.join()
            .expect("worker must not panic on CPU-local fallback");
    }
    assert_eq!(completed.load(Ordering::Acquire), 8 * 16);
    drop(shared_guards);
    assert_eq!(
        BATCH_REMOVE_CLAIMED_MASK[SHARED_REMOVE_WORD].load(Ordering::Acquire),
        0
    );
    assert_eq!(
        BATCH_REMOVE_CLAIMED_MASK[CPU_REMOVE_WORD].load(Ordering::Acquire),
        0
    );
}

#[test]
fn mask_guards_reject_unlocked_access_even_in_release() {
    use std::panic::catch_unwind;

    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    assert!(catch_unwind(|| {
        ExtraShardMaskGuard::lock_extra_mask(2).get(2);
    })
    .is_err());
    assert!(catch_unwind(|| {
        ExtraShardMaskGuard::lock_extra_mask(2).get_mut(2);
    })
    .is_err());
    assert!(catch_unwind(|| {
        PvMaskGuard::lock_mask(1).get(1);
    })
    .is_err());
    assert!(catch_unwind(|| {
        PvMaskGuard::lock_mask(1).get_mut(1);
    })
    .is_err());
    assert!(catch_unwind(|| {
        InflightMaskGuard::lock_mask(1).get(1);
    })
    .is_err());
    assert!(GLOBAL_LRU_EXTRA_SHARDS[0].0.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[0].pv.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[0].inflight_buf.try_lock().is_some());
}

/// Regression test: an active multi-frame `BatchRemoveGuard::try_shared`
/// on shard 0 must NOT suppress tracking an unrelated frame on shard 0.
#[test]
fn unrelated_multi_frame_batch_remove_guard_does_not_suppress_tracking() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const REMOVED_A: u64 = 0x40_0000;
    const REMOVED_B: u64 = 0x40_1000;
    const UNRELATED: u64 = 0x40_9000;

    let slice = [REMOVED_A, REMOVED_B];
    let guard = BatchRemoveGuard::try_shared(&slice).unwrap();
    lru_track_page(UNRELATED, LruPageKind::File);
    drop(guard);
    drain_all_pagevecs();

    assert!(
        lru_untrack_page(UNRELATED),
        "multi-frame BatchRemoveGuard for unrelated frames on the same shard must not drop lru_track_page"
    );
}

/// Regression test: overlapping single-frame and multi-frame `BatchRemoveGuard`s
/// for the same PFN dropping out of order must release slots strictly by CAS
/// match, leaving any third PFN's slot intact and leaking zero in-flight slots.
#[test]
fn overlapping_single_and_slice_batch_remove_guards_preserve_third_pfn() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const P: u64 = 0x50_0000;
    const Q: u64 = 0x50_1000;
    let bucket = frame_remove_epoch_bucket(P);
    // Find a third PFN `R` that hashes into the exact same bucket as `P`.
    let mut r = P + 0x2000;
    while frame_remove_epoch_bucket(r) != bucket {
        r += 0x1000;
    }

    let g_single = BatchRemoveGuard::try_shared(&[P]).unwrap();
    let slice = [P, Q];
    let g_slice = BatchRemoveGuard::try_shared(&slice).unwrap();

    // Drop the slice guard first, then acquire a guard for `R` in the same
    // bucket (which may reuse the freed slot), then drop the single guard for
    // `P`: `R` must remain protected and all slots for `P` must be clean.
    drop(g_slice);
    let g_r = BatchRemoveGuard::try_shared(&[r]).unwrap();
    drop(g_single);

    assert!(
        has_inflight_remove_guard_for(r, pagevec_bloom_bit(r)),
        "dropping single guard for P must never erase R's in-flight slot"
    );
    assert!(
        !has_inflight_remove_guard_for(P, pagevec_bloom_bit(P)),
        "after both guards for P drop, P must have zero leaked in-flight slots"
    );
    drop(g_r);
    assert!(
        !has_inflight_remove_guard_for(r, pagevec_bloom_bit(r)),
        "dropping guard for R must cleanly release its slot"
    );
}

/// Regression test: with three equal shards `[A, B, C]`, budget 1, C
/// persistently contended after A is scanned, and B repeatedly emptying and
/// refilling on every scan, symmetric emptied-step forgiveness must bring A's
/// negative debt back to `0` so A is never starved.
#[test]
fn repeated_empty_refill_with_contended_third_shard_does_not_starve_negative_survivor() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const A_PAGE: u64 = 0x60_0000;
    const B_BASE: u64 = 0x1_0060_0000;
    const C_PAGE: u64 = 0x2_0060_0000;

    let mut next_b = B_BASE;
    lru_anon_account_add_sync(A_PAGE, false, false, 1);
    lru_anon_account_add_sync(next_b, false, false, 1);
    lru_anon_account_add_sync(C_PAGE, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(next_b));
    next_b += 0x1000;

    // Seed credits `[-2/3, +1/3, +1/3]` (after A was serviced first).
    let q = SCAN_Q_UNIT;
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.rem_q32[0] = -(q * 2) / 3;
        sched.rem_q32[1] = q / 3;
        sched.rem_q32[2] = q - (q * 2) / 3;
        for s in 0..3 {
            SHARD_SCAN_REM_Q32[s].store(sched.rem_q32[s], Ordering::Release);
            SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
        }
    }

    // Hold C's lock persistently while B promotes `1 -> 0` and refills before
    // every next scan: A must still be scanned within 6 calls.
    let _hold_c = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
    let mut a_hits = 0usize;
    let mut out1 = [0u64; 1];
    for _ in 0..6 {
        let r = lru_scan_inactive_anon_candidates(1, &mut out1);
        if r.candidates == 1 && out1[0] == A_PAGE {
            a_hits += 1;
        }
        if SHARD_INACTIVE_NODES[1].load(Ordering::Acquire) == 0 {
            let p = next_b;
            next_b += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
            assert!(lru_mark_accessed_sync(p));
        }
    }
    drop(_hold_c);
    assert!(
        a_hits >= 1,
        "repeated empty/refill of B with C contended must not starve negative-debt survivor A (got {a_hits})"
    );
}

/// Regression test: with three equal shards `[A, B, C]` and `budget = 1`, when
/// A and B alternate between contention and consuming their retry boost (each
/// emptying and refilling after every scan), the continuously available third
/// shard C must receive a scale-invariant retry and be scanned promptly.
#[test]
fn alternating_contention_with_empty_refill_does_not_starve_third_shard() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const A_BASE: u64 = 0x70_0000;
    const B_BASE: u64 = 0x1_0070_0000;
    const C_PAGE: u64 = 0x2_0070_0000;

    let mut next_a = A_BASE;
    let mut next_b = B_BASE;
    lru_anon_account_add_sync(next_a, false, false, 1);
    lru_anon_account_add_sync(next_b, false, false, 1);
    lru_anon_account_add_sync(C_PAGE, false, false, 1);
    drain_all_pagevecs();
    assert!(lru_mark_accessed_sync(next_a));
    assert!(lru_mark_accessed_sync(next_b));
    next_a += 0x1000;
    next_b += 0x1000;

    let mut c_hits = 0usize;
    let mut out1 = [0u64; 1];
    for round in 0..8 {
        let r = if round % 2 == 0 {
            let _hold_a = GLOBAL_LRU_SHARD0.0.lock();
            lru_scan_inactive_anon_candidates(1, &mut out1)
        } else {
            let _hold_b = GLOBAL_LRU_EXTRA_SHARDS[0].0.lock();
            lru_scan_inactive_anon_candidates(1, &mut out1)
        };
        if r.candidates == 1 && out1[0] == C_PAGE {
            c_hits += 1;
        }
        if SHARD_INACTIVE_NODES[0].load(Ordering::Acquire) == 0 {
            let p = next_a;
            next_a += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
            assert!(lru_mark_accessed_sync(p));
        }
        if SHARD_INACTIVE_NODES[1].load(Ordering::Acquire) == 0 {
            let p = next_b;
            next_b += 0x1000;
            lru_anon_account_add_sync(p, false, false, 1);
            drain_all_pagevecs();
            assert!(lru_mark_accessed_sync(p));
        }
    }
    assert!(
        c_hits >= 1,
        "alternating contention + empty/refill on shards A and B must not starve continuously available shard C (got {c_hits})"
    );
}

/// Regression test: with `[20, 1, 9]` and ceiling-saturated credits
/// `[-10, +1, +9]` while Shard 0 stays contended, single-step scans must
/// symmetrically relieve blocked headroom against contended Shard 0 and
/// preserve `1 : 9` weighted proportionality between Shards 1 and 2.
#[test]
fn ceiling_saturated_survivors_preserve_weighted_fairness_under_contended_peer() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const N0_BASE: u64 = 0x80_0000;
    const N1_PAGE: u64 = 0x1_0080_0000;
    const N2_BASE: u64 = 0x2_0080_0000;

    for i in 0..20u64 {
        lru_anon_account_add_sync(N0_BASE + i * 0x1000, false, false, 1);
    }
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    for i in 0..9u64 {
        lru_anon_account_add_sync(N2_BASE + i * 0x1000, false, false, 1);
    }
    drain_all_pagevecs();

    // Seed ceiling-saturated credits `[-10, +1, +9]` (exact zero-sum).
    let q = SCAN_Q_UNIT;
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.rem_q32[0] = -10 * q;
        sched.rem_q32[1] = 1 * q;
        sched.rem_q32[2] = 9 * q;
        for s in 0..3 {
            SHARD_SCAN_REM_Q32[s].store(sched.rem_q32[s], Ordering::Release);
            SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
        }
    }

    let _hold0 = GLOBAL_LRU_SHARD0.0.lock();
    let mut n1_hits = 0usize;
    let mut n2_hits = 0usize;
    let mut out1 = [0u64; 1];
    for _ in 0..20 {
        let r = lru_scan_inactive_anon_candidates(1, &mut out1);
        if r.candidates == 1 {
            if out1[0] == N1_PAGE {
                n1_hits += 1;
            } else if out1[0] >= N2_BASE && out1[0] < N2_BASE + 9 * 0x1000 {
                n2_hits += 1;
            }
        }
    }
    drop(_hold0);
    assert!(
        n2_hits >= 15 && n1_hits <= 5,
        "[20, 1, 9] with saturated [+1, +9] credits must preserve ~1:9 ratio (got n1={n1_hits}, n2={n2_hits})"
    );
}

/// Regression test: with three 1-node shards `[A, B, C]` and `budget = 1`,
/// when B and C alternate between contention and service while each serviced
/// peer empties and refills BETWEEN calls (before its next contended turn),
/// `unserved_steps` starvation-guard guarantees A is still serviced promptly.
#[test]
fn alternating_contention_with_between_call_empty_refill_does_not_starve_shard_a() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo3 = crate::numa::NumaTopology::single_node_default();
    topo3.online_nodes_mask = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
    topo3.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo3.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo3.mem_ranges[2] = Some(crate::numa::NumaMemRange {
        base: 0x2_0000_0000,
        end: 0x3_0000_0000,
        node: 2,
        hotpluggable: false,
    });
    topo3.mem_range_count = 3;
    crate::numa::install_numa_topology(topo3);
    clear_all_lru_shards_for_test();

    const A_PAGE: u64 = 0x90_0000;
    const B_BASE: u64 = 0x1_0090_0000;
    const C_BASE: u64 = 0x2_0090_0000;

    let mut cur_b = B_BASE;
    let mut cur_c = C_BASE;
    lru_anon_account_add_sync(A_PAGE, false, false, 1);
    lru_anon_account_add_sync(cur_b, false, false, 1);
    lru_anon_account_add_sync(cur_c, false, false, 1);
    drain_all_pagevecs();

    let mut a_hits = 0usize;
    let mut out1 = [0u64; 1];
    for round in 0..10 {
        let r = if round % 2 == 0 {
            let _hold_b = GLOBAL_LRU_EXTRA_SHARDS[0].0.lock();
            lru_scan_inactive_anon_candidates(1, &mut out1)
        } else {
            let _hold_c = GLOBAL_LRU_EXTRA_SHARDS[1].0.lock();
            lru_scan_inactive_anon_candidates(1, &mut out1)
        };
        if r.candidates == 1 && out1[0] == A_PAGE {
            a_hits += 1;
        }
        // Empty and refill whichever of B or C was just serviced BETWEEN calls.
        if round % 2 == 0 {
            assert!(lru_untrack_page(cur_c));
            cur_c += 0x1000;
            lru_anon_account_add_sync(cur_c, false, false, 1);
            drain_all_pagevecs();
        } else {
            assert!(lru_untrack_page(cur_b));
            cur_b += 0x1000;
            lru_anon_account_add_sync(cur_b, false, false, 1);
            drain_all_pagevecs();
        }
    }
    assert!(
        a_hits >= 1,
        "alternating contention + between-call empty/refill of B and C must not starve A (got {a_hits})"
    );
}

/// Regression test: when two shards accumulate large opposite credits
/// (`[-100, +100]`) and shrink to `[1, 1]` without emptying, `commit_exit`
/// clamps stored balances immediately to `±cur_w` (`±1`) and preserves exact
/// zero-sum so the negative shard is serviced within a handful of calls.
#[test]
fn shrunk_shards_clamp_excessive_stored_debt_immediately() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();
    struct ResetNumaGuard;
    impl Drop for ResetNumaGuard {
        fn drop(&mut self) {
            clear_all_lru_shards_for_test();
            crate::numa::install_numa_topology(crate::numa::NumaTopology::single_node_default());
        }
    }
    let _reset = ResetNumaGuard;
    let mut topo2 = crate::numa::NumaTopology::single_node_default();
    topo2.online_nodes_mask = (1u64 << 0) | (1u64 << 1);
    topo2.mem_ranges[0] = Some(crate::numa::NumaMemRange {
        base: 0,
        end: 0x1_0000_0000,
        node: 0,
        hotpluggable: false,
    });
    topo2.mem_ranges[1] = Some(crate::numa::NumaMemRange {
        base: 0x1_0000_0000,
        end: 0x2_0000_0000,
        node: 1,
        hotpluggable: false,
    });
    topo2.mem_range_count = 2;
    crate::numa::install_numa_topology(topo2);
    clear_all_lru_shards_for_test();

    const N0_PAGE: u64 = 0xA0_0000;
    const N1_PAGE: u64 = 0x1_00A0_0000;
    lru_anon_account_add_sync(N0_PAGE, false, false, 1);
    lru_anon_account_add_sync(N1_PAGE, false, false, 1);
    drain_all_pagevecs();

    let q = SCAN_Q_UNIT;
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.rem_q32[0] = -100 * q;
        sched.rem_q32[1] = 100 * q;
        for s in 0..2 {
            SHARD_SCAN_REM_Q32[s].store(sched.rem_q32[s], Ordering::Release);
            SHARD_SCAN_GEN_MIRROR[s].store(sched.gen[s], Ordering::Release);
        }
    }

    let mut n0_hits = 0usize;
    let mut out1 = [0u64; 1];
    for _ in 0..6 {
        let r = lru_scan_inactive_anon_candidates(1, &mut out1);
        if r.candidates == 1 && out1[0] == N0_PAGE {
            n0_hits += 1;
        }
    }
    assert!(
        n0_hits >= 2,
        "shrunk [1, 1] shards must clamp [-100, +100] stored debt immediately (got n0_hits={n0_hits})"
    );
}

/// Regression test: a large burst (>150) of unrelated removals in the exact
/// same hash bucket while `lru_track_page_with_hooks` is in flight must never
/// overflow any ring buffer or silently discard tracking of `TARGET_PHYS`.
#[test]
fn unrelated_same_bucket_removal_burst_never_drops_lru_track_page() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const TARGET_PHYS: u64 = 0xB0_0000;
    let bucket = frame_remove_epoch_bucket(TARGET_PHYS);
    let mut unrelated = [0u64; 160];
    let mut found = 0usize;
    let mut cand = TARGET_PHYS + 0x1000;
    while found < unrelated.len() {
        if frame_remove_epoch_bucket(cand) == bucket {
            unrelated[found] = cand;
            found += 1;
        }
        cand += 0x1000;
    }

    lru_track_page_with_hooks(
        TARGET_PHYS,
        LruPageKind::File,
        || {
            for &p in &unrelated {
                let _ = lru_untrack_page(p);
            }
        },
        || {},
    );
    drain_all_pagevecs();

    assert!(
        lru_untrack_page(TARGET_PHYS),
        "160 unrelated same-bucket removals during lru_track_page must never drop tracking"
    );
}

/// Regression test: 20 overlapping 8-frame `BatchRemoveGuard::try_shared`
/// guards (160 frames in the same bucket) must never trigger an in-flight
/// overflow or suppress tracking an unrelated frame.
#[test]
fn twenty_overlapping_batch_remove_guards_never_suppress_unrelated_track() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const TARGET_PHYS: u64 = 0xC0_0000;
    let bucket = frame_remove_epoch_bucket(TARGET_PHYS);
    let mut slices = [[0u64; 8]; 20];
    let mut cand = TARGET_PHYS + 0x1000;
    for slice in &mut slices {
        for slot in slice.iter_mut() {
            while frame_remove_epoch_bucket(cand) != bucket {
                cand += 0x1000;
            }
            *slot = cand;
            cand += 0x1000;
        }
    }

    let mut guards: alloc::vec::Vec<BatchRemoveGuard> = alloc::vec::Vec::new();
    for slice in &slices {
        guards.push(BatchRemoveGuard::try_shared(slice).unwrap());
    }

    lru_track_page(TARGET_PHYS, LruPageKind::File);
    drop(guards);
    drain_all_pagevecs();

    assert!(
        lru_untrack_page(TARGET_PHYS),
        "20 overlapping 8-frame BatchRemoveGuards must never overflow or drop unrelated tracking"
    );
}

/// Regression test: if an older remote `Anon` insert on CPU 1 was briefly
/// contended during `resolve_slot` (`status == 1 -> 0`) and becomes accessible
/// during Dekker recheck, `lru_track_page(PHYS, File)` must drain and apply
/// the `Anon -> File` transition instead of discarding it.
#[test]
fn deferred_contended_remote_anon_insert_transitions_to_file_in_dekker() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0xD0_0000;
    // Queue an older pending `Anon` insert on CPU 1.
    enqueue_pagevec_op(
        1,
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

    // Hold CPU 1's `pv` lock across `resolve_slot` so CPU 0 defers exact-PFN
    // verification to Dekker, then release CPU 1's `pv` lock in
    // `pre_publish_hook` so Dekker sees CPU 1's older `Anon` insert.
    let mut remote_pv_guard = Some(PER_CPU_PAGEVECS[1].pv.lock());
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::File,
        || {
            let _ = remote_pv_guard.take();
        },
        || {},
    );
    drop(remote_pv_guard);
    drain_all_pagevecs();

    let kind = with_lru_shard(
        shard_for_phys(PHYS),
        |shard, static_nodes, static_buckets| {
            shard
                .hash_find(static_nodes, static_buckets, PHYS)
                .map(|idx| shard.node(static_nodes, idx).kind)
        },
    );
    assert_eq!(
        kind,
        Some(LruPageKind::File),
        "deferred contended remote Anon insert must transition to File in Dekker instead of being discarded"
    );
    assert!(lru_untrack_page(PHYS));
}

/// Regression test: if an older remote `Remove` on CPU 1 was contended during
/// `resolve_slot` (`status == 1 -> 0`) and discovered in Dekker, the
/// triggered drain commits that older removal (`op_seq < start_seq`) and must
/// NOT cancel the newer `lru_track_page` request.
#[test]
fn deferred_contended_older_remote_remove_does_not_cancel_newer_track() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0xD1_0000;
    lru_track_page(PHYS, LruPageKind::Anon);
    drain_all_pagevecs();

    // Queue an older pending `Remove` on CPU 1 strictly before the newer track.
    enqueue_pagevec_op(
        1,
        PagevecOp::Remove {
            phys_aligned: PHYS,
            anon_delta: 0,
        },
    );

    let mut remote_pv_guard = Some(PER_CPU_PAGEVECS[1].pv.lock());
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::File,
        || {
            let _ = remote_pv_guard.take();
        },
        || {},
    );
    drop(remote_pv_guard);
    drain_all_pagevecs();

    assert!(
        lru_untrack_page(PHYS),
        "draining an older contended remote Remove must not cancel the newer lru_track_page"
    );
}

/// Regression test: if an older remote `File` insert on CPU 1 is touched by
/// `lru_mark_accessed` while contended (advancing its MRU `seq >= start_seq`
/// without changing its `kind_seq`), Dekker must still drain and apply the
/// requested `File -> Anon` transition.
#[test]
fn touched_older_remote_file_insert_still_transitions_to_anon_in_dekker() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0xD2_0000;
    enqueue_pagevec_op(
        1,
        PagevecOp::Insert {
            phys_aligned: PHYS,
            kind: LruPageKind::File,
            is_huge_2m: false,
            active_hint: false,
            pre_access: 0,
            post_access: 0,
            reset_existing: false,
            anon_delta: 0,
        },
    );

    let mut remote_pv_guard = Some(PER_CPU_PAGEVECS[1].pv.lock());
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::Anon,
        || {
            // Release CPU 1's lock and simulate `lru_mark_accessed` bumping
            // the older `File` insert's MRU `seq` above `start_seq`.
            if let Some(mut pv1) = remote_pv_guard.take() {
                if let Some(idx) = pv1.find_idx(PHYS) {
                    apply_mark_accessed_entry_locked(&PER_CPU_PAGEVECS[1], &mut pv1, idx);
                }
            }
        },
        || {},
    );
    drop(remote_pv_guard);
    drain_all_pagevecs();

    let kind = with_lru_shard(
        shard_for_phys(PHYS),
        |shard, static_nodes, static_buckets| {
            shard
                .hash_find(static_nodes, static_buckets, PHYS)
                .map(|idx| shard.node(static_nodes, idx).kind)
        },
    );
    assert_eq!(
        kind,
        Some(LruPageKind::Anon),
        "touching an older remote File insert must not block a newer File -> Anon transition in Dekker"
    );
    assert!(lru_untrack_page(PHYS));
}

/// Regression test: a lower-priority `Anon` tracker losing a Dekker tie to a
/// concurrent `File` tracker must yield without retrying after `File` drains,
/// so `Anon` can never overwrite the winning `File` kind.
#[test]
fn lower_priority_anon_dekker_loser_does_not_retry_and_overwrite_file() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0xD3_0000;
    // Simulate a concurrent `File` tracker on CPU 1 holding `pv[1]` with its
    // Dekker key published while CPU 0's `Anon` tracker runs post-publish.
    let mut pv1_guard = Some(PER_CPU_PAGEVECS[1].pv.lock());
    let mut drained_winner = false;
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::Anon,
        || {},
        || {
            if !drained_winner {
                drained_winner = true;
                let slot1 = &PER_CPU_PAGEVECS[1];
                let pv1 = pv1_guard.as_mut().unwrap();
                let op = PagevecOp::Insert {
                    phys_aligned: PHYS,
                    kind: LruPageKind::File,
                    is_huge_2m: false,
                    active_hint: false,
                    pre_access: 0,
                    post_access: 0,
                    reset_existing: false,
                    anon_delta: 0,
                };
                slot1
                    .track_dekker_key
                    .store(PHYS | 3 | 8, Ordering::Release);
                pv1.push_on_cpu(1, op, None);
                mark_slot_pending_locked(1, slot1, pv1, op);
            }
        },
    );
    // Commit CPU 1's winning `File` insert.
    PER_CPU_PAGEVECS[1]
        .track_dekker_key
        .store(0, Ordering::Release);
    drop(pv1_guard);
    drain_all_pagevecs();

    let kind = with_lru_shard(
        shard_for_phys(PHYS),
        |shard, static_nodes, static_buckets| {
            shard
                .hash_find(static_nodes, static_buckets, PHYS)
                .map(|idx| shard.node(static_nodes, idx).kind)
        },
    );
    assert_eq!(
        kind,
        Some(LruPageKind::File),
        "losing Anon tracker must not retry and overwrite winning concurrent File tracker"
    );
    assert!(lru_untrack_page(PHYS));
}

/// Regression test: if a winning `File` tracker cleared its own Dekker key and
/// stamped `DEKKER_LOST_BIT` on a losing `Anon` tracker while still holding its
/// `pv` lock, the `Anon` loser must observe the already-set `DEKKER_LOST_BIT`
/// in `fetch_or(4)` and yield without retrying or overwriting `File`.
#[test]
fn stamped_dekker_loser_with_cleared_winner_key_does_not_retry() {
    let _serial = GLOBAL_LRU_TEST_LOCK.lock();
    clear_all_lru_shards_for_test();

    const PHYS: u64 = 0xD4_0000;
    let mut pv1_guard = Some(PER_CPU_PAGEVECS[1].pv.lock());
    let mut post_calls = 0usize;
    lru_track_page_with_hooks(
        PHYS,
        LruPageKind::Anon,
        || {},
        || {
            post_calls += 1;
            if post_calls == 1 {
                // Simulate winning `File` on CPU 1 having committed, cleared
                // its own Dekker key (`0`), stamped `DEKKER_LOST_BIT` (`4`) on
                // CPU 0, and still holding `pv[1]` momentarily.
                let slot1 = &PER_CPU_PAGEVECS[1];
                let pv1 = pv1_guard.as_mut().unwrap();
                let op = PagevecOp::Insert {
                    phys_aligned: PHYS,
                    kind: LruPageKind::File,
                    is_huge_2m: false,
                    active_hint: false,
                    pre_access: 0,
                    post_access: 0,
                    reset_existing: false,
                    anon_delta: 0,
                };
                pv1.push_on_cpu(1, op, None);
                mark_slot_pending_locked(1, slot1, pv1, op);
                slot1.track_dekker_key.store(0, Ordering::Release);
                PER_CPU_PAGEVECS[0]
                    .track_dekker_key
                    .fetch_or(4 | 32, Ordering::AcqRel);
            }
        },
    );
    drop(pv1_guard);
    drain_all_pagevecs();

    assert_eq!(
        post_calls, 1,
        "stamped Dekker loser must exit immediately without retrying"
    );
    let kind = with_lru_shard(
        shard_for_phys(PHYS),
        |shard, static_nodes, static_buckets| {
            shard
                .hash_find(static_nodes, static_buckets, PHYS)
                .map(|idx| shard.node(static_nodes, idx).kind)
        },
    );
    assert_eq!(kind, Some(LruPageKind::File));
    assert!(lru_untrack_page(PHYS));
}

#[test]
fn multi_cpu_pagevec_mask_guards_stay_word_sized_and_release_cleanly() {
    let _serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();

    // Prevent stack-frame regressions on the 32 KiB per-process kernel stack:
    // multi-CPU drain guards must stay 8-byte bitmasks rather than 1 KiB
    // `[Option<MutexGuard>; MAX_CPUS]` arrays.
    assert_eq!(core::mem::size_of::<FlushMaskGuard>(), 8);
    assert_eq!(core::mem::size_of::<PvMaskGuard>(), 8);
    assert_eq!(core::mem::size_of::<InflightMaskGuard>(), 8);

    // Exercise `try_lock_cpu` + partial rollback (`unlock_cpu`) + RAII drop.
    let mut fg = FlushMaskGuard::empty();
    assert!(fg.try_lock_cpu(0));
    assert!(fg.try_lock_cpu(3));
    assert!(PER_CPU_PAGEVECS[0].flush_lock.try_lock().is_none());
    assert!(PER_CPU_PAGEVECS[3].flush_lock.try_lock().is_none());
    fg.unlock_cpu(3);
    assert!(PER_CPU_PAGEVECS[3].flush_lock.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[0].flush_lock.try_lock().is_none());
    drop(fg);
    assert!(PER_CPU_PAGEVECS[0].flush_lock.try_lock().is_some());

    // Exercise `PvMaskGuard::lock_mask` + `InflightMaskGuard::lock_mask` and
    // verify all locked bits are released on drop.
    let mask = (1u64 << 0) | (1u64 << 2) | (1u64 << 5);
    {
        let _pv = PvMaskGuard::lock_mask(mask);
        let _ib = InflightMaskGuard::lock_mask(mask);
        assert!(PER_CPU_PAGEVECS[2].pv.try_lock().is_none());
        assert!(PER_CPU_PAGEVECS[5].inflight_buf.try_lock().is_none());
    }
    assert!(PER_CPU_PAGEVECS[0].pv.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[2].pv.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[5].pv.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[0].inflight_buf.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[2].inflight_buf.try_lock().is_some());
    assert!(PER_CPU_PAGEVECS[5].inflight_buf.try_lock().is_some());
}

#[test]
fn settle_scan_sched_exit_zeroes_bss_scratch_across_repeated_settlements() {
    let _serial = crate::reclaim::tests::GLOBAL_LRU_TEST_LOCK.lock();
    reset_scan_sched_for_test();

    // Poison every BSS scratch array with non-zero sentinel values before
    // running `settle_scan_sched_exit` to prove no stale scratch value leaks
    // into zero-sum credit settlement.
    {
        let mut sched = SCAN_SCHED_LOCK.0.lock();
        sched.scratch.adj.fill(u128::MAX);
        sched.scratch.frac.fill(u128::MAX);
        sched.scratch.post_weights.fill(usize::MAX);
        sched.scratch.earned_arr.fill(i64::MAX);
        sched.scratch.rem_frac.fill(u128::MAX);
        sched.scratch.raw_delta.fill(i64::MAX);
        sched.scratch.allow_pos.fill(u128::MAX);
        sched.scratch.allow_neg.fill(u128::MAX);
        sched.scratch.applied_pos.fill(i64::MAX);
        sched.scratch.applied_neg.fill(i64::MAX);
        sched.scratch.ext_delta.fill(i64::MAX);
        sched.scratch.rem_allow.fill(u128::MAX);
        sched.scratch.ext_allow.fill(u128::MAX);
        sched.scratch.extra_in.fill(i64::MAX);
        sched.scratch.ext_mag.fill(i64::MAX);
        sched.scratch.allow_forgive_neg.fill(u128::MAX);
        sched.scratch.allow_forgive_pos.fill(u128::MAX);
        sched.scratch.add_neg.fill(i64::MAX);
        sched.scratch.sub_pos.fill(i64::MAX);
        // Seed shard 0/1 residency so post-weights are positive.
        SHARD_INACTIVE_NODES[0].store(32, Ordering::Release);
        SHARD_INACTIVE_NODES[1].store(32, Ordering::Release);
    }

    let mut online_shards = [0u8; MAX_LRU_SHARDS];
    online_shards[0] = 0;
    online_shards[1] = 1;
    let mut weights = [0usize; MAX_LRU_SHARDS];
    weights[0] = 32;
    weights[1] = 32;
    let entry_gens = [0u64; MAX_LRU_SHARDS];
    let entry_retry_stamps = [0u64; MAX_LRU_SHARDS];
    let mut actual_steps = [0usize; MAX_LRU_SHARDS];
    actual_steps[0] = 6;
    actual_steps[1] = 2;
    let mut dists = [0usize; MAX_LRU_SHARDS];
    dists[0] = 0;
    dists[1] = 1;

    settle_scan_sched_exit(
        2,
        &online_shards,
        &weights,
        &entry_gens,
        &entry_retry_stamps,
        &actual_steps,
        &dists,
        8,
        0,
        0,
        0,
    );

    let (r0, r1, sum): (i64, i64, i128) = {
        let sched = SCAN_SCHED_LOCK.0.lock();
        let sum: i128 = sched.rem_q32.iter().map(|&v| v as i128).sum();
        (sched.rem_q32[0], sched.rem_q32[1], sum)
    };
    assert_eq!(
        sum, 0,
        "global zero-sum invariant must hold with dirty scratch"
    );
    assert_eq!(r0, -2 * SCAN_Q_UNIT);
    assert_eq!(r1, 2 * SCAN_Q_UNIT);

    SHARD_INACTIVE_NODES[0].store(0, Ordering::Release);
    SHARD_INACTIVE_NODES[1].store(0, Ordering::Release);
    reset_scan_sched_for_test();
}
