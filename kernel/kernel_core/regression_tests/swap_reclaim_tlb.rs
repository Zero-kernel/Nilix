// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for batched `ACCESSED`-clear TLB invalidations during swap
//! reclaim second-chance promotion (PR #676 / #445).

use super::*;

#[test]
fn deferred_accessed_flush_batch_coalesces_contiguous_and_splits_gaps_or_as_changes() {
    let mut flushes = alloc::vec::Vec::<(u64, bool, u64, usize)>::new();
    let mut batch = DeferredAccessedFlushBatch::new(0x1000_0000);

    // 1. 16 contiguous ACCESSED-cleared pages coalesce into a single 64 KiB range flush.
    let base_va = 0x4000_0000u64;
    for i in 0..SWAP_OUT_DEFER_FREE_BATCH {
        batch.push_with(
            VirtAddr::new(base_va + (i as u64) * 4096),
            false,
            |root, cur_as, start, len| flushes.push((root, cur_as, start.as_u64(), len)),
        );
    }
    assert_eq!(
        flushes,
        alloc::vec![(
            0x1000_0000,
            false,
            base_va,
            SWAP_OUT_DEFER_FREE_BATCH * 4096
        )]
    );

    // 2. Non-contiguous gap (> 64 KiB) flushes the prior range before starting a new one.
    flushes.clear();
    batch.push_with(
        VirtAddr::new(0x5000_0000),
        false,
        |root, cur_as, start, len| flushes.push((root, cur_as, start.as_u64(), len)),
    );
    assert!(flushes.is_empty());
    batch.push_with(
        VirtAddr::new(0x5010_0000),
        false,
        |root, cur_as, start, len| flushes.push((root, cur_as, start.as_u64(), len)),
    );
    assert_eq!(
        flushes,
        alloc::vec![(0x1000_0000, false, 0x5000_0000, 4096)]
    );

    // 3. Switching `is_current_as` flushes the previous range cleanly.
    batch.push_with(
        VirtAddr::new(0x5010_1000),
        true,
        |root, cur_as, start, len| flushes.push((root, cur_as, start.as_u64(), len)),
    );
    assert_eq!(
        flushes,
        alloc::vec![
            (0x1000_0000, false, 0x5000_0000, 4096),
            (0x1000_0000, false, 0x5010_0000, 4096),
        ]
    );

    // 4. Final explicit flush drains remaining entry so no stale TLB entry survives.
    batch.flush_with(|root, cur_as, start, len| flushes.push((root, cur_as, start.as_u64(), len)));
    assert_eq!(
        flushes,
        alloc::vec![
            (0x1000_0000, false, 0x5000_0000, 4096),
            (0x1000_0000, false, 0x5010_0000, 4096),
            (0x1000_0000, true, 0x5010_1000, 4096),
        ]
    );
}

#[test]
fn swap_in_streak_clears_after_success_allowing_repeated_independent_reclaim_cycles() {
    let pid = 445_901usize;
    let fault_addr = 0x7fff_4000usize;
    let mut streak = 0usize;
    const MAX_STREAK: usize = 8;

    // 1. 12 independent reclaim-assisted swap-in cycles at the same (pid, fault_addr):
    //    each successful swap-in invokes clear_streak, preventing exhaustion at cycle 9.
    for _ in 0..12 {
        let retry = resolve_swap_in_fault_outcome::<bool>(
            pid,
            fault_addr,
            Err(SwapInInnerError::NeedsReclaim),
            |p, va| {
                assert_eq!((p, va), (pid, fault_addr));
                streak += 1;
                streak <= MAX_STREAK
            },
            || panic!("pte_still_matches should not be consulted when reclaim made progress"),
            |_, _| panic!("clear_streak must not run on Retry"),
        );
        assert_eq!(retry, Err(SwapInError::Retry));
        assert_eq!(streak, 1);

        let ok = resolve_swap_in_fault_outcome(
            pid,
            fault_addr,
            Ok(true),
            |_, _| panic!("reclaim must not run on Ok"),
            || panic!("pte_still_matches must not run on Ok"),
            |p, va| {
                assert_eq!((p, va), (pid, fault_addr));
                streak = 0;
            },
        );
        assert_eq!(ok, Ok(()));
        assert_eq!(streak, 0);
    }

    // 2. Without an intervening success, 8 retries succeed and the 9th fails closed as Fatal
    //    when the Swap PTE is still unresolved.
    for attempt in 1..=MAX_STREAK {
        let res = resolve_swap_in_fault_outcome::<bool>(
            pid,
            fault_addr,
            Err(SwapInInnerError::NeedsReclaim),
            |_, _| {
                streak += 1;
                streak <= MAX_STREAK
            },
            || true,
            |_, _| panic!("clear_streak must not run on Retry"),
        );
        assert_eq!(res, Err(SwapInError::Retry), "attempt {attempt}");
    }
    let tripped = resolve_swap_in_fault_outcome::<bool>(
        pid,
        fault_addr,
        Err(SwapInInnerError::NeedsReclaim),
        |_, _| {
            streak += 1;
            streak <= MAX_STREAK
        },
        || true,
        |_, _| panic!("clear_streak must not run on Fatal"),
    );
    assert_eq!(tripped, Err(SwapInError::Fatal));

    // 3. If reclaim makes no progress BUT a racing sibling already resolved the
    //    Swap PTE (`pte_still_matches() == false`), the fault resolves cleanly
    //    with `Ok(())` and clears the streak instead of returning `Fatal`.
    let mut cleared = false;
    let sibling_resolved = resolve_swap_in_fault_outcome::<bool>(
        pid,
        fault_addr,
        Err(SwapInInnerError::NeedsReclaim),
        |_, _| false,
        || false,
        |p, va| {
            assert_eq!((p, va), (pid, fault_addr));
            cleared = true;
        },
    );
    assert_eq!(sibling_resolved, Ok(()));
    assert!(cleared);
}
