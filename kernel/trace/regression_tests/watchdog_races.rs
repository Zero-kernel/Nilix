//! Regression tests for hung-task watchdog concurrency, ABA slot reuse,
//! sparse online CPU lockup ring selection, and atomic CPU heartbeat/trip CAS.

use super::tests::{reset_watchdog_state_for_test, WATCHDOG_TEST_LOCK};
use super::*;

#[test]
fn stale_handle_cannot_corrupt_reused_slot_sleep_state() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    let h1 = register_watchdog(
        WatchdogConfig {
            task_id: 1001,
            timeout_ms: 5_000,
        },
        1_000,
    )
    .expect("register h1");
    unregister_watchdog(&h1).expect("unregister h1");

    let h2 = register_watchdog(
        WatchdogConfig {
            task_id: 1002,
            timeout_ms: 5_000,
        },
        2_000,
    )
    .expect("register h2");
    assert_eq!(h1.slot, h2.slot);
    assert_ne!(h1.generation, h2.generation);

    // Stale h1 must fail with StaleHandle and must NOT mark h2 uninterruptible.
    assert_eq!(
        mark_uninterruptible(&h1, 2_000),
        Err(WatchdogError::StaleHandle)
    );
    assert_eq!(poll_watchdogs(10_000), 0);

    // Mark h2 genuinely uninterruptible, then verify stale h1 heartbeat cannot erase it.
    mark_uninterruptible(&h2, 11_000).expect("mark h2 uninterruptible");
    assert_eq!(heartbeat(&h1, 12_000), Err(WatchdogError::StaleHandle));
    assert_eq!(poll_watchdogs(16_500), 1);

    unregister_watchdog(&h2).expect("unregister h2");
    reset_watchdog_state_for_test();
}

#[test]
fn sparse_online_cpu_mask_monitors_all_online_cpus_in_ring() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    // Sparse online set {0, 2}: CPU 1 is offline.
    // CPU 0 must monitor CPU 2, and CPU 2 must monitor CPU 0.
    let sparse_mask: u64 = (1u64 << 0) | (1u64 << 2);
    cpu_heartbeat(0, 1_000);
    cpu_heartbeat(2, 1_000);

    // CPU 2 keeps heartbeating; CPU 0 wedges at t = 1_000.
    cpu_heartbeat(2, 12_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(2, sparse_mask, 12_000, 10_000),
        Some((0, 11_000)),
        "CPU 2 must wrap around sparse mask {{0, 2}} to detect wedged CPU 0"
    );
    // One-shot until CPU 0 heartbeats again.
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(2, sparse_mask, 13_000, 10_000),
        None
    );

    // CPU 0 recovers and heartbeats; now CPU 2 wedges at t = 12_000.
    cpu_heartbeat(0, 25_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(0, sparse_mask, 25_000, 10_000),
        Some((2, 13_000)),
        "CPU 0 must skip offline CPU 1 and detect wedged CPU 2"
    );

    // Rate-limited poll_neighbor_cpu_lockup runs at most once per WATCHDOG_POLL_INTERVAL_MS.
    cpu_heartbeat(0, 30_000);
    cpu_heartbeat(2, 30_000);
    assert_eq!(
        poll_neighbor_cpu_lockup(0, sparse_mask, 30_000, 10_000),
        None
    );
    // Within 1 second window (< 31_000), rate-limited poll skips even if threshold lowered.
    assert_eq!(poll_neighbor_cpu_lockup(0, sparse_mask, 30_500, 100), None);
    // Once 1 second has elapsed (>= 31_000), rate-limited poll detects the silent neighbour.
    assert_eq!(
        poll_neighbor_cpu_lockup(0, sparse_mask, 41_000, 10_000),
        Some((2, 11_000))
    );

    reset_watchdog_state_for_test();
}

#[test]
fn cpu_heartbeat_atomically_clears_tripped_bit_and_snapshot_matches_live_task() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    let mask: u64 = 0b11;
    cpu_heartbeat(0, 1_000);
    cpu_heartbeat(1, 12_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(1, mask, 12_000, 10_000),
        Some((0, 11_000))
    );
    // Fresh heartbeat clears tripped bit atomically; if CPU 0 immediately wedges
    // again afterwards, the next genuine lockup must still be reported.
    cpu_heartbeat(0, 12_500);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(1, mask, 23_000, 10_000),
        Some((0, 10_500)),
        "a genuine lockup after heartbeat recovery must never be suppressed"
    );

    // Verify snapshot_watchdogs reports exact consistent per-slot task_id and overdue_ms.
    let h1 = register_watchdog(
        WatchdogConfig {
            task_id: 7001,
            timeout_ms: 2_000,
        },
        1_000,
    )
    .expect("register h1");
    mark_uninterruptible(&h1, 1_000).expect("mark h1");
    unregister_watchdog(&h1).expect("unregister h1");

    let h2 = register_watchdog(
        WatchdogConfig {
            task_id: 7002,
            timeout_ms: 2_000,
        },
        5_000,
    )
    .expect("register h2");
    let _ = crate::install_read_guard(|| true);
    let snaps = snapshot_watchdogs(10_000).expect("snapshot");
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].task_id, 7002);
    assert_eq!(snaps[0].overdue_ms, 0);
    assert!(!snaps[0].tripped);

    unregister_watchdog(&h2).expect("unregister h2");
    reset_watchdog_state_for_test();
}
