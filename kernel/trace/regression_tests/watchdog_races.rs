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

#[test]
fn try_heartbeat_and_try_pause_never_block_and_reconcile_under_contention() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    let h = register_watchdog(
        WatchdogConfig {
            task_id: 8001,
            timeout_ms: 2_000,
        },
        1_000,
    )
    .expect("register");
    mark_uninterruptible(&h, 1_000).expect("mark_uninterruptible");

    // Simulate a remote CPU or interrupted task holding `slot.inner`.
    // `heartbeat`, `try_heartbeat`, and `try_pause_uninterruptible` must all
    // return immediately without spinning, record the lock-free epoch clear,
    // AND preserve the fresh `last_seen_ms` for subsequent snapshots.
    {
        let _held = state().slots[h.slot].inner.lock();
        assert_eq!(heartbeat(&h, 1_400), Ok(()));
        assert_eq!(try_heartbeat(&h, 1_500), Ok(false));
        assert_eq!(try_pause_uninterruptible(&h), Ok(()));
    }
    let _ = crate::install_read_guard(|| true);
    let snaps = snapshot_watchdogs(1_600).expect("snapshot");
    assert_eq!(snaps.len(), 1);
    assert_eq!(
        snaps[0].last_seen_ms, 1_500,
        "contended heartbeat must still preserve fresh last_seen_ms for snapshots"
    );
    assert_eq!(
        poll_watchdogs(10_000),
        0,
        "lock-free clear recorded under contention must prevent false hung-task trip"
    );

    // Bounded uninterruptible wait expires cleanly once `until_ms` elapses so a
    // runnable task waiting on CPU dispatch does not false-trip as `state=D`.
    enter_uninterruptible_wait_bounded(&h, 10_500, 10_502).expect("bounded enter");
    assert_eq!(
        poll_watchdogs(15_000),
        0,
        "expired bounded fallback wait must not false-trip as state=D"
    );
    exit_uninterruptible_wait(&h, 15_100).expect("bounded exit");

    // Nested bounded inner scope inside an unbounded outer scope must restore
    // the outer unbounded deadline upon inner exit so the outer wait still trips.
    enter_uninterruptible_wait(&h, 16_000).expect("outer unbounded enter");
    enter_uninterruptible_wait_bounded(&h, 16_000, 16_002).expect("inner bounded enter");
    exit_uninterruptible_wait(&h, 16_005).expect("inner bounded exit");
    assert_eq!(
        poll_watchdogs(19_000),
        1,
        "exiting nested bounded scope must restore outer unbounded wait monitoring"
    );
    exit_uninterruptible_wait(&h, 19_100).expect("outer exit");

    unregister_watchdog(&h).expect("unregister");
    reset_watchdog_state_for_test();
}

#[test]
fn scoped_uninterruptible_wait_avoids_runqueue_false_trip_and_spurious_retrip() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();
    let _ = crate::install_read_guard(|| true);
    crate::counters::reset_counter(Some(TraceCounter::WatchdogTrips));
    crate::counters::reset_counter(Some(TraceCounter::WatchdogRecoveries));
    let read_counter = |counter: TraceCounter| -> u64 {
        let name = crate::counters::counter_name(counter);
        crate::counters::snapshot_counters()
            .expect("counters")
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v)
            .unwrap_or(0)
    };

    let h = register_watchdog(
        WatchdogConfig {
            task_id: 8002,
            timeout_ms: 2_000,
        },
        1_000,
    )
    .expect("register");

    // 1. Task enters scoped wait, is woken (`try_pause_uninterruptible`), and
    //    waits on a congested runqueue past timeout -> must NOT false-trip.
    enter_uninterruptible_wait(&h, 1_000).expect("enter");
    try_pause_uninterruptible(&h).expect("wakeup pause");
    assert_eq!(poll_watchdogs(5_000), 0);
    exit_uninterruptible_wait(&h, 5_100).expect("exit");

    // 2. Task enters a genuinely hung scoped wait -> trips once, experiences a
    //    spurious wake (`try_heartbeat`) + reblock (`resume_uninterruptible_wait`)
    //    -> must NOT count a false recovery or re-trip, and must count exactly
    //    one recovery when the wait finally exits.
    enter_uninterruptible_wait(&h, 10_000).expect("enter hung");
    assert_eq!(poll_watchdogs(13_000), 1);
    assert_eq!(read_counter(TraceCounter::WatchdogTrips), 1);
    assert_eq!(read_counter(TraceCounter::WatchdogRecoveries), 0);

    // Spurious wake + context switch + reblock on the same unresolved wait.
    assert_eq!(try_heartbeat(&h, 13_500), Ok(true));
    resume_uninterruptible_wait(&h, 10_000).expect("resume");
    assert_eq!(
        poll_watchdogs(15_000),
        0,
        "spurious wake + reblock must not re-trip an already-tripped wait"
    );
    assert_eq!(
        read_counter(TraceCounter::WatchdogRecoveries),
        0,
        "spurious wake must not record a false recovery"
    );

    // Genuine exit resolves the wait and records exactly one recovery.
    exit_uninterruptible_wait(&h, 16_000).expect("exit hung");
    assert_eq!(read_counter(TraceCounter::WatchdogRecoveries), 1);

    unregister_watchdog(&h).expect("unregister");
    reset_watchdog_state_for_test();
}

#[test]
fn online_cpu_wedged_before_first_heartbeat_and_idle_vs_soft_lockup() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    let mask: u64 = 0b11;
    cpu_heartbeat(0, 1_000);
    // CPU 1 is online in `mask` but has NEVER recorded a heartbeat yet.
    // First observation seeds its baseline at t = 1_000; remaining silent for
    // `threshold_ms` must trip instead of skipping CPU 1 forever.
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(0, mask, 1_000, 10_000),
        None
    );
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(0, mask, 11_000, 10_000),
        Some((1, 10_000)),
        "online CPU wedged before its first heartbeat must still be caught"
    );

    // Idle CPU parked in `sti; hlt` (tickless idle) must NOT false-trip.
    cpu_enter_idle(1, 12_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(0, mask, 50_000, 10_000),
        None
    );

    // Once a kernel timer tick sees CPU 1 woke from idle, `cpu_exit_idle_on_tick`
    // clears CPU_IDLE_BIT once; subsequent kernel ticks without progress MUST
    // NOT refresh the timestamp, so a soft lockup with IF=1 is detected.
    cpu_exit_idle_on_tick(1, 50_000);
    cpu_exit_idle_on_tick(1, 55_000);
    cpu_exit_idle_on_tick(1, 60_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(0, mask, 60_000, 10_000),
        Some((1, 10_000)),
        "repeated kernel ticks after leaving idle must not mask a soft lockup"
    );

    reset_watchdog_state_for_test();
}

#[test]
fn poll_watchdogs_reports_mass_hang_in_batches_without_dropping_diagnostics() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    let mut handles = alloc::vec::Vec::new();
    for i in 0..12u64 {
        let h = register_watchdog(
            WatchdogConfig {
                task_id: 9000 + i,
                timeout_ms: 1_000,
            },
            1_000,
        )
        .expect("register");
        mark_uninterruptible(&h, 1_000).expect("mark");
        handles.push(h);
    }

    // First 1 Hz scan trips and logs up to MAX_HANG_LOGS_PER_POLL (8), leaving
    // the remaining 4 untripped for the next 1 Hz scan instead of silently
    // dropping their klog diagnostics.
    assert_eq!(poll_watchdogs(3_000), 8);

    // Even if all 8 low-index slots immediately recover and hang again before
    // the next tick, the round-robin `poll_cursor` resumes at slot 8 so the
    // higher-index hung tasks (8..12) are never starved.
    for h in &handles[..8] {
        mark_runnable(h, 3_100).expect("recover low slot");
        mark_uninterruptible(h, 3_100).expect("re-hang low slot");
    }
    assert_eq!(poll_watchdogs(4_500), 8);
    let _ = crate::install_read_guard(|| true);
    let snaps = snapshot_watchdogs(4_500).expect("snapshot");
    for tid in 9008..9012u64 {
        let ev = snaps
            .iter()
            .find(|e| e.task_id == tid)
            .expect("high-index task present");
        assert!(
            ev.tripped,
            "high-index hung task {tid} must not be starved by recurring low-index hangs"
        );
    }

    for h in handles {
        unregister_watchdog(&h).expect("unregister");
    }
    reset_watchdog_state_for_test();
}

#[test]
fn idle_cpu_wedged_in_non_timer_irq_is_detected_via_irq_count() {
    let _lock = WATCHDOG_TEST_LOCK.lock();
    reset_watchdog_state_for_test();

    // CPU 0 is the current host CPU (cpu_local::current_cpu_id() == 0); have
    // CPU 1 observe CPU 0 while CPU 0 is parked in idle and then enters a hard
    // IRQ that never exits (simulating a non-timer IRQ wedging with IF=0).
    let mask: u64 = 0b11;
    let target_cpu = cpu_local::current_cpu_id();
    let observer_cpu = if target_cpu == 0 { 1 } else { 0 };
    cpu_heartbeat(observer_cpu, 1_000);
    cpu_enter_idle(target_cpu, 1_000);

    // Genuine idle (not in IRQ): skipped cleanly even after threshold.
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(observer_cpu, mask, 20_000, 10_000),
        None
    );

    // Non-timer IRQ wakes `hlt` and calls `irq_enter()` without returning.
    cpu_local::current_cpu().irq_enter();
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(observer_cpu, mask, 21_000, 10_000),
        None,
        "first observation records IRQ-stuck baseline for this idle_seq without clearing CPU_IDLE_BIT"
    );
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(observer_cpu, mask, 31_000, 10_000),
        Some((target_cpu, 10_000)),
        "idle CPU wedged inside a non-timer IRQ must be caught by its neighbour"
    );
    // One-shot for this idle_seq episode.
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(observer_cpu, mask, 32_000, 10_000),
        None
    );
    cpu_local::current_cpu().irq_exit();

    // Same-millisecond IRQ exit + re-enter idle advances `idle_seq`, so
    // prolonged tickless idle never false-trips from an earlier IRQ observation.
    cpu_heartbeat(target_cpu, 32_000);
    cpu_enter_idle(target_cpu, 32_000);
    assert_eq!(
        check_neighbor_cpu_lockup_with_mask(observer_cpu, mask, 60_000, 10_000),
        None
    );

    reset_watchdog_state_for_test();
}
