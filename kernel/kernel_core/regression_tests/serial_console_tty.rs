// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

use super::*;

#[test]
fn tx_only_irq_schedules_soft_progress_and_wakes_console_tx_waiters() {
    let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    let prev_ready = crate::scheduler_hook::process_deferred_work_ready();

    // Register TTY deferred callback directly (without privileged `cli`) and
    // enable soft-progress dispatch for the duration of this test.
    let _ =
        crate::scheduler_hook::register_soft_progress_callback_for_test(drain_pending_tty_signals);
    crate::scheduler_hook::set_process_deferred_work_ready_for_test(true);

    // Drain any pre-existing soft-progress state so IRQ_SOFT_PROGRESS_PENDING starts false.
    crate::scheduler_hook::drain_requested_soft_progress();
    CONSOLE_TX_WAKE_PENDING.store(false, Ordering::SeqCst);

    let epoch_before = CONSOLE_TX_WAIT_QUEUE.wake_epoch();
    let out_key_before = crate::wait_key::current_epoch(crate::wait_key::WaitKey::ConsoleOut);
    let in_key_before = crate::wait_key::current_epoch(crate::wait_key::WaitKey::ConsoleStdin);

    // Simulate a TX-only IRQ4 space wakeup with no other soft-progress producer.
    on_serial_tx_space_irq();
    assert!(CONSOLE_TX_WAKE_PENDING.load(Ordering::Acquire));

    // Process-context soft-progress drain MUST observe IRQ_SOFT_PROGRESS_PENDING,
    // invoke `drain_pending_tty_signals()`, clear the latch, bump the waitqueue
    // and ConsoleOut epochs, and leave ConsoleStdin untouched so O_RDONLY
    // `EPOLLIN | EPOLLET` watches never get spurious duplicate input edges.
    crate::scheduler_hook::drain_requested_soft_progress();

    assert!(
        !CONSOLE_TX_WAKE_PENDING.load(Ordering::Acquire),
        "TX-only IRQ must trigger drain_pending_tty_signals via IRQ_SOFT_PROGRESS_PENDING"
    );
    assert_ne!(
        CONSOLE_TX_WAIT_QUEUE.wake_epoch(),
        epoch_before,
        "drain_pending_tty_signals must wake CONSOLE_TX_WAIT_QUEUE on TX-only IRQ"
    );
    assert_ne!(
        crate::wait_key::current_epoch(crate::wait_key::WaitKey::ConsoleOut),
        out_key_before,
        "TX drain must advance WaitKey::ConsoleOut epoch"
    );
    assert_eq!(
        crate::wait_key::current_epoch(crate::wait_key::WaitKey::ConsoleStdin),
        in_key_before,
        "TX drain must NOT advance WaitKey::ConsoleStdin epoch"
    );

    crate::scheduler_hook::set_process_deferred_work_ready_for_test(prev_ready);
}
