// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

use super::tests::{port_log, serial_test_state, IER_FULL_PULSES, TX_READY_MOCK};
use super::*;

#[test]
fn absent_uart_or_masked_irq4_timer_backstop_drains_and_wakes() {
    static WAKE_COUNT: AtomicUsize = AtomicUsize::new(0);
    fn test_waker() {
        WAKE_COUNT.fetch_add(1, Ordering::AcqRel);
    }

    let _guard = serial_test_state();
    WAKE_COUNT.store(0, Ordering::SeqCst);
    enable_serial_tx_irq();
    register_serial_tx_space_waker(test_waker);

    // Fill the entire user ring budget so no further user bytes fit.
    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let fill = alloc::vec![b'X'; user_cap];
    let mut filler = ConsoleWrite::begin_opt_nonblock(11, true);
    filler.write_lossy_bytes(&fill);
    assert_eq!(filler.finish_checked(), Ok(user_cap));
    assert!(!serial_tx_user_space_available());

    // 1. Functioning UART with permanently masked IRQ4: LSR_THRE is 1 on tick 3,
    //    drains a bounded burst cleanly and wakes waiters; then while LSR_THRE=0
    //    on tick 4 (simulating 115200-baud FIFO still draining after 1 ms), the
    //    backstop MUST NOT overrun the FIFO.
    TX_READY_MOCK.store(true, Ordering::SeqCst);
    let seq_before = serial_tx_drain_seq();
    let pulses_before = IER_FULL_PULSES.load(Ordering::SeqCst);

    // Tick 1 records pending state; tick 2 pulses IER without draining yet.
    serial_tx_kick_if_pending();
    assert_eq!(serial_tx_drain_seq(), seq_before);
    serial_tx_kick_if_pending();
    assert!(
        IER_FULL_PULSES.load(Ordering::SeqCst) > pulses_before,
        "second stalled tick must pulse IER for lost-edge recovery"
    );
    assert_eq!(serial_tx_drain_seq(), seq_before);

    // Tick 3 detects IER pulse produced zero IRQ4 progress -> drains via THRE=1,
    // advances drain seq, and invokes the space waker.
    let wakes_before = WAKE_COUNT.load(Ordering::Acquire);
    serial_tx_kick_if_pending();
    assert!(
        serial_tx_drain_seq() != seq_before,
        "third stalled tick must drain via fallback and advance drain sequence"
    );
    assert!(
        WAKE_COUNT.load(Ordering::Acquire) > wakes_before,
        "fallback timer drain must invoke serial TX space waker"
    );
    assert!(
        serial_tx_user_space_available(),
        "fallback timer drain must restore user ring headroom"
    );
    let drained_after_3 = port_log().len();
    assert!(drained_after_3 > 0);

    // Tick 4 with THRE=0 must NOT forcibly overrun a real 115200-baud FIFO.
    TX_READY_MOCK.store(false, Ordering::SeqCst);
    serial_tx_kick_if_pending();
    assert_eq!(
        port_log().len(),
        drained_after_3,
        "masked-IRQ4 fallback must respect LSR_THRE=0 and avoid FIFO overrun"
    );

    // 2. Truly stuck / absent UART where LSR_THRE stays 0 for
    //    `SERIAL_TX_STUCK_THRE_TICKS` consecutive ticks: must eventually force
    //    a bounded FIFO batch so user writes never hang permanently.
    let seq_stuck = serial_tx_drain_seq();
    let wakes_stuck = WAKE_COUNT.load(Ordering::Acquire);
    for _ in 1..SERIAL_TX_STUCK_THRE_TICKS {
        serial_tx_kick_if_pending();
    }
    assert!(
        port_log().len() > drained_after_3,
        "stuck THRE=0 hardware must still drain a bounded batch after threshold"
    );
    assert_ne!(serial_tx_drain_seq(), seq_stuck);
    assert!(WAKE_COUNT.load(Ordering::Acquire) > wakes_stuck);

    TX_READY_MOCK.store(true, Ordering::SeqCst);
    flush_serial_sync();
}

#[test]
fn write_bytes_with_wait_excludes_buffered_prefix() {
    let _guard = serial_test_state();
    enable_serial_tx_irq();

    // Buffered prefix ("abc") must NOT be counted in `write_bytes_with_wait(b"X")`.
    let mut session = ConsoleWrite::begin(61);
    session.write_str("abc");
    assert_eq!(session.write_bytes_with_wait(b"X", |_| true), Ok(1));
    assert_eq!(session.finish_checked(), Ok(4));
    flush_serial_sync();

    // With exactly 3 bytes of user headroom and an aborting waiter, flushing the
    // 3-byte prefix leaves 0 room for `b"X"` -> must return `Err(Interrupted)`,
    // NOT `Ok(3)`.
    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let prefill = alloc::vec![b'K'; user_cap - 3];
    let mut prep = ConsoleWrite::begin_opt_nonblock(61, true);
    prep.write_lossy_bytes(&prefill);
    assert_eq!(prep.finish_checked(), Ok(user_cap - 3));

    let mut session2 = ConsoleWrite::begin(61);
    session2.write_str("abc");
    assert_eq!(
        session2.write_bytes_with_wait(b"X", |_| false),
        Err(ConsoleStop::Interrupted)
    );

    flush_serial_sync();
}

#[test]
fn interrupted_final_flush_reports_exact_emitted_bytes_not_buffered() {
    static WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn abort_wait(_seq: u64) -> bool {
        WAIT_CALLS.fetch_add(1, Ordering::AcqRel);
        false
    }

    let _guard = serial_test_state();
    WAIT_CALLS.store(0, Ordering::SeqCst);
    enable_serial_tx_irq();
    register_console_tx_waiter(abort_wait);

    // Leave room for exactly 32 user payload bytes for stream 21 (same stream
    // so no separating newline is needed).
    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let prefill = alloc::vec![b'P'; user_cap - 32];
    let mut prep = ConsoleWrite::begin_opt_nonblock(21, true);
    prep.write_lossy_bytes(&prefill);
    assert_eq!(prep.finish_checked(), Ok(user_cap - 32));

    // Push 100 ASCII bytes (< SERIAL_CHUNK): stays buffered until `finish_checked()`.
    let payload = [b'Q'; 100];
    let mut writer = ConsoleWrite::begin(21);
    writer.write_lossy_bytes(&payload);
    assert_eq!(WAIT_CALLS.load(Ordering::Acquire), 0);

    // Final flush admits 32 bytes, hits full ring, waiter returns false (EINTR).
    // Must report EXACTLY 32 (never 100!).
    let res = writer.finish_checked();
    assert_eq!(res, Ok(32));
    assert_eq!(WAIT_CALLS.load(Ordering::Acquire), 1);

    // Now ring user budget is completely full: a second 64-byte write that is
    // interrupted before any byte is admitted must return `Err(Interrupted)`.
    let mut writer2 = ConsoleWrite::begin(21);
    writer2.write_lossy_bytes(&[b'R'; 64]);
    assert_eq!(writer2.finish_checked(), Err(ConsoleStop::Interrupted));
    assert_eq!(WAIT_CALLS.load(Ordering::Acquire), 2);

    flush_serial_sync();
}

#[test]
fn invalid_utf8_and_latin1_expansion_never_overreports_before_emit() {
    fn abort_wait(_seq: u64) -> bool {
        false
    }

    let _guard = serial_test_state();
    enable_serial_tx_irq();
    register_console_tx_waiter(abort_wait);

    // Saturate the user TX budget completely.
    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let prefill = alloc::vec![b'F'; user_cap];
    let mut prep = ConsoleWrite::begin_opt_nonblock(31, true);
    prep.write_lossy_bytes(&prefill);
    assert_eq!(prep.finish_checked(), Ok(user_cap));

    // 129 bytes of 0xFF expand to 258 UTF-8 bytes under Latin-1 encoding,
    // overflowing the 256-byte staging buffer on byte 129. Interruption before
    // emitting any byte must return `Err(Interrupted)`, NEVER `Ok(128)`.
    let invalid = [0xFFu8; 129];
    let mut latin1 = ConsoleWrite::begin(31);
    latin1.write_latin1_or_utf8_bytes(&invalid);
    assert_eq!(latin1.finish_checked(), Err(ConsoleStop::Interrupted));

    // Same for lossy UTF-8 (`0xFF` -> 3-byte U+FFFD).
    let mut lossy = ConsoleWrite::begin(31);
    lossy.write_lossy_bytes(&invalid);
    assert_eq!(lossy.finish_checked(), Err(ConsoleStop::Interrupted));

    // Now drain and leave room for exactly 10 output bytes (stream 31).
    flush_serial_sync();
    let prefill2 = alloc::vec![b'G'; user_cap - 10];
    let mut prep2 = ConsoleWrite::begin_opt_nonblock(31, true);
    prep2.write_lossy_bytes(&prefill2);
    assert_eq!(prep2.finish_checked(), Ok(user_cap - 10));

    // 10 output bytes hold exactly 5 Latin-1 2-byte characters (`5` input bytes).
    let mut latin1_partial = ConsoleWrite::begin(31);
    latin1_partial.write_latin1_or_utf8_bytes(&[0xFFu8; 20]);
    assert_eq!(latin1_partial.finish_checked(), Ok(5));

    // Drain and leave room for exactly 10 output bytes: 3 U+FFFD chars = 9 bytes
    // (the 4th 3-byte U+FFFD must NOT split across the 1 remaining byte), so
    // exact input progress is `3` input bytes.
    flush_serial_sync();
    let mut prep3 = ConsoleWrite::begin_opt_nonblock(31, true);
    prep3.write_lossy_bytes(&prefill2);
    assert_eq!(prep3.finish_checked(), Ok(user_cap - 10));

    let mut lossy_partial = ConsoleWrite::begin(31);
    lossy_partial.write_lossy_bytes(&[0xFFu8; 20]);
    assert_eq!(lossy_partial.finish_checked(), Ok(3));

    flush_serial_sync();
}

#[test]
fn partial_ring_admission_preserves_multibyte_utf8_boundaries() {
    let _guard = serial_test_state();
    enable_serial_tx_irq();

    // Leave exactly 2 payload bytes of user headroom for stream 41.
    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let prefill = alloc::vec![b'Z'; user_cap - 2];
    let mut prep = ConsoleWrite::begin_opt_nonblock(41, true);
    prep.write_lossy_bytes(&prefill);
    assert_eq!(prep.finish_checked(), Ok(user_cap - 2));

    // "AéB" is [0x41, 0xC3, 0xA9, 0x42]. With 2 bytes free, admission MUST
    // accept only "A" (1 byte) and refuse to split 'é' across emits.
    let sample = "AéB".as_bytes();
    let mut writer = ConsoleWrite::begin_opt_nonblock(41, true);
    writer.write_lossy_bytes(sample);
    assert_eq!(writer.finish_checked(), Ok(1));

    // With only 1 byte free now, trying to emit "éB" must return WouldBlock
    // (0 bytes accepted) rather than splitting the 2-byte 'é' scalar.
    let mut writer2 = ConsoleWrite::begin_opt_nonblock(41, true);
    writer2.write_lossy_bytes("éB".as_bytes());
    assert_eq!(writer2.finish_checked(), Err(ConsoleStop::WouldBlock));

    // Verify no orphan continuation/lead byte reached the UART ring.
    flush_serial_sync();
    let log = port_log();
    assert_eq!(log.len(), user_cap - 1);
    assert_eq!(*log.last().unwrap(), b'A');
}

#[test]
fn nonblock_console_write_never_invokes_waiter_and_backpressure_wakes() {
    static WAKE_COUNT: AtomicUsize = AtomicUsize::new(0);
    fn test_waker() {
        WAKE_COUNT.fetch_add(1, Ordering::AcqRel);
    }
    fn panic_waiter(_seq: u64) -> bool {
        panic!("non-blocking console write must never invoke blocking waiter");
    }

    let _guard = serial_test_state();
    WAKE_COUNT.store(0, Ordering::SeqCst);
    enable_serial_tx_irq();
    register_serial_tx_space_waker(test_waker);
    register_console_tx_waiter(panic_waiter);

    let user_cap = SERIAL_TX_BUF_CAP - SERIAL_USER_KERNEL_RESERVE;
    let prefill = alloc::vec![b'N'; user_cap - 10];
    let mut prep = ConsoleWrite::begin_opt_nonblock(51, true);
    prep.write_lossy_bytes(&prefill);
    assert_eq!(prep.finish_checked(), Ok(user_cap - 10));

    // Partial non-blocking write returns exact 10 bytes without invoking waiter.
    let mut nb1 = ConsoleWrite::begin_opt_nonblock(51, true);
    nb1.write_lossy_bytes(&[b'M'; 64]);
    assert_eq!(nb1.finish_checked(), Ok(10));

    // Full non-blocking write returns WouldBlock without invoking waiter.
    let mut nb2 = ConsoleWrite::begin_opt_nonblock(51, true);
    nb2.write_lossy_bytes(&[b'M'; 64]);
    assert_eq!(nb2.finish_checked(), Err(ConsoleStop::WouldBlock));

    // Synchronous flush (`flush_serial_sync`) must also wake console TX waiters.
    let wakes_before = WAKE_COUNT.load(Ordering::Acquire);
    flush_serial_sync();
    assert!(
        WAKE_COUNT.load(Ordering::Acquire) > wakes_before,
        "synchronous ring drain must notify console TX space waker"
    );

    // While kernel backpressure queue is active, `serial_tx_user_space_available()`
    // must report false even though ring is empty, preventing tight spin loops.
    BACKPRESSURE_NEXT_TICKET.store(2, Ordering::SeqCst);
    BACKPRESSURE_SERVING_TICKET.store(1, Ordering::SeqCst);
    assert!(!serial_tx_user_space_available());
    BACKPRESSURE_SERVING_TICKET.store(2, Ordering::SeqCst);
    assert!(serial_tx_user_space_available());
}
