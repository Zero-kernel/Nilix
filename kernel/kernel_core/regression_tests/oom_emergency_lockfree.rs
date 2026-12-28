// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression test for lock-free OOM-victim / exit-teardown emergency reserve
//! tracking across the full PID space while `proc.lock()` is contended (PR #644 / #455).

use super::*;

#[test]
fn emergency_alloc_pid_remains_active_under_proc_lock_contention() {
    let pid: ProcessId = PID_MAX - 10;
    let proc_arc = Process::try_new_pcb(
        pid,
        0,
        ProcessNameSnapshot::from_parts("oom-emergency", ""),
        120,
    )
    .expect("pcb");

    struct CleanupRange(ProcessId, ProcessId);
    impl Drop for CleanupRange {
        fn drop(&mut self) {
            for p in self.0..=self.1 {
                unregister_emergency_alloc_pid(p);
            }
        }
    }
    // Reserve 40 distinct PIDs at the top of `1..=PID_MAX` (>32) to prove the
    // full-range atomic bitmap never drops registrations under mass teardown.
    let range_start = PID_MAX - 39;
    let _cleanup = CleanupRange(range_start, PID_MAX);

    for p in range_start..=PID_MAX {
        assert!(!is_emergency_alloc_pid(p));
    }
    for p in range_start..=PID_MAX {
        if p != pid {
            register_emergency_alloc_pid(p);
        }
    }

    // Requesting a fatal exit registers `pid` in the lock-free bitmap even with
    // 39 other dying PIDs already registered.
    {
        let mut p = proc_arc.lock();
        let _ = request_process_exit_locked(&mut p, -9, 1);
        // While `proc_arc.lock()` is STILL HELD (making `arc.try_lock()` fail),
        // the lock-free bitmap MUST still grant emergency allocation access.
        assert!(proc_arc.try_lock().is_none());
        assert!(
            is_emergency_alloc_pid(pid),
            "OOM/exit victim must retain emergency reserve privilege while proc.lock() is held"
        );
    }

    // Transitioning into teardown (`claim_exit_locked`) keeps the bit set even
    // as `pending_kill` flips to `false`.
    {
        let mut p = proc_arc.lock();
        assert!(claim_exit_locked(&mut p));
        assert!(!p.pending_kill.load(Ordering::Acquire));
        assert!(p.teardown_claimed.load(Ordering::Acquire));
        assert!(
            is_emergency_alloc_pid(pid),
            "teardown-claimed task must retain lock-free emergency reserve privilege"
        );
    }

    for p in range_start..=PID_MAX {
        assert!(
            is_emergency_alloc_pid(p),
            "all 40 concurrent dying PIDs must remain tracked lock-free"
        );
    }

    unregister_emergency_alloc_pid(pid);
    assert!(!is_emergency_alloc_pid(pid));
}
