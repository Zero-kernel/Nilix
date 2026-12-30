//! Stateful production-component oracles. No privileged instructions or mock kernel.
use kernel_core::{
    cgroup::HostedPidAdmission,
    signal::{PendingSignals, Signal},
    steal_hint::{ScanOutcome, StealHint},
    syscall::FutexWakeOp,
    usercopy::UserAddr,
};
use std::collections::VecDeque;

pub fn signal_sequence(data: &[u8]) {
    let mut actual = PendingSignals::new();
    let mut pending = [false; 64];
    for op in data.chunks_exact(2).take(512) {
        let n = op[1] as usize % 64;
        let signal = Signal::from_raw(n as i32 + 1).unwrap();
        match op[0] % 4 {
            0 => {
                actual.set(signal);
                pending[n] = true;
            }
            1 => {
                actual.clear(signal);
                pending[n] = false;
            }
            2 => {
                let expected = pending.iter().position(|&x| x);
                assert_eq!(actual.take_next().map(|s| s.as_u8() as usize - 1), expected);
                if let Some(i) = expected {
                    pending[i] = false;
                }
            }
            _ => {
                actual.clear_all();
                pending.fill(false);
            }
        }
        assert_eq!(actual.has_pending(), pending.iter().any(|&x| x));
        for (i, &want) in pending.iter().enumerate() {
            assert_eq!(
                actual.is_pending(Signal::from_raw(i as i32 + 1).unwrap()),
                want
            );
        }
    }
    for raw in [-1, 0, 65, i32::MAX] {
        assert!(Signal::from_raw(raw).is_err());
    }
}

pub fn futex_word(encoded: u32, old: u32) {
    let kind = (encoded >> 28) & 7;
    let cmp = (encoded >> 24) & 15;
    let result = FutexWakeOp::decode(encoded);
    if kind > 4 || cmp > 5 {
        assert!(result.is_err());
        return;
    }
    let signed = |n: u32| if n >= 2048 { n as i64 - 4096 } else { n as i64 };
    let arg = signed((encoded >> 12) & 4095);
    let arg = if encoded & 0x8000_0000 != 0 {
        2u32.pow(arg.rem_euclid(32) as u32)
    } else {
        arg as u32
    };
    let want = match kind {
        0 => arg,
        1 => (old as u64 + arg as u64) as u32,
        2 => old | arg,
        3 => old & !arg,
        _ => old ^ arg,
    };
    let lhs = old as i32 as i64;
    let rhs = signed(encoded & 4095);
    let compare = match cmp {
        0 => lhs == rhs,
        1 => lhs != rhs,
        2 => lhs < rhs,
        3 => lhs <= rhs,
        4 => lhs > rhs,
        _ => lhs >= rhs,
    };
    let actual = result.unwrap();
    assert_eq!(actual.apply(old), want, "word={encoded:#x} old={old:#x}");
    assert_eq!(
        actual.compare(old),
        compare,
        "word={encoded:#x} old={old:#x}"
    );
}

pub fn syscall_address(base: u64, offset: u64) {
    // Syscall user-pointer arithmetic only: this is not syscall execution.
    let sum = base as u128 + offset as u128;
    let address = UserAddr::new(base as usize);
    assert_eq!(
        address
            .checked_add(offset as usize)
            .map(|p| p.as_usize() as u128),
        (sum <= u64::MAX as u128).then_some(sum)
    );
    assert_eq!(
        address
            .checked_offset(offset as usize)
            .map(|p| p.as_usize() as u128),
        (sum < 0x0000_8000_0000_0000).then_some(sum)
    );
}

pub fn cgroup_sequence(initial: u64, limit: u64, data: &[u8]) {
    let actual = HostedPidAdmission::new(initial);
    let mut count = initial as u128;
    for &op in data.iter().take(512) {
        if op & 1 == 0 {
            let maximum = if op & 2 == 0 { Some(limit) } else { None };
            let accepted =
                count < u64::MAX as u128 && maximum.is_none_or(|m| count + 1 <= m as u128);
            assert_eq!(actual.admit(maximum), accepted);
            if accepted {
                count += 1;
            }
        } else {
            actual.release();
            count = count.saturating_sub(1);
        }
        assert_eq!(actual.count() as u128, count);
    }
}

pub fn scheduler_sequence(data: &[u8]) {
    let hint = StealHint::<4, 16>::new();
    let mut generation = [0u64; 4];
    let mut seen = [[None; 4]; 4];
    for op in data.chunks_exact(3).take(512) {
        let thief = op[1] as usize % 4;
        let source = op[2] as usize % 4;
        match op[0] % 4 {
            0 => {
                hint.publish_cpu(source);
                generation[source] += 1;
            }
            1 | 2 => {
                let seq = hint.scan_begin(thief, source, true).unwrap();
                assert_eq!(seq, generation[source]);
                // Publication between begin/end must invalidate the stale scan.
                if op[0] % 4 == 2 {
                    hint.publish_cpu(source);
                    generation[source] += 1;
                }
                hint.scan_end(thief, source, seq, ScanOutcome::Conclusive);
                seen[thief][source] = Some(seq);
            }
            _ => {
                let seq = hint.scan_begin(thief, source, true).unwrap();
                hint.scan_end(thief, source, seq, ScanOutcome::Inconclusive);
            }
        }
        for t in 0..4 {
            for s in 0..4 {
                let skip = seen[t][s] == Some(generation[s]);
                assert_eq!(hint.would_skip(t, s), skip);
                assert_eq!(hint.scan_begin(t, s, false).is_none(), skip);
            }
        }
    }
}

pub fn pipe_sequence(capacity: u8, data: &[u8]) {
    let capacity = capacity as usize + 1;
    let mut actual = ipc::pipe::HostedPipeBuffer::new(capacity);
    let mut bytes = VecDeque::new();
    let mut transaction = None;
    for op in data.chunks_exact(3).take(512) {
        let count = op[1] as usize;
        let mut output = vec![0xa5; count];
        match op[0] % 5 {
            0 => {
                let input = vec![op[2]; count];
                let n = count.min(capacity - bytes.len());
                assert_eq!(actual.write(&input), n);
                bytes.extend(input[..n].iter().copied());
            }
            1 | 2 => {
                let peek = op[0] % 5 == 2;
                let n = if !peek && transaction.is_some() {
                    0
                } else {
                    count.min(bytes.len())
                };
                let got = if peek {
                    actual.peek(&mut output)
                } else {
                    actual.read(&mut output)
                };
                assert_eq!(got, n);
                assert_eq!(
                    &output[..n],
                    &bytes.iter().copied().take(n).collect::<Vec<_>>()
                );
                assert!(output[n..].iter().all(|&x| x == 0xa5));
                if !peek {
                    bytes.drain(..n);
                }
            }
            3 => {
                let n = count.min(bytes.len());
                let expected = if transaction.is_none() && n > 0 {
                    Some(n)
                } else {
                    None
                };
                assert_eq!(actual.begin(&mut output), expected);
                if let Some(n) = expected {
                    assert_eq!(
                        &output[..n],
                        &bytes.iter().copied().take(n).collect::<Vec<_>>()
                    );
                    transaction = Some(n);
                }
            }
            _ => {
                if let Some(n) = transaction.take() {
                    let commit = op[2] & 1 == 0;
                    actual.finish(n, commit);
                    if commit {
                        bytes.drain(..n);
                    }
                }
            }
        }
        assert_eq!(actual.available(), bytes.len());
        assert_eq!(actual.space() + bytes.len(), capacity);
    }
}

/// Production reservation lifecycle with an independent byte-count oracle.
/// This is a hosted component workflow, not guest allocation or syscall E2E.
#[path = "../../kernel/mm/heap_workflow_test_support.rs"]
mod heap_workflow;

pub fn heap_owner_sequence(data: &[u8]) {
    heap_workflow::heap_owner_sequence(data).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    fn inputs(mut test: impl FnMut(&[u8])) {
        for seed in [1u64, 7, 0x5eed, 0xdeadbeef] {
            let mut rng = seed;
            for _ in 0..128 {
                let mut data = [0u8; 768];
                for byte in &mut data {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    *byte = rng as u8;
                }
                test(&data);
            }
        }
    }
    #[test]
    fn heap_owner_state_machine() {
        heap_workflow::run_regressions().unwrap();
        // Negative oracle checks: refused shrink, refused equal-size resize,
        // non-OwnerLimit refusal on usize::MAX, and unrelated error categories must fail.
        let mut stats = heap_workflow::WorkflowStats::default();
        let rejected_shrink = heap_workflow::verify_resize_outcome(
            0,
            0,
            128,
            0,
            Err(mm::heap_admission::HeapAdmissionError::OwnerLimit),
            128,
            128,
            0,
            1,
            128,
            &mut stats,
        );
        assert!(matches!(
            rejected_shrink,
            Err(heap_workflow::WorkflowError::UnexpectedResizeError { .. })
        ));
        let rejected_equal = heap_workflow::verify_resize_outcome(
            0,
            1,
            128,
            128,
            Err(mm::heap_admission::HeapAdmissionError::OwnerLimit),
            128,
            128,
            0,
            1,
            128,
            &mut stats,
        );
        assert!(matches!(
            rejected_equal,
            Err(heap_workflow::WorkflowError::UnexpectedResizeError { .. })
        ));
        for wrong_err in [
            mm::heap_admission::HeapAdmissionError::GlobalLimit,
            mm::heap_admission::HeapAdmissionError::BlockingIoOwnerLimit,
        ] {
            let rejected = heap_workflow::verify_resize_outcome(
                0,
                2,
                128,
                usize::MAX,
                Err(wrong_err),
                128,
                128,
                0,
                1,
                128,
                &mut stats,
            );
            assert!(matches!(
                rejected,
                Err(heap_workflow::WorkflowError::UnexpectedRefusalKind { .. })
            ));
        }
        // Missing rejection-counter increment on OwnerLimit must also fail.
        let rejected_counter = heap_workflow::verify_resize_outcome(
            0,
            3,
            128,
            usize::MAX,
            Err(mm::heap_admission::HeapAdmissionError::OwnerLimit),
            128,
            128,
            5,
            5,
            128,
            &mut stats,
        );
        assert!(matches!(
            rejected_counter,
            Err(heap_workflow::WorkflowError::AccountingMismatch {
                phase: "refused_resize_rejected_counter",
                ..
            })
        ));
        // Bounded growth (< owner ceiling) must reject impossible owner-local limit errors,
        // while still accepting shared/global limit refusal when accounting is preserved.
        for impossible_owner_err in [
            mm::heap_admission::HeapAdmissionError::OwnerLimit,
            mm::heap_admission::HeapAdmissionError::OwnerClassLimit,
        ] {
            let rejected = heap_workflow::verify_resize_outcome(
                0,
                4,
                64,
                128,
                Err(impossible_owner_err),
                64,
                64,
                0,
                1,
                64,
                &mut stats,
            );
            assert!(matches!(
                rejected,
                Err(heap_workflow::WorkflowError::UnexpectedRefusalKind { .. })
            ));
        }
        let shared_refusal = heap_workflow::verify_resize_outcome(
            0,
            5,
            64,
            128,
            Err(mm::heap_admission::HeapAdmissionError::GlobalLimit),
            64,
            64,
            0,
            0,
            64,
            &mut stats,
        );
        assert_eq!(shared_refusal, Ok(64));
        inputs(heap_owner_sequence);
    }
    #[test]
    fn signal_state_machine() {
        inputs(signal_sequence);
    }
    #[test]
    fn scheduler_state_machine() {
        inputs(scheduler_sequence);
    }
    #[test]
    fn pipe_state_machine() {
        inputs(|d| pipe_sequence(d[0], &d[1..]));
    }
    #[test]
    fn cgroup_state_machine() {
        inputs(|d| {
            for initial in [0, 1, u64::MAX - 1, u64::MAX] {
                cgroup_sequence(initial, d[0] as u64, d);
            }
        });
    }
    #[test]
    fn futex_arithmetic_differential() {
        inputs(|d| {
            for chunk in d.chunks_exact(8) {
                futex_word(
                    u32::from_le_bytes(chunk[..4].try_into().unwrap()),
                    u32::from_le_bytes(chunk[4..].try_into().unwrap()),
                );
            }
        });
        for op in 0..16 {
            for cmp in 0..16 {
                for arg in [0, 1, 31, 32, 2047, 2048, 4095] {
                    futex_word(op << 28 | cmp << 24 | arg << 12 | arg, 0x8000_0000);
                }
            }
        }
    }
    #[test]
    fn syscall_address_differential() {
        for base in [0, 1, 0x7fff_ffff_ffff, 0x8000_0000_0000, u64::MAX] {
            for offset in [0, 1, 4096, u64::MAX] {
                syscall_address(base, offset);
            }
        }
        inputs(|d| {
            for chunk in d.chunks_exact(16) {
                syscall_address(
                    u64::from_le_bytes(chunk[..8].try_into().unwrap()),
                    u64::from_le_bytes(chunk[8..].try_into().unwrap()),
                );
            }
        });
    }
    #[test]
    fn cgroup_hierarchy_rejection_rolls_back() {
        use kernel_core::cgroup::{self, CgroupControllers, CgroupLimits};
        mm::publish_heap_budgets();
        cgroup::init();
        let root = cgroup::root_cgroup();
        let root_before = root.get_stats().fds_current;
        let parent = cgroup::create_cgroup(0, CgroupControllers::FILES).unwrap();
        parent
            .set_limit(CgroupLimits {
                fds_max: Some(64),
                ..Default::default()
            })
            .unwrap();
        let leaf = cgroup::create_cgroup(parent.id(), CgroupControllers::FILES).unwrap();
        leaf.set_limit(CgroupLimits {
            fds_max: Some(8),
            ..Default::default()
        })
        .unwrap();
        let sibling = cgroup::create_cgroup(parent.id(), CgroupControllers::FILES).unwrap();
        sibling
            .set_limit(CgroupLimits {
                fds_max: Some(64),
                ..Default::default()
            })
            .unwrap();
        for round in 1..=32 {
            let count = 1 + round % 8;
            cgroup::try_charge_fds(leaf.id(), count).unwrap();
            assert!(cgroup::try_charge_fds(leaf.id(), 9 - count).is_err());
            assert_eq!(leaf.get_stats().fds_current, count);
            assert_eq!(parent.get_stats().fds_current, count);
            assert_eq!(root.get_stats().fds_current, root_before + count);
            // Sibling fits its own limit but must fail at the shared ancestor.
            assert!(cgroup::try_charge_fds(sibling.id(), 65 - count).is_err());
            assert_eq!(sibling.get_stats().fds_current, 0);
            assert_eq!(parent.get_stats().fds_current, count);
            assert_eq!(root.get_stats().fds_current, root_before + count);
            cgroup::try_charge_fds(sibling.id(), 64 - count).unwrap();
            assert_eq!(parent.get_stats().fds_current, 64);
            assert_eq!(root.get_stats().fds_current, root_before + 64);
            cgroup::uncharge_fds(sibling.id(), 64 - count);
            cgroup::uncharge_fds(leaf.id(), count);
            assert_eq!(parent.get_stats().fds_current, 0);
            assert_eq!(root.get_stats().fds_current, root_before);
            assert_eq!(leaf.get_stats().fds_current, 0);
            assert_eq!(sibling.get_stats().fds_current, 0);
        }
        // Concurrent sibling transfers use the real hierarchical charge path.
        // Keep headroom for charge-before-uncharge, and synchronize at intermediate
        // outbound checkpoints so a no-op `Ok(())` migration cannot satisfy the test.
        cgroup::try_charge_fds(leaf.id(), 4).unwrap();
        cgroup::try_charge_fds(sibling.id(), 4).unwrap();
        let fd_barrier = std::sync::Barrier::new(4);
        let fd_failures = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let fd_barrier = &fd_barrier;
                let fd_failures = &fd_failures;
                let leaf = &leaf;
                let sibling = &sibling;
                let parent = &parent;
                let root = &root;
                let a = leaf.id();
                let b = sibling.id();
                scope.spawn(move || {
                    for _ in 0..256 {
                        // Headroom (parent=64, sibling=64, leaf=8 with 4 owned units)
                        // guarantees every outbound and return migration must succeed.
                        if cgroup::migrate_fd_charges(1, a, b).is_err() {
                            fd_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if fd_barrier.wait().is_leader()
                            && fd_failures.load(std::sync::atomic::Ordering::Relaxed) == 0
                        {
                            if leaf.get_stats().fds_current != 0
                                || sibling.get_stats().fds_current != 8
                                || parent.get_stats().fds_current != 8
                                || root.get_stats().fds_current != root_before + 8
                            {
                                fd_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        fd_barrier.wait();
                        if cgroup::migrate_fd_charges(1, b, a).is_err() {
                            fd_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if fd_barrier.wait().is_leader()
                            && fd_failures.load(std::sync::atomic::Ordering::Relaxed) == 0
                        {
                            if leaf.get_stats().fds_current != 4
                                || sibling.get_stats().fds_current != 4
                                || parent.get_stats().fds_current != 8
                                || root.get_stats().fds_current != root_before + 8
                            {
                                fd_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        fd_barrier.wait();
                    }
                });
            }
        });
        assert_eq!(
            fd_failures.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "concurrent FD charge migration failed or missed intermediate checkpoint"
        );
        assert_eq!(leaf.get_stats().fds_current, 4);
        assert_eq!(sibling.get_stats().fds_current, 4);
        assert_eq!(parent.get_stats().fds_current, 8);
        assert_eq!(root.get_stats().fds_current, root_before + 8);
        cgroup::uncharge_fds(leaf.id(), 4);
        cgroup::uncharge_fds(sibling.id(), 4);
        assert_eq!(root.get_stats().fds_current, root_before);
        // Membership migration uses real task IDs in the cgroup registry;
        // scheduler/process execution is separately exercised in Ring 3.
        let pids_before = root.get_stats().pids_current;
        for task in 100000..100004 {
            leaf.attach_task(task).unwrap();
        }
        let barrier = std::sync::Barrier::new(4);
        let task_failures = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for task in 100000..100004 {
                let barrier = &barrier;
                let task_failures = &task_failures;
                let leaf = &leaf;
                let sibling = &sibling;
                let root = &root;
                let a = leaf.id();
                let b = sibling.id();
                scope.spawn(move || {
                    let migrate_one = |from, to, deadline: std::time::Instant| -> bool {
                        let mut busy_count = 0usize;
                        while std::time::Instant::now() < deadline {
                            match cgroup::migrate_task(task, from, to) {
                                Ok(()) => return true,
                                Err(cgroup::CgroupError::Busy) => {
                                    busy_count += 1;
                                    if busy_count % 64 == 0 {
                                        std::thread::sleep(std::time::Duration::from_micros(50));
                                    } else {
                                        std::thread::yield_now();
                                    }
                                }
                                Err(_) => return false,
                            }
                        }
                        false
                    };
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    barrier.wait();
                    for _ in 0..32 {
                        if !migrate_one(a, b, deadline) {
                            task_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if barrier.wait().is_leader()
                            && task_failures.load(std::sync::atomic::Ordering::Relaxed) == 0
                        {
                            let outbound_ok = leaf.task_count() == 0
                                && sibling.task_count() == 4
                                && root.get_stats().pids_current == pids_before + 4
                                && (100000..100004)
                                    .all(|t| !leaf.has_task(t) && sibling.has_task(t));
                            if !outbound_ok {
                                task_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        barrier.wait();
                        if !migrate_one(b, a, deadline) {
                            task_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if barrier.wait().is_leader()
                            && task_failures.load(std::sync::atomic::Ordering::Relaxed) == 0
                        {
                            let return_ok = leaf.task_count() == 4
                                && sibling.task_count() == 0
                                && root.get_stats().pids_current == pids_before + 4
                                && (100000..100004)
                                    .all(|t| leaf.has_task(t) && !sibling.has_task(t));
                            if !return_ok {
                                task_failures.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        barrier.wait();
                    }
                });
            }
        });
        assert_eq!(
            task_failures.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "concurrent task migration failed or missed intermediate checkpoint"
        );
        assert_eq!(leaf.task_count(), 4);
        assert_eq!(sibling.task_count(), 0);
        assert_eq!(root.get_stats().pids_current, pids_before + 4);
        for task in 100000..100004 {
            assert!(leaf.has_task(task));
            assert!(!sibling.has_task(task));
            leaf.detach_task(task).unwrap();
        }
        assert_eq!(root.get_stats().pids_current, pids_before);
        cgroup::delete_cgroup(leaf.id()).unwrap();
        cgroup::delete_cgroup(sibling.id()).unwrap();
        cgroup::delete_cgroup(parent.id()).unwrap();
    }

    #[test]
    fn failed_heap_growth_preserves_owner_ledger() {
        use mm::heap_admission::{try_reserve_owned, HeapClass, HeapOwner};
        let owner = HeapOwner::try_new().unwrap();
        for bytes in 1..=1024 {
            let mut reservation =
                try_reserve_owned(HeapClass::SocketPayload, bytes, Some(owner.clone())).unwrap();
            let before = owner.snapshot();
            assert!(reservation.resize(usize::MAX).is_err());
            assert_eq!(reservation.bytes(), bytes);
            assert_eq!(owner.snapshot().used_bytes, before.used_bytes);
            assert_eq!(owner.snapshot().limit_bytes, before.limit_bytes);
            assert_eq!(owner.snapshot().rejected, before.rejected + 1);
            // Aborting private construction releases its entire reservation.
            drop(reservation);
            assert!(owner.is_empty());
            let committed = try_reserve_owned(HeapClass::SocketPayload, bytes, Some(owner.clone()))
                .unwrap()
                .commit()
                .unwrap();
            assert_eq!(owner.snapshot().used_bytes, bytes);
            drop(committed);
            assert!(owner.is_empty());
        }
    }

    #[test]
    fn hostile_signal_context_properties() {
        use kernel_core::signal_frame::{parse_and_validate_mcontext, MCONTEXT_SIZE};
        // Linux x86-64 sigcontext ABI offsets, deliberately not imported from
        // the implementation: catches field-offset drift as well as policy.
        let mut seed = 0x9e3779b97f4a7c15u64;
        for round in 0..16384 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let rip = if round % 2 == 0 {
                seed & ((1 << 47) - 1)
            } else {
                seed
            };
            let rsp = if round % 3 == 0 {
                seed.rotate_left(17)
            } else {
                0x7000_0000
            };
            let mut context = [0xa5; MCONTEXT_SIZE];
            context[120..128].copy_from_slice(&rsp.to_le_bytes());
            context[128..136].copy_from_slice(&rip.to_le_bytes());
            context[136..144].copy_from_slice(&seed.to_le_bytes());
            let parsed = parse_and_validate_mcontext(&context);
            assert_eq!(
                parsed.is_ok(),
                rip < (1 << 47) && rsp < (1 << 47),
                "round={round} rip={rip:#x} rsp={rsp:#x}"
            );
            if let Ok(restored) = parsed {
                assert_eq!(restored.rip, rip);
                assert_eq!(restored.rsp, rsp);
                // Privileged flags (`RFLAGS_USER_CLEAR` = 0x1f7000) forbidden;
                // IF mandatory; user-controlled TF (0x100) and DF (0x400) preserved
                // across `rt_sigreturn` (handler entry separately clears TF/DF).
                assert_eq!(restored.rflags & 0x1f7000, 0);
                assert_eq!(restored.rflags & 0x500, seed & 0x500);
                assert_eq!(restored.rflags & 0x200, 0x200);
                assert_eq!(restored.rax, 0xa5a5a5a5a5a5a5a5);
            }
        }
        for bad in [1u64 << 47, 1 << 48, 0xffff800000000000, u64::MAX] {
            for offset in [120, 128] {
                let mut context = [0; MCONTEXT_SIZE];
                context[offset..offset + 8].copy_from_slice(&bad.to_le_bytes());
                assert!(parse_and_validate_mcontext(&context).is_err());
            }
        }
    }

    #[test]
    fn concurrent_pid_admission_never_exceeds_limit() {
        let counter = std::sync::Arc::new(HostedPidAdmission::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let c = counter.clone();
                std::thread::spawn(move || (0..100).filter(|_| c.admit(Some(31))).count())
            })
            .collect();
        assert_eq!(
            threads
                .into_iter()
                .map(|t| t.join().unwrap())
                .sum::<usize>(),
            31
        );
        assert_eq!(counter.count(), 31);
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let c = counter.clone();
                std::thread::spawn(move || {
                    for _ in 0..100 {
                        c.release();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(counter.count(), 0);
    }
}
