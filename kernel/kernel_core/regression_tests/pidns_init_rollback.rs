// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for PID namespace init rollback on failed first fork
//! (`kc-cgroup-ns-9` in #440), cascading teardown of concurrently published
//! siblings/descendants, and rollback cleanup of emergency-allocation flags.

use super::*;
use crate::process::{
    cleanup_unscheduled_process, is_emergency_alloc_pid, unregister_emergency_alloc_pid, Process,
    ProcessArc, ProcessNameSnapshot, ProcessState, PROCESS_TABLE,
};

struct ReservedPidsGuard<const N: usize> {
    pids: [Option<ProcessId>; N],
    published: [Option<ProcessArc>; N],
}

impl<const N: usize> ReservedPidsGuard<N> {
    fn reserve() -> Self {
        let raw = crate::process::reserve_test_pids::<N>();
        Self {
            pids: raw.map(Some),
            published: core::array::from_fn(|_| None),
        }
    }

    fn pid(&self, idx: usize) -> ProcessId {
        self.pids[idx].expect("reserved test PID slot already disarmed")
    }

    fn disarm(&mut self, idx: usize) {
        self.pids[idx] = None;
        self.published[idx] = None;
    }

    fn publish(&mut self, idx: usize, ns: &PidNamespaceArc, state: ProcessState) -> ProcessArc {
        let pid = self.pid(idx);
        let mut chain = assign_pid_chain(Arc::clone(ns), pid).expect("assign_pid_chain");
        let pcb =
            Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("pidns-rb", ""), 120)
                .expect("try_new_pcb");
        {
            let mut proc = pcb.lock();
            proc.state = state;
            proc.stopped = matches!(state, ProcessState::Stopped);
            core::mem::swap(&mut proc.pid_ns_chain, &mut chain);
        }
        let previous_slot = {
            let mut table = PROCESS_TABLE.lock();
            while table.len() <= pid {
                table.try_push(None).expect("grow PROCESS_TABLE");
            }
            core::mem::replace(table.get_mut(pid).unwrap(), Some(Arc::clone(&pcb)))
        };
        drop(previous_slot);
        self.published[idx] = Some(Arc::clone(&pcb));
        pcb
    }
}

impl<const N: usize> Drop for ReservedPidsGuard<N> {
    fn drop(&mut self) {
        for idx in 0..N {
            let Some(pid) = self.pids[idx].take() else {
                continue;
            };
            let expected = self.published[idx].take();
            let removed = {
                let mut table = PROCESS_TABLE.lock();
                if let Some(slot) = table.get_mut(pid) {
                    let is_ours = match (&expected, slot.as_ref()) {
                        (Some(ours), Some(cur)) => Arc::ptr_eq(ours, cur),
                        // Unused reservation still holds the static placeholder (`pid == 0`).
                        (None, Some(cur)) => cur.lock().pid == 0,
                        _ => false,
                    };
                    if is_ours {
                        let entry = slot.take();
                        if expected.is_some() {
                            unregister_emergency_alloc_pid(pid);
                        }
                        entry
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let (Some(ours), Some(_)) = (expected, removed) {
                let chain = {
                    let mut proc = ours.lock();
                    proc.state = ProcessState::Terminated;
                    core::mem::replace(
                        &mut proc.pid_ns_chain,
                        AdmittedVec::new(HeapClass::CoreProcess),
                    )
                };
                if !chain.is_empty() {
                    detach_pid_chain(&chain, pid);
                }
            }
        }
    }
}

#[test]
fn failed_first_fork_retries_as_init() {
    mm::publish_heap_budgets();
    let reserved = ReservedPidsGuard::<2>::reserve();
    let pid_first = reserved.pid(0);
    let pid_retry = reserved.pid(1);
    let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
    let first = assign_pid_chain(ns.clone(), pid_first).unwrap();
    assert!(ns.is_init(pid_first));

    // Fork cleanup after PID assignment, before the child runs.
    detach_pid_chain(&first, pid_first);
    assert_eq!(ns.init_global_pid(), None);
    assert_eq!(ns.member_count(), 0);
    assert!(!ns.is_shutting_down());

    let retry = assign_pid_chain(ns.clone(), pid_retry).unwrap();
    assert_eq!(ns.lookup_global(1), Some(pid_retry));
    assert!(ns.is_init(pid_retry));
    detach_pid_chain(&retry, pid_retry);
}

#[test]
fn failed_init_with_published_sibling_and_descendant_cascades_sigkill() {
    mm::publish_heap_budgets();
    let mut reserved = ReservedPidsGuard::<4>::reserve();
    let pid_init = reserved.pid(0);
    let pid_sibling = reserved.pid(1);
    let pid_descendant = reserved.pid(2);
    let pid_after = reserved.pid(3);
    let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
    let descendant_ns = PidNamespace::new_child(ns.clone()).unwrap();

    // Fork A acquires PID 1 (init) in `ns` but has not finished committing.
    let first = assign_pid_chain(ns.clone(), pid_init).unwrap();
    assert!(ns.is_init(pid_init));

    // Concurrent Fork B publishes as PID 2 in `ns` (in job-control Stopped state),
    // and Fork C publishes in a descendant namespace under `ns`.
    let pcb_b = reserved.publish(1, &ns, ProcessState::Stopped);
    let pcb_c = reserved.publish(2, &descendant_ns, ProcessState::Ready);
    assert_eq!(ns.lookup_global(2), Some(pid_sibling));
    assert_eq!(descendant_ns.lookup_global(1), Some(pid_descendant));

    // Fork A fails a later step and rolls back via `detach_pid_chain`.
    detach_pid_chain(&first, pid_init);

    assert!(ns.is_shutting_down());
    assert!(descendant_ns.is_shutting_down());
    assert_eq!(ns.init_global_pid(), None);

    let sigkill_code = crate::signal::signal_exit_code(crate::signal::Signal::SIGKILL);
    {
        let proc_b = pcb_b.lock();
        assert!(
            proc_b.pending_kill.load(Ordering::Acquire),
            "published sibling must receive shutdown cascade kill"
        );
        assert_eq!(
            proc_b.pending_exit_code.load(Ordering::Acquire),
            sigkill_code
        );
        assert!(
            !proc_b.stopped,
            "SIGKILL cascade must un-stop stopped sibling"
        );
    }
    {
        let proc_c = pcb_c.lock();
        assert!(
            proc_c.pending_kill.load(Ordering::Acquire),
            "published descendant-namespace task must receive shutdown cascade kill"
        );
        assert_eq!(
            proc_c.pending_exit_code.load(Ordering::Acquire),
            sigkill_code
        );
    }

    assert_eq!(
        assign_pid_chain(ns, pid_after).err(),
        Some(PidNamespaceError::NamespaceShuttingDown)
    );
}

#[test]
fn provisioning_sibling_rollback_clears_emergency_alloc_privilege() {
    mm::publish_heap_budgets();
    let mut reserved = ReservedPidsGuard::<2>::reserve();
    let pid_init = reserved.pid(0);
    let pid_sibling = reserved.pid(1);
    let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();

    // Fork A holds PID 1 (init) while concurrent Fork B is published in Provisioning state.
    let first = assign_pid_chain(ns.clone(), pid_init).unwrap();
    let pcb_b = reserved.publish(1, &ns, ProcessState::Provisioning);

    // Fork A rolls back, triggering the shutdown cascade against Provisioning sibling B.
    detach_pid_chain(&first, pid_init);
    assert!(ns.is_shutting_down());
    assert!(pcb_b.lock().pending_kill.load(Ordering::Acquire));
    assert!(
        is_emergency_alloc_pid(pid_sibling),
        "shutdown cascade registers killed sibling for emergency allocation"
    );

    // Transfer cleanup ownership of `pid_sibling` to `cleanup_unscheduled_process`
    // so the guard never touches a slot recycled by a concurrent test.
    reserved.disarm(1);
    cleanup_unscheduled_process(pid_sibling);
    assert!(
        !is_emergency_alloc_pid(pid_sibling),
        "unscheduled rollback must clear emergency allocation privilege before PID reuse"
    );
    assert_eq!(ns.lookup_global(2), None);
}

#[test]
fn uncommitted_init_is_not_selected_as_orphan_reaper() {
    mm::publish_heap_budgets();
    let mut reserved = ReservedPidsGuard::<1>::reserve();
    let pid_init = reserved.pid(0);
    let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();

    // 1. Pre-reservation state: Ready with `procfs_unpublished = true`.
    let pcb_init = reserved.publish(0, &ns, ProcessState::Ready);
    pcb_init.lock().procfs_unpublished = true;
    {
        let table = PROCESS_TABLE.lock();
        assert_eq!(
            crate::process::resolve_reaper_locked(&table, pid_init),
            None,
            "unpublished Ready init must not adopt orphans before fork commits"
        );
    }

    // 2. Scheduler-reservation state: Provisioning (even if procfs_unpublished were false).
    {
        let mut proc = pcb_init.lock();
        proc.state = ProcessState::Provisioning;
        proc.procfs_unpublished = false;
    }
    {
        let table = PROCESS_TABLE.lock();
        assert_eq!(
            crate::process::resolve_reaper_locked(&table, pid_init),
            None,
            "uncommitted Provisioning init must not adopt orphans before fork commits"
        );
    }

    // 3. Once committed (`publish_ready_at`: Ready + procfs_unpublished = false), it becomes a valid reaper.
    {
        let mut proc = pcb_init.lock();
        proc.state = ProcessState::Ready;
        proc.procfs_unpublished = false;
    }
    {
        let table = PROCESS_TABLE.lock();
        assert_eq!(
            crate::process::resolve_reaper_locked(&table, pid_init),
            Some(pid_init)
        );
    }
}

#[test]
fn last_init_exit_does_not_reopen_namespace() {
    mm::publish_heap_budgets();
    let reserved = ReservedPidsGuard::<2>::reserve();
    let pid_init = reserved.pid(0);
    let pid_after = reserved.pid(1);
    let ns = PidNamespace::new_child(ROOT_PID_NAMESPACE.clone()).unwrap();
    let init = assign_pid_chain(ns.clone(), pid_init).unwrap();
    // handle_namespace_init_death precedes detach on real exit.
    assert!(ns.mark_shutting_down());
    detach_pid_chain(&init, pid_init);
    assert!(ns.is_shutting_down());
    assert_eq!(ns.init_global_pid(), None);
    assert_eq!(
        assign_pid_chain(ns, pid_after).err(),
        Some(PidNamespaceError::NamespaceShuttingDown)
    );
}
