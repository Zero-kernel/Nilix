// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for host-mapped audit attribution across inherited
//! `dac_origins`, held-PCB capability allocations (`eventfd2` / `pipe2`), and
//! user-namespace mapping transitions.

use super::*;

#[test]
fn inherited_dac_origins_keep_true_host_ids_before_and_after_uid_map() {
    mm::publish_heap_budgets();

    let root_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
    let child_ns = crate::user_namespace::UserNamespace::new_child(Arc::clone(&root_ns))
        .expect("create child user_ns");
    let child_ns_id = child_ns.id().raw();

    let proc_arc = Process::try_new_pcb(
        54322,
        1,
        ProcessNameSnapshot::from_parts("unshare-audit", ""),
        120,
    )
    .expect("create pcb");
    let pid = {
        let mut table = PROCESS_TABLE.lock();
        let idx = table.len();
        table.try_push(Some(Arc::clone(&proc_arc))).unwrap();
        {
            let mut p = proc_arc.lock();
            p.pid = idx;
            p.tgid = idx;
            {
                let mut c = p.credentials.credentials.write();
                c.uid = 1000;
                c.euid = 1000;
                c.suid = 1000;
                c.fsuid = 1000;
                c.gid = 1000;
                c.egid = 1000;
                c.sgid = 1000;
                c.fsgid = 1000;
                // Simulate `unshare(CLONE_NEWUSER)` inheriting parent-ns DAC IDs.
                c.inherit_dac_ids(&root_ns);
            }
            p.user_ns = Arc::clone(&child_ns);
        }
        idx
    };
    struct SlotCleanup(usize);
    impl Drop for SlotCleanup {
        fn drop(&mut self) {
            let mut table = PROCESS_TABLE.lock();
            if let Some(s) = table.get_mut(self.0) {
                *s = None;
            }
        }
    }
    let _cleanup = SlotCleanup(pid);

    // 1. Before uid_map/gid_map are written, inherited credentials still have
    //    true host identity 1000:1000 and live in `child_ns_id`.
    let before_map = audit_subject_for_pid(pid);
    assert_eq!(before_map.uid, 1000);
    assert_eq!(before_map.gid, 1000);
    assert_eq!(before_map.user_ns_id, child_ns_id);

    match syscall_entry_prepare(pid, 257, &[0; 6], None, false) {
        SyscallEntryState::Ready {
            audit_ids: Some((uid, gid, ns_id)),
            ..
        } => {
            assert_eq!(uid, 1000);
            assert_eq!(gid, 1000);
            assert_eq!(ns_id, child_ns_id);
        }
        other => panic!("expected Ready with inherited host ids, got {:?}", other),
    }

    // 2. Write `0 -> 1000` (and map local 1000 -> host 2000 as a trap for wrong-ns mapping):
    //    inherited credentials MUST STILL report host 1000 (not 65534 and not 2000!).
    child_ns
        .set_uid_map_from_parent(
            alloc::vec![
                crate::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                },
                crate::user_namespace::UidGidMapping {
                    ns_id: 1000,
                    host_id: 2000,
                    count: 1,
                },
            ],
            &root_ns,
            0,
            true,
            true,
        )
        .expect("set uid_map");
    child_ns
        .set_gid_map_from_parent(
            alloc::vec![
                crate::user_namespace::UidGidMapping {
                    ns_id: 0,
                    host_id: 1000,
                    count: 1,
                },
                crate::user_namespace::UidGidMapping {
                    ns_id: 1000,
                    host_id: 2000,
                    count: 1,
                },
            ],
            &root_ns,
            0,
            true,
            true,
        )
        .expect("set gid_map");

    let after_map = audit_subject_for_pid(pid);
    assert_eq!(after_map.uid, 1000);
    assert_eq!(after_map.gid, 1000);
    assert_eq!(after_map.user_ns_id, child_ns_id);

    let nonblocking = try_audit_subject_for_pid(pid).expect("uncontended try_audit_subject");
    assert_eq!(nonblocking.uid, 1000);
    assert_eq!(nonblocking.gid, 1000);
    assert_eq!(nonblocking.user_ns_id, child_ns_id);

    // 3. Even while holding `proc.lock()` (as `eventfd2` and `pipe2` do),
    //    `prepare_capability_allocation_authorized` embeds explicit host-mapped
    //    audit IDs directly on `ProcessCtx` so neither LSM denial hooks nor
    //    `emit_cap_allocate_audit` ever fail `try_lock()` or fall back to root 0.
    let (authority, shared_creds) = {
        let p = proc_arc.lock();
        (p.capability_table_authority(), p.shared_credentials())
    };
    let auth = shared_creds.begin_authorization();
    {
        let p = proc_arc.lock();
        // Verify `try_audit_subject_for_pid` would indeed fail under the held lock.
        assert!(try_audit_subject_for_pid(pid).is_none());
        let reservation = p
            .prepare_capability_allocation_authorized(&authority, auth)
            .expect("prepare cap allocation");
        let grant = reservation.install(cap::CapEntry::new(
            cap::CapObject::Pipe(cap::Pipe {
                pipe_id: 77,
                end_type: cap::PipeEndType::Read,
            }),
            cap::CapRights::READ,
        ));
        let cap_id = grant.audit();
        assert_ne!(cap_id, cap::CapId::INVALID);
        let _ = authority.table.revoke(cap_id);
    }
}
