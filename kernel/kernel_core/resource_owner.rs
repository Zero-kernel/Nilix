//! S7: Canonical Owner-Identity Resolver for the Shared Resource Ledger.
//!
//! Provides ONE canonical resolution path across `user_ns` for every kernel
//! subsystem (`kernel_core`, `vfs`, `ipc`, `kernel`) instead of duplicating
//! `resolve_process_host_euid` / `current_caller_host_uid` per file.
//!
//! Lock order:
//! - Uses `creds_arc.begin_authorization()` -> re-verify `proc.lock()` -> read
//!   `host_*_ids(&user_ns)` so credential write contention never falls back to a
//!   wrong UID or skips blocking authorization.
//! - Unmapped UIDs fail closed to `UNMAPPED_HOST_UID` (`u32::MAX`) with
//!   `in_initial_user_ns = false`.
//! - Nested user namespaces ALWAYS produce `in_initial_user_ns = false`,
//!   strictly excluding nested `user_ns` root from drawing on any root reserve.

use alloc::sync::Arc;
use mm::resource_ledger::{ResourcePrincipal, UNMAPPED_HOST_UID};

use crate::process::{current_pid, get_process, Credentials, ProcessArc};
use crate::user_namespace::UserNamespace;

/// Capture a consistent `(Credentials, UserNamespace)` snapshot for `proc_arc`
/// using canonical lock order (`begin_authorization()` -> `proc.lock()`).
#[inline]
fn with_authorized_creds<R>(
    proc_arc: &ProcessArc,
    f: impl FnOnce(&Credentials, &UserNamespace) -> R,
) -> R {
    let mut creds_arc = {
        let proc = proc_arc.lock();
        proc.shared_credentials()
    };
    loop {
        let auth = creds_arc.begin_authorization();
        let verified = {
            let proc = proc_arc.lock();
            let live_creds = proc.shared_credentials();
            if Arc::ptr_eq(&live_creds, &creds_arc) {
                Ok(Arc::clone(&proc.user_ns))
            } else {
                Err(live_creds)
            }
        };
        match verified {
            Ok(user_ns) => {
                let creds = auth.read();
                return f(&creds, &user_ns);
            }
            Err(next_creds) => {
                drop(auth);
                creds_arc = next_creds;
                core::hint::spin_loop();
            }
        }
    }
}

/// Resolve `proc_arc`'s effective host-UID charging principal.
pub fn resolve_effective_host_principal(proc_arc: &ProcessArc) -> ResourcePrincipal {
    with_authorized_creds(proc_arc, |creds, user_ns| {
        let (host_uid, _) = creds.host_effective_ids(user_ns);
        match host_uid {
            Some(uid) => ResourcePrincipal::effective_host_uid(uid, user_ns.is_root()),
            None => ResourcePrincipal::effective_host_uid(UNMAPPED_HOST_UID, false),
        }
    })
}

/// Resolve `proc_arc`'s effective host UID (`UNMAPPED_HOST_UID` if unmapped).
#[inline]
pub fn resolve_process_host_euid(proc_arc: &ProcessArc) -> u32 {
    resolve_effective_host_principal(proc_arc)
        .host_uid()
        .unwrap_or(UNMAPPED_HOST_UID)
}

/// Resolve `proc_arc`'s real host-UID charging principal.
pub fn resolve_real_host_principal(proc_arc: &ProcessArc) -> ResourcePrincipal {
    with_authorized_creds(proc_arc, |creds, user_ns| {
        let (host_uid, _) = creds.host_real_ids(user_ns);
        match host_uid {
            Some(uid) => ResourcePrincipal::real_host_uid(uid, user_ns.is_root()),
            None => ResourcePrincipal::real_host_uid(UNMAPPED_HOST_UID, false),
        }
    })
}

/// Resolve `proc_arc`'s filesystem host-UID (`fsuid`) charging principal.
pub fn resolve_fsuid_host_principal(proc_arc: &ProcessArc) -> ResourcePrincipal {
    with_authorized_creds(proc_arc, |creds, user_ns| {
        let (host_uid, _) = creds.host_fs_ids(user_ns);
        match host_uid {
            Some(uid) => ResourcePrincipal::fs_host_uid(uid, user_ns.is_root()),
            None => ResourcePrincipal::fs_host_uid(UNMAPPED_HOST_UID, false),
        }
    })
}

/// Resolve `proc_arc`'s namespace-scoped `(user_ns_id, uid)` principal.
pub fn resolve_user_ns_uid_principal(proc_arc: &ProcessArc) -> ResourcePrincipal {
    with_authorized_creds(proc_arc, |creds, user_ns| {
        ResourcePrincipal::user_ns_uid(user_ns.id().raw(), creds.uid, user_ns.is_root())
    })
}

/// Resolve the calling task's effective host-UID charging principal.
///
/// Kernel/test contexts with `current_pid() == None` resolve to host root in
/// the initial user namespace (`uid = 0, in_initial_user_ns = true`). Missing
/// PCB for a live PID fails closed to `UNMAPPED_HOST_UID` (`in_initial_user_ns = false`).
#[inline]
pub fn current_effective_host_principal() -> ResourcePrincipal {
    let Some(pid) = current_pid() else {
        return ResourcePrincipal::effective_host_uid(0, true);
    };
    let Some(proc_arc) = get_process(pid) else {
        return ResourcePrincipal::effective_host_uid(UNMAPPED_HOST_UID, false);
    };
    resolve_effective_host_principal(&proc_arc)
}

/// Resolve the calling task's effective host UID (`UNMAPPED_HOST_UID` if unmapped).
#[inline]
pub fn current_effective_host_uid() -> u32 {
    current_effective_host_principal()
        .host_uid()
        .unwrap_or(UNMAPPED_HOST_UID)
}

/// Resolve the calling task's real host-UID charging principal.
#[inline]
pub fn current_real_host_principal() -> ResourcePrincipal {
    let Some(pid) = current_pid() else {
        return ResourcePrincipal::real_host_uid(0, true);
    };
    let Some(proc_arc) = get_process(pid) else {
        return ResourcePrincipal::real_host_uid(UNMAPPED_HOST_UID, false);
    };
    resolve_real_host_principal(&proc_arc)
}

/// Resolve the calling task's filesystem host-UID (`fsuid`) charging principal.
#[inline]
pub fn current_fsuid_host_principal() -> ResourcePrincipal {
    let Some(pid) = current_pid() else {
        return ResourcePrincipal::fs_host_uid(0, true);
    };
    let Some(proc_arc) = get_process(pid) else {
        return ResourcePrincipal::fs_host_uid(UNMAPPED_HOST_UID, false);
    };
    resolve_fsuid_host_principal(&proc_arc)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use core::sync::atomic::{AtomicBool, Ordering};
    use mm::resource_ledger::OwnerKey;
    use std::time::Duration;

    #[test]
    fn s7_owner_resolver_handles_nested_user_ns_and_cred_contention() {
        mm::publish_heap_budgets();

        let root_uns = Arc::clone(&crate::user_namespace::ROOT_USER_NAMESPACE);
        let child_uns = UserNamespace::new_child_with_owner(Arc::clone(&root_uns), Some((0, 0)))
            .expect("nested root user_ns");

        let proc_arc = crate::process::Process::try_new_pcb(
            68501,
            0,
            crate::process::ProcessNameSnapshot::from_parts("s7-owner-test", ""),
            120,
        )
        .expect("pcb");

        // 1. Initial user_ns host root IS eligible for root reserve.
        {
            let mut p = proc_arc.lock();
            let mut c = Credentials::with_ids(0, 0, 0, 0);
            c.inherit_dac_ids(&root_uns);
            let _ = p.replace_credentials_arc(Arc::new(crate::process::SharedCredentials::new(c)));
            p.user_ns = Arc::clone(&root_uns);
        }
        let init_root = resolve_effective_host_principal(&proc_arc);
        assert_eq!(init_root.owner, OwnerKey::EffectiveHostUid(0));
        assert!(init_root.eligible_for_root_reserve());

        // 2. Nested user_ns with host UID 0 MUST NOT be eligible for root reserve!
        {
            let mut p = proc_arc.lock();
            p.user_ns = Arc::clone(&child_uns);
        }
        let nested_root = resolve_effective_host_principal(&proc_arc);
        assert_eq!(nested_root.owner, OwnerKey::EffectiveHostUid(0));
        assert!(!nested_root.in_initial_user_ns);
        assert!(!nested_root.eligible_for_root_reserve());

        // 3. Distinct real vs effective vs fsuid resolve to their respective keys.
        let creds_arc = {
            let mut p = proc_arc.lock();
            let mut c = Credentials::with_ids(1001, 1001, 1002, 1002);
            c.fsuid = 1003;
            c.inherit_dac_ids(&root_uns);
            let shared = Arc::new(crate::process::SharedCredentials::new(c));
            let _ = p.replace_credentials_arc(Arc::clone(&shared));
            p.user_ns = Arc::clone(&root_uns);
            shared
        };
        assert_eq!(
            resolve_real_host_principal(&proc_arc).owner,
            OwnerKey::RealHostUid(1001)
        );
        assert_eq!(
            resolve_effective_host_principal(&proc_arc).owner,
            OwnerKey::EffectiveHostUid(1002)
        );
        assert_eq!(
            resolve_fsuid_host_principal(&proc_arc).owner,
            OwnerKey::FsHostUid(1003)
        );

        // 4. Blocking authorization under credential writer contention.
        let writer_ready = Arc::new(AtomicBool::new(false));
        let release_writer = Arc::new(AtomicBool::new(false));
        let w_creds = Arc::clone(&creds_arc);
        let w_ready = Arc::clone(&writer_ready);
        let w_rel = Arc::clone(&release_writer);

        let writer = std::thread::spawn(move || {
            w_creds
                .mutate(|guard| {
                    w_ready.store(true, Ordering::Release);
                    while !w_rel.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    guard.euid = 1002;
                    Ok(crate::process::CredentialMutation::Changed(()))
                })
                .expect("cred mutation");
        });
        while !writer_ready.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let p_clone = Arc::clone(&proc_arc);
        let reader = std::thread::spawn(move || resolve_effective_host_principal(&p_clone));
        std::thread::sleep(Duration::from_millis(10));
        assert!(
            !reader.is_finished(),
            "resolver must block on active cred writer"
        );
        release_writer.store(true, Ordering::Release);
        writer.join().expect("writer");
        let resolved = reader.join().expect("reader");
        assert_eq!(resolved.owner, OwnerKey::EffectiveHostUid(1002));
    }
}
