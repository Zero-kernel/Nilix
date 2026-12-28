// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for VT-d fault quarantine FPD silencing, unattached SID
//! exact 65536-bit tracking across ring wrap and invalidation retries,
//! ClearedNeedsFlush detach FPD cleanup, bus-root fallback BME isolation, and
//! pending-invalidation handoff on attach (PR #602 / #438).

use super::*;

#[test]
fn unattached_ring_wrap_preserves_failed_retry_logging_and_caps_65_sid_repeats() {
    mm::publish_heap_budgets();

    let mut registry = AttachmentRegistry::try_new().expect("allocate exact 65536-bit bitmaps");
    let mut rl = crate::fault::FaultLogRateLimiter::new();

    // SID 0x3001 transitions P=0,FPD=0 -> P=0,FPD=1 on pass 1, but hardware
    // invalidation fails so `complete_quarantine_invalidation` does NOT run.
    let mut failed_entry = ContextEntry::empty();
    let outcome1 = apply_context_quarantine_entry(&mut failed_entry);
    assert!(!failed_entry.is_present());
    assert!(failed_entry.is_fpd());
    assert!(outcome1.fpd_written);
    let plan1 = plan_fault_quarantine(&mut registry, 0x3001, outcome1);
    assert_eq!(plan1.disposition, QuarantineDisposition::NewlyQuarantined);
    assert_eq!(
        plan1.invalidation,
        QuarantineInvalidation::ContextGlobalOnly
    );

    // Cycle >64 other unattached SIDs without FPD hardware (simulating context
    // table OOM) so 0x3001 is evicted from the 64-slot transient ring AND
    // `overflow_quarantine_inv` is retired by another SID's global flush.
    let no_ctx_outcome = QuarantinedContextOutcome {
        prev_domain: None,
        fpd_written: false,
        already_fpd_silent: false,
    };
    for i in 0..(MAX_QUARANTINED_UNATTACHED_SIDS + 8) {
        let sid = 0x2000u16.wrapping_add(i as u16);
        let p = plan_fault_quarantine(&mut registry, sid, no_ctx_outcome);
        assert_eq!(p.disposition, QuarantineDisposition::NewlyQuarantined);
        assert_eq!(
            rl.decide(0, sid, true),
            crate::fault::FaultLogDecision::EmitFull
        );
        registry.complete_quarantine_invalidation(sid, p.invalidation);
        let _ = rl.decide(0, sid, false);
    }

    // Cycling all 65+ previously completed SIDs again without FPD hardware must
    // classify EVERY repeat as AlreadyQuarantined and suppress all logs.
    for i in 0..(MAX_QUARANTINED_UNATTACHED_SIDS + 8) {
        let sid = 0x2000u16.wrapping_add(i as u16);
        let p = plan_fault_quarantine(&mut registry, sid, no_ctx_outcome);
        assert_eq!(
            p.disposition,
            QuarantineDisposition::AlreadyQuarantined,
            "completed unattached SID {sid:#x} must stay AlreadyQuarantined after ring eviction"
        );
        assert_eq!(p.invalidation, QuarantineInvalidation::None);
        assert_eq!(
            rl.decide(0, sid, false),
            crate::fault::FaultLogDecision::Suppress
        );
    }

    // Retrying evicted SID 0x3001 whose pass-1 invalidation failed MUST still
    // report NewlyQuarantined (even though hardware FPD=1 is already set and
    // another SID cleared overflow_quarantine_inv) so its first fault record is
    // never silently dropped.
    let retry_outcome = apply_context_quarantine_entry(&mut failed_entry);
    assert!(retry_outcome.already_fpd_silent);
    let retry_plan = plan_fault_quarantine(&mut registry, 0x3001, retry_outcome);
    assert_eq!(
        retry_plan.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert_eq!(
        rl.decide(0, 0x3001, true),
        crate::fault::FaultLogDecision::EmitFull
    );

    // Once pass-1 retry completes, subsequent repeats are AlreadyQuarantined
    // with zero invalidations and suppressed logging.
    registry.complete_quarantine_invalidation(0x3001, retry_plan.invalidation);
    registry.mark_bme_disabled(0x3001, retry_plan.bme_epoch);
    let repeat_outcome = apply_context_quarantine_entry(&mut failed_entry);
    let repeat_plan = plan_fault_quarantine(&mut registry, 0x3001, repeat_outcome);
    assert_eq!(
        repeat_plan.disposition,
        QuarantineDisposition::AlreadyQuarantined
    );
    assert_eq!(repeat_plan.invalidation, QuarantineInvalidation::None);
    assert!(repeat_plan.needs_bme_disable);
    assert_eq!(repeat_plan.bme_epoch, UNATTACHED_RECHECK_BME_EPOCH);
    assert!(registry.bme_epoch_still_active(0x3001, repeat_plan.bme_epoch));
    assert_eq!(
        rl.decide(0, 0x3001, false),
        crate::fault::FaultLogDecision::Suppress
    );

    // If a rogue present hardware context later appears on that previously
    // quarantined unattached SID and GlobalBoth fails, the retry must STILL
    // report NewlyQuarantined (not AlreadyQuarantined) and request BME disable.
    let mut rogue_reappeared = ContextEntry::new_passthrough(12);
    let rogue_outcome1 = apply_context_quarantine_entry(&mut rogue_reappeared);
    let rogue_plan1 = plan_fault_quarantine(&mut registry, 0x3001, rogue_outcome1);
    assert_eq!(
        rogue_plan1.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert_eq!(rogue_plan1.invalidation, QuarantineInvalidation::GlobalBoth);
    assert!(rogue_plan1.needs_bme_disable);
    // Simulate GlobalBoth failure -> retry sees FPD=1 already set, yet must
    // still report NewlyQuarantined and GlobalBoth.
    let rogue_outcome2 = apply_context_quarantine_entry(&mut rogue_reappeared);
    assert!(rogue_outcome2.already_fpd_silent);
    let rogue_plan2 = plan_fault_quarantine(&mut registry, 0x3001, rogue_outcome2);
    assert_eq!(
        rogue_plan2.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert_eq!(rogue_plan2.invalidation, QuarantineInvalidation::GlobalBoth);
    assert!(rogue_plan2.needs_bme_disable);
}

#[test]
fn cleared_needs_flush_detach_retry_clears_concurrent_quarantine_fpd() {
    let mut entry = ContextEntry::empty();
    // Concurrent `quarantine_fault_source` ran between `begin_detach_state`
    // (on a `ClearedNeedsFlush` retry) and acquiring `table_lock`, setting FPD=1.
    let q_outcome = apply_context_quarantine_entry(&mut entry);
    assert!(!entry.is_present());
    assert!(entry.is_fpd());
    assert!(q_outcome.fpd_written);

    // Detach retry (`context_already_cleared == true`) must clear FPD=1 back to
    // P=0, FPD=0 and request a DID=0 context flush.
    let action = clear_context_entry_for_detach(&mut entry, 5, true)
        .expect("ClearedNeedsFlush retry must clear concurrent FPD=1");
    assert_eq!(action, DetachContextAction::ClearedFpd);
    assert!(!entry.is_present());
    assert!(!entry.is_fpd());

    // Subsequent clean check is a no-op.
    assert_eq!(
        clear_context_entry_for_detach(&mut entry, 5, true).unwrap(),
        DetachContextAction::Unchanged
    );

    // An unexpectedly present context on a ClearedNeedsFlush retry fails closed.
    let mut unexpected_present = ContextEntry::new_passthrough(5);
    assert!(matches!(
        clear_context_entry_for_detach(&mut unexpected_present, 5, true),
        Err(IommuError::HardwareInitFailed)
    ));
}

#[test]
fn bus_root_fallback_allocates_nonzero_bme_epoch_for_unattached_sid() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let unattached_sid: u16 = 0x0418;

    let (epoch, needs_bme) =
        record_bus_root_fallback_quarantine(&mut registry, unattached_sid, true, true);
    assert_ne!(
        epoch, 0,
        "unattached SID on bus-root fallback must receive a non-zero BME epoch"
    );
    assert!(needs_bme);
    assert!(registry.bme_epoch_still_active(unattached_sid, epoch));

    // Marking BME disabled with the matching epoch retires background sweeps
    // while keeping the epoch valid for live-fault BME verification until
    // `attach_device` clears unattached quarantine state.
    registry.mark_bme_disabled(unattached_sid, epoch);
    assert!(!has_any_pending_bme_target(&registry));
    assert!(registry.bme_epoch_still_active(unattached_sid, epoch));
    let (epoch2, needs_bme2) =
        record_bus_root_fallback_quarantine(&mut registry, unattached_sid, true, true);
    assert!(needs_bme2);
    assert_eq!(epoch2, UNATTACHED_RECHECK_BME_EPOCH);
    assert!(registry.bme_epoch_still_active(unattached_sid, epoch2));
    let _ = registry.clear_unattached_quarantined(unattached_sid);
    assert!(!registry.bme_epoch_still_active(unattached_sid, epoch));
    assert!(!registry.bme_epoch_still_active(unattached_sid, epoch2));
}

#[test]
fn clear_unattached_quarantined_surfaces_pending_global_invalidation_for_attach() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let sid: u16 = 0x0520;

    // Rogue present hardware context on an unattached SID queues GlobalBoth;
    // simulate hardware invalidation failure (complete_quarantine_invalidation not called).
    let mut rogue = ContextEntry::new_passthrough(11);
    let outcome = apply_context_quarantine_entry(&mut rogue);
    let plan = plan_fault_quarantine(&mut registry, sid, outcome);
    assert_eq!(plan.invalidation, QuarantineInvalidation::GlobalBoth);
    assert!(!registry.complete);

    // When `attach_device` later takes ownership of `sid`, clearing the
    // unattached quarantine state must surface `GlobalBoth` so `attach_device`
    // retires the uncompleted wider invalidation rather than dropping it.
    let (was_q, pending_inv, had_bme_pending) = registry.clear_unattached_quarantined(sid);
    assert!(was_q);
    assert!(had_bme_pending);
    assert_eq!(pending_inv, QuarantineInvalidation::GlobalBoth);
}

#[test]
fn reappearing_present_context_on_quarantined_attachment_resets_bme_and_log_state() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let sid: u16 = 0x0610;
    let domain_id: DomainId = 7;
    registry.records.ensure_capacity_for(1).unwrap();
    let initial_epoch = registry.alloc_bme_epoch();
    let _ = registry.records.insert_unique_reserved(
        sid,
        AttachmentRecord {
            domain_id,
            domain: None,
            state: AttachmentState::Live,
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: initial_epoch,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );

    // Complete first quarantine pass (invalidation + BME disable).
    let mut entry = ContextEntry::new_passthrough(domain_id);
    let outcome1 = apply_context_quarantine_entry(&mut entry);
    let plan1 = plan_fault_quarantine(&mut registry, sid, outcome1);
    assert_eq!(plan1.disposition, QuarantineDisposition::NewlyQuarantined);
    assert!(plan1.needs_bme_disable);
    registry.complete_quarantine_invalidation(sid, plan1.invalidation);
    registry.mark_bme_disabled(sid, plan1.bme_epoch);

    // Now a present hardware context unexpectedly reappears for the already
    // quarantined attachment. Quarantine must re-request BME disable with a
    // fresh epoch, and if invalidation fails on the first attempt, the retry
    // (now seeing an absent FPD=1 entry) must still report NewlyQuarantined
    // and needs_bme_disable=true.
    let mut reappeared = ContextEntry::new_passthrough(domain_id);
    let outcome2 = apply_context_quarantine_entry(&mut reappeared);
    let plan2 = plan_fault_quarantine(&mut registry, sid, outcome2);
    assert_eq!(plan2.disposition, QuarantineDisposition::NewlyQuarantined);
    assert!(plan2.needs_bme_disable);
    assert_ne!(plan2.bme_epoch, plan1.bme_epoch);

    // Stale old BME epoch must not mark the fresh quarantine pass disabled.
    registry.mark_bme_disabled(sid, plan1.bme_epoch);
    assert!(!registry.records.get(&sid).unwrap().bme_disabled);

    // Simulate invalidation failure (complete_quarantine_invalidation NOT called):
    // retry sees P=0, FPD=1, yet must still preserve NewlyQuarantined and BME.
    let retry_outcome = apply_context_quarantine_entry(&mut reappeared);
    assert!(retry_outcome.already_fpd_silent);
    let retry_plan = plan_fault_quarantine(&mut registry, sid, retry_outcome);
    assert_eq!(
        retry_plan.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert!(retry_plan.needs_bme_disable);
    assert_eq!(retry_plan.bme_epoch, plan2.bme_epoch);
    assert_eq!(
        retry_plan.invalidation,
        QuarantineInvalidation::DeviceContextAndGlobalIotlb(domain_id)
    );

    // Complete invalidation and BME disable with the new epoch; subsequent
    // repeat fault returns AlreadyQuarantined with zero invalidations while
    // still permitting live-fault BME verification on the active epoch.
    registry.complete_quarantine_invalidation(sid, retry_plan.invalidation);
    registry.mark_bme_disabled(sid, retry_plan.bme_epoch);
    let steady_outcome = apply_context_quarantine_entry(&mut reappeared);
    let steady_plan = plan_fault_quarantine(&mut registry, sid, steady_outcome);
    assert_eq!(
        steady_plan.disposition,
        QuarantineDisposition::AlreadyQuarantined
    );
    assert!(steady_plan.needs_bme_disable);
    assert_eq!(steady_plan.bme_epoch, retry_plan.bme_epoch);
    assert!(registry.bme_epoch_still_active(sid, steady_plan.bme_epoch));
    assert_eq!(steady_plan.invalidation, QuarantineInvalidation::None);
    // Transient failure during live-fault BME verification re-arms the sweep.
    registry.requeue_bme_sweep(sid, steady_plan.bme_epoch);
    assert!(has_any_pending_bme_target(&registry));
}

#[test]
fn overflow_walk_revoking_present_context_resets_bme_and_log_state() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let attached_sid: u16 = 0x0710;
    let unattached_sid: u16 = 0x0711;
    let domain_id: DomainId = 9;
    registry.records.ensure_capacity_for(1).unwrap();
    let initial_epoch = registry.alloc_bme_epoch();
    let _ = registry.records.insert_unique_reserved(
        attached_sid,
        AttachmentRecord {
            domain_id,
            domain: None,
            state: AttachmentState::FaultQuarantined,
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: initial_epoch,
            bme_disabled: true,
            bme_sweep_pending: false,
            first_fault_logged: true,
        },
    );

    // Pre-mark the unattached SID as fully quarantined + BME-disabled.
    let mut unattached_entry = ContextEntry::empty();
    let u_out1 = apply_context_quarantine_entry(&mut unattached_entry);
    let u_plan1 = plan_fault_quarantine(&mut registry, unattached_sid, u_out1);
    registry.complete_quarantine_invalidation(unattached_sid, u_plan1.invalidation);
    registry.mark_bme_disabled(unattached_sid, u_plan1.bme_epoch);

    // Overflow walk discovers and revokes PRESENT contexts for both SIDs.
    let mut attached_entry = ContextEntry::new_passthrough(domain_id);
    let _ = apply_context_quarantine_entry(&mut attached_entry);
    record_overflow_revoked_context(&mut registry, attached_sid, domain_id);

    let mut unattached_rogue = ContextEntry::new_passthrough(12);
    let _ = apply_context_quarantine_entry(&mut unattached_rogue);
    record_overflow_revoked_context(&mut registry, unattached_sid, 12);
    assert!(!registry.complete);

    // Simulate successful global invalidation at the end of overflow walk.
    for record in registry.records.values_mut() {
        record.pending_quarantine_inv = QuarantineInvalidation::None;
    }
    registry.retire_all_unattached_invalidations();

    // Subsequent fault processing sees P=0, FPD=1 for both SIDs, yet MUST still
    // report NewlyQuarantined and require BME disable with a fresh epoch.
    let a_follow_out = apply_context_quarantine_entry(&mut attached_entry);
    assert!(a_follow_out.already_fpd_silent);
    let a_follow_plan = plan_fault_quarantine(&mut registry, attached_sid, a_follow_out);
    assert_eq!(
        a_follow_plan.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert!(a_follow_plan.needs_bme_disable);
    assert_ne!(a_follow_plan.bme_epoch, initial_epoch);

    let u_follow_out = apply_context_quarantine_entry(&mut unattached_rogue);
    assert!(u_follow_out.already_fpd_silent);
    let u_follow_plan = plan_fault_quarantine(&mut registry, unattached_sid, u_follow_out);
    assert_eq!(
        u_follow_plan.disposition,
        QuarantineDisposition::NewlyQuarantined
    );
    assert!(u_follow_plan.needs_bme_disable);
    assert_ne!(u_follow_plan.bme_epoch, u_plan1.bme_epoch);
}

#[test]
fn collect_pending_bme_targets_iterates_attached_and_unattached_in_sorted_batches() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    registry.records.ensure_capacity_for(3).unwrap();
    for &(sid, bme_disabled) in &[(0x0300u16, false), (0x0100u16, false), (0x0200u16, true)] {
        let epoch = registry.alloc_bme_epoch();
        let _ = registry.records.insert_unique_reserved(
            sid,
            AttachmentRecord {
                domain_id: 1,
                domain: None,
                state: AttachmentState::FaultQuarantined,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: epoch,
                bme_disabled,
                bme_sweep_pending: !bme_disabled,
                first_fault_logged: false,
            },
        );
    }
    // Add two unattached quarantined SIDs (one pending BME, one already disabled).
    let u_pending_epoch =
        registry.upsert_unattached_quarantined(0x0180, QuarantineInvalidation::None, false, true);
    let u_done_epoch =
        registry.upsert_unattached_quarantined(0x0250, QuarantineInvalidation::None, false, true);
    registry.mark_bme_disabled(0x0250, u_done_epoch);

    let mut collected = alloc::vec::Vec::new();
    let mut min_sid = 0u32;
    let mut batch = [(0u16, 0u64); 2];
    while min_sid <= u16::MAX as u32 {
        let n = collect_pending_bme_targets(&mut registry, min_sid, &mut batch);
        if n == 0 {
            break;
        }
        collected.extend_from_slice(&batch[..n]);
        min_sid = (batch[n - 1].0 as u32) + 1;
    }

    let sids: alloc::vec::Vec<u16> = collected.iter().map(|&(s, _)| s).collect();
    assert_eq!(sids, alloc::vec![0x0100, 0x0180, 0x0300]);
    assert_eq!(collected[1].1, u_pending_epoch);
}

#[test]
fn overflow_bme_sweep_discovers_more_than_64_revoked_unattached_sids() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    // Revoke 80 unattached PRESENT contexts (> 64-slot ring capacity).
    for i in 0..80u16 {
        record_overflow_revoked_context(&mut registry, 0x2000 + i, 5);
    }

    let mut disabled_count = 0usize;
    let mut min_sid = 0u32;
    let mut batch = [(0u16, 0u64); 16];
    while min_sid <= u16::MAX as u32 {
        let n = collect_pending_bme_targets(&mut registry, min_sid, &mut batch);
        if n == 0 {
            break;
        }
        for &(sid, epoch) in &batch[..n] {
            assert_ne!(epoch, 0);
            assert!(
                registry.bme_epoch_still_active(sid, epoch),
                "re-registered evicted SID {:04x} must have an active BME epoch",
                sid
            );
            registry.mark_bme_disabled(sid, epoch);
            disabled_count += 1;
        }
        min_sid = (batch[n - 1].0 as u32) + 1;
    }
    assert_eq!(disabled_count, 80);
    // Second sweep finds nothing left to disable.
    assert_eq!(collect_pending_bme_targets(&mut registry, 0, &mut batch), 0);

    // If bus 0x20 later undergoes corrupt-root revocation, all 80 previously
    // disabled SIDs (including those evicted from the 64-slot ring) must be
    // requeued into the pending BME bitmap so the overflow sweep isolates them.
    reset_quarantine_state_for_revoked_bus(&mut registry, 0x20, false);
    let mut requeued = 0usize;
    let mut min_sid = 0u32;
    while min_sid <= u16::MAX as u32 {
        let n = collect_pending_bme_targets(&mut registry, min_sid, &mut batch);
        if n == 0 {
            break;
        }
        for &(sid, epoch) in &batch[..n] {
            assert_eq!(sid >> 8, 0x20);
            assert!(registry.bme_epoch_still_active(sid, epoch));
            registry.mark_bme_disabled(sid, epoch);
            requeued += 1;
        }
        min_sid = (batch[n - 1].0 as u32) + 1;
    }
    assert_eq!(requeued, 80);

    // If a quarantined device is detached and reattached as Live before a BME
    // retry sweep runs, `collect_pending_bme_targets` must skip it completely.
    let reattached_sid: u16 = 0x2005;
    let _ = registry.clear_unattached_quarantined(reattached_sid);
    registry.records.ensure_capacity_for(1).unwrap();
    let live_epoch = registry.alloc_bme_epoch();
    let _ = registry.records.insert_unique_reserved(
        reattached_sid,
        AttachmentRecord {
            domain_id: 42,
            domain: None,
            state: AttachmentState::Live,
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: live_epoch,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );
    assert_eq!(collect_pending_bme_targets(&mut registry, 0, &mut batch), 0);
    assert!(!has_any_pending_bme_target(&registry));
}

#[test]
fn clear_bme_sweep_pending_retires_sweep_without_suppressing_future_live_fault_bme() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let sid: u16 = 0x3108;

    // First fault on unattached SID when PCI device is currently absent:
    // FPD=1 written, invalidation completes, then `DeviceNotFound` clears
    // sweep-pending ONLY (leaving `bme_disabled_unattached_bitmap` clear).
    let mut entry = ContextEntry::empty();
    let out1 = apply_context_quarantine_entry(&mut entry);
    let plan1 = plan_fault_quarantine(&mut registry, sid, out1);
    assert!(plan1.needs_bme_disable);
    registry.complete_quarantine_invalidation(sid, plan1.invalidation);
    registry.clear_bme_sweep_pending(sid, plan1.bme_epoch);

    // Background sweeps must NOT repeatedly probe the absent BDF.
    assert!(!has_any_pending_bme_target(&registry));

    // If a real PCI function later appears at `sid` and faults with the same
    // FPD=1 context, a fresh fault must STILL request BME disable!
    let out2 = apply_context_quarantine_entry(&mut entry);
    assert!(out2.already_fpd_silent);
    let plan2 = plan_fault_quarantine_with_fresh(&mut registry, sid, out2, true);
    assert!(plan2.needs_bme_disable);
    assert_ne!(plan2.bme_epoch, 0);

    // Once BME disable genuinely succeeds, background sweeps stay empty while
    // subsequent live faults still verify BME via `UNATTACHED_RECHECK_BME_EPOCH`
    // (zero ring churn, and automatically rejected if later attached).
    registry.mark_bme_disabled(sid, plan2.bme_epoch);
    assert!(!has_any_pending_bme_target(&registry));
    let out3 = apply_context_quarantine_entry(&mut entry);
    let plan3 = plan_fault_quarantine_with_fresh(&mut registry, sid, out3, true);
    assert!(plan3.needs_bme_disable);
    assert_eq!(plan3.bme_epoch, UNATTACHED_RECHECK_BME_EPOCH);
    assert!(registry.bme_epoch_still_active(sid, plan3.bme_epoch));
    // Re-attaching `sid` invalidates `UNATTACHED_RECHECK_BME_EPOCH`.
    let _ = registry.clear_unattached_quarantined(sid);
    assert!(!registry.bme_epoch_still_active(sid, plan3.bme_epoch));

    // Verify per-SID fresh-fault distinction during persistent invalidation
    // failure: pure retries (`fresh_hw_fault == false`) keep `DeviceNotFound`
    // retired from sweeps even if other SIDs fault, while a fresh hardware
    // fault for THAT exact SID (`fresh_hw_fault == true`) re-arms BME sweep.
    let retry_sid: u16 = 0x3109;
    let mut entry_retry = ContextEntry::empty();
    let r_out1 = apply_context_quarantine_entry(&mut entry_retry);
    let r_plan1 = plan_fault_quarantine_with_fresh(&mut registry, retry_sid, r_out1, true);
    assert!(has_any_pending_bme_target(&registry));
    // Invalidation fails (not completed), and PCI probe gets `DeviceNotFound`.
    registry.clear_bme_sweep_pending(retry_sid, r_plan1.bme_epoch);
    assert!(!has_any_pending_bme_target(&registry));

    // Pure invalidation retry (`fresh_hw_fault == false`): stays retired and
    // must NOT request inline BME disable on a later-appearing function.
    let r_out2 = apply_context_quarantine_entry(&mut entry_retry);
    let r_plan2 = plan_fault_quarantine_with_fresh(&mut registry, retry_sid, r_out2, false);
    assert!(!r_plan2.needs_bme_disable);
    registry.requeue_bme_sweep_if_live(retry_sid, r_plan2.bme_epoch);
    assert!(!has_any_pending_bme_target(&registry));

    // Device reappears and generates a fresh hardware fault for `retry_sid`
    // (`fresh_hw_fault == true`): re-arms BME sweep even while invalidation
    // continues failing!
    let r_out3 = apply_context_quarantine_entry(&mut entry_retry);
    let _r_plan3 = plan_fault_quarantine_with_fresh(&mut registry, retry_sid, r_out3, true);
    assert!(has_any_pending_bme_target(&registry));

    // If a clean Live replacement attachment supersedes a stale quarantine
    // retry (`fresh_hw_fault == false`), the stale retry must retire without
    // revoking the replacement; a genuine new fault (`fresh_hw_fault == true`)
    // on the replacement attachment must NOT be skipped.
    let repl_sid: u16 = 0x3110;
    registry.records.ensure_capacity_for(1).unwrap();
    let repl_epoch = registry.alloc_bme_epoch();
    let _ = registry.records.insert_unique_reserved(
        repl_sid,
        AttachmentRecord {
            domain_id: 21,
            domain: None,
            state: AttachmentState::Live,
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: repl_epoch,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );
    // Live replacement with an owed pre-attach audit log emits LogOnlyRetired
    // without revoking the replacement; once logged (`has_pending_audit_log ==
    // false`), stale retries retire silently, while a genuine new fault
    // (`fresh_hw_fault == true`) still quarantines the replacement.
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, repl_sid, false, true),
        Some(QuarantineWorkResult::LogOnlyRetired)
    );
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, repl_sid, false, false),
        Some(QuarantineWorkResult::StaleRetired)
    );
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, repl_sid, true, true),
        None
    );

    // Evicted unattached SID whose first invalidation failed (NOT yet in
    // `quarantined_unattached_bitmap`) must STILL retry while
    // `overflow_quarantine_inv` is pending, whereas an unrelated cleanly
    // detached SID retires (preserving its audit log if owed).
    let detached_sid: u16 = 0x3111;
    let evicted_failed_sid: u16 = 0x3112;
    let _ = registry.upsert_unattached_quarantined(
        evicted_failed_sid,
        QuarantineInvalidation::GlobalBoth,
        true,
        true,
    );
    // Evict `evicted_failed_sid` out of the 64-slot ring into `overflow_quarantine_inv`.
    for i in 0..MAX_QUARANTINED_UNATTACHED_SIDS as u16 {
        let _ = registry.upsert_unattached_quarantined(
            0x4000 + i,
            QuarantineInvalidation::None,
            false,
            false,
        );
    }
    assert!(registry
        .find_unattached_quarantined(evicted_failed_sid)
        .is_none());
    assert_eq!(
        registry.overflow_quarantine_inv,
        QuarantineInvalidation::GlobalBoth
    );
    // Even if a bounded BME sweep reinserts `evicted_failed_sid` back into the
    // 64-slot ring, its pending `GlobalBoth` invalidation MUST be preserved so
    // the queued retry still flushes caches rather than retiring early.
    let mut bme_batch = [(0u16, 0u64); 8];
    let bme_n =
        collect_pending_bme_targets(&mut registry, evicted_failed_sid as u32, &mut bme_batch);
    assert!(bme_n >= 1 && bme_batch[0].0 == evicted_failed_sid);
    assert_eq!(
        registry
            .find_unattached_quarantined(evicted_failed_sid)
            .map(|e| e.pending_inv),
        Some(QuarantineInvalidation::GlobalBoth)
    );
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, evicted_failed_sid, false, true),
        None
    );
    // Cleanly detached SID whose pre-detach `fresh_fault` bit was cleared by
    // `detach_device` (or `attach_device` + `detach_device`) still emits its
    // owed audit record (`LogOnlyRetired`) without touching hardware FPD, and
    // retires silently once logged.
    let queue = PendingFaultQueue::new();
    let sample_hi = (1u64 << 63) | (detached_sid as u64);
    let sample_fault = crate::fault::FaultRecord::from_raw(0x0000_1000, sample_hi).unwrap();
    queue.publish(sample_fault, 0x0000_1000, sample_hi);
    assert!(queue.take_fresh_fault(detached_sid));
    assert!(queue.has_pending_audit_log(detached_sid));
    assert_eq!(
        try_retire_stale_quarantine_retry(
            &registry,
            detached_sid,
            false,
            queue.has_pending_audit_log(detached_sid),
        ),
        Some(QuarantineWorkResult::LogOnlyRetired)
    );
    assert!(queue.take_pending_audit_log(detached_sid));
    assert_eq!(
        try_retire_stale_quarantine_retry(
            &registry,
            detached_sid,
            false,
            queue.has_pending_audit_log(detached_sid),
        ),
        Some(QuarantineWorkResult::StaleRetired)
    );

    // After a full-unit overflow flush retires all unattached invalidations,
    // `evicted_failed_sid` no longer retries hardware invalidation, yet STILL
    // emits its owed first-fault audit record (`LogOnlyRetired`).
    registry.retire_all_unattached_invalidations();
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, evicted_failed_sid, false, true),
        Some(QuarantineWorkResult::LogOnlyRetired)
    );
    assert_eq!(
        try_retire_stale_quarantine_retry(&registry, evicted_failed_sid, false, false),
        Some(QuarantineWorkResult::StaleRetired)
    );

    // Late pre-attach `ContextEntryNotPresent` (reason 0x02) racing between
    // pre-publish capture and post-attach context invalidation must be
    // absorbed without marking `fresh_fault`, while a genuine post-attach
    // translation fault (e.g. WriteToReadOnly 0x05) MUST remain fresh.
    let pre_attach_hi = (1u64 << 63) | (0x02u64 << 32) | (repl_sid as u64);
    let pre_attach_rec = crate::fault::FaultRecord::from_raw(0x0000_2000, pre_attach_hi).unwrap();
    assert!(!should_mark_fault_fresh_after_attach(
        repl_sid,
        &pre_attach_rec
    ));
    queue.publish(pre_attach_rec, 0x0000_2000, pre_attach_hi);
    // Lifecycle retirement extracts the pre-attach fault's exact audit detail
    // and frees the queue slot so a subsequent genuine post-attach fault gets
    // its own clean detail slot without losing or overwriting the earlier one.
    let retired_pre = queue
        .retire_source_for_lifecycle(repl_sid)
        .expect("pre-attach fault owed audit")
        .expect("pre-attach detail preserved");
    assert_eq!(retired_pre.fault_address, 0x0000_2000);
    assert_eq!(
        retired_pre.fault_reason,
        crate::fault::FaultReason::ContextEntryNotPresent
    );
    assert!(!queue.take_fresh_fault(repl_sid));
    assert!(!queue.has_pending_audit_log(repl_sid));

    let post_attach_hi = (1u64 << 63) | (0x05u64 << 32) | (repl_sid as u64);
    let post_attach_rec = crate::fault::FaultRecord::from_raw(0x0000_3000, post_attach_hi).unwrap();
    assert!(should_mark_fault_fresh_after_attach(
        repl_sid,
        &post_attach_rec
    ));
    queue.publish(post_attach_rec, 0x0000_3000, post_attach_hi);
    let mut drained_detail = None;
    let drained = queue.drain_with(8, |sid, detail| {
        if sid == repl_sid {
            drained_detail = detail;
        }
        true
    });
    assert!(drained >= 1);
    let audited = drained_detail.expect("drained post-attach fault detail");
    assert_eq!(audited.fault_address, 0x0000_3000);
    assert_eq!(
        audited.fault_reason,
        crate::fault::FaultReason::WriteToReadOnly
    );

    // By contrast, when quarantine fails (consuming `fresh_fault` without a
    // lifecycle transition), a subsequent fault from the same SID must NOT
    // overwrite the original fault's audit detail.
    let retry_detail_sid: u16 = 0x3117;
    let orig_hi = (1u64 << 63) | (0x06u64 << 32) | (retry_detail_sid as u64);
    let orig_rec = crate::fault::FaultRecord::from_raw(0x0000_4000, orig_hi).unwrap();
    queue.publish(orig_rec, 0x0000_4000, orig_hi);
    assert!(queue.take_fresh_fault(retry_detail_sid));
    let later_hi = (1u64 << 63) | (0x05u64 << 32) | (retry_detail_sid as u64);
    let later_rec = crate::fault::FaultRecord::from_raw(0x0000_5000, later_hi).unwrap();
    queue.publish(later_rec, 0x0000_5000, later_hi);
    let mut orig_drained = None;
    let _ = queue.drain_with(8, |sid, detail| {
        if sid == retry_detail_sid {
            orig_drained = detail;
        }
        true
    });
    let orig_audited = orig_drained.expect("original fault detail preserved across retry");
    assert_eq!(orig_audited.fault_address, 0x0000_4000);
    assert_eq!(
        orig_audited.fault_reason,
        crate::fault::FaultReason::ReadNotPermitted
    );

    // A quarantined record that transitioned to `Poisoned(ClearedNeedsFlush)`
    // after a failed detach must remain eligible for background BME sweeps.
    let poisoned_bme_sid: u16 = 0x3118;
    registry.records.ensure_capacity_for(1).unwrap();
    let poisoned_epoch = registry.alloc_bme_epoch();
    let _ = registry.records.insert_unique_reserved(
        poisoned_bme_sid,
        AttachmentRecord {
            domain_id: 23,
            domain: None,
            state: AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush),
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: poisoned_epoch,
            bme_disabled: false,
            bme_sweep_pending: true,
            first_fault_logged: true,
        },
    );
    assert!(is_bme_sweepable_state(AttachmentState::Poisoned(
        ContextDisposition::PresentOrUnknown
    )));
    assert!(registry.bme_epoch_still_active(poisoned_bme_sid, poisoned_epoch));

    // Completing `ContextGlobalOnly` when `overflow_quarantine_inv` is also
    // `ContextGlobalOnly` must clear evicted SIDs' `pending_inv_unattached_bitmap`
    // bits so they do not inherit a later unrelated `overflow_quarantine_inv`.
    let mut ctx_reg = AttachmentRegistry::try_new().unwrap();
    let evicted_ctx_sid: u16 = 0x5100;
    let _ = ctx_reg.upsert_unattached_quarantined(
        evicted_ctx_sid,
        QuarantineInvalidation::ContextGlobalOnly,
        true,
        false,
    );
    for i in 0..MAX_QUARANTINED_UNATTACHED_SIDS as u16 {
        let _ = ctx_reg.upsert_unattached_quarantined(
            0x5200 + i,
            QuarantineInvalidation::None,
            false,
            false,
        );
    }
    assert_eq!(
        ctx_reg.overflow_quarantine_inv,
        QuarantineInvalidation::ContextGlobalOnly
    );
    ctx_reg.clear_overflow_quarantine_invalidation(QuarantineInvalidation::ContextGlobalOnly);
    assert_eq!(
        ctx_reg.overflow_quarantine_inv,
        QuarantineInvalidation::None
    );
    ctx_reg.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
    assert_eq!(
        try_retire_stale_quarantine_retry(&ctx_reg, evicted_ctx_sid, false, false),
        Some(QuarantineWorkResult::StaleRetired)
    );

    // Fresh hardware overflow (`mark_overflow`) sets `fresh_overflow`, whereas
    // `requeue_overflow_retry` preserves retry-only status without faking a
    // brand-new hardware overflow.
    let overflow_q = PendingFaultQueue::new();
    overflow_q.mark_overflow();
    assert!(overflow_q.take_overflow());
    assert!(overflow_q.take_fresh_overflow());
    overflow_q.requeue_overflow_retry();
    assert!(overflow_q.take_overflow());
    assert!(!overflow_q.take_fresh_overflow());
    // A brand-new hardware overflow arriving while a retry is pending flips
    // `fresh_overflow` back to true so absent-retired devices are re-checked.
    overflow_q.requeue_overflow_retry();
    overflow_q.mark_overflow();
    assert!(overflow_q.take_fresh_overflow());
    let mut poisoned_batch = [(0u16, 0u64); 4];
    let poisoned_n =
        collect_pending_bme_targets(&mut registry, poisoned_bme_sid as u32, &mut poisoned_batch);
    assert!(poisoned_n >= 1 && poisoned_batch[0] == (poisoned_bme_sid, poisoned_epoch));
    registry.mark_bme_disabled(poisoned_bme_sid, poisoned_epoch);
    assert_eq!(
        collect_pending_bme_targets(&mut registry, poisoned_bme_sid as u32, &mut poisoned_batch),
        0
    );

    // An unrelated already-quarantined unattached SID must NOT inherit an
    // evicted SID's `overflow_quarantine_inv` into its own quarantine plan.
    let quiet_sid: u16 = 0x3116;
    let mut quiet_entry = ContextEntry::empty();
    let q_out1 = apply_context_quarantine_entry(&mut quiet_entry);
    let q_plan1 = plan_fault_quarantine(&mut registry, quiet_sid, q_out1);
    registry.complete_quarantine_invalidation(quiet_sid, q_plan1.invalidation);
    registry.mark_bme_disabled(quiet_sid, q_plan1.bme_epoch);
    registry.overflow_quarantine_inv = QuarantineInvalidation::GlobalBoth;
    let q_out2 = apply_context_quarantine_entry(&mut quiet_entry);
    let q_plan2 = plan_fault_quarantine(&mut registry, quiet_sid, q_out2);
    assert_eq!(q_plan2.invalidation, QuarantineInvalidation::None);
    assert_eq!(
        q_plan2.disposition,
        QuarantineDisposition::AlreadyQuarantined
    );
    registry.overflow_quarantine_inv = QuarantineInvalidation::None;

    // When a quarantined attachment with `bme_sweep_pending == true` is
    // detached after a transient BME failure, its BME retry target must be
    // transferred to unattached tracking so background sweeps still isolate it.
    let handoff_sid: u16 = 0x3115;
    let handoff_record = AttachmentRecord {
        domain_id: 22,
        domain: None,
        state: AttachmentState::DetachingCleared,
        pending_quarantine_inv: QuarantineInvalidation::None,
        fpd_flush_pending: false,
        bme_epoch: registry.alloc_bme_epoch(),
        bme_disabled: false,
        bme_sweep_pending: true,
        first_fault_logged: true,
    };
    assert!(registry.transfer_detached_bme_retry(handoff_sid, &handoff_record, true, false, false));
    let mut handoff_batch = [(0u16, 0u64); 4];
    let handoff_n =
        collect_pending_bme_targets(&mut registry, handoff_sid as u32, &mut handoff_batch);
    assert!(handoff_n >= 1 && handoff_batch[0].0 == handoff_sid);
}

#[test]
fn bus_root_fallback_marks_sibling_devices_for_background_bme_sweep() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let faulting_sid: u16 = 0x0901;
    let sibling_sid: u16 = 0x0902;
    registry.records.ensure_capacity_for(2).unwrap();
    for sid in [faulting_sid, sibling_sid] {
        let epoch = registry.alloc_bme_epoch();
        let _ = registry.records.insert_unique_reserved(
            sid,
            AttachmentRecord {
                domain_id: 3,
                domain: None,
                state: AttachmentState::Live,
                pending_quarantine_inv: QuarantineInvalidation::None,
                fpd_flush_pending: false,
                bme_epoch: epoch,
                bme_disabled: false,
                bme_sweep_pending: false,
                first_fault_logged: false,
            },
        );
    }

    reset_quarantine_state_for_revoked_bus(&mut registry, 0x09, false);
    let (fault_epoch, needs_bme) =
        record_bus_root_fallback_quarantine(&mut registry, faulting_sid, true, true);
    assert!(needs_bme);
    assert!(has_pending_bme_target_other_than(
        &registry,
        Some(faulting_sid)
    ));

    // Even after the faulting SID's BME is disabled inline, the sibling device
    // remains queued for the bounded background BME sweep.
    registry.mark_bme_disabled(faulting_sid, fault_epoch);
    let mut batch = [(0u16, 0u64); 4];
    let n = collect_pending_bme_targets(&mut registry, 0, &mut batch);
    assert_eq!(n, 1);
    assert_eq!(batch[0].0, sibling_sid);

    // After all devices are marked BME-disabled, a subsequent full-unit
    // overflow must re-arm BME verification for previously quarantined devices
    // (in case bus mastering was re-enabled while contexts stayed P=0, FPD=1).
    registry.mark_bme_disabled(sibling_sid, batch[0].1);
    assert!(!has_any_pending_bme_target(&registry));
    rearm_all_quarantined_bme_for_overflow(&mut registry, false);
    let n2 = collect_pending_bme_targets(&mut registry, 0, &mut batch);
    assert_eq!(n2, 2);
    assert_eq!(batch[0].0, faulting_sid);
    assert_eq!(batch[1].0, sibling_sid);
}

#[test]
fn retry_error_logs_are_rate_limited_until_quarantine_succeeds() {
    let unit = 7usize;
    let sid = 0x0810u16;
    crate::fault::clear_quarantine_retry_log(unit, sid);
    assert!(crate::fault::should_log_quarantine_retry(unit, sid, true));
    assert!(!crate::fault::should_log_quarantine_retry(unit, sid, false));
    assert!(!crate::fault::should_log_quarantine_retry(unit, sid, false));

    crate::fault::clear_quarantine_retry_log(unit, sid);
    assert!(crate::fault::should_log_quarantine_retry(unit, sid, false));
    crate::fault::clear_quarantine_retry_log(unit, sid);

    // Beyond 64 occupied retry-limiter slots, the initial failure of a 65th+
    // distinct SID (`first_failure == true`) is still logged once while
    // subsequent repeat failures stay suppressed.
    let mut rl = crate::fault::FaultLogRateLimiter::new();
    for i in 0..64u16 {
        assert!(rl.should_log_retry(0, 0x4000 + i, true));
    }
    assert!(rl.should_log_retry(0, 0x4100, true));
    assert!(rl.should_log_retry(0, 0x4100, false));
    assert!(!rl.should_log_retry(0, 0x4100, false));
    assert!(rl.should_log_retry(0, 0x4101, true));
    assert!(!rl.should_log_retry(0, 0x4101, false));

    crate::fault::clear_full_quarantine_retry_log(unit);
    crate::fault::clear_bme_retry_log(unit);
    assert!(crate::fault::should_log_bme_retry(unit));
    assert!(!crate::fault::should_log_bme_retry(unit));
    // BME retry suppression must not suppress full-unit quarantine errors.
    assert!(crate::fault::should_log_full_quarantine_retry(unit));
    assert!(!crate::fault::should_log_full_quarantine_retry(unit));
    crate::fault::clear_full_quarantine_retry_log(unit);
    assert!(crate::fault::should_log_full_quarantine_retry(unit));
    crate::fault::clear_full_quarantine_retry_log(unit);
    crate::fault::clear_bme_retry_log(unit);
    assert!(crate::fault::should_log_bme_retry(unit));
    crate::fault::clear_bme_retry_log(unit);
}

#[test]
fn poisoned_record_with_retired_bme_rejects_stale_sweep_and_retry_rearm() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::try_new().unwrap();
    let sid: u16 = 0x3210;
    let domain_id: DomainId = 31;
    registry.records.ensure_capacity_for(1).unwrap();
    let epoch = registry.alloc_bme_epoch();
    // Simulate a failed detach that hit `DeviceNotFound` and retired BME
    // isolation while leaving the attachment `Poisoned(ClearedNeedsFlush)`.
    let _ = registry.records.insert_unique_reserved(
        sid,
        AttachmentRecord {
            domain_id,
            domain: None,
            state: AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush),
            pending_quarantine_inv: QuarantineInvalidation::GlobalBoth,
            fpd_flush_pending: true,
            bme_epoch: epoch,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );

    // Previously collected sweep target must no longer be active once BME
    // isolation is no longer pending on the Poisoned record.
    assert!(!registry.bme_epoch_still_active(sid, epoch));
    assert!(!has_any_pending_bme_target(&registry));

    // Bus-root and full-unit invalidation retries (`retrying_* == true`) must
    // also keep a `Poisoned` record whose BME was retired out of BME sweeps.
    let mut retry_reg = AttachmentRegistry::try_new().unwrap();
    retry_reg.records.ensure_capacity_for(2).unwrap();
    let bus_retry_sid: u16 = 0x3301;
    let ovf_retry_sid: u16 = 0x3401;
    let e_bus = retry_reg.alloc_bme_epoch();
    let e_ovf = retry_reg.alloc_bme_epoch();
    let _ = retry_reg.records.insert_unique_reserved(
        bus_retry_sid,
        AttachmentRecord {
            domain_id,
            domain: None,
            state: AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush),
            pending_quarantine_inv: QuarantineInvalidation::GlobalBoth,
            fpd_flush_pending: true,
            bme_epoch: e_bus,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );
    let _ = retry_reg.records.insert_unique_reserved(
        ovf_retry_sid,
        AttachmentRecord {
            domain_id,
            domain: None,
            state: AttachmentState::Poisoned(ContextDisposition::ClearedNeedsFlush),
            pending_quarantine_inv: QuarantineInvalidation::GlobalBoth,
            fpd_flush_pending: true,
            bme_epoch: e_ovf,
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        },
    );
    reset_quarantine_state_for_revoked_bus(&mut retry_reg, 0x33, true);
    let (_bus_epoch, bus_needs_bme) =
        record_bus_root_fallback_quarantine(&mut retry_reg, bus_retry_sid, true, false);
    assert!(!bus_needs_bme);
    rearm_all_quarantined_bme_for_overflow(&mut retry_reg, true);
    assert!(!has_any_pending_bme_target(&retry_reg));

    // A queued invalidation retry (`fresh_hw_fault == false`) with no present
    // hardware context must NOT re-arm BME isolation on an absent/replacement
    // PCI function at this SID.
    let mut ctx = ContextEntry::empty();
    let out_retry = apply_context_quarantine_entry(&mut ctx);
    let plan_retry = plan_fault_quarantine_with_fresh(&mut registry, sid, out_retry, false);
    assert!(!plan_retry.needs_bme_disable);
    assert!(!has_any_pending_bme_target(&registry));
    assert!(!registry.bme_epoch_still_active(sid, plan_retry.bme_epoch));

    // A subsequent fresh hardware fault (`fresh_hw_fault == true`) DOES re-arm
    // BME isolation and invalidate the prior epoch.
    let out_fresh = apply_context_quarantine_entry(&mut ctx);
    let plan_fresh = plan_fault_quarantine_with_fresh(&mut registry, sid, out_fresh, true);
    assert!(plan_fresh.needs_bme_disable);
    assert!(has_any_pending_bme_target(&registry));
    assert!(registry.bme_epoch_still_active(sid, plan_fresh.bme_epoch));
}

struct FaultBank {
    pfo: bool,
    records: alloc::vec::Vec<(u64, u64)>,
    reads: usize,
}

impl crate::fault::FaultRegisterBackend for FaultBank {
    fn read_status(&mut self) -> u32 {
        u32::from(self.pfo) | (u32::from(self.records.iter().any(|r| r.1 != 0)) << 1)
    }

    fn read_record(&mut self, index: usize) -> Option<(u64, u64)> {
        self.reads += 1;
        self.records.get(index).copied()
    }

    fn clear_record(&mut self, index: usize) {
        self.records[index] = (0, 0);
    }

    fn clear_status(&mut self, mask: u32) {
        assert_eq!(mask, 1);
        assert!(self.records.iter().all(|r| r.1 == 0));
        self.pfo = false;
    }

    fn mask_interrupts(&mut self) {
        panic!("transient PFO must not mask the unit");
    }
}

fn attach_mock(registry: &mut AttachmentRegistry, sid: u16, entry: &mut ContextEntry) {
    assert!(!entry.is_present() && !entry.is_fpd());
    registry.records.ensure_capacity_for(1).unwrap();
    let bme_epoch = registry.alloc_bme_epoch();
    let record = AttachmentRecord {
        domain_id: 5,
        domain: None,
        state: attach_completion_state(true, true),
        pending_quarantine_inv: QuarantineInvalidation::None,
        fpd_flush_pending: false,
        bme_epoch,
        bme_disabled: false,
        bme_sweep_pending: false,
        first_fault_logged: false,
    };
    assert!(registry.records.insert_unique_reserved(sid, record).is_ok());
    *entry = ContextEntry::new_passthrough(5);
}

#[test]
fn pfo_and_detail_exhaustion_only_quarantine_recorded_sources() {
    mm::publish_heap_budgets();
    let exhausted_count = FAULT_DETAIL_SLOTS + 1;
    for (count, pfo) in [(1, true), (exhausted_count, true), (exhausted_count, false)] {
        let mut registry = AttachmentRegistry::new();
        let mut contexts = ContextTable::new();
        let queue = PendingFaultQueue::new();
        for sid in 0..count + 2 {
            attach_mock(&mut registry, sid as u16, &mut contexts.entries[sid]);
        }
        let mut backend = FaultBank {
            pfo,
            records: (2..count + 2)
                .map(|sid| (0, (1u64 << 63) | (5 << 32) | sid as u64))
                .collect(),
            reads: 0,
        };
        let summary = crate::fault::capture_fault_records_with_backend(
            &mut backend,
            count,
            |r, lo, hi| queue.publish(r, lo, hi),
            || queue.mark_overflow(),
        );
        assert_eq!(summary.captured, count);
        assert!(!summary.incomplete && !summary.overflow && !queue.has_overflow());
        assert_eq!(backend.reads, if pfo { 2 * count } else { count });
        assert!(!backend.pfo);
        let completed = queue.drain_with(count, |sid, detail| {
            assert_eq!(detail.is_some(), usize::from(sid) < FAULT_DETAIL_SLOTS + 2);
            let outcome = apply_context_quarantine_entry(&mut contexts.entries[usize::from(sid)]);
            let plan = plan_fault_quarantine(&mut registry, sid, outcome);
            registry.complete_quarantine_invalidation(sid, plan.invalidation);
            true
        });
        assert_eq!(completed, count);
        for sid in 0..count + 2 {
            assert_eq!(contexts.entries[sid].is_present(), sid < 2);
            assert_eq!(contexts.entries[sid].is_fpd(), sid >= 2);
        }
    }
}

#[test]
fn reset_recovery_retires_quarantine_and_rejects_live_replacement() {
    mm::publish_heap_budgets();
    let mut registry = AttachmentRegistry::new();
    let mut entry = ContextEntry::empty();
    let sid = 7;
    attach_mock(&mut registry, sid, &mut entry);
    let plan = plan_fault_quarantine(
        &mut registry,
        sid,
        apply_context_quarantine_entry(&mut entry),
    );
    registry.complete_quarantine_invalidation(sid, plan.invalidation);
    let record = registry.records.get_mut(&sid).unwrap();
    let (previous, cleared, _) = start_detach(record, true).unwrap();
    assert_eq!(previous, AttachmentState::FaultQuarantined);
    assert_eq!(
        clear_context_entry_for_detach(&mut entry, 5, cleared).unwrap(),
        DetachContextAction::ClearedFpd
    );
    // Simulate a transient invalidation failure during reset recovery: the
    // record retains ResetClearedNeedsFlush provenance so a subsequent
    // `detach_quarantined_after_reset` retry is accepted.
    let failed_reset_state = detach_completion_state_for(false, true, true).unwrap();
    assert_eq!(
        failed_reset_state,
        AttachmentState::Poisoned(ContextDisposition::ResetClearedNeedsFlush)
    );
    record.state = failed_reset_state;
    let (retry_prev, retry_cleared, _) = start_detach(record, true).unwrap();
    assert_eq!(retry_prev, failed_reset_state);
    assert!(retry_cleared);
    assert!(detach_completion_state_for(true, true, true).is_none());
    registry.records.remove_retaining_capacity(&sid).unwrap();
    attach_mock(&mut registry, sid, &mut entry);
    assert!(entry.is_present());
    let replacement = registry.records.get_mut(&sid).unwrap();
    assert!(start_detach(replacement, true).is_err());
    assert_eq!(replacement.state, AttachmentState::Live);
    // A non-quarantined device whose ordinary detach failed must NOT be
    // accepted by `after_reset` recovery.
    replacement.state = detach_completion_state_for(false, true, false).unwrap();
    assert!(start_detach(replacement, true).is_err());
    assert!(start_detach(replacement, false).is_ok());
}
