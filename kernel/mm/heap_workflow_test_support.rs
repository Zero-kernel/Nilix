//! Shared production resource-accounting workflow for hosted fuzz and guest boot.
//! Owner-local exact accounting avoids unrelated CPU allocations masking leaks.

use mm::heap_admission::{
    try_reserve_owned, HeapAdmissionError, HeapCharge, HeapClass, HeapOwner, HeapReservation,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkflowStats {
    pub reserves_ok: usize,
    pub reserve_refusals: usize,
    pub grows_ok: usize,
    pub shrinks_ok: usize,
    pub equal_resizes_ok: usize,
    pub resize_refusals: usize,
    pub commits_ok: usize,
    pub absorbs_ok: usize,
    pub aborts_ok: usize,
    pub drops_ok: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowError {
    OwnerCreateFailed(HeapAdmissionError),
    ReserveFailed {
        seed: u64,
        op_index: usize,
        requested: usize,
        err: HeapAdmissionError,
    },
    CommitFailed {
        seed: u64,
        op_index: usize,
        err: HeapAdmissionError,
    },
    AbsorbFailed {
        seed: u64,
        op_index: usize,
        err: HeapAdmissionError,
    },
    UnexpectedResizeSuccess {
        seed: u64,
        op_index: usize,
        requested: usize,
    },
    UnexpectedResizeError {
        seed: u64,
        op_index: usize,
        from: usize,
        to: usize,
        err: HeapAdmissionError,
    },
    UnexpectedRefusalKind {
        seed: u64,
        op_index: usize,
        err: HeapAdmissionError,
    },
    AccountingMismatch {
        seed: u64,
        op_index: usize,
        phase: &'static str,
        expected: usize,
        observed: usize,
    },
    TransitionExpectationFailed {
        case: &'static str,
        stats: WorkflowStats,
    },
}

/// Shared-resource limits that may legitimately refuse a bounded (<= 255 B)
/// SocketPayload reserve or growth on a fresh owner. Owner-local limits
/// (`OwnerLimit` / `OwnerClassLimit`) are impossible below the 512 KiB owner
/// non-exec ceiling and 768 KiB SocketPayload owner-class ceiling, so they are
/// rejected as regressions for bounded operations (while `usize::MAX` resize
/// explicitly requires `OwnerLimit`).
fn is_bounded_shared_limit_error(err: HeapAdmissionError) -> bool {
    matches!(
        err,
        HeapAdmissionError::GlobalLimit
            | HeapAdmissionError::ClassLimit
            | HeapAdmissionError::UidLimit
            | HeapAdmissionError::UidClassLimit
    )
}

/// Validate a resize transition outcome against expected admission semantics.
/// Shrinking or keeping the same size on an armed reservation must succeed;
/// `usize::MAX` must be refused without mutating owner accounting.
pub fn verify_resize_outcome(
    seed: u64,
    op_index: usize,
    from: usize,
    requested: usize,
    outcome: Result<(), HeapAdmissionError>,
    before_used: usize,
    after_used: usize,
    before_rejected: u64,
    after_rejected: u64,
    handle_bytes: usize,
    stats: &mut WorkflowStats,
) -> Result<usize, WorkflowError> {
    if requested == usize::MAX {
        match outcome {
            Ok(()) => {
                return Err(WorkflowError::UnexpectedResizeSuccess {
                    seed,
                    op_index,
                    requested,
                });
            }
            // Owned SocketPayload oversized resize checks owner budget first and
            // must reject specifically with HeapAdmissionError::OwnerLimit.
            Err(HeapAdmissionError::OwnerLimit) => {
                if after_used != before_used {
                    return Err(WorkflowError::AccountingMismatch {
                        seed,
                        op_index,
                        phase: "refused_resize_owner",
                        expected: before_used,
                        observed: after_used,
                    });
                }
                if after_rejected != before_rejected.saturating_add(1) {
                    return Err(WorkflowError::AccountingMismatch {
                        seed,
                        op_index,
                        phase: "refused_resize_rejected_counter",
                        expected: before_rejected.saturating_add(1) as usize,
                        observed: after_rejected as usize,
                    });
                }
                if handle_bytes != from {
                    return Err(WorkflowError::AccountingMismatch {
                        seed,
                        op_index,
                        phase: "refused_resize_handle",
                        expected: from,
                        observed: handle_bytes,
                    });
                }
                stats.resize_refusals += 1;
                return Ok(from);
            }
            Err(err) => {
                return Err(WorkflowError::UnexpectedRefusalKind {
                    seed,
                    op_index,
                    err,
                });
            }
        }
    }

    if requested <= from {
        if let Err(err) = outcome {
            return Err(WorkflowError::UnexpectedResizeError {
                seed,
                op_index,
                from,
                to: requested,
                err,
            });
        }
        if handle_bytes != requested {
            return Err(WorkflowError::AccountingMismatch {
                seed,
                op_index,
                phase: "shrink_or_equal_handle",
                expected: requested,
                observed: handle_bytes,
            });
        }
        if requested < from {
            stats.shrinks_ok += 1;
        } else {
            stats.equal_resizes_ok += 1;
        }
        return Ok(requested);
    }

    match outcome {
        Ok(()) => {
            if handle_bytes != requested {
                return Err(WorkflowError::AccountingMismatch {
                    seed,
                    op_index,
                    phase: "grow_handle",
                    expected: requested,
                    observed: handle_bytes,
                });
            }
            stats.grows_ok += 1;
            Ok(requested)
        }
        Err(err) if !is_bounded_shared_limit_error(err) => {
            Err(WorkflowError::UnexpectedRefusalKind {
                seed,
                op_index,
                err,
            })
        }
        Err(_) => {
            if after_used != before_used {
                return Err(WorkflowError::AccountingMismatch {
                    seed,
                    op_index,
                    phase: "refused_grow_owner",
                    expected: before_used,
                    observed: after_used,
                });
            }
            if handle_bytes != from {
                return Err(WorkflowError::AccountingMismatch {
                    seed,
                    op_index,
                    phase: "refused_grow_handle",
                    expected: from,
                    observed: handle_bytes,
                });
            }
            stats.resize_refusals += 1;
            Ok(from)
        }
    }
}

fn check_invariants(
    seed: u64,
    op_index: usize,
    owner: &HeapOwner,
    pending: Option<&HeapReservation>,
    live: Option<&HeapCharge>,
    reserved: usize,
    committed: usize,
) -> Result<(), WorkflowError> {
    let pending_bytes = pending.map_or(0, |v| v.bytes());
    if pending_bytes != reserved {
        return Err(WorkflowError::AccountingMismatch {
            seed,
            op_index,
            phase: "pending_bytes",
            expected: reserved,
            observed: pending_bytes,
        });
    }
    let live_bytes = live.map_or(0, |v| v.bytes());
    if live_bytes != committed {
        return Err(WorkflowError::AccountingMismatch {
            seed,
            op_index,
            phase: "live_bytes",
            expected: committed,
            observed: live_bytes,
        });
    }
    let owner_used = owner.snapshot().used_bytes;
    let expected_total = reserved + committed;
    if owner_used != expected_total {
        return Err(WorkflowError::AccountingMismatch {
            seed,
            op_index,
            phase: "owner_used",
            expected: expected_total,
            observed: owner_used,
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let class_used = owner.class_used_bytes(HeapClass::SocketPayload);
        if class_used != expected_total {
            return Err(WorkflowError::AccountingMismatch {
                seed,
                op_index,
                phase: "owner_class_used",
                expected: expected_total,
                observed: class_used,
            });
        }
    }
    Ok(())
}

pub fn heap_owner_sequence_with_seed(
    seed: u64,
    data: &[u8],
) -> Result<WorkflowStats, WorkflowError> {
    let mut stats = WorkflowStats::default();
    // Dedicated replay UID, using the same constructor on host and guest.
    let owner =
        HeapOwner::try_new_for_uid(0xffff_ff00).map_err(WorkflowError::OwnerCreateFailed)?;
    let mut pending: Option<HeapReservation> = None;
    let mut live: Option<HeapCharge> = None;
    let (mut reserved, mut committed) = (0usize, 0usize);
    for (op_index, op) in data.chunks_exact(2).take(256).enumerate() {
        let size = op[1] as usize;
        match op[0] % 6 {
            0 => {
                if pending.is_none() {
                    match try_reserve_owned(HeapClass::SocketPayload, size, Some(owner.clone())) {
                        Ok(value) => {
                            stats.reserves_ok += 1;
                            pending = Some(value);
                            reserved = size;
                        }
                        Err(err) if size > 0 && is_bounded_shared_limit_error(err) => {
                            stats.reserve_refusals += 1;
                        }
                        Err(err) => {
                            return Err(WorkflowError::ReserveFailed {
                                seed,
                                op_index,
                                requested: size,
                                err,
                            });
                        }
                    }
                }
            }
            1 => {
                if let Some(value) = pending.as_mut() {
                    // Exercise guaranteed refusal as well as bounded growth/shrink/equal.
                    let requested = if op[1] == 255 { usize::MAX } else { size };
                    let before = owner.snapshot();
                    let outcome = value.resize(requested);
                    let after = owner.snapshot();
                    reserved = verify_resize_outcome(
                        seed,
                        op_index,
                        reserved,
                        requested,
                        outcome,
                        before.used_bytes,
                        after.used_bytes,
                        before.rejected,
                        after.rejected,
                        value.bytes(),
                        &mut stats,
                    )?;
                }
            }
            2 => {
                if live.is_none() {
                    if let Some(value) = pending.take() {
                        live = Some(value.commit().map_err(|err| WorkflowError::CommitFailed {
                            seed,
                            op_index,
                            err,
                        })?);
                        stats.commits_ok += 1;
                        committed = reserved;
                        reserved = 0;
                    }
                }
            }
            3 => {
                if pending.take().is_some() {
                    stats.aborts_ok += 1;
                }
                reserved = 0;
            }
            4 => {
                if live.take().is_some() {
                    stats.drops_ok += 1;
                }
                committed = 0;
            }
            5 => {
                if let Some(value) = live.as_mut() {
                    if let Some(growth) = pending.take() {
                        value
                            .absorb(growth)
                            .map_err(|err| WorkflowError::AbsorbFailed {
                                seed,
                                op_index,
                                err,
                            })?;
                        stats.absorbs_ok += 1;
                        committed += reserved;
                        reserved = 0;
                    }
                }
            }
            _ => unreachable!(),
        }
        check_invariants(
            seed,
            op_index,
            &owner,
            pending.as_ref(),
            live.as_ref(),
            reserved,
            committed,
        )?;
    }
    drop(pending);
    let after_pending_drop = owner.snapshot().used_bytes;
    if after_pending_drop != committed {
        return Err(WorkflowError::AccountingMismatch {
            seed,
            op_index: usize::MAX - 1,
            phase: "teardown_after_pending_drop",
            expected: committed,
            observed: after_pending_drop,
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let class_after_pending = owner.class_used_bytes(HeapClass::SocketPayload);
        if class_after_pending != committed {
            return Err(WorkflowError::AccountingMismatch {
                seed,
                op_index: usize::MAX - 1,
                phase: "teardown_class_after_pending_drop",
                expected: committed,
                observed: class_after_pending,
            });
        }
    }
    drop(live);
    let after_live_drop = owner.snapshot().used_bytes;
    if after_live_drop != 0 || !owner.is_empty() {
        return Err(WorkflowError::AccountingMismatch {
            seed,
            op_index: usize::MAX,
            phase: "teardown_empty",
            expected: 0,
            observed: after_live_drop,
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let class_after_live = owner.class_used_bytes(HeapClass::SocketPayload);
        if class_after_live != 0 {
            return Err(WorkflowError::AccountingMismatch {
                seed,
                op_index: usize::MAX,
                phase: "teardown_class_empty",
                expected: 0,
                observed: class_after_live,
            });
        }
    }
    Ok(stats)
}

pub fn heap_owner_sequence(data: &[u8]) -> Result<WorkflowStats, WorkflowError> {
    heap_owner_sequence_with_seed(0, data)
}

#[allow(dead_code)] // Guest runtime and hosted tests; the libFuzzer build only calls the decoder.
fn reverse_teardown_regression() -> Result<(), WorkflowError> {
    let owner =
        HeapOwner::try_new_for_uid(0xffff_ff00).map_err(WorkflowError::OwnerCreateFailed)?;
    let first =
        try_reserve_owned(HeapClass::SocketPayload, 64, Some(owner.clone())).map_err(|err| {
            WorkflowError::ReserveFailed {
                seed: 0xfe00,
                op_index: 0,
                requested: 64,
                err,
            }
        })?;
    let live = first.commit().map_err(|err| WorkflowError::CommitFailed {
        seed: 0xfe00,
        op_index: 1,
        err,
    })?;
    let pending =
        try_reserve_owned(HeapClass::SocketPayload, 24, Some(owner.clone())).map_err(|err| {
            WorkflowError::ReserveFailed {
                seed: 0xfe00,
                op_index: 2,
                requested: 24,
                err,
            }
        })?;
    check_invariants(0xfe00, 2, &owner, Some(&pending), Some(&live), 24, 64)?;
    drop(live);
    let pending_bytes = pending.bytes();
    if pending_bytes != 24 {
        return Err(WorkflowError::AccountingMismatch {
            seed: 0xfe00,
            op_index: 3,
            phase: "reverse_teardown_pending_bytes",
            expected: 24,
            observed: pending_bytes,
        });
    }
    let after_live = owner.snapshot().used_bytes;
    if after_live != 24 {
        return Err(WorkflowError::AccountingMismatch {
            seed: 0xfe00,
            op_index: 3,
            phase: "reverse_teardown_after_live_drop",
            expected: 24,
            observed: after_live,
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let class_after_live = owner.class_used_bytes(HeapClass::SocketPayload);
        if class_after_live != 24 {
            return Err(WorkflowError::AccountingMismatch {
                seed: 0xfe00,
                op_index: 3,
                phase: "reverse_teardown_class_after_live_drop",
                expected: 24,
                observed: class_after_live,
            });
        }
    }
    drop(pending);
    let after_pending = owner.snapshot().used_bytes;
    if after_pending != 0 || !owner.is_empty() {
        return Err(WorkflowError::AccountingMismatch {
            seed: 0xfe00,
            op_index: 4,
            phase: "reverse_teardown_empty",
            expected: 0,
            observed: after_pending,
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let class_after_pending = owner.class_used_bytes(HeapClass::SocketPayload);
        if class_after_pending != 0 {
            return Err(WorkflowError::AccountingMismatch {
                seed: 0xfe00,
                op_index: 4,
                phase: "reverse_teardown_class_empty",
                expected: 0,
                observed: class_after_pending,
            });
        }
    }
    Ok(())
}

/// Bounded, deterministic replay used by the real guest runtime suite too.
#[allow(dead_code)] // Guest runtime and hosted tests; the libFuzzer build only calls the decoder.
pub fn run_regressions() -> Result<(), WorkflowError> {
    // Sequence 1: reserve(64) -> grow(96) -> refused(usize::MAX) -> equal(96)
    //             -> shrink(48) -> commit -> reserve(32) -> absorb -> drop.
    let seq1 = heap_owner_sequence_with_seed(
        0x1001,
        &[0, 64, 1, 96, 1, 255, 1, 96, 1, 48, 2, 0, 0, 32, 5, 0, 4, 0],
    )?;
    if seq1
        != (WorkflowStats {
            reserves_ok: 2,
            reserve_refusals: 0,
            grows_ok: 1,
            shrinks_ok: 1,
            equal_resizes_ok: 1,
            resize_refusals: 1,
            commits_ok: 1,
            absorbs_ok: 1,
            aborts_ok: 0,
            drops_ok: 1,
        })
    {
        return Err(WorkflowError::TransitionExpectationFailed {
            case: "deterministic_lifecycle",
            stats: seq1,
        });
    }

    // Sequence 2: reserve(128) -> shrink(0) -> abort -> reserve(16) -> abort.
    let seq2 = heap_owner_sequence_with_seed(0x1002, &[0, 128, 1, 0, 3, 0, 0, 16, 3, 0])?;
    if seq2
        != (WorkflowStats {
            reserves_ok: 2,
            reserve_refusals: 0,
            grows_ok: 0,
            shrinks_ok: 1,
            equal_resizes_ok: 0,
            resize_refusals: 0,
            commits_ok: 0,
            absorbs_ok: 0,
            aborts_ok: 2,
            drops_ok: 0,
        })
    {
        return Err(WorkflowError::TransitionExpectationFailed {
            case: "shrink_to_zero_and_abort",
            stats: seq2,
        });
    }

    // Sequence 3: initial zero-byte reserve(0) -> grow(32) -> commit -> drop.
    let seq3 = heap_owner_sequence_with_seed(0x1003, &[0, 0, 1, 32, 2, 0, 4, 0])?;
    if seq3
        != (WorkflowStats {
            reserves_ok: 1,
            reserve_refusals: 0,
            grows_ok: 1,
            shrinks_ok: 0,
            equal_resizes_ok: 0,
            resize_refusals: 0,
            commits_ok: 1,
            absorbs_ok: 0,
            aborts_ok: 0,
            drops_ok: 1,
        })
    {
        return Err(WorkflowError::TransitionExpectationFailed {
            case: "zero_byte_reserve_grow_commit",
            stats: seq3,
        });
    }

    reverse_teardown_regression()?;

    let mut aggregate = WorkflowStats::default();
    for seed in [1u64, 7, 0x5eed, 0xdeadbeef] {
        let mut rng = seed;
        for round in 0..16u64 {
            let mut data = [0u8; 512];
            for byte in &mut data {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *byte = rng as u8;
            }
            let stats = heap_owner_sequence_with_seed((seed << 8) ^ round, &data)?;
            aggregate.reserves_ok += stats.reserves_ok;
            aggregate.reserve_refusals += stats.reserve_refusals;
            aggregate.grows_ok += stats.grows_ok;
            aggregate.shrinks_ok += stats.shrinks_ok;
            aggregate.equal_resizes_ok += stats.equal_resizes_ok;
            aggregate.resize_refusals += stats.resize_refusals;
            aggregate.commits_ok += stats.commits_ok;
            aggregate.absorbs_ok += stats.absorbs_ok;
            aggregate.aborts_ok += stats.aborts_ok;
            aggregate.drops_ok += stats.drops_ok;
        }
    }
    if aggregate.reserves_ok == 0
        || aggregate.grows_ok == 0
        || aggregate.shrinks_ok == 0
        || aggregate.equal_resizes_ok == 0
        || aggregate.commits_ok == 0
        || aggregate.absorbs_ok == 0
        || aggregate.aborts_ok == 0
        || aggregate.drops_ok == 0
        || aggregate.resize_refusals == 0
    {
        return Err(WorkflowError::TransitionExpectationFailed {
            case: "seeded_replay_aggregate",
            stats: aggregate,
        });
    }
    Ok(())
}
