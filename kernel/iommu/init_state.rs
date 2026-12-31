/// Private preparation gate for global IOMMU/DMA availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InitPublicationPhase {
    PrivateReady,
    DmaHooksReady,
    TranslationReady,
    FaultSnapshotReady,
}

impl InitPublicationPhase {
    pub(crate) const fn after_dma_hooks(self) -> Option<Self> {
        match self {
            Self::PrivateReady => Some(Self::DmaHooksReady),
            _ => None,
        }
    }

    pub(crate) const fn after_translation(
        self,
        discovered: usize,
        constructed: usize,
        translated: usize,
    ) -> Option<Self> {
        if discovered == 0 || constructed != discovered || translated != discovered {
            return None;
        }
        match self {
            Self::DmaHooksReady => Some(Self::TranslationReady),
            _ => None,
        }
    }

    pub(crate) const fn after_fault_snapshot(self) -> Option<Self> {
        match self {
            Self::TranslationReady => Some(Self::FaultSnapshotReady),
            _ => None,
        }
    }

    pub(crate) const fn may_commit_ready(self) -> bool {
        matches!(self, Self::FaultSnapshotReady)
    }
}

/// Truth-table policy governing raw guest-physical PCI DMA (`#523`).
///
/// Legacy is also the initial DMA gate state before `iommu::init()` completes,
/// so raw DMA requires a completed probe (`init_done`) in addition to the
/// absence of translation hooks (`dma_gate_legacy`) and `!iommu_required`.
#[inline]
pub const fn raw_pci_dma_policy(
    iommu_required: bool,
    init_done: bool,
    dma_gate_legacy: bool,
) -> bool {
    !iommu_required && init_done && dma_gate_legacy
}

/// Default IRQ-safe VT-d fault polling cadence on CPU 0 (10 Hz @ 1000 Hz tick).
pub const IOMMU_FAULT_POLL_INTERVAL_TICKS: u64 = 100;

/// CPU-0 / 10 Hz pacing gate for IRQ-context VT-d fault polling (`#848`).
/// Takes `get_now` lazily so APs return immediately without executing an
/// atomic tick load on every 1 kHz timer interrupt.
#[inline]
pub fn should_poll_iommu_faults(
    cpu_id: usize,
    get_now: impl FnOnce() -> u64,
    next_poll_tick: &core::sync::atomic::AtomicU64,
) -> bool {
    if cpu_id != 0 {
        return false;
    }
    let now_tick = get_now();
    if now_tick < next_poll_tick.load(core::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    next_poll_tick.store(
        now_tick.saturating_add(IOMMU_FAULT_POLL_INTERVAL_TICKS),
        core::sync::atomic::Ordering::Relaxed,
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_requires_hooks_all_units_then_fault_snapshot() {
        let private = InitPublicationPhase::PrivateReady;
        assert!(!private.may_commit_ready());
        let hooks = private.after_dma_hooks().unwrap();
        assert!(!hooks.may_commit_ready());
        let translated = hooks.after_translation(2, 2, 2).unwrap();
        assert!(!translated.may_commit_ready());
        assert!(translated
            .after_fault_snapshot()
            .unwrap()
            .may_commit_ready());
    }

    #[test]
    fn reordered_or_repeated_preparation_is_rejected() {
        let private = InitPublicationPhase::PrivateReady;
        assert_eq!(private.after_translation(1, 1, 1), None);
        assert_eq!(private.after_fault_snapshot(), None);
        let hooks = private.after_dma_hooks().unwrap();
        assert_eq!(hooks.after_dma_hooks(), None);
        assert_eq!(hooks.after_fault_snapshot(), None);
        let translated = hooks.after_translation(1, 1, 1).unwrap();
        assert_eq!(translated.after_dma_hooks(), None);
        assert_eq!(translated.after_translation(1, 1, 1), None);
        let snapshot = translated.after_fault_snapshot().unwrap();
        assert_eq!(snapshot.after_dma_hooks(), None);
        assert_eq!(snapshot.after_translation(1, 1, 1), None);
        assert_eq!(snapshot.after_fault_snapshot(), None);
    }

    #[test]
    fn constructor_failure_after_any_successful_prefix_prevents_commit() {
        let hooks = InitPublicationPhase::PrivateReady
            .after_dma_hooks()
            .unwrap();
        for discovered in 1..=8 {
            for constructed in 0..discovered {
                // Even enabling every retained unit cannot hide a rejected DRHD.
                let ready = hooks
                    .after_translation(discovered, constructed, constructed)
                    .and_then(InitPublicationPhase::after_fault_snapshot);
                assert!(ready.is_none());
            }
        }
    }

    #[test]
    fn translation_failure_after_any_successful_prefix_prevents_commit() {
        let hooks = InitPublicationPhase::PrivateReady
            .after_dma_hooks()
            .unwrap();
        for discovered in 1..=8 {
            for translated in 0..discovered {
                let ready = hooks
                    .after_translation(discovered, discovered, translated)
                    .and_then(InitPublicationPhase::after_fault_snapshot);
                assert!(ready.is_none());
            }
        }
    }

    #[test]
    fn empty_or_inconsistent_unit_sets_prevent_commit() {
        let hooks = InitPublicationPhase::PrivateReady
            .after_dma_hooks()
            .unwrap();
        for (discovered, constructed, translated) in [(0, 0, 0), (2, 3, 2), (2, 2, 3)] {
            assert_eq!(
                hooks.after_translation(discovered, constructed, translated),
                None
            );
        }
    }

    #[test]
    fn raw_pci_dma_policy_permits_only_confirmed_legacy_when_optional() {
        for iommu_required in [false, true] {
            for init_done in [false, true] {
                for dma_gate_legacy in [false, true] {
                    let expected = !iommu_required && init_done && dma_gate_legacy;
                    assert_eq!(
                        raw_pci_dma_policy(iommu_required, init_done, dma_gate_legacy),
                        expected,
                        "mismatch for required={iommu_required} init_done={init_done} legacy={dma_gate_legacy}"
                    );
                }
            }
        }
        assert!(raw_pci_dma_policy(false, true, true));
        assert!(!raw_pci_dma_policy(true, true, true));
        assert!(!raw_pci_dma_policy(false, false, true));
        assert!(!raw_pci_dma_policy(false, true, false));
    }

    #[test]
    fn iommu_fault_poll_gate_restricts_to_cpu0_and_100_tick_cadence() {
        use core::sync::atomic::{AtomicU64, Ordering};

        let next = AtomicU64::new(0);
        // APs must never evaluate the tick closure, poll, or advance the deadline.
        for cpu in 1..=8 {
            assert!(!should_poll_iommu_faults(
                cpu,
                || panic!("AP must not query tick counter"),
                &next
            ));
        }
        assert_eq!(next.load(Ordering::Relaxed), 0);

        // CPU 0 polls immediately at tick 0 and schedules next at 100.
        assert!(should_poll_iommu_faults(0, || 0, &next));
        assert_eq!(
            next.load(Ordering::Relaxed),
            IOMMU_FAULT_POLL_INTERVAL_TICKS
        );

        // Intermediate ticks are skipped without shifting the deadline.
        for t in 1..IOMMU_FAULT_POLL_INTERVAL_TICKS {
            assert!(!should_poll_iommu_faults(0, || t, &next));
        }
        assert_eq!(
            next.load(Ordering::Relaxed),
            IOMMU_FAULT_POLL_INTERVAL_TICKS
        );

        // At tick 100 CPU 0 polls again and schedules 200; saturates safely near u64::MAX.
        assert!(should_poll_iommu_faults(
            0,
            || IOMMU_FAULT_POLL_INTERVAL_TICKS,
            &next
        ));
        assert_eq!(
            next.load(Ordering::Relaxed),
            IOMMU_FAULT_POLL_INTERVAL_TICKS * 2
        );
        assert!(should_poll_iommu_faults(0, || u64::MAX - 5, &next));
        assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
        assert!(!should_poll_iommu_faults(0, || u64::MAX - 1, &next));
    }
}
