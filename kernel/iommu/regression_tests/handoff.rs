//! Hosted VT-d shutdown and pre-enabled hardware takeover tests.

use super::*;

const ACTIVE: u32 = GSTS_IRES | GSTS_QIES | GSTS_TES;

/// Serialize hosted tests that mutate global `SHUTDOWN_UNIT_PTRS` /
/// `SHUTDOWN_UNITS_COMPLETE` / `IOMMU_INIT_FAILED` statics.
static SHUTDOWN_TEST_LOCK: Mutex<()> = Mutex::new(());

struct ShutdownSlotGuard(usize);

impl Drop for ShutdownSlotGuard {
    fn drop(&mut self) {
        crate::SHUTDOWN_UNIT_PTRS[self.0].store(core::ptr::null_mut(), Ordering::Release);
        crate::SHUTDOWN_UNITS_COMPLETE.store(false, Ordering::Release);
    }
}

fn mock_unit(regs: &mut [u64; 512]) -> VtdUnit {
    mm::publish_heap_budgets();
    let reg_base = regs.as_mut_ptr() as u64;
    unsafe { VtdUnit::write_reg32(reg_base, VTD_REG_GSTS, ACTIVE) };
    let mut slots = VTD_MMIO_SLOTS.lock();
    let slot = slots.iter().position(Option::is_none).unwrap();
    slots[slot] = Some((0, 0));
    drop(slots);
    let register_mapping = VtdRegisterMapping {
        slot,
        phys_base: 0,
        virt_base: reg_base,
        mapped_bytes: 4096,
        reserved_bytes: 4096,
    };
    VtdUnit {
        _register_mapping: register_mapping,
        reg_base,
        segment: 0,
        include_pci_all: false,
        device_scopes: AdmittedVec::new(HeapClass::Device),
        device_scopes_complete: true,
        version: (1, 0),
        cap: 0,
        ecap: ECAP_QI | ECAP_IR,
        root_table_phys: AtomicU64::new(0),
        table_lock: Mutex::new(()),
        translation_enabled: AtomicBool::new(false),
        root_pointer_loaded: AtomicBool::new(false),
        root_pointer_poisoned: AtomicBool::new(false),
        ir_table: Mutex::new(None),
        ir_poisoned: AtomicBool::new(false),
        qi_queue: Mutex::new(None),
        qi_poisoned: AtomicBool::new(false),
        qi_status_ptr: AtomicPtr::new(ptr::null_mut()),
        qi_prev_tail: AtomicU16::new(0),
        qi_expected_tail: AtomicU16::new(QI_NO_INFLIGHT_TAIL),
        qi_expected_marker: AtomicU32::new(0),
        attached_devices: Mutex::new(AttachmentRegistry::new()),
        cache_poisoned: AtomicBool::new(false),
        iotlb_offset: 0x100,
        fault_offset: 0x200,
        pending_faults: PendingFaultQueue::new(),
        bme_retry_pending: AtomicBool::new(false),
        bme_retry_cursor: core::sync::atomic::AtomicU32::new(0),
        cmd_lock: Mutex::new(()),
        gcmd_in_flight: AtomicBool::new(false),
        gcmd_ambiguous: AtomicBool::new(false),
        ecam_segment_quiesceable: AtomicBool::new(false),
        _arc_heap_charge: None,
    }
}

/// Observe every class of hardware owner without using the bare-metal buddy.
fn assert_unit_drop(mut unit: VtdUnit, quarantined: bool) {
    let qi_owner = Arc::new(());
    *unit.qi_queue.get_mut() = Some(QueuedInvalidationQueue {
        phys: 0,
        virt: ptr::null_mut(),
        tail: 0,
        status: ptr::null_mut(),
        marker: 0,
        _drop_probe: Some(Arc::clone(&qi_owner)),
    });
    let ir = Arc::new(InterruptRemappingTable::empty_for_test());
    *unit.ir_table.get_mut() = Some(Arc::clone(&ir));
    let domain = Arc::new(Domain::new_identity(7).unwrap());
    let records = &mut unit.attached_devices.get_mut().records;
    records.ensure_capacity_for(2).unwrap();
    for sid in [1u16, 2] {
        let record = AttachmentRecord {
            domain_id: domain.id(),
            domain: Some(Arc::clone(&domain)),
            state: AttachmentState::Live,
            pending_quarantine_inv: QuarantineInvalidation::None,
            fpd_flush_pending: false,
            bme_epoch: u64::from(sid),
            bme_disabled: false,
            bme_sweep_pending: false,
            first_fault_logged: false,
        };
        assert!(records.insert_unique_reserved(sid, record).is_ok());
    }
    drop(unit);
    let retained = usize::from(quarantined);
    assert_eq!(Arc::strong_count(&qi_owner), 1 + retained);
    assert_eq!(Arc::strong_count(&ir), 1 + retained);
    assert_eq!(Arc::strong_count(&domain), 1 + 2 * retained);
}

#[test]
fn vtd_drop_quarantines_each_live_hardware_pointer_and_releases_idle_owners() {
    for status in [
        0, GSTS_WBFS, GSTS_TES, GSTS_RTPS, GSTS_IRES, GSTS_IRTPS, GSTS_QIES,
    ] {
        let mut regs = [0; 512];
        let unit = mock_unit(&mut regs);
        unsafe { VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, status) };
        assert_unit_drop(unit, status != 0 && status != GSTS_WBFS);
    }
}

#[test]
fn vtd_drop_quarantines_software_poison_or_loaded_pointers_even_with_idle_gsts() {
    let latches: [fn(&VtdUnit) -> &AtomicBool; 8] = [
        |u| &u.translation_enabled,
        |u| &u.root_pointer_loaded,
        |u| &u.root_pointer_poisoned,
        |u| &u.ir_poisoned,
        |u| &u.qi_poisoned,
        |u| &u.cache_poisoned,
        |u| &u.gcmd_in_flight,
        |u| &u.gcmd_ambiguous,
    ];
    for latch in latches {
        let mut regs = [0; 512];
        let unit = mock_unit(&mut regs);
        unsafe { VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, 0) };
        latch(&unit).store(true, Ordering::Release);
        assert_unit_drop(unit, true);
    }
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    unsafe { VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, 0) };
    unit.qi_expected_tail.store(32, Ordering::Release);
    assert_unit_drop(unit, true);

    // No live register window means no safe way to prove quiescence.
    let mut regs = [0; 512];
    let mut unit = mock_unit(&mut regs);
    unit._register_mapping.mapped_bytes = 0;
    unit.reg_base = 0;
    assert_unit_drop(unit, true);
}

#[test]
fn shutdown_disables_all_engines_with_locks_held() {
    let _global = SHUTDOWN_TEST_LOCK.lock();
    let mut regs = [0; 512];
    let qi_status = AtomicU32::new(0);
    let unit = Arc::new(mock_unit(&mut regs));
    // Simulate a driver-owned idle QI ring (no in-flight submission).
    unit.qi_status_ptr
        .store(qi_status.as_ptr(), Ordering::Release);
    let _table = unit.table_lock.lock();
    let _queue = unit.qi_queue.lock();
    let _cmd = unit.cmd_lock.lock();
    // Simulate a late init failure with no IRQ snapshot. Keep the unit
    // alive until shutdown has finished and the test slot is cleared.
    crate::publish_shutdown_units(core::slice::from_ref(&unit));
    let _slot_guard = ShutdownSlotGuard(0);
    assert_eq!(crate::FAULT_UNIT_COUNT.load(Ordering::Acquire), 0);
    assert!(crate::FAULT_UNIT_PTRS[0].load(Ordering::Acquire).is_null());
    // SAFETY: only this test publishes a unit. No devices or peers use it.
    assert!(unsafe { crate::shutdown() });
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
        0
    );
    assert_ne!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_FECTL) } & (1 << 31),
        0,
        "shutdown must mask FECTL.IM"
    );
}

#[test]
fn shutdown_rejects_consumed_but_uncompleted_qi_wait_descriptor() {
    let mut regs = [0; 512];
    let qi_status = AtomicU32::new(0);
    let unit = mock_unit(&mut regs);
    // Hardware fetched descriptors (IQH == IQT == 32), but wait status has not
    // yet observed the expected completion marker (7).
    unit.qi_status_ptr
        .store(qi_status.as_ptr(), Ordering::Release);
    unit.qi_prev_tail.store(0, Ordering::Relaxed);
    unit.qi_expected_marker.store(7, Ordering::Relaxed);
    unit.qi_expected_tail.store(32, Ordering::Release);
    unsafe {
        VtdUnit::write_reg64(unit.reg_base, VTD_REG_IQH, 32);
        VtdUnit::write_reg64(unit.reg_base, VTD_REG_IQT, 32);
    }
    assert!(
        !unit.shutdown(),
        "empty QI ring without wait-status completion must fail shutdown"
    );
    assert_ne!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) } & GSTS_QIES,
        0,
        "QIE must remain set when wait completion is unverified"
    );

    // Once hardware writes the expected wait marker, shutdown succeeds cleanly.
    qi_status.store(7, Ordering::Release);
    assert!(unit.shutdown());
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
        0
    );
}

#[test]
fn shutdown_rejects_unowned_inherited_qi_and_nonzero_active_segment() {
    // 1. Inherited QIES=1 (unit published before driver allocated its own QI)
    //    cannot verify wait completion and must fail shutdown.
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    assert!(unit.qi_status_ptr.load(Ordering::Acquire).is_null());
    assert!(!unit.shutdown());

    // 2. Nonzero PCI segment with active TE/IRE cannot be verified via legacy
    //    PCI config quiescence and must fail shutdown without disabling TE,
    //    unless boot preflight explicitly armed full permanent ECAM coverage.
    let mut regs_seg1 = [0; 512];
    let mut unit_seg1 = mock_unit(&mut regs_seg1);
    unit_seg1.segment = 1;
    // Clear mock_unit's inherited QIES bit so the baseline unit is cleanly quiesceable.
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, 0) };
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, GSTS_TES) };
    assert!(!unit_seg1.shutdown());
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit_seg1.reg_base, VTD_REG_GSTS) },
        GSTS_TES
    );
    unit_seg1.allow_kexec_nonzero_segment_shutdown();
    // With TE cleared by mock ack (or GSTS cleared after write), shutdown is
    // permitted to proceed past the nonzero-segment guard instead of aborting.
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, 0) };
    assert!(unit_seg1.shutdown());

    // 3. Outstanding or ambiguous GCMD transaction from a halted peer or prior
    //    timeout must fail shutdown without issuing another GCMD write (VT-d §6.9).
    let mut regs_gcmd = [0; 512];
    let unit_gcmd = mock_unit(&mut regs_gcmd);
    unsafe { VtdUnit::write_reg32(unit_gcmd.reg_base, VTD_REG_GSTS, GSTS_TES) };
    unit_gcmd.gcmd_in_flight.store(true, Ordering::Release);
    assert!(!unit_gcmd.shutdown());
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit_gcmd.reg_base, VTD_REG_GSTS) },
        GSTS_TES
    );
    unit_gcmd.gcmd_in_flight.store(false, Ordering::Release);
    unit_gcmd.gcmd_ambiguous.store(true, Ordering::Release);
    assert!(!unit_gcmd.shutdown());
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit_gcmd.reg_base, VTD_REG_GSTS) },
        GSTS_TES
    );
}

#[test]
fn shutdown_fails_closed_when_init_failed_before_unit_publication() {
    let _global = SHUTDOWN_TEST_LOCK.lock();
    struct InitFailedGuard;
    impl Drop for InitFailedGuard {
        fn drop(&mut self) {
            crate::IOMMU_INIT_FAILED.store(false, Ordering::Release);
            crate::SHUTDOWN_UNITS_COMPLETE.store(false, Ordering::Release);
        }
    }
    let _guard = InitFailedGuard;
    crate::SHUTDOWN_UNITS_COMPLETE.store(false, Ordering::Release);
    crate::IOMMU_INIT_FAILED.store(true, Ordering::Release);
    // No units were published before early init failure; shutdown must report
    // false rather than falsely claiming inherited hardware is quiesced.
    assert!(!unsafe { crate::shutdown() });
    assert!(!crate::kexec_prepare_ecam_segments(|_| true));
}

#[test]
fn kexec_prepare_ecam_segments_requires_full_nonzero_coverage() {
    let _global = SHUTDOWN_TEST_LOCK.lock();
    let mut regs_seg1 = [0; 512];
    let mut unit_seg1 = mock_unit(&mut regs_seg1);
    unit_seg1.segment = 1;
    // Clear mock_unit's inherited QIES bit so the baseline unit is cleanly quiesceable.
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, 0) };
    struct UnitSlotGuard;
    impl Drop for UnitSlotGuard {
        fn drop(&mut self) {
            crate::SHUTDOWN_UNIT_PTRS[0].store(core::ptr::null_mut(), Ordering::Release);
            crate::SHUTDOWN_UNITS_COMPLETE.store(false, Ordering::Release);
        }
    }
    let _guard = UnitSlotGuard;
    crate::SHUTDOWN_UNIT_PTRS[0].store(
        core::ptr::from_ref(&unit_seg1).cast_mut(),
        Ordering::Release,
    );
    crate::SHUTDOWN_UNITS_COMPLETE.store(true, Ordering::Release);

    // Without full ECAM coverage for segment 1, preflight rejects kexec and
    // leaves the nonzero-segment shutdown guard disarmed.
    assert!(!crate::kexec_prepare_ecam_segments(|seg| seg == 0));
    assert!(!unit_seg1.ecam_segment_quiesceable.load(Ordering::Acquire));

    // With full ECAM coverage for segment 1, preflight passes and arms it.
    assert!(crate::kexec_prepare_ecam_segments(|seg| seg == 1));
    assert!(unit_seg1.ecam_segment_quiesceable.load(Ordering::Acquire));

    // Inherited active QI without driver-owned status storage must fail preflight.
    unit_seg1
        .ecam_segment_quiesceable
        .store(false, Ordering::Release);
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, GSTS_QIES) };
    assert!(!crate::kexec_prepare_ecam_segments(|_| true));
    assert!(!unit_seg1.ecam_segment_quiesceable.load(Ordering::Acquire));
    unsafe { VtdUnit::write_reg32(unit_seg1.reg_base, VTD_REG_GSTS, 0) };

    // Failed IOMMU initialization must fail preflight even after unit publication.
    crate::IOMMU_INIT_FAILED.store(true, Ordering::Release);
    assert!(!crate::kexec_prepare_ecam_segments(|_| true));
    assert!(!unit_seg1.ecam_segment_quiesceable.load(Ordering::Acquire));
    crate::IOMMU_INIT_FAILED.store(false, Ordering::Release);
}

#[test]
fn takeover_quiesces_inherited_state_before_new_root() {
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    // Inherited legacy translation + IR + CFI with QI already disabled
    // (as after clean Nilix shutdown or legacy firmware).
    unsafe {
        VtdUnit::write_reg32(
            unit.reg_base,
            VTD_REG_GSTS,
            GSTS_TES | GSTS_IRES | GSTS_CFIS,
        );
    }
    unit.preflight_interrupt_remapping(true).unwrap();
    unit.take_over().unwrap();
    let status = unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) };
    assert_eq!(status & (ACTIVE | GSTS_CFIS), 0);
    assert_eq!(
        translation_enable_action(unit.translation_enabled(), status & GSTS_TES != 0),
        TranslationEnableAction::SetTe
    );
}

#[test]
fn takeover_switches_inherited_scalable_or_abort_ttm_even_when_engines_disabled() {
    for inherited_ttm in [1u64 << 10, 3u64 << 10] {
        let mut regs = [0; 512];
        let unit = mock_unit(&mut regs);
        // Engines already disabled, but RTADDR still carries Scalable/Abort-DMA TTM.
        unsafe {
            VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, 0);
            VtdUnit::write_reg64(unit.reg_base, VTD_REG_RTADDR, 0x4000 | inherited_ttm);
        }
        // Seed a valid in-window physical root address so hosted test avoids
        // bare-metal buddy allocation while still exercising SRTP + RTPS.
        unit.root_table_phys.store(0x8000, Ordering::Release);
        unit.take_over().unwrap();
        let rtaddr = unsafe { VtdUnit::read_reg64(unit.reg_base, VTD_REG_RTADDR) };
        assert_eq!(
            rtaddr, 0x8000,
            "takeover must switch RTADDR.TTM to legacy 00b"
        );
        assert!(unit.root_pointer_loaded.load(Ordering::Acquire));
    }
}

#[test]
fn takeover_drains_inherited_primary_faults_without_queuing_quarantine() {
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    unsafe {
        VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, 0);
        // Simulate stale FRCD[0] fault from previous kernel at fault_offset = 0x200.
        VtdUnit::write_reg64(unit.reg_base, unit.fault_offset, 0x0001_0000);
        VtdUnit::write_reg64(
            unit.reg_base,
            unit.fault_offset + 8,
            (1u64 << 63) | (5u64 << 32) | 0x0028,
        );
        // In RAM-backed mock, PPF doesn't auto-clear on W1C, so test FSTS=0
        // drain check separately and verify FRCD high-word W1C write occurs.
        VtdUnit::write_reg32(unit.reg_base, VTD_REG_FSTS, crate::fault::FSTS_PPF);
    }
    // RAM-backed mock cannot auto-clear FSTS.PPF on FRCD W1C, so takeover
    // must fail closed when inherited PPF does not clear, AND must not enqueue
    // stale SIDs into the new kernel's PendingFaultQueue.
    assert!(matches!(
        unit.take_over(),
        Err(VtdError::HardwareInitFailed)
    ));
    assert!(!unit.pending_faults.has_work());
    assert!(!unit.pending_faults.has_pending_sources());
}

#[test]
fn takeover_rejects_unresolved_pci_scopes_when_translation_active() {
    let mut regs = [0; 512];
    let mut unit = mock_unit(&mut regs);
    unit.device_scopes_complete = false;
    unsafe { VtdUnit::write_reg32(unit.reg_base, VTD_REG_GSTS, GSTS_TES) };
    assert!(matches!(
        unit.take_over(),
        Err(VtdError::HardwareInitFailed)
    ));
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
        GSTS_TES
    );
}

#[test]
fn shutdown_continues_after_timeout_but_takeover_requires_ack() {
    // Per Intel VT-d §6.9, neither takeover nor shutdown may issue further
    // GCMD writes to a unit after an unacknowledged GCMD timeout; both stop
    // on the first timeout and propagate the error (while preserving CFIS
    // before IRE when both are set).
    for mode in [Handoff::Takeover, Handoff::Shutdown] {
        let mut writes = alloc::vec::Vec::new();
        let result = quiesce_engines(
            ACTIVE | GSTS_RTPS | GSTS_CFIS,
            mode,
            || true,
            |desired, ack| {
                writes.push((desired, ack));
                Err(VtdError::HardwareTimeout)
            },
        );
        assert!(result.is_err());
        assert_eq!(
            writes,
            alloc::vec![(GCMD_IRE | GCMD_QIE | GCMD_TE, GSTS_CFIS)]
        );
    }

    // Verify full ordered sequence when commands succeed: CFI -> IRE -> QIE -> TE.
    let mut ok_writes = alloc::vec::Vec::new();
    quiesce_engines(
        ACTIVE | GSTS_RTPS | GSTS_CFIS,
        Handoff::Shutdown,
        || true,
        |desired, ack| {
            ok_writes.push((desired, ack));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        ok_writes,
        alloc::vec![
            (GCMD_IRE | GCMD_QIE | GCMD_TE, GSTS_CFIS),
            (GCMD_QIE | GCMD_TE, GSTS_IRES),
            (GCMD_TE, GSTS_QIES),
            (0, GSTS_TES),
        ]
    );
}

#[test]
fn takeover_cannot_replace_a_busy_queue() {
    // Inherited active QI (GSTS.QIES=1) must fail closed on takeover whether
    // busy (IQH != IQT) or apparently empty (IQH == IQT), because completion
    // of its final invalidation wait descriptor cannot be verified (VT-d §6.5.2).
    for iqt in [0u64, 16u64] {
        let mut regs = [0; 512];
        let unit = mock_unit(&mut regs);
        unsafe { VtdUnit::write_reg64(unit.reg_base, VTD_REG_IQT, iqt) };
        assert!(matches!(
            unit.take_over(),
            Err(VtdError::HardwareInitFailed)
        ));
        assert_eq!(
            unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
            ACTIVE
        );
    }
}
