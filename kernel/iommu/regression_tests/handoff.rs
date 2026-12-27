//! Hosted VT-d shutdown and pre-enabled hardware takeover tests.

use super::*;

const ACTIVE: u32 = GSTS_IRES | GSTS_QIES | GSTS_TES;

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
        mapped_bytes: 0,
        reserved_bytes: 0,
    };
    VtdUnit {
        _register_mapping: register_mapping,
        reg_base,
        segment: 0,
        include_pci_all: false,
        device_scopes: AdmittedVec::new(HeapClass::Device),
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
        attached_devices: Mutex::new(AttachmentRegistry::new()),
        cache_poisoned: AtomicBool::new(false),
        iotlb_offset: 0x100,
        fault_offset: 0x200,
        pending_faults: PendingFaultQueue::new(),
        bme_retry_pending: AtomicBool::new(false),
        bme_retry_cursor: core::sync::atomic::AtomicU32::new(0),
        cmd_lock: Mutex::new(()),
        _arc_heap_charge: None,
    }
}

#[test]
fn shutdown_disables_all_engines_with_locks_held() {
    let mut regs = [0; 512];
    let unit = Arc::new(mock_unit(&mut regs));
    let _table = unit.table_lock.lock();
    let _queue = unit.qi_queue.lock();
    let _cmd = unit.cmd_lock.lock();
    // Simulate a late init failure with no IRQ snapshot. Keep the unit
    // alive until shutdown has finished and the test slot is cleared.
    crate::publish_shutdown_units(core::slice::from_ref(&unit));
    assert_eq!(crate::FAULT_UNIT_COUNT.load(Ordering::Acquire), 0);
    assert!(crate::FAULT_UNIT_PTRS[0].load(Ordering::Acquire).is_null());
    // SAFETY: only this test publishes a unit. No devices or peers use it.
    unsafe { crate::shutdown() };
    crate::SHUTDOWN_UNIT_PTRS[0].store(core::ptr::null_mut(), Ordering::Release);
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
        0
    );
}

#[test]
fn takeover_quiesces_inherited_state_before_new_root() {
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    unit.preflight_interrupt_remapping(true).unwrap();
    unit.take_over().unwrap();
    let status = unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) };
    assert_eq!(status & ACTIVE, 0);
    assert_eq!(
        translation_enable_action(unit.translation_enabled(), status & GSTS_TES != 0),
        TranslationEnableAction::SetTe
    );
}

#[test]
fn shutdown_continues_after_timeout_but_takeover_requires_ack() {
    for mode in [Handoff::Takeover, Handoff::Shutdown] {
        let mut writes = alloc::vec::Vec::new();
        let result = quiesce_engines(
            ACTIVE | GSTS_RTPS,
            mode,
            || true,
            |desired, ack| {
                writes.push((desired, ack));
                Err(VtdError::HardwareTimeout)
            },
        );
        assert_eq!(writes[0], (GCMD_QIE | GCMD_TE, GSTS_IRES));
        if mode == Handoff::Shutdown {
            result.unwrap();
            assert_eq!(&writes[1..], &[(GCMD_TE, GSTS_QIES), (0, GSTS_TES)]);
        } else {
            assert!(result.is_err());
            assert_eq!(writes.len(), 1);
        }
    }
}

#[test]
fn takeover_cannot_replace_a_busy_queue() {
    let mut regs = [0; 512];
    let unit = mock_unit(&mut regs);
    unsafe { VtdUnit::write_reg64(unit.reg_base, VTD_REG_IQT, 16) };
    assert!(matches!(unit.take_over(), Err(VtdError::HardwareTimeout)));
    assert_eq!(
        unsafe { VtdUnit::read_reg32(unit.reg_base, VTD_REG_GSTS) },
        GSTS_QIES | GSTS_TES
    );
}
