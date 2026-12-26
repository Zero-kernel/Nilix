// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for DMAR RMRR strict 4 KiB alignment validation, two-pass
//! invalid-range pre-blocking, multi-entry rollback teardown, non-endpoint scope
//! fail-closed rejection, and policy-map OOM handling (PR #629 / #438).

use super::*;
use alloc::{vec, vec::Vec};

const DMAR_SIG: [u8; 4] = *b"DMAR";
const DMAR_TYPE_DRHD: u16 = 0;
const DMAR_TYPE_RMRR: u16 = 1;

fn build_dmar_with_rmrr_scopes(entries: &[(u16, u64, u64, u8, u8, u8, u8)]) -> Vec<u8> {
    let mut table = vec![0u8; 48];
    table[0..4].copy_from_slice(&DMAR_SIG);
    table[8] = 1;
    table[36] = 47; // HAW = 48-bit
    table[37] = 0;

    let mut drhd = vec![0u8; 16];
    drhd[0..2].copy_from_slice(&DMAR_TYPE_DRHD.to_le_bytes());
    drhd[2..4].copy_from_slice(&16u16.to_le_bytes());
    drhd[4] = 0x01; // INCLUDE_PCI_ALL
    drhd[6..8].copy_from_slice(&0u16.to_le_bytes());
    drhd[8..16].copy_from_slice(&0xFED9_0000u64.to_le_bytes());
    table.extend_from_slice(&drhd);

    for &(seg, base, limit, scope_type, bus, dev, func) in entries {
        let mut rmrr = vec![0u8; 24 + 8];
        let rmrr_len = rmrr.len() as u16;
        rmrr[0..2].copy_from_slice(&DMAR_TYPE_RMRR.to_le_bytes());
        rmrr[2..4].copy_from_slice(&rmrr_len.to_le_bytes());
        rmrr[6..8].copy_from_slice(&seg.to_le_bytes());
        rmrr[8..16].copy_from_slice(&base.to_le_bytes());
        rmrr[16..24].copy_from_slice(&limit.to_le_bytes());
        rmrr[24] = scope_type;
        rmrr[25] = 8; // scope length
        rmrr[29] = bus;
        rmrr[30] = dev;
        rmrr[31] = func;
        table.extend_from_slice(&rmrr);
    }

    let total_len = table.len() as u32;
    table[4..8].copy_from_slice(&total_len.to_le_bytes());
    table[9] = 0;
    let sum = table.iter().copied().fold(0u8, |a, b| a.wrapping_add(b));
    table[9] = 0u8.wrapping_sub(sum);
    table
}

fn build_dmar_with_rmrr_entries(entries: &[(u16, u64, u64, u8, u8, u8)]) -> Vec<u8> {
    let scoped: Vec<_> = entries
        .iter()
        .map(|&(seg, base, limit, bus, dev, func)| (seg, base, limit, 1u8, bus, dev, func))
        .collect();
    build_dmar_with_rmrr_scopes(&scoped)
}

#[test]
fn rmrr_rejects_unaligned_base_or_limit_instead_of_rounding_outward() {
    mm::publish_heap_budgets();

    let max_phys = 1u64 << 48;
    // Unaligned base (+0x100) must be rejected rather than rounded down.
    assert_eq!(
        validate_rmrr_range(
            &dmar::RmrrEntry::new_for_test(0, 0x7B00_0100, 0x7B00_3FFF),
            max_phys
        ),
        None
    );
    // Unaligned limit (0x7C00_2FFE) must be rejected rather than rounded up.
    assert_eq!(
        validate_rmrr_range(
            &dmar::RmrrEntry::new_for_test(0, 0x7C00_0000, 0x7C00_2FFE),
            max_phys
        ),
        None
    );
    // Null page and ranges exceeding MAX_RMRR_RANGE_BYTES or max_phys_addr are rejected.
    assert_eq!(
        validate_rmrr_range(&dmar::RmrrEntry::new_for_test(0, 0x0, 0x0FFF), max_phys),
        None
    );
    assert_eq!(
        validate_rmrr_range(
            &dmar::RmrrEntry::new_for_test(
                0,
                0x1000_0000,
                0x1000_0000 + MAX_RMRR_RANGE_BYTES + 0xFFF
            ),
            max_phys
        ),
        None
    );
    assert_eq!(
        validate_rmrr_range(
            &dmar::RmrrEntry::new_for_test(0, max_phys, max_phys + 0x3FFF),
            max_phys
        ),
        None
    );
    // Exact 4 KiB page-aligned region is accepted without expansion.
    assert_eq!(
        validate_rmrr_range(
            &dmar::RmrrEntry::new_for_test(0, 0x7D00_0000, 0x7D00_3FFF),
            max_phys
        ),
        Some((0x7D00_0000, 0x4000))
    );

    // DMAR parser itself also rejects unaligned RMRR descriptors fail-closed.
    let raw_unaligned = build_dmar_with_rmrr_entries(&[(0, 0x7B00_0100, 0x7B00_3FFF, 0, 2, 0)]);
    assert!(unsafe { dmar::parse_dmar_at(raw_unaligned.as_ptr(), raw_unaligned.len()) }.is_err());
}

#[test]
fn rmrr_valid_then_invalid_entry_for_same_device_never_attaches_hardware() {
    mm::publish_heap_budgets();

    struct CountOps {
        attach_calls: usize,
    }
    impl RmrrPlanOps for CountOps {
        fn map_and_attach(
            &mut self,
            _pci_dev: PciDeviceId,
            _base: u64,
            _size: usize,
            _existing: Option<DomainId>,
        ) -> IommuResult<DomainId> {
            self.attach_calls += 1;
            Ok(11)
        }
        fn rollback_device(&mut self, _pci_dev: PciDeviceId, _did: DomainId) -> IommuResult<()> {
            Ok(())
        }
    }

    // Same device 00:02.0 has a valid RMRR first and an invalid (null-page)
    // RMRR second: Pass 0 must pre-block 00:02.0 so Pass 1 never creates a
    // domain or installs a hardware context entry.
    let raw = build_dmar_with_rmrr_entries(&[
        (0, 0x7B00_0000, 0x7B00_3FFF, 0, 2, 0),
        (0, 0x0000_0000, 0x0000_0FFF, 0, 2, 0),
    ]);
    let dmar = unsafe { dmar::parse_dmar_at(raw.as_ptr(), raw.len()) }.expect("parse DMAR");

    let mut rmrr_devices = AdmittedMap::new(HeapClass::Device);
    let mut ops = CountOps { attach_calls: 0 };
    let (mapped, blocked) =
        apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices, &mut ops).expect("plan must succeed");

    assert_eq!(
        ops.attach_calls, 0,
        "device with later invalid RMRR must never be attached"
    );
    assert_eq!((mapped, blocked), (0, 1));
    assert_eq!(
        rmrr_devices.get(&device_key(&PciDeviceId::new(0, 0, 2, 0))),
        Some(&RmrrDevicePolicy::InvalidRangeBlocked)
    );
}

#[test]
fn rmrr_second_valid_entry_map_failure_rolls_back_first_attached_domain() {
    mm::publish_heap_budgets();

    struct FailSecondOps {
        attached: Vec<(PciDeviceId, DomainId)>,
        rolled_back: Vec<(PciDeviceId, DomainId)>,
        fail_rollback: bool,
        domain_id: DomainId,
    }
    impl RmrrPlanOps for FailSecondOps {
        fn map_and_attach(
            &mut self,
            pci_dev: PciDeviceId,
            _base: u64,
            _size: usize,
            existing: Option<DomainId>,
        ) -> IommuResult<DomainId> {
            if existing.is_some() {
                Err(IommuError::PageTableAllocFailed)
            } else {
                self.attached.push((pci_dev, self.domain_id));
                Ok(self.domain_id)
            }
        }
        fn rollback_device(&mut self, pci_dev: PciDeviceId, did: DomainId) -> IommuResult<()> {
            if self.fail_rollback {
                return Err(IommuError::HardwareInitFailed);
            }
            self.attached
                .retain(|&(d, id)| !(d == pci_dev && id == did));
            self.rolled_back.push((pci_dev, did));
            Ok(())
        }
    }

    // Same device 00:02.0 has two valid RMRR entries: first attaches domain 21,
    // second fails mapping. Rollback must detach domain 21 and latch blocked.
    let raw = build_dmar_with_rmrr_entries(&[
        (0, 0x7B00_0000, 0x7B00_3FFF, 0, 2, 0),
        (0, 0x7C00_0000, 0x7C00_3FFF, 0, 2, 0),
    ]);
    let dmar = unsafe { dmar::parse_dmar_at(raw.as_ptr(), raw.len()) }.expect("parse DMAR");

    let mut rmrr_devices = AdmittedMap::new(HeapClass::Device);
    let mut ops = FailSecondOps {
        attached: Vec::new(),
        rolled_back: Vec::new(),
        fail_rollback: false,
        domain_id: 21,
    };
    let (mapped, blocked) = apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices, &mut ops)
        .expect("rollback must succeed and block affected device");

    assert_eq!((mapped, blocked), (0, 1));
    assert!(
        ops.attached.is_empty(),
        "failed second RMRR entry must not leave earlier hardware context attached"
    );
    assert_eq!(ops.rolled_back, vec![(PciDeviceId::new(0, 0, 2, 0), 21)]);
    assert_eq!(
        rmrr_devices.get(&device_key(&PciDeviceId::new(0, 0, 2, 0))),
        Some(&RmrrDevicePolicy::InvalidRangeBlocked)
    );

    // If rollback itself fails, apply_rmrr_plan must return Err to fail closed.
    let mut rmrr_devices_err = AdmittedMap::new(HeapClass::Device);
    let mut fail_ops = FailSecondOps {
        attached: Vec::new(),
        rolled_back: Vec::new(),
        fail_rollback: true,
        domain_id: 22,
    };
    let err = apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices_err, &mut fail_ops);
    assert_eq!(err, Err(IommuError::HardwareInitFailed));
}

#[test]
fn rmrr_non_endpoint_scope_fails_closed_with_invalid_dmar() {
    mm::publish_heap_budgets();

    struct CountOps {
        attach_calls: usize,
    }
    impl RmrrPlanOps for CountOps {
        fn map_and_attach(
            &mut self,
            _pci_dev: PciDeviceId,
            _base: u64,
            _size: usize,
            _existing: Option<DomainId>,
        ) -> IommuResult<DomainId> {
            self.attach_calls += 1;
            Ok(41)
        }
        fn rollback_device(&mut self, _pci_dev: PciDeviceId, _did: DomainId) -> IommuResult<()> {
            Ok(())
        }
    }

    // Scope type 2 = PCI Sub-hierarchy (bridge): cannot be silently skipped.
    let raw = build_dmar_with_rmrr_scopes(&[(0, 0x7B00_0000, 0x7B00_3FFF, 2, 0, 2, 0)]);
    let dmar = unsafe { dmar::parse_dmar_at(raw.as_ptr(), raw.len()) }.expect("parse DMAR");

    let mut rmrr_devices = AdmittedMap::new(HeapClass::Device);
    let mut ops = CountOps { attach_calls: 0 };
    let res = apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices, &mut ops);

    assert_eq!(res, Err(IommuError::InvalidDmar));
    assert_eq!(
        ops.attach_calls, 0,
        "unsupported non-endpoint RMRR scope must fail closed without attaching"
    );
}

#[test]
fn rmrr_policy_map_oom_fails_closed_before_any_hardware_attach() {
    mm::publish_heap_budgets();

    struct CurrentOwnerGuard;
    impl Drop for CurrentOwnerGuard {
        fn drop(&mut self) {
            mm::heap_admission::set_current_owner(None);
        }
    }
    struct CountOps {
        attach_calls: usize,
    }
    impl RmrrPlanOps for CountOps {
        fn map_and_attach(
            &mut self,
            _pci_dev: PciDeviceId,
            _base: u64,
            _size: usize,
            _existing: Option<DomainId>,
        ) -> IommuResult<DomainId> {
            self.attach_calls += 1;
            Ok(31)
        }
        fn rollback_device(&mut self, _pci_dev: PciDeviceId, _did: DomainId) -> IommuResult<()> {
            Ok(())
        }
    }

    // Parse the synthetic DMAR before exhausting this test owner's heap budget
    // so Pass 0's `rmrr_devices.try_insert` specifically triggers OOM.
    let raw = build_dmar_with_rmrr_entries(&[(0, 0x7B00_0000, 0x7B00_3FFF, 0, 2, 0)]);
    let dmar = unsafe { dmar::parse_dmar_at(raw.as_ptr(), raw.len()) }.expect("parse DMAR");

    let owner = mm::heap_admission::HeapOwner::try_new_for_uid(43899).expect("rmrr oom owner");
    let _owner_guard = CurrentOwnerGuard;
    mm::heap_admission::set_current_owner(Some(Arc::clone(&owner)));

    let non_exec = mm::heap_admission::runtime_owner_non_exec_bytes();
    let p_part = (non_exec / 2).min(256 * 1024);
    let r_part = (non_exec - p_part) / 2;
    let c_part = non_exec - p_part - r_part;
    let f_pipe = mm::heap_admission::try_reserve_owned(
        mm::HeapClass::Pipe,
        p_part,
        Some(Arc::clone(&owner)),
    )
    .expect("pipe filler");
    let f_ram = mm::heap_admission::try_reserve_owned(
        mm::HeapClass::RamFs,
        r_part,
        Some(Arc::clone(&owner)),
    )
    .expect("ramfs filler");
    let f_cov = mm::heap_admission::try_reserve_owned(
        mm::HeapClass::Coverage,
        c_part,
        Some(Arc::clone(&owner)),
    )
    .expect("coverage filler");

    let mut rmrr_devices = AdmittedMap::new(HeapClass::Device);
    let mut ops = CountOps { attach_calls: 0 };
    let res = apply_rmrr_plan(&dmar, 1u64 << 48, &mut rmrr_devices, &mut ops);

    assert_eq!(res, Err(IommuError::PageTableAllocFailed));
    assert_eq!(
        ops.attach_calls, 0,
        "Pass 0 OOM must fail closed before attaching any RMRR device"
    );

    drop((f_pipe, f_ram, f_cov, rmrr_devices));
}
