use super::*;

#[test]
fn uid_budget_survives_fork_exit_and_retained_shared_objects() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let a = HeapOwner::try_new_for_uid(41001).unwrap();
        let b = HeapOwner::try_new_for_uid(41001).unwrap();
        let victim = HeapOwner::try_new_for_uid(41002).unwrap();
        let first = try_reserve_owned(HeapClass::Pipe, UID_NON_EXEC_BYTES / 2, Some(a.clone()))
            .unwrap()
            .commit()
            .unwrap();
        let second = try_reserve_owned(HeapClass::Pipe, UID_NON_EXEC_BYTES / 2, Some(b.clone()))
            .unwrap()
            .commit()
            .unwrap();
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, UID_NON_EXEC_BYTES);
        drop((a, b)); // retained allocations still pin the UID identity
        let child = HeapOwner::try_new_for_uid(41001).unwrap();
        let full = snapshot();
        assert!(matches!(
            try_reserve_owned(HeapClass::Vfs, 1, Some(child.clone())),
            Err(HeapAdmissionError::UidLimit)
        ));
        assert_eq!(child.snapshot().used_bytes, 0);
        assert_eq!(snapshot(), full);
        let progress = try_reserve_owned(HeapClass::Vfs, 4096, Some(victim)).unwrap();
        drop(first);
        let retry = try_reserve_owned(HeapClass::Pipe, 4096, Some(child)).unwrap();
        drop((second, progress, retry));
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn uid_class_and_io_limits_roll_back_every_ledger() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let a = HeapOwner::try_new_for_uid(41003).unwrap();
        let b = HeapOwner::try_new_for_uid(41003).unwrap();
        let c = HeapOwner::try_new_for_uid(41003).unwrap();
        let io_a = try_reserve_owned(
            HeapClass::BlockingIo,
            OWNER_BLOCKING_IO_BYTES,
            Some(a.clone()),
        )
        .unwrap();
        let io_b = try_reserve_owned(
            HeapClass::BlockingIo,
            OWNER_BLOCKING_IO_BYTES,
            Some(b.clone()),
        )
        .unwrap();
        let full = snapshot();
        assert!(matches!(
            try_reserve_owned(HeapClass::BlockingIo, 1, Some(c.clone())),
            Err(HeapAdmissionError::BlockingIoUidLimit)
        ));
        assert_eq!(snapshot(), full);
        assert_eq!(c.snapshot().used_bytes, 0);
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, UID_BLOCKING_IO_BYTES);
        // Migrating the earlier CoreProcess class succeeds first. The
        // full destination I/O domain must roll that prefix back too.
        let source = HeapOwner::try_new_for_uid(41008).unwrap();
        let moving = HeapOwner::try_new_for_uid(41008).unwrap();
        let charge = try_reserve_owned(HeapClass::CoreProcess, 128, Some(moving.clone()))
            .unwrap()
            .commit()
            .unwrap();
        let pending = try_reserve_owned(HeapClass::BlockingIo, 256, Some(moving.clone())).unwrap();
        let ledgers = snapshot();
        let reader = moving.uid.read();
        assert_eq!(
            moving.try_rebind_host_uid(41003),
            Err(UidTransferError::Busy)
        );
        drop(reader);
        assert_eq!(
            moving.try_rebind_host_uid(41003),
            Err(UidTransferError::Admission(
                HeapAdmissionError::BlockingIoUidLimit
            ))
        );
        assert_eq!(moving.host_uid(), Some(41008));
        assert_eq!(source.uid_snapshot().unwrap().used_bytes, 384);
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, UID_BLOCKING_IO_BYTES);
        assert_eq!(snapshot(), ledgers);
        drop((io_a, io_b));
        moving.try_rebind_host_uid(41003).unwrap();
        moving.try_rebind_host_uid(41003).unwrap();
        assert_eq!(source.uid_snapshot().unwrap().used_bytes, 0);
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, 384);
        assert_eq!(moving.snapshot().used_bytes, 384);
        drop(moving);
        drop(pending.commit().unwrap());
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, 128);
        drop(charge);
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, 0);
        drop(source);
        let half = HeapClass::RamFs.limit_bytes() / 16 * 7;
        let fs_a = try_reserve_owned(HeapClass::RamFs, half, Some(a)).unwrap();
        let fs_b = try_reserve_owned(HeapClass::RamFs, half, Some(b)).unwrap();
        let full = snapshot();
        assert!(matches!(
            try_reserve_owned(HeapClass::RamFs, 1, Some(c.clone())),
            Err(HeapAdmissionError::UidClassLimit)
        ));
        assert_eq!(snapshot(), full);
        assert_eq!(c.snapshot().used_bytes, 0);
        drop((fs_a, fs_b));
        // Global failure must release the already-reserved UID counters too.
        let all =
            try_reserve_owned(HeapClass::Futex, HeapClass::Futex.limit_bytes(), None).unwrap();
        assert!(matches!(
            try_reserve_owned(HeapClass::Futex, 1, Some(c.clone())),
            Err(HeapAdmissionError::ClassLimit)
        ));
        assert_eq!(c.uid_snapshot().unwrap().used_bytes, 0);
        drop(all);
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn concurrent_groups_cannot_overdraw_a_uid_budget() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let a = HeapOwner::try_new_for_uid(41009).unwrap();
        let b = HeapOwner::try_new_for_uid(41010).unwrap();
        let moving = HeapOwner::try_new_for_uid(41009).unwrap();
        let worker = moving.clone();
        let thread = std::thread::spawn(move || {
            for _ in 0..128 {
                let held = try_reserve_owned(HeapClass::Pipe, 1024, Some(worker.clone())).unwrap();
                let charge = held.commit().unwrap();
                std::thread::yield_now();
                drop(charge);
            }
        });
        for i in 0..128 {
            match moving.try_rebind_host_uid(41009 + (i % 2)) {
                Ok(()) | Err(UidTransferError::Busy) => {}
                Err(error) => panic!("unexpected transfer error {error:?}"),
            }
        }
        thread.join().unwrap();
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, 0);
        assert_eq!(b.uid_snapshot().unwrap().used_bytes, 0);
        assert!(moving.is_empty());
    }
    assert_eq!(snapshot(), before);
    let barrier = Arc::new(std::sync::Barrier::new(9));
    let admitted = Arc::new(core::sync::atomic::AtomicUsize::new(0));
    let mut threads = std::vec::Vec::new();
    let observer = HeapOwner::try_new_for_uid(41004).unwrap();
    for _ in 0..8 {
        let barrier = barrier.clone();
        let admitted = admitted.clone();
        threads.push(std::thread::spawn(move || {
            let owner = HeapOwner::try_new_for_uid(41004).unwrap();
            barrier.wait();
            let held = try_reserve_owned(HeapClass::Pipe, 128 * 1024, Some(owner));
            if held.is_ok() {
                admitted.fetch_add(1, Ordering::SeqCst);
            } else {
                assert!(matches!(held, Err(HeapAdmissionError::UidLimit)));
            }
            barrier.wait();
            barrier.wait();
            drop(held);
        }));
    }
    barrier.wait();
    barrier.wait();
    assert_eq!(admitted.load(Ordering::SeqCst), 6);
    assert_eq!(
        observer.uid_snapshot().unwrap().used_bytes,
        UID_NON_EXEC_BYTES
    );
    barrier.wait();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(observer.uid_snapshot().unwrap().used_bytes, 0);
    drop(observer);
    assert_eq!(snapshot(), before);
}

#[test]
fn uid_registry_is_bounded_and_reuses_only_unpinned_slots() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    let mut owners = std::vec::Vec::new();
    for uid in 0..uid::MAX_UID_DOMAINS {
        owners.push(HeapOwner::try_new_for_uid(42000 + uid as u32).unwrap());
    }
    assert!(matches!(
        HeapOwner::try_new_for_uid(99000),
        Err(HeapAdmissionError::UidDomainLimit)
    ));
    assert_eq!(
        owners[0].try_rebind_host_uid(99000),
        Err(UidTransferError::Admission(
            HeapAdmissionError::UidDomainLimit
        ))
    );
    assert_eq!(owners[0].host_uid(), Some(42000));
    let retained = try_reserve_owned(HeapClass::Vfs, 4096, Some(owners.pop().unwrap())).unwrap();
    assert!(matches!(
        HeapOwner::try_new_for_uid(99000),
        Err(HeapAdmissionError::UidDomainLimit)
    ));
    // Joining a present UID still works when the registry is full.
    drop(HeapOwner::try_new_for_uid(42000).unwrap());
    drop(retained);
    drop(HeapOwner::try_new_for_uid(99000).unwrap());
    drop(owners);
    assert_eq!(snapshot(), before);
}

#[test]
fn owner_transfer_adopts_all_boot_bytes_and_releases_exactly() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let owner = HeapOwner::try_new_for_uid(41005).unwrap();
        let mut charge = try_reserve_owned(HeapClass::RamFs, 4096, None)
            .unwrap()
            .commit()
            .unwrap();
        let live = snapshot();
        let transfer = charge.prepare_owner_transfer(Some(owner.clone())).unwrap();
        assert_eq!(owner.snapshot().used_bytes, 4096);
        assert_eq!(
            snapshot(),
            live,
            "adoption must not double-charge global capacity"
        );
        drop(transfer);
        assert_eq!(owner.snapshot().used_bytes, 0);
        assert!(charge.owner().is_none());
        charge
            .prepare_owner_transfer(Some(owner.clone()))
            .unwrap()
            .commit(&mut charge)
            .unwrap();
        let growth = charge.try_reserve_more(2048).unwrap();
        charge.absorb(growth).unwrap();
        assert_eq!(owner.snapshot().used_bytes, 6144);
        assert_eq!(owner.uid_snapshot().unwrap().used_bytes, 6144);
        charge.release_after_deallocation(5000).unwrap();
        assert_eq!(owner.snapshot().used_bytes, 1144);
        drop(charge);
        assert_eq!(owner.uid_snapshot().unwrap().used_bytes, 0);
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn same_uid_transfer_at_class_limit_charges_only_local_counters() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let class = HeapClass::RamFs;
        let bytes = class.limit_bytes() / 2;
        let a = HeapOwner::try_new_for_uid(41100).unwrap();
        let b = HeapOwner::try_new_for_uid(41100).unwrap();
        let other = HeapOwner::try_new_for_uid(41100).unwrap();
        let mut charge = try_reserve_owned(class, bytes, Some(a.clone()))
            .unwrap()
            .commit()
            .unwrap();
        let fill =
            try_reserve_owned(class, class.limit_bytes() / 8 * 7 - bytes, Some(other)).unwrap();
        assert!(matches!(
            try_reserve_owned(class, 1, Some(b.clone())),
            Err(HeapAdmissionError::UidClassLimit)
        ));
        let full = a.uid_snapshot().unwrap();
        let global = snapshot();

        let pending = charge.prepare_owner_transfer(Some(b.clone())).unwrap();
        assert_eq!(a.class_used_bytes(class), bytes);
        assert_eq!(b.class_used_bytes(class), bytes);
        assert_eq!(b.uid_snapshot().unwrap(), full);
        assert_eq!(snapshot(), global);
        assert_eq!(a.try_rebind_host_uid(41101), Err(UidTransferError::Busy));
        assert_eq!(b.try_rebind_host_uid(41101), Err(UidTransferError::Busy));
        drop(pending);
        assert_eq!(b.class_used_bytes(class), 0);
        assert_eq!(a.uid_snapshot().unwrap(), full);
        b.try_rebind_host_uid(41101).unwrap();
        b.try_rebind_host_uid(41100).unwrap();

        charge
            .prepare_owner_transfer(Some(b.clone()))
            .unwrap()
            .commit(&mut charge)
            .unwrap();
        assert_eq!(a.snapshot().used_bytes, 0);
        assert_eq!(b.snapshot().used_bytes, bytes);
        assert_eq!(b.uid_snapshot().unwrap(), full);
        assert_eq!(snapshot(), global);
        drop(fill);
        b.try_rebind_host_uid(41101).unwrap();
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, 0);
        assert_eq!(b.uid_snapshot().unwrap().used_bytes, bytes);
        drop(charge);
        assert_eq!(b.uid_snapshot().unwrap().used_bytes, 0);
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn same_uid_transfer_denial_and_stale_commit_preserve_uid_usage() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let a = HeapOwner::try_new_for_uid(41102).unwrap();
        let b = HeapOwner::try_new_for_uid(41102).unwrap();
        let mut charge = try_reserve_owned(HeapClass::RamFs, 4096, Some(a.clone()))
            .unwrap()
            .commit()
            .unwrap();
        let full =
            try_reserve_owned(HeapClass::Pipe, OWNER_NON_EXEC_BYTES, Some(b.clone())).unwrap();
        assert!(matches!(
            charge.prepare_owner_transfer(Some(b.clone())),
            Err(HeapAdmissionError::OwnerLimit)
        ));
        drop(full);
        let transfer = charge.prepare_owner_transfer(Some(b.clone())).unwrap();
        charge.release_after_deallocation(1).unwrap();
        assert_eq!(
            transfer.commit(&mut charge),
            Err(HeapAdmissionError::CorruptState)
        );
        assert_eq!(b.snapshot().used_bytes, 0);
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, 4095);
        b.try_rebind_host_uid(41103).unwrap();
        let transfer = charge.prepare_owner_transfer(Some(b.clone())).unwrap();
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, 4095);
        assert_eq!(b.uid_snapshot().unwrap().used_bytes, 4095);
        transfer.commit(&mut charge).unwrap();
        assert_eq!(a.uid_snapshot().unwrap().used_bytes, 0);
        drop(charge);
        assert_eq!(b.uid_snapshot().unwrap().used_bytes, 0);
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn owner_transfer_failure_and_stale_preparation_preserve_both_owners() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    {
        let a = HeapOwner::try_new().unwrap();
        let b = HeapOwner::try_new().unwrap();
        let mut charge = try_reserve_owned(HeapClass::RamFs, 4096, Some(a.clone()))
            .unwrap()
            .commit()
            .unwrap();
        let full =
            try_reserve_owned(HeapClass::Pipe, OWNER_NON_EXEC_BYTES, Some(b.clone())).unwrap();
        let live = snapshot();
        assert!(matches!(
            charge.prepare_owner_transfer(Some(b.clone())),
            Err(HeapAdmissionError::OwnerLimit)
        ));
        assert_eq!(snapshot(), live);
        assert_eq!(a.snapshot().used_bytes, 4096);
        drop(full);
        let transfer = charge.prepare_owner_transfer(Some(b.clone())).unwrap();
        // Model changed aggregate state between preparation and revalidation.
        charge.release_after_deallocation(1024).unwrap();
        assert_eq!(
            transfer.commit(&mut charge),
            Err(HeapAdmissionError::CorruptState)
        );
        assert_eq!(b.snapshot().used_bytes, 0);
        assert_eq!(a.snapshot().used_bytes, 3072);
        charge
            .prepare_owner_transfer(Some(b.clone()))
            .unwrap()
            .commit(&mut charge)
            .unwrap();
        assert_eq!(a.snapshot().used_bytes, 0);
        assert_eq!(b.snapshot().used_bytes, 3072);
        assert!(matches!(
            charge.prepare_owner_transfer(None),
            Err(HeapAdmissionError::CorruptState)
        ));
        drop(charge);
        assert_eq!(b.snapshot().used_bytes, 0);
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn exec_peak_contention_and_scaled_uid_total_budget() {
    let _serial = TEST_LEDGER_LOCK.lock();
    publish();
    let before = snapshot();
    let prev_scale = admission_scale();

    // 1) TransientPeakGuard::try_acquire_detailed() deterministically classifies
    //    concurrent exec-peak contention as ClassLimit without racing budget.total.
    {
        let first = crate::heap_budget::TransientPeakGuard::try_acquire_detailed()
            .expect("first exec peak acquire");
        assert_eq!(crate::heap_budget::transient_peak_holders(), 1);
        assert_eq!(
            crate::heap_budget::TransientPeakGuard::try_acquire_detailed().err(),
            Some(HeapAdmissionError::ClassLimit),
            "second concurrent exec peak must report ClassLimit"
        );
        drop(first);
    }
    assert_eq!(crate::heap_budget::transient_peak_holders(), 0);
    let reacquired = crate::heap_budget::TransientPeakGuard::try_acquire_detailed()
        .expect("exec peak re-acquire after drop");
    drop(reacquired);

    // 2) At scale >= 2 (>=512 MiB RAM), a UID holding >256 KiB of non-exec objects
    //    (e.g. a 4-stage shell pipeline) can still admit one 1 MiB exec peak
    //    while UID_NON_EXEC_BYTES (768 KiB) remains strictly enforced.
    configure_for_scale(2);
    {
        let a = HeapOwner::try_new_for_uid(41099).unwrap();
        let b = HeapOwner::try_new_for_uid(41099).unwrap();
        let non_exec = try_reserve_owned(HeapClass::Pipe, 384 * 1024, Some(a.clone())).unwrap();
        let exec_res = try_reserve_owned(
            HeapClass::Exec,
            crate::heap_budget::EXEC_TRANSACTION_PEAK_BYTES,
            Some(b.clone()),
        )
        .expect("scaled UID total allows 384 KiB non-exec + 1 MiB exec");
        drop((exec_res, non_exec));
    }

    // 3) At scale >= 8 (>=2 GiB RAM), multiple concurrent exec transactions
    //    succeed in parallel for the same UID without false serialization.
    configure_for_scale(8);
    assert!(crate::heap_budget::runtime_exec_max_holders() >= 2);
    {
        let a = HeapOwner::try_new_for_uid(41098).unwrap();
        let b = HeapOwner::try_new_for_uid(41098).unwrap();
        set_current_owner(Some(a));
        let g1 = crate::heap_budget::TransientPeakGuard::try_acquire_detailed()
            .expect("first parallel exec peak");
        set_current_owner(Some(b));
        let g2 = crate::heap_budget::TransientPeakGuard::try_acquire_detailed()
            .expect("second parallel exec peak at 8x scale");
        assert_eq!(crate::heap_budget::transient_peak_holders(), 2);
        set_current_owner(None);
        drop((g2, g1));
    }
    // 4) Across EVERY RAM scale (1..=MAX_HEAP_SCALE), a single UID's total
    //    budget strictly leaves >= 128 KiB (and >= 1/8 admitted at scale >= 2)
    //    of cross-UID headroom for root/init/other principals.
    for scale in 1..=crate::memory::MAX_HEAP_SCALE {
        configure_for_scale(scale);
        let admitted = runtime_admitted_heap_bytes();
        let uid_total = uid::runtime_uid_total_bytes();
        assert!(
            uid_total + 128 * 1024 <= admitted,
            "scale {} over-commits single UID total ({} vs admitted {})",
            scale,
            uid_total,
            admitted
        );
    }
    configure_for_scale(prev_scale);
    assert_eq!(snapshot(), before);
}
