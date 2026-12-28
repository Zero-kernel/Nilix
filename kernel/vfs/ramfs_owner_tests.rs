use super::*;
use crate::HEAP_TEST_LOCK;
use mm::heap_admission::{set_current_owner, HeapOwner, OWNER_NON_EXEC_BYTES};

fn file_charge(file: &RamFsInode) -> usize {
    match &file.kind {
        NodeKind::File { state } => state.read().heap_charge.bytes(),
        _ => panic!("expected file"),
    }
}

#[test]
fn shared_file_growth_is_paid_by_writer_even_when_creator_is_full() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let baseline = mm::heap_admission::snapshot();
    {
        let creator = HeapOwner::try_new_for_uid(51001).unwrap();
        let writer = HeapOwner::try_new_for_uid(51002).unwrap();
        set_current_owner(Some(creator.clone()));
        let file = RamFsInode::new_file(0x5152, 1, 0o600, 0, 0).unwrap();
        file.write_at(0, &[0x51; 4096]).unwrap();
        let original = file_charge(&file);
        let full = mm::try_reserve_heap(HeapClass::Pipe, OWNER_NON_EXEC_BYTES - original).unwrap();
        assert_eq!(creator.snapshot().used_bytes, OWNER_NON_EXEC_BYTES);
        let inherited = file.clone();
        set_current_owner(Some(writer.clone()));
        inherited.append_write(&[0x52; 4096]).unwrap();
        assert_eq!(
            creator.snapshot().used_bytes,
            OWNER_NON_EXEC_BYTES - original
        );
        assert_eq!(writer.snapshot().used_bytes, file_charge(&file));
        let mut data = [0; 2];
        file.read_at(4095, &mut data).unwrap();
        assert_eq!(data, [0x51, 0x52]);
        let live = mm::heap_admission::snapshot();
        let owned = writer.snapshot();
        assert_eq!(file.fallocate(0, 0, 480 * 1024), Err(FsError::NoSpace));
        assert_eq!(writer.snapshot(), owned);
        assert_eq!(mm::heap_admission::snapshot(), live);
        assert_eq!(file.stat().unwrap().size, 8192);
        set_current_owner(None);
        drop((file, inherited, full));
        assert_eq!(creator.snapshot().used_bytes, 0);
        assert_eq!(writer.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}

#[test]
fn boot_file_adoption_includes_existing_capacity_and_failure_changes_nothing() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let baseline = mm::heap_admission::snapshot();
    {
        let file = RamFsInode::new_file(0x5153, 1, 0o600, 0, 0).unwrap();
        file.write_at(0, &[0x61; 16 * 1024]).unwrap();
        let existing = file_charge(&file);
        let owner = HeapOwner::try_new_for_uid(51003).unwrap();
        let held = mm::heap_admission::try_reserve_owned(
            HeapClass::Pipe,
            OWNER_NON_EXEC_BYTES - existing + 1,
            Some(owner.clone()),
        )
        .unwrap();
        set_current_owner(Some(owner.clone()));
        let live = mm::heap_admission::snapshot();
        let owned = owner.snapshot();
        assert_eq!(file.write_at(0, b"x"), Err(FsError::NoSpace));
        assert_eq!(mm::heap_admission::snapshot(), live);
        assert_eq!(owner.snapshot(), owned);
        let mut byte = [0];
        file.read_at(0, &mut byte).unwrap();
        assert_eq!(byte, [0x61]);
        assert_eq!(file.stat().unwrap().size, 16 * 1024);
        drop(held);
        let live = mm::heap_admission::snapshot();
        file.write_at(0, b"x").unwrap();
        assert_eq!(owner.snapshot().used_bytes, existing);
        assert_eq!(mm::heap_admission::snapshot(), live);
        // Replacement frees the old boot buffer from the correct owner; it
        // must not mistakenly refund newly acquired bytes of the replacement.
        file.fallocate(0, 0, 32 * 1024).unwrap();
        assert_eq!(owner.snapshot().used_bytes, file_charge(&file));
        set_current_owner(None);
        drop(file);
        assert_eq!(owner.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}

#[test]
fn boot_directory_adopts_metadata_and_contents_then_changes_growth_owner() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let baseline = mm::heap_admission::snapshot();
    {
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        fs.create(
            &root,
            "boot-entry",
            FileMode::regular(0o600),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        let inode = fs.downcast_inode(&root).unwrap();
        let old_contents = inode.dir_entries().unwrap().read().heap_charge.bytes();
        let old_metadata = inode.allocation_owner.as_ref().unwrap().lock().bytes();
        assert!(old_contents > 0 && old_metadata > 0);
        let a = HeapOwner::try_new_for_uid(51004).unwrap();
        let b = HeapOwner::try_new_for_uid(51005).unwrap();
        set_current_owner(Some(a.clone()));
        fs.create(
            &root,
            "user-entry",
            FileMode::regular(0o600),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        let contents = inode.dir_entries().unwrap().read().heap_charge.bytes();
        assert!(contents > old_contents);
        assert!(a.snapshot().used_bytes >= old_metadata + contents);
        let before_a = a.snapshot().used_bytes;
        set_current_owner(Some(b.clone()));
        fs.create(
            &root,
            "second-user-entry",
            FileMode::regular(0o600),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        assert_eq!(a.snapshot().used_bytes, before_a - contents);
        let state = inode.dir_entries().unwrap().read();
        assert!(Arc::ptr_eq(&state.heap_charge.owner().unwrap(), &b));
        assert!(b.snapshot().used_bytes >= state.heap_charge.bytes());
        drop(state);
        set_current_owner(None);
        drop((root, fs));
        assert_eq!(a.snapshot().used_bytes, 0);
        assert_eq!(b.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}

#[test]
fn directory_growth_keeps_rename_transfer_ahead_of_optional_compaction() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let before = mm::heap_admission::snapshot();
    {
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let writer = HeapOwner::try_new_for_uid(51008).unwrap();
        let original = HeapOwner::try_new_for_uid(51009).unwrap();
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        set_current_owner(Some(original.clone()));
        let to = fs
            .create(&root, "to", FileMode::directory(0o700), &ctx)
            .unwrap();
        for i in 0..8 {
            fs.create(&to, &alloc::format!("d{i}"), FileMode::regular(0o600), &ctx)
                .unwrap();
        }
        set_current_owner(Some(writer.clone()));
        let from = fs
            .create(&root, "from", FileMode::directory(0o700), &ctx)
            .unwrap();
        for i in 0..32 {
            fs.create(
                &from,
                &alloc::format!("f{i}"),
                FileMode::regular(0o600),
                &ctx,
            )
            .unwrap();
        }
        for i in 16..32 {
            let name = alloc::format!("f{i}");
            let ino = fs.lookup(&from, &name).unwrap().ino();
            fs.unlink(&from, &name, ino, Some(false), &ctx).unwrap();
        }
        let src = fs.downcast_inode(&from).unwrap().dir_entries().unwrap();
        let dst = fs.downcast_inode(&to).unwrap().dir_entries().unwrap();
        assert_eq!(src.read().entries.capacity(), 32);
        let ino = fs.lookup(&from, "f0").unwrap().ino();
        // Enough for the key, destination adoption and growth but one byte
        // short of also replacing the source's backing on this rename.
        let required = string_buffer_charge(1).unwrap()
            + dst.read().heap_charge.bytes()
            + directory_backing_charge(16).unwrap()
            + directory_backing_charge(15).unwrap();
        let pressure = mm::try_reserve_heap(
            HeapClass::Pipe,
            OWNER_NON_EXEC_BYTES - writer.snapshot().used_bytes - required + 1,
        )
        .unwrap();
        let result = fs.rename(&from, "f0", &to, "x", false, ino, None, &ctx);
        set_current_owner(None);
        result.unwrap();
        assert_eq!(fs.lookup(&to, "x").unwrap().ino(), ino);
        assert_eq!(dst.read().entries.capacity(), 16);
        assert_eq!(src.read().entries.capacity(), 32);
        drop(pressure);
    }
    assert_eq!(mm::heap_admission::snapshot(), before);
}

#[test]
fn cross_owner_rename_is_atomic_on_denial_and_keeps_unlink_available() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let baseline = mm::heap_admission::snapshot();
    {
        let fs = RamFs::try_new().unwrap();
        let root = fs.root_inode();
        let a = HeapOwner::try_new_for_uid(51006).unwrap();
        let b = HeapOwner::try_new_for_uid(51007).unwrap();
        set_current_owner(Some(a.clone()));
        let source = fs
            .create(
                &root,
                "from",
                FileMode::regular(0o600),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        let dest = fs
            .create(
                &root,
                "dest",
                FileMode::directory(0o700),
                &crate::topology::write().setup(0, 0),
            )
            .unwrap();
        fs.create(
            &dest,
            "seed",
            FileMode::regular(0o600),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        set_current_owner(Some(b.clone()));
        let full = mm::try_reserve_heap(HeapClass::Pipe, OWNER_NON_EXEC_BYTES).unwrap();
        let live = mm::heap_admission::snapshot();
        assert_eq!(
            fs.rename(
                &root,
                "from",
                &dest,
                "to",
                false,
                source.ino(),
                None,
                &crate::topology::write().setup(0, 0)
            ),
            Err(FsError::NoSpace)
        );
        assert_eq!(mm::heap_admission::snapshot(), live);
        assert!(fs.lookup(&root, "from").is_ok());
        assert!(fs.lookup(&dest, "to").is_err());
        drop(full);
        fs.rename(
            &root,
            "from",
            &dest,
            "to",
            false,
            source.ino(),
            None,
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        // Same-parent rename also transfers storage before removing its source.
        set_current_owner(Some(a.clone()));
        fs.rename(
            &dest,
            "to",
            &dest,
            "renamed",
            false,
            source.ino(),
            None,
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        set_current_owner(Some(b.clone()));
        let full = mm::try_reserve_heap(
            HeapClass::Pipe,
            OWNER_NON_EXEC_BYTES - b.snapshot().used_bytes,
        )
        .unwrap();
        fs.unlink(
            &dest,
            "renamed",
            source.ino(),
            Some(false),
            &crate::topology::write().setup(0, 0),
        )
        .unwrap();
        drop(full);
        set_current_owner(None);
        drop((source, dest, root, fs));
        assert_eq!(a.snapshot().used_bytes, 0);
        assert_eq!(b.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}

#[test]
fn page_chunked_incremental_writes_avoid_double_peak_enospc() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let baseline = mm::heap_admission::snapshot();
    {
        let owner = HeapOwner::try_new_for_uid(51008).unwrap();
        set_current_owner(Some(owner.clone()));
        let file = RamFsInode::new_file(0x5158, 1, 0o600, 0, 0).unwrap();

        // Previously, monolithic Vec<u8> growth doubled peak reservation on
        // reallocation and hit ENOSPC around ~193 KiB under a single HeapOwner
        // (384 KiB RamFs class limit). Page-chunked shmem storage must smoothly
        // absorb incremental 4 KiB appends past 300 KiB.
        const CHUNKS: usize = 75; // 300 KiB
        let mut chunk = [0u8; 4096];
        for i in 0..CHUNKS {
            chunk.fill((i as u8).wrapping_mul(17).wrapping_add(3));
            file.append_write(&chunk).unwrap();
        }
        assert_eq!(file.stat().unwrap().size, (CHUNKS * 4096) as u64);
        assert!(file_charge(&file) >= CHUNKS * 4096);
        assert!(file_charge(&file) <= 384 * 1024);

        // Verify cross-page read fidelity.
        let mut verify = [0u8; 4096];
        for i in [0usize, 1, 37, CHUNKS - 1] {
            let n = file.read_at((i * 4096) as u64, &mut verify).unwrap();
            assert_eq!(n, 4096);
            let expected = (i as u8).wrapping_mul(17).wrapping_add(3);
            assert!(verify.iter().all(|&b| b == expected));
        }

        // Still fails closed above the per-owner RamFs ceiling.
        assert_eq!(file.fallocate(0, 0, 480 * 1024), Err(FsError::NoSpace));
        assert_eq!(file.stat().unwrap().size, (CHUNKS * 4096) as u64);

        // Shrinking releases pages and shrinks owner charge.
        file.truncate(8192).unwrap();
        assert_eq!(file.stat().unwrap().size, 8192);
        assert!(file_charge(&file) < 32 * 1024);

        set_current_owner(None);
        drop(file);
        assert_eq!(owner.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}

#[test]
fn multi_chunk_fallocate_failure_on_populated_prefix_preserves_prior_owner() {
    let _serial = HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    set_current_owner(None);
    let baseline = mm::heap_admission::snapshot();
    {
        const CHUNK: u64 = 8;
        let owner_a = HeapOwner::try_new_for_uid(51009).unwrap();
        let owner_b = HeapOwner::try_new_for_uid(51010).unwrap();
        set_current_owner(Some(owner_a.clone()));
        let file = RamFsInode::new_file(0x5159, 1, 0o600, 0, 0).unwrap();
        let first_chunk_bytes = (CHUNK as usize) * RAMFS_PAGE_SIZE;
        file.fallocate(0, 0, first_chunk_bytes as u64).unwrap();
        let charge_a = file_charge(&file);
        assert_eq!(owner_a.snapshot().used_bytes, charge_a);

        // Give owner_b enough headroom to adopt the existing chunk 0, but NOT
        // enough to also allocate chunk 1 (8 more pages = 32 KiB).
        let pin = mm::heap_admission::try_reserve_owned(
            HeapClass::Pipe,
            OWNER_NON_EXEC_BYTES - charge_a - 4096,
            Some(owner_b.clone()),
        )
        .unwrap();
        set_current_owner(Some(owner_b.clone()));
        let snap_a = owner_a.snapshot();
        let snap_b = owner_b.snapshot();
        let NodeKind::File { state } = &file.kind else {
            panic!("expected regular file");
        };
        let res = file.preallocate::<CHUNK>(
            state,
            0..(2 * first_chunk_bytes as u64),
            false,
            false,
            || Ok(()),
        );
        assert_eq!(res, Err(FsError::NoSpace));
        assert_eq!(owner_a.snapshot(), snap_a);
        assert_eq!(owner_b.snapshot(), snap_b);
        assert_eq!(file.stat().unwrap().size, first_chunk_bytes as u64);

        set_current_owner(None);
        drop((file, pin));
        assert_eq!(owner_a.snapshot().used_bytes, 0);
        assert_eq!(owner_b.snapshot().used_bytes, 0);
    }
    assert_eq!(mm::heap_admission::snapshot(), baseline);
}
