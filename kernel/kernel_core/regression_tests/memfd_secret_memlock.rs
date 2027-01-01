// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

extern crate std;

use super::*;
use crate::fork::{SecretMemlockCharge, SharedAnonPages, SharedAnonRegion};
use crate::process::{
    Credentials, MmState, Process, ProcessNameSnapshot, RLimit, SharedCredentials, CAP_IPC_LOCK,
    DEFAULT_MMAP_BASE, RLIMIT_MEMLOCK, RLIM_INFINITY,
};
use crate::syscall::memory::{
    commit_shared_anon_prot_none, mmap_prot_to_flags, reserve_secretmem_memlock,
    verify_current_mlock_within_limit, MmapEntry, MMAP_REGION_FLAG_MLOCKED,
    MMAP_REGION_FLAG_SHARED, PROT_READ, PROT_WRITE,
};
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use spin::Mutex;

/// Serialize tests that touch the global hosted direct-map fault-injection hook
/// or flush counter.
static SECRETMEM_TEST_LOCK: Mutex<()> = Mutex::new(());
static NEXT_TEST_PID: AtomicUsize = AtomicUsize::new(59_800);
static HOSTED_SECRETMEM_ENV_INIT: spin::Once<()> = spin::Once::new();

fn ensure_hosted_secretmem_env() {
    HOSTED_SECRETMEM_ENV_INIT.call_once(|| {
        mm::publish_heap_budgets();
        crate::cgroup::init();
        const BASE: u64 = 0x0100_0000;
        const SIZE: usize = 16 * 1024 * 1024;
        mm::memory::init_hosted_cow_refcount_zone_once(BASE, SIZE / 4096);
        let _ = mm::buddy_allocator::init_buddy_allocator(x86_64::PhysAddr::new(BASE), SIZE, &[]);
    });
}

fn make_test_process(
    rlim_cur: u64,
    with_cap_ipc_lock: bool,
) -> (crate::process::ProcessArc, Arc<SharedCredentials>) {
    let pid = NEXT_TEST_PID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .expect("test pid");
    let proc_arc = Process::try_new_pcb(
        pid,
        0,
        ProcessNameSnapshot::from_parts("secretmem-test", ""),
        120,
    )
    .expect("pcb");
    let creds_arc = {
        let mut p = proc_arc.lock();
        p.tgid = pid;
        p.set_rlimit(
            RLIMIT_MEMLOCK,
            RLimit {
                rlim_cur,
                rlim_max: rlim_cur,
            },
        );
        let mut creds = if with_cap_ipc_lock {
            Credentials::with_ids(0, 0, 0, 0)
        } else {
            Credentials::with_ids(1000, 1000, 1000, 1000)
        };
        if with_cap_ipc_lock {
            creds.cap_effective |= 1u64 << CAP_IPC_LOCK;
        } else {
            creds.cap_effective &= !(1u64 << CAP_IPC_LOCK);
        }
        let shared = Arc::new(SharedCredentials::new(creds));
        let _ = p.replace_credentials_arc(Arc::clone(&shared));
        shared
    };
    (proc_arc, creds_arc)
}

#[test]
fn fault_memory_charge_aggregate_avoids_kernel_stack_overflow_and_batches_chunks() {
    let _guard = SECRETMEM_TEST_LOCK.lock();
    ensure_hosted_secretmem_env();

    // Confirm why `[Option<FaultMemoryCharge>; SECRETMEM_DIRECT_MAP_CHUNK_PAGES]`
    // would overflow the 32 KiB kernel stack: a single chunk array exceeds 32 KiB,
    // whereas one aggregate `FaultMemoryCharge` per chunk fits comfortably.
    let single_size = core::mem::size_of::<crate::cgroup::FaultMemoryCharge>();
    assert!(
        single_size * mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES > 32 * 1024,
        "expected per-page FaultMemoryCharge chunk array to exceed 32 KiB kernel stack"
    );
    assert!(
        single_size < 4096,
        "aggregate per-chunk FaultMemoryCharge must stay compact on the kernel stack (got {})",
        single_size
    );

    // Exercise 3 full chunks (384 pages = 1.5 MiB) through the real allocation
    // and preemptible teardown loops.
    const CHUNKS: usize = 3;
    const PAGES: usize = mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES * CHUNKS;
    const BYTES: usize = PAGES * 0x1000;

    mm::page_table::set_hosted_direct_map_unmap_fail_on_call(0);
    let before_alloc = mm::page_table::direct_map_batch_flush_count();
    let backing = SharedAnonPages::try_new_secret(BYTES).expect("secret backing");
    backing
        .ensure_all_secret_pages_allocated(0)
        .expect("3-chunk allocation");
    let alloc_flushes = mm::page_table::direct_map_batch_flush_count() - before_alloc;
    assert_eq!(
        alloc_flushes, CHUNKS as u64,
        "allocation must issue 1 flush per chunk, not 1 per page"
    );
    assert_eq!(backing.resident_pages(), PAGES);

    let before_drop = mm::page_table::direct_map_batch_flush_count();
    backing.drain_secret_pages(true);
    let drain_flushes = mm::page_table::direct_map_batch_flush_count() - before_drop;
    assert_eq!(
        drain_flushes, CHUNKS as u64,
        "teardown must issue 1 flush per chunk, not 1 per page"
    );

    // Subsequent Drop on already-drained backing performs zero additional flushes.
    let before_empty_drop = mm::page_table::direct_map_batch_flush_count();
    drop(backing);
    assert_eq!(
        mm::page_table::direct_map_batch_flush_count() - before_empty_drop,
        0
    );
}

#[test]
fn injected_unmap_failure_rolls_back_chunk_and_refunds_memlock_charge() {
    let _cg_guard = crate::cgroup::HOSTED_CGROUP_REGISTRY_TEST_LOCK.lock();
    let _guard = SECRETMEM_TEST_LOCK.lock();
    ensure_hosted_secretmem_env();

    const PAGES: usize = mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES * 2;
    const BYTES: usize = PAGES * 0x1000;

    let cg = crate::cgroup::create_cgroup(0, crate::cgroup::CgroupControllers::MEMORY)
        .expect("secretmem test cgroup");
    let cg_id = cg.id();
    let cg_mem = || cg.get_stats().memory_current;

    let mut mm_state = MmState::new(DEFAULT_MMAP_BASE);
    let counter = mm_state
        .ensure_secret_locked_counter()
        .expect("secret locked counter");
    let charge = SecretMemlockCharge::try_new(Arc::clone(&counter), BYTES as u64).expect("charge");
    assert_eq!(mm_state.secret_locked_vm_bytes(), BYTES as u64);

    // Fail the 2nd chunk's `unmap_direct_map_pages` call.
    mm::page_table::set_hosted_direct_map_unmap_fail_on_call(2);
    let backing = SharedAnonPages::try_new_secret_charged(BYTES, charge).expect("secret backing");
    let res = backing.ensure_all_secret_pages_allocated(cg_id);
    mm::page_table::set_hosted_direct_map_unmap_fail_on_call(0);

    assert!(res.is_err(), "chunk 2 injected failure must propagate Err");
    assert_eq!(
        backing.resident_pages(),
        mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES,
        "chunk 1 was installed while chunk 2 rolled back before installation"
    );
    assert_eq!(
        cg_mem(),
        (mm::page_table::SECRETMEM_DIRECT_MAP_CHUNK_PAGES as u64) * 0x1000,
        "chunk 2 aggregate FaultMemoryCharge must roll back cleanly while chunk 1 remains charged"
    );

    // Preemptible teardown + drop must remap chunk 1, uncharge cgroup, and refund memlock.
    let before = mm::page_table::direct_map_batch_flush_count();
    backing.drain_secret_pages(true);
    assert_eq!(
        mm::page_table::direct_map_batch_flush_count() - before,
        1,
        "chunk 1 teardown must issue exactly 1 batch remap flush"
    );
    drop(backing);
    assert_eq!(
        cg_mem(),
        0,
        "teardown must uncharge all chunk 1 cgroup memory"
    );
    let _ = crate::cgroup::delete_cgroup(cg_id);
    assert_eq!(
        mm_state.secret_locked_vm_bytes(),
        0,
        "dropping failed secretmem backing must refund its full RLIMIT_MEMLOCK charge"
    );
}

#[test]
fn secretmem_rlimit_memlock_lifecycle_and_map_fixed_displacement() {
    let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    // 1. rlim == 0 returns EPERM for unprivileged caller; CAP_IPC_LOCK bypasses limit
    //    while still accurately recording `secret_locked_vm_bytes`.
    let (zero_proc, _) = make_test_process(0, false);
    assert_eq!(
        reserve_secretmem_memlock(&zero_proc, 0x1000, None).unwrap_err(),
        SyscallError::EPERM
    );

    let (priv_proc, _) = make_test_process(0, true);
    let priv_charge =
        reserve_secretmem_memlock(&priv_proc, 0x4000, None).expect("CAP_IPC_LOCK bypasses rlim=0");
    assert_eq!(priv_proc.lock().mm.lock().secret_locked_vm_bytes(), 0x4000);
    drop(priv_charge);
    assert_eq!(priv_proc.lock().mm.lock().secret_locked_vm_bytes(), 0);

    // 2. Full backing size (16 KiB) is reserved and held across partial mapping
    //    and VMA unmap until the last backing reference disappears.
    let (proc, _) = make_test_process(0x4000, false);
    let charge = reserve_secretmem_memlock(&proc, 0x4000, None).expect("within 16 KiB limit");
    let backing = SharedAnonPages::try_new_secret_charged(0x4000, charge).expect("secret backing");
    assert_eq!(proc.lock().mm.lock().total_locked_vm_bytes(), 0x4000);

    // Any additional allocation above the 16 KiB ceiling fails with ENOMEM.
    assert_eq!(
        reserve_secretmem_memlock(&proc, 0x1000, None).unwrap_err(),
        SyscallError::ENOMEM
    );

    // Attach a 4 KiB partial slice and simulate PROT_NONE demotion: secretmem
    // mandatory accounting must NOT be discarded by PROT_NONE or voluntary unlock.
    let vma_base = 0x2000_0000usize;
    let region = SharedAnonRegion::try_new_from_backing_slice(
        vma_base,
        0,
        1,
        PROT_READ | PROT_WRITE,
        Arc::clone(&backing),
        None,
    )
    .expect("secret region");
    {
        let p = proc.lock();
        let mut mm = p.mm.lock();
        let entry = MmapEntry::from_len_flags(
            0x1000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE) | MMAP_REGION_FLAG_SHARED,
        );
        mm.mmap_regions.try_insert(vma_base, entry).unwrap();
        mm.shared_regions
            .try_insert(vma_base, Arc::clone(&region))
            .unwrap();

        // Simulate mprotect(PROT_NONE): must leave secret_locked_vm_bytes untouched.
        mm.mmap_regions
            .get_mut(&vma_base)
            .unwrap()
            .set_pending_mprotect();
        commit_shared_anon_prot_none(&mut mm, vma_base, &mut Default::default());
        assert_eq!(mm.locked_vm_bytes, 0);
        assert_eq!(mm.secret_locked_vm_bytes(), 0x4000);

        // Remove VMA while `backing` (e.g. open fd) is still alive: charge remains 16 KiB.
        mm.mmap_regions.remove(&vma_base);
        let removed = mm.shared_regions.remove(&vma_base).unwrap();
        drop(mm);
        drop(p);
        drop(region);
        SharedAnonRegion::drop_preemptible(removed);
    }
    assert_eq!(
        proc.lock().mm.lock().secret_locked_vm_bytes(),
        0x4000,
        "unmapping VMA while fd holds backing must keep RLIMIT_MEMLOCK charge intact"
    );

    // Dropping the final backing reference (closing fd) refunds the full 16 KiB.
    drop(backing);
    assert_eq!(proc.lock().mm.lock().secret_locked_vm_bytes(), 0);

    // 3. MAP_FIXED replacement at the RLIMIT_MEMLOCK ceiling accounts for displaced
    //    voluntary mlock bytes (zero net delta succeeds).
    let fixed_base = 0x3000_0000usize;
    {
        let p = proc.lock();
        let mut mm = p.mm.lock();
        let entry = MmapEntry::from_len_flags(
            0x4000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE) | MMAP_REGION_FLAG_MLOCKED,
        );
        mm.mmap_regions.try_insert(fixed_base, entry).unwrap();
        mm.locked_vm_bytes = 0x4000;
    }
    // Non-FIXED allocation fails because 16 KiB is already locked.
    assert_eq!(
        reserve_secretmem_memlock(&proc, 0x4000, None).unwrap_err(),
        SyscallError::ENOMEM
    );
    // MAP_FIXED over the exact 16 KiB locked VMA succeeds with zero net delta.
    let fixed_charge = reserve_secretmem_memlock(&proc, 0x4000, Some((fixed_base, 0x4000)))
        .expect("MAP_FIXED replacing equal mlocked VMA must succeed");
    assert_eq!(proc.lock().mm.lock().secret_locked_vm_bytes(), 0x4000);
    // If a racing thread moved the displaced mlocked VMA away instead of letting
    // eviction release it, post-eviction ceiling verification MUST reject commit
    // with ENOMEM so the reservation is rolled back cleanly.
    {
        let p = proc.lock();
        let mm = p.mm.lock();
        assert_eq!(
            verify_current_mlock_within_limit(&p, &mm).unwrap_err(),
            SyscallError::ENOMEM
        );
    }
    drop(fixed_charge);
    assert_eq!(proc.lock().mm.lock().secret_locked_vm_bytes(), 0);

    // 4. MAP_FIXED replacement of a sole-owner closed-fd secretmem VMA at ceiling also succeeds.
    {
        let p = proc.lock();
        let mut mm = p.mm.lock();
        mm.mmap_regions.remove(&fixed_base);
        mm.locked_vm_bytes = 0;
    }
    let old_charge = reserve_secretmem_memlock(&proc, 0x4000, None).expect("old secret charge");
    let old_backing =
        SharedAnonPages::try_new_secret_charged(0x4000, old_charge).expect("old secret backing");
    let old_region = SharedAnonRegion::try_new_from_backing_slice(
        fixed_base,
        0,
        4,
        PROT_READ | PROT_WRITE,
        old_backing,
        None,
    )
    .expect("old secret region");
    {
        let p = proc.lock();
        let mut mm = p.mm.lock();
        let entry = MmapEntry::from_len_flags(
            0x4000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE) | MMAP_REGION_FLAG_SHARED,
        );
        mm.mmap_regions.try_insert(fixed_base, entry).unwrap();
        mm.shared_regions
            .try_insert(fixed_base, old_region)
            .unwrap();
    }
    let replacement = reserve_secretmem_memlock(&proc, 0x4000, Some((fixed_base, 0x4000)))
        .expect("MAP_FIXED replacing sole-owner secretmem VMA must succeed");
    drop(replacement);
    let removed = {
        let p = proc.lock();
        let mut mm = p.mm.lock();
        mm.mmap_regions.remove(&fixed_base);
        mm.shared_regions.remove(&fixed_base).unwrap()
    };
    SharedAnonRegion::drop_preemptible(removed);
    assert_eq!(proc.lock().mm.lock().secret_locked_vm_bytes(), 0);

    // 4b. MAP_FIXED replacement spanning TWO adjacent slices of the SAME secret
    //     backing credits the backing once when all remaining references are displaced,
    //     and does NOT credit it while an extra reference (e.g. open fd) remains live.
    let (multi_proc, _) = make_test_process(0x2000, false);
    let multi_charge =
        reserve_secretmem_memlock(&multi_proc, 0x2000, None).expect("8 KiB secret charge");
    let multi_backing =
        SharedAnonPages::try_new_secret_charged(0x2000, multi_charge).expect("8 KiB backing");
    let slice_a = SharedAnonRegion::try_new_from_backing_slice(
        fixed_base,
        0,
        1,
        PROT_READ | PROT_WRITE,
        Arc::clone(&multi_backing),
        None,
    )
    .expect("slice a");
    let slice_b = SharedAnonRegion::try_new_from_backing_slice(
        fixed_base + 0x1000,
        1,
        1,
        PROT_READ | PROT_WRITE,
        Arc::clone(&multi_backing),
        None,
    )
    .expect("slice b");
    {
        let p = multi_proc.lock();
        let mut mm = p.mm.lock();
        let entry = MmapEntry::from_len_flags(
            0x1000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE) | MMAP_REGION_FLAG_SHARED,
        );
        mm.mmap_regions.try_insert(fixed_base, entry).unwrap();
        mm.mmap_regions
            .try_insert(fixed_base + 0x1000, entry)
            .unwrap();
        mm.shared_regions.try_insert(fixed_base, slice_a).unwrap();
        mm.shared_regions
            .try_insert(fixed_base + 0x1000, slice_b)
            .unwrap();
    }
    // While `multi_backing` (simulating an open fd) is still held (strong_count == 3),
    // replacing both VMAs will NOT free the backing, so reservation must fail with ENOMEM.
    assert_eq!(
        reserve_secretmem_memlock(&multi_proc, 0x2000, Some((fixed_base, 0x2000))).unwrap_err(),
        SyscallError::ENOMEM
    );
    // Drop the open-fd reference so the two VMAs collectively own all remaining refs (2 == 2).
    drop(multi_backing);
    let multi_replacement =
        reserve_secretmem_memlock(&multi_proc, 0x2000, Some((fixed_base, 0x2000)))
            .expect("MAP_FIXED replacing all aliases of a closed-fd secret backing must succeed");
    drop(multi_replacement);
    let (rem_a, rem_b) = {
        let p = multi_proc.lock();
        let mut mm = p.mm.lock();
        mm.mmap_regions.remove(&fixed_base);
        mm.mmap_regions.remove(&(fixed_base + 0x1000));
        (
            mm.shared_regions.remove(&fixed_base).unwrap(),
            mm.shared_regions.remove(&(fixed_base + 0x1000)).unwrap(),
        )
    };
    SharedAnonRegion::drop_preemptible(rem_a);
    SharedAnonRegion::drop_preemptible(rem_b);
    assert_eq!(multi_proc.lock().mm.lock().secret_locked_vm_bytes(), 0);

    // 5. RLIM_INFINITY permits arbitrary valid allocations while still tracking bytes.
    let (inf_proc, _) = make_test_process(RLIM_INFINITY, false);
    let inf_charge =
        reserve_secretmem_memlock(&inf_proc, 0x8000, None).expect("RLIM_INFINITY succeeds");
    assert_eq!(inf_proc.lock().mm.lock().secret_locked_vm_bytes(), 0x8000);
    drop(inf_charge);
    assert_eq!(inf_proc.lock().mm.lock().secret_locked_vm_bytes(), 0);
}

#[test]
fn reserve_secretmem_memlock_propagates_eagain_on_credential_contention() {
    let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let (proc_arc, creds_arc) = make_test_process(0, true);

    let writer_locked = Arc::new(AtomicBool::new(false));
    let release_writer = Arc::new(AtomicBool::new(false));
    let creds_worker = Arc::clone(&creds_arc);
    let locked_flag = Arc::clone(&writer_locked);
    let release_flag = Arc::clone(&release_writer);

    let writer = std::thread::spawn(move || {
        creds_worker
            .mutate(|_guard| {
                locked_flag.store(true, Ordering::Release);
                while !release_flag.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                Ok(crate::process::CredentialMutation::Unchanged(()))
            })
            .expect("cred mutate");
    });

    while !writer_locked.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    let res = reserve_secretmem_memlock(&proc_arc, 0x1000, None);
    release_writer.store(true, Ordering::Release);
    writer.join().expect("join writer");

    assert_eq!(
        res.unwrap_err(),
        SyscallError::EAGAIN,
        "credential contention must propagate EAGAIN consistently with check_mlock_limit"
    );
}
