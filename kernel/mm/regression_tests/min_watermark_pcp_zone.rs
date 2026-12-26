// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for atomic multi-CPU PCP watermark enforcement and
//! multi-zone global reserve projection in `PcpBuddyPool` (PR #644 / #455).

extern crate std;

use super::*;
use alloc::{sync::Arc, vec::Vec};

#[test]
fn concurrent_pcp_user_allocs_never_breach_min_watermark() {
    const POOL_PAGES: usize = 512;
    let pool = Arc::new(PcpBuddyPool::new());
    let alloc =
        BuddyAllocator::new(PhysAddr::new(0x1000_0000), POOL_PAGES * PAGE_SIZE).expect("buddy");
    pool.publish(alloc);

    let min_wm = pool.min_watermark_pages();
    assert!(min_wm > 0 && min_wm < POOL_PAGES / 2);

    // Populate PCP magazines across 4 CPUs with cached zeroed frames while
    // keeping total free pages above `min_wm`.
    let mut seed = Vec::new();
    for cpu in 0..4usize {
        for _ in 0..32 {
            let f = pool
                .try_alloc_order0_inner(cpu, 4, |_| {}, false, false, AllocClass::User)
                .expect("seed alloc");
            seed.push((cpu, f));
        }
    }
    for (cpu, f) in seed {
        pool.free_order0_batch_with(&[f], cpu, |_| 0, |_| {});
    }

    // Spawn 4 concurrent worker threads allocating as `AllocClass::User` on
    // distinct CPUs until exhausted. Even with pre-populated PCP magazines,
    // concurrent pops must never drop total free pages below `min_wm`.
    let mut handles = Vec::new();
    for cpu in 0..4usize {
        let pool_ref = Arc::clone(&pool);
        handles.push(std::thread::spawn(move || {
            let mut held = Vec::new();
            while let Ok(frame) =
                pool_ref.try_alloc_order0_inner(cpu, 4, |_| {}, false, false, AllocClass::User)
            {
                held.push(frame);
            }
            held
        }));
    }

    let mut all_held = Vec::new();
    for h in handles {
        all_held.extend(h.join().expect("worker join"));
    }

    let free_after_user = pool.stats().unwrap().free_pages;
    assert!(
        free_after_user >= min_wm,
        "concurrent User PCP allocations breached min_watermark: free={free_after_user} < min_wm={min_wm}"
    );
    assert_eq!(free_after_user, min_wm);

    // Kernel class can still allocate down to `min_wm / 2`, and Emergency to 0.
    let kernel_floor = AllocClass::Kernel.reserve_pages(min_wm);
    while let Ok(frame) =
        pool.try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Kernel)
    {
        all_held.push(frame);
    }
    assert_eq!(pool.stats().unwrap().free_pages, kernel_floor);

    while let Ok(frame) =
        pool.try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::Emergency)
    {
        all_held.push(frame);
    }
    assert_eq!(pool.stats().unwrap().free_pages, 0);

    pool.free_order0_batch_with(&all_held, 0, |_| 0, |_| {});
    pool.drain_all_pcp(4);
    assert_eq!(pool.stats().unwrap().free_pages, POOL_PAGES);
}

#[test]
fn multi_zone_try_with_allocator_with_reserve_projects_global_floor() {
    // Construct a 2-zone pool where each zone has 128 pages (256 total).
    // Even if each zone individually has fewer free pages than a global reserve
    // of 160 pages (e.g. zone0=128, zone1=128 => global=256), `zone_reserve`
    // must project `160 - 128 = 32` rather than spuriously comparing 128 < 160.
    let pool = PcpBuddyPool::new();
    let z0 = BuddyAllocator::new(PhysAddr::new(0x2000_0000), 128 * PAGE_SIZE).expect("zone0");
    let z1 = BuddyAllocator::new(PhysAddr::new(0x3000_0000), 128 * PAGE_SIZE).expect("zone1");
    let mut zones = [Some(z0), Some(z1)];
    pool.publish_zones(&mut zones);

    // Force a global min watermark of 160 pages (> single-zone capacity 128).
    pool.min_watermark_pages.store(160, Ordering::Release);

    let mut held = Vec::new();
    let (reserves_seen, allocated_count, pt_allocated_at_user_floor) = pool
        .try_with_allocator_with_reserves(4, AllocClass::User, |buddy, reserves| {
            let mut got = 0usize;
            while let Some(frame) = buddy.alloc_pages_with_reserve(0, reserves.user) {
                held.push(frame);
                got += 1;
            }
            // Once user data frames hit the global `min_wm` floor (160), a
            // companion page-table frame at `reserves.kernel` (`min_wm / 2` = 80)
            // still succeeds instead of rolling back a 1-page fault at `min_wm + 1`.
            let pt_frame = buddy.alloc_pages_with_reserve(0, reserves.kernel);
            let pt_ok = pt_frame.is_some();
            if let Some(f) = pt_frame {
                held.push(f);
            }
            (reserves, got, pt_ok)
        })
        .expect("try_with_allocator_with_reserves must acquire lock");

    assert_eq!(reserves_seen.user, 32);
    assert_eq!(reserves_seen.kernel, 0);
    assert_eq!(
        allocated_count, 96,
        "best zone must allocate 128 - 32 = 96 pages down to global floor 160"
    );
    assert!(pt_allocated_at_user_floor);
    assert_eq!(pool.stats().unwrap().free_pages, 159);

    // Releasing frames restores full capacity across both zones.
    pool.free_order0_batch_with(&held, 0, |_| 0, |_| {});
    pool.drain_all_pcp(4);
    assert_eq!(pool.stats().unwrap().free_pages, 256);
}

#[test]
fn nonblocking_2m_huge_drains_pcp_to_satisfy_min_watermark() {
    // 1024 pages = two contiguous 2 MiB blocks. Keep `min_wm = 64`, leave one
    // intact 2 MiB block + 63 pages in buddy (`575 < 512 + 64`) and 1 page in
    // CPU 0's PCP cache (total free = 576 = 512 + 64). Nonblocking huge-page
    // allocation must drain PCP into buddy and succeed instead of spuriously
    // returning `Exhausted`.
    const POOL_PAGES: usize = 1024;
    const MIN_WM: usize = 64;
    let pool = PcpBuddyPool::new();
    let alloc =
        BuddyAllocator::new(PhysAddr::new(0x2000_0000), POOL_PAGES * PAGE_SIZE).expect("buddy");
    pool.publish(alloc);
    pool.min_watermark_pages.store(MIN_WM, Ordering::Release);

    let mut held = Vec::new();
    let to_alloc = HUGE_PAGE_2M_PAGES - MIN_WM + 1; // 449 pages -> buddy_free = 575
    for _ in 0..to_alloc {
        let frame = pool
            .try_alloc_order0_inner(0, 4, |_| {}, false, false, AllocClass::User)
            .expect("order-0 alloc");
        held.push(frame);
    }
    pool.drain_all_pcp(4);
    assert_eq!(
        pool.stats().unwrap().free_pages,
        HUGE_PAGE_2M_PAGES + MIN_WM - 1
    );

    // Park 1 freed page in CPU 0's PCP magazine so global free == 512 + 64
    // while buddy_free remains 512 + 63.
    let cached = held.pop().expect("held frame");
    pool.free_order0_batch_with(&[cached], 0, |_| 0, |_| {});
    assert_eq!(
        pool.stats().unwrap().free_pages,
        HUGE_PAGE_2M_PAGES + MIN_WM
    );

    let huge = pool
        .try_alloc_2m_huge_as_order0_nonblocking_with(4, AllocClass::User, |_| {})
        .expect("nonblocking 2 MiB alloc must drain PCP to satisfy min_watermark");
    assert_eq!(pool.stats().unwrap().free_pages, MIN_WM);

    // Next User 2 MiB allocation must fail closed with `Exhausted`.
    assert!(matches!(
        pool.try_alloc_2m_huge_as_order0_nonblocking_with(4, AllocClass::User, |_| {}),
        Err(AllocError::Exhausted)
    ));

    // Release the 512 order-0 frames of the 2 MiB block plus held order-0 frames.
    let huge_base = huge.start_address().as_u64();
    let mut huge_frames = Vec::with_capacity(HUGE_PAGE_2M_PAGES);
    for i in 0..HUGE_PAGE_2M_PAGES {
        huge_frames.push(PhysFrame::containing_address(PhysAddr::new(
            huge_base + (i * PAGE_SIZE) as u64,
        )));
    }
    pool.free_order0_batch_with(&huge_frames, 0, |_| 0, |_| {});
    pool.free_order0_batch_with(&held, 0, |_| 0, |_| {});
    pool.drain_all_pcp(4);
    assert_eq!(pool.stats().unwrap().free_pages, POOL_PAGES);
}
