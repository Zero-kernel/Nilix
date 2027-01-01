// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

extern crate std;

use super::*;
use crate::traits::VfsMmapBacking;
use drivers::drm_virtio_gpu as drm;
use kernel_core::process::{MmapFileBacking, SharedFilePages};
use kernel_core::SyscallError;
use std::sync::atomic::AtomicBool;
use std::sync::Barrier;

static PROBE_ACTIVE: AtomicBool = AtomicBool::new(false);
static INVALIDATIONS: Mutex<alloc::vec::Vec<(u64, u64)>> = Mutex::new(alloc::vec::Vec::new());

struct InvalidationProbeGuard;

impl InvalidationProbeGuard {
    fn start() -> Self {
        INVALIDATIONS.lock().clear();
        clear_hosted_frames();
        PROBE_ACTIVE.store(true, Ordering::Release);
        Self
    }

    fn take(&self) -> alloc::vec::Vec<(u64, u64)> {
        core::mem::take(&mut *INVALIDATIONS.lock())
    }
}

impl Drop for InvalidationProbeGuard {
    fn drop(&mut self) {
        PROBE_ACTIVE.store(false, Ordering::Release);
        INVALIDATIONS.lock().clear();
        clear_hosted_frames();
    }
}

pub(super) fn record_invalidation(offset: u64, size: u64) {
    if !PROBE_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    // Verify the current thread does not hold `GLOBAL_DRM_DEVICE` without
    // flaking if a sibling thread legitimately holds it across a preemption.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut acquired = false;
    loop {
        if let Some(guard) = drm::GLOBAL_DRM_DEVICE.try_lock() {
            drop(guard);
            acquired = true;
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        acquired,
        "invalidate_drm_dumb_pages invoked while GLOBAL_DRM_DEVICE is held"
    );
    let mut recorded = INVALIDATIONS.lock();
    recorded.try_reserve(1).expect("host test probe allocation");
    recorded.push((offset, size));
}

fn seed_card_pages(first: u64, count: u64, pfn_base: u64, dirty: bool, uptodate: bool) {
    for i in 0..count {
        let index = first + i;
        let pfn = pfn_base + i;
        let page = mm::page_cache::find_or_create_page(
            DRM_CARD_PAGE_CACHE_ID,
            index,
            0,
            |_, _| true,
            |_, _| {},
            || Some(pfn),
        )
        .unwrap();
        if uptodate {
            page.set_state(mm::page_cache::PageState::Uptodate);
        } else {
            page.set_state(mm::page_cache::PageState::Invalid);
        }
        if dirty {
            mm::PAGE_CACHE.mark_dirty(&page);
        }
    }
}

fn new_test_client(owner_id: u64, ino: u64) -> Arc<DrmClientInode> {
    Arc::new(DrmClientInode {
        fs_id: 1,
        ino,
        owner_id,
        opener_tgid: 1,
        is_render_node: false,
        was_master: core::sync::atomic::AtomicBool::new(false),
        universal_planes: core::sync::atomic::AtomicBool::new(false),
        atomic_cap: core::sync::atomic::AtomicBool::new(false),
        events: Arc::new(DrmEventRing::new()),
    })
}

#[test]
fn concurrent_prime_and_gem_or_fb_close_evict_exactly_once() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 42;
    for round in 0..128 {
        let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
        let prime =
            drm::with_drm_device(|dev| dev.export_prime_backing_owned(OWNER, buf.handle).unwrap());
        let offset = prime.mmap_base_offset();
        let inode = DmaBufInode {
            fs_id: 1,
            ino: 1,
            prime: CachedPrime::new(prime),
        };
        let first = offset / mm::PAGE_SIZE as u64;
        let page_count = buf.size / mm::PAGE_SIZE as u64;
        let end = first + page_count;
        // Seed dirty pages plus a clean sentinel just outside the range.
        seed_card_pages(first, page_count, 0x6100, true, true);
        seed_card_pages(end, 1, 0x6200, false, true);

        let fb = (round % 2 == 1).then(|| {
            let id = drm::with_drm_device(|dev| {
                dev.add_fb_owned(OWNER, buf.handle, buf.width, buf.height, buf.pitch, 32)
                    .unwrap()
            });
            assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
            id
        });
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                drop(inode);
            });
            start.wait();
            let range = match fb {
                Some(id) => drm::rm_fb_owned_global(OWNER, id),
                None => drm::destroy_dumb_owned_global(OWNER, buf.handle),
            }
            .unwrap();
            if let Some((off, size)) = range {
                invalidate_drm_dumb_pages(off, size);
            }
        });

        assert_eq!(probe.take(), alloc::vec![(offset, buf.size)]);
        assert!(mm::PAGE_CACHE
            .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, end - 1)
            .is_none());
        assert!(mm::PAGE_CACHE.remove_from_cache(DRM_CARD_PAGE_CACHE_ID, end));
    }
}

fn init_test_cow_zone() {
    mm::memory::init_hosted_cow_refcount_zone_once(0, 0x8000);
}

fn pin_slot_for_test(sfp: &SharedFilePages, slot_idx: usize, page: Arc<mm::PageCacheEntry>) {
    let phys = page.physical_address() as usize;
    kernel_core::fork::PAGE_REF_COUNT
        .acquire_external_shared_pair(phys)
        .unwrap();
    let _ = kernel_core::fork::PAGE_REF_COUNT.release(phys);
    sfp.insert_initial_slot_for_test(slot_idx, page);
}

#[test]
fn card_shared_mapping_pins_backing_across_gem_close_syncs_slots_and_evicts_on_unmap() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    init_test_cow_zone();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 43;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let observer = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let offset = observer.mmap_base_offset();
    let first = offset / mm::PAGE_SIZE as u64;
    let page_count = buf.size / mm::PAGE_SIZE as u64;
    let last = first + page_count - 1;

    seed_card_pages(first, page_count, 0x6300, false, true);

    let client = new_test_client(OWNER, 2);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), true);
    let sfp =
        SharedFilePages::try_new(Arc::clone(&backing), true, first, page_count as usize).unwrap();

    // Populate actual SharedFilePages slots (matching populate_file_shared_pages)
    // so SharedFilePages::drop exercises real slot sync -> slot drain -> pin_set drop.
    let mut phys_addrs = alloc::vec::Vec::new();
    for i in 0..page_count {
        let page = sfp.get_or_load_page(first + i).unwrap();
        let phys = page.physical_address() as usize;
        phys_addrs.push(phys);
        write_hosted_frame(page.pfn(), 0, &[(0x30 + i) as u8; 64])
            .expect("initialize hosted DRM frame");
        mm::PAGE_CACHE.mark_dirty(&page);
        pin_slot_for_test(&sfp, i as usize, page);
        assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys), 1);
    }

    // Closing the GEM handle while `sfp` is live must NOT evict yet.
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    assert!(probe.take().is_empty());

    // Dropping `sfp` while `backing` stays alive must:
    // (1) flush every populated dirty slot into the pinned backing pixels,
    // (2) release every `Arc<PageCacheEntry>` slot BEFORE dropping `pin_set`.
    drop(sfp);
    for phys in phys_addrs {
        assert_eq!(
            kernel_core::fork::PAGE_REF_COUNT.count(phys),
            0,
            "mapping owner refcount must return to 0 after SharedFilePages drop"
        );
    }

    // Verify `SharedFilePages::drop` actually wrote dirty frame pixels back to backing.
    let mut check = [0u8; 64];
    assert_eq!(observer.read_at(0, &mut check), 64);
    assert_eq!(check, [0x30u8; 64]);
    if page_count > 1 {
        assert_eq!(observer.read_at(mm::PAGE_SIZE, &mut check), 64);
        assert_eq!(check, [0x31u8; 64]);
    }

    // Dropping the test observer drops the last ref -> evicts all pages cleanly.
    drop(observer);
    assert_eq!(probe.take(), alloc::vec![(offset, buf.size)]);
    assert!(mm::PAGE_CACHE
        .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, last)
        .is_none());
    drop(backing);
}

struct HeapScaleGuard(usize);

impl HeapScaleGuard {
    fn set(scale: usize) -> Self {
        let prev = mm::heap_admission::admission_scale();
        mm::heap_admission::set_scale_for_host_test(scale);
        Self(prev)
    }
}

impl Drop for HeapScaleGuard {
    fn drop(&mut self) {
        mm::heap_admission::set_scale_for_host_test(self.0);
    }
}

#[test]
fn shared_file_pages_subrange_and_concat_subrange_inherit_only_overlapping_pins() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    // Three simultaneous 128 MiB-stride slot arrays require >= 2 MiB CoreProcess
    // heap admission headroom (4x RAM scale). Restore the prior scale on Drop.
    let _scale = HeapScaleGuard::set(4);
    init_test_cow_zone();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 46;

    let buf_b = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let buf_a = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let buf_c = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let off_b = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf_b.handle).unwrap());
    let off_a = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf_a.handle).unwrap());
    let off_c = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf_c.handle).unwrap());
    let page_b = off_b / mm::PAGE_SIZE as u64;
    let page_a = off_a / mm::PAGE_SIZE as u64;
    let page_c = off_c / mm::PAGE_SIZE as u64;

    seed_card_pages(page_b, 1, 0x6400, false, true);
    seed_card_pages(page_a, 1, 0x6401, false, true);
    seed_card_pages(page_c, 1, 0x6402, false, true);

    let client = new_test_client(OWNER, 4);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), true);

    // Build an initial SharedFilePages spanning `[page_b, page_a]` pinning buffer B
    // at slot 0 and buffer A at the final slot, plus a contiguous tail spanning
    // `[page_a + 1, page_c]` pinning buffer C at its final slot.
    let span_ba = (page_a - page_b + 1) as usize;
    let sfp_ba = SharedFilePages::try_new(Arc::clone(&backing), true, page_b, span_ba).unwrap();
    let pb = sfp_ba.get_or_load_page(page_b).unwrap();
    let phys_b = pb.physical_address() as usize;
    pin_slot_for_test(&sfp_ba, 0, pb);
    let pa = sfp_ba.get_or_load_page(page_a).unwrap();
    let phys_a = pa.physical_address() as usize;
    pin_slot_for_test(&sfp_ba, span_ba - 1, pa);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_b), 1);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 1);

    let tail_base = page_a + 1;
    let span_tail = (page_c - tail_base + 1) as usize;
    let sfp_c = SharedFilePages::try_new(Arc::clone(&backing), true, tail_base, span_tail).unwrap();
    let pc = sfp_c.get_or_load_page(page_c).unwrap();
    let phys_c = pc.physical_address() as usize;
    pin_slot_for_test(&sfp_c, span_tail - 1, pc);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_c), 1);

    // Truncated prefix or noncontiguous tail must be rejected with EINVAL.
    assert_eq!(
        sfp_ba.try_concat_subrange(page_a, 2, &sfp_c).err(),
        Some(SyscallError::EINVAL)
    );
    assert_eq!(
        sfp_ba.try_concat_subrange(page_b, 1, &sfp_c).err(),
        Some(SyscallError::EINVAL)
    );

    // Clone only buffer A's 1-page subrange via real `try_clone_subrange`.
    let shrunk_a = sfp_ba.try_clone_subrange(page_a, 1).unwrap();
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 2);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_b), 1);
    // Concatenate only buffer A's 1-page suffix with the contiguous tail covering buffer C.
    let regrown_ac = sfp_ba.try_concat_subrange(page_a, 1, &sfp_c).unwrap();
    assert_eq!(regrown_ac.page_count_for_test(), 1 + span_tail);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 3);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_c), 2);

    // Close all three GEM handles and drop the original full mapping + tail.
    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf_a.handle),
        Ok(None)
    );
    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf_b.handle),
        Ok(None)
    );
    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf_c.handle),
        Ok(None)
    );
    drop(sfp_ba);
    drop(sfp_c);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_b), 0);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 2);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_c), 1);

    // Buffer B was excluded from both `shrunk_a` and `regrown_ac` -> must evict now.
    assert_eq!(probe.take(), alloc::vec![(off_b, buf_b.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_b)
        .is_none());
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_a)
        .is_some());
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_c)
        .is_some());

    // Dropping `regrown_ac` releases buffer C while `shrunk_a` still pins buffer A.
    drop(regrown_ac);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_c), 0);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 1);
    assert_eq!(probe.take(), alloc::vec![(off_c, buf_c.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_c)
        .is_none());

    // Dropping `shrunk_a` releases buffer A cleanly.
    drop(shrunk_a);
    assert_eq!(kernel_core::fork::PAGE_REF_COUNT.count(phys_a), 0);
    assert_eq!(probe.take(), alloc::vec![(off_a, buf_a.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_a)
        .is_none());
}

#[test]
fn drm_backings_disallow_ro_demand_paging() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    const OWNER: u64 = 47;

    let client = new_test_client(OWNER, 5);
    let card_backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), false);
    assert!(
        !card_backing.allows_ro_demand_paging(),
        "DRM card mappings must not bypass SharedFilePages on >2 MiB RO mappings"
    );

    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let prime =
        drm::with_drm_device(|dev| dev.export_prime_backing_owned(OWNER, buf.handle).unwrap());
    let dmabuf = Arc::new(DmaBufInode {
        fs_id: 1,
        ino: 6,
        prime: CachedPrime::new(prime),
    });
    let dmabuf_backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(dmabuf, DevFs::new(), false);
    assert!(
        !dmabuf_backing.allows_ro_demand_paging(),
        "PRIME dma-buf mappings must not bypass SharedFilePages on >2 MiB RO mappings"
    );

    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(dmabuf_backing);
}

#[test]
fn flush_helpers_skip_non_uptodate_pages_preserve_pixels_and_clear_uptodate_dirty() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let _probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 44;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let prime = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let first = prime.mmap_base_offset() / mm::PAGE_SIZE as u64;
    let second = first + 1;

    // Initialize valid backing pixels on page 0 and page 1.
    assert_eq!(prime.write_at(0, &[0x11u8; 64]), 64);
    assert_eq!(prime.write_at(mm::PAGE_SIZE, &[0x22u8; 64]), 64);

    // Seed page 0 as non-uptodate (Invalid) with garbage frame bytes, and
    // page 1 as Uptodate with new mapped pixel bytes, both marked dirty.
    seed_card_pages(first, 1, 0x6500, true, false);
    seed_card_pages(second, 1, 0x6501, true, true);
    write_hosted_frame(0x6500, 0, &[0xEEu8; 64]).expect("initialize hosted DRM frame");
    write_hosted_frame(0x6501, 0, &[0x77u8; 64]).expect("initialize hosted DRM frame");

    // Flush via PRIME helper: page 0 must NOT overwrite backing pixels (0x11)
    // and remains dirty; page 1 flushes 0x77 to backing and clears dirty.
    flush_drm_prime_pages(&prime);
    let mut page0_backing = [0u8; 64];
    let mut page1_backing = [0u8; 64];
    assert_eq!(prime.read_at(0, &mut page0_backing), 64);
    assert_eq!(prime.read_at(mm::PAGE_SIZE, &mut page1_backing), 64);
    assert_eq!(page0_backing, [0x11u8; 64]);
    assert_eq!(page1_backing, [0x77u8; 64]);

    let p0 = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, first)
        .unwrap();
    let p1 = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, second)
        .unwrap();
    assert!(p0.is_dirty());
    assert!(!p1.is_dirty());

    // Generation-checked clearing preserves newer concurrent dirty marks.
    mm::PAGE_CACHE.mark_dirty(&p1);
    let stale_gen = p1.dirty_generation().unwrap();
    mm::PAGE_CACHE.mark_dirty(&p1);
    assert!(!mm::PAGE_CACHE.clear_dirty_if_gen(&p1, stale_gen));
    assert!(p1.is_dirty());

    // Update page 1 frame pixels to 0x88 and verify flush_drm_dumb_pages flushes
    // page 1 while still leaving page 0 backing pixels (0x11) untouched.
    write_hosted_frame(0x6501, 0, &[0x88u8; 64]).expect("initialize hosted DRM frame");
    drop(p0);
    drop(p1);
    flush_drm_dumb_pages(OWNER, prime.mmap_base_offset(), buf.size);

    assert_eq!(prime.read_at(0, &mut page0_backing), 64);
    assert_eq!(prime.read_at(mm::PAGE_SIZE, &mut page1_backing), 64);
    assert_eq!(page0_backing, [0x11u8; 64]);
    assert_eq!(page1_backing, [0x88u8; 64]);

    let p0 = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, first)
        .unwrap();
    let p1 = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, second)
        .unwrap();
    assert!(p0.is_dirty());
    assert!(!p1.is_dirty());
    drop(p0);
    drop(p1);

    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(prime);
    assert!(mm::PAGE_CACHE
        .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, second)
        .is_none());
}

#[test]
fn card_direct_io_keeps_backing_and_cache_frame_coherent() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 48;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let observer = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let offset = observer.mmap_base_offset();
    let page_index = offset / mm::PAGE_SIZE as u64;
    seed_card_pages(page_index, 1, 0x6600, false, true);

    let client = new_test_client(OWNER, 7);
    let payload = [0xABu8; 64];
    assert_eq!(client.write_at(offset, &payload).unwrap(), payload.len());

    // Verify BOTH backing pixels AND cached page frame received `payload`.
    let mut backing_bytes = [0u8; 64];
    let mut frame_bytes = [0u8; 64];
    assert_eq!(observer.read_at(0, &mut backing_bytes), 64);
    read_hosted_frame(0x6600, 0, &mut frame_bytes);
    assert_eq!(backing_bytes, payload);
    assert_eq!(frame_bytes, payload);

    // Simulate a live MAP_SHARED write directly into the cached frame and verify
    // `read_at` overlays the newer cached frame bytes over older backing pixels.
    let mapped_write = [0xCDu8; 64];
    write_hosted_frame(0x6600, 0, &mapped_write).expect("initialize hosted DRM frame");
    let mut readback = [0u8; 64];
    assert_eq!(
        client.read_at(offset, &mut readback).unwrap(),
        readback.len()
    );
    assert_eq!(readback, mapped_write);

    // Final close evicts cached page cleanly with no lingering ref from direct I/O.
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(observer);
    assert_eq!(probe.take(), alloc::vec![(offset, buf.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
}

#[test]
fn prime_read_only_device_mappings_keep_their_grant_across_close_and_mprotect() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let probe = InvalidationProbeGuard::start();
    const EXPORTER: u64 = 57;
    const OWNER: u64 = 58;

    let buf = drm::create_dumb_owned_global(EXPORTER, 64, 16, 32).unwrap();
    let writer = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(EXPORTER, buf.handle)
            .unwrap()
    }));
    let ro = writer.clone().into_read_only();
    let handle = drm::with_drm_device(|dev| dev.import_prime_backing_owned(OWNER, &ro).unwrap());
    let offset = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, handle).unwrap());
    let index = offset / mm::PAGE_SIZE as u64;
    let cache_offset = writer.mmap_base_offset();
    let cache_index = cache_offset / mm::PAGE_SIZE as u64;
    assert_ne!(index, cache_index);
    let client = new_test_client(OWNER, 16);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client.clone(), DevFs::new(), true);

    // An O_RDWR card fd cannot turn this offset into a writable mapping.
    let denied = SharedFilePages::try_new(backing.clone(), true, index, 1).unwrap();
    assert_eq!(
        denied.get_or_load_page(index).err(),
        Some(SyscallError::EACCES)
    );
    assert!(!mm::PAGE_CACHE.contains_page(DRM_CARD_PAGE_CACHE_ID, cache_index));
    let reservation = SharedFilePages::try_new_pinned_reservation(backing.clone(), index, 1)
        .unwrap()
        .unwrap();
    seed_card_pages(cache_index, 1, 0x6E00, false, true);
    let mapped = SharedFilePages::try_new(backing.clone(), false, index, 1).unwrap();
    let page = mapped.get_or_load_page(index).unwrap();
    write_drm_prime_coherent(&writer, 0, &[0x45]).unwrap();
    assert_eq!(client.write_at(offset, &[0x99]), Err(FsError::PermDenied));
    let mut pixel = [0];
    drm_copy_from_page_frame(&page, 0, &mut pixel);
    assert_eq!(pixel, [0x45]);
    // Mixed grants on the same device fd share the physical page, but a
    // writable grant must never change the permissions of the RO offset.
    let rw_handle =
        drm::with_drm_device(|dev| dev.import_prime_backing_owned(OWNER, &writer).unwrap());
    let rw = SharedFilePages::try_new(backing.clone(), true, cache_index, 1).unwrap();
    assert!(Arc::ptr_eq(
        &page,
        &rw.get_or_load_page(cache_index).unwrap()
    ));
    assert_eq!(
        denied.get_or_load_page(index).err(),
        Some(SyscallError::EACCES)
    );
    drop(denied);
    assert_eq!(client.write_at(offset, &[0x99]), Err(FsError::PermDenied));
    assert_eq!(client.read_at(offset, &mut pixel), Ok(1));
    assert_eq!(pixel, [0x45]);

    // PROT_NONE can cover both offsets. A split must retain just the
    // permissions of the subrange, even though both pins share one backing.
    let span = (index - cache_index + 1) as usize;
    let both = SharedFilePages::try_new_pinned_reservation(backing.clone(), cache_index, span)
        .unwrap()
        .unwrap();
    assert_eq!(both.try_mark_writable(), Err(SyscallError::EACCES));
    let writable = both.try_clone_subrange(cache_index, 1).unwrap();
    assert_eq!(writable.try_mark_writable(), Ok(true));
    writable.rollback_writable();
    let reader = both.try_clone_subrange(index, 1).unwrap();
    assert_eq!(reader.try_mark_writable(), Err(SyscallError::EACCES));
    drop((both, writable, reader));

    write_hosted_frame(page.pfn(), 0, &[0x62]).unwrap();
    flush_drm_dumb_pages(OWNER, offset, buf.size);
    assert_eq!(writer.read_at(0, &mut pixel), 1);
    assert_eq!(pixel, [0x62]);
    drop(page);
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, handle), Ok(None));
    for pins in [&mapped, &reservation] {
        assert_eq!(pins.try_mark_writable(), Err(SyscallError::EACCES));
        assert!(!pins.is_writable());
        assert!(!pins.has_pending_writable_upgrade());
        let upgraded = SharedFilePages::try_new(backing.clone(), true, index, 1).unwrap();
        assert_eq!(
            upgraded.inherit_pins_from(pins, index, index + 1),
            Err(SyscallError::EACCES)
        );
    }
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, rw_handle), Ok(None));
    assert_eq!(
        drm::destroy_dumb_owned_global(EXPORTER, buf.handle),
        Ok(None)
    );
    drop(rw);
    drop(ro);
    drop(writer);
    drop(mapped);
    drop(reservation);
    assert_eq!(probe.take(), alloc::vec![(cache_offset, buf.size)]);
}

#[test]
fn card_mmap_rejects_unowned_or_closed_offset_without_seeding_cache() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    const OWNER: u64 = 45;
    const OTHER_OWNER: u64 = 450;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let offset = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf.handle).unwrap());
    let page_index = offset / mm::PAGE_SIZE as u64;
    let client = new_test_client(OWNER, 3);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), true);
    let sfp = SharedFilePages::try_new(Arc::clone(&backing), true, page_index, 1).unwrap();

    // A second client that does not own `buf` must be rejected while `buf` is live
    // without seeding any page-cache entry.
    let other_client = new_test_client(OTHER_OWNER, 30);
    let other_backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(other_client.clone(), DevFs::new(), true);
    let other_sfp =
        SharedFilePages::try_new(Arc::clone(&other_backing), true, page_index, 1).unwrap();
    assert_eq!(
        other_sfp.get_or_load_page(page_index).err(),
        Some(SyscallError::EACCES)
    );
    let mut probe_buf = [0u8; 16];
    assert_eq!(
        other_client.read_at(offset, &mut probe_buf),
        Err(FsError::PermDenied)
    );
    assert_eq!(
        other_client.write_at(offset, &probe_buf),
        Err(FsError::PermDenied)
    );
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
    drop(other_sfp);

    // Destroy handle before any page was ever faulted — exact final eviction range returned.
    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf.handle),
        Ok(Some((offset, buf.size)))
    );
    invalidate_drm_dumb_pages(offset, buf.size);

    assert_eq!(
        sfp.get_or_load_page(page_index).err(),
        Some(SyscallError::EACCES)
    );
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
}

#[test]
fn concurrent_cross_page_direct_io_is_not_torn() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let _probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 49;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let prime_a = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let prime_b = prime_a.clone_ref();
    let offset = prime_a.mmap_base_offset();
    let first = offset / mm::PAGE_SIZE as u64;
    let cross_rel = (mm::PAGE_SIZE - 1) as u64;
    let cross_abs = offset + cross_rel;

    let client_a = new_test_client(OWNER, 8);
    let dmabuf_b = Arc::new(DmaBufInode {
        fs_id: 1,
        ino: 9,
        prime: prime_b,
    });

    // Test both uncached (pass 0) and cached (pass 1) cross-page concurrent writes.
    for cached in [false, true] {
        if cached {
            seed_card_pages(first, 2, 0x6700, false, true);
        }
        assert_eq!(client_a.write_at(cross_abs, &[0xAA, 0xAA]).unwrap(), 2);
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                for _ in 0..256 {
                    assert_eq!(client_a.write_at(cross_abs, &[0xAA, 0xAA]).unwrap(), 2);
                    let mut out = [0u8; 2];
                    assert_eq!(client_a.read_at(cross_abs, &mut out).unwrap(), 2);
                    assert!(
                        out == [0xAA, 0xAA] || out == [0xBB, 0xBB],
                        "torn cross-page read observed (cached={cached}): {out:?}"
                    );
                }
            });
            start.wait();
            for _ in 0..256 {
                assert_eq!(dmabuf_b.write_at(cross_rel, &[0xBB, 0xBB]).unwrap(), 2);
                let mut out = [0u8; 2];
                assert_eq!(dmabuf_b.read_at(cross_rel, &mut out).unwrap(), 2);
                assert!(
                    out == [0xAA, 0xAA] || out == [0xBB, 0xBB],
                    "torn cross-page read observed (cached={cached}): {out:?}"
                );
            }
        });
    }

    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(dmabuf_b);
    drop(prime_a);
    assert!(mm::PAGE_CACHE
        .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, first + 1)
        .is_none());
}

#[test]
fn prot_none_reservation_pins_prime_across_gem_close() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    mm::memory::init_hosted_cow_refcount_zone_once(0, 0x8000);
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 50;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let offset = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf.handle).unwrap());
    let first = offset / mm::PAGE_SIZE as u64;
    let client = new_test_client(OWNER, 10);
    let client_inode: Arc<dyn Inode> = client.clone();
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client_inode, DevFs::new(), true);

    // Seed bytes on page `first + 1` via the GEM handle before taking a PROT_NONE reservation.
    let second_page_off = offset + mm::PAGE_SIZE as u64;
    assert_eq!(client.write_at(second_page_off, &[0x5A, 0xA5]).unwrap(), 2);

    let reserved = SharedFilePages::try_new_pinned_reservation(Arc::clone(&backing), first, 2)
        .unwrap()
        .expect("DRM client backing must produce a pinned PROT_NONE reservation");
    assert!(reserved.has_pin_set());
    assert!(!reserved.covers_eof_range(offset, 2 * mm::PAGE_SIZE, u64::MAX));

    // Close the GEM handle while only the PROT_NONE reservation exists.
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    assert!(
        probe.take().is_empty(),
        "PROT_NONE reservation must keep PRIME backing alive across GEM close"
    );

    // Splitting a pin-only PROT_NONE reservation must inherit the pin for the
    // surviving subrange (`first + 1`) and still load its bytes cleanly after GEM close.
    let split = reserved.try_clone_subrange(first + 1, 1).unwrap();
    drop(reserved);
    assert!(probe.take().is_empty());

    seed_card_pages(first + 1, 1, 0x6800, false, false);
    let page = split.get_or_load_page(first + 1).unwrap();
    let mut bytes = [0u8; 2];
    drm_copy_from_page_frame(&page, 0, &mut bytes);
    assert_eq!(bytes, [0x5A, 0xA5]);
    drop(page);
    drop(split);

    assert_eq!(probe.take().as_slice(), &[(offset, buf.size)]);
    assert!(mm::PAGE_CACHE
        .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, first + 1)
        .is_none());
}

#[test]
fn provisional_writable_upgrade_blocks_subrange_clone() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    mm::memory::init_hosted_cow_refcount_zone_once(0, 0x8000);
    let _probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 51;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let offset = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf.handle).unwrap());
    let first = offset / mm::PAGE_SIZE as u64;
    let client = new_test_client(OWNER, 11);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), true);

    let sfp = SharedFilePages::try_new(Arc::clone(&backing), false, first, 2).unwrap();
    assert!(!sfp.is_writable());
    assert!(!sfp.has_pending_writable_upgrade());

    // Simulate an in-flight mprotect provisional writable upgrade.
    assert!(sfp.try_mark_writable().unwrap());
    assert!(sfp.has_pending_writable_upgrade());
    assert_eq!(
        sfp.try_clone_subrange(first, 1).err(),
        Some(SyscallError::EAGAIN),
        "subrange clone must refuse cloning a provisional writable state"
    );

    // After rollback, subrange cloning succeeds and stays read-only.
    sfp.rollback_writable();
    assert!(!sfp.has_pending_writable_upgrade());
    let cloned = sfp.try_clone_subrange(first, 1).unwrap();
    assert!(!cloned.is_writable());
    drop(cloned);
    drop(sfp);

    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf.handle),
        Ok(Some((offset, buf.size)))
    );
    invalidate_drm_dumb_pages(offset, buf.size);
}

#[test]
fn final_invalidation_retires_page_immediately_and_releases_slot_after_external_arc_drops() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 52;

    let baseline_slots = mm::PAGE_CACHE.allocated_slots();
    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let prime = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let offset = prime.mmap_base_offset();
    let first = offset / mm::PAGE_SIZE as u64;
    let page_count = buf.size / mm::PAGE_SIZE as u64;
    seed_card_pages(first, page_count, 0x6900, true, true);
    assert_eq!(
        mm::PAGE_CACHE.allocated_slots(),
        baseline_slots + page_count
    );

    // Hold an independent external Arc across final close (modeling transient
    // cache visitors such as `reparent_cgroup` or an in-flight shrinker).
    let external_ref = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, first)
        .expect("seeded DRM page must be indexed");

    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(prime);

    // Invalidation runs exactly once and immediately unindexes every page so
    // stale entries can never remain resident in `PAGE_CACHE`.
    assert_eq!(probe.take(), alloc::vec![(offset, buf.size)]);
    assert!(!mm::PAGE_CACHE.contains_page(DRM_CARD_PAGE_CACHE_ID, first));
    assert!(mm::PAGE_CACHE
        .next_inode_page(DRM_CARD_PAGE_CACHE_ID, first, first + page_count - 1)
        .is_none());
    assert!(!external_ref.is_dirty());

    // Hard metadata slot invariant: the retired entry with a live external Arc
    // still accounts for its slot until the external Arc drops.
    assert_eq!(mm::PAGE_CACHE.allocated_slots(), baseline_slots + 1);

    drop(external_ref);
    assert_eq!(mm::PAGE_CACHE.allocated_slots(), baseline_slots);
}

#[test]
fn drm_mapping_metadata_heap_admission_returns_to_baseline() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    init_test_cow_zone();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 53;

    // 64x32x32 = 8 KiB = 2 contiguous pages (`page_a` and `page_a + 1`) so
    // realistic subrange/concat metadata fits within the 1x CoreProcess budget.
    let buf_a = drm::create_dumb_owned_global(OWNER, 64, 32, 32).unwrap();
    let off_a = drm::with_drm_device(|dev| dev.map_dumb_offset_owned(OWNER, buf_a.handle).unwrap());
    let page_a = off_a / mm::PAGE_SIZE as u64;
    seed_card_pages(page_a, 2, 0x6A00, false, true);

    let client = new_test_client(OWNER, 12);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client, DevFs::new(), true);

    let dev_before = mm::heap_admission::class_snapshot(mm::HeapClass::Device);
    let core_before = mm::heap_admission::class_snapshot(mm::HeapClass::CoreProcess);

    // Retain a Weak handle across final strong drop to verify that:
    // 1. Slot-vector (`pages`) and DRM `Device` pin charges drop immediately on final strong drop,
    // 2. The outer `ArcInner<SharedFilePages>` `CoreProcess` charge stays live while `Weak` lives,
    // 3. Dropping the final `Weak` returns `CoreProcess` committed/reserved bytes to exact baseline.
    let weak_a;
    let core_with_slots;
    {
        let sfp_a = SharedFilePages::try_new(Arc::clone(&backing), true, page_a, 1).unwrap();
        let pa = sfp_a.get_or_load_page(page_a).unwrap();
        pin_slot_for_test(&sfp_a, 0, pa);

        let sfp_b = SharedFilePages::try_new(Arc::clone(&backing), true, page_a + 1, 1).unwrap();
        let pb = sfp_b.get_or_load_page(page_a + 1).unwrap();
        pin_slot_for_test(&sfp_b, 0, pb);

        let cloned = sfp_a.try_clone_subrange(page_a, 1).unwrap();
        let concat = sfp_a.try_concat_subrange(page_a, 1, &sfp_b).unwrap();
        // Failed concat and oversized CoreProcess admission refusal must both
        // fail cleanly and roll back all temporary reservations.
        assert_eq!(
            sfp_a.try_concat_subrange(page_a, 2, &sfp_b).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            SharedFilePages::try_new(Arc::clone(&backing), true, page_a, 128 * 1024).err(),
            Some(SyscallError::ENOMEM)
        );

        let dev_live = mm::heap_admission::class_snapshot(mm::HeapClass::Device);
        let core_live = mm::heap_admission::class_snapshot(mm::HeapClass::CoreProcess);
        assert!(
            dev_live.committed_bytes > dev_before.committed_bytes,
            "DRM pin-set metadata must be whole-heap admitted under HeapClass::Device"
        );
        assert!(
            core_live.committed_bytes > core_before.committed_bytes,
            "SharedFilePages metadata must be whole-heap admitted under HeapClass::CoreProcess"
        );
        assert_eq!(dev_live.reserved_bytes, dev_before.reserved_bytes);
        assert_eq!(core_live.reserved_bytes, core_before.reserved_bytes);

        drop(concat);
        drop(cloned);
        drop(sfp_b);

        // Snapshot `CoreProcess` while only `sfp_a` (with its slot vector) is live,
        // downgrade to `weak_a`, then drop the final strong `sfp_a`.
        core_with_slots = mm::heap_admission::class_snapshot(mm::HeapClass::CoreProcess);
        weak_a = Arc::downgrade(&sfp_a);
        drop(sfp_a);
    }

    let dev_after_strong = mm::heap_admission::class_snapshot(mm::HeapClass::Device);
    let core_with_weak_only = mm::heap_admission::class_snapshot(mm::HeapClass::CoreProcess);
    assert_eq!(dev_after_strong.committed_bytes, dev_before.committed_bytes);
    assert_eq!(dev_after_strong.reserved_bytes, dev_before.reserved_bytes);
    assert!(
        core_with_weak_only.committed_bytes < core_with_slots.committed_bytes,
        "slot-vector CoreProcess charge must be released immediately on final strong drop"
    );
    assert!(
        core_with_weak_only.committed_bytes > core_before.committed_bytes,
        "outer ArcInner<SharedFilePages> CoreProcess charge must remain live while Weak exists"
    );
    assert_eq!(
        core_with_weak_only.reserved_bytes,
        core_before.reserved_bytes
    );

    drop(weak_a);

    let dev_after = mm::heap_admission::class_snapshot(mm::HeapClass::Device);
    let core_after = mm::heap_admission::class_snapshot(mm::HeapClass::CoreProcess);
    assert_eq!(dev_after.committed_bytes, dev_before.committed_bytes);
    assert_eq!(dev_after.reserved_bytes, dev_before.reserved_bytes);
    assert_eq!(core_after.committed_bytes, core_before.committed_bytes);
    assert_eq!(core_after.reserved_bytes, core_before.reserved_bytes);

    assert_eq!(
        drm::destroy_dumb_owned_global(OWNER, buf_a.handle),
        Ok(Some((off_a, buf_a.size)))
    );
    invalidate_drm_dumb_pages(off_a, buf_a.size);
    assert_eq!(probe.take(), alloc::vec![(off_a, buf_a.size)]);
}

#[test]
fn coherent_drm_io_and_load_preserve_explicit_page_pin_count() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let _probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 54;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let prime = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let offset = prime.mmap_base_offset();
    let page_index = offset / mm::PAGE_SIZE as u64;
    seed_card_pages(page_index, 1, 0x6B00, false, true);

    let pinned = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .unwrap();
    assert_eq!(pinned.refcount(), 0);
    pinned.get();
    assert_eq!(pinned.refcount(), 1);

    let client = new_test_client(OWNER, 13);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client.clone(), DevFs::new(), true);
    let sfp = SharedFilePages::try_new(Arc::clone(&backing), true, page_index, 1).unwrap();

    let payload = [0x42u8; 32];
    assert_eq!(client.write_at(offset, &payload).unwrap(), payload.len());
    assert_eq!(pinned.refcount(), 1);

    let mut out = [0u8; 32];
    assert_eq!(client.read_at(offset, &mut out).unwrap(), out.len());
    assert_eq!(out, payload);
    assert_eq!(pinned.refcount(), 1);

    let loaded = sfp.get_or_load_page(page_index).unwrap();
    assert!(Arc::ptr_eq(&loaded, &pinned));
    assert_eq!(pinned.refcount(), 1);

    drop(loaded);
    drop(sfp);
    pinned.put();
    assert_eq!(pinned.refcount(), 0);
    drop(pinned);

    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(prime);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
}

#[test]
fn hosted_shared_file_pages_zero_range_zeroes_frame_and_backing() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    init_test_cow_zone();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 55;

    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let observer = CachedPrime::new(drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle).unwrap()
    }));
    let offset = observer.mmap_base_offset();
    let page_index = offset / mm::PAGE_SIZE as u64;
    seed_card_pages(page_index, 1, 0x6C00, false, true);

    assert_eq!(observer.write_at(0, &[0x5Au8; 64]), 64);
    write_hosted_frame(0x6C00, 0, &[0xA5u8; 64]).expect("initialize hosted DRM frame");

    let client = new_test_client(OWNER, 14);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client.clone(), DevFs::new(), true);
    let sfp = SharedFilePages::try_new(Arc::clone(&backing), true, page_index, 1).unwrap();
    let page = sfp.get_or_load_page(page_index).unwrap();
    pin_slot_for_test(&sfp, 0, page);

    sfp.zero_range(page_index, page_index + 1).unwrap();

    let mut backing_bytes = [0xFFu8; 64];
    let mut coherent_bytes = [0xFFu8; 64];
    assert_eq!(observer.read_at(0, &mut backing_bytes), 64);
    assert_eq!(client.read_at(offset, &mut coherent_bytes).unwrap(), 64);
    assert_eq!(backing_bytes, [0u8; 64]);
    assert_eq!(coherent_bytes, [0u8; 64]);

    drop(sfp);
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    drop(observer);
    assert_eq!(probe.take(), alloc::vec![(offset, buf.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
}

#[test]
fn drm_final_pin_survives_preflight_uffd_eviction_refusal() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    init_test_cow_zone();
    let probe = InvalidationProbeGuard::start();
    const OWNER: u64 = 56;

    // Construct a live DRM mapping holding the FINAL PRIME pin alongside a
    // UFFD-registered anonymous range in the same `MmState` (modeling both a
    // mixed multi-VMA `munmap` and an `MREMAP_FIXED` move onto a DRM
    // destination). Preflight UFFD preparation must fail closed with EAGAIN /
    // ENOMEM BEFORE touching the DRM VMA, its final pin, or page-cache pages.
    let buf = drm::create_dumb_owned_global(OWNER, 64, 16, 32).unwrap();
    let prime_offset = drm::with_drm_device(|dev| {
        dev.export_prime_backing_owned(OWNER, buf.handle)
            .unwrap()
            .mmap_base_offset()
    });
    let page_index = prime_offset / mm::PAGE_SIZE as u64;
    let pfn = 0x6D00u64;
    seed_card_pages(page_index, 1, pfn, false, true);
    write_hosted_frame(pfn, 0, &[0x3Cu8; 64]).expect("initialize hosted DRM frame");

    let client = new_test_client(OWNER, 15);
    let backing: Arc<dyn MmapFileBacking> =
        VfsMmapBacking::new_for_test(client.clone(), DevFs::new(), true);
    let sfp = SharedFilePages::try_new(Arc::clone(&backing), true, page_index, 1).unwrap();
    let page = sfp.get_or_load_page(page_index).unwrap();
    pin_slot_for_test(&sfp, 0, page);
    // Destroy the dumb handle so the mapping (`sfp`) holds the FINAL PRIME pin.
    assert_eq!(drm::destroy_dumb_owned_global(OWNER, buf.handle), Ok(None));
    assert!(probe.take().is_empty());

    let mm_arc = Arc::new(kernel_core::process::MmLock::new(
        kernel_core::process::MmState::new(0x1000_0000),
    ));
    let uffd = kernel_core::userfaultfd::UserfaultfdState::try_new(
        201,
        1,
        alloc::sync::Weak::new(),
        0,
        true,
    )
    .expect("alloc uffd");

    // Install the DRM mapping (holding the FINAL PRIME pin) AND an adjacent
    // private anonymous VMA directly into `MmState` so the test exercises real
    // `MmState` VMA/file_region ownership alongside UFFD preflight.
    {
        let mut mm = mm_arc.lock();
        let drm_entry = kernel_core::syscall::MmapEntry::shared_file_rw_for_test(mm::PAGE_SIZE);
        assert!(drm_entry.is_shared() && drm_entry.is_file());
        mm.mmap_regions
            .try_insert(0x1000_0000, drm_entry)
            .expect("insert DRM VMA");
        mm.file_regions
            .try_insert(
                0x1000_0000,
                kernel_core::process::FileMmapRegion::new(
                    Arc::clone(&backing),
                    prime_offset,
                    mm::PAGE_SIZE,
                    true,
                    prime_offset.saturating_add(mm::PAGE_SIZE as u64),
                    Some(sfp),
                    false,
                ),
            )
            .expect("insert DRM file_region");
        mm.mmap_regions
            .try_insert(
                0x2000_0000,
                kernel_core::syscall::MmapEntry::from_len_flags(
                    2 * mm::PAGE_SIZE,
                    kernel_core::syscall::MMAP_REGION_FLAG_PROT_READ
                        | kernel_core::syscall::MMAP_REGION_FLAG_PROT_WRITE,
                ),
            )
            .expect("insert anon VMA");
    }

    // 0. Initially-empty `uffd_ranges` multi-step transaction (`MREMAP_FIXED` /
    // multi-VMA `munmap`) arms `try_arm_uffd_register_inhibit`, keeping
    // `has_uffd_inhibit() == true` across unlocked steps so no concurrent
    // `UFFDIO_REGISTER` can sneak in between sub-VMAs.
    {
        let empty_guard = {
            let mut mm = mm_arc.lock();
            assert!(mm
                .try_prepare_remove_uffd_ranges(
                    &[],
                    &[(0x1000_0000, 0x1000_1000), (0x2000_0000, 0x2000_2000)]
                )
                .expect("empty preflight")
                .is_none());
            mm.try_arm_uffd_register_inhibit(&mm_arc)
                .expect("arm empty inhibit guard")
        };
        assert!(empty_guard.is_armed());
        assert!(mm_arc.lock().has_uffd_inhibit());
        drop(empty_guard);
        assert!(!mm_arc.lock().has_uffd_inhibit());
    }

    {
        let mut mm = mm_arc.lock();
        mm.uffd_ranges
            .try_push(kernel_core::userfaultfd::MmUffdRange {
                start: 0x2000_0000,
                end: 0x2000_2000,
                mode: 1,
                reg_seq: 1,
                uffd: Arc::clone(&uffd),
            })
            .expect("register anon uffd range");
    }

    // 1. Active `UffdEvictGuard` on `[0x2000_0000, 0x2000_2000)` causes a
    // competing preflight (DRM `[0x1000_0000, 0x1000_1000)` + UFFD
    // `[0x2000_0000, 0x2000_2000)`) to fail closed with `EAGAIN` before
    // removing the DRM VMA or its `FileMmapRegion`.
    let active_guard = {
        let mut mm = mm_arc.lock();
        let prep = mm
            .try_prepare_remove_uffd_ranges(&[], &[(0x2000_0000, 0x2000_2000)])
            .expect("prepare active eviction")
            .expect("overlap expected");
        let (_fr, _fw, _lw, _lr, guard) = mm.commit_prepared_uffd_removal(prep, &mm_arc);
        guard
    };
    {
        let mut mm = mm_arc.lock();
        assert_eq!(
            mm.try_prepare_remove_uffd_ranges(
                &[],
                &[(0x1000_0000, 0x1000_1000), (0x2000_0000, 0x2000_2000)]
            )
            .err(),
            Some(kernel_core::syscall::SyscallError::EAGAIN)
        );
        assert!(mm.mmap_regions.get(&0x1000_0000).is_some());
        assert!(mm.file_regions.get(&0x1000_0000).is_some());
    }
    drop(active_guard);

    // 2. Admission refusal (`ENOMEM`) during preflight likewise preserves the
    // UFFD registration, the DRM VMA/file_region, and the final PRIME pin.
    let oversized: alloc::vec::Vec<(usize, usize)> = (0..32_768usize)
        .map(|i| {
            if i == 0 {
                (0x1000_0000, 0x1000_1000)
            } else {
                (0x2000_0000, 0x2000_1000)
            }
        })
        .collect();
    {
        let mut mm = mm_arc.lock();
        assert_eq!(
            mm.try_prepare_remove_uffd_ranges(&[], &oversized).err(),
            Some(kernel_core::syscall::SyscallError::ENOMEM)
        );
        assert_eq!(mm.uffd_ranges.len(), 1);
        assert!(mm.mmap_regions.get(&0x1000_0000).is_some());
        assert!(mm.file_regions.get(&0x1000_0000).is_some());
    }

    // DRM final pin and page-cache residency remain 100% intact after both refusals.
    assert!(probe.take().is_empty());
    let cached = mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .expect("DRM page must remain cached while final pin survives");
    assert_eq!(cached.physical_address(), pfn * mm::PAGE_SIZE as u64);
    drop(cached);

    // Removing the DRM VMA/file_region now releases the final pin and triggers
    // the single final PRIME eviction.
    let removed_fr = {
        let mut mm = mm_arc.lock();
        assert!(mm.mmap_regions.remove(&0x1000_0000).is_some());
        mm.file_regions.remove(&0x1000_0000)
    };
    drop(removed_fr);
    assert_eq!(probe.take(), alloc::vec![(prime_offset, buf.size)]);
    assert!(mm::PAGE_CACHE
        .find_get_page(DRM_CARD_PAGE_CACHE_ID, page_index)
        .is_none());
}
