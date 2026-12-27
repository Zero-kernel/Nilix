// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

use super::*;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimEvent {
    SplitDirect(u64),
    SplitLow(u64),
    SplitBootId(u64),
    UnmapDirect(u64),
    RestoreDirect(u64),
    Flush,
}

struct SimDirectMapBackend {
    dm_limit: u64,
    has_boot_root: bool,
    direct_present: BTreeMap<u64, bool>,
    low_present: BTreeMap<u64, bool>,
    boot_id_present: BTreeMap<u64, bool>,
    direct_huge_2m: BTreeMap<u64, bool>,
    low_huge_2m: BTreeMap<u64, bool>,
    fail_direct_split_on_phys: Option<u64>,
    fail_low_split_on_phys: Option<u64>,
    fail_boot_unmap_on_phys: Option<u64>,
    events: Vec<SimEvent>,
}

impl SimDirectMapBackend {
    fn new(pages: &[u64], has_boot_root: bool) -> Self {
        let mut direct_present = BTreeMap::new();
        let mut low_present = BTreeMap::new();
        let mut boot_id_present = BTreeMap::new();
        let mut direct_huge_2m = BTreeMap::new();
        let mut low_huge_2m = BTreeMap::new();
        for &p in pages {
            direct_present.insert(p, true);
            direct_huge_2m.insert(p & !0x1f_ffff, true);
            if p < DEFAULT_DIRECT_MAP_LIMIT {
                low_present.insert(p, true);
                low_huge_2m.insert(p & !0x1f_ffff, true);
            }
            if has_boot_root && p < BOOT_ID_LIMIT {
                boot_id_present.insert(p, true);
            }
        }
        Self {
            dm_limit: 8 * 1024 * 1024 * 1024,
            has_boot_root,
            direct_present,
            low_present,
            boot_id_present,
            direct_huge_2m,
            low_huge_2m,
            fail_direct_split_on_phys: None,
            fail_low_split_on_phys: None,
            fail_boot_unmap_on_phys: None,
            events: Vec::new(),
        }
    }

    fn flush(&mut self) {
        self.events.push(SimEvent::Flush);
    }
}

impl DirectMapBatchOps for SimDirectMapBackend {
    fn direct_map_limit(&self) -> u64 {
        self.dm_limit
    }

    fn has_boot_root(&self) -> bool {
        self.has_boot_root
    }

    fn ensure_direct_4k(&mut self, phys: PhysAddr) -> Result<bool, MapError> {
        let p = phys.as_u64();
        if self.fail_direct_split_on_phys == Some(p) {
            return Err(MapError::FrameAllocationFailed);
        }
        let region = p & !0x1f_ffff;
        if let Some(is_huge) = self.direct_huge_2m.get_mut(&region) {
            if *is_huge {
                *is_huge = false;
                self.events.push(SimEvent::SplitDirect(region));
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_low_alias_present(&self, phys: PhysAddr) -> bool {
        self.low_present
            .get(&phys.as_u64())
            .copied()
            .unwrap_or(false)
    }

    fn ensure_low_alias_4k(&mut self, phys: PhysAddr) -> Result<bool, MapError> {
        let p = phys.as_u64();
        if self.fail_low_split_on_phys == Some(p) {
            return Err(MapError::FrameAllocationFailed);
        }
        let region = p & !0x1f_ffff;
        if let Some(is_huge) = self.low_huge_2m.get_mut(&region) {
            if *is_huge {
                *is_huge = false;
                self.events.push(SimEvent::SplitLow(region));
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_boot_id_present(&self, phys: PhysAddr) -> bool {
        self.has_boot_root
            && self
                .boot_id_present
                .get(&phys.as_u64())
                .copied()
                .unwrap_or(false)
    }

    fn ensure_boot_id_4k(&mut self, phys: PhysAddr) -> Result<bool, MapError> {
        self.events.push(SimEvent::SplitBootId(phys.as_u64()));
        Ok(false)
    }

    fn unmap_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        let entry = self
            .direct_present
            .get_mut(&p)
            .ok_or(MapError::InvalidRange)?;
        if !*entry {
            return Err(MapError::InvalidRange);
        }
        *entry = false;
        self.events.push(SimEvent::UnmapDirect(p));
        Ok(())
    }

    fn unmap_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        let entry = self.low_present.get_mut(&p).ok_or(MapError::InvalidRange)?;
        *entry = false;
        Ok(())
    }

    fn unmap_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        if self.fail_boot_unmap_on_phys == Some(p) {
            return Err(MapError::InvalidRange);
        }
        let entry = self
            .boot_id_present
            .get_mut(&p)
            .ok_or(MapError::InvalidRange)?;
        *entry = false;
        Ok(())
    }

    fn restore_direct_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        let entry = self
            .direct_present
            .get_mut(&p)
            .ok_or(MapError::InvalidRange)?;
        *entry = true;
        self.events.push(SimEvent::RestoreDirect(p));
        Ok(())
    }

    fn restore_low_alias_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        let entry = self.low_present.get_mut(&p).ok_or(MapError::InvalidRange)?;
        *entry = true;
        Ok(())
    }

    fn restore_boot_id_4k(&mut self, phys: PhysAddr) -> Result<(), MapError> {
        let p = phys.as_u64();
        let entry = self
            .boot_id_present
            .get_mut(&p)
            .ok_or(MapError::InvalidRange)?;
        *entry = true;
        Ok(())
    }
}

#[test]
fn batch_unmap_and_remap_state_machine_handles_aliases_and_64mib_chunk_flushes() {
    const TOTAL_PAGES: usize = 64 * 1024 * 1024 / 4096; // 16,384 pages (64 MiB)
    const CHUNK: usize = SECRETMEM_DIRECT_MAP_CHUNK_PAGES;
    let expected_chunks = (TOTAL_PAGES + CHUNK - 1) / CHUNK;

    // Cover all three alias zones: < 1 GiB (direct+low+boot), 1..4 GiB (direct+boot), >= 4 GiB (direct only).
    let zone_pages = [
        0x0020_1000u64,
        0x4000_2000u64,   // >= 1 GiB, < 4 GiB
        0x1_0000_3000u64, // >= 4 GiB
    ];
    let mut backend = SimDirectMapBackend::new(&zone_pages, true);
    let phys_addrs = [
        PhysAddr::new(zone_pages[0]),
        PhysAddr::new(zone_pages[1]),
        PhysAddr::new(zone_pages[2]),
    ];
    let mut masks = [0u8; 3];
    let (res, mutated) = unmap_direct_map_pages_locked(&mut backend, &phys_addrs, &mut masks);
    assert!(res.is_ok());
    assert!(mutated);
    backend.flush();

    assert_eq!(masks[0], SECRET_ALIAS_LOW | SECRET_ALIAS_BOOT_ID);
    assert_eq!(masks[1], SECRET_ALIAS_BOOT_ID);
    assert_eq!(masks[2], 0);
    for &p in &zone_pages {
        assert_eq!(backend.direct_present[&p], false);
    }
    assert_eq!(backend.low_present[&zone_pages[0]], false);
    assert_eq!(backend.boot_id_present[&zone_pages[0]], false);
    assert_eq!(backend.boot_id_present[&zone_pages[1]], false);

    let mut ok = [false; 3];
    let restored = remap_direct_map_pages_locked(&mut backend, &phys_addrs, &masks, &mut ok);
    assert_eq!(restored, 3);
    assert_eq!(ok, [true, true, true]);
    backend.flush();
    for &p in &zone_pages {
        assert_eq!(backend.direct_present[&p], true);
    }
    assert_eq!(backend.low_present[&zone_pages[0]], true);
    assert_eq!(backend.boot_id_present[&zone_pages[0]], true);
    assert_eq!(backend.boot_id_present[&zone_pages[1]], true);

    // Verify 64 MiB chunked unmap + remap issues 2 * ceil(16384 / 128) = 256 flushes.
    let before = direct_map_batch_flush_count();
    let mut phys_chunk = [PhysAddr::new(0); CHUNK];
    let mut chunk_masks = [0u8; CHUNK];
    let mut chunk_ok = [false; CHUNK];
    let mut remaining = TOTAL_PAGES;
    let mut page_idx = 0usize;
    while remaining > 0 {
        let n = remaining.min(CHUNK);
        for i in 0..n {
            phys_chunk[i] = PhysAddr::new(((page_idx + i + 1) as u64) * 4096);
        }
        unmap_direct_map_pages(&phys_chunk[..n], &mut chunk_masks[..n]).expect("batch unmap");
        let r = remap_direct_map_pages(&phys_chunk[..n], &chunk_masks[..n], &mut chunk_ok[..n]);
        assert_eq!(r, n);
        assert!(chunk_ok[..n].iter().all(|&v| v));
        remaining -= n;
        page_idx += n;
    }
    let flushes = direct_map_batch_flush_count() - before;
    assert_eq!(flushes, (expected_chunks * 2) as u64);
}

#[test]
fn partial_split_failure_rolls_back_all_aliases_and_requires_tlb_shootdown() {
    let pages = [0x0040_0000u64, 0x0040_1000, 0x0040_2000, 0x0060_0000];
    let mut backend = SimDirectMapBackend::new(&pages, true);
    // Page 0 splits the 0x0040_0000 2 MiB region and pages 0..=2 unmap; page 3 fails splitting 0x0060_0000.
    backend.fail_low_split_on_phys = Some(pages[3]);

    let phys_addrs = [
        PhysAddr::new(pages[0]),
        PhysAddr::new(pages[1]),
        PhysAddr::new(pages[2]),
        PhysAddr::new(pages[3]),
    ];
    let mut masks = [0xffu8; 4];
    let (res, mutated) = unmap_direct_map_pages_locked(&mut backend, &phys_addrs, &mut masks);
    assert_eq!(res, Err(MapError::FrameAllocationFailed));
    assert!(
        mutated,
        "huge-page splits and rolled-back PTE writes require a global TLB shootdown even on error"
    );

    // Every page and alias must be restored to present and earlier masks cleared.
    for &p in &pages {
        assert_eq!(backend.direct_present[&p], true);
        assert_eq!(backend.low_present[&p], true);
        assert_eq!(backend.boot_id_present[&p], true);
    }
    assert_eq!(masks[0], 0);
    assert_eq!(masks[1], 0);
    assert_eq!(masks[2], 0);
}

#[test]
fn duplicate_and_pre_unmapped_pages_fail_atomically_without_exposing_other_secrets() {
    let pages = [0x0080_0000u64, 0x0080_1000];
    let mut backend = SimDirectMapBackend::new(&pages, true);

    // Case 1: invalid alignment / mismatched lengths / out of dm_limit never mutate or flush.
    let mut bad_masks = [0u8; 2];
    let (res, mutated) =
        unmap_direct_map_pages_locked(&mut backend, &[PhysAddr::new(0x1234)], &mut bad_masks[..1]);
    assert_eq!(res, Err(MapError::InvalidRange));
    assert!(!mutated);
    let (res, mutated) =
        unmap_direct_map_pages_locked(&mut backend, &[PhysAddr::new(pages[0])], &mut bad_masks);
    assert_eq!(res, Err(MapError::InvalidRange));
    assert!(!mutated);
    let dm_limit = backend.dm_limit;
    let (res, mutated) = unmap_direct_map_pages_locked(
        &mut backend,
        &[PhysAddr::new(dm_limit)],
        &mut bad_masks[..1],
    );
    assert_eq!(res, Err(MapError::InvalidRange));
    assert!(!mutated);

    // Case 2: duplicate physical address inside the same batch is rejected on the second
    // occurrence and rolls back the first cleanly.
    let mut dup_masks = [0u8; 2];
    let (res, mutated) = unmap_direct_map_pages_locked(
        &mut backend,
        &[PhysAddr::new(pages[0]), PhysAddr::new(pages[0])],
        &mut dup_masks,
    );
    assert_eq!(res, Err(MapError::InvalidRange));
    assert!(mutated);
    assert_eq!(backend.direct_present[&pages[0]], true);
    assert_eq!(backend.low_present[&pages[0]], true);
    assert_eq!(backend.boot_id_present[&pages[0]], true);
    assert_eq!(dup_masks[0], 0);

    // Case 3: an already-unmapped page (owned by another secretmem region) is rejected
    // BEFORE being added to `unmapped_count`, so rollback never remaps it.
    backend.direct_present.insert(pages[1], false);
    let mut masks = [0u8; 2];
    let (res, mutated) = unmap_direct_map_pages_locked(
        &mut backend,
        &[PhysAddr::new(pages[0]), PhysAddr::new(pages[1])],
        &mut masks,
    );
    assert_eq!(res, Err(MapError::InvalidRange));
    assert!(mutated);
    assert_eq!(backend.direct_present[&pages[0]], true);
    assert_eq!(
        backend.direct_present[&pages[1]], false,
        "pre-existing unmapped page must remain unmapped on rollback"
    );

    // Hosted public API rejects duplicates without flushing.
    let before = direct_map_batch_flush_count();
    let mut host_masks = [0u8; 2];
    assert_eq!(
        unmap_direct_map_pages(
            &[PhysAddr::new(0x1000), PhysAddr::new(0x1000)],
            &mut host_masks,
        ),
        Err(MapError::InvalidRange)
    );
    assert_eq!(direct_map_batch_flush_count(), before);
}
