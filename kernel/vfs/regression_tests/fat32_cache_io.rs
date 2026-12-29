//! Regression tests for FAT32 FAT-sector cache coherency, partial-sector RMW
//! serialization, detached cluster zero-fill rollback, pre-allocated beyond-EOF
//! zeroing, persistent Brent cycle detection, and truncate cursor safety.

use super::*;
use crate::topology;
use alloc::vec;
use block::Bio;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

/// Fault-injecting in-memory block device with configurable logical sector size,
/// skip-counted write failure injection, and concurrent RMW overlap detection.
struct FaultBlockDevice {
    name: &'static str,
    sector_size: u64,
    data: Mutex<Vec<u8>>,
    /// When `fail_armed` is true, skip `fail_skip` matching writes in
    /// `[fail_range_start, fail_range_end)` and then fail one write with `Io`.
    fail_armed: AtomicBool,
    fail_skip: AtomicUsize,
    fail_range_start: AtomicU64,
    fail_range_end: AtomicU64,
    /// Optional target sector watched for concurrent RMW interleaving.
    watch_rmw_sector: AtomicU64,
    rmw_active: AtomicUsize,
    rmw_overlap_seen: AtomicUsize,
    /// One-shot `flush()` fault injection: 0 = Ok, 1 = BlockError::Io,
    /// 2 = BlockError::NotSupported.
    fail_next_flush: AtomicU8,
    /// When true, `durability()` reports `DurabilityGuarantee::Unsupported`.
    unsupported_durability: AtomicBool,
}

impl FaultBlockDevice {
    // lint-fallible-fn: INFALLIBLE-OK(host test-only fault-injecting block device fixture)
    fn new(name: &'static str, sector_size: u64, data: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            name,
            sector_size,
            data: Mutex::new(data),
            fail_armed: AtomicBool::new(false),
            fail_skip: AtomicUsize::new(0),
            fail_range_start: AtomicU64::new(0),
            fail_range_end: AtomicU64::new(0),
            watch_rmw_sector: AtomicU64::new(u64::MAX),
            rmw_active: AtomicUsize::new(0),
            rmw_overlap_seen: AtomicUsize::new(0),
            fail_next_flush: AtomicU8::new(0),
            unsupported_durability: AtomicBool::new(false),
        })
    }

    fn arm_fail_next_write_in_range(&self, start_byte: u64, end_byte: u64) {
        self.arm_fail_nth_write_in_range(start_byte, end_byte, 0);
    }

    fn arm_fail_nth_write_in_range(&self, start_byte: u64, end_byte: u64, skip: usize) {
        self.fail_range_start.store(start_byte, Ordering::Release);
        self.fail_range_end.store(end_byte, Ordering::Release);
        self.fail_skip.store(skip, Ordering::Release);
        self.fail_armed.store(true, Ordering::Release);
    }
}

impl BlockDevice for FaultBlockDevice {
    fn name(&self) -> &str {
        self.name
    }

    fn sector_size(&self) -> u32 {
        self.sector_size as u32
    }

    fn capacity_sectors(&self) -> u64 {
        (self.data.lock().len() as u64) / self.sector_size
    }

    fn is_read_only(&self) -> bool {
        false
    }

    fn submit_bio(&self, bio: Bio) -> Result<(), BlockError> {
        bio.complete(Err(BlockError::NotSupported));
        Err(BlockError::NotSupported)
    }

    fn read_sync(&self, sector: u64, buf: &mut [u8]) -> Result<usize, BlockError> {
        let watched = self.watch_rmw_sector.load(Ordering::Acquire);
        if watched != u64::MAX && sector == watched {
            // lint-fetch-add: allow (test-only concurrency overlap probe)
            let prev = self.rmw_active.fetch_add(1, Ordering::AcqRel);
            if prev > 0 {
                // lint-fetch-add: allow (test-only concurrency overlap probe)
                self.rmw_overlap_seen.fetch_add(1, Ordering::AcqRel);
            }
            extern crate std;
            std::thread::yield_now();
        }
        let off = (sector * self.sector_size) as usize;
        let data = self.data.lock();
        if off + buf.len() > data.len() {
            return Err(BlockError::Invalid);
        }
        buf.copy_from_slice(&data[off..off + buf.len()]);
        Ok(buf.len())
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let watched = self.watch_rmw_sector.load(Ordering::Acquire);
        let off = sector * self.sector_size;
        let end = off + buf.len() as u64;
        if self.fail_armed.load(Ordering::Acquire) {
            let fs = self.fail_range_start.load(Ordering::Acquire);
            let fe = self.fail_range_end.load(Ordering::Acquire);
            if off < fe && end > fs {
                let rem = self.fail_skip.load(Ordering::Acquire);
                if rem > 0 {
                    self.fail_skip.store(rem - 1, Ordering::Release);
                } else if self.fail_armed.swap(false, Ordering::AcqRel) {
                    if watched != u64::MAX && sector == watched {
                        self.rmw_active.fetch_sub(1, Ordering::AcqRel);
                    }
                    return Err(BlockError::Io);
                }
            }
        }
        let mut data = self.data.lock();
        let off_u = off as usize;
        if off_u + buf.len() > data.len() {
            if watched != u64::MAX && sector == watched {
                self.rmw_active.fetch_sub(1, Ordering::AcqRel);
            }
            return Err(BlockError::Invalid);
        }
        data[off_u..off_u + buf.len()].copy_from_slice(buf);
        drop(data);
        if watched != u64::MAX && sector == watched {
            self.rmw_active.fetch_sub(1, Ordering::AcqRel);
        }
        Ok(buf.len())
    }

    fn flush(&self) -> Result<(), BlockError> {
        match self.fail_next_flush.swap(0, Ordering::AcqRel) {
            1 => Err(BlockError::Io),
            2 => Err(BlockError::NotSupported),
            _ => Ok(()),
        }
    }

    fn durability(&self) -> DurabilityGuarantee {
        if self.unsupported_durability.load(Ordering::Acquire) {
            DurabilityGuarantee::Unsupported
        } else {
            DurabilityGuarantee::FlushBarrier
        }
    }
}

#[test]
fn stale_fat_cache_refill_is_rejected_after_concurrent_fat_write() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(2048, 2);
    let dev = FaultBlockDevice::new("fat32_stale_refill", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");

    // 1. Reader misses `fat_cache` for cluster 5 and captures pre-write epoch.
    let (fat_sec, off_in_sec) = fs.fat0_sector_and_offset(5).expect("fat0 offset");
    let stale_epoch = fs
        .fat_cache
        .lock()
        .lookup_entry(fat_sec, off_in_sec)
        .expect_err("cold cache miss");

    // Read the older on-disk FAT0 sector (where cluster 5 is still FREE).
    let bps = fs.geom.bytes_per_sector as usize;
    let fat_base = u64::from(fs.geom.reserved_sectors) * (bps as u64);
    let mut stale_sec = vec![0u8; bps];
    fs.read_bytes(fat_base + fat_sec * (bps as u64), &mut stale_sec)
        .expect("read stale sector");
    assert_eq!(read_u32_le(&stale_sec, off_in_sec) & FAT32_MASK, FAT32_FREE);

    // 2. Concurrent allocator allocates cluster 5 (writes EOC to FAT0 & updates cache).
    fs.write_fat_entry(5, FAT32_EOC_WRITE)
        .expect("allocate cluster 5");
    assert_eq!(fs.read_fat_entry(5).expect("read 5"), FAT32_EOC_WRITE);

    // 3. Delayed reader attempts to refill cache with its stale snapshot.
    fs.fat_cache
        .lock()
        .cache_sector_if_epoch(fat_sec, &stale_sec, stale_epoch);

    // Cache MUST still report cluster 5 as EOC, NOT FREE (prevents double-alloc).
    assert_eq!(
        fs.read_fat_entry(5).expect("read 5 after stale refill"),
        FAT32_EOC_WRITE
    );
}

#[test]
fn mirrored_fat_write_failure_keeps_fat0_cache_coherent_and_rolls_back_alloc() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(2048, 2);
    let dev = FaultBlockDevice::new("fat32_mirror_fail", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
    assert!(fs.geom.num_fats >= 2, "test image must have mirrored FATs");

    // Warm FAT0 sector containing cluster 6 in cache (currently FREE).
    assert_eq!(fs.read_fat_entry(6).expect("warm cache"), FAT32_FREE);

    // Fail the write to FAT1 (mirror) while allowing FAT0 to succeed.
    let fat1_off = fs.geom.fat_entry_offset(1, 6).expect("fat1 offset");
    dev.arm_fail_next_write_in_range(fat1_off, fat1_off + 4);
    assert_eq!(
        fs.write_fat_entry(6, FAT32_EOC_WRITE),
        Err(FsError::Io),
        "mirror FAT1 failure must return Io"
    );
    // Authoritative FAT0 succeeded on disk; `fat_cache` MUST already reflect EOC.
    assert_eq!(
        fs.read_fat_entry(6).expect("read fat0 after mirror fail"),
        FAT32_EOC_WRITE
    );
    // Clean up cluster 6 back to FREE.
    fs.write_fat_entry(6, FAT32_FREE).expect("reset 6");

    // Now fail mirror FAT1 during `alloc_cluster`: cluster must be rolled back
    // to FREE on FAT0 instead of leaking.
    let fat1_base = u64::from(fs.geom.reserved_sectors) * u64::from(fs.geom.bytes_per_sector)
        + u64::from(fs.geom.fat_size_sectors) * u64::from(fs.geom.bytes_per_sector);
    let fat1_end =
        fat1_base + u64::from(fs.geom.fat_size_sectors) * u64::from(fs.geom.bytes_per_sector);
    let free_before = fs.statfs().expect("statfs").f_bfree;
    dev.arm_fail_next_write_in_range(fat1_base, fat1_end);
    {
        let mut st = fs.state.lock();
        assert_eq!(fs.alloc_cluster(&mut st, false), Err(FsError::Io));
    }
    assert_eq!(
        fs.statfs().expect("statfs after alloc rollback").f_bfree,
        free_before
    );
    assert_eq!(
        fs.read_fat_entry(3).expect("cluster 3 rolled back to FREE"),
        FAT32_FREE
    );
}

#[test]
fn failed_zero_fill_and_dir_writeback_roll_back_without_exposing_stale_data() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(2048, 2); // 1 KiB clusters
    let dev = FaultBlockDevice::new("fat32_zerofill_rb", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");

    let root = fs.root_inode();
    let file = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "sparse.bin", FileMode::regular(0o644), &ctx)
            .expect("create")
    };

    // Pre-fill the entire data region past the root cluster with 0xDD so any
    // unzeroed newly allocated cluster would expose stale 0xDD bytes.
    let cluster3_off = fs.geom.cluster_byte_offset(3).expect("cluster 3 off") as usize;
    {
        let mut raw = dev.data.lock();
        for b in &mut raw[cluster3_off..] {
            *b = 0xDD;
        }
    }

    let free_before = fs.statfs().expect("statfs").f_bfree;
    // 1. Arm a one-shot I/O failure on the data region during truncate's zero-fill.
    dev.arm_fail_next_write_in_range(cluster3_off as u64, u64::MAX);
    assert_eq!(
        file.truncate(2048),
        Err(FsError::Io),
        "failed zero-fill must fail truncate"
    );
    assert_eq!(
        fs.statfs().expect("statfs after rollback").f_bfree,
        free_before
    );
    assert_eq!(file.stat().expect("stat").size, 0);

    // 2. Arm a one-shot I/O failure on root directory writeback during extend:
    //    must roll back metadata AND free newly attached clusters (no orphan).
    let root_off = fs.geom.cluster_byte_offset(2).expect("root off");
    dev.arm_fail_next_write_in_range(root_off, root_off + fs.geom.cluster_size as u64);
    assert_eq!(file.truncate(2048), Err(FsError::Io));
    assert_eq!(
        fs.statfs()
            .expect("statfs after dir-writeback rollback")
            .f_bfree,
        free_before
    );
    assert_eq!(file.stat().expect("stat").size, 0);

    // 3. Retry truncate: must allocate & zero-fill cleanly (ZERO 0xDD leaked!).
    file.truncate(2048).expect("retry truncate");
    let mut readback = vec![0xAAu8; 2048];
    assert_eq!(file.read_at(0, &mut readback).expect("readback"), 2048);
    assert!(
        readback.iter().all(|&b| b == 0),
        "retry after failed zero-fill must never expose stale 0xDD disk data"
    );
}

#[test]
fn failed_truncate_invalidates_cursors_and_cyclic_chain_is_caught_on_truncate_and_seq_read() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(2048, 2); // 1 KiB clusters
    let dev = FaultBlockDevice::new("fat32_trunc_safety", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
    let root = fs.root_inode();

    // Part A: Failed truncate partway through freeing (after `chain_a[1]` IS freed,
    // failing on `chain_a[2]`) must leave `meta.size` reduced and cursors invalidated.
    let file_a = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "shrink_fail.bin", FileMode::regular(0o644), &ctx)
            .expect("create a")
    };
    let payload = vec![0x42u8; 3072]; // 3 clusters
    assert_eq!(file_a.write_at(0, &payload).expect("write a"), 3072);
    // Warm `cluster_cursor` via a read to cluster 2.
    let mut tmp = [0u8; 16];
    assert_eq!(file_a.read_at(2048, &mut tmp).expect("warm cursor"), 16);
    let chain_a = {
        let st = fs.state.lock();
        let meta = st.metas.get(&file_a.ino()).expect("meta a");
        assert!(meta.cluster_cursor.is_some());
        fs.collect_chain(meta.first_cluster).expect("chain a")
    };
    assert_eq!(chain_a.len(), 3);

    // Tail-to-head trimming writes `chain_a[1] -> EOC` (FAT0 write #1), frees
    // `chain_a[2]` (FAT0 write #2), then writes `chain_a[0] -> EOC` (FAT0 write #3)
    // and frees `chain_a[1]` (FAT0 write #4). Fail FAT0 write #3 so `chain_a[2]`
    // WAS freed while `chain_a[1]` remains reachable and is cleanly reclaimed on
    // retrying `truncate(1024)`.
    let fat0_base = u64::from(fs.geom.reserved_sectors) * u64::from(fs.geom.bytes_per_sector);
    let fat0_sec0_end = fat0_base + u64::from(fs.geom.bytes_per_sector);
    dev.arm_fail_nth_write_in_range(fat0_base, fat0_sec0_end, 2);
    assert_eq!(file_a.truncate(1024), Err(FsError::Io));
    assert_eq!(
        fs.read_fat_entry(chain_a[2]).expect("chain_a[2] freed"),
        FAT32_FREE
    );
    {
        let st = fs.state.lock();
        let meta = st.metas.get(&file_a.ino()).expect("meta a");
        assert_eq!(meta.size, 1024);
        assert_eq!(
            meta.cluster_cursor, None,
            "failed truncate must invalidate cluster_cursor so it never points into freed clusters"
        );
        assert_eq!(meta.tail_cluster, None);
    }
    // Retrying `truncate(1024)` finishes reclaiming `chain_a[1]` without orphaning it.
    file_a.truncate(1024).expect("retry shrink finishes trim");
    assert_eq!(
        fs.read_fat_entry(chain_a[1])
            .expect("chain_a[1] reclaimed on retry"),
        FAT32_FREE
    );

    // Part B: Cyclic chain `A -> B -> A` must be rejected BOTH by truncate
    // (preserving retained cluster `A`) AND by sequential single-cluster reads
    // (persistent Brent cycle state across `cluster_cursor`).
    let file_b = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "cyclic.bin", FileMode::regular(0o644), &ctx)
            .expect("create b")
    };
    assert_eq!(
        file_b.write_at(0, &vec![0x77u8; 4096]).expect("write b"),
        4096
    );
    let (c_a, c_b) = {
        let st = fs.state.lock();
        let first = st.metas.get(&file_b.ino()).expect("meta b").first_cluster;
        let chain = fs.collect_chain(first).expect("chain b");
        assert_eq!(chain.len(), 4);
        (chain[0], chain[1])
    };
    // Introduce cycle `A -> B -> A` while `meta.size` is 4096 (4 clusters).
    fs.write_fat_entry(c_b, c_a).expect("inject cycle");

    assert_eq!(
        file_b.truncate(1024),
        Err(FsError::Io),
        "truncating cyclic chain must fail with Io"
    );
    assert_ne!(
        fs.read_fat_entry(c_a).expect("read retained cluster A"),
        FAT32_FREE,
        "retained cluster A must NOT be freed when truncating cyclic chain A -> B -> A"
    );

    // Sequential 1-cluster reads across `A -> B -> A` MUST detect the cycle on
    // the VERY FIRST repeated cluster (index 2, never returning duplicate `A`),
    // AND a subsequent append must fail with Io (never bypassing cycle detection
    // via a stale cached `tail_cluster`).
    let mut cbuf = [0u8; 1024];
    assert_eq!(file_b.read_at(0, &mut cbuf).expect("read cluster 0"), 1024);
    assert_eq!(
        file_b.read_at(1024, &mut cbuf).expect("read cluster 1"),
        1024
    );
    assert_eq!(
        file_b.read_at(2048, &mut cbuf),
        Err(FsError::Io),
        "sequential single-cluster read must reject cyclic A -> B -> A on first repeated cluster"
    );
    assert_eq!(
        file_b.append_write(b"x"),
        Err(FsError::Io),
        "append after failed cyclic validation must not bypass via stale tail_cluster"
    );

    // Remount the cyclic image cold and verify direct append_write fails
    // immediately without any intervening truncate.
    drop(file_a);
    drop(file_b);
    drop(root);
    drop(fs);
    let fs2 = Fat32Fs::mount(dev).expect("remount cyclic fat32");
    let root2 = fs2.root_inode();
    let cyclic2 = fs2.lookup(&root2, "cyclic.bin").expect("lookup cyclic");
    assert_eq!(
        cyclic2.append_write(b"y"),
        Err(FsError::Io),
        "direct append on a mounted cyclic chain must fail with Io"
    );
}

#[test]
fn subsector_512b_clusters_on_4096b_device_serialize_concurrent_rmw_without_lost_updates() {
    extern crate std;
    let _lock = crate::HEAP_TEST_LOCK.lock();
    // 512 B FAT32 sectors, 1 sector/cluster (512 B clusters) on a 4096 B
    // logical-sector block device so adjacent clusters share one device sector.
    let img = format_fat32_buffer(4096, 1);
    let dev = FaultBlockDevice::new("fat32_4k_subsec", 4096, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount 512B-cluster fat32 on 4KiB sector dev");
    let root = fs.root_inode();
    let (filler, f1, f2) = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        let pad = fs
            .create(&root, "pad.bin", FileMode::regular(0o644), &ctx)
            .expect("create pad");
        let a = fs
            .create(&root, "sub1.bin", FileMode::regular(0o644), &ctx)
            .expect("create sub1");
        let b = fs
            .create(&root, "sub2.bin", FileMode::regular(0o644), &ctx)
            .expect("create sub2");
        (pad, a, b)
    };

    // Allocate 4 KiB in `pad.bin` so `f1` and `f2` land in a fresh 4 KiB
    // physical sector separate from the root directory cluster (so directory
    // reads during `write_back_dir_entry` do not touch `watch_rmw_sector`).
    assert_eq!(filler.write_at(0, &[0xEEu8; 4096]).expect("init pad"), 4096);
    assert_eq!(f1.write_at(0, &[0x11u8; 512]).expect("init f1"), 512);
    assert_eq!(f2.write_at(0, &[0x22u8; 512]).expect("init f2"), 512);
    let (root_sec, sec1, sec2) = {
        let st = fs.state.lock();
        let c1 = st.metas.get(&f1.ino()).unwrap().first_cluster;
        let c2 = st.metas.get(&f2.ino()).unwrap().first_cluster;
        (
            fs.geom.cluster_byte_offset(2).unwrap() / 4096,
            fs.geom.cluster_byte_offset(c1).unwrap() / 4096,
            fs.geom.cluster_byte_offset(c2).unwrap() / 4096,
        )
    };
    assert_ne!(
        sec1, root_sec,
        "f1/f2 sector must be separate from root dir"
    );
    assert_eq!(sec1, sec2, "f1 and f2 must share one 4 KiB physical sector");
    dev.watch_rmw_sector.store(sec1, Ordering::Release);

    // Hammer both sibling sub-sector files concurrently from two OS threads.
    // `FaultBlockDevice` yields inside `read_sync` and counts any overlapping RMW.
    std::thread::scope(|s| {
        let f1_ref = &f1;
        let f2_ref = &f2;
        s.spawn(move || {
            for iter in 0..40u8 {
                let val = 0x30u8.wrapping_add(iter);
                assert_eq!(f1_ref.write_at(0, &[val; 512]).expect("conc f1"), 512);
            }
        });
        s.spawn(move || {
            for iter in 0..40u8 {
                let val = 0x80u8.wrapping_add(iter);
                assert_eq!(f2_ref.write_at(0, &[val; 512]).expect("conc f2"), 512);
            }
        });
    });

    dev.watch_rmw_sector.store(u64::MAX, Ordering::Release);
    assert_eq!(
        dev.rmw_overlap_seen.load(Ordering::Acquire),
        0,
        "concurrent sibling sub-sector writes must be serialized by rmw_lock"
    );

    let mut b1 = [0u8; 512];
    let mut b2 = [0u8; 512];
    assert_eq!(f1.read_at(0, &mut b1).expect("read f1"), 512);
    assert_eq!(f2.read_at(0, &mut b2).expect("read f2"), 512);
    assert!(b1.iter().all(|&x| x == 0x30u8.wrapping_add(39)));
    assert!(b2.iter().all(|&x| x == 0x80u8.wrapping_add(39)));
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for Floyd cursor detecting A->B->C->D->C cycle)
fn fat32_floyd_cursor_rejects_rho_cycle_a_b_c_d_c_before_duplicate_read() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(4096, 1);
    let dev = FaultBlockDevice::new("fat32_rho5", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount");
    let root = fs.root_inode();
    let file = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "rho5.bin", FileMode::regular(0o644), &ctx)
            .expect("create rho5.bin")
    };
    let cs = fs.geom.cluster_size;
    // Create a 5-cluster file (`A -> B -> C -> D -> E`).
    let mut payload = alloc::vec![0u8; cs * 5];
    for i in 0..5 {
        payload[i * cs..(i + 1) * cs].fill(0xA0 + i as u8);
    }
    assert_eq!(
        file.write_at(0, &payload).expect("write 5 clusters"),
        cs * 5
    );

    let chain = {
        let st = fs.state.lock();
        let fc = st.metas.get(&file.ino()).unwrap().first_cluster;
        fs.collect_chain(fc).expect("collect 5 clusters")
    };
    assert_eq!(chain.len(), 5);
    // Corrupt FAT0+FAT1 to form `A -> B -> C -> D -> C` (tail=2, period=2).
    // Index 4 would return duplicate cluster `C` if undetected.
    fs.write_fat_entry(chain[3], chain[2])
        .expect("corrupt D -> C");
    {
        let mut st = fs.state.lock();
        let meta = st.metas.get_mut(&file.ino()).unwrap();
        meta.cluster_cursor = None;
        meta.tail_cluster = None;
    }

    // Sequential 1-cluster reads MUST fail with `FsError::Io` strictly before
    // ever returning duplicate cluster `C` at logical index 4.
    let mut seen_err = false;
    let mut chunk = alloc::vec![0u8; cs];
    for idx in 0..5 {
        match file.read_at((idx * cs) as u64, &mut chunk) {
            Ok(_) => {
                assert!(
                    idx < 4,
                    "read at index 4 must not return duplicate cluster C"
                );
            }
            Err(FsError::Io) => {
                seen_err = true;
                break;
            }
            Err(other) => panic!("expected FsError::Io on rho cycle, got {:?}", other),
        }
    }
    assert!(seen_err, "rho cycle A->B->C->D->C must trigger FsError::Io");

    // Single-call 5-cluster read from offset 0 MUST also reject the cycle.
    {
        let mut st = fs.state.lock();
        st.metas.get_mut(&file.ino()).unwrap().cluster_cursor = None;
    }
    let mut all = alloc::vec![0u8; cs * 5];
    assert_eq!(
        file.read_at(0, &mut all),
        Err(FsError::Io),
        "whole-file read of A->B->C->D->C must fail with Io"
    );
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for free_chain_slice mirror failure cleanup)
fn fat32_free_chain_slice_mirror_failure_still_frees_all_remaining_clusters_on_fat0() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(4096, 1);
    let dev = FaultBlockDevice::new("fat32_free_mirror", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount");
    let root = fs.root_inode();
    let file = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "detach.bin", FileMode::regular(0o644), &ctx)
            .expect("create detach.bin")
    };
    let cs = fs.geom.cluster_size;
    assert_eq!(
        file.write_at(0, &alloc::vec![0x55u8; cs * 4])
            .expect("write 4 clusters"),
        cs * 4
    );

    let chain = {
        let st = fs.state.lock();
        let fc = st.metas.get(&file.ino()).unwrap().first_cluster;
        fs.collect_chain(fc).expect("collect 4 clusters")
    };
    assert_eq!(chain.len(), 4);

    // Inject a failure on the mirror FAT1 sector of `chain[0]` while FAT0
    // remains writable. `free_chain_slice` MUST return Err(Io) yet STILL free
    // `chain[1]`, `chain[2]`, and `chain[3]` on FAT0 without leaking them.
    let fat1_off = fs.geom.fat_entry_offset(1, chain[0]).expect("fat1 offset");
    let fat1_end = fat1_off + u64::from(fs.geom.bytes_per_sector);
    dev.arm_fail_next_write_in_range(fat1_off, fat1_end);

    let res = {
        let mut st = fs.state.lock();
        fs.free_chain_slice(&mut st, &chain)
    };
    assert_eq!(res, Err(FsError::Io));

    for (i, &c) in chain.iter().enumerate() {
        assert_eq!(
            fs.read_fat_entry(c).expect("read fat0 entry"),
            FAT32_FREE,
            "cluster {} (index {}) must be freed on FAT0 despite mirror failure",
            c,
            i
        );
    }
}

#[test]
fn fat32_ordinary_umount_propagates_flush_and_unsupported_durability_as_eio() {
    use crate::manager::Vfs;
    use crate::ramfs::RamFs;
    use crate::traits::FileSystem;
    use crate::types::FileMode;
    use kernel_core::mount_namespace::ROOT_MNT_NAMESPACE;
    use kernel_core::SyscallError;

    let _lock = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let vfs = Vfs::new();
    let root_fs = RamFs::try_new().expect("root ramfs");
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", root_fs)
        .expect("mount /");
    vfs.create_trusted("/fat", FileMode::directory(0o755))
        .expect("mkdir /fat");

    let img = format_fat32_buffer(2048, 2);
    let dev = FaultBlockDevice::new("fat32_umount_flush", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
    let sentinel = vfs
        .mount_in_namespace(&ROOT_MNT_NAMESPACE, "/fat", fs as Arc<dyn FileSystem>)
        .map(|_| {
            vfs.create_trusted("/fat/data.txt", FileMode::regular(0o644))
                .expect("create /fat/data.txt")
        })
        .expect("mount /fat");
    assert_eq!(sentinel.write_at(0, b"fat32").expect("write data"), 5);
    drop(sentinel);

    let root_ctx = || vfs.trusted_context(&ROOT_MNT_NAMESPACE).expect("ctx");

    // 1) Advertised FlushBarrier returning BlockError::Io -> EIO and mount preserved.
    dev.fail_next_flush.store(1, Ordering::Release);
    assert_eq!(
        vfs.umount2_syscall_with_context("/fat", 0, true, Some(root_ctx())),
        Err(SyscallError::EIO),
        "FAT32 flush I/O failure must fail ordinary unmount with EIO"
    );
    assert_eq!(
        vfs.stat_trusted("/fat/data.txt")
            .expect("mount preserved")
            .size,
        5
    );

    // 2) Advertised FlushBarrier returning BlockError::NotSupported -> translated to EIO.
    dev.fail_next_flush.store(2, Ordering::Release);
    assert_eq!(
        vfs.umount2_syscall_with_context("/fat", 0, true, Some(root_ctx())),
        Err(SyscallError::EIO),
        "FAT32 flush NotSupported on writable mount must fail ordinary unmount with EIO"
    );
    assert_eq!(
        vfs.stat_trusted("/fat/data.txt")
            .expect("mount preserved")
            .size,
        5
    );

    // 3) DurabilityGuarantee::Unsupported on writable mount -> translated to EIO.
    dev.unsupported_durability.store(true, Ordering::Release);
    assert_eq!(
        vfs.umount2_syscall_with_context("/fat", 0, true, Some(root_ctx())),
        Err(SyscallError::EIO),
        "FAT32 unsupported durability on writable mount must fail ordinary unmount with EIO"
    );
    assert_eq!(
        vfs.stat_trusted("/fat/data.txt")
            .expect("mount preserved")
            .size,
        5
    );

    // 4) Restoring working flush durability allows retry unmount to succeed cleanly.
    dev.unsupported_durability.store(false, Ordering::Release);
    vfs.umount2_syscall_with_context("/fat", 0, true, Some(root_ctx()))
        .expect("retry umount /fat after durability restored");
}
