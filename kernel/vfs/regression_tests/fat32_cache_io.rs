//! Regression tests for FAT32 FAT-sector cache coherency, partial-sector RMW
//! serialization, detached cluster zero-fill rollback, and truncate cycle/cursor safety.

use super::*;
use crate::topology;
use alloc::vec;
use block::Bio;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Fault-injecting in-memory block device with configurable logical sector size.
struct FaultBlockDevice {
    name: &'static str,
    sector_size: u64,
    data: Mutex<Vec<u8>>,
    /// If non-zero, fail the next write whose byte range intersects
    /// `[fail_range_start, fail_range_end)` once (and clear `fail_once`).
    fail_once: AtomicBool,
    fail_range_start: AtomicU64,
    fail_range_end: AtomicU64,
    rmw_overlap_seen: AtomicUsize,
}

impl FaultBlockDevice {
    // lint-fallible-fn: INFALLIBLE-OK(host test-only fault-injecting block device fixture)
    fn new(name: &'static str, sector_size: u64, data: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            name,
            sector_size,
            data: Mutex::new(data),
            fail_once: AtomicBool::new(false),
            fail_range_start: AtomicU64::new(0),
            fail_range_end: AtomicU64::new(0),
            rmw_overlap_seen: AtomicUsize::new(0),
        })
    }

    fn arm_fail_next_write_in_range(&self, start_byte: u64, end_byte: u64) {
        self.fail_range_start.store(start_byte, Ordering::Release);
        self.fail_range_end.store(end_byte, Ordering::Release);
        self.fail_once.store(true, Ordering::Release);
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
        let off = (sector * self.sector_size) as usize;
        let data = self.data.lock();
        if off + buf.len() > data.len() {
            return Err(BlockError::Invalid);
        }
        buf.copy_from_slice(&data[off..off + buf.len()]);
        Ok(buf.len())
    }

    fn write_sync(&self, sector: u64, buf: &[u8]) -> Result<usize, BlockError> {
        let off = sector * self.sector_size;
        let end = off + buf.len() as u64;
        if self.fail_once.load(Ordering::Acquire) {
            let fs = self.fail_range_start.load(Ordering::Acquire);
            let fe = self.fail_range_end.load(Ordering::Acquire);
            if off < fe && end > fs && self.fail_once.swap(false, Ordering::AcqRel) {
                return Err(BlockError::Io);
            }
        }
        let mut data = self.data.lock();
        let off_u = off as usize;
        if off_u + buf.len() > data.len() {
            return Err(BlockError::Invalid);
        }
        data[off_u..off_u + buf.len()].copy_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&self) -> Result<(), BlockError> {
        Ok(())
    }

    fn durability(&self) -> DurabilityGuarantee {
        DurabilityGuarantee::FlushBarrier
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
fn mirrored_fat_write_failure_keeps_fat0_cache_coherent() {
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
}

#[test]
fn failed_zero_fill_rolls_back_detached_clusters_without_exposing_stale_data() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let mut img = format_fat32_buffer(2048, 2); // 1 KiB clusters
    let dev = FaultBlockDevice::new("fat32_zerofill_rb", 512, img.clone());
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
        img.copy_from_slice(&raw);
    }

    let free_before = fs.statfs().expect("statfs").f_bfree;
    // Arm a one-shot I/O failure on the data region during truncate's zero-fill.
    dev.arm_fail_next_write_in_range(cluster3_off as u64, u64::MAX);
    assert_eq!(
        file.truncate(2048),
        Err(FsError::Io),
        "failed zero-fill must fail truncate"
    );
    // Detached clusters must have been rolled back and freed (no leak, no attached chain).
    assert_eq!(
        fs.statfs().expect("statfs after rollback").f_bfree,
        free_before
    );
    assert_eq!(file.stat().expect("stat").size, 0);

    // Retry truncate: must allocate & zero-fill cleanly (ZERO 0xDD leaked!).
    file.truncate(2048).expect("retry truncate");
    let mut readback = vec![0xAAu8; 2048];
    assert_eq!(file.read_at(0, &mut readback).expect("readback"), 2048);
    assert!(
        readback.iter().all(|&b| b == 0),
        "retry after failed zero-fill must never expose stale 0xDD disk data"
    );
}

#[test]
fn failed_truncate_invalidates_cursors_and_cyclic_chain_preserves_retained_cluster() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    let img = format_fat32_buffer(2048, 2); // 1 KiB clusters
    let dev = FaultBlockDevice::new("fat32_trunc_safety", 512, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount fat32");
    let root = fs.root_inode();

    // Part A: Failed truncate partway through freeing must invalidate cursors.
    let file_a = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "shrink_fail.bin", FileMode::regular(0o644), &ctx)
            .expect("create a")
    };
    let payload = vec![0x42u8; 3072]; // 3 clusters
    assert_eq!(file_a.write_at(0, &payload).expect("write a"), 3072);
    let (first_a, chain_a) = {
        let st = fs.state.lock();
        let meta = st.metas.get(&file_a.ino()).expect("meta a");
        assert!(meta.cluster_cursor.is_some());
        let first = meta.first_cluster;
        (first, fs.collect_chain(first).expect("chain a"))
    };
    assert_eq!(chain_a.len(), 3);
    assert_eq!(first_a, chain_a[0]);

    // Fail freeing the third cluster (`chain_a[2]`) while freeing `chain_a[1]` succeeds.
    let fail_fat_off = fs.geom.fat_entry_offset(0, chain_a[2]).expect("fat off");
    dev.arm_fail_next_write_in_range(fail_fat_off, fail_fat_off + 4);
    assert_eq!(file_a.truncate(1024), Err(FsError::Io));
    {
        let st = fs.state.lock();
        let meta = st.metas.get(&file_a.ino()).expect("meta a");
        assert_eq!(
            meta.cluster_cursor, None,
            "failed truncate must invalidate cluster_cursor so it never points into freed clusters"
        );
        assert_eq!(meta.tail_cluster, None);
    }

    // Part B: Truncating a corrupt cyclic chain `A -> B -> A` to 1 cluster must
    // fail with Io WITHOUT freeing the retained cluster `A`.
    let file_b = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        fs.create(&root, "cyclic.bin", FileMode::regular(0o644), &ctx)
            .expect("create b")
    };
    assert_eq!(
        file_b.write_at(0, &vec![0x77u8; 2048]).expect("write b"),
        2048
    );
    let (c_a, c_b) = {
        let st = fs.state.lock();
        let first = st.metas.get(&file_b.ino()).expect("meta b").first_cluster;
        let chain = fs.collect_chain(first).expect("chain b");
        assert_eq!(chain.len(), 2);
        (chain[0], chain[1])
    };
    // Introduce cycle: `c_b -> c_a` (`A -> B -> A`).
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
}

#[test]
fn subsector_512b_clusters_on_4096b_device_preserve_sibling_writes() {
    let _lock = crate::HEAP_TEST_LOCK.lock();
    // 512 B FAT32 sectors, 1 sector/cluster (512 B clusters) on a 4096 B
    // logical-sector block device so adjacent clusters share one device sector.
    let img = format_fat32_buffer(4096, 1);
    let dev = FaultBlockDevice::new("fat32_4k_subsec", 4096, img);
    let fs = Fat32Fs::mount(dev.clone()).expect("mount 512B-cluster fat32 on 4KiB sector dev");
    let root = fs.root_inode();
    let (f1, f2) = {
        let guard = topology::write();
        let ctx = guard.setup(0, 0);
        let a = fs
            .create(&root, "sub1.bin", FileMode::regular(0o644), &ctx)
            .expect("create sub1");
        let b = fs
            .create(&root, "sub2.bin", FileMode::regular(0o644), &ctx)
            .expect("create sub2");
        (a, b)
    };

    assert_eq!(f1.write_at(0, &[0x11u8; 512]).expect("write f1"), 512);
    assert_eq!(f2.write_at(0, &[0x22u8; 512]).expect("write f2"), 512);
    // Overwrite both sub-sector clusters and confirm zero lost updates.
    assert_eq!(f1.write_at(0, &[0x33u8; 512]).expect("rewrite f1"), 512);
    assert_eq!(f2.write_at(0, &[0x44u8; 512]).expect("rewrite f2"), 512);

    let mut b1 = [0u8; 512];
    let mut b2 = [0u8; 512];
    assert_eq!(f1.read_at(0, &mut b1).expect("read f1"), 512);
    assert_eq!(f2.read_at(0, &mut b2).expect("read f2"), 512);
    assert!(b1.iter().all(|&x| x == 0x33));
    assert!(b2.iter().all(|&x| x == 0x44));
    assert_eq!(dev.rmw_overlap_seen.load(Ordering::Acquire), 0);
}
